/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_dense_linear.cuh: y = W x in float32 on the cores (no tensor-core instruction). Device code only: the body
 * of a model's dense module, which defines DENSE_LINEAR_CONE_FIRST_LAYER (its prefill cone's first layer, the layer
 * a record's cone_layer counts from) and includes it once. Contract: dense_linear_records.h. Here a
 * block owns 4 outputs (or 1: the narrow form) of every row, so a weight is read once for all rows, with the
 * streaming hint (no launch reads it twice); the rows, which every block reads, stay in the caches. Every instance
 * takes a row through the same operations in the same order. One barrier, which every thread reaches; behind it the
 * threads below outputs times rows each finish one output of one row. A wide instance is the instance of 8 rows on the
 * group of rows of blockIdx.y, its record moved to the group's first row; it reads the weights with the default hint,
 * since every group reads them.
 */
#include "engine/library/kernel_mma_common.cuh"

#ifndef DENSE_LINEAR_CONE_FIRST_LAYER
#error "a dense linear instance defines its cone's first layer before this body"
#endif
#include "dense_linear_records.h"

#define DENSE_WARPS (DENSE_THREADS_VALUE / THREADS_PER_WARP)
#define DENSE_WORDS_PER_PART 4u                 /* a 16-byte load */
#define DENSE_BFLOAT16_PER_WORD 2u
#define DENSE_FULL_WARP 0xFFFFFFFFu
#define DENSE_FIRST_DISTANCE 16u                /* of the exchanges between lanes, halved down to 1 */
#define DENSE_BLOCKS_PER_MULTIPROCESSOR 2u      /* at least, held by the launch bound: 128 registers a thread */
#define DENSE_NARROW_CHUNKS_AHEAD 4             /* the narrow form's chunks unrolled: their loads leave together */
#define DENSE_STAGED_GROUP  \
	(THREADS_PER_WARP / \
	 LINEAR_MAXIMUM_ROWS) /* outputs a warp takes at once: a chain a lane and row */
#define DENSE_STAGED_SETS             \
	(DENSE_STAGED_THREADS_VALUE / \
	 DENSE_THREADS_VALUE) /* of 8 warps, each a group of outputs */
#define DENSE_STAGED_ALIGNMENT 16               /* the staged rows: 16-byte words */

/* Value `index` of a 16-byte part, widened: a bfloat16 (the even one in the low half of its word) or a float32. */
template <int type>
__device__ __forceinline__ float dense_value(uint4 part, uint32_t index)
{
    const uint32_t words[DENSE_WORDS_PER_PART] = {part.x, part.y, part.z, part.w};
    const uint32_t word =
	    words[type == DENSE_FLOAT32 ? index :
					  index / DENSE_BFLOAT16_PER_WORD];
    return __uint_as_float(type == DENSE_FLOAT32 ? word :
			   index % DENSE_BFLOAT16_PER_WORD == 0 ?
						   word << BITS_PER_HALF :
						   word & UPPER_HALF_MASK);
}

template <int weight_type, uint32_t row_capacity, uint32_t outputs, bool is_wide>
__device__ __forceinline__ void
dense_linear(struct dense_linear_arguments arguments, unsigned char *arena)
{
	static_assert(
		(row_capacity == 1u || row_capacity == LINEAR_MAXIMUM_ROWS) &&
			outputs * row_capacity <= DENSE_THREADS_VALUE &&
			DENSE_WARPS * THREADS_PER_WARP == DENSE_THREADS_VALUE,
		"one row or a launch's most; a finishing thread for each output of each row; whole warps");
	__shared__ float warp_sums[DENSE_WARPS][outputs * row_capacity];
	__shared__ float warp_squares[DENSE_WARPS][row_capacity];
	const uint32_t parts =
		weight_type == DENSE_FLOAT32 ?
			(uint32_t)(sizeof(float) / sizeof(uint16_t)) :
			1u;
	const uint32_t inputs_per_part = DENSE_CHUNK_INPUTS / parts;
	const uint32_t chunk_count = arguments.input_size / DENSE_CHUNK_INPUTS;
	const bool is_row_scaled = (arguments.flags & DENSE_ROW_SCALE) != 0;
	const uint4 *weights =
		(const uint4 *)(arena + arguments.weights_offset) +
		(size_t)blockIdx.x * outputs * chunk_count * parts;
	const uint4 *rows = (const uint4 *)(arena + arguments.rows_offset);
	float sums[outputs][row_capacity] = {};
	float squares[row_capacity] = {};
	LINEAR_DEVICE_CHECK(blockDim.x == DENSE_THREADS_VALUE &&
			    gridDim.x * outputs == arguments.output_size &&
			    (is_wide || gridDim.y == 1) &&
			    arguments.row_count != 0 &&
			    arguments.row_count <= row_capacity);
	const struct step_block *step =
		(const struct step_block *)(arena + arguments.step_offset);
	if ((arguments.flags & DENSE_STEP_ROWS) !=
	    0) { /* the head: a step without a row of logits reads nothing */
		uint32_t flagged = 0;
		for (uint32_t row = 0;
		     row < step->row_count && row < arguments.row_count;
		     row++) {
			flagged |= ((const struct step_row_record *)(step +
								     1))[row]
					   .flags &
				   STEP_ROW_LOGITS;
		}
		if (flagged ==
		    0) { /* the whole block leaves, before its one barrier */
			return;
		}
	}
    /* the thin narrow form's loads leave together; a wide launch has the blocks to hide them (a pragma expands no
     * macro) */
    constexpr int chunks_unrolled = outputs == 1u && !is_wide ? DENSE_NARROW_CHUNKS_AHEAD : 1;
#pragma unroll chunks_unrolled
    for (uint32_t chunk = threadIdx.x; chunk < chunk_count;
	 chunk += DENSE_THREADS_VALUE) {
	    uint4 values[row_capacity];
	    for (uint32_t row = 0; row < row_capacity; row++) {
		    values[row] =
			    rows[(size_t)(row < arguments.row_count ? row : 0) *
					 chunk_count +
				 chunk];
	    }
	    for (uint32_t part = 0; part < parts; part++) {
		    uint4 part_weights[outputs];
		    for (uint32_t output = 0; output < outputs;
			 output++) { /* a wide launch's groups all read them */
			    const uint4 *const weight =
				    weights +
				    ((size_t)output * chunk_count + chunk) *
					    parts +
				    part;
			    part_weights[output] = is_wide ? __ldg(weight) :
							     __ldcs(weight);
		    }
		    for (uint32_t index = 0; index < inputs_per_part; index++) {
			    for (uint32_t row = 0; row < row_capacity; row++) {
				    const float value =
					    dense_value<DENSE_BFLOAT16>(
						    values[row],
						    part * inputs_per_part +
							    index);
				    squares[row] = is_row_scaled ?
							   fmaf(value, value,
								squares[row]) :
							   squares[row];
				    for (uint32_t output = 0; output < outputs;
					 output++) {
					    sums[output][row] = fmaf(
						    dense_value<weight_type>(
							    part_weights[output],
							    index),
						    value, sums[output][row]);
				    }
			    }
		    }
	    }
    }
    for (uint32_t distance = DENSE_FIRST_DISTANCE; distance != 0; distance >>= 1u) {
        for (uint32_t row = 0; row < row_capacity; row++) {
            squares[row] = is_row_scaled ? squares[row] + __shfl_xor_sync(DENSE_FULL_WARP, squares[row], distance)
                                         : squares[row];
            for (uint32_t output = 0; output < outputs; output++) {
                sums[output][row] = sums[output][row] + __shfl_xor_sync(DENSE_FULL_WARP, sums[output][row], distance);
            }
        }
    }
    for (uint32_t row = 0; threadIdx.x % THREADS_PER_WARP == 0 && row < row_capacity; row++) {
        warp_squares[threadIdx.x / THREADS_PER_WARP][row] = squares[row];
        for (uint32_t output = 0; output < outputs; output++) {
            warp_sums[threadIdx.x / THREADS_PER_WARP][output * row_capacity + row] = sums[output][row];
        }
    }
    __syncthreads();
    const uint32_t output = threadIdx.x / row_capacity, row = threadIdx.x % row_capacity;
    if (output >= outputs || row >= arguments.row_count ||
	((arguments.flags & DENSE_STEP_ROWS) != 0 &&
	 (row >= step->row_count ||
	  (((const struct step_row_record *)(step + 1))[row].flags &
	   STEP_ROW_LOGITS) == 0))) {
	    return;
    }
    float sum = 0.0f, square_sum = 0.0f;
    for (uint32_t warp = 0; warp < DENSE_WARPS; warp++) {
        sum = sum + warp_sums[warp][threadIdx.x];
        square_sum = square_sum + warp_squares[warp][row];
    }
    sum = is_row_scaled ? sum * rsqrtf(square_sum * (1.0f / (float)arguments.input_size) + arguments.epsilon) : sum;
    const size_t index = (size_t)row * arguments.output_size + (size_t)blockIdx.x * outputs + output;
    if (arguments.output_type == DENSE_BFLOAT16) {
	    ((uint16_t *)(arena + arguments.output_offset))[index] =
		    (uint16_t)linear_bfloat16_bits(
			    linear_bfloat16_value(linear_bfloat16_bits(sum)) *
			    arguments.output_scale);
    } else {
	    ((float *)(arena + arguments.output_offset))[index] =
		    sum * arguments.output_scale;
    }
}

/* Two blocks a multiprocessor: one streams weights while the other adds its sums up; the build fails on a spill. */
#define DENSE_STAMP(name, type, rows, outputs, form)                        \
	extern "C" __global__ void __launch_bounds__(                       \
		DENSE_THREADS_VALUE, DENSE_BLOCKS_PER_MULTIPROCESSOR)       \
		dense_linear_##name##_##rows##form(                         \
			struct dense_linear_arguments arguments,            \
			unsigned char *arena)                               \
	{                                                                   \
		dense_linear<type, rows, outputs, false>(arguments, arena); \
	}
DENSE_EVERY_INSTANCE
#undef DENSE_STAMP

/* DENSE_CONE_ROWS: whether a row of the group at first_row is read (every thread decides alike); true without it. */
__device__ __forceinline__ bool
dense_group_is_read(const struct dense_linear_arguments *arguments,
		    const unsigned char *arena, uint32_t first_row)
{
	if ((arguments->flags & DENSE_CONE_ROWS) == 0)
		return true;
	const struct step_row_record *const step_rows =
		(const struct step_row_record *)(arena +
						 arguments->step_offset +
						 STEP_BLOCK_BYTES_VALUE) +
		first_row;
	const uint32_t decoder_layer =
		arguments->cone_layer - DENSE_LINEAR_CONE_FIRST_LAYER;
	bool is_read = false;
	for (uint32_t row = 0; row < LINEAR_MAXIMUM_ROWS &&
			       first_row + row < arguments->row_count;
	     row++)
		is_read = is_read ||
			  !STEP_ROW_CONE_TRUNK_SKIPS(step_rows[row].flags,
						     decoder_layer);
	return is_read;
}

/* A wide launch's block: the instance of 8 rows on the rows of group blockIdx.y, the record moved to the group's
 * first row, as a launch of those rows alone takes it (the host gives no step rows). */
template <int weight_type, uint32_t outputs>
__device__ __forceinline__ void
dense_linear_wide(struct dense_linear_arguments arguments, unsigned char *arena)
{
	const uint32_t first_row = blockIdx.y * LINEAR_MAXIMUM_ROWS;
	LINEAR_DEVICE_CHECK(
		arguments.row_count != 0 &&
		(arguments.flags & DENSE_STEP_ROWS) == 0 &&
		gridDim.y == (arguments.row_count + LINEAR_MAXIMUM_ROWS - 1u) /
				     LINEAR_MAXIMUM_ROWS);
	if (!dense_group_is_read(&arguments, arena, first_row))
		return;
	arguments.rows_offset +=
		(uint64_t)first_row * arguments.input_size * sizeof(uint16_t);
	arguments.output_offset += (uint64_t)first_row * arguments.output_size *
				   (arguments.output_type == DENSE_BFLOAT16 ?
					    sizeof(uint16_t) :
					    sizeof(float));
	arguments.row_count =
		min(arguments.row_count - first_row, LINEAR_MAXIMUM_ROWS);
	dense_linear<weight_type, LINEAR_MAXIMUM_ROWS, outputs, true>(arguments,
								      arena);
}

/* 2 n chains of a lane to n, then to n / 2 and down to one: lanes n apart each keep a half and add the other's half to
 * it, the pairs that an exchange of every chain at distance n adds. Lane c is left with the warp's sum of chain c. */
template <uint32_t n>
__device__ __forceinline__ void dense_fold(float *chains, uint32_t lane)
{
	const bool is_upper = (lane & n) != 0;
#pragma unroll
	for (uint32_t chain = 0; chain < n; chain++) {
		const float low = chains[chain], high = chains[chain + n];
		const float kept = is_upper ? high : low,
			    given = is_upper ? low : high;
		chains[chain] =
			kept + __shfl_xor_sync(DENSE_FULL_WARP, given, n);
	}
	if constexpr (n > 1u)
		dense_fold<(n >> 1u)>(chains, lane);
}

/* A chunk of a group's rows into shared memory past the L1: there once the thread's copies are waited for. */
__device__ static __forceinline__ void dense_copy_chunk(uint4 *staged,
							const uint4 *chunk)
{
	static_assert(sizeof(uint4) == DENSE_STAGED_ALIGNMENT,
		      "the copy's bytes");
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
			     (uint32_t)__cvta_generic_to_shared(staged)),
		     "l"(chunk)
		     : "memory");
}

/* --dense_staged (dense_linear_records.h): S outputs of a group's 8 rows, staged once in shared memory. A set of 8
 * warps takes 4 outputs at once, 32 chains a thread, its next step's weights asked for before a step's products; the
 * chains (chunks t, t + 256, ... from +0, inputs in order, fmaf(weight, value)), the exchanges at distance 16 down to 1
 * and the warps' sums from +0 in warp order are those of the wide instance. A set's warps change slices by half a turn
 * from group to group, so that the slices that hold a chunk more go round. full_inputs, full_outputs: the form of one
 * matrix, float32 sums and whole groups of 8 rows alone, its strides fixed and its rows staged past the L1. */
template <uint32_t block_outputs, uint32_t full_inputs = 0,
	  uint32_t full_outputs = 0>
__device__ __forceinline__ void
dense_linear_staged(struct dense_linear_arguments arguments,
		    unsigned char *arena)
{
	constexpr uint32_t groups = block_outputs / DENSE_STAGED_GROUP,
			   turns = groups / DENSE_STAGED_SETS;
	static_assert(turns * DENSE_STAGED_SETS * DENSE_STAGED_GROUP ==
			      block_outputs,
		      "every set as many groups");
	extern __shared__ __align__(DENSE_STAGED_ALIGNMENT)
		uint4 dense_staged_rows[];
	__shared__ float warp_sums[groups][DENSE_WARPS][THREADS_PER_WARP];
	const uint32_t first_row = blockIdx.y * LINEAR_MAXIMUM_ROWS;
	LINEAR_DEVICE_CHECK(
		blockDim.x == DENSE_STAGED_THREADS_VALUE &&
		arguments.row_count != 0 &&
		(arguments.flags & (DENSE_STEP_ROWS | DENSE_ROW_SCALE)) == 0 &&
		gridDim.x * block_outputs == arguments.output_size &&
		arguments.input_size <= DENSE_STAGED_MOST_INPUTS &&
		gridDim.y == (arguments.row_count + LINEAR_MAXIMUM_ROWS - 1u) /
				     LINEAR_MAXIMUM_ROWS);
	if (!dense_group_is_read(&arguments, arena, first_row))
		return;
	constexpr bool full = full_inputs != 0;
	LINEAR_DEVICE_CHECK(!full ||
			    (arguments.input_size == full_inputs &&
			     arguments.output_size == full_outputs &&
			     arguments.row_count % LINEAR_MAXIMUM_ROWS == 0 &&
			     arguments.output_type == DENSE_FLOAT32));
	const uint32_t row_count = full ? LINEAR_MAXIMUM_ROWS :
					  min(arguments.row_count - first_row,
					      LINEAR_MAXIMUM_ROWS);
	const uint32_t chunk_count =
		(full ? full_inputs : arguments.input_size) /
		DENSE_CHUNK_INPUTS;
	const uint4 *const rows =
		(const uint4 *)(arena + arguments.rows_offset) +
		(size_t)first_row * chunk_count;
	if constexpr (full) {
#pragma unroll
		for (uint32_t piece = threadIdx.x;
		     piece < LINEAR_MAXIMUM_ROWS * chunk_count;
		     piece += DENSE_STAGED_THREADS_VALUE) {
			dense_copy_chunk(dense_staged_rows + piece,
					 rows + piece);
		}
		asm volatile("cp.async.wait_all;" ::: "memory");
	} else {
		for (uint32_t piece = threadIdx.x;
		     piece < LINEAR_MAXIMUM_ROWS * chunk_count;
		     piece += DENSE_STAGED_THREADS_VALUE) {
			/* a column from row_count on reads the group's row 0, as the instance */
			const uint32_t row = piece / chunk_count,
				       chunk = piece - row * chunk_count;
			dense_staged_rows[piece] =
				rows[(size_t)(row < row_count ? row : 0) *
					     chunk_count +
				     chunk];
		}
	}
	__syncthreads();
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       warp = threadIdx.x / THREADS_PER_WARP;
	const uint32_t set = warp / DENSE_WARPS;
	const uint4 *const weights =
		(const uint4 *)(arena + arguments.weights_offset) +
		(size_t)blockIdx.x * block_outputs * chunk_count;
	uint4 coming[DENSE_STAGED_GROUP] = {}; /* the weights of the thread's next step */
	auto ask = [&](uint32_t turn, uint32_t chunk) {
		if (turn >= turns || chunk >= chunk_count)
			return;
#pragma unroll
		for (uint32_t output = 0; output < DENSE_STAGED_GROUP; output++)
			coming[output] =
				__ldg(weights +
				      (size_t)((turn * DENSE_STAGED_SETS +
						set) * DENSE_STAGED_GROUP +
					       output) *
					      chunk_count +
				      chunk);
	};
	auto slice_of = [&](uint32_t turn) {
		return (warp + turn * (DENSE_WARPS >> 1u)) % DENSE_WARPS;
	};
	auto first_chunk_of = [&](uint32_t turn) {
		return slice_of(turn) * THREADS_PER_WARP + lane;
	};
	ask(0, first_chunk_of(0));
#pragma unroll 1
	for (uint32_t turn = 0; turn < turns; turn++) {
		float chains[DENSE_STAGED_GROUP *
			     LINEAR_MAXIMUM_ROWS] = {}; /* [output][row] */
		if (first_chunk_of(turn) >= chunk_count)
			ask(turn + 1u,
			    first_chunk_of(
				    turn +
				    1u)); /* few inputs: no chunk of the slice */
#pragma unroll 1
		for (uint32_t chunk = first_chunk_of(turn); chunk < chunk_count;
		     chunk += DENSE_THREADS_VALUE) {
			const bool has_more = chunk + DENSE_THREADS_VALUE <
					      chunk_count;
			uint4 part_weights[DENSE_STAGED_GROUP],
				values[LINEAR_MAXIMUM_ROWS];
#pragma unroll
			for (uint32_t output = 0; output < DENSE_STAGED_GROUP;
			     output++)
				part_weights[output] = coming[output];
			ask(has_more ? turn : turn + 1u,
			    has_more ? chunk + DENSE_THREADS_VALUE :
				       first_chunk_of(turn + 1u));
#pragma unroll
			for (uint32_t row = 0; row < LINEAR_MAXIMUM_ROWS; row++)
				values[row] =
					dense_staged_rows[row * chunk_count +
							  chunk];
#pragma unroll
			for (uint32_t index = 0; index < DENSE_CHUNK_INPUTS;
			     index++) {
				float weight[DENSE_STAGED_GROUP];
#pragma unroll
				for (uint32_t output = 0;
				     output < DENSE_STAGED_GROUP; output++)
					weight[output] =
						dense_value<DENSE_BFLOAT16>(
							part_weights[output],
							index);
#pragma unroll
				for (uint32_t row = 0;
				     row < LINEAR_MAXIMUM_ROWS; row++) {
					const float value =
						dense_value<DENSE_BFLOAT16>(
							values[row], index);
#pragma unroll
					for (uint32_t output = 0;
					     output < DENSE_STAGED_GROUP;
					     output++) {
						float *const chain =
							&chains[output * LINEAR_MAXIMUM_ROWS +
								row];
						*chain = fmaf(weight[output],
							      value, *chain);
					}
				}
			}
		}
		dense_fold<DENSE_FIRST_DISTANCE>(chains, lane);
		warp_sums[turn * DENSE_STAGED_SETS + set][slice_of(turn)][lane] =
			chains[0];
	}
	__syncthreads();
	for (uint32_t place = threadIdx.x;
	     place < block_outputs * LINEAR_MAXIMUM_ROWS;
	     place += DENSE_STAGED_THREADS_VALUE) {
		const uint32_t output = place / LINEAR_MAXIMUM_ROWS,
			       row = place % LINEAR_MAXIMUM_ROWS;
		if (row >= row_count)
			continue;
		float sum = 0.0f;
#pragma unroll
		for (uint32_t slice = 0; slice < DENSE_WARPS; slice++)
			sum = sum + warp_sums[place / THREADS_PER_WARP][slice]
					     [place % THREADS_PER_WARP];
		const size_t index =
			(size_t)(first_row + row) *
				(full ? full_outputs : arguments.output_size) +
			(size_t)blockIdx.x * block_outputs + output;
		if (!full && arguments.output_type == DENSE_BFLOAT16)
			((uint16_t *)(arena + arguments.output_offset))[index] =
				(uint16_t)linear_bfloat16_bits(
					linear_bfloat16_value(
						linear_bfloat16_bits(sum)) *
					arguments.output_scale);
		else
			((float *)(arena + arguments.output_offset))[index] =
				sum * arguments.output_scale;
	}
}

/* One block a multiprocessor: 512 threads of 128 registers are all it has, a staged group half its shared memory. */
#define DENSE_STAGED_STAMP(outputs)                              \
	extern "C" __global__ void __launch_bounds__(            \
		DENSE_STAGED_THREADS_VALUE, 1)                   \
		dense_linear_bfloat16_staged_##outputs(          \
			struct dense_linear_arguments arguments, \
			unsigned char *arena)                    \
	{                                                        \
		dense_linear_staged<outputs>(arguments, arena);  \
	}
DENSE_EVERY_STAGED_INSTANCE
#undef DENSE_STAGED_STAMP

/* A wide instance: blocks of them a multiprocessor at least, the bound of its registers. */
#define DENSE_WIDE_STAMP(name, type, outputs, blocks)                     \
	extern "C" __global__ void __launch_bounds__(DENSE_THREADS_VALUE, \
						     blocks)              \
		dense_linear_##name##_wide_##outputs(                     \
			struct dense_linear_arguments arguments,          \
			unsigned char *arena)                             \
	{                                                                 \
		dense_linear_wide<type, outputs>(arguments, arena);       \
	}
DENSE_EVERY_WIDE_INSTANCE
#undef DENSE_WIDE_STAMP

/* The fixed form (--step_shell_kernels): one output of the 8 rows of group blockIdx.y (in the last group block_rows),
 * bfloat16 weights, a float32 output, no flags, `inputs` inputs: the wide instance of one output without the row
 * scale's squares, the output types and the loop's end, so half its registers. Every chain, exchange and warp sum is
 * that instance's: its bytes. */
template <uint32_t inputs, uint32_t block_rows>
__device__ __forceinline__ void
dense_linear_fixed(const struct dense_linear_arguments &arguments,
		   unsigned char *arena)
{
	constexpr uint32_t chunk_count = inputs / DENSE_CHUNK_INPUTS;
	__shared__ float warp_sums[DENSE_WARPS][block_rows];
	LINEAR_DEVICE_CHECK(
		blockDim.x == DENSE_THREADS_VALUE &&
		gridDim.x == arguments.output_size &&
		arguments.input_size == inputs &&
		(block_rows == LINEAR_MAXIMUM_ROWS ?
			 arguments.row_count >=
				 (blockIdx.y + 1u) * LINEAR_MAXIMUM_ROWS :
			 arguments.row_count ==
				 blockIdx.y * LINEAR_MAXIMUM_ROWS +
					 block_rows) &&
		arguments.flags == 0 && arguments.output_type == DENSE_FLOAT32);
	const uint32_t first_row = blockIdx.y * LINEAR_MAXIMUM_ROWS;
	const uint4 *const weights =
		(const uint4 *)(arena + arguments.weights_offset) +
		(size_t)blockIdx.x * chunk_count;
	const uint4 *const rows =
		(const uint4 *)(arena + arguments.rows_offset) +
		(size_t)first_row * chunk_count;
	float sums[block_rows] = {};
#pragma unroll
	for (uint32_t turn = 0; turn * DENSE_THREADS_VALUE < chunk_count;
	     turn++) {
		const uint32_t chunk = turn * DENSE_THREADS_VALUE + threadIdx.x;
		if (chunk >= chunk_count)
			break;
		const uint4 chunk_weights = weights[chunk];
		uint4 values[block_rows];
#pragma unroll
		for (uint32_t row = 0; row < block_rows; row++)
			values[row] = rows[row * chunk_count + chunk];
#pragma unroll
		for (uint32_t index = 0; index < DENSE_CHUNK_INPUTS; index++) {
			const float weight = dense_value<DENSE_BFLOAT16>(
				chunk_weights, index);
#pragma unroll
			for (uint32_t row = 0; row < block_rows; row++)
				sums[row] = fmaf(weight,
						 dense_value<DENSE_BFLOAT16>(
							 values[row], index),
						 sums[row]);
		}
	}
#pragma unroll
	for (uint32_t distance = DENSE_FIRST_DISTANCE; distance != 0;
	     distance >>= 1u)
#pragma unroll
		for (uint32_t row = 0; row < block_rows; row++)
			sums[row] += __shfl_xor_sync(DENSE_FULL_WARP, sums[row],
						     distance);
	if (threadIdx.x % THREADS_PER_WARP == 0)
#pragma unroll
		for (uint32_t row = 0; row < block_rows; row++)
			warp_sums[threadIdx.x / THREADS_PER_WARP][row] =
				sums[row];
	__syncthreads();
	const uint32_t row = threadIdx.x;
	if (row >= block_rows)
		return;
	float sum = 0.0f;
#pragma unroll
	for (uint32_t warp = 0; warp < DENSE_WARPS; warp++)
		sum += warp_sums[warp][row];
	((float *)(arena +
		   arguments.output_offset))[(size_t)(first_row + row) *
						     arguments.output_size +
					     blockIdx.x] =
		sum * arguments.output_scale;
}
#define DENSE_FIXED_FORM(name, inputs)                                     \
	extern "C" __global__ void __launch_bounds__(                      \
		DENSE_THREADS_VALUE, DENSE_BLOCKS_PER_MULTIPROCESSOR)      \
		name(struct dense_linear_arguments arguments,              \
		     unsigned char *arena)                                 \
	{                                                                  \
		dense_linear_fixed<inputs, LINEAR_MAXIMUM_ROWS>(arguments, \
								arena);    \
	}
/* the same for rows whose last group has last_rows */
#define DENSE_FIXED_FORM_LAST(name, inputs, last_rows)                   \
	extern "C" __global__ void __launch_bounds__(                    \
		DENSE_THREADS_VALUE, DENSE_BLOCKS_PER_MULTIPROCESSOR)    \
		name(struct dense_linear_arguments arguments,            \
		     unsigned char *arena)                               \
	{                                                                \
		if (blockIdx.y + 1u == gridDim.y)                        \
			dense_linear_fixed<inputs, last_rows>(arguments, \
							      arena);    \
		else                                                     \
			dense_linear_fixed<inputs, LINEAR_MAXIMUM_ROWS>( \
				arguments, arena);                       \
	}
