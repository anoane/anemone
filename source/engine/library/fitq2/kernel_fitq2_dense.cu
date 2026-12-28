/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_dense.cu: the plain launches of a dense FITQ 2.0 matrix (fitq2_dense_records.h, fitq2_math.h), for every
 * code, shape and row count and every class of card, made of the plain parts of the routed experts'
 * (kernel_fitq2_moe.cuh).
 *
 * Contract:
 *   - fitq2_dense_operands, a block an operand row: a warp takes its share of the blocks of 128 inputs, the first one
 *     then the row's unit, quanta and correction, and whether it is short. The fast products' operands too; _short and
 *     _long are a step's, with up to a warp an input block.
 *   - fitq2_dense_operands_<code>_cells, a CMP's for a chunk: the operands, and by a block more for each of the
 *     matrix's cells of 128 x 128 its values as plain8's tiles, a byte each, behind them
 *     (kernel_fitq2_dense_whole.cuh).
 *   - fitq2_dense_products, grid[0] the 128-output blocks, grid[1] the rows by FITQ2_PLAIN_ROWS: a warp decodes 16
 *     outputs over every input, one weight a value, and adds with integer instructions in 64 bits; then a warp a row
 *     ends the 128 outputs. The judge of the fast launches and their stand-in, no fast path.
 */
#include "engine/library/fitq2/kernel_fitq2_dense.cuh"

#include "engine/library/fitq2/fitq2_dense_fast_records.h"
#include "engine/library/fitq2/kernel_fitq2_chunk.cuh"

#define OPERAND_WARPS 8u
#define OPERAND_THREADS (OPERAND_WARPS * FITQ2_WARP)
#define MOST_BLOCKS (FITQ2_DENSE_MOST_INPUTS / FITQ2_DENSE_BLOCK)
#define BYTE_BITS 8u
template <uint32_t threads, uint32_t capacity>
__device__ __forceinline__ void
dense_operands(const struct fitq2_dense_record &record, unsigned char *arena)
{
	__shared__ float steps[capacity];
	__shared__ int32_t sums[capacity], magnitudes[capacity];
	const struct dense_workspace w = workspace_of(record, arena);
	const uint32_t lane = threadIdx.x % FITQ2_WARP,
		       blocks = record.inputs / FITQ2_BLOCK,
		       segment = blockIdx.x / record.row_count,
		       row = blockIdx.x % record.row_count;
	const uint64_t own = (uint64_t)blockIdx.x * record.inputs,
		       source = ((uint64_t)row * record.segment_count +
				 segment) *
				record.inputs;
	LINEAR_DEVICE_CHECK(blocks <= capacity);
#pragma unroll 1
	for (uint32_t tile = blockIdx.x * threads + threadIdx.x;
	     tile < record.counter_count; tile += gridDim.x * threads)
		w.counters[tile] = 0;
#pragma unroll 1
	for (uint32_t block = threadIdx.x / FITQ2_WARP; block < blocks;
	     block += threads / FITQ2_WARP) {
		const uint32_t first =
			block * FITQ2_BLOCK + lane * FITQ2_LANE_VALUES;
		const ushort4 stored =
			((const ushort4 *)(arena + record.values_offset))
				[(source + first) / FITQ2_LANE_VALUES];
		float values[FITQ2_LANE_VALUES] = {
			linear_bfloat16_value(stored.x),
			linear_bfloat16_value(stored.y),
			linear_bfloat16_value(stored.z),
			linear_bfloat16_value(stored.w)
		};
		uint32_t signs[FITQ2_LANE_VALUES];
		fitq2_lane_signs(arena + record.input_signs_offset, first,
				 signs);
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
			values[at] = fitq2_signed(values[at], signs[at]);
		fitq2_warp_transform(values);
		uint32_t codes;
		int32_t sum;
		const float step = fitq2_warp_codes(values, record.step_floor,
						    &codes, &sum);
		((uint32_t *)w.codes)[(own + first) / FITQ2_LANE_VALUES] =
			codes;
		int32_t magnitude = 0;
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
			magnitude +=
				abs((int32_t)(int8_t)(codes >> at * BYTE_BITS));
		magnitude = __reduce_add_sync(FITQ2_WARP_LANES, magnitude);
		if (lane == 0) {
			steps[block] = step;
			sums[block] = sum;
			magnitudes[block] = magnitude;
		}
	}
	__syncthreads();
	if (threadIdx.x >= FITQ2_WARP)
		return;
	float largest = 0.0f;
	for (uint32_t block = lane; block < blocks; block += FITQ2_WARP)
		largest = fmaxf(largest, steps[block]);
#pragma unroll
	for (uint32_t flip = 0; flip < FITQ2_LANE_FLIPS; flip++)
		largest = fmaxf(largest, __shfl_xor_sync(FITQ2_WARP_LANES,
							 largest, 1u << flip));
	const float unit = record.step_floor != 0.0f ? record.step_floor :
						       fitq2_unit(largest);
	/* the power of two in every quantum: the lowest bit of any of them */
	uint32_t every = 0;
	for (uint32_t block = lane; block < blocks; block += FITQ2_WARP)
		every |= (uint32_t)fitq2_quantum(steps[block], unit);
	every = __reduce_or_sync(FITQ2_WARP_LANES, every);
	const uint32_t shift = every == 0 ? 0u : (uint32_t)__ffs(every) - 1u;
	int64_t correction = 0, bound = 0;
	for (uint32_t block = lane; block < blocks; block += FITQ2_WARP) {
		const int32_t quantum = fitq2_quantum(steps[block], unit) >>
					shift;
		w.quanta[(uint64_t)blockIdx.x * blocks + block] = quantum;
		correction += (int64_t)quantum * sums[block];
		bound += (int64_t)quantum * magnitudes[block];
	}
#pragma unroll
	for (uint32_t flip = 0; flip < FITQ2_LANE_FLIPS; flip++) {
		correction += (int64_t)__shfl_xor_sync(
			FITQ2_WARP_LANES, (long long)correction, 1u << flip);
		bound += (int64_t)__shfl_xor_sync(FITQ2_WARP_LANES,
						  (long long)bound, 1u << flip);
	}
	if (lane == 0) {
		w.units[blockIdx.x] = unit * (float)(1u << shift);
		w.corrections[blockIdx.x] = record.centre_x2 * correction;
		w.is_short[blockIdx.x] = record.centre_x2 * bound <= INT32_MAX;
	}
}

extern "C" __global__ void __launch_bounds__(OPERAND_THREADS)
	fitq2_dense_operands(struct fitq2_dense_record record,
			     unsigned char *arena)
{
	dense_operands<OPERAND_THREADS, MOST_BLOCKS>(record, arena);
}

#define DECODE_BLOCKS (FITQ2_DENSE_FAST_INPUTS / FITQ2_DENSE_BLOCK)
extern "C" __global__ void __launch_bounds__(FITQ2_DENSE_SHORT_THREADS)
	fitq2_dense_operands_short(struct fitq2_dense_record record,
				   unsigned char *arena)
{
	dense_operands<FITQ2_DENSE_SHORT_THREADS, DECODE_BLOCKS>(record, arena);
}

extern "C" __global__ void __launch_bounds__(FITQ2_DENSE_LONG_THREADS)
	fitq2_dense_operands_long(struct fitq2_dense_record record,
				  unsigned char *arena)
{
	dense_operands<FITQ2_DENSE_LONG_THREADS, DECODE_BLOCKS>(record, arena);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != FITQ2_PRO_ARCHITECTURE
/* Cell `cell` of the matrix as plain8's: a warp decodes a segment of its tiles */
template <uint32_t code>
__device__ __forceinline__ void
dense_cell(const struct fitq2_dense_record &record, unsigned char *arena,
	   uint32_t cell)
{
	using of = fitq2_chunk_code<code>;
	constexpr uint32_t cell_words = FITQ2_CELL_TILES * FITQ2_CELL_TILES *
					of::tile_words,
			   cell_fours =
				   FITQ2_BLOCK * FITQ2_BLOCK / sizeof(uint4),
			   tile_fours = of::segments * of::tile_factors /
					FITQ2_FACTOR_WORDS;
	const uint32_t segment = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP;
	const uint32_t *const from =
		(const uint32_t *)(arena + record.tiles_offset) +
		(uint64_t)cell * cell_words + lane * FITQ2_LANE_WORDS;
	uint4 *const to = (uint4 *)workspace_of(record, arena).counters +
			  (uint64_t)cell * cell_fours + lane;
	struct fitq2_segment<code> read;
	read.ask(from, segment);
#pragma unroll
	for (uint32_t tile = 0; tile < FITQ2_TILES_A_LANE; tile++) {
		uint32_t factors[of::tile_factors];
		fitq2_segment_factors<code>(
			factors, read.words[tile], read.before[tile],
			std::make_index_sequence<of::tile_factors>{});
#pragma unroll
		for (uint32_t pair = 0; pair < of::pairs; pair++) {
#pragma unroll
			for (uint32_t half = 0; half < FITQ2_TILE_MULTIPLIES;
			     half++) {
				const uint32_t *const four =
					factors + (half * of::pairs + pair) *
							  FITQ2_FACTOR_WORDS;
				to[(tile * tile_fours +
				    (segment * of::pairs + pair) *
					    FITQ2_TILE_MULTIPLIES +
				    half) *
				   FITQ2_WARP] = { four[FITQ2_X], four[FITQ2_Y],
						   four[FITQ2_Z],
						   four[FITQ2_W] };
			}
		}
	}
}

#define CELL_KERNEL(name, code)                                                \
	extern "C" __global__ void __launch_bounds__(FITQ2_DENSE_THREADS)      \
		fitq2_dense_operands_##name##_cells(                           \
			struct fitq2_dense_record record,                      \
			unsigned char *arena)                                  \
	{                                                                      \
		const uint32_t rows = record.row_count * record.segment_count; \
		if (blockIdx.x < rows)                                         \
			dense_operands<FITQ2_DENSE_THREADS, DECODE_BLOCKS>(    \
				record, arena);                                \
		else                                                           \
			dense_cell<code>(record, arena, blockIdx.x - rows);    \
	}
FITQ2_DENSE_CELL_CODES(CELL_KERNEL)
#endif

/* A warp's 16 outputs for up to FITQ2_PLAIN_ROWS operand rows from first_row on, as fitq2_plain_outputs has them: lane
 * l the values 8 l to 8 l + 7 of every tile, at output l / 2 */
__device__ __forceinline__ void
dense_outputs(const struct fitq2_dense_record &record,
	      const struct dense_workspace &w, const unsigned char *arena,
	      uint32_t first_row, uint32_t rows, uint32_t output_tile,
	      float (&outputs)[FITQ2_PLAIN_ROWS])
{
	const struct fitq2_plain_shape shape =
		fitq2_plain_shape_of(record.code);
	const uint32_t lane = threadIdx.x % FITQ2_WARP,
		       blocks = record.inputs / FITQ2_BLOCK,
		       own_inputs = (lane & 1u) * FITQ2_LANE_QUADS;
	const uint32_t *const stored =
		(const uint32_t *)(arena + record.tiles_offset);
	int64_t totals[FITQ2_PLAIN_ROWS] = {};
#pragma unroll 1
	for (uint32_t block = 0; block < blocks; block++) {
		int32_t sums[FITQ2_PLAIN_ROWS] = {};
#pragma unroll 1
		for (uint32_t tile = 0; tile < FITQ2_STEP_TILES; tile++) {
			const uint32_t input_tile =
				block * FITQ2_STEP_TILES + tile;
			/* the code's kinds as values the compiler cannot
			 * know to stay: kernel_fitq2_moe.cuh */
			struct fitq2_plain_shape kinds = shape;
			asm volatile(""
				     : "+r"(kinds.code), "+r"(kinds.values),
				       "+r"(kinds.fine_bits));
			const auto word_at = [&](uint32_t word) {
				return stored[fitq2_card_word(
					shape.tile_words, blocks, input_tile,
					output_tile, word)];
			};
			uint32_t weights[FITQ2_LANE_QUADS];
#pragma unroll 1
			for (uint32_t quad = 0; quad < FITQ2_LANE_QUADS; quad++)
				(quad == 0 ? weights[0] : weights[1]) =
					fitq2_tile_quad(
						kinds, word_at,
						FITQ2_LANE_QUADS * lane + quad);
#pragma unroll
			for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++) {
				if (row >= rows)
					continue;
				const uint2 fed = *(
					const uint2
						*)(w.codes +
						   (uint64_t)(first_row + row) *
							   record.inputs +
						   (size_t)FITQ2_QUAD *
							   (input_tile *
								    (FITQ2_TILE /
								     FITQ2_QUAD) +
							    own_inputs));
				asm("dp4a.u32.s32 %0, %1, %2, %0;"
				    : "+r"(sums[row])
				    : "r"(weights[0]), "r"(fed.x));
				asm("dp4a.u32.s32 %0, %1, %2, %0;"
				    : "+r"(sums[row])
				    : "r"(weights[1]), "r"(fed.y));
			}
		}
#pragma unroll
		for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++)
			if (row < rows)
				totals[row] +=
					(int64_t)w.quanta[(uint64_t)(first_row +
								     row) *
								  blocks +
							  block] *
					sums[row];
	}
	const float row_scale =
		((const float *)(arena + record.row_scales_offset))
			[output_tile * FITQ2_TILE + lane / FITQ2_TWICE];
#pragma unroll
	for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++) {
		const int64_t total =
			totals[row] +
			(int64_t)__shfl_xor_sync(FITQ2_WARP_LANES,
						 (long long)totals[row], 1);
		outputs[row] =
			row < rows ?
				fitq2_wide_output(
					FITQ2_TWICE * total -
						w.corrections[first_row + row],
					w.units[first_row + row], row_scale) :
				0.0f;
	}
}

extern "C" __global__ void __launch_bounds__(FITQ2_PLAIN_THREADS, 1)
	fitq2_dense_products(struct fitq2_dense_record record,
			     unsigned char *arena)
{
	__shared__ float held[FITQ2_PLAIN_ROWS][FITQ2_BLOCK];
	const struct dense_workspace w = workspace_of(record, arena);
	const uint32_t first_row = blockIdx.y * FITQ2_PLAIN_ROWS,
		       lane = threadIdx.x % FITQ2_WARP,
		       warp = threadIdx.x / FITQ2_WARP,
		       segment = blockIdx.x * FITQ2_BLOCK /
				 (record.outputs / record.segment_count);
	if (first_row >= record.row_count)
		return;
	const uint32_t rows =
		min(record.row_count - first_row, (uint32_t)FITQ2_PLAIN_ROWS);
	float outputs[FITQ2_PLAIN_ROWS];
	dense_outputs(record, w, arena, segment * record.row_count + first_row,
		      rows, blockIdx.x * FITQ2_PLAIN_WARPS + warp, outputs);
#pragma unroll
	for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++)
		if ((lane & 1u) == 0)
			held[row][warp * FITQ2_TILE + lane / FITQ2_TWICE] =
				outputs[row];
	__syncthreads();
	/* a warp a row */
	if (warp >= rows)
		return;
	float values[FITQ2_LANE_VALUES];
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		values[at] = held[warp][FITQ2_LANE_VALUES * lane + at];
	dense_row_put(record, arena, first_row + warp, blockIdx.x * FITQ2_BLOCK,
		      values);
}
