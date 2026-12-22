/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_vision_wide.cu: the ViT's products and attention at the official widths, 128 rows a block: the bits of
 * ds41f_vision.cu's vision_linear and vision_attention, which hold the arithmetic's description and take every other
 * width. What a value is summed from, and in which order, is theirs; what changes is what a block shares:
 *   - 128 rows and 128 columns (or keys) read 64 inputs at a time into two stages of shared memory, 16 bytes a copy
 *     past the L1 (cp.async): one stage is multiplied while the other fills, with one barrier a stage.
 *   - A warp holds its sums, scores and probabilities in registers, and loads the instruction's operands from shared
 *     memory by matrices of 8 by 8 (ldmatrix). All warps multiply.
 *   - A row's 16-byte chunks lie in shared memory by the exclusive or of their number and the row's: the 16 rows of a
 *     load then meet every bank alike, where rows of 128 bytes with one order would all read the same quarter.
 * Of m16n8k16, lane 4 g + t holds rows g and g + 8 of A at inputs 2 t, 2 t + 1, 2 t + 8 and 2 t + 9, column g of B at
 * the same inputs, and rows g and g + 8 of the result at columns 2 t and 2 t + 1. So the scores of two tiles of 8 keys
 * are the operand A of the value product over those 16 keys, and lane place t of a row adds keys 2 t and 2 t + 1 of
 * every 8: the attention's four denominator partials. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "ds41f_vision_records.h"

#define WIDE_ROWS DS41F_VISION_WIDE_ROWS
#define WIDE_INPUTS DS41F_VISION_WIDE_INPUTS
#define WIDE_STAGES 2u
#define WIDE_WARP_THREADS 32u
#define WIDE_LANE_PLACES 4u
#define WIDE_TILE_ROWS 16u
#define WIDE_HALF_ROWS 8u /* a matrix's rows, a tile's columns */
#define WIDE_STEP_INPUTS 16u /* of one instruction */
#define WIDE_STEPS (WIDE_INPUTS / WIDE_STEP_INPUTS)
#define WIDE_PAIR 2u
#define WIDE_RESULTS 4u /* a lane's of a tile: two rows by a pair of columns */
#define WIDE_ROW_HALVES 2u
#define WIDE_COPY_BYTES 16u
#define WIDE_COPY_VALUES (WIDE_COPY_BYTES / DS41F_VISION_BFLOAT16_BYTES)
#define WIDE_ROW_COPIES (WIDE_INPUTS / WIDE_COPY_VALUES)
#define WIDE_PASS_ROWS (DS41F_VISION_THREADS / WIDE_ROW_COPIES)
#define WIDE_PASSES (WIDE_ROWS / WIDE_PASS_ROWS)
#define WIDE_COLUMN_TILES \
	8u /* a warp's columns in the product; the head's channels */
#define WIDE_WARP_COLUMNS (WIDE_COLUMN_TILES * WIDE_HALF_ROWS)
#define WIDE_KEY_TILES (WIDE_ROWS / WIDE_HALF_ROWS)
#define WIDE_KEY_STEPS (WIDE_ROWS / WIDE_STEP_INPUTS)
#define WIDE_UPPER_HALF 16u
#define WIDE_LOG2_E 1.442695040888963407359924681001892137
/* Two blocks of either kernel run on an SM at a time with at most 128 registers a lane, which the compilers keep to
 * only when told; the attention's do not fit in that many for the PRO */
#define WIDE_MACHINE_BLOCKS 2
#define WIDE_PRO_ARCHITECTURE 1200
#define WIDE_BOUNDS __launch_bounds__(DS41F_VISION_THREADS, WIDE_MACHINE_BLOCKS)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < WIDE_PRO_ARCHITECTURE
#define WIDE_ATTENTION_BOUNDS WIDE_BOUNDS
#else
#define WIDE_ATTENTION_BOUNDS
#endif

/* An instruction's operands in a lane: A's pairs of rows g, g + 8 at inputs 2 t, then 2 t + 8; B's at 2 t, 2 t + 8 */
struct wide_operand_a {
	uint32_t low_low, high_low, low_high, high_high;
};
struct wide_operand_b {
	uint32_t low, high;
};

__device__ static __forceinline__ float wide_float(uint32_t bits)
{
	return __uint_as_float(bits << WIDE_UPPER_HALF);
}

/* Two values rounded to nearest even, the first in the lower half */
__device__ static __forceinline__ uint32_t wide_bfloats(float first,
							float second)
{
	uint32_t pair;
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n"
	    : "=r"(pair)
	    : "f"(second), "f"(first));
	return pair;
}

__device__ static __forceinline__ uint32_t wide_shared(const void *place)
{
	return (uint32_t)__cvta_generic_to_shared(place);
}

/* A lane's words of the four matrices of 8 by 8 values that one instruction loads: lane 8 m + r gives row r of matrix
 * m; lane 4 g + t receives of each its row g at columns 2 t and 2 t + 1, or with is_turned its column g at rows 2 t and
 * 2 t + 1. */
struct wide_matrices {
	uint32_t first, second, third, fourth;
};

template <bool is_turned>
__device__ static __forceinline__ struct wide_matrices
wide_load(const void *row)
{
	struct wide_matrices words;
	if (is_turned)
		asm volatile(
			"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
			: "=r"(words.first), "=r"(words.second),
			  "=r"(words.third), "=r"(words.fourth)
			: "r"(wide_shared(row))
			: "memory");
	else
		asm volatile(
			"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
			: "=r"(words.first), "=r"(words.second),
			  "=r"(words.third), "=r"(words.fourth)
			: "r"(wide_shared(row))
			: "memory");
	return words;
}

typedef uint16_t wide_tile[WIDE_ROWS][WIDE_INPUTS];
/* A launch's shared memory: DS41F_VISION_WIDE_STAGE_TILES in stages, behind them the attention's queries */
extern __shared__ __align__(WIDE_COPY_BYTES)
unsigned char wide_shared_tiles[];

/* Where a row's chunk of 16 bytes lies among the row's (the head of this file) */
__device__ static __forceinline__ uint32_t wide_chunk(uint32_t row,
						      uint32_t chunk)
{
	return (chunk ^ row % WIDE_HALF_ROWS) * WIDE_COPY_VALUES;
}

/* A tile's 16 rows from first_row on at the 16 inputs of step, as operand A */
__device__ static __forceinline__ struct wide_operand_a
wide_rows_load(const wide_tile &tile, uint32_t first_row, uint32_t step,
	       uint32_t lane)
{
	const uint32_t matrix = lane / WIDE_HALF_ROWS;
	const struct wide_matrices words = wide_load<false>(
		&tile[first_row + matrix % WIDE_PAIR * WIDE_HALF_ROWS +
		      lane % WIDE_HALF_ROWS]
		     [wide_chunk(lane, step * WIDE_PAIR + matrix / WIDE_PAIR)]);
	return { words.first, words.second, words.third, words.fourth };
}

/* The columns' weights, or the keys, of two tiles of 8 from first on at the 16 inputs of step, as operand B */
__device__ static __forceinline__ void
wide_columns_load(const wide_tile &tile, uint32_t first, uint32_t step,
		  uint32_t lane, struct wide_operand_b (&columns)[WIDE_PAIR])
{
	const uint32_t matrix = lane / WIDE_HALF_ROWS;
	const struct wide_matrices words = wide_load<false>(
		&tile[first + matrix / WIDE_PAIR * WIDE_HALF_ROWS +
		      lane % WIDE_HALF_ROWS]
		     [wide_chunk(lane, step * WIDE_PAIR + matrix % WIDE_PAIR)]);
	columns[0] = { words.first, words.second };
	columns[1] = { words.third, words.fourth };
}

/* The values of keys 16 step on for tiles tile and tile + 1 of 8 channels, as operand B: keys are its inputs */
__device__ static __forceinline__ void
wide_values_load(const wide_tile &values, uint32_t tile, uint32_t step,
		 uint32_t lane, struct wide_operand_b (&columns)[WIDE_PAIR])
{
	const uint32_t matrix = lane / WIDE_HALF_ROWS;
	const struct wide_matrices words = wide_load<true>(
		&values[step * WIDE_STEP_INPUTS +
			matrix % WIDE_PAIR * WIDE_HALF_ROWS +
			lane % WIDE_HALF_ROWS]
		       [wide_chunk(lane, tile + matrix / WIDE_PAIR)]);
	columns[0] = { words.first, words.second };
	columns[1] = { words.third, words.fourth };
}

/* sums += A B over 16 inputs in one instruction, or with is_halved over 8 and then the 8 behind them */
template <bool is_halved>
__device__ static __forceinline__ void
wide_product(float (&sums)[WIDE_RESULTS], const struct wide_operand_a &rows,
	     const struct wide_operand_b &column)
{
	if (is_halved) {
		asm volatile(
			"mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
			"{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
			: "+f"(sums[0]), "+f"(sums[1]), "+f"(sums[WIDE_PAIR]),
			  "+f"(sums[WIDE_PAIR + 1u])
			: "r"(rows.low_low), "r"(rows.high_low),
			  "r"(column.low));
		asm volatile(
			"mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
			"{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
			: "+f"(sums[0]), "+f"(sums[1]), "+f"(sums[WIDE_PAIR]),
			  "+f"(sums[WIDE_PAIR + 1u])
			: "r"(rows.low_high), "r"(rows.high_high),
			  "r"(column.high));
	} else {
		asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
			"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
			: "+f"(sums[0]), "+f"(sums[1]), "+f"(sums[WIDE_PAIR]),
			  "+f"(sums[WIDE_PAIR + 1u])
			: "r"(rows.low_low), "r"(rows.high_low),
			  "r"(rows.low_high), "r"(rows.high_high),
			  "r"(column.low), "r"(column.high));
	}
}

/* The block's copies of 64 values of each of 128 rows from first_row on begin; rows past row_count become zeros
 * without a read. */
__device__ static __forceinline__ void
wide_copy(wide_tile &tile, const uint16_t *source, uint32_t row_values,
	  uint32_t first_row, uint32_t row_count)
{
	const uint32_t row = threadIdx.x / WIDE_ROW_COPIES;
	const uint32_t chunk = threadIdx.x % WIDE_ROW_COPIES;
	const uint16_t *const from = source +
				     (size_t)(first_row + row) * row_values +
				     chunk * WIDE_COPY_VALUES;
	const uint32_t place = wide_shared(&tile[row][wide_chunk(row, chunk)]);
#pragma unroll
	for (uint32_t pass = 0; pass < WIDE_PASSES; pass++)
		asm volatile(
			"{\n\t.reg .pred absent;\n\t"
			"setp.ge.u32 absent, %2, %3;\n\t"
			"cp.async.cg.shared.global [%0], [%1], 16, absent;\n}\n" ::
				"r"(place + pass * WIDE_PASS_ROWS *
						    (uint32_t)sizeof(tile[0])),
			"l"(from +
			    (size_t)(pass * WIDE_PASS_ROWS) * row_values),
			"r"(first_row + row + pass * WIDE_PASS_ROWS),
			"r"(row_count)
			: "memory");
}

__device__ static __forceinline__ void wide_copies_wait(void)
{
	asm volatile("cp.async.wait_all;\n" ::: "memory");
	__syncthreads();
}

/* A block's results leave shared memory by 16 bytes: columns of them for each of 128 rows from first_row on */
template <uint32_t columns>
__device__ static __forceinline__ void
wide_write(const uint16_t (&results)[WIDE_ROWS][columns], uint16_t *destination,
	   uint32_t row_values, uint32_t first_row, uint32_t row_count)
{
	const uint32_t row_copies = columns / WIDE_COPY_VALUES;
	for (uint32_t copy = threadIdx.x; copy < WIDE_ROWS * row_copies;
	     copy += blockDim.x) {
		const uint32_t row = copy / row_copies;
		const uint32_t value = copy % row_copies * WIDE_COPY_VALUES;
		if (first_row + row < row_count)
			*(uint4 *)(destination +
				   (size_t)(first_row + row) * row_values +
				   value) =
				*(const uint4 *)&results[row][wide_chunk(
					row, copy % row_copies)];
	}
}

/* What a product's K partition ends with (vision_linear): the bias once, the partitions before it, one rounding */
struct wide_partition {
	const uint16_t *bias; /* the warp's first column's; NULL: none now */
	bool is_first;
};

/* 32 rows by 64 columns a warp: two tiles of rows by eight of columns */
typedef float wide_sums[WIDE_PAIR][WIDE_COLUMN_TILES][WIDE_RESULTS];
typedef uint32_t wide_carried[WIDE_PAIR][WIDE_COLUMN_TILES][WIDE_ROW_HALVES];

__device__ static __forceinline__ void
wide_partition_end(wide_sums &sums, wide_carried &carried,
		   struct wide_partition partition, uint32_t place)
{
#pragma unroll
	for (uint32_t tile = 0; tile < WIDE_COLUMN_TILES; tile++) {
		const uint32_t bias =
			partition.bias == NULL ?
				0u :
				*(const uint32_t *)(partition.bias +
						    tile * WIDE_HALF_ROWS +
						    place * WIDE_PAIR);
#pragma unroll
		for (uint32_t index = 0; index < WIDE_PAIR * WIDE_ROW_HALVES;
		     index++) {
			float *const results =
				&sums[index / WIDE_ROW_HALVES][tile]
				     [index % WIDE_ROW_HALVES * WIDE_PAIR];
			uint32_t *const before =
				&carried[index / WIDE_ROW_HALVES][tile]
					[index % WIDE_ROW_HALVES];
			float first = results[0], second = results[1];
			if (partition.bias != NULL) {
				first += wide_float(bias);
				second += wide_float(bias >> WIDE_UPPER_HALF);
			}
			if (!partition.is_first) {
				first += wide_float(*before);
				second +=
					wide_float(*before >> WIDE_UPPER_HALF);
			}
			*before = wide_bfloats(first, second);
			results[0] = results[1] = 0.0f;
		}
	}
}

template <bool is_halved>
__device__ static __forceinline__ void
wide_linear(const struct ds41f_vision_arguments &arguments,
	    unsigned char *arena, wide_tile (&stages)[WIDE_STAGES][WIDE_PAIR])
{
	const uint32_t warp = threadIdx.x / WIDE_WARP_THREADS;
	const uint32_t lane = threadIdx.x % WIDE_WARP_THREADS;
	const uint32_t group = lane / WIDE_LANE_PLACES;
	const uint32_t place = lane % WIDE_LANE_PLACES;
	const uint32_t warp_row = warp / WIDE_PAIR * WIDE_PAIR * WIDE_TILE_ROWS;
	const uint32_t warp_column = warp % WIDE_PAIR * WIDE_WARP_COLUMNS;
	const uint32_t first_row = blockIdx.y * WIDE_ROWS;
	const uint32_t first_column = blockIdx.x * WIDE_ROWS;
	const uint32_t width = arguments.input_width;
	const uint16_t *const source =
		(const uint16_t *)(arena + arguments.source_offset);
	const uint16_t *const weights =
		(const uint16_t *)(arena + arguments.weights_offset);
	const uint16_t *const bias =
		(arguments.flags & DS41F_VISION_LINEAR_BIAS) == 0 ?
			NULL :
			(const uint16_t *)(arena + arguments.bias_offset) +
				first_column + warp_column;
	const bool is_bias_last =
		(arguments.flags & DS41F_VISION_LINEAR_BIAS_LAST) != 0;
	const uint32_t asked =
		(arguments.flags & DS41F_VISION_LINEAR_K_PARTITION_MASK) >>
		DS41F_VISION_LINEAR_K_PARTITION_SHIFT;
	const uint32_t partition = asked != 0 ? asked : width;
	uint32_t partition_end = partition < width ? partition : width;
	wide_sums sums = { { { 0.0f } } };
	wide_carried carried = { { { 0u } } };
	bool is_first = true;
	/* Round r copies stage r's inputs and, but for the first, multiplies those of the stage before it */
	for (uint32_t copied = 0; copied < width + WIDE_INPUTS;
	     copied += WIDE_INPUTS) {
		if (copied != 0)
			wide_copies_wait();
		const uint32_t round = copied / WIDE_INPUTS % WIDE_STAGES;
		if (copied < width) {
			wide_copy(stages[round][0], source + copied, width,
				  first_row, arguments.rows);
			wide_copy(stages[round][1], weights + copied, width,
				  first_column, arguments.output_width);
		}
		if (copied == 0)
			continue;
		const uint32_t inner = copied - WIDE_INPUTS;
		const uint32_t stage = round ^ 1u;
		for (uint32_t step = 0; step < WIDE_STEPS; step++) {
			if (inner + step * WIDE_STEP_INPUTS == partition_end) {
				wide_partition_end(sums, carried,
						   { is_first && !is_bias_last ?
							     bias :
							     NULL,
						     is_first },
						   place);
				is_first = false;
				partition_end +=
					partition < width - partition_end ?
						partition :
						width - partition_end;
			}
			const struct wide_operand_a rows[WIDE_PAIR] = {
				wide_rows_load(stages[stage][0], warp_row, step,
					       lane),
				wide_rows_load(stages[stage][0],
					       warp_row + WIDE_TILE_ROWS, step,
					       lane)
			};
#pragma unroll
			for (uint32_t tile = 0; tile < WIDE_COLUMN_TILES;
			     tile += WIDE_PAIR) {
				struct wide_operand_b columns[WIDE_PAIR];
				wide_columns_load(stages[stage][1],
						  warp_column +
							  tile * WIDE_HALF_ROWS,
						  step, lane, columns);
#pragma unroll
				for (uint32_t index = 0;
				     index < WIDE_PAIR * WIDE_PAIR; index++)
					wide_product<is_halved>(
						sums[index / WIDE_PAIR]
						    [tile + index % WIDE_PAIR],
						rows[index / WIDE_PAIR],
						columns[index % WIDE_PAIR]);
			}
		}
	}
	wide_partition_end(sums, carried,
			   { is_first || is_bias_last ? bias : NULL, is_first },
			   place);
	__syncthreads();
	uint16_t (&results)[WIDE_ROWS][WIDE_ROWS] =
		*(uint16_t (*)[WIDE_ROWS][WIDE_ROWS])stages;
#pragma unroll
	for (uint32_t index = 0;
	     index < WIDE_PAIR * WIDE_COLUMN_TILES * WIDE_ROW_HALVES; index++) {
		const uint32_t half = index % WIDE_ROW_HALVES;
		const uint32_t tile =
			index / WIDE_ROW_HALVES % WIDE_COLUMN_TILES;
		const uint32_t rows =
			index / (WIDE_ROW_HALVES * WIDE_COLUMN_TILES);
		*(uint32_t *)&results[warp_row + rows * WIDE_TILE_ROWS +
				      half * WIDE_HALF_ROWS + group]
				     [wide_chunk(group,
						 warp_column / WIDE_HALF_ROWS +
							 tile) +
				      place * WIDE_PAIR] =
			carried[rows][tile][half];
	}
	__syncthreads();
	wide_write<WIDE_ROWS>(
		results,
		(uint16_t *)(arena + arguments.destination_offset) +
			first_column,
		arguments.output_width, first_row, arguments.rows);
}

/* The products whose inputs are whole stages and whose columns are whole blocks (vision_linear's others) */
extern "C" __global__ WIDE_BOUNDS void
vision_linear_wide(struct ds41f_vision_arguments arguments,
		   unsigned char *arena)
{
	wide_tile(&stages)[WIDE_STAGES][WIDE_PAIR] =
		*(wide_tile(*)[WIDE_STAGES][WIDE_PAIR])wide_shared_tiles;
	if ((arguments.flags & DS41F_VISION_LINEAR_MMA_K8) != 0)
		wide_linear<true>(arguments, arena, stages);
	else
		wide_linear<false>(arguments, arena, stages);
}

/* A row's value over the lanes of its group, one of each lane place */
template <uint32_t distance>
__device__ static __forceinline__ float wide_place_beside(float value)
{
	return __shfl_xor_sync(UINT32_MAX, value, distance);
}

/* The attention of one head of 64 channels: 16 queries a warp. Key tiles run from the last to the first
 * (vision_attention). */
extern "C" __global__ WIDE_ATTENTION_BOUNDS void
vision_attention_wide(struct ds41f_vision_arguments arguments,
		      unsigned char *arena)
{
	wide_tile(&stages)[WIDE_STAGES][WIDE_PAIR] =
		*(wide_tile(*)[WIDE_STAGES][WIDE_PAIR])wide_shared_tiles;
	wide_tile &queries =
		((wide_tile *)wide_shared_tiles)[DS41F_VISION_WIDE_STAGE_TILES];
	const uint32_t head = blockIdx.x % arguments.heads;
	const uint32_t first_query = blockIdx.x / arguments.heads * WIDE_ROWS;
	const uint32_t warp = threadIdx.x / WIDE_WARP_THREADS;
	const uint32_t lane = threadIdx.x % WIDE_WARP_THREADS;
	const uint32_t group = lane / WIDE_LANE_PLACES;
	const uint32_t place = lane % WIDE_LANE_PLACES;
	const uint32_t row_values =
		DS41F_VISION_QKV_COMPONENTS * arguments.input_width;
	const uint16_t *const query =
		(const uint16_t *)(arena + arguments.source_offset) +
		head * WIDE_INPUTS;
	const uint16_t *const key = query + arguments.input_width;
	const uint16_t *const value = key + arguments.input_width;
	const float scale = (float)(1.0 / sqrt((double)WIDE_INPUTS));
	const float scale_log2 = (float)((double)scale * WIDE_LOG2_E);
	float sums[WIDE_COLUMN_TILES][WIDE_RESULTS] = { { 0.0f } };
	float maxima[WIDE_ROW_HALVES] = { -INFINITY, -INFINITY };
	float denominators[WIDE_ROW_HALVES] = { 0.0f, 0.0f };
	const uint32_t tiles = (arguments.rows + WIDE_ROWS - 1u) / WIDE_ROWS;
	wide_copy(queries, query, row_values, first_query, arguments.rows);
	/* Round r copies key tile tiles - 1 - r and, but for the first, attends to the one before it */
	for (uint32_t round = 0; round <= tiles; round++) {
		if (round != 0)
			wide_copies_wait();
		if (round < tiles) {
			const uint32_t copied =
				(tiles - 1u - round) * WIDE_ROWS;
			wide_copy(stages[round % WIDE_STAGES][0], key,
				  row_values, copied, arguments.rows);
			wide_copy(stages[round % WIDE_STAGES][1], value,
				  row_values, copied, arguments.rows);
		}
		if (round == 0)
			continue;
		const uint32_t first_key = (tiles - round) * WIDE_ROWS;
		const uint32_t stage = (round - 1u) % WIDE_STAGES;
		float scores[WIDE_KEY_TILES][WIDE_RESULTS] = { { 0.0f } };
#pragma unroll
		for (uint32_t step = 0; step < WIDE_STEPS; step++) {
			const struct wide_operand_a rows = wide_rows_load(
				queries, warp * WIDE_TILE_ROWS, step, lane);
#pragma unroll
			for (uint32_t keys = 0; keys < WIDE_KEY_TILES;
			     keys += WIDE_PAIR) {
				struct wide_operand_b columns[WIDE_PAIR];
				wide_columns_load(stages[stage][0],
						  keys * WIDE_HALF_ROWS, step,
						  lane, columns);
				wide_product<false>(scores[keys], rows,
						    columns[0]);
				wide_product<false>(scores[keys + 1u], rows,
						    columns[1]);
			}
		}
		if (first_key + WIDE_ROWS > arguments.rows) {
#pragma unroll
			for (uint32_t index = 0;
			     index < WIDE_KEY_TILES * WIDE_RESULTS; index++)
				if (first_key +
					    index / WIDE_RESULTS *
						    WIDE_HALF_ROWS +
					    place * WIDE_PAIR +
					    index % WIDE_PAIR >=
				    arguments.rows)
					scores[index / WIDE_RESULTS]
					      [index % WIDE_RESULTS] =
						      -INFINITY;
		}
		uint32_t probabilities[WIDE_KEY_TILES][WIDE_ROW_HALVES];
		float rescales[WIDE_ROW_HALVES];
#pragma unroll
		for (uint32_t half = 0; half < WIDE_ROW_HALVES; half++) {
			const float previous = maxima[half];
			float maximum = previous;
#pragma unroll
			for (uint32_t keys = 0; keys < WIDE_KEY_TILES; keys++)
				maximum = fmaxf(
					maximum,
					fmaxf(scores[keys][half * WIDE_PAIR],
					      scores[keys]
						    [half * WIDE_PAIR + 1u]));
			maximum =
				fmaxf(maximum, wide_place_beside<1u>(maximum));
			maximum = fmaxf(maximum,
					wide_place_beside<WIDE_PAIR>(maximum));
			maxima[half] = maximum;
			const float rescale =
				previous == -INFINITY ?
					0.0f :
					exp2f((previous - maximum) *
					      scale_log2);
			rescales[half] = rescale;
			const float maximum_scaled = maximum * scale_log2;
			float sum = denominators[half];
#pragma unroll
			for (uint32_t keys = 0; keys < WIDE_KEY_TILES; keys++) {
				const float first =
					exp2f(scores[keys][half * WIDE_PAIR] *
						      scale_log2 -
					      maximum_scaled);
				const float second = exp2f(
					scores[keys][half * WIDE_PAIR + 1u] *
						scale_log2 -
					maximum_scaled);
				probabilities[keys][half] =
					wide_bfloats(first, second);
				sum = keys == 0 ? fmaf(sum, rescale, first) :
						  sum + first;
				sum += second;
			}
			denominators[half] = sum;
		}
#pragma unroll
		for (uint32_t index = 0;
		     index < WIDE_COLUMN_TILES * WIDE_RESULTS; index++)
			sums[index / WIDE_RESULTS][index % WIDE_RESULTS] *=
				rescales[index % WIDE_RESULTS / WIDE_PAIR];
#pragma unroll
		for (uint32_t step = 0; step < WIDE_KEY_STEPS; step++) {
			const struct wide_operand_a rows = {
				probabilities[step * WIDE_PAIR][0],
				probabilities[step * WIDE_PAIR][1],
				probabilities[step * WIDE_PAIR + 1u][0],
				probabilities[step * WIDE_PAIR + 1u][1]
			};
#pragma unroll
			for (uint32_t channels = 0;
			     channels < WIDE_COLUMN_TILES;
			     channels += WIDE_PAIR) {
				struct wide_operand_b columns[WIDE_PAIR];
				wide_values_load(stages[stage][1], channels,
						 step, lane, columns);
				wide_product<false>(sums[channels], rows,
						    columns[0]);
				wide_product<false>(sums[channels + 1u], rows,
						    columns[1]);
			}
		}
	}
	__syncthreads();
#pragma unroll
	for (uint32_t half = 0; half < WIDE_ROW_HALVES; half++) {
		const float pair =
			denominators[half] +
			wide_place_beside<WIDE_PAIR>(denominators[half]);
		const float inverse =
			1.0f / (pair + wide_place_beside<1u>(pair));
#pragma unroll
		for (uint32_t channels = 0; channels < WIDE_COLUMN_TILES;
		     channels++)
			*(uint32_t *)&queries[warp * WIDE_TILE_ROWS +
					      half * WIDE_HALF_ROWS + group]
					     [wide_chunk(group, channels) +
					      place * WIDE_PAIR] =
				wide_bfloats(
					sums[channels][half * WIDE_PAIR] *
						inverse,
					sums[channels][half * WIDE_PAIR + 1u] *
						inverse);
	}
	__syncthreads();
	wide_write<WIDE_INPUTS>(
		queries,
		(uint16_t *)(arena + arguments.destination_offset) +
			head * WIDE_INPUTS,
		arguments.input_width, first_query, arguments.rows);
}
