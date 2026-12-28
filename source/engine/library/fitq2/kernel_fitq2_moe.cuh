/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_moe.cuh: the plain launches of a FITQ 2.0 layer's routed experts (fitq2_moe_records.h, fitq2_math.h),
 * for every code, any row count and every class of card, and the parts of them that a product kernel may take into its
 * own blocks: an operand's block, a place's activation, a row's sum. A model's unit names its numbers and includes it.
 *
 * Contract:
 *   - The unit defines FITQ2_MOE_HIDDEN and FITQ2_MOE_ROUTES (routes a row). The plain launches take any slice of the
 *     inner width that is a multiple of FITQ2_BLOCK from the record.
 *   - A warp holds a block of 128 values, 4 a lane: lane l the values 4 l to 4 l + 3. fitq2_warp_transform is
 *     fitq2_math.h's transform of them, the bits of the host's.
 *   - fitq2_moe_operands, grid 1 + row_count blocks: block 0 writes the tables (a step's tiles and pairs from its jobs;
 *     places and routes), each other block a row's operand. fitq2_moe_products, a pass: grid[0] the 128-output blocks
 *     of an output range, grid[1] the tiles, as many blocks each as a tile may hold rows by FITQ2_PLAIN_ROWS; gate's
 *     and up's blocks end with the activation. fitq2_moe_combine: 128 outputs of a row a warp.
 *   - With FITQ2_MOE_PARTS_ALONE defined it has the parts and no launch: for a unit of other launches made of them.
 *   - The plain products decode every weight on its own, add with integer instructions and hold every sum in 64 bits:
 *     the judge of the fast ones and their stand-in, no fast path.
 */
#ifndef KERNEL_FITQ2_MOE_CUH
#define KERNEL_FITQ2_MOE_CUH

#include <limits.h>
#include <stdint.h>

#include "engine/formats/fitq/fitq2_code_shapes.h"
#include "engine/formats/fitq/fitq2_order.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/formats/weights/expert_scale_form.h"
#include "engine/library/fitq2/fitq2_math.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
#include "engine/library/kernel_mma_common.cuh"

#define FITQ2_WARP 32u
#define FITQ2_WARP_LANES 0xFFFFFFFFu
#define FITQ2_LANE_VALUES 4u /* of a block a lane */
#define FITQ2_LANE_FLIPS 5u /* the transform's strides across lanes */
#define FITQ2_ROW_WARP_BLOCKS 4u /* blocks a warp of the operand launch */
#define FITQ2_ROW_WARPS (FITQ2_MOE_HIDDEN / FITQ2_BLOCK / FITQ2_ROW_WARP_BLOCKS)
#define FITQ2_PLAIN_CODE FITQ2_CODES /* plain8: behind the trellis codes */
#define FITQ2_PLAIN_WORDS 64u
#define FITQ2_PLAIN_CENTRE_X2 256
#define FITQ2_ROW_SCALE_BYTES 4u
#define FITQ2_SIGN_BYTES 2u

enum fitq2_lane_value { FITQ2_X, FITQ2_Y, FITQ2_Z, FITQ2_W };

static_assert(FITQ2_MOE_HIDDEN % (FITQ2_BLOCK * FITQ2_ROW_WARP_BLOCKS) == 0,
	      "the operand launch's warps take whole blocks");
static_assert(FITQ2_BLOCK == FITQ2_WARP * FITQ2_LANE_VALUES,
	      "a warp holds a block");

/* ---- a matrix on the card ---- */

/* Where a matrix's row scales, output signs and input signs begin, from its entry in the expert table */
struct fitq2_matrix {
	uint64_t words, row_scales, output_signs, input_signs;
	uint32_t code;
};
__device__ __forceinline__ struct fitq2_matrix
fitq2_matrix_of(uint64_t entry, uint32_t inputs, uint32_t outputs)
{
	struct fitq2_matrix matrix;
	matrix.code = EXPERT_SCALE_ENTRY_CODE(entry);
	matrix.words = EXPERT_SCALE_MATRIX_OFFSET(entry);
	LINEAR_DEVICE_CHECK(EXPERT_SCALE_FORM_OF(entry) == EXPERT_SCALE_CODED &&
			    matrix.code <= FITQ2_PLAIN_CODE);
	matrix.row_scales =
		matrix.words +
		(uint64_t)(inputs / FITQ2_TILE) * (outputs / FITQ2_TILE) *
			exl3_tile_words(EXL3_CODEBOOK_FITQ2, matrix.code + 1u) *
			sizeof(uint32_t);
	matrix.output_signs =
		matrix.row_scales + (uint64_t)outputs * FITQ2_ROW_SCALE_BYTES;
	matrix.input_signs =
		matrix.output_signs + (uint64_t)outputs * FITQ2_SIGN_BYTES;
	return matrix;
}

/* Where a tile's word lies among its matrix's (fitq2_order.h), input tile k, output tile n */
__device__ __forceinline__ uint64_t fitq2_card_word(uint32_t tile_words,
						    uint32_t input_blocks,
						    uint32_t k, uint32_t n,
						    uint32_t word)
{
	return ((uint64_t)(n / FITQ2_CELL_TILES) * input_blocks +
		k / FITQ2_CELL_TILES) *
		       (FITQ2_CELL_TILES * FITQ2_CELL_TILES) * tile_words +
	       fitq2_cell_word(tile_words, k, n, word);
}

/* ---- the workspace ---- */

struct fitq2_workspace {
	struct wide_expert_tile *tiles; /* a chunk's: the router's */
	struct wide_pair *pairs;
	struct fitq2_place *places;
	struct fitq2_route *routes;
	int8_t *row_codes;
	float *row_steps;
	int32_t *row_sums;
	int8_t *place_codes;
	float *place_steps;
	int32_t *place_sums;
	float *down_outputs;
	uint32_t place_count;
};
__device__ __forceinline__ struct fitq2_workspace
fitq2_workspace_of(const struct fitq2_moe_record &record, unsigned char *arena)
{
	const struct fitq2_moe_sizes sizes = { record.row_count,
					       FITQ2_MOE_ROUTES,
					       FITQ2_MOE_HIDDEN,
					       record.intermediate };
	unsigned char *const base = arena + record.workspace_offset;
	const auto part = [&](uint32_t which) {
		return base + fitq2_moe_part_offset(which, &sizes);
	};
	return { (struct wide_expert_tile *)(arena + record.tiles_offset),
		 (struct wide_pair *)(arena + record.pairs_offset),
		 (struct fitq2_place *)part(FITQ2_PART_PLACES),
		 (struct fitq2_route *)part(FITQ2_PART_ROUTES),
		 (int8_t *)part(FITQ2_PART_ROW_CODES),
		 (float *)part(FITQ2_PART_ROW_STEPS),
		 (int32_t *)part(FITQ2_PART_ROW_SUMS),
		 (int8_t *)part(FITQ2_PART_PLACE_CODES),
		 (float *)part(FITQ2_PART_PLACE_STEPS),
		 (int32_t *)part(FITQ2_PART_PLACE_SUMS),
		 (float *)part(FITQ2_PART_DOWN_OUTPUTS),
		 record.row_count * FITQ2_MOE_ROUTES };
}

/* ---- a block of 128 values in a warp ---- */

__device__ __forceinline__ void
fitq2_warp_transform(float (&values)[FITQ2_LANE_VALUES])
{
#pragma unroll
	for (uint32_t stride = 1; stride < FITQ2_LANE_VALUES;
	     stride *= FITQ2_TWICE)
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
			if ((at & stride) == 0) {
				const float low = values[at],
					    high = values[at + stride];
				values[at] = low + high;
				values[at + stride] = low - high;
			}
#pragma unroll
	for (uint32_t flip = 0; flip < FITQ2_LANE_FLIPS; flip++) {
		const bool is_upper = (threadIdx.x >> flip & 1u) != 0;
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++) {
			const float other = __shfl_xor_sync(
				FITQ2_WARP_LANES, values[at], 1u << flip);
			values[at] = is_upper ? other - values[at] :
						values[at] + other;
		}
	}
}
/* The warp's block, transformed already, as an operand's: its codes (4 a lane), its step, no less than floor, and the
 * codes' sum */
__device__ __forceinline__ float
fitq2_warp_codes(const float (&values)[FITQ2_LANE_VALUES], float floor,
		 uint32_t *codes, int32_t *sum)
{
	float peak = 0.0f;
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		peak = fmaxf(peak, fabsf(values[at]));
#pragma unroll
	for (uint32_t flip = 0; flip < FITQ2_LANE_FLIPS; flip++)
		peak = fmaxf(peak, __shfl_xor_sync(FITQ2_WARP_LANES, peak,
						   1u << flip));
	const float step = fitq2_step(peak, floor), inverse = 1.0f / step;
	uint32_t word = 0;
	int32_t total = 0;
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++) {
		const int32_t code = fitq2_code_of_value(values[at], inverse);
		word |= ((uint32_t)code & UINT8_MAX) << (CHAR_BIT * at);
		total += code;
	}
#pragma unroll
	for (uint32_t flip = 0; flip < FITQ2_LANE_FLIPS; flip++)
		total += __shfl_xor_sync(FITQ2_WARP_LANES, total, 1u << flip);
	*codes = word;
	*sum = total;
	return step;
}
/* A lane's 4 signs of a block, as stored (FP16 +-1) */
__device__ __forceinline__ void
fitq2_lane_signs(const unsigned char *signs, uint32_t first_value,
		 uint32_t (&out)[FITQ2_LANE_VALUES])
{
	const ushort4 stored =
		((const ushort4 *)signs)[first_value / FITQ2_LANE_VALUES];
	const uint16_t each[] = { stored.x, stored.y, stored.z, stored.w };
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		out[at] = each[at];
}

/* One block of a hidden row (the calling warp's) into the row's operand */
__device__ __forceinline__ void
fitq2_row_block(const struct fitq2_moe_record &record,
		const struct fitq2_workspace &w, unsigned char *arena,
		uint32_t row, uint32_t block)
{
	const uint32_t lane = threadIdx.x % FITQ2_WARP,
		       first = block * FITQ2_BLOCK + lane * FITQ2_LANE_VALUES;
	const ushort4 stored = ((const ushort4 *)(arena + record.hidden_offset))
		[((uint64_t)row * FITQ2_MOE_HIDDEN + first) / FITQ2_LANE_VALUES];
	float values[FITQ2_LANE_VALUES] = { linear_bfloat16_value(stored.x),
					    linear_bfloat16_value(stored.y),
					    linear_bfloat16_value(stored.z),
					    linear_bfloat16_value(stored.w) };
	uint32_t signs[FITQ2_LANE_VALUES];
	fitq2_lane_signs(arena + record.input_signs_offset, first, signs);
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		values[at] = fitq2_signed(values[at], signs[at]);
	fitq2_warp_transform(values);
	uint32_t codes;
	int32_t sum;
	const float step =
		fitq2_warp_codes(values, record.step_floor, &codes, &sum);
	((uint32_t *)w.row_codes)[((uint64_t)row * FITQ2_MOE_HIDDEN + first) /
				  FITQ2_LANE_VALUES] = codes;
	if (lane == 0) {
		const uint64_t at =
			(uint64_t)row * (FITQ2_MOE_HIDDEN / FITQ2_BLOCK) +
			block;
		w.row_steps[at] = step;
		w.row_sums[at] = sum;
	}
}

/* One block of a place's activation (the calling warp's): the products' outputs of gate and up there, 4 a lane, become
 * the place's operand of down */
__device__ __forceinline__ void
fitq2_place_block(const struct fitq2_moe_record &record,
		  const struct fitq2_workspace &w, const unsigned char *arena,
		  const struct fitq2_place &place, uint32_t place_index,
		  uint32_t block, float (&gate)[FITQ2_LANE_VALUES],
		  float (&up)[FITQ2_LANE_VALUES])
{
	const uint32_t lane = threadIdx.x % FITQ2_WARP,
		       first = block * FITQ2_BLOCK + lane * FITQ2_LANE_VALUES;
	uint32_t gate_signs[FITQ2_LANE_VALUES], up_signs[FITQ2_LANE_VALUES],
		down_signs[FITQ2_LANE_VALUES];
	fitq2_lane_signs(arena + place.gate_signs_offset, first, gate_signs);
	fitq2_lane_signs(arena + place.up_signs_offset, first, up_signs);
	fitq2_lane_signs(arena + place.down_signs_offset, first, down_signs);
	fitq2_warp_transform(gate);
	fitq2_warp_transform(up);
	float values[FITQ2_LANE_VALUES];
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		values[at] = fitq2_signed(
			fitq2_hidden(fitq2_signed(gate[at], gate_signs[at]),
				     fitq2_signed(up[at], up_signs[at]),
				     record.activation_limit),
			down_signs[at]);
	fitq2_warp_transform(values);
	uint32_t codes;
	int32_t sum;
	const float step = fitq2_warp_codes(values, 0.0f, &codes, &sum);
	((uint32_t *)
		 w.place_codes)[((uint64_t)place_index * record.intermediate +
				 first) /
				FITQ2_LANE_VALUES] = codes;
	if (lane == 0) {
		const uint64_t at =
			(uint64_t)place_index *
				(record.intermediate / FITQ2_BLOCK) +
			block;
		w.place_steps[at] = step;
		w.place_sums[at] = sum;
	}
}

/* 128 values of a pair's down output (the calling warp's, 4 a lane) added to their row's sums */
__device__ __forceinline__ void
fitq2_route_add(const struct fitq2_route &route, const unsigned char *arena,
		uint32_t first, float (&values)[FITQ2_LANE_VALUES],
		float (&sums)[FITQ2_LANE_VALUES])
{
	uint32_t signs[FITQ2_LANE_VALUES];
	fitq2_lane_signs(arena + route.signs_offset, first, signs);
	fitq2_warp_transform(values);
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		sums[at] = fitq2_row_sum(sums[at],
					 fitq2_signed(values[at], signs[at]),
					 route.route_weight);
}

/* ---- 1. the tables and the rows' operands ---- */

#define FITQ2_TABLE_THREADS (FITQ2_ROW_WARPS * FITQ2_WARP)
#define FITQ2_TABLE_TILES (FITQ2_TABLE_THREADS / WIDE_TILE_PAIRS)
static_assert(FITQ2_TABLE_TILES *WIDE_TILE_PAIRS == FITQ2_TABLE_THREADS,
	      "the table block takes whole tiles");

/* A step's jobs, an expert's beside each other in ascending rows, as tiles and sorted pairs: the block's */
__device__ __forceinline__ void
fitq2_step_tiles(const struct fitq2_moe_record &record,
		 const struct fitq2_workspace &w, const unsigned char *arena)
{
	__shared__ uint16_t job_rows[FITQ2_MOE_SCRATCH_PLACES];
	__shared__ uint16_t job_experts[FITQ2_MOE_SCRATCH_PLACES];
	const struct expert_job_record *const jobs =
		(const struct expert_job_record *)(arena + record.jobs_offset);
	LINEAR_DEVICE_CHECK(record.tile_count <= FITQ2_MOE_SCRATCH_PLACES);
	for (uint32_t job = threadIdx.x; job < record.tile_count;
	     job += blockDim.x) {
		job_rows[job] = (uint16_t)jobs[job].row_count;
		job_experts[job] = (uint16_t)jobs[job].expert;
	}
	__syncthreads();
	for (uint32_t job = threadIdx.x; job < record.tile_count;
	     job += blockDim.x) {
		uint32_t place = 0, tile = 0;
		const auto begins = [&](uint32_t at) {
			return job_rows[at] != 0 &&
			       (at == 0 ||
				job_experts[at] != job_experts[at - 1u]);
		};
		for (uint32_t before = 0; before < job; before++) {
			place += job_rows[before];
			tile += begins(before) ? 1u : 0u;
		}
		const uint32_t rows = job_rows[job];
		for (uint32_t column = 0; column < rows; column++)
			w.pairs[place + column] = {
				jobs[job].pair_index[column],
				jobs[job].route_weight[column]
			};
		if (begins(job)) {
			uint32_t pairs = rows;
			for (uint32_t next = job + 1u;
			     next < record.tile_count && job_rows[next] != 0 &&
			     job_experts[next] == job_experts[job];
			     next++)
				pairs += job_rows[next];
			w.tiles[tile] = { jobs[job].gate_offset,
					  jobs[job].up_offset,
					  jobs[job].down_offset, place, pairs };
		}
	}
	/* the tiles behind the last expert's */
	uint32_t filled = 0;
	for (uint32_t job = 0; job < record.tile_count; job++)
		filled += job_rows[job] != 0 &&
					  (job == 0 ||
					   job_experts[job] !=
						   job_experts[job - 1u]) ?
				  1u :
				  0u;
	for (uint32_t tile = filled + threadIdx.x; tile < record.tile_count;
	     tile += blockDim.x)
		w.tiles[tile] = { 0, 0, 0, 0, 0 };
	__syncthreads();
}

/* Places and routes from the tiles: the block's */
__device__ __forceinline__ void
fitq2_tables(const struct fitq2_moe_record &record,
	     const struct fitq2_workspace &w)
{
	for (uint32_t place = threadIdx.x; place < w.place_count;
	     place += blockDim.x) {
		w.places[place].is_routed = 0;
		w.routes[place] = { record.input_signs_offset, 0.0f,
				    FITQ2_MOE_NO_PLACE };
	}
	__syncthreads();
	const uint32_t column = threadIdx.x % WIDE_TILE_PAIRS;
	for (uint32_t index = threadIdx.x / WIDE_TILE_PAIRS;
	     index < record.tile_count; index += FITQ2_TABLE_TILES) {
		const struct wide_expert_tile tile = w.tiles[index];
		if (column >= tile.pair_count)
			continue;
		const uint32_t place = tile.first_pair + column;
		LINEAR_DEVICE_CHECK(place < w.place_count);
		const struct wide_pair pair = w.pairs[place];
		LINEAR_DEVICE_CHECK(pair.pair_index < w.place_count);
		const struct fitq2_matrix gate =
			fitq2_matrix_of(tile.gate_offset, FITQ2_MOE_HIDDEN,
					record.intermediate);
		const struct fitq2_matrix up = fitq2_matrix_of(
			tile.up_offset, FITQ2_MOE_HIDDEN, record.intermediate);
		const struct fitq2_matrix down =
			fitq2_matrix_of(tile.down_offset, record.intermediate,
					FITQ2_MOE_HIDDEN);
		w.places[place] = { gate.output_signs, up.output_signs,
				    down.input_signs, 1u,
				    pair.pair_index / FITQ2_MOE_ROUTES };
		w.routes[pair.pair_index] = { down.output_signs,
					      pair.route_weight, place };
	}
}

#ifndef FITQ2_MOE_PARTS_ALONE
extern "C" __global__ void __launch_bounds__(FITQ2_TABLE_THREADS)
	fitq2_moe_operands(struct fitq2_moe_record record, unsigned char *arena)
{
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	if (blockIdx.x == 0) {
		if (record.jobs_offset != FITQ2_MOE_NOWHERE)
			fitq2_step_tiles(record, w, arena);
		fitq2_tables(record, w);
		return;
	}
	const uint32_t row = blockIdx.x - 1u, warp = threadIdx.x / FITQ2_WARP;
	if (row >= record.row_count)
		return;
#pragma unroll 1
	for (uint32_t block = 0; block < FITQ2_ROW_WARP_BLOCKS; block++)
		fitq2_row_block(record, w, arena, row,
				warp * FITQ2_ROW_WARP_BLOCKS + block);
}
#endif

/* ---- 2. the plain products ---- */

#define FITQ2_PLAIN_ROWS 4u /* of a tile a block */
#define FITQ2_PLAIN_WARPS (FITQ2_BLOCK / FITQ2_TILE) /* output tiles */
#define FITQ2_PLAIN_THREADS (FITQ2_PLAIN_WARPS * FITQ2_WARP)
#define FITQ2_LANE_QUADS 2u /* a lane's values of a tile: two words of four */
#define FITQ2_QUAD 4u
#define FITQ2_STEP_TILES (FITQ2_BLOCK / FITQ2_TILE) /* input tiles a block */
#define FITQ2_LOW_NIBBLES 0x0F0F0F0Fu
#define FITQ2_LOW_PAIRS 0x03030303u
#define FITQ2_EVEN_BITS 0x55555555u
#define FITQ2_EVERY_BYTE 0x01010101u
#define FITQ2_NIBBLE 4u
#define FITQ2_PAIR 2u
#define FITQ2_LAST_PHASE 3u

/* A code's numbers as run-time values: one loop for all of them */
struct fitq2_plain_shape {
	uint32_t code, values, quads_shift, ring_words, state_mask, step_bits,
		fine_bits, coarse_scale, fine_scale, tile_words;
	int32_t centre_x2;
};
template <uint32_t code>
__device__ __forceinline__ struct fitq2_plain_shape fitq2_plain_shape_at(void)
{
	constexpr struct fitq2_code_shape shape = fitq2_code_shapes[code];
	constexpr uint32_t step_quads = shape.step_values / FITQ2_QUAD;
	return { code,
		 (uint32_t)shape.values,
		 step_quads / FITQ2_TWICE, /* 1, 2, 4: 0, 1, 2 */
		 FITQ2_TILE_VALUES / shape.step_values * shape.step_bits /
			 FITQ2_WARP,
		 UINT32_MAX >> (FITQ2_WARP - shape.state_bits),
		 shape.step_bits,
		 shape.fine_bits,
		 shape.coarse_scale,
		 shape.fine_scale,
		 shape.tile_words,
		 shape.centre_x2 };
}
#define FITQ2_PLAIN_CASE(code) \
	case code:             \
		return fitq2_plain_shape_at<code>();
__device__ __forceinline__ struct fitq2_plain_shape
fitq2_plain_shape_of(uint32_t code)
{
	switch (code) {
		FITQ2_PLAIN_CASE(FITQ2_FQ0P5)
		FITQ2_PLAIN_CASE(FITQ2_FQ0P75)
		FITQ2_PLAIN_CASE(FITQ2_FQ1)
		FITQ2_PLAIN_CASE(FITQ2_FQ1P25)
		FITQ2_PLAIN_CASE(FITQ2_FQ1P5)
		FITQ2_PLAIN_CASE(FITQ2_FQ1P75)
		FITQ2_PLAIN_CASE(FITQ2_FQ2)
		FITQ2_PLAIN_CASE(FITQ2_FQ2P5)
		FITQ2_PLAIN_CASE(FITQ2_FQ3)
		FITQ2_PLAIN_CASE(FITQ2_FQ3P5)
		FITQ2_PLAIN_CASE(FITQ2_FQ4)
		FITQ2_PLAIN_CASE(FITQ2_FQ4P5)
		FITQ2_PLAIN_CASE(FITQ2_FQ5)
		FITQ2_PLAIN_CASE(FITQ2_FQ5P5)
		FITQ2_PLAIN_CASE(FITQ2_FQ6)
	default: {
		struct fitq2_plain_shape plain = {};
		plain.code = FITQ2_PLAIN_CODE;
		plain.tile_words = FITQ2_PLAIN_WORDS;
		plain.centre_x2 = FITQ2_PLAIN_CENTRE_X2;
		return plain;
	}
	}
}

/* fitq2_codes.c's coarse_word: four values, a byte each */
__device__ __forceinline__ uint32_t fitq2_coarse(uint32_t values,
						 uint32_t window, uint32_t step,
						 uint32_t quad)
{
	constexpr uint32_t first_0 = fitq2_first_constants[0],
			   first_1 = fitq2_first_constants[1],
			   first_2 = fitq2_first_constants[FITQ2_PAIR],
			   first_3 = fitq2_first_constants[FITQ2_LAST_PHASE],
			   second_0 = fitq2_second_constants[0],
			   second_1 = fitq2_second_constants[1],
			   second_2 = fitq2_second_constants[FITQ2_PAIR],
			   second_3 = fitq2_second_constants[FITQ2_LAST_PHASE];
	const uint32_t phase = step % FITQ2_PHASES,
		       a = window * (phase == 0		 ? first_0 :
				     phase == 1		 ? first_1 :
				     phase == FITQ2_PAIR ? first_2 :
							   first_3),
		       b = window * (phase == 0		 ? second_0 :
				     phase == 1		 ? second_1 :
				     phase == FITQ2_PAIR ? second_2 :
							   second_3);
	const uint32_t low_a = a & FITQ2_LOW_NIBBLES,
		       high_a = a >> FITQ2_NIBBLE & FITQ2_LOW_NIBBLES,
		       low_b = b & FITQ2_LOW_NIBBLES,
		       high_b = b >> FITQ2_NIBBLE & FITQ2_LOW_NIBBLES;
	switch (values) {
	case FITQ2_PAIRS:
		return a >> FITQ2_PAIR * quad & FITQ2_LOW_PAIRS;
	case FITQ2_TERNARY:
		return (a - (a >> 1 & FITQ2_EVEN_BITS)) >> FITQ2_PAIR * quad &
		       FITQ2_LOW_PAIRS;
	case FITQ2_NIBBLES:
		return quad == 0 ? low_a : high_a;
	case FITQ2_Q2:
		return quad == 0 ? low_a + high_a : low_b + high_b;
	case FITQ2_Q3:
		return low_a + high_a + low_b;
	default:
		return low_a + high_a + low_b + high_b;
	}
}
/* The fine bits of step t's four values as the card's order lays them (fitq2_order.h): t = 4 output + 2 half + quad.
 * Three bits are the upper two, then the lowest behind them. */
template <class words_of>
__device__ __forceinline__ uint32_t fitq2_fine(const words_of &words,
					       uint32_t bits, uint32_t fine,
					       uint32_t step)
{
	const uint32_t output = step / FITQ2_QUAD, second = output & 1u,
		       half = step >> 1 & 1u,
		       nibble = (step & 1u) * FITQ2_NIBBLE;
	if (bits == 0)
		return 0;
	if (bits == FITQ2_NIBBLE)
		return words(fine + (output >> 1) * FITQ2_QUAD +
			     (half << 1 | second)) >>
			       nibble &
		       FITQ2_LOW_NIBBLES;
	uint32_t value = 0;
	if (bits >= FITQ2_PAIR) {
		value = words(fine + output) >>
				(nibble + (half != 0 ? 0u : FITQ2_PAIR)) &
			FITQ2_LOW_PAIRS;
		fine += FITQ2_TILE;
	}
	if (bits != FITQ2_PAIR)
		value = value << 1 |
			(words(fine + (output >> 1)) >>
				 (nibble +
				  (FITQ2_NIBBLE - 1u - (second << 1 | half))) &
			 FITQ2_EVERY_BYTE);
	return value;
}
/* The values 4 quad to 4 quad + 3 of a tile, a byte each */
template <class words_of>
__device__ __forceinline__ uint32_t
fitq2_tile_quad(const struct fitq2_plain_shape &shape, const words_of &words,
		uint32_t quad)
{
	if (shape.code == FITQ2_PLAIN_CODE) {
		/* the outputs in pairs: a quad of the first, then the second's */
		const uint32_t output = quad / FITQ2_QUAD;
		return words((output >> 1) * (FITQ2_PAIR * FITQ2_QUAD) +
			     (quad % FITQ2_QUAD << 1 | (output & 1u)));
	}
	const uint32_t step = quad >> shape.quads_shift,
		       end = (step + 1u) * shape.step_bits,
		       after = end / FITQ2_WARP,
		       high = words((after == 0 ? shape.ring_words : after) -
				    1u),
		       low = words(after == shape.ring_words ? 0u : after);
	const uint32_t window = __funnelshift_l(low, high, end % FITQ2_WARP) &
				shape.state_mask;
	return shape.coarse_scale *
		       fitq2_coarse(shape.values, window, step,
				    quad & ((1u << shape.quads_shift) - 1u)) +
	       shape.fine_scale * fitq2_fine(words, shape.fine_bits,
					     shape.ring_words, step);
}

/* An operand as a product reads it: a row's codes, steps and sums at its index */
struct fitq2_operand {
	const int8_t *codes;
	const float *steps;
	const int32_t *sums;
};

/* A warp's 16 outputs of a matrix for up to FITQ2_PLAIN_ROWS operand rows: lane l the values 8 l to 8 l + 7 of every
 * tile, at output l / 2. outputs[row]: output l / 2 of the output tile, for both lanes of a pair the same. */
__device__ __forceinline__ void
fitq2_plain_outputs(const struct fitq2_matrix &matrix,
		    const unsigned char *arena,
		    const struct fitq2_operand &operand,
		    const uint32_t (&index)[FITQ2_PLAIN_ROWS], uint32_t rows,
		    uint32_t inputs, uint32_t output_tile, float floor,
		    float (&outputs)[FITQ2_PLAIN_ROWS])
{
	const struct fitq2_plain_shape shape =
		fitq2_plain_shape_of(matrix.code);
	const uint32_t lane = threadIdx.x % FITQ2_WARP,
		       blocks = inputs / FITQ2_BLOCK,
		       own_inputs = (lane & 1u) * FITQ2_LANE_QUADS;
	const uint32_t *const stored = (const uint32_t *)(arena + matrix.words);
	float units[FITQ2_PLAIN_ROWS];
	int64_t totals[FITQ2_PLAIN_ROWS];
#pragma unroll
	for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++) {
		float largest = 0.0f;
#pragma unroll 1
		for (uint32_t block = 0; row < rows && block < blocks; block++)
			largest = fmaxf(
				largest,
				operand.steps[(uint64_t)index[row] * blocks +
					      block]);
		units[row] = floor != 0.0f ? floor :
			     row < rows	   ? fitq2_unit(largest) :
					     1.0f;
		totals[row] = 0;
	}
#pragma unroll 1
	for (uint32_t block = 0; block < blocks; block++) {
		int32_t sums[FITQ2_PLAIN_ROWS] = {};
#pragma unroll 1
		for (uint32_t tile = 0; tile < FITQ2_STEP_TILES; tile++) {
			const uint32_t input_tile =
				block * FITQ2_STEP_TILES + tile;
			/* the code's kinds as values the compiler cannot
			 * know to stay: it makes no loop a kind, whose
			 * registers together do not fit */
			struct fitq2_plain_shape kinds = shape;
			asm volatile(""
				     : "+r"(kinds.code), "+r"(kinds.values),
				       "+r"(kinds.fine_bits));
			const auto ring = [&](uint32_t word) {
				return stored[fitq2_card_word(
					shape.tile_words, blocks, input_tile,
					output_tile, word)];
			};
			uint32_t weights[FITQ2_LANE_QUADS];
#pragma unroll 1
			for (uint32_t quad = 0; quad < FITQ2_LANE_QUADS; quad++)
				(quad == 0 ? weights[0] : weights[1]) =
					fitq2_tile_quad(
						kinds, ring,
						FITQ2_LANE_QUADS * lane + quad);
#pragma unroll
			for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++) {
				if (row >= rows)
					continue;
				const uint2 fed = *(
					const uint2
						*)(operand.codes +
						   (uint64_t)index[row] *
							   inputs +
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
		for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++) {
			if (row >= rows)
				continue;
			const uint64_t at =
				(uint64_t)index[row] * blocks + block;
			/* the centre's part in the even lane alone */
			totals[row] +=
				(int64_t)fitq2_quantum(operand.steps[at],
						       units[row]) *
				(FITQ2_TWICE * (int64_t)sums[row] -
				 ((lane & 1u) == 0 ? (int64_t)shape.centre_x2 *
							     operand.sums[at] :
						     0));
		}
	}
	const float row_scale =
		((const float *)(arena +
				 matrix.row_scales))[output_tile * FITQ2_TILE +
						     lane / FITQ2_TWICE];
#pragma unroll
	for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++)
		outputs[row] = fitq2_wide_output(
			totals[row] + (int64_t)__shfl_xor_sync(
					      FITQ2_WARP_LANES,
					      (long long)totals[row], 1),
			units[row], row_scale);
}

#ifndef FITQ2_MOE_PARTS_ALONE
/* The block's 128 outputs (block blockIdx.x of the pass) of up to FITQ2_PLAIN_ROWS rows of a tile */
extern "C" __global__ void __launch_bounds__(FITQ2_PLAIN_THREADS, 1)
	fitq2_moe_products(struct fitq2_moe_record record, unsigned char *arena)
{
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	const uint32_t groups = gridDim.y / record.tile_count,
		       tile_index = blockIdx.y / groups,
		       first_row = blockIdx.y % groups * FITQ2_PLAIN_ROWS;
	if (tile_index >= record.tile_count)
		return;
	const struct wide_expert_tile tile = w.tiles[tile_index];
	if (first_row >= tile.pair_count)
		return;
	const uint32_t rows = min(tile.pair_count - first_row,
				  (uint32_t)FITQ2_PLAIN_ROWS),
		       first_place = tile.first_pair + first_row,
		       lane = threadIdx.x % FITQ2_WARP,
		       warp = threadIdx.x / FITQ2_WARP;
	const bool is_down = record.pass == FITQ2_MOE_DOWN,
		   is_even = (lane & 1u) == 0;
	const uint32_t inputs = is_down ? record.intermediate :
					  FITQ2_MOE_HIDDEN,
		       matrix_outputs = is_down ? FITQ2_MOE_HIDDEN :
						  record.intermediate,
		       output_tile = blockIdx.x * FITQ2_PLAIN_WARPS + warp;
	uint32_t index[FITQ2_PLAIN_ROWS];
#pragma unroll
	for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++)
		index[row] = row >= rows ? 0u :
			     is_down	 ? first_place + row :
					   w.places[first_place + row].row;
	const struct fitq2_operand operand =
		is_down ? fitq2_operand{ w.place_codes, w.place_steps,
					 w.place_sums } :
			  fitq2_operand{ w.row_codes, w.row_steps, w.row_sums };
	__shared__ float values[FITQ2_MOE_PROJECTIONS][FITQ2_PLAIN_ROWS]
			       [FITQ2_BLOCK];
#pragma unroll 1
	for (uint32_t projection = 0;
	     projection < (is_down ? 1u : FITQ2_MOE_PROJECTIONS);
	     projection++) {
		float outputs[FITQ2_PLAIN_ROWS];
		fitq2_plain_outputs(
			fitq2_matrix_of(is_down		? tile.down_offset :
					projection == 0 ? tile.gate_offset :
							  tile.up_offset,
					inputs, matrix_outputs),
			arena, operand, index, rows, inputs, output_tile,
			is_down ? 0.0f : record.step_floor, outputs);
#pragma unroll
		for (uint32_t row = 0; row < FITQ2_PLAIN_ROWS; row++)
			if (row < rows && is_even && is_down)
				w.down_outputs[(uint64_t)(first_place + row) *
						       FITQ2_MOE_HIDDEN +
					       output_tile * FITQ2_TILE +
					       lane / FITQ2_TWICE] =
					outputs[row];
			else if (row < rows && is_even)
				values[projection][row]
				      [warp * FITQ2_TILE + lane / FITQ2_TWICE] =
					      outputs[row];
	}
	__syncthreads();
	/* a warp a row */
	if (is_down || warp >= rows)
		return;
	float gate[FITQ2_LANE_VALUES], up[FITQ2_LANE_VALUES];
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++) {
		gate[at] = values[0][warp][FITQ2_LANE_VALUES * lane + at];
		up[at] = values[1][warp][FITQ2_LANE_VALUES * lane + at];
	}
	fitq2_place_block(record, w, arena, w.places[first_place + warp],
			  first_place + warp, blockIdx.x, gate, up);
}
#endif

/* ---- 3. the rows' sums ---- */

#define FITQ2_COMBINE_THREADS 128u

/* A lane's four sums of the rows from value `first` on, in their place: as they are, or added to the shared expert's */
__device__ __forceinline__ void
fitq2_row_put(const struct fitq2_moe_record &record, unsigned char *arena,
	      uint64_t first, const float (&sums)[FITQ2_LANE_VALUES])
{
	const uint64_t at = first / FITQ2_LANE_VALUES;
	if (record.shared_sum == 0) {
		((float4 *)(arena + record.output_offset))[at] = {
			sums[FITQ2_X], sums[FITQ2_Y], sums[FITQ2_Z],
			sums[FITQ2_W]
		};
		return;
	}
	ushort4 *const shared = (ushort4 *)(arena + record.shared_offset) + at;
	const ushort4 held = *shared;
	const auto added = [](float sum, uint16_t stored) {
		return (uint16_t)linear_bfloat16_bits(
			sum + linear_bfloat16_value(stored));
	};
	*shared = { added(sums[FITQ2_X], held.x), added(sums[FITQ2_Y], held.y),
		    added(sums[FITQ2_Z], held.z),
		    added(sums[FITQ2_W], held.w) };
}

#ifndef FITQ2_MOE_PARTS_ALONE
extern "C" __global__ void __launch_bounds__(FITQ2_COMBINE_THREADS)
	fitq2_moe_combine(struct fitq2_moe_record record, unsigned char *arena)
{
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	const uint32_t blocks = FITQ2_MOE_HIDDEN / FITQ2_BLOCK,
		       lane = threadIdx.x % FITQ2_WARP,
		       task = blockIdx.x * (blockDim.x / FITQ2_WARP) +
			      threadIdx.x / FITQ2_WARP,
		       row = task / blocks,
		       first = task % blocks * FITQ2_BLOCK +
			       lane * FITQ2_LANE_VALUES;
	if (row >= record.row_count)
		return;
	float sums[FITQ2_LANE_VALUES] = {};
#pragma unroll 1
	for (uint32_t slot = 0; slot < FITQ2_MOE_ROUTES; slot++) {
		const struct fitq2_route route =
			w.routes[row * FITQ2_MOE_ROUTES + slot];
		if (route.place == FITQ2_MOE_NO_PLACE)
			continue;
		const float4 stored = ((const float4 *)w.down_outputs)
			[((uint64_t)route.place * FITQ2_MOE_HIDDEN + first) /
			 FITQ2_LANE_VALUES];
		float values[FITQ2_LANE_VALUES] = { stored.x, stored.y,
						    stored.z, stored.w };
		fitq2_route_add(route, arena, first, values, sums);
	}
	fitq2_row_put(record, arena, (uint64_t)row * FITQ2_MOE_HIDDEN + first,
		      sums);
}
#endif

#endif
