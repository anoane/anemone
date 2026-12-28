/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_rows.cuh: a step's routed experts, up to eight rows, in two passes. Gate and up take five stretches
 * of eight input blocks; the stretch that comes last closes the output and makes the activation. Down takes a whole
 * output block per job; the slot that comes last combines the row's six stored outputs in slot order.
 *
 * Contract:
 *   - A pass has a launch a group of codes: those below five bits, whose sums stay inside int32, the quarter codes
 *     apart in blocks that have no registers for them beside the others; and the wider ones, whose sums are int64.
 *     Each takes its codes' jobs; a layer has the launches its codes need, in any order in a pass.
 *   - A block takes one job, no wait between blocks: any number of them may be resident.
 *   - A warp has one cell on its way into its own shared buffer and the one before in registers; where it has one cell
 *     in all, or sums of int64, it reads by halves. The card's memory is kept busy by many small blocks, which the
 *     launch bounds hold the compiler to.
 *   - The rows of a job run one behind the other and read its words again: few jobs of a step have two, and sums a
 *     row would cost half the blocks.
 *   - For class 80 alone: the blocks a multiprocessor are its registers' and shared memory's. Class 120 has a step of
 *     its own (kernel_fitq2_pro.cuh).
 */
#ifndef KERNEL_FITQ2_ROWS_CUH
#define KERNEL_FITQ2_ROWS_CUH

#include <cuda/atomic>
#include "engine/library/fitq2/fitq2_step_records.h"
#include "engine/library/fitq2/kernel_fitq2_ring.cuh"

#define FITQ2_ROWS_ARCHITECTURE 800
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == FITQ2_ROWS_ARCHITECTURE

#define FITQ2_STEP_INPUTS (FITQ2_MOE_HIDDEN / FITQ2_BLOCK)
#define FITQ2_ROWS_WARPS_SIDE (FITQ2_ROWS_GATE_WARPS / FITQ2_MOE_PROJECTIONS)
#define FITQ2_ROWS_STRETCH (FITQ2_STEP_INPUTS / FITQ2_ROWS_SPLITS)
#define FITQ2_ROWS_GATE_THREADS (FITQ2_ROWS_GATE_WARPS * FITQ2_WARP)
#define FITQ2_ROWS_GATE_CELLS (FITQ2_ROWS_STRETCH / FITQ2_ROWS_WARPS_SIDE)
#define FITQ2_ROWS_DOWN_THREADS (FITQ2_ROWS_DOWN_WARPS * FITQ2_WARP)
#define FITQ2_ROWS_DOWN_CELLS \
	(FITQ2_STEP_MOST_INNER_BLOCKS / FITQ2_ROWS_DOWN_WARPS)
#define FITQ2_ROWS_SHORT_THREADS (FITQ2_ROWS_SHORT_WARPS * FITQ2_WARP)
/* blocks a multiprocessor; the checks of a checking build have registers of their own */
#define FITQ2_ROWS_GATE_RESIDENT (CHECKING_HOOKS_ENABLED ? 3u : 4u)
#define FITQ2_ROWS_WIDE_GATE_RESIDENT 3u
#define FITQ2_ROWS_DOWN_RESIDENT 2u
#define FITQ2_ROWS_SHORT_RESIDENT 4u
#define FITQ2_ROWS_DIGIT_SHORT_RESIDENT 3u
#define FITQ2_ROWS_WIDE_SHORT_RESIDENT 2u
#define FITQ2_ROWS_HALF_TILE (FITQ2_TILE / FITQ2_TWICE)
#define FITQ2_ROWS_RUN 4u /* of a cell's eight pairs of outputs */
#define FITQ2_ROWS_COPY_LIMIT 16u /* copies a group */

struct __align__(FITQ2_RING_LANE_BYTES) fitq2_rows_operand {
	uint32_t codes[FITQ2_WARP];
	float step;
	int32_t sum;
};

/* The workspace starts with one operand a place and block. The ordinary row codes alone pay for
 * the padding. The down outputs stay where the seam put them. */
struct fitq2_rows_scratch {
	uint32_t gates[FITQ2_ROWS_MOST * FITQ2_MOE_ROUTES *
		       FITQ2_STEP_MOST_INNER_BLOCKS];
	uint32_t arrivals[FITQ2_ROWS_MOST * FITQ2_STEP_INPUTS];
	uint32_t live[FITQ2_ROWS_MOST];
	uint4 partial[FITQ2_ROWS_MOST * FITQ2_MOE_ROUTES *
		      FITQ2_STEP_MOST_INNER_BLOCKS * FITQ2_ROWS_SPLITS *
		      FITQ2_MOE_PROJECTIONS * FITQ2_WARP * FITQ2_TWICE];
};

static_assert(sizeof(struct fitq2_rows_scratch) <= FITQ2_MOE_SCRATCH_PLACES *
							   FITQ2_MOE_HIDDEN *
							   sizeof(int64_t),
	      "the seam has room for the five partials");
static_assert((sizeof(struct fitq2_rows_operand) - FITQ2_BLOCK) *
			      FITQ2_MOE_ROUTES * FITQ2_STEP_MOST_INNER_BLOCKS <=
		      FITQ2_MOE_HIDDEN,
	      "a row's codes cover the extra fields");
static_assert(FITQ2_ROWS_STRETCH % FITQ2_ROWS_WARPS_SIDE == 0 &&
		      FITQ2_STEP_MOST_INNER_BLOCKS % FITQ2_ROWS_DOWN_WARPS == 0,
	      "equal runs");

/* A code's tile and how its sums are kept: a lane's four outputs, exact */
template <uint32_t code> struct fitq2_rows_code {
	static constexpr uint32_t words =
		code == FITQ2_PLAIN_CODE ? FITQ2_PLAIN_WORDS :
					   fitq2_code_shapes[code].tile_words;
	static constexpr uint32_t chunks = FITQ2_HALF_CHUNKS(words),
				  bytes = chunks * FITQ2_RING_CHUNK_BYTES;
	static constexpr uint32_t cell_bytes =
		words / FITQ2_HALVES * FITQ2_RING_CHUNK_BYTES;
	static_assert(words % FITQ2_HALVES == 0, "whole chunks a cell");
};
/* uint32: wraps on the way, exact at its end; int64 */
template <typename whole> struct __align__(sizeof(uint4)) fitq2_rows_sums {
	whole of[FITQ2_LANE_VALUES];
};
template <bool is_wide> struct fitq2_rows_whole {
	using type = uint32_t;
};
template <> struct fitq2_rows_whole<true> {
	using type = int64_t;
};
template <typename whole>
__device__ __forceinline__ void
fitq2_rows_add(struct fitq2_rows_sums<whole> &sum,
	       const struct fitq2_rows_sums<whole> &term)
{
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		sum.of[at] += term.of[at];
}

/* One thread publishes the block's writes after a barrier, or the warp's after syncwarp.
 * Acquire the preceding publications and pass them to the lane's peers before reading. */
__device__ __forceinline__ bool fitq2_rows_last(uint32_t *count,
						uint32_t expected)
{
	uint32_t last = 0;
	if (threadIdx.x % FITQ2_WARP == 0) {
		cuda::atomic_ref<uint32_t, cuda::thread_scope_device> value(
			*count);
		last = value.fetch_add(1u, cuda::memory_order_acq_rel) ==
		       expected - 1u;
		if (last)
			value.store(0, cuda::memory_order_relaxed);
	}
	__syncwarp();
	return __shfl_sync(FITQ2_WARP_LANES, last, 0) != 0;
}

/* Half `half` of a cell on its way into `local`: the chunks its words lie in, a group */
template <uint32_t code>
__device__ __forceinline__ void fitq2_rows_read(unsigned char *local,
						const unsigned char *matrix,
						uint32_t cell, uint32_t half)
{
	using form = fitq2_rows_code<code>;
	const uint32_t offset =
		threadIdx.x % FITQ2_WARP * FITQ2_RING_LANE_BYTES;
	fitq2_copies<form::chunks>(
		(uint32_t)__cvta_generic_to_shared(local) + offset,
		matrix +
			((uint64_t)cell * form::words / FITQ2_HALVES +
			 half * form::words / FITQ2_LANE_WORDS) *
				FITQ2_RING_CHUNK_BYTES +
			offset);
	asm volatile("cp.async.commit_group;" ::: "memory");
}
/* A lane's words of a half, from its warp's shared buffer; first: the half's first word there */
template <uint32_t code>
__device__ __forceinline__ void
fitq2_rows_hold(const unsigned char *local, uint32_t first,
		uint32_t (&fields)[fitq2_rows_code<code>::words])
{
	using form = fitq2_rows_code<code>;
	const uint32_t skipped = first % FITQ2_LANE_WORDS;
#pragma unroll
	for (uint32_t chunk = 0; chunk < form::chunks; chunk++) {
		const uint4 vector = ((
			const uint4 *)local)[(first / FITQ2_LANE_WORDS + chunk) *
						     FITQ2_WARP +
					     threadIdx.x % FITQ2_WARP];
		const uint32_t held[] = { vector.x, vector.y, vector.z,
					  vector.w };
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_WORDS; at++) {
			const uint32_t word = chunk * FITQ2_LANE_WORDS + at;
			if (word >= skipped && word - skipped < form::words)
				fields[word - skipped] = held[at];
		}
	}
}
/* A whole cell on its way into `local`, in groups of at most sixteen copies */
template <uint32_t code>
__device__ __forceinline__ void
fitq2_rows_read_cell(unsigned char *local, const unsigned char *matrix,
		     uint32_t cell)
{
	constexpr uint32_t bytes = fitq2_rows_code<code>::cell_bytes,
			   chunks = bytes / FITQ2_RING_CHUNK_BYTES,
			   first = chunks > FITQ2_ROWS_COPY_LIMIT ?
					   FITQ2_ROWS_COPY_LIMIT :
					   chunks;
	const uint32_t offset =
		threadIdx.x % FITQ2_WARP * FITQ2_RING_LANE_BYTES;
	const unsigned char *source = matrix + (uint64_t)cell * bytes + offset;
	const uint32_t target =
		(uint32_t)__cvta_generic_to_shared(local) + offset;
	fitq2_copies<first>(target, source);
	asm volatile("cp.async.commit_group;" ::: "memory");
	if constexpr (chunks > first) {
		constexpr uint32_t next = first * FITQ2_RING_CHUNK_BYTES;
		fitq2_copies<chunks - first>(target + next, source + next);
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
}

__device__ __forceinline__ void
fitq2_rows_encode(struct fitq2_rows_operand &operand,
		  float (&values)[FITQ2_LANE_VALUES], float floor)
{
	fitq2_warp_transform(values);
	float peak = 0.0f;
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		peak = fmaxf(peak, fabsf(values[at]));
	peak = __uint_as_float(
		__reduce_max_sync(FITQ2_WARP_LANES, __float_as_uint(peak)));
	const float step = fitq2_step(peak, floor);
	const float inverse = 1.0f / step;
	uint32_t word = 0;
	int32_t sum = 0;
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++) {
		const int32_t code = fitq2_code_of_value(values[at], inverse);
		word |= ((uint32_t)code & UINT8_MAX) << (FITQ2_BYTE_BITS * at);
		sum += code;
	}
	const uint32_t lane = threadIdx.x % FITQ2_WARP;
	operand.codes[lane] = word;
	sum = __reduce_add_sync(FITQ2_WARP_LANES, sum);
	if (lane == 0) {
		operand.step = step;
		operand.sum = sum;
	}
}

/* The row's blocks of a stretch into the block's shared operand */
__device__ __forceinline__ void
fitq2_rows_input(const struct fitq2_moe_record &call,
		 const unsigned char *arena, uint32_t row, uint32_t first,
		 struct fitq2_rows_operand *operand)
{
	const uint32_t warp = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP;
#pragma unroll
	for (uint32_t index = 0; index < FITQ2_ROWS_STRETCH;
	     index += FITQ2_ROWS_GATE_WARPS) {
		const uint32_t block = index + warp;
		const uint32_t at = (first + block) * FITQ2_BLOCK +
				    lane * FITQ2_LANE_VALUES;
		const ushort4 raw = ((const ushort4 *)(arena +
						       call.hidden_offset))
			[(row * FITQ2_MOE_HIDDEN + at) / FITQ2_LANE_VALUES];
		const uint16_t fields[] = { raw.x, raw.y, raw.z, raw.w };
		uint32_t signs[FITQ2_LANE_VALUES];
		fitq2_lane_signs(arena + call.input_signs_offset, at, signs);
		float values[FITQ2_LANE_VALUES];
#pragma unroll
		for (uint32_t item = 0; item < FITQ2_LANE_VALUES; item++)
			values[item] = fitq2_signed(
				linear_bfloat16_value(fields[item]),
				signs[item]);
		fitq2_rows_encode(operand[block], values, call.step_floor);
	}
}

/* The lane's column of the second factor for half `half` of a cell. Low digits, high digits biased by eight and ones
 * reconstruct the signed byte. A half's 64 inputs lie in four of the eight columns, the other four are zero: the first
 * or the last four, or, `by_digit`, the even ones for both halves, so that a lane's even sums always count the same
 * digit and its odd ones nothing. */
template <bool by_digit>
__device__ __forceinline__ struct fitq2_fed_columns
fitq2_rows_feed(const struct fitq2_rows_operand &input, uint32_t half)
{
	const uint32_t lane = threadIdx.x % FITQ2_WARP,
		       group = lane / FITQ2_FED,
		       column = by_digit ? group / FITQ2_TWICE :
					   group % FITQ2_FED,
		       own_half = by_digit ? half : group / FITQ2_FED;
	const bool is_fed = by_digit ? group % FITQ2_TWICE == 0 &&
					       column != FITQ2_NO_COLUMN :
				       half == own_half;
	const uint4 packed =
		((const uint4 *)
			 input.codes)[own_half * FITQ2_FED + lane % FITQ2_FED];
	const uint32_t values[] = { packed.x, packed.y, packed.z, packed.w };
	const uint32_t shift = column == FITQ2_HIGH_DIGITS ? FITQ2_NIBBLE : 0u;
	const uint32_t flip =
		column == FITQ2_HIGH_DIGITS ? FITQ2_BYTES_OF_EIGHT : 0u;
	struct fitq2_fed_columns fed;
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_FED; at++) {
		const uint32_t digit = column == FITQ2_ONES ?
					       FITQ2_BYTES_OF_ONE :
					       ((values[at] >> shift) ^ flip) &
						       FITQ2_LOWS;
		fed.twice[at] = is_fed ? digit * FITQ2_BOTH_NIBBLES : 0u;
	}
	fed.once[FITQ2_WORDS_01] =
		fitq2_nibbles_of(fed.twice[FITQ2_X], fed.twice[FITQ2_Y]);
	fed.once[FITQ2_WORDS_23] =
		fitq2_nibbles_of(fed.twice[FITQ2_Z], fed.twice[FITQ2_W]);
	fed.once[FITQ2_WORDS_02] =
		fitq2_nibbles_of(fed.twice[FITQ2_X], fed.twice[FITQ2_Z]);
	fed.once[FITQ2_WORDS_13] =
		fitq2_nibbles_of(fed.twice[FITQ2_Y], fed.twice[FITQ2_W]);
	return fed;
}
/* The products of `count` pairs of a half, times their factors into the lane's sums of a cell's sixteen outputs: a
 * pair's four sums live only between them */
template <uint32_t code, uint32_t count>
__device__ __forceinline__ void
fitq2_rows_pairs(const uint32_t (&fields)[fitq2_rows_code<code>::words],
		 const struct fitq2_fed_columns &fed, uint32_t first,
		 uint32_t even, uint32_t odd, uint32_t (&whole)[FITQ2_TILE])
{
#pragma unroll
	for (uint32_t pair = first; pair < first + count; pair++) {
		uint32_t sums[FITQ2_FACTORS];
		fitq2_pair_products<code, true>(sums, fields, pair, fed);
		whole[pair * FITQ2_PAIR_ROWS] +=
			sums[FITQ2_X] * even + sums[FITQ2_Y] * odd;
		whole[pair * FITQ2_PAIR_ROWS + 1u] +=
			sums[FITQ2_Z] * even + sums[FITQ2_W] * odd;
	}
}
/* What a lane's even and odd sums count, twice: its two columns are low and high digits, or the ones and nothing. By
 * digit a four of lanes has low digits, high digits, ones and nothing in the even sums */
template <bool by_digit>
__device__ __forceinline__ void fitq2_rows_factors(uint32_t &even,
						   uint32_t &odd)
{
	if constexpr (by_digit) {
		const uint32_t digit = threadIdx.x % FITQ2_FED;
		even = digit == FITQ2_LOW_DIGITS  ? FITQ2_TWICE :
		       digit == FITQ2_HIGH_DIGITS ? FITQ2_TWICE * FITQ2_DIGIT :
		       digit == FITQ2_ONES ? 0u - FITQ2_TWICE * FITQ2_OFFSET :
					     0u;
		odd = 0;
		return;
	}
	const bool has_digits = (threadIdx.x & 1u) == 0;
	even = has_digits ? FITQ2_TWICE : 0u - FITQ2_TWICE * FITQ2_OFFSET;
	odd = has_digits ? FITQ2_TWICE * FITQ2_DIGIT : 0u;
}

/* A half's products of a wide code: the signed bytes in every column. The lanes of a warp's eight fours keep two
 * pairs' sums each. A half's term is at most 256 x 127 x 128 x 256, inside int32; the first half's has the block's
 * bias. */
template <uint32_t code>
__device__ __forceinline__ void
fitq2_rows_wide_half(const unsigned char *local,
		     const struct fitq2_rows_operand &input, uint32_t half,
		     uint32_t quantum, struct fitq2_rows_sums<int64_t> &sums)
{
	const struct fitq2_plain_shape shape = fitq2_plain_shape_of(code);
	const uint32_t lane = threadIdx.x % FITQ2_FED;
	const uint4 packed =
		((const uint4 *)input.codes)[half * FITQ2_FED + lane];
	const uint32_t values[] = { packed.x, packed.y, packed.z, packed.w };
	uint32_t held[FITQ2_LANE_VALUES] = {};
	uint32_t fields[fitq2_rows_code<code>::words];
	__syncwarp();
	fitq2_rows_hold<code>(local, 0, fields);
#pragma unroll
	for (uint32_t pair = 0; pair < FITQ2_ROW_PAIRS; pair++) {
		uint32_t products[FITQ2_FACTORS] = {};
#pragma unroll
		for (uint32_t side = 0; side < FITQ2_HALVES; side++) {
			uint32_t weights[FITQ2_FACTORS];
#pragma unroll
			for (uint32_t at = 0; at < FITQ2_FACTORS; at++)
				weights[at] = fitq2_tile_quad(
					shape,
					[&](uint32_t word) {
						return fields[word];
					},
					(pair * FITQ2_PAIR_ROWS +
					 at % FITQ2_PAIR_ROWS) *
							FITQ2_QUAD +
						side * FITQ2_TWICE +
						at / FITQ2_PAIR_ROWS);
			asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
			    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			    : "+r"(products[FITQ2_X]), "+r"(products[FITQ2_Y]),
			      "+r"(products[FITQ2_Z]), "+r"(products[FITQ2_W])
			    : "r"(weights[FITQ2_X]), "r"(weights[FITQ2_Y]),
			      "r"(weights[FITQ2_Z]), "r"(weights[FITQ2_W]),
			      "r"(values[side * FITQ2_TWICE]),
			      "r"(values[side * FITQ2_TWICE + 1u]));
		}
		if (lane == pair / FITQ2_PAIR_ROWS) {
			const uint32_t at =
				pair % FITQ2_PAIR_ROWS * FITQ2_PAIR_ROWS;
			held[at] = products[FITQ2_X];
			held[at + 1u] = products[FITQ2_Z];
		}
	}
	const uint32_t bias =
		half == 0 ? (uint32_t)input.sum * (uint32_t)shape.centre_x2 :
			    0u;
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		sums.of[at] +=
			(int32_t)((FITQ2_TWICE * held[at] - bias) * quantum);
}

__device__ __forceinline__ float
fitq2_rows_unit(const struct fitq2_rows_operand *operand, uint32_t blocks)
{
	const uint32_t lane = threadIdx.x % FITQ2_WARP;
	const uint32_t peak =
		lane < blocks ? __float_as_uint(operand[lane].step) : 0;
	return fitq2_unit(
		__uint_as_float(__reduce_max_sync(FITQ2_WARP_LANES, peak)));
}

/* The lane's sums of sixteen outputs, half of them met with its neighbour's */
__device__ __forceinline__ void
fitq2_rows_fold(uint32_t (&whole)[FITQ2_TILE],
		uint32_t (&halved)[FITQ2_ROWS_HALF_TILE])
{
	uint32_t met[FITQ2_ROWS_HALF_TILE];
	fitq2_lanes_meet<FITQ2_PAIR, FITQ2_ROWS_HALF_TILE>(whole, met);
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_ROWS_HALF_TILE; at++)
		halved[at] += met[at];
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_TILE; at++)
		whole[at] = 0;
}
/* The lane's four sums from its share of the eight outputs' ones */
template <uint32_t code>
__device__ __forceinline__ struct fitq2_rows_sums<uint32_t>
fitq2_rows_close(const uint32_t (&halved)[FITQ2_ROWS_HALF_TILE], uint32_t bias)
{
	using ring = fitq2_ring_code<code>;
	struct fitq2_rows_sums<uint32_t> sums;
	fitq2_lanes_meet<1u, FITQ2_LANE_VALUES>(halved, sums.of);
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		sums.of[at] = (uint32_t)((int32_t)sums.of[at] >>
					 (ring::is_raised ? FITQ2_RAISED_SHIFT :
							    0u)) -
			      bias * (uint32_t)ring::shape.centre_x2;
	return sums;
}

/* The calling warp's cells of a product, added up: sum_b quantum_b (2 S_b - centre_x2 T_b) of its values
 * 4 lane to 4 lane + 3. Here a narrow code's, several cells a warp: four of a projection in gate and up, three of a
 * whole matrix's down. The next cell's read starts as soon as the buffer's words are in registers, or used. */
template <uint32_t code, bool down, bool by_digit>
__device__ __forceinline__ struct fitq2_rows_sums<uint32_t>
fitq2_rows_long_run(const struct fitq2_moe_record &call,
		    const unsigned char *arena, const unsigned char *source,
		    unsigned char *buffer, struct fitq2_rows_operand *operand,
		    uint32_t row, uint32_t part, uint32_t stretch)
{
	constexpr uint32_t words = fitq2_rows_code<code>::words;
	/* a half's pairs at once, folded behind the last cell; the pairs of a tile of broken vectors in runs, folded a
	 * cell: a block of four has no registers for more */
	constexpr bool is_broken = words % FITQ2_LANE_WORDS != 0;
	constexpr uint32_t run = is_broken ? FITQ2_ROWS_RUN : FITQ2_ROW_PAIRS;
	const uint32_t warp = threadIdx.x / FITQ2_WARP;
	const uint32_t inner = call.intermediate / FITQ2_BLOCK;
	const uint32_t blocks = down ? inner : FITQ2_STEP_INPUTS;
	const uint32_t count = down ? inner : FITQ2_ROWS_STRETCH;
	const uint32_t stride = down ? blockDim.x / FITQ2_WARP :
				       FITQ2_ROWS_WARPS_SIDE;
	const uint32_t first = down ? 0u : stretch * FITQ2_ROWS_STRETCH;
	const uint32_t start = down ? warp : warp % FITQ2_ROWS_WARPS_SIDE;
	unsigned char *local =
		buffer + warp * fitq2_rows_code<code>::cell_bytes;
	fitq2_rows_read_cell<code>(local, source,
				   part * blocks + first + start);
	if constexpr (!down) {
		fitq2_rows_input(call, arena, row, first, operand);
		__syncthreads();
	}
	const float unit = down ? fitq2_rows_unit(operand, inner) :
				  call.step_floor;
	uint32_t even_factor, odd_factor;
	fitq2_rows_factors<by_digit>(even_factor, odd_factor);
	uint32_t halved[FITQ2_ROWS_HALF_TILE] = {};
	uint32_t whole[FITQ2_TILE] = {}, bias = 0;
#pragma unroll 1
	for (uint32_t offset = start; offset < count; offset += stride) {
		asm volatile("cp.async.wait_group 0;" ::: "memory");
		__syncwarp();
		const uint32_t quantum =
			(uint32_t)fitq2_quantum(operand[offset].step, unit);
		const uint32_t even = quantum * even_factor,
			       odd = quantum * odd_factor;
		bias += quantum * (uint32_t)operand[offset].sum;
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_HALVES * FITQ2_ROW_PAIRS;
		     at += run) {
			const uint32_t half = at / FITQ2_ROW_PAIRS;
			uint32_t fields[words];
			fitq2_rows_hold<code>(local, half * words, fields);
			if (at + run == FITQ2_HALVES * FITQ2_ROW_PAIRS &&
			    offset + stride < count) {
				__syncwarp();
				fitq2_rows_read_cell<code>(
					local, source,
					part * blocks + first + offset +
						stride);
			}
			fitq2_rows_pairs<code, run>(
				fields,
				fitq2_rows_feed<by_digit>(operand[offset],
							  half),
				at % FITQ2_ROW_PAIRS, even, odd, whole);
		}
		if constexpr (is_broken)
			fitq2_rows_fold(whole, halved);
	}
	if constexpr (!is_broken)
		fitq2_rows_fold(whole, halved);
	return fitq2_rows_close<code>(halved, bias);
}

/* The same of a narrow code with one cell a warp: a slice's down. Pairs in runs, whose words are read when the run
 * before has used its own: all eight pairs' at once cost more registers than a block of four has. */
template <uint32_t code, bool by_digit>
__device__ __forceinline__ struct fitq2_rows_sums<uint32_t>
fitq2_rows_short_run(const struct fitq2_moe_record &call,
		     const unsigned char *source, unsigned char *buffer,
		     const struct fitq2_rows_operand *operand, uint32_t part)
{
	using form = fitq2_rows_code<code>;
	const uint32_t warp = threadIdx.x / FITQ2_WARP,
		       inner = call.intermediate / FITQ2_BLOCK;
	unsigned char *local = buffer + warp * FITQ2_HALVES * form::bytes;
#pragma unroll
	for (uint32_t half = 0; half < FITQ2_HALVES; half++)
		fitq2_rows_read<code>(local + half * form::bytes, source,
				      part * inner + warp, half);
	const uint32_t quantum = (uint32_t)fitq2_quantum(
		operand[warp].step, fitq2_rows_unit(operand, inner));
	uint32_t halved[FITQ2_ROWS_HALF_TILE] = {};
	uint32_t even, odd, whole[FITQ2_TILE] = {};
	fitq2_rows_factors<by_digit>(even, odd);
	even *= quantum;
	odd *= quantum;
#pragma unroll
	for (uint32_t half = 0; half < FITQ2_HALVES; half++) {
		if (half == 0)
			asm volatile("cp.async.wait_group 1;" ::: "memory");
		else
			asm volatile("cp.async.wait_group 0;" ::: "memory");
		const struct fitq2_fed_columns fed =
			fitq2_rows_feed<by_digit>(operand[warp], half);
#pragma unroll
		for (uint32_t first = 0; first < FITQ2_ROW_PAIRS;
		     first += FITQ2_ROWS_RUN) {
			uint32_t fields[form::words];
			__syncwarp();
			fitq2_rows_hold<code>(
				local + half * form::bytes,
				half * form::words % FITQ2_LANE_WORDS, fields);
			fitq2_rows_pairs<code, FITQ2_ROWS_RUN>(
				fields, fed, first, even, odd, whole);
		}
	}
	fitq2_rows_fold(whole, halved);
	return fitq2_rows_close<code>(halved,
				      quantum * (uint32_t)operand[warp].sum);
}

/* The same of a wide code: half a cell on its way, the one before in registers */
template <uint32_t code, bool down, uint32_t cells>
__device__ __forceinline__ struct fitq2_rows_sums<int64_t>
fitq2_rows_wide_run(const struct fitq2_moe_record &call,
		    const unsigned char *arena, const unsigned char *source,
		    unsigned char *buffer, struct fitq2_rows_operand *operand,
		    uint32_t row, uint32_t part, uint32_t stretch)
{
	const uint32_t warp = threadIdx.x / FITQ2_WARP;
	const uint32_t inner = call.intermediate / FITQ2_BLOCK;
	const uint32_t blocks = down ? inner : FITQ2_STEP_INPUTS;
	constexpr uint32_t stride = down ? FITQ2_ROWS_DOWN_WARPS :
					   FITQ2_ROWS_WARPS_SIDE;
	const uint32_t first = down ? 0u : stretch * FITQ2_ROWS_STRETCH;
	const uint32_t start = down ? warp : warp % FITQ2_ROWS_WARPS_SIDE;
	unsigned char *local = buffer + warp * fitq2_rows_code<code>::bytes;
	const uint32_t cell_of_first = part * blocks + first + start;
	fitq2_rows_read<code>(local, source, cell_of_first, 0);
	if constexpr (!down) {
		fitq2_rows_input(call, arena, row, first, operand);
		__syncthreads();
	}
	const float unit = down ? fitq2_rows_unit(operand, inner) :
				  call.step_floor;
	struct fitq2_rows_sums<int64_t> sums = {};
#pragma unroll 1
	for (uint32_t cell = 0; cell < cells; cell++) {
		const struct fitq2_rows_operand &input =
			operand[start + cell * stride];
		const uint32_t quantum =
			(uint32_t)fitq2_quantum(input.step, unit);
#pragma unroll
		for (uint32_t half = 0; half < FITQ2_HALVES; half++) {
			asm volatile("cp.async.wait_group 0;" ::: "memory");
			fitq2_rows_wide_half<code>(local, input, half, quantum,
						   sums);
			__syncwarp();
			const uint32_t next = cell + half;
			if (next < cells)
				fitq2_rows_read<code>(local, source,
						      cell_of_first +
							      next * stride,
						      half ^ 1u);
		}
	}
	return sums;
}

/* Gate and up share a code. Down may have another. All warps of a block take the same case, one of the launch's
 * `codes`. */
template <uint32_t codes, bool down, uint32_t cells, bool by_digit>
__device__ __forceinline__ auto
fitq2_rows_run(uint32_t code, const struct fitq2_moe_record &call,
	       const unsigned char *arena, const unsigned char *source,
	       unsigned char *buffer, struct fitq2_rows_operand *operand,
	       uint32_t row, uint32_t part, uint32_t stretch)
{
	constexpr bool is_wide = (codes & FITQ2_ROWS_WIDE_CODES) != 0;
#define FITQ2_ROWS_CASE(which)                                             \
	case which:                                                        \
		if constexpr ((codes >> which & 1u) == 0)                  \
			break;                                             \
		else if constexpr (is_wide)                                \
			return fitq2_rows_wide_run<which, down, cells>(    \
				call, arena, source, buffer, operand, row, \
				part, stretch);                            \
		else if constexpr (cells == 1u)                            \
			return fitq2_rows_short_run<which, by_digit>(      \
				call, source, buffer, operand, part);      \
		else                                                       \
			return fitq2_rows_long_run<which, down, by_digit>( \
				call, arena, source, buffer, operand, row, \
				part, stretch)
	switch (code) {
		FITQ2_ROWS_CASE(FITQ2_FQ0P5);
		FITQ2_ROWS_CASE(FITQ2_FQ0P75);
		FITQ2_ROWS_CASE(FITQ2_FQ1);
		FITQ2_ROWS_CASE(FITQ2_FQ1P25);
		FITQ2_ROWS_CASE(FITQ2_FQ1P5);
		FITQ2_ROWS_CASE(FITQ2_FQ1P75);
		FITQ2_ROWS_CASE(FITQ2_FQ2);
		FITQ2_ROWS_CASE(FITQ2_FQ2P5);
		FITQ2_ROWS_CASE(FITQ2_FQ3);
		FITQ2_ROWS_CASE(FITQ2_FQ3P5);
		FITQ2_ROWS_CASE(FITQ2_FQ4);
		FITQ2_ROWS_CASE(FITQ2_FQ4P5);
		FITQ2_ROWS_CASE(FITQ2_FQ5);
		FITQ2_ROWS_CASE(FITQ2_FQ5P5);
		FITQ2_ROWS_CASE(FITQ2_FQ6);
		FITQ2_ROWS_CASE(FITQ2_PLAIN_CODE);
	}
#undef FITQ2_ROWS_CASE
	__trap();
	return fitq2_rows_sums<typename fitq2_rows_whole<is_wide>::type>{};
}

/* Four values of an output block from their whole sums */
template <typename whole>
__device__ __forceinline__ void
fitq2_rows_decode(const struct fitq2_rows_sums<whole> &sums, float unit,
		  const unsigned char *arena, const struct fitq2_matrix &matrix,
		  uint32_t at, float (&values)[FITQ2_LANE_VALUES])
{
	const float4 scale =
		((const float4 *)(arena +
				  matrix.row_scales))[at / FITQ2_LANE_VALUES];
	const float scales[] = { scale.x, scale.y, scale.z, scale.w };
#pragma unroll
	for (uint32_t index = 0; index < FITQ2_LANE_VALUES; index++)
		if constexpr (sizeof(whole) == sizeof(int64_t))
			values[index] = fitq2_wide_output(sums.of[index], unit,
							  scales[index]);
		else
			values[index] = fitq2_output((int32_t)sums.of[index],
						     unit, scales[index]);
	uint32_t signs[FITQ2_LANE_VALUES];
	fitq2_lane_signs(arena + matrix.output_signs, at, signs);
	fitq2_warp_transform(values);
#pragma unroll
	for (uint32_t index = 0; index < FITQ2_LANE_VALUES; index++)
		values[index] = fitq2_signed(values[index], signs[index]);
}

__device__ __forceinline__ float *
fitq2_rows_weights(const struct fitq2_moe_record &call,
		   struct fitq2_rows_operand *operand)
{
	return (float *)(operand +
			 call.tile_count * (call.intermediate / FITQ2_BLOCK));
}

template <uint32_t codes, bool by_digit = false>
__device__ __forceinline__ void
fitq2_rows_gate_pass(const struct fitq2_step_record &record,
		     unsigned char *arena)
{
	using sums_of = fitq2_rows_sums<typename fitq2_rows_whole<
		(codes & FITQ2_ROWS_WIDE_CODES) != 0>::type>;
	const struct fitq2_moe_record &call = record.call;
	const struct expert_job_record &job = ((
		const struct expert_job_record *)(arena +
						  call.jobs_offset))[blockIdx.y];
	const uint32_t code = EXPERT_SCALE_ENTRY_CODE(job.gate_offset);
	if (job.row_count == 0 || (codes >> code & 1u) == 0)
		return;
	LINEAR_DEVICE_CHECK(job.row_count <= call.row_count);
	const uint32_t inner = call.intermediate / FITQ2_BLOCK,
		       part = blockIdx.x % inner, stretch = blockIdx.x / inner;
	const uint32_t warp = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP;
	extern __shared__ __align__(
		FITQ2_RING_LANE_BYTES) unsigned char storage[];
	sums_of *sums = (sums_of *)(storage +
				    record.stage_bytes * FITQ2_ROWS_GATE_WARPS);
	struct fitq2_rows_operand *input =
		(struct fitq2_rows_operand *)(sums + FITQ2_ROWS_GATE_THREADS);
#pragma unroll 1
	for (uint32_t row = 0; row < job.row_count; row++) {
		sums[threadIdx.x] =
			fitq2_rows_run<codes, false, FITQ2_ROWS_GATE_CELLS,
				       by_digit>(
				code, call, arena,
				arena + EXPERT_SCALE_MATRIX_OFFSET(
						warp < FITQ2_ROWS_WARPS_SIDE ?
							job.gate_offset :
							job.up_offset),
				storage, input,
				job.pair_index[row] / FITQ2_MOE_ROUTES, part,
				stretch);
		__syncthreads();
		/* what follows the products: no pointer of it lives beside their registers */
		struct fitq2_rows_scratch *scratch =
			(struct fitq2_rows_scratch *)(arena +
						      call.scratch_offset);
		struct fitq2_rows_operand *output =
			(struct fitq2_rows_operand *)(arena +
						      call.workspace_offset);
		const uint32_t pair = job.pair_index[row],
			       tile = pair * inner + part;
		LINEAR_DEVICE_CHECK(pair < call.tile_count);
		sums_of *partial = (sums_of *)scratch->partial +
				   tile * FITQ2_ROWS_SPLITS *
					   FITQ2_MOE_PROJECTIONS * FITQ2_WARP +
				   lane;
		if (warp < FITQ2_MOE_PROJECTIONS) {
			const sums_of *of_lane =
				sums +
				warp * FITQ2_ROWS_GATE_THREADS /
					FITQ2_MOE_PROJECTIONS +
				lane;
			sums_of value = of_lane[0];
#pragma unroll
			for (uint32_t other = 1; other < FITQ2_ROWS_WARPS_SIDE;
			     other++)
				fitq2_rows_add(value,
					       of_lane[other * FITQ2_WARP]);
			partial[(stretch * FITQ2_MOE_PROJECTIONS + warp) *
				FITQ2_WARP] = value;
		}
		if (threadIdx.x == 0 && blockIdx.x == 0) {
			fitq2_rows_weights(call, output)[pair] =
				job.route_weight[row];
			if (pair % FITQ2_MOE_ROUTES == 0)
				scratch->live[pair / FITQ2_MOE_ROUTES] = 1u;
		}
		__syncthreads();
		if (warp != 0 ||
		    !fitq2_rows_last(scratch->gates + tile, FITQ2_ROWS_SPLITS))
			continue;
		const struct fitq2_matrix gate = fitq2_matrix_of(
			job.gate_offset, FITQ2_MOE_HIDDEN, call.intermediate);
		const struct fitq2_matrix up = fitq2_matrix_of(
			job.up_offset, FITQ2_MOE_HIDDEN, call.intermediate);
		const struct fitq2_matrix down = fitq2_matrix_of(
			job.down_offset, call.intermediate, FITQ2_MOE_HIDDEN);
		const uint32_t at =
			part * FITQ2_BLOCK + lane * FITQ2_LANE_VALUES;
		sums_of total[FITQ2_MOE_PROJECTIONS] = {};
#pragma unroll
		for (uint32_t index = 0;
		     index < FITQ2_ROWS_SPLITS * FITQ2_MOE_PROJECTIONS;
		     index++) {
			fitq2_rows_add(total[index % FITQ2_MOE_PROJECTIONS],
				       partial[index * FITQ2_WARP]);
			partial[index * FITQ2_WARP] = {};
		}
		float values[FITQ2_LANE_VALUES], other[FITQ2_LANE_VALUES];
		fitq2_rows_decode(total[0], call.step_floor, arena, gate, at,
				  values);
		fitq2_rows_decode(total[1], call.step_floor, arena, up, at,
				  other);
		uint32_t signs[FITQ2_LANE_VALUES];
		fitq2_lane_signs(arena + down.input_signs, at, signs);
#pragma unroll
		for (uint32_t item = 0; item < FITQ2_LANE_VALUES; item++)
			values[item] = fitq2_signed(
				fitq2_hidden(values[item], other[item],
					     call.activation_limit),
				signs[item]);
		fitq2_rows_encode(output[tile], values, 0.0f);
	}
}

/* A grid row behind the jobs', in the pass's last launch: a block a prepared row gives one without a job its zeros and
 * clears its marker. A live row has all six slots; no other block of down reads the markers. */
__device__ __forceinline__ void
fitq2_rows_absent(const struct fitq2_moe_record &call, unsigned char *arena,
		  struct fitq2_rows_scratch *scratch)
{
	const uint32_t row = blockIdx.x;
	if (row >= call.row_count)
		return;
	const uint32_t live = scratch->live[row];
	__syncthreads();
	if (threadIdx.x == 0)
		scratch->live[row] = 0;
	if (live != 0)
		return;
	const float zeros[FITQ2_LANE_VALUES] = {};
	for (uint32_t at = threadIdx.x * FITQ2_LANE_VALUES;
	     at < FITQ2_MOE_HIDDEN; at += blockDim.x * FITQ2_LANE_VALUES)
		fitq2_row_put(call, arena, row * FITQ2_MOE_HIDDEN + at, zeros);
}

template <uint32_t codes, uint32_t cells, bool by_digit = false>
__device__ __forceinline__ void
fitq2_rows_down_pass(const struct fitq2_step_record &record,
		     unsigned char *arena)
{
	using sums_of = fitq2_rows_sums<typename fitq2_rows_whole<
		(codes & FITQ2_ROWS_WIDE_CODES) != 0>::type>;
	const struct fitq2_moe_record &call = record.call;
	struct fitq2_rows_scratch *scratch =
		(struct fitq2_rows_scratch *)(arena + call.scratch_offset);
	if (blockIdx.y == call.tile_count) {
		fitq2_rows_absent(call, arena, scratch);
		return;
	}
	const struct expert_job_record &job = ((
		const struct expert_job_record *)(arena +
						  call.jobs_offset))[blockIdx.y];
	const uint32_t code = EXPERT_SCALE_ENTRY_CODE(job.down_offset);
	if (job.row_count == 0 || (codes >> code & 1u) == 0)
		return;
	const uint32_t warps = blockDim.x / FITQ2_WARP, part = blockIdx.x,
		       lane = threadIdx.x % FITQ2_WARP;
	const uint32_t inner = call.intermediate / FITQ2_BLOCK;
	extern __shared__ __align__(
		FITQ2_RING_LANE_BYTES) unsigned char storage[];
	sums_of *sums = (sums_of *)(storage + record.stage_bytes * warps);
#pragma unroll 1
	for (uint32_t index = 0; index < job.row_count; index++) {
		if (index != 0)
			__syncthreads();
		sums[threadIdx.x] = fitq2_rows_run<codes, true, cells, by_digit>(
			code, call, arena,
			arena + EXPERT_SCALE_MATRIX_OFFSET(job.down_offset),
			storage,
			(struct fitq2_rows_operand *)(arena +
						      call.workspace_offset) +
				job.pair_index[index] * inner,
			0, part, 0);
		__syncthreads();
		if (threadIdx.x >= FITQ2_WARP)
			continue;
		/* what follows the products: no pointer of it lives beside their registers */
		struct fitq2_rows_operand *input =
			(struct fitq2_rows_operand *)(arena +
						      call.workspace_offset);
		const struct fitq2_workspace work =
			fitq2_workspace_of(call, arena);
		const float *weights = fitq2_rows_weights(call, input);
		const struct fitq2_matrix down = fitq2_matrix_of(
			job.down_offset, call.intermediate, FITQ2_MOE_HIDDEN);
		const uint32_t pair = job.pair_index[index],
			       row = pair / FITQ2_MOE_ROUTES,
			       at = part * FITQ2_BLOCK +
				    lane * FITQ2_LANE_VALUES;
		const float unit = fitq2_rows_unit(input + pair * inner, inner);
		sums_of total = {};
#pragma unroll 1
		for (uint32_t other = 0; other < warps; other++)
			fitq2_rows_add(total, sums[other * FITQ2_WARP + lane]);
		float values[FITQ2_LANE_VALUES];
		fitq2_rows_decode(total, unit, arena, down, at, values);
		float4 *output =
			(float4 *)work.down_outputs + at / FITQ2_LANE_VALUES;
		output[pair * (FITQ2_MOE_HIDDEN / FITQ2_LANE_VALUES)] = {
			values[FITQ2_X], values[FITQ2_Y], values[FITQ2_Z],
			values[FITQ2_W]
		};
		__syncwarp();
		if (!fitq2_rows_last(scratch->arrivals +
					     row * FITQ2_STEP_INPUTS + part,
				     FITQ2_MOE_ROUTES))
			continue;
		float result[FITQ2_LANE_VALUES] = {};
#pragma unroll
		for (uint32_t slot = 0; slot < FITQ2_MOE_ROUTES; slot++) {
			const uint32_t place = row * FITQ2_MOE_ROUTES + slot;
			const float4 held = output[place * (FITQ2_MOE_HIDDEN /
							    FITQ2_LANE_VALUES)];
			const float terms[] = { held.x, held.y, held.z,
						held.w };
#pragma unroll
			for (uint32_t item = 0; item < FITQ2_LANE_VALUES;
			     item++)
				result[item] = fitq2_row_sum(result[item],
							     terms[item],
							     weights[place]);
		}
		fitq2_row_put(call, arena, row * FITQ2_MOE_HIDDEN + at, result);
	}
}

#define FITQ2_ROWS_KERNEL(name, threads, resident, pass)                    \
	extern "C" __global__ void __launch_bounds__(threads, resident)     \
		name(struct fitq2_step_record record, unsigned char *arena) \
	{                                                                   \
		pass(record, arena);                                        \
	}
FITQ2_ROWS_KERNEL(fitq2_rows_gate, FITQ2_ROWS_GATE_THREADS,
		  FITQ2_ROWS_GATE_RESIDENT,
		  fitq2_rows_gate_pass<FITQ2_ROWS_NARROW_CODES>)
FITQ2_ROWS_KERNEL(fitq2_rows_quarter_gate, FITQ2_ROWS_GATE_THREADS,
		  FITQ2_ROWS_GATE_RESIDENT,
		  fitq2_rows_gate_pass<FITQ2_ROWS_QUARTER_CODES>)
FITQ2_ROWS_KERNEL(fitq2_rows_wide_gate, FITQ2_ROWS_GATE_THREADS,
		  FITQ2_ROWS_WIDE_GATE_RESIDENT,
		  fitq2_rows_gate_pass<FITQ2_ROWS_WIDE_CODES>)
FITQ2_ROWS_KERNEL(
	fitq2_rows_down, FITQ2_ROWS_DOWN_THREADS, FITQ2_ROWS_DOWN_RESIDENT,
	(fitq2_rows_down_pass<FITQ2_ROWS_NARROW_CODES, FITQ2_ROWS_DOWN_CELLS>))
FITQ2_ROWS_KERNEL(
	fitq2_rows_quarter_down, FITQ2_ROWS_DOWN_THREADS,
	FITQ2_ROWS_DOWN_RESIDENT,
	(fitq2_rows_down_pass<FITQ2_ROWS_QUARTER_CODES, FITQ2_ROWS_DOWN_CELLS>))
FITQ2_ROWS_KERNEL(
	fitq2_rows_wide_down, FITQ2_ROWS_DOWN_THREADS, FITQ2_ROWS_DOWN_RESIDENT,
	(fitq2_rows_down_pass<FITQ2_ROWS_WIDE_CODES, FITQ2_ROWS_DOWN_CELLS>))
FITQ2_ROWS_KERNEL(
	fitq2_rows_short_down, FITQ2_ROWS_SHORT_THREADS,
	FITQ2_ROWS_SHORT_RESIDENT,
	(fitq2_rows_down_pass<
		FITQ2_ROWS_NARROW_CODES | FITQ2_ROWS_QUARTER_CODES, 1u>))
FITQ2_ROWS_KERNEL(fitq2_rows_wide_short_down, FITQ2_ROWS_SHORT_THREADS,
		  FITQ2_ROWS_WIDE_SHORT_RESIDENT,
		  (fitq2_rows_down_pass<FITQ2_ROWS_WIDE_CODES, 1u>))
FITQ2_ROWS_KERNEL(fitq2_rows_digit_gate, FITQ2_ROWS_GATE_THREADS,
		  FITQ2_ROWS_GATE_RESIDENT,
		  (fitq2_rows_gate_pass<FITQ2_ROWS_NARROW_CODES, true>))
FITQ2_ROWS_KERNEL(fitq2_rows_digit_quarter_gate, FITQ2_ROWS_GATE_THREADS,
		  FITQ2_ROWS_GATE_RESIDENT,
		  (fitq2_rows_gate_pass<FITQ2_ROWS_QUARTER_CODES, true>))
FITQ2_ROWS_KERNEL(fitq2_rows_digit_down, FITQ2_ROWS_DOWN_THREADS,
		  FITQ2_ROWS_DOWN_RESIDENT,
		  (fitq2_rows_down_pass<FITQ2_ROWS_NARROW_CODES,
					FITQ2_ROWS_DOWN_CELLS, true>))
FITQ2_ROWS_KERNEL(fitq2_rows_digit_quarter_down, FITQ2_ROWS_DOWN_THREADS,
		  FITQ2_ROWS_DOWN_RESIDENT,
		  (fitq2_rows_down_pass<FITQ2_ROWS_QUARTER_CODES,
					FITQ2_ROWS_DOWN_CELLS, true>))
FITQ2_ROWS_KERNEL(fitq2_rows_digit_short_down, FITQ2_ROWS_SHORT_THREADS,
		  FITQ2_ROWS_DIGIT_SHORT_RESIDENT,
		  (fitq2_rows_down_pass<FITQ2_ROWS_DIGIT_CODES, 1u, true>))
#undef FITQ2_ROWS_KERNEL
#endif
#endif
