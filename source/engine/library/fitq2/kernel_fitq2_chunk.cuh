/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_chunk.cuh: a chunk's fast launches of a FITQ 2.0 layer's routed experts on the tensor cores
 * (fitq2_chunk_records.h, fitq2_moe_records.h), every code, every bit of the plain launches (kernel_fitq2_moe.cuh). A
 * model's units name its numbers as for those and which of the kernels they build.
 *
 * Contract:
 *   - Words in the card's order (formats/fitq/fitq2_order.h). A block of threads has the 128 outputs of a row of cells
 *     for one tile's pairs. Each of its four warps takes a SEGMENT of every output tile, 4 of the tile's 16 outputs
 *     (codes of a word or more of a step's bits a value: fq2 and wider) or 8 (narrower ones, where the warps' two
 *     halves then share the rows out): lane 4 g + t the segment of output tile g and of an activation block the input
 *     tiles t and t + 4, its words alone, decoded in registers to a byte a value.
 *   - A multiply is m16n8k32 u8 x s8: outputs `at` of tiles g, at + 1 of tiles g (its rows), 8 operand rows (its
 *     columns), 32 inputs; four of them a block of 128 inputs, whose sum fits in 32 bits. That times twice the block's
 *     quantum adds up in 32 bits or in 64, as fitq2_math.h says of the code.
 *   - A narrow code's tile of at most half a tall run's rows, or a slice's of half a run's, leaves the second half of
 *     the warps none: on class 80 they take up's product beside gate's, and half of down's cells.
 *   - The operand rows' codes come by cp.async, a block ahead, the words by plain loads, a block ahead too.
 *   - fitq2_chunk_operands, grid row_count blocks: the rows' operands, and every route of theirs as none.
 *     fitq2_chunk_gate_up_<set>_<rows of a run>, grid [slice / 128][tile_count]: both products and the activation, and
 *     the routes of the tile's pairs. fitq2_chunk_down_<set>, grid [hidden / 128][tile_count], and for narrow slices
 *     fitq2_chunk_down_held_<set>, for few rows fitq2_chunk_down_few_<set>, grid [hidden / 1,024][tile_count], whose
 *     block keeps its rows' codes for all of its rows of cells.
 *     The slices of a tensor split's half of 512 rows have both products of their own, fitq2_slice_gate_up_<set> and
 *     fitq2_slice_down_<set> (class 80), on the same grids; those of 1,024 rows fitq2_slice_down_tall_<set>, of narrow
 *     codes.
 *     fitq2_chunk_combine: 128 outputs of a row a warp. No table of places is written.
 */
#ifndef KERNEL_FITQ2_CHUNK_CUH
#define KERNEL_FITQ2_CHUNK_CUH

#include <type_traits>
#include <utility>

#include "engine/library/fitq2/fitq2_chunk_records.h"
#include "engine/library/fitq2/kernel_fitq2_moe.cuh"

#define FITQ2_NARROW_PAIRS 4u
#define FITQ2_PRO_ARCHITECTURE 1200
#define FITQ2_CHUNK_WARPS (FITQ2_CHUNK_THREADS / FITQ2_WARP)
#define FITQ2_WORD_BITS 32u
#define FITQ2_TILE_PAIRS (FITQ2_TILE / FITQ2_PAIR) /* a tile's outputs by two */
#define FITQ2_CHUNK_STEP (FITQ2_CELL_LANES * FITQ2_LANE_WORDS) /* words */
#define FITQ2_FACTOR_WORDS 4u /* a lane's of a multiply's first factor */
#define FITQ2_COLUMNS 2u /* a lane's of a multiply, and rows */
#define FITQ2_SUMS (FITQ2_COLUMNS * FITQ2_COLUMNS)
#define FITQ2_HALVES 2u /* 32 inputs each, of a lane's 64 of a tile pair */
#define FITQ2_TILE_MULTIPLIES 2u /* 16 inputs of two tiles each */
#define FITQ2_TALL_RESIDENT 2 /* blocks a multiprocessor */
#define FITQ2_NIBBLE_WEIGHT 15u /* 16 high + low - 15 high = high + low */
#define FITQ2_HOLD(word) asm volatile("" ::"r"(word))

/* The module is the PRO's: its kernels set the quanta of rows that a run does not have in its last group to zero and
 * leave out groups without rows. Class 80's multiply what lies there in shared memory, for sums nobody stores */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == FITQ2_PRO_ARCHITECTURE
static constexpr bool fitq2_is_pro_chunk = true;
#else
static constexpr bool fitq2_is_pro_chunk = false;
#endif

/* ---- a segment's words ---- */

/* Output pairs per warp */
__host__ __device__ constexpr uint32_t fitq2_chunk_pairs(uint32_t code)
{
	return code < FITQ2_FQ2 ? FITQ2_NARROW_PAIRS : FITQ2_PAIR;
}
template <uint32_t code, uint32_t warp_pairs = fitq2_chunk_pairs(code)>
struct fitq2_chunk_code {
	static constexpr bool is_plain = code == FITQ2_PLAIN_CODE;
	static constexpr struct fitq2_code_shape shape =
		fitq2_code_shapes[is_plain ? 0u : code];
	static constexpr uint32_t
		tile_words = is_plain ? FITQ2_PLAIN_WORDS : shape.tile_words,
		/* the ring's, or plain8's */
		ring_words = is_plain ?
				     FITQ2_PLAIN_WORDS :
				     FITQ2_TILE_VALUES / shape.step_values *
					     shape.step_bits / FITQ2_WORD_BITS,
		fine_bits = is_plain ? 0u : shape.fine_bits,
		centre_x2 = is_plain ? FITQ2_PLAIN_CENTRE_X2 : shape.centre_x2,
		/* output pairs per warp, warps sharing the outputs and warps sharing the rows */
		pairs = warp_pairs, segments = FITQ2_TILE_PAIRS / pairs,
		sides = FITQ2_CHUNK_WARPS / segments,
		own_ring = ring_words / segments,
		own_words = tile_words / segments,
		tile_factors =
			FITQ2_TILE_MULTIPLIES * pairs * FITQ2_FACTOR_WORDS;
	static_assert(ring_words % segments == 0 && tile_words % segments == 0,
		      "a segment has whole words");
};

/* `count` words of the tile from first + stride x segment on: how far into a chunk of four they begin at most, and
 * the chunks they touch at least and at most */
struct fitq2_span {
	uint32_t shifts, least_chunks, most_chunks;
};
__host__ __device__ constexpr struct fitq2_span fitq2_span_of(uint32_t first,
							      uint32_t stride,
							      uint32_t count,
							      uint32_t segments)
{
	struct fitq2_span span = { 0, UINT32_MAX, 0 };
	for (uint32_t segment = 0; segment < segments; segment++) {
		const uint32_t shift = (first + stride * segment) %
				       FITQ2_LANE_WORDS,
			       chunks =
				       (shift + count + FITQ2_LANE_WORDS - 1u) /
				       FITQ2_LANE_WORDS;
		span.shifts |= shift;
		span.least_chunks =
			chunks < span.least_chunks ? chunks : span.least_chunks;
		span.most_chunks = chunks > span.most_chunks ? chunks :
							       span.most_chunks;
	}
	return span;
}
__device__ __forceinline__ void fitq2_four_words(uint32_t *words,
						 const uint32_t *chunk)
{
	const uint4 read = *(const uint4 *)chunk;
	words[FITQ2_X] = read.x;
	words[FITQ2_Y] = read.y;
	words[FITQ2_Z] = read.z;
	words[FITQ2_W] = read.w;
}
/* They, from a lane's cell: its chunks lie FITQ2_CHUNK_STEP words apart. Which chunks and where in them, the segment
 * says, known at run time alone. And the word a ring has in front of them, where they are a ring's of ring_words */
template <uint32_t first, uint32_t stride, uint32_t count, uint32_t segments,
	  uint32_t ring_words = 0>
__device__ __forceinline__ void
fitq2_segment_words(uint32_t *words, uint32_t *before, const uint32_t *cell,
		    uint32_t segment)
{
	constexpr struct fitq2_span span =
		fitq2_span_of(first, stride, count, segments);
	const uint32_t at = first + stride * segment,
		       shift = at % FITQ2_LANE_WORDS;
	const uint32_t *const chunk =
		cell + at / FITQ2_LANE_WORDS * FITQ2_CHUNK_STEP;
	if constexpr (count == FITQ2_PAIR && ring_words == 0 &&
		      (span.shifts & 1u) == 0) {
		const uint2 read = *(const uint2 *)(chunk + shift);
		words[FITQ2_X] = read.x;
		words[FITQ2_Y] = read.y;
		return;
	}
	uint32_t held[(span.most_chunks + 1u) * FITQ2_LANE_WORDS] = {};
#pragma unroll
	for (uint32_t which = 0; which < span.most_chunks; which++)
		if (which < span.least_chunks ||
		    which * FITQ2_LANE_WORDS < shift + count)
			fitq2_four_words(held + which * FITQ2_LANE_WORDS,
					 chunk + which * FITQ2_CHUNK_STEP);
	if constexpr (ring_words != 0) {
		/* in a chunk that is here, or alone */
		uint32_t found = 0;
		bool is_here = false;
#pragma unroll
		for (uint32_t which = 0; which < segments; which++) {
			const uint32_t begin = first + stride * which,
				       last = first - 1u +
					      (which == 0 ? ring_words :
							    stride * which),
				       chunks =
					       (begin % FITQ2_LANE_WORDS +
						count + FITQ2_LANE_WORDS - 1u) /
					       FITQ2_LANE_WORDS,
				       base = begin / FITQ2_LANE_WORDS *
					      FITQ2_LANE_WORDS;
			if (last >= base &&
			    last < base + chunks * FITQ2_LANE_WORDS &&
			    which == segment) {
				found = held[last - base];
				is_here = true;
			}
		}
		if (!is_here) {
			const uint32_t last = segment == 0 ?
						      first + ring_words - 1u :
						      at - 1u;
			found = cell[last / FITQ2_LANE_WORDS * FITQ2_CHUNK_STEP +
				     last % FITQ2_LANE_WORDS];
		}
		*before = found;
	}
	if constexpr ((span.shifts & FITQ2_PAIR) != 0)
#pragma unroll
		for (uint32_t word = 0; word < count + (span.shifts & 1u);
		     word++)
			held[word] = (shift & FITQ2_PAIR) != 0 ?
					     held[word + FITQ2_PAIR] :
					     held[word];
#pragma unroll
	for (uint32_t word = 0; word < count; word++)
		words[word] = (span.shifts & shift & 1u) != 0 ?
				      held[word + 1u] :
				      held[word];
}

/* A lane's words of an activation block: the segment of its two tiles, a ring's in front of the fine ones */
template <uint32_t code, uint32_t warp_pairs = fitq2_chunk_pairs(code)>
struct fitq2_segment {
	using of = fitq2_chunk_code<code, warp_pairs>;
	uint32_t words[FITQ2_TILES_A_LANE][of::own_words];
	uint32_t before[FITQ2_TILES_A_LANE];

	template <uint32_t tile>
	__device__ __forceinline__ void ask_tile(const uint32_t *cell,
						 uint32_t segment)
	{
		constexpr uint32_t first = tile * of::tile_words,
				   fine = first + of::ring_words,
				   segments = of::segments;
		uint32_t *const own = words[tile] + of::own_ring;
		before[tile] = 0;
		fitq2_segment_words<first, of::own_ring, of::own_ring, segments,
				    of::is_plain ? 0u : of::ring_words>(
			words[tile], &before[tile], cell, segment);
		constexpr uint32_t pairs = of::pairs;
		if constexpr (of::fine_bits == 1u)
			fitq2_segment_words<fine, pairs, pairs, segments>(
				own, nullptr, cell, segment);
		if constexpr (of::fine_bits == FITQ2_NIBBLE)
			fitq2_segment_words<fine, pairs * FITQ2_QUAD,
					    pairs * FITQ2_QUAD, segments>(
				own, nullptr, cell, segment);
		if constexpr (of::fine_bits == FITQ2_PAIR ||
			      of::fine_bits == FITQ2_PAIR + 1u)
			fitq2_segment_words<fine, pairs * FITQ2_PAIR,
					    pairs * FITQ2_PAIR, segments>(
				own, nullptr, cell, segment);
		if constexpr (of::fine_bits == FITQ2_PAIR + 1u)
			fitq2_segment_words<fine + FITQ2_TILE, pairs, pairs,
					    segments>(own + pairs * FITQ2_PAIR,
						      nullptr, cell, segment);
	}
	__device__ __forceinline__ void ask(const uint32_t *cell,
					    uint32_t segment)
	{
		ask_tile<0>(cell, segment);
		ask_tile<1u>(cell, segment);
	}
	/* The loads stay where they are asked for, a block ahead */
	__device__ __forceinline__ void hold(void) const
	{
#pragma unroll
		for (uint32_t tile = 0; tile < FITQ2_TILES_A_LANE; tile++) {
#pragma unroll
			for (uint32_t word = 0; word < of::own_words; word++)
				FITQ2_HOLD(words[tile][word]);
			FITQ2_HOLD(before[tile]);
		}
	}
};

/* ---- a segment decoded ---- */

/* The window of the segment's step `step`: the ring's bits that end in front of its next step's */
template <uint32_t code, uint32_t step>
__device__ __forceinline__ uint32_t fitq2_segment_window(const uint32_t *ring,
							 uint32_t before)
{
	constexpr struct fitq2_code_shape shape = fitq2_chunk_code<code>::shape;
	constexpr uint32_t end = (step + 1u) * shape.step_bits,
			   word = end / FITQ2_WORD_BITS,
			   shift = end % FITQ2_WORD_BITS;
	uint32_t window;
	if constexpr (word == 0)
		window = before;
	else
		window = ring[word - 1u];
	if constexpr (shift != 0)
		window = __funnelshift_l(ring[word], window, shift);
	return window & UINT32_MAX >> (FITQ2_WORD_BITS - shape.state_bits);
}
/* The fine bits of the segment's four values 16 output + 8 half + 4 quad and on, a byte each (fitq2_order.h) */
template <uint32_t code, uint32_t warp_pairs, uint32_t output, uint32_t half,
	  uint32_t quad>
__device__ __forceinline__ uint32_t fitq2_segment_fine(const uint32_t *fine)
{
	using of = fitq2_chunk_code<code, warp_pairs>;
	constexpr uint32_t pair = output / FITQ2_PAIR,
			   row = output % FITQ2_PAIR,
			   nibble = quad * FITQ2_NIBBLE,
			   one = nibble + FITQ2_NIBBLE - 1u -
				 (FITQ2_PAIR * row + half),
			   two = nibble + FITQ2_PAIR - FITQ2_PAIR * half;
	if constexpr (of::fine_bits == 1u)
		return fine[pair] >> one & FITQ2_EVERY_BYTE;
	else if constexpr (of::fine_bits == FITQ2_PAIR)
		return fine[output] >> two & FITQ2_LOW_PAIRS;
	else if constexpr (of::fine_bits == FITQ2_PAIR + 1u)
		return (fine[output] >> two & FITQ2_LOW_PAIRS) << 1 |
		       (fine[FITQ2_PAIR * of::pairs + pair] >> one &
			FITQ2_EVERY_BYTE);
	else if constexpr (of::fine_bits == FITQ2_NIBBLE)
		return fine[FITQ2_QUAD * pair + FITQ2_PAIR * half + row] >>
			       nibble &
		       FITQ2_LOW_NIBBLES;
	else
		return 0;
}
/* Word `index` of a tile's in the first factors: [multiply][output pair][a lane's word], and that word's low bit is
 * the output of the pair, its high one the quad of the multiply's eight inputs */
template <uint32_t code, uint32_t warp_pairs, uint32_t index>
__device__ __forceinline__ uint32_t fitq2_segment_factor(const uint32_t *words,
							 uint32_t before)
{
	using of = fitq2_chunk_code<code, warp_pairs>;
	constexpr uint32_t word = index % FITQ2_FACTOR_WORDS,
			   pair = index / FITQ2_FACTOR_WORDS % of::pairs,
			   half = index / (FITQ2_FACTOR_WORDS * of::pairs),
			   row = word % FITQ2_PAIR, quad = word / FITQ2_PAIR,
			   output = FITQ2_PAIR * pair + row,
			   /* of the output's four */
		at = FITQ2_PAIR * half + quad;
	if constexpr (of::is_plain) {
		return words[(pair * FITQ2_PAIR + half) * FITQ2_QUAD + word];
	} else {
		constexpr uint32_t step_quads =
					   of::shape.step_values / FITQ2_QUAD,
				   step = (FITQ2_QUAD * output + at) /
					  step_quads,
				   within = at % step_quads,
				   phase = step % FITQ2_PHASES,
				   first = fitq2_first_constants[phase],
				   second = fitq2_second_constants[phase];
		const uint32_t window = fitq2_segment_window<code, step>(
				       words, before),
			       a = window * first, b = window * second;
		if constexpr (of::shape.values == FITQ2_PAIRS)
			return a >> FITQ2_PAIR * within & FITQ2_LOW_PAIRS;
		else if constexpr (of::shape.values == FITQ2_TERNARY)
			return (a - (a >> 1 & FITQ2_EVEN_BITS)) >>
				       FITQ2_PAIR * within &
			       FITQ2_LOW_PAIRS;
		else if constexpr (of::shape.values == FITQ2_NIBBLES)
			return a >> FITQ2_NIBBLE * within & FITQ2_LOW_NIBBLES;
		else {
			const auto both = [](uint32_t nibbles) {
				return nibbles -
				       FITQ2_NIBBLE_WEIGHT *
					       (nibbles >> FITQ2_NIBBLE &
						FITQ2_LOW_NIBBLES);
			};
			/* a step of 8: its second quad's of the other product */
			uint32_t coarse = both(within == 0 ? a : b);
			if constexpr (of::shape.values == FITQ2_Q3)
				coarse += b & FITQ2_LOW_NIBBLES;
			if constexpr (of::shape.values == FITQ2_Q4)
				coarse += both(b);
			if constexpr (of::fine_bits == 0)
				return coarse;
			else
				return of::shape.coarse_scale * coarse +
				       of::shape.fine_scale *
					       fitq2_segment_fine<
						       code, warp_pairs, output,
						       half, quad>(
						       words + of::own_ring);
		}
	}
}
template <uint32_t code, uint32_t first = 0,
	  uint32_t warp_pairs = fitq2_chunk_pairs(code), size_t... index>
__device__ __forceinline__ void
fitq2_segment_factors(uint32_t *factors, const uint32_t *words, uint32_t before,
		      std::index_sequence<index...>)
{
	((factors[index] =
		  fitq2_segment_factor<code, warp_pairs, first + index>(
			  words, before)),
	 ...);
}

/* sums + a lane's part of 16 outputs x 32 inputs x 8 rows, u8 x s8 */
__device__ __forceinline__ void fitq2_multiply(uint32_t (&sums)[FITQ2_SUMS],
					       const uint32_t *factors,
					       uint32_t low_inputs,
					       uint32_t high_inputs)
{
	asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
	    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
	    : "+r"(sums[FITQ2_X]), "+r"(sums[FITQ2_Y]), "+r"(sums[FITQ2_Z]),
	      "+r"(sums[FITQ2_W])
	    : "r"(factors[FITQ2_X]), "r"(factors[FITQ2_Y]),
	      "r"(factors[FITQ2_Z]), "r"(factors[FITQ2_W]), "r"(low_inputs),
	      "r"(high_inputs));
}

/* ---- the rows of a run ---- */

template <uint32_t groups> struct fitq2_chunk_rows {
	static constexpr uint32_t rows = groups * FITQ2_GROUP_ROWS,
				  tiles = FITQ2_BLOCK / FITQ2_TILE,
				  block_values = rows * tiles,
				  copies = (block_values + FITQ2_CHUNK_THREADS -
					    1u) /
					   FITQ2_CHUNK_THREADS;
	static constexpr bool is_shared_out =
		block_values % FITQ2_CHUNK_THREADS == 0;
	const int8_t *from[copies];
	bool is_copied[copies];

	/* Sixteen codes a copy: block `block` of the run's rows into place `slot` of the shared memory's stage */
	__device__ __forceinline__ void
	stage(const uint4 *staged, uint32_t block, uint32_t slot) const
	{
		const uint4 *const to = staged + slot * block_values;
#pragma unroll
		for (uint32_t copy = 0; copy < copies; copy++) {
			const uint32_t at = copy * FITQ2_CHUNK_THREADS +
					    threadIdx.x,
				       row = at / tiles, tile = at % tiles,
				       lane = row % FITQ2_GROUP_ROWS *
						      FITQ2_LANE_TILES +
					      tile % FITQ2_LANE_TILES,
				       place = (row / FITQ2_GROUP_ROWS *
							FITQ2_TILES_A_LANE +
						tile / FITQ2_LANE_TILES) *
						       FITQ2_WARP +
					       lane;
			if (!is_copied[copy])
				continue;
			asm volatile(
				"cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
					(uint32_t)__cvta_generic_to_shared(
						to + place)),
				"l"(from[copy] + (uint64_t)block * FITQ2_BLOCK)
				: "memory");
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
};

/* A block's part of a call: its tile, what it reads and where its shared memory's parts are */
struct fitq2_chunk_call {
	const struct fitq2_moe_record &record;
	const struct fitq2_workspace &w;
	unsigned char *arena;
	struct wide_expert_tile tile;
	uint4 *staged;
	float4 *values[FITQ2_MOE_PROJECTIONS];
	int32_t *quanta, *sums;
	float *units;
	uint32_t blocks; /* of an operand row */
};

/* The operand row of a run's row, of the run's first beyond its count: a row of the call or, down's, a place */
template <bool is_gate_up>
__device__ __forceinline__ uint32_t
fitq2_chunk_operand(const struct fitq2_workspace &w, uint32_t first,
		    uint32_t count, uint32_t row)
{
	const uint32_t place = first + (row < count ? row : 0u);
	return is_gate_up ? w.pairs[place].pair_index / FITQ2_MOE_ROUTES :
			    place;
}

/* Twice a run's rows' quanta, the centres' sums and their units in shared memory */
template <bool is_gate_up, bool paired>
__device__ __forceinline__ void
fitq2_chunk_quanta(const struct fitq2_chunk_call &call, uint32_t first,
		   uint32_t count)
{
	const struct fitq2_workspace &w = call.w;
	constexpr uint32_t most_blocks =
				   is_gate_up ? FITQ2_MOE_HIDDEN / FITQ2_BLOCK :
						FITQ2_DOWN_INPUTS / FITQ2_BLOCK,
			   turns = (most_blocks + FITQ2_WARP - 1u) / FITQ2_WARP;
	const uint32_t lane = threadIdx.x % FITQ2_WARP;
	const float *const steps = is_gate_up ? w.row_steps : w.place_steps;
	const int32_t *const code_sums = is_gate_up ? w.row_sums : w.place_sums;
	constexpr uint32_t warps = paired ?
					   FITQ2_PRO_GATE_THREADS / FITQ2_WARP :
					   FITQ2_CHUNK_WARPS;
	const uint32_t rows =
		fitq2_is_pro_chunk ? fitq2_chunk_quantum_rows(count) : count;
#pragma unroll 1
	for (uint32_t row = threadIdx.x / FITQ2_WARP; row < rows;
	     row += warps) {
		/* The padding warp writes only its factors. No operand, centre sum or unit belongs to it. */
		if (fitq2_is_pro_chunk && row >= count) {
#pragma unroll
			for (uint32_t turn = 0; turn < turns; turn++) {
				const uint32_t block = turn * FITQ2_WARP + lane;
				if (block < call.blocks)
					call.quanta[fitq2_chunk_quantum_index(
						row, block, call.blocks)] = 0;
			}
			continue;
		}
		const uint64_t begin =
			(uint64_t)fitq2_chunk_operand<is_gate_up>(w, first,
								  count, row) *
			call.blocks;
		float own_steps[turns], unit = call.record.step_floor;
#pragma unroll
		for (uint32_t turn = 0; turn < turns; turn++) {
			const uint32_t block = turn * FITQ2_WARP + lane;
			own_steps[turn] = block < call.blocks ?
						  steps[begin + block] :
						  0.0f;
		}
		if constexpr (!is_gate_up) {
			float largest = own_steps[0];
#pragma unroll
			for (uint32_t turn = 1u; turn < turns; turn++)
				largest = fmaxf(largest, own_steps[turn]);
			unit = fitq2_unit(__uint_as_float(__reduce_max_sync(
				FITQ2_WARP_LANES, __float_as_uint(largest))));
		}
		int32_t total = 0;
#pragma unroll
		for (uint32_t turn = 0; turn < turns; turn++) {
			const uint32_t block = turn * FITQ2_WARP + lane;
			if (block >= call.blocks)
				continue;
			const int32_t quantum =
				fitq2_quantum(own_steps[turn], unit);
			call.quanta[fitq2_chunk_quantum_index(row, block,
							      call.blocks)] =
				FITQ2_TWICE * quantum;
			total += quantum * code_sums[begin + block];
		}
		total = __reduce_add_sync(FITQ2_WARP_LANES, total);
		if (lane == 0) {
			call.sums[row] = total;
			call.units[row] = unit;
		}
	}
}
/* The rows of a run from pair `first` on: where their codes are, and fitq2_chunk_quanta */
template <uint32_t groups, bool is_gate_up, bool paired>
__device__ __forceinline__ void
fitq2_chunk_rows_of(struct fitq2_chunk_rows<groups> &rows,
		    const struct fitq2_chunk_call &call, uint32_t first,
		    uint32_t count)
{
	using of = fitq2_chunk_rows<groups>;
	const struct fitq2_workspace &w = call.w;
#pragma unroll
	for (uint32_t copy = 0; copy < of::copies; copy++) {
		const uint32_t at = copy * FITQ2_CHUNK_THREADS + threadIdx.x,
			       row = at / of::tiles;
		rows.is_copied[copy] =
			(!paired || of::copies == 1u ||
			 threadIdx.x < FITQ2_CHUNK_THREADS) &&
			(of::is_shared_out || at < of::block_values) &&
			row / FITQ2_GROUP_ROWS * FITQ2_GROUP_ROWS < count;
		rows.from[copy] = (is_gate_up ? w.row_codes : w.place_codes) +
				  (uint64_t)fitq2_chunk_operand<is_gate_up>(
					  w, first, count, row) *
					  call.blocks * FITQ2_BLOCK +
				  at % of::tiles * FITQ2_TILE;
	}
	fitq2_chunk_quanta<is_gate_up, paired>(call, first, count);
}

/* ---- a product ---- */

template <uint32_t code, bool is_gate_up>
constexpr bool fitq2_chunk_sum_is_wide =
	is_gate_up ? FITQ2_NORMED_SUM_MOST(fitq2_chunk_code<code>::centre_x2) >
			     INT32_MAX :
		     FITQ2_ROW_SUM_MOST(fitq2_chunk_code<code>::centre_x2,
					FITQ2_DOWN_INPUTS) > INT32_MAX;

/* A lane's sums of a row of cells as its outputs from `output` of the 128 on, for the rows from `column` of its groups,
 * a tile's beside each other, four of a segment at a time: gate's or up's to `values`, down's to their pairs' */
template <uint32_t code, uint32_t own_groups, bool is_gate_up,
	  bool vector_store = false, typename whole>
__device__ __forceinline__ void fitq2_chunk_outputs(
	const struct fitq2_chunk_call &call,
	const whole (
		&sums)[own_groups][fitq2_chunk_code<code>::pairs][FITQ2_SUMS],
	const float *row_scales, uint32_t first, uint32_t count,
	uint32_t first_group, uint32_t column, uint32_t output,
	uint32_t row_of_cells, float4 *values)
{
	using of = fitq2_chunk_code<code>;
	constexpr bool is_wide = fitq2_chunk_sum_is_wide<code, is_gate_up>;
#pragma unroll
	for (uint32_t own = 0; own < own_groups; own++) {
#pragma unroll
		for (uint32_t which = 0; which < FITQ2_COLUMNS; which++) {
			const uint32_t row =
				(first_group + own) * FITQ2_GROUP_ROWS +
				column + which;
			if (row >= count)
				continue;
			const float unit = is_gate_up ? call.record.step_floor :
							call.units[row];
			const whole centre =
				(whole)of::centre_x2 * (whole)call.sums[row];
			const auto value = [&](whole sum, float row_scale) {
				if constexpr (is_wide)
					return fitq2_wide_output(
						sum - centre, unit, row_scale);
				else
					return fitq2_output(
						(int32_t)(sum - centre), unit,
						row_scale);
			};
#pragma unroll
			for (uint32_t pair = 0; pair < of::pairs;
			     pair += FITQ2_PAIR) {
				const uint32_t at = output + pair * FITQ2_PAIR;
				const float4 scale =
					*(const float4 *)(row_scales + at);
				const whole *const low = sums[own][pair] +
							 which,
						   *const high =
							   sums[own][pair + 1u] +
							   which;
				const float4 made = {
					value(low[0], scale.x),
					value(low[FITQ2_COLUMNS], scale.y),
					value(high[0], scale.z),
					value(high[FITQ2_COLUMNS], scale.w)
				};
				if constexpr (is_gate_up)
					values[row * FITQ2_ROW_VALUES +
					       at / FITQ2_LANE_VALUES] = made;
				else if constexpr (vector_store) {
					/* Each cell is aligned and at is a multiple of four.
					 * A float4 assignment here can become four scalar stores. */
					float *const dest =
						call.w.down_outputs +
						(uint64_t)(first + row) *
							FITQ2_MOE_HIDDEN +
						row_of_cells * FITQ2_BLOCK + at;
					asm volatile(
						"st.global.v4.f32 [%0], {%1,%2,%3,%4};" ::
							"l"(dest),
						"f"(made.x), "f"(made.y),
						"f"(made.z), "f"(made.w)
						: "memory");
				} else
					*(float4 *)(call.w.down_outputs +
						    (uint64_t)(first + row) *
							    FITQ2_MOE_HIDDEN +
						    row_of_cells * FITQ2_BLOCK +
						    at) = made;
			}
		}
	}
}

/* One matrix over a run of `count` rows from pair `first` on: gate's or up's outputs to `values`, down's to their
 * pairs'. beside: the calling warps' side has all of the rows */
template <uint32_t code, uint32_t groups, bool is_gate_up, bool paired>
__device__ __forceinline__ void
fitq2_chunk_product(const struct fitq2_chunk_call &call,
		    const struct fitq2_chunk_rows<groups> &rows, uint64_t entry,
		    uint32_t first, uint32_t count, float4 *values, bool beside)
{
	using of = fitq2_chunk_code<code>;
	constexpr bool is_wide = fitq2_chunk_sum_is_wide<code, is_gate_up>;
	using whole = std::conditional_t<is_wide, int64_t, uint32_t>;
	constexpr uint32_t own_groups = groups / of::sides;
	const uint32_t warp = paired ? threadIdx.x % FITQ2_CHUNK_THREADS /
					       FITQ2_WARP :
				       threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP,
		       tile = lane / FITQ2_LANE_TILES,
		       column = lane % FITQ2_LANE_TILES * FITQ2_COLUMNS,
		       segment = warp % of::segments,
		       first_group = beside ? 0u :
					      warp / of::segments * own_groups;
	const uint32_t inputs = call.blocks * FITQ2_BLOCK,
		       outputs = is_gate_up ? call.record.intermediate :
					      FITQ2_MOE_HIDDEN;
	const uint32_t *const matrix =
		(const uint32_t *)(call.arena +
				   EXPERT_SCALE_MATRIX_OFFSET(entry));
	const float *const row_scales =
		(const float *)(matrix + (uint64_t)(inputs / FITQ2_TILE) *
						 (outputs / FITQ2_TILE) *
						 of::tile_words) +
		blockIdx.x * FITQ2_BLOCK;
	constexpr uint32_t cell_words =
		FITQ2_CELL_TILES * FITQ2_CELL_TILES * of::tile_words;
	const uint32_t *cell = matrix +
			       (uint64_t)blockIdx.x * call.blocks * cell_words +
			       lane * FITQ2_LANE_WORDS;
	whole sums[own_groups][of::pairs][FITQ2_SUMS] = {};
	struct fitq2_segment<code> next;
	/* Ask a block later where two segments beside 64 rows of wide sums would spill. */
	constexpr bool is_immediate =
		is_wide && groups == FITQ2_TALL_RUN && is_gate_up && !paired &&
		(CHECKING_HOOKS_ENABLED || code == FITQ2_FQ5P5);
	if constexpr (!is_immediate)
		next.ask(cell, segment);
	/* A warp with one group of rows reads their codes itself, a lane two of one row's fours: nothing is staged and
	 * the block's threads meet once, for the quanta. A lane without a row reads the first pair's, for no output. */
	constexpr bool is_direct = is_gate_up && own_groups == 1u && !paired;
	const uint4 *codes = nullptr;
	if constexpr (is_direct) {
		const uint32_t row = first_group * FITQ2_GROUP_ROWS +
				     lane / FITQ2_LANE_TILES,
			       place = first + (row < count ? row : 0u);
		codes = (const uint4 *)(call.w.row_codes +
					(uint64_t)(call.w.pairs[place]
							   .pair_index /
						   FITQ2_MOE_ROUTES) *
						inputs) +
			lane % FITQ2_LANE_TILES;
		__syncthreads();
	} else {
		rows.stage(call.staged, 0, 0);
	}
#pragma unroll 1
	for (uint32_t block = 0; block < call.blocks; block++) {
		if constexpr (is_immediate)
			next.ask(cell, segment);
		const struct fitq2_segment<code> now = next;
		cell += cell_words;
		if constexpr (!is_immediate) {
			if (block + 1u < call.blocks)
				next.ask(cell, segment);
			next.hold();
		} else {
			now.hold();
		}
		if constexpr (!is_direct) {
			if (block + 1u < call.blocks)
				rows.stage(call.staged, block + 1u,
					   (block + 1u) % FITQ2_STAGED_BLOCKS);
			else
				asm volatile("cp.async.commit_group;" ::
						     : "memory");
			asm volatile("cp.async.wait_group 1;" ::: "memory");
			__syncthreads();
		}
		uint32_t factors[FITQ2_TILES_A_LANE][of::tile_factors];
#pragma unroll
		for (uint32_t which = 0; which < FITQ2_TILES_A_LANE; which++)
			fitq2_segment_factors<code>(
				factors[which], now.words[which],
				now.before[which],
				std::make_index_sequence<of::tile_factors>{});
		const uint4 *const staged =
			call.staged +
			block % FITQ2_STAGED_BLOCKS *
				fitq2_chunk_rows<groups>::block_values;
#pragma unroll
		for (uint32_t own = 0; own < own_groups; own++) {
			const uint32_t group = first_group + own;
			if (group * FITQ2_GROUP_ROWS >= count)
				break;
			const uint4 *const fed =
				is_direct ?
					codes + block * (FITQ2_BLOCK /
							 FITQ2_VALUES_BYTES) :
					staged +
						group * FITQ2_TILES_A_LANE *
							FITQ2_WARP +
						lane;
			const uint4 fed_of[FITQ2_TILES_A_LANE] = {
				fed[0],
				fed[is_direct ? FITQ2_LANE_TILES : FITQ2_WARP]
			};
			const int2 twice =
				*(const int2 *)(call.quanta +
						(group * call.blocks + block) *
							FITQ2_GROUP_ROWS +
						column);
#pragma unroll
			for (uint32_t pair = 0; pair < of::pairs; pair++) {
				uint32_t part[FITQ2_SUMS] = {};
#pragma unroll
				for (uint32_t which = 0;
				     which < FITQ2_TILES_A_LANE; which++) {
					fitq2_multiply(
						part,
						factors[which] +
							pair * FITQ2_FACTOR_WORDS,
						fed_of[which].x,
						fed_of[which].y);
					fitq2_multiply(
						part,
						factors[which] +
							(of::pairs + pair) *
								FITQ2_FACTOR_WORDS,
						fed_of[which].z,
						fed_of[which].w);
				}
#pragma unroll
				for (uint32_t at = 0; at < FITQ2_SUMS; at++) {
					const int32_t quantum =
						at % FITQ2_COLUMNS == 0 ?
							twice.x :
							twice.y;
					if constexpr (is_wide)
						sums[own][pair][at] +=
							(int64_t)(int32_t)
								part[at] *
							quantum;
					else
						sums[own][pair][at] +=
							part[at] *
							(uint32_t)quantum;
				}
			}
		}
	}
	if constexpr (is_gate_up)
		__syncthreads(); /* up's outputs take the staged codes' place */
	const uint32_t output =
		tile * FITQ2_TILE + segment * of::pairs * FITQ2_PAIR;
	fitq2_chunk_outputs<code, own_groups, is_gate_up>(
		call, sums, row_scales, first, count, first_group, column,
		output, blockIdx.x, values);
	__syncthreads();
}

/* A run of `count` rows from pair `first` on through down's rows of cells first_cells to end_cells. The rows' codes
 * come once and stay for all of them; a row's first cell is asked for in the last pass of the one before it */
template <uint32_t code, uint32_t groups, bool is_slice, bool vector_store>
__device__ __forceinline__ void
fitq2_chunk_held(const struct fitq2_chunk_call &call,
		 const struct fitq2_chunk_rows<groups> &rows, uint32_t first,
		 uint32_t count, uint32_t first_cells, uint32_t end_cells)
{
	using of = fitq2_chunk_code<code>;
	constexpr bool is_wide = fitq2_chunk_sum_is_wide<code, false>;
	using whole = std::conditional_t<is_wide, int64_t, uint32_t>;
	constexpr uint32_t own_groups = groups / of::sides,
			   half_factors = of::pairs * FITQ2_FACTOR_WORDS,
			   cell_words = FITQ2_CELL_TILES * FITQ2_CELL_TILES *
					of::tile_words;
	const uint32_t warp = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP,
		       tile = lane / FITQ2_LANE_TILES,
		       column = lane % FITQ2_LANE_TILES * FITQ2_COLUMNS,
		       segment = warp % of::segments,
		       side = warp / of::segments;
	/* A short run of a narrow code leaves one side without rows: there both of class 80's sides take all the rows,
	 * each through half of the cells: only for a tensor split's slices in the chunks measured */
	const bool is_halved = !fitq2_is_pro_chunk && of::sides == FITQ2_PAIR &&
			       is_slice &&
			       count <= own_groups * FITQ2_GROUP_ROWS;
	static_assert(FITQ2_CHUNK_HELD_CELLS % FITQ2_PAIR == 0 &&
			      FITQ2_MOE_HIDDEN / FITQ2_BLOCK %
					      FITQ2_CHUNK_HELD_CELLS ==
				      0,
		      "every block has two halves of its cells");
	if (is_halved) {
		constexpr uint32_t half_cells =
			FITQ2_CHUNK_HELD_CELLS / FITQ2_PAIR;
		first_cells += side * half_cells;
		end_cells = first_cells + half_cells;
	}
	const uint32_t first_group = is_halved ? 0u : side * own_groups;
	const uint32_t *const matrix =
		(const uint32_t *)(call.arena + EXPERT_SCALE_MATRIX_OFFSET(
							call.tile.down_offset));
	const float *const row_scales =
		(const float *)(matrix +
				(uint64_t)(FITQ2_MOE_HIDDEN / FITQ2_BLOCK) *
					call.blocks * cell_words);
	const uint32_t *cell =
		matrix + (uint64_t)first_cells * call.blocks * cell_words +
		lane * FITQ2_LANE_WORDS;
	struct fitq2_segment<code> next;
	next.ask(cell, segment);
#pragma unroll 1
	for (uint32_t block = 0; block < call.blocks; block++)
		rows.stage(call.staged, block, block);
	asm volatile("cp.async.wait_all;" ::: "memory");
	__syncthreads();
#pragma unroll 1
	for (uint32_t cells = first_cells; cells < end_cells; cells++) {
		whole sums[own_groups][of::pairs][FITQ2_SUMS] = {};
#pragma unroll 1
		for (uint32_t block = 0; block < call.blocks; block++) {
			const struct fitq2_segment<code> now = next;
			/* a row's cells lie behind the one's before it */
			cell += cell_words;
			if (block + 1u < call.blocks || cells + 1u < end_cells)
				next.ask(cell, segment);
			next.hold();
			const uint2 *const fed =
				(const uint2
					 *)(call.staged +
					    block * fitq2_chunk_rows<groups>::
							    block_values +
					    first_group * FITQ2_TILES_A_LANE *
						    FITQ2_WARP +
					    lane);
			uint32_t parts[own_groups][of::pairs][FITQ2_SUMS] = {};
			/* a quarter of the block's inputs. The next one's first factors are decoded while this one's
			 * multiplies are on their way */
			const auto quarter = [&](auto tile_of, auto half_of) {
				constexpr uint32_t
					which = decltype(tile_of)::value,
					half = decltype(half_of)::value;
				uint32_t factors[half_factors];
				fitq2_segment_factors<code, half * half_factors>(
					factors, now.words[which],
					now.before[which],
					std::make_index_sequence<half_factors>{});
#pragma unroll
				for (uint32_t own = 0; own < own_groups;
				     own++) {
					if (fitq2_is_pro_chunk &&
					    (first_group + own) *
							    FITQ2_GROUP_ROWS >=
						    count)
						break;
					const uint2 codes =
						fed[(own * FITQ2_TILES_A_LANE +
						     which) *
							    FITQ2_WARP *
							    FITQ2_HALVES +
						    half];
#pragma unroll
					for (uint32_t pair = 0;
					     pair < of::pairs; pair++)
						fitq2_multiply(
							parts[own][pair],
							factors +
								pair * FITQ2_FACTOR_WORDS,
							codes.x, codes.y);
				}
			};
			using first_of = std::integral_constant<uint32_t, 0>;
			using second_of = std::integral_constant<uint32_t, 1u>;
			quarter(first_of{}, first_of{});
			quarter(first_of{}, second_of{});
			quarter(second_of{}, first_of{});
			quarter(second_of{}, second_of{});
#pragma unroll
			for (uint32_t own = 0; own < own_groups; own++) {
				if (fitq2_is_pro_chunk &&
				    (first_group + own) * FITQ2_GROUP_ROWS >=
					    count)
					break;
				const int2 twice = *(
					const int2 *)(call.quanta +
						      ((first_group + own) *
							       call.blocks +
						       block) *
							      FITQ2_GROUP_ROWS +
						      column);
#pragma unroll
				for (uint32_t at = 0;
				     at < of::pairs * FITQ2_SUMS; at++) {
					const uint32_t pair = at / FITQ2_SUMS,
						       sum = at % FITQ2_SUMS;
					const int32_t quantum =
						sum % FITQ2_COLUMNS == 0 ?
							twice.x :
							twice.y;
					whole &all = sums[own][pair][sum];
					if constexpr (is_wide)
						all += (int64_t)(int32_t)
							       parts[own][pair]
								    [sum] *
						       quantum;
					else
						all += parts[own][pair][sum] *
						       (uint32_t)quantum;
				}
			}
		}
		fitq2_chunk_outputs<code, own_groups, false, vector_store>(
			call, sums, row_scales + cells * FITQ2_BLOCK, first,
			count, first_group, column,
			tile * FITQ2_TILE + segment * of::pairs * FITQ2_PAIR,
			cells, nullptr);
	}
	__syncthreads();
}

/* A tile's pairs through its down matrix, the rows' codes held */
template <uint32_t code, uint32_t groups, bool is_slice, bool vector_store>
__device__ __forceinline__ void
fitq2_chunk_held_tile(const struct fitq2_chunk_call &call)
{
	constexpr uint32_t rows_a_run = groups * FITQ2_GROUP_ROWS;
	constexpr bool is_one_run = rows_a_run >= WIDE_TILE_PAIRS;
	const uint32_t first_cells = blockIdx.x * FITQ2_CHUNK_HELD_CELLS,
		       end_cells =
			       min(first_cells + FITQ2_CHUNK_HELD_CELLS,
				   (uint32_t)(FITQ2_MOE_HIDDEN / FITQ2_BLOCK));
#pragma unroll 1
	for (uint32_t begin = 0; begin < call.tile.pair_count;
	     begin += rows_a_run) {
		const uint32_t first = call.tile.first_pair + begin,
			       count = is_one_run ?
					       call.tile.pair_count :
					       min(call.tile.pair_count - begin,
						   rows_a_run);
		struct fitq2_chunk_rows<groups> rows;
		fitq2_chunk_rows_of<groups, false, false>(rows, call, first,
							  count);
		fitq2_chunk_held<code, groups, is_slice, vector_store>(
			call, rows, first, count, first_cells, end_cells);
		if constexpr (is_one_run)
			break;
	}
}

/* A tile's pairs through its matrices: gate and up to the places' operands, or down to the pairs' outputs */
template <uint32_t code, uint32_t groups, bool is_gate_up, bool paired,
	  bool is_slice>
__device__ __forceinline__ void
fitq2_chunk_tile(const struct fitq2_chunk_call &call)
{
	constexpr uint32_t rows_a_run = groups * FITQ2_GROUP_ROWS;
	const struct wide_expert_tile &tile = call.tile;
	const uint32_t inner = call.record.intermediate;
	struct fitq2_place place = {};
	if constexpr (is_gate_up)
		place = { fitq2_matrix_of(tile.gate_offset, FITQ2_MOE_HIDDEN,
					  inner)
				  .output_signs,
			  fitq2_matrix_of(tile.up_offset, FITQ2_MOE_HIDDEN,
					  inner)
				  .output_signs,
			  fitq2_matrix_of(tile.down_offset, inner,
					  FITQ2_MOE_HIDDEN)
				  .input_signs,
			  1u, 0 };
#pragma unroll 1
	for (uint32_t begin = 0; begin < tile.pair_count; begin += rows_a_run) {
		const uint32_t first = tile.first_pair + begin,
			       count = min(tile.pair_count - begin, rows_a_run);
		struct fitq2_chunk_rows<groups> rows;
		fitq2_chunk_rows_of<groups, is_gate_up, paired>(rows, call,
								first, count);
		/* The two halves of a paired block read the same staged codes, a warp group a matrix. So do class 80's
		 * two sides of a narrow code's tall run, or of a slice's, where the first has all of its rows: the
		 * second takes up. The barrier before a product's outputs keeps up's from the codes' place until both
		 * have used them. */
		constexpr uint32_t sides = fitq2_chunk_code<code>::sides;
		const bool beside = !fitq2_is_pro_chunk && is_gate_up &&
				    !paired && is_slice &&
				    sides == FITQ2_PAIR &&
				    count <= rows_a_run / sides;
		const uint32_t own =
			beside ? threadIdx.x /
					 (FITQ2_CHUNK_THREADS / FITQ2_PAIR) :
			paired ? threadIdx.x / FITQ2_CHUNK_THREADS :
				 0u;
#pragma unroll 1
		for (uint32_t projection = own;
		     projection < (is_gate_up ? FITQ2_MOE_PROJECTIONS : 1u);
		     projection += (paired || beside) ? FITQ2_MOE_PROJECTIONS :
							1u)
			fitq2_chunk_product<code, groups, is_gate_up, paired>(
				call, rows,
				!is_gate_up	? tile.down_offset :
				projection == 0 ? tile.gate_offset :
						  tile.up_offset,
				first, count,
				projection == 0 ? call.values[0] :
						  call.values[1],
				beside);
		if constexpr (is_gate_up) {
			const uint32_t lane = threadIdx.x % FITQ2_WARP;
#pragma unroll 1
			for (uint32_t row = threadIdx.x / FITQ2_WARP;
			     row < count;
			     row +=
			     paired ? FITQ2_PRO_GATE_THREADS / FITQ2_WARP :
				      FITQ2_CHUNK_WARPS) {
				const uint32_t at =
					row * FITQ2_ROW_VALUES + lane;
				const float4 gated = call.values[0][at],
					     upped = call.values[1][at];
				float gate[FITQ2_LANE_VALUES] = { gated.x,
								  gated.y,
								  gated.z,
								  gated.w },
				      up[FITQ2_LANE_VALUES] = {
					      upped.x, upped.y, upped.z, upped.w
				      };
				fitq2_place_block(call.record, call.w,
						  call.arena, place,
						  first + row, blockIdx.x, gate,
						  up);
			}
			__syncthreads();
		}
	}
}

/* The routes of a tile's pairs: one block's of the tile */
__device__ __forceinline__ void
fitq2_chunk_routes(const struct fitq2_moe_record &record,
		   const struct fitq2_workspace &w,
		   const struct wide_expert_tile &tile)
{
	if (threadIdx.x >= tile.pair_count)
		return;
	const uint32_t place = tile.first_pair + threadIdx.x;
	const struct wide_pair pair = w.pairs[place];
	LINEAR_DEVICE_CHECK(pair.pair_index < w.place_count);
	w.routes[pair.pair_index] = { fitq2_matrix_of(tile.down_offset,
						      record.intermediate,
						      FITQ2_MOE_HIDDEN)
					      .output_signs,
				      pair.route_weight, place };
}

/* is_slice selects short tiles and the narrow codes' division of work on class 80. */
template <uint32_t set, uint32_t groups, enum fitq2_chunk_form form,
	  bool is_slice = false, bool vector_store = false>
__device__ __forceinline__ void
fitq2_chunk_block(const struct fitq2_moe_record &record, unsigned char *arena,
		  char *shared)
{
	constexpr bool is_gate_up = form == FITQ2_CHUNK_GATE_UP ||
				    form == FITQ2_CHUNK_GATE_BESIDE_UP;
	if (blockIdx.y >= record.tile_count)
		return;
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	const struct wide_expert_tile tile = w.tiles[blockIdx.y];
	const uint32_t code = EXPERT_SCALE_ENTRY_CODE(
		is_gate_up ? tile.gate_offset : tile.down_offset);
	if (!fitq2_chunk_takes(record.codes, code, tile.pair_count))
		return;
	LINEAR_DEVICE_CHECK(tile.pair_count <= WIDE_TILE_PAIRS &&
			    tile.first_pair + tile.pair_count <=
				    w.place_count &&
			    (!is_gate_up ||
			     EXPERT_SCALE_ENTRY_CODE(tile.up_offset) == code));
	const uint32_t blocks =
		(is_gate_up ? FITQ2_MOE_HIDDEN : record.intermediate) /
		FITQ2_BLOCK;
	const struct fitq2_chunk_shared parts =
		form == FITQ2_CHUNK_DOWN_HELD ?
			fitq2_chunk_held_shared_of(groups, blocks) :
			fitq2_chunk_shared_of(groups, blocks, is_gate_up);
	const struct fitq2_chunk_call call = {
		record,
		w,
		arena,
		tile,
		(uint4 *)shared,
		{ (float4 *)(shared + parts.gate_values), (float4 *)shared },
		(int32_t *)(shared + parts.quanta),
		(int32_t *)(shared + parts.sums),
		(float *)(shared + parts.units),
		blocks
	};
	/* gate beside up takes every register, so its routes come last */
	constexpr bool are_last = form == FITQ2_CHUNK_GATE_BESIDE_UP;
	if (is_gate_up && !are_last && blockIdx.x == 0)
		fitq2_chunk_routes(record, w, tile);
	const auto run = [&](auto of_code) {
		constexpr uint32_t which = decltype(of_code)::value;
		if constexpr ((set >> which & 1u) != 0) {
			const auto in_runs_of = [&](auto of_groups) {
				constexpr uint32_t own =
					decltype(of_groups)::value;
				if constexpr (form == FITQ2_CHUNK_DOWN_HELD)
					fitq2_chunk_held_tile<which, own,
							      is_slice,
							      vector_store>(
						call);
				else
					fitq2_chunk_tile<
						which, own, is_gate_up,
						form == FITQ2_CHUNK_GATE_BESIDE_UP,
						is_slice>(call);
			};
			/* a slice's tile that one group holds, or two of down's, takes no others through the matrix */
			if constexpr (is_slice &&
				      groups == FITQ2_CHUNK_GROUPS &&
				      which >= FITQ2_FQ2 &&
				      which <= FITQ2_FQ4) {
				using one =
					std::integral_constant<uint32_t,
							       FITQ2_SHORT_RUN>;
				using two = std::integral_constant<
					uint32_t, FITQ2_SHORT_RUN_OF_PAIRS>;
				if (tile.pair_count <=
				    one::value * FITQ2_GROUP_ROWS)
					return in_runs_of(one{});
				if constexpr (!is_gate_up)
					if (tile.pair_count <=
					    two::value * FITQ2_GROUP_ROWS)
						return in_runs_of(two{});
			}
			in_runs_of(std::integral_constant<uint32_t, groups>{});
		}
	};
#define FITQ2_CHUNK_CASE(which)                                 \
	case which:                                             \
		run(std::integral_constant<uint32_t, which>{}); \
		break;
	switch (code) {
		FITQ2_CHUNK_CASE(FITQ2_FQ0P5)
		FITQ2_CHUNK_CASE(FITQ2_FQ0P75)
		FITQ2_CHUNK_CASE(FITQ2_FQ1)
		FITQ2_CHUNK_CASE(FITQ2_FQ1P25)
		FITQ2_CHUNK_CASE(FITQ2_FQ1P5)
		FITQ2_CHUNK_CASE(FITQ2_FQ1P75)
		FITQ2_CHUNK_CASE(FITQ2_FQ2)
		FITQ2_CHUNK_CASE(FITQ2_FQ2P5)
		FITQ2_CHUNK_CASE(FITQ2_FQ3)
		FITQ2_CHUNK_CASE(FITQ2_FQ3P5)
		FITQ2_CHUNK_CASE(FITQ2_FQ4)
		FITQ2_CHUNK_CASE(FITQ2_FQ4P5)
		FITQ2_CHUNK_CASE(FITQ2_FQ5)
		FITQ2_CHUNK_CASE(FITQ2_FQ5P5)
		FITQ2_CHUNK_CASE(FITQ2_FQ6)
		FITQ2_CHUNK_CASE(FITQ2_PLAIN_CODE)
	default:
		break;
	}
#undef FITQ2_CHUNK_CASE
	if (are_last && blockIdx.x == 0)
		fitq2_chunk_routes(record, w, tile);
}

#define FITQ2_CHUNK_KERNEL(name, set, groups, resident, ...)                   \
	extern "C" __global__ void __launch_bounds__(FITQ2_CHUNK_THREADS,      \
						     resident)                 \
		name(struct fitq2_moe_record record, unsigned char *arena)     \
	{                                                                      \
		extern __shared__ __align__(FITQ2_VALUES_BYTES) char shared[]; \
		fitq2_chunk_block<set, groups, __VA_ARGS__>(record, arena,     \
							    shared);           \
	}

/* The PRO streams down one row of cells at a time. Eight groups leave room for three stages. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == FITQ2_PRO_ARCHITECTURE
#define FITQ2_PRO_CHUNK(name, set, form, threads, groups)                      \
	extern "C" __global__ void __launch_bounds__(threads)                  \
		name(struct fitq2_moe_record record, unsigned char *arena)     \
	{                                                                      \
		extern __shared__ __align__(FITQ2_VALUES_BYTES) char shared[]; \
		fitq2_chunk_block<set, groups, form>(record, arena, shared);   \
	}
#define FITQ2_LONG_KERNEL(name, set, form)
#define FITQ2_SLICE_KERNEL(name, set, groups, resident, form)
#else
#define FITQ2_PRO_CHUNK(name, set, form, threads, groups)
/* Class 80's: a run holds all of a tile's rows, and they share one decode */
#define FITQ2_LONG_KERNEL(name, set, form) \
	FITQ2_CHUNK_KERNEL(name, set, FITQ2_TALL_RUN, FITQ2_TALL_RESIDENT, form)
/* and a tensor split's slices in a chunk's half have kernels of their own */
#define FITQ2_SLICE_KERNEL(name, set, groups, resident, form) \
	FITQ2_CHUNK_KERNEL(name, set, groups, resident, form, true)
#endif

#ifdef FITQ2_CHUNK_GATE_UP_KERNELS
FITQ2_PRO_CHUNK(fitq2_pro_gate_up_fq3_fq4_step, FITQ2_THREE_CODES(FITQ2_FQ3),
		FITQ2_CHUNK_GATE_BESIDE_UP, FITQ2_PRO_GATE_THREADS,
		FITQ2_SHORT_RUN)
#define FITQ2_GATE_UP_KERNELS(name, set, tall_groups, few_groups, resident,   \
			      few_gate_rows)                                  \
	FITQ2_CHUNK_KERNEL(fitq2_chunk_gate_up_##name, set,                   \
			   FITQ2_CHUNK_GROUPS, resident, FITQ2_CHUNK_GATE_UP) \
	FITQ2_CHUNK_KERNEL(fitq2_chunk_gate_up_tall_##name, set, tall_groups, \
			   FITQ2_TALL_RESIDENT, FITQ2_CHUNK_GATE_UP)          \
	FITQ2_PRO_CHUNK(fitq2_pro_gate_up_##name, set,                        \
			FITQ2_CHUNK_GATE_BESIDE_UP, FITQ2_PRO_GATE_THREADS,   \
			FITQ2_PRO_GROUPS)
#define FITQ2_SHORT_GATE_KERNEL(name, set, tall_groups, few_groups, resident, \
				few_gate_rows)                                \
	FITQ2_CHUNK_KERNEL(fitq2_chunk_gate_up_few_##name, set, few_groups,   \
			   resident, FITQ2_CHUNK_GATE_UP)
FITQ2_CHUNK_SETS(FITQ2_GATE_UP_KERNELS)
FITQ2_CHUNK_SHORT_GATE_SETS(FITQ2_SHORT_GATE_KERNEL)
#define FITQ2_ONCE_GATE_UP(name, code)                                   \
	FITQ2_LONG_KERNEL(fitq2_chunk_gate_up_once_##name, 1u << (code), \
			  FITQ2_CHUNK_GATE_UP)
FITQ2_ONCE_CODES(FITQ2_ONCE_GATE_UP)
#define FITQ2_SLICE_GATE_UP(name, set, gate_groups, down_groups, resident) \
	FITQ2_SLICE_KERNEL(fitq2_slice_gate_up_##name, set, gate_groups,   \
			   resident, FITQ2_CHUNK_GATE_UP)
FITQ2_SLICE_SETS(FITQ2_SLICE_GATE_UP)
#define FITQ2_PROMPT_GATE_UP(name, set, resident)                  \
	FITQ2_SLICE_KERNEL(fitq2_chunk_gate_up_beside_##name, set, \
			   FITQ2_TALL_RUN, resident, FITQ2_CHUNK_GATE_UP)
FITQ2_TALL_SLICE_SETS(FITQ2_PROMPT_GATE_UP)
#endif

#ifdef FITQ2_CHUNK_DOWN_KERNELS
FITQ2_PRO_CHUNK(fitq2_pro_down_fq3_fq4_step, FITQ2_THREE_CODES(FITQ2_FQ3),
		FITQ2_CHUNK_DOWN, FITQ2_CHUNK_THREADS, FITQ2_SHORT_RUN)
#define FITQ2_DOWN_KERNELS(name, set, tall_groups, few_groups, resident,     \
			   few_gate_rows)                                    \
	FITQ2_CHUNK_KERNEL(fitq2_chunk_down_##name, set, FITQ2_CHUNK_GROUPS, \
			   resident, FITQ2_CHUNK_DOWN)                       \
	FITQ2_CHUNK_KERNEL(fitq2_chunk_down_held_##name, set,                \
			   FITQ2_CHUNK_GROUPS, resident,                     \
			   FITQ2_CHUNK_DOWN_HELD)                            \
	FITQ2_CHUNK_KERNEL(fitq2_chunk_down_few_##name, set, few_groups,     \
			   resident, FITQ2_CHUNK_DOWN_HELD)                  \
	FITQ2_PRO_CHUNK(fitq2_pro_down_##name, set, FITQ2_CHUNK_DOWN,        \
			FITQ2_CHUNK_THREADS, FITQ2_PRO_GROUPS)
FITQ2_CHUNK_SETS(FITQ2_DOWN_KERNELS)
#define FITQ2_LONG_DOWNS(name, first)                                 \
	FITQ2_LONG_KERNEL(fitq2_chunk_down_tall_##name,               \
			  FITQ2_THREE_CODES(first), FITQ2_CHUNK_DOWN) \
	FITQ2_LONG_KERNEL(fitq2_chunk_down_held_tall_##name,          \
			  FITQ2_THREE_CODES(first), FITQ2_CHUNK_DOWN_HELD)
#define FITQ2_ONCE_DOWN(name, code)                                   \
	FITQ2_LONG_KERNEL(fitq2_chunk_down_once_##name, 1u << (code), \
			  FITQ2_CHUNK_DOWN)
FITQ2_LONG_SETS(FITQ2_LONG_DOWNS)
FITQ2_ONCE_CODES(FITQ2_ONCE_DOWN)
#define FITQ2_SLICE_DOWN(name, set, gate_groups, down_groups, resident) \
	FITQ2_SLICE_KERNEL(fitq2_slice_down_##name, set, down_groups,   \
			   resident, FITQ2_CHUNK_DOWN_HELD)
FITQ2_SLICE_SETS(FITQ2_SLICE_DOWN)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != FITQ2_PRO_ARCHITECTURE
#define FITQ2_VECTOR_DOWN(name, set)                                      \
	FITQ2_CHUNK_KERNEL(fitq2_chunk_down_held_vector_##name, set,      \
			   FITQ2_CHUNK_GROUPS, FITQ2_THREE_BLOCKS,        \
			   FITQ2_CHUNK_DOWN_HELD, true, true)             \
	FITQ2_CHUNK_KERNEL(fitq2_chunk_down_held_vector_tall_##name, set, \
			   FITQ2_TALL_RUN, FITQ2_TALL_RESIDENT,           \
			   FITQ2_CHUNK_DOWN_HELD, false, true)
FITQ2_PROMPT_SETS(FITQ2_VECTOR_DOWN)
#undef FITQ2_VECTOR_DOWN
#endif
#define FITQ2_TALL_SLICE_DOWN(name, set, resident)            \
	FITQ2_SLICE_KERNEL(fitq2_slice_down_tall_##name, set, \
			   FITQ2_CHUNK_GROUPS, resident,      \
			   FITQ2_CHUNK_DOWN_HELD)
FITQ2_TALL_SLICE_SETS(FITQ2_TALL_SLICE_DOWN)
#define FITQ2_PROMPT_DOWN(name, set)                               \
	FITQ2_SLICE_KERNEL(fitq2_chunk_down_short_##name, set,     \
			   FITQ2_CHUNK_GROUPS, FITQ2_THREE_BLOCKS, \
			   FITQ2_CHUNK_DOWN)
FITQ2_PROMPT_SETS(FITQ2_PROMPT_DOWN)

/* ---- the rows' operands and their sums ---- */

extern "C" __global__ void __launch_bounds__(FITQ2_TABLE_THREADS)
	fitq2_chunk_operands(struct fitq2_moe_record record,
			     unsigned char *arena)
{
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	const uint32_t row = blockIdx.x, warp = threadIdx.x / FITQ2_WARP;
	if (row >= record.row_count)
		return;
	if (threadIdx.x < FITQ2_MOE_ROUTES)
		w.routes[row * FITQ2_MOE_ROUTES + threadIdx.x] = {
			record.input_signs_offset, 0.0f, FITQ2_MOE_NO_PLACE
		};
#pragma unroll 1
	for (uint32_t block = 0; block < FITQ2_ROW_WARP_BLOCKS; block++)
		fitq2_row_block(record, w, arena, row,
				warp * FITQ2_ROW_WARP_BLOCKS + block);
}

/* A row's six routes at once: a route of no place adds nothing to the sums, by numbers instead of by a branch, so
 * that every route's values are on their way together */
extern "C" __global__ void __launch_bounds__(FITQ2_COMBINE_THREADS)
	fitq2_chunk_combine(struct fitq2_moe_record record,
			    unsigned char *arena)
{
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	const uint32_t blocks = FITQ2_MOE_HIDDEN / FITQ2_BLOCK,
		       lane = threadIdx.x % FITQ2_WARP,
		       task = blockIdx.x *
				      (FITQ2_COMBINE_THREADS / FITQ2_WARP) +
			      threadIdx.x / FITQ2_WARP,
		       row = task / blocks,
		       first = task % blocks * FITQ2_BLOCK +
			       lane * FITQ2_LANE_VALUES;
	if (row >= record.row_count)
		return;
	float sums[FITQ2_LANE_VALUES] = {};
#pragma unroll
	for (uint32_t slot = 0; slot < FITQ2_MOE_ROUTES; slot++) {
		const struct fitq2_route route =
			w.routes[row * FITQ2_MOE_ROUTES + slot];
		const bool is_routed = route.place != FITQ2_MOE_NO_PLACE;
		const float4 stored = ((const float4 *)w.down_outputs)
			[((uint64_t)(is_routed ? route.place : 0u) *
				  FITQ2_MOE_HIDDEN +
			  first) /
			 FITQ2_LANE_VALUES];
		float values[FITQ2_LANE_VALUES] = { is_routed ? stored.x : 0.0f,
						    is_routed ? stored.y : 0.0f,
						    is_routed ? stored.z : 0.0f,
						    is_routed ? stored.w :
								0.0f };
		fitq2_route_add(route, arena, first, values, sums);
	}
	fitq2_row_put(record, arena, (uint64_t)row * FITQ2_MOE_HIDDEN + first,
		      sums);
}
#endif

#endif
