/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_ring.cuh: the words of a FITQ 2.0 cell, a ring of bits a tile, decoded in place into the 4-bit factors
 * of a warp's products of 128 outputs with a row's INT8 operand, on the tensor cores.
 *
 * Contract:
 *   - The words lie in the card's order (formats/fitq/fitq2_order.h): lane 4 g + t has output tile g of the warp's
 *     eight and of an activation block the input tiles t and t + 4. A HALF is what a lane reads of one of the two,
 *     tile_words words, 64 inputs of the warp's 128 outputs.
 *   - Codes of up to two fine bits and three coarse nibbles, fq0p5 to fq4p5: their sums fit in 32 bits (fitq2_math.h)
 *     over the experts' inputs. A stored field goes into u4 x u4 products as it is: `twice` words have both nibbles of
 *     a byte for one input (two coarse nibbles of a value), `once` words a nibble an input.
 *   - The second factor's columns are a block's low digits, high digits (offset by 8, so a digit is 0 to 15) and ones,
 *     which take the offset back.
 */
#ifndef KERNEL_FITQ2_RING_CUH
#define KERNEL_FITQ2_RING_CUH

#include <limits.h>
#include <stdint.h>

#include "engine/formats/fitq/fitq2_code_shapes.h"
#include "engine/formats/fitq/fitq2_order.h"
#include "engine/library/fitq2/fitq2_math.h"
#include "engine/library/fitq2/fitq2_step_records.h"

#define FITQ2_HALVES 2u /* of a block */
#define FITQ2_WORD_BITS 32u
#define FITQ2_BYTE_BITS 8u
#define FITQ2_PAIR_ROWS 2u /* output rows a lane feeds of a product */
#define FITQ2_ROW_PAIRS 8u /* of a tile */
#define FITQ2_FACTORS \
	4u /* registers of a first factor; sums of a product a lane */
#define FITQ2_FED 4u /* words of 16 inputs' codes */
#define FITQ2_LOWS 0x0F0F0F0Fu
#define FITQ2_BYTES_OF_ONE 0x01010101u
#define FITQ2_BYTES_OF_EIGHT 0x08080808u
#define FITQ2_BOTH_NIBBLES 0x11u
#define FITQ2_UPPER_PAIRS 0xCCCCCCCCu
#define FITQ2_UPPER_BITS 0x88888888u
#define FITQ2_LOWER_BITS 0x55555555u
#define FITQ2_SHORT_STATE 24u
#define FITQ2_SHORT_MASK 0xFFFFFFu
#define FITQ2_PAIR_SHIFT 2u
/* a pair's or a ternary value's field stands two bits up in its nibble: the sums four times theirs */
#define FITQ2_RAISED_SHIFT 2u
#define FITQ2_DIGIT 16u /* a high digit's weight */
#define FITQ2_OFFSET 128u /* of the codes: what the ones take back */

#define FITQ2_QUADS 4u /* of an output's 16 inputs */
#define FITQ2_TILE_HALF (FITQ2_TILE / FITQ2_TWICE)

/* A first factor's registers and a lane's four sums of a product */
enum fitq2_factor {
	FITQ2_FACTOR_A,
	FITQ2_FACTOR_B,
	FITQ2_FACTOR_C,
	FITQ2_FACTOR_D
};
/* A step's place among FITQ2_PHASES */
enum fitq2_phase { FITQ2_PHASE_0, FITQ2_PHASE_1, FITQ2_PHASE_2, FITQ2_PHASE_3 };
/* The second factor's columns, by a lane's group; the last of four is zero */
enum fitq2_column {
	FITQ2_LOW_DIGITS,
	FITQ2_HIGH_DIGITS,
	FITQ2_ONES,
	FITQ2_NO_COLUMN
};

/* A step's hash constant: values the compiler knows where it unrolled the step (no table's address on a card) */
#define FITQ2_CONSTANT_OF(name, table)                          \
	__device__ __forceinline__ uint32_t name(uint32_t step) \
	{                                                       \
		constexpr uint32_t of_0 = table[FITQ2_PHASE_0], \
				   of_1 = table[FITQ2_PHASE_1], \
				   of_2 = table[FITQ2_PHASE_2], \
				   of_3 = table[FITQ2_PHASE_3]; \
		const uint32_t phase = step % FITQ2_PHASES;     \
		return phase == FITQ2_PHASE_0 ? of_0 :          \
		       phase == FITQ2_PHASE_1 ? of_1 :          \
		       phase == FITQ2_PHASE_2 ? of_2 :          \
						of_3;           \
	}
FITQ2_CONSTANT_OF(fitq2_first_constant, fitq2_first_constants)
FITQ2_CONSTANT_OF(fitq2_second_constant, fitq2_second_constants)
#undef FITQ2_CONSTANT_OF

template <uint32_t code> struct fitq2_ring_code {
	static constexpr struct fitq2_code_shape shape =
		fitq2_code_shapes[code];
	static constexpr uint32_t values = shape.values,
				  step_values = shape.step_values,
				  tile_words = shape.tile_words,
				  ring_words = FITQ2_TILE_VALUES /
					       shape.step_values *
					       shape.step_bits /
					       FITQ2_WORD_BITS;
	static constexpr bool is_raised = shape.values == FITQ2_PAIRS ||
					  shape.values == FITQ2_TERNARY;
	static_assert(shape.fine_bits <= FITQ2_PAIR_SHIFT &&
			      shape.values != FITQ2_Q4 &&
			      shape.coarse_scale == 1,
		      "a code the ring takes");

	/* The bits of the ring that end in front of step's next, the last one lowest */
	__device__ __forceinline__ static uint32_t window(const uint32_t *words,
							  uint32_t step)
	{
		const uint32_t
			end = (step + 1u) * shape.step_bits,
			word = end / FITQ2_WORD_BITS,
			shift = end % FITQ2_WORD_BITS,
			high = words[(word + ring_words - 1u) % ring_words],
			bits = shift == 0 ?
				       high :
				       __funnelshift_l(words[word % ring_words],
						       high, shift);
		return shape.state_bits == FITQ2_SHORT_STATE ?
			       bits & FITQ2_SHORT_MASK :
			       bits;
	}
	__device__ __forceinline__ static uint32_t first(const uint32_t *words,
							 uint32_t step)
	{
		return window(words, step) * fitq2_first_constant(step);
	}
	__device__ __forceinline__ static uint32_t second(const uint32_t *words,
							  uint32_t step)
	{
		return window(words, step) * fitq2_second_constant(step);
	}
	/* The fine bits of output 2 pair + row and the inputs of a half's quads 2 half and 2 half + 1, in place */
	__device__ __forceinline__ static uint32_t
	fine(const uint32_t *words, uint32_t pair, uint32_t row, uint32_t half)
	{
		if constexpr (shape.fine_bits == 1u)
			return words[ring_words + pair]
				       << (FITQ2_PAIR_ROWS * row + half) &
			       FITQ2_UPPER_BITS;
		else
			return words[ring_words + FITQ2_PAIR_ROWS * pair + row]
				       << (FITQ2_PAIR_SHIFT * half) &
			       FITQ2_UPPER_PAIRS;
	}
};

/* ---- the words' way into shared memory ---- */

/* A half's chunks on their way */
template <uint32_t chunks>
__device__ __forceinline__ void fitq2_copies(uint32_t to,
					     const unsigned char *from)
{
#pragma unroll
	for (uint32_t chunk = 0; chunk < chunks; chunk++)
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
				     to + chunk * FITQ2_RING_CHUNK_BYTES),
			     "l"(from + chunk * FITQ2_RING_CHUNK_BYTES));
}

/* ---- the products ---- */

/* sums + the lanes' part of a product: 2 x 8 output rows of 16 inputs' columns, both factors unsigned nibbles */
template <bool is_first>
__device__ __forceinline__ void
fitq2_product(uint32_t (&sums)[FITQ2_FACTORS],
	      const uint32_t (&weights)[FITQ2_FACTORS], uint32_t low_inputs,
	      uint32_t high_inputs)
{
#define FITQ2_PRODUCT "mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
	if constexpr (is_first)
		asm volatile(FITQ2_PRODUCT
			     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
			     "{%10,%10,%10,%10};"
			     : "=r"(sums[FITQ2_FACTOR_A]),
			       "=r"(sums[FITQ2_FACTOR_B]),
			       "=r"(sums[FITQ2_FACTOR_C]),
			       "=r"(sums[FITQ2_FACTOR_D])
			     : "r"(weights[FITQ2_FACTOR_A]),
			       "r"(weights[FITQ2_FACTOR_B]),
			       "r"(weights[FITQ2_FACTOR_C]),
			       "r"(weights[FITQ2_FACTOR_D]), "r"(low_inputs),
			       "r"(high_inputs), "r"(0));
	else
		asm volatile(FITQ2_PRODUCT
			     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
			     "{%0,%1,%2,%3};"
			     : "+r"(sums[FITQ2_FACTOR_A]),
			       "+r"(sums[FITQ2_FACTOR_B]),
			       "+r"(sums[FITQ2_FACTOR_C]),
			       "+r"(sums[FITQ2_FACTOR_D])
			     : "r"(weights[FITQ2_FACTOR_A]),
			       "r"(weights[FITQ2_FACTOR_B]),
			       "r"(weights[FITQ2_FACTOR_C]),
			       "r"(weights[FITQ2_FACTOR_D]), "r"(low_inputs),
			       "r"(high_inputs));
#undef FITQ2_PRODUCT
}
/* The low nibbles of one word's bytes and the high ones of another's */
__device__ __forceinline__ uint32_t fitq2_nibbles_of(uint32_t low,
						     uint32_t high)
{
	return (low & FITQ2_LOWS) | (high & ~FITQ2_LOWS);
}

/* Which words' inputs a word of `once` has, of the first in the low nibbles */
enum fitq2_fed_words {
	FITQ2_WORDS_01,
	FITQ2_WORDS_23,
	FITQ2_WORDS_02,
	FITQ2_WORDS_13
};
/* A lane's column of the second factor for 16 inputs */
struct fitq2_fed_columns {
	uint32_t twice[FITQ2_FED]; /* four inputs a word, both nibbles */
	uint32_t once[FITQ2_FED]; /* two words' inputs, a nibble each */
};

/* Outputs 2 pair and 2 pair + 1 of the lanes' tiles, a half's 64 inputs */
template <uint32_t code, bool is_first>
__device__ __forceinline__ void
fitq2_pair_products(uint32_t (&sums)[FITQ2_FACTORS], const uint32_t *words,
		    uint32_t pair, const struct fitq2_fed_columns &fed)
{
	using ring = fitq2_ring_code<code>;
	constexpr uint32_t rows = FITQ2_PAIR_ROWS, quads = FITQ2_QUADS;
	if constexpr (ring::is_raised) {
		uint32_t weights[FITQ2_FACTORS];
#pragma unroll
		for (uint32_t row = 0; row < rows; row++) {
			const uint32_t
				field = ring::first(words, rows * pair + row),
				ones = ring::values == FITQ2_TERNARY ?
					       field - (field >> 1 &
							FITQ2_LOWER_BITS) :
					       field;
			weights[row] = ones << FITQ2_PAIR_SHIFT &
				       FITQ2_UPPER_PAIRS;
			weights[rows + row] = ones & FITQ2_UPPER_PAIRS;
		}
		fitq2_product<is_first>(sums, weights, fed.once[FITQ2_WORDS_02],
					fed.once[FITQ2_WORDS_13]);
	} else if constexpr (ring::values == FITQ2_NIBBLES) {
		uint32_t weights[FITQ2_FACTORS];
#pragma unroll
		for (uint32_t row = 0; row < rows; row++)
#pragma unroll
			for (uint32_t half = 0; half < FITQ2_HALVES; half++)
				weights[rows * half + row] = ring::first(
					words,
					FITQ2_HALVES * (rows * pair + row) +
						half);
		fitq2_product<is_first>(sums, weights, fed.once[FITQ2_WORDS_01],
					fed.once[FITQ2_WORDS_23]);
	} else {
		/* a quad's coarse nibbles by row, two of a value in a byte */
		uint32_t coarse[rows][quads];
#pragma unroll
		for (uint32_t row = 0; row < rows; row++)
#pragma unroll
			for (uint32_t quad = 0; quad < quads; quad++) {
				const uint32_t at =
					quads * (rows * pair + row) + quad;
				coarse[row][quad] =
					ring::step_values == quads ?
						ring::first(words, at) :
					(quad & 1u) == 0 ?
						ring::first(
							words,
							at / FITQ2_PAIR_ROWS) :
						ring::second(
							words,
							at / FITQ2_PAIR_ROWS);
			}
#pragma unroll
		for (uint32_t half = 0; half < FITQ2_HALVES; half++) {
			const uint32_t low = FITQ2_HALVES * half,
				       weights[FITQ2_FACTORS] = {
					       coarse[0][low], coarse[1][low],
					       coarse[0][low + 1u],
					       coarse[1][low + 1u]
				       };
			if (half == 0)
				fitq2_product<is_first>(sums, weights,
							fed.twice[low],
							fed.twice[low + 1u]);
			else
				fitq2_product<false>(sums, weights,
						     fed.twice[low],
						     fed.twice[low + 1u]);
		}
	}
	/* the third coarse nibble: of the second product's bytes the lower one */
	if constexpr (ring::values == FITQ2_Q3) {
		uint32_t weights[FITQ2_FACTORS];
#pragma unroll
		for (uint32_t row = 0; row < rows; row++)
#pragma unroll
			for (uint32_t half = 0; half < FITQ2_HALVES; half++) {
				const uint32_t at =
					quads * (rows * pair + row) +
					FITQ2_HALVES * half;
				/* the second quad's a nibble up, in its constant */
				weights[rows * half + row] = fitq2_nibbles_of(
					ring::second(words, at),
					ring::window(words, at + 1u) *
						(fitq2_second_constant(at + 1u)
						 << (FITQ2_BYTE_BITS /
						     FITQ2_TWICE)));
			}
		fitq2_product<false>(sums, weights, fed.once[FITQ2_WORDS_01],
				     fed.once[FITQ2_WORDS_23]);
	}
	if constexpr (ring::shape.fine_bits != 0) {
		const uint32_t weights[FITQ2_FACTORS] = {
			ring::fine(words, pair, 0, 0),
			ring::fine(words, pair, 1u, 0),
			ring::fine(words, pair, 0, 1u),
			ring::fine(words, pair, 1u, 1u)
		};
		fitq2_product<false>(sums, weights, fed.once[FITQ2_WORDS_01],
				     fed.once[FITQ2_WORDS_23]);
	}
}

/* A lane's sums and those of the one `flip` beside it: the lower of the two keeps the lower half */
template <uint32_t flip, uint32_t count>
__device__ __forceinline__ void
fitq2_lanes_meet(const uint32_t (&sums)[FITQ2_TWICE * count],
		 uint32_t (&kept)[count])
{
	const bool is_upper = (threadIdx.x & flip) != 0;
#pragma unroll
	for (uint32_t at = 0; at < count; at++) {
		const uint32_t given = is_upper ? sums[at] : sums[count + at],
			       own = is_upper ? sums[count + at] : sums[at];
		kept[at] = own + __shfl_xor_sync(UINT32_MAX, given, flip);
	}
}

#endif
