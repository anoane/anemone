/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_table.cu: a table's rows in a code of FITQ 2.0 into bfloat16 values. Contract: fitq2_table_records.h.
 * Device code only, built once per architecture into the module "kernel_fitq2_table".
 *
 * A thread makes four values, a word of fitq2_codes.c's decoder: the window its step reads of the ring, both hashes,
 * and the four bytes' coarse and fine values together, since no byte carries into the next.
 */
#include <limits.h>

#include "engine/formats/fitq/fitq2_code_shapes.h"
#include "engine/library/fitq2/fitq2_table_records.h"
#include "engine/library/kernel_mma_common.cuh"

#define WORD_BITS 32u
#define TWICE 2u
#define LOW_NIBBLES 0x0F0F0F0Fu
#define NIBBLE_BITS 4u
#define LOW_PAIRS 0x03030303u
#define PAIR_BITS 2u
#define EVEN_BITS 0x55555555u
#define EVERY_BYTE 0x01010101u
/* three fine bits: eight steps' in three words, six steps by two in the words' low six bits, two in their high pairs */
#define FINE_THREE 3u
#define FINE_GROUP_STEPS 8u
#define FINE_WHOLE_STEPS 6u
#define FINE_HIGH_SHIFT 6u

/* A row's words, which begin at any even byte */
struct table_words {
	const uint16_t *halves;
	__device__ __forceinline__ uint32_t operator[](uint32_t word) const
	{
		return halves[TWICE * word] |
		       (uint32_t)halves[TWICE * word + 1u] << BITS_PER_HALF;
	}
};

__device__ __forceinline__ uint32_t nibble_sums(uint32_t word)
{
	return (word & LOW_NIBBLES) + (word >> NIBBLE_BITS & LOW_NIBBLES);
}
/* A step's hash constant: values, no table's address on a card */
#define CONSTANT_OF(name, table)                                \
	__device__ __forceinline__ uint32_t name(uint32_t step) \
	{                                                       \
		constexpr uint32_t of[FITQ2_PHASES] = {         \
			table[0], table[1], table[TWICE],       \
			table[FITQ2_PHASES - 1u]                \
		};                                              \
		const uint32_t phase = step % FITQ2_PHASES;     \
		return phase == 0     ? of[0] :                 \
		       phase == 1u    ? of[1] :                 \
		       phase == TWICE ? of[TWICE] :             \
					of[FITQ2_PHASES - 1u];  \
	}
CONSTANT_OF(first_constant, fitq2_first_constants)
CONSTANT_OF(second_constant, fitq2_second_constants)
#undef CONSTANT_OF

/* The fine values of a step's four values, a byte each: fitq2_fine_place's order */
template <uint32_t bits>
__device__ __forceinline__ uint32_t fine_of(const struct table_words &words,
					    uint32_t first, uint32_t step)
{
	if constexpr (bits == 0)
		return 0;
	else if constexpr (bits != FINE_THREE) {
		constexpr uint32_t steps = CHAR_BIT / bits; /* a word's */
		return words[first + step / steps] >> bits * (step % steps) &
		       EVERY_BYTE * ((1u << bits) - 1u);
	} else {
		const uint32_t group = first + step / FINE_GROUP_STEPS * bits,
			       place = step % FINE_GROUP_STEPS;
		if (place < FINE_WHOLE_STEPS)
			return words[group + place / TWICE] >>
				       bits * (place % TWICE) &
			       EVERY_BYTE * ((1u << bits) - 1u);
		const uint32_t middle = words[group + 1u] >> FINE_HIGH_SHIFT;
		return place == FINE_WHOLE_STEPS ?
			       (words[group] >> FINE_HIGH_SHIFT & LOW_PAIRS) |
				       (middle & EVERY_BYTE) << PAIR_BITS :
			       (middle >> 1 & EVERY_BYTE) |
				       (words[group + TWICE] >>
						FINE_HIGH_SHIFT &
					LOW_PAIRS)
					       << 1;
	}
}
/* The values 4 quad to 4 quad + 3 of a row, a byte each */
template <uint32_t code>
__device__ __forceinline__ uint32_t quad_of(const struct table_words &words,
					    uint32_t quad)
{
	constexpr struct fitq2_code_shape shape = fitq2_code_shapes[code];
	constexpr uint32_t quads = shape.step_values / FITQ2_TABLE_QUAD,
			   ring_words = FITQ2_TABLE_VALUES / shape.step_values *
					shape.step_bits / WORD_BITS;
	const uint32_t step = quad / quads, part = quad % quads,
		       end = (step + 1u) * shape.step_bits,
		       word = end / WORD_BITS;
	/* the ring bits in front of the step's end: of the word it ends in, and of the one before */
	const uint32_t window = __funnelshift_l(words[word % ring_words],
						words[(word + ring_words - 1u) %
						      ring_words],
						end % WORD_BITS) &
				UINT32_MAX >> (WORD_BITS - shape.state_bits),
		       a = window * first_constant(step),
		       b = window * second_constant(step);
	uint32_t coarse = 0;
	if constexpr (shape.values == FITQ2_PAIRS)
		coarse = a >> PAIR_BITS * part & LOW_PAIRS;
	else if constexpr (shape.values == FITQ2_TERNARY)
		coarse = (a - (a >> 1 & EVEN_BITS)) >> PAIR_BITS * part &
			 LOW_PAIRS;
	else if constexpr (shape.values == FITQ2_NIBBLES)
		coarse = a >> NIBBLE_BITS * part & LOW_NIBBLES;
	else if constexpr (shape.values == FITQ2_Q2)
		coarse = nibble_sums(part == 0 ? a : b);
	else if constexpr (shape.values == FITQ2_Q3)
		coarse = nibble_sums(a) + (b & LOW_NIBBLES);
	else
		coarse = nibble_sums(a) + nibble_sums(b);
	return shape.coarse_scale * coarse +
	       shape.fine_scale *
		       fine_of<shape.fine_bits>(words, ring_words, step);
}

template <uint32_t code>
__device__ __forceinline__ void
values_of(const struct fitq2_table_record &record, unsigned char *arena)
{
	constexpr struct fitq2_code_shape shape = fitq2_code_shapes[code];
	const uint64_t table_row =
		(uint64_t)blockIdx.y * gridDim.x + blockIdx.x;
	const struct table_words words = { (
		const uint16_t *)(arena + record.rows_offset +
				  table_row *
					  (shape.tile_words * sizeof(uint32_t) +
					   FITQ2_TABLE_SCALE_BYTES)) };
	const float scale = __half2float(
		__ushort_as_half(words.halves[TWICE * shape.tile_words]));
	const uint32_t quad = quad_of<code>(words, threadIdx.x);
	uint32_t bits[FITQ2_TABLE_QUAD];
#pragma unroll
	for (uint32_t value = 0; value < FITQ2_TABLE_QUAD; value++) {
		const int32_t q =
			(int32_t)(quad >> CHAR_BIT * value & UINT8_MAX);
		const float centred =
			(float)(FITQ2_CENTRE_HALVES * q - shape.centre_x2) /
			(float)FITQ2_CENTRE_HALVES;
		const float scaled = centred * record.unit;
		bits[value] = linear_bfloat16_bits(scaled * scale);
	}
	((uint2 *)(arena +
		   record.values_offset))[table_row * FITQ2_TABLE_THREADS +
					  threadIdx.x] =
		make_uint2(bits[0] | bits[1] << BITS_PER_HALF,
			   bits[TWICE] | bits[TWICE + 1u] << BITS_PER_HALF);
}

extern "C" __global__ void fitq2_table_values(struct fitq2_table_record record,
					      unsigned char *arena)
{
	LINEAR_DEVICE_CHECK(blockDim.x == FITQ2_TABLE_THREADS &&
			    record.code < FITQ2_CODES);
#define TABLE_CASE(code)                        \
	case code:                              \
		values_of<code>(record, arena); \
		break;
	switch (record.code) {
		TABLE_CASE(FITQ2_FQ0P5)
		TABLE_CASE(FITQ2_FQ0P75)
		TABLE_CASE(FITQ2_FQ1)
		TABLE_CASE(FITQ2_FQ1P25)
		TABLE_CASE(FITQ2_FQ1P5)
		TABLE_CASE(FITQ2_FQ1P75)
		TABLE_CASE(FITQ2_FQ2)
		TABLE_CASE(FITQ2_FQ2P5)
		TABLE_CASE(FITQ2_FQ3)
		TABLE_CASE(FITQ2_FQ3P5)
		TABLE_CASE(FITQ2_FQ4)
		TABLE_CASE(FITQ2_FQ4P5)
		TABLE_CASE(FITQ2_FQ5)
		TABLE_CASE(FITQ2_FQ5P5)
		TABLE_CASE(FITQ2_FQ6)
	default:
		break;
	}
#undef TABLE_CASE
}
