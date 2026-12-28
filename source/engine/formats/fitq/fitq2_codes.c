/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_codes.c: FITQ version 2's codes and A8 activations (fitq2_codes.h). */
#include "fitq2_codes.h"
#include "fitq2_code_shapes.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#define WORD_BITS 32u
#define BYTE_BITS 8u
#define QUAD 4u /* a word's bytes: four values */
#define NIBBLE_BITS 4u
#define PAIR_BITS 2u
#define LOW_NIBBLES 0x0F0F0F0Fu
#define LOW_PAIRS 0x03030303u
#define EVEN_BITS 0x55555555u
#define EVERY_BYTE 0x01010101u
#define FINE_BITS_3 3u
#define FINE_GROUP_STEPS_3 8u /* three fine bits: eight steps' in three words */
#define FINE_GROUP_WORDS_3 3u
#define FINE_WHOLE_STEPS_3 \
	6u /* of a group: bits 0 to 5 of the bytes, two steps a word */
#define FINE_WORD_STEPS_3 2u
#define FINE_REST_SHIFT 6u /* steps 6 and 7 take the bytes' two high bits */
#define A8_MOST 127.0f
#define A8_LEAST_PEAK 1e-8f

const struct fitq2_code_shape *fitq2_code_shape(uint32_t code)
{
	return &fitq2_code_shapes[code];
}

enum fitq2_code fitq2_code_by_name(const char *name)
{
	for (uint32_t code = 0; name != NULL && code < FITQ2_CODES; code++)
		if (strcmp(fitq2_code_shapes[code].name, name) == 0)
			return (enum fitq2_code)code;
	return FITQ2_CODES;
}

/* The `width` bits of a ring of `bits` that end in front of bit `end`, the first of them the most significant */
static uint32_t ring_window(const uint32_t *words, uint32_t bits, uint32_t end,
			    uint32_t width)
{
	uint32_t window = 0;
	for (uint32_t at = end + bits - width; at < end + bits; at++) {
		const uint32_t place = at % bits;
		window = window << 1 |
			 (words[place / WORD_BITS] >>
				  (WORD_BITS - 1u - place % WORD_BITS) &
			  1u);
	}
	return window;
}

static uint32_t nibble_sums(uint32_t word)
{
	return (word & LOW_NIBBLES) + (word >> NIBBLE_BITS & LOW_NIBBLES);
}

/* The coarse values 4 quad to 4 quad + 3 of a step, a byte each */
static uint32_t coarse_word(enum fitq2_values values, uint32_t first,
			    uint32_t second, uint32_t quad)
{
	switch (values) {
	case FITQ2_TERNARY:
		first -= first >> 1 & EVEN_BITS;
		return first >> PAIR_BITS * quad & LOW_PAIRS;
	case FITQ2_PAIRS:
		return first >> PAIR_BITS * quad & LOW_PAIRS;
	case FITQ2_NIBBLES:
		return first >> NIBBLE_BITS * quad & LOW_NIBBLES;
	case FITQ2_Q2:
		return nibble_sums(quad == 0 ? first : second);
	case FITQ2_Q3:
		return nibble_sums(first) + (second & LOW_NIBBLES);
	case FITQ2_Q4:
		break;
	}
	return nibble_sums(first) + nibble_sums(second);
}

struct fitq2_bit_place fitq2_fine_place(uint32_t bits, uint32_t step,
					uint32_t bit)
{
	if (bits != FINE_BITS_3) {
		const uint32_t steps = BYTE_BITS / bits; /* a word's */
		return (struct fitq2_bit_place){ step / steps,
						 bits * (step % steps) + bit };
	}
	const uint32_t group = FINE_GROUP_WORDS_3 * (step / FINE_GROUP_STEPS_3),
		       place = step % FINE_GROUP_STEPS_3;
	if (place < FINE_WHOLE_STEPS_3)
		return (struct fitq2_bit_place){
			group + place / FINE_WORD_STEPS_3,
			FINE_BITS_3 * (place % FINE_WORD_STEPS_3) + bit
		};
	/* the six bits of steps 6 and 7 in turn, two a word */
	const uint32_t rest = FINE_BITS_3 * (place - FINE_WHOLE_STEPS_3) + bit;
	return (struct fitq2_bit_place){ group + rest / PAIR_BITS,
					 FINE_REST_SHIFT + rest % PAIR_BITS };
}

/* The fine values of the four values 4 step on, a byte each */
static uint32_t fine_word(const uint32_t *fine, uint32_t bits, uint32_t step)
{
	uint32_t values = 0;
	for (uint32_t bit = 0; bit < bits; bit++) {
		const struct fitq2_bit_place at =
			fitq2_fine_place(bits, step, bit);
		values |= (fine[at.word] >> at.bit & EVERY_BYTE) << bit;
	}
	return values;
}

void fitq2_decode_tile(uint32_t code, const uint32_t *words, uint8_t *q)
{
	const struct fitq2_code_shape *const shape = &fitq2_code_shapes[code];
	const uint32_t steps = FITQ2_TILE_VALUES / shape->step_values,
		       bits = steps * shape->step_bits;
	const uint32_t *const fine = words + bits / WORD_BITS;
	for (uint32_t step = 0; step < steps; step++) {
		const uint32_t
			window = ring_window(words, bits,
					     (step + 1u) * shape->step_bits,
					     shape->state_bits),
			first = window *
				fitq2_first_constants[step % FITQ2_PHASES],
			second = window *
				 fitq2_second_constants[step % FITQ2_PHASES];
		for (uint32_t quad = 0; quad < shape->step_values / QUAD;
		     quad++) {
			/* no byte passes 255, so none carries into the next */
			const uint32_t word =
				shape->coarse_scale * coarse_word(shape->values,
								  first, second,
								  quad) +
				shape->fine_scale *
					fine_word(fine, shape->fine_bits, step);
			for (uint32_t byte = 0; byte < QUAD; byte++)
				*q++ = (uint8_t)(word >> BYTE_BITS * byte);
		}
	}
}

float fitq2_rotated_weight(uint32_t code, uint8_t q, float unit,
			   float row_scale)
{
	const float centred = (float)(FITQ2_CENTRE_HALVES * (int32_t)q -
				      fitq2_code_shapes[code].centre_x2) /
			      (float)FITQ2_CENTRE_HALVES;
	const float scaled = centred * unit;
	return scaled * row_scale;
}

struct fitq2_block fitq2_quantize(const float *activations, uint32_t count,
				  int8_t *codes)
{
	float peak = A8_LEAST_PEAK;
	for (uint32_t at = 0; at < count; at++)
		peak = fmaxf(peak, fabsf(activations[at]));
	const float inverse = A8_MOST / peak;
	struct fitq2_block block = { .scale = peak / A8_MOST, .sum = 0 };
	for (uint32_t at = 0; at < count; at++) {
		const float scaled = activations[at] * inverse;
		codes[at] = (int8_t)fminf(fmaxf(nearbyintf(scaled), -A8_MOST),
					  A8_MOST);
		block.sum += codes[at];
	}
	return block;
}
