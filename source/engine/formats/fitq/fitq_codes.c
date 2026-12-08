/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq_codes.c: FITQ 1.0's code types (fitq_codes.h), from FORMAT.md sections 6.1-6.3 and 6.7. */
#include "fitq_codes.h"

#include <string.h>

#define WORD_BITS 32u
#define VALUE_BITS 8u /* a value word's byte */
#define TOP_BIT 31u
#define PHASES 4u
#define SYAV_MASK 0x87878787u
#define SYAV_SPREAD 0x11u
#define LOW_NIBBLES 0x0F0F0F0Fu
#define NIBBLE_BITS 4u
#define FINE_WORD_STEPS_2 4u /* f 2: four steps a word, 2 bits each */
#define FINE_WORD_STEPS_4 2u /* f 4: two steps a word, 4 bits each */
#define FINE_GROUP_STEPS_3 8u /* f 3: eight steps a group of three words */
#define FINE_TERMS_3 2u /* f 3: a step's bits from at most two words */
#define FINE_GROUP_WORDS_3 3u
#define FINE_MASK_2 0x03030303u
#define FINE_MASK_4 0x0F0F0F0Fu
#define FINE_BITS_2 2u
#define FINE_BITS_3 3u
#define FINE_BITS_4 4u
#define HALF_EXPONENT_SHIFT 10u
#define HALF_EXPONENT_MASK 31u
#define HALF_MANTISSA_MASK 1023u
#define HALF_IMPLICIT_BIT 1024u
#define HALF_SIGN_SHIFT 15u
#define FLOAT_SIGN_SHIFT 31u
#define FLOAT_EXPONENT_SHIFT 23u
#define FLOAT_INFINITY_BITS 0x7F800000u
#define HALF_TO_FLOAT_BIAS 112u /* 127 - 15 */
#define HALF_SUBNORMAL_EXPONENT \
	113u /* a normalised subnormal's start: 127 - 14 */
#define MANTISSA_WIDENING 13u /* 23 - 10 */

static const uint32_t syav_constants[PHASES] = { 0x229C08B7u, 0x1721C301u,
						 0x1CBE79B1u, 0xEF93FDEDu };
static const uint32_t first_constants[PHASES] = { 0xA4B0A0D3u, 0x56A38BFBu,
						  0x67BC822Du, 0xED744423u };
static const uint32_t second_constants[PHASES] = { 0xCA260199u, 0xE0A3BAE7u,
						   0x30541CA5u, 0x6764AA37u };

static const struct fitq_code_shape shapes[FITQ_CODE_TYPES] = {
	[FITQ_T2] = { "t2", 32, 8, 8, 0, 16, 32347, false, 0, 0 },
	[FITQ_T2P5] = { "t2p5", 32, 10, 10, 0, 20, 32347, false, 0, 0 },
	[FITQ_T3] = { "t3", 32, 12, 12, 0, 24, 32347, false, 0, 0 },
	[FITQ_T3P5] = { "t3p5", 24, 14, 6, 2, 28, 5376, true, 1, 4 },
	[FITQ_T4] = { "t4", 32, 16, 8, 2, 32, 7296, false, 1, 4 },
	[FITQ_T5] = { "t5", 32, 20, 8, 3, 40, 29312, false, 4, 7 },
	[FITQ_T6] = { "t6", 32, 24, 8, 4, 48, 28800, false, 4, 3 },
};

/* f 3's step s of a group: two (word, shift, mask) terms OR-ed (FORMAT.md 6.3) */
struct fine_term {
	uint32_t word, shift, mask;
};
static const struct fine_term fine_terms_3[FINE_GROUP_STEPS_3][FINE_TERMS_3] = {
	{ { 0, 0, 0x07070707u }, { 0, 0, 0 } },
	{ { 0, 3, 0x07070707u }, { 0, 0, 0 } },
	{ { 1, 0, 0x07070707u }, { 0, 0, 0 } },
	{ { 1, 3, 0x07070707u }, { 0, 0, 0 } },
	{ { 2, 0, 0x07070707u }, { 0, 0, 0 } },
	{ { 2, 3, 0x07070707u }, { 0, 0, 0 } },
	{ { 0, 6, 0x03030303u }, { 1, 4, 0x04040404u } },
	{ { 1, 7, 0x01010101u }, { 2, 5, 0x06060606u } },
};

const struct fitq_code_shape *fitq_code_shape(enum fitq_code_type code)
{
	return code < FITQ_CODE_TYPES ? &shapes[code] : NULL;
}

enum fitq_code_type fitq_code_by_name(const char *name)
{
	for (uint32_t code = 0; name != NULL && code < FITQ_CODE_TYPES; code++)
		if (strcmp(shapes[code].name, name) == 0)
			return (enum fitq_code_type)code;
	return FITQ_CODE_TYPES;
}

static uint32_t words_of_bits(uint64_t bits)
{
	return (uint32_t)((bits + WORD_BITS - 1) / WORD_BITS);
}

/* The coarse (or monolithic) stream's bit count and words */
static uint64_t coarse_bits(const struct fitq_code_shape *shape,
			    uint32_t values)
{
	return (uint64_t)(values / FITQ_STEP_VALUES) * shape->coarse_step_bits;
}

uint32_t fitq_ring_words(enum fitq_code_type code, uint32_t values)
{
	return words_of_bits((uint64_t)(values / FITQ_STEP_VALUES) *
			     shapes[code].step_bits);
}

bool fitq_ring_pad_bits_zero(enum fitq_code_type code, const uint32_t *words,
			     uint32_t values)
{
	if (code >= FITQ_CODE_TYPES || values == 0 ||
	    values % FITQ_RING_GRANULE != 0)
		return false;
	/* the pad bits are the coarse (monolithic: the only) stream's last bits; the fine bits have none */
	const uint64_t bits = coarse_bits(&shapes[code], values);
	const uint32_t last = words_of_bits(bits) - 1,
		       pad = (uint32_t)((uint64_t)(last + 1) * WORD_BITS -
					bits);
	return pad == 0 || (words[last] & ((1u << pad) - 1u)) == 0;
}

/* Stream bit `at` (cyclic modulo `bits`), most significant bit of a word first */
static uint32_t stream_bit(const uint32_t *words, uint64_t bits, int64_t at)
{
	const uint64_t place =
		(uint64_t)(((at % (int64_t)bits) + (int64_t)bits) %
			   (int64_t)bits);
	return (words[place / WORD_BITS] >> (TOP_BIT - place % WORD_BITS)) & 1u;
}

/* The `width`-bit window ending just before stream bit `end`, its oldest bit most significant */
static uint32_t stream_window(const uint32_t *words, uint64_t bits, int64_t end,
			      uint32_t width)
{
	uint32_t window = 0;
	for (uint32_t bit = 0; bit < width; bit++)
		window = (window << 1) |
			 stream_bit(words, bits, end - (int64_t)width + bit);
	return window;
}

static uint32_t fine_word(const struct fitq_code_shape *shape,
			  const uint32_t *fine, uint32_t step)
{
	switch (shape->fine_bits) {
	case FINE_BITS_2:
		return (fine[step / FINE_WORD_STEPS_2] >>
			(FINE_BITS_2 * (step % FINE_WORD_STEPS_2))) &
		       FINE_MASK_2;
	case FINE_BITS_4:
		return (fine[step / FINE_WORD_STEPS_4] >>
			(FINE_BITS_4 * (step % FINE_WORD_STEPS_4))) &
		       FINE_MASK_4;
	case FINE_BITS_3: {
		const uint32_t *group =
			fine + (size_t)FINE_GROUP_WORDS_3 *
				       (step / FINE_GROUP_STEPS_3);
		const struct fine_term *terms =
			fine_terms_3[step % FINE_GROUP_STEPS_3];
		return ((group[terms[0].word] >> terms[0].shift) &
			terms[0].mask) |
		       ((group[terms[1].word] >> terms[1].shift) &
			terms[1].mask);
	}
	default:
		return 0;
	}
}

uint32_t fitq_step_word(enum fitq_code_type code, const uint32_t *words,
			uint32_t values, uint32_t step)
{
	const struct fitq_code_shape *shape = &shapes[code];
	const uint64_t bits = coarse_bits(shape, values);
	const uint32_t phase = step % PHASES;
	const uint32_t window = stream_window(
		words, bits, (int64_t)(step + 1) * shape->coarse_step_bits,
		shape->state_bits);
	if (shape->fine_bits == 0) {
		const uint32_t hashed = window * syav_constants[phase];
		return (hashed & SYAV_MASK) * SYAV_SPREAD + hashed;
	}
	const uint32_t first = window * first_constants[phase];
	uint32_t coarse =
		(first & LOW_NIBBLES) + ((first >> NIBBLE_BITS) & LOW_NIBBLES);
	if (!shape->coarse_q2)
		coarse += (window * second_constants[phase]) & LOW_NIBBLES;
	return shape->coarse_scale * coarse +
	       shape->fine_scale *
		       fine_word(shape, words + words_of_bits(bits), step);
}

void fitq_decode_ring(enum fitq_code_type code, const uint32_t *words,
		      uint32_t values, uint8_t *q)
{
	for (uint32_t step = 0; step < values / FITQ_STEP_VALUES; step++) {
		const uint32_t word = fitq_step_word(code, words, values, step);
		for (uint32_t value = 0; value < FITQ_STEP_VALUES; value++)
			q[FITQ_STEP_VALUES * step + value] =
				(uint8_t)(word >> (VALUE_BITS * value));
	}
}

float fitq_half_to_float(uint16_t half)
{
	const uint32_t sign = (uint32_t)(half >> HALF_SIGN_SHIFT)
			      << FLOAT_SIGN_SHIFT;
	uint32_t exponent = (half >> HALF_EXPONENT_SHIFT) & HALF_EXPONENT_MASK,
		 mantissa = half & HALF_MANTISSA_MASK;
	uint32_t bits;
	if (exponent == HALF_EXPONENT_MASK)
		bits = sign | FLOAT_INFINITY_BITS |
		       (mantissa << MANTISSA_WIDENING);
	else if (exponent != 0)
		bits = sign |
		       ((exponent + HALF_TO_FLOAT_BIAS)
			<< FLOAT_EXPONENT_SHIFT) |
		       (mantissa << MANTISSA_WIDENING);
	else if (mantissa == 0)
		bits = sign;
	else {
		for (exponent = HALF_SUBNORMAL_EXPONENT;
		     (mantissa & HALF_IMPLICIT_BIT) == 0; exponent--)
			mantissa <<= 1;
		bits = sign | (exponent << FLOAT_EXPONENT_SHIFT) |
		       ((mantissa & HALF_MANTISSA_MASK) << MANTISSA_WIDENING);
	}
	float value;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

float fitq_rotated_weight(enum fitq_code_type code, uint8_t q, float unit,
			  uint16_t row_scale)
{
	const float centre =
		(float)shapes[code].centre256 / (float)FITQ_CENTRE_SCALE;
	const float centred = (float)q - centre;
	const float scaled = centred * unit;
	return scaled * fitq_half_to_float(row_scale);
}
