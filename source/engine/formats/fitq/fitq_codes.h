/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_codes.h: FITQ 1.0's seven code types (FORMAT.md section 6 of github.com/Morrowmake/fitq @ ab9047bd, CC-BY-4.0),
 * written from the specification's rules: a ring's values from its stream words, its pad-bit rule and the rotated
 * weight of a value. The host's decoder: the reference the cards' FITQ codebook (EXL3_CODEBOOK_FITQ) is tested
 * against, and what the converter's encoder is checked by.
 *
 * A ring of n = 32 m values (256: a 16 x 16 tile, value p = 4 t + v at row p / 16, column p % 16) has n / 4 steps;
 * step t's 32-bit value word holds its four values, byte v value 4 t + v.
 *   SyAv (t2, t2p5, t3): one circular MSB-first stream of B = steps kS bits; step t's L = 32-bit window ends just
 *   before stream bit (t + 1) kS (cyclic), r1 = window x K[t % 4], word = (r1 & 0x87878787) x 0x11 + r1.
 *   Split trellis (t3p5: Q2, L 24; t4, t5, t6: Q3, L 32): a coarse MSB-first stream of steps kS_c bits (W_c words)
 *   whose L-bit window gives c, then W_f words of planar uncoded fine bits f_t; word = sc c + delta f_t.
 * The rotated weight of value q in row r: ((q - centre) unit) s_row[r] in FP32, left to right (FORMAT.md 6.7).
 */
#ifndef FITQ_CODES_H
#define FITQ_CODES_H

#include <stdbool.h>
#include <stdint.h>

#define FITQ_STEP_VALUES 4u
#define FITQ_TILE_VALUES 256u
#define FITQ_RING_GRANULE \
	32u /* a ring's values are a positive multiple of it */
#define FITQ_CENTRE_SCALE 256 /* a centre is centre256 / 256 */

enum fitq_code_type {
	FITQ_T2,
	FITQ_T2P5,
	FITQ_T3,
	FITQ_T3P5,
	FITQ_T4,
	FITQ_T5,
	FITQ_T6,
	FITQ_CODE_TYPES
};

/* A code type's constants (FORMAT.md 6.1-6.3): monolithic codes have fine_bits 0 and kS_coarse = kS */
struct fitq_code_shape {
	const char *name;
	uint32_t state_bits; /* L */
	uint32_t step_bits; /* kS = kS_coarse + 4 fine_bits */
	uint32_t coarse_step_bits; /* kS_c */
	uint32_t fine_bits; /* f, 0 for a monolithic code */
	uint32_t tile_words; /* W of a 256-value tile */
	int32_t centre256;
	bool coarse_q2; /* split trellis: Q2 (one multiply) or Q3 (two) */
	uint32_t coarse_scale, fine_scale; /* sc, delta */
};

const struct fitq_code_shape *fitq_code_shape(enum fitq_code_type code);
/* The code type of a name, or FITQ_CODE_TYPES for a name that is none (an unknown record's) */
enum fitq_code_type fitq_code_by_name(const char *name);

/* The u32 words of a ring of `values` values: ceil(steps kS / 32) */
uint32_t fitq_ring_words(enum fitq_code_type code, uint32_t values);
/* Whether every pad bit of the ring is zero (FORMAT.md 5.6, 6.3); false also for a ring size that is no positive
 * multiple of 32 */
bool fitq_ring_pad_bits_zero(enum fitq_code_type code, const uint32_t *words,
			     uint32_t values);
/* The value word of step `step` of a ring of `values` values */
uint32_t fitq_step_word(enum fitq_code_type code, const uint32_t *words,
			uint32_t values, uint32_t step);
/* The ring's values, q[0 .. values - 1] */
void fitq_decode_ring(enum fitq_code_type code, const uint32_t *words,
		      uint32_t values, uint8_t *q);
/* FP16 bits to FP32, exact (subnormals included) */
float fitq_half_to_float(uint16_t half);
/* The rotated weight of value q: ((q - centre) unit) s_row, FP32 left to right */
float fitq_rotated_weight(enum fitq_code_type code, uint8_t q, float unit,
			  uint16_t row_scale);

#endif
