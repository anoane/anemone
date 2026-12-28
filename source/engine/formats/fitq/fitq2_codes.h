/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_codes.h: FITQ container version 2's fifteen trellis codes and its dynamic A8 activations (FORMAT.md sections
 * 1.3, 2, 3 and 4 of github.com/Morrowmake/fitq v2.0.2, CC-BY-4.0), written from the specification's rules. The host's
 * scalar decoder: what the cards' kernels are tested against, bit for bit.
 *
 * A tile is 16 outputs x 16 inputs, value p at output p / 16, input p % 16, in tile_words u32 words of its own: first a
 * tail-biting ring of the coarse bits, a word's most significant bit first, then the fine bits, not coded. A step makes
 * step_values values; step t's window is the state_bits ring bits that end in front of bit (t + 1) step_bits (cyclic),
 * A and B its products with two constants of t % 4, and a coarse value a byte of what `values` names:
 *   PAIRS     the bit pairs of A (16 a step); TERNARY those of A - ((A >> 1) & 0x55555555): 0, 1, 1, 2
 *   NIBBLES   the low, then the high nibbles of A's bytes (8 a step)
 *   Q2        lo + hi of A's bytes, then (8 a step) of B's; Q3 lo + hi of A's and lo of B's; Q4 lo + hi of both
 * q = coarse_scale c + fine_scale f. The weight in the rotated basis is ((q - centre) unit) row scale, FP32, rounded
 * after each product; unit is the record's own. plain8 is no code: weight (u - 128) row scale.
 */
#ifndef FITQ2_CODES_H
#define FITQ2_CODES_H

#include <stdbool.h>
#include <stdint.h>

#define FITQ2_TILE 16u
#define FITQ2_TILE_VALUES 256u
#define FITQ2_MOST_TILE_WORDS 48u
#define FITQ2_A8_BLOCK \
	128u /* meta.a8_block_size, and every rotation of a tensor split */
#define FITQ2_CENTRE_HALVES 2 /* a centre is centre_x2 / 2 */

enum fitq2_code {
	FITQ2_FQ0P5,
	FITQ2_FQ0P75,
	FITQ2_FQ1,
	FITQ2_FQ1P25,
	FITQ2_FQ1P5,
	FITQ2_FQ1P75,
	FITQ2_FQ2,
	FITQ2_FQ2P5,
	FITQ2_FQ3,
	FITQ2_FQ3P5,
	FITQ2_FQ4,
	FITQ2_FQ4P5,
	FITQ2_FQ5,
	FITQ2_FQ5P5,
	FITQ2_FQ6,
	FITQ2_CODES
};
enum fitq2_values {
	FITQ2_PAIRS,
	FITQ2_TERNARY,
	FITQ2_NIBBLES,
	FITQ2_Q2,
	FITQ2_Q3,
	FITQ2_Q4
};

struct fitq2_code_shape {
	const char *name;
	enum fitq2_values values;
	uint32_t step_values; /* V */
	uint32_t state_bits; /* L */
	uint32_t step_bits; /* kS_c, the coarse bits a step */
	uint32_t fine_bits; /* a value's, 0 for none */
	uint32_t coarse_scale, fine_scale; /* sc, delta */
	uint32_t tile_words; /* W; 8 W / 256 x 4 bits a weight */
	int32_t centre_x2;
	uint32_t most; /* the largest q; to 127 a byte of q is a signed one as it is */
};

/* A code's row (enum fitq2_code); FITQ2_CODES has none: nothing may be read through its pointer */
const struct fitq2_code_shape *fitq2_code_shape(uint32_t code);
/* The code of a record's name; FITQ2_CODES for a name that is none (version 1's t2 to t6 are none) */
enum fitq2_code fitq2_code_by_name(const char *name);
/* Where the words behind a tile's ring hold bit `bit` of the fine value (`bits` wide) of value 4 step; value 4 step + v
 * has its own v bytes on */
struct fitq2_bit_place {
	uint32_t word, bit; /* 0 to 7: of the word's first byte */
};
struct fitq2_bit_place fitq2_fine_place(uint32_t bits, uint32_t step,
					uint32_t bit);
/* The tile's values q[0 .. 255] from its tile_words words */
void fitq2_decode_tile(uint32_t code, const uint32_t *words, uint8_t *q);
float fitq2_rotated_weight(uint32_t code, uint8_t q, float unit,
			   float row_scale);

/* One activation block, rotated and FP32: its codes -127 .. 127 (ties to even), its scale peak / 127 and the codes'
 * sum. A row's output is row scale x unit x (the sum over the blocks of scale x (sum of q code) less centre x the sum
 * over the blocks of scale x sum). */
struct fitq2_block {
	float scale;
	int32_t sum;
};
struct fitq2_block fitq2_quantize(const float *activations, uint32_t count,
				  int8_t *codes);

#endif
