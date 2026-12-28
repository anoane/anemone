/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_moe_reference.h: the host's routed experts of a FITQ 2.0 layer, bit for bit what every launch of
 * engine/library/fitq2/ must write: the weights by the format's scalar decoder (fitq2_codes.h) from the file's words,
 * the sums in 64-bit integers one weight at a time, the rest by fitq2_math.h. Test support: no part of the engine.
 *
 * Contract:
 *   - A matrix is made of the file's bytes (tiles [inputs / 16][outputs / 16] of a code's words; plain8's bytes
 *     [outputs][inputs]) with its row scales and signs, and written to a card's bytes by fitq2_order.h: tiles, row
 *     scales, output signs, input signs.
 *   - test_fitq2_moe_run computes a call: rows, their pairs by place, and every part of the workspace a launch writes
 *     (fitq2_moe_records.h), so that a card's first wrong part names the launch.
 *   - Memory is the caller's to free with the two free functions; a false answer means there was none.
 */
#ifndef TEST_FITQ2_MOE_REFERENCE_H
#define TEST_FITQ2_MOE_REFERENCE_H

#include <stdbool.h>
#include <stdint.h>

#define TEST_FITQ2_MATRICES 3u /* an expert's gate, up and down */
#define TEST_FITQ2_DOWN 2u
#define TEST_FITQ2_CODES 16u /* the format's and plain8 */

struct test_fitq2_matrix {
	uint32_t inputs, outputs;
	uint32_t code; /* enum fitq2_code; FITQ2_CODES for plain8 */
	unsigned char *file; /* the words or bytes as a file holds them */
	uint8_t *values; /* [outputs][inputs], decoded */
	float *row_scales;
	uint16_t *output_signs, *input_signs;
};
/* A matrix of random words, signs and scales of the stream; input_signs: those of a layer's gates and ups, or NULL */
bool test_fitq2_matrix_make(struct test_fitq2_matrix *matrix, uint32_t inputs,
			    uint32_t outputs, uint32_t code, uint64_t stream,
			    const uint16_t *input_signs);
void test_fitq2_matrix_free(struct test_fitq2_matrix *matrix);
/* A bit of each word of the last tiles changed, and changed back by a second call for as many. How many show in a row
 * is the caller's to find: a tile's change can be lost behind the activation or in a rounding. */
void test_fitq2_matrix_plant(struct test_fitq2_matrix *matrix, uint32_t tiles);
/* The outputs row, row + 16, row + 32 ... follow the codes of the inputs, in every second tile of outputs against them:
 * plain8's weights at the ends of their range, another code's words changed as long as the sums grow. The sums over
 * these codes are then about as large as the code can make them, of both signs; those against codes that are all 127
 * reach its bound. */
void test_fitq2_matrix_align(struct test_fitq2_matrix *matrix, uint32_t row,
			     const int8_t *codes);
/* The weights of another matrix of the same code and size, the scales and signs stay */
void test_fitq2_matrix_weights(struct test_fitq2_matrix *matrix,
			       const struct test_fitq2_matrix *from);
/* plain8 alone: every output follows the codes, with one row scale and no sign, so that a block of outputs turns into
 * one value */
void test_fitq2_matrix_level(struct test_fitq2_matrix *matrix,
			     const int8_t *codes);
/* A gate's and up's operand of a row, bfloat16 [size], its codes */
void test_fitq2_row_codes(const uint16_t *hidden, const uint16_t *signs,
			  uint32_t size, float floor, int8_t *codes_out);
uint64_t test_fitq2_card_bytes(const struct test_fitq2_matrix *matrix);
void test_fitq2_matrix_to_card(const struct test_fitq2_matrix *matrix,
			       unsigned char *card);

/* A pair by its place: the expert, the row and slot, the route weight */
struct test_fitq2_pair {
	uint32_t expert, row, slot;
	float route_weight;
};
struct test_fitq2_call {
	const struct test_fitq2_matrix (*experts)[TEST_FITQ2_MATRICES];
	const struct test_fitq2_pair *pairs;
	const uint16_t *hidden; /* bfloat16 [rows][hidden] */
	uint32_t pair_count, rows, hidden_size, inner;
	float activation_limit, step_floor;
};
/* The parts as the workspace holds them, rows and places in order; row_sums [rows][hidden] */
struct test_fitq2_result {
	int8_t *row_codes, *place_codes;
	float *row_steps, *place_steps;
	int32_t *row_code_sums, *place_code_sums;
	float *down_outputs; /* the products', before their transform */
	float *row_sums;
	/* magnitudes, by code: the gates' and ups', the downs' */
	int64_t largest_gate_up_sums[TEST_FITQ2_CODES],
		largest_down_sums[TEST_FITQ2_CODES];
};
bool test_fitq2_moe_run(const struct test_fitq2_call *call,
			struct test_fitq2_result *result);
void test_fitq2_result_free(struct test_fitq2_result *result);

#endif
