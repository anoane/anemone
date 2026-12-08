/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_floor_card_test: the scale floor's guard of the cards' FITQ searches (tools/convert/fitq_trellis.cu,
 * floor_guard) on every card (encoder_card.h), at kS 8, 10 and 12: a row that is not all zeros and decodes worse than
 * all zeros is refused (FITQ_FLOOR_AMPLIFIED, its outputs left as they were); any other matrix is written.
 * fitq_cuda_matrix: 256 x 128 E2M1 weights rotated on both sides by H128 (identity places, no signs), the first
 * 128-row block at 2^0 and the second like it, all zeros (its rows' scale floored, nothing to amplify: written) or at
 * 2^-40 (its rows' RMS 0 in fp16, the scale floored: refused). fitq_cuda_ldlq: one 16 x 16 matrix of bell values in
 * units with the identity factor, row 5 like the rest, all zeros or a hundredth of a unit (refused). A written sum of
 * errors is not negative; a refused call leaves the sentinels. fitq_cuda_ldlq's cases run on every card;
 * fitq_cuda_matrix's on card 0 alone: its buffers stay on the first card it runs on (one card a process,
 * fitq_trellis.cu's), so another card is tested as card 0 of a run of its own (CUDA_VISIBLE_DEVICES).
 */
#include <cuda_runtime.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "encoder_card.h"
#include "encoder_fixture.h"

#define FITQ_FLOOR_AMPLIFIED (-2) /* fitq_trellis.cu's refusal */
#define ROWS 256
#define COLUMNS 128
#define BLOCK_ROWS 128 /* the second block: rows 128 .. 255 */
#define TILE_SIDE 16
#define CODES_PER_BYTE 2u
#define INPUTS_PER_SCALE 32
#define SIGN_WORD_BITS 32
#define WORDS_PER_SYMBOL_BIT 2 /* a tile's words: 2 kS */
#define MOST_SYMBOL_BITS 12
#define KEEP 8
#define UNIT_SCALE 127u /* E8M0: 2^0 */
#define TINY_SCALE 87u /* E8M0: 2^-40 */
#define UNIT 0.02f
#define CENTRE 126.35546875f /* SyAv's, 32347 / 256 */
#define LDLQ_SIDE 16
#define LDLQ_ROW 5
#define LDLQ_SCALE 32.0f
#define TINY_VALUE 0.01f
#define SENTINEL_WORD 0xA5A5A5A5u
#define SENTINEL_SSE (-1.0)
#define SEED_CODES 81u
#define SEED_VALUES 82u
#define WHAT_BYTES 192u

/* fitq_trellis.cu's entry points (extern "C") */
int fitq_cuda_rows(int device, int all_rows, int inputs, int first_row,
		   int rows, const uint8_t *stored, long stored_bytes,
		   const int *code_places, const int *scale_places,
		   const uint32_t *sign_in);
int fitq_cuda_matrix(int device, int symbol_bits, int keep, int all_rows,
		     int inputs, const uint32_t *sign_out, float unit,
		     float centre, uint32_t *words_host,
		     uint16_t *row_scales_host, double *sse_host);
int fitq_cuda_ldlq(int device, int symbol_bits, int keep, int experts,
		   int all_rows, int inputs, const float *values_host,
		   const float *factors_host, float centre,
		   uint32_t *words_host, double *sse_host, uint8_t *codes_host);

enum second_block { AS_FIRST, ZEROS, TINY, BLOCK_KINDS };

static const char *const block_names[BLOCK_KINDS] = { "like the rest",
						      "all zeros", "tiny" };
static uint8_t stored[ROWS * COLUMNS / CODES_PER_BYTE +
		      ROWS * COLUMNS / INPUTS_PER_SCALE];
static int code_places[TILE_SIDE * COLUMNS],
	scale_places[TILE_SIDE * COLUMNS / INPUTS_PER_SCALE];
static uint32_t signs[ROWS / SIGN_WORD_BITS];
static uint32_t words[ROWS / TILE_SIDE * (COLUMNS / TILE_SIDE) *
		      WORDS_PER_SYMBOL_BIT * MOST_SYMBOL_BITS];
static uint16_t row_scales[ROWS];
static float values[LDLQ_SIDE * LDLQ_SIDE], factors[LDLQ_SIDE * LDLQ_SIDE];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* the stored bytes: E2M1 codes from SplitMix64, the second block's codes 0 when ZEROS, its scales 2^-40 when TINY */
static void store(enum second_block kind)
{
	const size_t code_bytes = (size_t)ROWS * COLUMNS / CODES_PER_BYTE;
	const size_t scale_bytes = (size_t)ROWS * COLUMNS / INPUTS_PER_SCALE;
	uint64_t state = SEED_CODES;
	for (size_t byte = 0; byte < code_bytes; byte++) {
		const uint8_t codes = (uint8_t)encoder_fixture_next(&state);
		const bool zero = kind == ZEROS &&
				  byte >= code_bytes / ROWS * BLOCK_ROWS;
		stored[byte] = zero ? 0u : codes;
	}
	for (size_t scale = 0; scale < scale_bytes; scale++) {
		const bool tiny = kind == TINY &&
				  scale >= scale_bytes / ROWS * BLOCK_ROWS;
		stored[code_bytes + scale] = tiny ? TINY_SCALE : UNIT_SCALE;
	}
}

static void sentinels(void)
{
	for (size_t word = 0; word < sizeof(words) / sizeof(words[0]); word++)
		words[word] = SENTINEL_WORD;
}

static bool untouched(void)
{
	bool same = true;
	for (size_t word = 0; word < sizeof(words) / sizeof(words[0]); word++)
		same = same && words[word] == SENTINEL_WORD;
	return same;
}

static void matrix_case(int card, int symbol_bits, enum second_block kind)
{
	store(kind);
	sentinels();
	double sse = SENTINEL_SSE;
	const int rows_status = fitq_cuda_rows(card, ROWS, COLUMNS, 0, ROWS,
					       stored, (long)sizeof(stored),
					       code_places, scale_places,
					       signs);
	const int status = fitq_cuda_matrix(card, symbol_bits, KEEP, ROWS,
					    COLUMNS, signs, UNIT, CENTRE, words,
					    row_scales, &sse);
	char what[WHAT_BYTES];
	(void)snprintf(what, sizeof(what),
		       "fitq_cuda_matrix kS %d, second block %s, on card %d: "
		       "status %d",
		       symbol_bits, block_names[kind], card, status);
	expect(rows_status == 0 &&
		       (kind == TINY ?
				status == FITQ_FLOOR_AMPLIFIED && untouched() &&
					sse < 0.0 :
				status == 0 && !untouched() && sse >= 0.0),
	       what);
}

static void ldlq_case(int card, int symbol_bits, enum second_block kind)
{
	encoder_fixture_bells(SEED_VALUES, LDLQ_SCALE, values,
			      (size_t)LDLQ_SIDE * LDLQ_SIDE);
	for (int column = 0; column < LDLQ_SIDE; column++)
		values[LDLQ_ROW * LDLQ_SIDE + column] =
			kind == ZEROS ? 0.0f :
			kind == TINY  ? TINY_VALUE :
					values[LDLQ_ROW * LDLQ_SIDE + column];
	sentinels();
	double sse = SENTINEL_SSE;
	const int status = fitq_cuda_ldlq(card, symbol_bits, KEEP, 1, LDLQ_SIDE,
					  LDLQ_SIDE, values, factors, CENTRE,
					  words, &sse, NULL);
	char what[WHAT_BYTES];
	(void)snprintf(what, sizeof(what),
		       "fitq_cuda_ldlq kS %d, row %d %s, on card %d: status %d",
		       symbol_bits, LDLQ_ROW, block_names[kind], card, status);
	expect(kind == TINY ? status == FITQ_FLOOR_AMPLIFIED && untouched() &&
				      sse < 0.0 :
			      status == 0 && !untouched() && sse >= 0.0,
	       what);
}

int main(void)
{
	static const int symbol_bits[] = { 8, 10, 12 };
	const int cards = encoder_card_count();
	if (cards == 0)
		return 1;
	for (int place = 0; place < TILE_SIDE * COLUMNS; place++)
		code_places[place] = place;
	for (int place = 0; place < TILE_SIDE * COLUMNS / INPUTS_PER_SCALE;
	     place++)
		scale_places[place] = place;
	for (int index = 0; index < LDLQ_SIDE; index++)
		factors[index * LDLQ_SIDE + index] = 1.0f;
	for (int card = 0; card < cards; card++)
		for (size_t code = 0;
		     code < sizeof(symbol_bits) / sizeof(symbol_bits[0]);
		     code++)
			for (int kind = AS_FIRST; kind < BLOCK_KINDS; kind++) {
				if (card == 0)
					matrix_case(card, symbol_bits[code],
						    (enum second_block)kind);
				ldlq_case(card, symbol_bits[code],
					  (enum second_block)kind);
			}
	(void)printf("fitq_floor_card_test: %d cards, %u failed\n", cards,
		     failures);
	return failures == 0 ? 0 : 1;
}
