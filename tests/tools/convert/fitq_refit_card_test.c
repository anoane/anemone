/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_refit_card_test: the row-scale refit's sums on the cards (tools/convert/fitq_refit.cu) against their CPU
 * reference (fitq_refit_reference.c) on every card (encoder_card.h), on the reference test's inputs (bell factors,
 * upper triangular bell blocks, 16 rows of bell values and random codes about the centre 127.5) at K 64 and 48:
 * across, own and energy by fitq_cuda_refit (host buffers), and by fitq_refit_card (buffers on the card) with U, the
 * scratch's first K x K floats. The refusals hold (no rows, K not a multiple of 16: cudaErrorInvalidValue).
 */
#include <cuda_runtime.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "encoder_card.h"
#include "encoder_fixture.h"
#include "fitq_refit.h"
#include "fitq_refit_reference.h"

#define MOST_COLUMNS 64L
#define TAIL_COLUMNS 48L
#define ROWS 16L
#define CENTRE 127.5f
#define VALUE_SCALE 32.0f
#define SEED_FACTOR 41u
#define SEED_BLOCKS 42u
#define SEED_VALUES 43u
#define SEED_CODES 44u
#define WHAT_BYTES 224u

enum refit_sum { ACROSS, OWN, ENERGY, SUM_KINDS };

static float factor[MOST_COLUMNS * MOST_COLUMNS];
static float blocks[MOST_COLUMNS * FITQ_REFIT_BLOCK];
static float u[MOST_COLUMNS * MOST_COLUMNS],
	card_u[MOST_COLUMNS * MOST_COLUMNS];
static float values[ROWS * MOST_COLUMNS];
static uint8_t codes[ROWS * MOST_COLUMNS];
static double sums[SUM_KINDS][ROWS], card_sums[SUM_KINDS][ROWS];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* fitq_refit_card on the current card: the sums and U */
static bool on_card(long columns)
{
	const size_t matrix = (size_t)(ROWS * columns);
	float *const on_card_values =
		encoder_card_upload(values, sizeof(float) * matrix);
	uint8_t *const on_card_codes = encoder_card_upload(codes, matrix);
	float *const on_card_factor = encoder_card_upload(
		factor, sizeof(float) * (size_t)(columns * columns));
	float *const on_card_blocks = encoder_card_upload(
		blocks, sizeof(float) * (size_t)(columns * FITQ_REFIT_BLOCK));
	float *const scratch = encoder_card_upload(
		NULL, sizeof(float) * (size_t)fitq_refit_scratch((int)ROWS,
								 (int)columns));
	double *const on_card_sums =
		encoder_card_upload(NULL, sizeof(card_sums));
	const bool ran =
		on_card_values != NULL && on_card_codes != NULL &&
		on_card_factor != NULL && on_card_blocks != NULL &&
		scratch != NULL && on_card_sums != NULL &&
		fitq_refit_card((int)ROWS, (int)columns, on_card_values,
				on_card_codes, CENTRE, on_card_factor,
				on_card_blocks, scratch,
				on_card_sums + ACROSS * ROWS,
				on_card_sums + OWN * ROWS,
				on_card_sums + ENERGY * ROWS) == cudaSuccess &&
		encoder_card_download(card_sums, on_card_sums,
				      sizeof(card_sums)) &&
		encoder_card_download(card_u, scratch,
				      sizeof(float) *
					      (size_t)(columns * columns));
	(void)cudaFree(on_card_values);
	(void)cudaFree(on_card_codes);
	(void)cudaFree(on_card_factor);
	(void)cudaFree(on_card_blocks);
	(void)cudaFree(scratch);
	(void)cudaFree(on_card_sums);
	return ran;
}

static void run_case(int cards, long columns)
{
	encoder_fixture_bells(SEED_FACTOR, 1.0f, factor,
			      (size_t)(columns * columns));
	encoder_fixture_bells(SEED_BLOCKS, 1.0f, blocks,
			      (size_t)(columns * FITQ_REFIT_BLOCK));
	for (long row = 0; row < columns; row++)
		for (long column = 0; column < row % FITQ_REFIT_BLOCK; column++)
			blocks[row * FITQ_REFIT_BLOCK + column] = 0.0f;
	encoder_fixture_bells(SEED_VALUES, VALUE_SCALE, values,
			      (size_t)(ROWS * columns));
	uint64_t state = SEED_CODES;
	for (long index = 0; index < ROWS * columns; index++)
		codes[index] = (uint8_t)encoder_fixture_next(&state);
	fitq_refit_reference_u(columns, factor, blocks, u);
	expect(fitq_refit_reference_rows(columns, values, codes, CENTRE, u, 0,
					 ROWS, sums[ACROSS], sums[OWN],
					 sums[ENERGY]) == 0,
	       "the rows' sums");
	for (int card = 0; card < cards; card++) {
		char what[WHAT_BYTES];
		(void)snprintf(what, sizeof(what),
			       "fitq_refit K %ld by fitq_cuda_refit on card %d",
			       columns, card);
		expect(fitq_cuda_refit(card, (int)ROWS, (int)columns, values,
				       codes, CENTRE, factor, blocks,
				       card_sums[ACROSS], card_sums[OWN],
				       card_sums[ENERGY]) == cudaSuccess &&
			       encoder_card_same(card_sums, sums, sizeof(sums)),
		       what);
		(void)snprintf(
			what, sizeof(what),
			"fitq_refit K %ld: U and the sums by fitq_refit_card on card %d",
			columns, card);
		expect(cudaSetDevice(card) == cudaSuccess && on_card(columns) &&
			       encoder_card_same(card_sums, sums,
						 sizeof(sums)) &&
			       encoder_card_same(
				       card_u, u,
				       sizeof(float) *
					       (size_t)(columns * columns)),
		       what);
	}
}

int main(void)
{
	const int cards = encoder_card_count();
	if (cards == 0)
		return 1;
	run_case(cards, MOST_COLUMNS);
	run_case(cards, TAIL_COLUMNS);
	expect(fitq_cuda_refit(0, 0, (int)MOST_COLUMNS, values, codes, CENTRE,
			       factor, blocks, card_sums[ACROSS],
			       card_sums[OWN],
			       card_sums[ENERGY]) == cudaErrorInvalidValue,
	       "no rows refused");
	expect(fitq_cuda_refit(0, (int)ROWS, (int)TAIL_COLUMNS - 1, values,
			       codes, CENTRE, factor, blocks, card_sums[ACROSS],
			       card_sums[OWN],
			       card_sums[ENERGY]) == cudaErrorInvalidValue,
	       "K not a multiple of 16 refused");
	(void)printf("fitq_refit_card_test: %d cards, %u failed\n", cards,
		     failures);
	return failures == 0 ? 0 : 1;
}
