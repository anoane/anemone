/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_ldlq_card_test: the cards' block LDLQ over the EXL3 tile encoder (tools/convert/exl3_ldlq.cu) against its CPU
 * reference (exl3_ldlq_reference.c) on every card (encoder_card.h): the states of two bell matrices of two tile rows by
 * three tile columns under factors that couple every input to the later ones, at K 2, 3 and 4 (the reference test's
 * inputs). The refusals hold (no matrix, sides not of whole tiles, K 0: cudaErrorInvalidValue).
 */
#include <cuda_runtime.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "encoder_card.h"
#include "encoder_fixture.h"
#include "exl3_ldlq.h"
#include "exl3_ldlq_reference.h"

#define MATRICES 2
#define ROWS 32
#define COLUMNS 48
#define STATE_COUNT (MATRICES * ROWS * COLUMNS)
#define FEWEST_BITS 2
#define MOST_BITS 4
#define COUPLING \
	0.125f /* a factor's entries past its own block: bells times this */
#define SEED_VALUES 1u
#define SEED_FACTORS 2u
#define WHAT_BYTES 96u

static float values[MATRICES * ROWS * COLUMNS];
static float factors[MATRICES * COLUMNS * COLUMNS];
static uint16_t states[STATE_COUNT], card_states[STATE_COUNT];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static void refusals(void)
{
	expect(exl3_cuda_ldlq(0, FEWEST_BITS, 0, ROWS, COLUMNS, values, factors,
			      card_states) == cudaErrorInvalidValue,
	       "no matrix refused");
	expect(exl3_cuda_ldlq(0, FEWEST_BITS, 1, ROWS - 1, COLUMNS, values,
			      factors, card_states) == cudaErrorInvalidValue,
	       "rows not of whole tiles refused");
	expect(exl3_cuda_ldlq(0, FEWEST_BITS, 1, ROWS, COLUMNS - 1, values,
			      factors, card_states) == cudaErrorInvalidValue,
	       "columns not of whole tiles refused");
	expect(exl3_cuda_ldlq(0, 0, 1, ROWS, COLUMNS, values, factors,
			      card_states) == cudaErrorInvalidValue,
	       "K 0 refused");
}

int main(void)
{
	const int cards = encoder_card_count();
	if (cards == 0)
		return 1;
	encoder_fixture_bells(SEED_VALUES, 1.0f, values,
			      sizeof(values) / sizeof(values[0]));
	encoder_fixture_bells(SEED_FACTORS, COUPLING, factors,
			      sizeof(factors) / sizeof(factors[0]));
	for (int index = 0; index < MATRICES * COLUMNS * COLUMNS; index++) {
		const int input = index / COLUMNS % COLUMNS,
			  column = index % COLUMNS;
		if (column / EXL3_TILE_SIDE <= input / EXL3_TILE_SIDE)
			factors[index] = input == column ? 1.0f : 0.0f;
	}
	for (int bits = FEWEST_BITS; bits <= MOST_BITS; bits++) {
		expect(exl3_ldlq_reference(bits, MATRICES, ROWS, COLUMNS,
					   values, factors, states) == 0,
		       "the reference");
		for (int card = 0; card < cards; card++) {
			char what[WHAT_BYTES];
			(void)snprintf(
				what, sizeof(what),
				"K %d on card %d: the reference's states", bits,
				card);
			expect(exl3_cuda_ldlq(card, bits, MATRICES, ROWS,
					      COLUMNS, values, factors,
					      card_states) == cudaSuccess &&
				       encoder_card_same(card_states, states,
							 sizeof(states)),
			       what);
		}
	}
	refusals();
	(void)printf("exl3_ldlq_card_test: %d cards, %u failed\n", cards,
		     failures);
	return failures == 0 ? 0 : 1;
}
