/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_encode_card_test: the cards' EXL3 tile encoder (tools/convert/exl3_encode.cu) against its CPU reference
 * (exl3_encode_reference.c) on every card (encoder_card.h): the states, values and tile costs of the reference test's
 * cases (two bell tiles at every K of 3INST in both numerics, at K 2, 4 and 8 of MCG and MUL1 in the exact numerics
 * and K 4 in FP16's, a tie tile at K 2 and 4 in both), EXACT K 1 under each kernel of exl3_encode_k1_kernel and EXACT
 * K 2 and 3 with exl3_encode_loads_ahead off and on. The refusals hold (K 0 and 9, a codebook or numerics past the
 * last, negative tiles: cudaErrorInvalidValue; no tiles: nothing to do).
 */
#include <cuda_runtime.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "encoder_card.h"
#include "encoder_fixture.h"
#include "exl3_encode.h"
#include "exl3_encode_reference.h"

#define TILE_VALUES 256u
#define BELL_TILES 2u
#define TIE_TILES 1u
#define LEAST_BITS 1
#define MOST_BITS 8
#define TIE_STEPS 4.0f /* tie targets: quarters */
#define SEED_BELL 1u
#define SEED_TIES 2u
#define NUMERICS_COUNT 2
#define K1_KERNELS \
	4 /* exl3_encode_k1_kernel: the default, the streamed, the necklace and the rotated kernel */
#define LOADS_AHEAD_SETTINGS 2 /* exl3_encode_loads_ahead: off, on */
#define LOADS_AHEAD_MOST_BITS 3
#define WHAT_BYTES 224u

struct exl3_case {
	int bits;
	int codebook;
	int numerics;
	bool ties;
};

static const struct exl3_case other_codebook_cases[] = {
	{ 2, EXL3_ENCODE_MCG, EXL3_ENCODE_EXACT, false },
	{ 4, EXL3_ENCODE_MCG, EXL3_ENCODE_EXACT, false },
	{ 8, EXL3_ENCODE_MCG, EXL3_ENCODE_EXACT, false },
	{ 2, EXL3_ENCODE_MUL1, EXL3_ENCODE_EXACT, false },
	{ 4, EXL3_ENCODE_MUL1, EXL3_ENCODE_EXACT, false },
	{ 8, EXL3_ENCODE_MUL1, EXL3_ENCODE_EXACT, false },
	{ 4, EXL3_ENCODE_MCG, EXL3_ENCODE_FP16, false },
	{ 4, EXL3_ENCODE_MUL1, EXL3_ENCODE_FP16, false },
	{ 2, EXL3_ENCODE_3INST, EXL3_ENCODE_EXACT, true },
	{ 4, EXL3_ENCODE_3INST, EXL3_ENCODE_EXACT, true },
	{ 2, EXL3_ENCODE_3INST, EXL3_ENCODE_FP16, true },
	{ 4, EXL3_ENCODE_3INST, EXL3_ENCODE_FP16, true },
};

static float bell_targets[BELL_TILES * TILE_VALUES];
static float tie_targets[TIE_TILES * TILE_VALUES];
static uint16_t states[BELL_TILES * TILE_VALUES],
	card_states[BELL_TILES * TILE_VALUES];
static float values[BELL_TILES * TILE_VALUES],
	card_values[BELL_TILES * TILE_VALUES];
static float tile_cost[BELL_TILES], card_cost[BELL_TILES];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* a case's settings of the knobs: EXACT K 1 each kernel, EXACT K 2 and 3 the loads ahead off and on, else one */
static int variants_of(const struct exl3_case *exl3)
{
	if (exl3->numerics != EXL3_ENCODE_EXACT)
		return 1;
	return exl3->bits == LEAST_BITS		   ? K1_KERNELS :
	       exl3->bits <= LOADS_AHEAD_MOST_BITS ? LOADS_AHEAD_SETTINGS :
						     1;
}

static void card_case(int card, const struct exl3_case *exl3, uint32_t tiles,
		      const float *targets, const char *name)
{
	const size_t count = (size_t)tiles * TILE_VALUES;
	float *const on_card_targets =
		encoder_card_upload(targets, sizeof(float) * count);
	uint16_t *const on_card_states =
		encoder_card_upload(NULL, sizeof(uint16_t) * count);
	float *const on_card_values =
		encoder_card_upload(NULL, sizeof(float) * count);
	float *const on_card_cost =
		encoder_card_upload(NULL, sizeof(float) * tiles);
	const bool held = on_card_targets != NULL && on_card_states != NULL &&
			  on_card_values != NULL && on_card_cost != NULL;
	for (int variant = 0; variant < variants_of(exl3); variant++) {
		if (exl3->bits == LEAST_BITS && variants_of(exl3) > 1)
			exl3_encode_k1_kernel(variant);
		else if (variants_of(exl3) > 1)
			exl3_encode_loads_ahead(variant);
		const bool ran =
			held &&
			exl3_encode(exl3->bits, exl3->codebook, exl3->numerics,
				    (long)tiles, on_card_targets,
				    on_card_states, on_card_values,
				    on_card_cost, NULL) == cudaSuccess &&
			encoder_card_download(card_states, on_card_states,
					      sizeof(uint16_t) * count) &&
			encoder_card_download(card_values, on_card_values,
					      sizeof(float) * count) &&
			encoder_card_download(card_cost, on_card_cost,
					      sizeof(float) * tiles);
		char what[WHAT_BYTES];
		(void)snprintf(what, sizeof(what),
			       "%s on card %d, knob setting %d", name, card,
			       variant);
		expect(ran &&
			       encoder_card_same(card_states, states,
						 sizeof(uint16_t) * count) &&
			       encoder_card_same(card_values, values,
						 sizeof(float) * count) &&
			       encoder_card_same(card_cost, tile_cost,
						 sizeof(float) * tiles),
		       what);
	}
	exl3_encode_k1_kernel(0);
	exl3_encode_loads_ahead(1);
	(void)cudaFree(on_card_targets);
	(void)cudaFree(on_card_states);
	(void)cudaFree(on_card_values);
	(void)cudaFree(on_card_cost);
}

static void run_case(int cards, const struct exl3_case *exl3)
{
	static const char *const codebook_names[] = { "3INST", "MCG", "MUL1" };
	static const char *const numerics_names[] = { "EXACT", "FP16" };
	const uint32_t tiles = exl3->ties ? TIE_TILES : BELL_TILES;
	const float *const targets = exl3->ties ? tie_targets : bell_targets;
	char name[ENCODER_FIXTURE_NAME_BYTES];
	(void)snprintf(name, sizeof(name), "exl3 K%d %s %s %s %u tiles",
		       exl3->bits, codebook_names[exl3->codebook],
		       numerics_names[exl3->numerics],
		       exl3->ties ? "ties" : "bell", tiles);
	expect(exl3_encode_reference(exl3->bits, exl3->codebook, exl3->numerics,
				     (long)tiles, targets, states, values,
				     tile_cost) == 0,
	       name);
	for (int card = 0; card < cards; card++) {
		expect(cudaSetDevice(card) == cudaSuccess, "the card is set");
		card_case(card, exl3, tiles, targets, name);
	}
}

static void refusals(void)
{
	expect(cudaSetDevice(0) == cudaSuccess, "card 0 is set");
	expect(exl3_encode(LEAST_BITS - 1, EXL3_ENCODE_3INST, EXL3_ENCODE_EXACT,
			   1, NULL, NULL, NULL, NULL,
			   NULL) == cudaErrorInvalidValue,
	       "K 0 refused");
	expect(exl3_encode(MOST_BITS + 1, EXL3_ENCODE_3INST, EXL3_ENCODE_EXACT,
			   1, NULL, NULL, NULL, NULL,
			   NULL) == cudaErrorInvalidValue,
	       "K 9 refused");
	expect(exl3_encode(LEAST_BITS, EXL3_ENCODE_MUL1 + 1, EXL3_ENCODE_EXACT,
			   1, NULL, NULL, NULL, NULL,
			   NULL) == cudaErrorInvalidValue,
	       "a codebook past the last refused");
	expect(exl3_encode(LEAST_BITS, EXL3_ENCODE_3INST, NUMERICS_COUNT, 1,
			   NULL, NULL, NULL, NULL,
			   NULL) == cudaErrorInvalidValue,
	       "numerics past the last refused");
	expect(exl3_encode(LEAST_BITS, EXL3_ENCODE_3INST, EXL3_ENCODE_EXACT, -1,
			   NULL, NULL, NULL, NULL,
			   NULL) == cudaErrorInvalidValue,
	       "negative tiles refused");
	expect(exl3_encode(LEAST_BITS, EXL3_ENCODE_3INST, EXL3_ENCODE_EXACT, 0,
			   NULL, NULL, NULL, NULL, NULL) == cudaSuccess,
	       "no tiles: nothing to do");
}

int main(void)
{
	const int cards = encoder_card_count();
	if (cards == 0)
		return 1;
	encoder_fixture_bells(SEED_BELL, 1.0f, bell_targets,
			      (size_t)BELL_TILES * TILE_VALUES);
	encoder_fixture_bells(SEED_TIES, 1.0f, tie_targets,
			      (size_t)TIE_TILES * TILE_VALUES);
	for (uint32_t index = 0; index < TIE_TILES * TILE_VALUES; index++)
		tie_targets[index] =
			(float)(int32_t)(tie_targets[index] * TIE_STEPS) /
			TIE_STEPS;
	for (int numerics = EXL3_ENCODE_EXACT; numerics < NUMERICS_COUNT;
	     numerics++)
		for (int bits = LEAST_BITS; bits <= MOST_BITS; bits++) {
			const struct exl3_case exl3 = { bits, EXL3_ENCODE_3INST,
							numerics, false };
			run_case(cards, &exl3);
		}
	for (uint32_t index = 0;
	     index <
	     sizeof(other_codebook_cases) / sizeof(other_codebook_cases[0]);
	     index++)
		run_case(cards, &other_codebook_cases[index]);
	refusals();
	(void)printf("exl3_encode_card_test: %d cards, %u failed\n", cards,
		     failures);
	return failures == 0 ? 0 : 1;
}
