/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_encode_reference_test: the EXL3 tile encoder's CPU reference (tools/convert/exl3_encode_reference.c) against its
 * fixture (tools/convert/fixtures/exl3_encode.txt, encoder_fixture.h): the states, values and tile costs of two bell
 * tiles at every K of 3INST in both numerics, at K 2, 4 and 8 of MCG and MUL1 in the exact numerics and K 4 in FP16's,
 * and of a tie tile (the bell cut to quarters toward 0: many equal costs) at K 2 and 4 in both. Each case's states
 * form the trellis's ring (a state's high 16 - K bits its predecessor's low ones), and the refusals hold (K 0 and 9, a
 * codebook or numerics past the last, negative tiles). --write writes the fixture.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "encoder_fixture.h"
#include "exl3_encode_reference.h"

#define FIXTURE_PATH "tools/convert/fixtures/exl3_encode.txt"
#define TILE_VALUES 256u
#define BELL_TILES 2u
#define TIE_TILES 1u
#define STATE_BITS 16u
#define STATE_MASK 0xFFFFu
#define LEAST_BITS 1
#define MOST_BITS 8
#define TIE_STEPS 4.0f /* tie targets: quarters */
#define SEED_BELL 1u
#define SEED_TIES 2u
#define CODEBOOK_COUNT 3
#define NUMERICS_COUNT 2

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

static const char *const codebook_names[CODEBOOK_COUNT] = { "3INST", "MCG",
							    "MUL1" };
static const char *const numerics_names[NUMERICS_COUNT] = { "EXACT", "FP16" };

static float bell_targets[BELL_TILES * TILE_VALUES];
static float tie_targets[TIE_TILES * TILE_VALUES];
static uint16_t states[BELL_TILES * TILE_VALUES];
static float values[BELL_TILES * TILE_VALUES];
static float tile_cost[BELL_TILES];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* each position's state: its high 16 - K bits the previous position's low ones, around the ring */
static bool states_form_rings(const uint16_t *tile_states, uint32_t tiles,
			      int bits)
{
	const uint32_t edge_mask = STATE_MASK >> (uint32_t)bits;
	for (uint32_t tile = 0; tile < tiles; tile++)
		for (uint32_t position = 0; position < TILE_VALUES;
		     position++) {
			const uint32_t
				state = tile_states[tile * TILE_VALUES +
						    position],
				previous = tile_states[tile * TILE_VALUES +
						       (position + TILE_VALUES -
							1u) % TILE_VALUES];
			if (state >> (uint32_t)bits != (previous & edge_mask))
				return false;
		}
	return true;
}

static void run_case(struct encoder_fixture *fixture,
		     const struct exl3_case *exl3)
{
	const uint32_t tiles = exl3->ties ? TIE_TILES : BELL_TILES;
	char name[ENCODER_FIXTURE_NAME_BYTES];
	(void)snprintf(name, sizeof(name), "exl3 K%d %s %s %s %u tiles",
		       exl3->bits, codebook_names[exl3->codebook],
		       numerics_names[exl3->numerics],
		       exl3->ties ? "ties" : "bell", tiles);
	const int status = exl3_encode_reference(
		exl3->bits, exl3->codebook, exl3->numerics, (long)tiles,
		exl3->ties ? tie_targets : bell_targets, states, values,
		tile_cost);
	expect(status == 0, name);
	expect(states_form_rings(states, tiles, exl3->bits),
	       "the states form the trellis's ring");
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, states,
			     sizeof(states[0]) * TILE_VALUES * tiles);
	encoder_fixture_feed(&outputs, values,
			     sizeof(values[0]) * TILE_VALUES * tiles);
	encoder_fixture_feed(&outputs, tile_cost, sizeof(tile_cost[0]) * tiles);
	encoder_fixture_case(fixture, name, &outputs);
}

static void refusals(void)
{
	expect(exl3_encode_reference(LEAST_BITS - 1, EXL3_ENCODE_3INST,
				     EXL3_ENCODE_EXACT, 1, bell_targets, states,
				     NULL, NULL) == -1,
	       "K 0 refused");
	expect(exl3_encode_reference(MOST_BITS + 1, EXL3_ENCODE_3INST,
				     EXL3_ENCODE_EXACT, 1, bell_targets, states,
				     NULL, NULL) == -1,
	       "K 9 refused");
	expect(exl3_encode_reference(LEAST_BITS, CODEBOOK_COUNT,
				     EXL3_ENCODE_EXACT, 1, bell_targets, states,
				     NULL, NULL) == -1,
	       "a codebook past the last refused");
	expect(exl3_encode_reference(LEAST_BITS, EXL3_ENCODE_3INST,
				     NUMERICS_COUNT, 1, bell_targets, states,
				     NULL, NULL) == -1,
	       "numerics past the last refused");
	expect(exl3_encode_reference(LEAST_BITS, EXL3_ENCODE_3INST,
				     EXL3_ENCODE_EXACT, -1, bell_targets,
				     states, NULL, NULL) == -1,
	       "negative tiles refused");
}

int main(int argument_count, char **arguments)
{
	static struct encoder_fixture fixture;
	if (!encoder_fixture_open(&fixture, FIXTURE_PATH, argument_count,
				  arguments))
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
			run_case(&fixture, &exl3);
		}
	for (uint32_t index = 0;
	     index <
	     sizeof(other_codebook_cases) / sizeof(other_codebook_cases[0]);
	     index++)
		run_case(&fixture, &other_codebook_cases[index]);
	refusals();
	const int fixture_status = encoder_fixture_close(&fixture);
	if (failures != 0)
		(void)fprintf(stderr, "exl3_encode_reference_test: %u failed\n",
			      failures);
	return failures == 0 && fixture_status == 0 ? 0 : 1;
}
