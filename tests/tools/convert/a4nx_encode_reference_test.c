/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * a4nx_encode_reference_test: the A4NX tile search's CPU reference (tools/convert/a4nx_encode_reference.c) against its
 * fixture (tools/convert/fixtures/a4nx_encode.txt, encoder_fixture.h): the exact search's windows, stored words and
 * tile costs at K3 on a bell tile and a tie tile (whole code units: many equal costs) and at K2.5 on a bell tile (K2's
 * exact search, about 5 s a tile, is the card test's); the wide beam's at widths 32, 160 and 192 at K2 and K2.5 on two
 * bell tiles and a tie tile; a tile's targets from 16 x 16 weights; X of values through and past the clamp. Words
 * unpack to their windows; a beam is never below the exact cost; the refusals hold (bits_x2 3 and 7, width 0).
 * --write writes the fixture.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "a4nx_encode_reference.h"
#include "encoder_fixture.h"

#define FIXTURE_PATH "tools/convert/fixtures/a4nx_encode.txt"
#define TILE_VALUES 256u
#define TILE_STATES 64u
#define TILE_SIDE 16
#define BELL_TILES 2u
#define TIE_TILES 1u
#define WORDS_PER_BITS_X2 4u /* a tile's stored words: 4 bits_x2 */
#define MOST_WORDS (WORDS_PER_BITS_X2 * 6u)
#define BITS_X2_K2 4
#define BITS_X2_K2_5 5
#define BITS_X2_K3 6
#define TARGET_SCALE \
	4.0f /* bell values to code units: about 4.6 code units of deviation */
#define WEIGHT_SCALE 0.25f
#define SEED_BELL 11u
#define SEED_TIES 12u
#define SEED_WEIGHTS 13u
#define SEED_UNITS 14u
#define UNIT_VALUES 64u
#define UNIT_SCALE \
	16.0f /* bell values to +-64: through and past the clamp of 31.75 */
#define INPUT_SETS 2u /* bell, ties */

struct a4nx_case {
	int bits_x2;
	int width; /* 0: the exact search */
	bool ties;
};

static const struct a4nx_case cases[] = {
	{ BITS_X2_K3, 0, false },    { BITS_X2_K3, 0, true },
	{ BITS_X2_K2_5, 0, false },  { BITS_X2_K2, 32, false },
	{ BITS_X2_K2, 32, true },    { BITS_X2_K2, 192, false },
	{ BITS_X2_K2, 192, true },   { BITS_X2_K2_5, 32, false },
	{ BITS_X2_K2_5, 32, true },  { BITS_X2_K2_5, 160, false },
	{ BITS_X2_K2_5, 160, true }, { BITS_X2_K2_5, 192, false },
};

static float bell_targets[BELL_TILES * TILE_VALUES];
static float tie_targets[TIE_TILES * TILE_VALUES];
static uint32_t windows[BELL_TILES * TILE_STATES];
static uint32_t unpacked[TILE_STATES];
static uint32_t words[BELL_TILES * MOST_WORDS];
static int64_t tile_cost[BELL_TILES];
static int64_t exact_cost
	[BITS_X2_K3 + 1]
	[INPUT_SETS]; /* the exact case's first tile, by bits_x2 and set */
static bool exact_known[BITS_X2_K3 + 1][INPUT_SETS];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static void run_case(struct encoder_fixture *fixture,
		     const struct a4nx_case *a4nx)
{
	const uint32_t tiles =
		a4nx->ties ? TIE_TILES : (a4nx->width == 0 ? 1u : BELL_TILES);
	const uint32_t word_count = WORDS_PER_BITS_X2 * (uint32_t)a4nx->bits_x2;
	char name[ENCODER_FIXTURE_NAME_BYTES];
	if (a4nx->width == 0)
		(void)snprintf(name, sizeof(name),
			       "a4nx exact bits_x2 %d %s %u tiles",
			       a4nx->bits_x2, a4nx->ties ? "ties" : "bell",
			       tiles);
	else
		(void)snprintf(name, sizeof(name),
			       "a4nx beam %d bits_x2 %d %s %u tiles",
			       a4nx->width, a4nx->bits_x2,
			       a4nx->ties ? "ties" : "bell", tiles);
	const float *const targets = a4nx->ties ? tie_targets : bell_targets;
	const int status =
		a4nx->width == 0 ?
			a4nx_encode_reference(a4nx->bits_x2, (long)tiles,
					      targets, windows, tile_cost) :
			a4nx_encode_reference_beam(a4nx->bits_x2, a4nx->width,
						   (long)tiles, targets,
						   windows, tile_cost);
	expect(status == 0, name);
	const uint32_t set = a4nx->ties ? 1u : 0u;
	if (a4nx->width == 0) {
		exact_cost[a4nx->bits_x2][set] = tile_cost[0];
		exact_known[a4nx->bits_x2][set] = true;
	} else if (exact_known[a4nx->bits_x2][set])
		expect(tile_cost[0] >= exact_cost[a4nx->bits_x2][set],
		       "the beam never below the exact cost");
	for (size_t tile = 0; tile < tiles; tile++) {
		a4nx_pack_tile(a4nx->bits_x2, windows + tile * TILE_STATES,
			       words + tile * word_count);
		a4nx_unpack_tile(a4nx->bits_x2, words + tile * word_count,
				 unpacked);
		bool same = true;
		for (uint32_t state = 0; state < TILE_STATES; state++)
			same = same &&
			       unpacked[state] ==
				       windows[tile * TILE_STATES + state];
		expect(same, "the words unpack to their windows");
	}
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, windows,
			     sizeof(windows[0]) * TILE_STATES * tiles);
	encoder_fixture_feed(&outputs, words,
			     sizeof(words[0]) * word_count * tiles);
	encoder_fixture_feed(&outputs, tile_cost, sizeof(tile_cost[0]) * tiles);
	encoder_fixture_case(fixture, name, &outputs);
}

static void targets_and_units(struct encoder_fixture *fixture)
{
	float weights[TILE_VALUES], tile_targets[TILE_VALUES],
		unit_inputs[UNIT_VALUES];
	int32_t units[UNIT_VALUES];
	encoder_fixture_bells(SEED_WEIGHTS, 1.0f, weights, TILE_VALUES);
	a4nx_tile_targets(weights, TILE_SIDE, WEIGHT_SCALE, tile_targets);
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, tile_targets, sizeof(tile_targets));
	encoder_fixture_case(
		fixture, "a4nx tile targets of 16 x 16 bell weights times 1/4",
		&outputs);
	encoder_fixture_bells(SEED_UNITS, UNIT_SCALE, unit_inputs, UNIT_VALUES);
	for (uint32_t index = 0; index < UNIT_VALUES; index++)
		units[index] = a4nx_target_units(unit_inputs[index]);
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, units, sizeof(units));
	encoder_fixture_case(fixture,
			     "a4nx target units of 64 bell values times 16",
			     &outputs);
}

static void refusals(void)
{
	expect(a4nx_encode_reference(BITS_X2_K2 - 1, 1, bell_targets, windows,
				     tile_cost) == -1,
	       "bits_x2 3 refused");
	expect(a4nx_encode_reference(BITS_X2_K3 + 1, 1, bell_targets, windows,
				     tile_cost) == -1,
	       "bits_x2 7 refused");
	expect(a4nx_encode_reference_beam(BITS_X2_K2, 0, 1, bell_targets,
					  windows, tile_cost) == -1,
	       "width 0 refused");
}

int main(int argument_count, char **arguments)
{
	static struct encoder_fixture fixture;
	if (!encoder_fixture_open(&fixture, FIXTURE_PATH, argument_count,
				  arguments))
		return 1;
	encoder_fixture_bells(SEED_BELL, TARGET_SCALE, bell_targets,
			      (size_t)BELL_TILES * TILE_VALUES);
	encoder_fixture_bells(SEED_TIES, TARGET_SCALE, tie_targets,
			      (size_t)TIE_TILES * TILE_VALUES);
	for (uint32_t index = 0; index < TIE_TILES * TILE_VALUES; index++)
		tie_targets[index] = (float)(int32_t)tie_targets[index];
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		run_case(&fixture, &cases[index]);
	targets_and_units(&fixture);
	refusals();
	const int fixture_status = encoder_fixture_close(&fixture);
	if (failures != 0)
		(void)fprintf(stderr, "a4nx_encode_reference_test: %u failed\n",
			      failures);
	return failures == 0 && fixture_status == 0 ? 0 : 1;
}
