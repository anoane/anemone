/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_trellis_test: FITQ's CPU trellis search (tools/convert/fitq_trellis.c) against its fixture
 * (tools/convert/fixtures/fitq_trellis.txt, encoder_fixture.h): the words and summed squared error of two bell tiles
 * at kS 8, 10 and 12: keep 8 and 16 plain, keep 16 with the closure lookahead, keep 16 widened to 64 over the tail's
 * two positions, and a tie set (the targets rounded to whole values) at keep 16 plain. The decoder's values give the
 * summed error back (to the float sums' rounding), and the refusals hold (kS 0 and 13, keep 0 and 4097, a tail past
 * the lookahead's position). --write writes the fixture.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "encoder_fixture.h"
#include "fitq_trellis.h"

#define FIXTURE_PATH "tools/convert/fixtures/fitq_trellis.txt"
#define TILE_VALUES 256u
#define TILES 2u
#define WORDS_PER_SYMBOL_BIT 2u /* a tile's words: 2 kS */
#define MOST_SYMBOL_BITS 12
#define MOST_KEEP 4096
#define TARGET_CENTRE 127.5f /* the values' middle */
#define TARGET_SCALE 32.0f
#define TARGET_MOST 255.0f
#define TAIL_STEPS 2
#define TAIL_WIDENING 4 /* tail_keep: four times keep */
#define TAIL_PAST_LOOKAHEAD \
	64 /* tail steps no kS's lookahead position reaches */
#define ERROR_SLACK 0x1p-16 /* the decoded error against the float sums' */
#define SEED_TARGETS 51u

enum trellis_search { PLAIN, LOOKAHEAD, TAIL };

struct trellis_case {
	int symbol_bits;
	int keep;
	enum trellis_search search;
	bool ties;
};

static float targets[TILES * TILE_VALUES];
static float tie_targets[TILES * TILE_VALUES];
static uint32_t words[TILES * WORDS_PER_SYMBOL_BIT * MOST_SYMBOL_BITS];
static uint8_t values[TILES * TILE_VALUES];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static double run_search(const struct trellis_case *trellis,
			 const float *tile_targets)
{
	if (trellis->search == LOOKAHEAD)
		return fitq_encode_tiles_lookahead(trellis->symbol_bits,
						   trellis->keep, TILES,
						   tile_targets, words);
	if (trellis->search == TAIL)
		return fitq_encode_tiles_tail(trellis->symbol_bits,
					      trellis->keep,
					      TAIL_WIDENING * trellis->keep,
					      TAIL_STEPS, TILES, tile_targets,
					      words);
	return fitq_encode_tiles(trellis->symbol_bits, trellis->keep, TILES,
				 tile_targets, words);
}

static void run_case(struct encoder_fixture *fixture,
		     const struct trellis_case *trellis)
{
	static const char *const search_names[] = { "plain", "lookahead",
						    "tail" };
	char name[ENCODER_FIXTURE_NAME_BYTES];
	(void)snprintf(name, sizeof(name),
		       "fitq_trellis kS %d keep %d %s %s 2 tiles",
		       trellis->symbol_bits, trellis->keep,
		       search_names[trellis->search],
		       trellis->ties ? "ties" : "bell");
	const float *const tile_targets = trellis->ties ? tie_targets : targets;
	const double total = run_search(trellis, tile_targets);
	expect(total >= 0.0, name);
	fitq_decode_tiles(trellis->symbol_bits, TILES, words, values);
	double decoded = 0.0;
	for (uint32_t index = 0; index < TILES * TILE_VALUES; index++) {
		const double error =
			(double)values[index] - (double)tile_targets[index];
		decoded += error * error;
	}
	expect(fabs(decoded - total) <= ERROR_SLACK * total,
	       "the decoded values give the summed error back");
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, words,
			     sizeof(words[0]) * WORDS_PER_SYMBOL_BIT *
				     (uint32_t)trellis->symbol_bits * TILES);
	encoder_fixture_feed(&outputs, &total, sizeof(total));
	encoder_fixture_case(fixture, name, &outputs);
}

static void refusals(void)
{
	expect(fitq_encode_tiles(0, TAIL_WIDENING, 1, targets, words) < 0.0,
	       "kS 0 refused");
	expect(fitq_encode_tiles(MOST_SYMBOL_BITS + 1, TAIL_WIDENING, 1,
				 targets, words) < 0.0,
	       "kS 13 refused");
	expect(fitq_encode_tiles(MOST_SYMBOL_BITS, 0, 1, targets, words) < 0.0,
	       "keep 0 refused");
	expect(fitq_encode_tiles(MOST_SYMBOL_BITS, MOST_KEEP + 1, 1, targets,
				 words) < 0.0,
	       "keep 4097 refused");
	expect(fitq_encode_tiles_tail(MOST_SYMBOL_BITS, TAIL_WIDENING,
				      TAIL_WIDENING, TAIL_PAST_LOOKAHEAD, 1,
				      targets, words) < 0.0,
	       "a tail past the lookahead's position refused");
}

int main(int argument_count, char **arguments)
{
	static struct encoder_fixture fixture;
	static const int symbol_bits[] = { 8, 10, 12 };
	enum { NARROW_KEEP = 8, MIDDLE_KEEP = 16 };
	if (!encoder_fixture_open(&fixture, FIXTURE_PATH, argument_count,
				  arguments))
		return 1;
	encoder_fixture_bells(SEED_TARGETS, TARGET_SCALE, targets,
			      (size_t)TILES * TILE_VALUES);
	for (uint32_t index = 0; index < TILES * TILE_VALUES; index++) {
		const float value = targets[index] + TARGET_CENTRE;
		targets[index] = value < 0.0f	     ? 0.0f :
				 value > TARGET_MOST ? TARGET_MOST :
						       value;
		tie_targets[index] = rintf(targets[index]);
	}
	for (uint32_t code = 0;
	     code < sizeof(symbol_bits) / sizeof(symbol_bits[0]); code++) {
		const int bits = symbol_bits[code];
		const struct trellis_case cases[] = {
			{ bits, NARROW_KEEP, PLAIN, false },
			{ bits, MIDDLE_KEEP, PLAIN, false },
			{ bits, MIDDLE_KEEP, LOOKAHEAD, false },
			{ bits, MIDDLE_KEEP, TAIL, false },
			{ bits, MIDDLE_KEEP, PLAIN, true },
		};
		for (uint32_t index = 0;
		     index < sizeof(cases) / sizeof(cases[0]); index++)
			run_case(&fixture, &cases[index]);
	}
	refusals();
	const int fixture_status = encoder_fixture_close(&fixture);
	if (failures != 0)
		(void)fprintf(stderr, "fitq_trellis_test: %u failed\n",
			      failures);
	return failures == 0 && fixture_status == 0 ? 0 : 1;
}
