/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_beam_reference_test: the normative FITQ beam search (tools/convert/fitq_beam_reference.c) against its fixture
 * (tools/convert/fixtures/fitq_beam.txt, encoder_fixture.h): the words, tile costs and total of two tiles a case, at
 * t2, t2p5 and t3 (kS 8, 10 and 12): keep 8, 16 and 64 plain; keep 16 with the closure lookahead; the widened tail
 * (keep 16 to 64 and 64 to 256 over two steps); keep 16 weighted by column (two column tiles); a tie set (targets
 * rounded to whole values: whole squared errors, many equal costs) plain and with the tail; and t3 at keep 512. The
 * refusals hold (an odd kS, kS 14, keep 0, a tail without the lookahead, weights over no column tile). --write writes
 * the fixture.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "encoder_fixture.h"
#include "fitq_beam_reference.h"

#define FIXTURE_PATH "tools/convert/fixtures/fitq_beam.txt"
#define TILE_VALUES 256u
#define TILE_SIDE 16u
#define TILES 2u
#define COLUMN_TILES 2u
#define WORDS_PER_SYMBOL_BIT 2u /* a tile's words: 2 kS */
#define MOST_SYMBOL_BITS 12
#define TARGET_CENTRE 127.5f /* the values' middle */
#define TARGET_SCALE 32.0f
#define TARGET_MOST 255.0f
#define WEIGHT_LEAST 0.25f
#define WEIGHT_STEP 0x1p-8f
#define WEIGHT_BYTE_MASK 0xFFu
#define TAIL_STEPS 2
#define TAIL_WIDENING 4 /* tail_keep: four times keep */
#define SEED_TARGETS 21u
#define SEED_WEIGHTS 22u

struct beam_case {
	int symbol_bits;
	int keep;
	int lookahead;
	int tail_keep;
	int tail_steps;
	bool weighted;
	bool ties;
	uint32_t tiles;
};

static float targets[TILES * TILE_VALUES];
static float tie_targets[TILES * TILE_VALUES];
static float weights[COLUMN_TILES * TILE_SIDE];
static uint32_t words[TILES * WORDS_PER_SYMBOL_BIT * MOST_SYMBOL_BITS];
static float tile_cost[TILES];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static void run_case(struct encoder_fixture *fixture,
		     const struct beam_case *beam)
{
	char name[ENCODER_FIXTURE_NAME_BYTES];
	(void)snprintf(
		name, sizeof(name),
		"fitq_beam kS %d keep %d lookahead %d tail %d over %d %s %s %u tiles",
		beam->symbol_bits, beam->keep, beam->lookahead, beam->tail_keep,
		beam->tail_steps, beam->weighted ? "weighted" : "plain",
		beam->ties ? "ties" : "bell", beam->tiles);
	const double total = fitq_beam_reference_encode(
		beam->symbol_bits, beam->keep, beam->lookahead, beam->tail_keep,
		beam->tail_steps, (long)beam->tiles,
		beam->ties ? tie_targets : targets,
		beam->weighted ? weights : NULL, COLUMN_TILES, words,
		tile_cost);
	expect(total >= 0.0, name);
	struct sha256_stream outputs;
	sha256_begin(&outputs);
	encoder_fixture_feed(&outputs, words,
			     sizeof(words[0]) * WORDS_PER_SYMBOL_BIT *
				     (uint32_t)beam->symbol_bits * beam->tiles);
	encoder_fixture_feed(&outputs, tile_cost,
			     sizeof(tile_cost[0]) * beam->tiles);
	encoder_fixture_feed(&outputs, &total, sizeof(total));
	encoder_fixture_case(fixture, name, &outputs);
}

static void refusals(void)
{
	expect(fitq_beam_reference_encode(MOST_SYMBOL_BITS - 1, TAIL_WIDENING,
					  0, TAIL_WIDENING, 0, 1, targets, NULL,
					  1, words, NULL) < 0.0,
	       "an odd kS refused");
	expect(fitq_beam_reference_encode(MOST_SYMBOL_BITS + TAIL_STEPS,
					  TAIL_WIDENING, 0, TAIL_WIDENING, 0, 1,
					  targets, NULL, 1, words, NULL) < 0.0,
	       "kS 14 refused");
	expect(fitq_beam_reference_encode(MOST_SYMBOL_BITS, 0, 0, 1, 0, 1,
					  targets, NULL, 1, words, NULL) < 0.0,
	       "keep 0 refused");
	expect(fitq_beam_reference_encode(MOST_SYMBOL_BITS, TAIL_WIDENING, 0,
					  TAIL_WIDENING, TAIL_STEPS, 1, targets,
					  NULL, 1, words, NULL) < 0.0,
	       "a tail without the lookahead refused");
	expect(fitq_beam_reference_encode(MOST_SYMBOL_BITS, TAIL_WIDENING, 0,
					  TAIL_WIDENING, 0, 1, targets, weights,
					  0, words, NULL) < 0.0,
	       "weights over no column tile refused");
}

int main(int argument_count, char **arguments)
{
	static struct encoder_fixture fixture;
	static const int symbol_bits[] = { 8, 10, 12 };
	static const int keeps[] = { 8, 16, 64 };
	enum { MIDDLE_KEEP = 16, WIDE_KEEP = 64, MOST_KEEP = 512 };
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
	uint64_t state = SEED_WEIGHTS;
	for (uint32_t index = 0; index < COLUMN_TILES * TILE_SIDE; index++)
		weights[index] =
			WEIGHT_LEAST + (float)(encoder_fixture_next(&state) &
					       WEIGHT_BYTE_MASK) *
					       WEIGHT_STEP;
	for (uint32_t code = 0;
	     code < sizeof(symbol_bits) / sizeof(symbol_bits[0]); code++) {
		const int bits = symbol_bits[code];
		for (uint32_t keep = 0; keep < sizeof(keeps) / sizeof(keeps[0]);
		     keep++) {
			const struct beam_case plain = { bits,	keeps[keep],
							 0,	keeps[keep],
							 0,	false,
							 false, TILES };
			run_case(&fixture, &plain);
		}
		const struct beam_case others[] = {
			{ bits, MIDDLE_KEEP, 1, MIDDLE_KEEP, 0, false, false,
			  TILES },
			{ bits, MIDDLE_KEEP, 1, TAIL_WIDENING * MIDDLE_KEEP,
			  TAIL_STEPS, false, false, TILES },
			{ bits, WIDE_KEEP, 1, TAIL_WIDENING * WIDE_KEEP,
			  TAIL_STEPS, false, false, TILES },
			{ bits, MIDDLE_KEEP, 0, MIDDLE_KEEP, 0, true, false,
			  TILES },
			{ bits, MIDDLE_KEEP, 0, MIDDLE_KEEP, 0, false, true,
			  TILES },
			{ bits, MIDDLE_KEEP, 1, TAIL_WIDENING * MIDDLE_KEEP,
			  TAIL_STEPS, false, true, TILES },
		};
		for (uint32_t other = 0;
		     other < sizeof(others) / sizeof(others[0]); other++)
			run_case(&fixture, &others[other]);
	}
	const struct beam_case widest = {
		MOST_SYMBOL_BITS, MOST_KEEP, 0, MOST_KEEP, 0, false, false, 1u
	};
	run_case(&fixture, &widest);
	refusals();
	const int fixture_status = encoder_fixture_close(&fixture);
	if (failures != 0)
		(void)fprintf(stderr, "fitq_beam_reference_test: %u failed\n",
			      failures);
	return failures == 0 && fixture_status == 0 ? 0 : 1;
}
