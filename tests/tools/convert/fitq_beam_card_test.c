/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_beam_card_test: the cards' FITQ beam search (tools/convert/fitq_beam.cu) against the normative one
 * (fitq_beam_reference.c) on every card (encoder_card.h): the words and tile costs of the reference test's cases (two
 * tiles a case at t2, t2p5 and t3: keep 8, 16 and 64 plain; keep 16 with the closure lookahead; the widened tail;
 * keep 16 weighted by column; a tie set plain and with the tail; t3 at keep 512), each under the knobs' settings: the
 * defaults (the fast kernel, sm_80's own kernels, a group's candidates appended at once), the committed kernel,
 * sm_80's kernels off, and the appends a unit at a time. The card takes the targets [256][tiles] and writes the words
 * [kS * 2][tiles]: the test turns both. The refusals hold (an odd kS, kS 14, weights over no column tile, a tail
 * without the lookahead, a tail narrower than keep, an unknown kernel: cudaErrorInvalidValue).
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "encoder_card.h"
#include "encoder_fixture.h"
#include "fitq_beam.h"
#include "fitq_beam_reference.h"

#define TILE_VALUES 256u
#define TILE_SIDE 16u
#define TILES 2u
#define COLUMN_TILES 2u
#define WORDS_PER_SYMBOL_BIT 2u /* a tile's words: 2 kS */
#define MOST_SYMBOL_BITS 12
#define MOST_WORDS (TILES * WORDS_PER_SYMBOL_BIT * MOST_SYMBOL_BITS)
#define TARGET_CENTRE 127.5f
#define TARGET_SCALE 32.0f
#define TARGET_MOST 255.0f
#define WEIGHT_LEAST 0.25f
#define WEIGHT_STEP 0x1p-8f
#define WEIGHT_BYTE_MASK 0xFFu
#define TAIL_STEPS 2
#define TAIL_WIDENING 4
#define SEED_TARGETS 21u
#define SEED_WEIGHTS 22u
#define WHAT_BYTES 224u

enum knob_setting {
	DEFAULTS,
	COMMITTED_KERNEL,
	NO_SM80_KERNELS,
	UNIT_APPENDS,
	KNOB_SETTINGS
};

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

static float targets[TILES * TILE_VALUES], tie_targets[TILES * TILE_VALUES];
static float turned_targets[TILES * TILE_VALUES];
static float weights[COLUMN_TILES * TILE_SIDE];
static uint32_t words[MOST_WORDS], card_words[MOST_WORDS],
	turned_words[MOST_WORDS];
static float tile_cost[TILES], card_cost[TILES];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static void set_knobs(enum knob_setting setting)
{
	expect(fitq_beam_kernel(setting == COMMITTED_KERNEL ?
					FITQ_BEAM_COMMITTED :
					FITQ_BEAM_FAST) == cudaSuccess,
	       "the kernel is set");
	fitq_beam_sm80_kernels(setting != NO_SM80_KERNELS);
	fitq_beam_group_append(setting != UNIT_APPENDS);
}

static void card_case(int card, const struct beam_case *beam, const char *name)
{
	const uint32_t word_count =
		WORDS_PER_SYMBOL_BIT * (uint32_t)beam->symbol_bits;
	const float *const tile_targets = beam->ties ? tie_targets : targets;
	for (uint32_t tile = 0; tile < beam->tiles; tile++)
		for (uint32_t value = 0; value < TILE_VALUES; value++)
			turned_targets[value * beam->tiles + tile] =
				tile_targets[tile * TILE_VALUES + value];
	float *const on_card_targets = encoder_card_upload(
		turned_targets, sizeof(float) * TILE_VALUES * beam->tiles);
	float *const on_card_weights =
		encoder_card_upload(weights, sizeof(weights));
	uint32_t *const on_card_words = encoder_card_upload(
		NULL, sizeof(uint32_t) * word_count * beam->tiles);
	float *const on_card_cost =
		encoder_card_upload(NULL, sizeof(float) * beam->tiles);
	const bool held = on_card_targets != NULL && on_card_weights != NULL &&
			  on_card_words != NULL && on_card_cost != NULL;
	for (int setting = DEFAULTS; setting < KNOB_SETTINGS; setting++) {
		set_knobs((enum knob_setting)setting);
		const bool ran =
			held &&
			fitq_beam_encode(
				beam->symbol_bits, beam->keep, beam->lookahead,
				beam->tail_keep, beam->tail_steps,
				(long)beam->tiles, on_card_targets,
				beam->weighted ? on_card_weights : NULL,
				COLUMN_TILES, on_card_words, on_card_cost,
				NULL) == cudaSuccess &&
			encoder_card_download(turned_words, on_card_words,
					      sizeof(uint32_t) * word_count *
						      beam->tiles) &&
			encoder_card_download(card_cost, on_card_cost,
					      sizeof(float) * beam->tiles);
		for (uint32_t tile = 0; tile < beam->tiles; tile++)
			for (uint32_t word = 0; word < word_count; word++)
				card_words[tile * word_count + word] =
					turned_words[word * beam->tiles + tile];
		char what[WHAT_BYTES];
		(void)snprintf(what, sizeof(what),
			       "%s on card %d, knob setting %d", name, card,
			       setting);
		expect(ran &&
			       encoder_card_same(card_words, words,
						 sizeof(uint32_t) * word_count *
							 beam->tiles) &&
			       encoder_card_same(card_cost, tile_cost,
						 sizeof(float) * beam->tiles),
		       what);
	}
	set_knobs(DEFAULTS);
	(void)cudaFree(on_card_targets);
	(void)cudaFree(on_card_weights);
	(void)cudaFree(on_card_words);
	(void)cudaFree(on_card_cost);
}

static void run_case(int cards, const struct beam_case *beam)
{
	char name[ENCODER_FIXTURE_NAME_BYTES];
	(void)snprintf(
		name, sizeof(name),
		"fitq_beam kS %d keep %d lookahead %d tail %d over %d %s %s %u tiles",
		beam->symbol_bits, beam->keep, beam->lookahead, beam->tail_keep,
		beam->tail_steps, beam->weighted ? "weighted" : "plain",
		beam->ties ? "ties" : "bell", beam->tiles);
	expect(fitq_beam_reference_encode(
		       beam->symbol_bits, beam->keep, beam->lookahead,
		       beam->tail_keep, beam->tail_steps, (long)beam->tiles,
		       beam->ties ? tie_targets : targets,
		       beam->weighted ? weights : NULL, COLUMN_TILES, words,
		       tile_cost) >= 0.0,
	       name);
	for (int card = 0; card < cards; card++) {
		expect(cudaSetDevice(card) == cudaSuccess, "the card is set");
		card_case(card, beam, name);
	}
}

static void refusals(void)
{
	expect(cudaSetDevice(0) == cudaSuccess, "card 0 is set");
	expect(fitq_beam_encode(MOST_SYMBOL_BITS - 1, TAIL_WIDENING, 0,
				TAIL_WIDENING, 0, 1, NULL, NULL, 1, NULL, NULL,
				NULL) == cudaErrorInvalidValue,
	       "an odd kS refused");
	expect(fitq_beam_encode(MOST_SYMBOL_BITS + TAIL_STEPS, TAIL_WIDENING, 0,
				TAIL_WIDENING, 0, 1, NULL, NULL, 1, NULL, NULL,
				NULL) == cudaErrorInvalidValue,
	       "kS 14 refused");
	expect(fitq_beam_encode(MOST_SYMBOL_BITS, TAIL_WIDENING, 0,
				TAIL_WIDENING, 0, 1, NULL, weights, 0, NULL,
				NULL, NULL) == cudaErrorInvalidValue,
	       "weights over no column tile refused");
	expect(fitq_beam_encode(MOST_SYMBOL_BITS, TAIL_WIDENING, 0,
				TAIL_WIDENING, TAIL_STEPS, 1, NULL, NULL, 1,
				NULL, NULL, NULL) == cudaErrorInvalidValue,
	       "a tail without the lookahead refused");
	expect(fitq_beam_encode(MOST_SYMBOL_BITS, TAIL_WIDENING, 1,
				TAIL_WIDENING - 1, TAIL_STEPS, 1, NULL, NULL, 1,
				NULL, NULL, NULL) == cudaErrorInvalidValue,
	       "a tail narrower than keep refused");
	expect(fitq_beam_kernel(FITQ_BEAM_COMMITTED + 1) ==
		       cudaErrorInvalidValue,
	       "an unknown kernel refused");
}

int main(void)
{
	static const int symbol_bits[] = { 8, 10, 12 };
	static const int keeps[] = { 8, 16, 64 };
	enum { MIDDLE_KEEP = 16, WIDE_KEEP = 64, MOST_KEEP = 512 };
	const int cards = encoder_card_count();
	if (cards == 0)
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
			run_case(cards, &plain);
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
			run_case(cards, &others[other]);
	}
	const struct beam_case widest = {
		MOST_SYMBOL_BITS, MOST_KEEP, 0, MOST_KEEP, 0, false, false, 1u
	};
	run_case(cards, &widest);
	refusals();
	(void)printf("fitq_beam_card_test: %d cards, %u failed\n", cards,
		     failures);
	return failures == 0 ? 0 : 1;
}
