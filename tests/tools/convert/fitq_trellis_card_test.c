/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_trellis_card_test: the cards' search of FITQ's monolithic codes (tools/convert/fitq_trellis.cu,
 * fitq_cuda_encode) against the CPU's (fitq_trellis.c) on every card (encoder_card.h): the words and summed squared
 * error of the reference test's cases (two bell tiles at kS 8, 10 and 12: keep 8 and 16 plain, keep 16 with the
 * closure lookahead (fitq_cuda_lookahead), keep 16 widened to 64 over the tail's two positions (fitq_cuda_tail), and
 * a tie set at keep 16 plain), the bell targets rounded to 1/8 of a unit. The card scores a target to 1/256 of a unit
 * and sums the squared errors in float in another order than the CPU (fitq_trellis.cu); on targets of 1/8 each
 * squared error is a multiple of 2^-6 and every sum below 2^18 is exact in float, so the two searches see the same
 * scores and agree bit for bit. The summed error is the tiles' errors summed in double in tile order, as the CPU
 * sums them. The card takes the targets [256][tiles] and
 * writes the words [kS * 2][tiles]: the test turns both. The refusals hold (kS 0 and 13, keep 0 and 4097, a tail past
 * its most: cudaErrorInvalidValue).
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "encoder_card.h"
#include "encoder_fixture.h"
#include "fitq_trellis.h"

#define TILE_VALUES 256u
#define TILES 2u
#define WORDS_PER_SYMBOL_BIT 2u /* a tile's words: 2 kS */
#define MOST_SYMBOL_BITS 12
#define MOST_WORDS (TILES * WORDS_PER_SYMBOL_BIT * MOST_SYMBOL_BITS)
#define MOST_KEEP 4096
#define TARGET_CENTRE 127.5f
#define TARGET_SCALE 32.0f
#define TARGET_MOST 255.0f
#define TARGET_GRID \
	8.0f /* the bell targets: to 1/8 of a unit (the scores exact in float) */
#define TAIL_STEPS 2
#define TAIL_WIDENING 4
#define TAIL_PAST_MOST 4097 /* windows past any tail's most */
#define SEED_TARGETS 51u
#define WHAT_BYTES 224u

/* fitq_trellis.cu's entry points (extern "C"; their CPU form is fitq_trellis.h's) */
int fitq_cuda_encode(int device, int symbol_bits, int keep, long tiles,
		     const float *targets_host, uint32_t *words_host,
		     float *sse_host);
int fitq_cuda_lookahead(int on);
int fitq_cuda_tail(int keep, int steps);

enum trellis_search { PLAIN, LOOKAHEAD, TAIL };

struct trellis_case {
	int symbol_bits;
	int keep;
	enum trellis_search search;
	bool ties;
};

static float targets[TILES * TILE_VALUES], tie_targets[TILES * TILE_VALUES];
static float turned_targets[TILES * TILE_VALUES];
static uint32_t words[MOST_WORDS], card_words[MOST_WORDS],
	turned_words[MOST_WORDS];
static float card_sse[TILES];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static double cpu_search(const struct trellis_case *trellis,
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

static void card_case(int card, const struct trellis_case *trellis,
		      double total, const char *name)
{
	const uint32_t word_count =
		WORDS_PER_SYMBOL_BIT * (uint32_t)trellis->symbol_bits;
	expect(fitq_cuda_lookahead(trellis->search == LOOKAHEAD) == 0,
	       "the lookahead is set");
	expect(fitq_cuda_tail(
		       trellis->search == TAIL ? TAIL_WIDENING * trellis->keep :
						 0,
		       trellis->search == TAIL ? TAIL_STEPS : 0) == cudaSuccess,
	       "the tail is set");
	const bool ran = fitq_cuda_encode(card, trellis->symbol_bits,
					  trellis->keep, TILES, turned_targets,
					  turned_words,
					  card_sse) == cudaSuccess;
	double card_total = 0.0;
	for (uint32_t tile = 0; tile < TILES; tile++) {
		card_total += (double)card_sse[tile];
		for (uint32_t word = 0; word < word_count; word++)
			card_words[tile * word_count + word] =
				turned_words[word * TILES + tile];
	}
	char what[WHAT_BYTES];
	(void)snprintf(what, sizeof(what), "%s on card %d", name, card);
	expect(ran &&
		       encoder_card_same(card_words, words,
					 sizeof(uint32_t) * word_count *
						 TILES) &&
		       encoder_card_same(&card_total, &total, sizeof(total)),
	       what);
	expect(fitq_cuda_lookahead(0) == 0 &&
		       fitq_cuda_tail(0, 0) == cudaSuccess,
	       "the knobs are reset");
}

static void run_case(int cards, const struct trellis_case *trellis)
{
	static const char *const search_names[] = { "plain", "lookahead",
						    "tail" };
	char name[ENCODER_FIXTURE_NAME_BYTES];
	(void)snprintf(name, sizeof(name),
		       "fitq_trellis kS %d keep %d %s %s 2 tiles",
		       trellis->symbol_bits, trellis->keep,
		       search_names[trellis->search],
		       trellis->ties ? "ties" : "bell to 1/8");
	const float *const tile_targets = trellis->ties ? tie_targets : targets;
	const double total = cpu_search(trellis, tile_targets);
	expect(total >= 0.0, name);
	for (uint32_t tile = 0; tile < TILES; tile++)
		for (uint32_t value = 0; value < TILE_VALUES; value++)
			turned_targets[value * TILES + tile] =
				tile_targets[tile * TILE_VALUES + value];
	for (int card = 0; card < cards; card++)
		card_case(card, trellis, total, name);
}

static void refusals(void)
{
	expect(fitq_cuda_encode(0, 0, TAIL_WIDENING, 1, targets, words,
				card_sse) == cudaErrorInvalidValue,
	       "kS 0 refused");
	expect(fitq_cuda_encode(0, MOST_SYMBOL_BITS + 1, TAIL_WIDENING, 1,
				targets, words,
				card_sse) == cudaErrorInvalidValue,
	       "kS 13 refused");
	expect(fitq_cuda_encode(0, MOST_SYMBOL_BITS, 0, 1, targets, words,
				card_sse) == cudaErrorInvalidValue,
	       "keep 0 refused");
	expect(fitq_cuda_encode(0, MOST_SYMBOL_BITS, MOST_KEEP + 1, 1, targets,
				words, card_sse) == cudaErrorInvalidValue,
	       "keep 4097 refused");
	expect(fitq_cuda_tail(TAIL_PAST_MOST, TAIL_STEPS) ==
		       cudaErrorInvalidValue,
	       "a tail past its most refused");
}

int main(void)
{
	static const int symbol_bits[] = { 8, 10, 12 };
	enum { NARROW_KEEP = 8, MIDDLE_KEEP = 16 };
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
		targets[index] =
			rintf(targets[index] * TARGET_GRID) / TARGET_GRID;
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
			run_case(cards, &cases[index]);
	}
	refusals();
	(void)printf("fitq_trellis_card_test: %d cards, %u failed\n", cards,
		     failures);
	return failures == 0 ? 0 : 1;
}
