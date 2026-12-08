/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * a4nx_encode_card_test: the cards' A4NX tile search (tools/convert/a4nx_encode.cu) against its CPU reference
 * (a4nx_encode_reference.c) on every card (encoder_card.h): the windows, stored words (a4nx_pack against
 * a4nx_pack_tile) and tile costs of the reference test's cases (the exact search at K3 on a bell tile and a tie tile
 * and at K2.5 on a bell tile; the wide beam at widths 32, 160 and 192 at K2 and K2.5 on two bell tiles and a tie
 * tile) and of K2's exact search on a bell tile (about 5 s on the CPU); each exact case by a4nx_encode_exact and by
 * every search of a4nx_encode_search, and a4nx_encode where the case is its default (K3 exact, K2 at width 192, K2.5
 * at 160); the targets of two tiles of 16 x 16 bell weights (a4nx_fragment_targets against a4nx_tile_targets). The
 * refusals hold (bits_x2 3 and 7, a search past the last, K3's beam, width 0, negative tiles, a pack at bits_x2 3:
 * cudaErrorInvalidValue).
 */
#include <cuda_runtime.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "a4nx_encode.h"
#include "a4nx_encode_reference.h"
#include "encoder_card.h"
#include "encoder_fixture.h"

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
#define TARGET_SCALE 4.0f
#define WEIGHT_SCALE 0.25f
#define SEED_BELL 11u
#define SEED_TIES 12u
#define SEED_WEIGHTS 13u
#define SEARCH_KINDS 3 /* a4nx_encode_search: BOUND, FULL, BOUND_ALONE */
#define WHAT_BYTES 224u

struct a4nx_case {
	int bits_x2;
	int width; /* 0: the exact search */
	bool ties;
};

static const struct a4nx_case cases[] = {
	{ BITS_X2_K3, 0, false },     { BITS_X2_K3, 0, true },
	{ BITS_X2_K2_5, 0, false },   { BITS_X2_K2, 0, false },
	{ BITS_X2_K2, 32, false },    { BITS_X2_K2, 32, true },
	{ BITS_X2_K2, 192, false },   { BITS_X2_K2, 192, true },
	{ BITS_X2_K2_5, 32, false },  { BITS_X2_K2_5, 32, true },
	{ BITS_X2_K2_5, 160, false }, { BITS_X2_K2_5, 160, true },
	{ BITS_X2_K2_5, 192, false },
};

static float bell_targets[BELL_TILES * TILE_VALUES];
static float tie_targets[TIE_TILES * TILE_VALUES];
static uint32_t windows[BELL_TILES * TILE_STATES],
	card_windows[BELL_TILES * TILE_STATES];
static uint32_t words[BELL_TILES * MOST_WORDS],
	card_words[BELL_TILES * MOST_WORDS];
static int64_t tile_cost[BELL_TILES], card_cost[BELL_TILES];
static uint32_t failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* whether a4nx_encode runs the case: its default search at the case's bits */
static bool by_default(const struct a4nx_case *a4nx)
{
	return a4nx->width == a4nx_beam_width(a4nx->bits_x2);
}

/* a case's searches: exact, a4nx_encode_exact then each of a4nx_encode_search's; a beam, a4nx_encode_beam; then
 * a4nx_encode where it is the default */
static int searches_of(const struct a4nx_case *a4nx)
{
	return (a4nx->width == 0 ? 1 + SEARCH_KINDS : 1) +
	       (int)by_default(a4nx);
}

static int card_search(const struct a4nx_case *a4nx, int search, long tiles,
		       const float *targets, uint32_t *on_card_windows,
		       int64_t *on_card_cost)
{
	if (search == searches_of(a4nx) - 1 && by_default(a4nx))
		return a4nx_encode(a4nx->bits_x2, tiles, targets,
				   on_card_windows, on_card_cost, NULL);
	if (a4nx->width != 0)
		return a4nx_encode_beam(a4nx->bits_x2, a4nx->width, tiles,
					targets, on_card_windows, on_card_cost,
					NULL);
	return search == 0 ?
		       a4nx_encode_exact(a4nx->bits_x2, tiles, targets,
					 on_card_windows, on_card_cost, NULL) :
		       a4nx_encode_search(search - 1, a4nx->bits_x2, tiles,
					  targets, on_card_windows,
					  on_card_cost, NULL);
}

static void card_case(int card, const struct a4nx_case *a4nx, uint32_t tiles,
		      const float *targets, const char *name)
{
	const uint32_t word_count = WORDS_PER_BITS_X2 * (uint32_t)a4nx->bits_x2;
	float *const on_card_targets = encoder_card_upload(
		targets, sizeof(float) * TILE_VALUES * tiles);
	uint32_t *const on_card_windows = encoder_card_upload(
		NULL, sizeof(uint32_t) * TILE_STATES * tiles);
	uint32_t *const on_card_words = encoder_card_upload(
		NULL, sizeof(uint32_t) * word_count * tiles);
	int64_t *const on_card_cost =
		encoder_card_upload(NULL, sizeof(int64_t) * tiles);
	const bool held = on_card_targets != NULL && on_card_windows != NULL &&
			  on_card_words != NULL && on_card_cost != NULL;
	for (int search = 0; search < searches_of(a4nx); search++) {
		const bool ran =
			held &&
			card_search(a4nx, search, (long)tiles, on_card_targets,
				    on_card_windows,
				    on_card_cost) == cudaSuccess &&
			a4nx_pack(a4nx->bits_x2, (long)tiles, on_card_windows,
				  on_card_words, NULL) == cudaSuccess &&
			encoder_card_download(card_windows, on_card_windows,
					      sizeof(uint32_t) * TILE_STATES *
						      tiles) &&
			encoder_card_download(card_words, on_card_words,
					      sizeof(uint32_t) * word_count *
						      tiles) &&
			encoder_card_download(card_cost, on_card_cost,
					      sizeof(int64_t) * tiles);
		char what[WHAT_BYTES];
		(void)snprintf(what, sizeof(what), "%s on card %d, search %d",
			       name, card, search);
		expect(ran &&
			       encoder_card_same(card_windows, windows,
						 sizeof(uint32_t) *
							 TILE_STATES * tiles) &&
			       encoder_card_same(card_words, words,
						 sizeof(uint32_t) * word_count *
							 tiles) &&
			       encoder_card_same(card_cost, tile_cost,
						 sizeof(int64_t) * tiles),
		       what);
	}
	(void)cudaFree(on_card_targets);
	(void)cudaFree(on_card_windows);
	(void)cudaFree(on_card_words);
	(void)cudaFree(on_card_cost);
}

static void run_case(int cards, const struct a4nx_case *a4nx)
{
	const uint32_t tiles =
		a4nx->ties ? TIE_TILES : (a4nx->width == 0 ? 1u : BELL_TILES);
	const uint32_t word_count = WORDS_PER_BITS_X2 * (uint32_t)a4nx->bits_x2;
	const float *const targets = a4nx->ties ? tie_targets : bell_targets;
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
	const int status =
		a4nx->width == 0 ?
			a4nx_encode_reference(a4nx->bits_x2, (long)tiles,
					      targets, windows, tile_cost) :
			a4nx_encode_reference_beam(a4nx->bits_x2, a4nx->width,
						   (long)tiles, targets,
						   windows, tile_cost);
	expect(status == 0, name);
	for (size_t tile = 0; tile < tiles; tile++)
		a4nx_pack_tile(a4nx->bits_x2, windows + tile * TILE_STATES,
			       words + tile * word_count);
	for (int card = 0; card < cards; card++) {
		expect(cudaSetDevice(card) == cudaSuccess, "the card is set");
		card_case(card, a4nx, tiles, targets, name);
	}
}

static void fragment_targets(int cards)
{
	static float weights[BELL_TILES * TILE_VALUES],
		targets[BELL_TILES * TILE_VALUES],
		card_targets[BELL_TILES * TILE_VALUES];
	encoder_fixture_bells(SEED_WEIGHTS, 1.0f, weights,
			      (size_t)BELL_TILES * TILE_VALUES);
	for (size_t tile = 0; tile < BELL_TILES; tile++)
		a4nx_tile_targets(weights + tile * TILE_VALUES, TILE_SIDE,
				  WEIGHT_SCALE, targets + tile * TILE_VALUES);
	for (int card = 0; card < cards; card++) {
		expect(cudaSetDevice(card) == cudaSuccess, "the card is set");
		float *const on_card_weights =
			encoder_card_upload(weights, sizeof(weights));
		float *const on_card_targets =
			encoder_card_upload(NULL, sizeof(targets));
		const bool ran =
			on_card_weights != NULL && on_card_targets != NULL &&
			a4nx_fragment_targets(BELL_TILES, on_card_weights,
					      WEIGHT_SCALE, on_card_targets,
					      NULL) == cudaSuccess &&
			encoder_card_download(card_targets, on_card_targets,
					      sizeof(card_targets));
		char what[WHAT_BYTES];
		(void)snprintf(
			what, sizeof(what),
			"a4nx tile targets of 16 x 16 bell weights times 1/4 on card %d",
			card);
		expect(ran && encoder_card_same(card_targets, targets,
						sizeof(targets)),
		       what);
		(void)cudaFree(on_card_weights);
		(void)cudaFree(on_card_targets);
	}
}

static void refusals(void)
{
	expect(cudaSetDevice(0) == cudaSuccess, "card 0 is set");
	expect(a4nx_encode_exact(BITS_X2_K2 - 1, 1, NULL, NULL, NULL, NULL) ==
		       cudaErrorInvalidValue,
	       "bits_x2 3 refused");
	expect(a4nx_encode_exact(BITS_X2_K3 + 1, 1, NULL, NULL, NULL, NULL) ==
		       cudaErrorInvalidValue,
	       "bits_x2 7 refused");
	expect(a4nx_encode_search(SEARCH_KINDS, BITS_X2_K3, 1, NULL, NULL, NULL,
				  NULL) == cudaErrorInvalidValue,
	       "a search past the last refused");
	expect(a4nx_encode_beam(BITS_X2_K3, a4nx_beam_width(BITS_X2_K2), 1,
				NULL, NULL, NULL,
				NULL) == cudaErrorInvalidValue,
	       "K3's beam refused");
	expect(a4nx_encode_beam(BITS_X2_K2, 0, 1, NULL, NULL, NULL, NULL) ==
		       cudaErrorInvalidValue,
	       "width 0 refused");
	expect(a4nx_encode_exact(BITS_X2_K3, -1, NULL, NULL, NULL, NULL) ==
		       cudaErrorInvalidValue,
	       "negative tiles refused");
	expect(a4nx_pack(BITS_X2_K2 - 1, 1, NULL, NULL, NULL) ==
		       cudaErrorInvalidValue,
	       "a pack at bits_x2 3 refused");
}

int main(void)
{
	const int cards = encoder_card_count();
	if (cards == 0)
		return 1;
	encoder_fixture_bells(SEED_BELL, TARGET_SCALE, bell_targets,
			      (size_t)BELL_TILES * TILE_VALUES);
	encoder_fixture_bells(SEED_TIES, TARGET_SCALE, tie_targets,
			      (size_t)TIE_TILES * TILE_VALUES);
	for (uint32_t index = 0; index < TIE_TILES * TILE_VALUES; index++)
		tie_targets[index] = (float)(int32_t)tie_targets[index];
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		run_case(cards, &cases[index]);
	fragment_targets(cards);
	refusals();
	(void)printf("a4nx_encode_card_test: %d cards, %u failed\n", cards,
		     failures);
	return failures == 0 ? 0 : 1;
}
