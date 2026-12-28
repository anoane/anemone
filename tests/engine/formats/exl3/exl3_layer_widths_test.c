/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_layer_widths_test: a layer's width pairs and its experts' places in them (exl3_layer_widths.h) on the host: the
 * list in the order the experts first hold a pair, a full list and an expert past its places refused with nothing
 * changed, the masks, the narrowest widths by their bits, and what makes two lists equal. A list whose widths a job
 * names holds every pair of the format's widths, and its narrowest width is the smallest stored one.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/formats/exl3/exl3_layer_widths.h"
#include "engine/formats/weights/exl3_storage.h"

#define EXPERTS 130u /* past two words of a mask */
#define MASK_WORDS 3u
#define WORD_BITS 64u
#define WIDE_STRIDE 3u /* every third expert holds the first pair */
#define TWO_PAIRS 2u
#define K2 2u
#define K3 3u
#define K2_5 \
	40u /* a stored half width, 16 a bit: a larger number than K3, fewer bits */

static uint32_t failures;

static void expect(bool holds, const char *what)
{
	if (!holds) {
		failures++;
		(void)fprintf(stderr, "FAILED: %s\n", what);
	}
}

static const struct exl3_width_pair narrow = { K2_5, K3 }, wide = { K3, K2_5 },
				    third = { K2, K2 };

/* every third expert wide, the others narrow */
static uint32_t place_of(uint32_t expert)
{
	return expert % WIDE_STRIDE == 0 ? 0u : 1u;
}

static struct exl3_layer_widths made(void)
{
	struct exl3_layer_widths widths = { 0 };
	bool taken = true;
	for (uint32_t expert = 0; expert < EXPERTS; expert++)
		taken = exl3_layer_widths_add(&widths, expert,
					      place_of(expert) == 0 ? wide :
								      narrow) &&
			taken;
	expect(taken, "two pairs fit the list");
	return widths;
}

static void list_check(const struct exl3_layer_widths *widths)
{
	bool placed = widths->pair_count == TWO_PAIRS &&
		      widths->pairs[0].gate_up == wide.gate_up &&
		      widths->pairs[0].down == wide.down &&
		      widths->pairs[1].gate_up == narrow.gate_up &&
		      widths->pairs[1].down == narrow.down;
	for (uint32_t expert = 0; expert < EXPERTS; expert++)
		placed = placed && widths->pair_of[expert] == place_of(expert);
	expect(placed, "the pairs in the experts' order, each expert's place");
}

static bool same(const struct exl3_layer_widths *first,
		 const struct exl3_layer_widths *second)
{
	return first->pair_count == second->pair_count &&
	       first->is_width_a_job == second->is_width_a_job &&
	       memcmp(first->pairs, second->pairs, sizeof(first->pairs)) == 0 &&
	       memcmp(first->pair_of, second->pair_of,
		      sizeof(first->pair_of)) == 0;
}

static void refusal_check(struct exl3_layer_widths widths)
{
	const struct exl3_layer_widths before = widths;
	expect(!exl3_layer_widths_add(&widths, EXPERTS, third) &&
		       same(&before, &widths),
	       "a pair past the list is refused, nothing changed");
	expect(!exl3_layer_widths_add(&widths, EXL3_LAYER_MOST_EXPERTS, wide) &&
		       same(&before, &widths),
	       "an expert past the places is refused, nothing changed");
	expect(exl3_layer_widths_add(&widths, EXL3_LAYER_MOST_EXPERTS - 1u,
				     narrow) &&
		       widths.pair_count == TWO_PAIRS,
	       "a full list still takes an expert of a pair it holds");
}

static void mask_check(const struct exl3_layer_widths *widths)
{
	uint64_t mask[MASK_WORDS + 1u];
	memset(mask, UINT8_MAX, sizeof(mask));
	exl3_layer_widths_mask(widths, 1u, mask, MASK_WORDS);
	bool equal = mask[MASK_WORDS] == UINT64_MAX;
	for (uint32_t expert = 0; expert < MASK_WORDS * WORD_BITS; expert++)
		equal = equal &&
			(mask[expert / WORD_BITS] >> (expert % WORD_BITS) &
			 1u) == (expert < EXPERTS ? place_of(expert) : 0u);
	expect(equal, "the second pair's experts, in the words asked for");
}

static void least_check(const struct exl3_layer_widths *widths)
{
	const struct exl3_width_pair least = exl3_layer_widths_least(widths);
	expect(exl3_bits_x2(K2_5) < exl3_bits_x2(K3) && K2_5 > K3,
	       "the test's half width");
	expect(least.gate_up == K2_5 && least.down == K2_5,
	       "the narrowest of each kind by its bits, from two pairs");
	const struct exl3_layer_widths none = { 0 };
	const struct exl3_width_pair nothing = exl3_layer_widths_least(&none);
	expect(nothing.gate_up == 0 && nothing.down == 0, "no pair: no width");
}

static void equal_check(const struct exl3_layer_widths *widths)
{
	struct exl3_layer_widths other = *widths;
	expect(exl3_layer_widths_equal(widths, &other), "a copy is equal");
	other.pair_of[EXPERTS - 1u] ^= 1u;
	expect(!exl3_layer_widths_equal(widths, &other),
	       "one expert at another pair");
	other = *widths;
	other.pairs[1].down = K3 - 1u;
	expect(!exl3_layer_widths_equal(widths, &other), "one other width");
	other = *widths;
	other.pair_count = 1u;
	expect(!exl3_layer_widths_equal(widths, &other), "one pair less");
}

/* the expert's pair in a list of every width of each kind, the widest gate's first */
static struct exl3_width_pair pair_a_job(uint32_t expert)
{
	const uint32_t place = expert % EXL3_LAYER_WIDTH_PAIRS;
	return (struct exl3_width_pair){
		EXL3_FITQ2_PLAIN8 - place / EXL3_LAYER_JOB_WIDTHS,
		EXL3_FITQ2_FQ0P5 + place % EXL3_LAYER_JOB_WIDTHS
	};
}

static void width_a_job_check(void)
{
	struct exl3_layer_widths widths = { .is_width_a_job = true };
	bool taken = true;
	for (uint32_t expert = 0; expert < EXL3_LAYER_MOST_EXPERTS; expert++)
		taken = exl3_layer_widths_add(&widths, expert,
					      pair_a_job(expert)) &&
			taken;
	for (uint32_t expert = 0; expert < EXL3_LAYER_MOST_EXPERTS; expert++) {
		const struct exl3_width_pair *held =
			&widths.pairs[widths.pair_of[expert]];
		taken = taken && held->gate_up == pair_a_job(expert).gate_up &&
			held->down == pair_a_job(expert).down;
	}
	expect(taken && widths.pair_count == EXL3_LAYER_WIDTH_PAIRS,
	       "every pair fits a list whose widths a job names");
	const struct exl3_layer_widths before = widths;
	static const struct exl3_width_pair past = { EXL3_FITQ2_PLAIN8 + 1u,
						     EXL3_FITQ2_PLAIN8 };
	expect(!exl3_layer_widths_add(&widths, 0, past) &&
		       same(&before, &widths),
	       "a pair past the format's is refused, nothing changed");
	const struct exl3_width_pair least = exl3_layer_widths_least(&widths);
	expect(least.gate_up == EXL3_FITQ2_FQ0P5 &&
		       least.down == EXL3_FITQ2_FQ0P5,
	       "the narrowest of each kind is the smallest stored width");
	struct exl3_layer_widths other = widths;
	other.pairs[EXL3_LAYER_WIDTH_PAIRS - 1u].down--;
	expect(!exl3_layer_widths_equal(&widths, &other),
	       "one other width in the last pair");
	widths.is_width_a_job = false;
	expect(!exl3_layer_widths_equal(&before, &widths),
	       "the same pairs, run by a call each");
}

int main(void)
{
	const struct exl3_layer_widths widths = made();
	list_check(&widths);
	refusal_check(widths);
	mask_check(&widths);
	least_check(&widths);
	equal_check(&widths);
	width_a_job_check();
	if (failures == 0)
		(void)printf("exl3_layer_widths_test: PASS\n");
	return failures == 0 ? 0 : 1;
}
