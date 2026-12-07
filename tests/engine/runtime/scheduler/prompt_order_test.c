/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* prompt_order_pick (scheduler_flights.c): a shortest-first order's next prompt. Prompts are walked chunk by chunk:
 * each step the pick takes one chunk (its granules left less a chunk, its last head chunk's turn the step's), as
 * prompt_head and the head's flight do. Equal and near-equal prompts share chunks round-robin and finish within one
 * round of each other (owner, 4 Nov 2026: concurrent prefills are never serialised), with a small arrival skew too;
 * unequal ones keep shortest first; a short prompt that arrives among long ones goes first; a fresh prompt of a nearly
 * finished one's whole length waits for it and for a shorter one, and so does a fresh prompt with more than twice its
 * left (the band is on what is left and at most twice the fewest left: no head-of-line blocking); serial ties
 * (PREFILL_ORDER_SERIAL_TIES) finish equal prompts one after another, oldest first. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "engine/runtime/scheduler/scheduler_internal.h"

#define CHUNK_GRANULES 16u /* a wide chunk in granules: the band's least */
#define PROMPTS_MOST 8u
#define NOT_DONE UINT32_MAX

static int failures;

static void expect(bool holds, const char *what)
{
	if (!holds) {
		(void)fprintf(stderr, "prompt_order_test: %s\n", what);
		failures++;
	}
}

/* Walks prompts of these granules (an arrival step each: 0, there from the start) to their ends; each prompt's first
 * chunk's step in first_out and end step in done_out. */
static void walk(const uint32_t *granules, const uint32_t *arrivals,
		 uint32_t count, bool serial_ties, uint32_t *first_out,
		 uint32_t *done_out)
{
	struct prompt_candidate prompts[PROMPTS_MOST];
	uint32_t live_to_prompt[PROMPTS_MOST];
	uint32_t left[PROMPTS_MOST];
	uint64_t turns[PROMPTS_MOST] = { 0 };
	for (uint32_t index = 0; index < count; index++) {
		left[index] = granules[index];
		first_out[index] = done_out[index] = NOT_DONE;
	}
	for (uint32_t step = 1, remaining = count; remaining != 0; step++) {
		uint32_t live = 0;
		for (uint32_t index = 0; index < count; index++)
			if (left[index] != 0 && arrivals[index] < step) {
				prompts[live] = (struct prompt_candidate){
					left[index], granules[index], index,
					turns[index]
				};
				live_to_prompt[live++] = index;
			}
		if (live == 0)
			continue;
		const uint32_t pick = prompt_order_pick(
			prompts, live, CHUNK_GRANULES, serial_ties);
		if (pick >= live) {
			expect(false, "a pick among live prompts");
			return;
		}
		const uint32_t own = live_to_prompt[pick];
		first_out[own] = turns[own] == 0 ? step : first_out[own];
		left[own] = left[own] > CHUNK_GRANULES ?
				    left[own] - CHUNK_GRANULES :
				    0u;
		turns[own] = step;
		if (left[own] == 0) {
			done_out[own] = step;
			remaining--;
		}
	}
}

static uint32_t spread(const uint32_t *done, uint32_t count)
{
	uint32_t least = NOT_DONE, most = 0;
	for (uint32_t index = 0; index < count; index++) {
		least = done[index] < least ? done[index] : least;
		most = done[index] > most ? done[index] : most;
	}
	return most - least;
}

/* The cases' prompts (granules) and arrivals */
#define EQUAL_GRANULES 1024u /* a 1M prompt at 1024-row chunks */
#define EQUAL_PROMPTS 4u
#define NEAR_LEAST 990u
#define LONG_PROMPT 1000u
#define MIDDLE_PROMPT 200u
#define SHORT_PROMPT 30u
#define UNEQUAL_PROMPTS 3u
#define ARRIVING_PROMPT 2u /* a short prompt's granules */
#define ARRIVAL_STEP 10u
#define LONG_PROMPTS 3u
#define ONE_STEP 1u
#define SKEW_STEPS 2u /* a few chunks between equal prompts' arrivals */
#define SHARED_PROMPTS 5u
#define NEAR_DONE_STEP 61u /* by then a lone 1M prompt has 48 granules left */
#define NEAR_DONE_SHARERS 2u /* it and the 50K one share chunks */
#define NEAR_DONE_SHORT 50u /* a 50K prompt's granules */
/* over twice the nearly finished prompt's 48 granules left, under 48 plus an eighth of its whole length */
#define NEAR_DONE_MIDDLE 160u
#define TWO_PROMPTS 2u
enum { FIRST, SECOND, THIRD, FOURTH };

int main(void)
{
	static const uint32_t none[PROMPTS_MOST] = { 0 };
	uint32_t first[PROMPTS_MOST], done[PROMPTS_MOST];
	/* four equal prompts (four 1M prompts): round-robin, all within one round */
	static const uint32_t equal[] = { EQUAL_GRANULES, EQUAL_GRANULES,
					  EQUAL_GRANULES, EQUAL_GRANULES };
	walk(equal, none, EQUAL_PROMPTS, false, first, done);
	expect(spread(done, EQUAL_PROMPTS) < EQUAL_PROMPTS,
	       "equal prompts finish within one round of each other");
	/* the same with serial ties: one after another, oldest first */
	walk(equal, none, EQUAL_PROMPTS, true, first, done);
	expect(done[FIRST] < done[SECOND] && done[SECOND] < done[THIRD] &&
		       done[THIRD] < done[FOURTH] &&
		       done[SECOND] - done[FIRST] ==
			       EQUAL_GRANULES / CHUNK_GRANULES,
	       "serial ties finish equal prompts one after another");
	/* near-equal prompts (within an eighth of the shortest's whole length): not one after another */
	static const uint32_t near[] = {
		LONG_PROMPT, LONG_PROMPT + CHUNK_GRANULES,
		LONG_PROMPT + EQUAL_PROMPTS * CHUNK_GRANULES, NEAR_LEAST
	};
	walk(near, none, EQUAL_PROMPTS, false, first, done);
	expect(spread(done, EQUAL_PROMPTS) < NEAR_LEAST / CHUNK_GRANULES,
	       "near-equal prompts are not finished one after another");
	/* unequal prompts: shortest first, each whole before the next */
	static const uint32_t unequal[] = { LONG_PROMPT, MIDDLE_PROMPT,
					    SHORT_PROMPT };
	walk(unequal, none, UNEQUAL_PROMPTS, false, first, done);
	const uint32_t short_done =
		(SHORT_PROMPT + CHUNK_GRANULES - ONE_STEP) / CHUNK_GRANULES;
	expect(done[THIRD] < done[SECOND] && done[SECOND] < done[FIRST] &&
		       done[THIRD] == short_done &&
		       done[SECOND] ==
			       short_done + (MIDDLE_PROMPT + CHUNK_GRANULES -
					     ONE_STEP) /
						    CHUNK_GRANULES,
	       "unequal prompts keep shortest first");
	/* a short prompt arriving among three long ones goes first */
	static const uint32_t mixed[] = { EQUAL_GRANULES, EQUAL_GRANULES,
					  EQUAL_GRANULES, ARRIVING_PROMPT };
	static const uint32_t mixed_arrivals[] = { 0, 0, 0, ARRIVAL_STEP };
	walk(mixed, mixed_arrivals, EQUAL_PROMPTS, false, first, done);
	expect(done[FOURTH] == ARRIVAL_STEP + ONE_STEP,
	       "a short arrival takes the next chunk");
	expect(spread(done, LONG_PROMPTS) < LONG_PROMPTS,
	       "the long prompts still finish within one round of each other");
	/* four equal prompts arriving a few chunks apart: still round-robin to their ends, each starting on arrival */
	static const uint32_t skew_arrivals[] = { 0, SKEW_STEPS * SECOND,
						  SKEW_STEPS * THIRD,
						  SKEW_STEPS * FOURTH };
	walk(equal, skew_arrivals, EQUAL_PROMPTS, false, first, done);
	bool on_arrival = true;
	for (uint32_t index = 0; index < EQUAL_PROMPTS; index++)
		on_arrival &= first[index] == skew_arrivals[index] + ONE_STEP;
	expect(on_arrival && spread(done, EQUAL_PROMPTS) <=
				     skew_arrivals[FOURTH] * EQUAL_PROMPTS,
	       "skewed equal prompts share chunks to their ends");
	/* a short prompt arriving during four equal prompts' shared prefill goes first, then they go on sharing */
	static const uint32_t shared[] = { EQUAL_GRANULES, EQUAL_GRANULES,
					   EQUAL_GRANULES, EQUAL_GRANULES,
					   SHORT_PROMPT };
	static const uint32_t shared_arrivals[] = { 0, 0, 0, 0, ARRIVAL_STEP };
	walk(shared, shared_arrivals, SHARED_PROMPTS, false, first, done);
	expect(first[SHARED_PROMPTS - ONE_STEP] == ARRIVAL_STEP + ONE_STEP &&
		       done[SHARED_PROMPTS - ONE_STEP] ==
			       ARRIVAL_STEP + (SHORT_PROMPT + CHUNK_GRANULES -
					       ONE_STEP) /
						      CHUNK_GRANULES,
	       "a short arrival into a shared prefill finishes first");
	expect(spread(done, EQUAL_PROMPTS) < EQUAL_PROMPTS,
	       "the shared prefill still finishes within one round");
	/* a 1M prompt with about 40K left, then a fresh 50K and a fresh 1M prompt: the fresh 1M prompt is outside
	 * the band (far more left), so it takes no chunk before the 50K's first or the nearly finished prompt's
	 * last, and the two with about as many left share chunks */
	static const uint32_t late[] = { EQUAL_GRANULES, NEAR_DONE_SHORT,
					 EQUAL_GRANULES };
	static const uint32_t late_arrivals[] = { 0, NEAR_DONE_STEP,
						  NEAR_DONE_STEP };
	walk(late, late_arrivals, UNEQUAL_PROMPTS, false, first, done);
	expect(first[SECOND] == NEAR_DONE_STEP + ONE_STEP &&
		       first[SECOND] < first[THIRD],
	       "a short prompt's first chunk comes before a fresh long one's");
	const uint32_t near_chunks =
		(EQUAL_GRANULES - NEAR_DONE_STEP * CHUNK_GRANULES) /
		CHUNK_GRANULES;
	expect(done[FIRST] < first[THIRD] && done[SECOND] < first[THIRD] &&
		       done[FIRST] <=
			       NEAR_DONE_STEP + near_chunks * NEAR_DONE_SHARERS,
	       "a fresh prompt of a nearly finished one's length waits for it");
	/* the nearly finished 1M prompt and a fresh one with more than twice its left but within its left plus an
	 * eighth of its whole length: the band is at most twice the fewest left, so the nearly finished prompt ends
	 * before the fresh one's first chunk */
	static const uint32_t middle[] = { EQUAL_GRANULES, NEAR_DONE_MIDDLE };
	walk(middle, late_arrivals, TWO_PROMPTS, false, first, done);
	expect(done[FIRST] == NEAR_DONE_STEP + near_chunks &&
		       first[SECOND] == done[FIRST] + ONE_STEP,
	       "a fresh prompt with over twice a nearly finished one's left waits for it");
	/* no candidate: none picked */
	expect(prompt_order_pick(NULL, 0, CHUNK_GRANULES, false) == 0u,
	       "no candidate, none picked");
	(void)printf("prompt_order_test: %d failures\n", failures);
	return failures == 0 ? 0 : 1;
}
