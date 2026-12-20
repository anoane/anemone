/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The elastic session pool's holds (step_pool.c): which granules a slot holds as it grows and trims, a granule two
 * slots share held by each, admission's need, and a refused or failed hold. A counting backend; no card. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "engine/runtime/step/step_driver.h"

#define CARDS 2u
#define SLOTS 3u
#define GRANULE (2ull << 20u)
#define GRANULES_MOST 256u
#define CONTEXT_TOKENS 640u
#define AHEAD_TOKENS 64u
/* card 0: a token's 64 KiB from 4 KiB into a granule, a slot 40 MiB (its end shares a granule with the next slot) */
#define TOKEN_OFFSET 4096u /* 4 KiB */
#define TOKEN_UNIT_BYTES 65536u /* 64 KiB */
#define TOKEN_STRIDE (40ull << 20u)
/* card 1: 128 tokens a 4 MiB unit, a slot 32 MiB */
#define TILE_TOKENS 128u
#define TILE_BYTES (4u << 20u)
#define TILE_STRIDE (32ull << 20u)
#define TILE_UNITS (CONTEXT_TOKENS / TILE_TOKENS)
/* never growing: a whole range (no tokens a unit), and a slot below PROGRAM_POOL_LEAST_GROWING_BYTES */
#define WHOLE_OFFSET (1ull << 30u)
#define SMALL_OFFSET (2ull << 30u)
#define SMALL_STRIDE (1ull << 20u)
#define BUDGET_BYTES (100ull * GRANULE)
#define FIRST_IDENTITY 1u
#define SECOND_IDENTITY 2u
#define LAST_SLOT (SLOTS - 1u)
#define ROW_COUNT 2u
#define SHARED_HOLDS 2u /* a granule two slots share */
/* --session_pool_tokens' two-slot case: a cap of one session of 192 tokens (reach 320: card 0 11 granules, card 1 7)
 * holds two first steps (5 and 3 each) and a 150-token filler (reach 256: 9 and 5), not the filler beside an idle
 * session of 10 tokens (its first step): engine_session_room's sum, so the filler takes the idle session back */
#define CAP_TOKENS 192u
#define CAP_SESSIONS 2u
#define FILLER_TOKENS 150u
#define IDLE_TOKENS 10u
#define BUDGET_SESSIONS_CARD_0 20u /* 100 granules of 5 */
#define WHOLE_SESSIONS_CARD_0 16u /* 21 for the one, 79 of 5 */

static int failures;
static uint32_t holds[CARDS][GRANULES_MOST];
static result_status hold_answer = STATUS_OK;
/* the counting backend's cards, each holding its index */
struct device_card {
	uint32_t index;
};
static struct device_card counted_cards[CARDS] = { { 0 }, { 1 } };

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)fprintf(stderr, "step_pool_test: %s\n", message);
		failures++;
	}
}

static uint32_t card_of(const struct device_card *card)
{
	return card->index;
}

MUST_CHECK static result_status counted_hold(struct device_card *card,
					     uint64_t first, uint64_t count)
{
	if (hold_answer != STATUS_OK)
		return hold_answer;
	if (first + count > GRANULES_MOST)
		return STATUS_INVALID_ARGUMENT;
	for (uint64_t granule = first; granule < first + count; granule++)
		holds[card_of(card)][granule]++;
	return STATUS_OK;
}

MUST_CHECK static result_status counted_drop(struct device_card *card,
					     uint64_t first, uint64_t count)
{
	if (first + count > GRANULES_MOST)
		return STATUS_INVALID_ARGUMENT;
	for (uint64_t granule = first; granule < first + count; granule++)
		if (holds[card_of(card)][granule] == 0)
			return STATUS_INVALID_ARGUMENT;
	for (uint64_t granule = first; granule < first + count; granule++)
		holds[card_of(card)][granule]--;
	return STATUS_OK;
}

/* card's holds equal count on [first, end) and 0 elsewhere */
static bool holds_are(uint32_t card, uint64_t first, uint64_t end,
		      uint32_t count)
{
	bool equal = true;
	for (uint64_t granule = 0; granule < GRANULES_MOST; granule++)
		equal = equal &&
			holds[card][granule] ==
				(granule >= first && granule < end ? count :
								     0u);
	return equal;
}

/* the pool's own count of every card's bytes equals the backend's holds */
static bool bytes_are_holds(const struct step_driver *driver)
{
	bool equal = true;
	for (uint32_t card = 0; card < CARDS; card++) {
		uint64_t held = 0, budget = 0;
		for (uint64_t granule = 0; granule < GRANULES_MOST; granule++)
			held += holds[card][granule];
		equal = equal &&
			step_pool_card_bytes(driver, card, &budget) ==
				held * GRANULE &&
			budget == BUDGET_BYTES;
	}
	return equal;
}

/* granules [first, end) of a token range slot holding reach tokens */
static uint64_t token_first(uint32_t slot)
{
	return (TOKEN_OFFSET + slot * TOKEN_STRIDE) / GRANULE;
}

static uint64_t token_end(uint32_t slot, uint32_t reach)
{
	return (TOKEN_OFFSET + slot * TOKEN_STRIDE +
		(uint64_t)reach * TOKEN_UNIT_BYTES + GRANULE - 1u) /
	       GRANULE;
}

int main(void)
{
	const struct session_range ranges[] = {
		{ .offset = TOKEN_OFFSET,
		  .session_stride = TOKEN_STRIDE,
		  .unit_count = CONTEXT_TOKENS,
		  .unit_bytes = TOKEN_UNIT_BYTES,
		  .unit_tokens = 1,
		  .card = 0,
		  .identity = FIRST_IDENTITY },
		{ .offset = 0,
		  .session_stride = TILE_STRIDE,
		  .unit_count = TILE_UNITS,
		  .unit_bytes = TILE_BYTES,
		  .unit_tokens = TILE_TOKENS,
		  .card = 1,
		  .identity = FIRST_IDENTITY },
		{ .offset = WHOLE_OFFSET,
		  .session_stride = TOKEN_STRIDE,
		  .unit_count = 1,
		  .unit_bytes = 1,
		  .unit_tokens = 0,
		  .card = 0,
		  .identity = SECOND_IDENTITY },
		{ .offset = SMALL_OFFSET,
		  .session_stride = SMALL_STRIDE,
		  .unit_count = CONTEXT_TOKENS,
		  .unit_bytes = 1,
		  .unit_tokens = 1,
		  .card = 1,
		  .identity = SECOND_IDENTITY },
	};
	struct execution_program program = {
		.session_ranges = ranges,
		.session_range_count = sizeof(ranges) / sizeof(ranges[0]),
		.card_count = CARDS
	};
	program.limits.context_token_limit = CONTEXT_TOKENS;
	program.limits.session_capacity = SLOTS;
	const struct execution_program *programs[] = { &program };
	struct backend_operations backend = { .arena_hold = counted_hold,
					      .arena_drop = counted_drop };
	struct step_driver driver = { .backend = &backend,
				      .programs = programs };
	for (uint32_t card = 0; card < CARDS; card++)
		driver.cards[card] = &counted_cards[card];
	const uint64_t granules[CARDS] = { GRANULE, GRANULE };
	const uint64_t budgets[CARDS] = { BUDGET_BYTES, BUDGET_BYTES };
	expect(step_pool_attach(&driver, granules, budgets, AHEAD_TOKENS) ==
		       STATUS_OK,
	       "the pool attaches");
	expect(step_pool_attach(&driver, granules, budgets, AHEAD_TOKENS) ==
		       STATUS_INVALID_ARGUMENT,
	       "a second attach is refused");

	/* one token reaches (1 / 64 + 2) x 64 = 128: card 0 8 MiB from 4 KiB, card 1 one 4 MiB tile */
	const uint32_t first_reach = STEP_POOL_REACH_BLOCKS * AHEAD_TOKENS;
	expect(step_pool_first_reach(AHEAD_TOKENS, CONTEXT_TOKENS) ==
			       first_reach &&
		       step_pool_first_reach(0, CONTEXT_TOKENS) == 1u &&
		       step_pool_first_reach(CONTEXT_TOKENS, CONTEXT_TOKENS) ==
			       CONTEXT_TOKENS,
	       "the first reach: two blocks ahead, one token without, the context at most");
	expect(step_pool_grow(&driver, 0, 1) == STATUS_OK, "slot 0 grows");
	expect(holds_are(0, token_first(0), token_end(0, first_reach), 1),
	       "card 0 holds slot 0's reach, the ranges that do not grow none");
	expect(holds_are(1, 0, TILE_BYTES / GRANULE, 1),
	       "card 1 holds slot 0's first tile");
	expect(step_pool_grow(&driver, 0, first_reach) == STATUS_OK &&
		       holds_are(0, token_first(0), token_end(0, first_reach),
				 1),
	       "a step within the reach holds nothing more");

	uint64_t need[CARDS] = { 0 }, budget[CARDS] = { 0 };
	expect(step_pool_need(&driver, 1, need, budget) &&
		       need[0] == (uint64_t)first_reach * TOKEN_UNIT_BYTES /
						  GRANULE +
					  1u &&
		       need[1] == TILE_BYTES / GRANULE + 1u &&
		       budget[0] == BUDGET_BYTES / GRANULE,
	       "need counts a slot's granules and a shared one more");

	/* slot 0 to the context's end shares its last granule with slot 1's first */
	expect(step_pool_grow(&driver, 0, CONTEXT_TOKENS) == STATUS_OK &&
		       step_pool_grow(&driver, 1, 1) == STATUS_OK,
	       "slot 0 grows to the context, slot 1 begins");
	const uint64_t shared = token_first(1);
	expect(token_end(0, CONTEXT_TOKENS) == shared + 1u &&
		       holds[0][shared] == SHARED_HOLDS &&
		       bytes_are_holds(&driver),
	       "the granule two slots share is held by each, and counted for each");
	expect(holds[1][(uint64_t)TILE_UNITS * TILE_BYTES / GRANULE - 1u] ==
			       1u &&
		       holds[1][(uint64_t)TILE_UNITS * TILE_BYTES / GRANULE] ==
			       0u &&
		       holds[1][TILE_STRIDE / GRANULE] == 1u,
	       "card 1's slot 0 holds its tiles, slot 1 from its stride");

	/* a refused hold changes nothing; a device error fails the driver */
	hold_answer = STATUS_OUT_OF_MEMORY;
	expect(step_pool_grow(&driver, LAST_SLOT, 1) == STATUS_OUT_OF_MEMORY &&
		       holds[0][token_first(LAST_SLOT)] == 0u &&
		       driver.failure == STATUS_OK,
	       "a refused hold holds nothing");
	hold_answer = STATUS_DEVICE_ERROR;
	expect(step_pool_grow(&driver, LAST_SLOT, 1) == STATUS_DEVICE_ERROR &&
		       driver.failure == STATUS_DEVICE_ERROR &&
		       bytes_are_holds(&driver),
	       "a device error fails the driver and counts nothing");
	hold_answer = STATUS_OK;
	driver.failure = STATUS_OK;

	/* rows grow their slots; a row of no session grows none */
	const struct step_row_record rows[] = {
		{ .session_slot = LAST_SLOT, .position = TILE_TOKENS },
		{ .session_slot = STEP_NO_SESSION, .position = CONTEXT_TOKENS }
	};
	expect(step_pool_rows(&driver, rows, ROW_COUNT) == STATUS_OK &&
		       holds[1][(LAST_SLOT * TILE_STRIDE) / GRANULE] == 1u,
	       "a row grows its slot");

	/* trims: slot 0 to its first reach, then everything */
	expect(step_pool_trim(&driver, 0, 1) == STATUS_OK &&
		       holds[0][shared] == 1u &&
		       holds[0][token_end(0, first_reach)] == 0u &&
		       holds[0][token_end(0, first_reach) - 1u] == 1u &&
		       bytes_are_holds(&driver),
	       "a trim keeps the reach of its tokens and the shared granule's other hold");
	for (uint32_t slot = 0; slot < SLOTS; slot++)
		expect(step_pool_trim(&driver, slot, 0) == STATUS_OK,
		       "a slot discards");
	expect(holds_are(0, 0, 0, 0) && holds_are(1, 0, 0, 0) &&
		       step_pool_card_bytes(&driver, 0, NULL) == 0 &&
		       step_pool_card_bytes(&driver, 1, NULL) == 0,
	       "every hold given back");
	expect(step_pool_grow(&driver, 0, 1) == STATUS_OK &&
		       holds_are(0, token_first(0), token_end(0, first_reach),
				 1),
	       "a discarded slot grows again from its first granule");
	expect(step_pool_grow(&driver, SLOTS, 1) == STATUS_INVALID_ARGUMENT,
	       "a slot past the capacity is refused");

	/* a session's first step is one token's need, the fit's floor of step_pool_first_reach tokens a slot
	 * (cli_fit.c's elastic_floor_tokens) by the same count: never the first reach's own reach */
	uint64_t fit_floor[CARDS] = { 0 }, twice[CARDS] = { 0 };
	for (size_t index = 0; index < sizeof(ranges) / sizeof(ranges[0]);
	     index++)
		fit_floor[ranges[index].card] +=
			session_range_grows(&ranges[index]) ?
				session_range_granules(
					&ranges[index],
					step_pool_first_reach(AHEAD_TOKENS,
							      CONTEXT_TOKENS),
					GRANULE) :
				0;
	expect(step_pool_need(&driver, 1, need, budget) &&
		       need[0] == fit_floor[0] && need[1] == fit_floor[1] &&
		       step_pool_need(&driver, first_reach, twice, budget) &&
		       twice[0] > need[0],
	       "a first step's need is the fit's floor, below the first reach's reach");
	expect(step_pool_sessions_backed(&driver, 1) == BUDGET_SESSIONS_CARD_0,
	       "the budgets back 20 first steps: card 0's 100 granules of 5");
	expect(step_pool_sessions_backed(&driver, CONTEXT_TOKENS) ==
		       WHOLE_SESSIONS_CARD_0,
	       "beside one whole context of 21 granules, 15 first steps");
	uint64_t idle[CARDS] = { 0 }, filler[CARDS] = { 0 };
	expect(step_pool_cap(&driver, CAP_TOKENS) == STATUS_OK &&
		       step_pool_need(&driver, CAP_TOKENS, need, budget) &&
		       budget[0] == need[0] && budget[1] == need[1] &&
		       step_pool_sessions_backed(&driver, 1) == CAP_SESSIONS &&
		       step_pool_sessions_backed(&driver, CAP_TOKENS) == 1u &&
		       step_pool_sessions_backed(&driver, CONTEXT_TOKENS) == 0,
	       "a cap of one session's tokens backs two first steps, that session alone, and no whole context");
	expect(step_pool_need(&driver, IDLE_TOKENS, idle, budget) &&
		       step_pool_need(&driver, FILLER_TOKENS, filler, budget),
	       "the idle session's and the filler's need");
	for (uint32_t card = 0; card < CARDS; card++)
		expect(filler[card] <= budget[card] &&
			       idle[card] + filler[card] > budget[card],
		       "the filler fits alone, not beside the idle session");
	expect(step_pool_cap(&driver, 0) == STATUS_INVALID_ARGUMENT &&
		       step_pool_cap(&driver, first_reach) == STATUS_OK &&
		       step_pool_need(&driver, first_reach, need, budget) &&
		       budget[0] == need[0] && budget[1] == need[1] &&
		       budget[0] < BUDGET_BYTES / GRANULE,
	       "a cap bounds each card's budget to one session of its tokens");
	step_pool_destroy(&driver);
	expect(driver.pool == NULL &&
		       step_pool_grow(&driver, 0, 1) == STATUS_OK &&
		       step_pool_cap(&driver, 1) == STATUS_INVALID_ARGUMENT &&
		       step_pool_card_bytes(&driver, 0, NULL) == 0,
	       "without a pool nothing is held, nor capped");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
