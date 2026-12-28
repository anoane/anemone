/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * engine_pair_test: pair_users_from (front_end_seam.h) over serving_fixture.h's function model, whose draws follow a
 * session's state and settings alone. Eight sessions, greedy ones and ones with a seed, write through a pipeline of
 * three steps, first one a step, then two where more are ready than steps may fly. Every session's events are the same
 * both ways: with drafts all right, all refused at the first or a later place, one session's always refused beside
 * another's that go on, a shorter block of the ones that sample, the lookup drafter's proposals, a prompt read beside
 * them with a decode lane, whose steps take two by a knob of their own, and without one, sessions that cross a page of
 * the pool while the other of the step does not, and a session cancelled in the midst of its answer. Fewer sessions
 * than the knob names never share a step, also while the last rows of a prompt beside them are in flight, and either
 * queue's knob leaves the other's steps alone; lane_pair_steps bounds the lane's steps in flight while they take two.
 * Two rounds in each other's places, on either queue, end the engine before a token of theirs is told, and an engine
 * without the program that drafts for two is refused. A session whose round was cut goes to the other queue, or ends,
 * only behind that round's void steps, however late they run, and has failed where one of them did. Run under the
 * thread sanitizer with the others.
 */
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/runtime/scheduler/scheduler_internal.h"
#include "engine/runtime/scheduler/scheduler_stats.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "support/serving_fixture.h"
#include "support/stats_tables.h"
#include "support/test_geometry.h"

#define SLOTS TEST_STATS_SLOTS
#define DEPTH 3u
#define USERS_FROM (DEPTH + 2u)
#define FEWER_USERS (USERS_FROM - 1u)
#define ROWS 8u
#define DRAFTS 3u /* a round's most: two of them fill a step */
#define DEEP_DRAFTS \
	5u /* two rounds of six rows never fit whole, a deep one beside a shallow does; more users' give up proposals */
#define SHORT_BLOCK 4u
#define CONTEXT 512u
#define PROMPT 9u /* and the slot's number more */
#define PROMPT_READ 200u /* the one read beside the others */
#define PROMPT_MOST 320u /* and beside a lane */
#define TOKEN_STRIDE 37u
#define TOKEN_RANGE 256u
#define SAMPLED_TEMPERATURE 0.75f
#define SAMPLING_SLOTS 0xaaaaaaaau /* the odd ones (command_of) */
#define SEED_STRIDE 1000003u
#define LIMIT 60u /* and LIMIT_STRIDE a slot more: they end one after another */
#define LIMIT_STRIDE 11u
#define CANCELLED_SLOT 3u
#define CANCELLED_BEHIND 17u /* its tokens */
#define COPY_PERIOD 16u
#define LOOKUP_MIN 2u
#define LANE_BESIDE 2u
#define LEAST_OWNERS \
	SHARED_STEP_LEAST_USERS /* of a step that takes several users, and at most */
#define MOST_OWNERS SHARED_STEP_MOST_USERS
#define WIDTHS (MOST_OWNERS - LEAST_OWNERS + 1u)
#define LANE_FEWER 1u /* its steps in flight while they take two */
#define LANE_MOST_RUNS 32u /* until each queue took two that should */
#define STEP_DELAY_NS 20000u
#define POLL_MILLISECONDS 20000
#define GRANULE_BYTES (2ull << 20u) /* 32 tokens of the fixture's pool */
#define POOL_BUDGET_BYTES (512ull << 20u)
#define NO_SLOT UINT32_MAX
#define TWO_SESSIONS \
	2u /* of a queue's change: the one that writes, and the one that reads */
#define ROUND_STEPS 2u
#define CUT_FROM 24u /* its round from there on is the held one */
#define SHORT_PROMPT 24u /* the reader's: three steps */

struct answer {
	uint32_t tokens[CONTEXT];
	uint32_t count, final_kind;
	uint32_t status,
		held; /* the final event's: its status, the tokens the session holds */
};

struct shape {
	const char *name;
	uint32_t rows; /* a step's most; 0: ROWS */
	uint32_t sessions, drafts,
		rejected; /* rejected: no proposal at TEST_MODEL_DRAFT_BLOCK */
	uint32_t sampled_block, lookup_min, copy_period, lane,
		lane_steps; /* lane_pair_steps */
	uint32_t cancelled; /* a slot, or NO_SLOT */
	bool refuses_odd; /* the first proposal of every odd slot is wrong */
	bool has_pool,
		has_prompt; /* the last slot reads a long one while the others write */
	bool pairs; /* some step takes two */
	bool lane_alone, queue_alone; /* one of the two knobs is 0 */
};

static int failures;
static const char *context_text = "";
static uint32_t prompts[SLOTS][PROMPT_MOST];
static const uint32_t no_end[] = { TEST_SERVING_END_TOKEN };
static const uint32_t *const scripts[] = { no_end };
static engine_draft_function right_draft;
static uint64_t lane_pairs; /* and its steps of two sessions on the decode lane */
/* the lane's most steps in flight while a prompt is read beside USERS_FROM sessions that draw */
static uint32_t lane_flights;
static uint64_t
	joined[MOST_OWNERS + 1u]; /* steps by their users, over all shapes */
static uint32_t most_owners = LEAST_OWNERS; /* test_serving_set_pair_width's */
static uint64_t left_out; /* and the proposals that rounds gave up for them */

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", context_text, what);
		failures++;
	}
}

/* The device's proposals, and lane_flights with the step they are planned for. */
static uint32_t flights_seen(struct inference_engine *engine,
			     const struct command_cursor *cursor,
			     uint32_t anchor_position, uint32_t most,
			     uint32_t *proposals_out)
{
	uint32_t reading = 0, drawing = 0;
	for (uint32_t slot = 0; slot < SLOTS; slot++) {
		const struct command_cursor *const other =
			engine->cursors + slot;
		if (!other->is_ready ||
		    other->final_kind != GENERATION_EVENT_TOKEN)
			continue;
		if (other->position < command_end(&other->command))
			reading++;
		else
			drawing++;
	}
	/* a prompt's last row, which draws too, goes by the other queue */
	if (cursor->position >= command_end(&cursor->command) && reading != 0 &&
	    drawing >= USERS_FROM && engine->lane.count >= lane_flights)
		lane_flights = engine->lane.count + 1u;
	return right_draft(engine, cursor, anchor_position, most,
			   proposals_out);
}

/* The device's proposals, the first one of an odd slot off by one: that session's every round is refused whole. */
static uint32_t odd_refused(struct inference_engine *engine,
			    const struct command_cursor *cursor,
			    uint32_t anchor_position, uint32_t most,
			    uint32_t *proposals_out)
{
	const uint32_t count = right_draft(engine, cursor, anchor_position,
					   most, proposals_out);
	if (count != 0 && (cursor->command.session_slot & 1u) != 0)
		proposals_out[0] = (proposals_out[0] + 1u) % TOKEN_RANGE;
	return count;
}

/* The tokens of the session that reads: one, by its prompt's last row, where it must not write beside the others. */
static uint32_t reader_limit(const struct shape *shape)
{
	return shape->pairs ? LIMIT_STRIDE : 1u;
}

static struct generation_command_record command_of(const struct shape *shape,
						   uint32_t slot)
{
	const bool reads = shape->has_prompt && slot + 1u == shape->sessions,
		   samples = (slot & 1u) != 0;
	const uint32_t prompt = !reads		 ? PROMPT + slot :
				shape->lane != 0 ? PROMPT_MOST :
						   PROMPT_READ;
	/* slot 0 writes to the end of its context, whose last rounds have no room for a draft behind them */
	const uint32_t limit = slot == 0 ? CONTEXT - prompt :
			       reads	 ? reader_limit(shape) :
					   LIMIT + slot * LIMIT_STRIDE;
	return (struct generation_command_record){
		.new_token_ids = prompts[slot],
		.new_token_count = prompt,
		.session_slot = slot,
		.generated_token_limit = limit,
		.sampler_seed = (uint64_t)slot * SEED_STRIDE,
		.sampler_temperature = samples ? SAMPLED_TEMPERATURE : 0.0f,
		.sampler_top_p = 1.0f,
		.request_tag = slot + 1u
	};
}

/* The sessions' events to the final ones of open of them; the one of cancelled is cancelled in its answer. */
static void answers_taken(struct inference_engine *engine, uint32_t open,
			  uint32_t cancelled, struct answer *answers)
{
	int descriptor = -1;
	expect(engine_event_descriptor(engine, &descriptor) == STATUS_OK,
	       "the descriptor");
	while (open != 0) {
		struct pollfd entry = { descriptor, POLLIN, 0 };
		struct generation_event event = { 0 };
		bool is_available = false;
		if (poll(&entry, 1, POLL_MILLISECONDS) != 1) {
			expect(false, "an event comes within the poll's time");
			return;
		}
		if (engine_next_event(engine, &event, &is_available) !=
		    STATUS_OK) {
			expect(false, "next_event");
			return;
		}
		if (!is_available || event.request_tag == 0 ||
		    event.request_tag > SLOTS)
			continue;
		const uint32_t slot = event.request_tag - 1u;
		struct answer *const answer = &answers[slot];
		if (event.event_kind != GENERATION_EVENT_TOKEN) {
			answer->final_kind = event.event_kind;
			answer->status = event.status;
			answer->held = event.session_token_count;
			expect((event.status == STATUS_OK) ==
				       (event.event_kind !=
					GENERATION_EVENT_FAILED),
			       "a failed command alone tells a failure's status");
			open--;
			continue;
		}
		if (answer->count < CONTEXT)
			answer->tokens[answer->count++] = event.token_id;
		if (slot == cancelled && answer->count == CANCELLED_BEHIND)
			expect(engine_cancel(engine, slot) == STATUS_OK,
			       "a session is cancelled in its answer");
	}
}

/* The shape's commands, all at once, with that knob; the steps of two sessions they took. */
static uint64_t answers_of(const struct shape *shape, uint32_t users_from,
			   enum test_serving_pairs kind, struct answer *answers)
{
	static struct test_stats_tables tables;
	struct engine_stats stats = { TEST_STATS_TABLES(tables) };
	struct inference_engine *engine = NULL;
	memset(answers, 0, SLOTS * sizeof(*answers));
	test_serving_set_engine(SLOTS, DEPTH,
				shape->rows != 0 ? shape->rows : ROWS,
				shape->drafts);
	test_serving_set_function_model(true, shape->copy_period);
	test_serving_set_device_draft(true, shape->rejected);
	/* the default policy's rounds end at DRAFTS by the fixture's confidences: a deep shape's take every proposal
	 * where a step's rounds may be cut */
	static struct draft_policy_record every;
	draft_policy_default(&every);
	every.depth_policy = DRAFT_DEPTH_FIXED;
	test_serving_set_draft_policy(
		shape->drafts == DEEP_DRAFTS && most_owners > LEAST_OWNERS ?
			&every :
			NULL,
		shape->lookup_min);
	test_serving_set_sampled_block(shape->sampled_block);
	test_serving_set_lane(shape->lane);
	test_serving_set_pool(shape->has_pool ? GRANULE_BYTES : 0,
			      POOL_BUDGET_BYTES, 0);
	test_serving_set_pairs(shape->lane_alone ? 0 : users_from, kind);
	test_serving_set_lane_pairs(
		shape->lane == 0 || shape->queue_alone ? 0 : users_from,
		shape->lane_steps);
	if (test_serving_open(CONTEXT, scripts, 1, &engine) != STATUS_OK) {
		expect(false, "the engine opens");
		return 0;
	}
	lane_flights = 0;
	right_draft = engine->draft;
	engine->draft = shape->refuses_odd ? odd_refused : flights_seen;
	test_serving_set_step_delay(STEP_DELAY_NS);
	/* beside a lane the long prompt first, and the cards stop behind its first step until the others are there:
	 * however late this thread runs, they write beside it */
	const bool is_first = shape->has_prompt && shape->lane != 0;
	if (is_first)
		test_serving_hold_behind(0);
	for (uint32_t turn = 0; turn < shape->sessions; turn++) {
		const uint32_t slot = is_first ? (turn + shape->sessions - 1u) %
							 shape->sessions :
						 turn;
		const struct generation_command_record command =
			command_of(shape, slot);
		expect(engine_submit(engine, &command) == STATUS_OK,
		       "a command is taken");
		expect(!is_first || turn != 0 || test_serving_steps_awaited(),
		       "the prompt's first step ran");
	}
	test_serving_steps_released();
	answers_taken(engine, shape->sessions, shape->cancelled, answers);
	expect(engine_stats_counters(engine, &stats) == STATUS_OK,
	       "the engine's counters");
	uint64_t shared = 0;
	for (uint32_t users = LEAST_OWNERS; users <= MOST_OWNERS; users++) {
		joined[users] += stats.drafting_steps[users];
		shared += stats.drafting_steps[users];
	}
	expect(shared <= stats.steps[STATS_DRAFT_KIND],
	       "a step of several rounds is one with a draft");
	lane_pairs = test_serving_lane_pair_steps();
	left_out = stats.pair_left_out;
	test_serving_close();
	return shared;
}

/* The queues whose steps take two. */
static bool lane_shares(const struct shape *shape)
{
	return shape->pairs && shape->lane != 0 && !shape->queue_alone;
}

static bool prompts_queue_shares(const struct shape *shape)
{
	return shape->pairs && !shape->lane_alone;
}

/* Every session of the last engine drafts its own block, shorter where it samples. By slot and not by count: how many
 * rounds stand without proposals, beside the prompts' last rows, hangs on the moment the commands arrive, without the
 * knob too. */
static void expect_blocks(const struct shape *shape)
{
	const uint32_t drafting = shape->has_prompt &&
						  reader_limit(shape) == 1u ?
					  shape->sessions - 1u :
					  shape->sessions,
		       slots = (1u << drafting) - 1u,
		       sampling = shape->sampled_block != 0 ?
					  slots & SAMPLING_SLOTS :
					  0;
	expect(test_serving_drafting_slots(true) == sampling &&
		       test_serving_drafting_slots(false) ==
			       (slots & ~sampling),
	       "every session drafts its own block, shorter where it samples");
}

static void expect_same(const struct shape *shape, const struct answer *alone,
			const struct answer *shared)
{
	for (uint32_t slot = 0; slot < shape->sessions; slot++) {
		const struct answer *const one = &alone[slot],
					   *const two = &shared[slot];
		/* where a cancelled answer ends is a matter of time */
		const bool is_cut = slot == shape->cancelled;
		const uint32_t count = is_cut && two->count < one->count ?
					       two->count :
					       one->count;
		expect(is_cut || (one->count == two->count &&
				  one->final_kind == two->final_kind),
		       "a session's answer ends at the same token");
		expect(memcmp(one->tokens, two->tokens,
			      count * sizeof(one->tokens[0])) == 0,
		       "and is the same");
		expect(one->count != 0 &&
			       (!is_cut ||
				two->final_kind == GENERATION_EVENT_CANCELLED),
		       "it wrote tokens, and a cancelled one ended so");
	}
}

/* With the knobs, each time the same answers, and never a step of two on the queue whose knob is 0. Whether enough
 * sessions still draw on both sides of the prompt's end is a matter of time where the cards' threads wait for a busy
 * machine: then once more. */
static void expect_shared(const struct shape *shape, const struct answer *alone)
{
	static struct answer shared[SLOTS];
	bool is_missing = true;
	for (uint32_t run = 0; is_missing && run < LANE_MOST_RUNS; run++) {
		const uint64_t pairs = answers_of(
			shape, USERS_FROM, TEST_SERVING_PAIRS_SOUND, shared);
		const bool lane = lane_pairs != 0, queue = pairs > lane_pairs;
		expect_blocks(shape);
		expect((!lane || lane_shares(shape)) &&
			       (!queue || prompts_queue_shares(shape)),
		       "no step takes two without its queue's knob, or with fewer sessions");
		expect(left_out == 0 || most_owners > LEAST_OWNERS,
		       "a step of two rounds has them whole");
		/* how many fly without the knob is a matter of time */
		expect(shape->lane_steps == 0 || shape->queue_alone ||
			       lane_flights <= LANE_FEWER,
		       "no more of the lane's steps fly while they take two than its knob says");
		expect_same(shape, alone, shared);
		is_missing = (lane_shares(shape) && !lane) ||
			     (prompts_queue_shares(shape) && !queue) ||
			     (shape->drafts == DEEP_DRAFTS && left_out == 0 &&
			      most_owners > LEAST_OWNERS);
		if (shape->lane == 0)
			break;
	}
	expect(!is_missing,
	       "with a queue's knob some step of it takes two, and rounds too long for one give up proposals");
}

static void test_same_answers(void)
{
	static const struct shape shapes[] = {
		{ .name = "every draft right",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "the smallest step of two, one draft each",
		  .rows = SERVING_PAIR_LEAST_ROWS,
		  .sessions = SLOTS,
		  .drafts = 1u,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "every draft right, rounds too long for one step",
		  .sessions = SLOTS,
		  .drafts = DEEP_DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "and of unequal length",
		  .sessions = SLOTS,
		  .drafts = DEEP_DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .sampled_block = SHORT_BLOCK,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "and on the decode lane",
		  .sessions = SLOTS,
		  .drafts = DEEP_DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .lane = LANE_BESIDE,
		  .has_prompt = true,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "every round refused whole",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = 0,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "a later draft refused, deep rounds",
		  .sessions = SLOTS,
		  .drafts = DEEP_DRAFTS,
		  .rejected = 1u,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "one refused whole beside one that goes on",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .refuses_odd = true,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "one cancelled in its answer",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .cancelled = CANCELLED_SLOT,
		  .pairs = true },
		{ .name = "a shorter block where a session samples",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .sampled_block = SHORT_BLOCK,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "proposals of the lookup drafter too",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = 1u,
		  .lookup_min = LOOKUP_MIN,
		  .copy_period = COPY_PERIOD,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "pages of the pool, each session's at its own time",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .has_pool = true,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "a prompt read beside them",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .has_prompt = true,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "a prompt read beside a decode lane",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .lane = LANE_BESIDE,
		  .has_prompt = true,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "a prompt beside a lane whose steps alone take two, one at a time",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .lane = LANE_BESIDE,
		  .lane_steps = LANE_FEWER,
		  .lane_alone = true,
		  .has_prompt = true,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "a prompt beside a lane whose steps never do",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .lane = LANE_BESIDE,
		  .lane_steps = LANE_FEWER,
		  .queue_alone = true,
		  .has_prompt = true,
		  .cancelled = NO_SLOT,
		  .pairs = true },
		{ .name = "a prompt beside a lane and one session fewer than the knob names",
		  .sessions = USERS_FROM,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .lane = LANE_BESIDE,
		  .lane_steps = LANE_FEWER,
		  .has_prompt = true,
		  .cancelled = NO_SLOT },
		{ .name = "fewer sessions than the knob names",
		  .sessions = FEWER_USERS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .cancelled = NO_SLOT }
	};
	static struct answer alone[SLOTS];
	const size_t shape_count = sizeof(shapes) / sizeof(shapes[0]);
	for (size_t at = 0; at < shape_count * WIDTHS; at++) {
		const struct shape *const shape = &shapes[at % shape_count];
		most_owners = LEAST_OWNERS + (uint32_t)(at / shape_count);
		test_serving_set_pair_width(most_owners);
		context_text = shape->name;
		expect(answers_of(shape, 0, TEST_SERVING_PAIRS_SOUND, alone) ==
			       0,
		       "without the knob no step takes two");
		expect_blocks(shape);
		expect_shared(shape, alone);
		expect(at % shape_count + 1u != shape_count ||
			       joined[most_owners] != 0,
		       "some step takes as many users as it may");
	}
	most_owners = LEAST_OWNERS;
	test_serving_set_pair_width(most_owners);
}

/* The planted fault: the two verifiers' rounds in each other's places. No token of such a step is told. */
static void test_swapped_rounds(uint32_t lane)
{
	const struct shape shape = { .sessions = SLOTS,
				     .drafts = DRAFTS,
				     .rejected = TEST_MODEL_DRAFT_BLOCK,
				     .lane = lane,
				     .has_prompt = lane != 0,
				     .cancelled = NO_SLOT };
	static struct answer alone[SLOTS], swapped[SLOTS];
	context_text = lane != 0 ?
			       "two rounds of the lane in each other's places" :
			       "two rounds in each other's places";
	(void)answers_of(&shape, 0, TEST_SERVING_PAIRS_SOUND, alone);
	lane_pairs = 0;
	for (uint32_t run = 0;
	     run == 0 || (lane != 0 && lane_pairs == 0 && run < LANE_MOST_RUNS);
	     run++)
		(void)answers_of(&shape, USERS_FROM, TEST_SERVING_PAIRS_SWAPPED,
				 swapped);
	expect((lane_pairs != 0) == (lane != 0), "on the queue that is meant");
	uint32_t failed = 0;
	for (uint32_t slot = 0; slot < SLOTS; slot++) {
		failed += swapped[slot].final_kind == GENERATION_EVENT_FAILED ?
				  1u :
				  0u;
		expect(swapped[slot].count <= alone[slot].count &&
			       memcmp(swapped[slot].tokens, alone[slot].tokens,
				      swapped[slot].count *
					      sizeof(alone[slot].tokens[0])) ==
				       0,
		       "the tokens told before are the right ones");
	}
	expect(failed != 0, "the engine ends");
}

/* The changes of a session whose round's second step is void and has not run. */
enum round_change {
	WRITES_ALONE, /* none: the answer to compare with, a round in one step */
	GOES_TO_LANE, /* a prompt comes to be read */
	GOES_FROM_LANE, /* the prompt is read */
	ENDS, /* at the round's end token */
	IS_CANCELLED, /* before the round's first step has landed */
	ROUND_CHANGES
};

static const char *const change_texts[ROUND_CHANGES] = {
	"a round in one step", "a round cut as its session goes to the lane",
	"a round cut on the lane as its session leaves it",
	"a round cut as its session ends",
	"a round cut as its session is cancelled"
};

/* The writer's answer, its round's void step held back until the other queue has passed it, or cannot; that step then
 * faults, or lands. */
static void change_answers(enum round_change change, uint32_t end_position,
			   bool faults, struct answer *answers)
{
	static const struct shape shape = { .sessions = TWO_SESSIONS,
					    .cancelled = NO_SLOT };
	static struct draft_policy_record rate;
	struct inference_engine *engine = NULL;
	context_text = change_texts[change];
	memset(answers, 0, SLOTS * sizeof(*answers));
	draft_policy_default(&rate);
	rate.depth_policy = DRAFT_DEPTH_RATE;
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++)
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS; position++)
			for (uint32_t bin = 0; bin < DRAFT_CONFIDENCE_BINS;
			     bin++)
				rate.acceptance[mode][position][bin] =
					DRAFT_PROBABILITY_SCALE >> 1u;
	test_serving_set_engine(TWO_SESSIONS, DEPTH, ROWS, DEEP_DRAFTS);
	test_serving_set_function_model(true, COPY_PERIOD);
	test_serving_set_function_end(end_position);
	/* the second draft wrong: a round's first step takes one, and its second begins with the refused one */
	test_serving_set_device_draft(true, 1u);
	test_serving_set_draft_policy(&rate, 0);
	test_serving_set_sampled_block(0);
	test_serving_set_round_steps(change == WRITES_ALONE ? 1u : ROUND_STEPS);
	test_serving_set_lane(LANE_BESIDE);
	test_serving_set_pool(0, POOL_BUDGET_BYTES, 0);
	test_serving_set_pairs(0, TEST_SERVING_PAIRS_SOUND);
	test_serving_set_lane_pairs(0, 0);
	const result_status opened =
		test_serving_open(CONTEXT, scripts, 1, &engine);
	expect(opened == STATUS_OK, "the engine opens");
	if (opened != STATUS_OK)
		return;
	struct generation_command_record writer = command_of(&shape, 0),
					 reader = command_of(&shape, 1u);
	writer.generated_token_limit = LIMIT;
	reader.new_token_count = SHORT_PROMPT;
	reader.generated_token_limit = 1u;
	const bool is_held = change != WRITES_ALONE;
	if (is_held)
		test_serving_hold_round(change == GOES_FROM_LANE, CUT_FROM);
	if (faults)
		test_serving_fault_round();
	if (change == GOES_FROM_LANE)
		test_serving_hold_behind(CUT_FROM);
	expect(engine_submit(engine, &writer) == STATUS_OK,
	       "a command is taken");
	expect(!is_held || (change == GOES_FROM_LANE ?
				    test_serving_steps_awaited() :
				    test_serving_round_awaited()),
	       "its round is held");
	const bool stays = change != ENDS && change != IS_CANCELLED;
	expect(!stays || engine_submit(engine, &reader) == STATUS_OK,
	       "and a prompt beside it");
	expect(change != IS_CANCELLED || engine_cancel(engine, 0) == STATUS_OK,
	       "or its cancel");
	test_serving_steps_released();
	/* the lane's round is held until the reader's token has come: its session leaves the lane then */
	if (change == GOES_FROM_LANE) {
		expect(test_serving_round_awaited(),
		       "a round of the lane is held");
		answers_taken(engine, 1u, NO_SLOT, answers);
		expect(answers[1].count == 1u && answers[0].final_kind == 0,
		       "the prompt is read beside it");
	}
	test_serving_round_released();
	answers_taken(engine,
		      change == WRITES_ALONE || change == GOES_TO_LANE ?
			      TWO_SESSIONS :
			      1u,
		      NO_SLOT, answers);
	const enum test_serving_order order = test_serving_round_order();
	expect(order == (change == WRITES_ALONE ? TEST_SERVING_ORDER_OPEN :
			 !stays			? TEST_SERVING_ORDER_ALONE :
						  TEST_SERVING_ORDER_KEPT),
	       "its next step, or its end, came behind the void one");
	expect((engine_failure(engine) != STATUS_OK) == faults,
	       "the engine fails with its card alone");
	test_serving_close();
}

/* Void steps in the wrong order are seen in the answer alone: every token comes, and the end is a normal one. */
static void test_round_changes(void)
{
	static struct answer alone[SLOTS], changed[SLOTS];
	static const uint32_t ends[] = { UINT32_MAX, CUT_FROM + 1u };
	for (uint32_t change = GOES_TO_LANE; change < ROUND_CHANGES; change++) {
#if !CHECKING_HOOKS_ENABLED
		if (change == GOES_FROM_LANE)
			continue; /* no session is alone on the lane */
#else
		engine_lone_seam = change == GOES_FROM_LANE;
#endif
		const uint32_t end = ends[change == ENDS ? 1u : 0u];
		change_answers(WRITES_ALONE, end, false, alone);
		change_answers((enum round_change)change, end, false, changed);
		const bool is_cut = change == IS_CANCELLED;
		expect(changed[0].count != 0 &&
			       (is_cut ? changed[0].count < alone[0].count :
					 changed[0].count == alone[0].count) &&
			       changed[0].final_kind ==
				       (is_cut ? GENERATION_EVENT_CANCELLED :
						 alone[0].final_kind) &&
			       memcmp(alone[0].tokens, changed[0].tokens,
				      changed[0].count *
					      sizeof(alone[0].tokens[0])) == 0,
		       "the answer is the one of rounds in one step");
		if (change != ENDS && change != IS_CANCELLED)
			continue;
		/* the answer is complete, or cancelled, when its card fails: the session is gone with it */
		static struct answer failed[SLOTS];
		change_answers((enum round_change)change, end, true, failed);
		expect(failed[0].final_kind == GENERATION_EVENT_FAILED &&
			       failed[0].held == 0 &&
			       failed[0].count == changed[0].count &&
			       memcmp(failed[0].tokens, changed[0].tokens,
				      sizeof(failed[0].tokens)) == 0,
		       "and has failed where its void step did");
	}
#if CHECKING_HOOKS_ENABLED
	engine_lone_seam = false;
#endif
	test_serving_set_function_end(UINT32_MAX);
	test_serving_set_round_steps(0);
	test_serving_set_draft_policy(NULL, 0);
	test_serving_set_lane(0);
}

static void test_refusals(void)
{
	struct inference_engine *engine = NULL;
	context_text = "an engine without a program of two rounds";
	test_serving_set_engine(SLOTS, DEPTH, ROWS, DRAFTS);
	test_serving_set_device_draft(true, TEST_MODEL_DRAFT_BLOCK);
	test_serving_set_pairs(USERS_FROM, TEST_SERVING_PAIRS_MISSING);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
		       STATUS_INVALID_ARGUMENT,
	       "is refused");
	context_text = "an adaptive depth, whose cooldown counts a look";
	struct draft_policy_record adaptive;
	draft_policy_default(&adaptive);
	adaptive.depth_policy = DRAFT_DEPTH_ADAPTIVE;
	test_serving_set_draft_policy(&adaptive, 0);
	test_serving_set_pairs(USERS_FROM, TEST_SERVING_PAIRS_SOUND);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
		       STATUS_INVALID_ARGUMENT,
	       "is refused");
	test_serving_set_draft_policy(NULL, 0);
	context_text = "steps of fewer rows than two rounds take";
	test_serving_set_engine(SLOTS, DEPTH, SERVING_PAIR_LEAST_ROWS - 1u, 1u);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
		       STATUS_INVALID_ARGUMENT,
	       "is refused");
	test_serving_set_engine(SLOTS, DEPTH, ROWS, DRAFTS);
	context_text = "steps of two on a lane that is not there";
	test_serving_set_lane(0);
	test_serving_set_pairs(0, TEST_SERVING_PAIRS_SOUND);
	test_serving_set_lane_pairs(USERS_FROM, 0);
	expect(test_serving_open(CONTEXT, scripts, 1, &engine) ==
		       STATUS_INVALID_ARGUMENT,
	       "are refused");
}

int main(void)
{
	(void)setvbuf(stdout, NULL, _IOLBF, 0);
	for (uint32_t slot = 0; slot < SLOTS; slot++)
		for (uint32_t token = 0; token < PROMPT_MOST; token++)
			prompts[slot][token] =
				(token * TOKEN_STRIDE + slot + 1u) %
				TOKEN_RANGE;
	test_same_answers();
	test_swapped_rounds(0);
	test_swapped_rounds(LANE_BESIDE);
	test_round_changes();
	test_refusals();
	(void)printf("engine_pair_test: %s\n",
		     failures == 0 ? "passed" : "FAILED");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
