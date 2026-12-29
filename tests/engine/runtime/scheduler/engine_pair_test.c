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
 * queue's knob leaves the other's steps alone; lane_pair_steps bounds the lane's steps in flight while they take two,
 * and from lane_more_steps_from sessions on one more flies.
 * A constrained session in a step of two slabs whose token does not fit draws it again from its own row's logits.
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

#include "engine/runtime/constraint/json_constraint.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/runtime/scheduler/scheduler_internal.h"
#include "engine/runtime/scheduler/scheduler_stats.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "support/serving_fixture.h"
#include "support/stats_tables.h"
#include "support/test_geometry.h"

#define SLOTS TEST_STATS_SLOTS
#define SCATTERED_SLOTS (STEP_BATCH_MOST_SLOTS + SLOTS)
#define DEPTH 3u
#define QUEUES 2u /* the pipeline's steps, and the decode lane's */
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
#define LANE_FORMS 2u /* fewer in flight, and one more of them */
#define MORE_FROM (USERS_FROM + 1u) /* sessions, from whom on one more flies */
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
/* A session held to a constraint: greedy, and the last one to write. The model copies what stands HELD_PERIOD tokens
 * back, so an answer is its prompt's end over again: an open text of HELD_LETTERs in which every HELD_BREAK-th token
 * is a control character, which no JSON text holds; the others' are letters of their own. */
#define HELD_SLOT 6u
#define HELD_PERIOD 64u
#define HELD_ANSWER (HELD_PERIOD - 1u)
#define HELD_BREAK 6u
#define HELD_LETTER 'z'
#define HELD_CONTROL 1u
#define HELD_WALKS \
	2u /* an answer_constraint's: where it stands, and the next */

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
	uint32_t sampled_block, lookup_min, copy_period, lane, lane_steps,
		more_from; /* lane_pair_steps, lane_more_steps_from */
	uint32_t cancelled; /* a slot, or NO_SLOT */
	bool refuses_odd; /* the first proposal of every odd slot is wrong */
	bool has_pool,
		has_prompt; /* the last slot reads a long one while the others write */
	bool pairs; /* some step takes two */
	bool scattered; /* slots 0 and 32 both write, and so do the six slots above 32 */
	bool lane_alone, queue_alone; /* one of the two knobs is 0 */
	bool is_held; /* HELD_SLOT is held to a constraint */
};

static int failures;
static const char *context_text = "";
static uint32_t prompts[SLOTS][PROMPT_MOST];
static const uint32_t no_end[] = { TEST_SERVING_END_TOKEN };
static const uint32_t *const scripts[] = { no_end };
static engine_draft_function right_draft;
static uint64_t lane_pairs; /* and its steps of two sessions on the decode lane */
/* the lane's most steps in flight while a prompt is read beside USERS_FROM sessions that draw, and beside MORE_FROM */
static uint32_t lane_flights[LANE_FORMS];
static uint64_t
	joined[MOST_OWNERS + 1u]; /* steps by their users, over all shapes */
static uint32_t depth_taken = DEPTH; /* the pipeline's of answers_of */
static uint64_t slab_steps,
	wide_steps; /* and its steps in two slabs, those counted as wide */
static uint32_t most_owners = LEAST_OWNERS; /* test_serving_set_pair_width's */
static uint64_t left_out; /* and the proposals that rounds gave up for them */
static uint32_t letters[SLOTS][HELD_PERIOD];
static struct json_walk *walks[HELD_WALKS];
static struct answer_constraint held;
/* its rows set back so far, and of them those beside the prompt with enough sessions for one step of the lane */
static uint32_t held_reruns, lane_reruns;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", context_text, what);
		failures++;
	}
}

/* The stepping thread alone updates these between the first submit and close. */
static uint32_t cancel_slot = NO_SLOT;
static result_status cancel_status;

/* The device's proposals, and lane_flights with the step they are planned for. */
static uint32_t flights_seen(struct inference_engine *engine,
			     const struct command_cursor *cursor,
			     uint32_t anchor_position, uint32_t most,
			     uint32_t *proposals_out)
{
	/* Cancel at a draft boundary, independent of how far behind the event consumer is. */
	if (cursor->command.session_slot == cancel_slot &&
	    cursor->generated >= CANCELLED_BEHIND) {
		cancel_status = engine_cancel(engine, cancel_slot);
		cancel_slot = NO_SLOT;
	}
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
	if (reading != 0 && drawing >= USERS_FROM)
		lane_reruns += held.reruns - held_reruns;
	held_reruns = held.reruns;
	/* a prompt's last row, which draws too, goes by the other queue */
	if (cursor->position >= command_end(&cursor->command) && reading != 0 &&
	    drawing >= USERS_FROM &&
	    engine->lane.count >= lane_flights[drawing >= MORE_FROM])
		lane_flights[drawing >= MORE_FROM] = engine->lane.count + 1u;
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
	/* Give the last reader room to draft even after a prompt draw and a full block. Keep the one-token control. */
	return shape->pairs ? LIMIT : 1u;
}

static struct generation_command_record command_of(const struct shape *shape,
						   uint32_t slot)
{
	const bool reads = shape->has_prompt && slot + 1u == shape->sessions,
		   samples = (slot & 1u) != 0;
	const bool is_letters = shape->is_held && !reads,
		   is_held = shape->is_held && slot == HELD_SLOT;
	const uint32_t prompt = is_letters	 ? HELD_PERIOD :
				!reads		 ? PROMPT + slot :
				shape->lane != 0 ? PROMPT_MOST :
						   PROMPT_READ;
	/* slot 0 writes to the end of its context, whose last rounds have no room for a draft behind them */
	const uint32_t limit = is_held	 ? HELD_ANSWER :
			       slot == 0 ? CONTEXT - prompt :
			       reads	 ? reader_limit(shape) :
					   LIMIT + slot * LIMIT_STRIDE;
	return (struct generation_command_record){
		.new_token_ids = is_letters ? letters[slot] : prompts[slot],
		.new_token_count = prompt,
		.session_slot = shape->scattered && slot != 0 ?
					STEP_BATCH_MOST_SLOTS + slot - 1u :
					slot,
		.generated_token_limit = limit,
		.sampler_seed = (uint64_t)slot * SEED_STRIDE,
		.sampler_temperature = samples ? SAMPLED_TEMPERATURE : 0.0f,
		.sampler_top_p = 1.0f,
		.request_tag = slot + 1u,
		.constraint = is_held ? &held : NULL
	};
}

/* Read events until all open commands have ended. */
static void answers_taken(struct inference_engine *engine, uint32_t open,
			  struct answer *answers)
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
	}
}

/* The shape's commands, all at once, with that knob; the steps of two sessions they took. */
static uint64_t answers_of(const struct shape *shape, uint32_t users_from,
			   enum test_serving_pairs kind, struct answer *answers)
{
	static struct engine_slot_stats slots[SCATTERED_SLOTS];
	static struct engine_session_stats sessions[SCATTERED_SLOTS];
	struct engine_stats stats = { .slot_room = SCATTERED_SLOTS,
				      .slots = slots,
				      .sessions = sessions };
	struct inference_engine *engine = NULL;
	memset(answers, 0, SLOTS * sizeof(*answers));
	test_serving_set_engine(shape->scattered ? SCATTERED_SLOTS : SLOTS,
				depth_taken,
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
		shape->lane_steps, shape->more_from);
	if (test_serving_open(CONTEXT, scripts, 1, &engine) != STATUS_OK) {
		expect(false, "the engine opens");
		return 0;
	}
	memset(lane_flights, 0, sizeof(lane_flights));
	held.tokens = held.redraws = held.reruns = 0;
	held_reruns = lane_reruns = 0;
	if (shape->is_held)
		json_walk_restart(held.walk);
	right_draft = engine->draft;
	engine->draft = shape->refuses_odd ? odd_refused : flights_seen;
	test_serving_set_step_delay(STEP_DELAY_NS);
	cancel_slot = shape->cancelled;
	cancel_status = STATUS_OK;
	/* Hold the cards behind the first row until every command is submitted. The fault cannot fire early,
	 * and ordinary writers cannot finish before their peers arrive. Put a lane's long prompt first. */
	const bool is_first = shape->has_prompt && shape->lane != 0;
	test_serving_hold_behind(0);
	for (uint32_t turn = 0; turn < shape->sessions; turn++) {
		const uint32_t slot = is_first ? (turn + shape->sessions - 1u) %
							 shape->sessions :
						 turn;
		const struct generation_command_record command =
			command_of(shape, slot);
		expect(engine_submit(engine, &command) == STATUS_OK,
		       "a command is taken");
		expect(turn != 0 || test_serving_steps_awaited(),
		       "the first step reached the hold");
	}
	test_serving_steps_released();
	answers_taken(engine, shape->sessions, answers);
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
	slab_steps = stats.slab_steps;
	wide_steps = stats.steps[STATS_WIDE_KIND];
	test_serving_close();
	expect(cancel_slot == NO_SLOT && cancel_status == STATUS_OK,
	       "a requested cancel ran during a draft");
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
		       slots = shape->scattered ? 1u : (1u << drafting) - 1u,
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
				(two->final_kind == GENERATION_EVENT_CANCELLED &&
				 one->final_kind == GENERATION_EVENT_CANCELLED &&
				 one->count >= CANCELLED_BEHIND &&
				 two->count >= CANCELLED_BEHIND &&
				 one->count < LIMIT && two->count < LIMIT)),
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
			       (lane_flights[0] <= LANE_FEWER &&
				lane_flights[1] <=
					LANE_FEWER + (shape->more_from != 0 ?
							      1u :
							      0u)),
		       "no more of the lane's steps fly while they take two than its knobs say");
		expect_same(shape, alone, shared);
		is_missing = (lane_shares(shape) && !lane) ||
			     (prompts_queue_shares(shape) && !queue) ||
			     (shape->more_from != 0 &&
			      lane_flights[1] <= LANE_FEWER) ||
			     (shape->drafts == DEEP_DRAFTS && left_out == 0 &&
			      most_owners > LEAST_OWNERS);
	}
	expect(!is_missing,
	       "with a queue's knob some step of it takes two, and rounds too long for one give up proposals");
}

static void test_same_answers(void)
{
	static const struct shape shapes[] = {
		{ .name = "slots across the mask boundary, on both queues",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .cancelled = NO_SLOT,
		  .pairs = true,
		  .has_prompt = true,
		  .lane = LANE_BESIDE,
		  .scattered = true },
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
		{ .name = "a prompt beside a lane, two of its steps at a time while enough write",
		  .sessions = SLOTS,
		  .drafts = DRAFTS,
		  .rejected = TEST_MODEL_DRAFT_BLOCK,
		  .lane = LANE_BESIDE,
		  .lane_steps = LANE_FEWER,
		  .more_from = MORE_FROM,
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
static bool cost_rounds;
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
	rate.depth_policy = cost_rounds ? DRAFT_DEPTH_COST : DRAFT_DEPTH_RATE;
	test_serving_set_lone_rounds(cost_rounds);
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
	test_serving_set_lane_pairs(0, 0, 0);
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
	/* on the lane the first round, wherever it begins: a scheduler that lands late takes the writer there a round
	 * earlier, before CUT_FROM, and the prompt can be read before a second one comes */
	if (is_held)
		test_serving_hold_round(change == GOES_FROM_LANE,
					change == GOES_FROM_LANE ? 1u :
								   CUT_FROM);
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
		answers_taken(engine, 1u, answers);
		expect(answers[1].count == 1u && answers[0].final_kind == 0,
		       "the prompt is read beside it");
	}
	test_serving_round_released();
	answers_taken(engine,
		      change == WRITES_ALONE || change == GOES_TO_LANE ?
			      TWO_SESSIONS :
			      1u,
		      answers);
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

/* A prompt's last step whose token is no number, while the writers' steps are held on the lane: the engine has failed,
 * and every one of them ends as failed, without a token behind the prompt's end. */
#define FAILING_WRITERS 2u /* one more than the lane needs beside a prompt */
static void test_failure_beside_lane(void)
{
	static struct answer answers[SLOTS];
	static const struct shape shape = { .sessions = FAILING_WRITERS + 1u,
					    .cancelled = NO_SLOT };
	struct inference_engine *engine = NULL;
	uint32_t counts[FAILING_WRITERS] = { 0 };
	context_text = "a prompt that fails beside the lane's steps";
	memset(answers, 0, sizeof(answers));
	test_serving_set_engine(SLOTS, DEPTH, ROWS, DRAFTS);
	test_serving_set_function_model(true, COPY_PERIOD);
	test_serving_set_device_draft(true, TEST_MODEL_DRAFT_BLOCK);
	test_serving_set_draft_policy(NULL, 0);
	test_serving_set_sampled_block(0);
	test_serving_set_lane(LANE_BESIDE);
	test_serving_set_pool(0, POOL_BUDGET_BYTES, 0);
	test_serving_set_pairs(0, TEST_SERVING_PAIRS_SOUND);
	test_serving_set_lane_pairs(0, 0, 0);
	const result_status opened =
		test_serving_open(CONTEXT, scripts, 1, &engine);
	expect(opened == STATUS_OK, "the engine opens");
	if (opened != STATUS_OK)
		return;
	test_serving_set_numberless_position(PROMPT_READ - 1u);
	test_serving_hold_round(true, 1u);
	test_serving_hold_behind(CUT_FROM);
	for (uint32_t slot = 0; slot < shape.sessions; slot++) {
		struct generation_command_record command =
			command_of(&shape, slot);
		command.generated_token_limit = LIMIT;
		if (slot == FAILING_WRITERS) {
			command.new_token_count = PROMPT_READ;
			expect(test_serving_steps_awaited(),
			       "the writers write");
		}
		expect(engine_submit(engine, &command) == STATUS_OK,
		       "a command is taken");
	}
	test_serving_steps_released();
	expect(test_serving_round_awaited(), "a step of the lane is held");
	answers_taken(engine, 1u, answers);
	expect(answers[FAILING_WRITERS].final_kind == GENERATION_EVENT_FAILED &&
		       engine_failure(engine) != STATUS_OK,
	       "the prompt fails, and the engine");
	for (uint32_t slot = 0; slot < FAILING_WRITERS; slot++)
		counts[slot] = answers[slot].count;
	test_serving_round_released();
	answers_taken(engine, FAILING_WRITERS, answers);
	for (uint32_t slot = 0; slot < FAILING_WRITERS; slot++)
		expect(answers[slot].final_kind == GENERATION_EVENT_FAILED &&
			       answers[slot].count == counts[slot],
		       "a writer ends as failed, with no token more");
	test_serving_close();
	test_serving_set_numberless_position(UINT32_MAX);
	test_serving_set_lane(0);
}

/* Steps of two slabs: on the pipeline and on the lane beside a prompt every user's answer is that of steps of its own;
 * a result area of the second slab that is another step's ends the engine. */
#define SLABS_DEPTH 2u /* more than three of the users for each step */
static void test_two_slabs(void)
{
	static struct answer solo[SLOTS], group[SLOTS];
	struct shape shape = { .name = "two target slabs",
			       .sessions = SLOTS,
			       .drafts = DEEP_DRAFTS,
			       .rejected = TEST_MODEL_DRAFT_BLOCK,
			       .cancelled = NO_SLOT,
			       .pairs = true };
	context_text = shape.name;
	most_owners = MOST_OWNERS;
	test_serving_set_pair_width(most_owners);
	depth_taken = SLABS_DEPTH;
	for (uint32_t queue = 0; queue < QUEUES; queue++) {
		shape.lane = queue != 0 ? LANE_BESIDE : 0u;
		shape.has_prompt = queue != 0;
		test_serving_set_two_slabs(false, false);
		(void)answers_of(&shape, 0, TEST_SERVING_PAIRS_SOUND, solo);
		test_serving_set_two_slabs(true, false);
		(void)answers_of(&shape, USERS_FROM, TEST_SERVING_PAIRS_SOUND,
				 group);
		expect(slab_steps != 0, "a step takes both slabs");
		expect(wide_steps == 0, "and is counted as a thin one");
		expect_same(&shape, solo, group);
	}
	shape.lane = 0;
	shape.has_prompt = false;
	test_serving_set_two_slabs(true, true);
	(void)answers_of(&shape, USERS_FROM, TEST_SERVING_PAIRS_SOUND, group);
	bool has_failed = false;
	for (uint32_t slot = 0; slot < SLOTS; slot++)
		has_failed = has_failed ||
			     group[slot].final_kind == GENERATION_EVENT_FAILED;
	expect(has_failed,
	       "a stale result area of the second slab ends the engine");
	test_serving_set_two_slabs(false, false);
	depth_taken = DEPTH;
	most_owners = LEAST_OWNERS;
	test_serving_set_pair_width(most_owners);
}

static bool byte_of_token(const void *context, uint32_t token_id,
			  const char **bytes_out, uint32_t *byte_count_out)
{
	static char bytes[TOKEN_RANGE];
	(void)context;
	if (token_id >= TOKEN_RANGE)
		return false;
	bytes[token_id] = (char)token_id;
	*bytes_out = &bytes[token_id];
	*byte_count_out = 1;
	return true;
}

/* A constrained session in the first slab of a step of two, its token one that does not fit, no other step of the lane
 * in flight: the head's logits left behind are the second slab's, so its row runs again alone, and the token drawn in
 * place of it is the one it draws in steps of its own. From the second slab's logits it would be another session's
 * letter. */
static void test_slabs_redrawn(void)
{
	static struct answer solo[SLOTS], group[SLOTS];
	static const struct constrained_vocabulary vocabulary = {
		.token_bytes = byte_of_token,
		.end_token_id = TEST_SERVING_END_TOKEN
	};
	static const struct shape shape = {
		.name = "a constrained answer in a step of two slabs",
		.sessions = SLOTS,
		.drafts = DEEP_DRAFTS,
		.rejected = TEST_MODEL_DRAFT_BLOCK,
		.copy_period = HELD_PERIOD,
		.lane = LANE_BESIDE,
		.lane_steps = LANE_FEWER,
		.lane_alone = true,
		.has_prompt = true,
		.cancelled = NO_SLOT,
		.pairs = true,
		.is_held = true
	};
	struct json_constraint *object = NULL;
	struct json_constraint_refusal refusal;
	context_text = shape.name;
	if (json_constraint_create(NULL, 0, &object, &refusal) != STATUS_OK) {
		expect(false, "a constraint");
		return;
	}
	for (uint32_t walk = 0; walk < HELD_WALKS; walk++)
		walks[walk] = json_walk_create(object);
	expect(walks[0] != NULL && walks[1] != NULL, "its walks");
	held = (struct answer_constraint){ .vocabulary = &vocabulary,
					   .walk = walks[0],
					   .next = walks[1] };
	for (uint32_t slot = 0; slot < SLOTS; slot++)
		for (uint32_t token = 0; token < HELD_PERIOD; token++)
			letters[slot][token] =
				slot != HELD_SLOT ? 'a' + slot :
				token % HELD_BREAK == HELD_BREAK - 1u ?
						    HELD_CONTROL :
						    HELD_LETTER;
	letters[HELD_SLOT][0] = '{';
	letters[HELD_SLOT][1] = '"';
	most_owners = MOST_OWNERS;
	test_serving_set_pair_width(most_owners);
	depth_taken = SLABS_DEPTH;
	bool is_reached = false;
	for (uint32_t run = 0;
	     run < LANE_MOST_RUNS && failures == 0 && !is_reached; run++) {
		test_serving_set_two_slabs(false, false);
		(void)answers_of(&shape, 0, TEST_SERVING_PAIRS_SOUND, solo);
		expect(held.redraws != 0, "a token does not fit");
		test_serving_set_two_slabs(true, false);
		(void)answers_of(&shape, USERS_FROM, TEST_SERVING_PAIRS_SOUND,
				 group);
		expect_same(&shape, solo, group);
		is_reached = slab_steps != 0 && lane_reruns != 0;
	}
	expect(is_reached, "a row of a step of two slabs runs again");
	test_serving_set_two_slabs(false, false);
	depth_taken = DEPTH;
	most_owners = LEAST_OWNERS;
	test_serving_set_pair_width(most_owners);
	json_walk_destroy(walks[0]);
	json_walk_destroy(walks[1]);
	json_constraint_destroy(object);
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
	test_serving_set_lane_pairs(USERS_FROM, 0, 0);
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
	test_failure_beside_lane();
	test_two_slabs();
	test_slabs_redrawn();
	test_swapped_rounds(0);
	test_swapped_rounds(LANE_BESIDE);
	test_round_changes();
	cost_rounds = true;
	test_round_changes();
	test_serving_set_lone_rounds(false);
	test_refusals();
	(void)printf("engine_pair_test: %s\n",
		     failures == 0 ? "passed" : "FAILED");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
