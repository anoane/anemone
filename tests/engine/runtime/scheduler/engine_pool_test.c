/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* engine_pool_test: the elastic session pool gives its holds back on every scheduler path (RT-1, 14 Dec 2026), over
 * the serving fixture's pool (test_serving_set_pool: card 0's holds counted a granule).
 *   - Several slots (thin steps of several rows: the flights path), without and with a pipeline: a conversation on
 *     slot 0, then engine_session_drop takes slot 0 back and a conversation on slot 1 runs; slot 0 then holds
 *     nothing. A shorter new conversation on slot 1 (kept_token_count 0) then holds less than the longer one did.
 *   - One slot, no pipeline (command_advanced's path): the shorter new conversation holds less there too.
 *   - A session command (engine_session_advanced): slot 0 saved to a memory file, taken back, and loaded into slot 1,
 *     or slot 0 taken back and slot 1 forked into slot 2; slot 0 holds nothing at the load's or the fork's final
 *     event, before any generation command.
 *   - A command that ends before its first step (its first new token outside the vocabulary fails it where a cancel
 *     also ends it, before its sampler is set) on a slot that held a longer conversation: the slot then holds no
 *     more than the prefix the command keeps (none).
 *   - A command admitted on a slot that held a longer conversation, and a snapshot load into another slot admitted
 *     after it that runs first (session commands go first) while a third slot's steps keep the worker busy: the
 *     load grows only once the waiting command's slot gave back what it held past its prefix, so the pool never
 *     holds more at once than at the end.
 *   - The growing reserve (pool_growth_tokens): three commands without a limit of their own in a pool of one whole
 *     context and a little, so that younger ones are paused and go on. Each one's tokens are those it draws alone
 *     (the model reads every byte of the pool back, and a page no slot holds is overwritten), the pool never holds
 *     more than its budget, and a paused command takes a cancel; one whose pages find no memory ends as failed, the
 *     others unharmed. The test is the front end: it takes idle slots back where engine_pool_wanted asks.
 * Before the fix the flights path never trimmed (slot 0 kept its holds and slot 1 its longest reach), a session
 * command grew its slot while slot 0 still held its granules, a command that never stepped left its slot's holds
 * above the reserve published for it, and a waiting command's slot kept them while a later one grew. */
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/program/program_records.h"
#include "common/hooks.h"
#include "support/serving_fixture.h"
#include "support/stats_tables.h"

/* a token 64 KiB of the fixture's pool range: a slot's 32 MiB */
#define CONTEXT_TOKENS 512u
#define GRANULE_BYTES (2ull << 20u) /* 32 tokens of the pool range */
#define AHEAD_TOKENS 32u
#define LONG_PROMPT 200u /* a reach of 256 tokens: 8 granules */
#define SHORT_PROMPT 10u /* a reach of 64 tokens: 2 granules */
#define GENERATED_LIMIT 8u
#define PIPELINE_DEPTH 4u
#define SEVERAL_SLOTS 2u
/* slot 0 taken back; a load into slot 1, or a fork of slot 1 into slot 2 */
#define SESSION_SLOTS 3u
#define SESSION_TAG 100u
#define FORK_DESTINATION_SLOT 2u
#define SECOND_REQUEST_TAG 2u
#define FAILING_COMMAND_SEED 2u
#define CONTEXT_TEXT_BYTES 64u
#define BUSY_TOKENS 64u /* the third slot's script, then its end */
#define BUSY_STEP_NS \
	10000000ull /* each step's delay while the waiting command and the load are admitted */
#define BUSY_SLOT 2u
#define BUSY_REQUEST_TAG 3u
#define WAITING_REQUEST_TAG 4u
#define WAITING_COMMAND_SEED 4u
enum waiting_final { BUSY_FINAL, WAITING_FINAL, LOAD_FINAL, WAITING_FINALS };
#define POLL_MILLISECONDS 10000
/* the growing reserve: 40 tokens of prompt and 64 reserve a reach of 160 (5 granules), so three start in the 20 of the
 * pool; a whole context is 16, and one at GROWN_TOKENS holds 14 */
#define GROWING_SLOTS 3u
#define GROWING_PROMPT 40u
#define GROWTH_TOKENS 64u
#define GROWING_BUDGET_GRANULES 20u
#define GROWN_TOKENS 400u
#define GROWING_END_DRAWS 2u /* the prompt's last row's, and the end token */
#define GROWING_DRAFTS 4u
#define GROWING_POLL_MILLISECONDS 20 /* a front end's turn without an event */
#define GROWING_STEP_NS 200000ull
#define SLOT_MULTIPLIER 11u
#define TOKEN_MULTIPLIER 37u
#define BYTE_TOKENS 256u

static uint32_t failures;
static const char *context_text = "";
static uint32_t prompt[LONG_PROMPT];
static const uint32_t script[] = { TEST_SERVING_END_TOKEN };
static const uint32_t *const scripts[] = { script };

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "engine_pool_test: %s: %s\n",
			      context_text, what);
		failures++;
	}
}

/* tag's final event kind; GENERATION_EVENT_TOKEN when none came */
static uint32_t final_kind(struct inference_engine *engine, int descriptor,
			   uint32_t tag)
{
	for (;;) {
		struct pollfd poll_entry = { descriptor, POLLIN, 0 };
		if (poll(&poll_entry, 1, POLL_MILLISECONDS) != 1)
			return GENERATION_EVENT_TOKEN;
		struct generation_event event = { 0 };
		bool is_available = false;
		if (engine_next_event(engine, &event, &is_available) !=
		    STATUS_OK)
			return GENERATION_EVENT_TOKEN;
		if (is_available && event.request_tag == tag &&
		    event.event_kind != GENERATION_EVENT_TOKEN)
			return event.event_kind;
	}
}

/* A new conversation of prompt_count tokens on slot, run to its final event; whether it finished. */
static bool conversation_run(struct inference_engine *engine, int descriptor,
			     uint32_t slot, uint32_t prompt_count, uint32_t tag)
{
	const struct generation_command_record command = {
		.new_token_ids = prompt,
		.sampler_seed = tag,
		.session_slot = slot,
		.new_token_count = prompt_count,
		.kept_token_count = 0,
		.generated_token_limit = GENERATED_LIMIT,
		.sampler_temperature = 0.0f,
		.sampler_top_p = 1.0f,
		.request_tag = tag
	};
	if (engine_submit(engine, &command) != STATUS_OK)
		return false;
	const uint32_t kind = final_kind(engine, descriptor, tag);
	return kind == GENERATION_EVENT_FINISHED_AT_END_TOKEN ||
	       kind == GENERATION_EVENT_FINISHED_AT_LIMIT;
}

/* One engine of slots and depth over the pool: the drop (several slots), then the shorter new conversation. */
static void pool_run(uint32_t slots, uint32_t depth)
{
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(slots, depth, TEST_SERVING_ROWS, 0);
	test_serving_set_pool(GRANULE_BYTES,
			      (uint64_t)slots *
				      PROGRAM_POOL_LEAST_GROWING_BYTES,
			      AHEAD_TOKENS);
	expect(test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine over the pool");
	if (engine == NULL)
		return;
	const uint32_t last = slots - 1u;
	uint32_t tag = 1;
	if (slots > 1) {
		expect(conversation_run(engine, descriptor, 0, LONG_PROMPT,
					tag++),
		       "slot 0's conversation finished");
		expect(test_serving_pool_holds(0) != 0,
		       "slot 0's conversation holds granules");
		expect(engine_session_drop(engine, 0) == STATUS_OK,
		       "idle slot 0 taken back");
	}
	expect(conversation_run(engine, descriptor, last, LONG_PROMPT, tag++),
	       "the last slot's long conversation finished");
	expect(slots == 1 || test_serving_pool_holds(0) == 0,
	       "the slot taken back holds nothing once the next command starts");
	const uint64_t long_holds = test_serving_pool_holds(last);
	expect(long_holds != 0, "the long conversation holds granules");
	expect(conversation_run(engine, descriptor, last, SHORT_PROMPT, tag++),
	       "the last slot's short new conversation finished");
	const uint64_t short_holds = test_serving_pool_holds(last);
	expect(short_holds != 0 && short_holds < long_holds,
	       "a shorter new conversation holds less than the longer one held");
	(void)printf(
		"engine_pool_test: %s: long %llu granules, short %llu, slot 0 after the drop %llu\n",
		context_text, (unsigned long long)long_holds,
		(unsigned long long)short_holds,
		(unsigned long long)test_serving_pool_holds(0));
	test_serving_close();
}

/* A session command right after a reclaim: slot 0's conversation, saved to a memory file (a load) or beside slot 1's
 * (a fork), slot 0 taken back, then the load into slot 1 or the fork of slot 1 into slot 2; slot 0 holds nothing at
 * its final event. */
static void session_run(bool is_fork)
{
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	const int file = is_fork ? -1 : memfd_create("engine_pool_test", 0);
	expect(is_fork || file >= 0, "a memory file for the snapshot");
	test_serving_set_engine(SESSION_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_pool(GRANULE_BYTES,
			      (uint64_t)SESSION_SLOTS *
				      PROGRAM_POOL_LEAST_GROWING_BYTES,
			      AHEAD_TOKENS);
	expect(test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine over the pool");
	if (engine == NULL)
		return;
	if (!is_fork && file < 0) {
		test_serving_close();
		return;
	}
	expect(conversation_run(engine, descriptor, 0, LONG_PROMPT, 1),
	       "slot 0's conversation finished");
	expect(!is_fork || conversation_run(engine, descriptor, 1, LONG_PROMPT,
					    SECOND_REQUEST_TAG),
	       "slot 1's conversation finished");
	struct session_state state = { 0 };
	expect(engine_session_state(engine, 0, &state) == STATUS_OK,
	       "slot 0's state");
	const struct session_command save = { .descriptor = file,
					      .session_slot = 0,
					      .token_count = LONG_PROMPT,
					      .operation = SESSION_SAVE,
					      .request_tag = SESSION_TAG };
	expect(is_fork || (engine_session(engine, &save) == STATUS_OK &&
			   final_kind(engine, descriptor, SESSION_TAG) ==
				   GENERATION_EVENT_FINISHED_AT_LIMIT &&
			   lseek(file, 0, SEEK_SET) == 0),
	       "slot 0 saved");
	expect(test_serving_pool_holds(0) != 0,
	       "slot 0's conversation holds granules");
	expect(engine_session_drop(engine, 0) == STATUS_OK,
	       "idle slot 0 taken back");
	const struct session_command load = {
		.token_ids = prompt,
		.descriptor = file,
		.session_slot = 1,
		.token_count = LONG_PROMPT,
		.operation = SESSION_LOAD,
		.request_tag = SESSION_TAG + 1u,
		.reach_count = state.reach_count < LONG_PROMPT ?
				       LONG_PROMPT :
				       state.reach_count,
		.decoder_from = state.decoder_from
	};
	struct session_state source = { 0 }, destination = { 0 };
	expect(!is_fork ||
		       (engine_session_state(engine, 1, &source) == STATUS_OK &&
			engine_session_state(engine, FORK_DESTINATION_SLOT,
					     &destination) == STATUS_OK),
	       "slots 1 and 2's states");
	const struct session_clone_command fork_command = {
		.source_generation = source.generation,
		.destination_generation = destination.generation,
		.source_slot = 1,
		.destination_slot = FORK_DESTINATION_SLOT,
		.token_count = LONG_PROMPT,
		.source_kind = SESSION_CLONE_ORDINARY,
		.request_tag = SESSION_TAG + 1u
	};
	expect((is_fork ? engine_session_clone(engine, &fork_command) :
			  engine_session(engine, &load)) == STATUS_OK &&
		       final_kind(engine, descriptor, SESSION_TAG + 1u) ==
			       GENERATION_EVENT_FINISHED_AT_LIMIT,
	       "the session command finished");
	expect(test_serving_pool_holds(is_fork ? FORK_DESTINATION_SLOT : 1) !=
		       0,
	       "the session command's slot holds granules");
	expect(test_serving_pool_holds(0) == 0,
	       "the slot taken back holds nothing once the session command ends");
	(void)printf("engine_pool_test: %s: slot 0 after the drop %llu\n",
		     context_text,
		     (unsigned long long)test_serving_pool_holds(0));
	test_serving_close();
	expect(is_fork || close(file) == 0, "the memory file closes");
}

/* A command that ends before its first step, on a slot that held a longer conversation (several slots: the flights
 * path's take-off fails it before its sampler is set) */
static void unstarted_run(void)
{
	static const uint32_t outside[] = { TEST_SERVING_VOCABULARY };
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(SEVERAL_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_pool(GRANULE_BYTES,
			      (uint64_t)SEVERAL_SLOTS *
				      PROGRAM_POOL_LEAST_GROWING_BYTES,
			      AHEAD_TOKENS);
	expect(test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine over the pool");
	if (engine == NULL)
		return;
	expect(conversation_run(engine, descriptor, 1, LONG_PROMPT, 1),
	       "slot 1's conversation finished");
	expect(test_serving_pool_holds(1) != 0,
	       "slot 1's conversation holds granules");
	const struct generation_command_record command = {
		.new_token_ids = outside,
		.sampler_seed = FAILING_COMMAND_SEED,
		.session_slot = 1,
		.new_token_count = 1,
		.kept_token_count = 0,
		.generated_token_limit = GENERATED_LIMIT,
		.sampler_temperature = 0.0f,
		.sampler_top_p = 1.0f,
		.request_tag = SECOND_REQUEST_TAG
	};
	expect(engine_submit(engine, &command) == STATUS_OK &&
		       final_kind(engine, descriptor, SECOND_REQUEST_TAG) ==
			       GENERATION_EVENT_FAILED,
	       "a command whose first token is outside the vocabulary fails");
	expect(test_serving_pool_holds(1) == 0,
	       "a command that ends before its first step leaves its slot no more than the prefix it keeps");
	(void)printf("engine_pool_test: %s: slot 1 after the command %llu\n",
		     context_text,
		     (unsigned long long)test_serving_pool_holds(1));
	test_serving_close();
}

/* Every tag's final event kind, in any order; whether each came. */
static bool finals_taken(struct inference_engine *engine, int descriptor,
			 const uint32_t *tags, uint32_t *kinds, uint32_t count)
{
	uint32_t taken = 0;
	while (taken < count) {
		struct pollfd poll_entry = { descriptor, POLLIN, 0 };
		if (poll(&poll_entry, 1, POLL_MILLISECONDS) != 1)
			return false;
		struct generation_event event = { 0 };
		bool is_available = false;
		if (engine_next_event(engine, &event, &is_available) !=
		    STATUS_OK)
			return false;
		for (uint32_t index = 0; is_available && index < count; index++)
			if (event.request_tag == tags[index] &&
			    event.event_kind != GENERATION_EVENT_TOKEN) {
				kinds[index] = event.event_kind;
				taken++;
			}
	}
	return true;
}

/* A command admitted on slot 1 (which held a longer conversation), then a load into slot 0 admitted after it, while
 * slot 2's steps (each delayed) keep the worker busy: the load runs first (session commands go first). Seeds pick the
 * scripts: even, the end at once; odd, BUSY_TOKENS tokens. */
static void waiting_run(void)
{
	static uint32_t busy[BUSY_TOKENS + 1u];
	const uint32_t *const two_scripts[] = { script, busy };
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	for (uint32_t index = 0; index < BUSY_TOKENS; index++)
		busy[index] = index + 1u;
	busy[BUSY_TOKENS] = TEST_SERVING_END_TOKEN;
	const int file = memfd_create("engine_pool_test", 0);
	expect(file >= 0, "a memory file for the snapshot");
	test_serving_set_engine(SESSION_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_pool(GRANULE_BYTES,
			      (uint64_t)SESSION_SLOTS *
				      PROGRAM_POOL_LEAST_GROWING_BYTES,
			      AHEAD_TOKENS);
	expect(test_serving_open(CONTEXT_TOKENS, two_scripts,
				 sizeof(two_scripts) / sizeof(two_scripts[0]),
				 &engine) == STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine over the pool");
	if (engine == NULL)
		return;
	if (file < 0) {
		test_serving_close();
		return;
	}
	expect(conversation_run(engine, descriptor, 1, LONG_PROMPT,
				SECOND_REQUEST_TAG),
	       "slot 1's conversation finished");
	struct session_state state = { 0 };
	const struct session_command save = { .descriptor = file,
					      .session_slot = 1,
					      .token_count = LONG_PROMPT,
					      .operation = SESSION_SAVE,
					      .request_tag = SESSION_TAG };
	expect(engine_session_state(engine, 1, &state) == STATUS_OK &&
		       engine_session(engine, &save) == STATUS_OK &&
		       final_kind(engine, descriptor, SESSION_TAG) ==
			       GENERATION_EVENT_FINISHED_AT_LIMIT &&
		       lseek(file, 0, SEEK_SET) == 0,
	       "slot 1 saved");
	struct generation_command_record command = {
		.new_token_ids = prompt,
		.sampler_seed = 1,
		.session_slot = BUSY_SLOT,
		.new_token_count = SHORT_PROMPT,
		.generated_token_limit = BUSY_TOKENS,
		.sampler_temperature = 0.0f,
		.sampler_top_p = 1.0f,
		.request_tag = BUSY_REQUEST_TAG
	};
	test_serving_set_step_delay(BUSY_STEP_NS);
	expect(engine_submit(engine, &command) == STATUS_OK,
	       "slot 2's command admitted");
	struct generation_event event = { 0 };
	bool is_available = false;
	struct pollfd poll_entry = { descriptor, POLLIN, 0 };
	expect(poll(&poll_entry, 1, POLL_MILLISECONDS) == 1 &&
		       engine_next_event(engine, &event, &is_available) ==
			       STATUS_OK &&
		       is_available && event.request_tag == BUSY_REQUEST_TAG,
	       "slot 2 steps");
	command.sampler_seed = WAITING_COMMAND_SEED;
	command.session_slot = 1;
	command.generated_token_limit = GENERATED_LIMIT;
	command.request_tag = WAITING_REQUEST_TAG;
	const struct session_command load = {
		.token_ids = prompt,
		.descriptor = file,
		.session_slot = 0,
		.token_count = LONG_PROMPT,
		.operation = SESSION_LOAD,
		.request_tag = SESSION_TAG + 1u,
		.reach_count = state.reach_count < LONG_PROMPT ?
				       LONG_PROMPT :
				       state.reach_count,
		.decoder_from = state.decoder_from
	};
	const uint32_t tags[WAITING_FINALS] = {
		[BUSY_FINAL] = BUSY_REQUEST_TAG,
		[WAITING_FINAL] = WAITING_REQUEST_TAG,
		[LOAD_FINAL] = SESSION_TAG + 1u
	};
	uint32_t kinds[WAITING_FINALS] = { 0 };
	expect(engine_submit(engine, &command) == STATUS_OK &&
		       engine_session(engine, &load) == STATUS_OK,
	       "slot 1's command, then the load into slot 0, admitted");
	expect(finals_taken(engine, descriptor, tags, kinds, WAITING_FINALS) &&
		       kinds[LOAD_FINAL] == GENERATION_EVENT_FINISHED_AT_LIMIT,
	       "the three finished");
	test_serving_set_step_delay(0);
	const uint64_t end = test_serving_pool_holds(0) +
			     test_serving_pool_holds(1) +
			     test_serving_pool_holds(BUSY_SLOT);
	expect(test_serving_pool_peak() <= end,
	       "the load grows only once the waiting command's slot gave back what it held past its prefix");
	(void)printf(
		"engine_pool_test: %s: most held at once %llu, at the end %llu\n",
		context_text, (unsigned long long)test_serving_pool_peak(),
		(unsigned long long)end);
	test_serving_close();
	expect(close(file) == 0, "the memory file closes");
}

enum growing_case {
	GROWING_ALL,
	GROWING_CANCEL,
	GROWING_NO_MEMORY,
	GROWING_CASES
};
struct growing_session {
	uint32_t tokens[CONTEXT_TOKENS], count, kind, held, status;
};

static struct engine_stats growing_stats(struct inference_engine *engine)
{
	static struct test_stats_tables tables;
	struct engine_stats stats = { TEST_STATS_TABLES(tables) };
	expect(engine_stats_counters(engine, &stats) == STATUS_OK,
	       "the statistics");
	return stats;
}

/* The front end's part of a growing reserve: room out of the idle slots for a running command that waits. */
static void wanted_room_made(struct inference_engine *engine)
{
	uint32_t slot = 0, tokens = 0;
	if (!engine_pool_wanted(engine, &slot, &tokens))
		return;
	for (uint32_t other = 0;
	     other < GROWING_SLOTS &&
	     engine_session_room(engine, slot, tokens) == ENGINE_ROOM_RECLAIM;
	     other++)
		if (other != slot &&
		    engine_session_drop(engine, other) == STATUS_OK)
			continue;
}

/* Commands of slots [first, end) with no limit of their own, submitted at once and run to their ends. */
static void growing_run(struct inference_engine *engine, int descriptor,
			uint32_t first, uint32_t end, enum growing_case what,
			struct growing_session *sessions)
{
	static uint32_t prompts[GROWING_SLOTS][GROWING_PROMPT];
	uint32_t left = end - first;
	for (uint32_t slot = first; slot < end; slot++) {
		for (uint32_t index = 0; index < GROWING_PROMPT; index++)
			prompts[slot][index] = (index * TOKEN_MULTIPLIER +
						(slot + 1u) * SLOT_MULTIPLIER) %
					       BYTE_TOKENS;
		sessions[slot] = (struct growing_session){ 0 };
		const struct generation_command_record command = {
			.new_token_ids = prompts[slot],
			.session_slot = slot,
			.new_token_count = GROWING_PROMPT,
			.generated_token_limit =
				CONTEXT_TOKENS - GROWING_PROMPT,
			.sampler_top_p = 1.0f,
			.request_tag = slot + 1u
		};
		const uint32_t asked = engine_command_room(
			engine, GROWING_PROMPT, command.generated_token_limit);
		expect(asked == GROWING_PROMPT + GROWTH_TOKENS &&
			       engine_session_room(engine, slot, asked) ==
				       ENGINE_ROOM_FITS &&
			       engine_submit(engine, &command) == STATUS_OK,
		       "a command without a limit is admitted on a step");
	}
	bool is_cancelled = false;
	for (uint32_t quiet = 0;
	     left != 0 && quiet < POLL_MILLISECONDS / GROWING_POLL_MILLISECONDS;
	     quiet++) {
		struct pollfd poll_entry = { descriptor, POLLIN, 0 };
		struct generation_event event = { 0 };
		bool is_available = false;
		const int ready =
			poll(&poll_entry, 1, GROWING_POLL_MILLISECONDS);
		if (what == GROWING_CANCEL && !is_cancelled &&
		    growing_stats(engine).pool_pauses != 0) {
			is_cancelled = true;
			expect(engine_cancel(engine, end - 1u) == STATUS_OK,
			       "the paused command cancelled");
		}
		wanted_room_made(engine);
		if (ready != 1 ||
		    engine_next_event(engine, &event, &is_available) !=
			    STATUS_OK ||
		    !is_available || event.request_tag == 0 ||
		    event.request_tag > end)
			continue;
		struct growing_session *const session =
			&sessions[event.request_tag - 1u];
		quiet = 0;
		if (event.event_kind == GENERATION_EVENT_TOKEN) {
			if (session->count < CONTEXT_TOKENS)
				session->tokens[session->count++] =
					event.token_id;
		} else {
			session->kind = event.event_kind;
			session->held = event.session_token_count;
			session->status = event.status;
			left--;
		}
	}
	expect(left == 0, "every command ended");
}

/* Three commands at once against each alone, one engine each; lane: the decoders' steps on a second queue, so a pause
 * waits for both queues' steps. */
static void growing_reserve_run(uint32_t depth, uint32_t drafts, uint32_t lane,
				enum growing_case what)
{
	static struct growing_session alone[GROWING_SLOTS],
		together[GROWING_SLOTS];
	static const uint32_t *const no_scripts[] = { script };
	test_serving_set_engine(GROWING_SLOTS, depth, TEST_SERVING_MOST_ROWS,
				drafts);
	test_serving_set_function_model(true, GROWING_PROMPT);
	test_serving_set_function_end(GROWN_TOKENS);
	test_serving_set_pool(GRANULE_BYTES,
			      GROWING_BUDGET_GRANULES * GRANULE_BYTES,
			      AHEAD_TOKENS);
	test_serving_set_pool_growth(GROWTH_TOKENS);
	test_serving_set_lane(lane);
	for (uint32_t pass = 0; pass <= 1u; pass++) {
		struct inference_engine *engine = NULL;
		int descriptor = -1;
		expect(test_serving_open(CONTEXT_TOKENS, no_scripts, 1,
					 &engine) == STATUS_OK &&
			       engine_event_descriptor(engine, &descriptor) ==
				       STATUS_OK,
		       "an engine with a growing reserve");
		if (engine == NULL)
			return;
		test_serving_set_step_delay(GROWING_STEP_NS);
		for (uint32_t slot = 0; pass == 0 && slot < GROWING_SLOTS;
		     slot++) {
			growing_run(engine, descriptor, slot, slot + 1u,
				    GROWING_ALL, alone);
			expect(engine_session_drop(engine, slot) == STATUS_OK,
			       "its slot taken back");
		}
#if CHECKING_HOOKS_ENABLED
		if (pass == 1u && what == GROWING_NO_MEMORY)
			expect(fault_arm("pool_page", 1), "no memory");
#endif
		if (pass == 1u)
			growing_run(engine, descriptor, 0, GROWING_SLOTS, what,
				    together);
#if CHECKING_HOOKS_ENABLED
		if (pass == 1u && what == GROWING_NO_MEMORY)
			expect(fault_disarm() != 0, "a pause was tried");
#endif
		expect(engine_failure(engine) == STATUS_OK,
		       "a session that could not be paused fails alone");
		const struct engine_stats stats = growing_stats(engine);
		(void)printf(
			"engine_pool_test: %s, %s: %llu reserve steps, %llu paused, "
			"%llu resumed, %llu bytes, most held %llu\n",
			context_text, pass == 0 ? "alone" : "together",
			(unsigned long long)stats.pool_extensions,
			(unsigned long long)stats.pool_pauses,
			(unsigned long long)stats.pool_resumes,
			(unsigned long long)stats.pool_page_bytes,
			(unsigned long long)test_serving_pool_peak());
		expect(pass == 0 ?
			       stats.pool_extensions != 0 &&
				       stats.pool_pauses == 0 :
			       (what == GROWING_NO_MEMORY ||
				stats.pool_pauses != 0) &&
				       stats.pool_resumes +
						       (what == GROWING_CANCEL ?
								1u :
								0u) ==
					       stats.pool_pauses,
		       "alone no session is paused, together each paused one goes on");
		expect(test_serving_pool_peak() <= GROWING_BUDGET_GRANULES,
		       "the pool never holds more than its budget");
		test_serving_close();
	}
	for (uint32_t slot = 0; slot < GROWING_SLOTS; slot++) {
		const struct growing_session *const own = &together[slot];
		const bool ends_early = what != GROWING_ALL &&
					slot == GROWING_SLOTS - 1u;
		expect(alone[slot].kind ==
				       GENERATION_EVENT_FINISHED_AT_END_TOKEN &&
			       alone[slot].count == GROWN_TOKENS -
							    GROWING_PROMPT +
							    GROWING_END_DRAWS,
		       "alone it runs to the model's end token");
		expect(memcmp(own->tokens, alone[slot].tokens,
			      own->count * sizeof(*own->tokens)) == 0,
		       "its tokens are those it draws alone");
		expect(ends_early ?
			       own->count < alone[slot].count &&
				       own->held == 0 &&
				       own->kind ==
					       (what == GROWING_CANCEL ?
							GENERATION_EVENT_CANCELLED :
							GENERATION_EVENT_FAILED) :
			       own->count == alone[slot].count &&
				       own->kind == alone[slot].kind,
		       "it ends as it does alone, or as it was made to");
	}
	test_serving_set_pool_growth(0);
	test_serving_set_lane(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_function_end(UINT32_MAX);
}

int main(void)
{
	static const uint32_t depths[] = { 1u, PIPELINE_DEPTH };
	static char text[CONTEXT_TEXT_BYTES];
	for (uint32_t index = 0; index < LONG_PROMPT; index++)
		prompt[index] = index * TOKEN_MULTIPLIER % BYTE_TOKENS;
	for (uint32_t depth = 0; depth < sizeof(depths) / sizeof(*depths);
	     depth++) {
		(void)snprintf(text, sizeof(text), "%u slots, depth %u",
			       SEVERAL_SLOTS, depths[depth]);
		context_text = text;
		pool_run(SEVERAL_SLOTS, depths[depth]);
	}
	context_text = "1 slot, depth 1";
	pool_run(1, 1);
	context_text = "a load after a reclaim";
	session_run(false);
	context_text = "a fork after a reclaim";
	session_run(true);
	context_text = "a command that ends before its first step";
	unstarted_run();
	context_text = "a command waiting while a later load grows";
	waiting_run();
	/* lane: the decode lane's steps beside a prompt's (0: no lane) */
	static const struct {
		uint32_t depth, lane;
	} queues[] = { { 1u, 0u },
		       { PIPELINE_DEPTH, 0u },
		       { PIPELINE_DEPTH, 1u } };
	for (uint32_t queue = 0; queue < sizeof(queues) / sizeof(*queues);
	     queue++)
		for (uint32_t drafts = 0; drafts <= GROWING_DRAFTS;
		     drafts += GROWING_DRAFTS)
			for (uint32_t what = GROWING_ALL; what < GROWING_CASES;
			     what++) {
#if !CHECKING_HOOKS_ENABLED
				if (what == GROWING_NO_MEMORY)
					continue;
#endif
				static const char *const names[] = {
					[GROWING_ALL] = "all",
					[GROWING_CANCEL] = "a cancel",
					[GROWING_NO_MEMORY] = "no memory"
				};
				(void)snprintf(
					text, sizeof(text),
					"growing, depth %u%s, drafts %u, %s",
					queues[queue].depth,
					queues[queue].lane != 0 ?
						" and a lane" :
						"",
					drafts, names[what]);
				context_text = text;
				growing_reserve_run(queues[queue].depth, drafts,
						    queues[queue].lane,
						    (enum growing_case)what);
			}
	test_serving_set_pool(0, 0, 0);
	(void)printf("engine_pool_test: %u failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
