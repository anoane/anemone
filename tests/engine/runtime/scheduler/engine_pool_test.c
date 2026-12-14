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
 * Before the fix the flights path never trimmed (slot 0 kept its holds and slot 1 its longest reach), a session
 * command grew its slot while slot 0 still held its granules, and a command that never stepped left its slot's holds
 * above the reserve published for it. */
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/program/program_records.h"
#include "support/serving_fixture.h"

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
#define POLL_MILLISECONDS 10000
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
	test_serving_set_pool(0, 0, 0);
	(void)printf("engine_pool_test: %u failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
