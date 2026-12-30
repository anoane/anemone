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
 *   - Commands behind a file whose disk hangs, slot 0's save: a load of a short snapshot into slot 1, which holds a
 *     long conversation or has just been taken back, then a long prompt in slot 2 (it runs at once, beside the
 *     file) or a long load there. The pool has no room for slot 1's old conversation beside slot 2's, so slot 1
 *     gives it back before slot 2 grows; and the loads end in the order they came.
 *     The short load may also be cancelled once its slot was taken for slot 2.
 *   - A load into a slot that holds a session, or has just been taken back, keeps what it needs of the slot: no granule
 *     is given back and taken again, and a shorter one gives back the rest alone.
 *   - A load that waits behind a file when a step fails: it ends as failed, and the pool, whose cards may hang, is not
 *     asked for anything. The same for a load and two prompts that wait for the steps in flight, each on a slot that
 *     holds a long conversation, when one of those steps fails, the decode lane's or, without a lane, the driver's.
 *   - A running command that waits for the room reserved for a load goes on when that is given back unused.
 *   - A running command whose rounds are cut into steps, void ones in flight when its reserve ends, waits for the room
 *     of the slot a save reads while the save's disk hangs: the save goes on once the disk answers.
 *   - The growing reserve (pool_growth_tokens): three commands without a limit of their own in a pool of one whole
 *     context and a little, so that younger ones are paused and go on. Each one's tokens are those it draws alone
 *     (the model reads every byte of the pool back, and a page no slot holds is overwritten), the pool never holds
 *     more than its budget, and a paused command takes a cancel; one whose pages find no memory ends as failed, the
 *     others unharmed. The test is the front end: it takes idle slots back where engine_pool_wanted asks.
 *   - A paused session whose position lies in a later block than its prompt's checkpoint, yet within the checkpoint's
 *     reach, while its slot held more than that reach: it comes back and draws what it draws alone, with and without
 *     the pool's host copy, after a prompt that ends inside a block and one that ends with it, paused after more and
 *     more of its tokens. A command that keeps its checkpoint then gives the card back what it held behind that.
 *   - The same where another process took the card's memory meanwhile: it ends as failed, and a line in every build
 *     says which slot, where it stood and why.
 *   - Who reads these lines may be slow: a cancel of that session, or of the one beside it, returns while the line is
 *     being written, for a session that cannot be paused, one that cannot come back and one that is paused as the
 *     engine fails.
 *   - A card that refuses a session's next granule inside the budget (another process took the memory): that command
 *     ends as failed with OUT_OF_MEMORY and leaves the pool nothing held, so that the other session, which grows
 *     behind it, draws what it draws alone; the slot takes a new conversation; with one slot, with several, through a
 *     pipeline, beside a decode lane and with drafts. Memory that a slot taken back still holds is no refusal.
 *   - A command that runs to its limit, its reserve one token below a block's end, between the front end's two calls
 *     for another slot: engine_session_room finds room beside it and none for a block more, it ends, engine_submit is
 *     not refused, and the pool holds both. With and without drafts, a growing reserve, a pipeline and a decode lane.
 *   - A prompt whose image is refused ends alone, too.
 * Before the fix the flights path never trimmed (slot 0 kept its holds and slot 1 its longest reach), a session
 * command grew its slot while slot 0 still held its granules, a command that never stepped left its slot's holds
 * above the reserve published for it, and a waiting command's slot kept them while a later one grew. */
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "engine/input/image/request_images.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/program/program_records.h"
#include "engine/runtime/step/step.h"
#include "common/hooks.h"
#include "support/engine_model_numbers.h"
#include "support/held_files.h"
#include "support/log_expectation.h"
#include "support/serving_fixture.h"
#include "support/stats_tables.h"
#include "support/test_geometry.h"

/* a token 64 KiB of the fixture's pool range: a slot's 32 MiB */
#define CONTEXT_TOKENS 512u
#define GRANULE_BYTES (2ull << 20u) /* 32 tokens of the pool range */
#define AHEAD_TOKENS 32u
#define LONG_PROMPT 200u /* a reach of 256 tokens: 8 granules */
#define WHOLE_PROMPT 400u /* 14 granules */
#define SNAPSHOT_PROMPT 32u
/* slot 0 and a short snapshot beside a whole prompt (19), and not two whole prompts */
#define BEHIND_BUDGET_GRANULES 24u
#define OCCUPIED_BUDGET_GRANULES 64u /* room for every slot */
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
#define LEFT_MICROSECONDS 200000u /* the threads leave a call that came back */
#define FAULT_TOKENS 60u /* 600 ms of them: the load waits by then */
/* two commands draw, two prompts and a load wait for the drawing steps in flight when the first command's fails */
enum failing_slot {
	FAILING_FIRST,
	FAILING_SECOND,
	FAILING_PROMPT,
	FAILING_LAST_PROMPT,
	FAILING_LOAD,
	FAILING_SLOTS
};
#define FAILING_DRAWS \
	3u /* the prompt's, and those of the steps before the one that fails */
/* the row that fails is the first past a reach of 64 tokens, where the second command never comes */
#define FAILING_PROMPT_TOKENS (2u * AHEAD_TOKENS - FAILING_DRAWS + 1u)
#define FAILING_STEP_NS \
	50000000ull /* on each card: two steps are in flight as the one before the fault ends */
#define CLOSE_SECONDS \
	8.0 /* a few of the fixture's wait limits, of a second each */
#define NANOSECONDS_A_SECOND 1e9
/* every session grows by a granule at every fourth position (no reach ahead), and a step takes two rows: when a drawing
 * row fails, sessions that are not in its step stand where they grow. The prompts end below that row's position. */
#define GROWTH_DECODERS 4u
#define GROWTH_SLOTS 6u /* and two prompts */
#define GROWTH_ROWS 2u
#define GROWTH_GRANULE_TOKENS 4u
#define GROWTH_GRANULE_BYTES (256ull << 10u) /* 4 tokens of the pool range */
#define GROWTH_BUDGET_GRANULES 1024u
#define GROWTH_FAULT_POSITION (LONG_PROMPT + 40u)
#define GROWTH_STEP_NS 500000ull
#define BUSY_REQUEST_TAG 3u
#define WAITING_REQUEST_TAG 4u
#define WAITING_COMMAND_SEED 4u
enum waiting_final { BUSY_FINAL, WAITING_FINAL, LOAD_FINAL, WAITING_FINALS };
#define POLL_MILLISECONDS 10000
#define MICROSECONDS_PER_MILLISECOND 1000u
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
/* a session that comes back. The room is what the first reserves of the two take, so the younger one is paused as the
 * older one's next step would pass its 104 tokens. The younger one's prompt is read in chunks of at most 8 rows, whose
 * first holds two blocks, 128 tokens; its row 128 then holds 256. Its checkpoint lies 2 tokens before the prompt's end,
 * in the second block: its reach is 192. Paused at 129 to 192 tokens, it held more than its checkpoint reaches. */
#define RESUMED_AHEAD (2u * AHEAD_TOKENS)
#define RESUMED_OLDER 0u
#define RESUMED_SLOT 1u
#define RESUMED_OLDER_LIMIT 120u
#define RESUMED_LIMIT 80u
#define RESUMED_INSIDE 112u /* a prompt that ends inside a block */
#define RESUMED_WHOLE (2u * RESUMED_AHEAD) /* and one that ends with it */
/* the younger one comes behind so many tokens of the older one, 0 and on by the step: it is paused that much earlier */
#define RESUMED_BEHIND_MOST 16u
#define RESUMED_BEHIND_STEP 4u
#define RESUMED_FLUSH_TOKENS 16u
#define RESUMED_LOG_BYTES (1u << 16u)
#define RESUMED_LINE_BYTES 128u
/* the engine fails this many of the older one's tokens behind the younger one's pause */
#define RESUMED_FAILS_BEHIND 16u
#define SLOW_READER_MILLISECONDS 2000u /* for a cancel to return in */
#define RESERVED_TOKENS \
	300u /* 10 or 11 granules: no room beside them for GROWN_TOKENS */
#define HELD_MILLISECONDS 300 /* without a token: the command waits */
#define VOID_STEPS_BUDGET_GRANULES \
	20u /* slot 1's conversation of LONG_PROMPT (8) beside less than GROWN_TOKENS (14) */
/* a prompt with an image: a reach of 96 tokens (3 granules) on a slot that held LONG_PROMPT (8), which another of
 * LONG_PROMPT finds no room beside */
#define PICTURE_PROMPT 40u
#define PICTURE_BEGIN 4u
#define PICTURE_TOKENS 16u
#define PICTURE_BYTES 16u
#define PICTURE_BUDGET_GRANULES 14u
#define PICTURE_TURNS \
	64u /* more than the other's steps until it is past that room */
enum picture_final { PICTURE_FINAL, OTHER_FINAL, PICTURE_FINALS };
/* a session holds 64 tokens (2 granules) at first, 128 past them (4) and 192 past those (6). Alone slot 0's and slot
 * 1's conversations hold 4 each; together slot 0's longer one asks for 6 while slot 1's holds 2, and the card has 7 */
#define REFUSED_PROMPT 112u
#define REFUSED_LIMIT 40u
#define BESIDE_PROMPT 4u
#define BESIDE_LIMIT 80u
#define REACH_POSITION 128u
#define DROP_POSITION \
	120u /* the cards stop before slot 0's row there until slot 1 is taken back */
/* a command whose reserve is the last below a block's end, 31 tokens, and one of WHOLE_PROMPT that fits the pool beside
 * it and beside nothing larger: 3 and 15 granules (session_range_granules, of the reach ahead) */
#define ENDING_LIMIT (AHEAD_TOKENS - 1u - SHORT_PROMPT)
#define ENDING_HELD_POSITION \
	(AHEAD_TOKENS - 12u) /* the cards stop behind its row there */
#define ENDING_BUDGET_GRANULES 18u
#define SLOT_MULTIPLIER 11u
#define TOKEN_MULTIPLIER 37u
#define BYTE_TOKENS 256u

static uint32_t failures;
static const char *context_text = "";
static uint32_t prompt[WHOLE_PROMPT];
static const uint32_t script[] = { TEST_SERVING_END_TOKEN };
static const uint32_t *const scripts[] = { script };
/* by a command's seed: even, the end at once; odd, BUSY_TOKENS tokens */
static uint32_t busy_script[BUSY_TOKENS + 1u];
static const uint32_t *const two_scripts[] = { script, busy_script };
#define SCRIPT_COUNT ((uint32_t)(sizeof(two_scripts) / sizeof(*two_scripts)))

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "engine_pool_test: %s: %s\n",
			      context_text, what);
		failures++;
	}
}

static double seconds(void)
{
	struct timespec now = { 0 };
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec / NANOSECONDS_A_SECOND;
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

static bool is_finish(uint32_t kind)
{
	return kind == GENERATION_EVENT_FINISHED_AT_END_TOKEN ||
	       kind == GENERATION_EVENT_FINISHED_AT_LIMIT;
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
	return is_finish(final_kind(engine, descriptor, tag));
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
 * slot 2's steps (each delayed) keep the worker busy: the load runs first (session commands go first). */
static void waiting_run(void)
{
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	const int file = memfd_create("engine_pool_test", 0);
	expect(file >= 0, "a memory file for the snapshot");
	test_serving_set_engine(SESSION_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_pool(GRANULE_BYTES,
			      (uint64_t)SESSION_SLOTS *
				      PROGRAM_POOL_LEAST_GROWING_BYTES,
			      AHEAD_TOKENS);
	expect(test_serving_open(CONTEXT_TOKENS, two_scripts, SCRIPT_COUNT,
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

/* What waits behind slot 0's save while its disk hangs, after the short snapshot's load into slot 1. */
struct behind_case {
	const char *text;
	uint32_t growth;
	bool is_dropped; /* slot 1, once the save hangs */
	bool is_load; /* into slot 2; false: a prompt there */
	bool is_cancelled; /* the short load, after slot 2's command */
};

/* A conversation on slot, saved to a memory file at its prompt's end: the file, at its start, and the load of it. */
static struct session_command snapshot_made(struct inference_engine *engine,
					    int descriptor, uint32_t slot,
					    uint32_t token_count, uint32_t tag)
{
	const int file = memfd_create("engine_pool_test", 0);
	if (file < 0) {
		perror("engine_pool_test: a memory file");
		exit(EXIT_FAILURE);
	}
	const struct session_command save = { .descriptor = file,
					      .session_slot = slot,
					      .token_count = token_count,
					      .operation = SESSION_SAVE,
					      .request_tag = tag };
	struct session_state state = { 0 };
	expect(conversation_run(engine, descriptor, slot, token_count, tag) &&
		       engine_session_state(engine, slot, &state) ==
			       STATUS_OK &&
		       engine_session(engine, &save) == STATUS_OK &&
		       final_kind(engine, descriptor, tag) ==
			       GENERATION_EVENT_FINISHED_AT_LIMIT &&
		       lseek(file, 0, SEEK_SET) == 0,
	       "a conversation saved");
	return (struct session_command){
		.token_ids = prompt,
		.descriptor = file,
		.token_count = token_count,
		.operation = SESSION_LOAD,
		.reach_count = state.reach_count < token_count ?
				       token_count :
				       state.reach_count,
		.decoder_from = state.decoder_from
	};
}

/* A prompt with an image on slot 1, of bytes (NULL: the driver refuses it) */
static struct generation_command_record picture_command(uint8_t *bytes)
{
	static struct chat_images pictures;
	static uint16_t patches[PICTURE_BYTES / sizeof(uint16_t)];
	static uint32_t picture_prompt[PICTURE_PROMPT];
	for (uint32_t row = 0; row < PICTURE_PROMPT; row++)
		picture_prompt[row] = row >= PICTURE_BEGIN &&
						      row - PICTURE_BEGIN <
							      PICTURE_TOKENS ?
					      TEST_SERVING_IMAGE_TOKEN :
					      prompt[row];
	pictures.count = 1;
	pictures.images[0] = (struct chat_image_input){
		.bytes = bytes,
		.patches = patches,
		.byte_count = 1u,
		.plan = { .width = 1u,
			  .height = 1u,
			  .vit_width = 1u,
			  .vit_height = 1u,
			  .token_count = PICTURE_TOKENS,
			  .patch_elements = PICTURE_BYTES / sizeof(uint16_t) },
		.token_begin = PICTURE_BEGIN
	};
	return (struct generation_command_record){
		.new_token_ids = picture_prompt,
		.session_slot = 1,
		.new_token_count = PICTURE_PROMPT,
		.generated_token_limit = GENERATED_LIMIT,
		.sampler_top_p = 1.0f,
		.request_tag = SESSION_TAG + 1u,
		.images = &pictures
	};
}

/* A prompt with an image on slot 1, which held a longer conversation, then a long prompt or a load into slot 0 that
 * takes its steps between the image's turns: slot 1 gives back what it held past its prefix before the other grows. */
static void picture_run(uint32_t depth, bool is_load)
{
	static uint8_t bytes[1];
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(SEVERAL_SLOTS, depth, TEST_SERVING_ROWS, 0);
	test_serving_set_function_model(true, SHORT_PROMPT);
	test_serving_set_images(PICTURE_TURNS);
	test_serving_set_pool(GRANULE_BYTES,
			      PICTURE_BUDGET_GRANULES * GRANULE_BYTES,
			      AHEAD_TOKENS);
	const result_status opened =
		test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine);
	test_serving_set_images(0);
	test_serving_set_function_model(false, 0);
	expect(opened == STATUS_OK && engine_event_descriptor(
					      engine, &descriptor) == STATUS_OK,
	       "an engine over the pool, with an encoder");
	if (engine == NULL)
		return;
	struct session_command load =
		snapshot_made(engine, descriptor, 1, LONG_PROMPT, SESSION_TAG);
	struct generation_command_record command = picture_command(bytes);
	expect(engine_submit(engine, &command) == STATUS_OK &&
		       test_serving_image_awaited(),
	       "slot 1's image is on its way");
	const uint32_t tags[PICTURE_FINALS] = {
		[PICTURE_FINAL] = command.request_tag,
		[OTHER_FINAL] = command.request_tag + 1u
	};
	uint32_t kinds[PICTURE_FINALS] = { 0 };
	command.new_token_ids = prompt;
	command.session_slot = 0;
	command.new_token_count = LONG_PROMPT;
	command.request_tag = tags[OTHER_FINAL];
	command.images = NULL;
	load.request_tag = tags[OTHER_FINAL];
	expect((is_load ? engine_session(engine, &load) :
			  engine_submit(engine, &command)) == STATUS_OK,
	       "slot 0's command admitted beside it");
	test_serving_steps_released();
	expect(finals_taken(engine, descriptor, tags, kinds, PICTURE_FINALS) &&
		       is_finish(kinds[PICTURE_FINAL]) &&
		       is_finish(kinds[OTHER_FINAL]) &&
		       engine_failure(engine) == STATUS_OK,
	       "both finish");
	const uint64_t end =
		test_serving_pool_holds(0) + test_serving_pool_holds(1);
	expect(test_serving_pool_peak() <= end,
	       "slot 0 grows only once slot 1 gave back what it held past its prefix");
	(void)printf(
		"engine_pool_test: %s, depth %u: most held at once %llu, at the end %llu\n",
		context_text, depth,
		(unsigned long long)test_serving_pool_peak(),
		(unsigned long long)end);
	test_serving_close();
	expect(close(load.descriptor) == 0, "the memory file closes");
}

/* An image the driver refuses fails its prompt alone: the conversation beside it finishes, its slot takes another. */
static void refused_picture_run(uint32_t depth)
{
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(SEVERAL_SLOTS, depth, TEST_SERVING_ROWS, 0);
	test_serving_set_function_model(true, SHORT_PROMPT);
	test_serving_set_images(1);
	test_serving_set_pool(0, 0, 0);
	const result_status opened =
		test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine);
	test_serving_set_images(0);
	test_serving_set_function_model(false, 0);
	expect(opened == STATUS_OK && engine_event_descriptor(
					      engine, &descriptor) == STATUS_OK,
	       "an engine with an encoder");
	if (engine == NULL)
		return;
	const struct generation_command_record refused = picture_command(NULL);
	struct generation_command_record beside = refused;
	beside.new_token_ids = prompt;
	beside.session_slot = 0;
	beside.new_token_count = LONG_PROMPT;
	beside.request_tag = refused.request_tag + 1u;
	beside.images = NULL;
	const uint32_t tags[PICTURE_FINALS] = {
		[PICTURE_FINAL] = refused.request_tag,
		[OTHER_FINAL] = beside.request_tag
	};
	uint32_t kinds[PICTURE_FINALS] = { 0 };
	expect(engine_submit(engine, &beside) == STATUS_OK &&
		       engine_submit(engine, &refused) == STATUS_OK,
	       "both admitted");
	expect(finals_taken(engine, descriptor, tags, kinds, PICTURE_FINALS) &&
		       kinds[PICTURE_FINAL] == GENERATION_EVENT_FAILED &&
		       is_finish(kinds[OTHER_FINAL]),
	       "the refused image's prompt fails, the other finishes");
	expect(engine_failure(engine) == STATUS_OK, "the engine goes on");
	expect(conversation_run(engine, descriptor, 1, SHORT_PROMPT, 1),
	       "the slot takes a new conversation");
	test_serving_close();
}

/* Whether a call on held file 0's disk, which hangs, is on its way. */
static bool hangs(void)
{
	for (uint32_t turn = 0; held_calls(0) == 0 && turn < POLL_MILLISECONDS;
	     turn++)
		(void)usleep(MICROSECONDS_PER_MILLISECOND);
	return held_calls(0) != 0;
}

static void behind_a_file_run(const struct behind_case *what)
{
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	context_text = what->text;
	test_serving_set_engine(SESSION_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_pool(GRANULE_BYTES,
			      BEHIND_BUDGET_GRANULES * GRANULE_BYTES,
			      AHEAD_TOKENS);
	test_serving_set_pool_growth(what->growth);
	expect(test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine over the pool");
	if (engine == NULL)
		return;
	uint32_t tag = SESSION_TAG;
	struct session_command small = snapshot_made(engine, descriptor,
						     FORK_DESTINATION_SLOT,
						     SNAPSHOT_PROMPT, tag++);
	expect(engine_session_drop(engine, FORK_DESTINATION_SLOT) == STATUS_OK,
	       "idle slot 2 taken back");
	struct session_command large =
		snapshot_made(engine, descriptor, 1, WHOLE_PROMPT, tag++);
	const struct session_command unsaved =
		snapshot_made(engine, descriptor, 0, SNAPSHOT_PROMPT, tag++);
	struct stat status = { 0 };
	expect(fstat(unsaved.descriptor, &status) == 0, "slot 0's file");
	held_files[0].inode = status.st_ino;
	held_set(0, DISK_HANGS);
	const struct session_command save = { .descriptor = unsaved.descriptor,
					      .session_slot = 0,
					      .token_count = SNAPSHOT_PROMPT,
					      .operation = SESSION_SAVE,
					      .request_tag = tag++ };
	expect(engine_session(engine, &save) == STATUS_OK,
	       "slot 0's save admitted");
	expect(hangs(), "its disk hangs");
	expect(!what->is_dropped || engine_session_drop(engine, 1) == STATUS_OK,
	       "idle slot 1 taken back");
	small.session_slot = 1;
	small.request_tag = tag++;
	large.session_slot = FORK_DESTINATION_SLOT;
	large.request_tag = tag++;
	const uint32_t room = what->is_load ?
				      WHOLE_PROMPT :
				      engine_command_room(engine, WHOLE_PROMPT,
							  GENERATED_LIMIT);
	expect(engine_session(engine, &small) == STATUS_OK,
	       "the short load into slot 1 admitted");
	expect(engine_session_room(engine, FORK_DESTINATION_SLOT, room) ==
		       ENGINE_ROOM_FITS,
	       "slot 2 has room beside what slot 1 will hold");
	expect(what->is_load ?
		       engine_session(engine, &large) == STATUS_OK :
		       conversation_run(engine, descriptor,
					FORK_DESTINATION_SLOT, WHOLE_PROMPT,
					large.request_tag),
	       "slot 2's command, a prompt to its end while the disk hangs");
	expect(what->is_load || test_serving_pool_holds(1) == 0,
	       "slot 1 holds nothing while its load waits");
	expect(!what->is_cancelled || engine_cancel(engine, 1) == STATUS_OK,
	       "the short load cancelled");
	held_set(0, DISK_ANSWERS);
	expect(final_kind(engine, descriptor, save.request_tag) ==
		       GENERATION_EVENT_FINISHED_AT_LIMIT,
	       "the save ended well");
	/* final_kind passes over another's final: the short load's must not come behind the long one's */
	expect(final_kind(engine, descriptor, small.request_tag) ==
		       (what->is_cancelled ?
				GENERATION_EVENT_CANCELLED :
				GENERATION_EVENT_FINISHED_AT_LIMIT),
	       "the short load ended as it should");
	expect(!what->is_cancelled ||
		       (test_serving_pool_holds(1) == 0 &&
			conversation_run(engine, descriptor, 1, SNAPSHOT_PROMPT,
					 tag++)),
	       "a cancelled load's slot is empty and takes a prompt");
	expect(!what->is_load ||
		       final_kind(engine, descriptor, large.request_tag) ==
			       GENERATION_EVENT_FINISHED_AT_LIMIT,
	       "then the long load");
	expect(engine_failure(engine) == STATUS_OK, "the engine goes on");
	(void)printf("engine_pool_test: %s: most held at once %llu\n",
		     context_text,
		     (unsigned long long)test_serving_pool_peak());
	test_serving_close();
	test_serving_set_pool_growth(0);
	expect(close(small.descriptor) == 0 && close(large.descriptor) == 0 &&
		       close(unsaved.descriptor) == 0,
	       "the memory files close");
}

/* An engine over a pool of budget granules; NULL when it did not open. */
static struct inference_engine *pool_opened(uint64_t budget_granules,
					    int *descriptor)
{
	struct inference_engine *engine = NULL;
	test_serving_set_engine(SESSION_SLOTS, 1, TEST_SERVING_ROWS, 0);
	test_serving_set_pool(GRANULE_BYTES, budget_granules * GRANULE_BYTES,
			      AHEAD_TOKENS);
	expect(test_serving_open(CONTEXT_TOKENS, two_scripts, SCRIPT_COUNT,
				 &engine) == STATUS_OK &&
		       engine_event_descriptor(engine, descriptor) == STATUS_OK,
	       "an engine over the pool");
	return engine;
}

/* Loads of 200, 400, 200 and 32 tokens into slot 1, which holds what each finds there: is_dropped: just taken back. */
static void occupied_run(bool is_dropped)
{
	static const uint32_t counts[] = { LONG_PROMPT, WHOLE_PROMPT,
					   LONG_PROMPT, SNAPSHOT_PROMPT };
	int descriptor = -1;
	struct inference_engine *const engine =
		pool_opened(OCCUPIED_BUDGET_GRANULES, &descriptor);
	if (engine == NULL)
		return;
	uint32_t tag = SESSION_TAG;
	expect(conversation_run(engine, descriptor, 1, LONG_PROMPT, tag++),
	       "slot 1's conversation");
	for (uint32_t load = 0; load < sizeof(counts) / sizeof(*counts);
	     load++) {
		struct session_command command = snapshot_made(
			engine, descriptor, 0, counts[load], tag++);
		command.session_slot = 1;
		command.request_tag = tag++;
		const uint64_t taken = test_serving_pool_taken(),
			       before = test_serving_pool_holds(1);
		expect(!is_dropped ||
			       engine_session_drop(engine, 1) == STATUS_OK,
		       "idle slot 1 taken back");
		expect(engine_session(engine, &command) == STATUS_OK &&
			       final_kind(engine, descriptor,
					  command.request_tag) ==
				       GENERATION_EVENT_FINISHED_AT_LIMIT,
		       "the load ended well");
		const uint64_t after = test_serving_pool_holds(1);
		expect(test_serving_pool_taken() - taken ==
			       (after > before ? after - before : 0u),
		       "the load takes only what its slot lacks");
		(void)printf(
			"engine_pool_test: %s: %u tokens, %llu granules held before, %llu after\n",
			context_text, counts[load], (unsigned long long)before,
			(unsigned long long)after);
		expect(close(command.descriptor) == 0,
		       "the memory file closes");
	}
	test_serving_close();
}

/* Slot 2 draws, slot 0's save hangs and a load into slot 1, which holds a long conversation, waits behind it; then
 * slot 2's step fails. */
static void failed_run(void)
{
	int descriptor = -1;
	struct inference_engine *const engine =
		pool_opened(OCCUPIED_BUDGET_GRANULES, &descriptor);
	if (engine == NULL)
		return;
	uint32_t tag = SESSION_TAG;
	struct session_command load =
		snapshot_made(engine, descriptor, 0, SNAPSHOT_PROMPT, tag++);
	const struct session_command unsaved =
		snapshot_made(engine, descriptor, 0, SNAPSHOT_PROMPT, tag++);
	expect(conversation_run(engine, descriptor, 1, LONG_PROMPT, tag++),
	       "slot 1's conversation");
	struct stat status = { 0 };
	expect(fstat(unsaved.descriptor, &status) == 0, "slot 0's file");
	held_files[0].inode = status.st_ino;
	held_set(0, DISK_HANGS);
	const struct session_command save = { .descriptor = unsaved.descriptor,
					      .session_slot = 0,
					      .token_count = SNAPSHOT_PROMPT,
					      .operation = SESSION_SAVE,
					      .request_tag = tag++ };
	const struct generation_command_record busy = {
		.new_token_ids = prompt,
		.sampler_seed = 1,
		.session_slot = BUSY_SLOT,
		.new_token_count = SHORT_PROMPT,
		.generated_token_limit = BUSY_TOKENS,
		.sampler_top_p = 1.0f,
		.request_tag = BUSY_REQUEST_TAG
	};
	test_serving_set_step_delay(BUSY_STEP_NS);
	test_serving_set_fault_position(SHORT_PROMPT + FAULT_TOKENS);
	struct pollfd poll_entry = { descriptor, POLLIN, 0 };
	struct generation_event event = { 0 };
	bool is_available = false;
	expect(engine_submit(engine, &busy) == STATUS_OK &&
		       poll(&poll_entry, 1, POLL_MILLISECONDS) == 1 &&
		       engine_next_event(engine, &event, &is_available) ==
			       STATUS_OK &&
		       is_available && event.request_tag == BUSY_REQUEST_TAG,
	       "slot 2 draws");
	/* the save hangs before the load comes: what begins behind it takes a waiting load's slot */
	expect(engine_session(engine, &save) == STATUS_OK && hangs(),
	       "slot 0's save admitted, and its disk hangs");
	const uint64_t before = test_serving_pool_holds(1);
	load.session_slot = 1;
	load.request_tag = tag++;
	expect(engine_session(engine, &load) == STATUS_OK,
	       "the load behind it admitted");
	const uint32_t tags[] = { BUSY_REQUEST_TAG, load.request_tag };
	uint32_t kinds[sizeof(tags) / sizeof(*tags)] = { 0 };
	expect(finals_taken(engine, descriptor, tags, kinds,
			    sizeof(tags) / sizeof(*tags)) &&
		       kinds[0] == GENERATION_EVENT_FAILED &&
		       kinds[1] == GENERATION_EVENT_FAILED,
	       "slot 2's command and the load ended as failed");
	expect(engine_failure(engine) != STATUS_OK && before != 0 &&
		       test_serving_pool_holds(1) == before,
	       "the failed cards are asked for nothing more");
	held_set(0, DISK_ANSWERS);
	(void)usleep(LEFT_MICROSECONDS);
	test_serving_set_step_delay(0);
	test_serving_close();
	expect(close(load.descriptor) == 0 && close(unsaved.descriptor) == 0,
	       "the memory files close");
}

/* Two slots draw, each in a step of its own. Behind the first's step that fails, once it is queued and while the cards
 * end no step, come a load and two prompts, each on a slot that holds a long conversation: the second's step lands,
 * they are taken up and wait for the one that fails, the decode lane's if there is one. With hangs that step hangs
 * instead, and no load comes, which would land the steps in flight first: the first prompt's slot gives its room back
 * while it is on the card, so that drop meets the hang before any step's wait. The engine fails and ends within its
 * waits' limits. */
static void failed_beside_waiting_run(uint32_t lane, bool hangs)
{
	const uint32_t command_count = hangs ? FAILING_LOAD : FAILING_SLOTS;
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(FAILING_SLOTS, PIPELINE_DEPTH,
				TEST_SERVING_ROWS, 0);
	test_serving_set_function_model(true, SHORT_PROMPT);
	test_serving_set_lane(lane);
	test_serving_set_pool(GRANULE_BYTES,
			      OCCUPIED_BUDGET_GRANULES * GRANULE_BYTES,
			      AHEAD_TOKENS);
	expect(test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine over the pool");
	if (engine == NULL)
		return;
	struct session_command load = snapshot_made(
		engine, descriptor, FAILING_LOAD, SNAPSHOT_PROMPT, SESSION_TAG);
	uint32_t tags[FAILING_SLOTS] = { 0 }, kinds[FAILING_SLOTS] = { 0 };
	uint64_t before[FAILING_SLOTS] = { 0 };
	for (uint32_t slot = 0; slot < FAILING_SLOTS; slot++) {
		tags[slot] = SESSION_TAG + 1u + slot;
		expect(slot < FAILING_PROMPT ||
			       conversation_run(engine, descriptor, slot,
						LONG_PROMPT, tags[slot]),
		       "a slot's conversation");
		before[slot] = test_serving_pool_holds(slot);
	}
	struct generation_command_record command = { .new_token_ids = prompt,
						     .generated_token_limit =
							     BUSY_TOKENS,
						     .sampler_top_p = 1.0f };
	test_serving_set_step_delay(FAILING_STEP_NS);
	test_serving_set_fault_position(FAILING_PROMPT_TOKENS + FAILING_DRAWS -
					1u);
	test_serving_hold_failing_step();
	if (hangs)
		test_serving_hang_at_fault();
	bool is_admitted = true;
	for (uint32_t slot = 0; slot < FAILING_PROMPT; slot++) {
		command.session_slot = slot;
		command.request_tag = tags[slot];
		command.new_token_count = slot == FAILING_FIRST ?
						  FAILING_PROMPT_TOKENS :
						  SHORT_PROMPT;
		is_admitted = is_admitted &&
			      engine_submit(engine, &command) == STATUS_OK;
	}
	/* what comes with the draw before it could be taken up first */
	expect(test_serving_failing_step_awaited(), "the step that fails");
	load.session_slot = FAILING_LOAD;
	load.request_tag = tags[FAILING_LOAD];
	is_admitted = is_admitted &&
		      (hangs || engine_session(engine, &load) == STATUS_OK);
	for (uint32_t slot = FAILING_PROMPT; slot < FAILING_LOAD; slot++) {
		command.session_slot = slot;
		command.request_tag = tags[slot];
		is_admitted = is_admitted &&
			      engine_submit(engine, &command) == STATUS_OK;
	}
	test_serving_steps_released();
	expect(is_admitted, "every command admitted before the fault");
	expect(finals_taken(engine, descriptor, tags, kinds, command_count) &&
		       engine_failure(engine) != STATUS_OK,
	       "every command ends, the engine failed");
	for (uint32_t slot = 0; slot < command_count; slot++)
		expect(kinds[slot] == GENERATION_EVENT_FAILED,
		       "a command ends as failed");
	for (uint32_t slot = FAILING_PROMPT; slot < FAILING_SLOTS; slot++)
		expect(before[slot] != 0 &&
			       test_serving_pool_holds(slot) == before[slot],
		       slot == FAILING_LOAD ?
			       "the load asks the failed cards for nothing" :
			       "a prompt asks the failed cards for nothing");
	expect(test_serving_drops_beside_hang() == (hangs ? 1u : 0u),
	       "one drop meets the card that hangs");
	test_serving_set_step_delay(0);
	const double began = seconds();
	test_serving_close();
	expect(seconds() - began < CLOSE_SECONDS, "the engine ends");
	(void)printf("engine_pool_test: %s: its end takes %.2f s\n",
		     context_text, seconds() - began);
	expect(close(load.descriptor) == 0, "the memory file closes");
	test_serving_set_lane(0);
	test_serving_set_function_model(false, 0);
}

/* A drawing row fails, on the decode lane if there is one, while other sessions read and draw and stand where they
 * grow: none asks a card for memory once the engine failed. */
static void failed_beside_growth_run(uint32_t depth, uint32_t lane,
				     uint32_t position)
{
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(GROWTH_SLOTS, depth, GROWTH_ROWS, 0);
	test_serving_set_function_model(true, SHORT_PROMPT);
	test_serving_set_lane(lane);
	test_serving_set_pool(GROWTH_GRANULE_BYTES,
			      GROWTH_BUDGET_GRANULES * GROWTH_GRANULE_BYTES, 0);
	expect(test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine over the pool");
	if (engine == NULL)
		return;
	test_serving_set_step_delay(GROWTH_STEP_NS);
	test_serving_set_fault_position(position);
	uint32_t tags[GROWTH_SLOTS] = { 0 }, kinds[GROWTH_SLOTS] = { 0 };
	uint32_t admitted = 0;
	for (uint32_t slot = 0; slot < GROWTH_SLOTS; slot++) {
		const struct generation_command_record command = {
			.new_token_ids = prompt,
			.session_slot = slot,
			.new_token_count = LONG_PROMPT,
			.generated_token_limit = BUSY_TOKENS,
			.sampler_top_p = 1.0f,
			.request_tag = SESSION_TAG + slot
		};
		struct pollfd poll_entry = { descriptor, POLLIN, 0 };
		/* the prompts come behind the first draw */
		expect(slot != GROWTH_DECODERS ||
			       poll(&poll_entry, 1, POLL_MILLISECONDS) == 1,
		       "a session draws");
		const result_status submitted = engine_submit(engine, &command);
		expect(submitted == STATUS_OK ||
			       (slot >= GROWTH_DECODERS &&
				engine_failure(engine) != STATUS_OK),
		       "a command admitted, or the engine has failed");
		tags[admitted] = command.request_tag;
		admitted += submitted == STATUS_OK ? 1u : 0u;
	}
	expect(finals_taken(engine, descriptor, tags, kinds, admitted) &&
		       engine_failure(engine) != STATUS_OK,
	       "every command ends, the engine failed");
	for (uint32_t index = 0; index < admitted; index++)
		expect(kinds[index] == GENERATION_EVENT_FAILED,
		       "a command ends as failed");
	expect(test_serving_holds_behind_failure() == 0,
	       "no card is asked for memory once the engine failed");
	(void)printf(
		"engine_pool_test: %s: %u commands, %llu granules taken, %u calls for a hold behind the failure\n",
		context_text, admitted,
		(unsigned long long)test_serving_pool_taken(),
		test_serving_holds_behind_failure());
	test_serving_set_step_delay(0);
	test_serving_close();
	test_serving_set_lane(0);
	test_serving_set_function_model(false, 0);
}

enum growing_case {
	GROWING_ALL,
	GROWING_CANCEL,
	GROWING_NO_MEMORY, /* no file for the paused session */
	GROWING_NO_ROOM, /* no memory for its pages */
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
			expect(event.session_token_count != 0 ||
				       !engine_session_covered(
					       engine, event.request_tag - 1u,
					       1u),
			       "a slot that holds nothing keeps no room");
			left--;
		}
	}
	expect(left == 0, "every command ended");
}

#if CHECKING_HOOKS_ENABLED
/* The engine's lines into a file from here on: the place of its own that lines_end gives back */
static int lines_begin(int *captured)
{
	(void)fflush(stderr);
	const int saved = dup(STDERR_FILENO);
	*captured = memfd_create("engine_pool_test", 0);
	expect(saved >= 0 && *captured >= 0 &&
		       dup2(*captured, STDERR_FILENO) == STDERR_FILENO,
	       "the engine's lines go to a file");
	return saved;
}

static bool lines_end(int saved, int captured, const char *line)
{
	static char text[RESUMED_LOG_BYTES];
	(void)fflush(stderr);
	const bool is_back = dup2(saved, STDERR_FILENO) == STDERR_FILENO,
		   is_there = test_log_capture_read(captured, text,
						    sizeof(text)) > 0 &&
			      strstr(text, line) != NULL;
	return close(saved) == 0 && close(captured) == 0 && is_back && is_there;
}
#endif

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
		const bool is_fault = pass == 1u && what >= GROWING_NO_MEMORY;
		if (is_fault)
			expect(fault_arm(what == GROWING_NO_ROOM ?
						 "pool_page_room" :
						 "pool_page",
					 1),
			       "no memory");
		int captured = -1;
		const int saved = is_fault ? lines_begin(&captured) : -1;
#endif
		if (pass == 1u)
			growing_run(engine, descriptor, 0, GROWING_SLOTS, what,
				    together);
#if CHECKING_HOOKS_ENABLED
		if (is_fault) {
			expect(fault_disarm() != 0, "a pause was tried");
			expect(lines_end(saved, captured,
					 "'s session could not be paused at "),
			       "and a line says that it ends, in every build");
		}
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
			       (what >= GROWING_NO_MEMORY ||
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
				       (what == GROWING_CANCEL ?
						own->kind ==
							GENERATION_EVENT_CANCELLED :
						own->kind == GENERATION_EVENT_FAILED &&
							own->status ==
								STATUS_OUT_OF_MEMORY) :
			       own->count == alone[slot].count &&
				       own->kind == alone[slot].kind,
		       "it ends as it does alone, or as it was made to");
	}
	test_serving_set_pool_growth(0);
	test_serving_set_lane(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_function_end(UINT32_MAX);
}

/* The younger of two sessions is paused, comes back and ends last, its session still in its slot. The slot's next
 * command keeps the prompt's checkpoint alone: what the session held past it goes back to the card, not only from the
 * pool's count. */
static void cut_behind_pause_run(uint32_t depth, uint32_t lane)
{
	static struct growing_session sessions[SEVERAL_SLOTS];
	const uint32_t slot = SEVERAL_SLOTS - 1u;
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(SEVERAL_SLOTS, depth, TEST_SERVING_MOST_ROWS,
				0);
	test_serving_set_ring(TEST_MODEL_RING_SLOTS, TEST_MODEL_WINDOW);
	test_serving_set_function_model(true, GROWING_PROMPT);
	test_serving_set_function_end(GROWN_TOKENS);
	test_serving_set_pool(GRANULE_BYTES,
			      GROWING_BUDGET_GRANULES * GRANULE_BYTES,
			      AHEAD_TOKENS);
	test_serving_set_pool_growth(GROWTH_TOKENS);
	test_serving_set_lane(lane);
	expect(test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine with a growing reserve");
	if (engine == NULL)
		return;
	test_serving_set_step_delay(GROWING_STEP_NS);
	growing_run(engine, descriptor, 0, SEVERAL_SLOTS, GROWING_ALL,
		    sessions);
	struct session_state state = { 0 };
	expect(growing_stats(engine).pool_resumes != 0 &&
		       engine_session_state(engine, slot, &state) ==
			       STATUS_OK &&
		       state.checkpoint_count != 0 &&
		       state.checkpoint_count < GROWING_PROMPT,
	       "the session that came back has its prompt's checkpoint");
	const uint64_t whole = test_serving_pool_holds(slot);
	const struct generation_command_record command = {
		.new_token_ids = prompt,
		.kept_token_count = state.checkpoint_count,
		.session_slot = slot,
		.new_token_count = GROWING_PROMPT - state.checkpoint_count,
		.generated_token_limit = 1u,
		.sampler_top_p = 1.0f,
		.request_tag = SESSION_TAG
	};
	expect(engine_submit(engine, &command) == STATUS_OK &&
		       is_finish(final_kind(engine, descriptor, SESSION_TAG)),
	       "a command that keeps the checkpoint");
	(void)printf(
		"engine_pool_test: %s: %llu granules held, %llu behind the cut, %u backed that nobody holds\n",
		context_text, (unsigned long long)whole,
		(unsigned long long)test_serving_pool_holds(slot),
		test_serving_pool_unheld());
	expect(whole != 0 && test_serving_pool_holds(slot) < whole &&
		       test_serving_pool_unheld() == 0,
	       "the card has back what the slot let go");
	test_serving_close();
	test_serving_set_ring(TEST_SERVING_STATE_POSITIONS,
			      TEST_SERVING_WINDOW);
	test_serving_set_pool_growth(0);
	test_serving_set_lane(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_function_end(UINT32_MAX);
}

/* What a session of token_count tokens holds, as the pool counts it (step_pool.c). */
static uint32_t reach_of(uint32_t token_count)
{
	return (token_count / RESUMED_AHEAD + STEP_POOL_REACH_BLOCKS) *
	       RESUMED_AHEAD;
}

/* The pool of a card that holds the first reserves of the two sessions of resumed_beside, and no granule more: the
 * engine counts one past each reach (session_range_granules). */
static void resumed_pool(uint32_t prompt_tokens)
{
	const uint32_t granules = (reach_of(GROWING_PROMPT + GROWTH_TOKENS) +
				   reach_of(prompt_tokens + GROWTH_TOKENS)) /
					  AHEAD_TOKENS +
				  SEVERAL_SLOTS;
	test_serving_set_pool(GRANULE_BYTES, granules * GRANULE_BYTES,
			      RESUMED_AHEAD);
	test_serving_set_pool_growth(GROWTH_TOKENS);
}

/* The next event of the commands tagged slot + 1, into its session; false when none comes. */
static bool session_event_taken(struct inference_engine *engine, int descriptor,
				struct growing_session *sessions,
				uint32_t *left)
{
	struct pollfd poll_entry = { descriptor, POLLIN, 0 };
	struct generation_event event = { 0 };
	bool is_available = false;
	if (poll(&poll_entry, 1, POLL_MILLISECONDS) != 1 ||
	    engine_next_event(engine, &event, &is_available) != STATUS_OK)
		return false;
	if (!is_available || event.request_tag == 0 ||
	    event.request_tag > SEVERAL_SLOTS)
		return true;
	struct growing_session *const session =
		&sessions[event.request_tag - 1u];
	if (event.event_kind == GENERATION_EVENT_TOKEN) {
		if (session->count < CONTEXT_TOKENS)
			session->tokens[session->count++] = event.token_id;
		return true;
	}
	session->kind = event.event_kind;
	session->status = event.status;
	--*left;
	return true;
}

static bool is_same_session(const struct growing_session *one,
			    const struct growing_session *other)
{
	return one->kind == GENERATION_EVENT_FINISHED_AT_LIMIT &&
	       other->kind == one->kind && other->count == one->count &&
	       memcmp(other->tokens, one->tokens,
		      one->count * sizeof(*one->tokens)) == 0;
}

/* What a case of the way back needs before it says anything of it: without that it stops, and says so. */
static bool is_set_up(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(
			stderr,
			"engine_pool_test: %s: NOT SET UP, nothing said of a session's way back: %s\n",
			context_text, what);
		failures++;
	}
	return condition;
}

/* One of the two sessions of resumed_beside submitted */
static bool resumed_submitted(struct inference_engine *engine, uint32_t slot,
			      uint32_t prompt_tokens,
			      struct growing_session *sessions)
{
	const struct generation_command_record command = {
		.new_token_ids = prompt + slot,
		.session_slot = slot,
		.new_token_count = slot == RESUMED_OLDER ? GROWING_PROMPT :
							   prompt_tokens,
		.generated_token_limit = slot == RESUMED_OLDER ?
						 RESUMED_OLDER_LIMIT :
						 RESUMED_LIMIT,
		.sampler_top_p = 1.0f,
		.request_tag = slot + 1u
	};
	sessions[slot] = (struct growing_session){ 0 };
	return is_set_up(engine_submit(engine, &command) == STATUS_OK,
			 "a session admitted");
}

enum resumed_way {
	RESUMED_BACK,
	RESUMED_REFUSED, /* no card memory is left for it */
	RESUMED_FAILED /* the engine fails while it is paused */
};

/* The younger session behind so many tokens of the older one, both to their ends; the older one's slot is taken back as
 * it ends. *paused_at_out: the tokens it was paused at, 0 where it was not. False where a session was not admitted. */
static bool resumed_beside(struct inference_engine *engine, int descriptor,
			   uint32_t prompt_tokens, uint32_t behind,
			   enum resumed_way way,
			   struct growing_session *sessions,
			   uint32_t *paused_at_out)
{
	const uint64_t pauses = growing_stats(engine).pool_pauses;
	uint32_t left = 1u;
	bool is_beside = false, is_dropped = false;
	*paused_at_out = 0;
	/* the cards stop behind the older one's next token until the younger one is admitted: however late this thread
	 * runs, the older one has not grown into the room the younger one needs. The position is free again before the
	 * younger one's rows, whose prompt passes it too. */
	test_serving_set_fault_position(GROWING_PROMPT + behind);
	test_serving_hold_failing_step();
	if (!resumed_submitted(engine, RESUMED_OLDER, prompt_tokens, sessions))
		return false;
	while (left != 0 || !is_beside) {
		if (!is_beside && sessions[RESUMED_OLDER].count >= behind) {
			expect(test_serving_steps_awaited(),
			       "the cards stopped behind the older one");
			test_serving_set_fault_position(UINT32_MAX);
			is_beside = resumed_submitted(engine, RESUMED_SLOT,
						      prompt_tokens, sessions);
			test_serving_steps_released();
			if (!is_beside)
				return false;
			left++;
		}
		if (!session_event_taken(engine, descriptor, sessions, &left))
			break;
		const struct engine_stats stats = growing_stats(engine);
		if (stats.pool_pauses != pauses &&
		    stats.pool_resumes != stats.pool_pauses && !is_dropped) {
			if (way == RESUMED_FAILED && *paused_at_out == 0)
				test_serving_set_fault_position(
					stats.slots[RESUMED_OLDER].position +
					RESUMED_FAILS_BEHIND);
			*paused_at_out = stats.slots[RESUMED_SLOT].position;
		}
		if (sessions[RESUMED_OLDER].kind != GENERATION_EVENT_TOKEN &&
		    !is_dropped) {
			test_serving_set_pool_foreign(
				way == RESUMED_REFUSED ?
					OCCUPIED_BUDGET_GRANULES :
					0);
			expect(engine_session_drop(engine, RESUMED_OLDER) ==
				       STATUS_OK,
			       "the older one's slot is taken back");
			is_dropped = true;
		}
	}
	expect(left == 0, "both sessions ended");
	return true;
}

/* A command that keeps the session's checkpoint alone: the card has back what the slot held behind that. */
static void resumed_cut(struct inference_engine *engine, int descriptor,
			uint32_t prompt_tokens, uint32_t checkpoint)
{
	const struct generation_command_record command = {
		.new_token_ids = prompt + RESUMED_SLOT + checkpoint,
		.kept_token_count = checkpoint,
		.session_slot = RESUMED_SLOT,
		.new_token_count = prompt_tokens - checkpoint,
		.generated_token_limit = 1u,
		.sampler_top_p = 1.0f,
		.request_tag = SESSION_TAG
	};
	expect(engine_submit(engine, &command) == STATUS_OK &&
		       is_finish(final_kind(engine, descriptor, SESSION_TAG)) &&
		       test_serving_pool_unheld() == 0,
	       "a command that keeps the checkpoint gives the rest back");
}

static void resumed_run(uint32_t depth, uint32_t lane, uint32_t flush_tokens,
			uint32_t prompt_tokens)
{
	static struct growing_session alone[SEVERAL_SLOTS],
		beside[SEVERAL_SLOTS];
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(SEVERAL_SLOTS, depth, TEST_SERVING_MOST_ROWS,
				0);
	test_serving_set_ring(TEST_MODEL_RING_SLOTS, TEST_MODEL_WINDOW);
	test_serving_set_function_model(true, GROWING_PROMPT);
	resumed_pool(prompt_tokens);
	test_serving_set_pool_host_copy(flush_tokens);
	test_serving_set_lane(lane);
	uint32_t left = 1u, within = 0, paused_at = 0;
	bool is_made = is_set_up(
		test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
				STATUS_OK &&
			engine_event_descriptor(engine, &descriptor) ==
				STATUS_OK,
		"an engine with a growing reserve");
	if (is_made) {
		test_serving_set_step_delay(GROWING_STEP_NS);
		is_made = resumed_submitted(engine, RESUMED_SLOT, prompt_tokens,
					    alone);
	}
	while (is_made && left != 0 &&
	       session_event_taken(engine, descriptor, alone, &left)) {
	}
	is_made =
		is_made &&
		is_set_up(alone[RESUMED_SLOT].kind ==
					  GENERATION_EVENT_FINISHED_AT_LIMIT &&
				  alone[RESUMED_SLOT].count == RESUMED_LIMIT,
			  "the session's text alone");
#if CHECKING_HOOKS_ENABLED
	if (flush_tokens != 0)
		expect(fault_arm("pool_page", 1),
		       "refuse a temporary file during the pause");
#endif
	for (uint32_t behind = 0; is_made && behind <= RESUMED_BEHIND_MOST;
	     behind += RESUMED_BEHIND_STEP) {
		struct session_state state = { 0 };
		is_made = is_set_up(engine_session_drop(engine, RESUMED_SLOT) ==
					    STATUS_OK,
				    "the younger one's slot is taken back") &&
			  resumed_beside(engine, descriptor, prompt_tokens,
					 behind, RESUMED_BACK, beside,
					 &paused_at) &&
			  is_set_up(engine_session_state(engine, RESUMED_SLOT,
							 &state) == STATUS_OK,
				    "the younger one's state");
		if (!is_made)
			break;
		const uint32_t checkpoint = state.checkpoint_count,
			       reach = reach_of(checkpoint);
		const bool is_within = paused_at > reach_of(1u) &&
				       paused_at <= reach,
			   is_same = is_same_session(&alone[RESUMED_SLOT],
						     &beside[RESUMED_SLOT]);
		within += is_within ? 1u : 0u;
		(void)printf(
			"engine_pool_test: %s, behind %u: paused at %u tokens, checkpoint %u reaches "
			"%u%s; %u tokens, status %u\n",
			context_text, behind, paused_at, checkpoint, reach,
			is_within ? ", held past that" : "",
			beside[RESUMED_SLOT].count,
			beside[RESUMED_SLOT].status);
		expect(is_same,
		       "a session that was paused ends as it does alone");
		if (is_same)
			resumed_cut(engine, descriptor, prompt_tokens,
				    checkpoint);
	}
	(void)(is_made &&
	       is_set_up(
		       within != 0,
		       "a pause within the checkpoint's reach, the slot past it"));
#if CHECKING_HOOKS_ENABLED
	if (flush_tokens != 0)
		expect(fault_disarm() == 0,
		       "a pause with a host copy never opens a file");
#endif
	test_serving_close();
	test_serving_set_ring(TEST_SERVING_STATE_POSITIONS,
			      TEST_SERVING_WINDOW);
	test_serving_set_pool_host_copy(0);
	test_serving_set_pool_growth(0);
	test_serving_set_lane(0);
	test_serving_set_function_model(false, 0);
}

/* No card memory is left for the paused session as its turn comes: it fails alone, a line says so, and its slot takes a
 * new conversation once the memory is back. */
static void unresumed_run(void)
{
	static struct growing_session beside[SEVERAL_SLOTS];
	static char text[RESUMED_LOG_BYTES];
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	const int saved = dup(STDERR_FILENO),
		  captured = memfd_create("engine_pool_test", 0);
	test_serving_set_engine(SEVERAL_SLOTS, 1, TEST_SERVING_MOST_ROWS, 0);
	test_serving_set_function_model(true, GROWING_PROMPT);
	resumed_pool(RESUMED_INSIDE);
	if (!is_set_up(
		    saved >= 0 && captured >= 0 &&
			    test_serving_open(CONTEXT_TOKENS, scripts, 1,
					      &engine) == STATUS_OK &&
			    engine_event_descriptor(engine, &descriptor) ==
				    STATUS_OK,
		    "an engine with a growing reserve, and a file for its lines"))
		return;
	test_serving_set_step_delay(GROWING_STEP_NS);
	(void)fflush(stderr);
	expect(dup2(captured, STDERR_FILENO) == STDERR_FILENO,
	       "the engine's lines go there");
	uint32_t paused_at = 0;
	const bool is_made = resumed_beside(engine, descriptor, RESUMED_INSIDE,
					    0, RESUMED_REFUSED, beside,
					    &paused_at);
	(void)fflush(stderr);
	expect(dup2(saved, STDERR_FILENO) == STDERR_FILENO, "and back");
	expect(is_made && paused_at != 0 &&
		       beside[RESUMED_SLOT].kind == GENERATION_EVENT_FAILED &&
		       beside[RESUMED_SLOT].status == STATUS_OUT_OF_MEMORY &&
		       is_finish(beside[RESUMED_OLDER].kind) &&
		       engine_failure(engine) == STATUS_OK,
	       "the session the card has no memory for fails alone");
	char line[RESUMED_LINE_BYTES];
	(void)snprintf(
		line, sizeof(line),
		"engine: slot %u's paused session cannot go on at %u tokens (%s)",
		RESUMED_SLOT, paused_at, status_text(STATUS_OUT_OF_MEMORY));
	expect(test_log_capture_read(captured, text, sizeof(text)) > 0 &&
		       strstr(text, line) != NULL,
	       "and a line says so, in every build");
	test_serving_set_pool_foreign(0);
	expect(conversation_run(engine, descriptor, RESUMED_SLOT, SHORT_PROMPT,
				SESSION_TAG),
	       "its slot takes a new conversation");
	test_serving_close();
	expect(close(saved) == 0 && close(captured) == 0, "the files close");
	test_serving_set_pool_growth(0);
	test_serving_set_function_model(false, 0);
}

/* A slow reader of the engine's lines: it takes the awaited one, and goes on once a cancel sent meanwhile is back */
enum slow_state { LINE_AWAITED, LINE_TAKEN, CANCEL_BACK, LINES_OVER };
struct slow_reader {
	struct inference_engine *engine;
	const char *line;
	uint32_t cancelled;
	atomic_uint state;
	bool is_in_time; /* the cancel came back before the reader went on */
};

static ssize_t slow_read(void *cookie, const char *text, size_t bytes)
{
	struct slow_reader *const reader = cookie;
	if (atomic_load(&reader->state) == LINE_AWAITED &&
	    memmem(text, bytes, reader->line, strlen(reader->line)) != NULL) {
		atomic_store(&reader->state, LINE_TAKEN);
		for (uint32_t waited = 0;
		     waited < SLOW_READER_MILLISECONDS &&
		     atomic_load(&reader->state) == LINE_TAKEN;
		     waited++)
			(void)usleep(MICROSECONDS_PER_MILLISECOND);
		reader->is_in_time = atomic_load(&reader->state) == CANCEL_BACK;
	}
	return write(STDERR_FILENO, text, bytes);
}

static void *slow_cancel(void *context)
{
	struct slow_reader *const reader = context;
	while (atomic_load(&reader->state) == LINE_AWAITED)
		(void)usleep(MICROSECONDS_PER_MILLISECOND);
	uint32_t taken = LINE_TAKEN;
	if (engine_cancel(reader->engine, reader->cancelled) == STATUS_OK)
		(void)atomic_compare_exchange_strong(&reader->state, &taken,
						     CANCEL_BACK);
	return NULL;
}

enum told_case {
	TOLD_NOT_PAUSED,
	TOLD_NOT_BACK,
	TOLD_ENGINE_FAILED,
	TOLD_CASES
};

/* A cancel while the line of a session that ends is written: the engine's lock is free, every command ends once, and
 * the engine goes on, unless it failed. */
static void told_run(uint32_t depth, uint32_t lane, enum told_case what,
		     uint32_t cancelled)
{
	static struct growing_session beside[SEVERAL_SLOTS];
	static const enum resumed_way ways[] = {
		[TOLD_NOT_PAUSED] = RESUMED_BACK,
		[TOLD_NOT_BACK] = RESUMED_REFUSED,
		[TOLD_ENGINE_FAILED] = RESUMED_FAILED
	};
	struct slow_reader reader = {
		.line = what == TOLD_NOT_PAUSED ?
				"session could not be paused" :
				"paused session cannot go on",
		.cancelled = cancelled
	};
	int descriptor = -1;
	pthread_t canceller;
	FILE *const lines = stderr, *const slow = fopencookie(
					    &reader, "w",
					    (cookie_io_functions_t){
						    .write = slow_read });
	test_serving_set_engine(SEVERAL_SLOTS, depth, TEST_SERVING_MOST_ROWS,
				0);
	test_serving_set_function_model(true, GROWING_PROMPT);
	resumed_pool(RESUMED_INSIDE);
	test_serving_set_lane(lane);
	if (!is_set_up(slow != NULL && setvbuf(slow, NULL, _IOLBF, BUFSIZ) == 0,
		       "a slow reader"))
		return;
	stderr = slow; /* no thread of an engine runs here */
	const bool is_open =
		test_serving_open(CONTEXT_TOKENS, scripts, 1, &reader.engine) ==
			STATUS_OK &&
		engine_event_descriptor(reader.engine, &descriptor) ==
			STATUS_OK &&
		pthread_create(&canceller, NULL, slow_cancel, &reader) == 0;
	if (is_open) {
		uint32_t paused_at = 0;
		test_serving_set_step_delay(GROWING_STEP_NS);
#if CHECKING_HOOKS_ENABLED
		expect(what != TOLD_NOT_PAUSED || fault_arm("pool_page", 1),
		       "no memory for the page");
#endif
		const bool is_run = resumed_beside(reader.engine, descriptor,
						   RESUMED_INSIDE, 0,
						   ways[what], beside,
						   &paused_at);
#if CHECKING_HOOKS_ENABLED
		expect(what != TOLD_NOT_PAUSED || fault_disarm() != 0,
		       "a pause was tried");
#endif
		uint32_t awaited = LINE_AWAITED;
		(void)atomic_compare_exchange_strong(&reader.state, &awaited,
						     LINES_OVER);
		expect(pthread_join(canceller, NULL) == 0 &&
			       awaited != LINE_AWAITED,
		       "the line was written");
		expect(reader.is_in_time,
		       "a cancel comes back while a slow reader takes the line");
		expect(is_run && beside[RESUMED_SLOT].kind ==
					 GENERATION_EVENT_FAILED,
		       "the session of the line ends as failed");
		expect(what == TOLD_ENGINE_FAILED ?
			       beside[RESUMED_OLDER].kind ==
				       GENERATION_EVENT_FAILED :
		       what == TOLD_NOT_PAUSED && cancelled == RESUMED_OLDER ?
			       beside[RESUMED_OLDER].kind ==
				       GENERATION_EVENT_CANCELLED :
			       is_finish(beside[RESUMED_OLDER].kind),
		       "the one beside it ends as it was made to");
		expect((engine_failure(reader.engine) == STATUS_OK) ==
			       (what != TOLD_ENGINE_FAILED),
		       "the engine goes on, unless it failed");
		test_serving_set_fault_position(UINT32_MAX);
		test_serving_set_pool_foreign(0);
		expect(what == TOLD_ENGINE_FAILED ||
			       conversation_run(reader.engine, descriptor,
						RESUMED_SLOT, SHORT_PROMPT,
						SESSION_TAG),
		       "the slot takes a new conversation");
	}
	test_serving_close();
	stderr = lines;
	const bool is_closed = fclose(slow) == 0;
	expect(is_open && is_closed,
	       "an engine with a slow reader of its lines");
	test_serving_set_lane(0);
	test_serving_set_pool_growth(0);
	test_serving_set_function_model(false, 0);
}

/* A new conversation on each of slots [first, end): slot 0's of REFUSED_PROMPT tokens and first_limit more, slot 1's of
 * BESIDE_PROMPT and BESIDE_LIMIT. */
static void beside_submitted(struct inference_engine *engine, uint32_t first,
			     uint32_t end, uint32_t first_limit,
			     struct growing_session *sessions)
{
	for (uint32_t slot = first; slot < end; slot++) {
		sessions[slot] = (struct growing_session){ 0 };
		const struct generation_command_record command = {
			.new_token_ids = prompt + slot,
			.session_slot = slot,
			.new_token_count = slot == 0 ? REFUSED_PROMPT :
						       BESIDE_PROMPT,
			.generated_token_limit = slot == 0 ? first_limit :
							     BESIDE_LIMIT,
			.sampler_top_p = 1.0f,
			.request_tag = slot + 1u
		};
		expect(engine_submit(engine, &command) == STATUS_OK,
		       "a conversation admitted");
	}
}

static void beside_run(struct inference_engine *engine, int descriptor,
		       uint32_t first, uint32_t end, uint32_t first_limit,
		       struct growing_session *sessions)
{
	uint32_t left = end - first;
	if (left !=
	    1u) { /* slot 0's prompt is read before slot 1's first step, and its draws are fewer to its end */
		test_serving_set_fault_position(REFUSED_PROMPT);
		test_serving_hold_failing_step();
		beside_submitted(engine, first, 1u, first_limit, sessions);
		expect(test_serving_steps_awaited(), "slot 0's prompt is read");
		first = 1u;
	}
	beside_submitted(engine, first, end, first_limit, sessions);
	test_serving_set_fault_position(UINT32_MAX);
	test_serving_steps_released();
	while (left != 0 &&
	       session_event_taken(engine, descriptor, sessions, &left)) {
	}
	expect(left == 0, "every conversation ended");
}

/* Slot 0 grows past its reach where slot 1, idle, holds the rest of the card's memory. The front end has taken slot 1
 * back since slot 0's first step, so no command's first step has given its granules back yet: the growth does. */
static void dropped_run(struct inference_engine *engine, int descriptor,
			uint64_t held, const struct growing_session *alone,
			struct growing_session *sessions)
{
	test_serving_set_pool_foreign(OCCUPIED_BUDGET_GRANULES - held);
	beside_run(engine, descriptor, 1u, SEVERAL_SLOTS, 0, sessions);
	expect(is_same_session(&alone[1], &sessions[1]),
	       "a conversation for slot 1");
	test_serving_set_fault_position(DROP_POSITION);
	test_serving_hold_failing_step();
	beside_submitted(engine, 0, 1u, REFUSED_LIMIT, sessions);
	uint32_t left = 1u;
	while (left != 0 && sessions[0].count == 0 &&
	       session_event_taken(engine, descriptor, sessions, &left)) {
	}
	expect(sessions[0].count != 0 &&
		       engine_session_drop(engine, 1u) == STATUS_OK,
	       "slot 1 is taken back while slot 0 runs");
	test_serving_set_fault_position(UINT32_MAX);
	test_serving_steps_released();
	while (left != 0 &&
	       session_event_taken(engine, descriptor, sessions, &left)) {
	}
	expect(sessions[0].kind == GENERATION_EVENT_FINISHED_AT_LIMIT &&
		       sessions[0].count == REFUSED_LIMIT &&
		       memcmp(sessions[0].tokens, alone[0].tokens,
			      alone[0].count * sizeof(*alone[0].tokens)) == 0,
	       "slot 0 grows into the room of the slot taken back");
	expect(test_serving_pool_holds(1u) == 0, "which holds nothing more");
}

/* Every slot alone, then together where the card has fewer granules than those conversations held, though the budget
 * counts on them: slot 0's longer one fails, alone, and what it held is what slot 1's grows into. */
static void refused_run(uint32_t slots, uint32_t depth, uint32_t lane,
			uint32_t drafts)
{
	static struct growing_session alone[SEVERAL_SLOTS],
		beside[SEVERAL_SLOTS], again[SEVERAL_SLOTS];
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(slots, depth, TEST_SERVING_MOST_ROWS, drafts);
	test_serving_set_function_model(true, SHORT_PROMPT);
	test_serving_set_pool(GRANULE_BYTES,
			      OCCUPIED_BUDGET_GRANULES * GRANULE_BYTES,
			      AHEAD_TOKENS);
	test_serving_set_lane(lane);
	const result_status opened =
		test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine);
	test_serving_set_lane(0);
	expect(opened == STATUS_OK && engine_event_descriptor(
					      engine, &descriptor) == STATUS_OK,
	       "an engine over the pool");
	if (engine == NULL) {
		test_serving_set_function_model(false, 0);
		return;
	}
	uint64_t held = 0;
	for (uint32_t slot = 0; slot < slots; slot++) {
		beside_run(engine, descriptor, slot, slot + 1u, GENERATED_LIMIT,
			   alone);
		held += test_serving_pool_holds(slot);
		expect(engine_session_drop(engine, slot) == STATUS_OK,
		       "its slot taken back");
	}
	test_serving_set_pool_foreign(OCCUPIED_BUDGET_GRANULES - held + slots -
				      1u);
	beside_run(engine, descriptor, 0, slots, REFUSED_LIMIT, beside);
	(void)printf(
		"engine_pool_test: %s: %llu granules, slot 0 %u tokens, status %u; slot 1 %u tokens, status %u\n",
		context_text, (unsigned long long)held, beside[0].count,
		beside[0].status, beside[1].count, beside[1].status);
	expect(beside[0].kind == GENERATION_EVENT_FAILED &&
		       beside[0].status == STATUS_OUT_OF_MEMORY &&
		       beside[0].count > GENERATED_LIMIT &&
		       beside[0].count <= REACH_POSITION - REFUSED_PROMPT + 1u,
	       "the session the card has no memory for fails");
	expect(test_serving_pool_holds(0) == 0, "and holds none any more");
	expect(memcmp(beside[0].tokens, alone[0].tokens,
		      alone[0].count * sizeof(*alone[0].tokens)) == 0,
	       "its tokens until then are those it draws alone");
	expect(slots == 1 || is_same_session(&alone[1], &beside[1]),
	       "the other session grows behind it and ends as it does alone");
	expect(engine_failure(engine) == STATUS_OK, "the engine goes on");
	/* what the front end does for a prompt that finds no room beside an idle slot */
	expect(slots == 1 || engine_session_drop(engine, 1u) == STATUS_OK,
	       "slot 1 is taken back");
	beside_run(engine, descriptor, 0, 1, GENERATED_LIMIT, again);
	expect(is_same_session(&alone[0], &again[0]),
	       "the slot takes a new conversation");
	if (slots != 1u && depth == 1u && lane == 0 && drafts == 0)
		dropped_run(engine, descriptor, held, alone, again);
	test_serving_close();
	test_serving_set_function_model(false, 0);
}

/* Slot 0's command runs to its limit after the front end was told of room for slot 1's and before it submits it. */
static void ending_run(uint32_t depth, uint32_t lane, uint32_t drafts,
		       uint32_t growth)
{
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(SEVERAL_SLOTS, depth, TEST_SERVING_MOST_ROWS,
				drafts);
	test_serving_set_function_model(true, SHORT_PROMPT);
	test_serving_set_pool(GRANULE_BYTES,
			      ENDING_BUDGET_GRANULES * GRANULE_BYTES,
			      AHEAD_TOKENS);
	test_serving_set_pool_growth(growth);
	test_serving_set_lane(lane);
	expect(test_serving_open(CONTEXT_TOKENS, scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine over the pool");
	test_serving_set_lane(0);
	if (engine != NULL) {
		const struct generation_command_record ending = {
			.new_token_ids = prompt,
			.new_token_count = SHORT_PROMPT,
			.generated_token_limit = ENDING_LIMIT,
			.sampler_top_p = 1.0f,
			.request_tag = 1u
		};
		test_serving_hold_behind(ENDING_HELD_POSITION);
		expect(engine_submit(engine, &ending) == STATUS_OK &&
			       test_serving_steps_awaited(),
		       "slot 0's command runs, near its end");
		const uint32_t room = engine_command_room(engine, WHOLE_PROMPT,
							  GENERATED_LIMIT);
		expect(engine_session_room(engine, 1u, room + AHEAD_TOKENS) !=
				       ENGINE_ROOM_FITS &&
			       engine_session_room(engine, 1u, room) ==
				       ENGINE_ROOM_FITS,
		       "slot 1's command finds just the room it needs");
		test_serving_steps_released();
		expect(final_kind(engine, descriptor, 1u) ==
			       GENERATION_EVENT_FINISHED_AT_LIMIT,
		       "slot 0's command ends at its limit");
		expect(conversation_run(engine, descriptor, 1u, WHOLE_PROMPT,
					SECOND_REQUEST_TAG),
		       "slot 1's command is admitted and ends well");
		expect(test_serving_pool_holds(0) != 0 &&
			       test_serving_pool_peak() <=
				       ENDING_BUDGET_GRANULES,
		       "the pool holds both and never more than its budget");
		test_serving_close();
	}
	test_serving_set_pool_growth(0);
	test_serving_set_function_model(false, 0);
}

/* The tokens slot 0's command draws until it stops for HELD_MILLISECONDS or ends (ended_out). */
static uint32_t drawn_until_held(struct inference_engine *engine,
				 int descriptor, bool *ended_out)
{
	struct pollfd poll_entry = { descriptor, POLLIN, 0 };
	uint32_t drawn = 0;
	*ended_out = false;
	while (!*ended_out && poll(&poll_entry, 1, HELD_MILLISECONDS) == 1) {
		struct generation_event event = { 0 };
		bool is_available = false;
		if (engine_next_event(engine, &event, &is_available) !=
		    STATUS_OK)
			break;
		drawn += is_available ? 1u : 0u;
		*ended_out = is_available &&
			     event.event_kind != GENERATION_EVENT_TOKEN;
	}
	return drawn;
}

/* A command held because a load's room is reserved for another slot (its file is being opened) goes on once the front
 * end gives that room back, without any other call. */
static void unreserved_run(void)
{
	static uint32_t tokens[GROWING_PROMPT];
	static const uint32_t *const no_scripts[] = { script };
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	test_serving_set_engine(GROWING_SLOTS, 1, TEST_SERVING_MOST_ROWS, 0);
	test_serving_set_function_model(true, GROWING_PROMPT);
	test_serving_set_function_end(GROWN_TOKENS);
	test_serving_set_pool(GRANULE_BYTES,
			      GROWING_BUDGET_GRANULES * GRANULE_BYTES,
			      AHEAD_TOKENS);
	test_serving_set_pool_growth(GROWTH_TOKENS);
	expect(test_serving_open(CONTEXT_TOKENS, no_scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine with a growing reserve");
	if (engine == NULL)
		return;
	const uint32_t before =
		engine_session_reserved(engine, BUSY_SLOT, RESERVED_TOKENS);
	const struct generation_command_record command = {
		.new_token_ids = tokens,
		.new_token_count = GROWING_PROMPT,
		.generated_token_limit = CONTEXT_TOKENS - GROWING_PROMPT,
		.sampler_top_p = 1.0f,
		.request_tag = 1
	};
	expect(before == 0 && engine_submit(engine, &command) == STATUS_OK,
	       "a load's room reserved, and a command beside it");
	bool has_ended = false;
	const uint32_t drawn = drawn_until_held(engine, descriptor, &has_ended);
	expect(drawn != 0 && !has_ended, "the command waits for that room");
	engine_session_unreserved(engine, BUSY_SLOT, before);
	expect(final_kind(engine, descriptor, command.request_tag) ==
		       GENERATION_EVENT_FINISHED_AT_END_TOKEN,
	       "and goes on once it is given back");
	(void)printf("engine_pool_test: %s: %u tokens before it waited\n",
		     context_text, drawn);
	test_serving_close();
	test_serving_set_pool_growth(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_function_end(UINT32_MAX);
}

/* A lone command's rounds in up to DRAFT_ROUND_STEPS steps, the first draft of each wrong, so that the steps behind the
 * first are void: some are in flight when its reserve ends and slot 1, whose save hangs, holds the room it waits for.
 * The save ends once its disk answers, slot 1 is taken back, and the command goes on to its end. */
static void void_steps_run(void)
{
	static uint32_t tokens[GROWING_PROMPT];
	static const uint32_t *const no_scripts[] = { script };
	struct inference_engine *engine = NULL;
	int descriptor = -1;
	struct draft_policy_record rate;
	draft_policy_default(&rate);
	rate.depth_policy = DRAFT_DEPTH_RATE;
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++)
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS; position++)
			for (uint32_t bin = 0; bin < DRAFT_CONFIDENCE_BINS;
			     bin++)
				rate.acceptance[mode][position][bin] =
					DRAFT_PROBABILITY_SCALE >> 1u;
	test_serving_set_engine(SESSION_SLOTS, PIPELINE_DEPTH,
				TEST_SERVING_MOST_ROWS, TEST_MODEL_DRAFT_BLOCK);
	test_serving_set_device_draft(true, 0);
	test_serving_set_draft_policy(&rate, 0);
	test_serving_set_round_steps(DRAFT_ROUND_STEPS);
	test_serving_set_function_model(true, GROWING_PROMPT);
	test_serving_set_function_end(GROWN_TOKENS);
	test_serving_set_pool(GRANULE_BYTES,
			      VOID_STEPS_BUDGET_GRANULES * GRANULE_BYTES,
			      AHEAD_TOKENS);
	test_serving_set_pool_growth(GROWTH_TOKENS);
	expect(test_serving_open(CONTEXT_TOKENS, no_scripts, 1, &engine) ==
			       STATUS_OK &&
		       engine_event_descriptor(engine, &descriptor) ==
			       STATUS_OK,
	       "an engine with a growing reserve and a device draft");
	if (engine == NULL)
		return;
	const struct session_command made =
		snapshot_made(engine, descriptor, 1, LONG_PROMPT, SESSION_TAG);
	struct stat status = { 0 };
	expect(fstat(made.descriptor, &status) == 0, "slot 1's file");
	held_files[0].inode = status.st_ino;
	held_set(0, DISK_HANGS);
	const struct session_command save = { .descriptor = made.descriptor,
					      .session_slot = 1,
					      .token_count = LONG_PROMPT,
					      .operation = SESSION_SAVE,
					      .request_tag = SESSION_TAG + 1u };
	expect(engine_session(engine, &save) == STATUS_OK && hangs(),
	       "slot 1's save admitted, and its disk hangs");
	const struct generation_command_record command = {
		.new_token_ids = tokens,
		.new_token_count = GROWING_PROMPT,
		.generated_token_limit = CONTEXT_TOKENS - GROWING_PROMPT,
		.sampler_top_p = 1.0f,
		.request_tag = 1
	};
	expect(engine_submit(engine, &command) == STATUS_OK,
	       "a command beside it");
	bool has_ended = false;
	const uint32_t drawn = drawn_until_held(engine, descriptor, &has_ended);
	expect(drawn != 0 && !has_ended, "the command waits for slot 1's room");
	expect(test_serving_device_rounds() > drawn,
	       "its rounds had void steps");
	held_set(0, DISK_ANSWERS);
	expect(final_kind(engine, descriptor, save.request_tag) ==
		       GENERATION_EVENT_FINISHED_AT_LIMIT,
	       "the save ends once its disk answers");
	expect(engine_session_drop(engine, 1) == STATUS_OK,
	       "slot 1 taken back");
	expect(final_kind(engine, descriptor, command.request_tag) ==
		       GENERATION_EVENT_FINISHED_AT_END_TOKEN,
	       "and the command goes on");
	(void)printf("engine_pool_test: %s: %u tokens before it waited\n",
		     context_text, drawn);
	test_serving_close();
	expect(close(made.descriptor) == 0, "the memory file closes");
	test_serving_set_pool_growth(0);
	test_serving_set_function_model(false, 0);
	test_serving_set_function_end(UINT32_MAX);
	test_serving_set_round_steps(0);
	test_serving_set_draft_policy(NULL, 0);
	test_serving_set_device_draft(false, TEST_MODEL_DRAFT_BLOCK);
}

int main(void)
{
	static const uint32_t depths[] = { 1u, PIPELINE_DEPTH };
	static char text[CONTEXT_TEXT_BYTES];
	for (uint32_t index = 0; index < WHOLE_PROMPT; index++)
		prompt[index] = index * TOKEN_MULTIPLIER % BYTE_TOKENS;
	for (uint32_t index = 0; index < BUSY_TOKENS; index++)
		busy_script[index] = index + 1u;
	busy_script[BUSY_TOKENS] = TEST_SERVING_END_TOKEN;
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
	for (uint32_t depth = 1; depth <= PIPELINE_DEPTH;
	     depth += PIPELINE_DEPTH - 1u) {
		context_text = "a prompt beside another's image";
		picture_run(depth, false);
		context_text = "a load beside another's image";
		picture_run(depth, true);
		context_text = "an image the driver refuses";
		refused_picture_run(depth);
	}
	static const struct behind_case behind[] = {
		{ "a prompt behind a load that waits", 0, false, false, false },
		{ "a prompt behind a load into a slot taken back", 0, true,
		  false, false },
		{ "the same with a growing reserve", GROWTH_TOKENS, true, false,
		  false },
		{ "a long load behind a short one", 0, false, true, false },
		{ "a prompt behind a load that is cancelled", 0, false, false,
		  true }
	};
	for (uint32_t one = 0; one < sizeof(behind) / sizeof(*behind); one++)
		behind_a_file_run(&behind[one]);
	for (uint32_t dropped = 0; dropped <= 1u; dropped++) {
		context_text =
			dropped == 0 ?
				"loads into a slot that holds a session" :
				"loads into a slot just taken back";
		occupied_run(dropped != 0);
	}
	context_text = "a load that waits when a step fails";
	failed_run();
	context_text = "commands that wait when a step fails";
	failed_beside_waiting_run(0, false);
	context_text = "commands that wait when the decode lane's step fails";
	failed_beside_waiting_run(1, false);
	context_text = "commands that wait when the card hangs";
	failed_beside_waiting_run(0, true);
	context_text = "commands that wait when the decode lane's card hangs";
	failed_beside_waiting_run(1, true);
	context_text = "room reserved for a load and given back";
	unreserved_run();
	context_text = "void steps in flight as a reserve ends beside a save";
	void_steps_run();
	/* lane: the decode lane's steps beside a prompt's (0: no lane) */
	static const struct {
		uint32_t depth, lane;
	} queues[] = { { 1u, 0u },
		       { PIPELINE_DEPTH, 0u },
		       { PIPELINE_DEPTH, 1u } };
	for (uint32_t queue = 0; queue < sizeof(queues) / sizeof(*queues);
	     queue++)
		for (uint32_t later = 0; later < GROWTH_GRANULE_TOKENS;
		     later++) {
			const uint32_t position = GROWTH_FAULT_POSITION + later;
			(void)snprintf(
				text, sizeof(text),
				"growth behind a failure, depth %u%s, at %u",
				queues[queue].depth,
				queues[queue].lane != 0 ? " and a lane" : "",
				position);
			context_text = text;
			failed_beside_growth_run(queues[queue].depth,
						 queues[queue].lane, position);
		}
	for (uint32_t queue = 0; queue < sizeof(queues) / sizeof(*queues);
	     queue++)
		for (uint32_t drafts = 0; drafts <= GROWING_DRAFTS;
		     drafts += GROWING_DRAFTS)
			for (uint32_t what = GROWING_ALL; what < GROWING_CASES;
			     what++) {
#if !CHECKING_HOOKS_ENABLED
				if (what >= GROWING_NO_MEMORY)
					continue;
#endif
				static const char *const names[] = {
					[GROWING_ALL] = "all",
					[GROWING_CANCEL] = "a cancel",
					[GROWING_NO_MEMORY] = "no memory",
					[GROWING_NO_ROOM] =
						"no memory for the pages"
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
	for (uint32_t queue = 0; queue < sizeof(queues) / sizeof(*queues);
	     queue++) {
		(void)snprintf(text, sizeof(text),
			       "a cut behind a pause, depth %u%s",
			       queues[queue].depth,
			       queues[queue].lane != 0 ? " and a lane" : "");
		context_text = text;
		cut_behind_pause_run(queues[queue].depth, queues[queue].lane);
	}
	static const uint32_t resumed_prompts[] = { RESUMED_INSIDE,
						    RESUMED_WHOLE };
	for (uint32_t queue = 0; queue < sizeof(queues) / sizeof(*queues);
	     queue++)
		for (uint32_t flush = 0; flush <= RESUMED_FLUSH_TOKENS;
		     flush += RESUMED_FLUSH_TOKENS)
			for (uint32_t one = 0;
			     one <
			     sizeof(resumed_prompts) / sizeof(*resumed_prompts);
			     one++) {
				(void)snprintf(text, sizeof(text),
					       "back, depth %u%s%s, prompt %u",
					       queues[queue].depth,
					       queues[queue].lane != 0 ?
						       " and a lane" :
						       "",
					       flush != 0 ? ", host copy" : "",
					       resumed_prompts[one]);
				context_text = text;
				resumed_run(queues[queue].depth,
					    queues[queue].lane, flush,
					    resumed_prompts[one]);
			}
	context_text = "no memory for a session that comes back";
	unresumed_run();
	static const char *const told[] = { [TOLD_NOT_PAUSED] = "not paused",
					    [TOLD_NOT_BACK] = "not back",
					    [TOLD_ENGINE_FAILED] =
						    "engine failed" };
	for (uint32_t queue = 0; queue < sizeof(queues) / sizeof(*queues);
	     queue++)
		for (uint32_t what = CHECKING_HOOKS_ENABLED ? TOLD_NOT_PAUSED :
							      TOLD_NOT_BACK;
		     what < TOLD_CASES; what++)
			for (uint32_t slot = 0; slot < SEVERAL_SLOTS; slot++) {
				/* the older one has ended before the younger one comes back */
				if (what == TOLD_NOT_BACK &&
				    slot == RESUMED_OLDER)
					continue;
				(void)snprintf(
					text, sizeof(text),
					"a line, %s, depth %u%s, cancel %u",
					told[what], queues[queue].depth,
					queues[queue].lane != 0 ?
						" and a lane" :
						"",
					slot);
				context_text = text;
				told_run(queues[queue].depth,
					 queues[queue].lane,
					 (enum told_case)what, slot);
			}
	context_text = "no memory for a session, 1 slot";
	refused_run(1u, 1u, 0u, 0u);
	for (uint32_t queue = 0; queue < sizeof(queues) / sizeof(*queues);
	     queue++)
		for (uint32_t drafts = 0; drafts <= GROWING_DRAFTS;
		     drafts += GROWING_DRAFTS) {
			(void)snprintf(
				text, sizeof(text),
				"no memory for a session, depth %u%s, drafts %u",
				queues[queue].depth,
				queues[queue].lane != 0 ? " and a lane" : "",
				drafts);
			context_text = text;
			refused_run(SEVERAL_SLOTS, queues[queue].depth,
				    queues[queue].lane, drafts);
			for (uint32_t growth = 0; growth <= GROWTH_TOKENS;
			     growth += GROWTH_TOKENS) {
				(void)snprintf(
					text, sizeof(text),
					"an end before a submit, depth %u%s, drafts %u%s",
					queues[queue].depth,
					queues[queue].lane != 0 ?
						" and a lane" :
						"",
					drafts, growth != 0 ? ", growing" : "");
				context_text = text;
				ending_run(queues[queue].depth,
					   queues[queue].lane, drafts, growth);
			}
		}
	test_serving_set_pool(0, 0, 0);
	(void)printf("engine_pool_test: %u failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
