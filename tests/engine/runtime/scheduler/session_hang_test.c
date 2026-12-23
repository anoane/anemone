/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Sessions' files whose disk is slow or answers no read, write or close: the other sessions' tokens go on meanwhile,
 * the session's own command alone waits or fails, and what a hung call may still touch stays until it is back. */
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "support/held_files.h"
#include "support/serving_fixture.h"

#define CONTEXT_TOKENS 16384u
#define SESSION_SLOTS 4u
#define SAVED_SLOTS 3u /* slots 0 to 2 hold a session each, with a file each */
#define THIRD_SLOT 2u
#define OTHER_SLOT 3u
#define POOL_CONTEXT_TOKENS 512u /* the fixture pool's most */
#define SAVED_TOKENS 256u /* 16 MiB of the pool's range */
#define LARGE_CONTEXT_TOKENS 2560u
#define LARGE_TOKENS 2048u /* 128 MiB of it */
#define LARGE_BESIDE \
	1u /* tokens at least beside its file, whose end waits for a turn of its own */
#define OTHER_PROMPT 64u
#define OTHER_TOKENS 16000u
#define TOKEN_VALUES 251u
#define PROMPT_STEP 7u /* no two sessions' tokens are the same */
#define STEP_NANOSECONDS 500000ull
#define HELD_SECONDS 0.5
#define LEAST_BESIDE 200u /* of about a thousand steps in that time */
#define LEAST_TO_LIMIT 40u /* of about four hundred in SHORT_LIMIT_MS */
#define SESSION_TAG 7u /* and the slot */
#define OTHER_TAG 100u
#define POLL_MILLISECONDS 100
#define LONG_LIMIT_MS 60000u /* past any wait here */
#define SHORT_LIMIT_MS \
	200u /* a slow disk takes longer for a move, not for a call */
#define SENT_LIMIT_MS \
	1000u /* half of a large session's way over the network, twice that of all the pieces one sync can find */
#define PATIENCE_SECONDS 30.0
#define HALVES 2.0
#define AT_ONCE_SECONDS (SHORT_LIMIT_MS / MILLISECONDS_A_SECOND / HALVES)
#define POOL_GRANULE 2097152ull
#define POOL_BYTES (1024ull * POOL_GRANULE)
#define POOL_AHEAD 32u
#define NO_FILE (-1)
#define NANOSECONDS_A_SECOND 1e9
#define MILLISECONDS_A_SECOND 1e3
#define COMPARED_BYTES 65536u
#define LEFT_MICROSECONDS 100000u /* the threads a disk held are gone by then */
#define LOOK_MICROSECONDS 1000u

static int failures;
static uint32_t prompts[SAVED_SLOTS][CONTEXT_TOKENS];
static const uint32_t script[] = { TEST_SERVING_END_TOKEN };
static const uint32_t *const scripts[] = { script };

static int
	files[SAVED_SLOTS]; /* a session's each, held_files' of the same index */

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)printf("FAILED: session hang: %s\n", message);
		(void)fflush(stdout);
		failures++;
	}
}

static double seconds(void)
{
	struct timespec now = { 0 };
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec / NANOSECONDS_A_SECOND;
}

/* The next event before a time, or none */
static bool event_before(struct inference_engine *engine, double until,
			 struct generation_event *event)
{
	int descriptor = NO_FILE;
	if (engine_event_descriptor(engine, &descriptor) != STATUS_OK)
		return false;
	for (;;) {
		bool available = false;
		if (engine_next_event(engine, event, &available) != STATUS_OK)
			return false;
		if (available)
			return true;
		if (seconds() >= until)
			return false;
		struct pollfd polling = { descriptor, POLLIN, 0 };
		(void)poll(&polling, 1, POLL_MILLISECONDS);
	}
}

/* A command's final event within a time, and the other session's tokens until then */
static struct generation_event ended(struct inference_engine *engine,
				     uint32_t tag, double within,
				     uint32_t *beside_out)
{
	const double until = seconds() + within;
	struct generation_event event = { 0 };
	uint32_t beside = 0;
	while (event_before(engine, until, &event)) {
		if (event.request_tag == tag &&
		    event.event_kind != GENERATION_EVENT_TOKEN)
			break;
		beside += event.request_tag == OTHER_TAG ? 1u : 0u;
		event = (struct generation_event){
			.event_kind = GENERATION_EVENT_KIND_COUNT
		};
	}
	if (beside_out != NULL)
		*beside_out = beside;
	return event;
}

static bool ends_as(struct inference_engine *engine, uint32_t tag,
		    double within, enum generation_event_kind kind,
		    result_status status)
{
	const struct generation_event event = ended(engine, tag, within, NULL);
	return event.request_tag == tag && event.event_kind == kind &&
	       event.status == (uint32_t)status;
}

static bool is_through(struct inference_engine *engine, uint32_t slot)
{
	return ends_as(engine, SESSION_TAG + slot, PATIENCE_SECONDS,
		       GENERATION_EVENT_FINISHED_AT_LIMIT, STATUS_OK);
}

static uint32_t saved_tokens = SAVED_TOKENS; /* of each session */

MUST_CHECK static result_status session_moves(struct inference_engine *engine,
					      uint32_t slot, uint32_t operation)
{
	const bool is_load = operation == SESSION_LOAD;
	const struct session_command command = {
		.token_ids = is_load ? prompts[slot] : NULL,
		.descriptor = files[slot],
		.session_slot = slot,
		.token_count = saved_tokens,
		.operation = operation,
		.request_tag = SESSION_TAG + slot,
		.reach_count = is_load ? saved_tokens : 0,
	};
	expect(files[slot] >= 0 && lseek(files[slot], 0, SEEK_SET) == 0,
	       "the file from its start");
	return engine_session(engine, &command);
}

static void other_begins(struct inference_engine *engine)
{
	const struct generation_command_record other = {
		.new_token_ids = prompts[0],
		.session_slot = OTHER_SLOT,
		.new_token_count = OTHER_PROMPT,
		.generated_token_limit = OTHER_TOKENS,
		.sampler_top_p = 1.0f,
		.request_tag = OTHER_TAG
	};
	struct generation_event event = { 0 };
	test_serving_set_step_delay(STEP_NANOSECONDS);
	expect(engine_submit(engine, &other) == STATUS_OK &&
		       event_before(engine, seconds() + PATIENCE_SECONDS,
				    &event) &&
		       event.request_tag == OTHER_TAG,
	       "another session draws");
}

static void other_ends(struct inference_engine *engine)
{
	expect(engine_cancel(engine, OTHER_SLOT) == STATUS_OK &&
		       ends_as(engine, OTHER_TAG, PATIENCE_SECONDS,
			       GENERATION_EVENT_CANCELLED, STATUS_OK),
	       "the other session ends");
	test_serving_set_step_delay(0);
}

/* The slots' sessions read, each of its own tokens */
static struct inference_engine *engine_opened(uint32_t limit_ms, bool has_pool)
{
	const uint32_t pool_context = saved_tokens > POOL_CONTEXT_TOKENS ?
					      LARGE_CONTEXT_TOKENS :
					      POOL_CONTEXT_TOKENS;
	struct inference_engine *engine = NULL;
	test_serving_set_engine(SESSION_SLOTS, 1, TEST_SERVING_MOST_ROWS, 0);
	/* it repeats its prompt and so never draws the end */
	test_serving_set_function_model(true, OTHER_PROMPT);
	test_serving_set_file_limit(limit_ms);
	test_serving_set_pool(has_pool ? POOL_GRANULE : 0, POOL_BYTES,
			      POOL_AHEAD);
	expect(test_serving_open(has_pool ? pool_context : CONTEXT_TOKENS,
				 scripts, 1, &engine) == STATUS_OK,
	       "an engine opens");
	for (uint32_t slot = 0; slot < SAVED_SLOTS; slot++) {
		const struct generation_command_record read = {
			.new_token_ids = prompts[slot],
			.session_slot = slot,
			.new_token_count = saved_tokens,
			.sampler_top_p = 1.0f,
			.request_tag = SESSION_TAG + slot
		};
		expect(engine_submit(engine, &read) == STATUS_OK &&
			       is_through(engine, slot),
		       "a session's prompt read");
	}
	return engine;
}

static uint64_t file_digest(uint32_t file)
{
	static unsigned char bytes[COMPARED_BYTES];
	uint64_t digest = 0;
	off_t place = 0;
	for (ssize_t got = 1; got > 0; place += got) {
		got = pread(files[file], bytes, sizeof(bytes), place);
		for (ssize_t at = 0; at < got; at++)
			digest = digest * TOKEN_VALUES + bytes[at];
	}
	return digest;
}

/* The other session's tokens while a slot's file moves and its disk hangs; then the disk answers. A machine with other
 * work may be too slow for the count once, steps that wait for the disk are each time. */
static void test_beside(struct inference_engine *engine, uint32_t operation,
			enum disk_state disk, const char *name)
{
	other_begins(engine);
	held_set(0, disk);
	expect(session_moves(engine, 0, operation) == STATUS_OK, name);
	uint32_t beside = 0;
	struct generation_event none = { 0 };
	const double until = seconds() + PATIENCE_SECONDS;
	do
		none = ended(engine, SESSION_TAG, HELD_SECONDS, &beside);
	while (none.event_kind == GENERATION_EVENT_KIND_COUNT &&
	       beside < LEAST_BESIDE && seconds() < until);
	(void)printf("%s: %u calls wait, %u tokens beside it in %.1f s\n", name,
		     held_calls(0), beside, HELD_SECONDS);
	expect(none.event_kind == GENERATION_EVENT_KIND_COUNT &&
		       held_calls(0) != 0,
	       "it waits for its disk");
	expect(beside >= LEAST_BESIDE, "the other session's tokens go on");
	/* its slot takes nothing else; a client that leaves changes nothing */
	const struct generation_command_record more = {
		.new_token_ids = prompts[0],
		.new_token_count = 1,
		.sampler_top_p = 1.0f,
		.request_tag = OTHER_TAG + 1u
	};
	expect(engine_submit(engine, &more) == STATUS_BUSY_VALUE &&
		       session_moves(engine, 0, SESSION_SAVE) ==
			       STATUS_BUSY_VALUE &&
		       engine_cancel(engine, 0) == STATUS_OK,
	       "the slot is busy until the move ends");
	/* another session's file waits for it, then goes */
	expect(session_moves(engine, 1, SESSION_SAVE) == STATUS_OK,
	       "a second session's save is taken");
	held_set(0, DISK_ANSWERS);
	expect(is_through(engine, 0), "the move ends once the disk answers");
	expect(is_through(engine, 1), "the second one goes behind it");
	other_ends(engine);
}

/* Disks that never answer: each command fails alone, no more than two are kept, the rest fail at once. */
static void test_given_up(struct inference_engine *engine)
{
	const uint64_t saved = file_digest(0);
	other_begins(engine);
	held_set(0, DISK_HANGS);
	uint32_t beside = 0;
	expect(session_moves(engine, 0, SESSION_SAVE) == STATUS_OK, "a save");
	while (held_calls(0) == 0)
		(void)usleep(LOOK_MICROSECONDS);
	held_set(1, DISK_HANGS);
	expect(session_moves(engine, 1, SESSION_LOAD) == STATUS_OK,
	       "a load behind it, on the same disk");
	expect(session_moves(engine, THIRD_SLOT, SESSION_LOAD) == STATUS_OK &&
		       engine_cancel(engine, THIRD_SLOT) == STATUS_OK,
	       "another one, given up by its client");
	const struct generation_event save =
		ended(engine, SESSION_TAG, PATIENCE_SECONDS, &beside);
	expect(save.event_kind == GENERATION_EVENT_FAILED &&
		       save.status == STATUS_BUSY_VALUE &&
		       save.session_token_count == SAVED_TOKENS,
	       "a save whose disk never answers fails, its session stays");
	expect(beside >= LEAST_TO_LIMIT,
	       "the other session's tokens go on until it does");
	const double after = seconds();
	expect(ends_as(engine, SESSION_TAG + 1u, PATIENCE_SECONDS,
		       GENERATION_EVENT_CANCELLED, STATUS_OK) &&
		       held_calls(1) == 0,
	       "the load behind it never begins");
	/* ends_as passes over another's end: the files behind end in the order they came */
	expect(ends_as(engine, SESSION_TAG + THIRD_SLOT, PATIENCE_SECONDS,
		       GENERATION_EVENT_CANCELLED, STATUS_OK) &&
		       held_calls(THIRD_SLOT) == 0 &&
		       seconds() - after < AT_ONCE_SECONDS,
	       "nor does the other one: it waits for no limit of its own");
	held_set(1, DISK_ANSWERS);
	/* one hangs: another session's file is as good as ever, and so is the pages' memory */
	expect(session_moves(engine, 1, SESSION_LOAD) == STATUS_OK &&
		       is_through(engine, 1) &&
		       session_moves(engine, 1, SESSION_SAVE) == STATUS_OK &&
		       is_through(engine, 1),
	       "another file is loaded and saved beside the hung one");
	held_set(1, DISK_HANGS);
	expect(session_moves(engine, 1, SESSION_LOAD) == STATUS_OK, "a load");
	const struct generation_event load =
		ended(engine, SESSION_TAG + 1u, PATIENCE_SECONDS, NULL);
	expect(load.event_kind == GENERATION_EVENT_FAILED &&
		       load.status == STATUS_BUSY_VALUE &&
		       load.session_token_count == 0,
	       "a load whose disk never answers fails, its slot empty");
	const double began = seconds();
	expect(session_moves(engine, THIRD_SLOT, SESSION_LOAD) == STATUS_OK &&
		       ends_as(engine, SESSION_TAG + THIRD_SLOT,
			       PATIENCE_SECONDS, GENERATION_EVENT_FAILED,
			       STATUS_BUSY_VALUE) &&
		       seconds() - began < AT_ONCE_SECONDS,
	       "beside two hung moves a third fails at once");
	other_ends(engine);
	held_set(0, DISK_ANSWERS);
	held_set(1, DISK_ANSWERS);
	(void)usleep(LEFT_MICROSECONDS);
	expect(session_moves(engine, 0, SESSION_SAVE) == STATUS_OK &&
		       is_through(engine, 0) && file_digest(0) == saved,
	       "once they answer, the session that stayed is saved as before");
	expect(session_moves(engine, 1, SESSION_LOAD) == STATUS_OK &&
		       is_through(engine, 1),
	       "and the other one loads");
}

/* A folder that takes a file only at its close: a save is good once that has answered, and not before. One that does
 * not in the time limit, or that has no room, leaves the session in its slot, unsaved. */
static void test_late_close(struct inference_engine *engine)
{
	static const struct {
		enum disk_state disk;
		uint32_t status;
	} closes[] = { { DISK_HANGS_AT_CLOSE, STATUS_BUSY_VALUE },
		       { DISK_IS_FULL_AT_CLOSE, STATUS_INPUT_OUTPUT_ERROR } };
	const uint64_t saved = file_digest(0);
	for (uint32_t at = 0; at < sizeof(closes) / sizeof(*closes); at++) {
		other_begins(engine);
		held_set(0, closes[at].disk);
		expect(session_moves(engine, 0, SESSION_SAVE) == STATUS_OK,
		       "a save whose close comes late");
		const struct generation_event save =
			ended(engine, SESSION_TAG, PATIENCE_SECONDS, NULL);
		expect(save.event_kind == GENERATION_EVENT_FAILED &&
			       save.status == closes[at].status &&
			       save.session_token_count == SAVED_TOKENS &&
			       held_calls(0) == 1u,
		       "fails with its close, its session stays");
		held_set(0, DISK_ANSWERS);
		other_ends(engine);
		expect(session_moves(engine, 0, SESSION_SAVE) == STATUS_OK &&
			       is_through(engine, 0) && file_digest(0) == saved,
		       "and is saved once its folder answers");
	}
}

static void sessions_saved(struct inference_engine *engine)
{
	for (uint32_t slot = 0; slot < SAVED_SLOTS; slot++)
		expect(session_moves(engine, slot, SESSION_SAVE) == STATUS_OK &&
			       is_through(engine, slot),
		       "each session saved");
}

/* A disk that moves, but takes far longer than the time limit for the whole */
static void test_slow(struct inference_engine *engine)
{
	const uint64_t saved = file_digest(THIRD_SLOT);
	held_set(THIRD_SLOT, DISK_IS_SLOW);
	const double began = seconds();
	expect(session_moves(engine, THIRD_SLOT, SESSION_LOAD) == STATUS_OK &&
		       is_through(engine, THIRD_SLOT),
	       "a slow disk's session is loaded");
	const double loaded = seconds();
	expect(session_moves(engine, THIRD_SLOT, SESSION_SAVE) == STATUS_OK &&
		       is_through(engine, THIRD_SLOT),
	       "and saved");
	const double load = loaded - began, save = seconds() - loaded;
	(void)printf("a slow disk: %u calls, a load %.2f s, a save %.2f s\n",
		     held_calls(THIRD_SLOT), load, save);
	expect(load * MILLISECONDS_A_SECOND > SHORT_LIMIT_MS &&
		       save * MILLISECONDS_A_SECOND > SHORT_LIMIT_MS,
	       "each took longer than the limit");
	held_set(THIRD_SLOT, DISK_ANSWERS);
	expect(file_digest(THIRD_SLOT) == saved, "with the same bytes");
}

/* A good disk's file and the other session's steps take turns: tokens come between any two parts of it. */
static void test_turns(struct inference_engine *engine)
{
	expect(session_moves(engine, 0, SESSION_SAVE) == STATUS_OK &&
		       is_through(engine, 0),
	       "a large session saved alone");
	const uint64_t saved = file_digest(0);
	const uint32_t operations[] = { SESSION_SAVE, SESSION_LOAD,
					SESSION_SAVE };
	other_begins(engine);
	for (uint32_t at = 0; at < sizeof(operations) / sizeof(*operations);
	     at++) {
		struct generation_event event = { 0 };
		while (event_before(engine, 0, &event)) {
		} /* the tokens drawn before it */
		uint32_t beside = 0;
		expect(session_moves(engine, 0, operations[at]) == STATUS_OK,
		       "a large session's file");
		event = ended(engine, SESSION_TAG, PATIENCE_SECONDS, &beside);
		(void)printf("a large session's %s: %u tokens beside it\n",
			     operations[at] == SESSION_SAVE ? "save" : "load",
			     beside);
		expect(event.event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT &&
			       event.status == STATUS_OK,
		       "goes beside the other session");
		expect(beside >= LARGE_BESIDE,
		       "whose tokens come between its parts");
	}
	other_ends(engine);
	expect(file_digest(0) == saved, "with the same bytes");
}

/* A network folder that holds what is written until a sync or the close, and is longer on its way with the whole file
 * than the time limit: the save goes on piece by piece. */
static void test_sent_in_pieces(struct inference_engine *engine)
{
	expect(session_moves(engine, 0, SESSION_SAVE) == STATUS_OK &&
		       is_through(engine, 0),
	       "a large session saved on a disk");
	const uint64_t saved = file_digest(0);
	held_set(0, DISK_SENDS_AT_CLOSE);
	const double began = seconds();
	expect(session_moves(engine, 0, SESSION_SAVE) == STATUS_OK &&
		       is_through(engine, 0),
	       "a large session is saved over a slow network");
	const double took = seconds() - began;
	(void)printf("a large session's save over a slow network: %.2f s\n",
		     took);
	expect(took * MILLISECONDS_A_SECOND > SENT_LIMIT_MS,
	       "it took longer than the limit");
	held_set(0, DISK_ANSWERS);
	expect(file_digest(0) == saved, "with the same bytes");
}

/* The engine ends while a move hangs, in a process of its own: what the hung threads use is theirs to the end. */
static void test_ends_hung(void)
{
	const pid_t child = fork();
	if (child == 0) {
		struct inference_engine *const engine =
			engine_opened(LONG_LIMIT_MS, false);
		held_set(0, DISK_HANGS);
		expect(session_moves(engine, 0, SESSION_SAVE) == STATUS_OK,
		       "a save");
		while (held_calls(0) == 0)
			(void)usleep(LOOK_MICROSECONDS);
		const double began = seconds();
		test_serving_close();
		expect(seconds() - began < PATIENCE_SECONDS / HALVES,
		       "the engine's end waits for no hung disk");
		held_set(0, DISK_ANSWERS);
		(void)usleep(LEFT_MICROSECONDS);
		(void)fflush(stdout);
		_exit(failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
	}
	int status = 0;
	expect(child > 0 && waitpid(child, &status, 0) == child &&
		       WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS,
	       "an engine ends beside a hung move");
}

int main(void)
{
	for (uint32_t slot = 0; slot < SAVED_SLOTS; slot++) {
		char path[] = "/tmp/anemone_session_hang_XXXXXX";
		struct stat status = { 0 };
		files[slot] = mkstemp(path);
		expect(files[slot] >= 0 && unlink(path) == 0 &&
			       fstat(files[slot], &status) == 0,
		       "a file for a session");
		held_files[slot].inode = status.st_ino;
		for (uint32_t position = 0; position < CONTEXT_TOKENS;
		     position++)
			prompts[slot][position] =
				(position + slot * PROMPT_STEP) % TOKEN_VALUES;
	}
	test_ends_hung();
	struct inference_engine *engine = engine_opened(LONG_LIMIT_MS, false);
	test_beside(engine, SESSION_SAVE, DISK_HANGS,
		    "a save whose disk hangs");
	test_beside(engine, SESSION_LOAD, DISK_HANGS,
		    "a load whose disk hangs");
	test_beside(engine, SESSION_SAVE, DISK_HANGS_AT_CLOSE,
		    "a save whose file's close hangs");
	test_serving_close();
	engine = engine_opened(SHORT_LIMIT_MS, false);
	sessions_saved(engine);
	test_given_up(engine);
	test_late_close(engine);
	test_serving_close();
	engine = engine_opened(SHORT_LIMIT_MS, true);
	sessions_saved(engine);
	test_slow(engine);
	test_serving_close();
	saved_tokens = LARGE_TOKENS;
	engine = engine_opened(LONG_LIMIT_MS, true);
	test_turns(engine);
	test_serving_close();
	engine = engine_opened(SENT_LIMIT_MS, true);
	test_sent_in_pieces(engine);
	test_serving_close();
	for (uint32_t slot = 0; slot < SAVED_SLOTS; slot++)
		(void)close(files[slot]);
	(void)printf("session_hang_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
