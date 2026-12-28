/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* step_snapshot.c: a session's bytes in pieces between three cards and a caller: their places in the stream, mirrors,
 * more pieces than a move's block holds, a caller and a card that fail, the move without threads, and callers that
 * do not return, of a save and of a load: the steps between a move's parts, its time limit, an end that waits for no
 * thread, the moves kept, and a pool's pages beside them. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common/hooks.h"
#include "engine/backend/fill_records.h"
#include "engine/library/prepare_checks.h"
#include "engine/runtime/step/step.h"
#include "support/host_memory_backend.h"
#include "support/step_model_numbers.h"
#include "support/step_session_moves.h"

#define CARDS 3u
#define SMALL_IDENTITIES 80u /* a piece each: more than a move's block holds */
#define MIRROR_STRIDE 4u /* every fourth identity is on a second card too */
#define COPIES_MOST 2u
#define RANGES_MOST (COPIES_MOST * SMALL_IDENTITIES + 1u)
#define SMALL_UNITS 8u
#define SMALL_UNIT_BYTES 1024ull
#define SMALL_BYTES (SMALL_UNITS * SMALL_UNIT_BYTES)
#define LARGE_UNITS 144u /* a token each: 9 MiB, three pieces */
#define LARGE_UNIT_BYTES 65536ull
#define LARGE_CARD 1u
#define LARGE_STRIDE PROGRAM_POOL_LEAST_GROWING_BYTES /* so a pool pages it */
#define SLOTS 2u
#define CONTEXT_TOKENS 160u
#define TOKENS 139u
#define SESSION_OFFSET 512u
#define RESULT_OFFSET 1024u
#define RANGES_OFFSET 4096u
#define ARENA_BYTES                                                     \
	(RANGES_OFFSET + (uint64_t)SLOTS * (RANGES_MOST * SMALL_BYTES + \
					    LARGE_STRIDE))
#define STREAM_BYTES                                \
	((uint64_t)SMALL_IDENTITIES * SMALL_BYTES + \
	 (uint64_t)TOKENS * LARGE_UNIT_BYTES)
#define WAIT_LIMIT 1000000000ull
#define VALUE_MULTIPLIER 31u
#define VALUE_SHIFT 9u
#define FAILING_OFFSET (SMALL_BYTES * 20u) /* a piece in the middle */
#define NO_OFFSET UINT64_MAX
#define HUNG_LIMIT_NS 100000000ull
#define HUNG_STAY_NS 10000000ull
#define HUNG_LEAST_VISITS 2u
#define HUNG_SECONDS_MOST 5.0
#define HUNG_END_SECONDS_MOST 0.15 /* no thread is waited for */
#define LEAVING_NANOSECONDS \
	250000000l /* a thread still about is then a hung one's */
#define BACK_ATTEMPTS 1000u
#define BACK_NANOSECONDS 1000000l
#define NANOSECONDS_A_SECOND 1e9
#define GRANULE_BYTES 2097152ull
#define POOL_BUDGET_BYTES (64ull * GRANULE_BYTES)
#define PAGE_STREAM_BYTES ((uint64_t)TOKENS * LARGE_UNIT_BYTES)

static int failures;

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)printf("FAILED: step snapshot: %s\n", message);
		failures++;
	}
}

struct stream {
	unsigned char *bytes;
	uint64_t failing_offset; /* the piece there is refused */
	_Atomic uint64_t moved;
	bool is_write;
};

static bool stream_moved(void *context, uint64_t byte_offset,
			 unsigned char *bytes, uint64_t byte_count)
{
	struct stream *const stream = context;
	if (byte_offset + byte_count > STREAM_BYTES ||
	    byte_offset == stream->failing_offset)
		return false;
	if (stream->is_write)
		memcpy(stream->bytes + byte_offset, bytes, byte_count);
	else
		memcpy(bytes, stream->bytes + byte_offset, byte_count);
	atomic_fetch_add(&stream->moved, byte_count);
	return true;
}

static struct stream stream_of(unsigned char *bytes, bool is_write)
{
	return (struct stream){ .bytes = bytes,
				.failing_offset = NO_OFFSET,
				.is_write = is_write };
}

/* Whether every range of a slot holds its identity's part of the stream. */
static bool slot_holds(struct device_card *const *cards,
		       const struct execution_program *program, uint32_t slot,
		       const unsigned char *stream)
{
	bool holds = true;
	uint64_t at = 0;
	for (uint32_t index = 0; index < program->session_range_count;
	     index++) {
		const struct session_range *const range =
			&program->session_ranges[index];
		const bool is_mirror = index != 0 &&
				       range[-1].identity == range->identity;
		const uint64_t bytes =
			range->unit_tokens != 0 ?
				(uint64_t)TOKENS * range->unit_bytes :
				range->unit_count * range->unit_bytes;
		at -= is_mirror ? bytes : 0;
		holds = holds && memcmp(test_host_memory_backend_arena_of(
						cards[range->card]) +
						range->offset +
						slot * range->session_stride,
					stream + at, bytes) == 0;
		at += bytes;
	}
	return holds && at == STREAM_BYTES;
}

/* Slot 0 loaded from the stream and saved again, slot 1 loaded from what was saved. */
static void round_trip(struct step_driver *driver,
		       struct device_card *const *cards,
		       const struct execution_program *program,
		       const uint32_t *tokens, unsigned char *given,
		       unsigned char *saved, const char *name)
{
	const int failures_before = failures;
	struct stream from = stream_of(given, false),
		      into = stream_of(saved, true),
		      again = stream_of(saved, false);
	memset(saved, 0, STREAM_BYTES);
	expect(step_session_load(driver, 0, tokens, TOKENS, stream_moved,
				 &from) == STATUS_OK &&
		       atomic_load(&from.moved) == STREAM_BYTES &&
		       slot_holds(cards, program, 0, given),
	       "a load puts each byte into every range of its identity");
	expect(step_session_bytes(driver, TOKENS) == STREAM_BYTES &&
		       step_session_save(driver, 0, TOKENS, stream_moved,
					 &into) == STATUS_OK &&
		       atomic_load(&into.moved) == STREAM_BYTES &&
		       memcmp(saved, given, STREAM_BYTES) == 0,
	       "a save gives every byte once, at its place");
	expect(step_session_load(driver, 1, tokens, TOKENS, stream_moved,
				 &again) == STATUS_OK &&
		       slot_holds(cards, program, 1, given) &&
		       slot_holds(cards, program, 0, given),
	       "another slot takes them, the first keeps its own");
	if (failures != failures_before)
		(void)printf("  %s\n", name);
}

static uint32_t ranges_made(struct session_range *ranges)
{
	uint64_t next[CARDS] = { RANGES_OFFSET, RANGES_OFFSET, RANGES_OFFSET };
	uint32_t count = 0;
	for (uint32_t identity = 0; identity < SMALL_IDENTITIES; identity++) {
		const uint32_t copies =
			identity % MIRROR_STRIDE == 0 ? COPIES_MOST : 1u;
		for (uint32_t copy = 0; copy < copies; copy++) {
			const uint32_t card = (identity + copy) % CARDS;
			ranges[count++] = (struct session_range){
				next[card],	  SMALL_BYTES, SMALL_UNITS,
				SMALL_UNIT_BYTES, 0,	       card,
				identity
			};
			next[card] += (uint64_t)SLOTS * SMALL_BYTES;
		}
	}
	ranges[count++] = (struct session_range){ next[LARGE_CARD],
						  LARGE_STRIDE,
						  LARGE_UNITS,
						  LARGE_UNIT_BYTES,
						  1,
						  LARGE_CARD,
						  SMALL_IDENTITIES };
	return count;
}

static void test_moves(struct step_driver *driver,
		       struct device_card *const *cards,
		       const struct execution_program *program,
		       unsigned char *given, unsigned char *saved)
{
	const uint32_t tokens[TOKENS] = { 0 };
	round_trip(driver, cards, program, tokens, given, saved,
		   "with the threads");
#if CHECKING_HOOKS_ENABLED
	for (uint32_t started = 0; started <= 1u; started++) {
		expect(fault_arm("snapshot_thread", started + 1u), "armed");
		round_trip(driver, cards, program, tokens, given, saved,
			   started == 0 ? "a load without threads" :
					  "a load with one thread");
		expect(fault_disarm() != 0, "the fault point was reached");
	}
#endif
}

/* A caller whose disk does not answer: its calls wait until it does, and move nothing then (a save's late bytes go to
 * a file of its own that nobody reads: server_folder.c). */
struct held_stream {
	struct stream stream;
	pthread_mutex_t lock;
	pthread_cond_t changed;
	uint32_t waiting, freed;
	bool answers;
	bool holds_free; /* its calls answer and its free waits, as a close that sends a whole file */
	bool fails; /* its first call answers false once another waits */
};
static struct held_stream held_streams[STEP_MOVES_HUNG_MOST + 1u];

static bool held_moved(void *context, uint64_t byte_offset,
		       unsigned char *bytes, uint64_t byte_count)
{
	struct held_stream *const held = context;
	(void)pthread_mutex_lock(&held->lock);
	const bool is_failing = held->fails && held->waiting == 0;
	held->waiting++;
	(void)pthread_cond_broadcast(&held->changed);
	const bool is_late = !held->answers && !held->holds_free;
	while (!held->answers && !held->holds_free &&
	       !(is_failing && held->waiting > 1u))
		(void)pthread_cond_wait(&held->changed, &held->lock);
	held->waiting--;
	(void)pthread_mutex_unlock(&held->lock);
	return !is_failing &&
	       (byte_count == 0 || is_late ||
		stream_moved(&held->stream, byte_offset, bytes, byte_count));
}

static void held_freed(void *context)
{
	struct held_stream *const held = context;
	(void)pthread_mutex_lock(&held->lock);
	held->waiting++;
	while (!held->answers && held->holds_free)
		(void)pthread_cond_wait(&held->changed, &held->lock);
	held->waiting--;
	held->freed++;
	(void)pthread_mutex_unlock(&held->lock);
}

static void held_begun(struct held_stream *held, unsigned char *bytes,
		       bool is_write)
{
	*held = (struct held_stream){ .stream = stream_of(bytes, is_write),
				      .lock = PTHREAD_MUTEX_INITIALIZER,
				      .changed = PTHREAD_COND_INITIALIZER };
}

static void held_answers(struct held_stream *held)
{
	(void)pthread_mutex_lock(&held->lock);
	held->answers = true;
	(void)pthread_cond_broadcast(&held->changed);
	bool is_waiting = held->waiting != 0;
	(void)pthread_mutex_unlock(&held->lock);
	const struct timespec look = { .tv_nsec = BACK_NANOSECONDS };
	for (uint32_t attempt = 0; attempt < BACK_ATTEMPTS && is_waiting;
	     attempt++) {
		(void)nanosleep(&look, NULL);
		(void)pthread_mutex_lock(&held->lock);
		is_waiting = held->waiting != 0;
		(void)pthread_mutex_unlock(&held->lock);
	}
	(void)nanosleep(&look, NULL);
}

static uint32_t held_count_freed(struct held_stream *held)
{
	(void)pthread_mutex_lock(&held->lock);
	const uint32_t freed = held->freed;
	(void)pthread_mutex_unlock(&held->lock);
	return freed;
}

/* Whether the context is given back, which the last thread of a move does after its end. */
static bool held_is_freed(struct held_stream *held)
{
	const struct timespec look = { .tv_nsec = BACK_NANOSECONDS };
	for (uint32_t attempt = 0;
	     attempt < BACK_ATTEMPTS && held_count_freed(held) == 0; attempt++)
		(void)nanosleep(&look, NULL);
	return held_count_freed(held) == 1u;
}

/* The first count held streams answer, and each context is back: a thread that comes to its call only now still moves
 * its piece, so the memory is the test's again behind that and not before. */
static void held_all_back(uint32_t count, const char *message)
{
	for (uint32_t index = 0; index < count; index++)
		held_answers(&held_streams[index]);
	for (uint32_t index = 0; index < count; index++)
		expect(held_is_freed(&held_streams[index]), message);
}

static double seconds_now(void)
{
	struct timespec now = { 0 };
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec / NANOSECONDS_A_SECOND;
}

static struct step_move_request held_request(struct held_stream *held,
					     const uint32_t *tokens,
					     uint32_t slot, bool is_load)
{
	return (struct step_move_request){ .move = held_moved,
					   .context = held,
					   .context_free = held_freed,
					   .token_ids = tokens,
					   .limit_ns = HUNG_LIMIT_NS,
					   .session_slot = slot,
					   .token_count = TOKENS,
					   .is_load = is_load };
}

/* A piece the caller refuses ends the move, whose other threads may still be in a call of theirs then (step.h): the
 * caller's memory is its own again once the last has given the context back. */
static void refused_move(struct step_driver *driver, struct held_stream *held,
			 unsigned char *bytes, struct step_move_request request)
{
	held_begun(held, bytes, !request.is_load);
	held->answers = true;
	held->stream.failing_offset = FAILING_OFFSET;
	request.limit_ns = TEST_MOVE_LIMIT_NS;
	expect(test_session_move(driver, &request) ==
			       STATUS_INPUT_OUTPUT_ERROR &&
		       held_is_freed(held),
	       request.is_load ? "a piece the caller refuses fails the load" :
				 "a piece the caller refuses fails the save");
}

static void test_refused(struct step_driver *driver,
			 struct device_card *const *cards,
			 const struct execution_program *program,
			 unsigned char *given, unsigned char *saved)
{
	const uint32_t tokens[TOKENS] = { 0 };
	struct held_stream *const held = &held_streams[0];
	refused_move(driver, held, saved, held_request(held, NULL, 0, false));
	round_trip(driver, cards, program, tokens, given, saved,
		   "after a failed save");
	refused_move(driver, held, given, held_request(held, tokens, 1, true));
	struct stream none = stream_of(saved, true);
	expect(step_session_save(driver, 1, 1, stream_moved, &none) ==
			       STATUS_INVALID_ARGUMENT &&
		       atomic_load(&none.moved) == 0,
	       "a failed load leaves its slot empty");
	round_trip(driver, cards, program, tokens, given, saved,
		   "after a failed load");
}

/* A move whose caller does not return, of held's calls (after the limit, or at once behind one that fails) or
 * (holds_free) of its context's free alone: each advance gives the driver back, and the end waits for no thread. */
static void hung_move(struct step_driver *driver, struct held_stream *held,
		      const struct step_move_request *request)
{
	const bool has_limit = !held->holds_free && !held->fails;
	struct step_move *move = NULL;
	uint32_t visits = 0;
	const double began = seconds_now();
	result_status status = step_session_move_begin(driver, request, &move);
	expect(status == STATUS_OK, "a move begins");
	if (status != STATUS_OK)
		return;
	do {
		status = step_session_move_advance(driver, move, HUNG_STAY_NS);
		visits++;
	} while (status == STATUS_BUSY_VALUE);
	expect(status == (held->holds_free ? STATUS_OK :
					     STATUS_INPUT_OUTPUT_ERROR) &&
		       (!has_limit || visits > HUNG_LEAST_VISITS),
	       "each advance gives the driver back until the move is over");
	const double ended = seconds_now();
	step_session_move_end(driver, move);
	const double now = seconds_now(), took = now - began;
	expect(now - ended < HUNG_END_SECONDS_MOST,
	       "the end of a move waits for no thread");
	expect(took < HUNG_SECONDS_MOST &&
		       (!has_limit ||
			took * NANOSECONDS_A_SECOND >= (double)HUNG_LIMIT_NS),
	       "in the limit's time");
	expect(held_count_freed(held) == 0,
	       "its context stays with the call that hangs");
}

/* Moves whose caller does not return: each advance gives the driver back, the move fails after its limit, its context
 * and threads stay until they are back, and no more than STEP_MOVES_HUNG_MOST are kept, among them the last one, which
 * went well and whose context's free does not return. Pages go beside them; a page out that fails leaves its slot
 * whole. */
static void test_hung(struct step_driver *driver,
		      struct device_card *const *cards,
		      const struct execution_program *program,
		      unsigned char *given, unsigned char *saved)
{
	const uint32_t tokens[TOKENS] = { 0 };
	const uint64_t granules[CARDS] = { GRANULE_BYTES, GRANULE_BYTES,
					   GRANULE_BYTES },
		       budgets[CARDS] = { POOL_BUDGET_BYTES, POOL_BUDGET_BYTES,
					  POOL_BUDGET_BYTES };
	expect(step_pool_attach(driver, granules, budgets, 0) == STATUS_OK,
	       "a pool attaches");
	round_trip(driver, cards, program, tokens, given, saved, "in a pool");
	for (uint32_t index = 0; index < STEP_MOVES_HUNG_MOST; index++) {
		struct held_stream *const held = &held_streams[index];
		held_begun(held, saved, true);
		held->holds_free = index == STEP_MOVES_HUNG_MOST - 1u;
		const struct step_move_request request =
			held_request(held, tokens, 0, false);
		hung_move(driver, held, &request);
	}
	const struct timespec leaving = { .tv_nsec = LEAVING_NANOSECONDS };
	(void)nanosleep(&leaving, NULL);
	struct held_stream *const third = &held_streams[STEP_MOVES_HUNG_MOST];
	held_begun(third, saved, true);
	struct step_move_request request =
		held_request(third, tokens, 0, false);
	struct step_move *refused = NULL;
	expect(step_session_move_begin(driver, &request, &refused) ==
			       STATUS_BUSY_VALUE &&
		       refused == NULL && held_count_freed(third) == 0,
	       "one more is refused at once, its context the caller's");
	/* a page out that hangs beside them */
	uint32_t held_tokens = 0;
	uint64_t moved = 0;
	expect(step_session_page(driver, &request, &held_tokens, &moved) ==
			       STATUS_INPUT_OUTPUT_ERROR &&
		       moved == 0 && step_pool_held(driver, 0) >= TOKENS &&
		       slot_holds(cards, program, 0, given),
	       "a page out without an answer leaves the slot whole");
	/* and one that does not */
	static struct held_stream pages;
	held_begun(&pages, saved, true);
	pages.answers = true;
	request = held_request(&pages, tokens, 0, false);
	request.limit_ns =
		TEST_MOVE_LIMIT_NS; /* a busy machine's, no hung call's */
	expect(step_session_page(driver, &request, &held_tokens, &moved) ==
			       STATUS_OK &&
		       moved == PAGE_STREAM_BYTES &&
		       step_pool_held(driver, 0) == 0 && held_is_freed(&pages),
	       "pages go out beside the hung moves");
	const struct session_range *const large =
		&program->session_ranges[program->session_range_count - 1u];
	void *nothing = NULL;
	uint64_t ticket = 0;
	expect(test_host_memory_backend.staging_allocate(large->session_stride,
							 &nothing) ==
			       STATUS_OK &&
		       memset(nothing, 0, large->session_stride) != NULL &&
		       test_host_memory_backend.upload_begin(
			       cards[LARGE_CARD], large->offset, nothing,
			       large->session_stride, &ticket) == STATUS_OK &&
		       test_host_memory_backend.upload_wait(
			       cards[LARGE_CARD], ticket, WAIT_LIMIT) ==
			       STATUS_OK,
	       "their memory holds nothing of them");
	expect(!slot_holds(cards, program, 0, given), "nor do the cards");
	test_host_memory_backend.staging_free(nothing);
	pages.stream.is_write = false;
	request.is_load = true;
	expect(step_session_page(driver, &request, &held_tokens, &moved) ==
			       STATUS_OK &&
		       slot_holds(cards, program, 0, given),
	       "and come back");
	held_all_back(STEP_MOVES_HUNG_MOST + 1u,
		      "each context is given back once");
	round_trip(driver, cards, program, tokens, given, saved,
		   "once the callers are back");
	/* a load ends as a save does: its slot is empty, and what its late calls write is still theirs. Then one whose
	 * disk says so in one call and not in the others. */
	for (uint32_t index = 0; index < STEP_MOVES_HUNG_MOST; index++) {
		struct held_stream *const load = &held_streams[index];
		held_begun(load, saved, false);
		load->fails = index != 0;
		request = held_request(load, tokens, 1, true);
		hung_move(driver, load, &request);
		struct stream none = stream_of(saved, true);
		expect(step_session_save(driver, 1, 1, stream_moved, &none) ==
				       STATUS_INVALID_ARGUMENT &&
			       atomic_load(&none.moved) == 0,
		       "a load given up leaves its slot empty");
	}
	held_all_back(STEP_MOVES_HUNG_MOST,
		      "each load's context is given back once");
	round_trip(driver, cards, program, tokens, given, saved,
		   "once the loads' callers are back");
}

/* A card that fails while a session of it is saved: the last thing its driver does. */
static void test_lost_card(struct step_driver *driver,
			   struct device_card *const *cards,
			   const struct execution_program *program,
			   unsigned char *given, unsigned char *saved)
{
	const uint32_t tokens[TOKENS] = { 0 };
	round_trip(driver, cards, program, tokens, given, saved,
		   "before the card fails");
	void *block = NULL;
	uint64_t ticket = 0;
	expect(test_host_memory_backend.staging_allocate(SMALL_BYTES, &block) ==
			       STATUS_OK &&
		       test_host_memory_backend.download_begin(
			       cards[LARGE_CARD], 0, block, SMALL_BYTES,
			       &ticket) == STATUS_OK &&
		       test_host_memory_backend.upload_wait(
			       cards[LARGE_CARD], ticket, WAIT_LIMIT) ==
			       STATUS_OK,
	       "the card's next ticket is known");
	test_host_memory_backend.staging_free(block);
	test_host_memory_backend_fail_upload(LARGE_CARD, ticket + CARDS);
	struct stream lost = stream_of(saved, true);
	expect(step_session_save(driver, 0, TOKENS, stream_moved, &lost) ==
			       STATUS_DEVICE_ERROR &&
		       atomic_load(&lost.moved) < STREAM_BYTES &&
		       step_session_save(driver, 0, TOKENS, stream_moved,
					 &lost) == STATUS_DEVICE_ERROR,
	       "a card that fails ends the save, and the driver with it");
}

/* The pool's memory is the test's arena all along. */
MUST_CHECK static result_status granule_held(struct device_card *card,
					     uint64_t first, uint64_t count)
{
	(void)card;
	(void)first;
	(void)count;
	return STATUS_OK;
}

MUST_CHECK static result_status granule_dropped(struct device_card *card,
						uint64_t first, uint64_t count,
						uint64_t wait_limit_nanoseconds)
{
	(void)wait_limit_nanoseconds;
	return granule_held(card, first, count);
}

int main(void)
{
	struct backend_operations pooled = test_host_memory_backend;
	pooled.arena_hold = granule_held;
	pooled.arena_drop = granule_dropped;
	static struct session_range ranges[RANGES_MOST];
	struct device_card *cards[CARDS] = { NULL };
	struct step_driver *driver = NULL;
	struct kernel_launch launches[CARDS];
	struct segment_record segments[CARDS];
	struct program_card_record areas[CARDS];
	const struct fill_record record = { 0 };
	unsigned char *const given = malloc(STREAM_BYTES),
			     *const saved = malloc(STREAM_BYTES);
	if (given == NULL || saved == NULL) {
		free(given);
		free(saved);
		return EXIT_FAILURE;
	}
	for (uint64_t at = 0; at < STREAM_BYTES; at++)
		given[at] = (unsigned char)(at * VALUE_MULTIPLIER +
					    (at >> VALUE_SHIFT));
	test_host_memory_backend_reset(CARDS, ARENA_BYTES);
	for (uint32_t card = 0; card < CARDS; card++) {
		uint32_t kernel = 0;
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		expect(test_host_memory_backend.card_open(
			       card, ARENA_BYTES, &cards[card]) == STATUS_OK &&
			       test_host_memory_backend.kernel_prepare(
				       cards[card], KERNEL_FILE_FILL,
				       KERNEL_FILL_WORDS, FILL_RECORD_BYTES,
				       &kernel) == STATUS_OK,
		       "card opens");
		prepare_launch_fill(&launches[card], kernel, 1, 1, 1, 0,
				    &record, sizeof(record));
		segments[card] =
			(struct segment_record){ .layer = SEGMENT_NO_LAYER,
						 .card = card,
						 .launch_count = 1 };
		areas[card] = (struct program_card_record){
			.launches = &launches[card],
			.arena_byte_count = ARENA_BYTES,
			.step_offset = 0,
			.session_offset = SESSION_OFFSET,
			.result_offset = RESULT_OFFSET,
			.logits_offset = PROGRAM_NOWHERE,
			.round_offset = PROGRAM_NOWHERE,
			.streams_offset = PROGRAM_NOWHERE,
			.carried_pre_offset = PROGRAM_NOWHERE,
			.engram_rows_offset = PROGRAM_NOWHERE,
			.launch_count = 1
		};
	}
	const struct execution_program program = {
		.cards = areas,
		.segments = segments,
		.limits = { .context_token_limit = CONTEXT_TOKENS,
			    .row_capacity = 1,
			    .session_capacity = SLOTS,
			    .state_width = STATE_WIDTH_16 },
		.card_count = CARDS,
		.segment_count = CARDS,
		.draft_segment_first = CARDS,
		.front_segment_count = CARDS,
		.result_card = CARDS - 1u,
		.row_count = 1,
		.session_ranges = ranges,
		.session_range_count = ranges_made(ranges)
	};
	const struct execution_program *const pointer = &program;
	expect(step_driver_create(&pooled, cards, &pointer, 1,
				  NULL, &test_step_model_numbers, WAIT_LIMIT,
				  &driver) == STATUS_OK,
	       "driver prepares");
	if (driver != NULL) {
		test_moves(driver, cards, &program, given, saved);
		test_refused(driver, cards, &program, given, saved);
		test_hung(driver, cards, &program, given, saved);
	}
	step_driver_destroy(driver);
	expect(test_host_memory_backend_staging_block_count() == 0,
	       "the session block goes with the driver");
	driver = NULL;
	expect(step_driver_create(&test_host_memory_backend, cards, &pointer, 1,
				  NULL, &test_step_model_numbers, WAIT_LIMIT,
				  &driver) == STATUS_OK,
	       "a second driver prepares");
	if (driver != NULL)
		test_lost_card(driver, cards, &program, given, saved);
	step_driver_destroy(driver);
	for (uint32_t card = 0; card < CARDS; card++)
		test_host_memory_backend.card_close(cards[card], WAIT_LIMIT);
	expect(test_host_memory_backend_staging_block_count() != 0,
	       "a failed card's driver keeps its blocks: work may still be in flight");
	free(given);
	free(saved);
	if (failures != 0)
		return EXIT_FAILURE;
	(void)puts("step_snapshot_test passed");
	return EXIT_SUCCESS;
}
