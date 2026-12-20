/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* step_snapshot.c: a session's bytes in pieces between three cards and a caller: their places in the stream, mirrors,
 * more pieces than the session block holds, a caller and a card that fail, and the move without threads. */
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/backend/fill_records.h"
#include "engine/library/prepare_checks.h"
#include "engine/runtime/step/step.h"
#include "support/host_memory_backend.h"
#include "support/step_model_numbers.h"

#define CARDS 3u
#define SMALL_IDENTITIES 40u /* a piece each: more than the block's pieces */
#define MIRROR_STRIDE 4u /* every fourth identity is on a second card too */
#define COPIES_MOST 2u
#define RANGES_MOST (COPIES_MOST * SMALL_IDENTITIES + 1u)
#define SMALL_UNITS 8u
#define SMALL_UNIT_BYTES 1024ull
#define SMALL_BYTES (SMALL_UNITS * SMALL_UNIT_BYTES)
#define LARGE_UNITS 144u /* a token each: 9 MiB, three pieces */
#define LARGE_UNIT_BYTES 65536ull
#define LARGE_CARD 1u
#define SLOTS 2u
#define CONTEXT_TOKENS 160u
#define TOKENS 139u
#define SESSION_OFFSET 512u
#define RESULT_OFFSET 1024u
#define RANGES_OFFSET 4096u
#define ARENA_BYTES                                                     \
	(RANGES_OFFSET + (uint64_t)SLOTS * (RANGES_MOST * SMALL_BYTES + \
					    LARGE_UNITS * LARGE_UNIT_BYTES))
#define STREAM_BYTES                                \
	((uint64_t)SMALL_IDENTITIES * SMALL_BYTES + \
	 (uint64_t)TOKENS * LARGE_UNIT_BYTES)
#define WAIT_LIMIT 1000000000ull
#define VALUE_MULTIPLIER 31u
#define VALUE_SHIFT 9u
#define FAILING_OFFSET (SMALL_BYTES * 20u) /* a piece in the middle */
#define NO_OFFSET UINT64_MAX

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
						  (uint64_t)LARGE_UNITS *
							  LARGE_UNIT_BYTES,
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
	struct stream refused = stream_of(saved, true);
	refused.failing_offset = FAILING_OFFSET;
	expect(step_session_save(driver, 0, TOKENS, stream_moved, &refused) ==
		       STATUS_INPUT_OUTPUT_ERROR,
	       "a piece the caller refuses fails the save");
	round_trip(driver, cards, program, tokens, given, saved,
		   "after a failed save");
	refused = stream_of(given, false);
	refused.failing_offset = FAILING_OFFSET;
	expect(step_session_load(driver, 1, tokens, TOKENS, stream_moved,
				 &refused) == STATUS_INPUT_OUTPUT_ERROR,
	       "a piece the caller refuses fails the load");
	struct stream none = stream_of(saved, true);
	expect(step_session_save(driver, 1, 1, stream_moved, &none) ==
			       STATUS_INVALID_ARGUMENT &&
		       atomic_load(&none.moved) == 0,
	       "a failed load leaves its slot empty");
	round_trip(driver, cards, program, tokens, given, saved,
		   "after a failed load");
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

int main(void)
{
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
	expect(step_driver_create(&test_host_memory_backend, cards, &pointer, 1,
				  NULL, &test_step_model_numbers, WAIT_LIMIT,
				  &driver) == STATUS_OK,
	       "driver prepares");
	if (driver != NULL)
		test_moves(driver, cards, &program, given, saved);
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
