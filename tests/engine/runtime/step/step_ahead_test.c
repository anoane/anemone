/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* step_ahead_test: the n-gram rows of the chunk expected next, gathered while the step before it runs
 * (step_engram_ahead), against rows gathered here from the test's own history. Between the step that gathered ahead
 * and the one that follows, the test marks every row the staging holds: a marked row that reaches a card was kept, an
 * unmarked one gathered again. So a case says both that the bytes are right and which rows were taken as gathered:
 * the chunk as expected, one of fewer or more rows, a decode step in between, a prompt that arrives, a prompt that is
 * cancelled and its slot begun anew, expectations no table or session has.
 *
 * A card reads a staged row until the driver has waited for its upload, so here a thread of its own reads every row
 * that goes up, a while after the driver handed it over: a row written before that wait is another row there, and a
 * data race in the thread build. */
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common/hooks.h"
#include "engine/backend/fill_records.h"
#include "engine/library/prepare_checks.h"
#include "engine/program/program_attach.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_driver.h"
#include "support/engram_pack.h"
#include "support/host_memory_backend.h"
#include "support/step_model_numbers.h"

#define CARDS 4u
#define BOTH_TABLE_CARDS \
	2u /* the first cards read both tables, the others the first alone */
#define BOTH_TABLES ((1u << TEST_ENGRAM_PACK_TABLES) - 1u)
#define HEADS 2u
#define CAPACITY 8u
#define SESSIONS 2u
#define CONTEXT 64u
#define ARENA_BYTES 16384u
#define ENGRAM_OFFSET 2048u
#define RESULT_OFFSET 1024u
#define SESSION_OFFSET 1536u
#define TABLE_BYTES ((uint64_t)CAPACITY * HEADS * ENGRAM_ROW_BYTES)
#define TOKEN_IDS ((uint64_t)TEST_ENGRAM_PACK_TABLES * HEADS)
#define WAIT_NS 1000000000ull
#define READ_DELAY_NS \
	200000l /* a card reads a row so long after its upload began */
#define UPLOADS 64u /* handed over and not read yet, at most */
#define IDENTITY 0x5450345F53554D31ull
#define MARK 0x5au
#define MOST_STEPS 4u
#define STEP_RUNS 2u
#define LOOKBACK 2u
#define SHARES 1u /* the forms every case runs in, a bit each */
#define GATHERS_AHEAD 2u
#define FORMS 4u
#define EVERY_ROW ((1u << CAPACITY) - 1u)
#define TOKEN_STEP \
	7u /* prime to the vocabulary, so a session's neighbours differ */
#define SESSION_TOKEN_STEP 3u
#define RESTART_TOKEN_STEP 5u

/* a run of a session's rows; the tokens are token_of's */
struct run {
	uint32_t session, position, count, variant;
};
struct test_step {
	struct run runs[STEP_RUNS], expected;
	uint32_t cut_session,
		cut_to; /* before the step: the session goes back to cut_to tokens; CONTEXT: none */
};
struct test_case {
	const char *name;
	struct test_step steps[MOST_STEPS];
	uint32_t step_count,
		kept_rows; /* a bit a row of the last step that must have been kept */
};

static struct device_card *opened[CARDS];
static struct engram_record *engram;
static uint32_t history[SESSIONS][CONTEXT];
static uint32_t kept[CARDS],
	reached; /* a bit a row; the cards whose kernel saw the step */
/* The cards' reads of the staging: uploads in their order, by a thread of its own */
struct upload {
	uint32_t card;
	uint64_t ticket, byte_count;
	const void *source;
	unsigned char bytes[TABLE_BYTES]; /* as they were handed over */
};
static struct {
	pthread_t thread;
	pthread_mutex_t lock;
	pthread_cond_t changed;
	struct upload uploads[UPLOADS];
	uint64_t given, read; /* counts */
	bool ends, overwritten;
} reader = { .lock = PTHREAD_MUTEX_INITIALIZER,
	     .changed = PTHREAD_COND_INITIALIZER };
static int failures;

static void expect(bool condition, const char *name, const char *message)
{
	if (!condition) {
		(void)fprintf(stderr, "step_ahead_test: %s: %s\n", name,
			      message);
		failures++;
	}
}

static uint32_t token_of(const struct run *run, uint32_t row)
{
	return ((run->position + row) * TOKEN_STEP +
		run->session * SESSION_TOKEN_STEP +
		run->variant * RESTART_TOKEN_STEP) %
	       TEST_ENGRAM_PACK_VOCABULARY;
}

static uint32_t rows_of(const struct run *run, struct step_row_record *rows)
{
	for (uint32_t row = 0; row < run->count; row++)
		rows[row] = (struct step_row_record){
			(int32_t)(run->position + row),
			(int32_t)token_of(run, row), run->session,
			STEP_ROW_FRONT
		};
	return run->count;
}

/* The kernel of every card: its n-gram rows are those of the step's rows by the test's history, or those marked. */
static bool rows_are_right(const struct kernel_launch *launch, uint32_t card,
			   unsigned char *arena, uint64_t bytes, void *context)
{
	(void)launch;
	(void)bytes;
	(void)context;
	struct step_block step;
	memcpy(&step, arena, sizeof(step));
	kept[card] = 0;
	reached |= 1u << card;
	for (uint32_t row = 0; row < step.row_count; row++) {
		struct step_row_record own;
		memcpy(&own, arena + STEP_BLOCK_BYTES_VALUE + row * sizeof(own),
		       sizeof(own));
		const uint32_t position = (uint32_t)own.position,
			       older = position == 0 ? 0u : 1u;
		const uint32_t recent[LOOKBACK] = {
			older != 0 ? history[own.session_slot][position - 1u] :
				     history[own.session_slot][position],
			history[own.session_slot][position]
		};
		const uint8_t dead[LOOKBACK] = { 0 };
		uint64_t ids[TOKEN_IDS];
		if (engram_row_ids_entry(engram, recent, dead, older, ids) !=
		    STATUS_OK)
			return false;
		uint32_t marked = 0, tables = card < BOTH_TABLE_CARDS ?
						      TEST_ENGRAM_PACK_TABLES :
						      1u;
		for (uint32_t table = 0; table < tables; table++) {
			unsigned char wanted[HEADS * ENGRAM_ROW_BYTES],
				found[HEADS * ENGRAM_ROW_BYTES];
			if (engram_gather_entry(engram, table,
						&ids[(uint64_t)table * HEADS],
						HEADS, wanted) != STATUS_OK)
				return false;
			memcpy(found,
			       arena + ENGRAM_OFFSET + table * TABLE_BYTES +
				       row * sizeof(found),
			       sizeof(found));
			const bool is_marked = found[0] == (wanted[0] ^ MARK);
			found[0] ^= is_marked ? MARK : 0u;
			if (memcmp(found, wanted, sizeof(found)) != 0)
				return false;
			marked += is_marked ? 1u : 0u;
		}
		kept[card] |= marked == tables ? 1u << row : 0u;
	}
	return true;
}

static uint32_t index_of(const struct device_card *card)
{
	uint32_t index = 0;
	while (index < CARDS && opened[index] != card)
		index++;
	return index;
}

static void *uploads_read(void *unused)
{
	const struct timespec delay = { .tv_nsec = READ_DELAY_NS };
	(void)pthread_mutex_lock(&reader.lock);
	for (;;) {
		while (reader.read == reader.given && !reader.ends)
			(void)pthread_cond_wait(&reader.changed, &reader.lock);
		if (reader.read == reader.given)
			break;
		const struct upload *const upload =
			&reader.uploads[reader.read % UPLOADS];
		(void)pthread_mutex_unlock(&reader.lock);
		(void)nanosleep(&delay, NULL);
		const bool same = memcmp(upload->bytes, upload->source,
					 upload->byte_count) == 0;
		(void)pthread_mutex_lock(&reader.lock);
		reader.overwritten = reader.overwritten || !same;
		reader.read++;
		(void)pthread_cond_broadcast(&reader.changed);
	}
	(void)pthread_mutex_unlock(&reader.lock);
	return unused;
}

/* Waits until the card has read what was handed over up to ticket. */
static void uploads_wait(uint32_t card, uint64_t ticket)
{
	(void)pthread_mutex_lock(&reader.lock);
	for (uint64_t at = reader.read; at < reader.given; at++) {
		if (reader.uploads[at % UPLOADS].card != card ||
		    reader.uploads[at % UPLOADS].ticket > ticket)
			continue;
		while (reader.read <= at)
			(void)pthread_cond_wait(&reader.changed, &reader.lock);
	}
	(void)pthread_mutex_unlock(&reader.lock);
}

/* An n-gram row goes up: the card's memory has it at once, and the reader reads the staging a while after. */
MUST_CHECK static result_status
noting_upload(struct device_card *card, uint64_t arena_offset,
	      const void *source, uint64_t bytes, uint64_t *ticket_out)
{
	const uint32_t index = index_of(card);
	const result_status status = test_host_memory_backend.upload_begin(
		card, arena_offset, source, bytes, ticket_out);
	if (index >= CARDS || status != STATUS_OK ||
	    arena_offset < ENGRAM_OFFSET)
		return status;
	if (bytes > TABLE_BYTES)
		return STATUS_INVALID_ARGUMENT;
	(void)pthread_mutex_lock(&reader.lock);
	while (reader.given - reader.read == UPLOADS)
		(void)pthread_cond_wait(&reader.changed, &reader.lock);
	struct upload *const upload = &reader.uploads[reader.given % UPLOADS];
	upload->card = index;
	upload->ticket = *ticket_out;
	upload->byte_count = bytes;
	upload->source = source;
	memcpy(upload->bytes, source, bytes);
	reader.given++;
	(void)pthread_cond_broadcast(&reader.changed);
	(void)pthread_mutex_unlock(&reader.lock);
	return status;
}

MUST_CHECK static result_status
noting_upload_wait(struct device_card *card, uint64_t ticket, uint64_t limit)
{
	const result_status status =
		test_host_memory_backend.upload_wait(card, ticket, limit);
	if (status == STATUS_OK)
		uploads_wait(index_of(card), ticket);
	return status;
}

MUST_CHECK static result_status noting_launch_wait(struct device_card *card,
						   uint64_t limit)
{
	const result_status status =
		test_host_memory_backend.launch_wait(card, limit);
	uploads_wait(index_of(card), UINT64_MAX);
	return status;
}

/* Every n-gram row the staging holds, on the cards whose gathers are their own. */
static void staging_marked(struct step_driver *driver, bool shares)
{
	for (uint32_t card = 0; card < CARDS && driver != NULL; card++) {
		const uint32_t tables =
			card < BOTH_TABLE_CARDS ? TEST_ENGRAM_PACK_TABLES : 1u;
		const bool gathers = !shares || card == 0 ||
				     card == BOTH_TABLE_CARDS;
		for (uint64_t row = 0;
		     gathers && row < (uint64_t)tables * CAPACITY; row++)
			driver->staging[driver->engram_staging[card] +
					row * HEADS * ENGRAM_ROW_BYTES] ^= MARK;
	}
}

struct fixture {
	struct backend_operations backend;
	struct kernel_launch launches[CARDS];
	struct program_card_record areas[CARDS];
	struct segment_record segments[CARDS];
	struct execution_program program;
	const struct execution_program *programs[1];
	struct step_companion_pair group;
	struct step_companion_program companions;
	struct step_driver *driver;
};

static void fixture_open(struct fixture *fixture, bool attaches)
{
	*fixture = (struct fixture){ .backend = test_host_memory_backend,
				     .group = { 0, CARDS - 1u } };
	fixture->backend.upload_begin = noting_upload;
	fixture->backend.upload_wait = noting_upload_wait;
	fixture->backend.launch_wait = noting_launch_wait;
	memset((void *)opened, 0, sizeof(opened));
	memset(history, 0, sizeof(history));
	test_host_memory_backend_reset(CARDS, ARENA_BYTES);
	result_status status = test_host_memory_backend_set_stand_in(
		KERNEL_FILE_FILL, KERNEL_FILL_WORDS, rows_are_right, NULL);
	for (uint32_t card = 0; card < CARDS && status == STATUS_OK; card++) {
		uint32_t kernel = 0;
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		status = fixture->backend.card_open(card, ARENA_BYTES,
						    &opened[card]);
		if (status == STATUS_OK)
			status = fixture->backend.kernel_prepare(
				opened[card], KERNEL_FILE_FILL,
				KERNEL_FILL_WORDS, FILL_RECORD_BYTES, &kernel);
		const struct fill_record record = { 0 };
		prepare_launch_fill(&fixture->launches[card], kernel, 1, 1, 1,
				    0, &record, sizeof(record));
		const bool is_last = card + 1u == CARDS;
		fixture->areas[card] = (struct program_card_record){
			.launches = &fixture->launches[card],
			.launch_count = 1,
			.arena_byte_count = ARENA_BYTES,
			.step_offset = 0,
			.session_offset = is_last ? SESSION_OFFSET :
						    PROGRAM_NOWHERE,
			.result_offset = is_last ? RESULT_OFFSET :
						   PROGRAM_NOWHERE,
			.logits_offset = PROGRAM_NOWHERE,
			.round_offset = PROGRAM_NOWHERE,
			.streams_offset = PROGRAM_NOWHERE,
			.carried_pre_offset = PROGRAM_NOWHERE,
			.engram_rows_offset = ENGRAM_OFFSET,
			.engram_tables = card < BOTH_TABLE_CARDS ? BOTH_TABLES :
								   1u
		};
		fixture->segments[card] =
			(struct segment_record){ .card = card,
						 .launch_count = 1 };
	}
	fixture->program = (struct execution_program){
		.cards = fixture->areas,
		.segments = fixture->segments,
		.limits = { .context_token_limit = CONTEXT,
			    .row_capacity = CAPACITY,
			    .session_capacity = SESSIONS,
			    .state_width = STATE_WIDTH_16 },
		.card_count = CARDS,
		.segment_count = CARDS,
		.row_count = CAPACITY,
		.result_card = CARDS - 1u,
		.front_segment_count = CARDS,
		.draft_segment_first = CARDS
	};
	fixture->programs[0] = &fixture->program;
	fixture->companions =
		(struct step_companion_program){ .program = &fixture->program,
						 .pairs = &fixture->group,
						 .pair_count = 1,
						 .arithmetic_identity =
							 IDENTITY };
	if (status == STATUS_OK)
		status = step_driver_create(&fixture->backend, opened,
					    fixture->programs, 1, engram,
					    &test_step_model_numbers, WAIT_NS,
					    &fixture->driver);
	if (status == STATUS_OK && attaches)
		status = step_groups_attach(fixture->driver,
					    &fixture->companions, 1, CARDS);
	expect(status == STATUS_OK, "fixture", "the group's driver opens");
}

static void fixture_close(struct fixture *fixture)
{
	step_driver_destroy(fixture->driver);
	for (uint32_t card = 0; card < CARDS; card++) {
		if (opened[card] != NULL)
			fixture->backend.card_close(opened[card], WAIT_NS);
	}
}

/* One step: the test's history takes its rows first, as the kernels of the cards compare with them. */
static void step_run(struct fixture *fixture, const struct test_step *step,
		     const char *name)
{
	struct step_row_record rows[CAPACITY * STEP_RUNS],
		expected[CAPACITY * STEP_RUNS];
	struct step_row_result results[CAPACITY];
	uint32_t count = rows_of(&step->runs[0], rows);
	count += rows_of(&step->runs[1], rows + count);
	if (step->cut_session < SESSIONS)
		expect(step_history_truncate(fixture->driver, step->cut_session,
					     step->cut_to, false) == STATUS_OK,
		       name, "the cancelled session goes back");
	for (uint32_t row = 0; row < count; row++)
		history[rows[row].session_slot][rows[row].position] =
			(uint32_t)rows[row].token_id;
	const uint32_t expected_count = rows_of(&step->expected, expected);
	step_chunk_expected(fixture->driver, expected, expected_count);
	memset(expected, 0,
	       sizeof(expected)); /* the caller's again on return */
	reached = 0;
	expect(step_run_entry(fixture->driver, rows, count, results) ==
		       STATUS_OK,
	       name, "the step runs");
	expect(reached == (1u << CARDS) - 1u, name, "every card ran the step");
	(void)pthread_mutex_lock(&reader.lock);
	expect(!reader.overwritten, name,
	       "no row is overwritten before its upload has ended");
	(void)pthread_mutex_unlock(&reader.lock);
}

#define NO_CUT .cut_session = SESSIONS

static const struct test_case cases[] = {
	{ .name = "the chunk as expected",
	  .steps = { { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, 8, 8, 0 },
		       NO_CUT },
		     { .runs = { { 0, 8, 8, 0 } }, NO_CUT } },
	  .step_count = 2,
	  .kept_rows = EVERY_ROW },
	{ .name = "a chunk of fewer rows",
	  .steps = { { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, 8, 8, 0 },
		       NO_CUT },
		     { .runs = { { 0, 8, 4, 0 } }, NO_CUT } },
	  .step_count = 2,
	  .kept_rows = 0x0fu },
	{ .name = "a chunk of more rows",
	  .steps = { { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, 8, 3, 0 },
		       NO_CUT },
		     { .runs = { { 0, 8, 8, 0 } }, NO_CUT } },
	  .step_count = 2,
	  .kept_rows = 0x07u },
	{ .name = "a decode step before the chunk",
	  .steps = { { .runs = { { 1, 0, 8, 0 } }, NO_CUT },
		     { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, 8, 8, 0 },
		       NO_CUT },
		     { .runs = { { 1, 8, 2, 0 } }, NO_CUT },
		     { .runs = { { 0, 8, 8, 0 } }, NO_CUT } },
	  .step_count = 4,
	  .kept_rows = 0xfcu },
	{ .name = "a decode row in front of the chunk's",
	  .steps = { { .runs = { { 1, 0, 8, 0 } }, NO_CUT },
		     { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, 8, 8, 0 },
		       NO_CUT },
		     { .runs = { { 1, 8, 1, 0 }, { 0, 8, 7, 0 } }, NO_CUT } },
	  .step_count = 3,
	  .kept_rows = 0 },
	{ .name = "a prompt that arrives",
	  .steps = { { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, 8, 8, 0 },
		       NO_CUT },
		     { .runs = { { 1, 0, 8, 0 } }, NO_CUT } },
	  .step_count = 2,
	  .kept_rows = 0 },
	{ .name = "a prompt cancelled, its slot begun anew",
	  .steps = { { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, 8, 8, 0 },
		       NO_CUT },
		     { .runs = { { 0, 0, 8, 1 } },
		       .cut_session = 0,
		       .cut_to = 0 } },
	  .step_count = 2,
	  .kept_rows = 0 },
	{ .name = "a prompt cut back and read on with other tokens",
	  .steps = { { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, 8, 8, 0 },
		       NO_CUT },
		     { .runs = { { 0, 6, 8, 1 } },
		       .cut_session = 0,
		       .cut_to = 6 } },
	  .step_count = 2,
	  .kept_rows = 0 },
	{ .name = "nothing expected",
	  .steps = { { .runs = { { 0, 0, 8, 0 } }, NO_CUT },
		     { .runs = { { 0, 8, 8, 0 } }, NO_CUT } },
	  .step_count = 2,
	  .kept_rows = 0 },
	{ .name = "rows past the context expected",
	  .steps = { { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, CONTEXT - 2u, 8, 0 },
		       NO_CUT },
		     { .runs = { { 0, 8, 8, 0 } }, NO_CUT } },
	  .step_count = 2,
	  .kept_rows = 0 },
	{ .name = "a session no slot holds expected",
	  .steps = { { .runs = { { 0, 0, 8, 0 } },
		       .expected = { SESSIONS, 0, 8, 0 },
		       NO_CUT },
		     { .runs = { { 0, 8, 8, 0 } }, NO_CUT } },
	  .step_count = 2,
	  .kept_rows = 0 },
	{ .name = "more rows than a program has expected",
	  .steps = { { .runs = { { 0, 0, 8, 0 } },
		       .expected = { 0, 8, CAPACITY + 1u, 0 },
		       NO_CUT },
		     { .runs = { { 0, 8, 8, 0 } }, NO_CUT } },
	  .step_count = 2,
	  .kept_rows = 0 },
};

static void run_case(const struct test_case *test, bool shares, bool ahead)
{
	struct fixture fixture;
	fixture_open(&fixture, true);
	expect(!shares || step_engram_share(fixture.driver) == STATUS_OK,
	       test->name, "the cards share gathers");
	expect(!ahead || step_engram_ahead(fixture.driver) == STATUS_OK,
	       test->name, "the driver gathers ahead");
	for (uint32_t index = 0; index < test->step_count; index++) {
		/* marked behind the step that gathered ahead: the rows of a step in between are gathered over it */
		if ((index != 0 &&
		     test->steps[index - 1u].expected.count != 0) ||
		    (index + 1u == test->step_count && test->kept_rows == 0))
			staging_marked(fixture.driver, shares);
		step_run(&fixture, &test->steps[index], test->name);
	}
	/* two rows of other tokens can share a row of one small table, not of both */
	const uint32_t wanted = ahead ? test->kept_rows : 0u;
	for (uint32_t card = 0; card < CARDS; card++) {
		expect((kept[card] & wanted) == wanted, test->name,
		       "the rows as expected are kept");
		expect(card >= BOTH_TABLE_CARDS || kept[card] == wanted,
		       test->name, "every other row is gathered again");
	}
	fixture_close(&fixture);
}

/* Tokens no table knows: the expectation is dropped, and the step after it is as any other. */
static void token_refused(void)
{
	struct fixture fixture;
	fixture_open(&fixture, true);
	expect(step_engram_ahead(fixture.driver) == STATUS_OK, "a token",
	       "the driver gathers ahead");
	const struct step_row_record wrong[] = {
		{ 1, (int32_t)TEST_ENGRAM_PACK_VOCABULARY, 0, STEP_ROW_FRONT },
		{ 1, -1, 0, STEP_ROW_FRONT }
	};
	for (uint32_t index = 0; index < sizeof(wrong) / sizeof(wrong[0]);
	     index++) {
		const struct step_row_record row = { (int32_t)index,
						     (int32_t)index + 1, 0,
						     STEP_ROW_FRONT };
		struct step_row_result result;
		history[0][index] = index + 1u;
		step_chunk_expected(fixture.driver, &wrong[index], 1);
		expect(step_run_entry(fixture.driver, &row, 1, &result) ==
			       STATUS_OK,
		       "a token",
		       "a wrong expectation is no fault of the step");
	}
	fixture_close(&fixture);
}

static void refusals(void)
{
	struct fixture fixture;
	fixture_open(&fixture, false);
	expect(step_engram_ahead(NULL) == STATUS_INVALID_ARGUMENT, "refusals",
	       "no driver");
	expect(step_engram_ahead(fixture.driver) == STATUS_INVALID_ARGUMENT,
	       "refusals", "no group");
	step_chunk_expected(NULL, NULL, 1);
	step_chunk_expected(fixture.driver, NULL, 1);
	expect(step_groups_attach(fixture.driver, &fixture.companions, 1,
				  CARDS) == STATUS_OK,
	       "refusals", "the group attaches");
#if CHECKING_HOOKS_ENABLED
	expect(fault_arm("step_driver_memory", 1) &&
		       step_engram_ahead(fixture.driver) ==
			       STATUS_OUT_OF_MEMORY &&
		       fault_disarm() != 0,
	       "refusals", "no memory leaves the driver as it was");
#endif
	expect(step_engram_ahead(fixture.driver) == STATUS_OK, "refusals",
	       "once");
	expect(step_engram_ahead(fixture.driver) == STATUS_INVALID_ARGUMENT,
	       "refusals", "a repeat");
	step_chunk_expected(fixture.driver, NULL, 1);
	fixture_close(&fixture);
	fixture_open(&fixture, true);
	const struct test_step first = { .runs = { { 0, 0, CAPACITY, 0 } },
					 NO_CUT };
	step_run(&fixture, &first, "refusals");
	expect(step_engram_ahead(fixture.driver) == STATUS_INVALID_ARGUMENT,
	       "refusals", "behind the first step");
	fixture_close(&fixture);
}

int main(void)
{
	unsigned char *pack = NULL;
	expect(test_engram_pack_open_heads(HEADS, &pack, &engram) == STATUS_OK,
	       "fixture", "the tables open");
	const bool reads =
		pthread_create(&reader.thread, NULL, uploads_read, NULL) == 0;
	expect(reads, "fixture", "the cards' reader starts");
	for (uint32_t index = 0;
	     index < sizeof(cases) / sizeof(cases[0]) && failures == 0;
	     index++) {
		for (uint32_t form = 0; form < FORMS; form++)
			run_case(&cases[index], (form & SHARES) != 0,
				 (form & GATHERS_AHEAD) != 0);
	}
	if (failures == 0) {
		token_refused();
		refusals();
	}
	if (reads) {
		(void)pthread_mutex_lock(&reader.lock);
		reader.ends = true;
		(void)pthread_cond_broadcast(&reader.changed);
		(void)pthread_mutex_unlock(&reader.lock);
		(void)pthread_join(reader.thread, NULL);
	}
	engram_close(engram);
	free(pack);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
