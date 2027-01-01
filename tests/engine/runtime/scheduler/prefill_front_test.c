/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A stateful stand-in for an owner front. Observe the actual uploaded step and views
 * on four host cards, then compare every session byte and the draw with ordinary WIDE. */
#include <poll.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine/backend/fill_records.h"
#include "engine/library/prepare_checks.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/runtime/scheduler/scheduler_internal.h"
#include "engine/runtime/step/step.h"
#include "support/engram_pack.h"
#include "support/host_memory_backend.h"
#include "support/engine_model_numbers.h"
#include "support/step_model_numbers.h"

#define CARDS 4u
#define SLOTS 4u
#define CONTEXT (1u << 20u)
#define WIDTH 2048u
#define FRONT (WIDTH * CARDS)
#define HALF_FRONT (FRONT / SECOND)
#define STAGES 5u
#define LAST (STAGES - 1u)
#define SLAB LINEAR_MAXIMUM_ROWS
#define VIEWS (WIDTH / SLAB)
#define PROGRAMS 19u
#define LADDER_EXTRA (PROGRAM_THREE_QUARTER_ROWS / SECOND)
#define SEGMENTS (CARDS + 1u)
#define VIEW_OFFSET 40960u
#define VIEW_BYTES (STEP_BLOCK_BYTES_VALUE + SLAB * STEP_ROW_BYTES_VALUE)
#define SETTINGS 81920u
#define RESULT 86016u
#define STATE 131072u
#define TABLES (STATE + SLOTS * CONTEXT)
#define TABLE_MASK ((1u << TEST_ENGRAM_PACK_TABLES) - 1u)
#define WORK (TABLES + WIDTH * TEST_ENGRAM_PACK_TABLES * ENGRAM_ROW_BYTES)
#define SAVED (WORK + WIDTH)
#define PRIVATE_TABLES (SAVED + WIDTH)
#define TABLE_BYTES ((uint64_t)WIDTH * ENGRAM_ROW_BYTES)
#define ARENA (PRIVATE_TABLES + TEST_ENGRAM_PACK_TABLES * TABLE_BYTES)
#define VOCABULARY TEST_ENGRAM_PACK_VOCABULARY
#define END (VOCABULARY - 1u)
#define PRIME 29u
#define SECOND 2u
#define SHORT 8000u
#define LONG 60000u
#define LONG_LARGE_FRONTS 6u
#define OTHER 16000u
#define WRITES 32u
#define SERVE_SHARE 30u
#define ACTIVE_SHARE 40u
#define DECODE_SHARE 60u
static uint32_t share = SERVE_SHARE;
static bool extra_rung = true;
#define WAIT 30000000000ull
#define POLL_MS 30000
#define POLL_WINDOWS 4u
#define REQUIRE(condition)                                             \
	do {                                                           \
		if (!(condition)) {                                    \
			(void)fprintf(stderr, "%s:%d: %s\n", __FILE__, \
				      __LINE__, #condition);           \
			exit(1);                                       \
		}                                                      \
	} while (0)

enum test_case {
	ORDINARY,
	OWNERS,
	ARRIVAL,
	CANCEL,
	FAIL,
	CHANGE,
	CLOBBER,
	TOGETHER,
	PAIR,
	SHAPES,
	HALVES,
	EARLY_BASE,
	EARLY_ON,
	LATE_BASE,
	LATE_ON,
	LATE_SLOW
};

/* A deterministic one-flight clock. Charge one rank for a simultaneous launch.
 * Durations are test inputs, not observed card times. */
#define TICK 10000000ull
#define CHUNK_TICKS 36u
#define STAGE_TICKS 17u
#define SLOW_TICKS 41u
#define MANY_WRITES WIDTH
static _Atomic uint64_t ticks;
static _Atomic uint32_t completed_stages;
static uint64_t now(void)
{
	return atomic_load(&ticks);
}
static void advance(uint64_t amount)
{
	atomic_fetch_add(&ticks, amount * TICK);
}
static bool ordinary(enum test_case mode)
{
	return mode == ORDINARY || mode == EARLY_BASE || mode == LATE_BASE;
}

static struct {
	struct inference_engine *engine;
	struct engram_record *engram;
	unsigned char *pack;
	struct step_driver *driver;
	struct step_front_supply supply;
	uint64_t consumed;
	struct backend_operations operations;
	struct {
		const struct kernel_launch *launch;
		struct device_card *card;
	} graphs[PROGRAMS * SEGMENTS];
	uint32_t captured, replayed;
	struct device_card *cards[CARDS];
	const unsigned char *arena[CARDS];
	struct kernel_launch launch[CARDS], head, owned[CARDS];
	struct program_card_record areas[PROGRAMS][CARDS];
	struct execution_program programs[PROGRAMS];
	const struct execution_program *list[PROGRAMS];
	struct segment_record segments[SEGMENTS];
	struct step_view views[VIEWS];
	struct session_range ranges[CARDS];
	enum test_case mode;
	uint64_t last_sequence, launches;
	uint64_t last_draw[SLOTS], longest[SLOTS];
	uint32_t during[SLOTS];
	bool started, ended;
	uint32_t turns, refreshes, stage, draws, beside, foreign;
	uint32_t active, large[SLOTS], small[SLOTS], moved;
	bool destroyed, stale;
} test;
static uint32_t tokens[CONTEXT];
static uint32_t separate[SLOTS][CONTEXT];

static const uint32_t *input(uint32_t slot)
{
	return test.mode == TOGETHER ? separate[slot] : tokens;
}

static unsigned char expected[CARDS][CONTEXT];
#define MILLION (CONTEXT - 1u)
static const struct backend_operations *const backend =
	&test_host_memory_backend;

static MUST_CHECK result_status issue(uint32_t slot, uint32_t kept,
				      uint32_t end, uint32_t limit)
{
	const struct generation_command_record command = {
		.session_slot = slot,
		.request_tag = slot + 1u,
		.new_token_ids = input(slot) + kept,
		.kept_token_count = kept,
		.new_token_count = end - kept,
		.generated_token_limit = limit,
		.sampler_top_p = 1.0f
	};
	return engine_submit(test.engine, &command);
}

static void submit(uint32_t slot, uint32_t kept, uint32_t end, uint32_t limit)
{
	const result_status status = issue(slot, kept, end, limit);
	if (status != STATUS_OK)
		(void)fprintf(stderr,
			      "case %u slot %u kept %u end %u status %u\n",
			      (unsigned)test.mode, slot, kept, end,
			      (unsigned)status);
	REQUIRE(status == STATUS_OK);
}

static void writers(void)
{
	for (uint32_t slot = 1; slot <= SECOND; slot++)
		submit(slot, 0, 1, MANY_WRITES);
}

static void writer_drew(uint32_t slot)
{
	if (!slot) {
		test.ended = true;
		return;
	}
	if (!test.started &&
	    (test.mode == EARLY_BASE || test.mode == EARLY_ON)) {
		test.started = true;
		submit(SECOND, 0, 1, MANY_WRITES);
		submit(0, 0, LONG, 1);
	}
	const uint64_t t = now();
	if (test.last_draw[slot] && !test.ended) {
		const uint64_t gap = t - test.last_draw[slot];
		if (test.longest[slot] < gap)
			test.longest[slot] = gap;
		test.during[slot]++;
	}
	test.last_draw[slot] = t;
}

static bool halves(void)
{
	return test.mode == HALVES || test.mode == TOGETHER ||
	       test.mode == LATE_ON || test.mode == CLOBBER ||
	       test.mode == PAIR || test.mode == SHAPES;
}

static const unsigned char *state(uint32_t card, uint32_t slot)
{
	return test.arena[card] + STATE + slot * (size_t)CONTEXT;
}

/* Every row depends on all earlier ones, including those on other ranks. */
static void update(unsigned char *memory, uint32_t card,
		   struct step_row_record row)
{
	const uint32_t position = (uint32_t)row.position;
	unsigned char *const base =
		memory + STATE + row.session_slot * (size_t)CONTEXT;
	const unsigned prior = position ? base[position - 1u] : card;
	base[position] = (unsigned char)(prior * PRIME +
					 (uint32_t)row.token_id + position);
}

enum operation { BODY, DRAW, OWN };
static bool run(const struct kernel_launch *launch, uint32_t card,
		unsigned char *memory, uint64_t bytes, void *context)
{
	struct step_block step;
	struct fill_record operation;
	memcpy(&operation, launch->argument, sizeof(operation));
	memcpy(&step, memory, sizeof(step));
	REQUIRE(bytes == ARENA && context == &test && step.row_count &&
		step.row_count <= WIDTH);
	const struct step_result result = { step.sequence, step.row_count, 0 };
	if (!card && operation.value != DRAW)
		test.launches++;
	if (operation.value == DRAW)
		memcpy(memory + RESULT, &result, sizeof(result));
	if (!card && operation.value == BODY && test.mode >= EARLY_BASE) {
		if (!test.started && test.mode == LATE_BASE) {
			test.started = true;
			writers();
		}
		advance(step.row_count < STEP_WIDE_LEAST_ROWS ?
				1u :
				(step.row_count * CHUNK_TICKS + WIDTH - 1u) /
					WIDTH);
	}
	/* Both kinds of ordinary turns reuse the shared workspace. Only the
	 * private copy survives. Omit a restore in the planted failure. */
	if (operation.value == BODY)
		memset(memory + WORK, 0, WIDTH);
	if (operation.value == OWN) {
		unsigned char *const work = memory + WORK;
		const uint32_t part = test.stage;
		if (part && !(test.mode == CLOBBER && part == 1u))
			memcpy(work, memory + SAVED, WIDTH);
		for (uint32_t i = 0; i < WIDTH; i++) {
			struct step_row_record row;
			memcpy(&row,
			       memory + STEP_BLOCK_BYTES_VALUE +
				       i * sizeof(row),
			       sizeof(row));
			const uint32_t seed = 1u + ((uint32_t)row.token_id +
						    (uint32_t)row.position +
						    card + row.session_slot) %
							   PRIME;
			work[i] = (unsigned char)(part ? work[i] + 1u : seed);
			if (part == LAST && work[i] != seed + LAST)
				test.stale = true;
		}
		if (part != LAST) {
			memcpy(memory + SAVED, work, WIDTH);
			return true;
		}
	}
	const bool paired = operation.value == OWN && halves();
	const uint32_t span = paired ? WIDTH / SECOND : step.row_count;
	const uint32_t pieces =
		operation.value != OWN ? 1u : (test.active + span - 1u) / span;
	for (uint32_t piece = 0; piece < pieces; piece++) {
		const uint32_t owner = piece % CARDS;
		const unsigned char *const src =
			pieces == 1u ? memory :
				       test.arena[owner] +
					       (size_t)piece / CARDS * span *
						       STEP_ROW_BYTES_VALUE;
		for (uint32_t index = 0; index < span; index++) {
			if (operation.value == OWN &&
			    piece * span + index >= test.active)
				break;
			struct step_row_record row;
			memcpy(&row,
			       src + STEP_BLOCK_BYTES_VALUE +
				       index * sizeof(row),
			       sizeof(row));
			if (operation.value != DRAW) {
				if (card == 0 && !index &&
				    row.session_slot == SECOND && test.turns &&
				    test.turns < STAGES)
					test.foreign++;
				update(memory, card, row);
				if ((test.mode == CHANGE || test.stale) &&
				    operation.value == OWN && !index &&
				    owner == 1u)
					memory[STATE +
					       row.session_slot * CONTEXT +
					       (uint32_t)row.position] ^= 1u;
			} else {
				const unsigned value = state(
					card, row.session_slot)[row.position];
				const bool draws =
					(row.flags & STEP_ROW_LOGITS) != 0;
				const struct step_row_result out = {
					draws ? (int32_t)(value % END) :
						STEP_NO_TOKEN,
					draws ? (float)value : 0.0f
				};
				memcpy(memory + RESULT + STEP_RESULT_BYTES +
					       index * sizeof(out),
				       &out, sizeof(out));
				if (draws && test.mode >= EARLY_BASE)
					writer_drew(row.session_slot);
				if (draws && row.session_slot == 1u) {
					test.draws++;
					if (test.turns && test.turns < STAGES)
						test.beside++;
				}
			}
		}
	}
	return true;
}

static MUST_CHECK result_status stage(void *context, uint32_t first,
				      uint32_t slot, uint32_t part,
				      bool refresh, uint32_t count)
{
	const bool moved = count == STEP_FRONT_MOVED_ROWS;
	const uint32_t packed = moved ? HALF_FRONT : count;
	REQUIRE(context == &test && part == test.stage &&
		(packed == FRONT || (halves() && packed == HALF_FRONT)) &&
		(moved ? first == test.engine->cursors[slot].front_tail_end &&
				 (part || refresh) :
			 first % count == 0) &&
		slot < SLOTS && (!refresh || !part));
	if (!part) {
		test.active = count;
		if (moved)
			test.moved++;
		else if (count == FRONT)
			test.large[slot]++;
		else
			test.small[slot]++;
	}
	REQUIRE(count == test.active);
	const bool supplied = test.supply.request != NULL;
	const uint32_t table = part == LAST - 1u ? 1u : 0u;
	if (supplied && (!part || part == LAST - 1u)) {
		REQUIRE(test.supply.request(test.supply.context, table,
					    STEP_TABLE_CONSUME) == STATUS_OK);
		test.consumed++;
	}
	uint64_t sequence = 0;
	for (uint32_t card = 0; card < CARDS; card++) {
		const unsigned char *const memory =
			test_host_memory_backend_arena_of(test.cards[card]);
		struct step_block step;
		REQUIRE(memory != NULL);
		memcpy(&step, memory, sizeof(step));
		if (!card)
			sequence = step.sequence;
		REQUIRE(step.sequence == sequence &&
			sequence > test.last_sequence &&
			step.row_count == WIDTH && !step.flags);
		for (uint32_t index = 0; index < WIDTH; index++) {
			const uint32_t position =
				first +
				(halves() ? (index / (WIDTH / SECOND) *
					     HALF_FRONT) % packed +
						    card * (WIDTH / SECOND) +
						    index % (WIDTH / SECOND) :
					    card * WIDTH + index);
			if (test.engram && (!part || part == LAST - 1u)) {
				uint64_t ids[TEST_ENGRAM_PACK_TABLES];
				REQUIRE(engram_row_ids_entry(
						test.engram, tokens, NULL,
						position, ids) == STATUS_OK);
				for (uint32_t t = 0;
				     t < TEST_ENGRAM_PACK_TABLES; t++) {
					if (supplied && (t != table ||
					    (packed != FRONT &&
					     index >= WIDTH / SECOND)))
						continue;
					unsigned char entry[ENGRAM_ROW_BYTES];
					REQUIRE(engram_gather_entry(
							test.engram, t, ids + t,
							1, entry) == STATUS_OK);
					REQUIRE(!memcmp(
						memory + (supplied ? PRIVATE_TABLES :
								      TABLES) +
							((size_t)t * WIDTH +
							 index) *
								ENGRAM_ROW_BYTES,
						entry, sizeof(entry)));
				}
			}
			const struct step_row_record row = {
				(int32_t)position,
				(int32_t)input(slot)[position], slot,
				STEP_ROW_FRONT
			};
			const unsigned char *const view =
				memory + VIEW_OFFSET +
				(size_t)index / SLAB * VIEW_BYTES;
			const struct step_block header = { sequence, SLAB, 0 };
			REQUIRE(!memcmp(memory + STEP_BLOCK_BYTES_VALUE +
						index * sizeof(row),
					&row, sizeof(row)));
			REQUIRE(!memcmp(view, &header, sizeof(header)));
			REQUIRE(!memcmp(view + STEP_BLOCK_BYTES_VALUE +
						index % SLAB * sizeof(row),
					&row, sizeof(row)));
		}
	}
	/* Request a forecast only after the stage that used this table
	 * has returned. No second half is consumed on a short front. */
	if (supplied) {
		if (!part)
			REQUIRE(test.supply.request(test.supply.context, 1u,
						    STEP_TABLE_CURRENT) ==
				STATUS_OK);
		if (part == 1u || part == LAST)
			REQUIRE(test.supply.request(test.supply.context,
						    part == LAST ? 1u : 0u,
						    STEP_TABLE_NEXT) ==
				STATUS_OK);
	}
	if (part == SECOND && test.mode == FAIL)
		return STATUS_DEVICE_ERROR;
	for (uint32_t card = 0; card < CARDS; card++) {
		REQUIRE(backend->launch_run(test.cards[card], &test.owned[card],
					    1) == STATUS_OK);
		REQUIRE(backend->launch_wait(test.cards[card], WAIT) ==
			STATUS_OK);
	}
	REQUIRE(!test.stale || test.mode == CLOBBER);
	test.last_sequence = sequence;
	test.refreshes += refresh ? 1u : 0u;
	test.turns++;
	atomic_fetch_add_explicit(&completed_stages, 1u, memory_order_relaxed);
	test.stage = (part + 1u) % STAGES;
	if (test.mode == TOGETHER && test.turns == 1u)
		for (uint32_t other = 1; other < SLOTS; other++)
			submit(other, 0, MILLION, 1);
	if (test.mode >= LATE_ON) {
		if (!test.started) {
			test.started = true;
			writers();
		}
		advance(test.mode == LATE_SLOW && part == SECOND ? SLOW_TICKS :
								   STAGE_TICKS);
	}
	if (test.turns == 1u && test.mode == CLOBBER)
		submit(SECOND, 0, SHORT, 1);
	if (test.turns == 1u && test.mode == PAIR)
		submit(SECOND, 0, LONG, 1);
	if (test.turns == 1u && test.mode == ARRIVAL) {
		submit(1, 0, 1, WRITES);
		submit(SECOND, 0, OTHER, 1);
	}
	if (part == 1u && test.mode == CANCEL && !slot &&
	    first == SECOND * FRONT && !test.started) {
		test.started = true;
		submit(SECOND, FRONT, LONG, 1);
		REQUIRE(engine_cancel(test.engine, slot) == STATUS_OK);
		test.stage = 0;
	}
	return STATUS_OK;
}
static void destroy(void *context)
{
	REQUIRE(context == &test && !test.destroyed);
	test.destroyed = true;
}

/* The host backend has no graph table. Replay each immutable one-launch
 * segment through the same memory backend as an ordinary eager step. */
static MUST_CHECK result_status capture(struct device_card *card,
					const struct kernel_launch *launches,
					uint32_t count, uint32_t *graph)
{
	REQUIRE(count == 1u && test.captured < PROGRAMS * SEGMENTS);
	*graph = test.captured++;
	test.graphs[*graph].launch = launches;
	test.graphs[*graph].card = card;
	return STATUS_OK;
}

static MUST_CHECK result_status replay(struct device_card *card, uint32_t graph)
{
	REQUIRE(graph < test.captured && card == test.graphs[graph].card);
	test.replayed++;
	return backend->launch_run(card, test.graphs[graph].launch, 1u);
}

static void start(enum test_case mode)
{
	memset(&test, 0, sizeof(test));
	test.mode = mode;
	atomic_store(&ticks, TICK);
#if CHECKING_HOOKS_ENABLED
	if (mode >= EARLY_BASE)
		engine_clock_seam = now;
#endif
	if (mode == ARRIVAL || mode == HALVES || mode == SHAPES)
		REQUIRE(test_engram_pack_open(&test.pack, &test.engram) ==
			STATUS_OK);
	test_host_memory_backend_reset(CARDS, ARENA);
	for (uint32_t card = 0; card < CARDS; card++) {
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		REQUIRE(backend->card_open(card, ARENA, &test.cards[card]) ==
			STATUS_OK);
		test.arena[card] =
			test_host_memory_backend_arena_of(test.cards[card]);
		uint32_t kernel = 0;
		REQUIRE(test.arena[card] != NULL);
		REQUIRE(backend->kernel_prepare(
				test.cards[card], KERNEL_FILE_FILL,
				KERNEL_FILL_WORDS, FILL_RECORD_BYTES,
				&kernel) == STATUS_OK);
		struct fill_record record = { .value = BODY };
		prepare_launch_fill(&test.launch[card], kernel, 1, 1, 1, 0,
				    &record, sizeof(record));
		record.value = OWN;
		prepare_launch_fill(&test.owned[card], kernel, 1, 1, 1, 0,
				    &record, sizeof(record));
		test.segments[card] =
			(struct segment_record){ .card = card,
						 .launch_count = 1 };
		test.ranges[card] =
			(struct session_range){ STATE, CONTEXT, CONTEXT, 1,
						1,     card,	card };
		if (!card) {
			record.value = DRAW;
			prepare_launch_fill(&test.head, kernel, 1, 1, 1, 0,
					    &record, sizeof(record));
		}
	}
	REQUIRE(test_host_memory_backend_set_stand_in(KERNEL_FILE_FILL,
						      KERNEL_FILL_WORDS, run,
						      &test) == STATUS_OK);
	test.segments[CARDS] = (struct segment_record){
		.first_launch = 1, .launch_count = 1, .layer = SEGMENT_NO_LAYER
	};
	for (uint32_t index = 0; index < VIEWS; index++)
		test.views[index] =
			(struct step_view){ VIEW_OFFSET + index * VIEW_BYTES,
					    index * SLAB, SLAB };
#define SIZE_LADDER                                                   \
	WIDTH, LADDER_EXTRA, WIDTH / SECOND, TEST_EXACT_TAIL_FROM,    \
		TEST_EXACT_TAIL_MOST_ROWS, TEST_EXACT_TAIL_LONG_ROWS, \
		STEP_FULL_GRANULE_ROWS, TEST_EXACT_TAIL_ROWS,         \
		STEP_WIDE_LEAST_ROWS
	static const uint32_t sizes[PROGRAMS] = { SLAB, SIZE_LADDER,
						  SIZE_LADDER };
#undef SIZE_LADDER
	static struct kernel_launch first[SECOND];
	first[0] = test.launch[0];
	first[1] = test.head;
	uint32_t count = 0;
	for (uint32_t index = 0; index < PROGRAMS; index++) {
		if (!extra_rung && sizes[index] == LADDER_EXTRA)
			continue;
		const enum program_kind kind = index == 0 ? PROGRAM_BATCH :
					       index <= PROGRAMS / SECOND ?
							    PROGRAM_WIDE :
							    PROGRAM_FULL;
		const uint32_t segments = index ? CARDS : SEGMENTS;
		for (uint32_t card = 0; card < CARDS; card++)
			test.areas[index][card] = (struct program_card_record){
				.launches = card ? &test.launch[card] : first,
				.launch_count = (!card && !index) ? SECOND : 1u,
				.arena_byte_count = ARENA,
				.step_offset = 0,
				.session_offset = SETTINGS,
				.result_offset = RESULT,
				.logits_offset = PROGRAM_NOWHERE,
				.streams_offset = PROGRAM_NOWHERE,
				.carried_pre_offset = PROGRAM_NOWHERE,
				.engram_tables = test.engram ? TABLE_MASK : 0u,
				.engram_rows_offset =
					test.engram ? TABLES : PROGRAM_NOWHERE,
				.round_offset = PROGRAM_NOWHERE,
				.views = index ? test.views : NULL,
				.view_count = index ? sizes[index] / SLAB : 0u
			};
		test.programs[index] = (struct execution_program){
			.cards = test.areas[index],
			.segments = test.segments,
			.limits = { .context_token_limit = CONTEXT,
				    .row_capacity = WIDTH,
				    .session_capacity = SLOTS,
				    .state_width = STATE_WIDTH_16 },
			.card_count = CARDS,
			.segment_count = segments,
			.row_count = sizes[index],
			.kind = kind,
			.front_segment_count = CARDS,
			.draft_segment_first = segments,
			.cone_rows = TEST_CONE_ROWS,
			.session_ranges = test.ranges,
			.session_range_count = CARDS
		};
		test.list[count++] = &test.programs[index];
	}
	test.operations = *backend;
	test.operations.graph_capture = capture;
	test.operations.graph_run = replay;
	REQUIRE(step_driver_create(&test.operations, test.cards, test.list,
				   count, test.engram, &test_step_model_numbers,
				   WAIT, &test.driver) == STATUS_OK);
	if (mode == HALVES || mode == ARRIVAL) {
		const struct step_companion_pair range = { 0, CARDS - 1u };
		struct step_companion_program grouped[PROGRAMS];
		for (uint32_t i = 0; i < count; i++)
			grouped[i] = (struct step_companion_program){
				.program = test.list[i],
				.pairs = &range,
				.pair_count = 1u,
				.arithmetic_identity = 1u
			};
		REQUIRE(step_groups_attach(test.driver, grouped, count,
					   CARDS) == STATUS_OK);
		if (test.engram) {
			REQUIRE(step_engram_share(test.driver) == STATUS_OK);
			REQUIRE(step_engram_ahead(test.driver) == STATUS_OK);
		}
		REQUIRE(step_graphs_prepare(test.driver) == STATUS_OK &&
			!step_graph_full_cards(test.driver));
	}
	if (!ordinary(mode)) {
		struct step_front_program front = {
			.wide = test.list[1],
			.context = &test,
			.stages = STAGES,
			.table_stages = 1u | (1u << (LAST - 1u)),
			.run = stage,
			.destroy = destroy
		};
		front.interleaved_halves = halves();
		front.short_front = halves();
		front.moved_front = halves();
		if (mode == SHAPES) {
			front.supply = &test.supply;
			test.supply.table_bytes = TABLE_BYTES;
			for (uint32_t r = 0; r < CARDS; r++)
				test.supply.offset[r] = PRIVATE_TABLES;
			const uint32_t before =
				test_host_memory_backend_staging_block_count();
			test_host_memory_backend_fail_staging_allocation(1);
			REQUIRE(step_front_attach(test.driver, &front) ==
				STATUS_OUT_OF_MEMORY);
			/* The last card is one byte short after opening the
			 * other queues. The retry needs all queues back. */
			test.supply.offset[CARDS - 1u]++;
			REQUIRE(step_front_attach(test.driver, &front) ==
				STATUS_UNSUPPORTED);
			test.supply.offset[CARDS - 1u]--;
			REQUIRE(!test.supply.request &&
				!step_front_of(test.driver) &&
				test_host_memory_backend_staging_block_count() ==
					before);
		}
		REQUIRE(step_front_attach(test.driver, &front) == STATUS_OK);
		if (front.supply)
			REQUIRE(test.supply.request &&
				test.supply.context == test.driver);
		REQUIRE(step_front_attach(test.driver, &front) ==
			STATUS_INVALID_ARGUMENT);
	}
	REQUIRE(step_pipeline_start(test.driver, 1) == STATUS_OK);
	const struct engine_description_record description = {
		.session_slot_count = SLOTS,
		.context_token_limit = CONTEXT,
		.vocabulary_size = VOCABULARY,
		.end_token_id = END,
		.front_steps = 1,
		.wide_rows = WIDTH,
		.chunks_in_flight = 1,
		.prefill_margin = TEST_CONE_WINDOW_BEHIND,
		.prefill_first = mode >= EARLY_BASE || mode == PAIR,
		.prefill_tail_rows = TEST_EXACT_TAIL_MOST_ROWS,
		.prefill_order = mode == TOGETHER ? 0u :
				 mode >= EARLY_BASE || mode == PAIR ?
						    PREFILL_ORDER_SHORT_ROWS :
						    PREFILL_ORDER_SHORTEST,
		.prefill_shared_chunks = mode == TOGETHER ? 0u : 1u,
		.prefill_decode_rows = WIDTH / SECOND,
		.prefill_decode_rounds = 1,
		.prefill_decode_share = share,
		.prefill_cone_skip = 1
	};
	REQUIRE(engine_create(test.driver, &description,
			      &test_engine_model_numbers, SLAB,
			      &test.engine) == STATUS_OK);
}
static void finish(void)
{
	if (test.mode != FAIL) {
		struct engine_stats stats = { 0 };
		REQUIRE(engine_stats_tables(&stats, SLOTS) == STATUS_OK);
		REQUIRE(engine_stats_counters(test.engine, &stats) ==
			STATUS_OK);
		REQUIRE(stats.steps_landed == test.launches);
		if (test.mode == HALVES || test.mode == ARRIVAL)
			REQUIRE(test.replayed && test.captured);
		if (test.mode == HALVES && test.engram)
			REQUIRE(stats.prefill_tokens == LONG);
		engine_stats_tables_free(&stats);
	}
	engine_destroy(test.engine);
	if (test.supply.request) {
		REQUIRE(test.consumed);
		for (uint32_t card = 0; card < CARDS; card++) {
			const uint32_t feed = TEST_HOST_MEMORY_BACKEND_QUEUE(
				BACKEND_QUEUE_IMAGES, card);
			uint64_t set, followed, unset;
			test_host_memory_backend_marks(card, &set, &followed,
						       &unset);
			REQUIRE(followed == test.consumed && !unset);
			test_host_memory_backend_marks(feed, &set, &followed,
						       &unset);
			REQUIRE(set == test.consumed &&
				test_host_memory_backend_upload_count(feed) ==
					test.consumed);
		}
	}
	step_driver_destroy(test.driver);
	engram_close(test.engram);
	free(test.pack);
	for (uint32_t card = 0; card < CARDS; card++)
		REQUIRE(backend->card_close(test.cards[card], WAIT));
	REQUIRE(!test_host_memory_backend_staging_block_count());
	REQUIRE(test.destroyed == !ordinary(test.mode));
#if CHECKING_HOOKS_ENABLED
	engine_clock_seam = NULL;
#endif
}

static struct generation_event next(void)
{
	int fd = -1;
	REQUIRE(engine_event_descriptor(test.engine, &fd) == STATUS_OK);
	struct pollfd entry = { fd, POLLIN, 0 };
	/* A million-token prompt under the thread checker can take several
	 * windows before the first event. A quiet window still fails if the
	 * worker completed no stage. Bound even a worker repeating stages. */
	uint32_t prior = atomic_load_explicit(&completed_stages,
					      memory_order_relaxed);
	uint32_t windows = 0;
	for (;;) {
		const int ready = poll(&entry, 1, POLL_MS);
		if (ready == 0) {
			const uint32_t current = atomic_load_explicit(
				&completed_stages, memory_order_relaxed);
			windows++;
			REQUIRE(current != prior && windows < POLL_WINDOWS);
			prior = current;
			continue;
		}
		REQUIRE(ready == 1);
		bool available = false;
		struct generation_event event;
		REQUIRE(engine_next_event(test.engine, &event, &available) ==
			STATUS_OK);
		if (available)
			return event;
	}
}

static struct generation_event read_prompt(uint32_t slot, uint32_t kept,
					   uint32_t end)
{
	submit(slot, kept, end, 1);
	const struct generation_event token = next();
	REQUIRE(token.event_kind == GENERATION_EVENT_TOKEN &&
		token.request_tag == slot + 1u);
	REQUIRE(next().event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT);
	return token;
}

static bool same_event(const struct generation_event *a,
		       const struct generation_event *b)
{
	uint32_t logit_a, logit_b;
	memcpy(&logit_a, &a->logit, sizeof(logit_a));
	memcpy(&logit_b, &b->logit, sizeof(logit_b));
	return a->request_tag == b->request_tag &&
	       a->event_kind == b->event_kind && a->token_id == b->token_id &&
	       a->session_token_count == b->session_token_count &&
	       a->status == b->status && logit_a == logit_b;
}

static void snapshot(void)
{
	FILE *const stream = tmpfile();
	REQUIRE(stream != NULL);
	struct session_state saved = { 0 };
	REQUIRE(engine_session_state(test.engine, 0, &saved) == STATUS_OK);
	struct session_command command = { .descriptor = fileno(stream),
					   .token_count = LONG,
					   .operation = SESSION_SAVE,
					   .request_tag = 1 };
	REQUIRE(engine_session(test.engine, &command) == STATUS_OK);
	REQUIRE(next().event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT);
	REQUIRE(lseek(command.descriptor, 0, SEEK_SET) == 0);
	command.session_slot = 1;
	command.operation = SESSION_LOAD;
	command.token_ids = tokens;
	command.reach_count = saved.reach_count;
	command.decoder_from = saved.decoder_from;
	REQUIRE(engine_session(test.engine, &command) == STATUS_OK);
	REQUIRE(next().event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT);
	REQUIRE(fclose(stream) == 0);
	for (uint32_t card = 0; card < CARDS; card++)
		REQUIRE(!memcmp(state(card, 0), state(card, 1), LONG));
	struct generation_event a = read_prompt(0, LONG, LONG + OTHER),
				b = read_prompt(1, LONG, LONG + OTHER);
	a.request_tag = b.request_tag;
	REQUIRE(same_event(&a, &b));
}

static bool same_state(void)
{
	for (uint32_t card = 0; card < CARDS; card++)
		if (memcmp(expected[card], state(card, 0), LONG) != 0)
			return false;
	return true;
}

static void together(void)
{
	for (uint32_t slot = 0; slot < SLOTS; slot++)
		for (uint32_t i = 0; i < MILLION; i++)
			separate[slot][i] = (tokens[i] + slot) % END;
	start(TOGETHER);
	submit(0, 0, MILLION, 1);
	uint32_t drew = 0, ended = 0;
	while (ended != (1u << SLOTS) - 1u) {
		const struct generation_event event = next();
		REQUIRE(event.request_tag && event.request_tag <= SLOTS);
		const uint32_t bit = 1u << (event.request_tag - 1u);
		if (event.event_kind == GENERATION_EVENT_TOKEN) {
			REQUIRE(!(drew & bit));
			drew |= bit;
		} else {
			REQUIRE(event.event_kind ==
					GENERATION_EVENT_FINISHED_AT_LIMIT &&
				event.session_token_count == CONTEXT &&
				(drew & bit) && !(ended & bit));
			ended |= bit;
		}
	}
	for (uint32_t card = 0; card < CARDS; card++)
		for (uint32_t slot = 0; slot < SLOTS; slot++) {
			unsigned char value = (unsigned char)card;
			const unsigned char *const memory = state(card, slot);
			for (uint32_t i = 0; i < MILLION; i++) {
				value = (unsigned char)(value * PRIME +
							input(slot)[i] + i);
				REQUIRE(memory[i] == value);
			}
		}
	for (uint32_t slot = 0; slot < SLOTS; slot++)
		REQUIRE(test.large[slot] ==
			(MILLION - TEST_CONE_ROWS - TEST_KEPT_LAG) / FRONT);
	REQUIRE(!test.foreign && test.refreshes);
	finish();
}

struct wait_sample {
	uint64_t gaps[SECOND];
	uint32_t turns;
};
static struct wait_sample gap(enum test_case mode)
{
	start(mode);
	if (mode == EARLY_BASE || mode == EARLY_ON)
		submit(1, 0, 1, MANY_WRITES);
	else
		submit(0, 0, LONG, 1);
	for (uint32_t finals = 0; finals < SECOND + 1u;) {
		const struct generation_event event = next();
		if (event.event_kind != GENERATION_EVENT_TOKEN) {
			REQUIRE(event.event_kind ==
				GENERATION_EVENT_FINISHED_AT_LIMIT);
			finals++;
		}
	}
	REQUIRE(test.started && test.ended && test.draws == MANY_WRITES &&
		same_state());
	REQUIRE(test.turns == (mode >= LATE_ON ? STAGES : 0u));
	struct wait_sample sample = { 0 };
	for (uint32_t slot = 1; slot <= SECOND; slot++) {
		REQUIRE(test.during[slot] &&
			test.during[slot] < MANY_WRITES - 1u);
		sample.gaps[slot - 1u] = test.longest[slot];
		sample.turns += test.during[slot];
	}
	printf("stand-in clock case %u share %u longest writer gaps %llu and %llu ticks, %u intervals during prompt\n",
	       (unsigned)mode, share,
	       (unsigned long long)(sample.gaps[0] / TICK),
	       (unsigned long long)(sample.gaps[1] / TICK), sample.turns);
	finish();
	return sample;
}

static void shares(void)
{
	static const uint32_t choices[] = { 0, SERVE_SHARE, ACTIVE_SHARE,
					    DECODE_SHARE };
	uint32_t previous = 0;
	for (size_t i = 0; i < sizeof(choices) / sizeof(*choices); i++) {
		/* Only the checking build can inject a clock. Keep fixed rounds
		 * when the engine would price them by the host wall clock. */
		if (!CHECKING_HOOKS_ENABLED && choices[i])
			continue;
		share = choices[i];
		const struct wait_sample early = gap(EARLY_BASE),
					 late = gap(LATE_BASE);
		const struct wait_sample before = gap(EARLY_ON),
					 after = gap(LATE_ON);
		for (uint32_t slot = 0; slot < SECOND; slot++) {
			REQUIRE(before.gaps[slot] <= early.gaps[slot]);
			REQUIRE(after.gaps[slot] <= late.gaps[slot]);
		}
		REQUIRE(after.turns > previous && early.turns == before.turns);
		previous = after.turns;
		if (share == SERVE_SHARE || !CHECKING_HOOKS_ENABLED)
			REQUIRE(gap(LATE_SLOW).gaps[0] > late.gaps[0]);
	}
	share = SERVE_SHARE;
}

static void shapes(void)
{
	/* In the exact plan the reference front ends at 1811 for
	 * 8192 tokens. The final thin rows there cannot move. */
	static const struct {
		uint32_t end, large, small, moved;
	} cases[] = { { WIDTH, 0, 0, 0 },
		      { HALF_FRONT, 0, 0, 0 },
		      { SHORT, 0, 0, 1 },
		      { FRONT - 1u, 0, 0, 1 },
		      { FRONT, 0, 0, 1 },
		      { FRONT + 1u, 0, 0, 1 },
		      { FRONT + HALF_FRONT, 0, 1, 1 },
		      /* The preceding 4096 region still has a reference
		       * tail, so it cannot form an aligned owner front. */
		      { HALF_FRONT + TEST_CONE_ROWS + TEST_KEPT_LAG - 1u, 0,
			0, 1 },
		      { SECOND * FRONT, 1, 0, 1 },
		      { LONG, LONG_LARGE_FRONTS, 1, 1 },
		      /* Both parities on the last revolution of the ring. */
		      { MILLION - 1u, CONTEXT / FRONT - 1u, 0, 1 },
		      { MILLION, CONTEXT / FRONT - 1u, 0, 1 } };
	start(SHAPES);
	for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
		test.large[0] = test.small[0] = test.moved = 0;
		(void)read_prompt(0, 0, cases[i].end);
		printf("ladder %u length %u large %u small %u moved %u\n",
		       extra_rung ? LADDER_EXTRA : WIDTH / SECOND, cases[i].end,
		       test.large[0], test.small[0], test.moved);
		REQUIRE(test.large[0] == cases[i].large &&
			test.small[0] == cases[i].small &&
			test.moved == cases[i].moved);
		for (uint32_t card = 0; card < CARDS; card++)
			REQUIRE(!memcmp(expected[card], state(card, 0),
					cases[i].end));
	}
	finish();
}

int main(void)
{
	for (uint32_t index = 0; index < CONTEXT; index++)
		tokens[index] = (index * PRIME + 1u) % END;
	start(ORDINARY);
	const struct generation_event full = read_prompt(0, 0, MILLION);
	for (uint32_t card = 0; card < CARDS; card++)
		memcpy(expected[card], state(card, 0), MILLION);
	const struct generation_event reference = read_prompt(0, 0, LONG);
	for (uint32_t card = 0; card < CARDS; card++)
		memcpy(expected[card], state(card, 0), LONG);
	REQUIRE(!test.turns);
	finish();
	shapes();
	extra_rung = false;
	shapes();
	extra_rung = true;
	together();
	shares();
	start(OWNERS);
	const struct generation_event large = read_prompt(0, 0, MILLION);
	REQUIRE(same_event(&full, &large));
	for (uint32_t card = 0; card < CARDS; card++)
		REQUIRE(!memcmp(expected[card], state(card, 0), MILLION));
	REQUIRE(test.turns ==
		STAGES * ((MILLION - TEST_CONE_ROWS - TEST_KEPT_LAG) / FRONT));
	finish();
	start(OWNERS);
	const struct generation_event owned = read_prompt(0, 0, LONG);
	REQUIRE(same_event(&reference, &owned) && same_state());
	REQUIRE(test.turns ==
			STAGES * ((LONG - TEST_CONE_ROWS - TEST_KEPT_LAG) /
				  FRONT) &&
		test.refreshes == 1);
	const uint32_t before = test.turns;
	snapshot();
	REQUIRE(test.turns == before);
	(void)read_prompt(SECOND, 0, SHORT);
	REQUIRE(test.turns == before);
	(void)read_prompt(SECOND, 0, FRONT);
	(void)read_prompt(SECOND, FRONT, LONG);
	REQUIRE(test.turns > before && test.refreshes == SECOND);
	for (uint32_t card = 0; card < CARDS; card++)
		REQUIRE(!memcmp(expected[card], state(card, SECOND), LONG));
	finish();
	start(HALVES);
	const struct generation_event split = read_prompt(0, 0, LONG);
	REQUIRE(same_event(&reference, &split) && same_state() &&
		test.turns == before + SECOND * STAGES && test.small[0] == 1u &&
		test.moved == 1u);
	finish();
	start(PAIR);
	submit(0, 0, LONG, 1);
	for (uint32_t finals = 0; finals < SECOND;) {
		const struct generation_event event = next();
		if (event.event_kind == GENERATION_EVENT_TOKEN)
			continue;
		REQUIRE(event.event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT);
		finals++;
	}
	for (uint32_t slot = 0; slot <= SECOND; slot += SECOND) {
		printf("tied %u slot %u large %u small %u\n", LONG, slot,
		       test.large[slot], test.small[slot]);
		REQUIRE(test.large[slot] * STAGES == before &&
			test.small[slot] == 1u);
		for (uint32_t card = 0; card < CARDS; card++)
			REQUIRE(!memcmp(expected[card], state(card, slot),
					LONG));
	}
	finish();
	start(ARRIVAL);
	submit(0, 0, LONG, 1);
	for (uint32_t finals = 0; finals < SECOND + 1u;) {
		const struct generation_event event = next();
		if (event.event_kind != GENERATION_EVENT_TOKEN) {
			REQUIRE(event.event_kind ==
				GENERATION_EVENT_FINISHED_AT_LIMIT);
			finals++;
		}
	}
	REQUIRE(test.beside && test.foreign && test.draws == WRITES &&
		same_state());
	finish();
	start(CANCEL);
	(void)read_prompt(0, 0, FRONT);
	(void)read_prompt(SECOND, 0, FRONT);
	submit(0, FRONT, LONG, 1);
	const struct generation_event cancelled = next();
	REQUIRE(cancelled.event_kind == GENERATION_EVENT_CANCELLED &&
		!cancelled.session_token_count);
	struct session_state lost = { 0 };
	REQUIRE(engine_session_state(test.engine, 0, &lost) == STATUS_OK);
	REQUIRE(!lost.checkpoint_count && !lost.decoder_from &&
		!lost.reach_count && !lost.thin_count);
	REQUIRE(issue(0, FRONT, LONG, 1) == STATUS_INVALID_ARGUMENT);
	REQUIRE(next().event_kind == GENERATION_EVENT_TOKEN);
	REQUIRE(next().event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT);
	for (uint32_t card = 0; card < CARDS; card++)
		REQUIRE(!memcmp(expected[card], state(card, SECOND), LONG));
	(void)read_prompt(0, 0, LONG);
	REQUIRE(same_state());
	finish();
	start(CLOBBER);
	submit(0, 0, LONG, 1);
	for (uint32_t finals = 0; finals < SECOND;) {
		const struct generation_event event = next();
		if (event.event_kind == GENERATION_EVENT_TOKEN)
			continue;
		REQUIRE(event.event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT);
		finals++;
	}
	REQUIRE(test.foreign && test.stale && !same_state());
	finish();
	start(CHANGE);
	(void)read_prompt(0, 0, LONG);
	REQUIRE(!same_state());
	finish();
	start(FAIL);
	submit(0, 0, LONG, 1);
	const struct generation_event failed = next();
	REQUIRE(failed.event_kind == GENERATION_EVENT_FAILED &&
		!failed.session_token_count &&
		engine_failure(test.engine) == STATUS_DEVICE_ERROR);
	finish();
	puts("PASS staged fronts, ordinary bits, resume, snapshot, cancellation, arrivals, writer, "
	     "scratch overwrite, state fault and stage failure");
	return 0;
}
