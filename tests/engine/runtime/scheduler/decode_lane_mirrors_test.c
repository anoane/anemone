/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A decode lane (step.h's step_lane_attach) under a layout that visits a card twice, so that a prompt's front steps put
 * a hand-off off (step.h's mirrors), through the real engine and driver. The model, on two cards:
 *     S_FRONT  card 0: a session's chain of tokens         S_POOL card 1: writes the pool entry of every second row;
 *                                                           the front ends behind it
 *     S_TARGET card 0: reads its mirror of every pool entry the row sees        S_HEAD card 0: the draw
 * The pool's entries go to card 0 behind S_POOL: off in a front step, for card 0 runs the front before it and none of
 * it behind. A row that read a mirror without them would draw another token and logit. Programs of THIN_ROWS rows and,
 * for the prompts' chunks, wide and full ones of CHUNK_ROWS.
 *   - beside_run: a decoder beside a prompt, with a lane: each session's events are its run's alone without one.
 *   - dropped_prompt_run: the client of a prompt leaves while its front steps run (the chunk after its first ones waits
 *     on card 1 until the cancel is in, so the prompt never reaches its cone's step, which would bring the entries up);
 *     the next request of the slot keeps the tokens read and adds a few, so that its first step, a thin one, needs the
 *     entries put off: its events are a fresh session's over the same tokens.
 *   - landing_turns_run: without the engine, a step of each queue ended at every landing: they land by turns. */
#include <inttypes.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine/backend/fill_records.h"
#include "engine/library/prepare_checks.h"
#include "engine/program/step_records.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_driver.h"
#include "support/engine_model_numbers.h"
#include "support/host_memory_backend.h"
#include "support/step_model_numbers.h"

#define CARDS 2u
#define SESSIONS 2u
#define PROMPT_SLOT 0u
#define DECODER_SLOT 1u
#define CONTEXT 4096u
#define CHUNK_ROWS 512u
#define THIN_ROWS LINEAR_MAXIMUM_ROWS
#define PIPELINE_DEPTH 2u
#define POOL_RATIO 2u
#define STREAM_BYTES ((uint32_t)sizeof(uint64_t))
#define STEP_OFFSET 0u
#define SESSION_OFFSET 12288u
#define RESULT_OFFSET 12544u
#define VIEWS_OFFSET 16384u
#define STREAMS_OFFSET 32768u
#define LANE_AREAS /* what a step has of its own, the lane's behind the driver's; then the sessions' */ \
	(STREAMS_OFFSET + CHUNK_ROWS * STREAM_BYTES)
#define STATE_OFFSET ((size_t)2u * LANE_AREAS)
#define STATE_STRIDE ((uint64_t)CONTEXT * STREAM_BYTES)
#define POOL_OFFSET (STATE_OFFSET + SESSIONS * STATE_STRIDE)
#define POOL_STRIDE ((uint64_t)(CONTEXT / POOL_RATIO) * STREAM_BYTES)
#define ARENA_BYTES (POOL_OFFSET + SESSIONS * POOL_STRIDE)
#define VIEW_BYTES (STEP_BLOCK_BYTES_VALUE + THIN_ROWS * STEP_ROW_BYTES_VALUE)
#define VIEWS (CHUNK_ROWS / THIN_ROWS)
#define HAND_OFFS 3u
#define FRONT_SEGMENTS 2u /* S_FRONT, S_POOL */
#define VOCABULARY 257u
#define END_TOKEN (VOCABULARY - 1u)
#define PROMPT_TOKENS 3000u
#define PREFILL_MARGIN 127u
#define DECODER_TOKENS 5u
#define ADDED_TOKENS 3u /* of the request after the dropped one */
#define PROMPT_LIMIT 8u
#define DECODER_LIMIT 400u
#define WARM_TOKENS 8u
#define EVENTS (DECODER_LIMIT + 1u)
#define CHUNKS_BEFORE_THE_CLIENT_LEAVES 2u
#define PIPE_ENDS 2u /* pipe()'s: read, write */
#define MIX 6364136223846793005ull
#define LOGIT_MASK 0x007fffffu
#define LOGIT_BASE 0x3f800000u
#define WAIT_NS 1000000000ull
#define WAIT_MS 5000
#define LANDINGS 16u /* of both queues' */
#define REQUIRE(condition)                                             \
	do {                                                           \
		if (!(condition)) {                                    \
			(void)fprintf(stderr, "%s:%d: %s\n", __FILE__, \
				      __LINE__, #condition);           \
			exit(1);                                       \
		}                                                      \
	} while (0)

enum segment { S_FRONT, S_POOL, S_TARGET, S_HEAD, SEGMENTS };
enum program { P_THIN, P_WIDE, P_FULL, PROGRAMS };
enum taken { TAKEN_TOKEN, TAKEN_FINAL, TAKEN_WORD };

struct trace {
	struct generation_event events[EVENTS];
	uint32_t count;
};

/* The programs over one queue's areas: the driver's, or (the thin one alone) the lane's. */
struct queue_programs {
	struct device_card *cards[CARDS];
	struct kernel_launch launches[PROGRAMS][CARDS][SEGMENTS];
	struct segment_record segments[PROGRAMS][SEGMENTS];
	struct program_card_record program_cards[PROGRAMS][CARDS];
	struct hand_off_record hand_offs[HAND_OFFS];
	struct step_view views[VIEWS];
	struct execution_program programs[PROGRAMS];
	const struct execution_program *pointers[PROGRAMS];
};

struct segment_place {
	uint32_t card, first_launch;
};

struct fixture {
	struct queue_programs steps, lane;
	struct step_driver *driver;
	struct inference_engine *engine;
};

static const struct segment_place segment_places[SEGMENTS] = { { 0, 0 },
							       { 1, 0 },
							       { 0, 1 },
							       { 0, 2 } };
static uint32_t prompt[PROMPT_TOKENS + ADDED_TOKENS];
static _Atomic uint32_t front_chunks; /* that card 1 ran since the open */
/* The chunk after the first CHUNKS_BEFORE_THE_CLIENT_LEAVES waits on card 1 for the cancel: a word through held to the
 * client, and one back through freed once it has left. */
static _Atomic bool holds_a_chunk;
static int held[PIPE_ENDS], freed[PIPE_ENDS];

static uint64_t word_at(const unsigned char *bytes)
{
	uint64_t value = 0;
	memcpy(&value, bytes, sizeof(value));
	return value;
}

/* One row of a segment: its stream after it, the sessions' state and pool entries written on the way. */
static uint64_t row_run(uint32_t segment, unsigned char *memory,
			const struct step_row_record *row, uint64_t stream)
{
	const uint64_t position = (uint64_t)row->position;
	unsigned char *const state = memory + STATE_OFFSET +
				     row->session_slot * STATE_STRIDE +
				     position * STREAM_BYTES;
	unsigned char *const pool =
		memory + POOL_OFFSET + row->session_slot * POOL_STRIDE;
	const uint64_t entries = (position + 1u) / POOL_RATIO;
	const uint64_t token = (uint32_t)row->token_id;
	uint64_t value = stream * MIX + segment;
	if (segment == S_FRONT) {
		const uint64_t before =
			position != 0 ? word_at(state - STREAM_BYTES) : 0;
		value = (before ^ token) * MIX + position;
		memcpy(state, &value, sizeof(value));
	} else if (segment == S_POOL && (position + 1u) % POOL_RATIO == 0) {
		memcpy(pool + (entries - 1u) * STREAM_BYTES, &value,
		       sizeof(value));
	} else if (segment == S_TARGET) {
		for (uint64_t entry = 0; entry < entries; entry++)
			value = (value ^ word_at(pool + entry * STREAM_BYTES)) *
				MIX;
	}
	return value;
}

static bool model_run(const struct kernel_launch *launch, uint32_t queue,
		      unsigned char *memory, uint64_t bytes, void *context)
{
	struct step_block block;
	struct fill_record record;
	unsigned char *const areas =
		memory + (queue >= BACKEND_MAXIMUM_CARDS ? LANE_AREAS : 0u);
	(void)context;
	char word = 0;
	memcpy(&record, launch->argument, sizeof(record));
	memcpy(&block, areas + STEP_OFFSET, sizeof(block));
	if (bytes != ARENA_BYTES || block.row_count == 0 ||
	    block.row_count > CHUNK_ROWS)
		return false;
	if (record.value == S_POOL && launch->grid[0] == CHUNK_ROWS &&
	    atomic_load(&front_chunks) == CHUNKS_BEFORE_THE_CLIENT_LEAVES &&
	    atomic_exchange(&holds_a_chunk, false))
		REQUIRE(write(held[1], &word, 1) == 1 &&
			read(freed[0], &word, 1) == 1);
	const struct step_result header = { block.sequence, block.row_count,
					    0 };
	if (record.value == S_HEAD)
		memcpy(areas + RESULT_OFFSET, &header, sizeof(header));
	for (uint32_t row = 0; row < block.row_count; row++) {
		struct step_row_record own;
		unsigned char *const stream =
			areas + STREAMS_OFFSET + (uint64_t)row * STREAM_BYTES;
		memcpy(&own,
		       areas + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (uint64_t)row * STEP_ROW_BYTES_VALUE,
		       sizeof(own));
		if (own.session_slot >= SESSIONS || own.position < 0 ||
		    (uint32_t)own.position >= CONTEXT)
			return false;
		const uint64_t value =
			row_run(record.value, memory, &own, word_at(stream));
		memcpy(stream, &value, sizeof(value));
		if (record.value != S_HEAD)
			continue;
		const bool draws = (own.flags & STEP_ROW_LOGITS) != 0;
		const uint32_t bits = LOGIT_BASE |
				      ((uint32_t)value & LOGIT_MASK);
		struct step_row_result result = {
			draws ? (int32_t)(value % END_TOKEN) : STEP_NO_TOKEN,
			0.0f
		};
		if (draws)
			memcpy(&result.logit, &bits, sizeof(bits));
		memcpy(areas + RESULT_OFFSET + STEP_RESULT_BYTES +
			       row * sizeof(result),
		       &result, sizeof(result));
	}
	if (record.value == S_POOL && launch->grid[0] == CHUNK_ROWS)
		atomic_fetch_add(&front_chunks, 1u);
	return true;
}

/* A queue's programs, its areas `areas` bytes behind the arenas' start. */
static void programs_build(struct queue_programs *made, uint32_t kernel,
			   uint64_t areas)
{
	static const uint32_t segment_counts[PROGRAMS] = { SEGMENTS,
							   FRONT_SEGMENTS,
							   S_HEAD };
	static const enum program_kind kinds[PROGRAMS] = { PROGRAM_THIN,
							   PROGRAM_WIDE,
							   PROGRAM_FULL };
	const struct program_limits limits = { .context_token_limit = CONTEXT,
					       .row_capacity = CHUNK_ROWS,
					       .session_capacity = SESSIONS,
					       .state_width = STATE_WIDTH_16 };
	const uint64_t streams = STREAMS_OFFSET + areas;
	made->hand_offs[0] =
		(struct hand_off_record){ .source_offset = streams,
					  .destination_offset = streams,
					  .byte_count = STREAM_BYTES,
					  .to_card = 1,
					  .after_segment = S_FRONT };
	made->hand_offs[1] =
		(struct hand_off_record){ .source_offset = POOL_OFFSET,
					  .destination_offset = POOL_OFFSET,
					  .session_stride = POOL_STRIDE,
					  .byte_count = STREAM_BYTES,
					  .entry_ratio = POOL_RATIO,
					  .from_card = 1,
					  .after_segment = S_POOL };
	made->hand_offs[HAND_OFFS - 1u] =
		(struct hand_off_record){ .source_offset = streams,
					  .destination_offset = streams,
					  .byte_count = STREAM_BYTES,
					  .from_card = 1,
					  .after_segment = S_POOL };
	for (uint32_t view = 0; view < VIEWS; view++)
		made->views[view] =
			(struct step_view){ VIEWS_OFFSET + areas +
						    (uint64_t)view * VIEW_BYTES,
					    view * THIN_ROWS, THIN_ROWS };
	for (uint32_t index = 0; index < PROGRAMS; index++) {
		const uint32_t rows = index == P_THIN ? THIN_ROWS : CHUNK_ROWS;
		uint32_t launch_counts[CARDS] = { 0 };
		for (uint32_t segment = 0; segment < segment_counts[index];
		     segment++) {
			const uint32_t card = segment_places[segment].card,
				       first = segment_places[segment]
						       .first_launch;
			const struct fill_record record = { .value = segment };
			prepare_launch_fill(&made->launches[index][card][first],
					    kernel, rows, 1, 1, 0, &record,
					    sizeof(record));
			made->segments[index][segment] =
				(struct segment_record){
					.card = card,
					.stage = segment,
					.layer = SEGMENT_NO_LAYER,
					.first_launch = first,
					.launch_count = 1
				};
			launch_counts[card]++;
		}
		for (uint32_t card = 0; card < CARDS; card++)
			made->program_cards[index][card] =
				(struct program_card_record){
					.launches = made->launches[index][card],
					.arena_byte_count = ARENA_BYTES,
					.step_offset = STEP_OFFSET + areas,
					.session_offset =
						card == 0 ?
							SESSION_OFFSET + areas :
							PROGRAM_NOWHERE,
					.result_offset =
						card == 0 ?
							RESULT_OFFSET + areas :
							PROGRAM_NOWHERE,
					.logits_offset = PROGRAM_NOWHERE,
					.streams_offset = streams,
					.carried_pre_offset = PROGRAM_NOWHERE,
					.engram_rows_offset = PROGRAM_NOWHERE,
					.round_offset = PROGRAM_NOWHERE,
					.launch_count = launch_counts[card],
					.views = index == P_THIN ? NULL :
								   made->views,
					.view_count = index == P_THIN ? 0u :
									VIEWS
				};
		made->programs[index] = (struct execution_program){
			.cards = made->program_cards[index],
			.segments = made->segments[index],
			.hand_offs = made->hand_offs,
			.limits = limits,
			.card_count = CARDS,
			.segment_count = segment_counts[index],
			.hand_off_count = HAND_OFFS,
			.row_count = rows,
			.kind = kinds[index],
			.front_segment_count = FRONT_SEGMENTS,
			.cone_rows = 1,
			.draft_segment_first = segment_counts[index]
		};
		made->pointers[index] = &made->programs[index];
	}
}

static uint32_t kernel_of(struct device_card *card)
{
	uint32_t kernel = 0;
	REQUIRE(test_host_memory_backend.kernel_prepare(
			card, KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
			FILL_RECORD_BYTES, &kernel) == STATUS_OK);
	return kernel;
}

/* The cards' driver, with a decode lane of most_beside steps beside a prompt's (0: none). */
static void open_drivers(struct fixture *fixture, uint32_t most_beside)
{
	uint32_t kernel = 0;
	memset(fixture, 0, sizeof(*fixture));
	atomic_store(&front_chunks, 0);
	test_host_memory_backend_reset(CARDS, ARENA_BYTES);
	for (uint32_t card = 0; card < CARDS; card++) {
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		REQUIRE(test_host_memory_backend.card_open(
				card, ARENA_BYTES,
				&fixture->steps.cards[card]) == STATUS_OK);
		kernel = kernel_of(fixture->steps.cards[card]);
	}
	REQUIRE(test_host_memory_backend_set_stand_in(
			KERNEL_FILE_FILL, KERNEL_FILL_WORDS, model_run, NULL) ==
		STATUS_OK);
	programs_build(&fixture->steps, kernel, 0);
	REQUIRE(step_driver_create(&test_host_memory_backend,
				   fixture->steps.cards,
				   fixture->steps.pointers, PROGRAMS, NULL,
				   &test_step_model_numbers, WAIT_NS,
				   &fixture->driver) == STATUS_OK);
	REQUIRE(step_pipeline_start(fixture->driver, PIPELINE_DEPTH) ==
		STATUS_OK);
	if (most_beside != 0) {
		struct step_driver *lane = NULL;
		for (uint32_t card = 0; card < CARDS; card++) {
			REQUIRE(test_host_memory_backend.queue_open(
					fixture->steps.cards[card],
					BACKEND_QUEUE_LANE,
					&fixture->lane.cards[card]) ==
				STATUS_OK);
			kernel = kernel_of(fixture->lane.cards[card]);
		}
		programs_build(&fixture->lane, kernel, LANE_AREAS);
		REQUIRE(step_driver_create(&test_host_memory_backend,
					   fixture->lane.cards,
					   fixture->lane.pointers, 1u, NULL,
					   &test_step_model_numbers, WAIT_NS,
					   &lane) == STATUS_OK);
		REQUIRE(step_pipeline_start(lane, PIPELINE_DEPTH) == STATUS_OK);
		REQUIRE(step_lane_attach(fixture->driver, lane, most_beside) ==
			STATUS_OK);
	}
}

/* An engine over them. */
static void open_fixture(struct fixture *fixture, uint32_t most_beside)
{
	open_drivers(fixture, most_beside);
	const struct engine_description_record description = {
		.session_slot_count = SESSIONS,
		.context_token_limit = CONTEXT,
		.vocabulary_size = VOCABULARY,
		.end_token_id = END_TOKEN,
		.front_steps = 1,
		.wide_rows = CHUNK_ROWS,
		.chunks_in_flight = 1,
		.prefill_margin = PREFILL_MARGIN,
		.prefill_prompt_chunks = 1
	};
	REQUIRE(engine_create(fixture->driver, &description,
			      &test_engine_model_numbers, THIN_ROWS,
			      &fixture->engine) == STATUS_OK);
}

static void close_fixture(struct fixture *fixture)
{
	engine_destroy(fixture->engine);
	step_driver_destroy(fixture->driver); /* with its lane */
	for (uint32_t card = 0; card < CARDS; card++) {
		if (fixture->lane.cards[card] != NULL)
			test_host_memory_backend.card_close(
				fixture->lane.cards[card], WAIT_NS);
		test_host_memory_backend.card_close(fixture->steps.cards[card],
						    WAIT_NS);
	}
}

/* prompt's tokens from kept_tokens on, up to end. */
static void submit(const struct fixture *fixture, uint32_t slot,
		   uint32_t kept_tokens, uint32_t end)
{
	const struct generation_command_record command = {
		.new_token_ids = prompt + kept_tokens,
		.session_slot = slot,
		.kept_token_count = kept_tokens,
		.new_token_count = end - kept_tokens,
		.generated_token_limit = slot == DECODER_SLOT ? DECODER_LIMIT :
								PROMPT_LIMIT,
		.sampler_top_p = 1.0f,
		.request_tag = slot + 1u
	};
	REQUIRE(engine_submit(fixture->engine, &command) == STATUS_OK);
}

/* The next event, in its session's trace, or a word on also (-1: none). */
static enum taken take_or(const struct fixture *fixture, struct trace *traces,
			  int also)
{
	int descriptor = -1;
	REQUIRE(engine_event_descriptor(fixture->engine, &descriptor) ==
		STATUS_OK);
	for (;;) {
		struct pollfd ready[] = { { descriptor, POLLIN, 0 },
					  { also, POLLIN, 0 } };
		struct generation_event event;
		bool available = false;
		char word = 0;
		REQUIRE(poll(ready, sizeof(ready) / sizeof(ready[0]),
			     WAIT_MS) >= 1);
		if ((ready[1].revents & POLLIN) != 0) {
			REQUIRE(read(also, &word, 1) == 1);
			return TAKEN_WORD;
		}
		REQUIRE(engine_next_event(fixture->engine, &event,
					  &available) == STATUS_OK);
		if (!available)
			continue;
		REQUIRE(event.request_tag >= 1u &&
			event.request_tag <= SESSIONS &&
			event.status == STATUS_OK);
		struct trace *const trace = &traces[event.request_tag - 1u];
		REQUIRE(trace->count < EVENTS);
		trace->events[trace->count++] = event;
		return event.event_kind != GENERATION_EVENT_TOKEN ?
			       TAKEN_FINAL :
			       TAKEN_TOKEN;
	}
}

/* The next event, in its session's trace; whether it is a final one. */
static bool take(const struct fixture *fixture, struct trace *traces)
{
	return take_or(fixture, traces, -1) == TAKEN_FINAL;
}

static bool are_same(const struct trace *one, const struct trace *other)
{
	return one->count == other->count &&
	       memcmp(one->events, other->events,
		      one->count * sizeof(one->events[0])) == 0;
}

/* The events of a session alone, without a lane. */
static void alone_run(uint32_t slot, uint32_t end, struct trace *traces)
{
	struct fixture fixture;
	open_fixture(&fixture, 0);
	submit(&fixture, slot, 0, end);
	while (!take(&fixture, traces)) {
	}
	close_fixture(&fixture);
}

static void beside_run(const struct trace *alone, uint32_t most_beside)
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 };
	open_fixture(&fixture, most_beside);
	submit(&fixture, DECODER_SLOT, 0, DECODER_TOKENS);
	while (traces[DECODER_SLOT].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	submit(&fixture, PROMPT_SLOT, 0, PROMPT_TOKENS);
	for (uint32_t finals = 0; finals < SESSIONS;)
		finals += take(&fixture, traces) ? 1u : 0u;
	REQUIRE(atomic_load(&front_chunks) != 0);
	close_fixture(&fixture);
	for (uint32_t slot = 0; slot < SESSIONS; slot++)
		REQUIRE(are_same(&alone[slot], &traces[slot]));
	(void)printf("beside a prompt, lane %" PRIu32
		     ": each session's events alone\n",
		     most_beside);
}

static void dropped_prompt_run(const struct trace *alone, uint32_t most_beside)
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 }, fresh[SESSIONS] = { 0 };
	const struct trace *const dropped = &traces[PROMPT_SLOT];
	char word = 0;
	open_fixture(&fixture, most_beside);
	submit(&fixture, DECODER_SLOT, 0, DECODER_TOKENS);
	while (traces[DECODER_SLOT].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	atomic_store(&holds_a_chunk, true);
	submit(&fixture, PROMPT_SLOT, 0, PROMPT_TOKENS);
	while (take_or(&fixture, traces, held[0]) != TAKEN_WORD) {
	} /* the decoder goes on */
	REQUIRE(engine_cancel(fixture.engine, PROMPT_SLOT) == STATUS_OK);
	REQUIRE(write(freed[1], &word, 1) == 1);
	while (dropped->count == 0)
		(void)take(&fixture, traces);
	REQUIRE(dropped->events[0].event_kind == GENERATION_EVENT_CANCELLED);
	const uint32_t kept = dropped->events[0].session_token_count &
			      ~(TEST_KEPT_GRANULE - 1u);
	const size_t entry_bytes = kept / POOL_RATIO * (size_t)STREAM_BYTES;
	const unsigned char *const mirror =
		test_host_memory_backend_arena_of(fixture.steps.cards[0]);
	const unsigned char *const owner =
		test_host_memory_backend_arena_of(fixture.steps.cards[1]);
	REQUIRE(kept >= CHUNK_ROWS && kept < PROMPT_TOKENS - PREFILL_MARGIN);
	REQUIRE(memcmp(mirror + POOL_OFFSET, owner + POOL_OFFSET,
		       entry_bytes) != 0); /* put off, not yet copied */
	traces[PROMPT_SLOT].count = 0;
	submit(&fixture, PROMPT_SLOT, kept, kept + ADDED_TOKENS);
	while (traces[PROMPT_SLOT].count < EVENTS &&
	       (traces[PROMPT_SLOT].count == 0 ||
		traces[PROMPT_SLOT]
				.events[traces[PROMPT_SLOT].count - 1u]
				.event_kind == GENERATION_EVENT_TOKEN))
		(void)take(&fixture, traces);
	REQUIRE(memcmp(mirror + POOL_OFFSET, owner + POOL_OFFSET,
		       entry_bytes) == 0);
	while (traces[DECODER_SLOT]
		       .events[traces[DECODER_SLOT].count - 1u]
		       .event_kind == GENERATION_EVENT_TOKEN)
		(void)take(&fixture, traces);
	close_fixture(&fixture);
	alone_run(PROMPT_SLOT, kept + ADDED_TOKENS, fresh);
	REQUIRE(are_same(&fresh[PROMPT_SLOT], &traces[PROMPT_SLOT]));
	REQUIRE(are_same(&alone[DECODER_SLOT], &traces[DECODER_SLOT]));
	(void)printf("a dropped prompt, lane %" PRIu32
		     ": the next request keeps %" PRIu32
		     " tokens and answers as a fresh session\n",
		     most_beside, kept);
}

/* A step of slot's row at position on its queue, ended on every card at the return. */
static void step_ended(struct step_driver *driver, uint32_t slot,
		       uint32_t position)
{
	const struct step_row_record row = { .position = (int32_t)position,
					     .token_id =
						     (int32_t)prompt[position],
					     .session_slot = slot,
					     .flags = STEP_ROW_LOGITS };
	struct engine_card_stats cards[CARDS] = { 0 };
	REQUIRE(step_submit(driver, &row, 1u) == STATUS_OK);
	while (cards[0].steps <= position || cards[1].steps <= position)
		step_live_cards(driver, cards, CARDS);
}

static void landing_turns_run(void)
{
	struct fixture fixture;
	uint32_t positions[SESSIONS] = { 0 };
	open_drivers(&fixture, 1u);
	struct step_driver *const queues[SESSIONS] = {
		[PROMPT_SLOT] = fixture.driver,
		[DECODER_SLOT] = step_lane_of(fixture.driver)
	};
	for (uint32_t slot = 0; slot < SESSIONS; slot++)
		step_ended(queues[slot], slot, 0);
	for (uint32_t landing = 0; landing < LANDINGS; landing++) {
		struct step_row_result result;
		/* the lane's first, then the one that waited behind it */
		const uint32_t slot = landing % SESSIONS == 0 ? DECODER_SLOT :
								PROMPT_SLOT;
		REQUIRE(step_landing_wait(fixture.driver) == queues[slot]);
		REQUIRE(step_finish(queues[slot], &result) == STATUS_OK);
		step_ended(queues[slot], slot, ++positions[slot]);
	}
	for (uint32_t slot = 0; slot < SESSIONS; slot++) {
		struct step_row_result result;
		REQUIRE(step_finish(queues[slot], &result) == STATUS_OK);
	}
	close_fixture(&fixture);
	(void)printf("both queues' steps ended: they land by turns\n");
}

int main(void)
{
	static struct trace alone[SESSIONS];
	REQUIRE(pipe(held) == 0 && pipe(freed) == 0);
	for (uint32_t row = 0; row < PROMPT_TOKENS + ADDED_TOKENS; row++)
		prompt[row] = row % END_TOKEN;
	alone_run(PROMPT_SLOT, PROMPT_TOKENS, alone);
	alone_run(DECODER_SLOT, DECODER_TOKENS, alone);
	for (uint32_t most_beside = 0; most_beside <= PIPELINE_DEPTH;
	     most_beside++) {
		beside_run(alone, most_beside);
		dropped_prompt_run(alone, most_beside);
	}
	landing_turns_run();
	(void)printf("decode_lane_mirrors_test: passed\n");
	return EXIT_SUCCESS;
}
