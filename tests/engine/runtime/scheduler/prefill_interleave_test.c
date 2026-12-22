/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Stateful host model: a decoding session beside WIDE/FULL chunks, in each prompt order, with both decode drivers.
 * The actual engine/driver must keep solo token and logit bits and give decoders a round between bounded chunks.
 * A row's bits are its program's forms, as on the cards (row_form): a thin step's (BATCH's thin bits), a chunk of
 * STEP_WIDE_LEAST_ROWS (the decode products' forms) or a longer chunk's (the prefill products'), so a prompt row
 * that a decoders' step takes where solo runs it in a chunk parts from solo. Such a step is one without reserved
 * prefill (prefill_order and prefill_first 0; a decode cap reserves none): there --prefill_prompt_chunks=1 keeps
 * solo bits, and 0 parts the prompt from solo (prompt_chunks_needed; TP4_A4NX's cards: 16 of 16 staggered at 1).
 * With a decode lane (step.h's step_lane_attach; lane_beside) the decoders' steps fly on the card's second queue over
 * areas of their own, and every order keeps solo bits.
 * A prompt that goes on from a slot's kept tokens (kept_prefixes_run) keeps its cold read's bits where the server keeps
 * fewer than a chunk's rows, whatever the slot ran before. */
#include <poll.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/backend/fill_records.h"
#include "engine/program/step_records.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_images.h"
#include "support/step_model_numbers.h"
#include "support/engine_model_numbers.h"
#include "support/host_memory_backend.h"
#include "engine/library/prepare_checks.h"
#include "models/model_encoder.h"

#define SESSIONS 5u
#define SHORT_OWNERS (SESSIONS - 1u)
#define LONG_SLOT SHORT_OWNERS
#define SWITCH_VALUES 2u
#define BURST_ROUNDS 4u
#define PIPELINE_DEPTH 2u
#define CONTEXT 8192u
#define CHUNK_ROWS 512u
#define SLICE_ROWS STEP_FULL_GRANULE_ROWS
#define THIN_ROWS LINEAR_MAXIMUM_ROWS
#define CHUNK_SIZES 3u
#define PROGRAMS (1u + 2u * CHUNK_SIZES)
#define SEGMENTS 3u
#define STEP_OFFSET 0u
#define SESSION_OFFSET 12288u
#define IMAGES_OFFSET 12416u /* with takes_images: each session's record */
#define IMAGE_RECORD_BYTES 16u
#define RESULT_OFFSET 12544u
#define VIEWS_OFFSET 16384u
#define STATE_OFFSET 32768u
#define ROW_VALUES_OFFSET \
	(STATE_OFFSET + (size_t)(SESSIONS * CONTEXT) * sizeof(uint32_t))
#define LANE_AREAS /* the lane's step, sessions, result and row values, as far behind the card's */ \
	(ROW_VALUES_OFFSET + CHUNK_ROWS * sizeof(uint32_t))
#define ARENA_BYTES (2u * LANE_AREAS)
#define LANE_CARD TEST_HOST_MEMORY_BACKEND_LANE(0u)
#define VIEW_BYTES (STEP_BLOCK_BYTES_VALUE + THIN_ROWS * STEP_ROW_BYTES_VALUE)
#define VIEWS (CHUNK_ROWS / THIN_ROWS)
#define VOCABULARY 257u
#define END_TOKEN (VOCABULARY - 1u)
#define LONG_PROMPT 6000u
#define SHORT_PROMPT 5u
#define SHORT_LIMIT \
	600u /* exceeds the event queue: the decoder cannot finish before the long submit */
#define LONG_LIMIT 8u
#define WARM_TOKENS 8u
#define EVENTS (SHORT_LIMIT + 1u)
#define WAIT_NS 1000000000ull
#define WAIT_MS 5000
#define HASH_MULTIPLIER 16777619u
#define LOGIT_MASK 0x007fffffu
#define LOGIT_BASE 0x3f800000u
#define DELAY_NS 100000l
#define CHUNK_DELAY_NS 10000000l
#define AWAITED_DELAY_NS \
	50000000l /* prompts_together_run: a launch of the decoder's while the prompts are to come */
#define AWAITED_DRAWS_MOST \
	2u /* the step in flight as they come and the one that takes off beside their first */
#define TEST_SHARE 50u
#define SHARE_ROUNDS_LEAST 2u /* a chunk, as a mean over the prompt */
#define PREFILL_MARGIN 127u
#define AMID_LONG_SLOT \
	2u /* the prompt's slot with decoders on both sides (amid_decoders) */
#define SECOND_LONG_SLOT \
	1u /* concurrent_prompts_run: the other prompt, the slot right after the decoder's */
#define NO_SLOT SESSIONS
#define KEPT_SLOT 1u /* kept_prefixes_run: the slot of its prompts */
#define KEPT_LIMIT 4u /* and the tokens each draws */
#define KEPT_PROMPTS 8u
#define KEPT_PAIR 2u /* the prompts of an ordered pair, one behind the other */
/* concurrent_prompts_run: the other prompt's rows still to run when one draws (one after the other: LONG_PROMPT) */
#define BEHIND_ROWS_MOST (2u * CHUNK_ROWS)
#define REQUIRE(condition)                                             \
	do {                                                           \
		if (!(condition)) {                                    \
			(void)fprintf(stderr, "%s:%d: %s\n", __FILE__, \
				      __LINE__, #condition);           \
			exit(1);                                       \
		}                                                      \
	} while (0)

#define FORM_SALT \
	0x9e3779b9u /* a row's value moved by its form's number times this (row_form) */

enum operation { FRONT, TARGET, HEAD };
enum row_form { FORM_THIN, FORM_SHORT_CHUNK, FORM_LONG_CHUNK };
struct trace {
	struct generation_event events[EVENTS];
	uint32_t count;
};
struct fixture {
	struct device_card *card, *lane_card;
	struct step_driver *driver;
	struct inference_engine *engine;
	struct execution_program programs[PROGRAMS], lane_program;
	struct program_card_record cards[PROGRAMS], lane_record;
	struct kernel_launch launches[PROGRAMS][SEGMENTS];
	struct segment_record segments[PROGRAMS][SEGMENTS];
	struct step_view views[VIEWS];
	const struct execution_program *pointers[PROGRAMS];
	uint32_t short_draws[SESSIONS], during_prefill[SESSIONS];
	uint32_t waiting_chunks[SESSIONS], most_waiting_chunks[SESSIONS];
	uint32_t long_slot;
	uint32_t second_slot; /* concurrent_prompts_run's second prompt; NO_SLOT elsewhere */
	uint32_t front_steps, drawn_steps[SESSIONS],
		prompt_rows[SESSIONS]; /* the steps so far; each prompt's first drawing row's step (0: none) and rows */
	uint32_t behind_rows; /* the other prompt's rows still to run when the first prompt draws (UINT32_MAX: none) */
	uint32_t pending_chunks, most_chunks, largest_chunk;
	uint32_t rounds_since_chunk, fewest_chunk_rounds;
	bool had_chunk;
	bool long_started, long_drawn;
	atomic_bool
		is_held; /* prompts_together_run: the card waits while the prompts are submitted */
	atomic_bool is_awaiting; /* from then to the first row of theirs */
	uint32_t awaited_draws; /* the decoder's draws meanwhile */
};
static uint32_t prompt[LONG_PROMPT];
static uint32_t
	lane_beside; /* for the next open: step_lane_attach's most_beside; 0: no lane */
static bool
	takes_images; /* for the next open: the driver with an image encoder, so that every command first has an images
			 turn, as a model with a tower gives it */
static bool
	lone_head; /* a step of one row draws by another form of the head, as --tp_head_mma's THIN steps do */
static uint32_t
	decode_share; /* for the next open: prefill_decode_share, with chunks of CHUNK_DELAY_NS a launch */

static bool is_long(const struct fixture *fixture, uint32_t slot)
{
	return slot == fixture->long_slot || slot == fixture->second_slot;
}
static const uint32_t amid_decoders[] = { 0u, 1u, 3u };

/* The forms of a launch's program, by its rows (its grid): THIN_ROWS a thin step's, up to STEP_WIDE_LEAST_ROWS a
 * short chunk's, more a long chunk's. */
static enum row_form row_form(const struct kernel_launch *launch)
{
	return launch->grid[0] <= THIN_ROWS	       ? FORM_THIN :
	       launch->grid[0] <= STEP_WIDE_LEAST_ROWS ? FORM_SHORT_CHUNK :
							 FORM_LONG_CHUNK;
}

static bool model_run(const struct kernel_launch *launch, uint32_t card,
		      unsigned char *memory, uint64_t bytes, void *context)
{
	struct fixture *const fixture = context;
	struct step_block block;
	struct fill_record record;
	memcpy(&record, launch->argument, sizeof(record));
	/* the areas of a step are its queue's, the sessions' states the card's */
	unsigned char *const arena =
		memory + (card == LANE_CARD ? LANE_AREAS : 0u);
	memcpy(&block, arena + STEP_OFFSET, sizeof(block));
	if ((card != 0 && card != LANE_CARD) || bytes != ARENA_BYTES ||
	    block.row_count == 0 || block.row_count > CHUNK_ROWS)
		return false;
	const struct timespec held = { 0, DELAY_NS };
	while (atomic_load(&fixture->is_held)) {
		fixture->is_awaiting = true;
		if (nanosleep(&held, NULL) != 0)
			return false;
	}
	const struct timespec delay = {
		0, decode_share != 0 && launch->grid[0] > THIN_ROWS ?
			   CHUNK_DELAY_NS :
		   fixture->is_awaiting && card == LANE_CARD ?
			   AWAITED_DELAY_NS :
			   DELAY_NS
	};
	if (nanosleep(&delay, NULL) != 0)
		return false;
	if (record.value == TARGET)
		return true;
	const struct step_result header = { block.sequence, block.row_count,
					    0 };
	if (record.value == HEAD)
		memcpy(arena + RESULT_OFFSET, &header, sizeof(header));
	bool draws_short = false;
	fixture->front_steps += record.value == FRONT ? 1u : 0u;
	for (uint32_t row = 0; row < block.row_count; row++) {
		struct step_row_record own;
		uint32_t value = 0;
		memcpy(&own,
		       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (size_t)(row * STEP_ROW_BYTES_VALUE),
		       sizeof(own));
		if (own.session_slot >= SESSIONS || own.position < 0 ||
		    (uint32_t)own.position >= CONTEXT)
			return false;
		if (record.value == FRONT) {
			const uint64_t state =
				STATE_OFFSET +
				(size_t)(own.session_slot * CONTEXT) *
					sizeof(uint32_t);
			if (own.position != 0)
				memcpy(&value,
				       memory + state +
					       ((uint32_t)own.position - 1u) *
						       sizeof(value),
				       sizeof(value));
			value = ((value ^ (uint32_t)own.token_id) +
				 (uint32_t)row_form(launch) * FORM_SALT) *
				HASH_MULTIPLIER;
			memcpy(memory + state +
				       (uint32_t)own.position * sizeof(value),
			       &value, sizeof(value));
			memcpy(arena + ROW_VALUES_OFFSET + row * sizeof(value),
			       &value, sizeof(value));
			fixture->long_started = fixture->long_started ||
						own.session_slot ==
							fixture->long_slot;
			fixture->is_awaiting = fixture->is_awaiting &&
					       own.session_slot == 0;
			fixture->awaited_draws +=
				fixture->is_awaiting && (own.flags &
							 STEP_ROW_LOGITS) != 0 ?
					1u :
					0u;
			const uint32_t slot = own.session_slot,
				       other = slot == fixture->long_slot ?
						       fixture->second_slot :
						       fixture->long_slot;
			if (is_long(fixture, slot) &&
			    fixture->drawn_steps[slot] == 0) {
				const bool draws =
					(own.flags & STEP_ROW_LOGITS) != 0;
				fixture->prompt_rows[slot]++;
				fixture->drawn_steps[slot] =
					draws ? fixture->front_steps : 0u;
				if (draws && other < SESSIONS &&
				    fixture->drawn_steps[other] == 0 &&
				    fixture->behind_rows == UINT32_MAX)
					fixture->behind_rows =
						LONG_PROMPT -
						fixture->prompt_rows[other];
			}
			if (!is_long(fixture, own.session_slot) &&
			    (own.flags & STEP_ROW_LOGITS) != 0) {
				/* Decode rows must use their own prepared program. */
				if (launch->grid[0] != THIN_ROWS)
					return false;
				fixture->short_draws[own.session_slot]++;
				draws_short = true;
				fixture->waiting_chunks[own.session_slot] = 0;
				if (fixture->long_started &&
				    !fixture->long_drawn)
					fixture->during_prefill
						[own.session_slot]++;
				fixture->pending_chunks = 0;
			}
			fixture->long_drawn =
				fixture->long_drawn ||
				(own.session_slot == fixture->long_slot &&
				 (own.flags & STEP_ROW_LOGITS) != 0);
		} else {
			memcpy(&value,
			       arena + ROW_VALUES_OFFSET + row * sizeof(value),
			       sizeof(value));
			const bool draws = (own.flags & STEP_ROW_LOGITS) != 0;
			const uint32_t bits =
				LOGIT_BASE |
				((value ^
				  (lone_head && block.row_count == 1u ? 1u :
									0u)) &
				 LOGIT_MASK);
			struct step_row_result result = {
				draws ? (int32_t)(value % END_TOKEN) :
					STEP_NO_TOKEN,
				0.0f
			};
			if (draws)
				memcpy(&result.logit, &bits, sizeof(bits));
			memcpy(arena + RESULT_OFFSET + STEP_RESULT_BYTES +
				       row * sizeof(result),
			       &result, sizeof(result));
		}
	}
	bool active_decoder = false;
	for (uint32_t slot = 0; slot < SESSIONS; slot++)
		active_decoder = active_decoder ||
				 (!is_long(fixture, slot) &&
				  fixture->short_draws[slot] != 0 &&
				  fixture->short_draws[slot] < SHORT_LIMIT);
	if (draws_short && fixture->long_started && !fixture->long_drawn)
		fixture->rounds_since_chunk++;
	if (record.value == FRONT && launch->grid[0] > THIN_ROWS &&
	    fixture->long_started && active_decoder) {
		for (uint32_t slot = 0; slot < SESSIONS && !fixture->long_drawn;
		     slot++) {
			if (is_long(fixture, slot) ||
			    fixture->short_draws[slot] == 0 ||
			    fixture->short_draws[slot] == SHORT_LIMIT)
				continue;
			fixture->waiting_chunks[slot]++;
			if (fixture->waiting_chunks[slot] >
			    fixture->most_waiting_chunks[slot])
				fixture->most_waiting_chunks[slot] =
					fixture->waiting_chunks[slot];
		}
		if (fixture->had_chunk && !fixture->long_drawn &&
		    fixture->rounds_since_chunk < fixture->fewest_chunk_rounds)
			fixture->fewest_chunk_rounds =
				fixture->rounds_since_chunk;
		fixture->had_chunk = true;
		fixture->rounds_since_chunk = 0;
		fixture->pending_chunks++;
		fixture->most_chunks = fixture->pending_chunks >
						       fixture->most_chunks ?
					       fixture->pending_chunks :
					       fixture->most_chunks;
		fixture->largest_chunk =
			block.row_count > fixture->largest_chunk ?
				block.row_count :
				fixture->largest_chunk;
	}
	return true;
}

/* An encoder that no command gives an image: its kernels and launches none, a session's record zeros. */
static struct model_encoder_description
encoder_describe(const struct model_plan *plan)
{
	(void)plan;
	return (struct model_encoder_description){
		.enabled = true,
		.session_offset = IMAGES_OFFSET,
		.session_bytes = IMAGE_RECORD_BYTES,
		.patches_offset = IMAGES_OFFSET,
		.patch_bytes_most = IMAGE_RECORD_BYTES,
		.quantum = 1u,
		.context_token_limit = CONTEXT,
		.session_capacity = SESSIONS,
		.embedding_rows = 1u,
		.resident_most = 1u
	};
}

MUST_CHECK static result_status
encoder_create(const struct backend_operations *backend,
	       struct device_card *card, uint32_t arithmetic_class,
	       struct model_encoder **encoder_out)
{
	(void)arithmetic_class;
	*encoder_out = NULL;
	return backend != NULL && card != NULL ? STATUS_OK :
						 STATUS_INVALID_ARGUMENT;
}

static void encoder_destroy(struct model_encoder *encoder)
{
	(void)encoder;
}

static const struct kernel_launch *
encoder_launches(const struct model_encoder *encoder)
{
	(void)encoder;
	return NULL;
}

static void encoder_session_write(const struct model_image_session *session,
				  unsigned char *bytes)
{
	REQUIRE(session->image_count == 0 && bytes != NULL);
}

static const struct model_encoder_operations no_tower = {
	.describe = encoder_describe,
	.create = encoder_create,
	.destroy = encoder_destroy,
	.launches = encoder_launches,
	.session_write = encoder_session_write
};

/* The decode lane: the thin program over the lane's areas and the card's second queue, joined to the driver. */
static void open_lane(struct fixture *fixture, uint32_t depth)
{
	struct step_driver *lane = NULL;
	uint32_t kernel = 0;
	REQUIRE(test_host_memory_backend.lane_open(
			fixture->card, &fixture->lane_card) == STATUS_OK);
	REQUIRE(test_host_memory_backend.kernel_prepare(
			fixture->lane_card, KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
			FILL_RECORD_BYTES, &kernel) == STATUS_OK);
	fixture->lane_record = fixture->cards[0];
	fixture->lane_record.step_offset += LANE_AREAS;
	fixture->lane_record.session_offset += LANE_AREAS;
	fixture->lane_record.result_offset += LANE_AREAS;
	fixture->lane_program = fixture->programs[0];
	fixture->lane_program.cards = &fixture->lane_record;
	const struct execution_program *const program = &fixture->lane_program;
	REQUIRE(step_driver_create(&test_host_memory_backend,
				   &fixture->lane_card, &program, 1u, NULL,
				   &test_step_model_numbers, WAIT_NS,
				   &lane) == STATUS_OK);
	/* refused: a lane without a pipeline, no step beside, a driver as its own lane */
	REQUIRE(step_lane_attach(fixture->driver, lane, lane_beside) ==
		STATUS_INVALID_ARGUMENT);
	REQUIRE(step_pipeline_start(lane, depth) == STATUS_OK);
	REQUIRE(step_lane_attach(fixture->driver, lane, 0u) ==
		STATUS_INVALID_ARGUMENT);
	REQUIRE(step_lane_attach(fixture->driver, fixture->driver,
				 lane_beside) == STATUS_INVALID_ARGUMENT);
	REQUIRE(step_lane_of(fixture->driver) == NULL);
	REQUIRE(step_lane_attach(fixture->driver, lane, lane_beside) ==
		STATUS_OK);
	REQUIRE(step_lane_of(fixture->driver) == lane &&
		step_lane_beside(fixture->driver) == lane_beside);
	REQUIRE(step_lane_attach(fixture->driver, lane, lane_beside) ==
		STATUS_INVALID_ARGUMENT);
}

static void open_fixture(struct fixture *fixture, bool batch, uint32_t order,
			 uint32_t first, uint32_t cap, uint32_t depth,
			 uint32_t rounds, uint32_t waiters, bool prompt_chunks)
{
	memset(fixture, 0, sizeof(*fixture));
	fixture->long_slot = LONG_SLOT;
	fixture->second_slot = NO_SLOT;
	fixture->fewest_chunk_rounds = UINT32_MAX;
	fixture->behind_rows = UINT32_MAX;
	test_host_memory_backend_reset(1, ARENA_BYTES);
	test_host_memory_backend_set_arithmetic_class(0,
						      ARITHMETIC_CLASS_SM_80);
	REQUIRE(test_host_memory_backend.card_open(
			0, ARENA_BYTES, &fixture->card) == STATUS_OK);
	uint32_t kernel = 0;
	REQUIRE(test_host_memory_backend.kernel_prepare(
			fixture->card, KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
			FILL_RECORD_BYTES, &kernel) == STATUS_OK);
	REQUIRE(test_host_memory_backend_set_stand_in(
			KERNEL_FILE_FILL, KERNEL_FILL_WORDS, model_run,
			fixture) == STATUS_OK);
	for (uint32_t view = 0; view < VIEWS; view++)
		fixture->views[view] =
			(struct step_view){ VIEWS_OFFSET + view * VIEW_BYTES,
					    view * THIN_ROWS, THIN_ROWS };
	const struct program_limits limits = { .context_token_limit = CONTEXT,
					       .row_capacity = CHUNK_ROWS,
					       .session_capacity = SESSIONS,
					       .state_width = STATE_WIDTH_16 };
	static const uint32_t sizes[CHUNK_SIZES] = { CHUNK_ROWS, SLICE_ROWS,
						     STEP_WIDE_LEAST_ROWS };
	for (uint32_t index = 0; index < PROGRAMS; index++) {
		const enum program_kind kind =
			index == 0 ? batch ? PROGRAM_BATCH : PROGRAM_THIN :
			index <= CHUNK_SIZES ? PROGRAM_WIDE :
					       PROGRAM_FULL;
		const uint32_t rows = index == 0 ?
					      THIN_ROWS :
					      sizes[(index - 1u) % CHUNK_SIZES];
		const uint32_t segments = index == 0	       ? SEGMENTS :
					  kind == PROGRAM_WIDE ? 1u :
								 HEAD;
		for (uint32_t segment = 0; segment < segments; segment++) {
			const struct fill_record record = { .value = segment };
			prepare_launch_fill(&fixture->launches[index][segment],
					    kernel, rows, 1, 1, 0, &record,
					    sizeof(record));
			fixture->segments[index][segment] =
				(struct segment_record){
					.first_launch = segment,
					.launch_count = 1,
					.layer = segment == HEAD ?
							 SEGMENT_NO_LAYER :
							 segment
				};
		}
		fixture->cards[index] = (struct program_card_record){
			.launches = fixture->launches[index],
			.arena_byte_count = ARENA_BYTES,
			.step_offset = STEP_OFFSET,
			.session_offset = SESSION_OFFSET,
			.result_offset = RESULT_OFFSET,
			.logits_offset = PROGRAM_NOWHERE,
			.streams_offset = PROGRAM_NOWHERE,
			.carried_pre_offset = PROGRAM_NOWHERE,
			.engram_rows_offset = PROGRAM_NOWHERE,
			.round_offset = PROGRAM_NOWHERE,
			.launch_count = segments,
			.views = index == 0 ? NULL : fixture->views,
			.view_count = index == 0 ? 0u : rows / THIN_ROWS
		};
		fixture->programs[index] = (struct execution_program){
			.cards = &fixture->cards[index],
			.segments = fixture->segments[index],
			.limits = limits,
			.card_count = 1,
			.segment_count = segments,
			.row_count = rows,
			.kind = kind,
			.front_segment_count = 1,
			.cone_rows = 1,
			.draft_segment_first = segments
		};
		fixture->pointers[index] = &fixture->programs[index];
	}
	REQUIRE(step_driver_create(&test_host_memory_backend, &fixture->card,
				   fixture->pointers, PROGRAMS, NULL,
				   &test_step_model_numbers, WAIT_NS,
				   &fixture->driver) == STATUS_OK);
	if (takes_images)
		REQUIRE(step_images_attach(fixture->driver, &no_tower,
					   (const struct model_plan *)fixture,
					   ARITHMETIC_CLASS_SM_80) ==
			STATUS_OK);
	if (depth > 1u)
		REQUIRE(step_pipeline_start(fixture->driver, depth) ==
			STATUS_OK);
	if (lane_beside != 0 && depth > 1u) /* a lane needs a pipeline */
		open_lane(fixture, depth);
	const struct engine_description_record description = {
		.session_slot_count = SESSIONS,
		.context_token_limit = CONTEXT,
		.vocabulary_size = VOCABULARY,
		.end_token_id = END_TOKEN,
		.front_steps = 1,
		.wide_rows = CHUNK_ROWS,
		.chunks_in_flight = 1,
		.prefill_margin = PREFILL_MARGIN,
		.prefill_first = first,
		.prefill_prompt_chunks = prompt_chunks ? 1u : 0u,
		.prefill_order = order,
		.prefill_decode_rows = cap,
		.prefill_decode_rounds = rounds,
		.prefill_decode_waiters = waiters,
		.prefill_decode_share = decode_share,
		.prefix_thin_qualified = 1
	};
	REQUIRE(engine_create(fixture->driver, &description,
			      &test_engine_model_numbers, THIN_ROWS,
			      &fixture->engine) == STATUS_OK);
}

static void close_fixture(struct fixture *fixture)
{
	engine_destroy(fixture->engine);
	step_driver_destroy(fixture->driver); /* with its lane */
	if (fixture->lane_card != NULL)
		test_host_memory_backend.card_close(fixture->lane_card,
						    WAIT_NS);
	test_host_memory_backend.card_close(fixture->card, WAIT_NS);
}

static void submit(struct fixture *fixture, uint32_t slot)
{
	const struct generation_command_record command = {
		.new_token_ids = prompt,
		.session_slot = slot,
		.new_token_count = is_long(fixture, slot) ? LONG_PROMPT :
							    SHORT_PROMPT,
		.generated_token_limit = is_long(fixture, slot) ? LONG_LIMIT :
								  SHORT_LIMIT,
		.sampler_top_p = 1.0f,
		.request_tag = slot + 1u
	};
	REQUIRE(engine_submit(fixture->engine, &command) == STATUS_OK);
}

static bool take(struct fixture *fixture, struct trace traces[SESSIONS])
{
	int descriptor = -1;
	REQUIRE(engine_event_descriptor(fixture->engine, &descriptor) ==
		STATUS_OK);
	for (;;) {
		struct pollfd poll_event = { descriptor, POLLIN, 0 };
		REQUIRE(poll(&poll_event, 1, WAIT_MS) == 1);
		struct generation_event event;
		bool available = false;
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
		return event.event_kind != GENERATION_EVENT_TOKEN;
	}
}

/* Whether a mixed run needs --prefill_prompt_chunks=1 to keep solo bits: a decoder's turn without reserved prefill
 * (no prefill_order head, no prefill_first) takes the rows of every ready owner, a prompt's chunk rows too; a decode
 * cap only gives the decoders rounds between chunks. */
static bool prompt_chunks_needed(uint32_t order, uint32_t first)
{
	return order == 0 && first == 0;
}

/* Whether every owner's token and logit events equal its solo run's. */
static bool mixed_run(const struct trace solo[SESSIONS], bool batch,
		      uint32_t depth, uint32_t order, uint32_t first,
		      uint32_t cap, uint32_t rounds, uint32_t short_owners,
		      uint32_t waiters, bool prompt_chunks)
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 };
	open_fixture(&fixture, batch, order, first, cap, depth, rounds, waiters,
		     prompt_chunks);
	submit(&fixture, 0);
	while (traces[0].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	for (uint32_t slot = 1; slot < short_owners; slot++)
		submit(&fixture, slot);
	submit(&fixture, LONG_SLOT);
	uint32_t finals = 0;
	while (finals < short_owners + 1u)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	bool same = true;
	for (uint32_t slot = 0; slot < SESSIONS; slot++)
		if (slot < short_owners || slot == LONG_SLOT)
			same = same && solo[slot].count == traces[slot].count &&
			       memcmp(solo[slot].events, traces[slot].events,
				      solo[slot].count *
					      sizeof(solo[slot].events[0])) ==
				       0;
	printf("%s depth=%u order=%u first=%u cap=%u rounds=%u shorts=%u"
	       " waiters=%u prompt_chunks=%u largest=%u consecutive=%u"
	       " min_rounds=%u: %s\n",
	       batch ? "BATCH" : "THIN", depth, order, first, cap, rounds,
	       short_owners, waiters, prompt_chunks ? 1u : 0u,
	       fixture.largest_chunk, fixture.most_chunks,
	       fixture.fewest_chunk_rounds,
	       same ? "solo bits" : "parts from solo");
	if (cap != 0) {
		REQUIRE((fixture.largest_chunk == SLICE_ROWS ||
			 (waiters != 0 &&
			  fixture.largest_chunk == CHUNK_ROWS)) &&
			fixture.most_chunks == 1u);
		if (decode_share != 0)
			REQUIRE(fixture.during_prefill[0] >=
				SHARE_ROUNDS_LEAST * LONG_PROMPT / SLICE_ROWS);
		if (short_owners == 1u)
			REQUIRE(fixture.fewest_chunk_rounds != UINT32_MAX &&
				fixture.fewest_chunk_rounds >= rounds);
		for (uint32_t slot = 0; slot < short_owners; slot++) {
			printf("short%u during prefill=%u max_chunk_gap=%u\n",
			       slot, fixture.during_prefill[slot],
			       fixture.most_waiting_chunks[slot]);
			REQUIRE(fixture.during_prefill[slot] != 0 &&
				fixture.most_waiting_chunks[slot] <=
					SHORT_OWNERS + PIPELINE_DEPTH);
		}
	} else {
		/* The old ordered THIN path can starve the prompt until decode finishes. */
		REQUIRE(fixture.largest_chunk == 0 ||
			fixture.largest_chunk == CHUNK_ROWS);
		if (first != 0)
			REQUIRE(fixture.most_chunks > 1u);
	}
	return same;
}

/* prefill_prompt_chunks: only the decoders and the prompt are ready. Landing a prompt flight must not consume an
 * emitting decoder's next turn, and a decoders' step that passes over the chunk-ready prompt leaves it the next turn,
 * wherever its slot lies among theirs: each decoder draws once between two chunks. One decoder in both slot orders
 * (the warm arrival shifted by one token exercises both round-robin phases), and decoders on both sides of the
 * prompt's slot, which a walk from any decoder wraps over. */
static void guarded_decoder_run(bool batch, uint32_t long_slot,
				const uint32_t *decoders,
				uint32_t decoder_count, uint32_t warm_tokens)
{
	struct fixture fixture;
	struct trace solo[SESSIONS] = { 0 };
	for (uint32_t owner = 0; owner <= decoder_count; owner++) {
		open_fixture(&fixture, batch, 0, 0, 0, 1, 1, 0, false);
		fixture.long_slot = long_slot;
		submit(&fixture,
		       owner < decoder_count ? decoders[owner] : long_slot);
		while (!take(&fixture, solo)) {
		}
		close_fixture(&fixture);
	}
	struct trace traces[SESSIONS] = { 0 };
	open_fixture(&fixture, batch, 0, 0, 0, 1, 1, 0, true);
	fixture.long_slot = long_slot;
	for (uint32_t owner = 0; owner < decoder_count; owner++) {
		submit(&fixture, decoders[owner]);
		while (traces[decoders[owner]].count < warm_tokens)
			REQUIRE(!take(&fixture, traces));
	}
	submit(&fixture, long_slot);
	uint32_t finals = 0;
	while (finals < decoder_count + 1u)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	for (uint32_t owner = 0; owner <= decoder_count; owner++) {
		const uint32_t slot = owner < decoder_count ? decoders[owner] :
							      long_slot;
		REQUIRE(solo[slot].count == traces[slot].count &&
			memcmp(solo[slot].events, traces[slot].events,
			       solo[slot].count *
				       sizeof(solo[slot].events[0])) == 0);
	}
	REQUIRE(fixture.long_started && fixture.long_drawn &&
		fixture.had_chunk);
	REQUIRE(fixture.largest_chunk == CHUNK_ROWS);
	REQUIRE(fixture.most_chunks == 1u &&
		fixture.fewest_chunk_rounds != UINT32_MAX &&
		fixture.fewest_chunk_rounds >= 1u);
	for (uint32_t owner = 0; owner < decoder_count; owner++) {
		const uint32_t slot = decoders[owner];
		printf("guarded %s first0/order0/cap0 depth1 decoder%u of %u prompt%u"
		       " warm%u during=%u chunk_gap=%u min_rounds=%u\n",
		       batch ? "BATCH" : "THIN", slot, decoder_count, long_slot,
		       warm_tokens, fixture.during_prefill[slot],
		       fixture.most_waiting_chunks[slot],
		       fixture.fewest_chunk_rounds);
		REQUIRE(fixture.during_prefill[slot] != 0);
		REQUIRE(fixture.most_waiting_chunks[slot] == 1u);
	}
}

/* Two equal prompts submitted together beside a decoder (slot 0), one in the slot right after the decoder's: they
 * take chunks in turn, so when one draws its first token the other has at most BEHIND_ROWS_MOST rows still to run
 * (owner, 4 Nov 2026: concurrent prefills are never serialised), on every path, and where the run keeps solo bits
 * (prompt_chunks_needed) each keeps its solo token and logit events. With a decode cap and no prompt head (order
 * 0) a decode round once moved the round's cursor to the slot after the decoder's, so that prompt took every chunk
 * and the other waited for its whole prompt. */
static void concurrent_prompts_run(uint32_t depth, uint32_t order, uint32_t cap,
				   bool prompt_chunks)
{
	const uint32_t slots[] = { 0u, SECOND_LONG_SLOT, LONG_SLOT };
	const uint32_t slot_count = sizeof(slots) / sizeof(slots[0]);
	struct fixture fixture;
	struct trace solo[SESSIONS] = { 0 };
	for (uint32_t owner = 0; owner < slot_count; owner++) {
		open_fixture(&fixture, false, 0, 0, 0, 1, 1, 0, false);
		fixture.second_slot = SECOND_LONG_SLOT;
		submit(&fixture, slots[owner]);
		while (!take(&fixture, solo)) {
		}
		close_fixture(&fixture);
	}
	struct trace traces[SESSIONS] = { 0 };
	open_fixture(&fixture, false, order, 0, cap, depth, 1u, 0,
		     prompt_chunks);
	fixture.second_slot = SECOND_LONG_SLOT;
	submit(&fixture, 0);
	while (traces[0].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	submit(&fixture, SECOND_LONG_SLOT);
	submit(&fixture, LONG_SLOT);
	uint32_t finals = 0;
	while (finals < slot_count)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	for (uint32_t owner = 0;
	     owner < slot_count &&
	     (prompt_chunks || !prompt_chunks_needed(order, 0));
	     owner++) {
		const uint32_t slot = slots[owner];
		REQUIRE(solo[slot].count == traces[slot].count &&
			memcmp(solo[slot].events, traces[slot].events,
			       solo[slot].count *
				       sizeof(solo[slot].events[0])) == 0);
	}
	const uint32_t first = fixture.drawn_steps[SECOND_LONG_SLOT],
		       second = fixture.drawn_steps[LONG_SLOT];
	printf("concurrent prompts depth=%u order=%u cap=%u prompt_chunks=%u"
	       " drawn at steps %u/%u of %u, the other's rows behind %u\n",
	       depth, order, cap, prompt_chunks ? 1u : 0u, first, second,
	       fixture.front_steps, fixture.behind_rows);
	REQUIRE(first != 0 && second != 0 &&
		fixture.behind_rows <= BEHIND_ROWS_MOST);
}

/* mixed_run with a lane at PIPELINE_DEPTH, and what its card saw. The decoders start from the highest slot down, so
 * that the turn after the last one's prompt is another decoder's when the long prompt arrives. */
static bool lane_run(const struct trace solo[SESSIONS], uint32_t order,
		     uint32_t first, bool prompt_chunks)
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 };
	open_fixture(&fixture, false, order, first, 0, PIPELINE_DEPTH, 1u, 0,
		     prompt_chunks);
	for (uint32_t slot = SHORT_OWNERS; slot-- != 0;) {
		submit(&fixture, slot);
		while (traces[slot].count < WARM_TOKENS)
			REQUIRE(!take(&fixture, traces));
	}
	submit(&fixture, LONG_SLOT);
	uint32_t finals = 0;
	while (finals < SESSIONS)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	bool same = true;
	for (uint32_t slot = 0; slot < SESSIONS; slot++)
		same = same && solo[slot].count == traces[slot].count &&
		       memcmp(solo[slot].events, traces[slot].events,
			      solo[slot].count *
				      sizeof(solo[slot].events[0])) == 0;
	printf("lane beside=%u images=%u order=%u first=%u prompt_chunks=%u largest=%u"
	       " consecutive=%u: %s; during prefill",
	       lane_beside, takes_images ? 1u : 0u, order, first,
	       prompt_chunks ? 1u : 0u, fixture.largest_chunk,
	       fixture.most_chunks, same ? "solo bits" : "parts from solo");
	uint32_t drawn = 0;
	for (uint32_t slot = 0; slot < SHORT_OWNERS; slot++) {
		drawn += fixture.during_prefill[slot];
		printf(" %u", fixture.during_prefill[slot]);
	}
	printf("\n");
	REQUIRE(fixture.largest_chunk == CHUNK_ROWS);
	REQUIRE(drawn != 0);
	return same;
}

/* Prompts without images that come together beside one decoder of a lane, on a driver with an image encoder: their
 * images turns, each of no work, wait for no step of the decoder's, and their first rows take off beside its next. */
static void prompts_together_run(const struct trace solo[SESSIONS])
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 };
	lane_beside = 1u;
	takes_images = true;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	submit(&fixture, 0);
	while (traces[0].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	atomic_store(&fixture.is_held, true);
	const struct timespec pause = { 0, DELAY_NS };
	while (!atomic_load(&fixture.is_awaiting))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	for (uint32_t slot = 1; slot < SESSIONS; slot++)
		submit(&fixture, slot);
	atomic_store(&fixture.is_held, false);
	uint32_t finals = 0;
	while (finals < SESSIONS)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	lane_beside = 0;
	takes_images = false;
	for (uint32_t slot = 0; slot < SESSIONS; slot++)
		REQUIRE(solo[slot].count == traces[slot].count &&
			memcmp(solo[slot].events, traces[slot].events,
			       solo[slot].count *
				       sizeof(solo[slot].events[0])) == 0);
	printf("prompts together beside a lane's decoder: %u draws of its before their first row\n",
	       fixture.awaited_draws);
	REQUIRE(!fixture.is_awaiting &&
		fixture.awaited_draws <= AWAITED_DRAWS_MOST);
}

/* A decode lane: decoders beside one prompt and beside two, at every order, first and bound of the lane's steps, with
 * and without --prefill_prompt_chunks: the lane takes every decoder's step, so a prompt's chunks stay whole and every
 * owner keeps solo bits whatever the order; a decoder draws while the prompt is read; the prompt is not starved, nor
 * with an image encoder, whose turn every command waits for. */
static void lane_runs(const struct trace solo[SESSIONS])
{
	for (uint32_t run = 0; run < SWITCH_VALUES * PIPELINE_DEPTH; run++) {
		lane_beside = run / SWITCH_VALUES + 1u;
		takes_images = run % SWITCH_VALUES != 0;
		for (uint32_t order = 0; order <= PREFILL_ORDER_SHORTEST;
		     order++)
			for (uint32_t first = 0; first < SWITCH_VALUES; first++)
				for (uint32_t chunked = 0;
				     chunked < SWITCH_VALUES; chunked++)
					REQUIRE(lane_run(solo, order, first,
							 chunked != 0));
		for (uint32_t order = 0; order <= PREFILL_ORDER_SHORTEST;
		     order += PREFILL_ORDER_SHORTEST)
			concurrent_prompts_run(PIPELINE_DEPTH, order, 0u, true);
	}
	lane_beside = 0;
	takes_images = false;
}

/* prefill_decode_share: a chunk lasts a hundred launches of a decode round, so as much time again holds many of them
 * even on a busy host; every owner keeps solo bits, at one round and at BURST_ROUNDS as the least. */
static void share_runs(const struct trace solo[SESSIONS])
{
	decode_share = TEST_SHARE;
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t order = 0; order <= PREFILL_ORDER_SHORTEST;
		     order += PREFILL_ORDER_SHORTEST)
			for (uint32_t owners = 1; owners <= SHORT_OWNERS;
			     owners += SHORT_OWNERS - 1u)
				REQUIRE(mixed_run(
					solo, batch != 0,
					batch != 0 ? 1u : PIPELINE_DEPTH, order,
					1, SLICE_ROWS, 1u, owners, 0, false));
	decode_share = 0;
}

/* One prompt of kept_prefixes_run on KEPT_SLOT behind its kept tokens, to its final event. */
static struct trace kept_run(struct fixture *fixture, uint32_t length,
			     uint32_t kept)
{
	struct trace traces[SESSIONS] = { 0 };
	struct trace *const own = &traces[KEPT_SLOT];
	const struct generation_command_record command = {
		.new_token_ids = prompt + kept,
		.session_slot = KEPT_SLOT,
		.kept_token_count = kept,
		.new_token_count = length - kept,
		.generated_token_limit = KEPT_LIMIT,
		.sampler_top_p = 1.0f,
		.request_tag = KEPT_SLOT + 1u
	};
	REQUIRE(engine_submit(fixture->engine, &command) == STATUS_OK);
	while (own->count == 0 || own->events[own->count - 1u].event_kind ==
					  GENERATION_EVENT_TOKEN)
		(void)take(fixture, traces);
	return *own;
}

/* What the server keeps for a prompt behind held_count of a slot's tokens (server.c's server_prefix_kept, whose own
 * test is prefix_boundary_test): whole pairs of their common beginning, all of them from reuse_tokens on, fewer only as
 * engine_thin_prefix gives them of the thin ones. */
static uint32_t kept_of(const struct fixture *fixture,
			const struct session_state *state, const uint32_t *held,
			uint32_t held_count, uint32_t length,
			uint32_t reuse_tokens)
{
	uint32_t common = 0;
	while (common < held_count && common + 1u < length &&
	       held[common] == prompt[common])
		common++;
	common -= common % test_engine_model_numbers.kept_granule;
	return common >= reuse_tokens ?
		       common :
		       engine_thin_prefix(fixture->engine, length,
					  common < state->thin_count ?
						  common :
						  state->thin_count);
}

/* Every ordered pair of prompts of these lengths, one behind the other on one slot, all with the same first tokens,
 * the server's rule choosing the kept ones. With --prefix_reuse_tokens at a chunk's rows each prompt has its cold
 * read's tokens and logits wherever fewer are kept, and a short one sent again is not read again whole; with 0
 * (v0.0.15: any prefix) a short prompt behind one that began with a chunk parts from its cold read. */
static void kept_prefixes_run(bool batch, uint32_t depth, uint32_t reuse_tokens)
{
	static const uint32_t lengths[KEPT_PROMPTS] = { 3u,  19u, 40u, 41u,
							43u, 64u, 65u, 100u };
	/* what the same prompt keeps of itself: up to its last row, or a pair sooner where that row would run alone and
	 * the cold read's last step has more; 65 and 100 keep a chunk's rows or more */
	static const uint32_t repeated[KEPT_PROMPTS] = { 0u,  16u, 38u, 40u,
							 40u, 62u, 64u, 98u };
	static uint32_t held[CONTEXT];
	struct trace cold[KEPT_PROMPTS];
	struct fixture fixture;
	lone_head = !batch;
	for (uint32_t index = 0; index < KEPT_PROMPTS; index++) {
		open_fixture(&fixture, batch, 0, 0, 0, depth, 1, 0, true);
		cold[index] = kept_run(&fixture, lengths[index], 0);
		close_fixture(&fixture);
	}
	open_fixture(&fixture, batch, 0, 0, 0, depth, 1, 0, true);
	struct session_state state = { 0 };
	uint32_t held_count = 0, parted = 0, before = KEPT_PROMPTS;
	for (uint32_t run = 0; run < KEPT_PAIR * KEPT_PROMPTS * KEPT_PROMPTS;
	     run++) {
		const uint32_t pair = run / KEPT_PAIR;
		const uint32_t index = run % KEPT_PAIR == 0 ?
					       pair / KEPT_PROMPTS :
					       pair % KEPT_PROMPTS;
		const uint32_t length = lengths[index],
			       kept = kept_of(&fixture, &state, held,
					      held_count, length, reuse_tokens);
		const struct trace warm = kept_run(&fixture, length, kept);
		const bool same = warm.count == cold[index].count &&
				  memcmp(warm.events, cold[index].events,
					 warm.count * sizeof(warm.events[0])) ==
					  0;
		parted += same ? 0u : 1u;
		if (reuse_tokens != 0) {
			REQUIRE(same || kept >= STEP_WIDE_LEAST_ROWS);
			REQUIRE(index != before || kept == repeated[index]);
		}
		before = index;
		REQUIRE(engine_session_state(fixture.engine, KEPT_SLOT,
					     &state) == STATUS_OK);
		memcpy(held, prompt, length * sizeof(*held));
		for (uint32_t token = 0; token + 1u < warm.count; token++)
			held[length + token] = warm.events[token].token_id;
		held_count = warm.events[warm.count - 1u].session_token_count -
			     1u; /* its last token has not run */
	}
	close_fixture(&fixture);
	lone_head = false;
	printf("kept prefixes %s depth=%u prefix_reuse_tokens=%u: %u of %u prompts part from their cold read\n",
	       batch ? "BATCH" : "THIN", depth, reuse_tokens, parted,
	       KEPT_PAIR * KEPT_PROMPTS * KEPT_PROMPTS);
	REQUIRE(reuse_tokens != 0 || parted != 0);
}

int main(void)
{
	for (uint32_t row = 0; row < LONG_PROMPT; row++)
		prompt[row] = row % END_TOKEN;
	struct fixture fixture;
	struct trace solo[SESSIONS] = { 0 };
	for (uint32_t slot = 0; slot < SESSIONS; slot++) {
		open_fixture(&fixture, false, 0, 0, 0, 1, 1, 0, false);
		submit(&fixture, slot);
		while (!take(&fixture, solo)) {
		}
		close_fixture(&fixture);
	}
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t depth = 1;
		     depth <= (batch != 0 ? 1u : PIPELINE_DEPTH); depth++)
			for (uint32_t order = 0;
			     order <= PREFILL_ORDER_SHORTEST; order++)
				for (uint32_t first = 0; first < SWITCH_VALUES;
				     first++)
					for (uint32_t capped = 0;
					     capped < SWITCH_VALUES; capped++)
						for (uint32_t burst = 0;
						     burst <
						     (capped != 0 ?
							      SWITCH_VALUES :
							      1u);
						     burst++)
							REQUIRE(mixed_run(
								solo,
								batch != 0,
								depth, order,
								first,
								capped != 0 ?
									SLICE_ROWS :
									0u,
								burst != 0 ?
									BURST_ROUNDS :
									1u,
								SHORT_OWNERS, 0,
								prompt_chunks_needed(
									order,
									first)));
	for (uint32_t order = 0; order <= PREFILL_ORDER_SHORTEST; order++)
		for (uint32_t first = 0; first < SWITCH_VALUES; first++)
			REQUIRE(mixed_run(solo, false, PIPELINE_DEPTH, order,
					  first, SLICE_ROWS, BURST_ROUNDS, 1, 0,
					  prompt_chunks_needed(order, first)));
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t order = 0; order <= PREFILL_ORDER_SHORTEST;
		     order++)
			for (uint32_t first = 0; first < SWITCH_VALUES;
			     first++) {
				REQUIRE(mixed_run(
					solo, batch != 0,
					batch != 0 ? 1u : PIPELINE_DEPTH, order,
					first, SLICE_ROWS, BURST_ROUNDS,
					SHORT_OWNERS, 1,
					prompt_chunks_needed(order, first)));
				if (batch == 0)
					REQUIRE(mixed_run(
						solo, false, PIPELINE_DEPTH,
						order, first, SLICE_ROWS,
						BURST_ROUNDS, 1, 1,
						prompt_chunks_needed(order,
								     first)));
			}
	/* the hazard prompt_chunks_needed names: without reserved prefill a decoders' step takes the prompt's chunk
	 * rows at --prefill_prompt_chunks=0 (a TP split's THIN default before 7 Dec 2026), and the prompt parts from
	 * solo; with a decode cap the chunks' round (13 Dec 2026) gives a prompt's chunks steps of their own, so that
	 * case is printed, not held to part */
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t depth = 1;
		     depth <= (batch != 0 ? 1u : PIPELINE_DEPTH); depth++) {
			REQUIRE(!mixed_run(solo, batch != 0, depth, 0, 0, 0u, 1,
					   SHORT_OWNERS, 0, false));
			(void)mixed_run(solo, batch != 0, depth, 0, 0,
					SLICE_ROWS, 1, SHORT_OWNERS, 0, false);
		}
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++) {
		for (uint32_t swapped = 0; swapped < SWITCH_VALUES; swapped++)
			for (uint32_t phase = 0; phase < SWITCH_VALUES;
			     phase++) {
				const uint32_t decoder =
					swapped != 0 ? LONG_SLOT : 0u;
				guarded_decoder_run(
					batch != 0,
					swapped != 0 ? 0u : LONG_SLOT, &decoder,
					1u, WARM_TOKENS + phase);
			}
		guarded_decoder_run(batch != 0, AMID_LONG_SLOT, amid_decoders,
				    sizeof(amid_decoders) /
					    sizeof(amid_decoders[0]),
				    WARM_TOKENS);
	}
	for (uint32_t depth = 1; depth <= PIPELINE_DEPTH; depth++)
		for (uint32_t capped = 0; capped < SWITCH_VALUES; capped++) {
			/* --prefill_prompt_chunks is 0 or 1 (cli_options.c; above 1 the engine refuses): both */
			for (uint32_t chunked = 0; chunked < SWITCH_VALUES;
			     chunked++) {
				concurrent_prompts_run(
					depth, 0, capped != 0 ? SLICE_ROWS : 0u,
					chunked != 0);
				concurrent_prompts_run(
					depth, PREFILL_ORDER_SHORTEST,
					capped != 0 ? SLICE_ROWS : 0u,
					chunked != 0);
			}
		}
	lane_runs(solo);
	prompts_together_run(solo);
	share_runs(solo);
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t depth = 1;
		     depth <= (batch != 0 ? 1u : PIPELINE_DEPTH); depth++) {
			kept_prefixes_run(batch != 0, depth,
					  STEP_WIDE_LEAST_ROWS);
			kept_prefixes_run(batch != 0, depth, 0);
		}
	puts("prefill_interleave_test: solo token/logit events preserved (a row's bits its program's forms) and "
	     "decoders progress in all orders");
	return 0;
}
