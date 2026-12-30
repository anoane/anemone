/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Host-backed BATCH scheduling and all-owner publication. Main alone executes this fixture. */
#include <inttypes.h>
#include <math.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/runtime/scheduler/scheduler_internal.h"
#include "support/batch_fixture.h"
#include "engine/runtime/step/step_driver.h"
#include "engine/runtime/step/step_validation.h"
#include "support/byte_identity.h"
#include "support/engine_model_numbers.h"
#include "support/step_model_numbers.h"

#define OWNERS 8u
#define DRAFTS 5u
#define ROWS (OWNERS * (DRAFTS + 1u))
#define CONTEXT 256u
#define PROMPT 17u
#define LIMIT 112u
#define EVENTS 256u
#define WAIT_MS 5000
#define SNAPSHOT_TOKENS 32u
#define NUMBERLESS_POSITION 40u
#define COST_SESSION_MODE 11u
#define COST_SINGLE_ROWS (DRAFTS + 1u)
#define COST_SHARED_OWNERS 2u
#define COST_GENERATED_TOKENS 32u
#define COST_ORDINARY_PRICE_US 1000u
#define COST_SPECULATIVE_PRICE_US 10000u
#define STEP_DELAY_NS 1000000u
#define TEMPERATURE 0.7f
#define SHORT_CONTEXT 48
#define LAST_OWNER 7
/* A prompt token of each slot: (slot * PROMPT_SLOT_STRIDE + token * PROMPT_TOKEN_STRIDE) % PROMPT_TOKEN_RANGE. */
#define PROMPT_SLOT_STRIDE 31u
#define PROMPT_TOKEN_STRIDE 13u
#define PROMPT_TOKEN_RANGE 256u
/* Row 1 at position 2 of three rows: a gap in the positions. */
#define GAP_POSITION 2
#define GAP_ROWS 3
/* A round offset this far past the result: the legacy 88 B result fits, a 64-row BATCH result does not. */
#define LEGACY_ROUND_OFFSET 256u
/* The prepared row buckets, and the owner counts whose DRAFTS anchors need the small and middle one. */
enum program_bucket {
	BUCKET_SMALL,
	BUCKET_MIDDLE,
	BUCKET_BATCH,
	BUCKET_FULL,
	BUCKETS
};
#define SMALL_BUCKET_ROWS 12
#define MIDDLE_BUCKET_ROWS 24
#define LARGE_BUCKET_ROWS 64
#define SMALL_BUCKET_OWNERS 2
#define MIDDLE_BUCKET_OWNERS 3
#define PIPELINE_TOO_DEEP 2
/* The snapshot saves session SAVED_SLOT and loads it into LOADED_SLOT; both continue with one more token. */
#define SAVED_SLOT 3u
#define LOADED_SLOT 4u
#define SNAPSHOT_TAG 99
#define CONTINUED_SESSIONS 2
#define CONTINUED_TOKEN 11
#define CONTINUED_SEED 19
#define CONTINUED_LIMIT 40
/* Two owners on two prompts' rows; the first is cancelled, the second (request tag 2) survives. */
#define CANCEL_OWNERS 2
#define CANCEL_ROWS 12
#define SURVIVOR_TAG 2
/* More sessions open than a step takes (turns_run), alone or with one-token requests on the last TURNS_SHORT_SLOTS
 * slots, one behind the other; with two sessions cancelled; and with a second turn behind each one's kept tokens. */
#define MANY_OWNERS STEP_BATCH_MOST_SLOTS
#define TURNS_SHORT_SLOTS 2u
#define TURNS_SHORTS_LEAST 8u
#define TURNS_CANCELLED_FIRST 3u
#define TURNS_CANCELLED_SECOND 12u
#define TURNS_CANCEL_TOKENS 5u
#define TURNS_KEPT_CASES 4u
#define TURNS_FEW_ROWS \
	6u /* a step of fewer rows than STEP_BATCH_MAXIMUM_SESSIONS */
#define TURNS_TWO_STEPS \
	(2u * STEP_BATCH_MAXIMUM_SESSIONS) /* sessions that fill two steps */
enum turns_beside {
	TURNS_ALONE,
	TURNS_SHORTS,
	TURNS_CANCELS,
	TURNS_AGAIN,
	TURNS_CASES
};
#define REQUIRE(condition)                                             \
	do {                                                           \
		if (!(condition)) {                                    \
			(void)fprintf(stderr, "%s:%d: %s\n", __FILE__, \
				      __LINE__, #condition);           \
			exit(1);                                       \
		}                                                      \
	} while (0)

struct trace {
	struct generation_event events[EVENTS];
	uint32_t count;
};
static uint32_t prompt[MANY_OWNERS][PROMPT];
static struct draft_policy_record policy;
static const uint32_t script[] = { TEST_BATCH_END_TOKEN };
static const uint32_t *const scripts[] = { script };

static struct inference_engine *open_engine(uint32_t owners, uint32_t rows,
					    uint32_t drafts, uint32_t context)
{
	struct inference_engine *engine = NULL;
	test_batch_set_batch(true);
	test_batch_set_cone(0);
	test_batch_set_interleaved(0);
	test_batch_set_ring(TEST_BATCH_STATE_POSITIONS, TEST_BATCH_WINDOW);
	test_batch_set_function_model(true, 0);
	test_batch_set_function_end(UINT32_MAX);
	test_batch_set_engine(owners, 1, rows, drafts);
	test_batch_set_device_block(DRAFTS);
	test_batch_set_device_draft(drafts != 0, DRAFTS);
	test_batch_set_draft_policy(&policy, 0);
	REQUIRE(test_batch_open(context, scripts, 1, &engine) == STATUS_OK);
	test_batch_set_step_delay(STEP_DELAY_NS);
	return engine;
}

static struct generation_command_record command(uint32_t slot, uint32_t owner,
						float temperature)
{
	return (struct generation_command_record){
		.new_token_ids = prompt[owner],
		.sampler_seed = owner,
		.session_slot = slot,
		.new_token_count = PROMPT,
		.generated_token_limit = LIMIT,
		.sampler_temperature = temperature,
		.sampler_top_p = 1.0f,
		.request_tag = owner + 1u
	};
}

static struct generation_event next_event(struct inference_engine *engine)
{
	int descriptor = -1;
	REQUIRE(engine_event_descriptor(engine, &descriptor) == STATUS_OK);
	for (;;) {
		struct pollfd entry = { descriptor, POLLIN, 0 };
		REQUIRE(poll(&entry, 1, WAIT_MS) == 1);
		bool available = false;
		struct generation_event event = { 0 };
		REQUIRE(engine_next_event(engine, &event, &available) ==
			STATUS_OK);
		if (available)
			return event;
	}
}

static void collect(struct inference_engine *engine, uint32_t owners,
		    struct trace *traces)
{
	uint32_t finals = 0;
	while (finals != owners) {
		const struct generation_event event = next_event(engine);
		REQUIRE(event.request_tag != 0 &&
			event.request_tag <= MANY_OWNERS);
		struct trace *const trace = &traces[event.request_tag - 1u];
		REQUIRE(trace->count < EVENTS);
		trace->events[trace->count++] = event;
		finals += event.event_kind != GENERATION_EVENT_TOKEN ? 1u : 0u;
	}
}

static void same(const struct trace *first, const struct trace *second,
		 const char *phase, uint32_t owner)
{
	if (first->count != second->count)
		(void)fprintf(
			stderr,
			"BATCH identity phase=%s owner=%u reference_count=%u candidate_count=%u\n",
			phase, owner, first->count, second->count);
	const uint32_t count = first->count < second->count ? first->count :
							      second->count;
	for (uint32_t index = 0; index < count; index++) {
		if (!bytes_identical(&first->events[index],
				     &second->events[index],
				     sizeof(first->events[index]))) {
			const struct generation_event
				*const a = &first->events[index],
				       *const b = &second->events[index];
			(void)fprintf(
				stderr,
				"BATCH identity phase=%s owner=%u event=%u ref(kind=%u token=%u pos=%u status=%u) "
				"candidate(kind=%u token=%u pos=%u status=%u)\n",
				phase, owner, index, a->event_kind, a->token_id,
				a->session_token_count, a->status,
				b->event_kind, b->token_id,
				b->session_token_count, b->status);
			break;
		}
	}
	REQUIRE(first->count == second->count);
	REQUIRE(memcmp(first->events, second->events,
		       first->count * sizeof(first->events[0])) == 0);
}

static void driver_admission(void)
{
	struct inference_engine *const engine =
		open_engine(OWNERS, STEP_BATCH_MAXIMUM_ROWS, DRAFTS, CONTEXT);
	struct step_driver *const driver = test_batch_driver();
	struct step_row_record rows[STEP_BATCH_MAXIMUM_ROWS];
	for (uint32_t row = 0; row < STEP_BATCH_MAXIMUM_ROWS; row++)
		rows[row] = (struct step_row_record){ (int32_t)(row % OWNERS),
						      1, row / OWNERS, 0 };
	REQUIRE(step_rows_check(driver, rows, STEP_BATCH_MAXIMUM_ROWS, true) ==
		STATUS_OK);
	driver->round_domain_attached = false;
	REQUIRE(step_rows_check(driver, rows, 1, true) ==
		STATUS_INVALID_ARGUMENT);
	REQUIRE(step_rounds_domain_attach(driver, TEST_BATCH_VOCABULARY,
					  TEST_BATCH_END_TOKEN) == STATUS_OK);
	rows[1].position = GAP_POSITION;
	REQUIRE(step_rows_check(driver, rows, GAP_ROWS, true) ==
		STATUS_INVALID_ARGUMENT);
	rows[1].position = 1;
	for (uint32_t row = 0; row < ROWS; row++)
		rows[row] = (struct step_row_record){
			(int32_t)(row % (DRAFTS + 1u)), 1, row / (DRAFTS + 1u),
			STEP_ROW_LOGITS |
				(row % (DRAFTS + 1u) == 0 ? STEP_ROW_DRAFTS :
							    STEP_ROW_PROPOSED)
		};
	REQUIRE(step_rows_check(driver, rows, ROWS, true) == STATUS_OK);
	rows[ROWS - 1u].flags |= STEP_ROW_DRAFTS;
	REQUIRE(step_rows_check(driver, rows, ROWS, true) ==
		STATUS_INVALID_ARGUMENT);
	rows[ROWS - 1u].flags = STEP_ROW_PROPOSED;
	REQUIRE(step_rows_check(driver, rows, ROWS, true) ==
		STATUS_INVALID_ARGUMENT);
	const struct execution_program *const original = driver->programs[1];
	struct execution_program program = *original;
	struct program_card_record card = original->cards[0];
	program.cards = &card;
	bool unsupported = false;
	REQUIRE(step_program_problem(&program, &program, driver->cards, NULL,
				     &unsupported) == NULL);
	card.round_offset = card.result_offset + LEGACY_ROUND_OFFSET;
	REQUIRE(step_program_problem(&program, &program, driver->cards, NULL,
				     &unsupported) != NULL);
	card = original->cards[0];
	card.round_offset = card.arena_byte_count - STEP_ROUND_BYTES;
	REQUIRE(step_program_problem(&program, &program, driver->cards, NULL,
				     &unsupported) != NULL);
	/* Different prepared row buckets must have enough walks for cold DRAFTS anchors too. */
	struct execution_program buckets[BUCKETS] = { *original, *original,
						      *original, *original };
	buckets[BUCKET_SMALL].row_count = SMALL_BUCKET_ROWS;
	buckets[BUCKET_MIDDLE].row_count = MIDDLE_BUCKET_ROWS;
	buckets[BUCKET_BATCH].row_count = LARGE_BUCKET_ROWS;
	buckets[BUCKET_FULL].row_count = LARGE_BUCKET_ROWS;
	buckets[BUCKET_FULL].kind = PROGRAM_FULL;
	const struct execution_program *bucket_pointers[] = {
		&buckets[BUCKET_SMALL], &buckets[BUCKET_MIDDLE],
		&buckets[BUCKET_BATCH], &buckets[BUCKET_FULL]
	};
	const struct execution_program **const retained = driver->programs;
	const uint32_t retained_count = driver->program_count;
	driver->programs = bucket_pointers;
	driver->program_count = BUCKETS;
	const uint32_t *graphs = NULL;
	for (uint32_t row = 0; row < OWNERS; row++)
		rows[row] = (struct step_row_record){
			0, 1, row, STEP_ROW_LOGITS | STEP_ROW_DRAFTS
		};
	REQUIRE(step_program_for_rows(driver, rows, OWNERS, &graphs) ==
		&buckets[BUCKET_BATCH]);
	REQUIRE(step_program_for_rows(driver, rows, MIDDLE_BUCKET_OWNERS,
				      &graphs) == &buckets[BUCKET_MIDDLE]);
	REQUIRE(step_program_for_rows(driver, rows, SMALL_BUCKET_OWNERS,
				      &graphs) == &buckets[BUCKET_SMALL]);
	for (uint32_t row = 0; row < STEP_BATCH_MAXIMUM_ROWS; row++)
		rows[row] = (struct step_row_record){ (int32_t)(row % OWNERS),
						      1, row / OWNERS, 0 };
	REQUIRE(step_program_for_rows(driver, rows, STEP_BATCH_MAXIMUM_ROWS,
				      &graphs) == &buckets[BUCKET_FULL]);
	driver->programs = retained;
	driver->program_count = retained_count;
	struct inference_engine *unchanged = engine;
	REQUIRE(engine_create(driver, &engine->description,
			      &test_engine_model_numbers,
			      STEP_BATCH_MAXIMUM_ROWS + 1u,
			      &unchanged) == STATUS_INVALID_ARGUMENT &&
		unchanged == engine);
	REQUIRE(driver->sequence == 0 && !driver->has_finished &&
		driver->last_rounds.valid_mask == 0);
	test_batch_close();
}

static void paired_runs(float temperature, uint32_t context)
{
	struct trace reference[OWNERS] = { 0 }, batched[OWNERS] = { 0 };
	for (uint32_t slot = 0; slot < OWNERS; slot++) {
		struct inference_engine *const engine =
			open_engine(OWNERS, 1, 0, context);
		const struct generation_command_record current =
			command(0, slot, temperature);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
		collect(engine, 1, reference);
		test_batch_close();
	}
	struct inference_engine *const engine =
		open_engine(OWNERS, ROWS, DRAFTS, context);
	REQUIRE(step_pipeline_start(test_batch_driver(), PIPELINE_TOO_DEEP) ==
		STATUS_INVALID_ARGUMENT);
	REQUIRE(step_pipeline_start(test_batch_driver(), 1) == STATUS_OK);
	REQUIRE(step_pipeline_start(test_batch_driver(), 1) ==
		STATUS_INVALID_ARGUMENT);
	for (uint32_t slot = 0; slot < OWNERS; slot++) {
		const struct generation_command_record current =
			command(slot, slot, temperature);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
	}
	collect(engine, OWNERS, batched);
	for (uint32_t slot = 0; slot < OWNERS; slot++) {
		(void)fprintf(
			stderr,
			"BATCH paired context=%u temperature=%g owner=%u\n",
			context, (double)temperature, slot);
		same(&reference[slot], &batched[slot], "paired", slot);
		struct draft_statistics statistics = { 0 };
		REQUIRE(engine_draft_statistics(engine, slot, &statistics,
						NULL) == STATUS_OK);
		REQUIRE(statistics.drawing_rounds != 0);
		if (context == CONTEXT)
			REQUIRE(statistics.source[DRAFT_DEVICE].rounds != 0);
	}
	if (context == CONTEXT) {
		REQUIRE(test_batch_maximum_rows() == ROWS);
		REQUIRE(batched[LAST_OWNER]
				.events[batched[LAST_OWNER].count - 1u]
				.event_kind ==
			GENERATION_EVENT_FINISHED_AT_END_TOKEN);
		REQUIRE(test_batch_device_rejections() == (1u << DRAFTS) - 1u);
	}
	test_batch_close();
}

static void late_corruption(void)
{
	struct trace traces[OWNERS] = { 0 };
	struct inference_engine *const engine =
		open_engine(OWNERS, ROWS, DRAFTS, CONTEXT);
	test_batch_set_batch_fault(OWNERS - 1u);
	for (uint32_t slot = 0; slot < OWNERS; slot++) {
		const struct generation_command_record current =
			command(slot, slot, TEMPERATURE);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
	}
	collect(engine, OWNERS, traces);
	REQUIRE(test_batch_maximum_rows() == ROWS);
	const struct step_driver *const driver = test_batch_driver();
	for (uint32_t slot = 0; slot < OWNERS; slot++) {
		const uint32_t anchor = test_batch_fault_anchor(slot);
		REQUIRE(anchor != UINT32_MAX);
		const struct trace *const trace = &traces[slot];
		REQUIRE(trace->count != 0);
		REQUIRE(trace->events[trace->count - 1u].event_kind ==
			GENERATION_EVENT_FAILED);
		/* no token past the anchor's position: the anchor row's own token (position anchor, the session
		 * holding anchor + 1 tokens) came from the step before, which landed, and streams; the cards ran
		 * the positions before it alone (the driver's count) */
		for (uint32_t event = 0; event < trace->count; event++)
			if (trace->events[event].event_kind ==
			    GENERATION_EVENT_TOKEN)
				REQUIRE(trace->events[event]
						.session_token_count <=
					anchor + 1u);
		REQUIRE(engine->slots[slot].reach_count ==
			test_batch_fault_reach(slot));
		REQUIRE(driver->token_counts[slot] <= anchor);
	}
	test_batch_close();
}

/* A row of no number in a shared step (its token 0 and a logit that is none): every owner fails with the engine, and no
 * token of it goes out. */
static void numberless_row(void)
{
	struct trace traces[OWNERS] = { 0 };
	struct inference_engine *const engine =
		open_engine(OWNERS, ROWS, DRAFTS, CONTEXT);
	test_batch_set_numberless_position(NUMBERLESS_POSITION);
	/* every owner admitted before the row can come: a failed engine takes no command */
	test_batch_hold_first_step(true);
	for (uint32_t slot = 0; slot < OWNERS; slot++) {
		const struct generation_command_record current =
			command(slot, slot, TEMPERATURE);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
		REQUIRE(slot != 0 || test_batch_wait_first_step());
	}
	test_batch_hold_first_step(false);
	collect(engine, OWNERS, traces);
	for (uint32_t slot = 0; slot < OWNERS; slot++) {
		const struct trace *const trace = &traces[slot];
		REQUIRE(trace->count != 0);
		const struct generation_event final =
			trace->events[trace->count - 1u];
		REQUIRE(final.event_kind == GENERATION_EVENT_FAILED &&
			final.status == STATUS_DEVICE_ERROR);
		for (uint32_t event = 0; event + 1u < trace->count; event++)
			REQUIRE(isfinite(trace->events[event].logit) &&
				trace->events[event].session_token_count <=
					NUMBERLESS_POSITION + 1u);
	}
	REQUIRE(engine_failure(engine) == STATUS_DEVICE_ERROR);
	test_batch_close();
}

static struct generation_event session(struct inference_engine *engine,
				       const struct session_command *operation)
{
	REQUIRE(engine_session(engine, operation) == STATUS_OK);
	const struct generation_event event = next_event(engine);
	REQUIRE(event.request_tag == operation->request_tag);
	REQUIRE(event.event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT);
	return event;
}

static void snapshots_and_cancel(void)
{
	struct trace traces[OWNERS] = { 0 };
	struct inference_engine *engine =
		open_engine(OWNERS, ROWS, DRAFTS, CONTEXT);
	for (uint32_t slot = 0; slot < OWNERS; slot++) {
		const struct generation_command_record current =
			command(slot, slot, TEMPERATURE);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
	}
	collect(engine, OWNERS, traces);
	uint32_t prefix[SNAPSHOT_TOKENS];
	memcpy(prefix, prompt[SAVED_SLOT], sizeof(prompt[SAVED_SLOT]));
	for (uint32_t token = PROMPT; token < SNAPSHOT_TOKENS; token++)
		prefix[token] =
			traces[SAVED_SLOT].events[token - PROMPT].token_id;
	char path[] = "/tmp/anemone_batch_snapshot_XXXXXX";
	const int descriptor = mkstemp(path);
	REQUIRE(descriptor >= 0 && unlink(path) == 0);
	struct session_state state = { 0 };
	REQUIRE(engine_session_state(engine, SAVED_SLOT, &state) == STATUS_OK);
	const struct session_command save = { .descriptor = descriptor,
					      .session_slot = SAVED_SLOT,
					      .token_count = SNAPSHOT_TOKENS,
					      .operation = SESSION_SAVE,
					      .request_tag = SNAPSHOT_TAG };
	(void)session(engine, &save);
	unsigned char saved[SNAPSHOT_TOKENS];
	memcpy(saved, test_batch_slot_state(SAVED_SLOT), sizeof(saved));
	REQUIRE(lseek(descriptor, 0, SEEK_SET) == 0);
	const struct session_command load = { .token_ids = prefix,
					      .descriptor = descriptor,
					      .session_slot = LOADED_SLOT,
					      .token_count = SNAPSHOT_TOKENS,
					      .operation = SESSION_LOAD,
					      .request_tag = SNAPSHOT_TAG,
					      .reach_count = state.reach_count,
					      .decoder_from =
						      state.decoder_from };
	(void)session(engine, &load);
	REQUIRE(memcmp(saved, test_batch_slot_state(LOADED_SLOT),
		       sizeof(saved)) == 0);
	REQUIRE(close(descriptor) == 0);
	struct trace continued[OWNERS] = { 0 };
	const uint32_t new_token = CONTINUED_TOKEN;
	for (uint32_t index = 0; index < CONTINUED_SESSIONS; index++) {
		const struct generation_command_record next = {
			.new_token_ids = &new_token,
			.sampler_seed = CONTINUED_SEED,
			.session_slot = index + SAVED_SLOT,
			.kept_token_count = SNAPSHOT_TOKENS,
			.new_token_count = 1,
			.generated_token_limit = CONTINUED_LIMIT,
			.sampler_temperature = TEMPERATURE,
			.sampler_top_p = 1.0f,
			.request_tag = index + 1u
		};
		REQUIRE(engine_submit(engine, &next) == STATUS_OK);
	}
	collect(engine, CONTINUED_SESSIONS, continued);
	for (uint32_t index = 0; index < continued[1].count; index++)
		continued[1].events[index].request_tag = 1;
	same(&continued[0], &continued[1], "snapshot", LOADED_SLOT);
	test_batch_close();

	memset(traces, 0, sizeof(traces));
	engine = open_engine(CANCEL_OWNERS, CANCEL_ROWS, DRAFTS, CONTEXT);
	for (uint32_t slot = 0; slot < CANCEL_OWNERS; slot++) {
		const struct generation_command_record current =
			command(slot, slot, TEMPERATURE);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
	}
	bool cancelled = false;
	uint32_t finals = 0;
	while (finals != CANCEL_OWNERS) {
		const struct generation_event event = next_event(engine);
		REQUIRE(event.request_tag == 1 ||
			event.request_tag == SURVIVOR_TAG);
		struct trace *const trace = &traces[event.request_tag - 1u];
		REQUIRE(trace->count < EVENTS);
		trace->events[trace->count++] = event;
		if (!cancelled && event.request_tag == 1 &&
		    event.event_kind == GENERATION_EVENT_TOKEN) {
			REQUIRE(engine_cancel(engine, 0) == STATUS_OK);
			cancelled = true;
		}
		finals += event.event_kind != GENERATION_EVENT_TOKEN ? 1u : 0u;
	}
	REQUIRE(cancelled &&
		traces[0].events[traces[0].count - 1u].event_kind ==
			GENERATION_EVENT_CANCELLED);
	struct trace survivor = traces[1];
	test_batch_close();
	memset(traces, 0, sizeof(traces));
	engine = open_engine(1, 1, 0, CONTEXT);
	const struct generation_command_record current =
		command(0, 1, TEMPERATURE);
	REQUIRE(engine_submit(engine, &current) == STATUS_OK);
	collect(engine, 1, traces);
	same(&survivor, &traces[1], "cancel-survivor", 1);
	test_batch_close();
}

static uint64_t personal_cost_observations(const struct command_cursor *cursor)
{
	uint64_t observations = 0;
	for (uint32_t tails = 0; tails <= 1u; tails++)
		for (uint32_t depth = 0; depth < DRAFT_DEPTH_COUNTS; depth++) {
			REQUIRE(cursor->session_costs[tails][depth]
						.observations == 0 ||
				cursor->session_costs[tails][depth]
						.estimate_us != 0);
			observations +=
				cursor->session_costs[tails][depth].observations;
		}
	return observations;
}

static uint64_t shared_cost_observations(const struct inference_engine *engine)
{
	uint64_t observations = 0;
	for (uint32_t rows = 0; rows <= SERVING_BATCH_COST_ROWS; rows++)
		for (uint32_t tails = 0; tails <= STEP_BATCH_MAXIMUM_SESSIONS;
		     tails++) {
			REQUIRE(engine->batch_shape_costs[rows][tails]
						.observations == 0 ||
				engine->batch_shape_costs[rows][tails]
						.estimate_us != 0);
			observations += engine->batch_shape_costs[rows][tails]
						.observations;
		}
	return observations;
}

/* These are execution samples from the real worker/driver boundary, not synthetic cost observations. */
static void measured_cost_integration(void)
{
	static const uint32_t step_costs[SERVING_BATCH_COSTS] = {
		COST_ORDINARY_PRICE_US, COST_SPECULATIVE_PRICE_US
	};
	static struct draft_cost_cell retained[SERVING_BATCH_COST_ROWS + 1u]
					      [STEP_BATCH_MAXIMUM_SESSIONS + 1u];
	const struct draft_policy_record saved_policy = policy;
	policy.depth_policy = DRAFT_DEPTH_RATE;
	test_batch_set_draft_costs(COST_SESSION_MODE, step_costs);
	struct inference_engine *engine =
		open_engine(1, COST_SINGLE_ROWS, DRAFTS, CONTEXT);
	struct generation_command_record current = command(0, 0, 0.0f);
	current.sampler_seed =
		DRAFTS; /* this fixture's all-correct device draft */
	current.generated_token_limit = 1;
	struct trace traces[OWNERS] = { 0 };
	REQUIRE(engine_submit(engine, &current) == STATUS_OK);
	collect(engine, 1, traces);
	REQUIRE(traces[0].count == current.generated_token_limit + 1u &&
		traces[0].events[traces[0].count - 1u].status == STATUS_OK &&
		traces[0].events[traces[0].count - 1u].event_kind ==
			GENERATION_EVENT_FINISHED_AT_LIMIT);
	REQUIRE(shared_cost_observations(engine) == 0 &&
		personal_cost_observations(&engine->cursors[0]) == 0);
	memset(traces, 0, sizeof(traces));
	current.generated_token_limit = COST_GENERATED_TOKENS;
	REQUIRE(engine_submit(engine, &current) == STATUS_OK);
	collect(engine, 1, traces);
	const uint64_t personal =
		personal_cost_observations(&engine->cursors[0]);
	REQUIRE(traces[0].count == current.generated_token_limit + 1u &&
		traces[0].events[traces[0].count - 1u].status == STATUS_OK &&
		traces[0].events[traces[0].count - 1u].event_kind ==
			GENERATION_EVENT_FINISHED_AT_LIMIT &&
		personal != 0 && personal == shared_cost_observations(engine) &&
		engine->cursors[0].statistics.source[DRAFT_DEVICE].rounds != 0);
	memcpy(retained, engine->batch_shape_costs, sizeof(retained));
	memset(traces, 0, sizeof(traces));
	current.generated_token_limit = 1;
	REQUIRE(engine_submit(engine, &current) == STATUS_OK);
	collect(engine, 1, traces);
	REQUIRE(traces[0].count == current.generated_token_limit + 1u &&
		traces[0].events[traces[0].count - 1u].status == STATUS_OK &&
		traces[0].events[traces[0].count - 1u].event_kind ==
			GENERATION_EVENT_FINISHED_AT_LIMIT &&
		personal_cost_observations(&engine->cursors[0]) == 0 &&
		memcmp(retained, engine->batch_shape_costs, sizeof(retained)) ==
			0);
	test_batch_close();

	/* Without proposals, row counts one/two identify singleton/shared decode independently of scheduling. */
	engine =
		open_engine(COST_SHARED_OWNERS, COST_SHARED_OWNERS, 0, CONTEXT);
	struct generation_command_record first = command(0, 0, 0.0f);
	struct generation_command_record second = command(1, 1, 0.0f);
	first.generated_token_limit = COST_GENERATED_TOKENS;
	second.generated_token_limit = COST_GENERATED_TOKENS;
	test_batch_hold_first_step(true);
	const result_status first_status = engine_submit(engine, &first);
	const bool held = first_status == STATUS_OK &&
			  test_batch_wait_first_step();
	const result_status second_status =
		held ? engine_submit(engine, &second) : STATUS_INVALID_ARGUMENT;
	test_batch_hold_first_step(false);
	if (!held || second_status != STATUS_OK) {
		test_batch_close();
		REQUIRE(held && second_status == STATUS_OK);
	}
	memset(traces, 0, sizeof(traces));
	collect(engine, COST_SHARED_OWNERS, traces);
	uint64_t personal_total = 0;
	for (uint32_t owner = 0; owner < COST_SHARED_OWNERS; owner++) {
		REQUIRE(traces[owner].count == COST_GENERATED_TOKENS + 1u &&
			traces[owner].events[traces[owner].count - 1u].status ==
				STATUS_OK &&
			traces[owner].events[traces[owner].count - 1u]
					.event_kind ==
				GENERATION_EVENT_FINISHED_AT_LIMIT);
		personal_total +=
			personal_cost_observations(&engine->cursors[owner]);
	}
	const uint64_t singletons =
		engine->batch_shape_costs[1][0].observations;
	const uint64_t shared =
		engine->batch_shape_costs[COST_SHARED_OWNERS][0].observations;
	REQUIRE(shared != 0 && personal_total == singletons &&
		shared_cost_observations(engine) == singletons + shared &&
		singletons + COST_SHARED_OWNERS * shared <=
			(uint64_t)(COST_SHARED_OWNERS *
				   (COST_GENERATED_TOKENS - 1u)));
	test_batch_close();
	test_batch_set_draft_costs(0, NULL);
	policy = saved_policy;
}

/* What the steps from first on held, of a run whose requests all waited at first: with more slots than a step takes
 * sessions (step_sessions), a session takes a row at least every (slots - 1) / that many + 1 steps up to its last one,
 * and with nothing beside them the steps are full while so many sessions decode. */
static void steps_held(uint32_t slots, uint32_t rows, uint32_t step_sessions,
		       uint32_t owners, bool alone, uint64_t first)
{
	const uint64_t steps = test_batch_step_count();
	const uint32_t waited_most = (slots - 1u) / step_sessions;
	uint64_t last[MANY_OWNERS] = { 0 };
	uint32_t waited[MANY_OWNERS] = { 0 }, longest = 0;
	REQUIRE(steps > first && steps <= TEST_BATCH_LOGGED_STEPS);
	for (uint64_t step = first; step < steps; step++)
		for (uint32_t slot = 0; slot < owners; slot++)
			if ((test_batch_step_slots(step) >> slot & 1u) != 0)
				last[slot] = step;
	for (uint64_t step = first; step < steps; step++) {
		const uint32_t seated = test_batch_step_slots(step);
		uint32_t active = 0, taken = 0;
		for (uint32_t slot = 0; slot < slots; slot++)
			taken += seated >> slot & 1u;
		for (uint32_t slot = 0; slot < owners; slot++) {
			if (step > last[slot])
				continue;
			active++;
			waited[slot] = (seated >> slot & 1u) != 0 ?
					       0u :
					       waited[slot] + 1u;
			longest = waited[slot] > longest ? waited[slot] :
							   longest;
		}
		const uint32_t full = active < step_sessions ? active :
							       step_sessions;
		REQUIRE(taken <= step_sessions && (!alone || taken == full));
	}
	printf("BATCH turns: %u of %u slots decode in steps of %u rows, %" PRIu64
	       " steps, a session waits for at most %u in a row (%u allowed)\n",
	       owners, slots, rows, steps - first, longest, waited_most);
	REQUIRE(longest <= waited_most);
}

/* steps_held of a driver whose steps take STEP_BATCH_MAXIMUM_SESSIONS, or its rows where they are fewer */
static void turns_held(uint32_t slots, uint32_t rows, uint32_t owners,
		       bool alone, uint64_t first)
{
	steps_held(slots, rows,
		   rows < STEP_BATCH_MAXIMUM_SESSIONS ?
			   rows :
			   STEP_BATCH_MAXIMUM_SESSIONS,
		   owners, alone, first);
}

static void short_submit(struct inference_engine *engine, uint32_t slot)
{
	const struct generation_command_record request = {
		.new_token_ids = prompt[slot],
		.session_slot = slot,
		.new_token_count = 1,
		.generated_token_limit = 1,
		.sampler_top_p = 1.0f,
		.request_tag = slot + 1u
	};
	REQUIRE(engine_submit(engine, &request) == STATUS_OK);
}

/* A second turn of owner's session at slot: its prompt and the first tokens of its answer (solo's), the last few of
 * them read again behind kept ones (kept 0: the whole prompt), and one new token. */
static void again_submit(struct inference_engine *engine,
			 const struct trace *solo, uint32_t slot,
			 uint32_t owner, uint32_t kept)
{
	/* the engine reads them until the request ends */
	static uint32_t all_tokens[MANY_OWNERS][SNAPSHOT_TOKENS + 1u];
	uint32_t *const tokens = all_tokens[slot];
	memcpy(tokens, prompt[owner], sizeof(prompt[owner]));
	for (uint32_t token = PROMPT; token < SNAPSHOT_TOKENS; token++)
		tokens[token] = solo[owner].events[token - PROMPT].token_id;
	tokens[SNAPSHOT_TOKENS] = CONTINUED_TOKEN;
	const struct generation_command_record next = {
		.new_token_ids = tokens + kept,
		.sampler_seed = owner,
		.session_slot = slot,
		.kept_token_count = kept,
		.new_token_count = SNAPSHOT_TOKENS + 1u - kept,
		.generated_token_limit = CONTINUED_LIMIT,
		.sampler_temperature = TEMPERATURE,
		.sampler_top_p = 1.0f,
		.request_tag = owner + 1u
	};
	REQUIRE(engine_submit(engine, &next) == STATUS_OK);
}

/* The next step waits on the card, every session not in it for its turn: two of them are cancelled there, at most one
 * of which has a row in it. The step's number. */
static uint64_t turns_cancel(struct inference_engine *engine)
{
	test_batch_hold_first_step(true);
	REQUIRE(test_batch_wait_first_step());
	const uint64_t step = test_batch_step_count();
	REQUIRE(engine_cancel(engine, TURNS_CANCELLED_FIRST) == STATUS_OK &&
		engine_cancel(engine, TURNS_CANCELLED_SECOND) == STATUS_OK);
	test_batch_hold_first_step(false);
	return step;
}

/* No row of the two cancelled sessions behind the step in the air, and one of them at least was cancelled while it
 * waited for its turn. */
static void cancels_held(const struct trace *traces, uint64_t cancelled_at)
{
	const uint32_t cancelled = 1u << TURNS_CANCELLED_FIRST |
				   1u << TURNS_CANCELLED_SECOND;
	/* the step in the air is this one, or, held in its draft, the one before */
	REQUIRE((test_batch_step_slots(cancelled_at) & cancelled) !=
			cancelled &&
		(test_batch_step_slots(cancelled_at - 1u) & cancelled) !=
			cancelled);
	for (uint64_t step = cancelled_at + 1u; step < test_batch_step_count();
	     step++)
		REQUIRE((test_batch_step_slots(step) & cancelled) == 0);
	for (uint32_t slot = 0; slot < MANY_OWNERS; slot++)
		if ((cancelled >> slot & 1u) != 0)
			REQUIRE(traces[slot]
					.events[traces[slot].count - 1u]
					.event_kind ==
				GENERATION_EVENT_CANCELLED);
}

/* The rows of every step of slots sessions that fit in one step are the ones v0.0.18's engine made: the digest of all
 * of them, and the steps, taken with its scheduler in this test. */
struct step_rows_case {
	uint64_t steps, digest;
};

static void rows_held(uint32_t slots)
{
	static const struct step_rows_case cases[] = {
		{ 112, UINT64_C(0x1068d2577e7d9e5c) },
		{ 112, UINT64_C(0xee9855790ae2e0d8) },
		{ 112, UINT64_C(0x3ce93945e27785ad) },
		{ 112, UINT64_C(0xf5cbbe9aac9b47f8) },
		{ 112, UINT64_C(0x67185d45a8187633) },
		{ 112, UINT64_C(0x8c661db130e403fe) },
		{ 115, UINT64_C(0x1e9c8a37afcc8bde) },
		{ 115, UINT64_C(0x75ffe8d87e579ef5) },
	};
	_Static_assert(sizeof(cases) / sizeof(cases[0]) ==
			       STEP_BATCH_MAXIMUM_SESSIONS,
		       "a case for each count of one step");
	const uint64_t steps = test_batch_step_count(),
		       digest = test_batch_rows_digest();
	printf("BATCH rows: %u slots, %" PRIu64 " steps, digest %016" PRIx64
	       "\n",
	       slots, steps, digest);
	REQUIRE(slots > STEP_BATCH_MAXIMUM_SESSIONS ||
		(steps == cases[slots - 1u].steps &&
		 digest == cases[slots - 1u].digest));
}

/* slots sessions open, all of them waiting while the first step is on the card: each keeps its solo trace, whatever
 * joins the steps beside it. In steps of rows rows; of fewer than ROWS no session drafts, for the driver has then no
 * program of several drafting ones. */
static void turns_run(const struct trace *solo, const struct trace *solo_again,
		      uint32_t slots, uint32_t rows, enum turns_beside beside)
{
	static struct trace traces[MANY_OWNERS];
	const uint32_t owners =
		beside == TURNS_SHORTS ? slots - TURNS_SHORT_SLOTS : slots;
	struct inference_engine *const engine =
		open_engine(slots, rows, rows == ROWS ? DRAFTS : 0u, CONTEXT);
	memset(traces, 0, sizeof(traces));
	test_batch_hold_first_step(true);
	for (uint32_t slot = 0; slot < owners; slot++) {
		const struct generation_command_record current =
			command(slot, slot, TEMPERATURE);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
		REQUIRE(slot != 0 || test_batch_wait_first_step());
	}
	for (uint32_t slot = owners; slot < slots; slot++)
		short_submit(engine, slot);
	test_batch_hold_first_step(false);
	uint32_t finals = 0, shorts = 0, shorts_open = slots - owners;
	uint64_t cancelled_at = 0;
	while (finals != owners || shorts_open != 0) {
		const struct generation_event event = next_event(engine);
		const uint32_t slot = event.request_tag - 1u;
		const bool is_final = event.event_kind !=
				      GENERATION_EVENT_TOKEN;
		REQUIRE(slot < slots);
		if (slot >= owners) {
			REQUIRE(event.status == STATUS_OK);
			shorts += is_final ? 1u : 0u;
			if (is_final && finals != owners)
				short_submit(engine, slot);
			else if (is_final)
				shorts_open--;
			continue;
		}
		struct trace *const trace = &traces[slot];
		REQUIRE(trace->count < EVENTS);
		trace->events[trace->count++] = event;
		finals += is_final ? 1u : 0u;
		if (beside == TURNS_CANCELS && cancelled_at == 0 &&
		    trace->count == TURNS_CANCEL_TOKENS)
			cancelled_at = turns_cancel(engine);
	}
	for (uint32_t slot = 0; slot < owners; slot++)
		if (beside != TURNS_CANCELS || (slot != TURNS_CANCELLED_FIRST &&
						slot != TURNS_CANCELLED_SECOND))
			same(&solo[slot], &traces[slot], "turns", slot);
	if (beside == TURNS_CANCELS)
		cancels_held(traces, cancelled_at);
	REQUIRE(beside != TURNS_SHORTS || shorts >= TURNS_SHORTS_LEAST);
	turns_held(slots, rows, owners, beside == TURNS_ALONE, 1u);
	if (beside == TURNS_ALONE && rows == ROWS)
		rows_held(slots);
	if (beside == TURNS_AGAIN) {
		const uint64_t before = test_batch_step_count();
		memset(traces, 0, sizeof(traces));
		test_batch_hold_first_step(true);
		for (uint32_t slot = 0; slot < slots; slot++) {
			again_submit(engine, solo, slot, slot,
				     SNAPSHOT_TOKENS -
					     slot % TURNS_KEPT_CASES *
						     TEST_STEP_KEPT_GRANULE);
			REQUIRE(slot != 0 || test_batch_wait_first_step());
		}
		test_batch_hold_first_step(false);
		collect(engine, slots, traces);
		for (uint32_t slot = 0; slot < slots; slot++)
			same(&solo_again[slot], &traces[slot], "turns again",
			     slot);
		turns_held(slots, rows, slots, true, before + 1u);
	}
	test_batch_close();
}

/* A round of one session that fails its check fails the step, and with it every session, also those that wait for
 * their turn. */
static void turns_corruption(uint32_t slots)
{
	struct inference_engine *const engine =
		open_engine(slots, ROWS, DRAFTS, CONTEXT);
	test_batch_set_batch_fault(slots - 1u);
	for (uint32_t slot = 0; slot < slots; slot++) {
		const struct generation_command_record current =
			command(slot, slot, TEMPERATURE);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
	}
	uint32_t failed = 0;
	while (failed != slots) {
		const struct generation_event event = next_event(engine);
		REQUIRE(event.event_kind == GENERATION_EVENT_TOKEN ||
			event.event_kind == GENERATION_EVENT_FAILED);
		failed += event.event_kind == GENERATION_EVENT_FAILED ? 1u : 0u;
	}
	test_batch_close();
	test_batch_set_batch_fault(UINT32_MAX);
}

static void turns_runs(void)
{
	static const uint32_t slots[] = { 1u, 2u, 3u,  4u,  5u,	 6u, 7u,
					  8u, 9u, 12u, 16u, 17u, 32u };
	static struct trace solo[MANY_OWNERS], solo_again[MANY_OWNERS];
	for (uint32_t owner = 0; owner < MANY_OWNERS; owner++) {
		struct inference_engine *const engine =
			open_engine(1, 1, 0, CONTEXT);
		test_batch_set_step_delay(0);
		const struct generation_command_record current =
			command(0, owner, TEMPERATURE);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
		collect(engine, 1, solo);
		again_submit(engine, solo, 0, owner, 0);
		collect(engine, 1, solo_again);
		test_batch_close();
	}
	for (uint32_t index = 0; index < sizeof(slots) / sizeof(slots[0]);
	     index++)
		for (enum turns_beside beside = TURNS_ALONE;
		     beside < TURNS_CASES && slots[index] <= MANY_OWNERS;
		     beside++)
			if (slots[index] >
			    (beside == TURNS_CANCELS ? TURNS_CANCELLED_SECOND :
			     beside == TURNS_SHORTS  ? TURNS_SHORT_SLOTS :
						       0u))
				turns_run(solo, solo_again, slots[index], ROWS,
					  beside);
	/* steps of fewer rows take turns from as many slots on */
	for (enum turns_beside beside = TURNS_ALONE; beside < TURNS_CASES;
	     beside++) {
		turns_run(solo, solo_again, TURNS_TWO_STEPS, TURNS_FEW_ROWS,
			  beside);
		if (beside != TURNS_CANCELS)
			turns_run(solo, solo_again, STEP_BATCH_MAXIMUM_SESSIONS,
				  TURNS_FEW_ROWS, beside);
	}
	turns_corruption(MANY_OWNERS < TURNS_TWO_STEPS ? MANY_OWNERS :
							 TURNS_TWO_STEPS);
	struct inference_engine *const engine =
		open_engine(MANY_OWNERS, ROWS, DRAFTS, CONTEXT);
	struct engine_description_record description = engine->description;
	struct inference_engine *unchanged = engine;
	description.session_slot_count = MANY_OWNERS + 1u;
	REQUIRE(engine_create(test_batch_driver(), &description,
			      &test_engine_model_numbers, ROWS,
			      &unchanged) == STATUS_INVALID_ARGUMENT &&
		unchanged == engine);
	test_batch_close();
}

/* BATCH programs with their draft walks, as --batch_rows, --batch_verifiers and --batch_step_us give them. */
struct menu {
	uint32_t count;
	uint32_t rows[SERVING_BATCH_COSTS], verifiers[SERVING_BATCH_COSTS],
		costs[SERVING_BATCH_COSTS];
};

/* The first count programs of whole for users sessions: no more draft walks than sessions, a program equal to an
 * earlier one left out (as a serve's fit does, batch_menu_trim). */
static struct menu menu_begin(const struct menu *whole, uint32_t count,
			      uint32_t users)
{
	struct menu taken = { 0 };
	for (uint32_t index = 0; index < count; index++) {
		const uint32_t verifiers = whole->verifiers[index] < users ?
						   whole->verifiers[index] :
						   users;
		bool repeats = false;
		for (uint32_t other = 0; other < taken.count; other++)
			repeats = repeats ||
				  (taken.rows[other] == whole->rows[index] &&
				   taken.verifiers[other] == verifiers);
		if (repeats)
			continue;
		taken.rows[taken.count] = whole->rows[index];
		taken.verifiers[taken.count] = verifiers;
		taken.costs[taken.count++] = whole->costs[index];
	}
	return taken;
}

/* users sessions with the device's draft on the programs of menu, all of them waiting while the first step is on the
 * card: however few of them its programs verify together, each writes what it writes alone, no step holds more of them
 * than the largest program verifies, and none waits longer than its turn. */
static void menu_run(const struct trace *solo, const struct menu *menu,
		     uint32_t users)
{
	static struct trace traces[STEP_BATCH_EXTENDED_SESSIONS];
	const uint32_t last = menu->count - 1u;
	test_batch_set_menu(menu->count, menu->rows, menu->verifiers);
	test_batch_set_draft_costs(0, menu->costs);
	struct inference_engine *const engine =
		open_engine(users, menu->rows[last], DRAFTS, CONTEXT);
	if (menu->count == 1u &&
	    menu->rows[0] == STEP_BATCH_EXTENDED_SESSIONS &&
	    menu->verifiers[0] == STEP_BATCH_EXTENDED_SESSIONS)
		REQUIRE(engine->draft_positions == 0 &&
			engine->description.speculative_depth == 0);
	test_batch_set_step_delay(0);
	memset(traces, 0, sizeof(traces));
	test_batch_hold_first_step(true);
	for (uint32_t slot = 0; slot < users; slot++) {
		const struct generation_command_record current =
			command(slot, slot, TEMPERATURE);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
		REQUIRE(slot != 0 || test_batch_wait_first_step());
	}
	test_batch_hold_first_step(false);
	collect(engine, users, traces);
	for (uint32_t slot = 0; slot < users; slot++)
		same(&solo[slot], &traces[slot], "menu", slot);
	steps_held(users, menu->rows[last], menu->verifiers[last], users, false,
		   1u);
	test_batch_close();
}

/* Every menu that begins a serve's own (the first programs of it, which its fit leaves at fewer sessions, or a user's
 * --batch_rows) with 1 to 8 users, more of them than its largest program verifies among them; and a program without a
 * whole draft walk, which no drafting session could use: refused at the start. */
static void menus_run(void)
{
	static const struct menu whole[] = {
		{ 8,
		  { 8, 8, 12, 12, 16, 24, 32, 48 },
		  { 1, 2, 2, 4, 4, 4, 8, 8 },
		  { 19500, 21500, 28600, 30000, 32000, 39000, 46000, 58000 } },
		{ 8,
		  { 8, 8, 8, 12, 16, 24, 32, 48 },
		  { 1, 2, 4, 4, 4, 4, 8, 8 },
		  { 14300, 18800, 19700, 26300, 30500, 37400, 44000, 55500 } }
	};
	static struct trace solo[STEP_BATCH_EXTENDED_SESSIONS];
	const struct draft_policy_record saved_policy = policy;
	for (uint32_t owner = 0; owner < STEP_BATCH_EXTENDED_SESSIONS;
	     owner++) {
		struct inference_engine *const engine =
			open_engine(1, 1, 0, CONTEXT);
		test_batch_set_step_delay(0);
		const struct generation_command_record current =
			command(0, owner, TEMPERATURE);
		REQUIRE(engine_submit(engine, &current) == STATUS_OK);
		collect(engine, 1, solo);
		test_batch_close();
	}
	policy.depth_policy = DRAFT_DEPTH_RATE;
	for (size_t index = 0; index < sizeof(whole) / sizeof(whole[0]);
	     index++)
		for (uint32_t count = 1; count <= whole[index].count; count++)
			for (uint32_t users = 1; users <= OWNERS; users++) {
				const struct menu begun =
					menu_begin(&whole[index], count, users);
				menu_run(solo, &begun, users);
			}
	static const struct menu extended = { 4,
					      { 8, 32, 48, 64 },
					      { 4, 16, 16, 16 },
					      { 19700, 44000, 55500, 67000 } };
	menu_run(solo, &extended, STEP_BATCH_EXTENDED_SESSIONS);
	static const struct menu anchors = { 1, { 16 }, { 16 }, { 0 } };
	menu_run(solo, &anchors, STEP_BATCH_EXTENDED_SESSIONS);
	test_batch_set_menu(0, NULL, NULL);
	test_batch_set_draft_costs(0, NULL);
	policy = saved_policy;
	struct inference_engine *refused = NULL;
	test_batch_set_engine(1, 1, DRAFTS, DRAFTS);
	REQUIRE(test_batch_open(CONTEXT, scripts, 1, &refused) ==
			STATUS_INVALID_ARGUMENT &&
		refused == NULL);
}

int main(void)
{
	draft_policy_default(&policy);
	policy.depth_policy = DRAFT_DEPTH_FIXED;
	for (uint32_t slot = 0; slot < MANY_OWNERS; slot++)
		for (uint32_t token = 0; token < PROMPT; token++)
			prompt[slot][token] = (slot * PROMPT_SLOT_STRIDE +
					       token * PROMPT_TOKEN_STRIDE) %
					      PROMPT_TOKEN_RANGE;
	driver_admission();
	paired_runs(0.0f, CONTEXT);
	paired_runs(TEMPERATURE, CONTEXT);
	paired_runs(TEMPERATURE, SHORT_CONTEXT);
	late_corruption();
	numberless_row();
	snapshots_and_cancel();
	measured_cost_integration();
	turns_runs();
	menus_run();
	puts("BATCH host scheduling: eight K5 owners, counter keys, EOS, rejection, late corruption, "
	     "snapshot and cancel; turns of 9 to 32 sessions; the menus' programs with 1 to 8 users");
	return 0;
}
