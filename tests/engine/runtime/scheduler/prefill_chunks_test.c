/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Exercise the real exact planner against prepared row inventories. Changing a whole-chunk cap must leave every
 * tail program, its starting row and its final thin remainder unchanged, including all granule boundary residues. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "engine/runtime/scheduler/scheduler_internal.h"
#include "engine/runtime/step/step_driver.h"
#include "engine/runtime/step/step_images.h"
#include "support/engine_model_numbers.h"

#define GRANULE STEP_FULL_GRANULE_ROWS
#define MOST_ROWS 8192u
#define LIMIT_SOURCES 2u
#define MOST_PROGRAMS 32u
#define MOST_TAIL_STEPS 16u
#define TAIL_FROM (GRANULE * 2u)
#define REQUIRE(condition)                                             \
	do {                                                           \
		if (!(condition)) {                                    \
			(void)fprintf(stderr, "%s:%d: %s\n", __FILE__, \
				      __LINE__, #condition);           \
			exit(1);                                       \
		}                                                      \
	} while (0)

struct tail_plan {
	uint32_t first, remainder, count, rows[MOST_TAIL_STEPS];
};

static struct tail_plan tail_of(struct inference_engine *engine,
				enum program_kind kind, uint32_t rows,
				uint32_t cap, bool has_tail)
{
	struct tail_plan tail = { 0 };
	const uint32_t end = rows;
	const uint32_t tail_rows = !has_tail	    ? 0 :
				   rows < TAIL_FROM ? rows :
						      GRANULE + rows % GRANULE;
	engine->description.prefill_chunk_rows = cap;
	engine->prefill_chunk_limit =
		engine->description.prefill_decode_rows != 0 ? cap : 0;
	tail.first = UINT32_MAX;
	while (rows != 0) {
		const uint32_t chunk =
			engine_exact_chunk_rows(engine, kind, rows, has_tail);
		if (rows <= tail_rows && tail.first == UINT32_MAX)
			tail.first = end - rows;
		if (chunk == 0)
			break;
		REQUIRE(chunk <= rows);
		if (rows > tail_rows) {
			REQUIRE(chunk % GRANULE == 0 &&
				chunk <= rows - tail_rows);
			REQUIRE(cap == 0 || chunk <= cap);
		} else {
			REQUIRE(tail.count < MOST_TAIL_STEPS);
			tail.rows[tail.count++] = chunk;
		}
		rows -= chunk;
	}
	REQUIRE(rows <= tail_rows);
	if (tail.first == UINT32_MAX)
		tail.first = end - rows;
	tail.remainder = rows;
	return tail;
}

#define COLD_SLOTS 2u
#define COLD_ROWS 1999u
#define COLD_LARGER 2699u
#define COLD_DRAW 15u
#define COLD_EXTRA 650u
#define COLD_WIDE 2048u
#define COLD_QUARTER (COLD_WIDE / 2u)
#define COLD_PIPELINE 1024u
#define COLD_FIRST 281u
#define COLD_ORDINARY 321u
#define COLD_RESUME 327u

/* A FULL tail or BATCH bucket of the live size must not override a padded program. */
static void padded_steps(struct inference_engine *engine,
			 struct command_cursor *cursor)
{
	struct step_row_record *const input = calloc(COLD_WIDE, sizeof(*input));
	REQUIRE(input != NULL);
	struct step_driver *const driver = engine->driver;
	engine->description.prefill_join_tail = PREFILL_JOIN_PADDED;
	driver->fit_padded_full = true;
	REQUIRE(step_padded_full_ready(driver, COLD_WIDE));
	driver->largest_row_count = COLD_WIDE;
	for (uint32_t rows = 1; rows < COLD_WIDE; rows++) {
		input[rows - 1u].flags = STEP_ROW_PADDED;
		cursor->command.new_token_count = rows + 1u;
		REQUIRE(engine_cold_chunk_rows(engine, cursor, rows) ==
			(rows > STEP_WIDE_LEAST_ROWS ? rows : 0u));
		const uint32_t *graphs = NULL;
		const struct execution_program *const selected =
			step_program_for_rows(driver, input, rows, &graphs);
		REQUIRE(selected != NULL && selected->kind == PROGRAM_FULL &&
			selected->padded_full &&
			selected->row_count ==
				((rows - 1u) / GRANULE + 1u) * GRANULE);
	}
	const uint32_t rows = COLD_ROWS - 1u;
	cursor->command.new_token_count = COLD_ROWS;
	cursor->command.kept_token_count = 1u;
	REQUIRE(engine_cold_chunk_rows(engine, cursor, rows) == 0);
	cursor->command.kept_token_count = 0;
	cursor->command.generated_token_limit = 0;
	REQUIRE(engine_cold_chunk_rows(engine, cursor, rows) == 0);
	cursor->command.generated_token_limit = 1u;
	cursor->front_end = 1u;
	REQUIRE(engine_cold_chunk_rows(engine, cursor, rows) == 0);
	cursor->front_end = 0;
	engine->prefill_chunk_limit = GRANULE;
	REQUIRE(engine_cold_chunk_rows(engine, cursor, rows) == 0);
	engine->prefill_chunk_limit = 0;
	cursor[1].is_ready = true;
	REQUIRE(engine_cold_chunk_rows(engine, cursor, rows) == 0);
	cursor[1].is_ready = false;
	driver->program_count--;
	REQUIRE(!step_padded_full_ready(driver, COLD_WIDE));
	const uint32_t *graphs = NULL;
	REQUIRE(step_program_for_rows(driver, input, COLD_ROWS, &graphs) ==
		NULL);
	const struct execution_program *const ordinary =
		step_program_of(driver, COLD_WIDE, false, &graphs);
	REQUIRE(ordinary != NULL && !ordinary->padded_full);
	driver->program_count++;
	engine->description.prefill_join_tail = PREFILL_JOIN_UPPER;
	engine->wide_rows = PREFILL_UPPER_LONG_ROWS;
	static const struct execution_program short_step = {
		.kind = PROGRAM_FULL,
		.padded_full = true,
		.row_count = PREFILL_UPPER_SHORT_ROWS
	};
	static const struct execution_program long_step = {
		.kind = PROGRAM_FULL,
		.padded_full = true,
		.row_count = PREFILL_UPPER_LONG_ROWS
	};
	static const struct execution_program wide = {
		.kind = PROGRAM_WIDE, .row_count = PREFILL_UPPER_LONG_ROWS
	};
	static const struct execution_program granule = {
		.kind = PROGRAM_WIDE, .row_count = GRANULE
	};
	static const struct execution_program small = {
		.kind = PROGRAM_FULL,
		.padded_full = true,
		.row_count = PROGRAM_EIGHTH_ROWS
	};
	static const struct execution_program *upper[] = { &small, &short_step,
							   &long_step, &granule,
							   &wide };
	/* The engine keeps the address while the steps are checked. */
	static struct step_driver fitted = {
		.programs = upper,
		.program_count = sizeof(upper) / sizeof(upper[0]),
		.largest_row_count = PREFILL_UPPER_LONG_ROWS,
		.fit_padded_full = true
	};
	engine->driver = &fitted;
	engine->cone_rows = TEST_CONE_ROWS;
	for (uint32_t n = 1; n <= MOST_ROWS; n++) {
		cursor->command.new_token_count = n;
		cursor[1].is_ready = true;
		engine_upper_plan(engine, cursor);
		REQUIRE(!cursor->upper_tail &&
			engine_cold_chunk_rows(engine, cursor, n - 1u) == 0);
		cursor[1].is_ready = false;
		const bool fit = n > short_step.row_count - GRANULE + 1u ||
				 (n >= COLD_FIRST &&
				  (n < COLD_ORDINARY || n >= COLD_RESUME) &&
				  n <= small.row_count + 1u);
		engine_upper_plan(engine, cursor);
		REQUIRE(cursor->upper_tail == fit);
		if (!fit)
			continue;
		const uint32_t front = cursor->front_end;
		const uint32_t last = n - front - 1u;
		REQUIRE(front == 0 || last == short_step.row_count ||
			last == long_step.row_count);
		if (front != 0) {
			REQUIRE(engine_cold_chunk_rows(engine, cursor,
						       n - 1u) == 0);
			/* Depth two can submit the last step while the front is outstanding. */
			cursor->in_flight = front;
			REQUIRE(engine_cold_chunk_rows(engine, cursor, last) ==
				last);
			cursor[1].is_ready = true;
			engine_upper_plan(engine, cursor);
			REQUIRE(!cursor->upper_tail &&
				engine_cold_chunk_rows(engine, cursor, last) ==
					0);
			cursor[1].is_ready = false;
			cursor->in_flight = 0;
			engine_upper_plan(engine, cursor);
		}
		cursor->position = front;
		REQUIRE(engine_cold_chunk_rows(engine, cursor, last) == last);
		/* An arrival after submission cannot undo the merged step. */
		cursor->in_flight = last;
		cursor[1].is_ready = true;
		engine_upper_plan(engine, cursor);
		REQUIRE(cursor->upper_tail);
		cursor->in_flight = 0;
		engine_upper_plan(engine, cursor);
		REQUIRE(!cursor->upper_tail &&
			engine_cold_chunk_rows(engine, cursor, last) == 0);
		cursor[1].is_ready = false;
		cursor->position = 0;
	}
	/* Without the 512-row ending the original gap stays ordinary. */
	fitted.left_out_program = 1u;
	cursor->command.new_token_count = PROGRAM_THREE_QUARTER_ROWS;
	engine_upper_plan(engine, cursor);
	REQUIRE(!cursor->upper_tail);
	fitted.left_out_program = 0;
	/* All three auxiliary forms keep every upper row. */
	static const struct execution_program quarter = {
		.kind = PROGRAM_FULL,
		.padded_full = true,
		.fitted_padding = true,
		.row_count = COLD_QUARTER
	};
	static const struct execution_program half = { .kind = PROGRAM_FULL,
						       .padded_full = true,
						       .fitted_padding = true,
						       .row_count = COLD_WIDE };
	static const struct execution_program three = {
		.kind = PROGRAM_FULL,
		.padded_full = true,
		.fitted_padding = true,
		.row_count = PROGRAM_THREE_QUARTER_ROWS
	};
	static const struct execution_program front_quarter = {
		.kind = PROGRAM_WIDE, .row_count = COLD_QUARTER
	};
	static const struct execution_program *forms[] = {
		&front_quarter, &small,	    &quarter, &half,
		&three,		&long_step, &granule, &wide
	};
	fitted.programs = forms;
	fitted.program_count = sizeof(forms) / sizeof(forms[0]);
	for (uint32_t n = 1; n <= MOST_ROWS; n++) {
		const uint32_t live = n - 1u;
		cursor->command.new_token_count = n;
		cursor->upper_tail = false;
		cursor->front_end = 0;
		cursor[1].is_ready = true;
		engine_upper_plan(engine, cursor);
		REQUIRE(!cursor->upper_tail && cursor->front_end == 0 &&
			engine_cold_chunk_rows(engine, cursor, live) == 0);
		cursor[1].is_ready = false;
		engine_upper_plan(engine, cursor);
		const bool fit = n >= COLD_FIRST &&
				 (n < COLD_ORDINARY || n >= COLD_RESUME);
		REQUIRE(cursor->upper_tail == fit);
		if (!fit)
			continue;
		const uint32_t last = live - cursor->front_end;
		cursor->in_flight = cursor->front_end;
		REQUIRE(engine_cold_chunk_rows(engine, cursor, last) == last);
		REQUIRE(step_padded_full_fits(&fitted, last));
		REQUIRE(cursor->front_end == 0 || last + 1u >= TEST_CONE_ROWS);
		REQUIRE(cursor->front_end == 0 || last == three.row_count ||
			last == long_step.row_count);
		REQUIRE(live > three.row_count || cursor->front_end == 0);
		if (n == MOST_ROWS)
			REQUIRE(last == long_step.row_count);
		cursor->in_flight = 0;
	}
	cursor->upper_tail = false;
	input[0].flags = STEP_ROW_PADDED | STEP_ROW_FRONT;
	for (uint32_t i = 1; i <= GRANULE; i++)
		REQUIRE(step_program_for_rows(&fitted, input, i, &graphs) ==
			&granule);
	cursor->front_end = 0;
	cursor->front_tail_end = 0;
	engine->driver = driver;
	engine->wide_rows = COLD_WIDE;
	cursor->command.new_token_count = COLD_ROWS;
	driver->fit_padded_full = false;
	free(input);
}

#define BATCH_DECODE_ROWS 24u
#define BATCH_PROMPT_ROWS 48u
#define BATCH_AFTER_FULL 448u
/* Only the final cold BATCH rows can exceed the writers' capacity. */
static void batch_tail(void)
{
	struct command_cursor cursors[COLD_SLOTS] = {
		{ .is_ready = true, .command = { .generated_token_limit = 1u } }
	};
	struct inference_engine engine = {
		.description = { .session_slot_count = COLD_SLOTS },
		.most_rows = BATCH_DECODE_ROWS,
		.cursors = cursors
	};
	const uint32_t first = BATCH_AFTER_FULL, larger = BATCH_PROMPT_ROWS;
	cursors->position = first;
	for (uint32_t left = 0; left <= STEP_WIDE_LEAST_ROWS + 1u; left++) {
		cursors->command.new_token_count = first + left;
		engine.description.cold_batch_rows = 0;
		REQUIRE(engine_prompt_batch_limit(&engine, cursors) ==
			engine.most_rows);
		engine.description.cold_batch_rows = larger;
		REQUIRE(engine_prompt_batch_limit(&engine, cursors) ==
			(left != 0 && left <= STEP_WIDE_LEAST_ROWS ?
				 larger :
				 engine.most_rows));
		cursors[1].is_ready = true;
		REQUIRE(engine_prompt_batch_limit(&engine, cursors) ==
			engine.most_rows);
		cursors[1].is_ready = false;
		cursors->command.kept_token_count = first;
		REQUIRE(engine_prompt_batch_limit(&engine, cursors) ==
			engine.most_rows);
		cursors->command.kept_token_count = 0;
	}
}

static void cold_steps(struct inference_engine *engine)
{
	static const uint32_t taper[] = { 320u, 320u, 320u, 320u,
					  256u, 256u, 192u };
	static struct command_cursor cursors[COLD_SLOTS] = {
		{ .is_ready = true,
		  .command = { .new_token_count = COLD_ROWS,
			       .generated_token_limit = 1u } }
	};
	engine->cursors = cursors;
	engine->description =
		(struct engine_description_record){ .session_slot_count =
							    COLD_SLOTS };
	engine->wide_rows = COLD_WIDE;
	engine->prefill_chunk_limit = 0;
	uint32_t rows = COLD_ROWS - 1u;
	REQUIRE(engine_cold_chunk_rows(engine, cursors, rows) == 0);
	padded_steps(engine, cursors);
	engine->description.prefill_join_tail = 1;
	REQUIRE(engine_cold_chunk_rows(engine, cursors, rows) ==
		PREFILL_JOIN_ROWS);
	REQUIRE(engine_cold_chunk_rows(engine, cursors,
				       PREFILL_JOIN_ROWS - 1u) == 0);
	REQUIRE(engine_cold_chunk_rows(engine, cursors, COLD_WIDE + GRANULE) ==
		0);
	engine->prefill_chunk_limit = COLD_PIPELINE;
	REQUIRE(engine_cold_chunk_rows(engine, cursors, rows) == 0);
	engine->prefill_chunk_limit = 0;
	cursors[1].is_ready = true;
	REQUIRE(engine_cold_chunk_rows(engine, cursors, rows) == 0);
	cursors[1].is_ready = false;
	cursors->command.new_token_count = COLD_LARGER;
	REQUIRE(engine_cold_chunk_rows(engine, cursors, COLD_EXTRA) ==
		PREFILL_JOIN_LAST);
	engine->description.prefill_join_tail = 0;
	engine->description.prefill_taper = 1;
	engine->wide_rows = COLD_PIPELINE;
	REQUIRE(engine_cold_chunk_rows(engine, cursors, rows) == 0);
	cursors->command.new_token_count = COLD_ROWS;
	cursors->command.kept_token_count = 1;
	REQUIRE(engine_cold_chunk_rows(engine, cursors, rows) == 0);
	cursors->command.kept_token_count = 0;
	cursors[1].is_ready = true;
	REQUIRE(engine_cold_chunk_rows(engine, cursors, rows) == 0);
	cursors[1].is_ready = false;
	for (uint32_t index = 0; index < sizeof(taper) / sizeof(taper[0]);
	     index++) {
		REQUIRE(engine_cold_chunk_rows(engine, cursors, rows) ==
			taper[index]);
		rows -= taper[index];
	}
	REQUIRE(rows + 1u == COLD_DRAW &&
		engine_cold_chunk_rows(engine, cursors, rows) == 0);
	engine->cursors = NULL;
}

/* The same total can name different schedules. Every ordinary lookup,
 * including prefix planning, must ignore the additional programs. */
static void paired_steps(void)
{
	static const uint32_t sizes[] = { 8, 64, 128, 256, 320, 448, 512 };
	static const struct {
		uint32_t first, second;
	} pairs[] = { { TEST_EXACT_TAIL_ROWS, STEP_WIDE_LEAST_ROWS },
		      { TEST_EXACT_TAIL_ROWS, TEST_EXACT_TAIL_ROWS },
		      { GRANULE, TEST_EXACT_TAIL_ROWS },
		      { TEST_EXACT_TAIL_LONG_ROWS, STEP_WIDE_LEAST_ROWS } };
	const uint32_t ordinary = sizeof(sizes) / sizeof(sizes[0]);
	struct execution_program programs[MOST_PROGRAMS] = { 0 };
	const struct execution_program *pointers[MOST_PROGRAMS];
	uint32_t handles[MOST_PROGRAMS] = { 0 };
	struct step_driver driver = { .programs = pointers,
				      .has_pairs = true,
				      .largest_row_count = TAIL_FROM,
				      .run_graphs = handles };
	struct command_cursor cursors[COLD_SLOTS] = {
		{ .is_ready = true, .command = { .generated_token_limit = 1u } }
	};
	struct inference_engine engine = {
		.description = { .session_slot_count = COLD_SLOTS,
				 .chunks_in_flight = 1u,
				 .prefill_tail_rows =
					 TEST_EXACT_TAIL_MOST_ROWS },
		.driver = &driver,
		.is_batch = true,
		.cursors = cursors,
		.model = test_engine_model_numbers
	};
	driver.program_count = ordinary + sizeof(pairs) / sizeof(pairs[0]);
	for (uint32_t i = 0; i < driver.program_count; i++) {
		programs[i].kind = i == 0 ? PROGRAM_BATCH : PROGRAM_FULL;
		programs[i].segment_count = 1u;
		if (i < ordinary)
			programs[i].row_count = sizes[i];
		else {
			programs[i].pair_first = pairs[i - ordinary].first;
			programs[i].row_count = programs[i].pair_first +
						pairs[i - ordinary].second;
		}
		pointers[i] = &programs[i];
	}
	struct step_row_record input[TAIL_FROM] = { 0 };
	for (uint32_t i = 0; i < TAIL_FROM; i++)
		input[i].position = (int32_t)i;
	for (uint32_t rows = STEP_WIDE_LEAST_ROWS; rows < TAIL_FROM + GRANULE;
	     rows++) {
		cursors->command.new_token_count = rows + 1u;
		const uint32_t first = engine_exact_chunk_rows(
			&engine, PROGRAM_FULL, rows, true);
		REQUIRE(first != 0 && first <= rows);
		const uint32_t second = engine_exact_chunk_rows(
			&engine, PROGRAM_FULL, rows - first, true);
		uint32_t target = 0;
		for (uint32_t i = ordinary; i < driver.program_count; i++)
			if (programs[i].pair_first == first &&
			    programs[i].row_count == first + second)
				target = i;
		REQUIRE(engine_pair_second(&engine, cursors, first) ==
			(target != 0 ? second : 0u));
		if (target == 0)
			continue;
		const uint32_t total = first + second;
		const uint32_t *graphs = NULL;
		const struct execution_program *const regular =
			step_program_for_rows(&driver, input, total, &graphs);
		REQUIRE(total == GRANULE ?
				regular != NULL && regular->pair_first == 0 :
				regular == NULL);
		REQUIRE(step_chunk_rows(&driver, PROGRAM_FULL, total) ==
			(total == GRANULE ? GRANULE :
			 total < GRANULE  ? TEST_EXACT_TAIL_ROWS :
					    TEST_EXACT_TAIL_LONG_ROWS));
		step_full_pair_take(&driver, first);
		REQUIRE(step_program_for_rows(&driver, input, total, &graphs) ==
			pointers[target]);
		REQUIRE(graphs == handles + target);
		input[1].session_slot++;
		REQUIRE(step_program_for_rows(&driver, input, total, &graphs) ==
			NULL);
		input[1].session_slot = 0;
		input[1].position++;
		REQUIRE(step_program_for_rows(&driver, input, total, &graphs) ==
			NULL);
		input[1].position--;
		driver.takes_beside = true;
		REQUIRE(step_program_for_rows(&driver, input, total, &graphs) ==
			NULL);
		driver.takes_beside = false;
		step_full_pair_take(&driver, 0);
		cursors[1].is_ready = true;
		REQUIRE(engine_pair_second(&engine, cursors, first) == 0);
		cursors[1].is_ready = false;
		cursors->command.kept_token_count = 1u;
		REQUIRE(engine_pair_second(&engine, cursors, first) == 0);
		cursors->command.kept_token_count = 0;
		cursors->command.whole_prompt_count = rows + 1u;
		REQUIRE(engine_pair_second(&engine, cursors, first) == 0);
		cursors->command.whole_prompt_count = 0;
		engine.prefill_chunk_limit = GRANULE;
		REQUIRE(engine_pair_second(&engine, cursors, first) == 0);
		engine.prefill_chunk_limit = 0;
	}
}

/* Multiple FULL programs of one width. The stronger bound must be true of every row. */
#define GUARD_ROWS (COLD_PIPELINE + TAIL_FROM)
#define GUARD_PROGRAMS 3u
static void guarded_steps(void)
{
	const uint32_t margin = TEST_CONE_WINDOW_BEHIND;
	const struct execution_program batch = { .kind = PROGRAM_BATCH,
						 .row_count =
							 LINEAR_MAXIMUM_ROWS,
						 .segment_count = 1u };
	const struct execution_program ordinary = { .kind = PROGRAM_FULL,
						    .row_count = GUARD_ROWS,
						    .segment_count = 1u };
	struct execution_program guarded = ordinary;
	guarded.guarded = (struct program_cone){
		.end_row = GUARD_ROWS - 1u + TEST_EXACT_TAIL_MOST_ROWS - margin,
		.window_behind = margin,
		.layers = TEST_CONE_LAYER_COUNT
	};
	const struct execution_program *programs[] = { &batch, &ordinary,
						       &guarded };
	uint32_t handles[GUARD_PROGRAMS] = { 0 };
	struct step_driver driver = { .programs = programs,
				      .program_count = GUARD_PROGRAMS,
				      .run_graphs = handles,
				      .has_guarded_full = true,
				      .largest_row_count = GUARD_ROWS };
	const uint32_t *graphs = NULL;
	uint8_t cone[TEST_CONE_ROWS];
	engine_cone_layers_fill(&test_engine_model_numbers, cone);
	struct step_row_record *const input =
		calloc(GUARD_ROWS, sizeof(*input));
	REQUIRE(input != NULL);
	step_cold_full_take(&driver, true);
	for (uint32_t left = GRANULE; left <= TAIL_FROM; left++) {
		for (uint32_t row = 0; row < GUARD_ROWS; row++) {
			const uint32_t behind =
				GUARD_ROWS - 1u + left - margin - row;
			const uint32_t layers =
				behind < TEST_CONE_ROWS ? cone[behind] : 0u;
			input[row].position = (int32_t)row;
			input[row].flags = STEP_ROW_CONE |
					   STEP_ROW_CONE_TRUNKS |
					   (layers << STEP_ROW_CONE_SHIFT);
		}
		const bool longer = left >= TEST_EXACT_TAIL_MOST_ROWS;
		REQUIRE(step_program_for_rows(&driver, input, GUARD_ROWS,
					      &graphs) ==
			(longer ? &guarded : &ordinary));
		REQUIRE(graphs == handles + 1u + (longer ? 1u : 0u));
	}
	step_cold_full_take(&driver, false);
	REQUIRE(step_program_for_rows(&driver, input, GUARD_ROWS, &graphs) ==
		&ordinary);
	step_cold_full_take(&driver, true);
	step_beside_programs_take(&driver, true);
	REQUIRE(step_program_for_rows(&driver, input, GUARD_ROWS, &graphs) ==
		&ordinary);
	step_beside_programs_take(&driver, false);
	struct step_row_record *const middle = input + GRANULE;
	const struct step_row_record saved = *middle;
	middle->flags = STEP_ROW_CONE |
			(TEST_CONE_LAYER_COUNT << STEP_ROW_CONE_SHIFT);
	REQUIRE(step_program_for_rows(&driver, input, GUARD_ROWS, &graphs) ==
		&ordinary);
	middle->flags = 0;
	REQUIRE(step_program_for_rows(&driver, input, GUARD_ROWS, &graphs) ==
		&ordinary);
	*middle = saved;
	middle->session_slot++;
	REQUIRE(step_program_for_rows(&driver, input, GUARD_ROWS, &graphs) ==
		&ordinary);
	*middle = saved;
	middle->position++;
	REQUIRE(step_program_for_rows(&driver, input, GUARD_ROWS, &graphs) ==
		&ordinary);
	*middle = saved;
	input[0].flags |= STEP_ROW_PADDED;
	REQUIRE(step_program_for_rows(&driver, input, GUARD_ROWS, &graphs) ==
		&ordinary);
	free(input);
}

int main(void)
{
	guarded_steps();
	paired_steps();
	batch_tail();
	static const uint32_t sizes[] = { 2048u, 1792u, 1536u, 1280u, 1024u,
					  768u,	 512u,	256u,  448u,  320u,
					  128u,	 64u,	56u,   48u,   40u,
					  32u,	 24u,	16u };
	static const uint32_t caps[] = { GRANULE, GRANULE * 2u, GRANULE * 3u,
					 GRANULE * 4u };
	static const uint32_t tails[] = { 128u, 320u, 448u };
	struct execution_program programs[MOST_PROGRAMS] = { 0 };
	const struct execution_program *pointers[MOST_PROGRAMS];
	struct step_driver driver = { .programs = pointers };
	struct inference_engine engine = { .driver = &driver,
					   .model = test_engine_model_numbers };
	for (uint32_t index = 0; index < sizeof(sizes) / sizeof(sizes[0]);
	     index++) {
		programs[index].kind = PROGRAM_FULL;
		programs[index].row_count = sizes[index];
		pointers[index] = &programs[index];
		driver.program_count++;
	}
	static const enum program_kind kinds[] = { PROGRAM_WIDE, PROGRAM_FULL };
	const uint32_t kind_count = sizeof(kinds) / sizeof(kinds[0]);
	for (uint32_t test_case = 0; test_case < kind_count * LIMIT_SOURCES;
	     test_case++) {
		const uint32_t kind = test_case % kind_count;
		engine.description.prefill_decode_rows =
			test_case < kind_count ? 0u : GRANULE;
		for (uint32_t index = 0; index < driver.program_count; index++)
			programs[index].kind = kinds[kind];
		for (uint32_t tail = 0; tail < sizeof(tails) / sizeof(tails[0]);
		     tail++) {
			engine.description.prefill_tail_rows = tails[tail];
			for (uint32_t rows = 0; rows <= MOST_ROWS; rows++) {
				const struct tail_plan original = tail_of(
					&engine, kinds[kind], rows, 0, true);
				for (uint32_t cap = 0;
				     cap < sizeof(caps) / sizeof(caps[0]);
				     cap++) {
					const struct tail_plan limited =
						tail_of(&engine, kinds[kind],
							rows, caps[cap], true);
					REQUIRE(original.first ==
							limited.first &&
						original.remainder ==
							limited.remainder &&
						original.count ==
							limited.count);
					for (uint32_t step = 0;
					     step < original.count; step++)
						REQUIRE(original.rows[step] ==
							limited.rows[step]);
				}
			}
		}
		for (uint32_t rows = 0; rows <= MOST_ROWS; rows += GRANULE)
			for (uint32_t cap = 0;
			     cap < sizeof(caps) / sizeof(caps[0]); cap++) {
				const struct tail_plan front =
					tail_of(&engine, kinds[kind], rows,
						caps[cap], false);
				REQUIRE(front.first == rows &&
					front.remainder == 0 &&
					front.count == 0);
			}
	}
	static const uint32_t extra[] = { PREFILL_JOIN_ROWS, PREFILL_JOIN_LAST,
					  PREFILL_TAPER_LAST };
	for (uint32_t index = 0; index < sizeof(extra) / sizeof(extra[0]);
	     index++) {
		const uint32_t at = driver.program_count++;
		programs[at].kind = PROGRAM_FULL;
		programs[at].row_count = extra[index];
		pointers[at] = &programs[at];
	}
	/* Put a BATCH program first, as in a serve. The full programs include 128, 320 and 448. */
	const struct execution_program batch = {
		.kind = PROGRAM_BATCH, .row_count = STEP_BATCH_MAXIMUM_ROWS
	};
	pointers[driver.program_count++] = pointers[0];
	pointers[0] = &batch;
	for (uint32_t rows = GRANULE; rows <= COLD_WIDE; rows += GRANULE) {
		const uint32_t at = driver.program_count++;
		REQUIRE(at < MOST_PROGRAMS);
		programs[at] =
			(struct execution_program){ .kind = PROGRAM_FULL,
						    .row_count = rows,
						    .padded_full = true };
		pointers[at] = &programs[at];
	}
	cold_steps(&engine);
	puts("prefill_chunks_test: preserved tails for 8193 sizes, 3 tails, 4 caps and both chunk kinds;"
	     " front granules and both static/dynamic limit sources too");
	return 0;
}
