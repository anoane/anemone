/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_fitq2_tables_test.c: what a chunk's routed experts of a FITQ 2.0 map (the test pack's _FITQ2) find in the
 * router's tables, on the host memory backend: each launch of a call reads the pairs and tiles that a launch in front
 * of it made for ALL the call's rows, from the counts of those rows, from picks that selects in front of both wrote
 * for each of them, all since the call before. On TP4 a chunk runs in two halves (--tp_split_overlap), and the tables
 * but the picks and pairs have one place whatever the half: a call over the chunk that finds a half's fails here. The
 * same on PP5, whose chunks are whole.
 * In a full program's decoder layers, and there alone, the cone's launch (moe_dispatch_records.h) takes back the picks
 * of the rows that the prefill cone leaves alone, of ALL the call's rows, by the flags of the same step rows that the
 * counts' router reads, for the layer the experts are of, behind the selects and in front of the counts; the layer's
 * attention, which alone reads other rows than its own, leaves the same rows alone (ds41f_model_numbers_test: what a
 * live row reads is live). No chunk makes a job table, which nothing would read. Four users' step on TP4, whose experts
 * run with a chunk's launches (DS41F_FITQ2_FAST_WIDE_STEP), is held to the same, but the cone.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
#include "engine/library/moe/moe_dispatch.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/storage/load/loader.h"
#include "support/host_memory_backend.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_core_records.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"
#include "models/model_registry.h"

#define TP_CARDS DS41F_TP4_RANKS
#define PP_CARDS DS41F_TEST_MODEL_V41_CARDS
#define PRO_CARD 2u
#define CONTEXT 16384u
#define SESSIONS 4u
#define REPORTED_BYTES (1ull << 40u)
#define CARD_BYTES 4096u
#define WAIT_NS 1000000000ull
#define STEP_FLOOR 0x1p-7f
#define MOST_SELECTS 8u /* in front of one call: a half's each */
#define HALVES 2u
#define TITLE_BYTES 96
#define STEP_ROWS 24u /* four users' step on TP4 */
#define STEP_CHUNK_ROWS 1024u /* the chunk beside which it is looked at */
#define PICK_ROW_BYTES ((uint64_t)MOE_DISPATCH_MOST_PICKS * ROUTER_PICK_BYTES)
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

/* a chunk's rows: the fewest, the most that TP4 runs whole (a half holds more than 64), the fewest in halves, more */
static const uint32_t tp_rows[] = { 72u, 136u, 144u, 384u, 1024u, 2048u };
static const uint32_t pp_rows[] = { 72u, 136u, 144u, 1024u, 2048u, 4096u };
static const enum program_kind kinds[] = { PROGRAM_WIDE, PROGRAM_FULL };
static const uint32_t splits[] = { 0u, DS41F_SPLIT_PIPELINE, DS41F_SPLIT_JOINT,
				   DS41F_SPLIT_JOINT_DOWN };
static const uint32_t paths[] = DS41F_FITQ2_FAST_TESTED_SETS;

static int failures;
static struct device_card *cards[PP_CARDS];
static struct card_description_record reported[PP_CARDS];

static void expect(bool condition, const char *title, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s: %s\n", title, what);
		failures++;
	}
}

/* What the launches so far have made since the last call */
struct tables {
	struct router_wide_arguments counted, placed;
	struct linear_range picked[MOST_SELECTS];
	struct router_wide_cone_arguments cone;
	uint32_t picked_count;
	bool is_counted, is_placed, has_cone, has_jobs;
};
/* The kernels whose launches a program's walk looks at */
#define ROUTER_WIDE_NAMES "router_wide"
#define FITQ2_NAMES "fitq2_"
#define CORE_NAMES "attention_core_"

/* Every row's picks of the record lie in a select's */
static bool picks_are_made(const struct tables *made,
			   const struct router_wide_arguments *read)
{
	uint64_t next = read->picks_offset;
	const uint64_t end = next + read->row_count * PICK_ROW_BYTES;
	for (uint32_t select = 0; select < made->picked_count && next < end;
	     select++)
		for (uint32_t other = 0; other < made->picked_count; other++) {
			const struct linear_range own = made->picked[other];
			if (own.byte_offset <= next &&
			    next < own.byte_offset + own.byte_count)
				next = own.byte_offset + own.byte_count;
		}
	return next >= end;
}

static bool is_the_same_call(const struct router_wide_arguments *one,
			     const struct router_wide_arguments *other)
{
	return one->picks_offset == other->picks_offset &&
	       one->counts_offset == other->counts_offset &&
	       one->row_count == other->row_count;
}

/* A router's launch: what it makes, from what it finds */
static void router_launch(struct tables *made, const char *name,
			  const struct router_wide_arguments *record)
{
	if (strcmp(name, KERNEL_ROUTER_WIDE_SELECT) == 0 &&
	    made->picked_count < MOST_SELECTS) {
		made->picked[made->picked_count++] = (struct linear_range){
			record->picks_offset, record->row_count * PICK_ROW_BYTES
		};
	} else if (strcmp(name, KERNEL_ROUTER_WIDE_COUNT) == 0) {
		made->counted = *record;
		made->is_counted = picks_are_made(made, record);
	} else if (strcmp(name, KERNEL_ROUTER_WIDE_PLACE) == 0) {
		made->placed = *record;
		made->is_placed = made->is_counted &&
				  is_the_same_call(&made->counted, record);
	} else if (strcmp(name, KERNEL_ROUTER_WIDE_SMALL) == 0) {
		made->placed = *record;
		made->is_placed = picks_are_made(made, record);
	} else if (strcmp(name, KERNEL_ROUTER_WIDE_JOBS) == 0) {
		made->has_jobs = true;
	}
}

/* The cone's launch: once a call, in front of what reads the picks */
static bool cone_launch(struct tables *made,
			const struct router_wide_cone_arguments *record)
{
	const struct router_wide_arguments read = {
		.picks_offset = record->picks_offset,
		.row_count = record->row_count
	};
	const bool is_right = !made->has_cone && !made->is_counted &&
			      !made->is_placed && picks_are_made(made, &read);
	made->cone = *record;
	made->has_cone = true;
	return is_right;
}

/* A call of a layer of the cone behind that layer's cone, over the picks and the step rows its tables are of; one of
 * another layer behind none */
static bool cone_is_the_layers(const struct tables *made, uint32_t layer,
			       bool is_full)
{
	return is_full && layer >= DS41F_DECODER_FIRST_LAYER ?
		       made->has_cone &&
			       made->cone.decoder_layer ==
				       layer - DS41F_DECODER_FIRST_LAYER &&
			       made->cone.picks_offset ==
				       made->placed.picks_offset &&
			       made->cone.step_offset ==
				       made->placed.step_offset &&
			       made->cone.row_count == made->placed.row_count :
		       !made->has_cone;
}

static bool ends_in(const char *name, const char *end)
{
	const size_t length = strlen(name), last = strlen(end);
	return length >= last && strcmp(name + length - last, end) == 0;
}

static bool begins_with(const char *name, const char *start)
{
	return strncmp(name, start, strlen(start)) == 0;
}

/* The calls of a card's program, whose first layer is first_layer; every launch of one that finds other tables than
 * its rows' is a failure */
static uint32_t calls_of(const char *title, uint32_t card,
			 const struct execution_program *program,
			 uint32_t first_layer, uint32_t calls_a_layer)
{
	struct tables made = { .picked_count = 0 };
	uint32_t calls = 0;
	bool is_whole = true, is_of_cone = true, is_of_core = true,
	     has_jobs = false;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		const struct kernel_launch *const launch =
			&program->cards[card].launches[index];
		struct test_host_memory_backend_kernel kernel;
		if (!test_host_memory_backend_kernel_of(card, launch->kernel,
							&kernel))
			continue;
		const uint32_t layer = first_layer + calls / calls_a_layer;
		if (begins_with(kernel.function_name, CORE_NAMES) &&
		    strstr(kernel.function_name, "_records_") == NULL) {
			struct ds41f_attention_core_arguments_record core;
			memcpy(&core, launch->argument, sizeof(core));
			is_of_core =
				is_of_core &&
				core.cone_layer ==
					(program->kind == PROGRAM_FULL &&
							 layer >=
								 DS41F_DECODER_FIRST_LAYER ?
						 layer :
						 0u);
			continue;
		}
		if (strcmp(kernel.function_name, KERNEL_ROUTER_WIDE_CONE) ==
		    0) {
			struct router_wide_cone_arguments record;
			memcpy(&record, launch->argument, sizeof(record));
			is_of_cone = cone_launch(&made, &record) && is_of_cone;
			continue;
		}
		if (begins_with(kernel.function_name, ROUTER_WIDE_NAMES)) {
			struct router_wide_arguments record;
			memcpy(&record, launch->argument, sizeof(record));
			router_launch(&made, kernel.function_name, &record);
			continue;
		}
		if (!begins_with(kernel.function_name, FITQ2_NAMES))
			continue;
		struct fitq2_moe_record call;
		memcpy(&call, launch->argument, sizeof(call));
		is_whole = is_whole && made.is_placed &&
			   call.jobs_offset == FITQ2_MOE_NOWHERE &&
			   call.row_count == made.placed.row_count &&
			   call.pairs_offset == made.placed.pairs_offset &&
			   call.tiles_offset == made.placed.tiles_offset &&
			   call.tile_count == ROUTER_WIDE_TILES(call.row_count);
		if (ends_in(kernel.function_name, "_combine")) {
			is_of_cone = is_of_cone &&
				     cone_is_the_layers(&made, layer,
							program->kind ==
								PROGRAM_FULL);
			has_jobs = has_jobs || made.has_jobs;
			calls++;
			made = (struct tables){ .picked_count = 0 };
		}
	}
	expect(is_whole, title,
	       "a call finds the tables of its own rows, all of them");
	expect(is_of_cone, title,
	       "the cone's rows of a decoder layer, and no others, have no picks");
	expect(is_of_core, title,
	       "the same rows, and no others, have no attention");
	expect(!has_jobs, title, "no call has a job table made");
	return calls;
}

/* The programs of a chunk of rows, each layer's experts in calls_a_layer calls */
static void check_program(const char *title, uint32_t card_count,
			  const struct execution_program *program,
			  uint32_t calls_a_layer)
{
	uint32_t calls = 0;
	for (uint32_t card = 0; card < card_count; card++) {
		/* a pipeline's cards have a fifth of the layers each */
		const uint32_t own = calls_of(
			title, card, program,
			card_count == TP_CARDS ?
				0u :
				card * DS41F_TEST_MODEL_V41_LAYERS_PER_CARD,
			calls_a_layer);
		calls = card_count == TP_CARDS ?
				(card == 0 || calls == own ? own : 0u) :
				calls + own;
	}
	expect(calls == calls_a_layer * (program->kind == PROGRAM_WIDE ?
						 DS41F_DECODER_FIRST_LAYER :
						 DS41F_LAYERS),
	       title, "every layer's experts run, as often as the split says");
}

static void check_tp(struct pack_record *pack, uint32_t rows, uint32_t split,
		     uint32_t fast)
{
	/* a chunk of more rows than a wide launch takes runs in halves alone */
	if (rows > LINEAR_WIDE_MOST_ROWS && split == 0)
		return;
	/* four users' step, whose experts find a chunk's tables with this bit alone */
	const bool has_step = rows == STEP_CHUNK_ROWS &&
			      (fast & DS41F_FITQ2_FAST_WIDE_STEP) != 0;
	struct ds41f_tp2_model_description description = {
		.limits = { DS41F_CONTEXT_WITHOUT_CANDIDATES,
			    rows,
			    SESSIONS,
			    STATE_WIDTH_16,
			    LINEAR_PROFILE_PRECISION,
			    LINEAR_ORDER_FIXED,
			    CMP_ORDER_REFERENCE,
			    DS41F_DRAFT_BLOCK,
			    { { 0, 0 } } },
		.tensor_layout = DS41F_TP_LAYOUT_QUAD_ALL,
		.wire_format = ORDERED_PUSH_BF16,
		.head_shards = true,
		.draft_shards = true,
		.draft_layers = true,
		.exl3_wide_entry = true,
		.replicated_embedding = true,
		.batch = has_step,
		.batch_wide_head = has_step,
		.batch_draft_rows = has_step,
		.exl3_tc_moe = true,
		.trunk_mma = true,
		.head_mma = true,
		.ordered_wide = true,
		.wide_exchange = DS41F_TP_EXCHANGE_CE_RINGS,
		.split_overlap = split,
		.compact_scratch = true,
		.chunk_core = true
	};
	memcpy(description.cards, reported,
	       TP_CARDS * sizeof(description.cards[0]));
	const uint32_t kept = ds41f_fitq2_fast;
	ds41f_fitq2_fast = fast;
	struct ds41f_tp2_model *model = NULL;
	struct ds41f_tp2_program_description build = { 0 };
	result_status status =
		ds41f_tp2_model_create(pack, &description, &model);
	ds41f_fitq2_fast = kept;
	/* a load finds the layers' floors: none here */
	for (uint32_t card = 0; status == STATUS_OK && card < TP_CARDS; card++)
		for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
			model->views[card]->fitq2_step_floor[layer] =
				model->stages[card]
					->model->fitq2_step_floor[layer] =
					STEP_FLOOR;
	status = status != STATUS_OK ?
			 status :
			 ds41f_tp2_model_program_description(model, &build);
	const bool is_halved =
		split != 0 &&
		rows / (HALVES * LINEAR_MAXIMUM_ROWS) * LINEAR_MAXIMUM_ROWS >
			EXL3_TC_MOST_ROWS;
	for (uint32_t kind = 0; kind < COUNT_OF(kinds) + (has_step ? 1u : 0u);
	     kind++) {
		const bool is_step = kind == COUNT_OF(kinds);
		char title[TITLE_BYTES];
		(void)snprintf(title, sizeof(title),
			       "TP4, a %s of %u rows, split %u, fast %u",
			       is_step			   ? "step" :
			       kinds[kind] == PROGRAM_WIDE ? "wide chunk" :
							     "full chunk",
			       is_step ? STEP_ROWS : rows, split, fast);
		struct execution_program *program = NULL;
		struct step_companion_program companions = { 0 };
		const result_status prepared =
			status != STATUS_OK ?
				status :
				ds41f_tp_program_prepare(
					&build, &test_host_memory_backend,
					cards, reported,
					is_step ? PROGRAM_BATCH : kinds[kind],
					is_step ? STEP_ROWS : rows, &program,
					&companions);
		expect(prepared == STATUS_OK, title, status_text(prepared));
		if (prepared == STATUS_OK)
			check_program(
				title, TP_CARDS, program,
				is_halved && !is_step &&
						split < DS41F_SPLIT_JOINT ?
					HALVES :
					1u);
		free(program);
	}
	ds41f_tp2_model_destroy(model);
}

static void check_pp(struct pack_record *pack, uint32_t rows, uint32_t fast)
{
	static uint32_t card_of_unit[DS41F_TEST_MODEL_V41_UNIT_COUNT];
	ds41f_test_model_v41_five_cards(card_of_unit,
					DS41F_TEST_MODEL_V41_UNIT_COUNT, 0);
	struct program_limits limits = { .context_token_limit = CONTEXT,
					 .row_capacity = rows,
					 .session_capacity = SESSIONS,
					 .state_width = STATE_WIDTH_16,
					 .linear_profile =
						 LINEAR_PROFILE_PRECISION,
					 .linear_order = LINEAR_ORDER_REFERENCE,
					 .cmp_order = CMP_ORDER_REFERENCE };
	/* a pipeline's experts on the tensor cores (PP5_FITQ2's default) */
	DS41F_PP_EXL3_TC(limits) = 1u;
	const struct model_program_operations *const model =
		model_registry_program(DS41F_MODEL_NAME);
	struct load_layout *layout = NULL;
	struct ds41f_plan *plan = NULL;
	const uint32_t kept = ds41f_fitq2_fast;
	ds41f_fitq2_fast = fast;
	result_status status =
		model == NULL ?
			STATUS_INVALID_ARGUMENT :
			load_layout_create(pack, card_of_unit,
					   DS41F_TEST_MODEL_V41_UNIT_COUNT,
					   PP_CARDS, &layout);
	status = status != STATUS_OK ?
			 status :
			 ds41f_plan_create(pack, layout, &limits, &plan);
	ds41f_fitq2_fast = kept;
	for (uint32_t layer = 0; status == STATUS_OK && layer < DS41F_LAYERS;
	     layer++)
		plan->fitq2_step_floor[layer] = STEP_FLOOR;
	for (uint32_t kind = 0; kind < COUNT_OF(kinds); kind++) {
		char title[TITLE_BYTES];
		(void)snprintf(title, sizeof(title),
			       "PP5, a %s chunk of %u rows, fast %u",
			       kinds[kind] == PROGRAM_WIDE ? "wide" : "full",
			       rows, fast);
		struct execution_program *program = NULL;
		const result_status prepared =
			status != STATUS_OK ?
				status :
				model->program_prepare(
					(const void *)plan,
					&test_host_memory_backend, cards,
					reported, kinds[kind], rows, &program);
		expect(prepared == STATUS_OK, title, status_text(prepared));
		if (prepared == STATUS_OK)
			check_program(title, PP_CARDS, program, 1u);
		free(program);
	}
	ds41f_plan_destroy(plan);
	load_layout_destroy(layout);
}

/* The host's cards: a CMP each, the pipeline's PRO where there is one */
static bool cards_open(uint32_t card_count)
{
	test_host_memory_backend_reset(card_count, CARD_BYTES);
	bool is_open = true;
	for (uint32_t card = 0; card < card_count; card++) {
		const uint32_t class = card_count == PP_CARDS &&
						       card == PRO_CARD ?
					       ARITHMETIC_CLASS_SM_120 :
					       ARITHMETIC_CLASS_SM_80;
		reported[card] = (struct card_description_record){
			.arithmetic_class = class,
			.memory_total_bytes = REPORTED_BYTES,
			.memory_free_bytes = REPORTED_BYTES
		};
		test_host_memory_backend_set_arithmetic_class(card, class);
		is_open = test_host_memory_backend.card_open(card, CARD_BYTES,
							     &cards[card]) ==
				  STATUS_OK &&
			  is_open;
	}
	expect(is_open, "every program", "the host cards open");
	return is_open;
}

static void cards_close(uint32_t card_count)
{
	for (uint32_t card = 0; card < card_count; card++) {
		if (cards[card] != NULL)
			test_host_memory_backend.card_close(cards[card],
							    WAIT_NS);
		cards[card] = NULL;
	}
}

int main(void)
{
	(void)setvbuf(stdout, NULL, _IOLBF,
		      0); /* a failure's line survives a sanitizer's stop */
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2
	};
	struct pack_record *drafted = NULL, *plain = NULL;
	const bool is_open =
		ds41f_test_model_v41_draft_pack_open(change, &drafted) ==
			STATUS_OK &&
		ds41f_test_model_v41_pack_open(change, &plain) == STATUS_OK;
	expect(is_open, "every program", "the map's fixtures open");
	if (is_open && cards_open(TP_CARDS))
		for (uint32_t at = 0;
		     at <
		     COUNT_OF(tp_rows) * COUNT_OF(splits) * COUNT_OF(paths);
		     at++)
			check_tp(
				drafted,
				tp_rows[at /
					(COUNT_OF(splits) * COUNT_OF(paths))],
				splits[at / COUNT_OF(paths) % COUNT_OF(splits)],
				paths[at % COUNT_OF(paths)]);
	cards_close(TP_CARDS);
	if (is_open && cards_open(PP_CARDS))
		for (uint32_t at = 0; at < COUNT_OF(pp_rows) * COUNT_OF(paths);
		     at++)
			check_pp(plain, pp_rows[at / COUNT_OF(paths)],
				 paths[at % COUNT_OF(paths)]);
	cards_close(PP_CARDS);
	pack_close(plain);
	pack_close(drafted);
	(void)printf("ds41f_fitq2_tables_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
