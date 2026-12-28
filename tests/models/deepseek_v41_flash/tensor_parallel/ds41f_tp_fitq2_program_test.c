/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tp_fitq2_program_test.c: a step's program of a FITQ 2.0 map (the test pack's DS41F_TEST_MODEL_V41_CHANGE_FITQ2)
 * on TP4, on the host memory backend. In every layer the shared expert's launches are a side branch and the routed
 * experts' run beside it, in each of their forms:
 *   - a step's passes (fitq2_step.h): gate and up, then down, a launch a group of codes each. One launch of down: it
 *     adds the sums to the shared expert's rows and joins the branch. Two: the sums stay in their own rows, and the
 *     ring behind them joins it;
 *   - the four plain ones (--fitq2_fast=1: the chunks' alone), the last as one launch of down.
 * With --routed_first=1 the routed experts' launches up to the one that joins are the side branch, in front of the
 * shared expert's. With the map's own n-gram tables the launches of their rows alone are others,
 * whether a rank makes every gate or its own (--tp_engram_split=1).
 * With every pair of codes in a layer gate and up are three launches, one behind the other today. Each leaves its
 * tiles' sums in bytes of the scratch that no other tile's have, whatever the codes of both: they could run side by
 * side. Sums that lie close by their own code's size, as they once did, are seen to share bytes.
 * --step_shell_kernels: a BATCH step's program of 8, 12, 16 and 24 rows with it and without, the draft of four sessions
 * in it, at 8 rows of one and two as well. The launches are the same but for those that ds41f_program_step_shell.c
 * names: each of them has the kernel of its shape in the general one's place, the values that hold the scores the
 * shared memory of theirs, the draft's products of more than 8 rows a block a tile and 8 rows, and an index scan of a
 * step of more than 8 rows at most 256 segments. As many as such a step has are counted.
 * --tp_ring_live_rows=1 gives the sums over all the rows of a BATCH step of one user the step's block and changes
 * nothing else of the program; a THIN program and a step of several users it leaves alone.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
#include "engine/library/fitq2/fitq2_step_records.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/library/bf16_linear/trunk_mma_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_core_records.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan_records.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "support/host_memory_backend.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/support/ds41f_program_fit.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"

#define CARDS DS41F_TP4_RANKS
#define SESSIONS 4u
#define REPORTED_BYTES (1ull << 40u)
#define CARD_BYTES 4096u
#define WAIT_NS 1000000000ull
#define WIDE_ROWS 1024u
#define STEP_FLOOR 0x1p-7f
#define SIX_ROWS 6u
#define SUMS_PER_LAYER 2u
#define TWELVE_ROWS 12u
#define TWO_USERS 2u
#define ONE_DOWN "layers.7.ffn.experts.3.w2.weight"

/* The routed experts' launches of a layer in one form, the first and the last by name, and the layers that have it;
 * width: gate's and up's stored one, 0 for the fixture's fq2p5, or with a matrix that one's alone */
struct form {
	const char *title, *first, *last, *matrix;
	uint32_t width, fast, rows, launches, layers;
	bool adds_to_shared;
};
static const struct form forms[] = {
	{ "one row", "fitq2_rows_gate", "fitq2_rows_short_down", NULL, 0u,
	  DS41F_FITQ2_FAST_ALL, 1u, 2u, DS41F_LAYERS, true },
	{ "six rows", "fitq2_rows_gate", "fitq2_rows_short_down", NULL, 0u,
	  DS41F_FITQ2_FAST_ALL, SIX_ROWS, 2u, DS41F_LAYERS, true },
	{ "tiles of broken vectors", "fitq2_rows_quarter_gate",
	  "fitq2_rows_short_down", NULL, EXL3_FITQ2_FQ1P75,
	  DS41F_FITQ2_FAST_ALL, 1u, 2u, DS41F_LAYERS, true },
	{ "wide codes", "fitq2_rows_wide_gate", "fitq2_rows_short_down", NULL,
	  EXL3_FITQ2_FQ5, DS41F_FITQ2_FAST_ALL, 1u, 2u, DS41F_LAYERS, true },
	{ "two launches of down", "fitq2_rows_gate",
	  "fitq2_rows_wide_short_down", ONE_DOWN, EXL3_FITQ2_FQ5,
	  DS41F_FITQ2_FAST_ALL, 1u, 3u, 1u, false },
	{ "every pair of codes", "fitq2_rows_gate",
	  "fitq2_rows_wide_short_down", NULL, DS41F_TEST_FITQ2_EVERY_PAIR,
	  DS41F_FITQ2_FAST_ALL, SIX_ROWS, 5u, DS41F_LAYERS, false },
	{ "the plain launches", "fitq2_moe_operands", "fitq2_moe_combine", NULL,
	  0u, DS41F_FITQ2_FAST_CHUNK, 1u, 4u, DS41F_LAYERS, true }
};

static int failures;
static struct device_card *cards[CARDS];
static struct card_description_record reported[CARDS];

static void expect(bool condition, const char *form, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: TP4 FITQ2 step, %s: %s\n", form, what);
		failures++;
	}
}

static bool is_named(uint32_t card, const struct kernel_launch *launch,
		     const char *name)
{
	struct test_host_memory_backend_kernel kernel;
	return test_host_memory_backend_kernel_of(card, launch->kernel,
						  &kernel) &&
	       strcmp(kernel.function_name, name) == 0;
}

/* Whether a layer's shared expert and its routed experts, whose first launch is at first, are two branches joined where
 * they have to be: the routed ones behind the shared expert's side run, or with routed_first the side run themselves */
static bool is_joined(const struct form *form, uint32_t routed_first,
		      const struct kernel_launch *launches, uint32_t count,
		      uint32_t first)
{
	/* the down that adds to the shared expert's rows is the launch that joins */
	const uint32_t beside =
		form->launches - (form->adds_to_shared ? 1u : 0u);
	uint32_t at = first + beside;
	if (routed_first == 0)
		return launches[first - 1u].branch == LAUNCH_SIDE &&
		       launches[first].branch == LAUNCH_RESUME &&
		       launches[at].branch == LAUNCH_JOIN;
	for (uint32_t launch = first; launch < at; launch++)
		if (launches[launch].branch != LAUNCH_SIDE)
			return false;
	if (launches[first - 1u].branch == LAUNCH_SIDE ||
	    launches[at].branch != LAUNCH_RESUME)
		return false;
	at++;
	while (at < count && launches[at].branch == LAUNCH_CHAIN)
		at++;
	return at < count && launches[at].branch == LAUNCH_JOIN;
}

/* The layers of a card's program whose routed experts are in the form, each beside its shared expert */
static uint32_t layers_in(const struct form *form, uint32_t routed_first,
			  uint32_t card,
			  const struct execution_program *program)
{
	const struct kernel_launch *const launches =
		program->cards[card].launches;
	const uint32_t count = program->cards[card].launch_count,
		       behind = form->launches - 1u;
	uint32_t layers = 0;
	for (uint32_t first = 1u; first + form->launches < count; first++) {
		if (!is_named(card, &launches[first], form->first))
			continue;
		uint32_t last = first + behind;
		while (routed_first != 0 && last + 1u < count &&
		       !is_named(card, &launches[last], form->last))
			last++;
		/* a step's record begins with the call's */
		struct fitq2_moe_record call;
		memcpy(&call, launches[last].argument, sizeof(call));
		layers += is_named(card, &launches[last], form->last) &&
					  (launches[last].branch ==
					   LAUNCH_JOIN) ==
						  form->adds_to_shared &&
					  is_joined(form, routed_first,
						    launches, count, first) &&
					  call.shared_sum ==
						  (form->adds_to_shared ? 1u :
									  0u) &&
					  (call.output_offset != 0) ==
						  !form->adds_to_shared ?
				  1u :
				  0u;
	}
	return layers;
}

/* The gates of a layer and the bytes of a lane's four sums in each */
#define GATES 3u
#define LANE_SUMS 4u
static const struct gate {
	const char *kernel;
	uint32_t lane_bytes;
} gates[GATES] = {
	{ "fitq2_rows_gate", LANE_SUMS * sizeof(uint32_t) },
	{ "fitq2_rows_quarter_gate", LANE_SUMS * sizeof(uint32_t) },
	{ "fitq2_rows_wide_gate", LANE_SUMS * sizeof(uint64_t) },
};

/* The bytes of a tile's sums that lie close, and where a tile's begin: its own room, or, planted, by their size */
static uint32_t sums_bytes(uint32_t gate)
{
	return FITQ2_ROWS_SPLITS * FITQ2_MOE_PROJECTIONS * FITQ2_RING_LANES *
	       gates[gate].lane_bytes;
}

static uint32_t tile_begin(uint32_t gate, uint32_t tile, bool is_planted)
{
	return tile * (is_planted ? sums_bytes(gate) :
				    (uint32_t)sizeof(struct fitq2_rows_parts));
}

/* Whether no tile of one gate's launch has a byte of another tile of the other's: a job's expert has one code */
static bool gates_lie_apart(uint32_t one, uint32_t other, uint32_t tiles,
			    bool is_planted)
{
	bool apart = true;
	for (uint32_t tile = 0; tile < tiles; tile++)
		for (uint32_t beside = 0; beside < tiles; beside++) {
			const uint32_t first = tile_begin(one, tile,
							  is_planted),
				       second = tile_begin(other, beside,
							   is_planted);
			apart = apart && (tile == beside ||
					  first + sums_bytes(one) <= second ||
					  second + sums_bytes(other) <= first);
		}
	return apart;
}

/* The layers of a card's program whose gates are three launches of one call that could run side by side */
static uint32_t layers_apart(uint32_t card,
			     const struct execution_program *program,
			     bool is_planted)
{
	const struct program_card_record *const own = &program->cards[card];
	uint32_t layers = 0;
	for (uint32_t first = 0; first + GATES <= own->launch_count; first++) {
		struct fitq2_step_record records[GATES] = { 0 };
		bool apart = true;
		for (uint32_t gate = 0; gate < GATES && apart; gate++) {
			const struct kernel_launch *const launch =
				&own->launches[first + gate];
			apart = is_named(card, launch, gates[gate].kernel);
			if (!apart)
				break;
			memcpy(&records[gate], launch->argument,
			       sizeof(records[gate]));
			apart = records[gate].call.scratch_offset ==
				records[0].call.scratch_offset;
		}
		if (!apart)
			continue;
		const uint32_t tiles = records[0].call.tile_count *
				       records[0].call.intermediate /
				       FITQ2_BLOCK;
		for (uint32_t gate = 0; gate < GATES; gate++)
			for (uint32_t other = 0; other < GATES; other++)
				apart = apart &&
					gates_lie_apart(gate, other, tiles,
							is_planted);
		layers += apart ? 1u : 0u;
	}
	return layers;
}

/* The placement's model of the fixture: a step alone, or with is_batch the steps of several sessions beside each other,
 * by the defaults of a serve */
static struct ds41f_tp2_model_description
description_of(uint32_t context, bool is_batch, bool engram_split)
{
	struct ds41f_tp2_model_description description = {
		.limits = { context,
			    WIDE_ROWS,
			    SESSIONS,
			    STATE_WIDTH_16,
			    LINEAR_PROFILE_PRECISION,
			    is_batch ? LINEAR_ORDER_REFERENCE :
				       LINEAR_ORDER_FIXED,
			    CMP_ORDER_REFERENCE,
			    DS41F_DRAFT_BLOCK,
			    { { 0, 0 } } },
		.tensor_layout = DS41F_TP_LAYOUT_QUAD_ALL,
		.wire_format = ORDERED_PUSH_BF16,
		.head_shards = true,
		.draft_shards = true,
		.draft_layers = true,
		.replicated_embedding = true,
		.exl3_tc_moe = true,
		.trunk_mma = true,
		.head_mma = true,
		.ordered_wide = true,
		.wide_exchange = DS41F_TP_EXCHANGE_CE_RINGS,
		.graph_branches = 1u,
		.chunk_core = true,
		.batch = is_batch,
		.batch_wide_head = is_batch,
		.batch_draft_rows = is_batch,
		.batch_thin_bits = is_batch,
		.batch_grouped_rows =
			is_batch ? DS41F_DEFAULT_BATCH_GROUPED_ROWS : 0u,
		.batch_core_once = is_batch ? DS41F_DEFAULT_BATCH_CORE_ONCE :
					      0u,
		.batch_draft_wide = is_batch ? DS41F_DEFAULT_BATCH_DRAFT_WIDE :
					       0u,
		.index_share = is_batch ? DS41F_INDEX_SHARE_THIN : 0u,
		.exl3_fast_products = is_batch,
		.exl3_wide_entry = is_batch,
		.compact_scratch = is_batch,
		.queries_piece = is_batch,
		.trunk_shape_slices = is_batch,
		.engram_split = engram_split
	};
	memcpy(description.cards, reported, sizeof(reported));
	return description;
}

/* A load finds the least step of a layer's codes: this one here */
static void floors_set(struct ds41f_tp2_model *model)
{
	for (uint32_t card = 0; card < CARDS; card++)
		for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
			model->views[card]->fitq2_step_floor[layer] =
				model->stages[card]
					->model->fitq2_step_floor[layer] =
					STEP_FLOOR;
}

/* The form's program on the four cards of the map with these n-gram tables (bits of ds41f_test_pack.h), their gates a
 * rank with engram_split, and the model it is of; false for a case that has failed */
static bool form_make(const struct form *form, uint32_t routed_first,
		      uint32_t tables, bool engram_split,
		      struct ds41f_tp2_model **model_out,
		      struct execution_program **program_out)
{
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
		.name = form->matrix,
		.value = form->width | tables
	};
	struct pack_record *pack = NULL;
	if (ds41f_test_model_v41_draft_pack_open(change, &pack) != STATUS_OK) {
		expect(false, form->title, "the map's fixture opens");
		return false;
	}
	const struct ds41f_tp2_model_description description = description_of(
		DS41F_CONTEXT_WITHOUT_CANDIDATES, false, engram_split);
	const uint32_t fast = ds41f_fitq2_fast, order = ds41f_routed_first;
	ds41f_fitq2_fast = form->fast;
	ds41f_routed_first = routed_first;
	struct ds41f_tp2_model *model = NULL;
	struct ds41f_tp2_program_description build = { 0 };
	const result_status created =
		ds41f_tp2_model_create(pack, &description, &model);
	ds41f_fitq2_fast = fast;
	ds41f_routed_first = order;
	if (created == STATUS_OK)
		floors_set(model);
	struct execution_program *program = NULL;
	struct step_companion_program companions = { 0 };
	const result_status prepared =
		created != STATUS_OK || ds41f_tp2_model_program_description(
						model, &build) != STATUS_OK ?
			STATUS_INVALID_ARGUMENT :
			ds41f_tp_program_prepare(&build,
						 &test_host_memory_backend,
						 cards, reported, PROGRAM_THIN,
						 form->rows, &program,
						 &companions);
	expect(created == STATUS_OK, form->title, "the model is made");
	expect(prepared == STATUS_OK, form->title,
	       "the step's program is made");
	pack_close(pack);
	*model_out = model;
	*program_out = program;
	return prepared == STATUS_OK;
}

static void check_form(const struct form *form, uint32_t routed_first)
{
	struct ds41f_tp2_model *model = NULL;
	struct execution_program *program = NULL;
	if (form_make(form, routed_first, 0, false, &model, &program)) {
		expect(ds41f_test_program_fits(form->title, program),
		       form->title,
		       "every launch fits its card and covers its work");
		for (uint32_t card = 0; card < CARDS; card++)
			expect(layers_in(form, routed_first, card, program) ==
				       form->layers,
			       form->title,
			       routed_first == 0 ?
				       "a layer's shared expert is a side branch, joined where it has to be" :
				       "a layer's routed experts are a side branch, joined where it has to be");
		/* with every pair of codes in a layer */
		const bool has_gates = form->width ==
				       DS41F_TEST_FITQ2_EVERY_PAIR;
		for (uint32_t card = 0; has_gates && card < CARDS; card++) {
			expect(layers_apart(card, program, false) ==
				       form->layers,
			       form->title,
			       "no two gates of a layer have a byte of the scratch in common");
			expect(layers_apart(card, program, true) == 0,
			       form->title,
			       "sums close by their code's size are seen to share bytes");
		}
	}
	free(program);
	ds41f_tp2_model_destroy(model);
}

/* The map's own n-gram tables change the launches of their rows and no other, with a rank's own gates too. */
static void check_tables(const struct form *form, bool engram_split)
{
	static const uint32_t tables[] = { DS41F_TEST_FITQ2_ORIGINAL_TABLES,
					   DS41F_TEST_FITQ2_TABLES };
	enum { FORMS = sizeof(tables) / sizeof(tables[0]) };
	struct ds41f_tp2_model *models[FORMS] = { NULL };
	struct execution_program *programs[FORMS] = { NULL };
	bool made = true;
	for (uint32_t at = 0; at < FORMS; at++)
		made = form_make(form, 0, tables[at], engram_split, &models[at],
				 &programs[at]) &&
		       made;
	expect(made &&
		       ds41f_test_program_fits("the map's tables",
					       programs[1]) &&
		       ds41f_test_tables_alone_differ("the map's tables",
						      programs[0], programs[1]),
	       form->title, "the rows' launches alone are the table's");
	for (uint32_t at = 0; at < FORMS; at++) {
		free(programs[at]);
		ds41f_tp2_model_destroy(models[at]);
	}
}

/* --step_shell_kernels: a kernel of fixed shapes, the general one whose place it takes, and the launches of it in each
 * program: by layer, but for the layers with a pool (38), those with an index (8), the six products of the compressor
 * and the draft's (three each; its wo_a has 8 rows where one session drafts). down of a rank's 512 inner values, or of
 * 640. The slabs' scans of the four layers that search */
#define SHELL_CONTEXT 1048576u
#define SHELL_SEGMENTS 256u
/* every part alone, and all: each program is held to the one without */
static const uint32_t shell_knobs[] = { 0,
					DS41F_STEP_SHELL_EIGHT,
					DS41F_STEP_SHELL_TRUNK,
					DS41F_STEP_SHELL_VALUES,
					DS41F_STEP_SHELL_DENSE,
					DS41F_STEP_SHELL_SCANS,
					DS41F_STEP_SHELL_DRAFT,
					DS41F_STEP_SHELL_ALL };
#define KNOB_VALUES (sizeof(shell_knobs) / sizeof(shell_knobs[0]))
#define SHELL_PAIR TRUNK_MMA_THIN_STEM "t1_s16" TRUNK_MMA_PAIR_SUFFIX
#define SHELL_FEW TRUNK_MMA_THIN_STEM "t1_s4"
#define SHELL_GROUPED_PAIR TRUNK_MMA_SIXTEEN_STEM "t1_s16" TRUNK_MMA_PAIR_SUFFIX
#define SHELL_GROUPED_FEW TRUNK_MMA_SIXTEEN_STEM "t1_s4"
#define SHELL_GROUPED_MANY TRUNK_MMA_SIXTEEN_STEM "t1_s16"
#define SHELL_WIDE_DENSE "dense_linear_bfloat16_wide_1"
#define SHELL_WIDE_DRAFT KERNEL_ORDERED_WIDE_QUANTIZED_SMALL
enum shell_program {
	SHELL_8_ROWS,
	SHELL_8_ROWS_TWO,
	SHELL_8_ROWS_FOUR,
	SHELL_12_ROWS,
	SHELL_16_ROWS,
	SHELL_24_ROWS,
	SHELL_PROGRAMS
};
struct shell_step {
	uint32_t rows, verifiers, scans;
};
static const struct shell_step shell_steps[SHELL_PROGRAMS] = {
	{ 8, 1, 0 },	     { 8, 2, 0 },	  { 8, SESSIONS, 0 },
	{ 12, SESSIONS, 8 }, { 16, SESSIONS, 8 }, { 24, SESSIONS, 12 }
};
static const uint32_t rank_widths[CARDS] = { 512, 640, 512, 640 };
struct shell_kernel {
	const char *fixed, *general;
	uint32_t launches[SHELL_PROGRAMS];
	uint32_t rank_width; /* 0: of every rank */
	uint32_t part; /* of the knob */
};
#define SHELL_ROW(fixed, general, part, width, ...) \
	{ fixed, general, { __VA_ARGS__ }, width, DS41F_STEP_SHELL_##part }
static const struct shell_kernel shell_kernels[] = {
	SHELL_ROW(TRUNK_MMA_THIN_STEM "r10_s4", SHELL_FEW, EIGHT, 0, 40, 40,
		  40),
	SHELL_ROW(TRUNK_MMA_THIN_STEM "r8_s16", TRUNK_MMA_THIN_STEM "t1_s16",
		  EIGHT, 0, 43, 40, 40),
	SHELL_ROW(TRUNK_MMA_THIN_STEM "r16_s4", SHELL_FEW, EIGHT, 0, 40, 40,
		  40),
	SHELL_ROW(TRUNK_MMA_THIN_STEM "r10_s16" TRUNK_MMA_PAIR_SUFFIX,
		  SHELL_PAIR, EIGHT, 0, 40, 40, 40),
	SHELL_ROW(TRUNK_MMA_TWELVE_STEM "r10_s4", SHELL_GROUPED_FEW, TRUNK, 0,
		  0, 0, 0, 48),
	SHELL_ROW(TRUNK_MMA_TWELVE_STEM "r8_s16", SHELL_GROUPED_MANY, TRUNK, 0,
		  0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_TWELVE_STEM "r16_s4", SHELL_GROUPED_FEW, TRUNK, 0,
		  0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_TWELVE_STEM "r4_s4", SHELL_GROUPED_FEW, TRUNK, 512,
		  0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_TWELVE_STEM "r5_s4", SHELL_GROUPED_FEW, TRUNK, 640,
		  0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_TWELVE_STEM "r10_s16" TRUNK_MMA_PAIR_SUFFIX,
		  SHELL_GROUPED_PAIR, TRUNK, 0, 0, 0, 0, 80),
	SHELL_ROW(TRUNK_MMA_SIXTEEN_STEM "r10_s4", SHELL_GROUPED_FEW, TRUNK, 0,
		  0, 0, 0, 0, 48),
	SHELL_ROW(TRUNK_MMA_SIXTEEN_STEM "r8_s16", SHELL_GROUPED_MANY, TRUNK, 0,
		  0, 0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_SIXTEEN_STEM "r16_s4", SHELL_GROUPED_FEW, TRUNK, 0,
		  0, 0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_SIXTEEN_STEM "r4_s4", SHELL_GROUPED_FEW, TRUNK, 512,
		  0, 0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_SIXTEEN_STEM "r5_s4", SHELL_GROUPED_FEW, TRUNK, 640,
		  0, 0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_SIXTEEN_STEM "r10_s16" TRUNK_MMA_PAIR_SUFFIX,
		  SHELL_GROUPED_PAIR, TRUNK, 0, 0, 0, 0, 0, 80),
	SHELL_ROW(TRUNK_MMA_RUN_STEM "10", TRUNK_MMA_WIDE_KERNEL, TRUNK, 0, 0,
		  0, 0, 0, 0, 208),
	SHELL_ROW(TRUNK_MMA_RUN_STEM "8", TRUNK_MMA_WIDE_KERNEL, TRUNK, 0, 0, 0,
		  0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_RUN_STEM "16", TRUNK_MMA_WIDE_KERNEL, TRUNK, 0, 0,
		  0, 0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_RUN_STEM "4", TRUNK_MMA_WIDE_KERNEL, TRUNK, 512, 0,
		  0, 0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_RUN_STEM "5", TRUNK_MMA_WIDE_KERNEL, TRUNK, 640, 0,
		  0, 0, 0, 0, 40),
	SHELL_ROW(TRUNK_MMA_RUN_REDUCE_STEM "4", KERNEL_RELAXED_REDUCE, TRUNK,
		  0, 0, 0, 0, 0, 0, 128),
	SHELL_ROW(TRUNK_MMA_RUN_REDUCE_STEM "16", KERNEL_RELAXED_REDUCE, TRUNK,
		  0, 0, 0, 0, 0, 0, 200),
	SHELL_ROW(DS41F_KERNEL_ATTENTION_CORE_VALUES_HELD,
		  DS41F_KERNEL_ATTENTION_CORE_VALUES, VALUES, 0, 38, 38, 38, 38,
		  38, 38),
	SHELL_ROW(DS41F_KERNEL_DENSE_HIDDEN, SHELL_WIDE_DENSE, DENSE, 0, 0, 0,
		  0, 0, 46, 46),
	SHELL_ROW(DS41F_KERNEL_DENSE_HIDDEN_12, SHELL_WIDE_DENSE, DENSE, 0, 0,
		  0, 0, 46),
	SHELL_ROW(DS41F_KERNEL_DRAFT_TILE_QKV, SHELL_WIDE_DRAFT, DRAFT, 0, 0, 3,
		  3, 3, 3, 3),
	SHELL_ROW(DS41F_KERNEL_DRAFT_TILE_WO_B, SHELL_WIDE_DRAFT, DRAFT, 0, 0,
		  3, 3, 3, 3, 3)
};
#define SHELL_KERNELS (sizeof(shell_kernels) / sizeof(shell_kernels[0]))

/* Whether a launch is the general one but for what its kernel of fixed shapes changes; counts it */
static bool is_swapped(uint32_t card, const struct kernel_launch *general,
		       const struct kernel_launch *fixed,
		       uint32_t counts[SHELL_KERNELS], uint32_t *scans)
{
	struct test_host_memory_backend_kernel kernel;
	struct kernel_launch expected = *general;
	const char *name = NULL;
	if (test_host_memory_backend_kernel_of(card, fixed->kernel, &kernel))
		name = kernel.function_name;
	for (uint32_t index = 0; index < SHELL_KERNELS; index++)
		if (is_named(card, fixed, shell_kernels[index].fixed)) {
			counts[index]++;
			name = shell_kernels[index].general;
			if (shell_kernels[index].part ==
			    DS41F_STEP_SHELL_VALUES)
				expected.dynamic_shared_byte_count =
					DS41F_ATTENTION_CORE_HELD_SHARED_BYTES;
			if (shell_kernels[index].part ==
			    DS41F_STEP_SHELL_DRAFT) {
				/* from tiles of rows by blocks of outputs */
				expected.grid[0] = general->grid[1] *
						   RELAXED_WIDE_OUTPUTS /
						   TRUNK_MMA_TILE_OUTPUTS;
				struct trunk_relaxed_quantized_arguments draft;
				memcpy(&draft, general->argument,
				       sizeof(draft));
				expected.grid[1] = (draft.row_count +
						    LINEAR_MAXIMUM_ROWS - 1u) /
						   LINEAR_MAXIMUM_ROWS;
				expected.block[0] = DS41F_DRAFT_TILE_THREADS;
				expected.dynamic_shared_byte_count =
					DS41F_DRAFT_TILE_SHARED_BYTES;
			}
		}
	if (name == NULL || !is_named(card, general, name))
		return false;
	expected.kernel = fixed->kernel;
	if (strcmp(name, DS41F_KERNEL_INDEX_SCAN) == 0 &&
	    general->grid[1] > SHELL_SEGMENTS &&
	    fixed->grid[1] == SHELL_SEGMENTS) {
		(*scans)++; /* its record names the tiles of a segment */
		return fixed->grid[0] == general->grid[0];
	}
	return memcmp(&expected, fixed, sizeof(expected)) == 0;
}

/* The program of a kind of so many rows and verifiers (0: as many as its rows are for) by a model, or NULL */
static struct execution_program *step_program(struct ds41f_tp2_model *model,
					      enum program_kind kind,
					      uint32_t rows, uint32_t verifiers)
{
	struct ds41f_tp2_program_description build = { 0 };
	struct step_companion_program companions = { 0 };
	struct execution_program *program = NULL;
	bool made = ds41f_tp2_model_program_description(model, &build) ==
		    STATUS_OK;
	build.batch_verifiers = verifiers;
	made = made &&
	       ds41f_tp_program_prepare(&build, &test_host_memory_backend,
					cards, reported, kind, rows, &program,
					&companions) == STATUS_OK;
	expect(made, "a model's step", "the program is made");
	return program;
}

/* A card's launches with a value of the knob against those without */
static void check_shell(uint32_t card, uint32_t kind, uint32_t knob,
			const struct program_card_record *general,
			const struct program_card_record *fixed)
{
	static const char title[] = "--step_shell_kernels";
	uint32_t counts[SHELL_KERNELS] = { 0 }, scans = 0;
	bool same = general->launch_count == fixed->launch_count;
	for (uint32_t at = 0; same && at < fixed->launch_count; at++)
		same = is_swapped(card, &general->launches[at],
				  &fixed->launches[at], counts, &scans);
	expect(same, title, "a launch is the general one but for its kernel");
	for (uint32_t index = 0; index < SHELL_KERNELS; index++) {
		const struct shell_kernel *const own = &shell_kernels[index];
		/* the values of 8 rows are the first part's */
		const uint32_t part =
			own->part == DS41F_STEP_SHELL_VALUES &&
					kind <= SHELL_8_ROWS_FOUR ?
				DS41F_STEP_SHELL_EIGHT :
				own->part;
		const uint32_t due =
			(knob & part) != 0 &&
					(own->rank_width == 0 ||
					 own->rank_width == rank_widths[card]) ?
				own->launches[kind] :
				0;
		if (counts[index] != due)
			(void)printf("%" PRIu32 " rows, %" PRIu32
				     " drafts, card %" PRIu32 ", knob %" PRIu32
				     ": %" PRIu32 " launches of %" PRIu32 "\n",
				     shell_steps[kind].rows,
				     shell_steps[kind].verifiers, card, knob,
				     counts[index], due);
		expect(counts[index] == due, own->fixed,
		       "the launches of a step");
	}
	expect(scans == ((knob & DS41F_STEP_SHELL_SCANS) != 0 ?
				 shell_steps[kind].scans :
				 0),
	       title, "the scans of 256 segments");
	struct kernel_launch other = fixed->launches[0];
	other.grid[0]++;
	expect(!is_swapped(card, &general->launches[0], &other, counts, &scans),
	       title, "PLANTED: a launch of another grid");
}

static void check_shells(void)
{
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2
	};
	const struct ds41f_tp2_model_description description =
		description_of(SHELL_CONTEXT, true, false);
	const uint32_t before = ds41f_step_shell_kernels;
	struct ds41f_tp2_model *models[KNOB_VALUES] = { NULL };
	struct pack_record *pack = NULL;
	bool made = ds41f_test_model_v41_draft_pack_open(change, &pack) ==
		    STATUS_OK;
	for (uint32_t value = 0; made && value < KNOB_VALUES; value++) {
		ds41f_step_shell_kernels = shell_knobs[value];
		made = ds41f_tp2_model_create(pack, &description,
					      &models[value]) == STATUS_OK;
		if (made)
			floors_set(models[value]);
	}
	ds41f_step_shell_kernels = before;
	expect(made, "--step_shell_kernels", "the models are made");
	for (uint32_t kind = 0; made && kind < SHELL_PROGRAMS; kind++) {
		struct execution_program *const general = step_program(
			models[0], PROGRAM_BATCH, shell_steps[kind].rows,
			shell_steps[kind].verifiers);
		for (uint32_t value = 1; value < KNOB_VALUES; value++) {
			struct execution_program *const fixed =
				step_program(models[value], PROGRAM_BATCH,
					     shell_steps[kind].rows,
					     shell_steps[kind].verifiers);
			expect(fixed == NULL ||
				       ds41f_test_program_fits(
					       "--step_shell_kernels", fixed),
			       "--step_shell_kernels",
			       "every launch fits its card and covers its work");
			for (uint32_t card = 0;
			     general != NULL && fixed != NULL && card < CARDS;
			     card++)
				check_shell(card, kind, shell_knobs[value],
					    &general->cards[card],
					    &fixed->cards[card]);
			free(fixed);
		}
		free(general);
	}
	for (uint32_t value = 0; value < KNOB_VALUES; value++)
		ds41f_tp2_model_destroy(models[value]);
	pack_close(pack);
}

/* The sums of a card's step that alone differ between two programs, each by the step's block; ALL_OTHERS, and a line
 * that names the launch, if anything else does or one of them is not a sum with column owners over the program's rows
 * of the model's width */
#define ALL_OTHERS UINT32_MAX
static uint32_t live_sums(uint32_t card, uint32_t rows,
			  const struct execution_program *whole,
			  const struct execution_program *live)
{
	const struct program_card_record *const one = &whole->cards[card],
						*const other =
							&live->cards[card];
	uint32_t sums = 0;
	if (one->launch_count != other->launch_count ||
	    one->arena_byte_count != other->arena_byte_count)
		return ALL_OTHERS;
	for (uint32_t at = 0; at < one->launch_count; at++) {
		struct kernel_launch launch = other->launches[at];
		struct exact_ring_arguments ring;
		if (memcmp(&launch, &one->launches[at], sizeof(launch)) == 0)
			continue;
		memcpy(&ring, launch.argument, sizeof(ring));
		const bool is_sum =
			is_named(card, &launch, KERNEL_EXACT_RING) &&
			ring.mode == EXACT_RING_BF16_SUM_COLUMNS &&
			ring.vectors == rows &&
			(uint64_t)ring.packs_per_owner * CARDS *
					EXACT_RING_PACK_BYTES ==
				(uint64_t)ring.vectors * DS41F_HIDDEN *
					sizeof(uint16_t) &&
			ring.live_step == other->step_offset + 1u;
		ring.live_step = 0;
		memcpy(launch.argument, &ring, sizeof(ring));
		if (!is_sum ||
		    memcmp(&launch, &one->launches[at], sizeof(launch)) != 0) {
			(void)printf("FAILED: card %" PRIu32 ", launch %" PRIu32
				     " of a step of %" PRIu32
				     " rows: mode %" PRIu32 ", %" PRIu32
				     " vectors, %" PRIu32 " packs an owner\n",
				     card, at, rows, ring.mode, ring.vectors,
				     ring.packs_per_owner);
			return ALL_OTHERS;
		}
		sums++;
	}
	return sums;
}

/* A step of a program kind and its rows, and the sums of a layer on a card that carry its live rows alone */
static const struct live_step {
	const char *title;
	uint32_t rows, verifiers, sums;
	enum program_kind kind;
} live_steps[] = { { "live rows, a thin step", LINEAR_MAXIMUM_ROWS, 0u, 0u,
		     PROGRAM_THIN },
		   { "live rows, 8 of one user", LINEAR_MAXIMUM_ROWS, 1u,
		     SUMS_PER_LAYER, PROGRAM_BATCH },
		   { "live rows, 12 of one user", TWELVE_ROWS, 1u,
		     SUMS_PER_LAYER, PROGRAM_BATCH },
		   { "live rows, 24 of one user", TWELVE_ROWS + TWELVE_ROWS, 1u,
		     SUMS_PER_LAYER, PROGRAM_BATCH },
		   { "live rows, 8 of two users", LINEAR_MAXIMUM_ROWS,
		     TWO_USERS, 0u, PROGRAM_BATCH },
		   { "live rows, 8 of four users", LINEAR_MAXIMUM_ROWS,
		     SESSIONS, 0u, PROGRAM_BATCH },
		   { "live rows, 24 of four users", TWELVE_ROWS + TWELVE_ROWS,
		     SESSIONS, 0u, PROGRAM_BATCH } };

/* The program of a step with and without --tp_ring_live_rows: a sum behind attention and one behind the experts. Both
 * are one ring over the step's rows by a serve's recipe; without exl3_wide_entry a step of more than 8 rows sums its
 * experts a slab at a time, and those rings carry every row (sums_step_rows, ds41f_program_gathers.c) */
static void check_live_rows(void)
{
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2
	};
	struct ds41f_tp2_model_description description =
		description_of(SHELL_CONTEXT, true, false);
	struct ds41f_tp2_model *models[] = { NULL, NULL };
	struct pack_record *pack = NULL;
	bool made = ds41f_test_model_v41_draft_pack_open(change, &pack) ==
		    STATUS_OK;
	description.ring_column_owners = true;
	for (uint32_t live = 0; made && live <= 1u; live++) {
		description.ring_live_rows = live != 0;
		made = ds41f_tp2_model_create(pack, &description,
					      &models[live]) == STATUS_OK;
		if (made)
			floors_set(models[live]);
	}
	expect(made, "--tp_ring_live_rows", "the models are made");
	for (uint32_t at = 0;
	     made && at < sizeof(live_steps) / sizeof(live_steps[0]); at++) {
		const struct live_step *const step = &live_steps[at];
		struct execution_program *const whole = step_program(
			models[0], step->kind, step->rows, step->verifiers);
		struct execution_program *const live = step_program(
			models[1], step->kind, step->rows, step->verifiers);
		for (uint32_t card = 0;
		     whole != NULL && live != NULL && card < CARDS; card++) {
			const uint32_t sums =
				live_sums(card, step->rows, whole, live);
			(void)printf("%s: card %" PRIu32 ", %" PRIu32
				     " sums of the live rows\n",
				     step->title, card, sums);
			expect(sums == DS41F_LAYERS * step->sums, step->title,
			       "the sums over the rows of one user's step alone take its live ones");
		}
		free(live);
		free(whole);
	}
	for (uint32_t live = 0; live <= 1u; live++)
		ds41f_tp2_model_destroy(models[live]);
	pack_close(pack);
}

int main(void)
{
	(void)setvbuf(stdout, NULL, _IOLBF,
		      0); /* a failure's line survives a sanitizer's stop */
	test_host_memory_backend_reset(CARDS, CARD_BYTES);
	bool is_open = true;
	for (uint32_t card = 0; card < CARDS; card++) {
		reported[card].arithmetic_class = ARITHMETIC_CLASS_SM_80;
		reported[card].memory_total_bytes =
			reported[card].memory_free_bytes = REPORTED_BYTES;
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		is_open = test_host_memory_backend.card_open(card, CARD_BYTES,
							     &cards[card]) ==
				  STATUS_OK &&
			  is_open;
	}
	expect(is_open, "every form", "the host cards open");
	for (uint32_t form = 0;
	     is_open && form < sizeof(forms) / sizeof(forms[0]); form++)
		for (uint32_t routed_first = 0; routed_first <= 1u;
		     routed_first++)
			check_form(&forms[form], routed_first);
	for (uint32_t split = 0; is_open && split <= 1u; split++)
		check_tables(&forms[0], split != 0);
	if (is_open) {
		check_shells();
		check_live_rows();
	}
	for (uint32_t card = 0; card < CARDS; card++)
		if (cards[card] != NULL)
			test_host_memory_backend.card_close(cards[card],
							    WAIT_NS);
	(void)printf("ds41f_tp_fitq2_program_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
