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
 * --tp_chunk_kernels: with and without slices, toggle the rank bit on a wide chunk of two halves. The pooled layers'
 * cores of a half of 512 rows or 1,024 are two launches, the row form of a rank, in place of three over the same
 * record; every other launch is the same, the window's cores and a full chunk's or a shorter one's too, and so are the
 * cards' bytes. In the same programs, with --tp_router_gather_rows=512, the launches of wq_a with wkv
 * (DS41F_KERNEL_ORDERED_PAIR) and of the router's own form (DS41F_KERNEL_DENSE_ROUTER) are counted.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/copy_records.h"
#include "models/model_tensor.h"
#include "models/deepseek_v41_flash/builder/ds41f_builder.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_sum_trunk.h"
#include "engine/library/tensor_parallel/tp_exchange_records.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
#include "engine/library/fitq2/fitq2_step_records.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/library/sampling/sampler_shard_records.h"
#include "models/deepseek_v41_flash/draft/ds41f_dspark_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/library/bf16_linear/trunk_mma_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_core_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state_records.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan_records.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "models/deepseek_v41_flash/linear/ds41f_prefill_math_records.h"
#include "support/host_memory_backend.h"
#include "models/deepseek_v41_flash/options/ds41f_splits.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/support/ds41f_program_fit.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_exchange_phases.h"

#define CARDS DS41F_TP4_RANKS
#define SESSIONS 4u
#define REPORTED_BYTES (1ull << 40u)
#define CARD_BYTES 4096u
#define WAIT_NS 1000000000ull
#define WIDE_ROWS 1024u
#define CHUNK_MOST_ROWS 2048u
#define LARGE_FRONT_EXTRA_LIMIT (640u * 1024u * 1024u)
#define UPPER_SHORT_ROWS 2816u
#define LARGE_FRONT_ROTATION 4u
#define SHORT_CHUNK_ROWS 512u
#define TAIL_ROWS 448u /* a wide chunk below the row form of a rank */
#define RATIO_TWO_LAYERS 18u /* the layers whose core reads a pool of ratio 2 */
#define HALVES_CORES (RATIO_TWO_LAYERS + RATIO_TWO_LAYERS)
#define WIDE_LAYERS \
	20u /* the layers a wide chunk runs whole, ahead of layer 20's front in pieces of 1,024 rows */
#define WIDE_HALVES (WIDE_LAYERS + WIDE_LAYERS)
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
static struct execution_program *
step_program_form(struct ds41f_tp2_model *model, enum program_kind kind,
		  uint32_t rows, uint32_t verifiers, bool solo,
		  uint32_t pair_first)
{
	struct ds41f_tp2_program_description build = { 0 };
	struct step_companion_program companions = { 0 };
	struct execution_program *program = NULL;
	if (model == NULL) {
		expect(false, "a model's step", "the model is made");
		return NULL;
	}
	bool made = ds41f_tp2_model_program_description(model, &build) ==
		    STATUS_OK;
	build.batch_verifiers = verifiers;
	build.solo_full = solo;
	build.pair_first = pair_first;
	build.padded_full = !solo && kind == PROGRAM_FULL &&
			    (rows > CHUNK_MOST_ROWS ||
			     (model->sum != NULL &&
			      model->sum->rows == DS41F_TP_LARGE_ROWS &&
			      (rows == SHORT_CHUNK_ROWS || rows == WIDE_ROWS ||
			       rows == CHUNK_MOST_ROWS)));
	made = made &&
	       ds41f_tp_program_prepare(&build, &test_host_memory_backend,
					cards, reported, kind, rows, &program,
					&companions) == STATUS_OK;
	expect(made, "a model's step", "the program is made");
	return program;
}

static struct execution_program *step_program(struct ds41f_tp2_model *model,
					      enum program_kind kind,
					      uint32_t rows, uint32_t verifiers)
{
	return step_program_form(model, kind, rows, verifiers, false, 0);
}

/* Only merged upper layers may send signed partials in both directions. */
static void check_upper(const struct execution_program *program, bool packed)
{
	if (program == NULL)
		return;
	for (uint32_t rank = 0; rank < CARDS; rank++) {
		const struct program_card_record *const own =
			&program->cards[rank];
		uint32_t folds = 0, outputs = 0, rings = 0;
		bool valid = true;
		for (uint32_t i = 0; i < own->launch_count; i++) {
			const struct kernel_launch *const launch =
				&own->launches[i];
			if (is_named(rank, launch, "sum_upper_fold")) {
				struct ds41f_upper_arguments a;
				memcpy(&a, launch->argument, sizeof(a));
				folds++;
				rings += a.ring;
				valid = valid && a.rank == rank &&
					a.first + a.rows <=
						program->row_count /
							DS41F_CHUNK_HALVES;
			}
			outputs += is_named(rank, launch, "sum_upper_expand");
		}
		expect(valid && outputs == folds && (folds != 0) == packed &&
			       (!packed || (rings != 0 && rings < folds)),
		       "bit 32", "upper owners fold and return both sites");
	}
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

/* Each verifier reads a distinct anchor. Each group uses its own sampler calls behind the target's. */
static bool calls_in_order(uint32_t card,
			   const struct program_card_record *program,
			   uint32_t rows, uint32_t verifiers, bool plant)
{
	uint32_t anchors = 0, calls = 0;
	const uint32_t slabs = rows / STEP_BATCH_SLAB_ROWS;
	for (uint32_t at = 0; at < program->launch_count; at++) {
		const struct kernel_launch *const launch =
			&program->launches[at];
		if (is_named(card, launch, DS41F_KERNEL_VERIFY_MATCHES)) {
			struct ds41f_verify_matches_arguments verify;
			memcpy(&verify, launch->argument, sizeof(verify));
			if (verify.verifier != anchors ||
			    verify.row_count != rows)
				return false;
			anchors++;
		}
		if (is_named(card, launch, KERNEL_SAMPLER_SHARD)) {
			struct sampler_shard_arguments sampler;
			memcpy(&sampler, launch->argument, sizeof(sampler));
			if (plant && calls == slabs + DS41F_DRAFT_BLOCK)
				sampler.call = slabs;
			if (sampler.call != calls)
				return false;
			calls++;
		}
	}
	const uint32_t groups = (verifiers + DS41F_DRAFT_BATCH_SLOTS - 1u) /
				DS41F_DRAFT_BATCH_SLOTS;
	return anchors == verifiers &&
	       calls == slabs + groups * DS41F_DRAFT_BLOCK;
}

static void check_extended(struct pack_record *pack)
{
	struct batch_shape {
		uint32_t rows, verifiers;
	};
	static const struct batch_shape shapes[] = { { 32, 8 },	 { 48, 8 },
						     { 64, 8 },	 { 16, 16 },
						     { 32, 16 }, { 48, 12 },
						     { 48, 16 }, { 64, 16 } };
	struct ds41f_tp2_model_description description =
		description_of(SHELL_CONTEXT, true, false);
	description.limits.session_capacity = STEP_BATCH_EXTENDED_SESSIONS;
	struct ds41f_tp2_model *model = NULL;
	const bool made = ds41f_tp2_model_create(pack, &description, &model) ==
			  STATUS_OK;
	expect(made, "extended BATCH", "the model is made");
	if (!made)
		return;
	floors_set(model);
	for (size_t index = 0; index < sizeof(shapes) / sizeof(shapes[0]);
	     index++) {
		const uint32_t rows = shapes[index].rows,
			       verifiers = shapes[index].verifiers;
		struct execution_program *const program =
			step_program(model, PROGRAM_BATCH, rows, verifiers);
		if (program == NULL)
			continue;
		expect(ds41f_test_program_fits("extended BATCH", program),
		       "extended BATCH", "the launches fit");
		for (uint32_t card = 0; card < CARDS; card++) {
			const struct program_card_record *const own =
				&program->cards[card];
			expect(calls_in_order(card, own, rows, verifiers,
					      false),
			       "extended BATCH", "distinct calls");
			if (verifiers > DS41F_DRAFT_BATCH_SLOTS)
				expect(!calls_in_order(card, own, rows,
						       verifiers, true),
				       "extended BATCH",
				       "a repeated sampler call is caught");
		}
		free(program);
	}
	ds41f_tp2_model_destroy(model);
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
	if (made)
		check_extended(pack);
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

/* The programs of a chunk and their cores in the row form of a rank: one a half and pooled layer, or one a layer where
 * the chunk runs whole; the launches of wq_a with wkv, layer 20's front among them; and those of the router's own
 * form, a rank's share of a half: a chunk that runs whole gathers no scores */
static const struct core_chunk {
	const char *title;
	enum program_kind kind;
	uint32_t rows, cores, pairs, routers;
} core_chunks[] = {
	{ "a wide chunk of 2,048 rows", PROGRAM_WIDE, CHUNK_MOST_ROWS,
	  HALVES_CORES, WIDE_HALVES + CHUNK_MOST_ROWS / WIDE_ROWS,
	  WIDE_HALVES },
	{ "a wide chunk of 1,024 rows", PROGRAM_WIDE, WIDE_ROWS, HALVES_CORES,
	  WIDE_HALVES + 1u, WIDE_HALVES },
	{ "a wide chunk of 512 rows", PROGRAM_WIDE, SHORT_CHUNK_ROWS,
	  RATIO_TWO_LAYERS, WIDE_LAYERS + 1u, 0u },
	{ "a wide chunk of 448 rows", PROGRAM_WIDE, TAIL_ROWS, 0u, 0u, 0u },
	{ "a full chunk of 2,048 rows", PROGRAM_FULL, CHUNK_MOST_ROWS, 0u,
	  DS41F_LAYERS + DS41F_LAYERS, DS41F_LAYERS + DS41F_LAYERS }
};
#define CORE_CHUNKS (sizeof(core_chunks) / sizeof(core_chunks[0]))

/* The first byte in which two launches differ, their size where none does */
static size_t first_other_byte(const struct kernel_launch *one,
			       const struct kernel_launch *other)
{
	const unsigned char *const left = (const unsigned char *)one,
				   *const right = (const unsigned char *)other;
	size_t at = 0;
	while (at < sizeof(*one) && left[at] == right[at])
		at++;
	return at;
}

/* The cores of a card's program that are the row form of a rank where the program without it has the three launches of
 * a pooled layer over the same record; ALL_OTHERS, and a line that names the launch, if anything else differs or a
 * pooled layer's core of the rows is not one */
static uint32_t rank_cores(uint32_t card, bool is_joined,
			   const struct program_card_record *general,
			   const struct program_card_record *ranked)
{
	uint32_t cores = 0, at = 0, from = 0;
	while (at < ranked->launch_count && from < general->launch_count) {
		const struct kernel_launch *const one = &general->launches[from],
						  *const own =
							  &ranked->launches[at];
		struct ds41f_attention_core_arguments_record record;
		memcpy(&record, one->argument, sizeof(record));
		if (is_joined &&
		    is_named(card, one, DS41F_KERNEL_ATTENTION_CORE_SCORES) &&
		    record.pool_ratio == DS41F_POOLED_RATIO) {
			struct kernel_launch scores = *one, values;
			if ((ds41f_prefill_fast_math & DS41F_FAST_ATTENTION) !=
			    0) {
				scores.kernel = own->kernel;
				scores.grid[LAUNCH_DIMENSIONS - 1] = 1u;
				scores.block[0] =
					DS41F_ATTENTION_CORE_ONLINE_THREADS;
				scores.dynamic_shared_byte_count =
					DS41F_ATTENTION_CORE_ONLINE_SHARED_BYTES;
				if (!is_named(
					    card, own,
					    DS41F_KERNEL_ATTENTION_CORE_RANK_ONLINE) ||
				    memcmp(&scores, own, sizeof(scores)) != 0)
					break;
				from += DS41F_ATTENTION_CORE_MOST_LAUNCHES;
				at++;
				cores++;
				continue;
			}
			if (from + DS41F_ATTENTION_CORE_MOST_LAUNCHES >
				    general->launch_count ||
			    at + DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES >
				    ranked->launch_count)
				break;
			values = one[DS41F_ATTENTION_CORE_SOFTMAX_LAUNCHES];
			scores.kernel = own[0].kernel;
			scores.grid[LAUNCH_DIMENSIONS - 1] =
				DS41F_ATTENTION_CORE_SPAN_SCORE_BLOCKS;
			scores.dynamic_shared_byte_count =
				DS41F_ATTENTION_CORE_RANK_SCORES_SHARED_BYTES;
			values.kernel = own[1].kernel;
			values.grid[LAUNCH_DIMENSIONS - 1] = 1u;
			values.block[0] =
				DS41F_ATTENTION_CORE_ROW_VALUE_THREADS;
			values.dynamic_shared_byte_count =
				DS41F_ATTENTION_CORE_RANK_VALUES_SHARED_BYTES;
			if (!is_named(card, &one[1],
				      DS41F_KERNEL_ATTENTION_CORE_SOFTMAX) ||
			    !is_named(
				    card,
				    &one[DS41F_ATTENTION_CORE_SOFTMAX_LAUNCHES],
				    DS41F_KERNEL_ATTENTION_CORE_WEIGHTED_VALUES) ||
			    !is_named(card, &own[0],
				      DS41F_KERNEL_ATTENTION_CORE_RANK_SCORES) ||
			    !is_named(card, &own[1],
				      DS41F_KERNEL_ATTENTION_CORE_RANK_VALUES) ||
			    memcmp(&scores, &own[0], sizeof(scores)) != 0 ||
			    memcmp(&values, &own[1], sizeof(values)) != 0)
				break;
			from += DS41F_ATTENTION_CORE_MOST_LAUNCHES;
			at += DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES;
			cores++;
		} else {
			if (first_other_byte(one, own) != sizeof(*one))
				break;
			from++;
			at++;
		}
	}
	if (at == ranked->launch_count && from == general->launch_count)
		return cores;
	(void)printf("card %" PRIu32 ", launch %" PRIu32 " of %" PRIu32
		     " is another than the general program's %" PRIu32
		     " of %" PRIu32 "\n",
		     card, at, ranked->launch_count, from,
		     general->launch_count);
	if (at < ranked->launch_count && from < general->launch_count) {
		struct test_host_memory_backend_kernel own, one;
		if (test_host_memory_backend_kernel_of(
			    card, ranked->launches[at].kernel, &own) &&
		    test_host_memory_backend_kernel_of(
			    card, general->launches[from].kernel, &one))
			(void)printf("  %s and %s, other from byte %zu on\n",
				     own.function_name, one.function_name,
				     first_other_byte(&general->launches[from],
						      &ranked->launches[at]));
	}
	return ALL_OTHERS;
}

/* The launches of a card's program that run one kernel */
static uint32_t named_count(uint32_t card,
			    const struct program_card_record *launches,
			    const char *name)
{
	uint32_t count = 0;
	for (uint32_t at = 0; at < launches->launch_count; at++)
		count += is_named(card, &launches->launches[at], name) ? 1u :
									 0u;
	return count;
}

/* Only an input with no index sibling may be overwritten. The copy must have the product's rows and cone. */
static bool rank_products_match(uint32_t card,
				const struct program_card_record *own,
				uint32_t layers)
{
	uint32_t queries = 0, outputs = 0, indexed = 0;
	for (uint32_t layer = 0; layer < layers; layer++)
		indexed += (uint32_t)((DS41F_INDEX_LAYERS >> layer) & 1u);
	bool converted = false;
	for (uint32_t i = 0; i < own->launch_count; i++) {
		const struct kernel_launch *const launch = &own->launches[i];
		const bool query =
			is_named(card, launch, DS41F_KERNEL_RANK_QUERY);
		const bool output =
			is_named(card, launch, DS41F_KERNEL_RANK_OUTPUT);
		if (converted != (query || output))
			return false;
		if (converted) {
			const uint32_t width = query ? DS41F_QUERY_RANK :
						       DS41F_RANK_GROUP_VALUES;
			if (launch[-1].grid[0] * DS41F_HALF_THREADS *
					    DS41F_HALF_VALUES !=
				    WIDE_ROWS * width ||
			    launch->argument_byte_count !=
				    TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES ||
			    memcmp(launch[-1].argument, launch->argument,
				   launch->argument_byte_count) != 0)
				return false;
			queries += query ? 1u : 0u;
			outputs += output ? 1u : 0u;
		}
		converted = is_named(card, launch, DS41F_KERNEL_GROUPS_HALF);
	}
	const uint32_t halves = CHUNK_MOST_ROWS / WIDE_ROWS;
	return !converted && queries == (layers - indexed) * halves &&
	       outputs == layers * halves;
}

/* The programs of a chunk with and without the row form of a rank */
static void check_rank_cores(uint32_t flags)
{
	static const char title[] = "--tp_chunk_kernels";
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2
	};
	struct ds41f_tp2_model_description description =
		description_of(DS41F_CONTEXT_WITHOUT_CANDIDATES, true, false);
	const uint32_t before = ds41f_tp_chunk_kernels;
	const uint32_t prompt_before = ds41f_prompt_products;
	const bool prompt = (flags & DS41F_TP_CHUNK_SLICES) != 0;
	ds41f_prompt_products = prompt ? DS41F_PROMPT_ALL : 0u;
	struct ds41f_tp2_model *models[] = { NULL, NULL };
	struct pack_record *pack = NULL;
	bool made = ds41f_test_model_v41_draft_pack_open(change, &pack) ==
		    STATUS_OK;
	description.limits.row_capacity = CHUNK_MOST_ROWS;
	description.split_overlap = DS41F_SPLIT_PIPELINE;
	description.split_least_rows = WIDE_ROWS;
	description.router_gather_rows = SHORT_CHUNK_ROWS;
	description.dense_staged = DENSE_STAGED_MOST_OUTPUTS;
	for (uint32_t with = 0; made && with <= 1u; with++) {
		ds41f_tp_chunk_kernels = flags |
					 (with != 0 ? DS41F_TP_CHUNK_RANK : 0u);
		made = ds41f_tp2_model_create(pack, &description,
					      &models[with]) == STATUS_OK;
		if (made)
			floors_set(models[with]);
	}
	ds41f_tp_chunk_kernels = before;
	ds41f_prompt_products = prompt_before;
	expect(made, title, "the models are made");
	for (uint32_t card = 0; made && card < CARDS; card++)
		expect(models[0]->stages[card]
				       ->model->cards[card]
				       .arena_byte_count ==
			       models[1]
				       ->stages[card]
				       ->model->cards[card]
				       .arena_byte_count,
		       title, "a card's bytes are the same");
	for (size_t at = 0; made && at < CORE_CHUNKS; at++) {
		const struct core_chunk *const chunk = &core_chunks[at];
		struct execution_program *const general =
			step_program(models[0], chunk->kind, chunk->rows, 0);
		struct execution_program *const ranked =
			step_program(models[1], chunk->kind, chunk->rows, 0);
		expect(ranked == NULL || ds41f_test_program_fits(title, ranked),
		       title, "every launch fits its card and covers its work");
		for (uint32_t card = 0;
		     general != NULL && ranked != NULL && card < CARDS;
		     card++) {
			/* This map uses the fq2_fq3 pair. Only 512-row portions take these slice kernels. */
			const struct program_card_record *const own =
				&ranked->cards[card];
			const bool slices = (flags & DS41F_TP_CHUNK_SLICES) !=
					    0;
			const uint32_t due =
				!slices				? 0u :
				chunk->rows == WIDE_ROWS	? WIDE_HALVES :
				chunk->rows == SHORT_CHUNK_ROWS ? WIDE_LAYERS :
								  0u;
			expect(named_count(card, own,
					   "fitq2_slice_gate_up_fq2_fq3") ==
					       due &&
				       named_count(card, own,
						   "fitq2_slice_down_fq2_fq3") ==
					       due,
			       chunk->title,
			       "only bit 2 selects the slice products");
			const bool products =
				(flags & DS41F_TP_CHUNK_PRODUCTS) != 0;
			/* A 1,024-row wide chunk has halves of 512, then layer 20's front on all 1,024. */
			const uint32_t mixes =
				!prompt || chunk->rows < WIDE_ROWS ?
					0u :
				chunk->rows == WIDE_ROWS ?
					1u :
				chunk->kind == PROGRAM_WIDE ?
					WIDE_HALVES + WIDE_HALVES +
						CHUNK_MOST_ROWS / WIDE_ROWS :
					DS41F_LAYERS * SUMS_PER_LAYER *
						(CHUNK_MOST_ROWS / WIDE_ROWS);
			expect(named_count(card, own, DS41F_KERNEL_DENSE_MIX) ==
					       mixes &&
				       named_count(
					       card, own,
					       DS41F_KERNEL_GROUPS_PRODUCT) ==
					       0 &&
				       named_count(
					       card, own,
					       DS41F_KERNEL_QUERY_PRODUCT) == 0,
			       chunk->title,
			       "the mix takes 1024 rows and pipeline products stay absent");
			const uint32_t packed =
				named_count(card, own, DS41F_KERNEL_PACKED) +
				named_count(card, own,
					    DS41F_KERNEL_PACKED_WORDS);
			expect((packed != 0) == products &&
				       (named_count(card, own,
						    KERNEL_ROUTER_WIDE_COUNT
						    "_atomic") != 0) ==
					       products &&
				       (named_count(card, own,
						    KERNEL_ROUTER_WIDE_PLACE
						    "_atomic") != 0) ==
					       products,
			       chunk->title,
			       "only bit 4 selects packed conversions and atomic masks");
			const uint32_t cores = rank_cores(card,
							  chunk->cores != 0,
							  &general->cards[card],
							  &ranked->cards[card]);
			const uint32_t whole_pairs = named_count(
				card, own, DS41F_KERNEL_PAIR_PRODUCT);
			const uint32_t pairs =
				whole_pairs +
				named_count(card, own,
					    DS41F_KERNEL_ORDERED_PAIR);
			const uint32_t whole_due =
				!prompt || !products ||
						chunk->rows < WIDE_ROWS ?
					0u :
				chunk->rows == WIDE_ROWS ? 1u :
							   chunk->pairs;
			expect(whole_pairs == whole_due, chunk->title,
			       "only the pairs of 1024 rows use the full tiles");
			const uint32_t layers =
				!prompt || chunk->rows != CHUNK_MOST_ROWS ? 0u :
				chunk->kind == PROGRAM_WIDE ? WIDE_LAYERS :
							      DS41F_LAYERS;
			expect(rank_products_match(card, own, layers),
			       chunk->title,
			       "each last reader has one conversion on full halves alone");
			const uint32_t routers =
				named_count(card, &ranked->cards[card],
					    DS41F_KERNEL_DENSE_ROUTER);
			(void)printf("%s: card %" PRIu32 ", %" PRIu32
				     " cores of two launches, %" PRIu32
				     " of wq_a with wkv, %" PRIu32
				     " of the router's own form\n",
				     chunk->title, card, cores, pairs, routers);
			expect(pairs == (products ? chunk->pairs : 0u),
			       chunk->title,
			       "a half's wq_a and wkv are one launch");
			expect(routers == (products ? chunk->routers : 0u),
			       chunk->title,
			       "a rank's share of a half's router is its own form");
			expect(cores == chunk->cores, chunk->title,
			       "the pooled layers' cores of 512 rows and more in a wide chunk alone are others");
			expect(chunk->cores == 0 ||
				       rank_cores(card, false,
						  &general->cards[card],
						  &ranked->cards[card]) ==
					       ALL_OTHERS,
			       chunk->title,
			       "PLANTED: a core of two launches where three are due");
		}
		free(ranked);
		free(general);
	}
	for (uint32_t with = 0; with <= 1u; with++)
		ds41f_tp2_model_destroy(models[with]);
	pack_close(pack);
}

static struct device_card *sum_graph_card;

/* All front layers except the embedding's reader and pool producers. */
static bool pair_layer(uint32_t layer)
{
	return layer != 0 && layer < DS41F_DECODER_FIRST_LAYER &&
	       ((DS41F_SOURCE_LAYERS >> layer) & 1u) == 0;
}

enum sum_back { SUM_BACK_PUBLISH = 1, SUM_BACK_HIDDEN, SUM_BACK_PICKS };

/* An independent check of both graph tables before the driver creates
 * them. Each reply is one slab after the matching upload. */
MUST_CHECK static result_status
observe_sums(struct device_card *card, const struct kernel_launch *launches,
	     uint32_t count, uint32_t *graph)
{
	const bool shared = (ds41f_prefill_fast_math & DS41F_FAST_EXPERTS) != 0;
	const bool packed = (ds41f_prefill_fast_math & DS41F_FAST_SUMS) != 0;
	const bool codes = shared && packed;
	if (card != sum_graph_card ||
	    count !=
		    DS41F_SUM_GRAPH_NODES + (shared ? DS41F_SUM_QA_NODES : 0u) +
			    (shared ?
				     DS41F_SUM_PAIRS * (DS41F_SUM_SHARED_NODES +
							(codes ? 1u : 0u)) :
				     0u))
		return STATUS_INVALID_ARGUMENT;
	uint32_t at = 0;
	for (uint32_t tag = 0; tag < DS41F_SUM_SITES * DS41F_SUM_PAIRS; tag++) {
		const uint32_t layer =
			tag / (DS41F_SUM_SITES * DS41F_SUM_SLOTS);
		const bool ring = tag / DS41F_SUM_SLOTS % DS41F_SUM_SITES != 0;
		const bool engram =
			ring && (DS41F_ENGRAM_LAYERS >> (layer + 1u) & 1u) != 0;
		const bool qa = ring && shared && pair_layer(layer + 1u);
		const uint32_t end = at + DS41F_SUM_SITES_NODES +
				     (qa ? 1u : 0u) +
				     (!ring && codes ? 1u : 0u) +
				     (!ring  ? DS41F_SUM_ROUTE_NODES :
				      engram ? DS41F_SUM_ENGRAM_NODES :
					       0u);
		if (end > count)
			return STATUS_INVALID_ARGUMENT;
		struct ds41f_sum_arguments a;
		struct exchange_copy_arguments copy;
		memcpy(&a, launches[at].argument, sizeof(a));
		memcpy(&copy, launches[end - SUM_BACK_HIDDEN].argument,
		       sizeof(copy));
		const uint64_t bytes = (uint64_t)a.stride *
				       DS41F_SUM_VECTOR_BYTES /
				       DS41F_SUM_HALF_SLABS;
		if (qa) {
			struct trunk_ordered_pair_arguments p;
			const struct kernel_launch *const pair =
				&launches[end - SUM_BACK_PICKS];
			memcpy(&p, pair->argument, sizeof(p));
			const uint32_t rows =
				(uint32_t)(bytes /
					   (uint64_t)DS41F_SUM_ROW_BYTES);
			if (pair->argument_byte_count != sizeof(p) ||
			    pair->grid[0] != rows / DS41F_SUM_TILE ||
			    pair->grid[1] !=
				    DS41F_SUM_QA_COLUMNS / DS41F_SUM_TILE ||
			    p.first.input_size != DS41F_HIDDEN ||
			    p.first.output_size != DS41F_QUERY_RANK ||
			    p.first.row_count != rows ||
			    p.first.segment_count != 1u ||
			    p.first.k_split_count != 1u ||
			    p.first.output_offset != copy.source.offset ||
			    p.second_output_offset !=
				    p.first.output_offset +
					    (uint64_t)rows * DS41F_SUM_QA_BYTES)
				return STATUS_INVALID_ARGUMENT;
		}
		if (a.tag != tag || a.slot != tag % DS41F_SUM_SLOTS ||
		    a.ring != ring || a.rank != 0 ||
		    a.first != (a.slot % DS41F_SUM_HALF_SLABS) *
				       (a.stride / DS41F_SUM_HALF_SLABS) ||
		    launches[end - SUM_BACK_HIDDEN].kernel != BACKEND_COPY ||
		    copy.source.address_word_offset != EXCHANGE_OWN_ARENA ||
		    copy.destination.address_word_offset != 0 ||
		    copy.destination.offset !=
			    (uint64_t)DS41F_SUM_HEADER + a.slot * bytes ||
		    copy.byte_count !=
			    (qa ? bytes / (uint64_t)DS41F_SUM_ROW_BYTES *
					     DS41F_SUM_PAIR_BYTES :
			     !ring && codes ?
				  bytes / (uint64_t)DS41F_SUM_ROW_BYTES *
					     DS41F_SUM_CODE_BYTES :
				  bytes) ||
		    ((packed || (ring && shared)) ?
			     launches[at + 1u].argument_byte_count !=
				     sizeof(struct ds41f_sum_fold_arguments) :
			     memcmp(launches[at].argument,
				    launches[at + 1u].argument,
				    sizeof(a)) != 0) ||
		    memcmp(launches[at].argument,
			   launches[end - SUM_BACK_PUBLISH].argument,
			   sizeof(a)) != 0)
			return STATUS_INVALID_ARGUMENT;
		if (!ring) {
			memcpy(&copy,
			       launches[end - SUM_BACK_PICKS - (codes ? 1u : 0u)]
				       .argument,
			       sizeof(copy));
			if (launches[end - SUM_BACK_PICKS - (codes ? 1u : 0u)]
					    .kernel != BACKEND_COPY ||
			    copy.byte_count !=
				    bytes / (uint64_t)DS41F_SUM_ROW_BYTES *
					    DS41F_SUM_PICKS)
				return STATUS_INVALID_ARGUMENT;
		}
		at = end + (!ring && shared ? DS41F_SUM_SHARED_NODES : 0u);
	}
	if (at != count)
		return STATUS_INVALID_ARGUMENT;
	*graph = 0;
	return STATUS_OK;
}

/* Planning inspects the fifth ordinal and its memory without opening it. */
static struct card_description_record auxiliary;
static result_status occupancy;
MUST_CHECK static result_status count_auxiliary(uint32_t *count)
{
	*count = CARDS + 1u;
	return STATUS_OK;
}
MUST_CHECK static result_status
describe_auxiliary(uint32_t ordinal, struct card_description_record *out)
{
	if (ordinal != CARDS)
		return STATUS_INVALID_ARGUMENT;
	*out = auxiliary;
	return STATUS_OK;
}
MUST_CHECK static result_status idle_auxiliary(uint32_t ordinal)
{
	return ordinal == CARDS ? occupancy : STATUS_INVALID_ARGUMENT;
}
MUST_CHECK static result_status no_graph(struct device_card *card,
					 uint32_t graph)
{
	(void)card;
	(void)graph;
	return STATUS_DEVICE_ERROR;
}
MUST_CHECK static result_status no_peers(struct device_card *a,
					 struct device_card *b, uint64_t owner,
					 uint64_t word)
{
	(void)a;
	(void)b;
	(void)owner;
	(void)word;
	return STATUS_DEVICE_ERROR;
}

static bool close_ok, closed_card, freed_mapping;
static bool close_fifth(struct device_card *card, uint64_t limit)
{
	closed_card = card == cards[0] && limit == WAIT_NS;
	return close_ok;
}
static void free_reply(void *block)
{
	freed_mapping = closed_card && block == &auxiliary;
}
static void check_fifth_close(void)
{
	struct backend_operations backend = { .card_close = close_fifth,
					      .exchange_free = free_reply };
	for (uint32_t pass = 0; pass <= 1u; pass++) {
		struct ds41f_sum_card *sum = calloc(1, sizeof(*sum));
		expect(sum != NULL, "sum card close", "fixture");
		if (sum == NULL)
			return;
		sum->backend = &backend;
		sum->host = &auxiliary;
		sum->card = cards[0];
		sum->wait = WAIT_NS;
		close_ok = pass != 0;
		closed_card = false;
		freed_mapping = false;
		ds41f_sum_close(sum);
		expect(closed_card && freed_mapping == close_ok,
		       "sum card close",
		       "reply released only after confirmed close");
	}
}
static void check_sum_plan(struct ds41f_tp2_model *model)
{
	const char *const title = "sum card admission";
	struct backend_operations backend = test_host_memory_backend;
	backend.card_count = count_auxiliary;
	backend.card_describe = describe_auxiliary;
	backend.card_idle = idle_auxiliary;
	sum_graph_card = cards[0];
	backend.graph_capture = observe_sums;
	backend.graph_run = no_graph;
	backend.peer_connect = no_peers;
	uint32_t ranks[CARDS];
	for (uint32_t i = 0; i < CARDS; i++)
		ranks[i] = i;
	struct model_tensor_load_request req = { .backend = &backend,
						 .card_order = ranks,
						 .card_count = CARDS,
						 .out = stdout };
	auxiliary = (struct card_description_record){
		.arithmetic_class = ARITHMETIC_CLASS_SM_80,
		.memory_free_bytes = REPORTED_BYTES,
		.memory_reserved_bytes = BACKEND_CUDA_MEMORY_RESERVED_BYTES
	};
	expect(ds41f_sum_plan(model, &req, CARDS + 1u) ==
		       STATUS_INVALID_ARGUMENT,
	       title, "missing");
	expect(ds41f_sum_plan(model, &req, 0) == STATUS_INVALID_ARGUMENT, title,
	       "one of four ranks");
	expect(ds41f_sum_plan(model, &req, CARDS) == STATUS_UNSUPPORTED, title,
	       "wrong arithmetic class");
	auxiliary.arithmetic_class = ARITHMETIC_CLASS_SM_120;
	occupancy = STATUS_BUSY_VALUE;
	expect(ds41f_sum_plan(model, &req, CARDS) == STATUS_BUSY_VALUE, title,
	       "another compute client");
	occupancy = STATUS_UNSUPPORTED;
	expect(ds41f_sum_plan(model, &req, CARDS) == STATUS_OK, title,
	       "unknown occupancy warns only");
	ds41f_sum_close(model->sum);
	model->sum = NULL;
	model->description.images = true;
	expect(ds41f_sum_plan(model, &req, CARDS) == STATUS_UNSUPPORTED, title,
	       "images");
	model->description.images = false;
	model->description.embedding_in_host = true;
	expect(ds41f_sum_plan(model, &req, CARDS) == STATUS_UNSUPPORTED, title,
	       "host embedding");
	model->description.embedding_in_host = false;
	backend.graph_run = NULL;
	expect(ds41f_sum_plan(model, &req, CARDS) == STATUS_UNSUPPORTED, title,
	       "no graph support");
	backend.graph_run = no_graph;
	req.elastic_sessions = true;
	struct session_range *ranges =
		calloc((size_t)DS41F_MOST_SESSION_RANGES, sizeof(*ranges));
	uint64_t (*extents)[BACKEND_EXTENT_WORDS] =
		calloc((size_t)DS41F_MOST_SESSION_RANGES, sizeof(*extents));
	expect(ranges != NULL && extents != NULL, title, "elastic fixture");
	if (ranges != NULL && extents != NULL) {
		const struct ds41f_plan *const plan = model->canonical;
		const uint32_t count = ds41f_session_ranges_make(plan, ranges);
		for (uint32_t rank = 0; rank < CARDS; rank++) {
			const uint32_t n = ds41f_tp2_growing_extents(
				plan, ranges, count, rank, extents);
			const uint64_t control =
				plan->cards[rank].arena_byte_count -
				DS41F_SUM_LINE;
			expect(n != 0 && extents[n - 1u][1] <= control, title,
			       "control outside growing extents");
		}
	}
	free(extents);
	free(ranges);
	occupancy = STATUS_OK;
	const result_status status = ds41f_sum_plan(model, &req, CARDS);
	expect(status == STATUS_OK && model->sum != NULL, title,
	       "idle and room");
	if (model->sum == NULL)
		return;
	auxiliary.memory_free_bytes =
		model->sum->bytes + auxiliary.memory_reserved_bytes - 1u;
	occupancy = STATUS_BUSY_VALUE;
	expect(ds41f_sum_open(model, &req, CARDS) == STATUS_BUSY_VALUE, title,
	       "became busy while loading");
	ds41f_sum_close(model->sum);
	model->sum = NULL;
	occupancy = STATUS_OK;
	expect(ds41f_sum_plan(model, &req, CARDS) == STATUS_OUT_OF_MEMORY,
	       title, "one byte short");
	ds41f_sum_close(model->sum);
	model->sum = NULL;
}

static void check_tail_cut(struct ds41f_tp2_model *model,
			   const struct execution_program *whole,
			   const struct execution_program *second);
static void check_pairs(struct ds41f_tp2_model *model);

static void check_sum_graphs(struct ds41f_tp2_model *model,
			     struct device_card *extra)
{
	const char *const title = "--tp_sum_card";
	const uint32_t rows = model->canonical->limits.row_capacity;
	const uint32_t slabs = DS41F_SUM_HALF_SLABS;
	const uint32_t sites = WIDE_HALVES * SUMS_PER_LAYER;
	/* The model keeps their addresses while its programs are built. */
	static struct backend_operations backend;
	static struct ds41f_sum_card sum;
	backend = test_host_memory_backend;
	sum_graph_card = extra;
	backend.graph_capture = observe_sums;
	sum = (struct ds41f_sum_card){ .backend = &backend,
				       .card = extra,
				       .wait = WAIT_NS,
				       .rows = rows };
	result_status status = ds41f_sum_layout(&sum, model);
	if (status == STATUS_OK)
		status = ds41f_sum_kernels(&sum);
	expect(status == STATUS_OK, title, "PRO weights and kernels");
	if (status != STATUS_OK) {
		free(sum.trunk);
		return;
	}
	sum.launches = calloc(sum.capacity, sizeof(*sum.launches));
	for (uint32_t rank = 0; rank < CARDS; rank++)
		sum.control[rank] =
			model->canonical->cards[rank].arena_byte_count -
			DS41F_SUM_LINE;
	if (sum.packed) {
		for (uint32_t rank = 0; rank < CARDS; rank++) {
			expect(backend.kernel_prepare(
				       cards[rank], DS41F_SUM_WIRE_MODULE,
				       "sum_pack",
				       sizeof(struct ds41f_sum_pack_arguments),
				       &sum.pack[rank]) == STATUS_OK,
			       title, "packed uploads");
			if (sum.shared)
				expect(backend.kernel_prepare(
					       cards[rank],
					       DS41F_SUM_WIRE_MODULE,
					       "sum_unpack",
					       sizeof(struct fitq2_moe_record),
					       &sum.unpack[rank]) == STATUS_OK,
				       title, "packed replies");
		}
	}
	model->sum = &sum;
	if (model->description.tail_sets &&
	    (ds41f_prefill_fast_math == 0 ||
	     ds41f_prefill_fast_math == DS41F_FAST_FITTED ||
	     ds41f_prefill_fast_math == DS41F_FAST_ENABLED)) {
		struct execution_program *const whole =
			step_program(model, PROGRAM_FULL, TAIL_ROWS, 0);
		if (whole != NULL)
			check_tail_cut(model, whole, NULL);
		check_pairs(model);
		free(whole);
		expect(sum.count == 0 && sum.program == NULL, title,
		       "FULL 448 never posts to the fifth card");
	}
	if (rows == DS41F_TP_LARGE_ROWS &&
	    (ds41f_prefill_fast_math & DS41F_FAST_UPPER) != 0) {
		struct execution_program *const short_end =
			step_program(model, PROGRAM_FULL, SHORT_CHUNK_ROWS, 0);
		expect(short_end != NULL && short_end->padded_full &&
			       !short_end->fitted_padding && sum.count == 0 &&
			       sum.merged == NULL,
		       title, "the short merged step stays on the main cards");
		check_upper(short_end, true);
		free(short_end);
	}
	struct execution_program *const small =
		step_program(model, PROGRAM_WIDE, WIDE_ROWS, 0);
	expect(small != NULL && sum.count == 0 && sum.program == NULL, title,
	       "smaller WIDE steps keep their graphs");
	free(small);
	expect(ds41f_sum_smaller(&sum, WIDE_ROWS) == STATUS_OK &&
		       ds41f_sum_smaller(&sum, WIDE_ROWS) ==
			       STATUS_INVALID_ARGUMENT,
	       title, "one smaller companion reuses the weights");
	struct execution_program *const writers =
		step_program(model, PROGRAM_WIDE, WIDE_ROWS, 0);
	expect(writers != NULL && sum.smaller[0] != NULL &&
		       sum.smaller[0]->program == writers &&
		       sum.smaller[0]->count == sum.capacity &&
		       sum.smaller[0]->launches == NULL &&
		       sum.smaller[0]->host == sum.host &&
		       sum.smaller[0]->card == sum.card &&
		       sum.smaller[0]->rows == WIDE_ROWS &&
		       sum.smaller[0]->slab == WIDE_ROWS / DS41F_SUM_SLOTS &&
		       sum.smaller[0]->bytes == sum.bytes &&
		       sum.smaller[0]->host_bytes == sum.host_bytes &&
		       sum.smaller[0]->trunk->gates.byte_offset +
				       sum.smaller[0]->trunk->gates.byte_count <=
			       sum.trunk->gates.byte_offset &&
		       memcmp(sum.smaller[0]->trunk->tensors,
			      sum.trunk->tensors,
			      sizeof(sum.trunk->tensors)) == 0 &&
		       sum.program == NULL && sum.count == 0,
	       title, "smaller graph uses the existing controls and arena");
	for (uint32_t rank = 0; writers != NULL && rank < CARDS; rank++)
		expect(writers->cards[rank].arena_byte_count ==
			       model->canonical->cards[rank].arena_byte_count,
		       title, "same CMP arena beside writers");
	free(writers);
	struct execution_program *const program =
		step_program(model, PROGRAM_WIDE, rows, 0);
	expect(program != NULL && sum.program == program &&
		       sum.count == sum.capacity,
	       title, "all sites captured exactly once");
	for (uint32_t rank = 0; program != NULL && rank < CARDS; rank++) {
		const struct program_card_record *const own =
			&program->cards[rank];
		uint32_t sends = 0, replies = 0, joins = 0, seeds = 0,
			 posts = 0;
		for (uint32_t i = 0; i < own->launch_count; i++) {
			const struct kernel_launch *launch = &own->launches[i];
			if (launch->kernel != BACKEND_COPY)
				continue;
			struct exchange_copy_arguments copy;
			memcpy(&copy, launch->argument, sizeof(copy));
			if (copy.destination.address_word_offset ==
			    sum.control[rank] +
				    offsetof(struct ds41f_sum_control, peer)) {
				if (copy.destination.offset >=
				    sum.trunk->streams.byte_offset)
					seeds++;
				else
					sends++;
			}
			if (copy.source.address_word_offset !=
			    sum.control[rank])
				continue;
			if (launch->reply == 0) {
				const uint32_t layer =
					posts /
					(DS41F_SUM_BANKS * DS41F_SUM_SITES);
				const bool tail = posts / DS41F_SUM_BANKS %
							  DS41F_SUM_SITES !=
						  0;
				const bool pair = sum.shared &&
						  pair_layer(layer + 1u);
				posts++;
				expect(copy.byte_count ==
					       (tail ? (pair ? DS41F_SUM_KV_BYTES :
							       (uint64_t)
									DS41F_SUM_ROW_BYTES) :
						       rows / DS41F_SUM_BANKS *
								DS41F_SUM_PICKS),
				       title, "picks or last input row");
				if (tail && pair)
					expect(copy.source.offset ==
						       (uint64_t)DS41F_SUM_HEADER +
							       ((posts -
								 1u) % DS41F_SUM_BANKS *
									slabs +
								slabs - 1u) *
								       sum.trunk
									       ->hidden
									       .byte_count +
							       (uint64_t)sum.slab *
								       DS41F_SUM_PAIR_BYTES -
							       DS41F_SUM_KV_BYTES,
					       title,
					       "KV join at the end of the last slab");
				continue;
			}
			const uint32_t layer =
				replies / (DS41F_SUM_SLOTS * DS41F_SUM_SITES);
			const bool last = (replies + 1u) % slabs == 0;
			const bool ffn =
				replies / DS41F_SUM_SLOTS % DS41F_SUM_SITES !=
				0;
			const bool qa = ffn && sum.shared &&
					pair_layer(layer + 1u);
			const uint64_t host =
				(uint64_t)DS41F_SUM_HEADER +
				replies % DS41F_SUM_SLOTS *
					sum.trunk->hidden.byte_count;
			if (qa) {
				expect(launch->reply == LAUNCH_REPLY &&
					       copy.source.offset == host &&
					       copy.byte_count ==
						       (uint64_t)sum.slab *
							       DS41F_SUM_QA_BYTES,
				       title, "query rows in the first copy");
				if (++i >= own->launch_count) {
					expect(false, title, "no KV copy");
					break;
				}
				launch = &own->launches[i];
				memcpy(&copy, launch->argument, sizeof(copy));
				expect(launch->kernel == BACKEND_COPY &&
					       copy.source.address_word_offset ==
						       sum.control[rank] &&
					       copy.source.offset ==
						       host + (uint64_t)sum.slab *
								       DS41F_SUM_QA_BYTES &&
					       copy.byte_count ==
						       (uint64_t)(sum.slab -
								  (last ? 1u :
									  0u)) *
							       DS41F_SUM_KV_BYTES,
				       title, "KV rows behind the query");
			} else {
				expect(copy.source.offset == host &&
					       copy.byte_count ==
						       (!ffn && sum.packed &&
									sum.shared ?
								sum.slab *
									DS41F_SUM_CODE_BYTES :
								sum.trunk->hidden
									.byte_count) -
							       (last && ffn ?
									DS41F_SUM_ROW_BYTES :
									0u),
				       title, "one hidden or encoded slab");
			}
			replies++;
			joins += launch->reply == LAUNCH_REPLY_JOIN;
			expect(sends == replies &&
				       launch->reply ==
					       (last ? LAUNCH_REPLY_JOIN :
						       LAUNCH_REPLY),
			       title, "one reply per post, last one joins");
		}
		expect(seeds == DS41F_SUM_BANKS * (DS41F_STREAMS +
						   DS41F_SUM_SITES *
							   DS41F_SUM_TABLES) &&
			       posts == sites && sends == sites * slabs &&
			       replies == sends && joins == sites,
		       title, "all inputs and returns accounted for");
	}
	if (program != NULL && rows == DS41F_TP_LARGE_ROWS) {
		struct execution_program *const small_upper =
			step_program(model, PROGRAM_FULL, UPPER_SHORT_ROWS, 0);
		expect(small_upper != NULL && sum.merged == NULL, title,
		       "the shorter upper step keeps its own sums");
		const bool upper =
			(ds41f_prefill_fast_math & DS41F_FAST_UPPER) != 0;
		check_upper(program, false);
		check_upper(small_upper, upper);
		free(small_upper);
		for (uint32_t width = WIDE_ROWS; width < rows;
		     width += WIDE_ROWS) {
			struct execution_program *const fitted =
				step_program(model, PROGRAM_FULL, width, 0);
			const struct ds41f_sum_card *const aux =
				sum.smaller[width / WIDE_ROWS - 1u];
			expect(fitted != NULL && aux != NULL &&
				       aux->merged == fitted &&
				       aux->count == sum.capacity &&
				       aux->launches == NULL &&
				       aux->bytes == sum.bytes &&
				       aux->host_bytes == sum.host_bytes &&
				       aux->card == sum.card &&
				       aux->slab == width / DS41F_SUM_SLOTS &&
				       aux->trunk->gates.byte_offset +
						       aux->trunk->gates
							       .byte_count <=
					       sum.trunk->gates.byte_offset,
			       title, "one PRO graph per fitted width");
			for (uint32_t rank = 0; fitted != NULL && rank < CARDS;
			     rank++) {
				const struct program_card_record *const own =
					&fitted->cards[rank];
				const uint64_t peer =
					sum.control[rank] +
					offsetof(struct ds41f_sum_control,
						 peer);
				uint32_t pulls = 0;
				for (uint32_t j = 0; j < own->launch_count;
				     j++) {
					const struct kernel_launch *const
						launch = &own->launches[j];
					if (launch->kernel != BACKEND_COPY)
						continue;
					struct exchange_copy_arguments c;
					memcpy(&c, launch->argument, sizeof(c));
					if (c.source.address_word_offset ==
					    peer) {
						pulls++;
						expect(j < fitted->segments[rank]
									       .launch_count &&
							       c.byte_count % width ==
								       0,
						       title,
						       "all residual rows before the upper layers");
					}
				}
				expect(pulls == DS41F_STREAMS, title,
				       "one set of residual copies");
			}
			check_upper(fitted, upper);
			free(fitted);
		}
		struct execution_program *const merged =
			step_program(model, PROGRAM_FULL, rows, 0);
		expect(merged != NULL && sum.merged == merged &&
			       sum.program == program && sum.launches == NULL,
		       title, "both programs share the captured front");
		for (uint32_t rank = 0; merged != NULL && rank < CARDS;
		     rank++) {
			const struct program_card_record *const own =
				&merged->cards[rank];
			uint32_t pulls = 0, posts = 0;
			const uint64_t peer =
				sum.control[rank] +
				offsetof(struct ds41f_sum_control, peer);
			const uint32_t front =
				merged->segments[rank].launch_count;
			for (uint32_t i = 0; i < own->launch_count; i++) {
				const struct kernel_launch *const launch =
					&own->launches[i];
				if (launch->kernel != BACKEND_COPY)
					continue;
				struct exchange_copy_arguments c;
				memcpy(&c, launch->argument, sizeof(c));
				if (c.source.address_word_offset ==
					    sum.control[rank] &&
				    launch->reply == 0)
					posts++;
				if (c.source.address_word_offset != peer)
					continue;
				const uint32_t arrays[] = {
					DS41F_ARRAY_STREAMS,
					DS41F_ARRAY_CARRIED_PRE,
					DS41F_ARRAY_POST, DS41F_ARRAY_COMB
				};
				const uint64_t widths[] = {
					DS41F_STREAMS_ROW_BYTES,
					DS41F_SITE_ROW_BYTES,
					DS41F_SITE_ROW_BYTES,
					DS41F_COMB_ROW_BYTES
				};
				const struct linear_range ranges[] = {
					sum.trunk->streams, sum.trunk->pre,
					sum.trunk->post, sum.trunk->comb
				};
				expect(pulls < sizeof(widths) /
							       sizeof(widths[0]) &&
					       posts == sites && i < front &&
					       c.source.offset ==
						       ranges[pulls].byte_offset +
							       (rows -
								DS41F_UPPER_ROWS) *
								       widths[pulls] &&
					       c.destination.address_word_offset ==
						       EXCHANGE_OWN_ARENA &&
					       c.destination.offset ==
						       model->canonical->cards[rank]
								       .array_offset
									       [arrays[pulls]] +
							       (rows -
								DS41F_UPPER_ROWS) *
								       widths[pulls] &&
					       c.byte_count ==
						       (uint64_t)DS41F_UPPER_ROWS *
							       widths[pulls],
				       title,
				       "the suffix follows the last publication");
				pulls++;
			}
			expect(pulls == DS41F_STREAMS && posts == sites &&
				       own->arena_byte_count ==
					       program->cards[rank]
						       .arena_byte_count,
			       title, "no upper sums or extra arena");
		}
		check_upper(merged, upper);
		free(merged);
	}
	model->sum = NULL;
	for (uint32_t i = 0; i < DS41F_SUM_WIDTHS - 1u; i++) {
		if (sum.smaller[i] != NULL) {
			free(sum.smaller[i]->launches);
			free(sum.smaller[i]->trunk);
			free(sum.smaller[i]);
		}
	}
	free(sum.trunk);
	free(sum.launches);
	free(program);
}

#define SHORT_FULL_ROWS 640u
#define LONG_FULL_ROWS 1920u

/* The selector sees a whole chunk even when the launches take halves. */
static void check_prompt_math(void)
{
	static const char title[] = "--prefill_fast_math";
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2
	};
	struct ds41f_tp2_model_description description =
		description_of(DS41F_CONTEXT_WITHOUT_CANDIDATES, true, false);
	description.limits.row_capacity = STEP_WIDE_MOST_ROWS;
	description.split_overlap = DS41F_SPLIT_PIPELINE;
	description.split_least_rows = WIDE_ROWS;
	description.router_gather_rows = SHORT_CHUNK_ROWS;
	struct pack_record *pack = NULL;
	struct ds41f_tp2_model *model = NULL;
	const uint32_t saved = ds41f_tp_chunk_kernels;
	ds41f_tp_chunk_kernels = DS41F_TP_CHUNK_ALL;
	const uint32_t before = ds41f_prefill_fast_math;
	ds41f_prefill_fast_math = DS41F_FAST_DENSE;
	const bool made = ds41f_test_model_v41_draft_pack_open(change, &pack) ==
				  STATUS_OK &&
			  ds41f_tp2_model_create(pack, &description, &model) ==
				  STATUS_OK;
	ds41f_prefill_fast_math = before;
	ds41f_tp_chunk_kernels = saved;
	expect(made, title, "the model is made");
	if (made)
		floors_set(model);
	static const struct {
		enum program_kind kind;
		uint32_t rows;
	} chunks[] = { { PROGRAM_WIDE, TAIL_ROWS },
		       { PROGRAM_WIDE, SHORT_CHUNK_ROWS },
		       { PROGRAM_WIDE, WIDE_ROWS },
		       { PROGRAM_WIDE, CHUNK_MOST_ROWS },
		       { PROGRAM_WIDE, STEP_WIDE_MOST_ROWS },
		       { PROGRAM_FULL, SHORT_CHUNK_ROWS },
		       { PROGRAM_FULL, SHORT_FULL_ROWS },
		       { PROGRAM_FULL, LONG_FULL_ROWS },
		       { PROGRAM_FULL, CHUNK_MOST_ROWS } };
	for (size_t at = 0; made && at < sizeof(chunks) / sizeof(chunks[0]);
	     at++) {
		const uint32_t rows = chunks[at].rows;
		struct execution_program *const program =
			step_program(model, chunks[at].kind, rows, 0);
		expect(program != NULL &&
			       ds41f_test_program_fits(title, program),
		       title, "launches fit");
		for (uint32_t card = 0; program != NULL && card < CARDS;
		     card++) {
			const struct program_card_record *const own =
				&program->cards[card];
			const uint32_t count =
				named_count(card, own, DS41F_MATH_SMALL) +
				named_count(card, own, DS41F_MATH_TALL);
			expect((count !=
				0) == (rows >= DS41F_FAST_LEAST_ROWS) &&
				       named_count(card, own,
						   DS41F_MATH_REDUCE) == count,
			       title,
			       "only wide and full prompts above the threshold take the alternate router");
			const uint32_t mixes =
				named_count(card, own, DS41F_MATH_MIX);
			/* WIDE also emits layer 20's attention front in pieces of at most 1,024 rows. */
			const uint32_t front =
				chunks[at].kind == PROGRAM_WIDE && count != 0 ?
					(rows + WIDE_ROWS - 1u) / WIDE_ROWS :
					0;
			expect(mixes == count + count + front &&
				       named_count(card, own,
						   DS41F_MATH_EXPAND) ==
					       mixes &&
				       named_count(card, own,
						   DS41F_MATH_FINISH) == mixes,
			       title, "both sites take three launches per mix");
			const uint32_t products = named_count(
					       card, own, DS41F_MATH_PROJECT),
				       expansions = named_count(
					       card, own, DS41F_MATH_WEIGHTS);
			expect((products !=
				0) == (rows >= DS41F_FAST_LEAST_ROWS) &&
				       named_count(card, own,
						   DS41F_MATH_VALUES) ==
					       products &&
				       products ==
					       count * DS41F_PROJECT_MATRICES &&
				       expansions * (rows >= WIDE_ROWS ?
							     DS41F_CHUNK_HALVES :
							     1u) ==
					       products,
			       title,
			       "one expansion per matrix serves both halves");
			const struct linear_range scratch =
				model->stages[card]
					->model->cards[card]
					.math_workspace;
			for (uint32_t i = 0; i < own->launch_count; i++) {
				const struct kernel_launch *const l =
					&own->launches[i];
				if (is_named(card, l, DS41F_MATH_MIX)) {
					struct ds41f_math_arguments a;
					memcpy(&a, l->argument, sizeof(a));
					expect(i > 0 &&
						       i + 1 < own->launch_count &&
						       is_named(
							       card, l - 1,
							       DS41F_MATH_EXPAND) &&
						       is_named(
							       card, l + 1,
							       DS41F_MATH_FINISH) &&
						       memcmp(l[-1].argument,
							      l->argument,
							      sizeof(a)) == 0 &&
						       memcmp(l[1].argument,
							      l->argument,
							      sizeof(a)) == 0 &&
						       a.scratch ==
							       scratch.byte_offset &&
						       DS41F_MIX_SCRATCH(
							       a.rows) <=
							       scratch.byte_count &&
						       l->grid[0] * DS41F_MATH_ROWS ==
							       a.rows &&
						       l->grid[1] ==
							       DS41F_MIX_SLICES,
					       title,
					       "each mix and its ordered finish fit");
				}
				if (is_named(card, l, DS41F_MATH_PROJECT)) {
					struct ds41f_projection_arguments a;
					memcpy(&a, l->argument, sizeof(a));
					const struct linear_range weights =
						model->stages[card]
							->model->cards[card]
							.math_weights;
					expect(i > 0 &&
						       is_named(
							       card, l - 1,
							       DS41F_MATH_VALUES) &&
						       memcmp(l[-1].argument,
							      l->argument,
							      sizeof(a)) == 0 &&
						       a.expanded >=
							       weights.byte_offset &&
						       a.expanded + (uint64_t)a.outputs *
									       a.inputs *
									       sizeof(uint16_t) <=
							       weights.byte_offset +
								       weights.byte_count &&
						       a.converted ==
							       scratch.byte_offset &&
						       (uint64_t)a.rows *
								       a.groups *
								       a.inputs *
								       sizeof(uint16_t) <=
							       scratch.byte_count &&
						       l->grid[0] ==
							       (a.rows +
								DS41F_PROJECT_ROWS -
								1u) / DS41F_PROJECT_ROWS &&
						       l->grid[1] * DS41F_PROJECT_OUTPUTS ==
							       a.outputs &&
						       l->dynamic_shared_byte_count ==
							       DS41F_PROJECT_SHARED,
					       title,
					       "projection fits its scratch and covers the row range");
				}
				const bool tall =
					is_named(card, l, DS41F_MATH_TALL);
				if (!tall &&
				    !is_named(card, l, DS41F_MATH_SMALL))
					continue;
				struct ds41f_math_arguments a;
				memcpy(&a, l->argument, sizeof(a));
				const uint32_t m = tall ? DS41F_ROUTE_TALL :
							  DS41F_MATH_ROWS;
				expect(i + 1 < own->launch_count &&
					       is_named(card, l + 1,
							DS41F_MATH_REDUCE) &&
					       memcmp(l[1].argument,
						      l->argument,
						      sizeof(a)) == 0 &&
					       a.scratch ==
						       scratch.byte_offset &&
					       DS41F_ROUTE_SCRATCH(a.rows) <=
						       scratch.byte_count &&
					       l->grid[0] * m == a.rows &&
					       l->grid[1] * DS41F_ROUTE_OUTPUTS ==
						       DS41F_EXPERTS *
							       a.splits &&
					       l[1].grid[0] * DS41F_ROUTE_THREADS ==
						       a.rows * DS41F_EXPERTS,
				       title,
				       "one reduction after the router covers all scores");
			}
		}
		free(program);
	}
	ds41f_tp2_model_destroy(model);
	pack_close(pack);
}

/* Compare the actual layer 20 prepare records with the slab views across a ring wrap. */
static bool front_ring_matches(uint32_t card,
			       const struct program_card_record *whole,
			       const struct program_card_record *slabs,
			       uint32_t rows)
{
	const uint32_t first = DS41F_RING_SLOTS - 1u;
	struct ds41f_attention_prepare_arguments wide = { 0 };
	uint32_t count = 0;
	for (uint32_t at = 0; at < whole->launch_count; at++) {
		const struct kernel_launch *launch = &whole->launches[at];
		if (launch->grid[1] == DS41F_ATTENTION_PREPARE_PARTS &&
		    is_named(card, launch, DS41F_KERNEL_ATTENTION_PREPARE)) {
			if (launch->grid[0] != rows || ++count != 1u)
				return false;
			memcpy(&wide, launch->argument, sizeof(wide));
		}
	}
	if (count != 1u || wide.step_offset != whole->step_offset ||
	    wide.ring_session_stride != DS41F_RING_SESSION_BYTES)
		return false;
	uint32_t row = 0;
	for (uint32_t at = 0; at < slabs->launch_count; at++) {
		const struct kernel_launch *launch = &slabs->launches[at];
		if (launch->grid[1] != DS41F_ATTENTION_PREPARE_PARTS ||
		    !is_named(card, launch, DS41F_KERNEL_ATTENTION_PREPARE))
			continue;
		struct ds41f_attention_prepare_arguments part;
		memcpy(&part, launch->argument, sizeof(part));
		const uint32_t index = row / LINEAR_MAXIMUM_ROWS;
		if (index >= slabs->view_count ||
		    launch->grid[0] != LINEAR_MAXIMUM_ROWS ||
		    part.step_offset != slabs->views[index].block_offset ||
		    part.ring_session_stride != wide.ring_session_stride ||
		    part.window_input_offset !=
			    wide.window_input_offset +
				    (uint64_t)row * DS41F_STATE_ROW_BYTES ||
		    part.rotation_offset !=
			    wide.rotation_offset +
				    (uint64_t)row * DS41F_ROTATION_ROW_BYTES)
			return false;
		for (uint32_t i = 0; i < launch->grid[0]; i++, row++) {
			const uint32_t pos =
				first + slabs->views[index].first_row + i;
			if (part.ring_offset + (uint64_t)pos %
						       DS41F_RING_SLOTS *
						       DS41F_STATE_ROW_BYTES !=
			    wide.ring_offset + (uint64_t)(first + row) %
						       DS41F_RING_SLOTS *
						       DS41F_STATE_ROW_BYTES)
				return false;
		}
	}
	return row == rows;
}

/* With four 1M sessions the two halves must fit the old core and channel ranges. */
static void check_large_front(void)
{
	static const char title[] = "--wide_rows=4096";
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2
	};
	struct ds41f_tp2_model_description description =
		description_of(DS41F_CONTEXT_MOST, true, false);
	struct pack_record *pack = NULL;
	const uint32_t saved = ds41f_tp_chunk_kernels;
	ds41f_tp_chunk_kernels = DS41F_TP_CHUNK_ALL;
	bool made = ds41f_test_model_v41_draft_pack_open(change, &pack) ==
		    STATUS_OK;
	description.split_least_rows = WIDE_ROWS;
	description.split_overlap = DS41F_SPLIT_PIPELINE;
	description.router_gather_rows = DS41F_TP_LARGE_ROWS;
	description.sum_card = true;
	expect(ds41f_tp_batch_graph_bytes((uint64_t)DS41F_TP_LARGE_ROWS, 0) ==
			       ds41f_tp_batch_graph_bytes(CHUNK_MOST_ROWS, 0) &&
		       ds41f_tp_batch_graph_bytes(CHUNK_MOST_ROWS, 0) ==
			       CHUNK_MOST_ROWS *
				       DS41F_TP_BATCH_GRAPH_BYTES_PER_ROW,
	       title, "one more WIDE graph fits the existing BATCH allowance");
	description.dense_staged = DENSE_STAGED_MOST_OUTPUTS;
	description.pool_chunk = true;
	description.pool_gather = true;
	description.index_span = true;
	description.core_compact_halves = true;
	description.exl3_expert_rotation = LARGE_FRONT_ROTATION;
	description.full_cone_behind =
		STEP_FULL_GRANULE_ROWS - DS41F_WINDOW_BEHIND;
	description.dead_rows_trimmed = true;
	struct ds41f_tp2_model *models[] = { NULL, NULL };
	for (uint32_t mode = 0; made && mode <= 1u; mode++) {
		description.limits.row_capacity =
			mode == 0 ? CHUNK_MOST_ROWS : DS41F_TP_LARGE_ROWS;
		made = ds41f_tp2_model_create(pack, &description,
					      &models[mode]) == STATUS_OK;
		if (made)
			floors_set(models[mode]);
	}
	for (uint32_t card = 0; made && card < CARDS; card++) {
		const struct ds41f_tp2_stage_plan
			*const old = models[0]->stages[card],
			       *const large = models[1]->stages[card];
		const uint64_t extra =
			large->model->cards[card].arena_byte_count -
			old->model->cards[card].arena_byte_count;
		expect(extra < (uint64_t)LARGE_FRONT_EXTRA_LIMIT &&
			       large->model->heads_narrow &&
			       large->model->pairs_narrow &&
			       large->channel_rows == old->channel_rows &&
			       large->compact.byte_count ==
				       old->compact.byte_count &&
			       large->fitq2_workspace.byte_count ==
				       old->fitq2_workspace.byte_count,
		       title, "the halves reuse all three ranges");
	}
	static const struct {
		enum program_kind kind;
		uint32_t rows;
	} chunks[] = { { PROGRAM_WIDE, DS41F_TP_LARGE_ROWS },
		       { PROGRAM_WIDE, WIDE_ROWS },
		       { PROGRAM_WIDE, SHORT_CHUNK_ROWS },
		       { PROGRAM_WIDE, TAIL_ROWS },
		       { PROGRAM_WIDE, CHUNK_MOST_ROWS },
		       { PROGRAM_FULL, CHUNK_MOST_ROWS },
		       { PROGRAM_FULL, UPPER_SHORT_ROWS },
		       { PROGRAM_FULL, DS41F_TP_LARGE_ROWS } };
	for (size_t i = 0; made && i < sizeof(chunks) / sizeof(chunks[0]);
	     i++) {
		struct execution_program *const program = step_program(
			models[1], chunks[i].kind, chunks[i].rows, 0);
		made = program != NULL &&
		       ds41f_test_program_fits(title, program);
		const bool wide = chunks[i].kind == PROGRAM_WIDE &&
				  chunks[i].rows >= SHORT_CHUNK_ROWS;
		struct execution_program *plain = NULL;
		if (made && wide) {
			for (uint32_t card = 0; card < CARDS; card++)
				models[1]->views[card]->chunk_state = false;
			plain = step_program(models[1], PROGRAM_WIDE,
					     chunks[i].rows, 0);
			for (uint32_t card = 0; card < CARDS; card++)
				models[1]->views[card]->chunk_state = true;
			made = plain != NULL;
		}
		for (uint32_t card = 0; made && card < CARDS; card++) {
			const struct program_card_record *own =
				&program->cards[card];
			if (program->padded_full) {
				const struct step_view *const end =
					own->views + own->view_count -
					DS41F_HALF_VIEWS;
				expect(end[0].first_row + DS41F_UPPER_ROWS ==
						       chunks[i].rows &&
					       end[1].first_row +
							       end[1].row_limit ==
						       chunks[i].rows &&
					       end[1].row_limit ==
						       DS41F_UPPER_HALF_ROWS,
				       title,
				       "the upper halves keep the suffix");
			}
			const uint32_t parts =
				wide ? 1u :
				       chunks[i].rows / LINEAR_MAXIMUM_ROWS;
			expect(named_count(card, own,
					   DS41F_KERNEL_ATTENTION_ROTATION) ==
				       parts,
			       title, "rotations grouped only on wide fronts");
			if (wide)
				expect(front_ring_matches(card, own,
							  &plain->cards[card],
							  chunks[i].rows),
				       title,
				       "the same ring slots across a wrap");
		}
		free(plain);
		if (made && wide && chunks[i].rows == DS41F_TP_LARGE_ROWS)
			for (uint32_t card = 0; card < CARDS; card++) {
				const struct program_card_record *const own =
					&program->cards[card];
				const uint64_t quarter =
					(uint64_t)CHUNK_MOST_ROWS *
					DS41F_HIDDEN * sizeof(uint16_t) / CARDS;
				uint32_t sends = 0;
				for (uint32_t at = 0; at < own->launch_count;
				     at++) {
					if (own->launches[at].kernel !=
					    BACKEND_COPY)
						continue;
					struct exchange_copy_arguments copy;
					memcpy(&copy,
					       own->launches[at].argument,
					       sizeof(copy));
					if (copy.byte_count == quarter &&
					    copy.destination.address_word_offset !=
						    EXCHANGE_OWN_ARENA)
						sends++;
				}
				expect(sends == WIDE_HALVES * SUMS_PER_LAYER *
							(CARDS - 1u) *
							DS41F_CHUNK_HALVES,
				       title,
				       "every sum sends three quarters in each direction");
			}
		free(program);
	}
	/* Above the writer cap, the regular FULL also uses one rotation
	 * and one layer 20 write over distinct ring positions. */
	const uint32_t full[] = { CHUNK_MOST_ROWS - SHORT_CHUNK_ROWS,
				  CHUNK_MOST_ROWS };
	for (size_t i = 0; made && i < sizeof(full) / sizeof(full[0]); i++) {
		struct execution_program *const whole = step_program_form(
			models[1], PROGRAM_FULL, full[i], 0, true, 0);
		struct execution_program *const slabs =
			step_program(models[1], PROGRAM_FULL, full[i], 0);
		made = whole != NULL && slabs != NULL && !whole->padded_full &&
		       ds41f_test_program_fits(title, whole);
		for (uint32_t card = 0; made && card < CARDS; card++) {
			const struct program_card_record *own =
				&whole->cards[card];
			expect(named_count(card, own,
					   DS41F_KERNEL_ATTENTION_ROTATION) ==
					       1u &&
				       front_ring_matches(card, own,
							  &slabs->cards[card],
							  full[i]),
			       title,
			       "solo FULL keeps the ring slots across a wrap");
			(void)printf("FULL %u rank %u saves %u nodes\n",
				     full[i], card,
				     slabs->cards[card].launch_count -
					     own->launch_count);
		}
		free(whole);
		free(slabs);
	}
	expect(made, title, "the four-card front fits");
	ds41f_tp2_model_destroy(models[0]);
	ds41f_tp2_model_destroy(models[1]);
	description.engram_split = true;
	for (uint32_t mode = 0; made && mode <= 1u; mode++) {
		struct ds41f_tp2_model *model = NULL;
		description.limits.row_capacity =
			mode == 0 ? CHUNK_MOST_ROWS : DS41F_TP_LARGE_ROWS;
		made = ds41f_tp2_model_create(pack, &description, &model) ==
		       STATUS_OK;
		if (made) {
			floors_set(model);
			check_fifth_close();
			check_sum_plan(model);
			check_sum_graphs(model, cards[0]);
		}
		ds41f_tp2_model_destroy(model);
	}
	expect(made, title, "sum graph plans");
	ds41f_tp_chunk_kernels = saved;
	pack_close(pack);
}

/* Compare both original product counts, the row ranges of every exchange
 * and its phase. The ordinary 448 has just one unsplit reference. */
static void check_tail_cut(struct ds41f_tp2_model *model,
			   const struct execution_program *whole,
			   const struct execution_program *second)
{
	static const char title[] = "--tp_split_least_rows=448";
	const uint32_t first = second != NULL ? whole->row_count : 0u;
	const uint32_t total = second != NULL ? first + second->row_count :
						TAIL_ROWS;
	const uint32_t rows[] = {
		first != 0 ? first : STEP_FULL_GRANULE_ROWS,
		total - (first != 0 ? first : STEP_FULL_GRANULE_ROWS)
	};
	static const uint32_t phase[] = { 2, 4 };
	const uint32_t gathers =
		model->description.index_key_shares ?
			(uint32_t)__builtin_popcountll(DS41F_KEY_SHARE_LAYERS) *
				DS41F_HALF_VIEWS :
			0u;
	for (uint32_t rank = 0; rank < CARDS; rank++)
		model->stages[rank]->description.split_least_rows = TAIL_ROWS;
	struct execution_program *const split =
		step_program_form(model, PROGRAM_FULL, total, 0, false, first);
	if (model->sum != NULL && split != NULL) {
		struct ds41f_sum_card *const saved = model->sum;
		model->sum = NULL;
		struct execution_program *const local = step_program_form(
			model, PROGRAM_FULL, total, 0, false, first);
		model->sum = saved;
		for (uint32_t rank = 0; local != NULL && rank < CARDS; rank++) {
			const struct program_card_record
				*const left = &split->cards[rank],
				       *const right = &local->cards[rank];
			expect(left->launch_count == right->launch_count &&
				       memcmp(left->launches, right->launches,
					      left->launch_count *
						      sizeof(*left->launches)) ==
					       0,
			       title,
			       "same launch records with and without the auxiliary");
		}
		free(local);
	}
	for (uint32_t rank = 0; rank < CARDS; rank++)
		model->stages[rank]->description.split_least_rows =
			SHORT_CHUNK_ROWS;
	if (split == NULL)
		return;
	expect(ds41f_test_program_fits(title, split), title,
	       "split program fits");
	for (uint32_t rank = 0; rank < CARDS; rank++) {
		const struct program_card_record
			*const own = &split->cards[rank],
			       *const old = &whole->cards[rank];
		const uint32_t slabs = total / LINEAR_MAXIMUM_ROWS;
		expect(own->view_count == slabs + DS41F_HALF_VIEWS &&
			       split->pair_first == first &&
			       memcmp(own->views, old->views,
				      (whole->row_count / LINEAR_MAXIMUM_ROWS) *
					      sizeof(*own->views)) == 0 &&
			       own->views[slabs].first_row == 0 &&
			       own->views[slabs].row_limit == rows[0] &&
			       own->views[slabs + 1].first_row == rows[0] &&
			       own->views[slabs + 1].row_limit == rows[1],
		       title, "same leading slabs and both selected views");
		uint32_t sums = 0, forks = 0, groups = 0, original = 0,
			 gathered = 0, merged = 0;
		uint64_t bytes = 0;
		bool valid = true;
		const struct program_card_record *originals[] = {
			old, second != NULL ? &second->cards[rank] : NULL
		};
		for (uint32_t half = 0;
		     half < DS41F_HALF_VIEWS && originals[half] != NULL;
		     half++) {
			const struct program_card_record *const part =
				originals[half];
			for (uint32_t i = 0; i < part->launch_count; i++)
				if (is_named(rank, &part->launches[i],
					     TRUNK_MMA_WIDE_KERNEL))
					original += part->launches[i].grid[1];
		}
		for (uint32_t i = 0; i < own->launch_count; i++) {
			const struct kernel_launch *const launch =
				&own->launches[i];
			if (launch->kernel == BACKEND_COPY) {
				struct exchange_copy_arguments copy;
				memcpy(&copy, launch->argument, sizeof(copy));
				if (copy.destination.address_word_offset !=
				    EXCHANGE_OWN_ARENA)
					bytes += copy.byte_count;
			} else if (is_named(rank, launch,
					    DS41F_KERNEL_INDEX_MERGE)) {
				struct ds41f_index_merge_arguments merge;
				memcpy(&merge, launch->argument, sizeof(merge));
				const uint32_t half = merged % DS41F_HALF_VIEWS;
				valid = valid &&
					launch->grid[0] == rows[half] &&
					gathered == merged + 1u &&
					merge.picks_offset ==
						model->stages[rank]
								->key_picks
								.byte_offset +
							(uint64_t)half *
								rows[0] *
								DS41F_INDEX_PICKS_ROW_BYTES &&
					merge.step_offset ==
						own->views[slabs + half]
							.block_offset;
				merged++;
			} else if (is_named(rank, launch,
					    DS41F_KERNEL_INDEX_RING)) {
				valid = false;
			} else if (is_named(rank, launch,
					    TRUNK_MMA_WIDE_KERNEL)) {
				groups += launch->grid[1];
			} else if (is_named(rank, launch,
					    KERNEL_TP_EXCHANGE_READY)) {
				struct tp_exchange_arguments a;
				memcpy(&a, launch->argument, sizeof(a));
				const uint32_t half = sums % DS41F_HALF_VIEWS;
				const uint32_t layer =
					sums /
					(DS41F_HALF_VIEWS * SUMS_PER_LAYER);
				if (a.layer % DS41F_TP_EXCHANGE_LAYER_PHASES ==
				    0) {
					valid = valid &&
						a.layer ==
							layer * DS41F_TP_EXCHANGE_LAYER_PHASES &&
						(DS41F_KEY_SHARE_LAYERS >>
							 layer &
						 1u) != 0 &&
						a.collective.element_count ==
							rows[half] *
								DS41F_HIDDEN;
					gathered++;
					continue;
				}
				valid = valid &&
					a.layer ==
						layer * DS41F_TP_EXCHANGE_LAYER_PHASES +
							phase[half] &&
					a.collective.element_count ==
						rows[half] * DS41F_HIDDEN;
				forks += launch->branch == LAUNCH_SIDE;
				sums++;
			}
		}
		const uint64_t pick_bytes =
			(uint64_t)(gathers / DS41F_HALF_VIEWS) * total *
			DS41F_INDEX_PICKS_ROW_BYTES * (CARDS - 1u);
		expect(valid && gathered == gathers && merged == gathers &&
			       sums == DS41F_LAYERS * SUMS_PER_LAYER *
					       DS41F_HALF_VIEWS &&
			       forks == sums - (DS41F_LAYERS -
						DS41F_DRAFT_FIRST_TAP_LAYER +
						SUMS_PER_LAYER) &&
			       groups == original && groups != 0 &&
			       bytes == pick_bytes +
						(uint64_t)total * DS41F_HIDDEN *
							LINEAR_BFLOAT16_BYTES *
							DS41F_LAYERS *
							SUMS_PER_LAYER *
							(CARDS - 1u) *
							SUMS_PER_LAYER / CARDS,
		       title, "whole groups, phases, forks and peer volume");
	}
	free(split);
}

static void check_pairs(struct ds41f_tp2_model *model)
{
	static const uint32_t pairs[][DS41F_HALF_VIEWS] = {
		{ DS41F_TAIL_PROGRAM_ROWS, DS41F_TAIL_PROGRAM_ROWS },
		{ DS41F_TAIL_PROGRAM_ROWS, STEP_WIDE_LEAST_ROWS },
		{ STEP_FULL_GRANULE_ROWS, DS41F_TAIL_PROGRAM_ROWS },
		{ DS41F_TAIL_LONG_ROWS, STEP_WIDE_LEAST_ROWS }
	};
	for (size_t pair = 0; pair < sizeof(pairs) / sizeof(pairs[0]); pair++) {
		struct execution_program *const left =
			step_program(model, PROGRAM_FULL, pairs[pair][0], 0);
		struct execution_program *const right =
			step_program(model, PROGRAM_FULL, pairs[pair][1], 0);
		if (left != NULL && right != NULL)
			check_tail_cut(model, left, right);
		free(right);
		free(left);
	}
}

/* One open per complete serving ladder. Closing between shapes hides
 * exhaustion of the per-card kernel table when BATCH and WIDE coexist. */
#define KERNEL_RESERVE 32u
static void check_ladder_form(uint32_t width, bool hub, uint32_t products,
			 uint32_t fast, uint32_t shell, bool owners)
{
	const char *const title = "TP4_FITQ2 prepared kernels";
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
		.value = DS41F_TEST_FITQ2_EVERY_PAIR
	};
	struct ds41f_tp2_model_description d =
		description_of(DS41F_CONTEXT_MOST, true, true);
	d.limits.row_capacity = width;
	d.index_key_shares = width == CHUNK_MOST_ROWS &&
			     ds41f_prefill_fast_math == 0;
	d.head_stream = true;
	d.ring_column_owners = true;
	d.split_least_rows = SHORT_CHUNK_ROWS;
	d.split_overlap = DS41F_SPLIT_PIPELINE;
	d.router_gather_rows = width;
	d.sum_card = hub;
	d.dense_staged = DENSE_STAGED_MOST_OUTPUTS;
	d.pool_chunk = true;
	d.pool_gather = true;
	d.index_span = true;
	d.core_compact_halves = true;
	d.exl3_expert_rotation = LARGE_FRONT_ROTATION;
	d.tail_rows = TAIL_ROWS;
	d.tail_overlay = true;
	d.tail_sets = true;
	if (owners) {
		d.limits.session_capacity = SESSIONS;
		d.embedding_in_host = true;
		d.row_replicas = true;
	}
	ds41f_step_shell_kernels = shell;
	ds41f_prompt_products = products;
	ds41f_fitq2_fast = fast;
	ds41f_tp_chunk_kernels = DS41F_TP_CHUNK_ALL;
	const uint32_t count = CARDS + (hub ? 1u : 0u);
	struct device_card *extra = NULL;
	test_host_memory_backend_reset(count, CARD_BYTES);
	bool made = true;
	for (uint32_t rank = 0; rank < count; rank++) {
		test_host_memory_backend_set_arithmetic_class(
			rank, rank == CARDS ? ARITHMETIC_CLASS_SM_120 :
					      ARITHMETIC_CLASS_SM_80);
		made = made && test_host_memory_backend.card_open(
				       rank, CARD_BYTES,
				       rank == CARDS ? &extra : &cards[rank]) ==
				       STATUS_OK;
	}
	struct pack_record *pack = NULL;
	struct ds41f_tp2_model *model = NULL;
	made = made &&
	       ds41f_test_model_v41_draft_pack_open(change, &pack) ==
		       STATUS_OK &&
	       ds41f_tp2_model_create(pack, &d, &model) == STATUS_OK;
	expect(made, title, "open and plan");
	for (uint32_t rank = 0; made && rank < CARDS; rank++) {
		const bool overlay =
			width == DS41F_TP_LARGE_ROWS &&
			(ds41f_prefill_fast_math & DS41F_FAST_DENSE) != 0;
		expect(model->stages[rank]->model->math_overlay == overlay,
		       title,
		       "only compact 4096-row plans with dense products reuse the full output");
		if (!overlay)
			continue;
		const struct ds41f_card *const card =
			&model->stages[rank]->model->cards[rank];
		const struct linear_range w = card->math_weights,
					  x = card->math_workspace;
		expect(w.byte_offset ==
				       card->array_offset
					       [DS41F_ARRAY_ATTENTION_OUTPUT] &&
			       w.byte_count == DS41F_PROJECT_BYTES &&
			       x.byte_offset == w.byte_offset + w.byte_count &&
			       x.byte_count == DS41F_PROJECT_VALUES(width) &&
			       x.byte_offset + x.byte_count <=
				       card->array_offset
					       [DS41F_ARRAY_ATTENTION_SCORES],
		       title,
		       "dense products lie entirely inside the unused full output");
	}
	if (made)
		floors_set(model);
	for (uint32_t i = 0; made && i < SHELL_PROGRAMS; i++) {
		struct execution_program *p =
			step_program(model, PROGRAM_BATCH, shell_steps[i].rows,
				     shell_steps[i].verifiers);
		made = p != NULL;
		free(p);
	}
	if (made && hub) {
		uint32_t handle = 0;
		for (uint32_t rank = 0; rank < CARDS; rank++) {
			expect(test_host_memory_backend.kernel_prepare(
				       cards[rank], DS41F_SUM_MODULE,
				       "sum_post", DS41F_SUM_ARGUMENT_BYTES,
				       &handle) == STATUS_OK &&
				       test_host_memory_backend.kernel_prepare(
					       cards[rank], DS41F_SUM_MODULE,
					       "sum_wait",
					       DS41F_SUM_ARGUMENT_BYTES,
					       &handle) == STATUS_OK,
			       title, "rank posts");
		}
		static const char *const helpers[] = { "sum_arrive",
						       "sum_reduce",
						       "sum_reply" };
		for (size_t i = 0; i < sizeof(helpers) / sizeof(helpers[0]);
		     i++)
			expect(test_host_memory_backend.kernel_prepare(
				       extra, DS41F_SUM_MODULE, helpers[i],
				       DS41F_SUM_ARGUMENT_BYTES,
				       &handle) == STATUS_OK,
			       title, "peer replies");
		check_sum_graphs(model, extra);
	}
	static const uint32_t sizes[] = { DS41F_TP_LARGE_ROWS,
					  CHUNK_MOST_ROWS,
					  1536,
					  WIDE_ROWS,
					  SHORT_CHUNK_ROWS,
					  256,
					  64,
					  128,
					  320,
					  TAIL_ROWS };
	for (uint32_t full = 0; made && full <= 1u; full++)
		for (size_t i = full || hub || width < DS41F_TP_LARGE_ROWS ?
					1u :
					0u;
		     made && i < sizeof(sizes) / sizeof(sizes[0]); i++) {
			struct execution_program *p = step_program(
				model, full ? PROGRAM_FULL : PROGRAM_WIDE,
				sizes[i], 0);
			made = p != NULL;
			if (!made)
				(void)printf("ladder failed full=%u rows=%u\n",
					     full, sizes[i]);
			if (made && full && !hub && sizes[i] == TAIL_ROWS &&
			    (ds41f_prefill_fast_math == 0 ||
			     (ds41f_prefill_fast_math & DS41F_FAST_ATTENTION) !=
				     0)) {
				check_tail_cut(model, p, NULL);
				check_pairs(model);
			}
			free(p);
		}
	(void)printf("%s products=%u fast=%u shell=%u hub=%d limit=%d counts",
		     title, products, fast, shell, hub,
		     BACKEND_MAXIMUM_KERNELS);
	for (uint32_t rank = 0; rank < count; rank++) {
		struct test_host_memory_backend_kernel record;
		uint32_t n = 0;
		while (test_host_memory_backend_kernel_of(rank, n, &record))
			n++;
		(void)printf(" %u", n);
		expect(n != 0 && n <= BACKEND_MAXIMUM_KERNELS - KERNEL_RESERVE,
		       title,
		       "space for loader kernels after all serving programs");
		struct device_card *const card = rank == CARDS ? extra :
								 cards[rank];
		if (card != NULL)
			test_host_memory_backend.card_close(card, WAIT_NS);
	}
	(void)putchar('\n');
	ds41f_tp2_model_destroy(model);
	pack_close(pack);
}

static void check_ladder(uint32_t width, bool hub, uint32_t products,
			 uint32_t fast, uint32_t shell)
{
	check_ladder_form(width, hub, products, fast, shell, false);
}

static void check_sum_modes(void)
{
	const uint32_t flags[] = { DS41F_FAST_EXPERTS, DS41F_FAST_SUMS,
				   DS41F_FAST_EXPERTS | DS41F_FAST_SUMS,
				   DS41F_FAST_FITTED, DS41F_FAST_ENABLED };
	for (size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); i++) {
		ds41f_prefill_fast_math = flags[i];
		(void)printf("testing flags %u\n", flags[i]);
		check_ladder(DS41F_TP_SPLIT_MOST_ROWS, true,
			     DS41F_PROMPT_MIX | DS41F_PROMPT_PAIR |
				     DS41F_PROMPT_HALF,
			     DS41F_FITQ2_FAST_ALL, DS41F_STEP_SHELL_EIGHT);
		check_ladder(DS41F_TP_LARGE_ROWS, true,
			     DS41F_PROMPT_MIX | DS41F_PROMPT_PAIR |
				     DS41F_PROMPT_HALF,
			     DS41F_FITQ2_FAST_ALL, DS41F_STEP_SHELL_EIGHT);
	}
	/* The loop above covered the five-card program with the shared area. */
	ds41f_prefill_fast_math = DS41F_FAST_DENSE;
	check_ladder(DS41F_TP_LARGE_ROWS, false,
		     DS41F_PROMPT_MIX | DS41F_PROMPT_PAIR | DS41F_PROMPT_HALF,
		     DS41F_FITQ2_FAST_ALL, DS41F_STEP_SHELL_EIGHT);
	ds41f_prefill_fast_math = DS41F_FAST_DENSE | DS41F_FAST_ATTENTION;
	check_ladder(CHUNK_MOST_ROWS, false,
		     DS41F_PROMPT_MIX | DS41F_PROMPT_PAIR | DS41F_PROMPT_HALF,
		     DS41F_FITQ2_FAST_ALL, DS41F_STEP_SHELL_EIGHT);
	ds41f_prefill_fast_math = DS41F_FAST_DENSE | DS41F_FAST_ATTENTION |
				  DS41F_FAST_UPPER;
	check_ladder(DS41F_TP_LARGE_ROWS, false,
		     DS41F_PROMPT_MIX | DS41F_PROMPT_PAIR | DS41F_PROMPT_HALF,
		     DS41F_FITQ2_FAST_ALL, DS41F_STEP_SHELL_EIGHT);
	ds41f_prefill_fast_math = 0;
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

	if (is_open)
		check_large_front();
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
		check_prompt_math();
		ds41f_prefill_fast_math = DS41F_FAST_ATTENTION;
		check_rank_cores(0);
		ds41f_prefill_fast_math = 0;
		check_rank_cores(0);
		check_rank_cores(DS41F_TP_CHUNK_SLICES);
		check_rank_cores(DS41F_TP_CHUNK_PRODUCTS);
		check_rank_cores(DS41F_TP_CHUNK_SLICES |
				 DS41F_TP_CHUNK_PRODUCTS);
	}
	for (uint32_t card = 0; card < CARDS; card++)
		if (cards[card] != NULL)
			test_host_memory_backend.card_close(cards[card],
							    WAIT_NS);
	const uint32_t products = DS41F_PROMPT_MIX | DS41F_PROMPT_PAIR |
				  DS41F_PROMPT_HALF;
	check_ladder_form(DS41F_TP_SPLIT_MOST_ROWS, false, products,
			  DS41F_FITQ2_FAST_ALL, DS41F_STEP_SHELL_EIGHT, true);
	check_ladder(CHUNK_MOST_ROWS, false, products, DS41F_FITQ2_FAST_ALL,
		     DS41F_STEP_SHELL_EIGHT);
	check_ladder(DS41F_TP_LARGE_ROWS, false, products, DS41F_FITQ2_FAST_ALL,
		     DS41F_STEP_SHELL_EIGHT);
	check_ladder(DS41F_TP_LARGE_ROWS, true, products, DS41F_FITQ2_FAST_ALL,
		     DS41F_STEP_SHELL_EIGHT);
	check_ladder(DS41F_TP_LARGE_ROWS, true, 0, DS41F_FITQ2_FAST_DEFAULT,
		     DS41F_STEP_SHELL_EIGHT);
	check_ladder(DS41F_TP_LARGE_ROWS, true, DS41F_PROMPT_ALL,
		     DS41F_FITQ2_FAST_ALL, DS41F_STEP_SHELL_ALL);
	check_sum_modes();
	(void)printf("ds41f_tp_fitq2_program_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
