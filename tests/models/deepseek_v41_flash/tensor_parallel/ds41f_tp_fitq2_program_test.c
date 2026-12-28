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
 * shared expert's.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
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

static void check_form(const struct form *form, uint32_t routed_first)
{
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
		.name = form->matrix,
		.value = form->width
	};
	struct pack_record *pack = NULL;
	if (ds41f_test_model_v41_draft_pack_open(change, &pack) != STATUS_OK) {
		expect(false, form->title, "the map's fixture opens");
		return;
	}
	struct ds41f_tp2_model_description description = {
		.limits = { DS41F_CONTEXT_WITHOUT_CANDIDATES,
			    WIDE_ROWS,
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
		.replicated_embedding = true,
		.exl3_tc_moe = true,
		.trunk_mma = true,
		.head_mma = true,
		.ordered_wide = true,
		.wide_exchange = DS41F_TP_EXCHANGE_CE_RINGS,
		.graph_branches = 1u,
		.chunk_core = true
	};
	memcpy(description.cards, reported, sizeof(reported));
	const uint32_t fast = ds41f_fitq2_fast, order = ds41f_routed_first;
	ds41f_fitq2_fast = form->fast;
	ds41f_routed_first = routed_first;
	struct ds41f_tp2_model *model = NULL;
	struct ds41f_tp2_program_description build = { 0 };
	const result_status created =
		ds41f_tp2_model_create(pack, &description, &model);
	ds41f_fitq2_fast = fast;
	ds41f_routed_first = order;
	/* a load finds the layers' floors: none here */
	for (uint32_t card = 0; created == STATUS_OK && card < CARDS; card++)
		for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
			model->views[card]->fitq2_step_floor[layer] =
				model->stages[card]
					->model->fitq2_step_floor[layer] =
					STEP_FLOOR;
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
	expect(prepared != STATUS_OK ||
		       ds41f_test_program_fits(form->title, program),
	       form->title, "every launch fits its card and covers its work");
	for (uint32_t card = 0; prepared == STATUS_OK && card < CARDS; card++)
		expect(layers_in(form, routed_first, card, program) ==
			       form->layers,
		       form->title,
		       routed_first == 0 ?
			       "a layer's shared expert is a side branch, joined where it has to be" :
			       "a layer's routed experts are a side branch, joined where it has to be");
	free(program);
	ds41f_tp2_model_destroy(model);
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
	for (uint32_t card = 0; card < CARDS; card++)
		if (cards[card] != NULL)
			test_host_memory_backend.card_close(cards[card],
							    WAIT_NS);
	(void)printf("ds41f_tp_fitq2_program_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
