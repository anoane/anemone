/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_mixed_width_test.c: a mixed-width map (the test pack's DS41F_TEST_MODEL_V41_CHANGE_MIXED: FITQ K3, the odd
 * experts of layers 2 and 3 at a second width pair, K2.5 gate and up with K3 down) on TP4, on the host memory backend.
 * TP4_FITQ's tensor-core MoE serves it: every card's plan holds each mixed layer's second pair and its experts, every
 * stage the groups' job tables, picks and row sums, and the thin, wide and full programs (without split_overlap, in
 * its joint, joint-down and halves modes) run a mixed layer's routed experts as one call a group: a thin step's job
 * table split (moe_group_jobs) and the two calls' one combine (the second keeping the first's pairs), a chunk's picks
 * copied for each group (moe_group_picks; a half's in the halves mode) and the second group's row sums added into the
 * first's behind each call or part (moe_rows_add); the step driver takes them. The single-width map's stage holds no
 * group region and its programs none of those launches; with the test hook ds41f_tp_same_width_groups, every EXL3
 * layer of it is two groups at its one pair (the odd experts the second), with the regions and each grouped layer's
 * launches in the walk of each program. Without the TC MoE the mixed map is refused, as a layer of a third width pair
 * and an expert whose up matrix is not at its gate's width are on every recipe, each with its own error line.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine/library/bf16_linear/dense_linear_records.h"
#include "engine/library/moe/moe_groups_records.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/program/step_records.h"
#include "engine/runtime/step/step.h"
#include "support/host_memory_backend.h"
#include "support/log_expectation.h"
#include "support/step_model_numbers.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"

#define MIXED_CARDS DS41F_TP4_RANKS
#define MIXED_SESSIONS 4u
#define MIXED_REPORTED_BYTES (1ull << 40u)
#define MIXED_CAPTURE_CAPACITY 4096u
#define MIXED_CARD_BYTES 4096u
#define MIXED_WAIT_NS 1000000000ull
#define MIXED_THIN_ROWS 6u
#define MIXED_WIDE_ROWS 1024u
#define MIXED_PROGRAMS 3u /* thin, wide and full */
#define MIXED_SPLITS 4u
#define MIXED_HALVES 2u /* a split chunk's */
/* the fixture's layers of two width pairs (ds41f_test_pack.c), and its experts of the second: the odd ones */
#define MIXED_FIRST_LAYER 2u
#define MIXED_LAST_LAYER 3u
#define MIXED_LAYERS (MIXED_LAST_LAYER - MIXED_FIRST_LAYER + 1u)
#define MIXED_EXPERT_PARITY 2u
#define MIXED_GROUP_REGIONS \
	(2u * MOE_GROUPS +  \
	 1u) /* each group's jobs and picks, and the prefill's row sums */
/* the TC MoE's operands and combine entries (exl3_tc.c): a grouped call's two operands, one combine */
#define TC_OPERANDS_ENTRY "exl3_tc_operands"
#define TC_COMBINE_ENTRY "exl3_tc_combine"

static int failures;
static char capture_path[] = "/tmp/anemone_ds41f_mixed_width_test_XXXXXX";
static int capture_descriptor = -1;
static int error_stream_descriptor = -1;
static struct device_card *cards[MIXED_CARDS];
static struct card_description_record reported[MIXED_CARDS];

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: mixed width: %s\n", what);
		failures++;
	}
}

/* ds41f_tp2_model_create on the pack with the BF16 recipe, the TC MoE on or off, the error stream in the capture
 * file: its status (the model destroyed) */
MUST_CHECK static result_status tp4_create(const struct pack_record *pack,
					   bool tc_moe)
{
	struct ds41f_tp2_model_description description = {
		.limits = { DS41F_CONTEXT_WITHOUT_CANDIDATES,
			    STEP_WIDE_LEAST_ROWS,
			    MIXED_SESSIONS,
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
		.exl3_fast_products = true,
		.exl3_wide_entry = true,
		.wide_exchange = true,
		.replicated_embedding = true,
		.exl3_tc_moe = tc_moe,
		.trunk_mma = tc_moe
	};
	for (uint32_t card = 0; card < MIXED_CARDS; card++) {
		description.cards[card].arithmetic_class =
			ARITHMETIC_CLASS_SM_80;
		description.cards[card].memory_total_bytes =
			description.cards[card].memory_free_bytes =
				MIXED_REPORTED_BYTES;
	}
	expect(capture_descriptor >= 0 && fflush(stderr) == 0 &&
		       ftruncate(capture_descriptor, 0) == 0 &&
		       lseek(capture_descriptor, 0, SEEK_SET) == 0 &&
		       dup2(capture_descriptor, STDERR_FILENO) == STDERR_FILENO,
	       "the error stream is pointed at the capture file");
	struct ds41f_tp2_model *model = NULL;
	const result_status status =
		ds41f_tp2_model_create(pack, &description, &model);
	expect((status == STATUS_OK) == (model != NULL),
	       "a model exactly when the create succeeds");
	ds41f_tp2_model_destroy(model);
	return status;
}

/* What tp4_create logged holds words in an error line (nothing in a build without logging), the error stream
 * restored */
static void expect_logged(const char *words, const char *what)
{
	char text[MIXED_CAPTURE_CAPACITY];
	const bool is_open = capture_descriptor >= 0 &&
			     error_stream_descriptor >= 0 &&
			     fflush(stderr) == 0;
	const ssize_t byte_count =
		is_open ? test_log_capture_read(capture_descriptor, text,
						sizeof(text)) :
			  -1;
	expect(is_open &&
		       dup2(error_stream_descriptor, STDERR_FILENO) ==
			       STDERR_FILENO &&
		       byte_count >= 0,
	       "the capture file is read back and the error stream restored");
	text[byte_count >= 0 ? (size_t)byte_count : 0] = '\0';
	if (!test_log_is_expected(text, words, false)) {
		(void)printf(
			"FAILED: mixed width: %s: expected an error line with \"%s\", got \"%s\"\n",
			what, words, text);
		failures++;
	}
}

/* The mixed pack with a defect (enum ds41f_test_mixed_defect) refused on TP4 without the TC MoE and, unless tc_served,
 * with it, the error line holding words */
static void check_refused(enum ds41f_test_mixed_defect defect, bool tc_served,
			  const char *words, const char *what)
{
	struct pack_record *pack = NULL;
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_MIXED, .value = defect
	};
	const result_status opened =
		ds41f_test_model_v41_draft_pack_open(change, &pack);
	expect(opened == STATUS_OK, "the mixed-width fixture opens");
	for (uint32_t tc_moe = 0;
	     opened == STATUS_OK && tc_moe <= (tc_served ? 0u : 1u); tc_moe++) {
		const result_status status = tp4_create(pack, tc_moe != 0);
		expect_logged(words, what);
		if (status != STATUS_UNSUPPORTED) {
			(void)printf(
				"FAILED: mixed width: %s: %s (the TC MoE %s)\n",
				what, status_text(status),
				tc_moe != 0 ? "on" : "off");
			failures++;
		}
	}
	pack_close(pack);
}

/* A split_overlap mode and the group launches each card's wide and full programs hold for a grouped layer: the
 * picks' copies and the row sums' adds */
struct split_case {
	uint32_t split;
	uint32_t picks, adds;
	const char *title;
};
static const struct split_case split_cases[MIXED_SPLITS] = {
	{ 0, 1u, 1u, "without split_overlap" },
	{ DS41F_SPLIT_JOINT, 1u, 1u,
	  "the joint mode (one call over the chunk)" },
	{ DS41F_SPLIT_JOINT_DOWN, 1u, MIXED_HALVES,
	  "the joint-down mode (a part a half behind the whole front)" },
	{ DS41F_SPLIT_OVERLAP, MIXED_HALVES, MIXED_HALVES,
	  "the halves mode (a call a half)" }
};

/* The maps check_served serves: the mixed one, the single-width one, and that with ds41f_tp_same_width_groups */
enum served_map { SERVED_MIXED, SERVED_SINGLE, SERVED_SAME_WIDTH };
static const char *const served_titles[] = {
	"the mixed map", "the single-width map",
	"the single-width FITQ map in two groups"
};

/* card's launches of program whose kernel's name starts with name */
static uint32_t named_launches(const struct execution_program *program,
			       uint32_t card, const char *name)
{
	uint32_t count = 0;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		struct test_host_memory_backend_kernel kernel;
		count += test_host_memory_backend_kernel_of(
				 card,
				 program->cards[card].launches[index].kernel,
				 &kernel) &&
					 strncmp(kernel.function_name, name,
						 strlen(name)) == 0 ?
				 1u :
				 0u;
	}
	return count;
}

static uint32_t held(struct linear_range range)
{
	return range.byte_count != 0 ? 1u : 0u;
}

/* Whether the served map's layer is two groups in the plan view: the mixed map's layers 2 and 3, every EXL3 layer of
 * the single-width map in two groups */
static bool grouped(const struct ds41f_plan *view, enum served_map served,
		    uint32_t layer)
{
	return served == SERVED_MIXED ?
		       layer >= MIXED_FIRST_LAYER && layer <= MIXED_LAST_LAYER :
		       served == SERVED_SAME_WIDTH && layer < DS41F_LAYERS &&
			       ds41f_exl3_layer(view, layer);
}

/* The served map's grouped layers below end in card 0's plan view */
static uint32_t grouped_below(const struct ds41f_tp2_model *model,
			      enum served_map served, uint32_t end)
{
	uint32_t count = 0;
	for (uint32_t layer = 0; layer < end; layer++)
		count += grouped(model->views[0], served, layer) ? 1u : 0u;
	return count;
}

/* Every card's plan view holds the grouped layers' second pair at the odd experts (the same widths in two groups;
 * none for the single-width map), and its stage the groups' regions (none for the single-width map) */
static void check_plans(const struct ds41f_tp2_model *model,
			enum served_map served)
{
	for (uint32_t card = 0; card < MIXED_CARDS; card++) {
		const struct ds41f_plan *const view = model->views[card];
		bool pairs_held = true;
		for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
			const bool mixed = grouped(view, served, layer);
			pairs_held =
				pairs_held &&
				ds41f_exl3_layer_mixed(view, layer) == mixed &&
				(served != SERVED_SAME_WIDTH || !mixed ||
				 (view->exl3_widths[layer].pairs[1].gate_up ==
					  view->exl3_widths[layer]
						  .pairs[0]
						  .gate_up &&
				  view->exl3_widths[layer].pairs[1].down ==
					  view->exl3_widths[layer]
						  .pairs[0]
						  .down));
			for (uint32_t expert = 0;
			     mixed && expert < DS41F_EXPERTS; expert++)
				pairs_held =
					pairs_held &&
					view->exl3_widths[layer]
							.pair_of[expert] ==
						(expert % MIXED_EXPERT_PARITY !=
								 0 ?
							 1u :
							 0u);
		}
		const struct ds41f_tp2_stage_plan *const stage =
			model->stages[card];
		uint32_t regions = held(stage->exl3_group_sums);
		for (uint32_t group = 0; group < MOE_GROUPS; group++)
			regions += held(stage->exl3_group_jobs[group]) +
				   held(stage->exl3_group_picks[group]);
		if (!pairs_held || regions != (served == SERVED_SINGLE ?
						       0u :
						       MIXED_GROUP_REGIONS)) {
			(void)printf(
				"FAILED: mixed width: %s: card %u: the plan's width pairs %s, %u group regions\n",
				served_titles[served], card,
				pairs_held ? "held" : "wrong", regions);
			failures++;
		}
	}
}

/* The served map on TP4 with the TC MoE in a split case, on the host cards: the plans, then each card's group
 * launches of the thin, wide and full programs (those of each grouped layer in the program's walk: the wide one's
 * layers below the decoder's first, whose front alone it takes), and the step driver taking them */
static void check_served(enum served_map served,
			 const struct split_case *chosen)
{
	struct pack_record *pack = NULL;
	/* the single-width map: EXL3 (its own codebook); in two groups: FITQ at one pair, as a mixed layer needs */
	const struct ds41f_test_model_v41_change change = {
		.kind = served == SERVED_SINGLE ?
				DS41F_TEST_MODEL_V41_CHANGE_EXL3 :
				DS41F_TEST_MODEL_V41_CHANGE_MIXED,
		.value = served == SERVED_MIXED	 ? DS41F_TEST_MIXED_TWO_PAIRS :
			 served == SERVED_SINGLE ? 0u :
						   DS41F_TEST_MIXED_ONE_PAIR
	};
	if (ds41f_test_model_v41_draft_pack_open(change, &pack) != STATUS_OK) {
		expect(false, "the served map's fixture opens");
		return;
	}
	struct ds41f_tp2_model_description description = {
		.limits = { DS41F_CONTEXT_WITHOUT_CANDIDATES,
			    MIXED_WIDE_ROWS,
			    MIXED_SESSIONS,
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
		.exl3_fast_products = true,
		.exl3_wide_entry = true,
		.replicated_embedding = true,
		.exl3_tc_moe = true,
		.trunk_mma = true,
		.head_mma = true,
		.ordered_wide = true,
		.wide_exchange = DS41F_TP_EXCHANGE_CE_RINGS,
		.split_overlap = chosen->split,
		.chunk_core = true
	};
	for (uint32_t card = 0; card < MIXED_CARDS; card++)
		description.cards[card] = reported[card];
	struct ds41f_tp2_model *model = NULL;
	struct ds41f_tp2_program_description build = { 0 };
	ds41f_tp_same_width_groups = served == SERVED_SAME_WIDTH;
	const result_status created =
		ds41f_tp2_model_create(pack, &description, &model);
	ds41f_tp_same_width_groups = false;
	const result_status described =
		created != STATUS_OK ?
			created :
			ds41f_tp2_model_program_description(model, &build);
	const char *const map = served_titles[served];
	if (described != STATUS_OK) {
		(void)printf("FAILED: mixed width: %s, %s: the model: %s\n",
			     map, chosen->title, status_text(described));
		failures++;
		ds41f_tp2_model_destroy(model);
		pack_close(pack);
		return;
	}
	check_plans(model, served);
	const uint32_t layers = grouped_below(model, served, DS41F_LAYERS),
		       wide_layers = grouped_below(model, served,
						   DS41F_DECODER_FIRST_LAYER);
	const enum program_kind kinds[MIXED_PROGRAMS] = { PROGRAM_THIN,
							  PROGRAM_WIDE,
							  PROGRAM_FULL };
	const uint32_t rows[MIXED_PROGRAMS] = { MIXED_THIN_ROWS,
						MIXED_WIDE_ROWS,
						MIXED_WIDE_ROWS };
	struct execution_program *programs[MIXED_PROGRAMS] = { 0 };
	uint32_t prepared_count = 0;
	for (uint32_t index = 0; index < MIXED_PROGRAMS; index++) {
		struct step_companion_program companions = { 0 };
		const result_status prepared = ds41f_tp_program_prepare(
			&build, &test_host_memory_backend, cards, reported,
			kinds[index], rows[index], &programs[index],
			&companions);
		if (prepared != STATUS_OK) {
			(void)printf(
				"FAILED: mixed width: %s, %s: program %u: %s\n",
				map, chosen->title, index,
				status_text(prepared));
			failures++;
			continue;
		}
		prepared_count++;
		for (uint32_t card = 0; card < programs[index]->card_count;
		     card++) {
			const uint32_t none =
				0; /* no engram tables on the host backend */
			memcpy((void *)(uintptr_t)&programs[index]
				       ->cards[card]
				       .engram_tables,
			       &none, sizeof(none));
		}
		const bool thin = kinds[index] == PROGRAM_THIN;
		const uint32_t walked = kinds[index] == PROGRAM_WIDE ?
						wide_layers :
						layers,
			       jobs = thin ? walked : 0u,
			       picks = thin ? 0u : chosen->picks * walked,
			       adds = thin ? 0u : chosen->adds * walked;
		for (uint32_t card = 0; card < MIXED_CARDS; card++) {
			const uint32_t
				seen_jobs =
					named_launches(programs[index], card,
						       KERNEL_MOE_GROUP_JOBS),
				seen_picks =
					named_launches(programs[index], card,
						       KERNEL_MOE_GROUP_PICKS),
				seen_adds = named_launches(programs[index],
							   card,
							   KERNEL_MOE_ROWS_ADD),
				operands = named_launches(programs[index], card,
							  TC_OPERANDS_ENTRY),
				combines = named_launches(programs[index], card,
							  TC_COMBINE_ENTRY);
			if (seen_jobs != jobs || seen_picks != picks ||
			    seen_adds != adds ||
			    operands != combines + seen_jobs) {
				(void)printf(
					"FAILED: mixed width: %s, %s: program %u card %u: "
					"job splits %u picks %u adds %u, expected %u %u %u; "
					"TC operands %u, combines %u\n",
					map, chosen->title, index, card,
					seen_jobs, seen_picks, seen_adds, jobs,
					picks, adds, operands, combines);
				failures++;
			}
		}
	}
	if (prepared_count == MIXED_PROGRAMS) {
		struct step_driver *driver = NULL;
		const result_status taken = step_driver_create(
			&test_host_memory_backend, cards,
			(const struct execution_program *const *)programs,
			MIXED_PROGRAMS, NULL, &test_step_model_numbers,
			MIXED_WAIT_NS, &driver);
		if (taken != STATUS_OK) {
			(void)printf(
				"FAILED: mixed width: %s, %s: the step driver: %s\n",
				map, chosen->title, status_text(taken));
			failures++;
		}
		step_driver_destroy(driver);
	}
	for (uint32_t index = 0; index < MIXED_PROGRAMS; index++)
		free(programs[index]);
	ds41f_tp2_model_destroy(model);
	pack_close(pack);
}

int main(void)
{
	(void)setvbuf(stdout, NULL, _IOLBF,
		      0); /* a failure's line survives a sanitizer's stop */
	error_stream_descriptor = dup(STDERR_FILENO);
	capture_descriptor = mkstemp(capture_path);
	if (error_stream_descriptor < 0 || capture_descriptor < 0) {
		(void)printf(
			"FAILED: mixed width: the capture file could not be made\n");
		return EXIT_FAILURE;
	}
	check_refused(
		DS41F_TEST_MIXED_TWO_PAIRS, true,
		"a mixed-width layer is served by TP4_FITQ's tensor-core MoE alone",
		"a layer of two width pairs without the TC MoE is refused");
	check_refused(DS41F_TEST_MIXED_THIRD_PAIR, false,
		      "a layer holds at most 2 (gate and up, down) width pairs",
		      "a layer of a third width pair is refused");
	check_refused(
		DS41F_TEST_MIXED_UP_APART, false,
		"an expert's gate and up matrices are one width",
		"an expert whose up matrix is not at its gate's width is refused");
	(void)close(capture_descriptor);
	(void)unlink(capture_path);
	test_host_memory_backend_reset(MIXED_CARDS, MIXED_CARD_BYTES);
	bool opened = true;
	for (uint32_t card = 0; card < MIXED_CARDS; card++) {
		reported[card].arithmetic_class = ARITHMETIC_CLASS_SM_80;
		reported[card].memory_total_bytes =
			reported[card].memory_free_bytes = MIXED_REPORTED_BYTES;
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		opened = test_host_memory_backend.card_open(
				 card, MIXED_CARD_BYTES, &cards[card]) ==
				 STATUS_OK &&
			 opened;
	}
	expect(opened, "the host cards open");
	for (uint32_t index = 0; opened && index < MIXED_SPLITS; index++)
		check_served(SERVED_MIXED, &split_cases[index]);
	if (opened) {
		check_served(SERVED_SINGLE, &split_cases[0]);
		check_served(SERVED_SAME_WIDTH, &split_cases[0]);
	}
	for (uint32_t card = 0; card < MIXED_CARDS; card++)
		if (cards[card] != NULL)
			test_host_memory_backend.card_close(cards[card],
							    MIXED_WAIT_NS);
	if (failures != 0) {
		(void)printf("ds41f_mixed_width_test FAILED: %d failures\n",
			     failures);
		return EXIT_FAILURE;
	}
	(void)printf("ds41f_mixed_width_test passed\n");
	return EXIT_SUCCESS;
}
