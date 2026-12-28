/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_step_shell_card_test.c: the kernels of fixed shapes of a decode step (--step_shell_kernels) on every class-80
 * card the test sees, each against the general launches it stands for: the products of the trunk at 24 rows with their
 * reduce, those of 8, 12 and 16 rows, the pair of them, the dense products of the hidden rows, the draft's quantized
 * products of 20 rows (timed at 10 and 40 too), and a pipeline's of 8. The attention core's is
 * ds41f_attention_core_card_test.c's, a pipeline's wo_a and wo_b are ds41f_attention_output_card_test.c's. On every
 * shape of a step (ds41f_program_step_shell.c):
 *   - the same matrices and rows through both, each with ranges of its own: every output byte the same, and every
 *     partial sum's where the general launch leaves them;
 *   - nothing written elsewhere (linear_card_fixture.h's guards, the rows and the matrices);
 *   - planted: a weight changed on the card changes values of its output and no other's;
 *   - TIME lines: microseconds of each form as a graph, sampled in turn (card_timing.h), its weights in the L2.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/bf16_linear/dense_linear.h"
#include "engine/library/bf16_linear/trunk_mma_records.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/block_scaled_linear/linear_reference.h"
#include "engine/library/block_scaled_linear/relaxed_linear.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include "engine/library/prepare_checks.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "support/card_timing.h"

#define WORK_CAPACITY (32ull << 20)
#define WEIGHTS_CAPACITY (32ull << 20)
#define THIN_ROWS LINEAR_MAXIMUM_ROWS
#define WIDE_ROWS ((uint32_t)TRUNK_MMA_RUN_ROWS)
#define MOST_OUTPUTS 8192u
#define MOST_INPUTS 8192u /* of a row, its segments' */
#define MOST_LAUNCHES 2u
#define MOST_MATRICES 2u
#define VALUE_BYTES 2u
#define FLOAT_BYTES 4u
#define SCALE_CODE_BASE 110u
#define SCALE_CODE_SPREAD 12u
#define WEIGHT_BITS 8u
#define SIGN_BIT 0x80u
#define LARGE_WEIGHT 0x78u /* a code of the largest binade */
#define VALUE_SIGN 0x8000u
#define ROW_STREAM 0x9000u
#define MATRIX_STREAM 0x100u
#define FAULT_OUTPUT 77u /* of every shape */
#define NAME_BYTES 64u
#define WARM_RUNS 3u
#define TIMED_RUNS 8u
#define SAMPLES 15u
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

enum { GENERAL_FORM, FIXED_FORM, FORMS };

/* A product of the trunk: its general and its fixed kernel, the warps of its block and the tiles they compute, and a
 * second matrix of other outputs in the same launch (the pair) */
struct trunk_case {
	const char *general, *fixed;
	uint32_t rows, input_size, output_size, segments, splits, warps, tiles;
	uint32_t second_output_size;
};
static const struct trunk_case trunk_cases[] = {
	{ TRUNK_MMA_WIDE_KERNEL, TRUNK_MMA_RUN_STEM "10", WIDE_ROWS, 5120, 1280,
	  1, 16, 8, 8, 0 },
	{ TRUNK_MMA_WIDE_KERNEL, TRUNK_MMA_RUN_STEM "10", WIDE_ROWS, 5120, 512,
	  1, 16, 8, 8, 0 },
	{ TRUNK_MMA_WIDE_KERNEL, TRUNK_MMA_RUN_STEM "10", WIDE_ROWS, 5120, 640,
	  1, 16, 8, 8, 0 },
	{ TRUNK_MMA_WIDE_KERNEL, TRUNK_MMA_RUN_STEM "8", WIDE_ROWS, 4096, 2048,
	  2, 16, 8, 8, 0 },
	{ TRUNK_MMA_WIDE_KERNEL, TRUNK_MMA_RUN_STEM "10", WIDE_ROWS, 1280, 8192,
	  1, 4, 8, 8, 0 },
	{ TRUNK_MMA_WIDE_KERNEL, TRUNK_MMA_RUN_STEM "10", WIDE_ROWS, 1280, 4096,
	  1, 4, 8, 8, 0 },
	{ TRUNK_MMA_WIDE_KERNEL, TRUNK_MMA_RUN_STEM "16", WIDE_ROWS, 2048, 5120,
	  1, 4, 8, 8, 0 },
	{ TRUNK_MMA_WIDE_KERNEL, TRUNK_MMA_RUN_STEM "5", WIDE_ROWS, 640, 5120,
	  1, 4, 8, 8, 0 },
	{ TRUNK_MMA_WIDE_KERNEL, TRUNK_MMA_RUN_STEM "4", WIDE_ROWS, 512, 5120,
	  1, 4, 8, 8, 0 },
	{ TRUNK_MMA_THIN_STEM "t1_s4", TRUNK_MMA_THIN_STEM "r10_s4", THIN_ROWS,
	  1280, 8192, 1, 4, 8, 2, 0 },
	{ TRUNK_MMA_THIN_STEM "t1_s16", TRUNK_MMA_THIN_STEM "r8_s16", THIN_ROWS,
	  4096, 2048, 2, 16, 16, 1, 0 },
	{ TRUNK_MMA_THIN_STEM "t1_s4", TRUNK_MMA_THIN_STEM "r16_s4", THIN_ROWS,
	  2048, 5120, 1, 4, 8, 2, 0 },
	{ TRUNK_MMA_THIN_STEM "t1_s16" TRUNK_MMA_PAIR_SUFFIX,
	  TRUNK_MMA_THIN_STEM "r10_s16" TRUNK_MMA_PAIR_SUFFIX, THIN_ROWS, 5120,
	  1280, 1, 16, 16, 1, 512 },
};

/* The same of 12 and 16 rows, where the general forms are the grouped ones of two groups of 8: names without their
 * stem, no rows */
static const struct trunk_case grouped_cases[] = {
	{ "t1_s16" TRUNK_MMA_PAIR_SUFFIX, "r10_s16" TRUNK_MMA_PAIR_SUFFIX, 0,
	  5120, 1280, 1, 16, 16, 1, 512 },
	{ "t1_s16" TRUNK_MMA_PAIR_SUFFIX, "r10_s16" TRUNK_MMA_PAIR_SUFFIX, 0,
	  5120, 512, 1, 16, 16, 1, 512 },
	{ "t1_s16" TRUNK_MMA_PAIR_SUFFIX, "r10_s16" TRUNK_MMA_PAIR_SUFFIX, 0,
	  5120, 640, 1, 16, 16, 1, 640 },
	{ "t1_s16", "r8_s16", 0, 4096, 2048, 2, 16, 16, 1, 0 },
	{ "t1_s4", "r10_s4", 0, 1280, 8192, 1, 4, 8, 2, 0 },
	{ "t1_s4", "r10_s4", 0, 1280, 4096, 1, 4, 8, 2, 0 },
	{ "t1_s4", "r16_s4", 0, 2048, 5120, 1, 4, 8, 2, 0 },
	{ "t1_s4", "r5_s4", 0, 640, 5120, 1, 4, 8, 2, 0 },
	{ "t1_s4", "r4_s4", 0, 512, 5120, 1, 4, 8, 2, 0 }
};
struct grouped_step {
	const char *stem;
	uint32_t rows;
};
static const struct grouped_step grouped_steps[] = {
	{ TRUNK_MMA_TWELVE_STEM, 12 },
	{ TRUNK_MMA_SIXTEEN_STEM, 16 }
};

struct dense_case {
	const char *fixed;
	uint32_t rows, output_size;
	float output_scale;
};
static const struct dense_case dense_cases[] = {
	{ DS41F_KERNEL_DENSE_HIDDEN, WIDE_ROWS, DS41F_EXPERTS, 1.0f },
	{ DS41F_KERNEL_DENSE_HIDDEN, WIDE_ROWS, DS41F_HEAD_DIMS, 1.0f },
	{ DS41F_KERNEL_DENSE_HIDDEN, WIDE_ROWS, DS41F_HEAD_DIMS, 0.5f },
	{ DS41F_KERNEL_DENSE_HIDDEN, 16, DS41F_EXPERTS, 1.0f },
	{ DS41F_KERNEL_DENSE_HIDDEN, 16, DS41F_HEAD_DIMS, 1.0f },
	{ DS41F_KERNEL_DENSE_HIDDEN_12, 12, DS41F_EXPERTS, 1.0f },
	{ DS41F_KERNEL_DENSE_HIDDEN_12, 12, DS41F_HEAD_DIMS, 1.0f },
};

/* A product of quantized rows: a pipeline layer's of 8 rows, by the slices of its general form, or the draft's, whose
 * general form is the ordered one of 64 rows (is_draft) */
struct quantized_case {
	const char *fixed;
	bool is_draft;
	uint32_t rows, slices, input_size, output_size[LINEAR_MERGED_MATRICES];
};
static const struct quantized_case quantized_cases[] = {
	{ KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "16_n5",
	  false,
	  THIN_ROWS,
	  16,
	  5120,
	  { 1280, 512 } },
	{ KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "8_n10",
	  false,
	  THIN_ROWS,
	  8,
	  5120,
	  { 2304, 2304 } },
	{ KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "4_n9",
	  false,
	  THIN_ROWS,
	  4,
	  2304,
	  { 5120, 0 } },
	{ DS41F_KERNEL_DRAFT_TILE_QKV, true, 20, 4, 5120, { 1280, 512 } },
	{ DS41F_KERNEL_DRAFT_TILE_WO_B, true, 20, 4, 2048, { 5120, 0 } },
	{ DS41F_KERNEL_DRAFT_TILE_QKV, true, 10, 4, 5120, { 1280, 512 } },
	{ DS41F_KERNEL_DRAFT_TILE_WO_B, true, 10, 4, 2048, { 5120, 0 } },
	{ DS41F_KERNEL_DRAFT_TILE_QKV, true, 40, 4, 5120, { 1280, 512 } },
	{ DS41F_KERNEL_DRAFT_TILE_WO_B, true, 40, 4, 2048, { 5120, 0 } }
};

/* A case as both forms run it: their launches, what each wrote ([rows][outputs] of value_bytes, a range a matrix),
 * its partial sums, its rows, and its first matrix as it is stored: by a recipe, or as rows of bfloat16 weights */
struct forms {
	struct kernel_launch launches[FORMS][MOST_LAUNCHES];
	uint32_t launch_count, matrix_count, rows, value_bytes, input_size;
	uint32_t outputs[MOST_MATRICES];
	struct linear_range written[FORMS][MOST_MATRICES], partials[FORMS];
	struct linear_range values, stored;
	const struct test_linear_matrix_recipe *recipe; /* NULL: bfloat16 */
};

static bool kernel_of(struct test_linear_card *card, const char *module,
		      const char *name, uint32_t argument_bytes,
		      uint32_t *kernel)
{
	test_linear_context("card %" PRIu32 ", %s", card->card_index, name);
	return test_linear_expect_status(
		backend_cuda_value.kernel_prepare(card->card, module, name,
						  argument_bytes, kernel),
		STATUS_OK, "the kernel is prepared");
}

/* Both forms' microseconds, each as a graph */
static void forms_time(struct test_linear_card *card, const char *name,
		       const struct forms *forms)
{
	static double samples[TEST_CARD_TIMING_FORMS * SAMPLES],
		savings[SAMPLES];
	uint32_t graphs[FORMS];
	for (uint32_t form = 0; form < FORMS; form++)
		if (!test_linear_expect_status(
			    backend_cuda_value.graph_capture(
				    card->card, forms->launches[form],
				    forms->launch_count, &graphs[form]),
			    STATUS_OK, "the launches are captured as a graph"))
			return;
	const struct test_card_timing_form timed[TEST_CARD_TIMING_FORMS] = {
		{ &graphs[GENERAL_FORM], 1 }, { &graphs[FIXED_FORM], 1 }
	};
	if (!test_card_timing_pair(card->card, timed, WARM_RUNS, TIMED_RUNS,
				   SAMPLES, samples, savings))
		return;
	(void)printf("TIME %s outputs=%" PRIu32 " rows=%" PRIu32, name,
		     forms->outputs[0], forms->rows);
	test_card_timing_print(samples, SAMPLES, 1.0, "general");
	test_card_timing_print(samples + SAMPLES, SAMPLES, 1.0, "fixed");
	test_card_timing_print(savings, SAMPLES, 1.0, "saving");
	(void)printf("\n");
}

/* The sign of one large weight of the changed output turned, in the image and on the card */
static bool fault_plant(struct test_linear_card *card,
			const struct forms *forms)
{
	const struct test_linear_matrix_recipe *const recipe = forms->recipe;
	if (recipe == NULL) {
		const uint64_t offset = (uint64_t)FAULT_OUTPUT *
					forms->input_size * VALUE_BYTES;
		unsigned char *const stored =
			test_linear_card_writable(card, forms->stored);
		uint16_t weight;
		if (stored == NULL)
			return false;
		memcpy(&weight, stored + offset, sizeof(weight));
		weight ^= VALUE_SIGN;
		memcpy(stored + offset, &weight, sizeof(weight));
		return test_linear_card_upload(card, forms->stored, offset,
					       sizeof(weight));
	}
	for (uint32_t input = 0; input < recipe->shape.input_size; input++) {
		const uint32_t code =
			recipe->code(recipe->stream, FAULT_OUTPUT, input);
		uint64_t offset;
		if ((code & LARGE_WEIGHT) == LARGE_WEIGHT)
			return test_linear_card_set_weight(
				       card, recipe->format, &recipe->shape,
				       forms->stored, FAULT_OUTPUT, input,
				       code ^ SIGN_BIT, &offset) &&
			       test_linear_card_upload(card, forms->stored,
						       offset, 1);
	}
	return test_linear_expect(false, "an output has a large weight");
}

/* The fixed form over a matrix with one weight changed: values of its output differ from the general form's, and no
 * others */
static void fault_shown(struct test_linear_card *card,
			const struct forms *forms)
{
	uint32_t changed = 0, others = 0;
	if (!fault_plant(card, forms) ||
	    !test_linear_card_run(card, forms->launches[FIXED_FORM],
				  forms->launch_count) ||
	    !test_linear_card_fetch(card))
		return;
	for (uint32_t matrix = 0; matrix < forms->matrix_count; matrix++)
		for (uint32_t row = 0; row < forms->rows; row++)
			for (uint32_t output = 0;
			     output < forms->outputs[matrix]; output++) {
				const uint64_t offset =
					((uint64_t)row *
						 forms->outputs[matrix] +
					 output) *
					forms->value_bytes;
				uint64_t first;
				if (test_linear_card_differing(
					    card,
					    forms->written[GENERAL_FORM][matrix],
					    offset,
					    forms->written[FIXED_FORM][matrix],
					    offset, forms->value_bytes,
					    &first) == 0)
					continue;
				if (matrix == 0 && output == FAULT_OUTPUT)
					changed++;
				else
					others++;
			}
	(void)test_linear_expect(changed != 0,
				 "PLANTED: a changed weight is seen");
	(void)test_linear_expect(others == 0,
				 "PLANTED: a changed weight is one output's");
}

/* Both forms of a case that is laid out, compared and timed; then the planted weight */
static void forms_held(struct test_linear_card *card, const char *name,
		       const struct forms *forms)
{
	if (!test_linear_card_load(card) ||
	    !test_linear_card_run(card, forms->launches[GENERAL_FORM],
				  forms->launch_count) ||
	    !test_linear_card_run(card, forms->launches[FIXED_FORM],
				  forms->launch_count) ||
	    !test_linear_card_fetch(card))
		return;
	for (uint32_t matrix = 0; matrix < forms->matrix_count; matrix++)
		(void)test_linear_card_expect_same(
			card, forms->written[GENERAL_FORM][matrix], 0,
			forms->written[FIXED_FORM][matrix], 0,
			forms->written[FIXED_FORM][matrix].byte_count,
			"the general form's outputs");
	if (forms->partials[FIXED_FORM].byte_count != 0)
		(void)test_linear_card_expect_same(
			card, forms->partials[GENERAL_FORM], 0,
			forms->partials[FIXED_FORM], 0,
			forms->partials[FIXED_FORM].byte_count,
			"the general form's partial sums");
	(void)test_linear_card_expect_untouched(card, forms->values,
						"the rows");
	(void)test_linear_card_expect_weights_untouched(card);
	forms_time(card, name, forms);
	fault_shown(card, forms);
}

static bool rows_put(struct test_linear_card *card, struct linear_range values,
		     uint32_t rows, uint32_t width, uint64_t stream)
{
	static uint16_t row_values[MOST_INPUTS];
	const uint64_t row_bytes = (uint64_t)width * VALUE_BYTES;
	bool is_put = test_linear_card_has_room(card);
	for (uint32_t row = 0; is_put && row < rows; row++) {
		test_linear_values(row_values, width, stream + row,
				   TEST_LINEAR_VALUES_PLAIN);
		is_put = test_linear_card_put(card, values, row * row_bytes,
					      row_values, row_bytes);
	}
	return is_put;
}

/* The launches of a trunk case in one form, over its ranges */
static void trunk_launches(const struct trunk_case *made,
			   const uint32_t kernels[MOST_LAUNCHES],
			   const struct linear_range matrices[MOST_MATRICES],
			   uint32_t form, struct forms *forms)
{
	const uint32_t threads = made->warps * LINEAR_THREADS_PER_WARP;
	struct kernel_launch *const launches = forms->launches[form];
	struct trunk_linear_bfloat16_arguments thin[MOST_MATRICES];
	uint32_t blocks[MOST_MATRICES] = { 0 };
	for (uint32_t matrix = 0; matrix < forms->matrix_count; matrix++) {
		thin[matrix] = (struct trunk_linear_bfloat16_arguments){
			.weights_offset = matrices[matrix].byte_offset,
			.values_offset = forms->values.byte_offset,
			.output_offset =
				forms->written[form][matrix].byte_offset,
			.output_size = forms->outputs[matrix],
			.input_size = made->input_size,
			.row_count = made->rows,
			.segment_count = made->segments
		};
		blocks[matrix] = forms->outputs[matrix] /
				 TRUNK_MMA_TILE_OUTPUTS / made->tiles;
	}
	if (made->second_output_size != 0) {
		const struct trunk_mma_pair_arguments pair = { thin[0], thin[1],
							       blocks[0], 0 };
		prepare_launch_fill(&launches[0], kernels[0],
				    blocks[0] + blocks[1], 1, threads, 0, &pair,
				    sizeof(pair));
		return;
	}
	if (made->rows != WIDE_ROWS) {
		prepare_launch_fill(&launches[0], kernels[0], blocks[0], 1,
				    threads, 0, &thin[0], sizeof(thin[0]));
		return;
	}
	const struct trunk_relaxed_bfloat16_arguments wide = {
		.weights_offset = thin[0].weights_offset,
		.values_offset = thin[0].values_offset,
		.output_offset = thin[0].output_offset,
		.partials_offset = forms->partials[form].byte_offset,
		.output_size = made->output_size,
		.input_size = made->input_size,
		.row_count = made->rows,
		.segment_count = made->segments,
		.k_split_count = made->splits
	};
	const struct trunk_relaxed_reduce_arguments reduce = {
		.partials_offset = wide.partials_offset,
		.output_offset = { wide.output_offset, 0 },
		.output_size = { made->output_size, 0 },
		.row_count = made->rows,
		.k_split_count = made->splits,
		.output_scale = 1.0f
	};
	prepare_launch_fill(&launches[0], kernels[0], blocks[0] * made->splits,
			    1, threads, 0, &wide, sizeof(wide));
	prepare_launch_fill(
		&launches[1], kernels[1],
		made->rows * made->output_size / TRUNK_MMA_REDUCE_THREADS, 1,
		TRUNK_MMA_REDUCE_THREADS, 0, &reduce, sizeof(reduce));
}

static bool trunk_kernels(struct test_linear_card *card,
			  const struct trunk_case *made,
			  uint32_t kernels[FORMS][MOST_LAUNCHES])
{
	const uint32_t bytes =
		made->second_output_size != 0 ?
			(uint32_t)sizeof(struct trunk_mma_pair_arguments) :
		made->rows != WIDE_ROWS ?
			(uint32_t)TRUNK_LINEAR_BFLOAT16_ARGUMENT_BYTES :
			(uint32_t)TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES;
	char reduce[NAME_BYTES];
	(void)snprintf(reduce, sizeof(reduce),
		       TRUNK_MMA_RUN_REDUCE_STEM "%" PRIu32, made->splits);
	return kernel_of(card, TRUNK_MMA_KERNEL_FILE, made->general, bytes,
			 &kernels[GENERAL_FORM][0]) &&
	       kernel_of(card, TRUNK_MMA_KERNEL_FILE, made->fixed, bytes,
			 &kernels[FIXED_FORM][0]) &&
	       (made->rows != WIDE_ROWS ||
		(kernel_of(card, DS41F_MODULE_TRUNK_RELAXED,
			   KERNEL_RELAXED_REDUCE,
			   TRUNK_RELAXED_REDUCE_ARGUMENT_BYTES,
			   &kernels[GENERAL_FORM][1]) &&
		 kernel_of(card, TRUNK_MMA_KERNEL_FILE, reduce,
			   TRUNK_RELAXED_REDUCE_ARGUMENT_BYTES,
			   &kernels[FIXED_FORM][1])));
}

static void trunk_case_run(struct test_linear_card *card,
			   const struct trunk_case *made)
{
	const uint32_t width = made->segments * made->input_size;
	uint32_t kernels[FORMS][MOST_LAUNCHES];
	struct linear_range matrices[MOST_MATRICES] = { { 0, 0 } };
	struct test_linear_matrix_recipe recipes[MOST_MATRICES];
	struct forms forms = {
		.launch_count = made->rows == WIDE_ROWS ? MOST_LAUNCHES : 1u,
		.matrix_count = made->second_output_size != 0 ? MOST_MATRICES :
								1u,
		.rows = made->rows,
		.value_bytes = VALUE_BYTES,
		.input_size = made->input_size,
		.outputs = { made->output_size, made->second_output_size },
		.recipe = &recipes[0]
	};
	if (!trunk_kernels(card, made, kernels))
		return;
	test_linear_context("card %" PRIu32 ", %s, %" PRIu32
			    " outputs of %" PRIu32 " inputs",
			    card->card_index, made->fixed, made->output_size,
			    made->input_size);
	test_linear_card_clear(card);
	for (uint32_t matrix = 0; matrix < forms.matrix_count; matrix++) {
		recipes[matrix] = (struct test_linear_matrix_recipe){
			.format = WEIGHT_FORMAT_E4M3_SCALED,
			.shape = { forms.outputs[matrix], made->input_size,
				   WEIGHT_BITS, 0 },
			.stream = MATRIX_STREAM + matrix,
			.code = test_linear_e4m3_code,
			.scale_code_base = SCALE_CODE_BASE,
			.scale_code_spread = SCALE_CODE_SPREAD
		};
		if (!test_linear_card_matrix(card, &recipes[matrix],
					     &matrices[matrix]))
			return;
	}
	forms.stored = matrices[0];
	forms.values = test_linear_card_work(card, (uint64_t)made->rows *
							   width * VALUE_BYTES);
	for (uint32_t form = 0; form < FORMS; form++) {
		for (uint32_t matrix = 0; matrix < forms.matrix_count; matrix++)
			forms.written[form][matrix] = test_linear_card_work(
				card, (uint64_t)made->rows *
					      forms.outputs[matrix] *
					      VALUE_BYTES);
		if (made->rows == WIDE_ROWS)
			forms.partials[form] = test_linear_card_work(
				card, (uint64_t)made->splits * made->rows *
					      made->output_size * FLOAT_BYTES);
		trunk_launches(made, kernels[form], matrices, form, &forms);
	}
	if (!rows_put(card, forms.values, made->rows, width, ROW_STREAM))
		return;
	forms_held(card, made->fixed, &forms);
}

/* The grouped cases at a step's rows */
static void grouped_step_run(struct test_linear_card *card,
			     const struct grouped_step *step)
{
	for (uint32_t index = 0; index < COUNT_OF(grouped_cases); index++) {
		struct trunk_case made = grouped_cases[index];
		char general[NAME_BYTES], fixed[NAME_BYTES];
		(void)snprintf(general, sizeof(general), "%s%s",
			       TRUNK_MMA_SIXTEEN_STEM, made.general);
		(void)snprintf(fixed, sizeof(fixed), "%s%s", step->stem,
			       made.fixed);
		made.general = general;
		made.fixed = fixed;
		made.rows = step->rows;
		trunk_case_run(card, &made);
	}
}

/* A dense product of the hidden rows, its general launch a block an output and 8 rows */
static void dense_case_run(struct test_linear_card *card,
			   const struct dense_linear_kernels *kernels,
			   const struct dense_case *made)
{
	const uint64_t row_bytes = (uint64_t)DS41F_HIDDEN * VALUE_BYTES;
	const uint64_t output_bytes =
		(uint64_t)made->rows * made->output_size * FLOAT_BYTES;
	struct forms forms = { .launch_count = 1u,
			       .matrix_count = 1u,
			       .rows = made->rows,
			       .value_bytes = FLOAT_BYTES,
			       .input_size = DS41F_HIDDEN,
			       .outputs = { made->output_size, 0 } };
	uint32_t fixed;
	if (!kernel_of(card, DS41F_MODULE_DENSE_LINEAR, made->fixed,
		       DENSE_ARGUMENT_BYTES, &fixed))
		return;
	test_linear_context("card %" PRIu32 ", a dense product of %" PRIu32
			    " outputs, %" PRIu32 " rows",
			    card->card_index, made->output_size, made->rows);
	test_linear_card_clear(card);
	forms.stored =
		test_linear_card_weights(card, made->output_size * row_bytes);
	forms.values = test_linear_card_work(card, made->rows * row_bytes);
	unsigned char *const stored =
		test_linear_card_writable(card, forms.stored);
	if (stored == NULL ||
	    !rows_put(card, forms.values, made->rows, DS41F_HIDDEN, ROW_STREAM))
		return;
	for (uint32_t output = 0; output < made->output_size; output++) {
		static uint16_t weights[DS41F_HIDDEN];
		test_linear_values(weights, DS41F_HIDDEN,
				   MATRIX_STREAM + output,
				   TEST_LINEAR_VALUES_PLAIN);
		memcpy(stored + output * row_bytes, weights, row_bytes);
	}
	for (uint32_t form = 0; form < FORMS; form++) {
		forms.written[form][0] =
			test_linear_card_work(card, output_bytes);
		const struct dense_linear_description description = {
			.weights = forms.stored,
			.rows = forms.values,
			.output = forms.written[form][0],
			.step = { 0, 0 },
			.output_size = made->output_size,
			.input_size = DS41F_HIDDEN,
			.row_count = made->rows,
			.weight_type = DENSE_BFLOAT16,
			.output_type = DENSE_FLOAT32,
			.output_scale = made->output_scale
		};
		const struct kernel_launch *const launch =
			&forms.launches[form][0];
		if (!test_linear_expect_status(
			    dense_linear_prepare(
				    &description, card->arena_byte_count,
				    kernels, &forms.launches[form][0]),
			    STATUS_OK, "the product is prepared") ||
		    !test_linear_expect(
			    launch->grid[0] == made->output_size &&
				    launch->grid[1] == (made->rows + THIN_ROWS -
							1u) / THIN_ROWS &&
				    launch->block[0] == DENSE_THREADS_VALUE,
			    "a block an output and 8 rows"))
			return;
	}
	forms.launches[FIXED_FORM][0].kernel = fixed;
	forms_held(card, made->fixed, &forms);
}

/* Rows of a product as their codes, exponents and operands: plain ones and, every second, the quantizer's edges */
static bool
quantized_rows_put(struct test_linear_card *card,
		   const struct linear_trunk_quantized_description *description,
		   uint32_t width)
{
	static uint16_t row_values[MOST_INPUTS];
	static uint8_t codes[MOST_INPUTS], exponents[MOST_INPUTS];
	bool is_put = test_linear_card_has_room(card);
	for (uint32_t row = 0; is_put && row < description->row_count; row++) {
		test_linear_values(row_values, width, ROW_STREAM + row,
				   (row & 1u) == 0 ? TEST_LINEAR_VALUES_PLAIN :
						     TEST_LINEAR_VALUES_EDGES);
		is_put = test_linear_expect_status(
				 test_linear_quantize(row_values, width, codes,
						      exponents),
				 STATUS_OK,
				 "the reference quantizes the row") &&
			 test_linear_card_put_codes(
				 card, description->codes,
				 linear_codes_byte_count(row, width), codes,
				 width) &&
			 test_linear_card_put(
				 card, description->exponents,
				 linear_exponents_byte_count(row, width),
				 exponents,
				 linear_exponents_byte_count(1, width)) &&
			 test_linear_card_put_operands(
				 card, description->operands,
				 linear_values_byte_count(row, width), codes,
				 exponents, width);
	}
	return is_put;
}

/* The general launch of a case into its outputs, the fixed form's too until its kernel and, of the draft, its blocks
 * take the place of that one's */
static bool
quantized_launch(struct test_linear_card *card,
		 const struct relaxed_linear_kernels *relaxed,
		 const struct quantized_case *made,
		 const struct linear_trunk_quantized_description *description,
		 struct kernel_launch *launch)
{
	const struct relaxed_trunk_quantized_description ordered = {
		.matrices = { description->matrices[0],
			      description->matrices[1] },
		.operands = description->operands,
		.outputs = { description->outputs[0], description->outputs[1] },
		.matrix_count = description->matrix_count,
		.row_count = description->row_count,
		.k_split_count = 1u,
		.is_ordered = 1u
	};
	uint32_t launch_count = 1;
	return test_linear_expect_status(
		       made->is_draft ?
			       relaxed_trunk_quantized_prepare(
				       &ordered, card->arena_byte_count,
				       relaxed, launch, &launch_count) :
			       linear_trunk_quantized_prepare(
				       description, card->arena_byte_count,
				       &card->kernels, launch),
		       STATUS_OK, "the product is prepared") &&
	       test_linear_expect(
		       launch_count == 1u &&
			       (made->is_draft ?
					launch->kernel ==
						relaxed->ordered_wide_quantized
							[RELAXED_TILE_SMALL] :
					launch->block[0] ==
						made->slices *
							LINEAR_THREADS_PER_WARP),
		       "the general form of the shape");
}

/* A product of quantized rows, of one matrix or of two */
static void quantized_case_run(struct test_linear_card *card,
			       const struct relaxed_linear_kernels *relaxed,
			       const struct quantized_case *made)
{
	struct test_linear_matrix_recipe recipes[MOST_MATRICES];
	struct forms forms = {
		.launch_count = 1u,
		.matrix_count = made->output_size[1] != 0 ? MOST_MATRICES : 1u,
		.rows = made->rows,
		.value_bytes = VALUE_BYTES,
		.input_size = made->input_size,
		.outputs = { made->output_size[0], made->output_size[1] },
		.recipe = &recipes[0]
	};
	struct linear_trunk_quantized_description description = {
		.matrix_count = forms.matrix_count, .row_count = made->rows
	};
	struct kernel_launch *const launch = &forms.launches[FIXED_FORM][0];
	uint32_t fixed;
	if (!kernel_of(card,
		       made->is_draft ? DS41F_MODULE_TRUNK_RELAXED :
					KERNEL_FILE_TRUNK_LINEAR,
		       made->fixed,
		       made->is_draft ? TRUNK_RELAXED_QUANTIZED_ARGUMENT_BYTES :
					TRUNK_LINEAR_QUANTIZED_ARGUMENT_BYTES,
		       &fixed))
		return;
	test_linear_context("card %" PRIu32 ", %s, %" PRIu32 " rows",
			    card->card_index, made->fixed, made->rows);
	test_linear_card_clear(card);
	for (uint32_t matrix = 0; matrix < forms.matrix_count; matrix++) {
		recipes[matrix] = (struct test_linear_matrix_recipe){
			.format = WEIGHT_FORMAT_E4M3_SCALED,
			.shape = { forms.outputs[matrix], made->input_size,
				   WEIGHT_BITS, 0 },
			.stream = MATRIX_STREAM + matrix,
			.code = test_linear_e4m3_code,
			.scale_code_base = SCALE_CODE_BASE,
			.scale_code_spread = SCALE_CODE_SPREAD
		};
		description.matrices[matrix] = (struct linear_matrix){
			.shape = recipes[matrix].shape,
			.weight_format = WEIGHT_FORMAT_E4M3_SCALED,
			.slice_count = made->slices
		};
		if (!test_linear_card_matrix(
			    card, &recipes[matrix],
			    &description.matrices[matrix].stored))
			return;
	}
	forms.stored = description.matrices[0].stored;
	description.codes = test_linear_card_work(
		card, linear_codes_byte_count(made->rows, made->input_size));
	description.exponents = test_linear_card_work(
		card,
		linear_exponents_byte_count(made->rows, made->input_size));
	description.operands = test_linear_card_work(
		card, linear_values_byte_count(made->rows, made->input_size));
	forms.values = description.operands;
	for (uint32_t form = 0; form < FORMS; form++) {
		for (uint32_t matrix = 0; matrix < forms.matrix_count;
		     matrix++) {
			forms.written[form][matrix] = test_linear_card_work(
				card,
				linear_values_byte_count(
					made->rows, forms.outputs[matrix]));
			description.outputs[matrix] =
				forms.written[form][matrix];
		}
		if (!quantized_launch(card, relaxed, made, &description,
				      &forms.launches[form][0]))
			return;
	}
	if (!quantized_rows_put(card, &description, made->input_size))
		return;
	launch->kernel = fixed;
	if (made->is_draft) {
		/* the general grid: tiles of rows, then blocks of outputs */
		launch->grid[0] = launch->grid[1] * RELAXED_WIDE_OUTPUTS /
				  TRUNK_MMA_TILE_OUTPUTS;
		launch->grid[1] = (made->rows + THIN_ROWS - 1u) / THIN_ROWS;
		launch->block[0] = DS41F_DRAFT_TILE_THREADS;
		launch->dynamic_shared_byte_count =
			DS41F_DRAFT_TILE_SHARED_BYTES;
	}
	forms_held(card, made->fixed, &forms);
}

static void card_run(struct test_linear_card *card)
{
	struct dense_linear_kernels dense;
	struct relaxed_linear_kernels relaxed;
	for (uint32_t index = 0; index < COUNT_OF(trunk_cases); index++)
		trunk_case_run(card, &trunk_cases[index]);
	for (uint32_t index = 0; index < COUNT_OF(grouped_steps); index++)
		grouped_step_run(card, &grouped_steps[index]);
	test_linear_context("card %" PRIu32, card->card_index);
	if (test_linear_expect_status(relaxed_linear_kernels_prepare(
					      &backend_cuda_value, card->card,
					      DS41F_MODULE_TRUNK_RELAXED,
					      card->arithmetic_class, &relaxed),
				      STATUS_OK,
				      "the relaxed kernels are prepared"))
		for (uint32_t index = 0; index < COUNT_OF(quantized_cases);
		     index++)
			quantized_case_run(card, &relaxed,
					   &quantized_cases[index]);
	test_linear_context("card %" PRIu32, card->card_index);
	if (test_linear_expect_status(
		    dense_linear_kernels_prepare(
			    &backend_cuda_value, card->card,
			    DS41F_MODULE_DENSE_LINEAR, &dense),
		    STATUS_OK, "the dense kernels are prepared") &&
	    test_linear_expect_status(dense_linear_wide_kernels_prepare(
					      &backend_cuda_value, card->card,
					      DS41F_MODULE_DENSE_LINEAR,
					      card->arithmetic_class, &dense),
				      STATUS_OK,
				      "the wide dense kernels are prepared"))
		for (uint32_t index = 0; index < COUNT_OF(dense_cases); index++)
			dense_case_run(card, &dense, &dense_cases[index]);
}

int main(void)
{
	uint32_t card_count = 0, run_count = 0;
	if (!test_linear_expect_status(
		    backend_cuda_value.card_count(&card_count), STATUS_OK,
		    "the cards are counted"))
		return EXIT_FAILURE;
	for (uint32_t index = 0; index < card_count; index++) {
		static struct test_linear_card card;
		if (!test_linear_card_open(&card, index, WORK_CAPACITY,
					   WEIGHTS_CAPACITY))
			continue;
		if (card.arithmetic_class == ARITHMETIC_CLASS_SM_80) {
			card_run(&card);
			(void)printf("card %" PRIu32 " digest %016" PRIx64 "\n",
				     index, card.digest);
			run_count++;
		}
		test_linear_card_close(&card);
	}
	(void)printf("ds41f_step_shell_card_test: %" PRIu32
		     " cards of class 80, %d failures\n",
		     run_count, test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
