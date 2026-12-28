/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_program_step_shell.c: --step_shell_kernels, the kernels of fixed shapes of a decode step's launches outside
 * the routed experts, on class 80: a tensor-parallel BATCH program's of 8 rows, of 12, 16 or 24, or of any more than
 * 8, its draft's of more than 8, and a pipeline program's of 8.
 *
 * Each stands for a general form: the same record, instructions and order of additions, so the same bytes, and the
 * same grid but for the draft's, whose blocks are smaller. The builder prepares the general launch first; a function
 * here then puts its kernel in that launch, where the step, the shape and the card take it. Where one of them does
 * not, or a card has no such kernel, the launch stays as it is.
 */
#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/bf16_linear/dense_linear.h"
#include "engine/library/bf16_linear/trunk_mma_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_core.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_output_records.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"

#include <stdint.h>
#include <string.h>

#include "ds41f_builder.h"
#include "ds41f_program_internal.h"

#define STEP_SHELL_WIDE_ROWS ((uint32_t)TRUNK_MMA_RUN_ROWS)
#define FEW_SPLITS 4u /* or 16 */
#define FEW_SPLITS_WARPS 8u /* of a thin product's block; else one a split */
#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))

/* The kernels, in the order of their enum */
struct shell_kernel {
	const char *file, *name;
	uint32_t argument_bytes;
};
#define THIN_RUN(stem, form)                \
	{ TRUNK_MMA_KERNEL_FILE, stem form, \
	  TRUNK_LINEAR_BFLOAT16_ARGUMENT_BYTES }
#define THIN_PAIR(stem)                                                \
	{ TRUNK_MMA_KERNEL_FILE, stem "r10_s16" TRUNK_MMA_PAIR_SUFFIX, \
	  sizeof(struct trunk_mma_pair_arguments) }
static const struct shell_kernel shell_kernels[DS41F_STEP_SHELL_KERNELS] = {
	{ TRUNK_MMA_KERNEL_FILE, TRUNK_MMA_RUN_STEM "4",
	  TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES },
	{ TRUNK_MMA_KERNEL_FILE, TRUNK_MMA_RUN_STEM "5",
	  TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES },
	{ TRUNK_MMA_KERNEL_FILE, TRUNK_MMA_RUN_STEM "8",
	  TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES },
	{ TRUNK_MMA_KERNEL_FILE, TRUNK_MMA_RUN_STEM "10",
	  TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES },
	{ TRUNK_MMA_KERNEL_FILE, TRUNK_MMA_RUN_STEM "16",
	  TRUNK_RELAXED_BFLOAT16_ARGUMENT_BYTES },
	{ TRUNK_MMA_KERNEL_FILE, TRUNK_MMA_RUN_REDUCE_STEM "4",
	  TRUNK_RELAXED_REDUCE_ARGUMENT_BYTES },
	{ TRUNK_MMA_KERNEL_FILE, TRUNK_MMA_RUN_REDUCE_STEM "16",
	  TRUNK_RELAXED_REDUCE_ARGUMENT_BYTES },
	{ DS41F_MODULE_ATTENTION_CORE, DS41F_KERNEL_ATTENTION_CORE_VALUES_HELD,
	  DS41F_ATTENTION_CORE_ARGUMENT_BYTES },
	THIN_RUN(TRUNK_MMA_THIN_STEM, "r10_s4"),
	THIN_RUN(TRUNK_MMA_THIN_STEM, "r8_s16"),
	THIN_RUN(TRUNK_MMA_THIN_STEM, "r16_s4"),
	THIN_PAIR(TRUNK_MMA_THIN_STEM),
	THIN_RUN(TRUNK_MMA_TWELVE_STEM, "r10_s4"),
	THIN_RUN(TRUNK_MMA_TWELVE_STEM, "r16_s4"),
	THIN_RUN(TRUNK_MMA_TWELVE_STEM, "r8_s16"),
	THIN_RUN(TRUNK_MMA_TWELVE_STEM, "r4_s4"),
	THIN_RUN(TRUNK_MMA_TWELVE_STEM, "r5_s4"),
	THIN_PAIR(TRUNK_MMA_TWELVE_STEM),
	THIN_RUN(TRUNK_MMA_SIXTEEN_STEM, "r10_s4"),
	THIN_RUN(TRUNK_MMA_SIXTEEN_STEM, "r16_s4"),
	THIN_RUN(TRUNK_MMA_SIXTEEN_STEM, "r8_s16"),
	THIN_RUN(TRUNK_MMA_SIXTEEN_STEM, "r4_s4"),
	THIN_RUN(TRUNK_MMA_SIXTEEN_STEM, "r5_s4"),
	THIN_PAIR(TRUNK_MMA_SIXTEEN_STEM),
	{ DS41F_MODULE_DENSE_LINEAR, DS41F_KERNEL_DENSE_HIDDEN,
	  DENSE_ARGUMENT_BYTES },
	{ DS41F_MODULE_DENSE_LINEAR, DS41F_KERNEL_DENSE_HIDDEN_12,
	  DENSE_ARGUMENT_BYTES },
	{ DS41F_MODULE_TRUNK_RELAXED, DS41F_KERNEL_DRAFT_TILE_QKV,
	  TRUNK_RELAXED_QUANTIZED_ARGUMENT_BYTES },
	{ DS41F_MODULE_TRUNK_RELAXED, DS41F_KERNEL_DRAFT_TILE_WO_B,
	  TRUNK_RELAXED_QUANTIZED_ARGUMENT_BYTES },
	{ KERNEL_FILE_TRUNK_LINEAR, KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "16_n5",
	  TRUNK_LINEAR_QUANTIZED_ARGUMENT_BYTES },
	{ KERNEL_FILE_TRUNK_LINEAR, KERNEL_TRUNK_LINEAR_BFLOAT16_STEM "4_n16",
	  TRUNK_LINEAR_BFLOAT16_ARGUMENT_BYTES },
	{ DS41F_MODULE_ATTENTION_OUTPUT,
	  DS41F_KERNEL_ATTENTION_PROJECTION_STEM "4_n32",
	  DS41F_ATTENTION_PROJECTION_ARGUMENT_BYTES },
	{ KERNEL_FILE_TRUNK_LINEAR, KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "8_n10",
	  TRUNK_LINEAR_QUANTIZED_ARGUMENT_BYTES },
	{ KERNEL_FILE_TRUNK_LINEAR, KERNEL_TRUNK_LINEAR_QUANTIZED_STEM "4_n9",
	  TRUNK_LINEAR_QUANTIZED_ARGUMENT_BYTES },
};

/* The shapes that were measured, with the splits their general form takes, and their kernel */
struct shell_product {
	uint32_t input_size, output_size, segments, splits, kernel;
};
static const struct shell_product wide_products[] = {
	{ 5120, 1280, 1, 16, DS41F_STEP_SHELL_RUN_10 }, /* wq_a */
	{ 5120, 512, 1, 16, DS41F_STEP_SHELL_RUN_10 }, /* wkv, gate and up */
	{ 5120, 640, 1, 16, DS41F_STEP_SHELL_RUN_10 }, /* gate and up */
	{ 4096, 2048, 2, 16, DS41F_STEP_SHELL_RUN_8 }, /* wo_a */
	{ 1280, 8192, 1, 4, DS41F_STEP_SHELL_RUN_10 }, /* wq_b */
	{ 1280, 4096, 1, 4, DS41F_STEP_SHELL_RUN_10 }, /* the index queries */
	{ 2048, 5120, 1, 4, DS41F_STEP_SHELL_RUN_16 }, /* wo_b */
	{ 640, 5120, 1, 4, DS41F_STEP_SHELL_RUN_5 }, /* down */
	{ 512, 5120, 1, 4, DS41F_STEP_SHELL_RUN_4 }
};
/* The steps of 8, 12 and 16 rows: a product's kernel in each, or DS41F_STEP_SHELL_KERNELS where its general form
 * stays */
enum thin_step { THIN_EIGHT, THIN_TWELVE, THIN_SIXTEEN, THIN_STEPS };
struct shell_thin_step {
	uint32_t rows, part; /* enum ds41f_step_shell_parts */
};
static const struct shell_thin_step thin_steps[THIN_STEPS] = {
	{ 8, DS41F_STEP_SHELL_EIGHT },
	{ 12, DS41F_STEP_SHELL_TRUNK },
	{ 16, DS41F_STEP_SHELL_TRUNK }
};
struct shell_thin_product {
	uint32_t input_size, output_size, segments, splits;
	uint32_t kernels[THIN_STEPS];
};
static const struct shell_thin_product thin_products[] = {
	{ 1280,
	  8192,
	  1,
	  4, /* wq_b */
	  { DS41F_STEP_SHELL_THIN_WQ_B, DS41F_STEP_SHELL_TWELVE_R10_S4,
	    DS41F_STEP_SHELL_SIXTEEN_R10_S4 } },
	{ 1280,
	  4096,
	  1,
	  4, /* the index queries */
	  { DS41F_STEP_SHELL_KERNELS, DS41F_STEP_SHELL_TWELVE_R10_S4,
	    DS41F_STEP_SHELL_SIXTEEN_R10_S4 } },
	{ 4096,
	  2048,
	  2,
	  16, /* wo_a */
	  { DS41F_STEP_SHELL_THIN_WO_A, DS41F_STEP_SHELL_TWELVE_R8_S16,
	    DS41F_STEP_SHELL_SIXTEEN_R8_S16 } },
	{ 2048,
	  5120,
	  1,
	  4, /* wo_b */
	  { DS41F_STEP_SHELL_THIN_WO_B, DS41F_STEP_SHELL_TWELVE_R16_S4,
	    DS41F_STEP_SHELL_SIXTEEN_R16_S4 } },
	{ 512,
	  5120,
	  1,
	  4, /* down */
	  { DS41F_STEP_SHELL_KERNELS, DS41F_STEP_SHELL_TWELVE_R4_S4,
	    DS41F_STEP_SHELL_SIXTEEN_R4_S4 } },
	{ 640,
	  5120,
	  1,
	  4,
	  { DS41F_STEP_SHELL_KERNELS, DS41F_STEP_SHELL_TWELVE_R5_S4,
	    DS41F_STEP_SHELL_SIXTEEN_R5_S4 } }
};
/* Two products of 5,120 inputs in one launch */
struct shell_pair {
	uint32_t output_size[TRUNK_MMA_PAIR_LAUNCHES];
	uint32_t kernels[THIN_STEPS];
};
static const struct shell_pair pairs[] = {
	{ { 1280, 512 }, /* wq_a and wkv */
	  { DS41F_STEP_SHELL_THIN_PAIR, DS41F_STEP_SHELL_TWELVE_PAIR,
	    DS41F_STEP_SHELL_SIXTEEN_PAIR } },
	{ { 512, 512 }, /* gate and up */
	  { DS41F_STEP_SHELL_KERNELS, DS41F_STEP_SHELL_TWELVE_PAIR,
	    DS41F_STEP_SHELL_SIXTEEN_PAIR } },
	{ { 640, 640 },
	  { DS41F_STEP_SHELL_KERNELS, DS41F_STEP_SHELL_TWELVE_PAIR,
	    DS41F_STEP_SHELL_SIXTEEN_PAIR } }
};
static const uint32_t dense_outputs[] = {
	DS41F_EXPERTS, DS41F_HEAD_DIMS
}; /* the router; the pooled layers' index weights and keys */

/* The draft's quantized products of more than 8 rows, and the most at which a tile a block was the faster form */
struct shell_draft_product {
	uint32_t input_size, output_size[LINEAR_MERGED_MATRICES], most_rows,
		kernel;
};
static const struct shell_draft_product draft_products[] = {
	{ 5120, { 1280, 512 }, 40, DS41F_STEP_SHELL_DRAFT_QKV },
	{ 2048, { 5120, 0 }, 20, DS41F_STEP_SHELL_DRAFT_WO_B }
};

/* A pipeline layer's quantized products of 8 rows, by the slices of their general form */
struct shell_whole_product {
	uint32_t slices, input_size, output_size[LINEAR_MERGED_MATRICES],
		kernel;
};
static const struct shell_whole_product whole_products[] = {
	{ 16, 5120, { 1280, 512 }, DS41F_STEP_SHELL_WHOLE_QKV },
	{ 8, 5120, { 2304, 2304 }, DS41F_STEP_SHELL_WHOLE_GATE_UP },
	{ 4, 2304, { 5120, 0 }, DS41F_STEP_SHELL_WHOLE_DOWN }
};
#define WHOLE_OUTPUT_SLICES 4u /* wo_a's and wo_b's */
#define WHOLE_WO_A_INPUTS 4096u /* of each of its segments */
#define WHOLE_WO_A_OUTPUTS 8192u /* and wo_b's inputs */
#define WHOLE_WO_A_SEGMENTS 8u

/* A step of these programs, a sharded layer's, on a CMP card, with this part of the knob */
static bool step_shell_applies(const struct ds41f_builder *b, uint32_t part)
{
	return (b->plan->step_shell_kernels & part) != 0 &&
	       b->tensor_layer != NULL &&
	       b->made->program.kind == PROGRAM_BATCH &&
	       b->arithmetic_class == ARITHMETIC_CLASS_SM_80;
}

/* The kernel, prepared when first taken, or BACKEND_NO_KERNEL */
static uint32_t shell_kernel_of(struct ds41f_builder *b, uint32_t kernel)
{
	uint32_t *const handle = &b->step_shell_kernels[kernel];
	if (*handle == BACKEND_NO_KERNEL &&
	    b->backend->kernel_prepare(
		    b->cards[b->card], shell_kernels[kernel].file,
		    shell_kernels[kernel].name,
		    shell_kernels[kernel].argument_bytes, handle) != STATUS_OK)
		*handle = BACKEND_NO_KERNEL;
	return *handle;
}

static void shell_kernel_put(struct ds41f_builder *b, uint32_t kernel,
			     struct kernel_launch *launch)
{
	const uint32_t handle = kernel == DS41F_STEP_SHELL_KERNELS ?
					BACKEND_NO_KERNEL :
					shell_kernel_of(b, kernel);
	if (handle != BACKEND_NO_KERNEL)
		launch->kernel = handle;
}

/* The entry of thin_steps of the step, or THIN_STEPS */
static uint32_t thin_step_of(const struct ds41f_builder *b)
{
	uint32_t step = 0;
	while (step < THIN_STEPS &&
	       (thin_steps[step].rows != b->rows ||
		!step_shell_applies(b, thin_steps[step].part)))
		step++;
	return step;
}

/* The instance of a product kernel by its slices, powers of two in LINEAR_EVERY_SLICE_COUNT's order */
static uint32_t instance_of(uint32_t slices)
{
	return (uint32_t)__builtin_ctz(slices);
}

/* The row of products that is this shape at so many splits, or NULL */
static const struct shell_product *
shell_product_of(const struct shell_product *products, size_t count,
		 const struct shell_product *shape)
{
	for (size_t index = 0; index < count; index++)
		if (products[index].input_size == shape->input_size &&
		    products[index].output_size == shape->output_size &&
		    products[index].segments == shape->segments &&
		    products[index].splits == shape->splits)
			return &products[index];
	return NULL;
}

/* A product of the _64 form with its reduce: both or none (the partials are the same either way) */
void ds41f_step_shell_wide_product(struct ds41f_builder *b,
				   struct kernel_launch *product,
				   struct kernel_launch *reduce)
{
	struct trunk_relaxed_bfloat16_arguments record;
	if (!step_shell_applies(b, DS41F_STEP_SHELL_TRUNK) ||
	    b->rows != STEP_SHELL_WIDE_ROWS ||
	    product->kernel != b->trunk_mma_wide_kernel ||
	    product->grid[1] != 1u ||
	    product->argument_byte_count != sizeof(record))
		return;
	memcpy(&record, product->argument, sizeof(record));
	const struct shell_product shape = { record.input_size,
					     record.output_size,
					     record.segment_count,
					     record.k_split_count, 0 };
	const struct shell_product *const known = shell_product_of(
		wide_products, COUNT_OF(wide_products), &shape);
	if (known == NULL)
		return;
	shell_kernel_put(b, known->kernel, product);
	shell_kernel_put(b,
			 known->splits == FEW_SPLITS ?
				 DS41F_STEP_SHELL_REDUCE_4 :
				 DS41F_STEP_SHELL_REDUCE_16,
			 reduce);
}

/* A product of a 1-8-row or a grouped form of one tile a group of `splits` warps, whose launch is filled */
void ds41f_step_shell_thin_product(struct ds41f_builder *b,
				   struct kernel_launch *launch,
				   uint32_t splits)
{
	const uint32_t step = thin_step_of(b);
	struct trunk_linear_bfloat16_arguments record;
	if (step == THIN_STEPS || launch->grid[1] != 1u ||
	    launch->block[0] !=
		    (splits == FEW_SPLITS ? FEW_SPLITS_WARPS : splits) *
			    LINEAR_THREADS_PER_WARP ||
	    launch->argument_byte_count != sizeof(record))
		return;
	memcpy(&record, launch->argument, sizeof(record));
	for (size_t index = 0; index < COUNT_OF(thin_products); index++) {
		const struct shell_thin_product *const product =
			&thin_products[index];
		if (record.row_count == b->rows &&
		    record.input_size == product->input_size &&
		    record.output_size == product->output_size &&
		    record.segment_count == product->segments &&
		    splits == product->splits)
			shell_kernel_put(b, product->kernels[step], launch);
	}
}

/* The pair form over two products of a layer, whose launch is filled */
void ds41f_step_shell_pair(struct ds41f_builder *b,
			   struct kernel_launch *launch)
{
	const uint32_t step = thin_step_of(b);
	struct trunk_mma_pair_arguments pair;
	if (step == THIN_STEPS || launch->grid[1] != 1u ||
	    launch->argument_byte_count != sizeof(pair))
		return;
	memcpy(&pair, launch->argument, sizeof(pair));
	const struct trunk_linear_bfloat16_arguments *const records[] = {
		&pair.first, &pair.second
	};
	for (uint32_t index = 0; index < TRUNK_MMA_PAIR_LAUNCHES; index++)
		if (records[index]->row_count != b->rows ||
		    records[index]->input_size != DS41F_HIDDEN ||
		    records[index]->segment_count != 1u)
			return;
	for (size_t index = 0; index < COUNT_OF(pairs); index++)
		if (pairs[index].output_size[0] == pair.first.output_size &&
		    pairs[index].output_size[1] == pair.second.output_size)
			shell_kernel_put(b, pairs[index].kernels[step], launch);
}

/* The attention core's values with the scores held */
void ds41f_step_shell_core(
	struct ds41f_builder *b,
	const struct ds41f_attention_core_description *description,
	struct kernel_launch *launches, uint32_t launch_count)
{
	if (b->rows < LINEAR_MAXIMUM_ROWS ||
	    !step_shell_applies(b, b->rows == LINEAR_MAXIMUM_ROWS ?
					   DS41F_STEP_SHELL_EIGHT :
					   DS41F_STEP_SHELL_VALUES))
		return;
	(void)ds41f_attention_core_scores_hold(
		description, shell_kernel_of(b, DS41F_STEP_SHELL_VALUES_HELD),
		launches, launch_count);
}

/* The kernel of a dense product of so many hidden rows, or DS41F_STEP_SHELL_KERNELS */
static uint32_t dense_kernel_of(uint32_t rows)
{
	return rows == STEP_SHELL_WIDE_ROWS ||
			       rows == thin_steps[THIN_SIXTEEN].rows ?
		       DS41F_STEP_SHELL_DENSE_HIDDEN :
	       rows == thin_steps[THIN_TWELVE].rows ?
		       DS41F_STEP_SHELL_DENSE_HIDDEN_12 :
		       DS41F_STEP_SHELL_KERNELS;
}

/* A dense product of the hidden rows in blocks of one output */
void ds41f_step_shell_dense(struct ds41f_builder *b,
			    const struct dense_linear_description *description,
			    struct kernel_launch *launch)
{
	const uint32_t kernel = dense_kernel_of(b->rows);
	if (!step_shell_applies(b, DS41F_STEP_SHELL_DENSE) ||
	    kernel == DS41F_STEP_SHELL_KERNELS ||
	    description->weight_type != DENSE_BFLOAT16 ||
	    description->output_type != DENSE_FLOAT32 ||
	    description->flags != 0 ||
	    description->input_size != DS41F_HIDDEN ||
	    launch->grid[0] != description->output_size ||
	    launch->grid[1] != (b->rows + LINEAR_MAXIMUM_ROWS - 1u) /
				       LINEAR_MAXIMUM_ROWS ||
	    launch->block[0] != DENSE_THREADS_VALUE)
		return;
	for (size_t index = 0; index < COUNT_OF(dense_outputs); index++)
		if (dense_outputs[index] == description->output_size)
			shell_kernel_put(b, kernel, launch);
}

/* A quantized product of the draft at more than 8 rows: blocks of one tile of outputs and 8 rows in place of the
 * ordered form's of 128 outputs and 64 rows, most of which are empty */
void ds41f_step_shell_draft(struct ds41f_builder *b,
			    struct kernel_launch *launch)
{
	struct trunk_relaxed_quantized_arguments record;
	if (!step_shell_applies(b, DS41F_STEP_SHELL_DRAFT) ||
	    launch->kernel !=
		    b->relaxed.ordered_wide_quantized[RELAXED_TILE_SMALL] ||
	    launch->argument_byte_count != sizeof(record))
		return;
	memcpy(&record, launch->argument, sizeof(record));
	for (size_t index = 0; index < COUNT_OF(draft_products); index++) {
		const struct shell_draft_product *const product =
			&draft_products[index];
		if (record.row_count > product->most_rows ||
		    record.k_split_count != 1u || record.cone_layer != 0 ||
		    record.input_size != product->input_size ||
		    record.output_size[0] != product->output_size[0] ||
		    record.output_size[1] != product->output_size[1])
			continue;
		const uint32_t kernel = shell_kernel_of(b, product->kernel),
			       branch = launch->branch;
		if (kernel == BACKEND_NO_KERNEL)
			continue;
		prepare_launch_fill(
			launch, kernel,
			(record.output_size[0] + record.output_size[1]) /
				TRUNK_MMA_TILE_OUTPUTS,
			(record.row_count + LINEAR_MAXIMUM_ROWS - 1u) /
				LINEAR_MAXIMUM_ROWS,
			DS41F_DRAFT_TILE_THREADS, DS41F_DRAFT_TILE_SHARED_BYTES,
			&record, sizeof(record));
		launch->branch = branch;
	}
}

/* The kernel of fixed shape of a pipeline layer's quantized launch, or DS41F_STEP_SHELL_KERNELS */
static uint32_t whole_product_of(const struct ds41f_builder *b,
				 const struct kernel_launch *launch)
{
	struct trunk_linear_quantized_arguments record;
	if (launch->argument_byte_count != sizeof(record))
		return DS41F_STEP_SHELL_KERNELS;
	memcpy(&record, launch->argument, sizeof(record));
	for (size_t index = 0; index < COUNT_OF(whole_products); index++) {
		const struct shell_whole_product *const product =
			&whole_products[index];
		if (launch->kernel ==
			    b->linear.trunk_linear_quantized[instance_of(
				    product->slices)] &&
		    record.row_count == LINEAR_MAXIMUM_ROWS &&
		    record.input_size == product->input_size &&
		    record.output_size[0] == product->output_size[0] &&
		    record.output_size[1] == product->output_size[1])
			return product->kernel;
	}
	return DS41F_STEP_SHELL_KERNELS;
}

/* The same of its two output launches: wo_a over the heads' bfloat16 rows, wo_b with the site's post */
static uint32_t whole_output_of(const struct ds41f_builder *b,
				const struct kernel_launch *launch)
{
	const uint32_t instance = instance_of(WHOLE_OUTPUT_SLICES);
	struct trunk_linear_bfloat16_arguments groups;
	struct ds41f_attention_projection_arguments projection;
	if (launch->kernel == b->linear.trunk_linear_bfloat16[instance] &&
	    launch->argument_byte_count == sizeof(groups)) {
		memcpy(&groups, launch->argument, sizeof(groups));
		if (groups.row_count == LINEAR_MAXIMUM_ROWS &&
		    groups.input_size == WHOLE_WO_A_INPUTS &&
		    groups.output_size == WHOLE_WO_A_OUTPUTS &&
		    groups.segment_count == WHOLE_WO_A_SEGMENTS)
			return DS41F_STEP_SHELL_WHOLE_WO_A;
	}
	if (launch->kernel == b->output.projection[instance] &&
	    launch->argument_byte_count == sizeof(projection)) {
		memcpy(&projection, launch->argument, sizeof(projection));
		if (projection.row_count == LINEAR_MAXIMUM_ROWS &&
		    projection.input_size == WHOLE_WO_A_OUTPUTS &&
		    projection.output_size == DS41F_HIDDEN)
			return DS41F_STEP_SHELL_WHOLE_WO_B;
	}
	return DS41F_STEP_SHELL_KERNELS;
}

/* The products of a pipeline's decoder layer in a program of 8 rows */
void ds41f_step_shell_pipeline(struct ds41f_builder *b, uint32_t first)
{
	if ((b->plan->step_shell_kernels & DS41F_STEP_SHELL_PIPELINE) == 0 ||
	    b->tensor_layer != NULL || b->program_rows != LINEAR_MAXIMUM_ROWS ||
	    b->arithmetic_class != ARITHMETIC_CLASS_SM_80)
		return;
	for (uint32_t index = first;
	     index < b->made->cards[b->card].launch_count; index++) {
		struct kernel_launch *const launch =
			&b->launches[b->card][index];
		const uint32_t product = whole_product_of(b, launch),
			       kernel = product != DS41F_STEP_SHELL_KERNELS ?
						product :
						whole_output_of(b, launch);
		if (kernel != DS41F_STEP_SHELL_KERNELS)
			shell_kernel_put(b, kernel, launch);
	}
}

/* The index scans of a step of more than 8 rows, a slab of at most 8 at a time: a grid of the pool's capacity, most of
 * whose blocks end at once, by one of STEP_SHELL_INDEX_SEGMENTS segments at most (a tile of keys has one block at any
 * grid) */
bool ds41f_step_shell_scan(const struct ds41f_builder *b)
{
	return step_shell_applies(b, DS41F_STEP_SHELL_SCANS) &&
	       b->program_rows > LINEAR_MAXIMUM_ROWS &&
	       b->rows <= LINEAR_MAXIMUM_ROWS;
}
