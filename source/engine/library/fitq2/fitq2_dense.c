/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_dense.c: the launches of a dense FITQ 2.0 matrix (fitq2_dense.h). */
#include "fitq2_dense.h"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>

#include "common/refusal.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/fitq2/fitq2_dense_fast_records.h"
#include "engine/library/fitq2/fitq2_dense_plans.h"
#include "engine/library/fitq2/fitq2_math.h"
#include "engine/library/prepare_checks.h"

#define MODULE "kernel_fitq2_dense"
#define FAST_MODULE "kernel_fitq2_dense_fast"
#define PLAIN8_CENTRE_X2 256u
#define HALF_BYTES 2u
/* the kernels' own numbers (kernel_fitq2_dense.cu) */
#define OPERAND_THREADS 256u
#define PRODUCT_THREADS 256u
#define PRODUCT_ROWS 4u
/* the plans */
#define FORMS 4u /* 1, 2, 4 and 8 groups */
#define TALLEST_GROUPS FITQ2_DENSE_ROWS_64
#define PARTED_GROUPS \
	FITQ2_DENSE_ROWS_32 /* the most of a run whose parts meet */

/* The fast products of a code, by the exponent of their groups */
#define FAST_NAMES(name, code)                      \
	[code] = { "fitq2_dense_" #name "_rows_8",  \
		   "fitq2_dense_" #name "_rows_16", \
		   "fitq2_dense_" #name "_rows_32", \
		   "fitq2_dense_" #name "_rows_64" },
static const char *const fast_names[FITQ2_CODES + 1u][FORMS] = {
	FITQ2_DENSE_LOW_CODES(FAST_NAMES) FITQ2_DENSE_HIGH_CODES(FAST_NAMES)
};

/* Whole runs of 32 or 64 rows from so many rows on: the PRO's, and with 64 a CMP's, which come in whole windows of
 * them; and a CMP's sorted ones and the operands with a matrix's cells (kernel_fitq2_dense_whole.cuh) */
#define FULL_FORMS 2u
#define PRO_FULL_ROWS 64u
#define CMP_FULL_ROWS (FITQ2_TWICE * FITQ2_DENSE_WINDOW)
#define SORTED_INPUTS 4096u /* the least a tile of which is worth the order */
#define CELL_ROWS 1024u /* the least that pay for a matrix's cells */
#define FULL_NAMES(name, code)                           \
	[code] = { "fitq2_dense_" #name "_full_rows_32", \
		   "fitq2_dense_" #name "_full_rows_64" },
static const char *const full_names[FITQ2_CODES + 1u][FULL_FORMS] = {
	FITQ2_DENSE_HIGH_CODES(FULL_NAMES)
};
#define SORTED_NAME(name, code) \
	[code] = ("fitq2_dense_" #name "_sorted_rows_64"),
static const char *const sorted_names[FITQ2_CODES + 1u] = {
	FITQ2_DENSE_WIDE_CODES(SORTED_NAME)
};
#define CELL_NAME(name, code) [code] = ("fitq2_dense_operands_" #name "_cells"),
static const char *const cell_names[FITQ2_CODES + 1u] = {
	FITQ2_DENSE_CELL_CODES(CELL_NAME)
};

static uint32_t rounded_up(uint32_t count, uint32_t by)
{
	return (count + by - 1u) / by;
}

/* The next larger part, where the sums of so many parts have no room */
static uint32_t twice_at_most(uint32_t part_blocks, uint32_t most)
{
	return part_blocks > most / FITQ2_TWICE ? most :
						  part_blocks * FITQ2_TWICE;
}

/* The bytes of a matrix alone: its own input signs may lie in its range behind them, a range of theirs */
static struct linear_range matrix_alone(const struct linear_range *matrix,
					uint64_t byte_count)
{
	return (struct linear_range){ matrix->byte_offset,
				      matrix->byte_count < byte_count ?
					      matrix->byte_count :
					      byte_count };
}

static bool shape_is_known(uint32_t code, uint32_t inputs, uint32_t outputs)
{
	return code <= FITQ2_CODES && inputs != 0 && outputs != 0 &&
	       inputs % FITQ2_DENSE_BLOCK == 0 &&
	       outputs % FITQ2_DENSE_BLOCK == 0 &&
	       inputs <= FITQ2_DENSE_MOST_INPUTS;
}

static uint64_t tiles_byte_count(uint32_t code, uint32_t inputs,
				 uint32_t outputs)
{
	return exl3_tiles_bytes(inputs, outputs,
				exl3_tile_words(EXL3_CODEBOOK_FITQ2,
						code + 1u));
}

uint64_t fitq2_dense_matrix_byte_count(uint32_t code, uint32_t inputs,
				       uint32_t outputs, uint32_t flags)
{
	return shape_is_known(code, inputs, outputs) ?
		       tiles_byte_count(code, inputs, outputs) +
			       (uint64_t)outputs *
				       (sizeof(float) +
					((flags & FITQ2_DENSE_UNROTATED) != 0 ?
						 0u :
						 HALF_BYTES)) :
		       0u;
}

uint64_t fitq2_dense_workspace_byte_count(uint32_t rows, uint32_t segment_count,
					  uint32_t inputs)
{
	return fitq2_dense_workspace_bytes((uint64_t)rows * segment_count,
					   inputs);
}

static bool floor_is_valid(float floor)
{
	return floor == 0.0f ||
	       (isnormal(floor) && floor > 0.0f &&
		(fitq2_bits_of(floor) & FITQ2_FRACTION_FIELD) == 0);
}

/* The description's counts and ranges, or false behind an error line */
static bool description_is_valid(const char *what,
				 const struct fitq2_dense_description *given,
				 uint64_t arena_byte_count)
{
	const uint32_t segments = given->segment_count;
	if (!shape_is_known(given->code, given->inputs, given->outputs) ||
	    segments == 0 || given->outputs % segments != 0 ||
	    given->outputs / segments % FITQ2_DENSE_BLOCK != 0 ||
	    given->row_count == 0 || given->row_count > FITQ2_DENSE_MOST_ROWS ||
	    (given->flags & ~FITQ2_DENSE_EVERY_FLAG) != 0 ||
	    !floor_is_valid(given->step_floor)) {
		REFUSED("%s: code %" PRIu32 ", %" PRIu32 " outputs by %" PRIu32
			" inputs in %" PRIu32 " segments, %" PRIu32
			" rows, flags %" PRIx32 ", least step %g",
			what, given->code, given->outputs, given->inputs,
			segments, given->row_count, given->flags,
			(double)given->step_floor);
		return false;
	}
	const uint64_t rows = given->row_count,
		       matrix_bytes = fitq2_dense_matrix_byte_count(
			       given->code, given->inputs, given->outputs,
			       given->flags);
	const struct linear_range matrix =
		matrix_alone(&given->matrix, matrix_bytes);
	const struct checked_range ranges[] = {
		{ "the matrix", &matrix, matrix_bytes, false },
		{ "its input signs", &given->input_signs,
		  (uint64_t)given->inputs * HALF_BYTES, false },
		{ "the rows", &given->values,
		  rows * segments * given->inputs * HALF_BYTES, false },
		{ "the workspace", &given->workspace,
		  fitq2_dense_workspace_byte_count(given->row_count, segments,
						   given->inputs),
		  false },
		{ "the output", &given->output,
		  rows * given->outputs *
			  ((given->flags & FITQ2_DENSE_FLOAT32) != 0 ?
				   sizeof(float) :
				   HALF_BYTES),
		  false }
	};
	return prepare_ranges_are_valid(what, ranges,
					sizeof(ranges) / sizeof(ranges[0]),
					arena_byte_count);
}

bool fitq2_dense_plan_fits(const struct fitq2_dense_description *description,
			   struct fitq2_dense_plan plan)
{
	const uint32_t blocks = description->inputs / FITQ2_DENSE_BLOCK,
		       run = plan.groups * FITQ2_DENSE_GROUP_ROWS;
	const bool is_low = description->code < FITQ2_DENSE_LEAST_HIGH;
	if (plan.groups == 0)
		return true;
	if ((plan.groups & (plan.groups - 1u)) != 0 ||
	    plan.groups > TALLEST_GROUPS ||
	    description->inputs > FITQ2_DENSE_FAST_INPUTS ||
	    (is_low && (plan.groups == 1u || plan.groups == TALLEST_GROUPS)) ||
	    plan.part_blocks == 0 || plan.part_blocks > blocks)
		return false;
	const uint64_t parts = rounded_up(blocks, plan.part_blocks),
		       tiles = (uint64_t)rounded_up(description->row_count,
						    run) *
			       (description->outputs / FITQ2_DENSE_BLOCK);
	return parts == 1u ||
	       (plan.groups <= PARTED_GROUPS &&
		fitq2_dense_workspace_byte_count(description->row_count,
						 description->segment_count,
						 description->inputs) +
				fitq2_dense_counter_bytes(tiles) +
				tiles * parts * run * FITQ2_DENSE_BLOCK *
					sizeof(int64_t) <=
			description->workspace.byte_count);
}

struct fitq2_dense_plan
fitq2_dense_plan_of(const struct fitq2_dense_description *description)
{
	const uint32_t blocks = description->inputs / FITQ2_DENSE_BLOCK;
	const struct fitq2_dense_plan plain = { 0, 0 };
	if (description->is_plain)
		return plain;
	struct fitq2_dense_plan plan = fitq2_dense_measured_plan(description);
	while (plan.part_blocks < blocks &&
	       !fitq2_dense_plan_fits(description, plan))
		plan.part_blocks = twice_at_most(plan.part_blocks, blocks);
	return fitq2_dense_plan_fits(description, plan) ? plan : plain;
}

/* What a plan's two launches are, but for their grid's runs and parts */
struct dense_form {
	const char *operands, *products;
	uint32_t operand_threads, cells;
	bool is_sorted;
};
static struct dense_form
form_of(const struct fitq2_dense_description *description,
	struct fitq2_dense_plan plan)
{
	const uint32_t rows = description->row_count, code = description->code;
	struct dense_form form = { "fitq2_dense_operands",
				   "fitq2_dense_products", OPERAND_THREADS, 0,
				   false };
	if (plan.groups == 0)
		return form;
	form.products = fast_names[code][__builtin_ctz(plan.groups)];
	if (rows <= FITQ2_DENSE_GROUP_ROWS) {
		const bool is_narrow = description->inputs <=
				       FITQ2_DENSE_SHORT_INPUTS;
		form.operands = is_narrow ? "fitq2_dense_operands_short" :
					    "fitq2_dense_operands_long";
		form.operand_threads = is_narrow ? FITQ2_DENSE_SHORT_THREADS :
						   FITQ2_DENSE_LONG_THREADS;
		return form;
	}
	const bool is_pro = fitq2_dense_is_pro(description);
	const uint32_t least = is_pro ? PRO_FULL_ROWS : CMP_FULL_ROWS,
		       step = is_pro ? plan.groups * FITQ2_DENSE_GROUP_ROWS :
				       FITQ2_DENSE_WINDOW;
	if (code < FITQ2_DENSE_LEAST_HIGH || rows < least || rows % step != 0 ||
	    plan.groups <
		    (is_pro ? FITQ2_DENSE_ROWS_32 : FITQ2_DENSE_ROWS_64) ||
	    plan.part_blocks != description->inputs / FITQ2_DENSE_BLOCK)
		return form;
	uint32_t read = code; /* the code whose tiles the products read */
	if (!is_pro && cell_names[code] != NULL && rows >= CELL_ROWS &&
	    description->workspace.byte_count >=
		    fitq2_dense_workspace_byte_count(rows,
						     description->segment_count,
						     description->inputs) +
			    (uint64_t)description->inputs *
				    description->outputs) {
		read = FITQ2_CODES;
		form.operands = cell_names[code];
		form.operand_threads = FITQ2_DENSE_THREADS;
		form.cells = description->inputs / FITQ2_DENSE_BLOCK *
			     (description->outputs / FITQ2_DENSE_BLOCK);
	}
	form.is_sorted = !is_pro && sorted_names[read] != NULL &&
			 description->inputs >= SORTED_INPUTS;
	form.products =
		form.is_sorted ?
			sorted_names[read] :
			full_names[read][plan.groups / FITQ2_DENSE_ROWS_64];
	return form;
}

static struct fitq2_dense_record
dense_record_of(const struct fitq2_dense_description *description,
		uint32_t part_blocks, uint32_t counters)
{
	const bool is_rotated = (description->flags & FITQ2_DENSE_UNROTATED) ==
				0;
	const uint64_t tiles = description->matrix.byte_offset,
		       row_scales =
			       tiles + tiles_byte_count(description->code,
							description->inputs,
							description->outputs);
	const struct fitq2_dense_record record = {
		.values_offset = description->values.byte_offset,
		.tiles_offset = tiles,
		.row_scales_offset = row_scales,
		.output_signs_offset =
			is_rotated ? row_scales + description->outputs *
							  sizeof(float) :
				     0u,
		.input_signs_offset = description->input_signs.byte_offset,
		.workspace_offset = description->workspace.byte_offset,
		.output_offset = description->output.byte_offset,
		.inputs = description->inputs,
		.outputs = description->outputs,
		.segment_count = description->segment_count,
		.row_count = description->row_count,
		.code = description->code,
		.centre_x2 =
			description->code == FITQ2_CODES ?
				PLAIN8_CENTRE_X2 :
				(uint32_t)fitq2_code_shape(description->code)
					->centre_x2,
		.flags = description->flags,
		.step_floor = description->step_floor,
		.part_blocks = part_blocks,
		.counter_count = counters
	};
	return record;
}

#define PAIR_MATRICES_DIMENSION 2u /* of the grid */
#define PAIR_NAME(name, code) [code] = "fitq2_dense_" #name "_pair",
static const char *const pair_names[FITQ2_CODES + 1u] = {
	FITQ2_DENSE_HIGH_CODES(PAIR_NAME)
};

_Static_assert(FITQ2_DENSE_PAIR_RECORD_BYTES <= LAUNCH_ARGUMENT_BYTES,
	       "a launch holds the pair's record");

uint64_t fitq2_dense_pair_counter_byte_count(uint32_t outputs)
{
	return (uint64_t)FITQ2_DENSE_PAIR * (outputs / FITQ2_DENSE_BLOCK) *
	       sizeof(uint32_t);
}

/* The sums of one of the pair's matrices, in parts of part_blocks */
static uint64_t pair_sum_byte_count(const struct fitq2_dense_description *gate,
				    uint32_t part_blocks)
{
	const uint32_t parts =
		rounded_up(gate->inputs / FITQ2_DENSE_BLOCK, part_blocks);
	return parts == 1u ? 0u :
			     (uint64_t)gate->outputs * parts *
				     FITQ2_DENSE_GROUP_ROWS * sizeof(int64_t);
}

bool fitq2_dense_pair_fits(const struct fitq2_dense_pair *pair)
{
	const struct fitq2_dense_description *const gate = &pair->gate;
	return !gate->is_plain && gate->code >= FITQ2_DENSE_LEAST_HIGH &&
	       gate->segment_count == 1u && gate->flags == 0 &&
	       gate->row_count <= FITQ2_DENSE_GROUP_ROWS &&
	       gate->inputs <= FITQ2_DENSE_FAST_INPUTS &&
	       gate->step_floor != 0.0f;
}

result_status fitq2_dense_pair_prepare(const struct fitq2_dense_pair *pair,
				       uint32_t part_blocks,
				       uint64_t arena_byte_count,
				       const struct backend_operations *backend,
				       struct device_card *card,
				       struct kernel_launch *launch_out)
{
	static const char what[] = "a FITQ 2.0 gate and up";
	if (!prepare_arguments_are_given(what, pair, backend, launch_out) ||
	    card == NULL || backend->kernel_prepare == NULL ||
	    !description_is_valid(what, &pair->gate, arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct fitq2_dense_description *const gate = &pair->gate;
	if (!fitq2_dense_pair_fits(pair)) {
		REFUSED("%s: code %" PRIu32 ", %" PRIu32 " rows, least step %g",
			what, gate->code, gate->row_count,
			(double)gate->step_floor);
		return STATUS_INVALID_ARGUMENT;
	}
	const uint32_t blocks = gate->inputs / FITQ2_DENSE_BLOCK,
		       columns = gate->outputs / FITQ2_DENSE_BLOCK;
	uint32_t part = part_blocks != 0 ? part_blocks :
					   fitq2_dense_pair_part(gate);
	while (part_blocks == 0 && part < blocks &&
	       FITQ2_DENSE_PAIR * pair_sum_byte_count(gate, part) >
		       gate->workspace.byte_count)
		part = twice_at_most(part, blocks);
	const uint64_t rows = gate->row_count,
		       sum_bytes = part > blocks ?
					   UINT64_MAX / FITQ2_DENSE_PAIR :
					   pair_sum_byte_count(gate, part),
		       matrix_bytes = fitq2_dense_matrix_byte_count(
			       gate->code, gate->inputs, gate->outputs,
			       gate->flags);
	const struct linear_range gate_matrix = matrix_alone(&gate->matrix,
							     matrix_bytes),
				  up_matrix = matrix_alone(&pair->up_matrix,
							   matrix_bytes);
	const struct checked_range ranges[] = {
		{ "gate", &gate_matrix, matrix_bytes, false },
		{ "gate's input signs", &gate->input_signs, 0, false },
		{ "up", &up_matrix, matrix_bytes, false },
		{ "up's input signs", &pair->up_input_signs,
		  (uint64_t)gate->inputs * HALF_BYTES, false },
		{ "the rows", &gate->values, 0, false },
		{ "the workspace", &gate->workspace,
		  sum_bytes * FITQ2_DENSE_PAIR, false },
		{ "the counters", &pair->counters,
		  fitq2_dense_pair_counter_byte_count(gate->outputs), false },
		{ "gate's output", &gate->output, 0, false },
		{ "up's output", &pair->up_output,
		  rows * gate->outputs * HALF_BYTES, false }
	};
	if (!prepare_ranges_are_valid(what, ranges,
				      sizeof(ranges) / sizeof(ranges[0]),
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct fitq2_dense_pair_record record = {
		.gate = dense_record_of(gate, part, 0),
		.up_tiles_offset = pair->up_matrix.byte_offset,
		.up_input_signs_offset = pair->up_input_signs.byte_offset,
		.up_sums_offset = gate->workspace.byte_offset + sum_bytes,
		.up_output_offset = pair->up_output.byte_offset,
		.counters_offset = pair->counters.byte_offset
	};
	uint32_t kernel = BACKEND_NO_KERNEL;
	const result_status status = backend->kernel_prepare(
		card, FAST_MODULE, pair_names[gate->code], sizeof(record),
		&kernel);
	if (status != STATUS_OK)
		return status;
	if (!prepare_kernel_is_prepared(what, kernel, pair_names[gate->code]))
		return STATUS_INVALID_ARGUMENT;
	prepare_launch_fill(launch_out, kernel, columns,
			    rounded_up(blocks, part), FITQ2_DENSE_THREADS,
			    fitq2_dense_local_bytes(part), &record,
			    sizeof(record));
	launch_out->grid[PAIR_MATRICES_DIMENSION] = FITQ2_DENSE_PAIR;
	return STATUS_OK;
}

result_status
fitq2_dense_prepare_as(const struct fitq2_dense_description *description,
		       struct fitq2_dense_plan plan, uint64_t arena_byte_count,
		       const struct backend_operations *backend,
		       struct device_card *card,
		       struct kernel_launch launches_out[FITQ2_DENSE_LAUNCHES],
		       uint32_t *launch_count_out)
{
	static const char what[] = "a dense FITQ 2.0 matrix";
	if (!prepare_arguments_are_given(what, description, backend,
					 launches_out) ||
	    description == NULL || card == NULL || launch_count_out == NULL ||
	    backend->kernel_prepare == NULL ||
	    !description_is_valid(what, description, arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	if (!fitq2_dense_plan_fits(description, plan)) {
		REFUSED("%s: runs of %" PRIu32 " groups in parts of %" PRIu32
			" blocks do not fit code %" PRIu32 ", %" PRIu32
			" rows and the workspace",
			what, plan.groups, plan.part_blocks, description->code,
			description->row_count);
		return STATUS_INVALID_ARGUMENT;
	}
	const bool is_fast = plan.groups != 0;
	const uint32_t columns = description->outputs / FITQ2_DENSE_BLOCK,
		       runs = rounded_up(
			       description->row_count,
			       is_fast ? plan.groups * FITQ2_DENSE_GROUP_ROWS :
					 PRODUCT_ROWS),
		       parts = is_fast ? rounded_up(description->inputs /
							    FITQ2_DENSE_BLOCK,
						    plan.part_blocks) :
					 1u;
	const struct fitq2_dense_record record =
		dense_record_of(description, plan.part_blocks,
				parts > 1u ? runs * columns : 0u);
	const struct dense_form form = form_of(description, plan);
	const struct {
		const char *module, *name;
		uint32_t columns, rows, threads, shared_byte_count;
	} launches[FITQ2_DENSE_LAUNCHES] = {
		{ MODULE, form.operands,
		  description->segment_count * description->row_count +
			  form.cells,
		  1u, form.operand_threads, 0u },
		{ is_fast ? FAST_MODULE : MODULE, form.products,
		  form.is_sorted ? runs : columns,
		  form.is_sorted ? columns : runs * parts,
		  is_fast ? FITQ2_DENSE_THREADS : PRODUCT_THREADS,
		  is_fast ? fitq2_dense_shared_of(plan.groups, plan.part_blocks)
					    .byte_count +
				    (form.is_sorted ?
					     (uint32_t)FITQ2_DENSE_ORDER_BYTES :
					     0u) :
			    0u }
	};
	uint32_t kernels[FITQ2_DENSE_LAUNCHES];
	for (uint32_t launch = 0; launch < FITQ2_DENSE_LAUNCHES; launch++) {
		kernels[launch] = BACKEND_NO_KERNEL;
		const result_status status = backend->kernel_prepare(
			card, launches[launch].module, launches[launch].name,
			sizeof(record), &kernels[launch]);
		if (status != STATUS_OK)
			return status;
		if (!prepare_kernel_is_prepared(what, kernels[launch],
						launches[launch].name))
			return STATUS_INVALID_ARGUMENT;
	}
	for (uint32_t launch = 0; launch < FITQ2_DENSE_LAUNCHES; launch++)
		prepare_launch_fill(&launches_out[launch], kernels[launch],
				    launches[launch].columns,
				    launches[launch].rows,
				    launches[launch].threads,
				    launches[launch].shared_byte_count, &record,
				    sizeof(record));
	*launch_count_out = FITQ2_DENSE_LAUNCHES;
	return STATUS_OK;
}

result_status
fitq2_dense_prepare(const struct fitq2_dense_description *description,
		    uint64_t arena_byte_count,
		    const struct backend_operations *backend,
		    struct device_card *card,
		    struct kernel_launch launches_out[FITQ2_DENSE_LAUNCHES],
		    uint32_t *launch_count_out)
{
	const struct fitq2_dense_plan plain = { 0, 0 };
	return fitq2_dense_prepare_as(
		description,
		description == NULL ? plain : fitq2_dense_plan_of(description),
		arena_byte_count, backend, card, launches_out,
		launch_count_out);
}
