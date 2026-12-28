/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_dense_test.c: the host's side of a dense FITQ 2.0 matrix (fitq2_dense.h), without a card.
 *   - The reference of the card test (fitq2_dense_reference.h) against the same product in FP64 with unrounded
 *     activations: within the error of INT8 blocks, for a whole matrix, one in segments and one without an output
 *     rotation.
 *   - The launches' names, grids and record, of the plain products, of a fast plan's in parts and of a chunk's whole
 *     windows on a CMP, with and without room for a matrix's cells; which plans fit;
 *     every broken description refused with the launches untouched. The same for gate and up in one launch.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/fitq2/fitq2_dense.h"
#include "engine/library/fitq2/fitq2_dense_fast_records.h"
#include "engine/library/fitq2/fitq2_dense_plans.h"
#include "engine/library/fitq2/fitq2_dense_reference.h"
#include "engine/library/fitq2/fitq2_math.h"

#define BLOCK FITQ2_DENSE_BLOCK
#define ROWS 3u
#define STREAM 77u
#define WIDEST 8192u /* inputs */
#define VALUES_SALT 0x55u
#define BFLOAT16_SHIFT 16u
#define PLAIN8_CENTRE_X2 256
#define HALF 0.5
#define MOST_ERROR 0.03 /* INT8 steps of up to twice peak / 127: about 1.2% */
#define ARENA_BYTES (1ull << 30)
#define RANGE_STEP (1ull << 26)
#define LAUNCH_FILL 0xA5
/* the call of the launches' and the refusals' cases, and what breaks it */
#define CALL_INPUTS 4096u
#define CALL_OUTPUTS 2048u
#define CALL_SEGMENTS 2u
#define CALL_ROWS 5u
#define FULL_RUN 64u
#define CALL_GRID_ROWS 2u /* 4 rows a block */
#define PART_BLOCKS 8u
#define CALL_PARTS 4u /* 32 blocks of inputs */
#define TALL_GROUPS 8u
#define UNEVEN_GROUPS 3u
#define CHUNK_ROWS 1024u
#define CHUNK_RUNS 16u
#define SHORT_INPUTS 1280u /* rows too short to be worth the order */
#define WIDE_INPUTS 16384u
#define UNEVEN_SEGMENTS 3u
#define MANY_SEGMENTS 32u
#define FIRST_KERNEL 7u
#define FLOOR 0x1p-7f
/* gate and up: the shape of a step's, and its ranges behind the call's */
#define PAIR_INPUTS 5120u
#define PAIR_OUTPUTS 640u
#define PAIR_COLUMNS 5u
#define PAIR_ROWS 6u
#define PAIR_MATRICES_DIMENSION 2u /* of the grid */
#define PAIR_COUNTERS 40u /* bytes: ten tiles */
enum pair_range {
	UP_MATRIX = 5, /* steps, behind the call's */
	UP_SIGNS,
	UP_OUTPUT,
	COUNTERS
};

struct product_shape {
	uint32_t code, inputs, outputs, segments;
	bool is_rotated;
};
static const struct product_shape products[] = {
	{ FITQ2_FQ6, 512, 384, 1, true },
	{ FITQ2_CODES, 256, 512, 4, true },
	{ FITQ2_FQ4, 1280, 256, 1, false }
};

/* The transform of a block in FP64 */
static void transform(double *values)
{
	for (uint32_t stride = 1; stride < BLOCK; stride *= FITQ2_TWICE)
		for (uint32_t at = 0; at < BLOCK; at++)
			if ((at & stride) == 0) {
				const double low = values[at],
					     high = values[at + stride];
				values[at] = low + high;
				values[at + stride] = low - high;
			}
}

static void product_case(uint32_t index)
{
	const uint32_t inputs = products[index].inputs,
		       outputs = products[index].outputs,
		       segments = products[index].segments,
		       run = outputs / segments;
	struct test_fitq2_matrix matrix;
	struct test_fitq2_dense_result result = { 0 };
	uint16_t *const values =
		malloc((size_t)ROWS * segments * inputs * sizeof(uint16_t));
	double *const held = calloc(inputs, sizeof(double)),
		      *const exact = calloc(outputs, sizeof(double));
	test_linear_context("product %u", index);
	const bool has_room = values != NULL && held != NULL && exact != NULL &&
			      test_fitq2_matrix_make(&matrix, inputs, outputs,
						     products[index].code,
						     STREAM + index, NULL);
	(void)test_linear_expect(has_room, "the host has room");
	if (!has_room)
		exit(EXIT_FAILURE);
	test_linear_values(values, ROWS * segments * inputs,
			   (STREAM + index) ^ VALUES_SALT,
			   TEST_LINEAR_VALUES_PLAIN);
	const struct test_fitq2_dense_call call = {
		.matrix = &matrix,
		.values = values,
		.rows = ROWS,
		.segment_count = segments,
		.is_rotated = products[index].is_rotated
	};
	if (!test_linear_expect(test_fitq2_dense_run(&call, &result),
				"the reference has room"))
		exit(EXIT_FAILURE);
	const double centre =
		HALF * (matrix.code == FITQ2_CODES ?
				PLAIN8_CENTRE_X2 :
				fitq2_code_shape(matrix.code)->centre_x2);
	double error = 0.0, size = 0.0;
	for (uint32_t row = 0; row < ROWS; row++) {
		for (uint32_t segment = 0; segment < segments; segment++) {
			const uint16_t *const own =
				values +
				((size_t)row * segments + segment) * inputs;
			for (uint32_t at = 0; at < inputs; at++)
				held[at] = (double)fitq2_signed(
					fitq2_float_of((uint32_t)own[at]
						       << BFLOAT16_SHIFT),
					matrix.input_signs[at]);
			for (uint32_t at = 0; at < inputs; at += BLOCK)
				transform(held + at);
			for (uint32_t output = segment * run;
			     output < (segment + 1u) * run; output++) {
				double sum = 0.0;
				for (uint32_t at = 0; at < inputs; at++)
					sum += (matrix.values[(size_t)output *
								      inputs +
							      at] -
						centre) *
					       held[at];
				exact[output] =
					sum * (double)matrix.row_scales[output];
			}
		}
		for (uint32_t first = 0; first < outputs && call.is_rotated;
		     first += BLOCK)
			transform(exact + first);
		for (uint32_t output = 0; output < outputs; output++) {
			const bool is_negative = call.is_rotated &&
						 (matrix.output_signs[output] &
						  FITQ2_HALF_SIGN) != 0;
			const double
				value = is_negative ? -exact[output] :
						      exact[output],
				difference =
					value -
					(double)result
						.outputs[(size_t)row * outputs +
							 output];
			error += difference * difference;
			size += value * value;
		}
	}
	const double relative = sqrt(error / size);
	(void)printf("product %u: %.4f of the outputs' size\n", index,
		     relative);
	(void)test_linear_expect(relative < MOST_ERROR && relative > 0.0,
				 "the reference is the product");
	free(values);
	free(held);
	free(exact);
	test_fitq2_dense_free(&result);
	test_fitq2_matrix_free(&matrix);
}

static uint32_t prepared;
static const char *names[FITQ2_DENSE_LAUNCHES];
MUST_CHECK static result_status
stub_prepare(struct device_card *card, const char *module, const char *name,
	     uint32_t argument_bytes, uint32_t *kernel_out)
{
	(void)card;
	(void)module;
	if ((argument_bytes != sizeof(struct fitq2_dense_record) &&
	     argument_bytes != sizeof(struct fitq2_dense_pair_record)) ||
	    prepared == FITQ2_DENSE_LAUNCHES)
		return STATUS_INVALID_ARGUMENT;
	names[prepared] = name;
	*kernel_out = FIRST_KERNEL + prepared++;
	return STATUS_OK;
}
static const struct backend_operations stub = { .kernel_prepare =
							stub_prepare };

static struct fitq2_dense_description description_of(void)
{
	return (struct fitq2_dense_description){
		.matrix = { 0, RANGE_STEP },
		.input_signs = { RANGE_STEP, RANGE_STEP },
		.values = { FITQ2_TWICE * RANGE_STEP, RANGE_STEP },
		.workspace = { (FITQ2_TWICE + 1ull) * RANGE_STEP, RANGE_STEP },
		.output = { RANGE_STEP * FITQ2_TWICE * FITQ2_TWICE,
			    RANGE_STEP },
		.inputs = CALL_INPUTS,
		.outputs = CALL_OUTPUTS,
		.segment_count = CALL_SEGMENTS,
		.row_count = CALL_ROWS,
		.code = FITQ2_FQ6,
		.step_floor = FLOOR,
		.is_plain = true
	};
}

/* Any address: the stub looks at none */
static struct device_card *any_card(void)
{
	return (struct device_card *)(uintptr_t)1;
}

MUST_CHECK static result_status
prepare(const struct fitq2_dense_description *description,
	struct kernel_launch *launches, uint32_t *count)
{
	prepared = 0;
	return fitq2_dense_prepare(description, ARENA_BYTES, &stub, any_card(),
				   launches, count);
}

/* The rows of the card test, a code at a time: some whose sums need 64 bits wherever a matrix has any */
static void lengths_case(void)
{
	static const uint32_t widths[] = { 1280, 4096, 5120, 8192 };
	uint32_t wide_count = 0;
	test_linear_context("the rows' lengths");
	for (uint32_t index = 0;
	     index < (FITQ2_CODES + 1u) * sizeof(widths) / sizeof(widths[0]);
	     index++) {
		const uint32_t code = index % (FITQ2_CODES + 1u),
			       inputs = widths[index / (FITQ2_CODES + 1u)];
		const uint32_t centre_x2 =
			code == FITQ2_CODES ?
				PLAIN8_CENTRE_X2 :
				(uint32_t)fitq2_code_shape(code)->centre_x2;
		const uint64_t most = FITQ2_ROW_SUM_MOST(centre_x2, inputs);
		uint16_t values[TEST_FITQ2_DENSE_ROW_KINDS * WIDEST];
		struct test_fitq2_matrix matrix;
		struct test_fitq2_dense_result result = { 0 };
		uint32_t long_count = 0;
		test_fitq2_dense_rows(values, TEST_FITQ2_DENSE_ROW_KINDS,
				      inputs, STREAM + index);
		const struct test_fitq2_dense_call call = {
			.matrix = &matrix,
			.values = values,
			.rows = TEST_FITQ2_DENSE_ROW_KINDS,
			.segment_count = 1
		};
		const bool has_room =
			test_fitq2_matrix_make(&matrix, inputs, BLOCK, code,
					       STREAM + index, NULL) &&
			test_fitq2_dense_run(&call, &result);
		(void)test_linear_expect(has_room, "the host has room");
		if (!has_room || result.is_short == NULL)
			exit(EXIT_FAILURE);
		for (uint32_t row = 0; row < call.rows; row++)
			long_count += result.is_short[row] == 0 ? 1u : 0u;
		wide_count += long_count;
		(void)test_linear_expect(
			long_count == 0 || most > INT32_MAX,
			"no row is longer than the longest there is");
		(void)test_linear_expect(
			long_count != 0 || most / FITQ2_TWICE <= INT32_MAX,
			"a row whose sum needs 64 bits");
		test_fitq2_dense_free(&result);
		test_fitq2_matrix_free(&matrix);
	}
	(void)printf("rows whose sums need 64 bits: %u\n", wide_count);
	(void)test_linear_expect(wide_count != 0, "some are long");
}

static void launches_case(void)
{
	const struct fitq2_dense_description given = description_of();
	struct kernel_launch launches[FITQ2_DENSE_LAUNCHES];
	uint32_t count = 0;
	struct fitq2_dense_record record;
	test_linear_context("the launches");
	(void)test_linear_expect_status(prepare(&given, launches, &count),
					STATUS_OK, "a call prepares");
	(void)test_linear_expect(
		count == FITQ2_DENSE_LAUNCHES &&
			strcmp(names[0], "fitq2_dense_operands") == 0 &&
			strcmp(names[1], "fitq2_dense_products") == 0,
		"the operands, then the products");
	memcpy(&record, launches[1].argument, sizeof(record));
	(void)test_linear_expect(
		launches[0].grid[0] == given.segment_count * given.row_count &&
			launches[0].grid[1] == 1u &&
			launches[1].grid[0] == given.outputs / BLOCK &&
			launches[1].grid[1] == CALL_GRID_ROWS,
		"their grids");
	(void)test_linear_expect(
		record.output_signs_offset - record.row_scales_offset ==
				given.outputs * sizeof(float) &&
			record.row_scales_offset ==
				fitq2_dense_matrix_byte_count(
					given.code, given.inputs, given.outputs,
					FITQ2_DENSE_UNROTATED) -
					given.outputs * sizeof(float) &&
			record.centre_x2 ==
				(uint32_t)fitq2_code_shape(FITQ2_FQ6)->centre_x2,
		"the matrix's parts");
}

static void plans_case(void)
{
	struct fitq2_dense_description given = description_of();
	const struct fitq2_dense_plan parted = { 1u, PART_BLOCKS },
				      uneven = { UNEVEN_GROUPS, PART_BLOCKS },
				      tall = { TALL_GROUPS, PART_BLOCKS },
				      whole = { TALL_GROUPS,
						CALL_INPUTS / BLOCK },
				      half = { TALL_GROUPS / FITQ2_TWICE,
					       CALL_INPUTS / BLOCK };
	struct kernel_launch launches[FITQ2_DENSE_LAUNCHES];
	uint32_t count = 0;
	struct fitq2_dense_record record;
	test_linear_context("the plans");
	prepared = 0;
	(void)test_linear_expect_status(
		fitq2_dense_prepare_as(&given, parted, ARENA_BYTES, &stub,
				       any_card(), launches, &count),
		STATUS_OK, "a plan in parts prepares");
	memcpy(&record, launches[1].argument, sizeof(record));
	(void)test_linear_expect(
		strcmp(names[1], "fitq2_dense_fq6_rows_8") == 0 &&
			launches[1].grid[1] == CALL_PARTS &&
			record.part_blocks == PART_BLOCKS &&
			record.counter_count == given.outputs / BLOCK,
		"its name, its parts and a counter a tile");
	(void)test_linear_expect(fitq2_dense_plan_of(&given).groups == 0,
				 "a plain call has no fast plan");
	(void)test_linear_expect(!fitq2_dense_plan_fits(&given, uneven) &&
					 !fitq2_dense_plan_fits(&given, tall) &&
					 fitq2_dense_plan_fits(&given, whole),
				 "groups by two, the tallest run whole");
	given.is_plain = false;
	(void)test_linear_expect(
		fitq2_dense_plan_fits(&given, fitq2_dense_plan_of(&given)) &&
			fitq2_dense_plan_of(&given).groups != 0,
		"a call's own plan is a fast one and fits");
	/* whole runs have kernels of their own on the PRO, and on a CMP from 512 rows on; neither parts nor a
	 * run cut short has */
	const struct {
		uint32_t arithmetic_class, rows;
		struct fitq2_dense_plan plan;
		const char *name;
	} runs[] = { { ARITHMETIC_CLASS_SM_120, FULL_RUN, whole,
		       "fitq2_dense_fq6_full_rows_64" },
		     { ARITHMETIC_CLASS_SM_120_NATIVE, FULL_RUN, half,
		       "fitq2_dense_fq6_full_rows_32" },
		     { ARITHMETIC_CLASS_SM_80, FULL_RUN, whole,
		       "fitq2_dense_fq6_rows_64" },
		     { ARITHMETIC_CLASS_SM_120, FULL_RUN + 1u, whole,
		       "fitq2_dense_fq6_rows_64" },
		     { ARITHMETIC_CLASS_SM_120, CALL_ROWS, whole,
		       "fitq2_dense_fq6_rows_64" } };
	for (uint32_t run = 0; run < sizeof(runs) / sizeof(runs[0]); run++) {
		given.arithmetic_class = runs[run].arithmetic_class;
		given.row_count = runs[run].rows;
		prepared = 0;
		(void)test_linear_expect(
			fitq2_dense_prepare_as(&given, runs[run].plan,
					       ARENA_BYTES, &stub, any_card(),
					       launches, &count) == STATUS_OK &&
				strcmp(names[1], runs[run].name) == 0,
			runs[run].name);
	}
	given.row_count = CALL_ROWS;
	given.workspace.byte_count = fitq2_dense_workspace_byte_count(
		given.row_count, given.segment_count, given.inputs);
	(void)test_linear_expect(
		!fitq2_dense_plan_fits(&given, parted) &&
			fitq2_dense_plan_of(&given).part_blocks ==
				CALL_INPUTS / BLOCK,
		"no parts without room for their sums");
	given.inputs = WIDE_INPUTS;
	(void)test_linear_expect(fitq2_dense_plan_of(&given).groups == 0,
				 "the plain products behind 8,192 inputs");
	given = description_of();
	given.code = FITQ2_FQ1;
	(void)test_linear_expect(!fitq2_dense_plan_fits(&given, parted),
				 "a low code has no run of 8 rows");
}

/* A chunk's launches on a CMP: where its rows come in whole windows, the long ones' runs in order; where the workspace
 * has a byte a weight more, the operand launch lays the cells and plain8's products take the same record */
static void windows_case(void)
{
	struct fitq2_dense_description given = description_of();
	given.is_plain = false;
	const uint64_t weights = (uint64_t)CALL_INPUTS * CALL_OUTPUTS;
	const uint32_t cells = CALL_INPUTS / BLOCK * (CALL_OUTPUTS / BLOCK);
	const struct {
		uint32_t arithmetic_class, inputs, rows;
		uint64_t room; /* behind the operands */
		const char *operands, *products;
		uint32_t cells;
		bool is_sorted;
	} calls[] = {
		{ ARITHMETIC_CLASS_SM_80, CALL_INPUTS, CHUNK_ROWS, 0,
		  "fitq2_dense_operands", "fitq2_dense_fq6_sorted_rows_64", 0,
		  true },
		{ ARITHMETIC_CLASS_SM_80, CALL_INPUTS, CHUNK_ROWS, weights - 1u,
		  "fitq2_dense_operands", "fitq2_dense_fq6_sorted_rows_64", 0,
		  true },
		{ ARITHMETIC_CLASS_SM_80, CALL_INPUTS, CHUNK_ROWS, weights,
		  "fitq2_dense_operands_fq6_cells",
		  "fitq2_dense_plain8_sorted_rows_64", cells, true },
		{ ARITHMETIC_CLASS_SM_80, CALL_INPUTS, CHUNK_ROWS / FITQ2_TWICE,
		  weights, "fitq2_dense_operands",
		  "fitq2_dense_fq6_sorted_rows_64", 0, true },
		{ ARITHMETIC_CLASS_SM_80, CALL_INPUTS, CHUNK_ROWS - 1u, weights,
		  "fitq2_dense_operands", "fitq2_dense_fq6_rows_64", 0, false },
		{ ARITHMETIC_CLASS_SM_80, SHORT_INPUTS, CHUNK_ROWS, 0,
		  "fitq2_dense_operands", "fitq2_dense_fq6_full_rows_64", 0,
		  false },
		{ ARITHMETIC_CLASS_SM_120, CALL_INPUTS, CHUNK_ROWS, weights,
		  "fitq2_dense_operands", "fitq2_dense_fq6_full_rows_64", 0,
		  false }
	};
	for (uint32_t at = 0; at < sizeof(calls) / sizeof(calls[0]); at++) {
		struct kernel_launch launches[FITQ2_DENSE_LAUNCHES];
		struct fitq2_dense_record record;
		uint32_t count = 0;
		const uint32_t runs = (calls[at].rows + FULL_RUN - 1u) /
				      FULL_RUN,
			       columns = CALL_OUTPUTS / BLOCK;
		const struct fitq2_dense_plan plan = {
			TALL_GROUPS, calls[at].inputs / BLOCK
		};
		given.arithmetic_class = calls[at].arithmetic_class;
		given.inputs = calls[at].inputs;
		given.row_count = calls[at].rows;
		given.workspace.byte_count =
			fitq2_dense_workspace_byte_count(given.row_count,
							 given.segment_count,
							 given.inputs) +
			calls[at].room;
		test_linear_context("windows, call %u", at);
		prepared = 0;
		if (!test_linear_expect(
			    fitq2_dense_prepare_as(&given, plan, ARENA_BYTES,
						   &stub, any_card(), launches,
						   &count) == STATUS_OK,
			    "the call prepares"))
			continue;
		memcpy(&record, launches[1].argument, sizeof(record));
		(void)test_linear_expect(
			strcmp(names[0], calls[at].operands) == 0 &&
				strcmp(names[1], calls[at].products) == 0,
			calls[at].products);
		(void)test_linear_expect(
			launches[0].grid[0] ==
					given.row_count * given.segment_count +
						calls[at].cells &&
				memcmp(launches[0].argument,
				       launches[1].argument,
				       sizeof(record)) == 0 &&
				record.code == FITQ2_FQ6 &&
				record.tiles_offset == given.matrix.byte_offset,
			"a block an operand row and a cell, one record");
		(void)test_linear_expect(
			launches[1].grid[0] == (calls[at].is_sorted ?
							runs :
							columns) &&
				launches[1].grid[1] ==
					(calls[at].is_sorted ? columns : runs),
			"the runs beside each other where they are sorted");
		(void)test_linear_expect(
			launches[1].dynamic_shared_byte_count ==
				fitq2_dense_shared_of(TALL_GROUPS,
						      given.inputs / BLOCK)
						.byte_count +
					(calls[at].is_sorted ?
						 FITQ2_DENSE_ORDER_BYTES :
						 0u),
			"and room for their order");
	}
}

static void refused(const struct fitq2_dense_description *description,
		    const char *what)
{
	struct kernel_launch launches[FITQ2_DENSE_LAUNCHES], untouched;
	uint32_t count = 0;
	test_linear_context("%s", what);
	memset(launches, LAUNCH_FILL, sizeof(launches));
	memset(&untouched, LAUNCH_FILL, sizeof(untouched));
	(void)test_linear_expect_status(prepare(description, launches, &count),
					STATUS_INVALID_ARGUMENT, "is refused");
	(void)test_linear_expect(count == 0 && memcmp(&launches[0], &untouched,
						      sizeof(untouched)) == 0,
				 "with the launches untouched");
}

static void refusals_case(void)
{
	struct fitq2_dense_description given;
#define REFUSED(change, what)             \
	do {                              \
		given = description_of(); \
		change;                   \
		refused(&given, what);    \
	} while (0)
	REFUSED(given.code = FITQ2_CODES + 1u, "a code behind plain8");
	REFUSED(given.inputs += FITQ2_TILE, "inputs of no whole block");
	REFUSED(given.outputs += FITQ2_TILE, "outputs of no whole block");
	REFUSED(given.segment_count = 0, "no segment");
	REFUSED(given.segment_count = UNEVEN_SEGMENTS,
		"segments that do not divide");
	REFUSED(given.segment_count = MANY_SEGMENTS, "a segment under a block");
	REFUSED(given.row_count = 0, "no row");
	REFUSED(given.row_count = FITQ2_DENSE_MOST_ROWS + 1u, "too many rows");
	REFUSED(given.flags = FITQ2_DENSE_EVERY_FLAG + 1u, "an unknown flag");
	REFUSED(given.step_floor += given.step_floor * given.step_floor,
		"a floor that is no power of two");
	REFUSED(given.matrix.byte_count = BLOCK, "a matrix cut short");
	REFUSED(given.workspace.byte_count = BLOCK, "a small workspace");
	REFUSED(given.output = given.values, "an output over the rows");
	REFUSED(given.output.byte_offset = ARENA_BYTES,
		"an output outside the arena");
#undef REFUSED
}

static struct fitq2_dense_pair pair_of(void)
{
	struct fitq2_dense_pair pair = {
		.gate = description_of(),
		.up_matrix = { UP_MATRIX * RANGE_STEP, RANGE_STEP },
		.up_input_signs = { UP_SIGNS * RANGE_STEP, RANGE_STEP },
		.up_output = { UP_OUTPUT * RANGE_STEP, RANGE_STEP },
		.counters = { COUNTERS * RANGE_STEP, RANGE_STEP }
	};
	pair.gate.inputs = PAIR_INPUTS;
	pair.gate.outputs = PAIR_OUTPUTS;
	pair.gate.segment_count = 1;
	pair.gate.row_count = PAIR_ROWS;
	pair.gate.code = FITQ2_FQ4;
	pair.gate.is_plain = false;
	return pair;
}

MUST_CHECK static result_status
pair_prepare(const struct fitq2_dense_pair *pair, uint32_t part_blocks,
	     struct kernel_launch *launch)
{
	prepared = 0;
	return fitq2_dense_pair_prepare(pair, part_blocks, ARENA_BYTES, &stub,
					any_card(), launch);
}

static void pair_launch_case(void)
{
	struct fitq2_dense_pair given = pair_of();
	const uint32_t blocks = given.gate.inputs / FITQ2_DENSE_BLOCK,
		       part_blocks = fitq2_dense_pair_part(&given.gate),
		       parts = (blocks + part_blocks - 1u) / part_blocks;
	const uint64_t sums = (uint64_t)PAIR_OUTPUTS * parts *
			      FITQ2_DENSE_GROUP_ROWS * sizeof(int64_t);
	struct kernel_launch launch;
	struct fitq2_dense_pair_record record;
	struct fitq2_dense_record up;
	test_linear_context("gate and up");
	(void)test_linear_expect(fitq2_dense_pair_counter_byte_count(
					 PAIR_OUTPUTS) == PAIR_COUNTERS,
				 "a counter a tile of either");
	(void)test_linear_expect_status(pair_prepare(&given, 0, &launch),
					STATUS_OK, "they prepare");
	memcpy(&record, launch.argument, sizeof(record));
	up = fitq2_dense_pair_matrix(&record, 1u);
	(void)test_linear_expect(
		prepared == 1u &&
			strcmp(names[0], "fitq2_dense_fq4_pair") == 0 &&
			launch.grid[0] == PAIR_COLUMNS &&
			launch.grid[1] == parts &&
			launch.grid[PAIR_MATRICES_DIMENSION] ==
				FITQ2_DENSE_PAIR,
		"in one launch: a block a tile, a part and a matrix");
	(void)test_linear_expect(
		record.counters_offset == given.counters.byte_offset &&
			record.gate.part_blocks == part_blocks &&
			up.part_blocks == part_blocks &&
			record.gate.tiles_offset ==
				given.gate.matrix.byte_offset &&
			up.tiles_offset == given.up_matrix.byte_offset &&
			record.gate.output_offset ==
				given.gate.output.byte_offset &&
			up.output_offset == given.up_output.byte_offset &&
			up.input_signs_offset ==
				given.up_input_signs.byte_offset &&
			up.values_offset == given.gate.values.byte_offset &&
			up.output_signs_offset - up.tiles_offset ==
				record.gate.output_signs_offset -
					record.gate.tiles_offset &&
			up.row_scales_offset - up.tiles_offset ==
				record.gate.row_scales_offset -
					record.gate.tiles_offset &&
			up.workspace_offset ==
				record.gate.workspace_offset + sums,
		"each with its own matrix, output and sums");
	given.gate.workspace.byte_count = FITQ2_DENSE_PAIR * sums - 1u;
	(void)test_linear_expect(
		pair_prepare(&given, part_blocks, &launch) ==
			STATUS_INVALID_ARGUMENT,
		"the sums of a part of its caller's do not fit");
	given.gate.workspace.byte_count = FITQ2_DENSE_PAIR * sums / FITQ2_TWICE;
	(void)test_linear_expect_status(pair_prepare(&given, 0, &launch),
					STATUS_OK, "less room prepares");
	memcpy(&record, launch.argument, sizeof(record));
	(void)test_linear_expect(record.gate.part_blocks ==
					 FITQ2_TWICE * part_blocks,
				 "in larger parts");
	given.gate.workspace.byte_count =
		fitq2_dense_workspace_byte_count(PAIR_ROWS, 1u, PAIR_INPUTS);
	(void)test_linear_expect_status(pair_prepare(&given, 0, &launch),
					STATUS_OK,
					"a call's own room prepares");
	memcpy(&record, launch.argument, sizeof(record));
	(void)test_linear_expect(record.gate.part_blocks == PAIR_INPUTS / BLOCK,
				 "whole: it holds no sums of parts");
}

static void pair_refusals_case(void)
{
	struct fitq2_dense_pair given;
	struct kernel_launch launch, untouched;
	memset(&untouched, LAUNCH_FILL, sizeof(untouched));
#define PAIR_REFUSED(change, part_blocks, what)                          \
	do {                                                             \
		given = pair_of();                                       \
		change;                                                  \
		test_linear_context("gate and up: %s", what);            \
		launch = untouched;                                      \
		(void)test_linear_expect_status(                         \
			pair_prepare(&given, part_blocks, &launch),      \
			STATUS_INVALID_ARGUMENT, "is refused");          \
		(void)test_linear_expect(memcmp(&launch, &untouched,     \
						sizeof(untouched)) == 0, \
					 "with the launch untouched");   \
	} while (0)
	PAIR_REFUSED(given.gate.row_count = FITQ2_DENSE_GROUP_ROWS + 1u, 0,
		     "more than a group of rows");
	PAIR_REFUSED(given.gate.code = FITQ2_FQ1, 0, "a low code");
	PAIR_REFUSED(given.gate.step_floor = 0.0f, 0, "no norm in front");
	PAIR_REFUSED(given.gate.flags = FITQ2_DENSE_FLOAT32, 0, "FP32 outputs");
	PAIR_REFUSED(given.gate.is_plain = true, 0, "the plain products");
	PAIR_REFUSED(given.gate.segment_count = PAIR_COLUMNS, 0, "segments");
	PAIR_REFUSED(given.up_matrix.byte_count = BLOCK, 0, "up cut short");
	PAIR_REFUSED(given.up_output = given.gate.output, 0,
		     "one output for both");
	PAIR_REFUSED(given.counters = given.gate.workspace, 0,
		     "counters in the workspace");
	PAIR_REFUSED(given.counters.byte_count = PAIR_COUNTERS - 1u, 0,
		     "too few counters");
	PAIR_REFUSED((void)given, PAIR_INPUTS / BLOCK + 1u,
		     "a part longer than a row");
#undef PAIR_REFUSED
}

int main(void)
{
	for (uint32_t index = 0; index < sizeof(products) / sizeof(products[0]);
	     index++)
		product_case(index);
	lengths_case();
	launches_case();
	plans_case();
	windows_case();
	refusals_case();
	pair_launch_case();
	pair_refusals_case();
	(void)printf("fitq2_dense_test: %d failures\n", test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
