/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * router_wide_prepare_test: the engine's wide select prepares (router_wide_prepare and router_wide_small_prepare,
 * moe_dispatch.h) on the tests' function model's routed experts (test_function_model.h: EXL3 of TEST_EXPERT_BITS, the
 * gate and the up TEST_FUNCTION_MODEL_EXPERT_INNER by TEST_FUNCTION_MODEL_HIDDEN, the down back), a table of the
 * dispatch's MOE_DISPATCH_MOST_EXPERTS experts one behind another, so that a build of no model tests them. No card: a
 * prepare is arithmetic on a description, the arena a number.
 *   - Accepted: for 1, ROUTER_SORT_ROWS, ROUTER_SORT_ROWS + 1 and STEP_WIDE_MOST_ROWS rows in both orders, the wide
 *     prepare's four launches (their kernels in order, grids and blocks, one record of the description's offsets and
 *     zeros behind it) and, up to ROUTER_SORT_ROWS rows, the small prepare's two (the select's, then one block of the
 *     small kernel, of the same record).
 *   - Refused, STATUS_INVALID_ARGUMENT and the launches untouched: no rows, more than STEP_WIDE_MOST_ROWS, the small
 *     form above ROUTER_SORT_ROWS, a table entry off the alignment or behind the experts' range, a range one byte
 *     short, a reserved field set, a kernel not prepared, an arena that ends inside the jobs.
 *   - The prefill cone's launch (router_wide_cone_prepare): a row a thread, its record the picks', the step's and the
 *     layer; refused as above for no rows, too many, a layer no row's flags can name, either range a byte short and a
 *     kernel not prepared.
 * A failure is one line on the standard error.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/formats/weights/weight_format_seam.h"
#include "engine/library/block_scaled_linear/expert_tile_records.h"
#include "engine/library/moe/moe_dispatch.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/program/arena_range.h"
#include "engine/program/step_records.h"
#include "support/test_function_model.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
/* the stored width of the function model's EXL3 experts, as exl3_descriptor_test opens them */
#define TEST_EXPERT_BITS 3u
#define TABLE_ENTRIES (MOE_DISPATCH_MOST_EXPERTS * MOE_DISPATCH_EXPERT_MATRICES)
#define FIRST_OFFSET (1ull << 33u) /* every offset beyond 32 bits */
#define POISON_BYTE 0xA5
#define RANGE_COUNT 12u
#define CONE_ROWS (ROUTER_CONE_THREADS + 2u) /* of a second block two */
#define CONE_LAYER 19u
enum made_up_handle {
	WIDE_SELECT_HANDLE = 17,
	WIDE_COUNT_HANDLE,
	WIDE_PLACE_HANDLE,
	WIDE_JOBS_HANDLE,
	WIDE_SMALL_HANDLE,
	WIDE_CONE_HANDLE
};
enum launch_dimension { DIMENSION_X, DIMENSION_Y, DIMENSION_Z };

struct wide_case {
	struct router_wide_description description;
	struct moe_dispatch_kernels kernels;
	uint64_t arena_byte_count;
	uint64_t gate_up_byte_count, down_byte_count;
	uint64_t offsets[TABLE_ENTRIES];
};

static int failures;

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", message);
		failures++;
	}
}

static uint64_t aligned(uint64_t byte_count)
{
	return (byte_count + LINEAR_OFFSET_ALIGNMENT_BYTES - 1u) /
	       LINEAR_OFFSET_ALIGNMENT_BYTES * LINEAR_OFFSET_ALIGNMENT_BYTES;
}

static uint32_t blocks_of(uint32_t row_count, uint32_t rows_per_block)
{
	return (row_count + rows_per_block - 1u) / rows_per_block;
}

/* An accepted description of row_count rows: the experts' matrices first, every entry of the table one behind another,
 * then each range behind the one before. */
static void case_make(struct wide_case *wide, uint32_t row_count,
		      enum linear_order_code order)
{
	const struct weight_format_operations *const format =
		weight_format_operations_of(WEIGHT_FORMAT_EXL3);
	struct router_wide_description *const description = &wide->description;
	memset(wide, 0, sizeof(*wide));
	description->gate_up_shape =
		(struct matrix_shape_record){ TEST_FUNCTION_MODEL_EXPERT_INNER,
					      TEST_FUNCTION_MODEL_HIDDEN,
					      TEST_EXPERT_BITS, 0 };
	description->down_shape =
		(struct matrix_shape_record){ TEST_FUNCTION_MODEL_HIDDEN,
					      TEST_FUNCTION_MODEL_EXPERT_INNER,
					      TEST_EXPERT_BITS, 0 };
	expect(format != NULL &&
		       format->stored_byte_count(&description->gate_up_shape,
						 &wide->gate_up_byte_count) ==
			       STATUS_OK &&
		       format->stored_byte_count(&description->down_shape,
						 &wide->down_byte_count) ==
			       STATUS_OK,
	       "the function model's experts are stored EXL3 shapes");
	const uint64_t stride =
		aligned(wide->gate_up_byte_count > wide->down_byte_count ?
				wide->gate_up_byte_count :
				wide->down_byte_count);
	const uint64_t pairs = (uint64_t)row_count * MOE_DISPATCH_MOST_PICKS;
	struct linear_range *const ranges[RANGE_COUNT] = {
		&description->expert_weights, &description->step,
		&description->scores,	      &description->bias,
		&description->offsets,	      &description->affinities,
		&description->picks,	      &description->counts,
		&description->pairs,	      &description->runs,
		&description->tiles,	      &description->jobs
	};
	const uint64_t byte_counts[RANGE_COUNT] = {
		(uint64_t)TABLE_ENTRIES * stride,
		STEP_BLOCK_BYTES_VALUE,
		row_count * MOE_DISPATCH_ROW_BYTES,
		MOE_DISPATCH_ROW_BYTES,
		MOE_DISPATCH_OFFSETS_BYTES,
		row_count * MOE_DISPATCH_ROW_BYTES,
		pairs * ROUTER_PICK_BYTES,
		(uint64_t)blocks_of(row_count, ROUTER_SORT_ROWS) *
			MOE_DISPATCH_MOST_EXPERTS * sizeof(uint32_t),
		pairs * WIDE_PAIR_BYTES,
		(uint64_t)MOE_DISPATCH_MOST_EXPERTS * WIDE_RUN_BYTES,
		(uint64_t)ROUTER_WIDE_TILES(row_count) * WIDE_EXPERT_TILE_BYTES,
		(uint64_t)ROUTER_WIDE_JOBS(row_count) * EXPERT_JOB_BYTES
	};
	uint64_t cursor = FIRST_OFFSET;
	for (uint32_t range = 0; range < RANGE_COUNT; range++) {
		*ranges[range] =
			(struct linear_range){ cursor, byte_counts[range] };
		cursor += aligned(byte_counts[range]);
	}
	wide->arena_byte_count =
		description->jobs.byte_offset + description->jobs.byte_count;
	for (uint32_t entry = 0; entry < TABLE_ENTRIES; entry++) {
		wide->offsets[entry] = FIRST_OFFSET + entry * stride;
	}
	description->expert_offsets = wide->offsets;
	description->weight_format = WEIGHT_FORMAT_EXL3;
	description->order = order;
	description->row_count = row_count;
	wide->kernels = (struct moe_dispatch_kernels){
		WIDE_SELECT_HANDLE, WIDE_COUNT_HANDLE, WIDE_PLACE_HANDLE,
		WIDE_JOBS_HANDLE,   WIDE_SMALL_HANDLE, WIDE_CONE_HANDLE
	};
}

/* The record both prepares give the description's kernels. */
static struct router_wide_arguments record_of(const struct wide_case *wide)
{
	const struct router_wide_description *const description =
		&wide->description;
	const uint64_t weights_end = description->expert_weights.byte_offset +
				     description->expert_weights.byte_count;
	return (struct router_wide_arguments){
		.step_offset = description->step.byte_offset,
		.scores_offset = description->scores.byte_offset,
		.bias_offset = description->bias.byte_offset,
		.expert_offsets_offset = description->offsets.byte_offset,
		.affinities_offset = description->affinities.byte_offset,
		.picks_offset = description->picks.byte_offset,
		.counts_offset = description->counts.byte_offset,
		.pairs_offset = description->pairs.byte_offset,
		.runs_offset = description->runs.byte_offset,
		.tiles_offset = description->tiles.byte_offset,
		.jobs_offset = description->jobs.byte_offset,
		.weights_offset = description->expert_weights.byte_offset,
		.gate_up_last_offset = weights_end - wide->gate_up_byte_count,
		.down_last_offset = weights_end - wide->down_byte_count,
		.row_count = description->row_count,
		.reference_order =
			description->order == LINEAR_ORDER_REFERENCE ? 1u : 0u,
	};
}

static void expect_launch(const struct kernel_launch *made, uint32_t kernel,
			  uint32_t grid, uint32_t block,
			  const struct router_wide_arguments *record,
			  const char *what)
{
	static const unsigned char zero_bytes[LAUNCH_ARGUMENT_BYTES] = { 0 };
	expect(made->kernel == kernel && made->grid[DIMENSION_X] == 1 &&
		       made->grid[DIMENSION_Y] == grid &&
		       made->grid[DIMENSION_Z] == 1 &&
		       made->block[DIMENSION_X] == block &&
		       made->block[DIMENSION_Y] == 1 &&
		       made->block[DIMENSION_Z] == 1 &&
		       made->dynamic_shared_byte_count == 0 &&
		       made->argument_byte_count ==
			       ROUTER_WIDE_ARGUMENT_BYTES &&
		       made->branch == LAUNCH_CHAIN &&
		       memcmp(made->argument, record,
			      ROUTER_WIDE_ARGUMENT_BYTES) == 0 &&
		       memcmp(made->argument + ROUTER_WIDE_ARGUMENT_BYTES,
			      zero_bytes,
			      LAUNCH_ARGUMENT_BYTES -
				      ROUTER_WIDE_ARGUMENT_BYTES) == 0,
	       what);
}

static void test_accepted(void)
{
	static const uint32_t row_counts[] = { 1, ROUTER_SORT_ROWS,
					       ROUTER_SORT_ROWS + 1u,
					       STEP_WIDE_MOST_ROWS };
	static struct wide_case wide;
	for (size_t index = 0; index < COUNT_OF(row_counts); index++) {
		const uint32_t row_count = row_counts[index];
		const uint32_t sort_blocks =
			blocks_of(row_count, ROUTER_SORT_ROWS);
		const uint32_t select_blocks =
			blocks_of(row_count, LINEAR_MAXIMUM_ROWS);
		for (uint32_t order = 0; order <= 1; order++) {
			struct kernel_launch launches[ROUTER_WIDE_LAUNCH_COUNT];
			case_make(&wide, row_count,
				  order != 0 ? LINEAR_ORDER_REFERENCE :
					       LINEAR_ORDER_FIXED);
			const struct router_wide_arguments record =
				record_of(&wide);
			memset(launches, POISON_BYTE, sizeof(launches));
			expect(router_wide_prepare(
				       &wide.description, wide.arena_byte_count,
				       &wide.kernels, launches) == STATUS_OK,
			       "the wide select is accepted");
			expect_launch(&launches[ROUTER_WIDE_SELECT_LAUNCH],
				      WIDE_SELECT_HANDLE, select_blocks,
				      ROUTER_THREADS, &record,
				      "the wide select's select launch");
			expect_launch(&launches[ROUTER_WIDE_COUNT_LAUNCH],
				      WIDE_COUNT_HANDLE, sort_blocks,
				      ROUTER_SORT_ROWS, &record,
				      "the wide select's count launch");
			expect_launch(&launches[ROUTER_WIDE_PLACE_LAUNCH],
				      WIDE_PLACE_HANDLE, sort_blocks,
				      ROUTER_SORT_ROWS, &record,
				      "the wide select's place launch");
			expect_launch(&launches[ROUTER_WIDE_JOBS_LAUNCH],
				      WIDE_JOBS_HANDLE, 1, ROUTER_SORT_ROWS,
				      &record, "the wide select's jobs launch");
			if (row_count > ROUTER_SORT_ROWS) {
				continue;
			}
			memset(launches, POISON_BYTE, sizeof(launches));
			expect(router_wide_small_prepare(
				       &wide.description, wide.arena_byte_count,
				       &wide.kernels, launches) == STATUS_OK,
			       "the small wide select is accepted");
			expect_launch(&launches[0], WIDE_SELECT_HANDLE,
				      select_blocks, ROUTER_THREADS, &record,
				      "the small wide select's select launch");
			expect_launch(&launches[1], WIDE_SMALL_HANDLE, 1,
				      ROUTER_SORT_ROWS, &record,
				      "the small wide select's one block");
		}
	}
}

/* The small prepare, and the wide one when wide_is_refused, refuse the case, the launches untouched. */
static void expect_refused(const struct wide_case *wide, bool wide_is_refused,
			   const char *what)
{
	struct kernel_launch launches[ROUTER_WIDE_LAUNCH_COUNT];
	unsigned char before[sizeof(launches)];
	memset(launches, POISON_BYTE, sizeof(launches));
	memcpy(before, launches, sizeof(before));
	if (wide_is_refused) {
		expect(router_wide_prepare(&wide->description,
					   wide->arena_byte_count,
					   &wide->kernels, launches) ==
				       STATUS_INVALID_ARGUMENT &&
			       memcmp(before, launches, sizeof(before)) == 0,
		       what);
	}
	expect(router_wide_small_prepare(&wide->description,
					 wide->arena_byte_count, &wide->kernels,
					 launches) == STATUS_INVALID_ARGUMENT &&
		       memcmp(before, launches, sizeof(before)) == 0,
	       what);
}

static void test_refused(void)
{
	static struct wide_case wide;
	case_make(&wide, STEP_WIDE_MOST_ROWS, LINEAR_ORDER_FIXED);
	expect_refused(&wide, false,
		       "the small form refuses more than a sort block");
	wide.description.row_count++;
	expect_refused(&wide, true, "more rows than a wide step");
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.description.row_count = 0;
	expect_refused(&wide, true, "no rows");
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.offsets[ROUTER_DOWN] += LINEAR_OFFSET_ALIGNMENT_BYTES;
	expect_refused(&wide, true, "a table entry off the alignment");
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.offsets[TABLE_ENTRIES - 1u] = record_of(&wide).down_last_offset +
					   WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES;
	expect_refused(&wide, true, "a table entry behind the experts' range");
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.description.jobs.byte_count--;
	expect_refused(&wide, true, "a range one byte short");
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.description.reserved_zero = 1;
	expect_refused(&wide, true, "a reserved field set");
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.kernels.wide_place = BACKEND_NO_KERNEL;
	expect_refused(&wide, true, "the place kernel not prepared");
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.kernels.wide_small = BACKEND_NO_KERNEL;
	expect_refused(&wide, false, "the small kernel not prepared");
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.arena_byte_count--;
	expect_refused(&wide, true, "an arena that ends inside the jobs");
}

/* gate_up_bytes_elsewhere: a gate or up matrix ends that many bytes sooner, so the last may begin as much later */
static void test_bytes_elsewhere(void)
{
	static struct wide_case wide;
	struct kernel_launch launches[ROUTER_WIDE_LAUNCH_COUNT];
	const uint64_t bytes =
		(uint64_t)TEST_FUNCTION_MODEL_HIDDEN * sizeof(uint16_t);
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.offsets[ROUTER_UP] = record_of(&wide).gate_up_last_offset + bytes;
	expect_refused(&wide, true,
		       "a whole up matrix that ends behind the experts' range");
	wide.description.gate_up_bytes_elsewhere = bytes;
	wide.gate_up_byte_count -= bytes; /* what record_of reckons with */
	const struct router_wide_arguments record = record_of(&wide);
	memset(launches, POISON_BYTE, sizeof(launches));
	expect(router_wide_prepare(&wide.description, wide.arena_byte_count,
				   &wide.kernels, launches) == STATUS_OK,
	       "the same up matrix with those bytes elsewhere is accepted");
	expect_launch(&launches[ROUTER_WIDE_JOBS_LAUNCH], WIDE_JOBS_HANDLE, 1,
		      ROUTER_SORT_ROWS, &record,
		      "the jobs launch of matrices with bytes elsewhere");
	wide.offsets[ROUTER_UP] += LINEAR_OFFSET_ALIGNMENT_BYTES;
	expect_refused(&wide, true,
		       "an up matrix that still ends behind the range");
	case_make(&wide, ROUTER_SORT_ROWS, LINEAR_ORDER_FIXED);
	wide.description.gate_up_bytes_elsewhere = wide.gate_up_byte_count;
	expect_refused(&wide, true, "a gate matrix wholly elsewhere");
}

struct cone_case {
	struct linear_cone cone;
	struct linear_range picks;
	uint32_t rows, kernel;
};

MUST_CHECK static result_status cone_prepare(const struct cone_case *wide,
					     struct kernel_launch *launch)
{
	const struct moe_dispatch_kernels kernels = { .wide_cone =
							      wide->kernel };
	return router_wide_cone_prepare(&wide->cone, wide->picks, wide->rows,
					UINT64_MAX, &kernels, launch);
}

static void test_cone(void)
{
	const struct cone_case good = {
		.cone = { .step = { FIRST_OFFSET,
				    STEP_BLOCK_BYTES_VALUE +
					    (uint64_t)CONE_ROWS *
						    STEP_ROW_BYTES_VALUE },
			  .decoder_layer = CONE_LAYER },
		.picks = { FIRST_OFFSET + STEP_BLOCK_BYTES_VALUE +
				   (uint64_t)CONE_ROWS * STEP_ROW_BYTES_VALUE,
			   (uint64_t)CONE_ROWS * MOE_DISPATCH_MOST_PICKS *
				   ROUTER_PICK_BYTES },
		.rows = CONE_ROWS,
		.kernel = WIDE_CONE_HANDLE
	};
	struct kernel_launch launch, before;
	struct router_wide_cone_arguments record = { 0 };
	memset(&launch, POISON_BYTE, sizeof(launch));
	before = launch;
	struct cone_case wrong[] = { good, good, good, good, good, good };
	uint32_t at = 0;
	wrong[at++].rows = 0;
	wrong[at++].rows = STEP_WIDE_MOST_ROWS + 1u;
	wrong[at++].cone.decoder_layer = STEP_ROW_CONE_MASK + 1u;
	wrong[at++].cone.step.byte_count--;
	wrong[at++].picks.byte_count--;
	wrong[at++].kernel = BACKEND_NO_KERNEL;
	for (uint32_t which = 0; which < at; which++)
		expect(cone_prepare(&wrong[which], &launch) ==
				       STATUS_INVALID_ARGUMENT &&
			       memcmp(&launch, &before, sizeof(launch)) == 0,
		       "the cone's prepare refuses");
	expect(cone_prepare(&good, &launch) == STATUS_OK,
	       "the cone's launch is accepted");
	memcpy(&record, launch.argument, sizeof(record));
	expect(launch.kernel == WIDE_CONE_HANDLE &&
		       launch.grid[DIMENSION_X] ==
			       blocks_of(CONE_ROWS, ROUTER_CONE_THREADS) &&
		       launch.grid[DIMENSION_Y] == 1 &&
		       launch.block[DIMENSION_X] == ROUTER_CONE_THREADS &&
		       launch.argument_byte_count == sizeof(record) &&
		       record.picks_offset == good.picks.byte_offset &&
		       record.step_offset == good.cone.step.byte_offset &&
		       record.row_count == CONE_ROWS &&
		       record.decoder_layer == CONE_LAYER,
	       "the cone's launch: a row a thread over the picks and the step's rows");
}

int main(void)
{
	test_accepted();
	test_refused();
	test_cone();
	test_bytes_elsewhere();
	(void)puts(failures == 0 ? "router_wide_prepare_test PASS" :
				   "router_wide_prepare_test FAILED");
	return failures == 0 ? 0 : 1;
}
