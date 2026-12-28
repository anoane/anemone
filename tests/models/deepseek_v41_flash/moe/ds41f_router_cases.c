/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_router_cases.c: the wide select's test cases (ds41f_router_cases.h). Test support: no part of the engine. */
#include <string.h>

#include "models/deepseek_v41_flash/moe/ds41f_router_cases.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define EXPERTS DS41F_EXPERTS
#define PICKS DS41F_EXPERTS_PER_ROW
#define TABLE_ENTRIES (DS41F_EXPERTS * DS41F_EXPERT_MATRICES)
enum made_up_handle {
	SELECT_HANDLE = 17,
	WIDE_SELECT_HANDLE,
	WIDE_COUNT_HANDLE,
	WIDE_PLACE_HANDLE,
	WIDE_JOBS_HANDLE,
	WIDE_SMALL_HANDLE
};

/* The model's experts, 2304 by 5120 and back at 4 bits, as ds41f_router_test lays them out. */
#define INNER_SIZE 2304u
#define HIDDEN_SIZE 5120u
#define E2M1_BITS_PER_WEIGHT 4u
#define EXPERT_MATRIX_BYTES 6266880ull
#define EXPERT_WEIGHTS_BYTES 7219445760ull
#define FIRST_OFFSET \
	8589934592ull /* 2^33: every offset of the test is beyond 32 bits */

#define SORT_THREADS 384u /* rows of a block of the count and the place */
#define RECORD_BYTES 120u
#define ROUTER_ROW_BYTES 1536u /* float32 [384], uint32 [384] */
#define PICK_ROW_BYTES 48u /* six picks of 8 bytes, six sorted pairs of 8 */
#define RUNS_BYTES 3072u
#define TILE_BYTES 32u
#define TILE_PAIRS 64u
#define JOB_BYTES 96u
#define JOB_PAIRS 8u
#define JOB_SLACK           \
	((JOB_PAIRS - 1u) * \
	 EXPERTS) /* the ragged last job of every expert at most */
enum launch_dimension { DIMENSION_X, DIMENSION_Y, DIMENSION_Z };

uint32_t ds41f_test_router_tiles_of(uint32_t row_count)
{
	return (row_count * PICKS + TILE_PAIRS - 1u) / TILE_PAIRS + EXPERTS;
}

/* The job table of row_count rows: a job a pair at most, and the pairs in eights with every expert's ragged last. */
uint32_t ds41f_test_router_jobs_of(uint32_t row_count)
{
	const uint32_t pairs = row_count * PICKS,
		       bound = (pairs + JOB_SLACK) / JOB_PAIRS;
	return pairs < bound ? pairs : bound;
}

struct linear_range *
ds41f_test_router_range_of(struct ds41f_test_router_case *test_case,
			   enum ds41f_test_router_range range)
{
	struct router_wide_description *const description =
		&test_case->description;
	struct linear_range *const ranges[DS41F_TEST_ROUTER_RANGE_COUNT] = {
		&description->expert_weights, &description->step,
		&description->scores,	      &description->bias,
		&description->offsets,	      &description->affinities,
		&description->picks,	      &description->counts,
		&description->pairs,	      &description->runs,
		&description->tiles,	      &description->jobs
	};
	return ranges[range];
}

void ds41f_test_router_case_make(struct ds41f_test_router_case *test_case,
				 uint32_t row_count,
				 enum linear_order_code order)
{
	const uint64_t rows = row_count,
		       sort_blocks =
			       (row_count + SORT_THREADS - 1u) / SORT_THREADS;
	const uint64_t byte_counts[DS41F_TEST_ROUTER_RANGE_COUNT] = {
		EXPERT_WEIGHTS_BYTES,
		STEP_BLOCK_BYTES_VALUE,
		rows * ROUTER_ROW_BYTES,
		ROUTER_ROW_BYTES,
		DS41F_EXPERT_OFFSETS_BYTES,
		rows * ROUTER_ROW_BYTES,
		rows * PICK_ROW_BYTES,
		sort_blocks * ROUTER_ROW_BYTES,
		rows * PICK_ROW_BYTES,
		RUNS_BYTES,
		(uint64_t)ds41f_test_router_tiles_of(row_count) * TILE_BYTES,
		(uint64_t)ds41f_test_router_jobs_of(row_count) * JOB_BYTES
	};
	uint64_t cursor = FIRST_OFFSET;
	memset(test_case, 0, sizeof(*test_case));
	for (uint32_t range = 0; range < DS41F_TEST_ROUTER_RANGE_COUNT;
	     range++) {
		*ds41f_test_router_range_of(
			test_case, (enum ds41f_test_router_range)range) =
			(struct linear_range){ cursor, byte_counts[range] };
		cursor += byte_counts[range];
	}
	test_case->arena_byte_count = cursor;
	test_case->description.gate_up_shape =
		(struct matrix_shape_record){ INNER_SIZE, HIDDEN_SIZE,
					      E2M1_BITS_PER_WEIGHT, 0 };
	test_case->description.down_shape =
		(struct matrix_shape_record){ HIDDEN_SIZE, INNER_SIZE,
					      E2M1_BITS_PER_WEIGHT, 0 };
	test_case->description.weight_format = WEIGHT_FORMAT_E2M1_SCALED;
	test_case->description.order = order;
	test_case->description.row_count = row_count;
	for (uint32_t entry = 0; entry < TABLE_ENTRIES; entry++) {
		test_case->offsets[entry] =
			FIRST_OFFSET + (uint64_t)entry * EXPERT_MATRIX_BYTES;
	}
	test_case->description.expert_offsets = test_case->offsets;
	test_case->kernels = (struct ds41f_router_kernels_record){
		SELECT_HANDLE,
		{ WIDE_SELECT_HANDLE, WIDE_COUNT_HANDLE, WIDE_PLACE_HANDLE,
		  WIDE_JOBS_HANDLE, WIDE_SMALL_HANDLE, BACKEND_NO_KERNEL },
		BACKEND_NO_KERNEL
	};
}

MUST_CHECK result_status
ds41f_test_router_case_prepare(const struct ds41f_test_router_case *test_case,
			       struct kernel_launch *launches)
{
	return router_wide_prepare(&test_case->description,
				   test_case->arena_byte_count,
				   &test_case->kernels.dispatch, launches);
}

/* test_small_launches' check: for 1 to 384 rows, the select and one block of the small kernel of the wide
 * prepare's record; more rows refused. */
void ds41f_test_router_small_launches_check(
	ds41f_test_router_small_prepare *prepare,
	ds41f_test_router_compare *compare,
	ds41f_test_router_expectation *expect)
{
	static const uint32_t row_counts[] = { 1, 8, 12, 48, 64, 383, 384 };
	static struct ds41f_test_router_case test_case;
	struct kernel_launch launches[ROUTER_WIDE_LAUNCH_COUNT],
		wide[ROUTER_WIDE_LAUNCH_COUNT];
	for (size_t index = 0; index < COUNT_OF(row_counts); index++) {
		const uint32_t row_count = row_counts[index];
		ds41f_test_router_case_make(&test_case, row_count,
					    LINEAR_ORDER_REFERENCE);
		const bool accepted = ds41f_test_router_case_prepare(
					      &test_case, wide) == STATUS_OK &&
				      prepare(&test_case.description,
					      test_case.arena_byte_count,
					      &test_case.kernels.dispatch,
					      launches) == STATUS_OK;
		expect(accepted, "both accepted");
		if (!accepted) {
			continue;
		}
		expect(compare(&launches[0], &wide[0], sizeof(launches[0])) ==
				       0 &&
			       launches[1].kernel == WIDE_SMALL_HANDLE &&
			       launches[1].grid[DIMENSION_X] == 1 &&
			       launches[1].grid[DIMENSION_Y] == 1 &&
			       launches[1].block[DIMENSION_X] == SORT_THREADS &&
			       compare(launches[1].argument, wide[0].argument,
				       RECORD_BYTES) == 0,
		       "the wide select, then one block of the small kernel with the same record");
	}
	ds41f_test_router_case_make(&test_case, SORT_THREADS + 1u,
				    LINEAR_ORDER_REFERENCE);
	expect(prepare(&test_case.description, test_case.arena_byte_count,
		       &test_case.kernels.dispatch,
		       launches) == STATUS_INVALID_ARGUMENT,
	       "more rows than a sort block refused");
}
