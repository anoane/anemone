/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_router_cases.h: the wide select's test cases on DeepSeek-V4.1-Flash's experts, for ds41f_moe_dispatch_test
 * and the quality case router_failure. Test support: no part of the engine.
 *
 * Contract:
 *   - ds41f_test_router_case_make makes an accepted description of row_count rows in the order given: every range
 *     one behind another from FIRST_OFFSET on, the experts' matrices first, the arena ending with the last range;
 *     the table every matrix of every expert one behind another. ds41f_test_router_case_prepare is its
 *     router_wide_prepare; ds41f_test_router_range_of names one of its ranges.
 *   - ds41f_test_router_tiles_of and ds41f_test_router_jobs_of are the tile and job counts of row_count rows.
 *   - ds41f_test_router_small_launches_check is the small wide select's check: for 1 to 384 rows, prepare (the
 *     engine's router_wide_small_prepare) gives the select and one block of the small kernel with the wide
 *     prepare's record, compared by compare (memcmp) only where both are accepted; more rows than a sort block
 *     are refused. Each condition goes to expect.
 */
#ifndef DS41F_ROUTER_CASES_H
#define DS41F_ROUTER_CASES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/program/numerics.h"
#include "engine/program/arena_range.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/moe/ds41f_router.h"
#include "engine/library/moe/moe_dispatch.h"
#include "models/deepseek_v41_flash/moe/ds41f_router_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "common/status.h"
#include "engine/formats/weights/weight_format_seam.h"
#include "engine/library/block_scaled_linear/expert_tile_records.h"

enum ds41f_test_router_range {
	DS41F_TEST_ROUTER_WEIGHTS_RANGE,
	DS41F_TEST_ROUTER_STEP_RANGE,
	DS41F_TEST_ROUTER_SCORES_RANGE,
	DS41F_TEST_ROUTER_BIAS_RANGE,
	DS41F_TEST_ROUTER_OFFSETS_RANGE,
	DS41F_TEST_ROUTER_AFFINITIES_RANGE,
	DS41F_TEST_ROUTER_PICKS_RANGE,
	DS41F_TEST_ROUTER_COUNTS_RANGE,
	DS41F_TEST_ROUTER_PAIRS_RANGE,
	DS41F_TEST_ROUTER_RUNS_RANGE,
	DS41F_TEST_ROUTER_TILES_RANGE,
	DS41F_TEST_ROUTER_JOBS_RANGE,
	DS41F_TEST_ROUTER_RANGE_COUNT
};

struct ds41f_test_router_case {
	struct router_wide_description description;
	struct ds41f_router_kernels_record kernels;
	uint64_t offsets[DS41F_EXPERTS * DS41F_EXPERT_MATRICES];
	uint64_t arena_byte_count;
};

typedef MUST_CHECK result_status ds41f_test_router_small_prepare(
	const struct router_wide_description *description,
	uint64_t arena_byte_count, const struct moe_dispatch_kernels *kernels,
	struct kernel_launch *launches_out);
typedef int ds41f_test_router_compare(const void *first, const void *second,
				      size_t byte_count);
typedef void ds41f_test_router_expectation(bool condition, const char *what);

uint32_t ds41f_test_router_tiles_of(uint32_t row_count);
uint32_t ds41f_test_router_jobs_of(uint32_t row_count);
struct linear_range *
ds41f_test_router_range_of(struct ds41f_test_router_case *test_case,
			   enum ds41f_test_router_range range);
void ds41f_test_router_case_make(struct ds41f_test_router_case *test_case,
				 uint32_t row_count,
				 enum linear_order_code order);
MUST_CHECK result_status
ds41f_test_router_case_prepare(const struct ds41f_test_router_case *test_case,
			       struct kernel_launch *launches);
void ds41f_test_router_small_launches_check(
	ds41f_test_router_small_prepare *prepare,
	ds41f_test_router_compare *compare,
	ds41f_test_router_expectation *expect);

#endif
