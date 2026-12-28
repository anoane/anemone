/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_dense.h: the launches of a dense FITQ 2.0 matrix (fitq2_dense_records.h): the rows' operands, then the
 * products. The plain products take every code, shape and row count on every class of card; the fast ones
 * (kernel_fitq2_dense_fast.cuh) every code and row count of a matrix of up to 8,192 inputs, every bit of the plain
 * ones. fitq2_dense_plan_of chooses; a plan of its caller's own is a test's or a measurement's. Gate and up of a step
 * have a launch of their own, fitq2_dense_pair_prepare.
 *
 * Contract: linear.h's for prepare functions, ranges and refusals (one error line, STATUS_INVALID_ARGUMENT, the
 * launches untouched). Load-time preparation: nothing is allocated or prepared per token. The workspace holds nothing
 * between two calls: matrices of one card share it.
 */
#ifndef FITQ2_DENSE_H
#define FITQ2_DENSE_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/fitq2/fitq2_dense_records.h"
#include "engine/program/arena_range.h"

#define FITQ2_DENSE_LAUNCHES 2u /* the most of a call */

struct fitq2_dense_description {
	/* the matrix as its pack has it: tiles, row scales, then output signs but for FITQ2_DENSE_UNROTATED; its input
	 * signs may lie behind them */
	struct linear_range matrix;
	struct linear_range input_signs; /* float16 [inputs] */
	struct linear_range values; /* bfloat16 [rows][segments x inputs] */
	struct linear_range workspace;
	struct linear_range output; /* [rows][outputs] of the flags' type */
	uint32_t inputs, outputs, segment_count, row_count;
	uint32_t code; /* enum fitq2_code; FITQ2_CODES for plain8 */
	uint32_t flags; /* enum fitq2_dense_flag */
	float step_floor; /* fitq2_moe_step_floor of the norm in front of the rows, or 0: a unit a row */
	uint32_t arithmetic_class; /* backend_seam.h's, of the card */
	bool is_plain; /* the plain products, where fast ones would do */
};
/* The products' form: a run's rows by 8 (0: the plain ones) and a part's activation blocks */
struct fitq2_dense_plan {
	uint32_t groups, part_blocks;
};

/* The bytes of a matrix from its tiles to its output signs; 0 for a code or a shape the launches do not take */
uint64_t fitq2_dense_matrix_byte_count(uint32_t code, uint32_t inputs,
				       uint32_t outputs, uint32_t flags);
/* The workspace a call of rows takes: what an arena sets aside */
uint64_t fitq2_dense_workspace_byte_count(uint32_t rows, uint32_t segment_count,
					  uint32_t inputs);
/* The plan of a call, and whether the launches take a plan for it: the parts' sums need room behind the workspace */
struct fitq2_dense_plan
fitq2_dense_plan_of(const struct fitq2_dense_description *description);
bool fitq2_dense_plan_fits(const struct fitq2_dense_description *description,
			   struct fitq2_dense_plan plan);
MUST_CHECK result_status fitq2_dense_prepare(
	const struct fitq2_dense_description *description,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card,
	struct kernel_launch launches_out[FITQ2_DENSE_LAUNCHES],
	uint32_t *launch_count_out);
/* The same by a plan that fits */
MUST_CHECK result_status fitq2_dense_prepare_as(
	const struct fitq2_dense_description *description,
	struct fitq2_dense_plan plan, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[FITQ2_DENSE_LAUNCHES],
	uint32_t *launch_count_out);

/* Gate and up in one launch, which makes the rows' operands itself: up to eight rows behind a norm, a code from fq2 on
 * and one shape for both. fitq2_dense_pair_fits says whether it takes a call. */
struct fitq2_dense_pair {
	struct fitq2_dense_description
		gate; /* its workspace: the sums of both matrices' parts, as many as fit */
	struct linear_range up_matrix, up_input_signs, up_output;
	/* fitq2_dense_pair_counter_byte_count of the outputs: zero before the first call and behind every one, whatever
	 * its rows; no other launch writes there */
	struct linear_range counters;
};
uint64_t fitq2_dense_pair_counter_byte_count(uint32_t outputs);
bool fitq2_dense_pair_fits(const struct fitq2_dense_pair *pair);
/* part_blocks: a part's activation blocks, 0 for the measured cut */
MUST_CHECK result_status fitq2_dense_pair_prepare(
	const struct fitq2_dense_pair *pair, uint32_t part_blocks,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card, struct kernel_launch *launch_out);

#endif
