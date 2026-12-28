/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * moe_dispatch.h: the MoE dispatch of the wide router: the wide select's picks counted, placed and made jobs, its
 * description, launches, kernels' handles and prepares, and the expert table's checks the thin select shares.
 */
#ifndef MOE_DISPATCH_H
#define MOE_DISPATCH_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/library/block_scaled_linear/linear.h"
#include "engine/program/arena_range.h"
#include "engine/formats/weights/weight_format_seam.h"
#include "engine/program/numerics.h"
#include "common/status.h"
#include "engine/backend/backend_seam.h"

/* The wide dispatch's handles on one card: the wide select's, the count's, the place's, the jobs', the small form's
 * (the count, the place and the jobs of at most ROUTER_SORT_ROWS rows in one launch) and the prefill cone's. */
struct moe_dispatch_kernels {
	uint32_t wide_select;
	uint32_t wide_count;
	uint32_t wide_place;
	uint32_t wide_jobs;
	uint32_t wide_small;
	uint32_t wide_cone;
};

enum router_wide_launch {
	ROUTER_WIDE_SELECT_LAUNCH =
		0, /* router_wide_select: scores to affinities and picks */
	ROUTER_WIDE_COUNT_LAUNCH = 1, /* router_wide_count: picks to counts */
	ROUTER_WIDE_PLACE_LAUNCH =
		2, /* router_wide_place: picks, counts to pairs, runs, tiles */
	ROUTER_WIDE_JOBS_LAUNCH =
		3, /* router_wide_jobs: pairs, runs to the job table */
	ROUTER_WIDE_LAUNCH_COUNT = 4
};
struct router_wide_description {
	const uint64_t
		*expert_offsets; /* [384][3]: what the arena holds at offsets */
	struct linear_range
		step; /* read: the step block, or a view's (model_program.h) */
	struct linear_range scores; /* read: router scores [row_count][384] */
	struct linear_range bias; /* read: float32 [384] */
	struct linear_range offsets; /* read: expert offsets [384][3] */
	struct linear_range
		expert_weights; /* holds every matrix the table names */
	struct linear_range affinities; /* written: float32 [row_count][384] */
	struct linear_range
		picks; /* scratch: struct router_pick [row_count][6] */
	struct linear_range
		counts; /* scratch: uint32 [ceil(row_count / 384)][384] */
	struct linear_range pairs; /* written: struct wide_pair [6 row_count] */
	struct linear_range runs; /* written: struct wide_run [384] */
	struct linear_range
		tiles; /* written: struct wide_expert_tile [the tiles of row_count] */
	struct linear_range
		jobs; /* written: struct expert_job_record [the jobs of row_count] */
	struct matrix_shape_record
		gate_up_shape; /* of the gate and of the up matrix of every expert */
	struct matrix_shape_record down_shape;
	enum weight_format_code
		weight_format; /* E2M1 or EXL3; product preparation stays separately selected */
	enum linear_order_code order;
	uint32_t row_count;
	uint32_t reserved_zero;
	uint64_t gate_up_bytes_elsewhere; /* of a gate or up matrix's stored bytes, those outside it: a layer's one
					    suh (0: each matrix whole) */
};
/* launches_out: ROUTER_WIDE_LAUNCH_COUNT launches, run in their order. */
MUST_CHECK result_status router_wide_prepare(
	const struct router_wide_description *description,
	uint64_t arena_byte_count, const struct moe_dispatch_kernels *kernels,
	struct kernel_launch *launches_out);
/* The same of at most ROUTER_SORT_ROWS rows in ROUTER_WIDE_SMALL_LAUNCH_COUNT launches: the select,
 * then router_wide_small (the count, the place and the jobs in one block: the same picks, affinities, pairs,
 * runs, tiles and jobs; the counts scratch unwritten). More rows: STATUS_INVALID_ARGUMENT. */
#define ROUTER_WIDE_SMALL_LAUNCH_COUNT 2u
MUST_CHECK result_status router_wide_small_prepare(
	const struct router_wide_description *description,
	uint64_t arena_byte_count, const struct moe_dispatch_kernels *kernels,
	struct kernel_launch *launches_out);
/* The prefill cone's launch over the picks of all the call's rows: behind their selects, in front of the counts
 * (moe_dispatch_records.h, struct router_wide_cone_arguments). */
MUST_CHECK result_status router_wide_cone_prepare(
	const struct linear_cone *cone, struct linear_range picks,
	uint32_t row_count, uint64_t arena_byte_count,
	const struct moe_dispatch_kernels *kernels,
	struct kernel_launch *launch_out);
bool router_counts_are_valid(const char *what, bool rows_are_valid,
			     uint32_t most_rows, uint32_t pick_count,
			     enum weight_format_code weight_format,
			     const struct matrix_shape_record *gate_up_shape,
			     const struct matrix_shape_record *down_shape,
			     enum linear_order_code order,
			     enum linear_order_code most_order,
			     uint64_t gate_up_bytes_elsewhere,
			     uint64_t *gate_up_byte_count,
			     uint64_t *down_byte_count);
uint64_t router_last_offset(const uint64_t *expert_offsets,
			    uint32_t expert_count, bool is_down,
			    uint64_t weights_end,
			    const struct matrix_shape_record *shape,
			    uint64_t byte_count);
bool router_offsets_are_valid(const char *what, const uint64_t *expert_offsets,
			      uint32_t expert_count, uint64_t weights_offset,
			      uint64_t gate_up_last_offset,
			      uint64_t down_last_offset);

#endif
