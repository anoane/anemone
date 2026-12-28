/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * moe_dispatch_records.h: the wide dispatch's records, names, sizes and bounds: its arguments, the picks, the matrices
 * of an expert, the threads, sort rows, tiles and jobs. C11 and CUDA.
 */
#ifndef MOE_DISPATCH_RECORDS_H
#define MOE_DISPATCH_RECORDS_H

#include <stdint.h>

#include "engine/library/block_scaled_linear/expert_tile_records.h"
#include "engine/program/step_records.h"
#include "common/record_layout.h"
#include "engine/library/product_records.h"

/* The dispatch's own numbers (a model's instance holds its numbers equal to them: the first model's in its
 * router): the experts a layer routes over and a row's picks at most, which its arrays and checks are
 * sized by, an expert's matrices (gate, up and down: the job table's), and the bytes of a row of float32 scores (or of
 * the bias) and of a layer's uint64 expert offsets */
#define MOE_DISPATCH_MOST_EXPERTS 384u
#define MOE_DISPATCH_MOST_PICKS 6u
#define MOE_DISPATCH_EXPERT_MATRICES 3u
#define MOE_DISPATCH_ROW_BYTES ((uint64_t)MOE_DISPATCH_MOST_EXPERTS * 4u)
#define MOE_DISPATCH_OFFSETS_BYTES                                            \
	((uint64_t)MOE_DISPATCH_MOST_EXPERTS * MOE_DISPATCH_EXPERT_MATRICES * \
	 8u)
#define KERNEL_ROUTER_WIDE_SELECT "router_wide_select"
#define KERNEL_ROUTER_WIDE_COUNT "router_wide_count"
#define KERNEL_ROUTER_WIDE_PLACE "router_wide_place"
#define KERNEL_ROUTER_WIDE_JOBS "router_wide_jobs"
#define KERNEL_ROUTER_WIDE_SMALL "router_wide_small"
#define KERNEL_ROUTER_WIDE_CONE "router_wide_cone"
#define ROUTER_WIDE_ARGUMENT_BYTES 120u
#define ROUTER_WIDE_CONE_ARGUMENT_BYTES 24u
#define ROUTER_PICK_BYTES 8u
#define ROUTER_THREADS 256u /* a warp for each row a launch takes */
#define ROUTER_CONE_THREADS 128u /* a row each */
#define ROUTER_SORT_ROWS \
	384u /* ours: of a block of the count and the place, a row a thread */
/* The expert tiles of a wide select of row_count rows: each run cut in 64s, the last ragged (expert_tile_records.h). */
#define ROUTER_WIDE_TILES(row_count)                                      \
	(((row_count) * MOE_DISPATCH_MOST_PICKS + WIDE_TILE_PAIRS - 1u) / \
		 WIDE_TILE_PAIRS +                                        \
	 MOE_DISPATCH_MOST_EXPERTS)
/* The jobs of a wide select of row_count rows: an expert's run of n pairs takes ceil(n / 8), so 6 R pairs over the 384
 * experts take at most (6 R + 7 * 384) / 8 of them, and never more than one a pair. */
#define ROUTER_WIDE_JOB_BOUND(row_count)                            \
	(((row_count) * MOE_DISPATCH_MOST_PICKS +                   \
	  (LINEAR_MAXIMUM_ROWS - 1u) * MOE_DISPATCH_MOST_EXPERTS) / \
	 LINEAR_MAXIMUM_ROWS)
#define ROUTER_WIDE_JOBS(row_count)                         \
	((row_count) * MOE_DISPATCH_MOST_PICKS <            \
			 ROUTER_WIDE_JOB_BOUND(row_count) ? \
		 (row_count) * MOE_DISPATCH_MOST_PICKS :    \
		 ROUTER_WIDE_JOB_BOUND(row_count))
enum router_matrix {
	ROUTER_GATE,
	ROUTER_UP,
	ROUTER_DOWN
}; /* an expert's 3 entries */

struct router_pick { /* picks [row][6]: a row's experts by slot, ascending */
	uint32_t expert;
	float route_weight;
};

struct router_wide_arguments {
	uint64_t step_offset; /* read: struct step_block, of the step area or a view */
	uint64_t scores_offset; /* read: router scores [row_count][384] */
	uint64_t bias_offset; /* read: float32 [384] */
	uint64_t expert_offsets_offset; /* read: expert offsets [384][3] of the layer */
	uint64_t affinities_offset; /* written: float32 [row_count][384], of the live rows */
	uint64_t picks_offset; /* scratch: struct router_pick [row_count][6] */
	uint64_t counts_offset; /* scratch: uint32 [ceil(row_count / 384)][384] */
	uint64_t pairs_offset; /* written: struct wide_pair [6 row_count] */
	uint64_t runs_offset; /* written: struct wide_run [384] */
	uint64_t tiles_offset; /* written: struct wide_expert_tile [the tiles above] */
	uint64_t jobs_offset; /* written: struct expert_job_record [the jobs above] */
	uint64_t weights_offset; /* as the select's */
	uint64_t gate_up_last_offset;
	uint64_t down_last_offset;
	uint32_t row_count; /* the program's: 1 to STEP_WIDE_MOST_ROWS */
	uint32_t reference_order; /* 0 or 1 */
};
/* router_wide_cone, between the selects of all the call's rows and the counts, where the layer is of the prefill cone:
 * a row that STEP_ROW_CONE_SKIPS leaves alone there (step_records.h) loses its picks, so that no table holds a pair of
 * it. Which rows those are is in the rows' flags alone. */
struct router_wide_cone_arguments {
	uint64_t picks_offset; /* struct router_pick [row_count][6]: written for a row left alone */
	uint64_t step_offset; /* read: struct step_block, struct step_row_record [row_count] behind it */
	uint32_t row_count;
	uint32_t decoder_layer; /* counted from the decoder's first */
};
RECORD_HAS(router_wide_cone_arguments, ROUTER_WIDE_CONE_ARGUMENT_BYTES);
RECORD_HAS(router_pick, ROUTER_PICK_BYTES);
RECORD_HAS(router_wide_arguments, ROUTER_WIDE_ARGUMENT_BYTES);
RECORD_HOLDS(ROUTER_THREADS == LINEAR_MAXIMUM_ROWS * LINEAR_THREADS_PER_WARP &&
	     ROUTER_DOWN + 1u == MOE_DISPATCH_EXPERT_MATRICES);
RECORD_HOLDS(ROUTER_SORT_ROWS == MOE_DISPATCH_MOST_EXPERTS &&
	     ROUTER_SORT_ROWS % LINEAR_THREADS_PER_WARP == 0);

#endif
