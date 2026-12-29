/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_launch_cover.c: the work a launch of FITQ 2.0's kernels covers (fitq2_launch_cover.h). */
#include "engine/library/fitq2/fitq2_launch_cover.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/library/fitq2/fitq2_dense_records.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
#include "engine/library/fitq2/fitq2_table_records.h"
#include "engine/library/moe/moe_dispatch_records.h"

#define BLOCK 128u /* values of an activation block, outputs of a part */
#define WARP 32u
#define PLAIN_ROWS 4u /* of a block of the plain products */
#define DECIMAL 10
#define RUN_NAME "_rows_"
#define CELLS_NAME "_cells"
#define SORTED_NAME "_sorted"
#define PAIR_NAME "_pair"

enum { COLUMNS, LINES, DEPTH }; /* a grid's dimensions */

struct cover {
	uint64_t columns, rows, depth, threads;
};

static uint64_t parts_of(uint64_t work, uint64_t part)
{
	return (work + part - 1u) / part;
}

/* What the grid's columns run over, and its rows */
enum over { OVER_INNER, OVER_HIDDEN, OVER_PASS, OVER_ROWS, OVER_ROW_VALUES };
enum lines { ONE_LINE, A_ROW, A_TILE, A_TILE_AND_REST, A_RUN_OF_A_TILE };

/* A kernel of the routed experts by the beginning of its name, the longer names first. A block takes `share` of what
 * its columns run over, by `split` inputs (0: all of them), for `matrices` side by side; `more` columns on top */
struct moe_kernel {
	const char *begins;
	enum over over;
	uint32_t share, matrices, split, more;
	enum lines lines;
	uint32_t warps; /* of a block; 0: one a block of the slice */
};
static const struct moe_kernel moe_kernels[] = {
	{ "fitq2_moe_operands", OVER_ROWS, 1, 1, 0, 1, ONE_LINE, 10 },
	{ "fitq2_moe_products", OVER_PASS, BLOCK, 1, 0, 0, A_RUN_OF_A_TILE, 8 },
	{ "fitq2_moe_combine", OVER_ROW_VALUES, 4 * BLOCK, 1, 0, 0, ONE_LINE,
	  4 },
	{ "fitq2_chunk_operands", OVER_ROWS, 1, 1, 0, 0, ONE_LINE, 10 },
	{ "fitq2_chunk_gate_up_", OVER_INNER, BLOCK, 1, 0, 0, A_TILE, 4 },
	{ "fitq2_chunk_down_held_", OVER_HIDDEN, 8 * BLOCK, 1, 0, 0, A_TILE,
	  4 },
	{ "fitq2_chunk_down_few_", OVER_HIDDEN, 8 * BLOCK, 1, 0, 0, A_TILE, 4 },
	{ "fitq2_chunk_down_", OVER_HIDDEN, BLOCK, 1, 0, 0, A_TILE, 4 },
	{ "fitq2_slice_gate_up_", OVER_INNER, BLOCK, 1, 0, 0, A_TILE, 4 },
	{ "fitq2_slice_down_", OVER_HIDDEN, 8 * BLOCK, 1, 0, 0, A_TILE, 4 },
	{ "fitq2_chunk_combine", OVER_ROW_VALUES, 4 * BLOCK, 1, 0, 0, ONE_LINE,
	  4 },
	/* a wide step's: a gate and up block has half the inputs */
	{ "fitq2_wide_step_gate_up_", OVER_INNER, BLOCK, 1, 20 * BLOCK, 0,
	  A_TILE, 4 },
	{ "fitq2_wide_step_down_", OVER_HIDDEN, 2 * BLOCK, 1, 0, 0, A_TILE, 4 },
	/* the PRO's: a chunk's by the name of their set of codes, then a step's */
	{ "fitq2_pro_gate_up_fq", OVER_INNER, BLOCK, 1, 0, 0, A_TILE, 8 },
	{ "fitq2_pro_gate_up_plain8", OVER_INNER, BLOCK, 1, 0, 0, A_TILE, 8 },
	{ "fitq2_pro_down_fq", OVER_HIDDEN, BLOCK, 1, 0, 0, A_TILE, 4 },
	{ "fitq2_pro_down_plain8", OVER_HIDDEN, BLOCK, 1, 0, 0, A_TILE, 4 },
	{ "fitq2_pro_operands", OVER_ROW_VALUES, 8 * BLOCK, 1, 0, 1, ONE_LINE,
	  8 },
	{ "fitq2_pro_job_operands", OVER_ROW_VALUES, 8 * BLOCK, 1, 0, 1,
	  ONE_LINE, 8 },
	{ "fitq2_pro_job_sum", OVER_HIDDEN, BLOCK, 1, 0, 0, A_ROW, 6 },
	{ "fitq2_pro_gate_up", OVER_INNER, BLOCK, 2, 8 * BLOCK, 0, A_TILE, 8 },
	{ "fitq2_pro_down", OVER_HIDDEN, BLOCK, 1, 8 * BLOCK, 0, A_TILE, 8 },
	/* a CMP's step by rows */
	{ "fitq2_rows_gate", OVER_INNER, BLOCK, 1, 8 * BLOCK, 0, A_TILE, 4 },
	{ "fitq2_rows_quarter_gate", OVER_INNER, BLOCK, 1, 8 * BLOCK, 0, A_TILE,
	  4 },
	{ "fitq2_rows_wide_gate", OVER_INNER, BLOCK, 1, 8 * BLOCK, 0, A_TILE,
	  4 },
	{ "fitq2_rows_short_down", OVER_HIDDEN, BLOCK, 1, 0, 0, A_TILE_AND_REST,
	  0 },
	{ "fitq2_rows_wide_short_down", OVER_HIDDEN, BLOCK, 1, 0, 0,
	  A_TILE_AND_REST, 0 },
	{ "fitq2_rows_down", OVER_HIDDEN, BLOCK, 1, 0, 0, A_TILE_AND_REST, 6 },
	{ "fitq2_rows_quarter_down", OVER_HIDDEN, BLOCK, 1, 0, 0,
	  A_TILE_AND_REST, 6 },
	{ "fitq2_rows_wide_down", OVER_HIDDEN, BLOCK, 1, 0, 0, A_TILE_AND_REST,
	  6 },
	/* the same with a digit a lane */
	{ "fitq2_rows_digit_gate", OVER_INNER, BLOCK, 1, 8 * BLOCK, 0, A_TILE,
	  4 },
	{ "fitq2_rows_digit_quarter_gate", OVER_INNER, BLOCK, 1, 8 * BLOCK, 0,
	  A_TILE, 4 },
	{ "fitq2_rows_digit_short_down", OVER_HIDDEN, BLOCK, 1, 0, 0,
	  A_TILE_AND_REST, 0 },
	{ "fitq2_rows_digit_down", OVER_HIDDEN, BLOCK, 1, 0, 0, A_TILE_AND_REST,
	  6 },
	{ "fitq2_rows_digit_quarter_down", OVER_HIDDEN, BLOCK, 1, 0, 0,
	  A_TILE_AND_REST, 6 },
	/* two rows of a job a read */
	{ "fitq2_rows_twos_gate_", OVER_INNER, BLOCK, 1, 8 * BLOCK, 0, A_TILE,
	  4 },
	{ "fitq2_rows_twos_short_down_", OVER_HIDDEN, BLOCK, 1, 0, 0,
	  A_TILE_AND_REST, 0 },
	/* a whole matrix's down of these sets in three warps */
	{ "fitq2_rows_twos_down_fq0p75_fq1p25", OVER_HIDDEN, BLOCK, 1, 0, 0,
	  A_TILE_AND_REST, 3 },
	{ "fitq2_rows_twos_down_fq1_fq1p5", OVER_HIDDEN, BLOCK, 1, 0, 0,
	  A_TILE_AND_REST, 3 },
	{ "fitq2_rows_twos_down_fq1p25_fq1p75", OVER_HIDDEN, BLOCK, 1, 0, 0,
	  A_TILE_AND_REST, 3 },
	{ "fitq2_rows_twos_down_fq1p5_fq2", OVER_HIDDEN, BLOCK, 1, 0, 0,
	  A_TILE_AND_REST, 3 },
	{ "fitq2_rows_twos_down_", OVER_HIDDEN, BLOCK, 1, 0, 0, A_TILE_AND_REST,
	  6 }
};

static bool moe_cover_of(const char *name, const struct kernel_launch *launch,
			 uint32_t hidden, struct cover *cover)
{
	const struct moe_kernel *kernel = NULL;
	for (uint32_t at = 0;
	     at < sizeof(moe_kernels) / sizeof(moe_kernels[0]) &&
	     kernel == NULL;
	     at++)
		if (strncmp(name, moe_kernels[at].begins,
			    strlen(moe_kernels[at].begins)) == 0)
			kernel = &moe_kernels[at];
	if (kernel == NULL)
		return false;
	struct fitq2_moe_record record;
	memcpy(&record, launch->argument, sizeof(record));
	const bool is_down =
		kernel->over == OVER_HIDDEN ||
		(kernel->over == OVER_PASS && record.pass == FITQ2_MOE_DOWN);
	const uint64_t inner = record.intermediate,
		       work = kernel->over == OVER_ROWS ?
				      record.row_count :
			      kernel->over == OVER_ROW_VALUES ?
				      (uint64_t)record.row_count * hidden :
			      is_down ? hidden :
					inner,
		       inputs = is_down ? inner : hidden,
		       splits = kernel->split == 0 ?
					1u :
					parts_of(inputs, kernel->split),
		       tile_rows = record.jobs_offset != FITQ2_MOE_NOWHERE &&
						   record.row_count <
							   WIDE_TILE_PAIRS ?
					   record.row_count :
					   WIDE_TILE_PAIRS;
	cover->columns =
		splits * parts_of(work, kernel->share) * kernel->matrices +
		kernel->more;
	cover->rows = kernel->lines == ONE_LINE ? 1u :
		      kernel->lines == A_ROW	? record.row_count :
						  record.tile_count;
	if (kernel->lines == A_RUN_OF_A_TILE)
		cover->rows *= parts_of(tile_rows, PLAIN_ROWS);
	if (kernel->lines == A_TILE_AND_REST &&
	    launch->grid[LINES] == record.tile_count + 1u)
		cover->rows++;
	cover->threads =
		WARP * (kernel->warps != 0 ? kernel->warps : inner / BLOCK);
	return true;
}

static bool dense_cover_of(const char *name, const struct kernel_launch *launch,
			   struct cover *cover)
{
	struct fitq2_dense_record record; /* of a pair, its gate's */
	memcpy(&record, launch->argument, sizeof(record));
	const uint64_t columns = parts_of(record.outputs, BLOCK),
		       blocks = record.inputs / BLOCK,
		       parts = record.part_blocks == 0 ?
				       1u :
				       parts_of(blocks, record.part_blocks);
	const char *const run = strstr(name, RUN_NAME);
	const uint32_t run_rows =
		run == NULL ? PLAIN_ROWS :
			      (uint32_t)strtoul(run + strlen(RUN_NAME), NULL,
						DECIMAL);
	/* each of its kernels is launched with the threads it is built for (support/kernel_limits.h) */
	cover->threads = launch->block[COLUMNS];
	if (strncmp(name, "fitq2_dense_operands",
		    strlen("fitq2_dense_operands")) == 0) {
		cover->columns =
			(uint64_t)record.segment_count * record.row_count +
			(strstr(name, CELLS_NAME) != NULL ? columns * blocks :
							    0u);
		return true;
	}
	if (strstr(name, PAIR_NAME) != NULL) {
		*cover = (struct cover){ columns, parts, FITQ2_MOE_PROJECTIONS,
					 cover->threads };
		return true;
	}
	const uint64_t runs =
		run_rows == 0 ? 0u : parts_of(record.row_count, run_rows);
	const bool is_sorted = strstr(name, SORTED_NAME) != NULL;
	cover->columns = is_sorted ? runs : columns;
	cover->rows = is_sorted ? columns : runs * parts;
	return run != NULL || strcmp(name, "fitq2_dense_products") == 0;
}

/* A table's record names no counts: a block of the grid is a row, whatever their number. */
static bool table_cover_of(const char *name, const struct kernel_launch *launch,
			   struct cover *cover)
{
	*cover = (struct cover){ launch->grid[COLUMNS], launch->grid[LINES], 1u,
				 FITQ2_TABLE_THREADS };
	return strcmp(name, "fitq2_table_values") == 0;
}

bool test_fitq2_launch_covers(const char *function_name,
			      const struct kernel_launch *launch,
			      uint32_t hidden)
{
	static const char family[] = "fitq2_", dense[] = "fitq2_dense_",
			  table[] = "fitq2_table_";
	if (strncmp(function_name, family, sizeof(family) - 1u) != 0)
		return true;
	struct cover cover = { 1u, 1u, 1u, 0 };
	const bool is_known =
		strncmp(function_name, dense, sizeof(dense) - 1u) == 0 ?
			dense_cover_of(function_name, launch, &cover) :
		strncmp(function_name, table, sizeof(table) - 1u) == 0 ?
			table_cover_of(function_name, launch, &cover) :
			moe_cover_of(function_name, launch, hidden, &cover);
	if (is_known && launch->grid[COLUMNS] == cover.columns &&
	    launch->grid[LINES] == cover.rows &&
	    launch->grid[DEPTH] == cover.depth &&
	    launch->block[COLUMNS] == cover.threads &&
	    launch->block[LINES] == 1u && launch->block[DEPTH] == 1u)
		return true;
	(void)printf("%s: %sa grid of %" PRIu32 " by %" PRIu32 " by %" PRIu32
		     " blocks of %" PRIu32 " threads; its record's work takes "
		     "%" PRIu64 " by %" PRIu64 " by %" PRIu64 " of %" PRIu64
		     "\n",
		     function_name, is_known ? "" : "not a kernel known here; ",
		     launch->grid[COLUMNS], launch->grid[LINES],
		     launch->grid[DEPTH], launch->block[COLUMNS], cover.columns,
		     cover.rows, cover.depth, cover.threads);
	return false;
}
