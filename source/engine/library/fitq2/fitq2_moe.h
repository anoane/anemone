/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_moe.h: the launches of a FITQ 2.0 layer's routed experts (fitq2_moe_records.h), a step's from the router's job
 * table and a chunk's from its wide select. The plain ones, for every call and any codes, in order: operands, gate and
 * up with the activation, down, combine. A faster launch comes in fitq2_moe_prepare, in place of some or all of them,
 * for the calls it takes (their rows, the slice, the layer's codes, whether they have the scratch): every bit of the
 * output is the plain launches'.
 *
 * Contract: linear.h's for prepare functions, ranges and refusals (one error line, STATUS_INVALID_ARGUMENT, the
 * launches untouched). Load-time preparation: nothing is allocated or prepared per token. The model's module is
 * kernel_fitq2_moe.cuh over its numbers; a card without it refuses, as does a slice the geometry does not name.
 */
#ifndef FITQ2_MOE_H
#define FITQ2_MOE_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
#include "engine/program/arena_range.h"

/* the most of a call: a chunk's operands, gate and up and then down in six launches each (fitq2_chunk_records.h's sets
 * over all sixteen codes), the rows' sums */
#define FITQ2_MOE_LAUNCHES 14u
#define FITQ2_MOE_MOST_SLICES 3u
/* The most rows of a step whose pairs each read their own matrices; one of more takes a chunk's products, an expert's
 * rows together */
#define FITQ2_MOE_FEW_ROWS 8u

/* A model's numbers: its module, the hidden width, routes a row, the slices of the inner width it has entries for */
struct fitq2_moe_geometry {
	const char *module;
	/* those of a chunk's fast launches (fitq2_chunk.h) */
	const char *chunk_gate_up_module, *chunk_down_module;
	uint32_t hidden;
	uint32_t routes_per_row;
	uint32_t most_step_rows; /* of a call from a job table */
	uint32_t most_rows; /* of any call */
	uint32_t tall_rows; /* of a chunk whose gates and ups go in the longer runs (fitq2_chunk_records.h) */
	uint32_t slices[FITQ2_MOE_MOST_SLICES]; /* 0: none */
};
struct fitq2_moe_description {
	struct linear_range
		jobs; /* a step's: struct expert_job_record [row_count x routes]; empty for a chunk */
	struct linear_range tiles,
		pairs; /* a chunk's, the router's; empty for a step */
	struct linear_range hidden; /* bfloat16 [row_count][hidden] */
	struct linear_range
		input_signs; /* float16 [hidden]: every gate's and up's of the layer */
	struct linear_range workspace;
	struct linear_range
		scratch; /* a step launch's (fitq2_moe_records.h), zero between calls; empty: none */
	struct linear_range
		output; /* float32 [row_count][hidden]; empty with shared */
	struct linear_range
		shared; /* empty, or the shared expert's bfloat16 rows, which take the sums */
	uint32_t row_count;
	uint32_t intermediate;
	/* the codes the layer's gate and up, and its down, are of: bit c for code c, bit FITQ2_CODES for plain8 */
	uint32_t gate_up_codes, down_codes;
	float activation_limit;
	float step_floor; /* fitq2_moe_step_floor of the layer's norm */
	bool short_tiles; /* a prompt tile's live groups on class 80 */
	bool slice_kernels; /* dedicated kernels of a tensor split */
	bool vector_down; /* held down with four FP32 outputs per store */
	bool is_plain; /* the plain launches alone, the reference of the fast ones */
	bool has_wide_step; /* a chunk's fast launches with a wide step's products where it takes the call
				  (fitq2_chunk_records.h) */
	bool has_own_steps; /* a step's fast launches of eight rows with the kernels of exactly their codes or of those
				  from five bits on, where there are some (fitq2_step.c) */
	bool has_job_tiles; /* a step's fast launches of eight rows on the PRO read an expert's matrices once for all
				  its rows, where that gains (fitq2_chunk.c, is_step_by_jobs) */
	uint32_t arithmetic_class; /* the card's, or zero to use the common launches */
};

static inline bool
fitq2_moe_is_pro(const struct fitq2_moe_description *description)
{
	return description->arithmetic_class == ARITHMETIC_CLASS_SM_120 ||
	       description->arithmetic_class == ARITHMETIC_CLASS_SM_120_NATIVE;
}

/* The floor of a layer's steps (fitq2_math.h): of rows that are bfloat16 values x_i / rms(x) weight_i, weights [hidden]
 * of the norm in front of the experts. A block's transform is then at most sqrt(hidden) times the norm of its 128
 * weights in magnitude (Cauchy and Schwarz), and the largest block's says how large a step can be. 0 for a norm of
 * zeros or of no numbers, which prepare refuses */
float fitq2_moe_step_floor(const float *weights, uint32_t hidden);

/* Whether a call's last launch alone writes its rows, so that shared rows may come as late as that. Not of a step whose
 * downs have a launch a group of codes (fitq2_step.h): a row is written by the one that has the last of its slots */
bool fitq2_moe_rows_by_last(const struct fitq2_moe_description *description);

/* The workspace a call of rows takes: what an arena sets aside */
uint64_t
fitq2_moe_workspace_byte_count(const struct fitq2_moe_geometry *geometry,
			       uint32_t rows, uint32_t intermediate);
MUST_CHECK result_status fitq2_moe_prepare(
	const struct fitq2_moe_description *description,
	const struct fitq2_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
	uint32_t *launch_count_out);

#endif
