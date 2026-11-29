/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_format.h: the EXL3 descriptor's facts: the product order, a matrix's output shard plan and its prepare, mul1's
 * multiplier, K3, the product's slice counts and the TP group's rank bound.
 */
#ifndef EXL3_FORMAT_H
#define EXL3_FORMAT_H

#include <stdint.h>

#include "engine/formats/weights/exl3_storage.h"

#define EXL3_K3 3u
#define EXL3_MUL1_MULTIPLIER 0x83DCD12Du
#define EXL3_PRODUCT_SLICES 4u
#define EXL3_RELAXED_SLICES 8u

#define TP_GROUP_MOST_RANKS 4u
#define EXL3_OUTPUT_SHARD_PLAN_BYTES 80u

enum exl3_product_order_code {
	EXL3_REFERENCE_ORDER = 0,
	EXL3_EIGHT_PART_ORDER = 1
};

/* PP uses rank_count=1. TP4 gives each matrix output shard its complete K
 * dimension, preserving the reference's four contiguous MMA accumulators.
 * Gate/up share one slice shape. Down is [full intermediate][outer output shard].
 * No weight/scalar arithmetic changes during packing. EIGHT_PART is explicitly
 * optional and must retain a separate measured accuracy/speed qualification. */
struct exl3_output_shard_plan {
	struct exl3_matrix_slice gate_up;
	struct exl3_matrix_slice down;
	uint32_t rank_count;
	uint32_t rank;
	uint32_t product_slices;
	enum exl3_product_order_code order;
};

#ifndef __CUDACC__ /* the host's: the plan's size and its prepare */
_Static_assert(sizeof(struct exl3_output_shard_plan) ==
		       EXL3_OUTPUT_SHARD_PLAN_BYTES,
	       "EXL3 output shard plan ABI");

/* Creates immutable metadata only. Leaves plan_out unchanged on refusal.
 * Supports one rank or four ranks; each rank must receive a nonempty 128-wide
 * block. Allocation, launches, CUDA context, peer qualification and transport are
 * deliberately caller-owned. This is not admission of the old five-pass chain
 * on local dimensions: that chain assumes one common full-matrix shape.
 *
 * TP execution contract:
 *  - replicate original BF16 expert inputs and retain original route/job order;
 *  - full-K gate/up products retain their four global slices per output;
 *  - local activate and down-input 128-wide transform produce original FP16 bits;
 *  - losslessly gather those FP16 bits into full-intermediate pair-major operands;
 *  - full-K down output shards retain four global slices, then local finish;
 *  - sum routed pairs locally in original ascending slot order, then losslessly
 *    gather the summed row channel shards before original shared-expert/post.
 * Gathering finished pair channel shards before row-sum is also correct but
 * moves pairs_per_row times more FP32 values. Row-sum never mixes channels.
 * Gather has no reduction. The existing collective library supplies transport.
 * Jobs, weights, input and plan remain immutable; every flight owns disjoint
 * scratch/gather storage until all local and remote readers have completed.
 * Do not all-reduce local finished inner-shard products in reference mode.
 * End-to-end exactness still requires component and reference state/logit gates. */
MUST_CHECK result_status exl3_output_shard_prepare(
	uint32_t outer_size, uint32_t inner_size, uint32_t bits_per_weight,
	uint32_t rank_count, uint32_t rank, enum exl3_product_order_code order,
	struct exl3_output_shard_plan *plan_out);
#endif

#endif
