/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_expert_join.h: the model's expert joins: the FFN join of a layer's rows (their routed sums, the shared
 * expert's output and the site's post) and the same join behind the shared expert's down, their descriptions and
 * prepares, and the expert kernels' record (the producer's handles first, then the joins').
 */
#ifndef DS41F_EXPERT_JOIN_H
#define DS41F_EXPERT_JOIN_H

#include <stdint.h>

#include "engine/program/arena_range.h"
#include "common/status.h"
#include "engine/library/moe/expert_producer.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/linear.h"

/* The expert kernels' handles on one card: the producer's (the library's record, first: its offsets are this
 * record's order), then the shared join's, one per count of LINEAR_EVERY_SLICE_COUNT in its order, then
 * the join's. */
struct ds41f_expert_join_kernels {
	struct expert_fused_kernels producer;
	uint32_t shared_join[LINEAR_SLICE_INSTANCES];
	uint32_t join;
};

/* First user: the model's load, once for each open card (and the card test): the producer's
 * kernels (expert_fused_kernels_prepare), then the shared join's from the trunk's module (on a card
 * of ARITHMETIC_CLASS_SM_120_NATIVE their native builds) and the join's from the hyper-connection
 * sites'. On failure kernels_out is untouched. */
MUST_CHECK result_status ds41f_expert_join_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class, bool has_packed_scales,
	struct ds41f_expert_join_kernels *kernels_out);

/* A layer's FFN join for the rows of a thin step, or of a slab of a wide one (its rows' pairs from its first). */
struct ds41f_expert_join_description {
	struct linear_range
		pair_output; /* read: values [row_count * pairs_per_row][DS41F_HIDDEN] */
	struct linear_range
		shared_output; /* read: values [row_count][DS41F_HIDDEN] */
	struct linear_range
		streams; /* read and written: bfloat16 [row_count][4][DS41F_HIDDEN] */
	struct linear_range post; /* read: the site's float32 [row_count][4] */
	struct linear_range comb; /* read: the site's float32 [row_count][4][4] */
	struct linear_range
		row_sums; /* written: float32 [row_count][DS41F_HIDDEN], or no bytes */
	uint32_t pairs_per_row;
	uint32_t row_count;
};
MUST_CHECK result_status ds41f_expert_join_prepare(
	const struct ds41f_expert_join_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_expert_join_kernels *kernels,
	struct kernel_launch *launch_out);

/* The same join behind the shared expert's down: down's matrix and quantized rows as the shared expert's
 * description gives them (linear.h); its output is written to join.shared_output, which is not read before. */
struct ds41f_expert_shared_join_description {
	struct linear_matrix
		down; /* WEIGHT_FORMAT_E4M3_SCALED, DS41F_HIDDEN outputs */
	struct linear_range
		codes; /* read: codes [row_count][down.shape.input_size] */
	struct linear_range
		exponents; /* read: exponents [row_count][down.shape.input_size / 32] */
	struct linear_range
		operands; /* read: operands [row_count][down.shape.input_size] */
	struct ds41f_expert_join_description join;
};
MUST_CHECK result_status ds41f_expert_shared_join_prepare(
	const struct ds41f_expert_shared_join_description *description,
	uint64_t arena_byte_count,
	const struct linear_kernels_record *linear_kernels,
	const struct ds41f_expert_join_kernels *kernels,
	struct kernel_launch *launch_out);

#endif
