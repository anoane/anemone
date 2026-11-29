/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_format.c: the output shard plan's prepare.
 */
#include "exl3_format.h"

#include <stddef.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/formats/weights/exl3_storage.h"

result_status exl3_output_shard_prepare(uint32_t outer_size,
					uint32_t inner_size,
					uint32_t bits_per_weight,
					uint32_t rank_count, uint32_t rank,
					enum exl3_product_order_code order,
					struct exl3_output_shard_plan *plan_out)
{
	if (plan_out == NULL ||
	    (rank_count != 1 && rank_count != TP_GROUP_MOST_RANKS) ||
	    rank >= rank_count ||
	    (order != EXL3_REFERENCE_ORDER && order != EXL3_EIGHT_PART_ORDER) ||
	    outer_size % EXL3_TRANSFORM != 0 ||
	    inner_size % EXL3_TRANSFORM != 0 ||
	    outer_size / EXL3_TRANSFORM < rank_count ||
	    inner_size / EXL3_TRANSFORM < rank_count) {
		return STATUS_INVALID_ARGUMENT;
	}
	const uint32_t outer_blocks = outer_size / EXL3_TRANSFORM;
	const uint32_t inner_blocks = inner_size / EXL3_TRANSFORM;
	const uint32_t outer_begin =
		outer_blocks * rank / rank_count * EXL3_TRANSFORM;
	const uint32_t outer_end =
		outer_blocks * (rank + 1) / rank_count * EXL3_TRANSFORM;
	const uint32_t inner_begin =
		inner_blocks * rank / rank_count * EXL3_TRANSFORM;
	const uint32_t inner_end =
		inner_blocks * (rank + 1) / rank_count * EXL3_TRANSFORM;
	const struct exl3_output_shard_plan plan = {
		.gate_up = { outer_size, inner_size, 0, outer_size, inner_begin,
			     inner_end - inner_begin, bits_per_weight, 0 },
		.down = { inner_size, outer_size, 0, inner_size, outer_begin,
			  outer_end - outer_begin, bits_per_weight, 0 },
		.rank_count = rank_count,
		.rank = rank,
		.product_slices = order == EXL3_REFERENCE_ORDER ?
					  EXL3_PRODUCT_SLICES :
					  EXL3_RELAXED_SLICES,
		.order = order
	};
	struct exl3_slice_sizes sizes;
	const result_status gate_status =
		exl3_matrix_slice_prepare(&plan.gate_up, &sizes);
	if (gate_status != STATUS_OK) {
		return gate_status;
	}
	const result_status down_status =
		exl3_matrix_slice_prepare(&plan.down, &sizes);
	if (down_status != STATUS_OK) {
		return down_status;
	}
	*plan_out = plan;
	return STATUS_OK;
}
