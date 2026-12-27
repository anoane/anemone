/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_expert_groups.h"

#include "engine/library/exl3/exl3_tc_choices.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"

struct exl3_tc_groups ds41f_tp_expert_groups(const struct ds41f_plan *plan,
					     uint32_t layer, uint32_t rotation,
					     struct linear_range second_sums)
{
	const bool by_slice = exl3_tc_slices_part(
		plan->exl3_codebook[layer], plan->exl3_order[layer], rotation);
	struct exl3_tc_groups groups = {
		.grouping = by_slice ? EXL3_TC_SLICE_GROUPS :
			    ds41f_exl3_layer_mixed(plan, layer) ?
				       EXL3_TC_PAIR_GROUPS :
				       EXL3_TC_ONE_GROUP,
		.widths = &plan->exl3_widths[layer],
		.slices = { ds41f_exl3_tc_group_width(DS41F_EXL3_TC_GROUP_WIDE),
			    ds41f_exl3_tc_group_width(
				    DS41F_EXL3_TC_GROUP_NARROW) },
		.second_sums = second_sums
	};
	if (by_slice)
		ds41f_exl3_tc_narrow_mask(rotation, DS41F_EXPERTS,
					  groups.second_slice,
					  MOE_GROUP_MASK_WORDS);
	return groups;
}
