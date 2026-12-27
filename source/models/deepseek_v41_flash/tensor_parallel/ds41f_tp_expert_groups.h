/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tp_expert_groups: how a layer's routed experts are parted into the library's calls (exl3_tc_groups.h) on a rank
 * of a tensor split: by width pair where the map mixes widths in the layer; by slice width where an expert rotation
 * gives the rank both widths and a call takes one (exl3_tc_slices_part). The load's repacking and the builder's calls
 * read the same parting.
 */
#ifndef DS41F_TP_EXPERT_GROUPS_H
#define DS41F_TP_EXPERT_GROUPS_H

#include <stdint.h>

#include "engine/library/exl3/exl3_tc_groups.h"
#include "engine/program/arena_range.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"

/* rotation: the rank's records' in the layer (ds41f_exl3_tc_layer_rotation), 0 none */
struct exl3_tc_groups ds41f_tp_expert_groups(const struct ds41f_plan *plan,
					     uint32_t layer, uint32_t rotation,
					     struct linear_range second_sums);

#endif
