/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_profiles.c: DeepSeek-V4.1-Flash's axis profiles, generated from tools/cli/axes.json (generate_axes.py writes
 * ds41f_axes.inc), as its options part gives them to the cli's axis machinery.
 */
#include <stddef.h>

#include "ds41f_profiles.h"
#include "models/deepseek_v41_flash/options/ds41f_axes.inc"

const struct model_axis_profiles ds41f_axis_profiles = {
	.choices = axis_choices,
	.choice_count = sizeof(axis_choices) / sizeof(axis_choices[0]),
	.bases = axis_bases,
	.base_count = sizeof(axis_bases) / sizeof(axis_bases[0]),
	.bounds = axis_bounds,
	.bound_count = sizeof(axis_bounds) / sizeof(axis_bounds[0]),
	.tiers = axis_tiers,
	.tier_count = sizeof(axis_tiers) / sizeof(axis_tiers[0]),
	.retained_routes = axis_retained_routes,
	.retained_route_count =
		sizeof(axis_retained_routes) / sizeof(axis_retained_routes[0]),
	.quality_budget_text = axis_quality_budget_text,
	.default_split = axis_default_split,
	.exl3_split = "tp4_exl3", /* --weights=exl3's default GPU split */
	.split_names = axis_split_names,
};
