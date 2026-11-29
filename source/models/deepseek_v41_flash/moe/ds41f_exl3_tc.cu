/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's EXL3 routed experts on the tensor cores, module ds41f_exl3_tc (sm_80 only): kernel_exl3_tc_moe.cuh over
 * the model's hidden width, routes a row and expert widths (ds41f_exl3_tc_geometry.h). */
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#define EXL3_TC_MOE_HIDDEN DS41F_EXL3_TC_HIDDEN
#define EXL3_TC_MOE_ROUTES_PER_ROW DS41F_EXL3_TC_PAIRS_PER_ROW
#define EXL3_TC_MOE_WIDE_SLICE DS41F_EXL3_TC_MIXED_WIDTH
#define EXL3_TC_MOE_NARROW_SLICE \
	(DS41F_EXL3_TC_MIXED_WIDTH - DS41F_EXL3_TC_NARROWER)
#define EXL3_TC_MOE_WIDTH_OF(intermediate, rotation, expert) \
	ds41f_exl3_tc_width(intermediate, rotation, expert)
#include "engine/library/exl3/kernel_exl3_tc_moe.cuh"
