/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's FITQ 2.0 routed experts, module ds41f_fitq2_moe: kernel_fitq2_moe.cuh and a step's fast launches
 * (kernel_fitq2_rows.cuh, kernel_fitq2_wide_step.cuh) over the model's hidden width and routes a row
 * (ds41f_fitq2_moe_geometry.h). */
#include "models/deepseek_v41_flash/moe/ds41f_fitq2_moe_geometry.h"
#define FITQ2_MOE_HIDDEN DS41F_HIDDEN
#define FITQ2_MOE_ROUTES DS41F_EXPERTS_PER_ROW
#include "engine/library/fitq2/kernel_fitq2_moe.cuh"
#include "engine/library/fitq2/kernel_fitq2_rows.cuh"
#include "engine/library/fitq2/kernel_fitq2_wide_step.cuh"
