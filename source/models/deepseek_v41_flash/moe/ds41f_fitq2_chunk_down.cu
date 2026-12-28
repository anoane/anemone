/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's FITQ 2.0 chunk operands, down and combine, and the short PRO steps. Both use the same decoder. */
#include "models/deepseek_v41_flash/moe/ds41f_fitq2_moe_geometry.h"
#define FITQ2_MOE_HIDDEN DS41F_HIDDEN
#define FITQ2_MOE_ROUTES DS41F_EXPERTS_PER_ROW
#define FITQ2_MOE_PARTS_ALONE
#define FITQ2_CHUNK_DOWN_KERNELS
#include "engine/library/fitq2/kernel_fitq2_chunk.cuh"
#include "engine/library/fitq2/kernel_fitq2_pro.cuh"
