/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's EXL3 routed experts on the tensor cores for prefill-sized calls, module ds41f_exl3_tcp (sm_80 only):
 * kernel_exl3_tcp_moe.cuh over the model's hidden width, routes a row, experts and expert widths
 * (ds41f_exl3_tc_geometry.h), a row's cone counted from its first decoder layer. */
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#define EXL3_TC_MOE_HIDDEN DS41F_EXL3_TC_HIDDEN
#define EXL3_TC_MOE_ROUTES_PER_ROW DS41F_EXL3_TC_PAIRS_PER_ROW
#define EXL3_TC_MOE_EXPERTS DS41F_EXL3_TCP_EXPERTS
#define EXL3_TC_MOE_ROUTE_EXPERTS DS41F_EXL3_TCP_ROUTE_EXPERTS
#define EXL3_TC_MOE_CONE_FIRST_LAYER DS41F_DECODER_FIRST_LAYER
#define EXL3_TC_MOE_WIDTH_OF(intermediate, rotation, expert) \
	ds41f_exl3_tc_width(intermediate, rotation, expert)
/* a pipeline stage's whole experts (PP5_A4NX) */
#define EXL3_TC_MOE_FULL_SLICE DS41F_EXL3_TC_FULL_SLICE
static_assert(DS41F_EXL3_TC_FULL_SLICE == DS41F_EXPERT_INNER,
	      "the full slice is the experts' intermediate");
#include "engine/library/exl3/kernel_exl3_tcp_moe.cuh"
