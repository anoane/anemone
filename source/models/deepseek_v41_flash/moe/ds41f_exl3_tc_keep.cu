/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's EXL3 tensor-core MoE keep-pairs module, ds41f_exl3_tc_keep (sm_80 only): ds41f_exl3_tc.cu's instance
 * with EXL3_TC_MOE_KEEP_PAIRS_MODULE, the operands entries' EXL3_TC_KEEP_PAIRS twins alone (a mixed-width layer's
 * second expert group), so ds41f_exl3_tc's kernels stay as they were. */
#define EXL3_TC_MOE_KEEP_PAIRS_MODULE
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc.cu"
