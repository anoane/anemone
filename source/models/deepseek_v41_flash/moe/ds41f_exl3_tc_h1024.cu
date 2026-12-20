/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's EXL3 tensor-core MoE wide-rotation module, ds41f_exl3_tc_h1024 (sm_80 only): ds41f_exl3_tc.cu's instance
 * with EXL3_TC_MOE_WIDE_ROTATION_MODULE, the operands entries alone (their EXL3_TC_KEEP_PAIRS twins too) at FITQ's
 * 1,024-wide input rotation, so ds41f_exl3_tc's kernels stay as they were. */
#define EXL3_TC_MOE_WIDE_ROTATION_MODULE
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc.cu"
