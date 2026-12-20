/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's EXL3 tensor-core MoE prefill's wide-rotation module, ds41f_exl3_tcp_h1024 (sm_80 only):
 * ds41f_exl3_tcp.cu's instance with EXL3_TC_MOE_WIDE_ROTATION_MODULE, the operands entries and the statistics alone at
 * FITQ's 1,024-wide input rotation. */
#define EXL3_TC_MOE_WIDE_ROTATION_MODULE
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tcp.cu"
