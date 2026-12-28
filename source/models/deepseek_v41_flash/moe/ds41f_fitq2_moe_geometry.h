/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_fitq2_moe_geometry.h: the model's instance of the FITQ 2.0 routed experts, host and device: what its modules
 * (ds41f_fitq2_moe.cu, a chunk's ds41f_fitq2_chunk_gate_up.cu and ds41f_fitq2_chunk_down.cu) are built for and the
 * initialiser of its struct fitq2_moe_geometry (fitq2_moe.h). C11 and CUDA.
 */
#ifndef DS41F_FITQ2_MOE_GEOMETRY_H
#define DS41F_FITQ2_MOE_GEOMETRY_H

#include "models/deepseek_v41_flash/ds41f_geometry.h"

#define DS41F_MODULE_FITQ2_MOE "ds41f_fitq2_moe"
#define DS41F_MODULE_FITQ2_CHUNK_GATE_UP "ds41f_fitq2_chunk_gate_up"
#define DS41F_MODULE_FITQ2_CHUNK_DOWN "ds41f_fitq2_chunk_down"
/* the slices of the experts' inner width: a TP4 rank's two and a pipeline stage's whole
 */
#define DS41F_FITQ2_NARROW_SLICE 512
#define DS41F_FITQ2_WIDE_SLICE 640
#define DS41F_FITQ2_FULL_SLICE 2304
#define DS41F_FITQ2_MOST_STEP_ROWS 64u
#define DS41F_FITQ2_MOST_ROWS 4096u
#define DS41F_FITQ2_TALL_ROWS 3072u

#define DS41F_FITQ2_MOE_GEOMETRY                                              \
	{                                                                     \
		.module = DS41F_MODULE_FITQ2_MOE,                             \
		.chunk_gate_up_module = DS41F_MODULE_FITQ2_CHUNK_GATE_UP,     \
		.chunk_down_module = DS41F_MODULE_FITQ2_CHUNK_DOWN,           \
		.hidden = DS41F_HIDDEN,                                       \
		.routes_per_row = DS41F_EXPERTS_PER_ROW,                      \
		.most_step_rows = DS41F_FITQ2_MOST_STEP_ROWS,                 \
		.most_rows = DS41F_FITQ2_MOST_ROWS,                           \
		.tall_rows = DS41F_FITQ2_TALL_ROWS,                           \
		.slices = { DS41F_FITQ2_NARROW_SLICE, DS41F_FITQ2_WIDE_SLICE, \
			    DS41F_FITQ2_FULL_SLICE }                          \
	}

#endif
