/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_prefill_math_records.h: prompt products on class 80.
 */
#ifndef DS41F_PREFILL_MATH_RECORDS_H
#define DS41F_PREFILL_MATH_RECORDS_H

#include <stdint.h>
#include "models/deepseek_v41_flash/ds41f_geometry.h"

#define DS41F_MATH_MODULE "ds41f_prefill_math"
#define DS41F_MATH_TALL "prefill_route_tall"
#define DS41F_MATH_SMALL "prefill_route_small"
#define DS41F_MATH_REDUCE "prefill_route_reduce"
#define DS41F_MATH_ROWS 64u
#define DS41F_MATH_INPUTS 32u
#define DS41F_MATH_THREADS 128u
#define DS41F_ROUTE_TALL 128u
#define DS41F_ROUTE_OUTPUTS 128u
#define DS41F_ROUTE_THREADS 256u
#define DS41F_ROUTE_PARTS 3u
#define DS41F_ROUTE_SHORT_PARTS 6u
#define DS41F_ROUTE_SHORT 512u
#define DS41F_ROUTE_SMALL 1024u
#define DS41F_ROUTE_SCRATCH(rows)                                              \
	((uint64_t)((rows) < DS41F_ROUTE_SMALL ? DS41F_ROUTE_SMALL : (rows)) * \
	 DS41F_ROUTE_PARTS * DS41F_EXPERTS * sizeof(float))

#define DS41F_MATH_EXPAND "prefill_expand"
#define DS41F_MATH_MIX "prefill_mix"
#define DS41F_MATH_FINISH "prefill_mix_finish"
#define DS41F_MIX_EXTRA_LAUNCHES 2u /* product and finish after expansion */
#define DS41F_MIX_SLICES 32u
#define DS41F_MIX_PITCH 32u
#define DS41F_MIX_INPUTS (DS41F_HIDDEN * DS41F_STREAMS)
#define DS41F_MIX_WEIGHTS (DS41F_MIX_INPUTS * DS41F_MIXES)
#define DS41F_MIX_PLANES 3u
#define DS41F_MIX_WEIGHT_BYTES \
	((uint64_t)DS41F_MIX_WEIGHTS * DS41F_MIX_PLANES * 2u)
#define DS41F_MIX_FINISH_ROWS 8u
#define DS41F_MIX_SCRATCH(rows)                                        \
	(DS41F_MIX_WEIGHT_BYTES + (uint64_t)(rows) * DS41F_MIX_PITCH * \
					  DS41F_MIX_SLICES * sizeof(float))

/* Byte offsets. Router partials in scratch are FP32 [split][row][expert]. */
struct ds41f_math_arguments {
	uint64_t weights, input, output, scratch;
	uint32_t rows, splits;
};

/* TP4 reuses each matrix between the two halves. Only rows of one product are live at a time. */
#define DS41F_MATH_WEIGHTS "prefill_weights"
#define DS41F_MATH_VALUES "prefill_values"
#define DS41F_MATH_PROJECT "prefill_project"
#define DS41F_PROJECT_ROWS 128u
#define DS41F_PROJECT_OUTPUTS 128u
#define DS41F_PROJECT_STAGES 4u
#define DS41F_PROJECT_SHARED                                                \
	((uint64_t)DS41F_PROJECT_STAGES *                                   \
	 (DS41F_PROJECT_ROWS + DS41F_PROJECT_OUTPUTS) * DS41F_MATH_INPUTS * \
	 sizeof(uint16_t))
#define DS41F_PROJECT_LIMIT 2048u
#define DS41F_PROJECT_STEPS 2u
#define DS41F_PROJECT_MATRICES 3u
#define DS41F_EXPAND_THREADS 256u
#define DS41F_EXPAND_WEIGHTS 4096u
#define DS41F_EXPAND_VALUES 2048u
struct ds41f_projection_arguments {
	uint64_t weights, input, output, expanded, converted;
	uint32_t rows, inputs, outputs, groups;
};
#endif
