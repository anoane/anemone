/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's instances of the generic cone products (ds41f_dense_linear.cu, ds41f_trunk_relaxed.cu): their modules
 * and their prefill cone, whose layers are the decoder layers. The instances compile the cone's first layer in; the
 * builders pass the same range to the hosts' checks. */
#ifndef DS41F_LINEAR_RECORDS_H
#define DS41F_LINEAR_RECORDS_H

#include "models/deepseek_v41_flash/ds41f_geometry.h"

#define DS41F_MODULE_DENSE_LINEAR "ds41f_dense_linear"
#define DS41F_MODULE_TRUNK_RELAXED "ds41f_trunk_relaxed"
#define DS41F_KERNEL_DENSE_HIDDEN \
	"dense_linear_bfloat16_hidden" /* DENSE_FIXED_FORM of DS41F_HIDDEN inputs */
#define DS41F_KERNEL_DENSE_HIDDEN_12 \
	"dense_linear_bfloat16_hidden_12" /* DENSE_FIXED_FORM_LAST: 12 rows */
/* trunk_ordered_wide_quantized_64's record and bits at a step's few rows, a block a tile of 16 outputs and 8 rows, on
 * class 80 alone: the draft's wq_a with wkv, and its wo_b */
#define DS41F_KERNEL_DRAFT_TILE_QKV "trunk_ordered_tile_quantized_4_n20"
#define DS41F_KERNEL_DRAFT_TILE_WO_B "trunk_ordered_tile_quantized_4_n8"
#define DS41F_DRAFT_TILE_THREADS 128u
#define DS41F_DRAFT_TILE_SHARED_BYTES 8192u
#define DS41F_CONE_FIRST_LAYER DS41F_DECODER_FIRST_LAYER
#define DS41F_CONE_LAYER_COUNT (DS41F_LAYERS - DS41F_DECODER_FIRST_LAYER)

#endif
