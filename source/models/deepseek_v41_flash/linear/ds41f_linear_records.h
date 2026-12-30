/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's instances of the generic cone products (ds41f_dense_linear.cu, ds41f_trunk_relaxed.cu): their modules
 * and their prefill cone, whose layers are the decoder layers. The instances compile the cone's first layer in; the
 * builders pass the same range to the hosts' checks. */
#ifndef DS41F_LINEAR_RECORDS_H
#define DS41F_LINEAR_RECORDS_H

#include "models/deepseek_v41_flash/ds41f_geometry.h"

#include "models/deepseek_v41_flash/linear/ds41f_prefill_math_records.h"

#define DS41F_MODULE_DENSE_LINEAR "ds41f_dense_linear"
#define DS41F_MODULE_TRUNK_RELAXED "ds41f_trunk_relaxed"
#define DS41F_KERNEL_DENSE_HIDDEN \
	"dense_linear_bfloat16_hidden" /* DENSE_FIXED_FORM of DS41F_HIDDEN inputs */
#define DS41F_KERNEL_DENSE_HIDDEN_12 \
	"dense_linear_bfloat16_hidden_12" /* DENSE_FIXED_FORM_LAST: 12 rows */
/* --dense_staged's 64 outputs a block for the router alone, 96 a block: the same record, bits and shared memory of the
 * launch, on class 80 alone. 128 rows, a rank's share of 512, are 64 blocks: one a multiprocessor. */
#define DS41F_KERNEL_DENSE_ROUTER "dense_linear_staged_router"
#define DS41F_DENSE_ROUTER_OUTPUTS 96u
#define DS41F_SUM_ROUTER_OUTPUTS \
	48u /* staged input and scratch fit in 100 KiB */
/* --prompt_products on class 80. Two full row groups read each weight together. */
#define DS41F_KERNEL_DENSE_MIX "dense_linear_mix"
#define DS41F_MIX_BLOCK_OUTPUTS 6u
#define DS41F_MIX_BLOCK_ROWS (LINEAR_MAXIMUM_ROWS + LINEAR_MAXIMUM_ROWS)
#define DS41F_PROMPT_ROWS 1024u
#define DS41F_KERNEL_PAIR_PRODUCT "trunk_pair_product"
#define DS41F_KERNEL_RANK_QUERY "trunk_rank_query"
#define DS41F_KERNEL_RANK_OUTPUT "trunk_rank_output"
#define DS41F_RANK_HEAD_VALUES (DS41F_PROMPT_HEAD_VALUES / 4u) /* TP4 */
#define DS41F_RANK_GROUP_VALUES (DS41F_WIDEST_ROW / 4u)
#define DS41F_KERNEL_GROUPS_HALF "trunk_groups_half"
#define DS41F_KERNEL_GROUPS_PRODUCT "trunk_groups_product"
#define DS41F_KERNEL_QUERY_PRODUCT "trunk_query_product"
#define DS41F_PROMPT_HEAD_VALUES (DS41F_HEADS_VALUE * DS41F_HEAD_DIMS)
#define DS41F_GROUP_INPUTS (DS41F_PROMPT_HEAD_VALUES / DS41F_OUTPUT_GROUPS)
#define DS41F_PROJECT_GROUPS (DS41F_RANK_HEAD_VALUES / DS41F_GROUP_INPUTS)
#define DS41F_QB_BYTES \
	((uint64_t)DS41F_QUERY_RANK * DS41F_RANK_HEAD_VALUES * sizeof(uint16_t))
#define DS41F_OA_BYTES                                            \
	((uint64_t)DS41F_GROUP_INPUTS * DS41F_RANK_GROUP_VALUES * \
	 sizeof(uint16_t))
#define DS41F_OB_BYTES \
	((uint64_t)DS41F_RANK_GROUP_VALUES * DS41F_HIDDEN * sizeof(uint16_t))
#define DS41F_PROJECT_BYTES (DS41F_QB_BYTES + DS41F_OA_BYTES + DS41F_OB_BYTES)
#define DS41F_PROJECT_VALUES(rows)                                        \
	((uint64_t)((rows) < DS41F_PROJECT_LIMIT ? (rows) :               \
						   DS41F_PROJECT_LIMIT) * \
	 DS41F_RANK_HEAD_VALUES * sizeof(uint16_t))

#define DS41F_HALF_THREADS 256u
#define DS41F_HALF_VALUES 8u /* one uint4 of pairs */
/* trunk_ordered_wide_bfloat16_64 for two products of the same rows (struct trunk_ordered_pair_arguments): wq_a and wkv
 * of a tensor split's half */
#define DS41F_KERNEL_PACKED "trunk_ordered_wide_bfloat16_64_packed"
#define DS41F_KERNEL_PACKED_WORDS DS41F_KERNEL_PACKED "_words"
#define DS41F_KERNEL_ORDERED_PAIR "trunk_ordered_wide_bfloat16_64_pair"
/* trunk_ordered_wide_quantized_64's record and bits at a step's few rows, a block a tile of 16 outputs and 8 rows, on
 * class 80 alone: the draft's wq_a with wkv, and its wo_b */
#define DS41F_KERNEL_DRAFT_TILE_QKV "trunk_ordered_tile_quantized_4_n20"
#define DS41F_KERNEL_DRAFT_TILE_WO_B "trunk_ordered_tile_quantized_4_n8"
#define DS41F_DRAFT_TILE_THREADS 128u
#define DS41F_DRAFT_TILE_SHARED_BYTES 8192u
#define DS41F_CONE_FIRST_LAYER DS41F_DECODER_FIRST_LAYER
#define DS41F_CONE_LAYER_COUNT (DS41F_LAYERS - DS41F_DECODER_FIRST_LAYER)

#endif
