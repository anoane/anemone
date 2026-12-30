/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Answer-changing sums for WIDE fronts and merged FULL programs. */
#ifndef DS41F_SUM_FAST_RECORDS_H
#define DS41F_SUM_FAST_RECORDS_H
#include "ds41f_sum_card_records.h"
#include "engine/library/fitq2/fitq2_moe_records.h"

#define DS41F_SUM_NATIVE_MODULE "ds41f_sum_shared"
#define DS41F_SUM_WIRE_MODULE "ds41f_sum_wire"
#define DS41F_SUM_PAIR_RANKS 2u
#define DS41F_SUM_FP32_RATIO (sizeof(float) / LINEAR_BFLOAT16_BYTES)
#define DS41F_SUM_QUANT_BLOCK 32u
#define DS41F_SUM_TILE 128u
#define DS41F_SUM_NARROW 512u
#define DS41F_SUM_WIDE 640u
#define DS41F_SUM_BLOCKS (DS41F_HIDDEN / FITQ2_BLOCK)
#define DS41F_SUM_CODE_BYTES (DS41F_HIDDEN + DS41F_SUM_BLOCKS * sizeof(float))
#define DS41F_SUM_OPERAND_THREADS (DS41F_SUM_BLOCKS / 4u * 32u)
#define DS41F_SUM_PROJECTIONS 3u
/* Consumer layers 1..19 except the three index producers. Layer zero
 * has no preceding sum, and layer 20 belongs to the prompt tail. */
#define DS41F_SUM_QA_LAYERS \
	(((1ull << DS41F_DECODER_FIRST_LAYER) - 2u) & ~DS41F_INDEX_LAYERS)
#define DS41F_SUM_QA_KERNEL "sum_attention"
#define DS41F_SUM_QA_COLUMNS (DS41F_QUERY_RANK + DS41F_HEAD_DIMS)
#define DS41F_SUM_SHARED_NODES 4u

/* Widths alternate 512,640. The scratch is one slab. Down writes each
 * slice in its own plane of the full front until the routed rows arrive. */
struct ds41f_sum_shared_arguments {
	uint64_t weights[DS41F_SUM_RANKS][DS41F_SUM_PROJECTIONS];
	uint64_t hidden, operands, codes, exponents, gate, up, partial;
	uint32_t rows, plane;
};
#define DS41F_SUM_SHARED_BYTES 160u
RECORD_HOLDS(sizeof(struct ds41f_sum_shared_arguments) ==
	     DS41F_SUM_SHARED_BYTES);
RECORD_HOLDS(DS41F_EXPERT_INNER ==
	     DS41F_SUM_PAIR_RANKS * (DS41F_SUM_NARROW + DS41F_SUM_WIDE));

/* A slab is all its codes then all its scales. The sum of codes is
 * reconstructed by the receiving rank when these are routed inputs. */
struct ds41f_sum_pack_arguments {
	uint64_t input, output;
	uint32_t rows, fp32;
};
/* Fold starts at the first live row of one owner segment. Expand
 * starts at the first live logical row in a full half of rows. */
struct ds41f_upper_arguments {
	uint64_t input, output, stride;
	uint32_t first, rows, rank, ring;
};
struct ds41f_sum_return_arguments {
	uint64_t hidden, signs, codes, sums;
	uint32_t rows;
	float floor;
};
struct ds41f_sum_fold_arguments {
	uint64_t input, output, partial;
	uint32_t rows, plane, ring, packed;
};
#endif
