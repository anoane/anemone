/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* EXL3's kernel records: the reconstruct and expert records the kernels read, the tensor-core MoE's column of the
 * width table, a ring position's window end and the kernels' names. */
#ifndef EXL3_RECORDS_H
#define EXL3_RECORDS_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/formats/weights/exl3_storage.h"
#define EXL3_TILE_VALUES 256u
#define EXL3_K2 2u /* stored widths of the kernel entries */
#define EXL3_K2_5 40u
#define EXL3_K4 4u
#define EXL3_TC_WIDTH(width, bits_x2, tc, X, ...) \
	EXL3_TC_WIDTH_##tc(X, width, bits_x2, __VA_ARGS__)
#define EXL3_TC_WIDTH_TC(X, width, bits_x2, ...) X(width, bits_x2, __VA_ARGS__)
#define EXL3_TC_WIDTH_NO_TC(X, width, bits_x2, ...)
/* The tensor-core MoE's widths */
#define EXL3_TC_SUPPORTED_BITS_X2 \
	(0u EXL3_WIDTHS(EXL3_TC_WIDTH, EXL3_WIDTH_BIT, ))
#define EXL3_WORD_BITS 32u
#define EXL3_STATE_BITS 16u
#define EXL3_BYTE_MASK 255u
#define EXL3_HALF_MASK 65535u
#define EXL3_MUL1_BASE 0x6400u
#define EXL3_MUL1_SCALE 0x1EEEu
#define EXL3_MUL1_BIAS 0xC931u
#define EXL3_RECORD_BYTES 32u
#define EXL3_KERNEL_FILE "kernel_exl3"
#define EXL3_KERNEL_FILE_NATIVE "kernel_exl3_native" /* class 120 native */
#define EXL3_RECONSTRUCT "exl3_reconstruct"
#define EXL3_ROW_SUM "exl3_row_sum"

EXL3_WIDTH_FUNCTION bool exl3_tc_width_supported(uint32_t bits_x2)
{
	return bits_x2 != 0 &&
	       bits_x2 <= EXL3_HALF_BITS_PER_BIT * EXL3_WHOLE_WIDTH_MOST &&
	       ((EXL3_TC_SUPPORTED_BITS_X2 >> bits_x2) & 1u) != 0;
}

/* S(i): the ring bit where the window of position i ends (a whole K's product kept as K's own) */
EXL3_WIDTH_FUNCTION uint32_t exl3_window_end(uint32_t position,
					     uint32_t bits_x2)
{
	return bits_x2 % EXL3_HALF_BITS_PER_BIT == 0 ?
		       (position + 1u) * (bits_x2 / EXL3_HALF_BITS_PER_BIT) :
		       (position + 1u) * bits_x2 / EXL3_HALF_BITS_PER_BIT;
}

/* Reconstruction is a diagnostic single pass: writes FP16 [input][output], before
 * either transform or scale. Both ranges are disjoint, validated by the host. */
struct exl3_reconstruct_record {
	uint64_t matrix_offset;
	uint64_t output_offset;
	uint32_t input_size;
	uint32_t output_size;
	uint32_t bits_per_weight;
	uint32_t reserved_zero;
};

/* Per-layer expert chain. Scratch is owned by the prepared card and reused only
 * after the previous layer completes. Products are FP32, operands FP16.
 * Pair output is FP32 [pair][input_size], with its route weight applied last.
 * It overwrites the down-product buffer after each independent 128-wide transform. */
#define EXL3_EXPERT_RECORD_BYTES 80u
#define EXL3_EXPERT_LAUNCHES 5u
#define EXL3_WARP 32u
#define EXL3_NORMALIZATION 0.08838834764831845f
#define EXL3_PROJECTIONS 2u
#define EXL3_RADIX 2u
struct exl3_expert_record {
	uint64_t jobs_offset;
	uint64_t input_offset;
	uint64_t operands_offset;
	uint64_t products_offset;
	uint64_t hidden_offset;
	uint64_t output_offset;
	uint32_t input_size;
	uint32_t inner_size;
	uint32_t pair_count;
	uint32_t pairs_per_row;
	uint32_t job_count;
	uint32_t bits_per_weight;
	float activation_limit;
	uint32_t reserved_zero;
};

#ifdef __cplusplus
static_assert(sizeof(struct exl3_expert_record) == EXL3_EXPERT_RECORD_BYTES,
	      "EXL3 expert ABI");
static_assert(sizeof(struct exl3_reconstruct_record) == EXL3_RECORD_BYTES,
	      "EXL3 reconstruction ABI");
#else
_Static_assert(sizeof(struct exl3_expert_record) == EXL3_EXPERT_RECORD_BYTES,
	       "EXL3 expert ABI");
_Static_assert(sizeof(struct exl3_reconstruct_record) == EXL3_RECORD_BYTES,
	       "EXL3 reconstruction ABI");
#endif
#endif
