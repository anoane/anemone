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
#define EXL3_A4NX_RECONSTRUCT "exl3_a4nx_reconstruct"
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

/* A4NX's lane window (exl3_storage.h): lane l decodes states 2 l and 2 l + 1, whose L = 32 - KV bits and the next KV
 * bits (KV = 2 bits_x2) are one 32-bit window of the ring from bit (2 l + 1) KV - L. Lane 0's starts before the tile:
 * its begin is taken cyclically, so its two words load as every lane's, and its bits before the tile, the window's
 * first 32 - 2 KV, are zeroed (exl3_a4nx_lane_window). */
#define EXL3_A4NX_STEP_BITS_A_BITS_X2 2u /* KV a bits_x2 */
#define EXL3_A4NX_WINDOW_BITS 32u /* a state's L bits and the next state's KV */
#define EXL3_A4NX_LANE_STATES 2u
#define EXL3_A4NX_MULTIPLIER \
	0x83DCD12Du /* mul1's hash multiplier (EXL3_MUL1_MULTIPLIER) */
#define EXL3_A4NX_NIBBLE_BITS 4u
#define EXL3_A4NX_NIBBLE_MASK 0x0F0F0F0Fu
/* the fragment's FP16 halves (kernel_exl3_ring.cuh's exl3_a4nx_fragment) */
#define EXL3_A4NX_HIGH_BYTES \
	0x6464u /* the bytes 0x64 of FP16 1024 + a byte below 256 */
#define EXL3_A4NX_LOW_VALUES \
	0x5140u /* __byte_perm: values 0 and 1, each under 0x64 */
#define EXL3_A4NX_HIGH_VALUES 0x5342u /* values 2 and 3 */
#define EXL3_A4NX_OFFSET_PAIR 0xE40FE40Fu /* FP16 -1039 = -(1024 + 15), twice */
EXL3_WIDTH_FUNCTION uint32_t exl3_a4nx_step_bits(uint32_t bits_x2)
{
	return EXL3_A4NX_STEP_BITS_A_BITS_X2 * bits_x2;
}
EXL3_WIDTH_FUNCTION uint32_t exl3_a4nx_lane_begin(uint32_t lane,
						  uint32_t bits_x2)
{
	const uint32_t step = exl3_a4nx_step_bits(bits_x2);
	const uint32_t ring_bits =
		EXL3_TILE_VALUES * bits_x2 / EXL3_HALF_BITS_PER_BIT;
	return ((EXL3_A4NX_LANE_STATES * lane + 1u) * step + ring_bits -
		(EXL3_A4NX_WINDOW_BITS - step)) %
	       ring_bits;
}
/* The window of lane `lane` (its 32 ring bits from exl3_a4nx_lane_begin) with its bits before the tile zeroed */
EXL3_WIDTH_FUNCTION uint32_t exl3_a4nx_lane_window(uint32_t window,
						   uint32_t lane,
						   uint32_t bits_x2)
{
	const uint32_t kept =
		EXL3_A4NX_LANE_STATES * exl3_a4nx_step_bits(bits_x2);
	return lane == 0 ? window & ((1u << kept) - 1u) : window;
}
/* State 2 lane + second of a lane's window: its first L bits, or its last L bits */
EXL3_WIDTH_FUNCTION uint32_t exl3_a4nx_state(uint32_t window, bool second,
					     uint32_t bits_x2)
{
	const uint32_t step = exl3_a4nx_step_bits(bits_x2);
	return second ? window & ((1u << (EXL3_A4NX_WINDOW_BITS - step)) - 1u) :
			window >> step;
}
/* A state's four values plus 15 (0..30) as the bytes of a word: byte c the sum of byte c's nibbles of its hash */
EXL3_WIDTH_FUNCTION uint32_t exl3_a4nx_nibble_sums(uint32_t state)
{
	const uint32_t hashed = state * EXL3_A4NX_MULTIPLIER;
	return ((hashed >> EXL3_A4NX_NIBBLE_BITS) & EXL3_A4NX_NIBBLE_MASK) +
	       (hashed & EXL3_A4NX_NIBBLE_MASK);
}

/* Reconstruction is a diagnostic single pass: writes FP16 [input][output], before
 * either transform or scale (A4NX: the integer values, exact). Both ranges are disjoint, validated by the host. */
struct exl3_reconstruct_record {
	uint64_t matrix_offset;
	uint64_t output_offset;
	uint32_t input_size;
	uint32_t output_size;
	uint32_t bits_per_weight;
	uint32_t codebook; /* enum exl3_codebook */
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
	uint32_t codebook; /* enum exl3_codebook: the products' entries; A4NX's sums times EXL3_A4NX_SCALE */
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
