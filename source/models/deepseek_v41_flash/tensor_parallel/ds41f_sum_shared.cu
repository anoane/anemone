/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Native arithmetic on the optional sum card. The four weight slices of
 * a layer share one quantized input. Keep the four partial downs separate
 * for the matching routed sums. */
#define LINEAR_CLASS_FORMS
#define TRUNK_RELAXED_PARTS_ALONE
#include "ds41f_sum_fast_records.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#define TRUNK_RELAXED_CONE_FIRST_LAYER DS41F_CONE_FIRST_LAYER
#include "engine/library/block_scaled_linear/kernel_trunk_relaxed.cuh"
#include "engine/library/block_scaled_linear/kernel_activation_quantize.cuh"

#define SUM_WARP_ROW_GROUPS 8u
#define SUM_WARPS_ALONG_ROWS 2u
#define SUM_SWIGLU_LIMIT 10.0f
#define SUM_PAIR (DS41F_SUM_NARROW + DS41F_SUM_WIDE)
#define SUM_DOWN_BLOCKS (DS41F_HIDDEN / DS41F_SUM_TILE)
#define SUM_GATE_BLOCKS (DS41F_EXPERT_INNER / DS41F_SUM_TILE)

__device__ static __forceinline__ unsigned cut(unsigned rank)
{
	return (rank / DS41F_SUM_PAIR_RANKS) * SUM_PAIR +
	       (rank % DS41F_SUM_PAIR_RANKS) * DS41F_SUM_NARROW;
}
__device__ static __forceinline__ unsigned width(unsigned rank)
{
	return rank % DS41F_SUM_PAIR_RANKS ? DS41F_SUM_WIDE : DS41F_SUM_NARROW;
}

/* Gate and up reuse the operand space when their product has ended.
 * Every vector starts at a multiple of the quantizer's warp size. */
template <bool middle>
__device__ static __forceinline__ void
quantize_rows(const ds41f_sum_shared_arguments &a, unsigned char *arena)
{
	const unsigned rank = blockIdx.y;
	const unsigned n = middle ? width(rank) : DS41F_HIDDEN;
	const unsigned base = middle ? cut(rank) * a.rows : 0;
	const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
	if (i >= a.rows * n)
		return;
	const unsigned at = base + i;
	uint16_t value;
	if (middle) {
		const float gate = linear_bfloat16_value(
			((const uint16_t *)(arena + a.gate))[at]);
		const float up = linear_bfloat16_value(
			((const uint16_t *)(arena + a.up))[at]);
		value = linear_hidden_bits(gate, up, SUM_SWIGLU_LIMIT, 1.0f);
	} else {
		value = ((const uint16_t *)(arena + a.hidden))[at];
	}
	const unsigned start = base + i / n * n;
	activation_quantize_block(
		value, (i % n) / DS41F_SUM_QUANT_BLOCK,
		threadIdx.x % DS41F_SUM_QUANT_BLOCK, arena + a.codes + start,
		arena + a.exponents + start / DS41F_SUM_QUANT_BLOCK,
		((uint16_t *)(arena + a.operands)) + start);
}

template <bool gate>
__device__ static __forceinline__ void
native_product(const ds41f_sum_shared_arguments &a, unsigned char *arena)
{
	const unsigned block = blockIdx.y;
	const unsigned col = gate ? block % SUM_GATE_BLOCKS :
				    block % SUM_DOWN_BLOCKS;
	const unsigned rank =
		gate ? DS41F_SUM_PAIR_RANKS *
					(col / (SUM_PAIR / DS41F_SUM_TILE)) +
				(col % (SUM_PAIR / DS41F_SUM_TILE) >=
				 DS41F_SUM_NARROW / DS41F_SUM_TILE) :
		       block / SUM_DOWN_BLOCKS;
	const unsigned size = width(rank);
	const unsigned start = cut(rank) * a.rows * LINEAR_BFLOAT16_BYTES;
	const unsigned matrix = gate ? block / SUM_GATE_BLOCKS :
				       DS41F_SUM_PROJECTIONS - 1u;
	const unsigned tile = gate ? col - cut(rank) / DS41F_SUM_TILE : col;
	trunk_relaxed_quantized_arguments x = {};
	x.weights_offset[0] = a.weights[rank][matrix];
	x.output_offset[0] = gate ? (matrix ? a.up : a.gate) + start :
				    a.partial + rank * a.plane;
	x.operands_offset = a.operands + (gate ? 0 : start);
	x.input_size = gate ? DS41F_HIDDEN : size;
	x.output_size[0] = gate ? size : DS41F_HIDDEN;
	x.row_count = a.rows;
	x.k_split_count = 1u;
	const auto plan = relaxed_quantized_plan(
		&x, arena, tile * (DS41F_SUM_TILE / OUTPUTS_PER_TILE));
	relaxed_wide_block<SUM_WARPS_ALONG_ROWS, SUM_WARP_ROW_GROUPS,
			   REFERENCE_ORDER, QUANTIZED_ROWS>(&plan, blockIdx.x);
}
extern "C" __global__ void
sum_input(const __grid_constant__ ds41f_sum_shared_arguments a,
	  unsigned char *arena)
{
	quantize_rows<false>(a, arena);
}
extern "C" __global__ void
sum_middle(const __grid_constant__ ds41f_sum_shared_arguments a,
	   unsigned char *arena)
{
	quantize_rows<true>(a, arena);
}
extern "C" __global__ void __launch_bounds__(DS41F_SUM_THREADS)
	sum_gate(const __grid_constant__ ds41f_sum_shared_arguments a,
		 unsigned char *arena)
{
	native_product<true>(a, arena);
}
extern "C" __global__ void __launch_bounds__(DS41F_SUM_THREADS)
	sum_down(const __grid_constant__ ds41f_sum_shared_arguments a,
		 unsigned char *arena)
{
	native_product<false>(a, arena);
}

/* grid y takes Qa, then KV. Both share one normalized BF16 input. */
extern "C" __global__ void __launch_bounds__(WIDE_THREADS_LARGE)
	sum_attention(struct trunk_ordered_pair_arguments a,
		      unsigned char *arena)
{
	uint32_t col = blockIdx.y;
	const uint32_t first = a.first.output_size / RELAXED_WIDE_OUTPUTS;
	if (col >= first) {
		col -= first;
		a.first.weights_offset = a.second_weights_offset;
		a.first.output_offset = a.second_output_offset;
		a.first.output_size = DS41F_HEAD_DIMS;
	}
	const auto plan =
		relaxed_bfloat16_plan(&a.first, arena, col * WIDE_TILES);
	relaxed_wide_block<WARPS_ALONG_ROWS_LARGE, WARP_ROW_GROUPS,
			   REFERENCE_ORDER, BFLOAT16_ROWS, false, true, false,
			   false, true>(&plan, blockIdx.x);
}
