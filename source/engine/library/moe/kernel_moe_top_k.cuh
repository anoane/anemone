/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_moe_top_k.cuh: the MoE router's warp top-k, a body its instance includes once: the key of an expert (the
 * radix order of its biased float32 affinity, then the lower expert) and the picks of one row by one warp, by slot,
 * with their weights. Device code only. The instance defines first (its model's numbers):
 *   MOE_TOP_K_WEIGHT_EPSILON, MOE_TOP_K_ROUTE_SCALE: a row's weights are affinity / (sum + epsilon) * scale;
 *   MOE_TOP_K_REFERENCE_PICKS, MOE_TOP_K_REFERENCE_SUM(picked): the picks of the reference order, and its sum of the
 *   picked affinities (in the top-k's order) in the order the reference adds them.
 */
#ifndef KERNEL_MOE_TOP_K_CUH
#define KERNEL_MOE_TOP_K_CUH

#include "engine/library/kernel_mma_common.cuh"

#if !defined(MOE_TOP_K_WEIGHT_EPSILON) || !defined(MOE_TOP_K_ROUTE_SCALE) || \
	!defined(MOE_TOP_K_REFERENCE_PICKS) ||                               \
	!defined(MOE_TOP_K_REFERENCE_SUM)
#error "kernel_moe_top_k.cuh: the instance defines its weights and its reference order first"
#endif

#define MOE_TOP_K_ALL_BITS \
	0xFFFFFFFFu /* every lane of a warp; the key of a not-a-number */
#define MOE_TOP_K_SIGN_BIT 0x80000000u
#define MOE_TOP_K_KEY_SHIFT 32u
#define MOE_TOP_K_TAKEN \
	0ull /* below every key: an ordered float32 is at least 0x007FFFFF */

__device__ static __forceinline__ uint64_t router_key(float biased,
						      uint32_t expert)
{
	const uint32_t bits = __float_as_uint(biased);
	const uint32_t ordered =
		biased != biased ? MOE_TOP_K_ALL_BITS :
				   bits ^ ((bits & MOE_TOP_K_SIGN_BIT) != 0 ?
						   MOE_TOP_K_ALL_BITS :
						   MOE_TOP_K_SIGN_BIT);
	return (uint64_t)ordered << MOE_TOP_K_KEY_SHIFT |
	       (uint64_t)(uint32_t)~expert;
}

/* One row of `experts` experts, by one warp: its `picks` experts by slot, and their weights. The reference order's
 * sum is the instance's, for its MOE_TOP_K_REFERENCE_PICKS picks alone. */
template <uint32_t experts, uint32_t picks>
__device__ static __forceinline__ void
router_row(const float *affinities, const float *bias, uint32_t lane,
	   uint32_t reference_order, uint32_t *chosen, float *weights)
{
	uint64_t keys[experts / THREADS_PER_WARP];
	uint32_t picked_experts[picks];
	float picked[picks], sum = 0.0f;
#pragma unroll
	for (uint32_t place = 0, expert = lane;
	     place < experts / THREADS_PER_WARP;
	     place++, expert += THREADS_PER_WARP) {
		keys[place] =
			router_key(affinities[expert] + bias[expert], expert);
	}
#pragma unroll
	for (uint32_t pick = 0; pick < picks; pick++) {
		uint64_t best = MOE_TOP_K_TAKEN;
#pragma unroll
		for (uint32_t place = 0; place < experts / THREADS_PER_WARP;
		     place++) {
			best = keys[place] > best ? keys[place] : best;
		}
		for (uint32_t distance = THREADS_PER_WARP >> 1u; distance != 0;
		     distance >>= 1u) {
			const uint64_t other = __shfl_xor_sync(
				MOE_TOP_K_ALL_BITS, best, (int)distance);
			best = other > best ? other : best;
		}
#pragma unroll
		for (uint32_t place = 0; place < experts / THREADS_PER_WARP;
		     place++) {
			keys[place] = keys[place] == best ? MOE_TOP_K_TAKEN :
							    keys[place];
		}
		picked_experts[pick] = ~(uint32_t)best;
		picked[pick] = affinities[picked_experts[pick]];
	}
#pragma unroll
	for (uint32_t pick = 0; pick < picks; pick++) {
		uint32_t slot = 0;
#pragma unroll
		for (uint32_t other = 0; other < picks; other++) {
			slot += picked_experts[other] < picked_experts[pick] ?
					1u :
					0u;
		}
		if (lane == 0) {
			chosen[slot] = picked_experts[pick];
			weights[slot] = picked[pick];
		}
	}
	__syncwarp();
#pragma unroll
	for (uint32_t slot = 0; slot < picks; slot++) {
		sum += weights[slot];
	}
	if constexpr (picks == MOE_TOP_K_REFERENCE_PICKS) {
		if (reference_order != 0) {
			sum = MOE_TOP_K_REFERENCE_SUM(picked);
		}
	}
	__syncwarp();
	if (lane < picks) {
		weights[lane] = weights[lane] /
				(sum + MOE_TOP_K_WEIGHT_EPSILON) *
				MOE_TOP_K_ROUTE_SCALE;
	}
}

#endif
