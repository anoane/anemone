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

/* A score as an unsigned number of the same order. 0 is no key: it marks an expert that is taken, and every ordered
 * float32 is at least 0x007FFFFF */
__device__ static __forceinline__ uint32_t router_key(float biased)
{
	const uint32_t bits = __float_as_uint(biased);
	const uint32_t ordered =
		biased != biased ? MOE_TOP_K_ALL_BITS :
				   bits ^ ((bits & MOE_TOP_K_SIGN_BIT) != 0 ?
						   MOE_TOP_K_ALL_BITS :
						   MOE_TOP_K_SIGN_BIT);
	return ordered;
}

/* One row of `experts` experts, by one warp: its `picks` experts by slot, and their weights. The reference order's
 * sum is the instance's, for its MOE_TOP_K_REFERENCE_PICKS picks alone. */
template <uint32_t experts, uint32_t picks>
__device__ static __forceinline__ void
router_row(const float *affinities, const float *bias, uint32_t lane,
	   uint32_t reference_order, uint32_t *chosen, float *weights)
{
	uint32_t keys[experts / THREADS_PER_WARP];
	uint32_t picked_experts[picks];
	float picked[picks], sum = 0.0f;
#pragma unroll
	for (uint32_t place = 0, expert = lane;
	     place < experts / THREADS_PER_WARP;
	     place++, expert += THREADS_PER_WARP) {
		keys[place] = router_key(affinities[expert] + bias[expert]);
	}
#pragma unroll
	for (uint32_t pick = 0; pick < picks; pick++) {
		/* the highest key, then the lowest expert that has it: of
		 * equal scores, and of not-a-numbers, the first one */
		uint32_t best = 0;
#pragma unroll
		for (uint32_t place = 0; place < experts / THREADS_PER_WARP;
		     place++) {
			best = keys[place] > best ? keys[place] : best;
		}
		best = __reduce_max_sync(MOE_TOP_K_ALL_BITS, best);
		uint32_t winner = experts;
#pragma unroll
		for (uint32_t place = 0; place < experts / THREADS_PER_WARP;
		     place++) {
			const uint32_t expert = place * THREADS_PER_WARP + lane;
			if (keys[place] == best && expert < winner)
				winner = expert;
		}
		winner = __reduce_min_sync(MOE_TOP_K_ALL_BITS, winner);
#pragma unroll
		for (uint32_t place = 0; place < experts / THREADS_PER_WARP;
		     place++) {
			if (place * THREADS_PER_WARP + lane == winner)
				keys[place] = 0;
		}
		picked_experts[pick] = winner;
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
