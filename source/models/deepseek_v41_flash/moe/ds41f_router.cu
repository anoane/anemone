/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_router.cu: the router of one layer, and the draft's (router_select_draft: the select's template stamped for 128
 * experts and 3 picks). Device code only, built once per architecture into the module "ds41f_router". Contract:
 * ds41f_router_records.h. The block takes the affinities of the live rows into shared memory. Warp r takes row r, lane
 * l experts l + 32 j as keys in the top-k's order (the radix order of a float32, then the lower expert), and takes the
 * warp's largest key out six times: the six in the top-k's order. Lane 0 lays them out by slot; every lane forms the
 * same sum. Thread i below 6 L takes pair i (row i / 6, slot i % 6): its column is the count of earlier pairs of its
 * expert, its job the count of lower experts some pair takes first; column 0 writes the rest of the job, and all zero
 * the empty jobs. Every thread reaches the three barriers. The wide select takes its rows eight a block through the
 * same warps (the wide kernels are the library's kernel_moe_dispatch.cuh, instantiated at the end at the model's
 * numbers). Its count and place give thread t of a block row t and expert t: a warp turns its rows' picks into a mask
 * an expert (bit l: lane l's row chose it) by a transpose of bits, so a pair's place adds the pairs of lower experts (a
 * scan of every block's counts), of its expert in lower blocks (their counts), in lower warps (their masks) and in
 * lower lanes (its mask below its lane). A block leaves early only as a whole. The jobs give thread t expert t: its
 * first job is a scan of the experts' job counts.
 */
#include "ds41f_router.cuh"
/* the warp top-k (kernel_moe_top_k.cuh) on the model's weights and its picks' reference order (ds41f_router.cuh):
 * its instance names, for this include alone */
#define MOE_TOP_K_WEIGHT_EPSILON DS41F_ROUTER_WEIGHT_EPSILON
#define MOE_TOP_K_ROUTE_SCALE DS41F_ROUTE_SCALE
#define MOE_TOP_K_REFERENCE_PICKS DS41F_ROUTER_PICKS
#define MOE_TOP_K_REFERENCE_SUM(picked) DS41F_ROUTER_REFERENCE_SUM(picked)
#include "engine/library/moe/kernel_moe_top_k.cuh"
#undef MOE_TOP_K_WEIGHT_EPSILON
#undef MOE_TOP_K_ROUTE_SCALE
#undef MOE_TOP_K_REFERENCE_PICKS
#undef MOE_TOP_K_REFERENCE_SUM
#include "engine/program/arena_range.h"


/* The select of `experts` experts and `picks` picks a row (ds41f_router_records.h): the model's, and the draft's in the
 * fixed order alone. */
template <uint32_t experts, uint32_t picks>
__device__ static __forceinline__ void
router_select(struct ds41f_router_select_arguments arguments, unsigned char *arena)
{
	__shared__ float affinities[LINEAR_MAXIMUM_ROWS * experts],
		pair_weights[LINEAR_MAXIMUM_ROWS * picks];
	__shared__ uint32_t pair_experts[LINEAR_MAXIMUM_ROWS * picks];
	const uint32_t step_rows =
		((const struct step_block *)(arena + arguments.step_offset))
			->row_count;
	const uint32_t live_rows = step_rows < arguments.row_count ?
					   step_rows :
					   arguments.row_count;
	const uint32_t warp = threadIdx.x / THREADS_PER_WARP,
		       pair = threadIdx.x, pair_count = live_rows * picks;
	LINEAR_DEVICE_CHECK(blockDim.x == ROUTER_THREADS &&
			    arguments.row_count <= LINEAR_MAXIMUM_ROWS &&
			    step_rows <= arguments.row_count &&
			    arguments.reference_order <=
				    (picks == DS41F_ROUTER_PICKS ? 1u : 0u));
	for (uint32_t index = threadIdx.x; index < live_rows * experts;
	     index += blockDim.x) {
		const float score = ((
			const float *)(arena + arguments.scores_offset))[index];
		affinities[index] = sqrtf(score > DS41F_ROUTER_SOFTPLUS_THRESHOLD ?
						  score :
						  log1pf(expf(score)));
		((float *)(arena + arguments.affinities_offset))[index] =
			affinities[index];
	}
    __syncthreads();
    DS41F_ROUTER_SELECT_JOBS(arguments, (const float *)(arena + arguments.bias_offset), experts, picks);
}

extern "C" __global__ void
router_select_entry(struct ds41f_router_select_arguments arguments,
		    unsigned char *arena)
{
	router_select<DS41F_ROUTER_EXPERTS, DS41F_ROUTER_PICKS>(arguments,
								arena);
}

extern "C" __global__ void
router_select_draft(struct ds41f_router_select_arguments arguments,
		    unsigned char *arena)
{
	router_select<DS41F_DRAFT_EXPERTS, DS41F_DRAFT_EXPERTS_PER_ROW>(
		arguments, arena);
}

/* Paired proposals alone. The fixed-order router still normalizes the selected affinities. */
extern "C" __global__ void
router_select_draft_one(struct ds41f_router_select_arguments arguments,
			unsigned char *arena)
{
	router_select<DS41F_DRAFT_EXPERTS, 1u>(arguments, arena);
}

/* The wide dispatch (kernel_moe_dispatch.cuh) at the model's experts and picks, its affinity the select's
 * sqrt(softplus(score)) and its six picks in order. */
#define MOE_DISPATCH_EXPERTS DS41F_ROUTER_EXPERTS
#define MOE_DISPATCH_PICKS DS41F_ROUTER_PICKS
#define MOE_DISPATCH_AFFINITY(score)                                       \
	sqrtf((score) > DS41F_ROUTER_SOFTPLUS_THRESHOLD ? (score) : \
							  log1pf(expf(score)))
#define MOE_DISPATCH_PICKS_IN_ORDER(experts)                               \
	((experts)[DS41F_ROUTER_FIRST] < (experts)[DS41F_ROUTER_SECOND] && \
	 (experts)[DS41F_ROUTER_SECOND] < (experts)[DS41F_ROUTER_THIRD] && \
	 (experts)[DS41F_ROUTER_THIRD] < (experts)[DS41F_ROUTER_FOURTH] && \
	 (experts)[DS41F_ROUTER_FOURTH] < (experts)[DS41F_ROUTER_FIFTH] && \
	 (experts)[DS41F_ROUTER_FIFTH] < (experts)[DS41F_ROUTER_SIXTH] &&  \
	 (experts)[DS41F_ROUTER_SIXTH] < DS41F_ROUTER_EXPERTS)
#include "engine/library/moe/kernel_moe_dispatch.cuh"

RECORD_HOLDS(DS41F_ROUTER_EXPERTS % THREADS_PER_WARP == 0 &&
	     DS41F_ROUTER_MOST_PAIRS <= ROUTER_THREADS &&
	     STEP_WIDE_MOST_ROWS * DS41F_ROUTER_PICKS <=
		     MOE_DISPATCH_PAIRS_MASK &&
	     ROUTER_WIDE_TILES(STEP_WIDE_MOST_ROWS) <= MOE_DISPATCH_PAIRS_MASK);
