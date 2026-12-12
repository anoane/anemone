/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A mixed-width layer's two expert groups (moe_groups_records.h): the job split, the picks' copies and the add. */
#include "moe_groups_records.h"

#define GROUP_WARP 32u
#define GROUP_FULL_MASK 0xffffffffu
#define GROUP_JOBS_WARPS (MOE_GROUP_JOBS_THREADS / GROUP_WARP)

/* The mask's words into the block's shared copy by its first thread, each at a fixed index, then the barrier (a
 * parameter array indexed by a variable would be copied to local memory) */
template <typename group_arguments>
__device__ __forceinline__ void mask_share(uint64_t *shared,
					   const group_arguments &arguments)
{
	if (threadIdx.x == 0) {
#pragma unroll
		for (uint32_t word = 0; word < MOE_GROUP_MASK_WORDS; word++)
			shared[word] = arguments.mask[word];
	}
	__syncthreads();
}

/* An expert's group: 1 where its bit of the shared mask is set, else 0 (an expert past the mask's too) */
__device__ __forceinline__ uint32_t group_of(const uint64_t *mask,
					     uint32_t expert)
{
	return expert < MOE_DISPATCH_MOST_EXPERTS ?
		       (uint32_t)(mask[expert / MOE_GROUP_WORD_BITS] >>
				  (expert % MOE_GROUP_WORD_BITS)) &
			       1u :
		       0u;
}

/* One block: a stretch of the table a pass, each warp's jobs of a group placed behind those of the warps before it
 * and of the passes before; then each group's table filled with empty jobs (every byte zero) to the end. */
extern "C" __global__ void __launch_bounds__(MOE_GROUP_JOBS_THREADS)
	moe_group_jobs(struct moe_group_jobs_arguments arguments,
		       unsigned char *arena)
{
	const struct expert_job_record *const jobs =
		(const struct expert_job_record *)(arena +
						   arguments.jobs_offset);
	struct expert_job_record *const first_group =
		(struct expert_job_record *)(arena +
					     arguments.group_jobs_offset[0]);
	struct expert_job_record *const second_group =
		(struct expert_job_record *)(arena +
					     arguments.group_jobs_offset[1]);
	__shared__ uint32_t warp_counts[MOE_GROUPS][GROUP_JOBS_WARPS];
	__shared__ uint32_t filled[MOE_GROUPS];
	__shared__ uint64_t mask[MOE_GROUP_MASK_WORDS];
	mask_share(mask, arguments);
	const uint32_t lane = threadIdx.x % GROUP_WARP,
		       warp = threadIdx.x / GROUP_WARP;
	if (threadIdx.x < MOE_GROUPS)
		filled[threadIdx.x] = 0;
	__syncthreads();
	for (uint32_t first = 0; first < arguments.job_count;
	     first += MOE_GROUP_JOBS_THREADS) {
		const uint32_t job = first + threadIdx.x;
		const bool routed = job < arguments.job_count &&
				    jobs[job].row_count != 0;
		const uint32_t group =
			routed ? group_of(mask, jobs[job].expert) : 0u;
		uint32_t place = 0;
		for (uint32_t each = 0; each < MOE_GROUPS; each++) {
			const uint32_t ballot = __ballot_sync(
				GROUP_FULL_MASK, routed && group == each);
			if (lane == 0)
				warp_counts[each][warp] = __popc(ballot);
			place = group == each ?
					__popc(ballot & ((1u << lane) - 1u)) :
					place;
		}
		__syncthreads();
		for (uint32_t before = 0; before < warp; before++)
			place += warp_counts[group][before];
		if (routed)
			(group != 0 ? second_group :
				      first_group)[filled[group] + place] =
				jobs[job];
		__syncthreads();
		if (threadIdx.x < MOE_GROUPS)
			for (uint32_t each = 0; each < GROUP_JOBS_WARPS; each++)
				filled[threadIdx.x] +=
					warp_counts[threadIdx.x][each];
		__syncthreads();
	}
	const struct expert_job_record
		empty = {}; /* every byte zero, as the router's */
#pragma unroll
	for (uint32_t each = 0; each < MOE_GROUPS; each++)
		for (uint32_t job = filled[each] + threadIdx.x;
		     job < arguments.job_count; job += MOE_GROUP_JOBS_THREADS)
			(each != 0 ? second_group : first_group)[job] = empty;
}

extern "C" __global__ void __launch_bounds__(MOE_GROUP_THREADS)
	moe_group_picks(struct moe_group_picks_arguments arguments,
			unsigned char *arena)
{
	const struct router_pick *const picks =
		(const struct router_pick *)(arena + arguments.picks_offset);
	struct router_pick *const first =
		(struct router_pick *)(arena + arguments.group_picks_offset[0]);
	struct router_pick *const second =
		(struct router_pick *)(arena + arguments.group_picks_offset[1]);
	__shared__ uint64_t mask[MOE_GROUP_MASK_WORDS];
	mask_share(mask, arguments);
	for (uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
	     index < arguments.pick_count; index += gridDim.x * blockDim.x) {
		const struct router_pick pick = picks[index];
		const struct router_pick none = { MOE_GROUP_NO_EXPERT,
						  pick.route_weight };
		const bool is_second = group_of(mask, pick.expert) != 0;
		first[index] = is_second ? none : pick;
		second[index] = is_second ? pick : none;
	}
}

extern "C" __global__ void __launch_bounds__(MOE_GROUP_THREADS)
	moe_rows_add(struct moe_rows_add_arguments arguments,
		     unsigned char *arena)
{
	float4 *const sums = (float4 *)(arena + arguments.sums_offset);
	const float4 *const addend =
		(const float4 *)(arena + arguments.addend_offset);
	const uint64_t vectors = arguments.value_count / MOE_ROWS_ADD_VECTOR;
	for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
	     index < vectors; index += (uint64_t)gridDim.x * blockDim.x) {
		const float4 first = sums[index], second = addend[index];
		sums[index] =
			make_float4(first.x + second.x, first.y + second.y,
				    first.z + second.z, first.w + second.w);
	}
}
