/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_moe_dispatch.cuh: the MoE router's wide dispatch, a body its instance includes once, after its select:
 * router_wide_select (the affinities of the live rows and each row's picks by kernel_moe_top_k.cuh's warp top-k),
 * router_wide_count, router_wide_place and router_wide_jobs (the pairs' places and the job table, by masks of the rows
 * that chose each expert, transposed in a warp, and scans), router_wide_small (all three in one block), and
 * router_wide_cone (the picks of rows the prefill cone leaves alone taken back). Device
 * code only; the host side is moe_dispatch.{h,c}, the records moe_dispatch_records.h, which give
 * MOE_DISPATCH_EXPERT_MATRICES (an expert's matrices in the job table). The instance defines first (its model's
 * numbers): MOE_DISPATCH_EXPERTS and MOE_DISPATCH_PICKS (a row's experts and picks), MOE_DISPATCH_AFFINITY(score) (a
 * score's affinity) and MOE_DISPATCH_PICKS_IN_ORDER(experts) (a row's picks, by slot, ascending and below the
 * experts).
 */
#ifndef KERNEL_MOE_DISPATCH_CUH
#define KERNEL_MOE_DISPATCH_CUH

#include "engine/library/kernel_mma_common.cuh"
#include "engine/program/arena_range.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/library/moe/kernel_moe_top_k.cuh"

#if !defined(MOE_DISPATCH_EXPERTS) || !defined(MOE_DISPATCH_PICKS) || \
	!defined(MOE_DISPATCH_EXPERT_MATRICES) ||                     \
	!defined(MOE_DISPATCH_AFFINITY) ||                            \
	!defined(MOE_DISPATCH_PICKS_IN_ORDER)
#error "kernel_moe_dispatch.cuh: the instance defines its experts, picks, matrices, affinity and pick order first"
#endif

#define MOE_DISPATCH_EXPERTS_PER_LANE (MOE_DISPATCH_EXPERTS / THREADS_PER_WARP)
#define MOE_DISPATCH_MOST_PAIRS (LINEAR_MAXIMUM_ROWS * MOE_DISPATCH_PICKS)
#define MOE_DISPATCH_ALL_LANES 0xFFFFFFFFu /* every lane of a warp */
#define MOE_DISPATCH_SORT_ROWS ROUTER_SORT_ROWS
#define MOE_DISPATCH_SORT_WARPS (MOE_DISPATCH_SORT_ROWS / THREADS_PER_WARP)
#define MOE_DISPATCH_NO_EXPERT \
	MOE_DISPATCH_EXPERTS /* a pick of a row at or behind the live ones: in no mask */
#define MOE_DISPATCH_PAIRS_BITS \
	16u /* one scan adds the pairs, below 2^16, and the tiles above */
#define MOE_DISPATCH_PAIRS_MASK 0xFFFFu
#define MOE_DISPATCH_LOWER_HALVES \
	0x0000FFFFu /* the bits of a 32-by-32 block's first exchange that stay */

/* The live rows of a wide launch: the step block's row count, at most the record's. */
__device__ static __forceinline__ uint32_t
router_wide_live_rows(const struct router_wide_arguments *arguments,
		      const unsigned char *arena)
{
	const uint32_t step_rows =
		((const struct step_block *)(arena + arguments->step_offset))
			->row_count;
	LINEAR_DEVICE_CHECK(step_rows <= arguments->row_count &&
			    arguments->row_count <= STEP_WIDE_MOST_ROWS &&
			    arguments->reference_order <= 1u);
	return step_rows < arguments->row_count ? step_rows :
						  arguments->row_count;
}

extern "C" __global__ void
router_wide_select(struct router_wide_arguments arguments, unsigned char *arena)
{
	__shared__ float affinities[LINEAR_MAXIMUM_ROWS * MOE_DISPATCH_EXPERTS],
		weights[MOE_DISPATCH_MOST_PAIRS];
	__shared__ uint32_t experts[MOE_DISPATCH_MOST_PAIRS];
	const uint32_t live_rows = router_wide_live_rows(&arguments, arena),
		       lane = threadIdx.x % THREADS_PER_WARP;
	const uint32_t first_row = blockIdx.y * LINEAR_MAXIMUM_ROWS,
		       warp = threadIdx.x / THREADS_PER_WARP;
	LINEAR_DEVICE_CHECK(blockDim.x == ROUTER_THREADS);
	const struct step_block *const step =
		(const struct step_block *)(arena + arguments.step_offset);
	LINEAR_DEVICE_CHECK((step->flags & ~STEP_BLOCK_PADDED) == 0);
	/* Padded programs route their physical capacity. Close inactive picks, even in an empty half view. */
	if ((step->flags & STEP_BLOCK_PADDED) != 0) {
		const uint32_t row = first_row + warp;
		if (row >= live_rows && row < arguments.row_count &&
		    lane < MOE_DISPATCH_PICKS) {
			const struct router_pick empty = {
				MOE_DISPATCH_NO_EXPERT, 0.0f
			};
			((struct router_pick *)(arena + arguments.picks_offset))
				[row * MOE_DISPATCH_PICKS + lane] = empty;
		}
	}
	if (first_row >= live_rows) {
		return;
	}
	const uint32_t rows = live_rows - first_row < LINEAR_MAXIMUM_ROWS ?
				      live_rows - first_row :
				      LINEAR_MAXIMUM_ROWS;
	for (uint32_t index = threadIdx.x; index < rows * MOE_DISPATCH_EXPERTS;
	     index += blockDim.x) { /* as the select's */
		const float score =
			((const float *)(arena + arguments.scores_offset))
				[first_row * MOE_DISPATCH_EXPERTS + index];
		affinities[index] = MOE_DISPATCH_AFFINITY(score);
		((float *)(arena + arguments.affinities_offset))
			[first_row * MOE_DISPATCH_EXPERTS + index] =
				affinities[index];
	}
	__syncthreads();
	if (warp < rows) {
		router_row<MOE_DISPATCH_EXPERTS, MOE_DISPATCH_PICKS>(
			affinities + warp * MOE_DISPATCH_EXPERTS,
			(const float *)(arena + arguments.bias_offset), lane,
			arguments.reference_order,
			experts + warp * MOE_DISPATCH_PICKS,
			weights + warp * MOE_DISPATCH_PICKS);
		if (lane < MOE_DISPATCH_PICKS) {
			/* lane 0 laid the experts out before router_row's barrier; lane l wrote weight l */
			const struct router_pick pick = {
				experts[warp * MOE_DISPATCH_PICKS + lane],
				weights[warp * MOE_DISPATCH_PICKS + lane]
			};
			((struct router_pick *)(arena + arguments.picks_offset))
				[(first_row + warp) * MOE_DISPATCH_PICKS + lane] =
					pick;
		}
	}
}

#define MOE_DISPATCH_ATOMIC_ARCHITECTURE \
	800 /* six atomic words a row, not five exchanges a group */
/* The picks of the thread's row (row t of the block; MOE_DISPATCH_NO_EXPERT at or behind the live rows), then
 * masks[w][e], bit l: row 32 w + l chose expert e. On class 80 a row sets the bits of its picks itself, in masks its
 * warp cleared. Elsewhere a row's choices among each group of 32 experts are a word a lane, which the warp transposes
 * in five exchanges (each swaps the off-diagonal halves of every block of the 32-by-32 bits): lane b then holds the
 * mask of the group's expert b. Every thread reaches the barrier at the end. */
template <bool use_atomics>
__device__ static __forceinline__ void
router_masks(const struct router_wide_arguments *arguments,
	     const unsigned char *arena, uint32_t live_rows,
	     uint32_t (*masks)[MOE_DISPATCH_EXPERTS], uint32_t *experts,
	     float *weights)
{
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       row = blockIdx.y * MOE_DISPATCH_SORT_ROWS + threadIdx.x;
	const struct router_pick *const picks =
		(const struct router_pick *)(arena + arguments->picks_offset) +
		(size_t)row * MOE_DISPATCH_PICKS;
#pragma unroll
	for (uint32_t slot = 0; slot < MOE_DISPATCH_PICKS; slot++) {
		experts[slot] = row < live_rows ? picks[slot].expert :
						  MOE_DISPATCH_NO_EXPERT;
		weights[slot] = row < live_rows ? picks[slot].route_weight :
						  0.0f;
	}
	/* (a live row without picks: one that a launch behind the selects took them from) */
	LINEAR_DEVICE_CHECK(row >= live_rows ||
			    experts[0] == MOE_DISPATCH_NO_EXPERT ||
			    MOE_DISPATCH_PICKS_IN_ORDER(experts));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == MOE_DISPATCH_ATOMIC_ARCHITECTURE
	if constexpr (use_atomics) {
		uint32_t *const own = masks[threadIdx.x / THREADS_PER_WARP];
#pragma unroll
		for (uint32_t expert = lane; expert < MOE_DISPATCH_EXPERTS;
		     expert += THREADS_PER_WARP)
			own[expert] = 0;
		__syncwarp();
#pragma unroll
		for (uint32_t slot = 0; slot < MOE_DISPATCH_PICKS; slot++) {
			if (experts[slot] < MOE_DISPATCH_EXPERTS)
				atomicOr(&own[experts[slot]], 1u << lane);
		}
	} else
#endif
	{
		for (uint32_t group = 0; group < MOE_DISPATCH_EXPERTS_PER_LANE;
		     group++) {
			uint32_t bits = 0, lower = MOE_DISPATCH_LOWER_HALVES;
#pragma unroll
			for (uint32_t slot = 0; slot < MOE_DISPATCH_PICKS;
			     slot++) {
				bits |= experts[slot] / THREADS_PER_WARP ==
							group ?
						1u << (experts[slot] %
						       THREADS_PER_WARP) :
						0u;
			}
#pragma unroll
			for (uint32_t distance = THREADS_PER_WARP >> 1u;
			     distance != 0;
			     distance >>= 1u, lower ^= lower << distance) {
				const uint32_t other =
					__shfl_xor_sync(MOE_DISPATCH_ALL_LANES,
							bits, (int)distance);
				bits = (lane & distance) == 0 ?
					       (bits & lower) | ((other & lower)
								 << distance) :
					       (bits & ~lower) |
						       ((other >> distance) &
							lower);
			}
			masks[threadIdx.x / THREADS_PER_WARP]
			     [group * THREADS_PER_WARP + lane] = bits;
		}
	}
	__syncthreads();
}

template <bool use_atomics>
__device__ __forceinline__ void
router_wide_count_body(struct router_wide_arguments arguments,
		       unsigned char *arena)
{
	__shared__ uint32_t masks[MOE_DISPATCH_SORT_WARPS][MOE_DISPATCH_EXPERTS];
	const uint32_t live_rows = router_wide_live_rows(&arguments, arena);
	uint32_t experts[MOE_DISPATCH_PICKS], count = 0;
	float weights[MOE_DISPATCH_PICKS];
	LINEAR_DEVICE_CHECK(blockDim.x == MOE_DISPATCH_SORT_ROWS);
	if (blockIdx.y * MOE_DISPATCH_SORT_ROWS < live_rows) {
		router_masks<use_atomics>(&arguments, arena, live_rows, masks,
					  experts, weights);
		for (uint32_t warp = 0; warp < MOE_DISPATCH_SORT_WARPS;
		     warp++) {
			count += (uint32_t)__popc(masks[warp][threadIdx.x]);
		}
		((uint32_t *)(arena + arguments.counts_offset))
			[blockIdx.y * MOE_DISPATCH_EXPERTS + threadIdx.x] =
				count;
	}
}

extern "C" __global__ void
router_wide_count(struct router_wide_arguments arguments, unsigned char *arena)
{
	router_wide_count_body<false>(arguments, arena);
}

extern "C" __global__ void
router_wide_count_atomic(struct router_wide_arguments arguments,
			 unsigned char *arena)
{
	router_wide_count_body<true>(arguments, arena);
}

/* The sum of value over the block's threads before this one, and over all of them. */
__device__ static __forceinline__ uint32_t
router_sum_before(uint32_t value, uint32_t *warp_sums, uint32_t *all)
{
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       warp = threadIdx.x / THREADS_PER_WARP;
	uint32_t inclusive = value, below = 0, sum = 0;
	for (uint32_t distance = 1; distance < THREADS_PER_WARP;
	     distance <<= 1u) {
		const uint32_t other = __shfl_up_sync(MOE_DISPATCH_ALL_LANES,
						      inclusive, distance);
		inclusive += lane >= distance ? other : 0u;
	}
	if (lane == THREADS_PER_WARP - 1u) {
		warp_sums[warp] = inclusive;
	}
	__syncthreads();
	for (uint32_t other = 0; other < MOE_DISPATCH_SORT_WARPS; other++) {
		below += other < warp ? warp_sums[other] : 0u;
		sum += warp_sums[other];
	}
	*all = sum;
	return below + inclusive - value;
}

template <bool use_atomics>
__device__ __forceinline__ void
router_wide_place_body(struct router_wide_arguments arguments,
		       unsigned char *arena)
{
	__shared__ uint32_t masks[MOE_DISPATCH_SORT_WARPS][MOE_DISPATCH_EXPERTS],
		starts[MOE_DISPATCH_SORT_WARPS][MOE_DISPATCH_EXPERTS],
		warp_sums[MOE_DISPATCH_SORT_WARPS];
	const uint32_t live_rows = router_wide_live_rows(&arguments, arena),
		       block = blockIdx.y, expert = threadIdx.x;
	const uint32_t used_blocks = (live_rows + MOE_DISPATCH_SORT_ROWS - 1u) /
				     MOE_DISPATCH_SORT_ROWS,
		       row = block * MOE_DISPATCH_SORT_ROWS + threadIdx.x;
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       warp = threadIdx.x / THREADS_PER_WARP;
	const uint32_t *const counts =
		(const uint32_t *)(arena + arguments.counts_offset);
	uint32_t experts[MOE_DISPATCH_PICKS], total = 0, before = 0, all = 0;
	float weights[MOE_DISPATCH_PICKS];
	LINEAR_DEVICE_CHECK(blockDim.x == MOE_DISPATCH_SORT_ROWS);
	if (block != 0 && block >= used_blocks) {
		return;
	}
	for (uint32_t other = 0; other < used_blocks; other++) {
		total += counts[other * MOE_DISPATCH_EXPERTS + expert];
		before +=
			other < block ?
				counts[other * MOE_DISPATCH_EXPERTS + expert] :
				0u;
	}
	const uint32_t tiles = (total + WIDE_TILE_PAIRS - 1u) / WIDE_TILE_PAIRS;
	const uint32_t first = router_sum_before(
		tiles << MOE_DISPATCH_PAIRS_BITS | total, warp_sums, &all);
	const uint32_t first_pair = first & MOE_DISPATCH_PAIRS_MASK,
		       first_tile = first >> MOE_DISPATCH_PAIRS_BITS;
	uint32_t start = first_pair + before;
	LINEAR_DEVICE_CHECK(
		(all & MOE_DISPATCH_PAIRS_MASK) <=
			live_rows * MOE_DISPATCH_PICKS &&
		(all & MOE_DISPATCH_PAIRS_MASK) % MOE_DISPATCH_PICKS == 0);
	router_masks<use_atomics>(&arguments, arena, live_rows, masks, experts,
				  weights);
	for (uint32_t other = 0; other < MOE_DISPATCH_SORT_WARPS; other++) {
		starts[other][expert] = start;
		start += (uint32_t)__popc(masks[other][expert]);
	}
	LINEAR_DEVICE_CHECK(
		block >= used_blocks ||
		start - first_pair - before ==
			counts[block * MOE_DISPATCH_EXPERTS + expert]);
	__syncthreads();
#pragma unroll
	for (uint32_t slot = 0; slot < MOE_DISPATCH_PICKS; slot++) {
		if (experts[slot] != MOE_DISPATCH_NO_EXPERT) {
			const uint32_t place =
				starts[warp][experts[slot]] +
				(uint32_t)__popc(masks[warp][experts[slot]] &
						 ((1u << lane) - 1u));
			const struct wide_pair pair = {
				row * MOE_DISPATCH_PICKS + slot, weights[slot]
			};
			LINEAR_DEVICE_CHECK(place < arguments.row_count *
							    MOE_DISPATCH_PICKS);
			((struct wide_pair *)(arena +
					      arguments.pairs_offset))[place] =
				pair;
		}
	}
	if (block != 0) {
		return;
	}
	const uint64_t *const offsets =
		(const uint64_t *)(arena + arguments.expert_offsets_offset) +
		(size_t)expert * MOE_DISPATCH_EXPERT_MATRICES;
	const uint64_t gate = offsets[ROUTER_GATE], up = offsets[ROUTER_UP];
	const uint64_t down = offsets[ROUTER_DOWN];
	const uint32_t tile_count = ROUTER_WIDE_TILES(arguments.row_count);
	const struct wide_run run = { first_pair, total };
	struct wide_expert_tile *const tile_array =
		(struct wide_expert_tile *)(arena + arguments.tiles_offset);
	LINEAR_DEVICE_CHECK(
		tiles == 0 ||
		(linear_entry_is_held(gate, arguments.weights_offset,
				      arguments.gate_up_last_offset) &&
		 linear_entry_is_held(up, arguments.weights_offset,
				      arguments.gate_up_last_offset) &&
		 linear_entry_is_held(down, arguments.weights_offset,
				      arguments.down_last_offset) &&
		 first_tile + tiles <= tile_count));
	((struct wide_run *)(arena + arguments.runs_offset))[expert] = run;
	for (uint32_t tile = 0, taken = 0; tile < tiles;
	     tile++, taken += WIDE_TILE_PAIRS) {
		const uint32_t pair_count = total - taken < WIDE_TILE_PAIRS ?
						    total - taken :
						    WIDE_TILE_PAIRS;
		const struct wide_expert_tile filled = { gate, up, down,
							 first_pair + taken,
							 pair_count };
		tile_array[first_tile + tile] = filled;
	}
	for (uint32_t tile = (all >> MOE_DISPATCH_PAIRS_BITS) + threadIdx.x;
	     tile < tile_count; tile += blockDim.x) {
		const struct wide_expert_tile empty = { 0, 0, 0, 0, 0 };
		tile_array[tile] = empty;
	}
}

extern "C" __global__ void
router_wide_place(struct router_wide_arguments arguments, unsigned char *arena)
{
	router_wide_place_body<false>(arguments, arena);
}

extern "C" __global__ void
router_wide_place_atomic(struct router_wide_arguments arguments,
			 unsigned char *arena)
{
	router_wide_place_body<true>(arguments, arena);
}

/* The job table of the runs: thread e cuts expert e's run in jobs of 8 pairs after the jobs of the lower experts (a
 * scan of the job counts), copies each pair's index and weight, and the threads clear the jobs behind the last. */
extern "C" __global__ void
router_wide_jobs(struct router_wide_arguments arguments, unsigned char *arena)
{
	__shared__ uint32_t warp_sums[MOE_DISPATCH_SORT_WARPS];
	const uint32_t expert = threadIdx.x,
		       capacity = ROUTER_WIDE_JOBS(arguments.row_count);
	const struct wide_run run =
		((const struct wide_run *)(arena +
					   arguments.runs_offset))[expert];
	const uint32_t jobs = (run.pair_count + LINEAR_MAXIMUM_ROWS - 1u) /
			      LINEAR_MAXIMUM_ROWS;
	uint32_t all = 0;
	const uint32_t first_job = router_sum_before(jobs, warp_sums, &all);
	LINEAR_DEVICE_CHECK(blockDim.x == MOE_DISPATCH_SORT_ROWS &&
			    gridDim.y == 1 && all <= capacity);
	const uint64_t *const offsets =
		(const uint64_t *)(arena + arguments.expert_offsets_offset) +
		(size_t)expert * MOE_DISPATCH_EXPERT_MATRICES;
	const struct wide_pair *const pairs =
		(const struct wide_pair *)(arena + arguments.pairs_offset) +
		run.first_pair;
	struct expert_job_record *const job_array =
		(struct expert_job_record *)(arena + arguments.jobs_offset);
	for (uint32_t job = 0, taken = 0; job < jobs;
	     job++, taken += LINEAR_MAXIMUM_ROWS) {
		struct expert_job_record filled = { offsets[ROUTER_GATE],
						    offsets[ROUTER_UP],
						    offsets[ROUTER_DOWN],
						    0,
						    expert,
						    { 0 },
						    { 0 } };
		filled.row_count = run.pair_count - taken <
						   LINEAR_MAXIMUM_ROWS ?
					   run.pair_count - taken :
					   LINEAR_MAXIMUM_ROWS;
		for (uint32_t column = 0; column < filled.row_count; column++) {
			filled.pair_index[column] =
				pairs[taken + column].pair_index;
			filled.route_weight[column] =
				pairs[taken + column].route_weight;
		}
		job_array[first_job + job] = filled;
	}
	for (uint32_t job = all + threadIdx.x; job < capacity;
	     job += blockDim.x) {
		const struct expert_job_record empty = { 0, 0,	   0,	 0,
							 0, { 0 }, { 0 } };
		job_array[job] = empty;
	}
}

/* router_wide_cone (moe_dispatch_records.h), in front of the counts: a row a thread */
extern "C" __global__ void __launch_bounds__(ROUTER_CONE_THREADS)
	router_wide_cone(struct router_wide_cone_arguments arguments,
			 unsigned char *arena)
{
	const uint32_t row = blockIdx.x * ROUTER_CONE_THREADS + threadIdx.x;
	const struct step_block *const step =
		(const struct step_block *)(arena + arguments.step_offset);
	const struct step_row_record *const rows =
		(const struct step_row_record *)(arena + arguments.step_offset +
						 STEP_BLOCK_BYTES_VALUE);
	LINEAR_DEVICE_CHECK(blockDim.x == ROUTER_CONE_THREADS &&
			    step->row_count <= arguments.row_count);
	if (row >= step->row_count || row >= arguments.row_count ||
	    !STEP_ROW_CONE_SKIPS(rows[row].flags, arguments.decoder_layer))
		return;
#pragma unroll
	for (uint32_t slot = 0; slot < MOE_DISPATCH_PICKS; slot++)
		((struct router_pick *)(arena + arguments.picks_offset))
			[(size_t)row * MOE_DISPATCH_PICKS + slot] = {
				MOE_DISPATCH_NO_EXPERT, 0.0f
			};
}

/* router_wide_small (moe_dispatch.h): at most S rows, one block, the count, the place and the jobs of one launch.
 * Thread t takes row t and expert t; its expert's pairs are its block's masks' count (the count kernel's sum, the
 * counts scratch unwritten), the place's scan and writes as the place's block 0 (no pairs in lower blocks), then
 * behind a barrier (every pair placed) the jobs' as theirs: the same pairs, runs, tiles and jobs. */
template <bool use_atomics>
__device__ __forceinline__ void
router_wide_small_body(struct router_wide_arguments arguments,
		       unsigned char *arena)
{
	__shared__ uint32_t masks[MOE_DISPATCH_SORT_WARPS][MOE_DISPATCH_EXPERTS],
		starts[MOE_DISPATCH_SORT_WARPS][MOE_DISPATCH_EXPERTS],
		warp_sums[MOE_DISPATCH_SORT_WARPS];
	const uint32_t live_rows = router_wide_live_rows(&arguments, arena),
		       expert = threadIdx.x, row = threadIdx.x;
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       warp = threadIdx.x / THREADS_PER_WARP;
	uint32_t experts[MOE_DISPATCH_PICKS], total = 0, all = 0;
	float weights[MOE_DISPATCH_PICKS];
	LINEAR_DEVICE_CHECK(blockDim.x == MOE_DISPATCH_SORT_ROWS &&
			    gridDim.y == 1 &&
			    arguments.row_count <= MOE_DISPATCH_SORT_ROWS);
	router_masks<use_atomics>(&arguments, arena, live_rows, masks, experts,
				  weights);
	for (uint32_t other = 0; other < MOE_DISPATCH_SORT_WARPS; other++) {
		total += (uint32_t)__popc(masks[other][expert]);
	}
	const uint32_t tiles = (total + WIDE_TILE_PAIRS - 1u) / WIDE_TILE_PAIRS;
	const uint32_t first = router_sum_before(
		tiles << MOE_DISPATCH_PAIRS_BITS | total, warp_sums, &all);
	const uint32_t first_pair = first & MOE_DISPATCH_PAIRS_MASK,
		       first_tile = first >> MOE_DISPATCH_PAIRS_BITS;
	uint32_t start = first_pair;
	LINEAR_DEVICE_CHECK(
		(all & MOE_DISPATCH_PAIRS_MASK) <=
			live_rows * MOE_DISPATCH_PICKS &&
		(all & MOE_DISPATCH_PAIRS_MASK) % MOE_DISPATCH_PICKS == 0);
	for (uint32_t other = 0; other < MOE_DISPATCH_SORT_WARPS; other++) {
		starts[other][expert] = start;
		start += (uint32_t)__popc(masks[other][expert]);
	}
	__syncthreads();
#pragma unroll
	for (uint32_t slot = 0; slot < MOE_DISPATCH_PICKS; slot++) {
		if (experts[slot] != MOE_DISPATCH_NO_EXPERT) {
			const uint32_t place =
				starts[warp][experts[slot]] +
				(uint32_t)__popc(masks[warp][experts[slot]] &
						 ((1u << lane) - 1u));
			const struct wide_pair pair = {
				row * MOE_DISPATCH_PICKS + slot, weights[slot]
			};
			LINEAR_DEVICE_CHECK(place < arguments.row_count *
							    MOE_DISPATCH_PICKS);
			((struct wide_pair *)(arena +
					      arguments.pairs_offset))[place] =
				pair;
		}
	}
	const uint64_t *const offsets =
		(const uint64_t *)(arena + arguments.expert_offsets_offset) +
		(size_t)expert * MOE_DISPATCH_EXPERT_MATRICES;
	const uint64_t gate = offsets[ROUTER_GATE], up = offsets[ROUTER_UP];
	const uint64_t down = offsets[ROUTER_DOWN];
	const uint32_t tile_count = ROUTER_WIDE_TILES(arguments.row_count);
	const struct wide_run run = { first_pair, total };
	struct wide_expert_tile *const tile_array =
		(struct wide_expert_tile *)(arena + arguments.tiles_offset);
	LINEAR_DEVICE_CHECK(
		tiles == 0 ||
		(linear_entry_is_held(gate, arguments.weights_offset,
				      arguments.gate_up_last_offset) &&
		 linear_entry_is_held(up, arguments.weights_offset,
				      arguments.gate_up_last_offset) &&
		 linear_entry_is_held(down, arguments.weights_offset,
				      arguments.down_last_offset) &&
		 first_tile + tiles <= tile_count));
	((struct wide_run *)(arena + arguments.runs_offset))[expert] = run;
	for (uint32_t tile = 0, taken = 0; tile < tiles;
	     tile++, taken += WIDE_TILE_PAIRS) {
		const uint32_t pair_count = total - taken < WIDE_TILE_PAIRS ?
						    total - taken :
						    WIDE_TILE_PAIRS;
		const struct wide_expert_tile filled = { gate, up, down,
							 first_pair + taken,
							 pair_count };
		tile_array[first_tile + tile] = filled;
	}
	for (uint32_t tile = (all >> MOE_DISPATCH_PAIRS_BITS) + threadIdx.x;
	     tile < tile_count; tile += blockDim.x) {
		const struct wide_expert_tile empty = { 0, 0, 0, 0, 0 };
		tile_array[tile] = empty;
	}
	/* every pair placed and every run written before the jobs read them (the jobs kernel's input) */
	__syncthreads();
	const uint32_t capacity = ROUTER_WIDE_JOBS(arguments.row_count);
	const uint32_t jobs = (run.pair_count + LINEAR_MAXIMUM_ROWS - 1u) /
			      LINEAR_MAXIMUM_ROWS;
	uint32_t job_total = 0;
	const uint32_t first_job =
		router_sum_before(jobs, warp_sums, &job_total);
	LINEAR_DEVICE_CHECK(job_total <= capacity);
	const struct wide_pair *const pairs =
		(const struct wide_pair *)(arena + arguments.pairs_offset) +
		run.first_pair;
	struct expert_job_record *const job_array =
		(struct expert_job_record *)(arena + arguments.jobs_offset);
	for (uint32_t job = 0, taken = 0; job < jobs;
	     job++, taken += LINEAR_MAXIMUM_ROWS) {
		struct expert_job_record filled = { gate,   up,	   down, 0,
						    expert, { 0 }, { 0 } };
		filled.row_count = run.pair_count - taken <
						   LINEAR_MAXIMUM_ROWS ?
					   run.pair_count - taken :
					   LINEAR_MAXIMUM_ROWS;
		for (uint32_t column = 0; column < filled.row_count; column++) {
			filled.pair_index[column] =
				pairs[taken + column].pair_index;
			filled.route_weight[column] =
				pairs[taken + column].route_weight;
		}
		job_array[first_job + job] = filled;
	}
	for (uint32_t job = job_total + threadIdx.x; job < capacity;
	     job += blockDim.x) {
		const struct expert_job_record empty = { 0, 0,	   0,	 0,
							 0, { 0 }, { 0 } };
		job_array[job] = empty;
	}
}

extern "C" __global__ void
router_wide_small(struct router_wide_arguments arguments, unsigned char *arena)
{
	router_wide_small_body<false>(arguments, arena);
}

extern "C" __global__ void
router_wide_small_atomic(struct router_wide_arguments arguments,
			 unsigned char *arena)
{
	router_wide_small_body<true>(arguments, arena);
}

#endif
