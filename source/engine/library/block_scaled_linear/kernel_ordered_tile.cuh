/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_ordered_tile.cuh: a tile of a thin product (kernel_trunk_linear.cuh) over E4M3 weights at 8 prepared rows and
 * a width known when the kernel is compiled (--step_shell_kernels), on class 80. Device code only.
 *
 * The sums, powers of two and additions of linear_ordered_chains (kernel_mma_common.cuh), so its bits: warp s of S
 * takes loads s, s + S, .., asks for the next one before it works on the one it holds, and leaves the sums of its
 * load's two blocks in one of two slots of the launch's 64 bytes a thread; its first lane leaves their powers of two.
 * A slot is a round, a load a warp. Behind the round's barrier thread i of the first 128 adds its S loads to result i
 * in ascending order, block 0 then block 1, from +0, while the warps fill the other slot. With the rounds and the rows
 * known nothing is asked of a place or a count, a thread keeps one result in one register, and it hands that result on
 * itself: no result goes back to shared memory.
 */
#ifndef KERNEL_ORDERED_TILE_CUH
#define KERNEL_ORDERED_TILE_CUH

#include "linear_records.h"
#include "engine/library/kernel_mma_common.cuh"

#define ORDERED_TILE_RESULTS \
	(ELEMENTS_PER_LANE * THREADS_PER_WARP) /* 16 outputs of 8 rows */
#define ORDERED_TILE_LEAST_SLICES 4u /* a result a thread */

/* lane: of the thread, its weights and rows set, every column in use. results(row, output of the tile, sum) is called
 * by the threads of the first four warps, once each, behind a barrier that every thread of the block has passed. The
 * loop over the rounds is unrolled `turns` times. */
template <uint32_t slices, uint32_t rounds, int form, uint32_t turns,
	  class Results>
__device__ static __forceinline__ void
linear_ordered_tile(const struct linear_lane &lane, const Results &results)
{
	static_assert(slices >= ORDERED_TILE_LEAST_SLICES &&
			      slices * THREADS_PER_WARP *
					      LINEAR_SHARED_BYTES_PER_THREAD ==
				      LINEAR_ORDERED_SLOTS *
					      ORDERED_TILE_RESULTS * slices *
					      sizeof(float2),
		      "two slots fill the launch's shared memory");
	static_assert(form == LINEAR_FORM_CARRIED ||
			      form == LINEAR_FORM_BFLOAT16_ROWS,
		      "a power of two is a block's, not a row's");
	extern __shared__ float2 ordered_tile_sums[];
	__shared__ float2 ordered_tile_powers[LINEAR_ORDERED_SLOTS][slices];
	const uint32_t thread = threadIdx.x, warp = thread / THREADS_PER_WARP,
		       lane_index = thread % THREADS_PER_WARP,
		       lane_place = lane_index % LANES_PER_LANE_GROUP;
	uint4 first, second;
	linear_fetch_weights<LINEAR_WEIGHTS_E4M3>(&lane, warp, &first, &second);
	struct linear_fed fed = linear_fetch_fed<LINEAR_WEIGHTS_E4M3, form>(
		&lane, lane_place, warp);
	float result = 0.0f;
#pragma unroll turns
	for (uint32_t round = 0; round < rounds; round++) {
		const uint32_t slot = round % LINEAR_ORDERED_SLOTS;
		float2 *const slot_sums =
			ordered_tile_sums +
			slot * (ORDERED_TILE_RESULTS * slices);
		const uint32_t words[WORDS_PER_LOAD] = { first.x,  first.y,
							 first.z,  first.w,
							 second.x, second.y,
							 second.z, second.w };
		const struct linear_fed held = fed;
		if (round + 1u < rounds) {
			const uint32_t next = (round + 1u) * slices + warp;
			linear_fetch_weights<LINEAR_WEIGHTS_E4M3>(
				&lane, next, &first, &second);
			fed = linear_fetch_fed<LINEAR_WEIGHTS_E4M3, form>(
				&lane, lane_place, next);
		}
		float sums[BLOCKS_PER_LOAD][ELEMENTS_PER_LANE],
			powers[BLOCKS_PER_LOAD][ELEMENTS_PER_LANE];
		linear_load_sums<LINEAR_WEIGHTS_E4M3, form>(&lane, words, &held,
							    sums, powers);
#pragma unroll
		for (uint32_t element = 0; element < ELEMENTS_PER_LANE;
		     element++)
			slot_sums[ORDERED_TILE_RESULTS * warp +
				  element * THREADS_PER_WARP + lane_index] =
				make_float2(sums[0][element], sums[1][element]);
		if (lane_index == 0)
			ordered_tile_powers[slot][warp] =
				make_float2(powers[0][0], powers[1][0]);
		__syncthreads();
		if (thread < ORDERED_TILE_RESULTS)
#pragma unroll
			for (uint32_t slice = 0; slice < slices; slice++) {
				const float2 sum =
					slot_sums[ORDERED_TILE_RESULTS * slice +
						  thread];
				const float2 power =
					ordered_tile_powers[slot][slice];
				result = fmaf(sum.y, power.y,
					      fmaf(sum.x, power.x, result));
			}
	}
	if (thread < ORDERED_TILE_RESULTS) /* warp: the lane's element */
		results(lane_place * COLUMNS_PER_LANE + warp % COLUMNS_PER_LANE,
			lane_index / LANES_PER_LANE_GROUP +
				warp / COLUMNS_PER_LANE * OUTPUTS_PER_HALF_TILE,
			result + 0.0f); /* the other slices' +0 */
}

#endif
