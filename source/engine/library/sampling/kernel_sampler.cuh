/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* kernel_sampler.cuh: what kernel_sampler.cu (the sampler) and kernel_sampler_shard.cu (its vocabulary-sharded form,
 * vocabulary-sharded form) share word for word: a candidate's key, the keyed draws' mixer, e_t and the block
 * maximum. */
#ifndef KERNEL_SAMPLER_CUH
#define KERNEL_SAMPLER_CUH

#include "engine/library/kernel_mma_common.cuh"
#include "engine/program/arena_range.h"

#include "sampler_records.h"

#define PACK_DIGEST_POSITION_MULTIPLIER \
	0x9E3779B97F4A7C15ull /* odd: 2^64 divided by the golden ratio */
#define PACK_DIGEST_FIRST_MULTIPLIER \
	0xBB67AE8584CAA73Bull /* odd: the fraction of the square root of 3 */
#define PACK_DIGEST_SECOND_MULTIPLIER \
	0xA54FF53A5F1D36F1ull /* odd: the fraction of the square root of 7 */
#define PACK_DIGEST_FIRST_SHIFT 32u
#define PACK_DIGEST_SECOND_SHIFT 29u
#define PACK_DIGEST_THIRD_SHIFT 32u
#define SAMPLER_WARPS (SAMPLER_THREADS / THREADS_PER_WARP)
#define SAMPLER_TOKENS_PER_LOAD SAMPLER_TOKENS_PER_LOAD_VALUE
#define SAMPLER_TURN (SAMPLER_THREADS * SAMPLER_TOKENS_PER_LOAD)
#define SAMPLER_DIGIT_BITS 10u
#define SAMPLER_BINS 1024u /* 2^SAMPLER_DIGIT_BITS: a bin a thread */
#define SAMPLER_BINS_PER_LANE (SAMPLER_BINS / THREADS_PER_WARP)
#define SAMPLER_DIGITS 3u
#define SAMPLER_EVERY_LANE 0xFFFFFFFFu
#define SAMPLER_WORD_BITS 32u /* of a key's token, and of a bin's words */
#define SAMPLER_HALF 0.5f
#define SAMPLER_KEY_BITS 64u
#define SAMPLER_SECOND_PAIR 2u
#define SAMPLER_LAST_PLACE 3u
#define SAMPLER_SORT_FIRST_RUN \
	2u /* the bitonic network's shortest runs: pairs */

static_assert(SAMPLER_BINS == SAMPLER_THREADS, "each thread clears one bin");
static_assert(sizeof(float4) == SAMPLER_TOKENS_PER_LOAD * sizeof(float) &&
		      LINEAR_OFFSET_ALIGNMENT_BYTES % sizeof(float4) == 0,
	      "a row of a multiple of four tokens begins on 16 bytes");

__device__ static __forceinline__ unsigned long long
sampler_mix(unsigned long long value)
{
	value = (value ^ (value >> PACK_DIGEST_FIRST_SHIFT)) *
		PACK_DIGEST_FIRST_MULTIPLIER;
	value = (value ^ (value >> PACK_DIGEST_SECOND_SHIFT)) *
		PACK_DIGEST_SECOND_MULTIPLIER;
	return value ^ (value >> PACK_DIGEST_THIRD_SHIFT);
}

__device__ static __forceinline__ unsigned long long sampler_key(float value,
								 uint32_t token)
{
	const uint32_t bits = __float_as_uint(value == 0.0f ? 0.0f : value);
	const uint32_t order = value != value ? 0u :
			       bits > FLOAT32_MAGNITUDE_MASK ?
						~bits :
						bits | ~FLOAT32_MAGNITUDE_MASK;
	return (unsigned long long)order << SAMPLER_WORD_BITS |
	       (UINT32_MAX - token);
}

/* e_t of a logit, given x_max and the inverse of the temperature. */
__device__ static __forceinline__ float
sampler_weight(float logit, float scaled_largest, float inverse)
{
	return fmaxf(expf(logit * inverse - scaled_largest), 0.0f);
}

/* The largest key of the block, in every thread. */
__device__ static unsigned long long
sampler_block_maximum(unsigned long long key, unsigned long long *warp_keys)
{
	for (uint32_t distance = THREADS_PER_WARP >> 1u; distance != 0;
	     distance >>= 1u) {
		key = max(key, __shfl_xor_sync(SAMPLER_EVERY_LANE, key,
					       (int)distance));
	}
	__syncthreads(); /* nobody reads warp_keys of an earlier call any more */
	if (threadIdx.x % THREADS_PER_WARP == 0) {
		warp_keys[threadIdx.x / THREADS_PER_WARP] = key;
	}
	__syncthreads();
	for (uint32_t warp = 0; warp < SAMPLER_WARPS; warp++) {
		key = max(key, warp_keys[warp]);
	}
	return key;
}

__device__ static __forceinline__ unsigned long long
sampler_bin(const uint32_t *low, const uint32_t *high, uint32_t bin)
{
	return (unsigned long long)high[bin] << SAMPLER_WORD_BITS | low[bin];
}

/* The block's keys, one a thread, largest first: the key of rank threadIdx.x, in every thread. A bitonic network:
 * strides of a warp or more through scratch [SAMPLER_THREADS], shorter ones by shuffles. Every thread calls it. */
__device__ static unsigned long long
sampler_sort_descending(unsigned long long key, unsigned long long *scratch)
{
	const uint32_t index = threadIdx.x;
	for (uint32_t size = SAMPLER_SORT_FIRST_RUN; size <= SAMPLER_THREADS;
	     size <<= 1u) {
		for (uint32_t stride = size >> 1u; stride != 0; stride >>= 1u) {
			unsigned long long other;
			if (stride < THREADS_PER_WARP) {
				other = __shfl_xor_sync(SAMPLER_EVERY_LANE, key,
							(int)stride);
			} else {
				scratch[index] = key;
				__syncthreads();
				other = scratch[index ^ stride];
				__syncthreads();
			}
			/* a pair's lower index keeps the larger key in a run that falls (index & size clear), the
			 * smaller in one that rises; the last run, the whole block, falls */
			const bool larger = ((index & stride) == 0) ==
					    ((index & size) == 0);
			key = larger ? max(key, other) : min(key, other);
		}
	}
	return key;
}

/* top_k single pass: the keys of a row's tokens (logit_loads, token_count of them, global ids from first_token on) at
 * or above the k-th largest of the threads' own largest keys (thread_best, of the sampler's first pass), largest
 * first: the key of rank threadIdx.x (0 past them) in every thread, their count in *found. k threads hold a key at
 * or above that bound, so the row's k largest keys are among them. More than SAMPLER_THREADS of them: 0 in every
 * thread, *found above SAMPLER_THREADS. top_k from 1 to SAMPLER_THREADS; every thread calls it; keys
 * [SAMPLER_THREADS], found and bound are the block's shared words. */
__device__ static unsigned long long
sampler_top_keys(const float4 *logit_loads, uint32_t token_count,
		 uint32_t first_token, uint32_t top_k,
		 unsigned long long thread_best, unsigned long long *keys,
		 uint32_t *found, unsigned long long *bound)
{
	const unsigned long long ranked =
		sampler_sort_descending(thread_best, keys);
	if (threadIdx.x == top_k - 1u)
		*bound = ranked;
	if (threadIdx.x == 0)
		*found = 0;
	__syncthreads(); /* the sort read keys before its last barrier */
	const unsigned long long lowest = *bound;
	for (uint32_t token = threadIdx.x * SAMPLER_TOKENS_PER_LOAD;
	     token < token_count; token += SAMPLER_TURN) {
		const float4 four =
			logit_loads[token / SAMPLER_TOKENS_PER_LOAD];
		const float values[SAMPLER_TOKENS_PER_LOAD] = { four.x, four.y,
								four.z,
								four.w };
#pragma unroll
		for (uint32_t place = 0; place < SAMPLER_TOKENS_PER_LOAD;
		     place++) {
			const unsigned long long key = sampler_key(
				values[place], first_token + token + place);
			if (key >= lowest) {
				const uint32_t slot = atomicAdd(found, 1u);
				if (slot < SAMPLER_THREADS)
					keys[slot] = key;
			}
		}
	}
	__syncthreads();
	const uint32_t count = *found;
	if (count > SAMPLER_THREADS)
		return 0;
	/* each thread reads its own slot before the sort writes it */
	return sampler_sort_descending(
		threadIdx.x < count ? keys[threadIdx.x] : 0ull, keys);
}

#endif
