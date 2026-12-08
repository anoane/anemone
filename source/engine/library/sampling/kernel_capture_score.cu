/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_capture_score.cu: each landed row of one vocabulary part reduced for anemone capture's scores and compact
 * reference. Device code only, built once per architecture into the module "kernel_capture_score". Contract:
 * capture_score_records.h. Here:
 *   - Thread i takes tokens i, i + CAPTURE_SCORE_THREADS, ... of the row in every pass.
 *   - The reference's cutoff is the sampler's top-k search (kernel_sampler.cu): the largest key with at least chosen
 *     keys at or above it, bit by bit from the highest; keys are distinct, so exactly chosen keys reach it.
 *   - A double's block sum is a butterfly over each warp's lanes (each lane adds the same two numbers, in either
 *     order: every lane holds one sum), then the warps' sums in their order.
 *   - Every thread of a block reaches each of its barriers.
 */
#include "kernel_sampler.cuh"

#include "capture_score_records.h"

#define CAPTURE_SCORE_WARPS (CAPTURE_SCORE_THREADS / THREADS_PER_WARP)

static_assert(CAPTURE_SCORE_THREADS == SAMPLER_THREADS,
	      "the sampler's block maximum takes the block");
static_assert(CAPTURE_SCORE_GATHERED <= CAPTURE_SCORE_THREADS,
	      "a thread a gathered logit");

/* The sum of value over the block, in every thread. */
__device__ static double capture_block_sum(double value, double *warp_sums)
{
	for (uint32_t distance = THREADS_PER_WARP >> 1u; distance != 0;
	     distance >>= 1u) {
		value += __shfl_xor_sync(SAMPLER_EVERY_LANE, value,
					 (int)distance);
	}
	__syncthreads(); /* nobody reads warp_sums of an earlier call any more */
	if (threadIdx.x % THREADS_PER_WARP == 0) {
		warp_sums[threadIdx.x / THREADS_PER_WARP] = value;
	}
	__syncthreads();
	double total = 0.0;
	for (uint32_t warp = 0; warp < CAPTURE_SCORE_WARPS; warp++) {
		total += warp_sums[warp];
	}
	return total;
}

/* l at a global token where it falls in the part, else +0. */
__device__ static __forceinline__ float capture_gathered(const float *logits,
							 uint32_t token,
							 uint32_t first_token,
							 uint32_t token_count)
{
	return token >= first_token && token - first_token < token_count ?
		       logits[token - first_token] :
		       0.0f;
}

extern "C" __global__ void __launch_bounds__(CAPTURE_SCORE_THREADS, 1)
	capture_score(struct capture_score_arguments arguments,
		      unsigned char *arena)
{
	extern __shared__ uint32_t excluded[];
	__shared__ unsigned long long warp_keys[SAMPLER_WARPS],
		chosen_keys[CAPTURE_SCORE_TOP_K];
	__shared__ double warp_sums[CAPTURE_SCORE_WARPS];
	__shared__ uint32_t non_finite, counted;
	const uint32_t tokens = arguments.token_count,
		       first_token = arguments.first_token,
		       words = (tokens + CAPTURE_SCORE_BITS_PER_WORD - 1u) /
			       CAPTURE_SCORE_BITS_PER_WORD;
	const bool is_reference = arguments.mode == CAPTURE_SCORE_REFERENCE;
	const float *const logits =
		(const float *)(arena + arguments.logits_offset) +
		(size_t)blockIdx.y * tokens;
	const uint32_t *const input =
		(const uint32_t *)(arena + arguments.input_offset) +
		(size_t)blockIdx.y * CAPTURE_SCORE_TOP_K;
	for (uint32_t word = threadIdx.x; word < words; word += blockDim.x) {
		excluded[word] = 0;
	}
	if (threadIdx.x == 0) {
		non_finite = 0;
		counted = 0;
	}
	__syncthreads();
	unsigned long long best = 0;
	uint32_t own_non_finite = 0;
	for (uint32_t token = threadIdx.x; token < tokens;
	     token += blockDim.x) {
		const float value = logits[token];
		best = max(best, sampler_key(value, token));
		own_non_finite += isfinite(value) ? 0u : 1u;
	}
	if (own_non_finite != 0) {
		atomicAdd(&non_finite, own_non_finite);
	}
	best = sampler_block_maximum(best, warp_keys);
	const uint32_t argmax = UINT32_MAX - (uint32_t)best;
	const float maximum = logits[argmax];
	const uint32_t chosen =
		is_reference ? min(CAPTURE_SCORE_TOP_K, tokens) : 0u;
	unsigned long long cutoff = 0;
	for (uint32_t remaining = is_reference ? SAMPLER_KEY_BITS : 0u;
	     remaining != 0; remaining--) {
		const unsigned long long trial = cutoff |
						 (1ull << (remaining - 1u));
		if (threadIdx.x == 0) {
			counted = 0;
		}
		__syncthreads();
		uint32_t own_count = 0;
		for (uint32_t token = threadIdx.x; token < tokens;
		     token += blockDim.x) {
			own_count += sampler_key(logits[token], token) >=
						     trial ?
					     1u :
					     0u;
		}
		atomicAdd(&counted, own_count);
		__syncthreads();
		if (counted >= chosen) {
			cutoff = trial;
		}
		__syncthreads();
	}
	if (threadIdx.x == 0) {
		counted = 0;
	}
	__syncthreads();
	if (is_reference) {
		for (uint32_t token = threadIdx.x; token < tokens;
		     token += blockDim.x) {
			const unsigned long long key =
				sampler_key(logits[token], token);
			if (key >= cutoff) {
				chosen_keys[atomicAdd(&counted, 1u)] = key;
				atomicOr(&excluded[token /
						   CAPTURE_SCORE_BITS_PER_WORD],
					 1u << (token %
						CAPTURE_SCORE_BITS_PER_WORD));
			}
		}
	} else if (threadIdx.x < CAPTURE_SCORE_TOP_K) {
		const uint32_t token = input[threadIdx.x];
		if (token >= first_token && token - first_token < tokens) {
			const uint32_t place = token - first_token;
			atomicOr(&excluded[place / CAPTURE_SCORE_BITS_PER_WORD],
				 1u << (place % CAPTURE_SCORE_BITS_PER_WORD));
		}
	}
	__syncthreads();
	double sum = 0.0, tail_sum = 0.0;
	const double largest = (double)maximum;
	for (uint32_t token = threadIdx.x; token < tokens;
	     token += blockDim.x) {
		const double term = exp((double)logits[token] - largest);
		const bool is_excluded =
			(excluded[token / CAPTURE_SCORE_BITS_PER_WORD] >>
			 (token % CAPTURE_SCORE_BITS_PER_WORD)) &
			1u;
		sum += term;
		tail_sum += is_excluded ? 0.0 : term;
	}
	sum = capture_block_sum(sum, warp_sums);
	tail_sum = capture_block_sum(tail_sum, warp_sums);
	/* every thread reads what it writes, then the row's logits are no longer read */
	uint32_t place = CAPTURE_SCORE_GATHERED, id = 0;
	float value = 0.0f;
	if (is_reference && threadIdx.x < chosen) {
		const unsigned long long key = chosen_keys[threadIdx.x];
		place = 0;
		for (uint32_t other = 0; other < chosen; other++) {
			place += chosen_keys[other] > key ? 1u : 0u;
		}
		id = UINT32_MAX - (uint32_t)key;
		value = logits[id];
	} else if (threadIdx.x < CAPTURE_SCORE_TOP_K) {
		place = threadIdx.x;
		value = is_reference ?
				0.0f :
				capture_gathered(logits, input[threadIdx.x],
						 first_token, tokens);
	} else if (threadIdx.x == CAPTURE_SCORE_SCORED) {
		/* the row's scored token by constant indexes: a parameter array read at a varying index is copied to
		 * local memory first */
		uint32_t scored = 0;
#pragma unroll
		for (uint32_t row = 0; row < LINEAR_MAXIMUM_ROWS; row++) {
			scored = row == blockIdx.y ? arguments.scored[row] :
						     scored;
		}
		place = CAPTURE_SCORE_SCORED;
		value = capture_gathered(logits, scored, first_token, tokens);
	}
	__syncthreads();
	struct capture_score_row *const output =
		(struct capture_score_row *)(arena + arguments.logits_offset +
					     (size_t)blockIdx.y * tokens *
						     sizeof(float));
	if (place < CAPTURE_SCORE_TOP_K) {
		output->ids[place] = id;
	}
	if (place < CAPTURE_SCORE_GATHERED) {
		output->logits[place] = value;
	}
	if (threadIdx.x == CAPTURE_SCORE_GATHERED) {
		output->sum = sum;
		output->tail_sum = tail_sum;
		output->maximum = maximum;
		output->argmax = argmax;
		output->non_finite = non_finite;
		output->chosen = chosen;
		for (uint32_t pad = 0; pad < CAPTURE_SCORE_ROW_PAD_WORDS;
		     pad++) {
			output->reserved[pad] = 0;
		}
	}
}
