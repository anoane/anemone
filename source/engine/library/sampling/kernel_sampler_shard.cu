/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_sampler_shard.cu (vocabulary shards): the sampler over a vocabulary cut into TP_GROUP_MOST_RANKS shards,
 * one on each card of a TP group (sampler_shard_records.h). Device code only, built once per
 * architecture into the module "kernel_sampler_shard". Here:
 *   - Block r answers row r as the sampler's block does, over its shard, with kernel_sampler.cuh's functions and the
 *     global token ids; threads 0 to 3 store this rank's record into card t's slot and then read card t's record of
 *     the row from the local area, each with one 16-byte access; every thread takes the largest of the four keys.
 *   - A block reads its row's session settings from this card's copy, once its word is the step's sequence (the
 *     holder's sampler_settings_push, below, writes every copy at the start of the step).
 *   - top_k_single: the cutoff from the four cards' k largest keys of their shards, one list each (shard_top_k_single),
 *     else (or when a card's keys did not fit) the bisection's 64 exchanges; the same key either way.
 *   - The nucleus' bound from the same lists (shard_nucleus_listed: each card's largest weights), else the search's 33
 *     exchanges; the same bound either way.
 *   - Every card writes the same answers; nothing depends on timing but the waits, which end or trap.
 */
#include "kernel_sampler.cuh"

#include "sampler_shard_records.h"

#define SHARD_RANKS TP_GROUP_MOST_RANKS
#define SHARD_PHASES SAMPLER_SHARD_PHASES

static_assert(SHARD_RANKS <= THREADS_PER_WARP &&
		      SAMPLER_SHARD_RECORD_BYTES == sizeof(uint4),
	      "a lane a rank; a record one 16-byte access");
static_assert(SHARD_RANKS *SAMPLER_SHARD_TOP_K_MOST <= SAMPLER_THREADS &&
		      SAMPLER_SHARD_TOP_K_KEY_BYTES ==
			      sizeof(unsigned long long),
	      "the four lists' keys, one a thread");
static_assert(SHARD_RANKS *SAMPLER_SHARD_NUCLEUS_MOST <= SAMPLER_THREADS &&
		      SAMPLER_SHARD_NUCLEUS_WEIGHTS_OFFSET +
				      SAMPLER_SHARD_NUCLEUS_MOST *
					      sizeof(float) <=
			      SAMPLER_SHARD_TOP_K_LIST_BYTES &&
		      SAMPLER_SHARD_COUNTS_BYTES ==
			      SAMPLER_SHARD_COUNTS * sizeof(uint32_t),
	      "the four lists' weights, one a thread; they fit a list of keys");

/* The shared words of a block's lists. */
struct shard_list_words {
	unsigned long long keys
		[SAMPLER_THREADS]; /* top_k's keys, then the listed weights' masses */
	float weights[SAMPLER_THREADS];
	unsigned long long rank_masses[SHARD_RANKS];
	uint32_t rank_counts[SHARD_RANKS];
	unsigned long long bound, mass;
	uint32_t found, spills;
};

__device__ static __forceinline__ void shard_record_store(uint4 *slot,
							  uint4 record)
{
	asm volatile(
		"st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(
			slot),
		"r"(record.x), "r"(record.y), "r"(record.z), "r"(record.w)
		: "memory");
}

__device__ static __forceinline__ uint4 shard_record_load(const uint4 *slot)
{
	uint4 record;
	asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
		     : "=r"(record.x), "=r"(record.y), "=r"(record.z),
		       "=r"(record.w)
		     : "l"(slot)
		     : "memory");
	return record;
}

/* Optional records publish the tag after payload and consume it before the slot can be reused. */
__device__ static void shard_record_publish(uint4 *slot, uint4 record,
					    uint32_t extended)
{
	if (extended == 0) {
		shard_record_store(slot, record);
		return;
	}
	const uint32_t tag = record.w;
	record.w = 0;
	shard_record_store(slot, record);
	__threadfence_system();
	asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(&slot->w),
		     "r"(tag)
		     : "memory");
}
__device__ static uint32_t shard_record_tag(const uint4 *slot)
{
	uint32_t tag;
	asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
		     : "=r"(tag)
		     : "l"(&slot->w)
		     : "memory");
	return tag;
}
__device__ static void shard_record_retire(uint4 *slot)
{
	const uint32_t cleared = 0;
	asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(&slot->w),
		     "r"(cleared)
		     : "memory");
}

/* The record slot of (parity, phase, source rank, row) in the area at base, for use u. */
__device__ static __forceinline__ uint4 *
shard_slot(unsigned char *base, uint64_t use, uint32_t phase, uint32_t source,
	   uint32_t row)
{
	const uint32_t slot = phase == SAMPLER_SHARD_ENTRY_PHASE ?
				      0u :
				      sampler_shard_slot(use, phase);
	return (uint4 *)base + slot * SHARD_RANKS * LINEAR_MAXIMUM_ROWS +
	       source * LINEAR_MAXIMUM_ROWS + row;
}

/* This rank's (key, logit) of a phase to every card, then the largest key of the four ranks with its logit, in every
 * thread. keys and logits are the block's shared slots of the four ranks. */
__device__ static void
shard_exchange(const struct sampler_shard_arguments *arguments,
	       unsigned char *arena, uint64_t use, uint32_t phase,
	       uint32_t extended, uint32_t row, unsigned long long key,
	       float logit, unsigned long long *keys, float *logits,
	       unsigned long long *best, float *best_logit)
{
	/* Two slots suffice: phase n+1 cannot publish until every rank consumed n. */
	const uint32_t tag = sampler_shard_tag(use, phase, extended);
	const uint32_t thread = threadIdx.x;
	if (thread < SHARD_RANKS) {
		const uint64_t *const peers =
			(const uint64_t *)(arena +
					   arguments->peer_table_offset);
		const bool entry = phase == SAMPLER_SHARD_ENTRY_PHASE;
		unsigned char *const destination = (unsigned char *)
			peers[thread + (entry ? SHARD_RANKS : 0u)];
		shard_record_publish(
			shard_slot(destination, use, phase, arguments->rank,
				   row),
			make_uint4((uint32_t)key,
				   (uint32_t)(key >> SAMPLER_WORD_BITS),
				   __float_as_uint(logit), tag),
			extended);
		unsigned char *const own_base =
			entry ? (unsigned char *)
					peers[SHARD_RANKS + arguments->rank] :
				arena + arguments->exchange_offset;
		uint4 *const own =
			shard_slot(own_base, use, phase, thread, row);
		const long long start = clock64();
		uint4 record =
			extended != 0 ?
				make_uint4(0, 0, 0, shard_record_tag(own)) :
				shard_record_load(own);
		while (record.w != tag) {
			if ((unsigned long long)(clock64() - start) >
			    arguments->deadline_cycles)
				asm volatile("trap;");
			record = extended != 0 ?
					 make_uint4(0, 0, 0,
						    shard_record_tag(own)) :
					 shard_record_load(own);
		}
		if (extended != 0)
			record = shard_record_load(own);
		keys[thread] = (unsigned long long)record.y
				       << SAMPLER_WORD_BITS |
			       record.x;
		logits[thread] = __uint_as_float(record.z);
		/* No peer can reuse this slot before we publish the next phase. Clearing also retires rows that skip
		 * calls. */
		if (extended != 0 && SAMPLER_SHARD_CLEAR_EXTENDED != 0)
			shard_record_retire(own);
	}
	__syncthreads();
	unsigned long long largest = keys[0];
	float largest_logit = logits[0];
	for (uint32_t rank = 1; rank < SHARD_RANKS; rank++) {
		if (keys[rank] > largest) {
			largest = keys[rank];
			largest_logit = logits[rank];
		}
	}
	*best = largest;
	*best_logit = largest_logit;
	__syncthreads(); /* nobody rewrites the slots before every thread read them */
}

/* The list of (source rank, row) in a top-k area at base. */
__device__ static __forceinline__ unsigned char *
shard_top_k_list(unsigned char *base, uint32_t source, uint32_t row)
{
	return base + ((uint64_t)source * LINEAR_MAXIMUM_ROWS + row) *
			      SAMPLER_SHARD_TOP_K_LIST_BYTES;
}

/* This rank's lists of a row, given out by their words (spilled: SAMPLER_SHARD_TOP_K_SPILLED, its own did not fit),
 * then the wait for the row's four lists in this card's own area. True where all four fitted, on every card alike.
 * Every thread that wrote of the lists has passed a system fence. */
__device__ static bool
shard_lists_exchange(const struct sampler_shard_arguments *arguments,
		     unsigned char *arena, uint64_t use, uint32_t row,
		     uint32_t spilled, struct shard_list_words *words)
{
	const uint64_t *const peers =
		(const uint64_t *)(arena + arguments->top_k_peers_offset);
	if (threadIdx.x == 0)
		words->spills = 0;
	__syncthreads(); /* all of this rank's lists before their words */
	const unsigned long long word =
		(use + 1u) * SAMPLER_SHARD_TOP_K_WORD_STRIDE + spilled;
	if (threadIdx.x < SHARD_RANKS) {
		unsigned char *const list =
			shard_top_k_list((unsigned char *)peers[threadIdx.x],
					 arguments->rank, row);
		asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(list),
			     "l"(word)
			     : "memory");
		const unsigned char *const own = shard_top_k_list(
			arena + arguments->top_k_offset, threadIdx.x, row);
		const long long start = clock64();
		unsigned long long seen;
		do {
			asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
				     : "=l"(seen)
				     : "l"(own)
				     : "memory");
			if (seen / SAMPLER_SHARD_TOP_K_WORD_STRIDE !=
				    use + 1u &&
			    (unsigned long long)(clock64() - start) >
				    arguments->deadline_cycles)
				asm volatile("trap;");
		} while (seen / SAMPLER_SHARD_TOP_K_WORD_STRIDE != use + 1u);
		if ((seen & SAMPLER_SHARD_TOP_K_SPILLED) != 0)
			atomicOr(&words->spills, 1u);
	}
	__syncthreads();
	return words->spills == 0;
}

/* top_k_single: the row's k-th largest key over the four shards (sampler_shard_records.h), in every thread, and in
 * *ranked_key the key of rank threadIdx.x; 0 when a card's keys did not fit, on every card alike (the bisection
 * then). */
__device__ static unsigned long long shard_top_k_single(
	const struct sampler_shard_arguments *arguments, unsigned char *arena,
	uint64_t use, uint32_t row, uint32_t top_k, const float4 *logit_loads,
	unsigned long long thread_best, struct shard_list_words *words,
	unsigned long long *ranked_key)
{
	const unsigned long long ranked = sampler_top_keys(
		logit_loads, arguments->shard_size, arguments->first_token,
		top_k, thread_best, words->keys, &words->found, &words->bound);
	const uint32_t spilled = words->found > SAMPLER_THREADS ?
					 SAMPLER_SHARD_TOP_K_SPILLED :
					 0u;
	const uint64_t *const peers =
		(const uint64_t *)(arena + arguments->top_k_peers_offset);
	if (threadIdx.x < top_k && spilled == 0) {
		for (uint32_t rank = 0; rank < SHARD_RANKS; rank++) {
			unsigned long long *const slot =
				(unsigned long long
					 *)(shard_top_k_list(
						    (unsigned char *)peers[rank],
						    arguments->rank, row) +
					    SAMPLER_SHARD_TOP_K_HEADER_BYTES) +
				threadIdx.x;
			asm volatile(
				"st.volatile.global.u64 [%0], %1;" ::"l"(slot),
				"l"(ranked)
				: "memory");
		}
		__threadfence_system();
	}
	if (!shard_lists_exchange(arguments, arena, use, row, spilled, words))
		return 0;
	unsigned long long key = 0;
	if (threadIdx.x < SHARD_RANKS * top_k) {
		const unsigned long long *const slot =
			(const unsigned long long
				 *)(shard_top_k_list(
					    arena + arguments->top_k_offset,
					    threadIdx.x / top_k, row) +
				    SAMPLER_SHARD_TOP_K_HEADER_BYTES) +
			threadIdx.x % top_k;
		asm volatile("ld.volatile.global.u64 %0, [%1];"
			     : "=l"(key)
			     : "l"(slot)
			     : "memory");
	}
	*ranked_key = sampler_sort_descending(key, words->keys);
	if (threadIdx.x == top_k - 1u)
		words->bound = *ranked_key;
	__syncthreads();
	return words->bound;
}

/* A weight's mass, a whole number of 2^-32 (sampler_records.h). */
__device__ static __forceinline__ unsigned long long shard_mass(float weight)
{
	return __float2ull_rn(weight * SAMPLER_MASS_SCALE);
}

/* The mass a nucleus reaches at least, of its candidates' whole mass. */
__device__ static __forceinline__ unsigned long long
shard_nucleus_target(float top_p, unsigned long long mass)
{
	return (unsigned long long)ceil((double)top_p * (double)mass);
}

/* The nucleus' bound among count weights, one a thread from thread 0 on: the bits of the largest whose mass, its own
 * and every larger one's, reaches target, in every thread; 0 where all of them together do not. */
__device__ static uint32_t shard_nucleus_bound(float weight, uint32_t count,
					       unsigned long long target,
					       struct shard_list_words *words,
					       unsigned long long *warp_keys)
{
	const bool listed = threadIdx.x < count;
	if (listed) {
		words->weights[threadIdx.x] = weight;
		words->keys[threadIdx.x] = shard_mass(weight);
	}
	__syncthreads();
	unsigned long long mass = 0;
	for (uint32_t other = 0; listed && other < count; other++)
		mass += words->weights[other] >= weight ? words->keys[other] :
							  0ull;
	return (uint32_t)sampler_block_maximum(
		listed && mass >= target ? __float_as_uint(weight) : 0u,
		warp_keys);
}

/* The nucleus' bound where top_k's lists hold every candidate: thread i's is the key of rank i, below top_k. A key
 * gives its logit back but for a zero's sign and which not-a-number (sampler_key), neither of which a weight keeps. */
__device__ static uint32_t shard_nucleus_ranked(uint32_t top_k, float top_p,
						unsigned long long ranked_key,
						float scaled_largest,
						float inverse,
						struct shard_list_words *words,
						unsigned long long *warp_keys)
{
	const uint32_t order = (uint32_t)(ranked_key >> SAMPLER_WORD_BITS);
	const float logit =
		__uint_as_float(order > FLOAT32_MAGNITUDE_MASK ?
					order & FLOAT32_MAGNITUDE_MASK :
					~order);
	const float weight = sampler_weight(logit, scaled_largest, inverse);
	if (threadIdx.x == 0)
		words->mass = 0;
	__syncthreads();
	if (threadIdx.x < top_k)
		atomicAdd(&words->mass, shard_mass(weight));
	__syncthreads();
	return shard_nucleus_bound(weight, top_k,
				   shard_nucleus_target(top_p, words->mass),
				   words, warp_keys);
}

/* The nucleus' bound from one exchange of each card's weights at or above the floor (sampler_shard_records.h), in
 * every thread; 0, on every card alike, where a list was full or the lists do not reach the target. */
__device__ static uint32_t shard_nucleus_listed(
	const struct sampler_shard_arguments *arguments, unsigned char *arena,
	uint64_t use, uint32_t row, float top_p, unsigned long long cutoff,
	const float *logits, float scaled_largest, float inverse,
	struct shard_list_words *words, unsigned long long *warp_keys)
{
	const float floor = (1.0f - top_p) * SAMPLER_SHARD_NUCLEUS_FLOOR;
	if (threadIdx.x == 0) {
		words->found = 0;
		words->mass = 0;
	}
	__syncthreads();
	unsigned long long local_mass = 0;
	for (uint32_t local = threadIdx.x; local < arguments->shard_size;
	     local += blockDim.x) {
		if (cutoff != 0 &&
		    sampler_key(logits[local], arguments->first_token + local) <
			    cutoff)
			continue;
		const float weight =
			sampler_weight(logits[local], scaled_largest, inverse);
		local_mass += shard_mass(weight);
		if (weight >= floor) {
			const uint32_t slot = atomicAdd(&words->found, 1u);
			if (slot < SAMPLER_SHARD_NUCLEUS_MOST)
				words->weights[slot] = weight;
		}
	}
	atomicAdd(&words->mass, local_mass);
	__syncthreads();
	const uint32_t found = words->found;
	const uint32_t spilled = found > SAMPLER_SHARD_NUCLEUS_MOST ?
					 SAMPLER_SHARD_TOP_K_SPILLED :
					 0u;
	const uint64_t *const peers =
		(const uint64_t *)(arena + arguments->top_k_peers_offset);
	/* thread 0 also the list's mass and count */
	if (spilled == 0 && threadIdx.x < max(found, 1u)) {
		for (uint32_t rank = 0; rank < SHARD_RANKS; rank++) {
			unsigned char *const list =
				shard_top_k_list((unsigned char *)peers[rank],
						 arguments->rank, row);
			if (threadIdx.x == 0) {
				asm volatile(
					"st.volatile.global.u64 [%0], %1;" ::"l"(
						list +
						SAMPLER_SHARD_NUCLEUS_MASS_OFFSET),
					"l"(words->mass)
					: "memory");
				asm volatile(
					"st.volatile.global.u32 [%0], %1;" ::"l"(
						list +
						SAMPLER_SHARD_NUCLEUS_COUNT_OFFSET),
					"r"(found)
					: "memory");
			}
			if (threadIdx.x < found)
				asm volatile(
					"st.volatile.global.f32 [%0], %1;" ::"l"(
						(float *)(list +
							  SAMPLER_SHARD_NUCLEUS_WEIGHTS_OFFSET) +
						threadIdx.x),
					"f"(words->weights[threadIdx.x])
					: "memory");
		}
		__threadfence_system();
	}
	if (!shard_lists_exchange(arguments, arena, use, row, spilled, words))
		return 0;
	const unsigned char *const lists = arena + arguments->top_k_offset;
	if (threadIdx.x < SHARD_RANKS) {
		const unsigned char *const list = shard_top_k_list(
			(unsigned char *)lists, threadIdx.x, row);
		asm volatile("ld.volatile.global.u64 %0, [%1];"
			     : "=l"(words->rank_masses[threadIdx.x])
			     : "l"(list + SAMPLER_SHARD_NUCLEUS_MASS_OFFSET)
			     : "memory");
		asm volatile("ld.volatile.global.u32 %0, [%1];"
			     : "=r"(words->rank_counts[threadIdx.x])
			     : "l"(list + SAMPLER_SHARD_NUCLEUS_COUNT_OFFSET)
			     : "memory");
	}
	__syncthreads();
	uint32_t count = 0; /* the four lists end to end, a weight a thread */
	unsigned long long mass = 0;
	float weight = 0.0f;
	for (uint32_t rank = 0; rank < SHARD_RANKS; rank++) {
		const uint32_t place = threadIdx.x - count;
		if (threadIdx.x >= count && place < words->rank_counts[rank])
			asm volatile(
				"ld.volatile.global.f32 %0, [%1];"
				: "=f"(weight)
				: "l"((const float
					       *)(shard_top_k_list(
							  (unsigned char *)lists,
							  rank, row) +
						  SAMPLER_SHARD_NUCLEUS_WEIGHTS_OFFSET) +
				      place)
				: "memory");
		count += words->rank_counts[rank];
		mass += words->rank_masses[rank];
	}
	return shard_nucleus_bound(weight, count,
				   shard_nucleus_target(top_p, mass), words,
				   warp_keys);
}

extern "C" __global__ void __launch_bounds__(SAMPLER_THREADS, 1)
	sampler_shard(struct sampler_shard_arguments arguments,
		      unsigned char *arena)
{
	__shared__ unsigned long long warp_keys[SAMPLER_WARPS],
		rank_keys[SHARD_RANKS];
	__shared__ float rank_logits[SHARD_RANKS];
	__shared__ uint32_t kept_count;
	__shared__ unsigned long long kept_mass;
	__shared__ struct shard_list_words list_words;
	const struct step_block *const step =
		(const struct step_block *)(arena + arguments.step_offset);
	const struct step_row_record row =
		((const struct step_row_record *)(step + 1))[blockIdx.y];
	struct step_result *const result =
		(struct step_result *)(arena + arguments.result_offset);
	struct step_row_result *const answer =
		(struct step_row_result *)(result + 1) + blockIdx.y;
	const uint32_t shard = arguments.shard_size,
		       first = arguments.first_token;
	const uint32_t row_count = min(step->row_count, gridDim.y);
	const float *const logits =
		(const float *)(arena + arguments.logits_offset) +
		(size_t)blockIdx.y * shard;
	const float4 *const logit_loads = (const float4 *)logits;
	LINEAR_DEVICE_CHECK(step->row_count <= gridDim.y &&
			    arguments.rank < SHARD_RANKS &&
			    arguments.call < SAMPLER_SHARD_CALLS &&
			    shard % SAMPLER_TOKENS_PER_LOAD == 0 &&
			    first + shard <= arguments.vocabulary_size);
	if (blockIdx.y == 0 && threadIdx.x == 0) {
		const struct step_result answered = { step->sequence, row_count,
						      0 };
		*result = answered;
	}
	if (blockIdx.y >= row_count || (row.flags & STEP_ROW_LOGITS) == 0) {
		if (blockIdx.y < row_count && threadIdx.x == 0) {
			answer->token_id = STEP_NO_TOKEN;
			answer->logit = 0.0f;
		}
		return;
	}
	LINEAR_DEVICE_CHECK(row.session_slot < arguments.session_capacity &&
			    row.position >= 0);
	/* the settings: this card's copy, once its word is the step's sequence; read before this rank publishes
	 * anything */
	const unsigned char *const copy = arena + arguments.session_offset;
	const long long settings_start = clock64();
	unsigned long long pushed;
	do {
		asm volatile("ld.acquire.sys.global.u64 %0, [%1];\n"
			     : "=l"(pushed)
			     : "l"(copy)
			     : "memory");
		if (pushed != step->sequence &&
		    (unsigned long long)(clock64() - settings_start) >
			    arguments.deadline_cycles)
			asm volatile("trap;");
	} while (pushed != step->sequence);
	const struct step_session *const settings_address =
		(const struct step_session *)(copy +
					      SAMPLER_SETTINGS_SLOTS_OFFSET +
					      (uint64_t)row.session_slot *
						      STEP_SESSION_BYTES);
	const struct step_session session = *settings_address;
	LINEAR_DEVICE_CHECK(isfinite(session.temperature) &&
			    session.temperature >= 0.0f &&
			    session.top_p > 0.0f && session.top_p <= 1.0f);
	unsigned long long best = 0;
	for (uint32_t local = threadIdx.x * SAMPLER_TOKENS_PER_LOAD;
	     local < shard; local += SAMPLER_TURN) {
		const float4 four =
			logit_loads[local / SAMPLER_TOKENS_PER_LOAD];
		const float values[SAMPLER_TOKENS_PER_LOAD] = { four.x, four.y,
								four.z,
								four.w };
#pragma unroll
		for (uint32_t place = 0; place < SAMPLER_TOKENS_PER_LOAD;
		     place++) {
			best = max(best, sampler_key(values[place],
						     first + local + place));
		}
	}
	const unsigned long long thread_best = best;
	best = sampler_block_maximum(best, warp_keys);
	const uint64_t use =
		step->sequence * SAMPLER_SHARD_CALLS + arguments.call;
	/* the ranks' launches of a call agree on top_p_off, so on extended and on the number of exchanges */
	const bool nucleus = session.top_p < 1.0f && arguments.top_p_off == 0;
	const uint32_t extended = session.top_k != 0 || nucleus ? 1u : 0u;
	uint32_t phase = 0;
	unsigned long long global_best = 0;
	float global_logit = 0.0f;
	if (extended != 0)
		shard_exchange(&arguments, arena, use,
			       SAMPLER_SHARD_ENTRY_PHASE, extended, blockIdx.y,
			       0, 0.0f, rank_keys, rank_logits, &global_best,
			       &global_logit);
	shard_exchange(&arguments, arena, use, phase, extended, blockIdx.y,
		       best, logits[(UINT32_MAX - (uint32_t)best) - first],
		       rank_keys, rank_logits, &global_best, &global_logit);
	phase++;
	const float inverse =
		1.0f / fmaxf(session.temperature, SAMPLER_TEMPERATURE_FLOOR);
	const float scaled_largest = global_logit * inverse;
	if (session.temperature > 0.0f && isfinite(scaled_largest)) {
		unsigned long long cutoff = 0, ranked_key = 0;
		/* a call writes the lists once: top_k's keys, or the nucleus' weights */
		const bool top_k_listed =
			session.top_k != 0 &&
			session.top_k < arguments.vocabulary_size &&
			arguments.top_k_single != 0 &&
			session.top_k <= SAMPLER_SHARD_TOP_K_MOST;
		if (top_k_listed)
			cutoff = shard_top_k_single(&arguments, arena, use,
						    blockIdx.y, session.top_k,
						    logit_loads, thread_best,
						    &list_words, &ranked_key);
		const bool top_k_ranked = cutoff != 0;
		/* every key is above 0: a cutoff of 0 is none yet */
		if (session.top_k != 0 &&
		    session.top_k < arguments.vocabulary_size && cutoff == 0) {
			for (uint32_t remaining = SAMPLER_KEY_BITS;
			     remaining != 0; remaining--) {
				const unsigned long long trial =
					cutoff | (1ull << (remaining - 1u));
				if (threadIdx.x == 0)
					kept_count = 0;
				__syncthreads();
				uint32_t local_count = 0;
				for (uint32_t local = threadIdx.x;
				     local < shard; local += blockDim.x)
					local_count +=
						sampler_key(logits[local],
							    first + local) >=
								trial ?
							1u :
							0u;
				atomicAdd(&kept_count, local_count);
				__syncthreads();
				shard_exchange(&arguments, arena, use, phase,
					       extended, blockIdx.y, kept_count,
					       0.0f, rank_keys, rank_logits,
					       &global_best, &global_logit);
				phase++;
				uint32_t count = 0;
				for (uint32_t rank = 0; rank < SHARD_RANKS;
				     rank++)
					count += (uint32_t)rank_keys[rank];
				if (count >= session.top_k)
					cutoff = trial;
			}
		}
		uint32_t nucleus_threshold = 0;
		if (nucleus) {
			const bool looked = (arguments.top_k_single &
					     SAMPLER_SHARD_LISTS_NUCLEUS) !=
						    0 &&
					    (top_k_ranked || !top_k_listed);
			if (looked)
				nucleus_threshold =
					top_k_ranked ?
						shard_nucleus_ranked(
							session.top_k,
							session.top_p,
							ranked_key,
							scaled_largest, inverse,
							&list_words,
							warp_keys) :
						shard_nucleus_listed(
							&arguments, arena, use,
							blockIdx.y,
							session.top_p, cutoff,
							logits, scaled_largest,
							inverse, &list_words,
							warp_keys);
			if ((arguments.top_k_single &
			     SAMPLER_SHARD_LISTS_COUNTED) != 0 &&
			    threadIdx.x == 0) {
				const uint32_t by =
					nucleus_threshold != 0 ?
						SAMPLER_SHARD_COUNT_LISTED :
					!looked ? SAMPLER_SHARD_COUNT_UNLISTED :
					list_words.spills != 0 ?
						  SAMPLER_SHARD_COUNT_FULL :
						  SAMPLER_SHARD_COUNT_SHORT;
				atomicAdd(
					(uint32_t *)(arena +
						     arguments.top_k_offset +
						     SAMPLER_SHARD_TOP_K_BYTES) +
						by,
					1u);
			}
		}
		if (nucleus && nucleus_threshold == 0) { /* the search */
			unsigned long long target_mass = 0;
			for (uint32_t pass = 0; pass <= SAMPLER_WORD_BITS;
			     pass++) {
				const uint32_t trial =
					pass == 0 ?
						0u :
						nucleus_threshold |
							(1u
							 << (SAMPLER_WORD_BITS -
							     pass));
				if (threadIdx.x == 0)
					kept_mass = 0;
				__syncthreads();
				unsigned long long local_mass = 0;
				for (uint32_t local = threadIdx.x;
				     local < shard; local += blockDim.x) {
					if (cutoff == 0 ||
					    sampler_key(logits[local],
							first + local) >=
						    cutoff) {
						const float weight =
							sampler_weight(
								logits[local],
								scaled_largest,
								inverse);
						if (__float_as_uint(weight) >=
						    trial)
							local_mass +=
								shard_mass(
									weight);
					}
				}
				atomicAdd(&kept_mass, local_mass);
				__syncthreads();
				shard_exchange(&arguments, arena, use, phase,
					       extended, blockIdx.y, kept_mass,
					       0.0f, rank_keys, rank_logits,
					       &global_best, &global_logit);
				phase++;
				unsigned long long mass = 0;
				for (uint32_t rank = 0; rank < SHARD_RANKS;
				     rank++)
					mass += rank_keys[rank];
				if (pass == 0)
					target_mass = shard_nucleus_target(
						session.top_p, mass);
				else if (mass >= target_mass)
					nucleus_threshold = trial;
			}
		}
		const unsigned long long seed_key =
			sampler_mix(step_session_seed(&session));
		const unsigned long long position_key =
			(unsigned long long)(uint32_t)row.position
			<< SAMPLER_POSITION_SHIFT;
		best = 0;
		for (uint32_t local = threadIdx.x * SAMPLER_TOKENS_PER_LOAD;
		     local < shard; local += SAMPLER_TURN) {
			const float4 four =
				logit_loads[local / SAMPLER_TOKENS_PER_LOAD];
			const float values[SAMPLER_TOKENS_PER_LOAD] = {
				sampler_weight(four.x, scaled_largest, inverse),
				sampler_weight(four.y, scaled_largest, inverse),
				sampler_weight(four.z, scaled_largest, inverse),
				sampler_weight(four.w, scaled_largest, inverse)
			};
#pragma unroll
			for (uint32_t place = 0;
			     place < SAMPLER_TOKENS_PER_LOAD; place++) {
				const uint32_t token = first + local + place;
				const unsigned long long hash = sampler_mix(
					seed_key ^
					((position_key | token) *
					 PACK_DIGEST_POSITION_MULTIPLIER));
				const float uniform =
					((float)(uint32_t)(hash >>
							   SAMPLER_UNIFORM_SHIFT) +
					 SAMPLER_HALF) *
					SAMPLER_UNIFORM_SCALE;
				if ((cutoff == 0 ||
				     sampler_key(logits[local + place],
						 token) >= cutoff) &&
				    __float_as_uint(values[place]) >=
					    nucleus_threshold)
					best = max(
						best,
						sampler_key(
							values[place] /
								-logf(uniform),
							token));
			}
		}
		best = sampler_block_maximum(best, warp_keys);
		shard_exchange(
			&arguments, arena, use, phase, extended, blockIdx.y,
			best,
			best == 0 ?
				0.0f :
				logits[(UINT32_MAX - (uint32_t)best) - first],
			rank_keys, rank_logits, &global_best, &global_logit);
		phase++;
	}
	if (extended != 0 && sampler_shard_complete_phases(phase) != phase)
		shard_exchange(&arguments, arena, use, phase, extended,
			       blockIdx.y, global_best, global_logit, rank_keys,
			       rank_logits, &global_best, &global_logit);
	if (threadIdx.x == 0) {
		answer->token_id =
			(int32_t)(UINT32_MAX - (uint32_t)global_best);
		answer->logit = global_logit;
	}
}

extern "C" __global__ void __launch_bounds__(SAMPLER_SETTINGS_PUSH_THREADS)
	sampler_settings_push(const struct sampler_settings_push_arguments
				      __grid_constant__ arguments,
			      unsigned char *arena)
{
	const uint64_t *const copies =
		(const uint64_t *)(arena + arguments.peer_table_offset);
	const uint32_t *const sessions =
		(const uint32_t *)(arena + arguments.sessions_offset);
	for (uint32_t slot = threadIdx.x;
	     slot < arguments.session_capacity *
			    (STEP_SESSION_BYTES / sizeof(uint32_t));
	     slot += blockDim.x) {
		const uint32_t settings = sessions[slot];
		for (uint32_t rank = 0; rank < SHARD_RANKS; rank++) {
			uint32_t *const destination =
				(uint32_t *)((unsigned char *)copies[rank] +
					     SAMPLER_SETTINGS_SLOTS_OFFSET) +
				slot;
			asm volatile("st.volatile.global.u32 [%0], %1;\n" ::"l"(
					     destination),
				     "r"(settings)
				     : "memory");
		}
	}
	__threadfence_system();
	__syncthreads();
	if (threadIdx.x < SHARD_RANKS) {
		const uint64_t sequence =
			((const struct step_block *)(arena +
						     arguments.step_offset))
				->sequence;
		asm volatile("st.release.sys.global.u64 [%0], %1;\n" ::"l"(
				     (unsigned char *)copies[threadIdx.x]),
			     "l"(sequence)
			     : "memory");
	}
}
