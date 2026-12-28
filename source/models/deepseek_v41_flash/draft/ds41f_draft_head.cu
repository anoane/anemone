/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_draft_head.cu: the draft's 4-bit head. Device code only, built once per architecture into the module
 * "ds41f_draft_head". Contract: ds41f_draft_head_records.h. Here:
 *   - The instruction is m16n8k16 on bfloat16 (kernel_mma_common.cuh's lanes): a word of a lane's codes is one step of
 *     it, each code shifted into the upper mantissa bits of a bfloat16 of exponent 0, two codes of a register at once;
 *     the vector's words are taken as they lie. The sum of the vector, which the codes' offset needs, is the product
 *     of the same instruction with ones.
 *   - A warp of the product takes two tiles on one walk of the vectors; its loads run PRODUCT_LOADS_AHEAD ahead.
 *   - In draft_position every column of the vectors' operand is the same one, so each lane has the sums of both its
 *     tokens of both tiles and takes one: lane place 2 i + h token g + 8 h of tile i.
 *   - The arrivals: each block's addition releases its key; the last block's fence behind its own acquires them all.
 */
#include "ds41f_head_codes.cuh"

#if !defined(PRODUCT_LOADS_AHEAD)
#define PRODUCT_LOADS_AHEAD 2u
#endif
#define CODE_BITS 4u
#define CODES_PER_WORD_PAIR 2u
#define LARGEST_CODE 15.0f
#define CODE_MIDDLE 8.0f /* the code of the values from 0 up */
#define CODE_CENTRE 7.5f
#define CODE_LEVELS 16.0f
/* a code in mantissa bits 3 to 6 of both bfloat16 of a register; DS41F_CODE_ONES are the two values 1 they extend */
#define CODE_PLACES 0x00780078u
#define CODE_FIRST_SHIFT 3u /* left, for the code at bit 0 */
#define CODE_SECOND_SHIFT 1u /* right, for those at bits 4, 8 and 12 */
#define CODE_THIRD_SHIFT 5u
#define CODE_FOURTH_SHIFT 9u

/* what a loop asks for at once (the pragma takes a constant expression, not a macro) */
enum unrolled { POSITION_LOADS_A_TURN = 2, EXACT_LOADS_A_TURN = 5 };

static_assert(DS41F_DRAFT_HEAD_THREADS == DS41F_HEAD_WARPS * THREADS_PER_WARP &&
		      DS41F_DRAFT_CODE_TILE == OUTPUTS_PER_TILE &&
		      DS41F_DRAFT_BLOCK_ROWS == DS41F_HEAD_WARPS *
							DS41F_DRAFT_WARP_TILES *
							OUTPUTS_PER_TILE &&
		      DS41F_DRAFT_WARP_TILES * OUTPUT_HALVES ==
			      LANES_PER_LANE_GROUP &&
		      DS41F_DRAFT_CANDIDATES == DS41F_HEAD_WARPS,
	      "the blocks are their warps' tiles; a candidate a warp");

/* One load of codes by a lane's part of the vectors, added to the tile's sums. */
__device__ static __forceinline__ void
codes_product(float (&sums)[ELEMENTS_PER_LANE], uint4 codes, uint4 first,
	      uint4 second)
{
	const uint32_t words[DS41F_WORDS_PER_UINT4] = { codes.x, codes.y,
							codes.z, codes.w };
	const uint2 vector[DS41F_WORDS_PER_UINT4] = { { first.x, first.y },
						      { first.z, first.w },
						      { second.x, second.y },
						      { second.z, second.w } };
#pragma unroll
	for (uint32_t step = 0; step < DS41F_WORDS_PER_UINT4; step++) {
		const uint32_t word = words[step];
		head_mma(sums,
			 ((word << CODE_FIRST_SHIFT) & CODE_PLACES) |
				 DS41F_CODE_ONES,
			 ((word >> CODE_SECOND_SHIFT) & CODE_PLACES) |
				 DS41F_CODE_ONES,
			 ((word >> CODE_THIRD_SHIFT) & CODE_PLACES) |
				 DS41F_CODE_ONES,
			 ((word >> CODE_FOURTH_SHIFT) & CODE_PLACES) |
				 DS41F_CODE_ONES,
			 vector[step].x, vector[step].y);
	}
}

/* A warp a tile: a lane works on its own inputs of rows g and g + 8, as the product reads their codes. */
extern "C" __global__ void __launch_bounds__(DS41F_DRAFT_HEAD_THREADS, 1)
	draft_codes_pack(struct ds41f_draft_codes_pack_arguments arguments,
			 unsigned char *arena)
{
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       place = lane & DS41F_LANE_PLACE_MASK,
		       group = lane >> DS41F_LANE_GROUP_SHIFT;
	const uint32_t tile =
		blockIdx.x * DS41F_HEAD_WARPS + threadIdx.x / THREADS_PER_WARP;
	const uint32_t loads = arguments.inputs / DS41F_DRAFT_CODE_LOAD_INPUTS;
	LINEAR_DEVICE_CHECK(arguments.rows % OUTPUTS_PER_TILE == 0 &&
			    arguments.inputs % DS41F_DRAFT_CODE_LOAD_INPUTS ==
				    0);
	if (tile * OUTPUTS_PER_TILE >= arguments.rows)
		return;
	const uint32_t rows[OUTPUT_HALVES] = { tile * OUTPUTS_PER_TILE + group,
					       tile * OUTPUTS_PER_TILE + group +
						       OUTPUTS_PER_HALF_TILE };
	const uint4 *const weights =
		(const uint4 *)(arena + arguments.weights_offset);
	const uint32_t row_loads = arguments.inputs / DS41F_VALUES_PER_UINT4;
	uint4 *const codes = (uint4 *)(arena + arguments.codes_offset) +
			     (size_t)tile * loads * THREADS_PER_WARP + lane;
	float inverse[OUTPUT_HALVES];
	for (uint32_t half = 0; half < OUTPUT_HALVES; half++) {
		float squares = 0.0f;
		for (uint32_t load = 0;
		     load < loads * DS41F_VECTOR_LOADS_PER_LANE; load++) {
			float values[DS41F_VALUES_PER_UINT4];
			values_unpack(
				weights[(size_t)rows[half] * row_loads +
					(load / DS41F_VECTOR_LOADS_PER_LANE) *
						DS41F_VECTOR_LOADS_PER_CODE_LOAD +
					DS41F_VECTOR_LOADS_PER_LANE * place +
					load % DS41F_VECTOR_LOADS_PER_LANE],
				values);
			for (uint32_t value = 0; value < DS41F_VALUES_PER_UINT4;
			     value++)
				squares = fmaf(values[value], values[value],
					       squares);
		}
		squares = group_sum(squares);
		inverse[half] =
			squares > 0.0f ?
				1.0f / (DS41F_DRAFT_CODE_STEP *
					sqrtf(squares /
					      (float)arguments.inputs)) :
				0.0f;
	}
	float products[OUTPUT_HALVES] = { 0.0f, 0.0f },
	      norms[OUTPUT_HALVES] = { 0.0f, 0.0f };
	for (uint32_t load = 0; load < loads; load++) {
		uint32_t words[DS41F_WORDS_PER_UINT4] = { 0, 0, 0, 0 };
		for (uint32_t half = 0; half < OUTPUT_HALVES; half++) {
			for (uint32_t part = 0;
			     part < DS41F_VECTOR_LOADS_PER_LANE; part++) {
				float values[DS41F_VALUES_PER_UINT4];
				values_unpack(
					weights[(size_t)rows[half] * row_loads +
						load * DS41F_VECTOR_LOADS_PER_CODE_LOAD +
						DS41F_VECTOR_LOADS_PER_LANE *
							place +
						part],
					values);
				for (uint32_t value = 0;
				     value < DS41F_VALUES_PER_UINT4; value++) {
					const float code = fminf(
						fmaxf(floorf(values[value] *
							     inverse[half]) +
							      CODE_MIDDLE,
						      0.0f),
						LARGEST_CODE);
					const float level = code - CODE_CENTRE;
					products[half] = fmaf(values[value],
							      level,
							      products[half]);
					norms[half] =
						fmaf(level, level, norms[half]);
					const uint32_t
						input = part * DS41F_VALUES_PER_UINT4 +
							value, /* of 16 */
						pair = input %
						       DS41F_WORDS_PER_UINT4 /
						       CODES_PER_WORD_PAIR,
						shift = CODE_BITS *
								(OUTPUT_HALVES *
									 pair +
								 half) +
							BITS_PER_HALF *
								(input %
								 CODES_PER_WORD_PAIR);
					words[input / DS41F_WORDS_PER_UINT4] |=
						(uint32_t)code << shift;
				}
			}
		}
		codes[(size_t)load * THREADS_PER_WARP] =
			make_uint4(words[0], words[1], words[DS41F_UPPER_WORDS],
				   words[DS41F_UPPER_WORDS + 1]);
	}
	float *const steps = (float *)(arena + arguments.steps_offset);
	for (uint32_t half = 0; half < OUTPUT_HALVES; half++) {
		const float product = group_sum(products[half]),
			    norm = group_sum(norms[half]);
		if (place == 0)
			steps[rows[half]] = CODE_LEVELS * (product / norm);
	}
}

/* The products of draft_count drafts over one read of the codes: each draft has its own rows, sums and logits. */
template <uint32_t draft_count>
__device__ static __forceinline__ void
drafts_product(const struct ds41f_draft_codes_product_arguments *drafts,
	       unsigned char *arena)
{
	const struct ds41f_draft_codes_product_arguments &shared = drafts[0];
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       place = lane & DS41F_LANE_PLACE_MASK,
		       group = lane >> DS41F_LANE_GROUP_SHIFT;
	const uint32_t first_tile = (blockIdx.x * DS41F_HEAD_WARPS +
				     threadIdx.x / THREADS_PER_WARP) *
				    DS41F_DRAFT_WARP_TILES;
	const uint32_t loads = shared.inputs / DS41F_DRAFT_CODE_LOAD_INPUTS;
	uint32_t rows[draft_count], live_rows = 0;
	const uint4 *hidden[draft_count];
#pragma unroll
	for (uint32_t draft = 0; draft < draft_count; draft++) {
		const struct ds41f_draft_codes_product_arguments &own =
			drafts[draft];
		rows[draft] =
			min(((const struct step_block *)(arena +
							 own.draft_step_offset))
				    ->row_count,
			    own.row_count);
		LINEAR_DEVICE_CHECK(loads % PRODUCT_LOADS_AHEAD == 0 &&
				    own.row_count <= LANE_GROUPS_PER_WARP);
		if (blockIdx.x == 0 && threadIdx.x < STEP_DRAFT_MOST)
			((uint32_t *)(arena +
				      own.scratch_offset))[threadIdx.x] = 0;
		live_rows += rows[draft];
		hidden[draft] =
			(const uint4 *)(arena + own.hidden_offset) +
			(size_t)(group < rows[draft] ? group : 0u) *
				(shared.inputs / DS41F_VALUES_PER_UINT4) +
			DS41F_VECTOR_LOADS_PER_LANE * place;
	}
	if (live_rows == 0)
		return;
	const size_t tile_loads = (size_t)loads * THREADS_PER_WARP;
	const uint4 *const codes =
		(const uint4 *)(arena + shared.codes_offset) +
		first_tile * tile_loads + lane;
	float sums[draft_count][DS41F_DRAFT_WARP_TILES][ELEMENTS_PER_LANE] = {},
	      ones[draft_count][ELEMENTS_PER_LANE] = {};
	uint4 ring[PRODUCT_LOADS_AHEAD][DS41F_DRAFT_WARP_TILES];
#pragma unroll
	for (uint32_t ahead = 0; ahead < PRODUCT_LOADS_AHEAD; ahead++)
#pragma unroll
		for (uint32_t tile = 0; tile < DS41F_DRAFT_WARP_TILES; tile++)
			ring[ahead][tile] =
				codes_load(codes + ahead * THREADS_PER_WARP +
					   tile * tile_loads);
#pragma unroll 1
	for (uint32_t turn = 0; turn < loads; turn += PRODUCT_LOADS_AHEAD) {
		const bool more = turn + PRODUCT_LOADS_AHEAD < loads;
#pragma unroll
		for (uint32_t slot = 0; slot < PRODUCT_LOADS_AHEAD; slot++) {
			const uint32_t load = turn + slot;
			uint4 taken[DS41F_DRAFT_WARP_TILES];
#pragma unroll
			for (uint32_t tile = 0; tile < DS41F_DRAFT_WARP_TILES;
			     tile++) {
				taken[tile] = ring[slot][tile];
				if (more)
					ring[slot][tile] = codes_load(
						codes +
						(size_t)(load +
							 PRODUCT_LOADS_AHEAD) *
							THREADS_PER_WARP +
						tile * tile_loads);
			}
#pragma unroll
			for (uint32_t draft = 0; draft < draft_count; draft++) {
				if (draft_count > 1u && rows[draft] == 0)
					continue;
				const uint4 *const values =
					hidden[draft] +
					load * DS41F_VECTOR_LOADS_PER_CODE_LOAD;
				const uint4 first = __ldg(values),
					    second = __ldg(values + 1u);
				vector_sums(ones[draft], first, second);
#pragma unroll
				for (uint32_t tile = 0;
				     tile < DS41F_DRAFT_WARP_TILES; tile++)
					codes_product(sums[draft][tile],
						      taken[tile], first,
						      second);
			}
		}
	}
	const float *const steps =
		(const float *)(arena + shared.steps_offset);
#pragma unroll
	for (uint32_t tile = 0; tile < DS41F_DRAFT_WARP_TILES; tile++) {
#pragma unroll
		for (uint32_t half = 0; half < OUTPUT_HALVES; half++) {
			const uint32_t token =
				(first_tile + tile) * OUTPUTS_PER_TILE + group +
				OUTPUTS_PER_HALF_TILE * half;
			const float step = steps[token];
#pragma unroll
			for (uint32_t cell = 0;
			     cell < draft_count * COLUMNS_PER_LANE; cell++) {
				const uint32_t
					draft = cell / COLUMNS_PER_LANE,
					column = cell % COLUMNS_PER_LANE,
					row = COLUMNS_PER_LANE * place + column;
				if (row < rows[draft])
					((float *)(arena +
						   drafts[draft].logits_offset))
						[(size_t)row *
							 shared.vocabulary_size +
						 token] =
							step *
							(sums[draft][tile]
							     [COLUMNS_PER_LANE *
								      half +
							      column] -
							 DS41F_DRAFT_CODE_OFFSET *
								 ones[draft]
								     [column]);
			}
		}
	}
}

extern "C" __global__ void __launch_bounds__(DS41F_DRAFT_HEAD_THREADS, 1)
	draft_codes_product(struct ds41f_draft_codes_product_arguments arguments,
			    unsigned char *arena)
{
	drafts_product<1u>(&arguments, arena);
}

/* The products of count drafts, unrolled for that many: their records with the head's part, which they share */
template <uint32_t count>
__device__ static __forceinline__ void
shared_product(const struct ds41f_draft_codes_pair_arguments &arguments,
	       unsigned char *arena)
{
	struct ds41f_draft_codes_product_arguments drafts[count];
#pragma unroll
	for (uint32_t index = 0; index < count; index++) {
		const auto &own = arguments.drafts[index];
		drafts[index] = { arguments.codes_offset,
				  arguments.steps_offset,
				  own.hidden_offset,
				  own.draft_step_offset,
				  own.logits_offset,
				  own.scratch_offset,
				  arguments.vocabulary_size,
				  arguments.inputs,
				  own.row_count,
				  0 };
	}
	drafts_product<count>(drafts, arena);
}

extern "C" __global__ void __launch_bounds__(DS41F_DRAFT_HEAD_THREADS, 1)
	draft_codes_pair(struct ds41f_draft_codes_pair_arguments arguments,
			 unsigned char *arena)
{
	if (arguments.count == DS41F_DRAFT_GROUP)
		shared_product<DS41F_DRAFT_GROUP>(arguments, arena);
	else if (arguments.count > DS41F_DRAFT_PAIR)
		shared_product<DS41F_DRAFT_GROUP - 1u>(arguments, arena);
	else
		shared_product<DS41F_DRAFT_PAIR>(arguments, arena);
}

/* The largest key of the block, in every thread (sampler_block_maximum for this block's warps). */
__device__ static __forceinline__ unsigned long long
block_maximum(unsigned long long key, unsigned long long *warp_keys)
{
#pragma unroll
	for (uint32_t distance = THREADS_PER_WARP >> 1u; distance != 0;
	     distance >>= 1u)
		key = max(key, __shfl_xor_sync(DS41F_HEAD_LANES, key,
					       (int)distance));
	if (threadIdx.x % THREADS_PER_WARP == 0)
		warp_keys[threadIdx.x / THREADS_PER_WARP] = key;
	__syncthreads();
#pragma unroll
	for (uint32_t warp = 0; warp < DS41F_HEAD_WARPS; warp++)
		key = max(key, warp_keys[warp]);
	__syncthreads(); /* every thread has read: the next call may write */
	return key;
}

/* What the race needs of the session and the position. */
struct draft_race {
	unsigned long long seed_key, position_key;
	float inverse; /* of the temperature; 0: greedy */
};

__device__ static __forceinline__ unsigned long long
draft_key(const struct draft_race &race, float logit, uint32_t token)
{
	float value = logit;
	if (race.inverse != 0.0f) {
		const unsigned long long hash = sampler_mix(
			race.seed_key ^ ((race.position_key | token) *
					 PACK_DIGEST_POSITION_MULTIPLIER));
		const float uniform =
			((float)(uint32_t)(hash >> SAMPLER_UNIFORM_SHIFT) +
			 SAMPLER_HALF) *
			SAMPLER_UNIFORM_SCALE;
		value = logit * race.inverse - logf(-logf(uniform));
	}
	return sampler_key(value, token);
}

/* Whether this arrival at a counter is the last of them: the addition releases what the thread and those it met at a
 * barrier stored, and the last arrival's fence behind it acquires what every other released. */
__device__ static __forceinline__ bool arrived_last(uint32_t *counter,
						    uint32_t arrivals)
{
	uint32_t before = 0;
	asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;\n"
		     : "=r"(before)
		     : "l"(counter)
		     : "memory");
	if (before + 1u != arrivals)
		return false;
	asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
	return true;
}

extern "C" __global__ void __launch_bounds__(DS41F_DRAFT_HEAD_THREADS, 1)
	draft_position(struct ds41f_draft_position_arguments arguments,
		       unsigned char *arena)
{
	__shared__ unsigned long long warp_keys[DS41F_HEAD_WARPS];
	__shared__ bool is_last;
	const uint32_t thread = threadIdx.x, lane = thread % THREADS_PER_WARP,
		       warp = thread / THREADS_PER_WARP,
		       place = lane & DS41F_LANE_PLACE_MASK,
		       group = lane >> DS41F_LANE_GROUP_SHIFT;
	const struct step_block *const view =
		(const struct step_block *)(arena + arguments.view_offset);
	const struct step_row_record row =
		*(const struct step_row_record *)(view + 1);
	unsigned char *const results = arena + arguments.results_offset;
	struct step_result *const result =
		(struct step_result *)(results +
				       (size_t)arguments.position *
					       STEP_DRAFT_RESULT_BYTES);
	struct step_row_result *const answer =
		(struct step_row_result *)((unsigned char *)result +
					   STEP_RESULT_BYTES);
	const bool has_row = view->row_count != 0,
		   draws = has_row && (row.flags & STEP_ROW_LOGITS) != 0;
	if (blockIdx.x == 0 && thread == 0) {
		const struct step_result answered = { view->sequence,
						      has_row ? 1u : 0u, 0 };
		*result = answered;
		if (has_row && !draws) {
			answer->token_id = STEP_NO_TOKEN;
			answer->logit = 0.0f;
		}
	}
	if (!draws)
		return;
	const uint32_t previous =
		(uint32_t)(arguments.position == 0 ?
				   ((const struct step_row_record
					     *)(arena +
						arguments.draft_step_offset +
						STEP_BLOCK_BYTES_VALUE))
					   ->token_id :
				   ((const struct step_row_result
					     *)((const unsigned char *)result -
						STEP_DRAFT_RESULT_BYTES +
						STEP_RESULT_BYTES))
					   ->token_id);
	LINEAR_DEVICE_CHECK(previous < arguments.vocabulary_size &&
			    row.session_slot < arguments.session_capacity);
	const uint4 *const embedding =
		(const uint4 *)(arena + arguments.embedding_offset) +
		(size_t)previous * (DS41F_MARKOV_RANK / DS41F_VALUES_PER_UINT4);
	if (blockIdx.x == 0 &&
	    thread < DS41F_MARKOV_RANK / DS41F_VALUES_PER_UINT4)
		((uint4 *)(arena + arguments.markov_offset))[thread] =
			embedding[thread];
	const struct step_session session = ((
		const struct step_session
			*)(arena + arguments.session_offset))[row.session_slot];
	const struct draft_race race = {
		sampler_mix(step_session_seed(&session)),
		(unsigned long long)(uint32_t)row.position
			<< SAMPLER_POSITION_SHIFT,
		session.temperature > 0.0f ?
			arguments.race_weight /
				fmaxf(session.temperature,
				      SAMPLER_TEMPERATURE_FLOOR) :
			0.0f
	};
	const uint32_t first_tile =
		(blockIdx.x * DS41F_HEAD_WARPS + warp) * DS41F_DRAFT_WARP_TILES;
	const uint32_t loads = DS41F_MARKOV_RANK / DS41F_DRAFT_CODE_LOAD_INPUTS;
	const uint4 *const codes =
		(const uint4 *)(arena + arguments.markov_codes_offset) +
		(size_t)first_tile * loads * THREADS_PER_WARP + lane;
	float sums[DS41F_DRAFT_WARP_TILES][ELEMENTS_PER_LANE] = {},
	      ones[ELEMENTS_PER_LANE] = {};
#pragma unroll POSITION_LOADS_A_TURN
	for (uint32_t load = 0;
	     load < DS41F_MARKOV_RANK / DS41F_DRAFT_CODE_LOAD_INPUTS; load++) {
		const uint4 *const part =
			embedding + load * DS41F_VECTOR_LOADS_PER_CODE_LOAD +
			DS41F_VECTOR_LOADS_PER_LANE * place;
		const uint4 first = __ldg(part), second = __ldg(part + 1);
		vector_sums(ones, first, second);
#pragma unroll
		for (uint32_t tile = 0; tile < DS41F_DRAFT_WARP_TILES; tile++)
			codes_product(
				sums[tile],
				codes_load(codes + (tile * loads + load) *
							   THREADS_PER_WARP),
				first, second);
	}
	const uint32_t half = place % OUTPUT_HALVES,
		       tile = place / OUTPUT_HALVES;
	const float of_tile[DS41F_DRAFT_WARP_TILES] = {
		half == 0 ? sums[0][0] : sums[0][COLUMNS_PER_LANE],
		half == 0 ? sums[1][0] : sums[1][COLUMNS_PER_LANE]
	};
	const uint32_t own_token = (first_tile + tile) * OUTPUTS_PER_TILE +
				   group + OUTPUTS_PER_HALF_TILE * half;
	const float bias =
		((const float *)(arena +
				 arguments.markov_steps_offset))[own_token] *
		((tile == 0 ? of_tile[0] : of_tile[1]) -
		 DS41F_DRAFT_CODE_OFFSET *ones[0]);
	unsigned long long key = draft_key(
		race,
		((const float *)(arena + arguments.logits_offset))[own_token] +
			bias,
		own_token);
	key = block_maximum(key, warp_keys);
	unsigned long long *const keys =
		(unsigned long long *)(arena + arguments.scratch_offset +
				       DS41F_DRAFT_ARRIVALS_BYTES);
	if (thread == 0) {
		keys[blockIdx.x] = key;
		is_last = arrived_last(
			(uint32_t *)(arena + arguments.scratch_offset) +
				arguments.position,
			gridDim.x);
	}
	__syncthreads();
	if (!is_last)
		return;
	/* the last block: the largest keys, a warp each, worked out anew from the heads' own rows */
	unsigned long long bound = ~0ull, candidate = 0;
	for (uint32_t rank = 0; rank < DS41F_DRAFT_CANDIDATES; rank++) {
		unsigned long long best = 0;
		for (uint32_t block = thread; block < gridDim.x;
		     block += blockDim.x) {
			const unsigned long long held = keys[block];
			best = held < bound ? max(best, held) : best;
		}
		bound = block_maximum(best, warp_keys);
		candidate = rank == warp ? bound : candidate;
	}
	const uint32_t token = UINT32_MAX - (uint32_t)candidate;
	float exact = 0.0f;
	key = 0;
	if (candidate != 0) {
		const uint4 *const weights =
			(const uint4 *)(arena + arguments.head_offset) +
			(size_t)token *
				(DS41F_HIDDEN / DS41F_VALUES_PER_UINT4) +
			lane;
		const uint4 *const hidden =
			(const uint4 *)(arena + arguments.hidden_offset) + lane;
#pragma unroll EXACT_LOADS_A_TURN
		for (uint32_t load = 0;
		     load < DS41F_HIDDEN / DS41F_VALUES_PER_UINT4;
		     load += THREADS_PER_WARP) {
			float weight[DS41F_VALUES_PER_UINT4],
				value[DS41F_VALUES_PER_UINT4];
			values_unpack(weights[load], weight);
			values_unpack(hidden[load], value);
#pragma unroll
			for (uint32_t place_of = 0;
			     place_of < DS41F_VALUES_PER_UINT4; place_of++)
				exact = fmaf(weight[place_of], value[place_of],
					     exact);
		}
		float weight[DS41F_VALUES_PER_UINT4],
			value[DS41F_VALUES_PER_UINT4];
		values_unpack(
			((const uint4 *)(arena + arguments.markov_head_offset))
				[(size_t)token * (DS41F_MARKOV_RANK /
						  DS41F_VALUES_PER_UINT4) +
				 lane],
			weight);
		values_unpack(embedding[lane], value);
#pragma unroll
		for (uint32_t place_of = 0; place_of < DS41F_VALUES_PER_UINT4;
		     place_of++)
			exact = fmaf(weight[place_of], value[place_of], exact);
		exact = warp_sum(exact);
		key = draft_key(race, exact, token);
	}
	if (block_maximum(key, warp_keys) == key && lane == 0) {
		answer->token_id = (int32_t)token;
		answer->logit = exact;
	}
}
