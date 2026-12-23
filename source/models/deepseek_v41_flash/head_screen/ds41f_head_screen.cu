/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_head_screen.cu: the target's token from a 5-bit copy of the head. Device code only, built once per
 * architecture into the module "ds41f_head_screen". Contract: ds41f_head_screen_records.h. Here:
 *   - The product is ds41f_draft_head.cu's with a fifth bit: a code in mantissa bits 2 to 6 of a bfloat16 of exponent
 *     0. The same walk multiplies the vectors by themselves, so the lane at row g's column has |x_g|^2, taken at the
 *     end of each part of the inputs; one more instruction on the parts' norms and the bounds gives the rows' largest
 *     errors.
 *   - Every maximum is of values already moved by the error, so a not-a-number fails every comparison that would drop a
 *     token: it stays a candidate.
 *   - The exact launch's 256 threads are the dense product's block for one output of one row: chunk t, t + 256, ... of
 *     8 inputs a thread from +0, the exchanges of a warp from distance 16 down, the warps' sums in order.
 */
#include "models/deepseek_v41_flash/draft/ds41f_head_codes.cuh"

#include "ds41f_head_screen_records.h"

#define SCREEN_CODE_BITS 4u /* of a code in its load */
#define SCREEN_LARGEST_CODE 31.0f
#define SCREEN_CODE_MIDDLE 16.0f
#define SCREEN_CODE_CENTRE 15.5f
#define SCREEN_CODE_LEVELS 32.0f
#define UPPER_PLACES 0x00780078u /* mantissa bits 3 to 6 */
#define LOWEST_PLACES 0x00040004u /* mantissa bit 2 */
#define LOWEST_PLACE 2u
#define UPPER_SHIFT 3u
/* of the plane's word for one word of codes, twice: i = 0 and 1 */
#define PLANE_WORD_BITS 4u
#define PART_LOADS \
	(DS41F_HIDDEN / DS41F_DRAFT_CODE_LOAD_INPUTS / DS41F_SCREEN_PARTS)
#define PARTS_PER_LANE (DS41F_SCREEN_PARTS / LANES_PER_LANE_GROUP)
/* The bounds' margins. NORM_MARGIN: a norm's own rounding. DENSE_ROUNDING: the dense product's 37 additions over
 * |w_p| |x_p|, each a rounding to nearest of 2^-24, doubled.
 * CODES_ROUNDING: the tensor cores' sums by codes. NVIDIA's PTX ISA leaves the order and the rounding of mma's sums
 * unspecified ("at least single precision"), so this rests on the arithmetic measured on both classes
 * (engine/library/kernel_class_80.cuh; tools/measure/cross_class), and ds41f_head_screen_card_test holds a card and its
 * driver to it.
 *   - An instruction adds an output's 16 products to its running sum in SUM_GROUPS groups: 2 of 8 on class 80, 1 of 16
 *     on class 120. A group cuts each of its terms toward zero at 2^-24 (class 80) or 2^-25 (class 120) of 2^A, A the
 *     largest exponent among its products and the running sum, adds them exactly and cuts the sum to a float32.
 *   - V, the sum of the products' magnitudes so far, is at least 2^A and at least every running sum. The term of
 *     exponent A keeps all its bits, so a group loses at most 8 x 2^-24 V or 16 x 2^-25 V in its terms, and 2^-23 V in
 *     its sum: 10 x 2^-24 V on either class.
 *   - Part p's products are in V for the 20 instructions of each part from p on: 20 (16 - p) at most. 21 in place of 20
 *     covers the four operations on the sums behind the walk.
 *   - Their magnitudes, the codes' sum's and the offset's, are at most (63 / 32 + 1.484375) sqrt(320) |x_p| in units of
 *     the stored step. So 21 x 10 x 2^-24 x 3.453125 x 17.8885 = 7.732e-4 a group of an instruction and a part left.
 * The card test's worst row takes 0.31 of it on either class (measured, 23 Dec 2026). v0.0.17's 0.0025 for every part
 * counted one rounding an instruction and none of the terms' cuts: with that kernel the row is 1.56 times it on class
 * 120, 3.06 times on class 80, and a pair of tokens comes out in the wrong order on both. */
#define NORM_MARGIN 1.001953125f
#define DENSE_ROUNDING 4.5e-6f
#define CODES_ROUNDING 7.74e-4f
#define CLASS_80_ARCHITECTURE 800
#define CLASS_120_ARCHITECTURE 1200
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == CLASS_80_ARCHITECTURE
#define SUM_GROUPS 2.0f
#elif __CUDA_ARCH__ == CLASS_120_ARCHITECTURE
#define SUM_GROUPS 1.0f
#else
#error "the rounding of this architecture's tensor cores is not bounded"
#endif
#define RACE_MARGIN \
	0.0009765625f /* the sampler's expf, logf and divisions, in logarithms */
#define RACE_ROUNDING 3.8146973e-6f /* of the scaled logit */
#define BFLOAT16_UP 0xFFFFu
#define DENSE_THREAD_COUNT 256u
#define FIRST_EXCHANGE 16
#define SUM_BUFFERS 2u
#define ROW_PAIR_LANES 16u /* of the selection's maxima: a kind of a row */

static_assert(DS41F_DRAFT_HEAD_THREADS == DENSE_THREAD_COUNT &&
		      PART_LOADS * DS41F_SCREEN_PARTS *
				      DS41F_DRAFT_CODE_LOAD_INPUTS ==
			      DS41F_HIDDEN &&
		      DS41F_SCREEN_KINDS * DS41F_SCREEN_ROWS * ROW_PAIR_LANES ==
			      DS41F_DRAFT_HEAD_THREADS,
	      "the blocks are the dense product's; whole parts");

enum row_plan { ROW_NONE, ROW_SCREENED, ROW_WHOLE };

/* What the screen does with a row, and the inverse of its temperature (0: greedy) with its keyed race. */
struct screen_row {
	enum row_plan plan;
	float inverse;
	unsigned long long seed_key, position_key;
};

__device__ static __forceinline__ struct screen_row
screen_row_of(const unsigned char *arena, uint64_t step_offset,
	      uint64_t session_offset, uint32_t row, uint32_t vocabulary)
{
	const struct step_block *const step =
		(const struct step_block *)(arena + step_offset);
	struct screen_row own = { ROW_NONE, 0.0f, 0, 0 };
	if (row >= step->row_count)
		return own;
	const struct step_row_record record =
		((const struct step_row_record *)(step + 1))[row];
	if ((record.flags & STEP_ROW_LOGITS) == 0)
		return own;
	const struct step_session session =
		((const struct step_session
			  *)(arena + session_offset))[record.session_slot];
	own.plan = (record.flags & STEP_ROW_WHOLE) != 0 ? ROW_WHOLE :
							  ROW_SCREENED;
	if (session.temperature > 0.0f) {
		own.plan = session.top_p < 1.0f ||
					   (session.top_k != 0 &&
					    session.top_k < vocabulary) ?
				   ROW_WHOLE :
				   own.plan;
		own.inverse = 1.0f / fmaxf(session.temperature,
					   SAMPLER_TEMPERATURE_FLOOR);
		own.seed_key = sampler_mix(step_session_seed(&session));
		own.position_key = (unsigned long long)(uint32_t)record.position
				   << SAMPLER_POSITION_SHIFT;
	}
	return own;
}

/* Whether the screen works for the step: it has a screened row and no whole one. */
__device__ static __forceinline__ bool
step_is_screened(const unsigned char *arena, uint64_t step_offset,
		 uint64_t session_offset, uint32_t row_count,
		 uint32_t vocabulary)
{
	bool is_screened = false, is_whole = false;
#pragma unroll 1
	for (uint32_t row = 0; row < row_count; row++) {
		const enum row_plan plan = screen_row_of(arena, step_offset,
							 session_offset, row,
							 vocabulary)
						   .plan;
		is_screened = is_screened || plan == ROW_SCREENED;
		is_whole = is_whole || plan == ROW_WHOLE;
	}
	return is_screened && !is_whole;
}

/* -log(-log(u)) of the sampler's keyed uniform: what the race adds to a scaled logit, in logarithms. */
__device__ static __forceinline__ float race_noise(const struct screen_row &row,
						   uint32_t token)
{
	const unsigned long long hash =
		sampler_mix(row.seed_key ^ ((row.position_key | token) *
					    PACK_DIGEST_POSITION_MULTIPLIER));
	const float uniform =
		((float)(uint32_t)(hash >> SAMPLER_UNIFORM_SHIFT) +
		 SAMPLER_HALF) *
		SAMPLER_UNIFORM_SCALE;
	return -logf(-logf(uniform));
}

__device__ static __forceinline__ uint32_t bfloat16_up(float value)
{
	return (__float_as_uint(value) + BFLOAT16_UP) >> BITS_PER_HALF;
}

/* A warp a tile, as the draft's pack: the codes, their fifth bits, the steps and the bounds. */
extern "C" __global__ void __launch_bounds__(DS41F_DRAFT_HEAD_THREADS, 1)
	head_screen_pack(struct ds41f_head_screen_pack_arguments arguments,
			 unsigned char *arena)
{
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       place = lane & DS41F_LANE_PLACE_MASK,
		       group = lane >> DS41F_LANE_GROUP_SHIFT;
	const uint32_t tile =
		blockIdx.x * DS41F_HEAD_WARPS + threadIdx.x / THREADS_PER_WARP;
	const uint32_t loads = arguments.inputs / DS41F_DRAFT_CODE_LOAD_INPUTS;
	LINEAR_DEVICE_CHECK(arguments.rows % OUTPUTS_PER_TILE == 0 &&
			    loads == PART_LOADS * DS41F_SCREEN_PARTS);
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
	uint32_t *const plane =
		(uint32_t *)((uint4 *)(arena + arguments.plane_offset) +
			     (size_t)tile * (loads / DS41F_SCREEN_PLANE_LOADS) *
				     THREADS_PER_WARP +
			     lane);
	uint16_t *const bounds =
		(uint16_t *)((uint4 *)(arena + arguments.bounds_offset) +
			     (size_t)tile * THREADS_PER_WARP + lane);
	float inverse[OUTPUT_HALVES], step[OUTPUT_HALVES];
#pragma unroll
	for (uint32_t half = 0; half < OUTPUT_HALVES; half++) {
		const uint4 *const own = weights +
					 (size_t)rows[half] * row_loads +
					 DS41F_VECTOR_LOADS_PER_LANE * place;
		float values[DS41F_VALUES_PER_UINT4];
		float squares = 0.0f, products = 0.0f, levels = 0.0f;
		for (uint32_t load = 0;
		     load < loads * DS41F_VECTOR_LOADS_PER_LANE; load++) {
			values_unpack(
				own[(load / DS41F_VECTOR_LOADS_PER_LANE) *
					    DS41F_VECTOR_LOADS_PER_CODE_LOAD +
				    load % DS41F_VECTOR_LOADS_PER_LANE],
				values);
#pragma unroll
			for (uint32_t value = 0; value < DS41F_VALUES_PER_UINT4;
			     value++)
				squares = fmaf(values[value], values[value],
					       squares);
		}
		squares = group_sum(squares);
		inverse[half] =
			squares > 0.0f ?
				1.0f / (DS41F_SCREEN_STEP *
					sqrtf(squares /
					      (float)arguments.inputs)) :
				0.0f;
		for (uint32_t load = 0;
		     load < loads * DS41F_VECTOR_LOADS_PER_LANE; load++) {
			values_unpack(
				own[(load / DS41F_VECTOR_LOADS_PER_LANE) *
					    DS41F_VECTOR_LOADS_PER_CODE_LOAD +
				    load % DS41F_VECTOR_LOADS_PER_LANE],
				values);
#pragma unroll
			for (uint32_t value = 0; value < DS41F_VALUES_PER_UINT4;
			     value++) {
				const float level =
					fminf(fmaxf(floorf(values[value] *
							   inverse[half]) +
							    SCREEN_CODE_MIDDLE,
						    0.0f),
					      SCREEN_LARGEST_CODE) -
					SCREEN_CODE_CENTRE;
				products = fmaf(values[value], level, products);
				levels = fmaf(level, level, levels);
			}
		}
		step[half] = group_sum(products) / group_sum(levels);
		if (place == 0)
			((float *)(arena +
				   arguments.steps_offset))[rows[half]] =
				SCREEN_CODE_LEVELS * step[half];
	}
	for (uint32_t part = 0; part < DS41F_SCREEN_PARTS; part++) {
		float left[OUTPUT_HALVES] = { 0.0f, 0.0f },
		      squares[OUTPUT_HALVES] = { 0.0f, 0.0f };
		for (uint32_t load = part * PART_LOADS;
		     load < (part + 1u) * PART_LOADS; load++) {
			uint32_t words[DS41F_WORDS_PER_UINT4] = { 0, 0, 0, 0 };
			uint32_t lowest = 0;
#pragma unroll
			for (uint32_t index = 0;
			     index < OUTPUT_HALVES *
					     DS41F_VECTOR_LOADS_PER_LANE *
					     DS41F_VALUES_PER_UINT4;
			     index++) {
				const uint32_t half =
					index / (DS41F_VECTOR_LOADS_PER_LANE *
						 DS41F_VALUES_PER_UINT4);
				const uint32_t input =
					index %
					(DS41F_VECTOR_LOADS_PER_LANE *
					 DS41F_VALUES_PER_UINT4); /* of 16 */
				const uint4 taken = weights
					[(size_t)rows[half] * row_loads +
					 load * DS41F_VECTOR_LOADS_PER_CODE_LOAD +
					 DS41F_VECTOR_LOADS_PER_LANE * place +
					 input / DS41F_VALUES_PER_UINT4];
				float values[DS41F_VALUES_PER_UINT4];
				values_unpack(taken, values);
				const float value =
					values[input % DS41F_VALUES_PER_UINT4];
				const float code = fminf(
					fmaxf(floorf(value * inverse[half]) +
						      SCREEN_CODE_MIDDLE,
					      0.0f),
					SCREEN_LARGEST_CODE);
				const float error =
					value - (code - SCREEN_CODE_CENTRE) *
							step[half];
				left[half] = fmaf(error, error, left[half]);
				squares[half] =
					fmaf(value, value, squares[half]);
				const uint32_t pair = input %
						      DS41F_WORDS_PER_UINT4 /
						      DS41F_VALUES_PER_WORD,
					       nibble = OUTPUT_HALVES * pair +
							half,
					       upper_half =
						       input %
						       DS41F_VALUES_PER_WORD,
					       word = input /
						      DS41F_WORDS_PER_UINT4,
					       bits = (uint32_t)code;
				words[word] |= (bits >> 1u)
					       << (SCREEN_CODE_BITS * nibble +
						   BITS_PER_HALF * upper_half);
				lowest |= (bits & 1u)
					  << (PLANE_WORD_BITS * word + nibble +
					      BITS_PER_HALF * upper_half);
			}
			codes[(size_t)load * THREADS_PER_WARP] = make_uint4(
				words[0], words[1], words[DS41F_UPPER_WORDS],
				words[DS41F_UPPER_WORDS + 1]);
			plane[(size_t)(load / DS41F_SCREEN_PLANE_LOADS) *
				      THREADS_PER_WARP * DS41F_WORDS_PER_UINT4 +
			      load % DS41F_SCREEN_PLANE_LOADS] = lowest;
		}
#pragma unroll
		for (uint32_t half = 0; half < OUTPUT_HALVES; half++) {
			const float rounding =
				CODES_ROUNDING * SUM_GROUPS *
				(float)(DS41F_SCREEN_PARTS - part) *
				SCREEN_CODE_LEVELS * step[half];
			const float bound =
				(sqrtf(group_sum(left[half])) + rounding +
				 DENSE_ROUNDING *
					 sqrtf(group_sum(squares[half]))) *
				NORM_MARGIN;
			const uint32_t word = part % PARTS_PER_LANE /
						      DS41F_VALUES_PER_WORD *
						      OUTPUT_HALVES +
					      half;
			if (part / PARTS_PER_LANE == place)
				bounds[DS41F_VALUES_PER_WORD * word +
				       part % DS41F_VALUES_PER_WORD] =
					(uint16_t)bfloat16_up(bound);
		}
	}
}

/* A register of operand A: two codes' upper bits from the load, their lowest from the plane. */
template <uint32_t nibble, uint32_t word>
__device__ static __forceinline__ uint32_t screen_codes(uint32_t upper,
							uint32_t lowest)
{
	const int from_upper =
		(int)(SCREEN_CODE_BITS * nibble) - (int)UPPER_SHIFT;
	const int from_lowest =
		(int)(PLANE_WORD_BITS * word + nibble) - (int)LOWEST_PLACE;
	const uint32_t high = from_upper < 0 ? upper << -from_upper :
					       upper >> from_upper;
	const uint32_t low = from_lowest < 0 ? lowest << -from_lowest :
					       lowest >> from_lowest;
	return (high & UPPER_PLACES) | (low & LOWEST_PLACES) | DS41F_CODE_ONES;
}

template <uint32_t word>
__device__ static __forceinline__ void
screen_step(float (&sums)[ELEMENTS_PER_LANE], uint32_t upper, uint32_t lowest,
	    uint32_t b0, uint32_t b1)
{
	head_mma(sums, screen_codes<0, word>(upper, lowest),
		 screen_codes<1, word>(upper, lowest),
		 screen_codes<DS41F_UPPER_WORDS, word>(upper, lowest),
		 screen_codes<DS41F_UPPER_WORDS + 1, word>(upper, lowest), b0,
		 b1);
}

__device__ static __forceinline__ void
screen_load(float (&sums)[ELEMENTS_PER_LANE], uint4 upper, uint32_t lowest,
	    uint4 first, uint4 second)
{
	screen_step<0>(sums, upper.x, lowest, first.x, first.y);
	screen_step<1>(sums, upper.y, lowest, first.z, first.w);
	screen_step<DS41F_UPPER_WORDS>(sums, upper.z, lowest, second.x,
				       second.y);
	screen_step<DS41F_UPPER_WORDS + 1>(sums, upper.w, lowest, second.z,
					   second.w);
}

/* The vectors by themselves: outputs g and g + 8 are both vector g. */
__device__ static __forceinline__ void
vector_squares(float (&squares)[ELEMENTS_PER_LANE], uint4 first, uint4 second)
{
	head_mma(squares, first.x, first.x, first.y, first.y, first.x, first.y);
	head_mma(squares, first.z, first.z, first.w, first.w, first.z, first.w);
	head_mma(squares, second.x, second.x, second.y, second.y, second.x,
		 second.y);
	head_mma(squares, second.z, second.z, second.w, second.w, second.z,
		 second.w);
}

__device__ static __forceinline__ uint32_t word_of(uint4 four, uint32_t index)
{
	return index == 0		  ? four.x :
	       index == 1		  ? four.y :
	       index == DS41F_UPPER_WORDS ? four.z :
					    four.w;
}

extern "C" __global__ void __launch_bounds__(DS41F_DRAFT_HEAD_THREADS, 1)
	head_screen_product(struct ds41f_head_screen_product_arguments arguments,
			    unsigned char *arena)
{
	__shared__ float warp_maxima[DS41F_HEAD_WARPS][DS41F_SCREEN_ROWS]
				    [DS41F_SCREEN_KINDS];
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       warp = threadIdx.x / THREADS_PER_WARP,
		       place = lane & DS41F_LANE_PLACE_MASK,
		       group = lane >> DS41F_LANE_GROUP_SHIFT;
	const uint32_t first_tile =
		(blockIdx.x * DS41F_HEAD_WARPS + warp) * DS41F_DRAFT_WARP_TILES;
	const uint32_t loads = arguments.inputs / DS41F_DRAFT_CODE_LOAD_INPUTS;
	uint32_t *const counts = (uint32_t *)(arena + arguments.state_offset +
					      DS41F_SCREEN_COUNTS_OFFSET);
	if (blockIdx.x == 0 && threadIdx.x < DS41F_SCREEN_ROWS)
		counts[threadIdx.x] = 0;
	if (!step_is_screened(arena, arguments.step_offset,
			      arguments.session_offset, arguments.row_count,
			      arguments.vocabulary_size))
		return;
	struct screen_row own[COLUMNS_PER_LANE];
#pragma unroll
	for (uint32_t column = 0; column < COLUMNS_PER_LANE; column++)
		own[column] = screen_row_of(arena, arguments.step_offset,
					    arguments.session_offset,
					    COLUMNS_PER_LANE * place + column,
					    arguments.vocabulary_size);
	const uint4 *const hidden =
		(const uint4 *)(arena + arguments.hidden_offset) +
		(size_t)(group < arguments.row_count ? group : 0u) *
			(arguments.inputs / DS41F_VALUES_PER_UINT4) +
		DS41F_VECTOR_LOADS_PER_LANE * place;
	const size_t tile_loads = (size_t)loads * THREADS_PER_WARP,
		     tile_planes = tile_loads / DS41F_SCREEN_PLANE_LOADS;
	const uint4 *const codes =
		(const uint4 *)(arena + arguments.codes_offset) +
		first_tile * tile_loads + lane;
	const uint4 *const plane =
		(const uint4 *)(arena + arguments.plane_offset) +
		first_tile * tile_planes + lane;
	float sums[DS41F_DRAFT_WARP_TILES][ELEMENTS_PER_LANE] = {},
	      ones[ELEMENTS_PER_LANE] = {}, squares[ELEMENTS_PER_LANE] = {};
	uint32_t first_norms = 0, second_norms = 0, part = 0,
		 part_left = PART_LOADS;
	uint4 ring[DS41F_SCREEN_PLANE_LOADS][DS41F_DRAFT_WARP_TILES],
		lowest[DS41F_DRAFT_WARP_TILES];
#pragma unroll
	for (uint32_t tile = 0; tile < DS41F_DRAFT_WARP_TILES; tile++) {
		lowest[tile] = codes_load(plane + tile * tile_planes);
#pragma unroll
		for (uint32_t ahead = 0; ahead < DS41F_SCREEN_PLANE_LOADS;
		     ahead++)
			ring[ahead][tile] =
				codes_load(codes + ahead * THREADS_PER_WARP +
					   tile * tile_loads);
	}
#pragma unroll 1
	for (uint32_t turn = 0; turn < loads;
	     turn += DS41F_SCREEN_PLANE_LOADS) {
		const bool more = turn + DS41F_SCREEN_PLANE_LOADS < loads;
		uint4 bits[DS41F_DRAFT_WARP_TILES];
#pragma unroll
		for (uint32_t tile = 0; tile < DS41F_DRAFT_WARP_TILES; tile++) {
			bits[tile] = lowest[tile];
			if (more)
				lowest[tile] = codes_load(
					plane +
					(size_t)(turn / DS41F_SCREEN_PLANE_LOADS +
						 1u) *
						THREADS_PER_WARP +
					tile * tile_planes);
		}
#pragma unroll
		for (uint32_t slot = 0; slot < DS41F_SCREEN_PLANE_LOADS;
		     slot++) {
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
							 DS41F_SCREEN_PLANE_LOADS) *
							THREADS_PER_WARP +
						tile * tile_loads);
			}
			const uint4 first =
				__ldg(hidden +
				      load * DS41F_VECTOR_LOADS_PER_CODE_LOAD);
			const uint4 second = __ldg(
				hidden +
				load * DS41F_VECTOR_LOADS_PER_CODE_LOAD + 1u);
			vector_sums(ones, first, second);
			vector_squares(squares, first, second);
#pragma unroll
			for (uint32_t tile = 0; tile < DS41F_DRAFT_WARP_TILES;
			     tile++)
				screen_load(sums[tile], taken[tile],
					    word_of(bits[tile], slot), first,
					    second);
			if (--part_left == 0) {
				/* |x_g| over the part: at column g, in lane place g / 2 */
				const float square = __shfl_sync(
					DS41F_HEAD_LANES,
					group % COLUMNS_PER_LANE == 0 ?
						squares[0] :
						squares[1],
					(int)((group
					       << DS41F_LANE_GROUP_SHIFT) +
					      group / COLUMNS_PER_LANE));
				const uint32_t norm =
					bfloat16_up(sqrtf(square) * NORM_MARGIN)
					<< (BITS_PER_HALF *
					    (part % DS41F_VALUES_PER_WORD));
				const uint32_t word =
					part / DS41F_VALUES_PER_WORD;
				if (word == OUTPUT_HALVES * place)
					first_norms |= norm;
				if (word == OUTPUT_HALVES * place + 1u)
					second_norms |= norm;
#pragma unroll
				for (uint32_t element = 0;
				     element < ELEMENTS_PER_LANE; element++)
					squares[element] = 0.0f;
				part++;
				part_left = PART_LOADS;
			}
		}
	}
	const uint4 *const bounds =
		(const uint4 *)(arena + arguments.bounds_offset) +
		(size_t)first_tile * THREADS_PER_WARP + lane;
	const float *const steps =
		(const float *)(arena + arguments.steps_offset);
	float *const logits = (float *)(arena + arguments.logits_offset);
	float *const keys = (float *)(arena + arguments.keys_offset);
	float least[DS41F_SCREEN_KINDS][COLUMNS_PER_LANE] = {
		{ -INFINITY, -INFINITY }, { -INFINITY, -INFINITY }
	};
#pragma unroll
	for (uint32_t tile = 0; tile < DS41F_DRAFT_WARP_TILES; tile++) {
		const uint4 bound = bounds[tile * THREADS_PER_WARP];
		float errors[ELEMENTS_PER_LANE] = {};
		head_mma(errors, bound.x, bound.y, bound.z, bound.w,
			 first_norms, second_norms);
#pragma unroll
		for (uint32_t half = 0; half < OUTPUT_HALVES; half++) {
			const uint32_t token =
				(first_tile + tile) * OUTPUTS_PER_TILE + group +
				OUTPUTS_PER_HALF_TILE * half;
			const float step = steps[token];
#pragma unroll
			for (uint32_t column = 0; column < COLUMNS_PER_LANE;
			     column++) {
				const struct screen_row &row = own[column];
				if (row.plan != ROW_SCREENED)
					continue;
				const size_t index =
					(size_t)(COLUMNS_PER_LANE * place +
						 column) *
						arguments.vocabulary_size +
					token;
				const float value =
					step *
					(sums[tile][COLUMNS_PER_LANE * half +
						    column] -
					 DS41F_SCREEN_OFFSET * ones[column]);
				const float error =
					errors[COLUMNS_PER_LANE * half + column] *
					NORM_MARGIN;
				logits[index] = value + error;
				least[0][column] =
					fmaxf(least[0][column], value - error);
				if (row.inverse == 0.0f)
					continue;
				const float noise = race_noise(row, token);
				const float margin =
					error * row.inverse + RACE_MARGIN +
					RACE_ROUNDING * (fabsf(value) + error) *
						row.inverse;
				const float key = value * row.inverse + noise;
				keys[index] = key + margin;
				least[1][column] =
					fmaxf(least[1][column], key - margin);
			}
		}
	}
#pragma unroll
	for (uint32_t kind = 0; kind < DS41F_SCREEN_KINDS; kind++)
#pragma unroll
		for (uint32_t column = 0; column < COLUMNS_PER_LANE; column++) {
#pragma unroll
			for (uint32_t distance = LANES_PER_LANE_GROUP;
			     distance < THREADS_PER_WARP; distance <<= 1u)
				least[kind][column] = fmaxf(
					least[kind][column],
					__shfl_xor_sync(DS41F_HEAD_LANES,
							least[kind][column],
							(int)distance));
			if (group == 0)
				warp_maxima[warp][COLUMNS_PER_LANE * place +
						  column][kind] =
					least[kind][column];
		}
	__syncthreads();
	const uint32_t pair = threadIdx.x;
	if (pair >= DS41F_SCREEN_ROWS * DS41F_SCREEN_KINDS)
		return;
	const uint32_t row = pair / DS41F_SCREEN_KINDS,
		       kind = pair % DS41F_SCREEN_KINDS;
	float largest = -INFINITY;
	for (uint32_t from = 0; from < DS41F_HEAD_WARPS; from++)
		largest = fmaxf(largest, warp_maxima[from][row][kind]);
	((float *)(arena + arguments.state_offset +
		   DS41F_SCREEN_MAXIMA_OFFSET))[(kind * DS41F_SCREEN_ROWS +
						 row) * DS41F_SCREEN_BLOCKS +
						blockIdx.x] = largest;
}

extern "C" __global__ void __launch_bounds__(DS41F_DRAFT_HEAD_THREADS, 1)
	head_screen_select(struct ds41f_head_screen_select_arguments arguments,
			   unsigned char *arena)
{
	__shared__ float maxima[DS41F_SCREEN_KINDS][DS41F_SCREEN_ROWS];
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       token = blockIdx.x * DS41F_DRAFT_BLOCK_ROWS +
			       threadIdx.x;
	unsigned char *const state = arena + arguments.state_offset;
	if (!step_is_screened(arena, arguments.step_offset,
			      arguments.session_offset, arguments.row_count,
			      arguments.vocabulary_size))
		return;
	const uint32_t pair = threadIdx.x / ROW_PAIR_LANES;
	const float *const blocks =
		(const float *)(state + DS41F_SCREEN_MAXIMA_OFFSET) +
		(size_t)pair * DS41F_SCREEN_BLOCKS;
	float largest = -INFINITY;
	for (uint32_t block = threadIdx.x % ROW_PAIR_LANES;
	     block < DS41F_SCREEN_BLOCKS; block += ROW_PAIR_LANES)
		largest = fmaxf(largest, blocks[block]);
#pragma unroll
	for (uint32_t distance = ROW_PAIR_LANES >> 1u; distance != 0;
	     distance >>= 1u)
		largest =
			fmaxf(largest, __shfl_xor_sync(DS41F_HEAD_LANES,
						       largest, (int)distance));
	if (threadIdx.x % ROW_PAIR_LANES == 0)
		maxima[pair / DS41F_SCREEN_ROWS][pair % DS41F_SCREEN_ROWS] =
			largest;
	__syncthreads();
	float *const logits = (float *)(arena + arguments.logits_offset);
	const float *const keys =
		(const float *)(arena + arguments.keys_offset);
	uint32_t *const counts =
		(uint32_t *)(state + DS41F_SCREEN_COUNTS_OFFSET);
	uint32_t *const lists = (uint32_t *)(state + DS41F_SCREEN_LISTS_OFFSET);
#pragma unroll 1
	for (uint32_t row = 0; row < arguments.row_count; row++) {
		const struct screen_row own = screen_row_of(
			arena, arguments.step_offset, arguments.session_offset,
			row, arguments.vocabulary_size);
		if (own.plan != ROW_SCREENED)
			continue;
		const size_t index =
			(size_t)row * arguments.vocabulary_size + token;
		const bool is_candidate = !(logits[index] < maxima[0][row]) ||
					  (own.inverse != 0.0f &&
					   !(keys[index] < maxima[1][row]));
		logits[index] = -INFINITY;
		const uint32_t found =
			__ballot_sync(DS41F_HEAD_LANES, is_candidate);
		if (found == 0)
			continue;
		uint32_t place = 0;
		if (lane == 0)
			place = atomicAdd(counts + row, __popc(found));
		place = __shfl_sync(DS41F_HEAD_LANES, place, 0) +
			__popc(found & ((1u << lane) - 1u));
		if (is_candidate && place < DS41F_SCREEN_LIST)
			lists[(size_t)row * DS41F_SCREEN_LIST + place] = token;
	}
}

extern "C" __global__ void __launch_bounds__(DENSE_THREAD_COUNT, 1)
	head_screen_exact(struct ds41f_head_screen_exact_arguments arguments,
			  unsigned char *arena)
{
	__shared__ float warp_sums[SUM_BUFFERS][DS41F_HEAD_WARPS];
	const uint32_t lane = threadIdx.x % THREADS_PER_WARP,
		       warp = threadIdx.x / THREADS_PER_WARP;
	const struct step_block *const step =
		(const struct step_block *)(arena + arguments.step_offset);
	unsigned char *const state = arena + arguments.state_offset;
	const uint32_t *const counts =
		(const uint32_t *)(state + DS41F_SCREEN_COUNTS_OFFSET);
	const uint32_t *const lists =
		(const uint32_t *)(state + DS41F_SCREEN_LISTS_OFFSET);
	const bool is_screened = step_is_screened(arena, arguments.step_offset,
						  arguments.session_offset,
						  arguments.row_count,
						  arguments.vocabulary_size);
	uint32_t ends[DS41F_SCREEN_ROWS]; /* of the rows' candidates, one row behind another */
	uint32_t total = 0;
#pragma unroll
	for (uint32_t row = 0; row < DS41F_SCREEN_ROWS; row++) {
		struct screen_row own = {};
		if (row < arguments.row_count)
			own = screen_row_of(arena, arguments.step_offset,
					    arguments.session_offset, row,
					    arguments.vocabulary_size);
		const uint32_t count = is_screened && own.plan == ROW_SCREENED ?
					       counts[row] :
					       0u;
		const bool is_whole =
			own.plan != ROW_NONE &&
			(!is_screened || count > DS41F_SCREEN_LIST);
		total += is_whole ? 0u : count;
		ends[row] = total;
		if (blockIdx.x == 0 && threadIdx.x == row) {
			struct step_row_record gate = {};
			gate.flags = is_whole ? STEP_ROW_LOGITS : 0u;
			((struct step_row_record
				  *)((struct step_block
					      *)(state +
						 DS41F_SCREEN_GATE_OFFSET) +
				     1))[row] = gate;
		}
	}
	if (blockIdx.x == 0 && threadIdx.x == 0)
		*(struct step_block *)(state + DS41F_SCREEN_GATE_OFFSET) =
			*step;
	const uint32_t chunks = arguments.inputs / DS41F_VALUES_PER_UINT4;
	const uint4 *const head =
		(const uint4 *)(arena + arguments.head_offset);
	const uint4 *const hidden =
		(const uint4 *)(arena + arguments.hidden_offset);
	float *const logits = (float *)(arena + arguments.logits_offset);
	uint32_t row = 0, buffer = 0;
	for (uint32_t index = blockIdx.x; index < total; index += gridDim.x) {
		while (index >= ends[row])
			row++;
		const uint32_t first = row == 0 ? 0u : ends[row - 1u];
		const uint32_t token =
			lists[(size_t)row * DS41F_SCREEN_LIST + index - first];
		float sum = 0.0f;
#pragma unroll
		for (uint32_t chunk = threadIdx.x;
		     chunk < DS41F_HIDDEN / DS41F_VALUES_PER_UINT4;
		     chunk += DENSE_THREAD_COUNT) {
			float weight[DS41F_VALUES_PER_UINT4],
				value[DS41F_VALUES_PER_UINT4];
			values_unpack(
				__ldg(head + (size_t)token * chunks + chunk),
				weight);
			values_unpack(
				__ldg(hidden + (size_t)row * chunks + chunk),
				value);
#pragma unroll
			for (uint32_t place = 0; place < DS41F_VALUES_PER_UINT4;
			     place++)
				sum = fmaf(weight[place], value[place], sum);
		}
#pragma unroll
		for (int distance = FIRST_EXCHANGE; distance != 0;
		     distance >>= 1)
			sum = sum +
			      __shfl_xor_sync(DS41F_HEAD_LANES, sum, distance);
		if (lane == 0)
			warp_sums[buffer][warp] = sum;
		__syncthreads();
		if (threadIdx.x == 0) {
			float whole = 0.0f;
#pragma unroll
			for (uint32_t from = 0; from < DS41F_HEAD_WARPS; from++)
				whole = whole + warp_sums[buffer][from];
			logits[(size_t)row * arguments.vocabulary_size + token] =
				whole;
		}
		buffer = (buffer + 1u) % SUM_BUFFERS;
	}
}
