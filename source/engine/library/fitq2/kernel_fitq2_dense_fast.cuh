/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_dense_fast.cuh: the products of a dense FITQ 2.0 matrix on the tensor cores (fitq2_dense_records.h),
 * every code, every bit of the plain launch (kernel_fitq2_dense.cu), whose operands they take. Made of the parts of a
 * chunk's experts (kernel_fitq2_chunk.cuh): a warp has a segment of the 128 outputs' tiles, decoded once in registers
 * for every row of the run.
 *
 * Contract:
 *   - Grid [outputs / 128][runs x parts], part the faster: a run is `groups` times 8 rows, a part part_blocks blocks of
 *     128 inputs. The rows' codes come by cp.async and the words by plain loads, a block ahead.
 *   - A run of short rows adds in 32 bits; any other in 64, the tallest in two halves.
 *   - The parts of a tile write their sums, then add 1 to its counter; the last one adds them up.
 *   - A full kernel's runs are whole: every one has all its rows and all of their inputs. With those numbers known a
 *     PRO's multiprocessor holds a block more; its 64-bit sums go in halves whatever the run.
 */
#ifndef KERNEL_FITQ2_DENSE_FAST_CUH
#define KERNEL_FITQ2_DENSE_FAST_CUH

#include "engine/library/fitq2/kernel_fitq2_dense.cuh"

#include "engine/library/fitq2/fitq2_dense_fast_records.h"
#include "engine/library/fitq2/kernel_fitq2_chunk.cuh"

static_assert(FITQ2_DENSE_THREADS == FITQ2_CHUNK_THREADS &&
		      FITQ2_DENSE_GROUP_ROWS == FITQ2_GROUP_ROWS,
	      "the two records' numbers are the same");
#define DENSE_WIDE_SUMS 32u /* of a lane: more are no 64-bit ones */

/* A block's part of a call */
struct dense_part {
	const struct fitq2_dense_record &record;
	const struct dense_workspace &w;
	unsigned char *arena;
	uint4 *staged;
	float4 *values; /* [row][FITQ2_DENSE_ROW_VALUES], where the staged codes were */
	int32_t *quanta; /* [group][block][8] */
	uint32_t first_row, first_operand, count; /* the run's */
	uint32_t first_block, block_count;
};

/* Block `block` of the part, of a run of `groups`, to the shared memory: sixteen codes a copy */
template <uint32_t groups>
__device__ __forceinline__ void dense_stage(const struct dense_part &part,
					    uint32_t block)
{
	constexpr uint32_t tiles = FITQ2_BLOCK / FITQ2_TILE,
			   all = groups * FITQ2_GROUP_ROWS * tiles;
	uint4 *const to = part.staged + block % FITQ2_DENSE_STAGES * all;
	const int8_t *const from =
		part.w.codes +
		(uint64_t)part.first_operand * part.record.inputs +
		(size_t)(part.first_block + block) * FITQ2_BLOCK;
#pragma unroll
	for (uint32_t at = threadIdx.x; at < all; at += FITQ2_DENSE_THREADS) {
		const uint32_t row = at / tiles, tile = at % tiles,
			       lane = row % FITQ2_GROUP_ROWS *
					      FITQ2_LANE_TILES +
				      tile % FITQ2_LANE_TILES,
			       place = (row / FITQ2_GROUP_ROWS *
						FITQ2_TILES_A_LANE +
					tile / FITQ2_LANE_TILES) *
					       FITQ2_WARP +
				       lane;
		if (block < part.block_count && row < part.count)
			asm volatile(
				"cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
					(uint32_t)__cvta_generic_to_shared(
						to + place)),
				"l"(from + (uint64_t)row * part.record.inputs +
				    tile * FITQ2_TILE)
				: "memory");
	}
	asm volatile("cp.async.commit_group;" ::: "memory");
}

/* The run's quanta of the part's blocks, a group's 8 rows beside each other */
__device__ __forceinline__ void dense_quanta(const struct dense_part &part)
{
	const uint32_t blocks = part.record.inputs / FITQ2_BLOCK;
	const int32_t *const from = part.w.quanta +
				    (uint64_t)part.first_operand * blocks +
				    part.first_block;
#pragma unroll 1
	for (uint32_t at = threadIdx.x; at < part.count * part.block_count;
	     at += FITQ2_DENSE_THREADS) {
		const uint32_t row = at / part.block_count,
			       block = at % part.block_count;
		part.quanta[(row / FITQ2_GROUP_ROWS * part.block_count + block) *
				    FITQ2_GROUP_ROWS +
			    row % FITQ2_GROUP_ROWS] =
			from[(uint64_t)row * blocks + block];
	}
}

/* A lane's sums of quantum x S over the part's blocks: [own group][output pair of the segment][2 outputs x 2 rows].
 * is_local: the part made its operands itself, all of them staged, and centres its sums (kernel_fitq2_dense_local.cuh)
 */
template <uint32_t code, uint32_t groups, typename whole, bool is_local = false>
struct dense_sums {
	using of = fitq2_chunk_code<code>;
	static constexpr uint32_t own_groups = groups / of::sides,
				  count = own_groups * of::pairs * FITQ2_SUMS;
	static_assert(own_groups != 0, "every warp has a group");
	whole sums[own_groups][of::pairs][FITQ2_SUMS];

	__device__ __forceinline__ void clear(void)
	{
#pragma unroll
		for (uint32_t at = 0; at < count; at++)
			sums[at / (of::pairs * FITQ2_SUMS)]
			    [at / FITQ2_SUMS % of::pairs][at % FITQ2_SUMS] = 0;
	}

	__device__ __forceinline__ void add(const struct dense_part &part)
	{
		const uint32_t warp = threadIdx.x / FITQ2_WARP,
			       lane = threadIdx.x % FITQ2_WARP,
			       column = lane % FITQ2_LANE_TILES * FITQ2_COLUMNS,
			       segment = warp % of::segments,
			       first_group = warp / of::segments * own_groups;
		constexpr uint32_t cell_words = FITQ2_CELL_TILES *
						FITQ2_CELL_TILES *
						of::tile_words,
				   all = groups * FITQ2_GROUP_ROWS *
					 (FITQ2_BLOCK / FITQ2_TILE);
		const uint32_t *cell =
			(const uint32_t *)(part.arena +
					   part.record.tiles_offset) +
			((uint64_t)blockIdx.x *
				 (part.record.inputs / FITQ2_BLOCK) +
			 part.first_block) *
				cell_words +
			lane * FITQ2_LANE_WORDS;
		clear();
		struct fitq2_segment<code> next;
		next.ask(cell, segment);
		if constexpr (!is_local)
			dense_stage<groups>(part, 0);
#pragma unroll 1
		for (uint32_t block = 0; block < part.block_count; block++) {
			const struct fitq2_segment<code> now = next;
			cell += cell_words;
			if (block + 1u < part.block_count)
				next.ask(cell, segment);
			next.hold();
			if constexpr (!is_local) {
				dense_stage<groups>(part, block + 1u);
				asm volatile("cp.async.wait_group 1;" ::
						     : "memory");
				__syncthreads();
			}
			uint32_t factors[FITQ2_TILES_A_LANE][of::tile_factors];
#pragma unroll
			for (uint32_t which = 0; which < FITQ2_TILES_A_LANE;
			     which++)
				fitq2_segment_factors<code>(
					factors[which], now.words[which],
					now.before[which],
					std::make_index_sequence<
						of::tile_factors>{});
			const uint4 *const staged =
				part.staged +
				(is_local ? block :
					    block % FITQ2_DENSE_STAGES) *
					all;
#pragma unroll
			for (uint32_t own = 0; own < own_groups; own++) {
				const uint32_t group = first_group + own;
				if (group * FITQ2_GROUP_ROWS >= part.count)
					break;
				const uint4 *const fed =
					staged +
					group * FITQ2_TILES_A_LANE *
						FITQ2_WARP +
					lane;
				const uint4 fed_of[FITQ2_TILES_A_LANE] = {
					fed[0], fed[FITQ2_WARP]
				};
				const int2 quantum = *(
					const int2 *)(part.quanta +
						      (group * part.block_count +
						       block) *
							      FITQ2_GROUP_ROWS +
						      column);
#pragma unroll
				for (uint32_t pair = 0; pair < of::pairs;
				     pair++)
					add_pair(sums[own][pair], factors, pair,
						 fed_of, quantum);
			}
		}
	}

	__device__ __forceinline__ static void add_pair(
		whole (&to)[FITQ2_SUMS],
		const uint32_t (&factors)[FITQ2_TILES_A_LANE][of::tile_factors],
		uint32_t pair, const uint4 (&fed)[FITQ2_TILES_A_LANE],
		int2 quantum)
	{
		uint32_t part[FITQ2_SUMS] = {};
#pragma unroll
		for (uint32_t which = 0; which < FITQ2_TILES_A_LANE; which++) {
			fitq2_multiply(part,
				       factors[which] +
					       pair * FITQ2_FACTOR_WORDS,
				       fed[which].x, fed[which].y);
			fitq2_multiply(part,
				       factors[which] +
					       (of::pairs + pair) *
						       FITQ2_FACTOR_WORDS,
				       fed[which].z, fed[which].w);
		}
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_SUMS; at++) {
			const int32_t times =
				at % FITQ2_COLUMNS == 0 ? quantum.x : quantum.y;
			if constexpr (sizeof(whole) == sizeof(int64_t))
				to[at] += (int64_t)(int32_t)part[at] * times;
			else
				to[at] += (int32_t)part[at] * times;
		}
	}

	/* The parts' sums together, in the block that comes last; false in every other. A local part leaves the counter
	 * zero, one behind an operand launch finds it so */
	__device__ __forceinline__ bool meet(const struct dense_part &part)
	{
		const uint32_t blocks = part.record.inputs / FITQ2_BLOCK,
			       parts = (blocks + part.record.part_blocks - 1u) /
				       part.record.part_blocks;
		if (parts == 1u)
			return true;
		const uint32_t tile =
			blockIdx.y / parts * gridDim.x + blockIdx.x;
		whole *const kept =
			(whole *)(part.w.sums + (uint64_t)tile * parts * count *
							FITQ2_DENSE_THREADS *
							sizeof(int64_t));
		const auto place = [&](uint32_t from, uint32_t at) {
			return kept +
			       (size_t)(from * count + at) *
				       FITQ2_DENSE_THREADS +
			       threadIdx.x;
		};
		const auto sum = [&](uint32_t at) -> whole & {
			return sums[at / (of::pairs * FITQ2_SUMS)]
				   [at / FITQ2_SUMS % of::pairs]
				   [at % FITQ2_SUMS];
		};
#pragma unroll
		for (uint32_t at = 0; at < count; at++)
			*place(blockIdx.y % parts, at) = sum(at);
		__threadfence();
		__syncthreads();
		uint32_t is_last = 0;
		if (threadIdx.x == 0) {
			uint32_t *const counter = part.w.counters + tile;
			if constexpr (is_local)
				is_last = atomicInc(counter, parts - 1u) ==
					  parts - 1u;
			else
				is_last = atomicAdd(counter, 1u) == parts - 1u;
		}
		if (__syncthreads_or(is_last) == 0)
			return false;
		__threadfence();
		clear();
#pragma unroll 1
		for (uint32_t from = 0; from < parts; from++)
#pragma unroll
			for (uint32_t at = 0; at < count; at++)
				sum(at) += *place(from, at);
		return true;
	}

	/* The scaled sums to the shared memory, a segment's outputs of a tile beside each other */
	__device__ __forceinline__ void put(const struct dense_part &part) const
	{
		const uint32_t warp = threadIdx.x / FITQ2_WARP,
			       lane = threadIdx.x % FITQ2_WARP,
			       column = lane % FITQ2_LANE_TILES * FITQ2_COLUMNS,
			       first_group = warp / of::segments * own_groups,
			       output = lane / FITQ2_LANE_TILES * FITQ2_TILE +
					warp % of::segments * of::pairs *
						FITQ2_PAIR;
		const float *const row_scales =
			(const float *)(part.arena +
					part.record.row_scales_offset) +
			blockIdx.x * FITQ2_BLOCK;
		__syncthreads();
#pragma unroll
		for (uint32_t which = 0; which < own_groups * FITQ2_COLUMNS;
		     which++) {
			const uint32_t own = which / FITQ2_COLUMNS,
				       low = which % FITQ2_COLUMNS,
				       row = (first_group + own) *
						     FITQ2_GROUP_ROWS +
					     column + low;
			if (row >= part.count)
				continue;
			const float unit =
				is_local ?
					part.record.step_floor :
					part.w.units[part.first_operand + row];
			const int64_t correction =
				is_local ?
					0 :
					part.w.corrections[part.first_operand +
							   row];
			const auto value = [&](whole sum, float row_scale) {
				return fitq2_wide_output(
					is_local ? (int64_t)sum :
						   FITQ2_TWICE * (int64_t)sum -
							   correction,
					unit, row_scale);
			};
#pragma unroll
			for (uint32_t pair = 0; pair < of::pairs;
			     pair += FITQ2_PAIR) {
				const uint32_t at = output + pair * FITQ2_PAIR;
				const float4 scale =
					*(const float4 *)(row_scales + at);
				const whole *const first = sums[own][pair] +
							   low,
						   *const second =
							   sums[own][pair + 1u] +
							   low;
				part.values[row * FITQ2_DENSE_ROW_VALUES +
					    at / FITQ2_LANE_VALUES] = {
					value(first[0], scale.x),
					value(first[FITQ2_COLUMNS], scale.y),
					value(second[0], scale.z),
					value(second[FITQ2_COLUMNS], scale.w)
				};
			}
		}
		__syncthreads();
	}
};

/* The part's rows from the shared memory's scaled sums to the output, a warp a row */
__device__ __forceinline__ void dense_rows_put(const struct dense_part &part)
{
#pragma unroll 1
	for (uint32_t row = threadIdx.x / FITQ2_WARP; row < part.count;
	     row += FITQ2_DENSE_THREADS / FITQ2_WARP) {
		const float4 made = part.values[row * FITQ2_DENSE_ROW_VALUES +
						threadIdx.x % FITQ2_WARP];
		float values[FITQ2_LANE_VALUES] = { made.x, made.y, made.z,
						    made.w };
		dense_row_put(part.record, part.arena, part.first_row + row,
			      blockIdx.x * FITQ2_BLOCK, values);
	}
}

template <uint32_t code, uint32_t groups, typename whole, bool is_full>
__device__ __forceinline__ void dense_tile(const struct dense_part &part)
{
	dense_quanta(part);
	struct dense_sums<code, groups, whole> own;
	own.add(part);
	if constexpr (!is_full)
		if (!own.meet(part))
			return;
	own.put(part);
	dense_rows_put(part);
}

template <uint32_t code, uint32_t groups, bool is_full = false>
__device__ __forceinline__ void
dense_fast_block(const struct fitq2_dense_record &record, unsigned char *arena,
		 char *shared)
{
	constexpr uint32_t rows = groups * FITQ2_GROUP_ROWS;
	const struct dense_workspace w = workspace_of(record, arena);
	const uint32_t blocks = record.inputs / FITQ2_BLOCK,
		       parts = is_full ? 1u :
					 (blocks + record.part_blocks - 1u) /
						 record.part_blocks,
		       first_row = blockIdx.y / parts * rows,
		       first_block = blockIdx.y % parts * record.part_blocks,
		       segment = blockIdx.x * FITQ2_BLOCK /
				 (record.outputs / record.segment_count);
	struct dense_part part = {
		record,
		w,
		arena,
		(uint4 *)shared,
		(float4 *)shared,
		(int32_t *)(shared +
			    fitq2_dense_shared_of(groups, record.part_blocks)
				    .quanta),
		first_row,
		segment * record.row_count + first_row,
		is_full ? rows : min(record.row_count - first_row, rows),
		first_block,
		min(blocks - first_block, record.part_blocks)
	};
	const bool is_short = __syncthreads_and(
		threadIdx.x >= part.count ||
		w.is_short[part.first_operand + threadIdx.x] != 0);
	if (is_short) {
		dense_tile<code, groups, int32_t, is_full>(part);
	} else if constexpr (!is_full &&
			     dense_sums<code, groups, int64_t>::count <=
				     DENSE_WIDE_SUMS) {
		dense_tile<code, groups, int64_t, is_full>(part);
	} else {
		const uint32_t all = part.count;
#pragma unroll 1
		for (uint32_t begin = 0; begin < all;
		     begin += rows / FITQ2_TWICE) {
			part.first_row = first_row + begin;
			part.first_operand =
				segment * record.row_count + first_row + begin;
			part.count =
				is_full ? rows / FITQ2_TWICE :
					  min(all - begin, rows / FITQ2_TWICE);
			dense_tile<code, groups / FITQ2_TWICE, int64_t, is_full>(
				part);
			__syncthreads();
		}
	}
}

#define DENSE_FAST_KERNEL(name, code, run, groups, resident, is_full)        \
	extern "C" __global__ void __launch_bounds__(FITQ2_DENSE_THREADS,    \
						     resident)               \
		fitq2_dense_##name##_##run(struct fitq2_dense_record record, \
					   unsigned char *arena)             \
	{                                                                    \
		extern __shared__ __align__(                                 \
			FITQ2_DENSE_VALUE_BYTES) char shared[];              \
		dense_fast_block<code, groups, is_full>(record, arena,       \
							shared);             \
	}

#endif
