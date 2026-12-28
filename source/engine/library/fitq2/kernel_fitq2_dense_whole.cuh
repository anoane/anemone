/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_dense_whole.cuh: a CMP's products of a dense FITQ 2.0 matrix for chunks of whole windows of
 * FITQ2_DENSE_WINDOW rows, 64 rows and every input a block (fitq2_dense_records.h), every bit of the other products.
 *
 * Contract:
 *   - full_rows_64: grid [outputs / 128][runs], a run's rows as they lie. sorted_rows_64: grid [runs][outputs / 128],
 *     so that the blocks beside each other read the same rows, each window's short rows first and the others last: one
 *     row that is not short makes its run decode every tile twice and add in 64 bits, and a window then has few such
 *     runs. Every block finds the same order from the operand launch's marks; only the last store needs a row's place.
 *   - A tile is decoded while the next one's words and the rows' codes of the next block are on their way.
 *   - plain8's kernels take a matrix of another code where the operand launch laid its cells behind the operands
 *     (kernel_fitq2_dense.cu): the record is the code's, its centre and scales too.
 */
#ifndef KERNEL_FITQ2_DENSE_WHOLE_CUH
#define KERNEL_FITQ2_DENSE_WHOLE_CUH

#include "engine/library/fitq2/kernel_fitq2_dense_fast.cuh"

#define WHOLE_WARPS (FITQ2_DENSE_THREADS / FITQ2_WARP)
#define WHOLE_PASSES (FITQ2_DENSE_WINDOW / FITQ2_DENSE_THREADS)
#define WHOLE_RUN (FITQ2_DENSE_ROWS_64 * FITQ2_GROUP_ROWS)
static_assert(FITQ2_DENSE_ORDER_BYTES ==
		      (FITQ2_DENSE_WINDOW + WHOLE_PASSES * WHOLE_WARPS) *
			      sizeof(uint32_t),
	      "the order's rows, then a count a warp and pass");

/* The order of the window of operand rows from `first` on: the short ones from its beginning, the others from its end
 */
__device__ __forceinline__ void
dense_window_order(const struct dense_workspace &w, uint32_t first,
		   uint32_t *order)
{
	const uint32_t warp = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP;
	uint32_t *const counts = order + FITQ2_DENSE_WINDOW;
	uint32_t shorts[WHOLE_PASSES];
#pragma unroll
	for (uint32_t pass = 0; pass < WHOLE_PASSES; pass++) {
		shorts[pass] = __ballot_sync(
			FITQ2_WARP_LANES,
			w.is_short[first + pass * FITQ2_DENSE_THREADS +
				   threadIdx.x]);
		if (lane == 0)
			counts[pass * WHOLE_WARPS + warp] =
				__popc(shorts[pass]);
	}
	__syncthreads();
	uint32_t before = 0; /* the short rows of the warps before */
#pragma unroll
	for (uint32_t at = 0; at < WHOLE_PASSES * WHOLE_WARPS; at++) {
		if (at % WHOLE_WARPS == warp) {
			const uint32_t own = shorts[at / WHOLE_WARPS],
				       row = at * FITQ2_WARP + lane,
				       ahead = before +
					       __popc(own &
						      ((1u << lane) - 1u));
			order[(own >> lane & 1u) != 0 ?
				      ahead :
				      FITQ2_DENSE_WINDOW - 1u - (row - ahead)] =
				first + row;
		}
		before += counts[at];
	}
	__syncthreads();
}

/* A run's rows among the operands: by the order, or as they lie */
template <bool is_sorted> struct dense_run_rows {
	const uint32_t *order;
	uint32_t first;
	__device__ __forceinline__ uint32_t operator[](uint32_t row) const
	{
		if constexpr (is_sorted)
			return order[row];
		return first + row;
	}
	__device__ __forceinline__ dense_run_rows from(uint32_t row) const
	{
		return { order + row, first + row };
	}
};

/* Block `block` of a run's rows to the shared memory; behind the last one an empty group of copies */
template <uint32_t groups, bool is_sorted>
__device__ __forceinline__ void
dense_whole_stage(uint4 *to, const int8_t *codes,
		  const dense_run_rows<is_sorted> &rows, uint32_t inputs,
		  uint32_t block)
{
	constexpr uint32_t tiles = FITQ2_BLOCK / FITQ2_TILE,
			   all = groups * FITQ2_GROUP_ROWS * tiles;
	if (block < inputs / FITQ2_BLOCK) {
#pragma unroll
		for (uint32_t begin = 0; begin < all;
		     begin += FITQ2_DENSE_THREADS) {
			const uint32_t at = begin + threadIdx.x,
				       row = at / tiles, tile = at % tiles,
				       lane = row % FITQ2_GROUP_ROWS *
						      FITQ2_LANE_TILES +
					      tile % FITQ2_LANE_TILES,
				       place = (row / FITQ2_GROUP_ROWS *
							FITQ2_TILES_A_LANE +
						tile / FITQ2_LANE_TILES) *
						       FITQ2_WARP +
					       lane;
			const int8_t *const from =
				codes + (uint64_t)rows[row] * inputs +
				block * FITQ2_BLOCK + tile * FITQ2_TILE;
			asm volatile(
				"cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
					(uint32_t)__cvta_generic_to_shared(
						to + place)),
				"l"(from)
				: "memory");
		}
	}
	asm volatile("cp.async.commit_group;" ::: "memory");
}

/* Output tile `tile` of 128 for a run of `groups`, its sums in `whole` */
template <uint32_t code, uint32_t groups, typename whole, bool is_sorted>
__device__ __forceinline__ void
dense_whole_tile(const struct fitq2_dense_record &record, unsigned char *arena,
		 const struct dense_workspace &w,
		 const dense_run_rows<is_sorted> run, uint32_t base,
		 uint32_t tile, char *shared)
{
	using of = fitq2_chunk_code<code>;
	using sums = dense_sums<code, groups, whole>;
	static_assert(of::pairs == FITQ2_PAIR && of::segments == WHOLE_WARPS,
		      "a warp has four outputs a lane of every tile");
	constexpr uint32_t rows = groups * FITQ2_GROUP_ROWS,
			   cell_words = FITQ2_CELL_TILES * FITQ2_CELL_TILES *
					of::tile_words,
			   staged_group = FITQ2_TILES_A_LANE * FITQ2_WARP;
	const uint32_t blocks = record.inputs / FITQ2_BLOCK,
		       warp = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP,
		       column = lane % FITQ2_LANE_TILES * FITQ2_COLUMNS;
	/* a whole run has no counters: cells of another code lie there */
	const uint32_t *cell =
		(record.code == code ?
			 (const uint32_t *)(arena + record.tiles_offset) :
			 w.counters) +
		(uint64_t)tile * blocks * cell_words + lane * FITQ2_LANE_WORDS;
	uint4 *const staged = (uint4 *)shared;
	int32_t *const quanta =
		(int32_t *)(shared +
			    fitq2_dense_shared_of(groups, blocks).quanta);
	dense_whole_stage<groups>(staged, w.codes, run, record.inputs, 0);
	struct fitq2_segment<code> next;
	next.ask(cell, warp);
#pragma unroll 1
	for (uint32_t at = threadIdx.x; at < rows * blocks;
	     at += FITQ2_DENSE_THREADS) {
		const uint32_t row = at / blocks, block = at % blocks;
		quanta[(row / FITQ2_GROUP_ROWS * blocks + block) *
			       FITQ2_GROUP_ROWS +
		       row % FITQ2_GROUP_ROWS] =
			w.quanta[(uint64_t)run[row] * blocks + block];
	}
	sums own;
	own.clear();
#pragma unroll 1
	for (uint32_t block = 0; block < blocks; block++) {
		const struct fitq2_segment<code> now = next;
		cell += cell_words;
		if (block + 1u < blocks)
			next.ask(cell, warp);
		next.hold();
		dense_whole_stage<groups>(
			staged + (block + 1u) % FITQ2_DENSE_STAGES * groups *
					 staged_group,
			w.codes, run, record.inputs, block + 1u);
		uint32_t factors[FITQ2_TILES_A_LANE][of::tile_factors];
#pragma unroll
		for (uint32_t which = 0; which < FITQ2_TILES_A_LANE; which++)
			fitq2_segment_factors<code>(
				factors[which], now.words[which],
				now.before[which],
				std::make_index_sequence<of::tile_factors>{});
		asm volatile("cp.async.wait_group 1;" ::: "memory");
		__syncthreads();
#pragma unroll
		for (uint32_t group = 0; group < groups; group++) {
			const uint4 *const fed =
				staged +
				(block % FITQ2_DENSE_STAGES * groups + group) *
					staged_group +
				lane;
			const uint4 input[FITQ2_TILES_A_LANE] = {
				fed[0], fed[FITQ2_WARP]
			};
			const int2 quantum =
				*(const int2 *)(quanta +
						(group * blocks + block) *
							FITQ2_GROUP_ROWS +
						column);
#pragma unroll
			for (uint32_t pair = 0; pair < of::pairs; pair++)
				sums::add_pair(own.sums[group][pair], factors,
					       pair, input, quantum);
		}
	}
	float4 *const values = (float4 *)shared;
	const uint32_t output =
		lane / FITQ2_LANE_TILES * FITQ2_TILE + warp * FITQ2_LANE_VALUES;
	const float4 scale =
		((const float4 *)(arena + record.row_scales_offset))
			[tile * FITQ2_WARP + output / FITQ2_LANE_VALUES];
	__syncthreads();
#pragma unroll
	for (uint32_t at = 0; at < groups * FITQ2_COLUMNS; at++) {
		const uint32_t group = at / FITQ2_COLUMNS,
			       low = at % FITQ2_COLUMNS,
			       row = group * FITQ2_GROUP_ROWS + column + low,
			       operand = run[row];
		const float unit = w.units[operand];
		const int64_t correction = w.corrections[operand];
		const auto value = [&](whole sum, float factor) {
			/* a short row's 2 S - correction is under 2^31 too: |2 w - centre_x2| <= centre_x2 */
			if constexpr (sizeof(whole) == sizeof(int32_t))
				return fitq2_output(
					(int32_t)(FITQ2_TWICE * (uint32_t)sum -
						  (uint32_t)correction),
					unit, factor);
			else
				return fitq2_wide_output(
					FITQ2_TWICE * (int64_t)sum - correction,
					unit, factor);
		};
		const whole *const first = own.sums[group][0] + low,
				   *const second = own.sums[group][1] + low;
		values[row * FITQ2_DENSE_ROW_VALUES +
		       output / FITQ2_LANE_VALUES] = {
			value(first[0], scale.x),
			value(first[FITQ2_COLUMNS], scale.y),
			value(second[0], scale.z),
			value(second[FITQ2_COLUMNS], scale.w)
		};
	}
	__syncthreads();
#pragma unroll 1
	for (uint32_t row = warp; row < rows; row += WHOLE_WARPS) {
		const float4 made = values[row * FITQ2_DENSE_ROW_VALUES + lane];
		float result[FITQ2_LANE_VALUES] = { made.x, made.y, made.z,
						    made.w };
		dense_row_put(record, arena, run[row] - base,
			      tile * FITQ2_BLOCK, result);
	}
}

template <uint32_t code, bool is_sorted>
__device__ __forceinline__ void
dense_whole_block(const struct fitq2_dense_record &record, unsigned char *arena,
		  char *shared)
{
	const uint32_t tile = is_sorted ? blockIdx.y : blockIdx.x,
		       first = (is_sorted ? blockIdx.x : blockIdx.y) *
			       WHOLE_RUN,
		       segment = tile * FITQ2_BLOCK /
				 (record.outputs / record.segment_count),
		       base = segment * record.row_count;
	const struct dense_workspace w = workspace_of(record, arena);
	uint32_t *const order =
		(uint32_t *)(shared + fitq2_dense_shared_of(FITQ2_DENSE_ROWS_64,
							    record.part_blocks)
					      .byte_count);
	if constexpr (is_sorted)
		dense_window_order(w,
				   base + first / FITQ2_DENSE_WINDOW *
						   FITQ2_DENSE_WINDOW,
				   order);
	const dense_run_rows<is_sorted> run = {
		is_sorted ? order + first % FITQ2_DENSE_WINDOW :
			    (const uint32_t *)shared,
		base + first
	};
	if (__syncthreads_and(threadIdx.x >= WHOLE_RUN ||
			      w.is_short[run[threadIdx.x]] != 0)) {
		dense_whole_tile<code, FITQ2_DENSE_ROWS_64, int32_t>(
			record, arena, w, run, base, tile, shared);
		return;
	}
#pragma unroll 1
	for (uint32_t begin = 0; begin < WHOLE_RUN;
	     begin += WHOLE_RUN / FITQ2_TWICE) {
		dense_whole_tile<code, FITQ2_DENSE_ROWS_32, int64_t>(
			record, arena, w, run.from(begin), base, tile, shared);
		__syncthreads();
	}
}

#define DENSE_WHOLE_KERNEL(name, code, run, resident, is_sorted)             \
	extern "C" __global__ void __launch_bounds__(FITQ2_DENSE_THREADS,    \
						     resident)               \
		fitq2_dense_##name##_##run(struct fitq2_dense_record record, \
					   unsigned char *arena)             \
	{                                                                    \
		extern __shared__ __align__(                                 \
			FITQ2_DENSE_VALUE_BYTES) char shared[];              \
		dense_whole_block<code, is_sorted>(record, arena, shared);   \
	}

#endif
