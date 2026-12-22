/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_exl3_tcp_lanes.cuh: the prefill call's expert products on INT8 operands (exl3_tc_entries.form
 * EXL3_TC_FORM_I8X2, --fitq_prefill_form=1) over FITQ's lane stream (exl3_tc_lane_stream_word). The operands are the
 * decode's I8X2 bytes, a scale a row: q = rint(127 v / peak), q2 = rint(254 (127 v / peak - q)); the products are
 * m16n8k32 u8 x s8 MMAs in the decode's lane tiles (tc_moe_lane_item): in a pass of 64 inputs lane 4 g + t holds output
 * tile g and k tile t whole. Each plane's s32 sums run over every input, exact, so the item sizes below change no bit;
 * an output is ((254 S + S2) + residual) x step x its row scale, the residual the centre's part of the row's sum.
 * An item: `rows` rows of a route tile (its part), `warps` groups of 8 output tiles, a block. A stage of the block's
 * ring holds a pass's operand bytes [row][plane][64], then each lane's words of the stretch (`pairs` output pairs of
 * its tile; a lane runs its tile's stretches in turn, so that the sums fit the registers of two blocks a
 * multiprocessor).
 */
#ifndef KERNEL_EXL3_TCP_LANES_CUH
#define KERNEL_EXL3_TCP_LANES_CUH

#include "kernel_exl3_tcp.cuh"

#define TCP_LANE_BLOCKS 2 /* blocks a multiprocessor */
#define TCP_LANE_PLANES 2 /* an operand value's bytes: q, then q2 */
#define TCP_LANE_PASS 64 /* inputs a pass */
#define TCP_LANE_ROW_VECTORS 4 /* a row's 16-byte vectors of a plane a pass */
#define TCP_LANE_LIVE_PAIRS \
	4 /* output pairs whose weight fragments live together */
#define TCP_LANE_WHOLE_GROUPS \
	1 /* the most 8-row groups whose sums leave room for a whole tile a stretch */
#define TCP_LANE_MOST_GROUPS 4
#define TCP_LANE_WORD_BYTES TC_MOE_WORD_BYTES
#define TCP_LANE_COLUMNS \
	(EXL3_TC_LANE_BLOCK_N_TILES * TC_MOE_TILE) /* a warp's outputs */
/* the words from a lane's chunk to its next one */
#define TCP_LANE_CHUNK_STRIDE (EXL3_TC_LANE_LANES * EXL3_TC_LANE_CHUNK_WORDS)
static_assert(TCP_LANE_COLUMNS == EXL3_TCP_LANE_WARP_COLUMNS &&
		      TCP_LANE_PASS ==
			      EXL3_TC_LANE_BAND_K_TILES * TC_MOE_TILE &&
		      TCP_LANE_PASS == TCP_LANE_ROW_VECTORS * TCP_VECTOR_BYTES,
	      "a pass: a band of the lane stream");

/* a launch's operands and outputs, a tile's (tcp_gemm), and the bytes from a position's operand to the next one's */
struct tcp_lane_call {
	const int32_t *table;
	int64_t pairs, first_tile, end_tile;
	const int8_t *operand; /* [position, or row of the call][q, q2][k] */
	int64_t operand_bytes;
	bool shared_rows; /* the operand's rows: the call's */
	const float *step, *residual; /* [position x step_stride] */
	int64_t step_stride;
	float *out; /* [projection][position][n] */
	int64_t out_projection;
};
/* an item's state, in shared memory: no register holds it across the K loop */
struct tcp_lane_item {
	const uint32_t *words;
	const float *row_scales, *step, *residual;
	float *out;
	int64_t step_stride;
	int first, rows, column;
};

__device__ __forceinline__ void tcp_copy4(uint32_t destination,
					  const void *source)
{
	asm volatile(
		"cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(destination),
		"l"(source));
}
__device__ __forceinline__ void tcp_copy8(uint32_t destination,
					  const void *source)
{
	asm volatile(
		"cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(destination),
		"l"(source));
}
/* `count` consecutive words of shared memory (2 or 4, its alignment) */
template <int count>
__device__ __forceinline__ void tcp_load_words(uint32_t address,
					       uint32_t *words)
{
	static_assert(count == TC_MOE_LANE_WIDE_LOAD ||
			      count == TC_MOE_LANE_NARROW_LOAD,
		      "a load's words");
	if constexpr (count == TC_MOE_LANE_WIDE_LOAD)
		asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
			     : "=r"(words[TCP_X]), "=r"(words[TCP_Y]),
			       "=r"(words[TCP_Z]), "=r"(words[TCP_W])
			     : "r"(address));
	else
		asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
			     : "=r"(words[TCP_X]), "=r"(words[TCP_Y])
			     : "r"(address));
}

/* the thread's index, read again: no constant derived from it before the K loop is held across the loop */
__device__ __forceinline__ int tcp_thread_again()
{
	int thread;
	asm volatile("mov.u32 %0, %%tid.x;" : "=r"(thread));
	return thread;
}

/* a run of `groups` 8-row groups by `warps` warps: its stretches, a lane's loads of one and a stage's bytes */
template <int bits_x2, int groups, int warps> struct tcp_lane_run_shape {
	static constexpr int threads = warps * TC_MOE_WARP,
			     tile_words = TC_MOE_RING_WORDS_A_BITS_X2 * bits_x2;
	static constexpr int pairs = groups <= TCP_LANE_WHOLE_GROUPS ?
					     TC_MOE_LANE_OUTPUT_PAIRS :
					     TCP_LANE_LIVE_PAIRS;
	static constexpr int stretches = TC_MOE_LANE_OUTPUT_PAIRS / pairs;
	static constexpr int span = tc_moe_lane_span(pairs, bits_x2);
	/* a whole tile: the word behind the stretch is its first */
	static constexpr bool whole = span == tile_words;
	static constexpr int load_words = span % TC_MOE_LANE_WIDE_LOAD == 0 ?
						  TC_MOE_LANE_WIDE_LOAD :
						  TC_MOE_LANE_NARROW_LOAD;
	static constexpr int loads = span / load_words;
	static constexpr int vectors =
		groups * TCP_ROW_GROUP * TCP_LANE_PLANES * TCP_LANE_ROW_VECTORS;
	/* a thread's operand vectors a stage */
	static constexpr int copies = (vectors + threads - 1) / threads;
	static constexpr int operand_bytes = vectors * TCP_VECTOR_BYTES;
	static constexpr int word_bytes =
		threads * (span + (whole ? 0 : 1)) * TCP_LANE_WORD_BYTES;
	static constexpr int stage_bytes =
		operand_bytes + (word_bytes + TCP_VECTOR_MASK) /
					TCP_VECTOR_BYTES * TCP_VECTOR_BYTES;
	static constexpr int shared_bytes = TCP_STAGES * stage_bytes;
};

/* The item's K loop and epilogue, a stretch of the lanes' output tiles after another. operand_of(row): the item's
 * row's operand bytes. K inputs, N outputs. */
template <int bits_x2, int groups, int warps, int K, int N,
	  typename operand_type>
__device__ __forceinline__ void tcp_lane_run(const struct tcp_lane_item *slot,
					     uint32_t shared, int rows,
					     operand_type operand_of)
{
	typedef tcp_lane_run_shape<bits_x2, groups, warps> shape;
	constexpr int passes = K / TCP_LANE_PASS, pairs = shape::pairs,
		      span = shape::span;
	constexpr int64_t pass_words = (int64_t)EXL3_TC_LANE_BAND_K_TILES *
				       (N / TC_MOE_TILE) * shape::tile_words;
	static_assert((uint32_t)shape::shared_bytes <=
			      EXL3_TCP_LANE_SHARED_BYTES(groups * TCP_ROW_GROUP,
							 warps, bits_x2),
		      "the launch's shared memory");
	static_assert(K % TCP_LANE_PASS == 0 && passes >= TCP_STAGES - 1 &&
			      N % (warps * TCP_LANE_COLUMNS) == 0,
		      "a product's shape");
	const int tid = threadIdx.x, lane = tid & TC_MOE_LANE_MASK,
		  warp = tid >> TC_MOE_WARP_SHIFT;
	const int quad = lane & TC_MOE_QUAD_MASK,
		  tile = lane >> TC_MOE_COLUMN_SHIFT;
	const int8_t *operand[shape::copies];
	/* whether a copy's row is the item's: the others are never copied, their sums dropped */
	bool operand_live[shape::copies];
#pragma unroll
	for (int copy = 0; copy < shape::copies; copy++) {
		const int vector = tid + copy * shape::threads,
			  plane = vector / TCP_LANE_ROW_VECTORS %
				  TCP_LANE_PLANES;
		const int row =
			vector / (TCP_LANE_ROW_VECTORS * TCP_LANE_PLANES);
		operand_live[copy] = row < rows;
		operand[copy] =
			operand_of(row < rows ? row : 0) + plane * K +
			vector % TCP_LANE_ROW_VECTORS * TCP_VECTOR_BYTES;
	}
	/* unrolled: a stretch's word places are constants, no registers */
#pragma unroll
	for (int stretch = 0; stretch < shape::stretches; stretch++) {
		/* the stretch's words of the lane's tile, chunk by chunk (exl3_tc_lane_stream_word) */
		const auto place_of = [](int place) {
			return place / (int)EXL3_TC_LANE_CHUNK_WORDS *
				       (int)TCP_LANE_CHUNK_STRIDE +
			       place % (int)EXL3_TC_LANE_CHUNK_WORDS;
		};
		const int base = stretch * span,
			  after = (base + span) % shape::tile_words;
		const uint32_t *words_of_pass =
			slot->words +
			warp * (int)(EXL3_TC_LANE_LANES * shape::tile_words) +
			lane * (int)EXL3_TC_LANE_CHUNK_WORDS;
		const auto word_place = [&](int index) {
			return shared + shape::operand_bytes +
			       (index * shape::threads + tid) *
				       shape::load_words * TCP_LANE_WORD_BYTES;
		};
		const uint32_t after_place =
			shared + shape::operand_bytes +
			(shape::threads * span + tid) * TCP_LANE_WORD_BYTES;
		/* a pass's copies into the ring's stage at `stage`, its first input `offset` */
		const auto load = [&](uint32_t stage, int offset) {
#pragma unroll
			for (int copy = 0; copy < shape::copies; copy++)
				if (operand_live[copy])
					tcp_copy16(
						shared +
							(tid +
							 copy * shape::threads) *
								TCP_VECTOR_BYTES +
							stage,
						operand[copy] + offset,
						TCP_VECTOR_BYTES);
#pragma unroll
			for (int index = 0; index < shape::loads; index++) {
				const uint32_t *const from =
					words_of_pass +
					place_of(base +
						 index * shape::load_words);
				if constexpr (shape::load_words ==
					      TC_MOE_LANE_WIDE_LOAD)
					tcp_copy16(word_place(index) + stage,
						   from, TCP_VECTOR_BYTES);
				else
					tcp_copy8(word_place(index) + stage,
						  from);
			}
			if constexpr (!shape::whole)
				tcp_copy4(after_place + stage,
					  words_of_pass + place_of(after));
			words_of_pass += pass_words;
		};
		int sums[pairs][groups][TCP_LANE_PLANES][TC_MOE_MMA_RESULTS];
#pragma unroll
		for (int j = 0; j < pairs; j++)
#pragma unroll
			for (int group = 0; group < groups; group++)
#pragma unroll
				for (int plane = 0; plane < TCP_LANE_PLANES;
				     plane++)
#pragma unroll
					for (int index = 0;
					     index < TC_MOE_MMA_RESULTS;
					     index++)
						sums[j][group][plane][index] =
							0;
#pragma unroll
		for (int ahead = 0; ahead < TCP_STAGES - 1; ahead++) {
			load(ahead * shape::stage_bytes, ahead * TCP_LANE_PASS);
			tcp_commit();
		}
		uint32_t read = 0;
#pragma unroll 1
		for (int pass = 0; pass < passes; pass++) {
			tcp_wait<TCP_STAGES - TC_MOE_RING_OPEN_STAGES>();
			__syncthreads();
			/* the stage behind the one read: the ring's last pass's */
			if (pass + TCP_STAGES - 1 < passes)
				load(read == 0 ? (TCP_STAGES - 1) *
							 shape::stage_bytes :
						 read - shape::stage_bytes,
				     (pass + TCP_STAGES - 1) * TCP_LANE_PASS);
			tcp_commit();
			uint32_t words[span + 1];
#pragma unroll
			for (int index = 0; index < shape::loads; index++)
				tcp_load_words<shape::load_words>(
					word_place(index) + read,
					words + index * shape::load_words);
			if constexpr (shape::whole)
				words[span] = words[0];
			else
				words[span] = tcp_lds32(after_place + read);
			/* lane 4 g + t: row g of each 8-row group, the 16 bytes of its k tile t */
			const uint32_t rows_at =
				shared + read +
				tile * TCP_LANE_PLANES * TCP_LANE_PASS +
				quad * TCP_VECTOR_BYTES;
#pragma unroll
			for (int part = 0; part < pairs / TCP_LANE_LIVE_PAIRS;
			     part++) {
				uint32_t a[TCP_LANE_LIVE_PAIRS]
					  [TC_MOE_LANE_K_HALVES]
					  [TC_MOE_FRAGMENT_WORDS];
#pragma unroll
				for (int j = 0; j < TCP_LANE_LIVE_PAIRS; j++)
#pragma unroll
					for (int f = 0;
					     f < TC_MOE_LANE_K_HALVES; f++) {
						const int step =
							TC_MOE_LANE_PAIR_STEPS *
								(part * TCP_LANE_LIVE_PAIRS +
								 j) +
							TC_MOE_LANE_HALF_STEPS *
								f;
						uint32_t(&own)
							[TC_MOE_FRAGMENT_WORDS] =
								a[j][f];
						own[TC_MOE_A0] =
							tc_moe_lane_value_at<
								bits_x2>(words,
									 step);
						own[TC_MOE_A1] = tc_moe_lane_value_at<
							bits_x2>(
							words,
							step + TC_MOE_LANE_STEP_WORDS);
						own[TC_MOE_A2] =
							tc_moe_lane_value_at<
								bits_x2>(
								words,
								step + 1);
						own[TC_MOE_A3] = tc_moe_lane_value_at<
							bits_x2>(
							words,
							step + TC_MOE_LANE_STEP_WORDS +
								1);
					}
				/* the operand fragments of group g's plane, the next ones loaded ahead of its MMAs */
				constexpr int turns = groups * TCP_LANE_PLANES;
				uint32_t b[TCP_B_BUFFERS][TC_MOE_LANE_WIDE_LOAD];
				tcp_load_words<TC_MOE_LANE_WIDE_LOAD>(rows_at,
								      b[0]);
#pragma unroll
				for (int turn = 0; turn < turns; turn++) {
					const int group = turn /
							  TCP_LANE_PLANES,
						  plane = turn %
							  TCP_LANE_PLANES;
					const int next = turn + 1;
					if (next < turns)
						tcp_load_words<
							TC_MOE_LANE_WIDE_LOAD>(
							rows_at +
								(next / TCP_LANE_PLANES *
									 TCP_ROW_GROUP *
									 TCP_LANE_PLANES +
								 next % TCP_LANE_PLANES) *
									TCP_LANE_PASS,
							b[next % TCP_B_BUFFERS]);
					const uint32_t(
						&own)[TC_MOE_LANE_WIDE_LOAD] =
						b[turn % TCP_B_BUFFERS];
#pragma unroll
					for (int f = 0;
					     f < TC_MOE_LANE_K_HALVES; f++)
#pragma unroll
						for (int j = 0;
						     j < TCP_LANE_LIVE_PAIRS;
						     j++)
							tc_moe_imma_k32(
								a[j][f],
								own[TC_MOE_LANE_K_HALVES *
								    f],
								own[TC_MOE_LANE_K_HALVES *
									    f +
								    1],
								sums[part * TCP_LANE_LIVE_PAIRS +
								     j][group]
								    [plane]);
				}
			}
			read = tcp_next_stage<shape>(read);
		}
		/* the lane's rows 8 g + 2 (lane % 4) (+ 1), its output tile lane / 4 of the warp's */
		const struct tcp_lane_item item = *slot;
		const int thread = tcp_thread_again(),
			  own_quad = thread & TC_MOE_QUAD_MASK;
		const int column =
			item.column +
			(thread >> TC_MOE_COLUMN_SHIFT) * TC_MOE_TILE +
			TC_MOE_LANE_COLUMNS * stretch * pairs;
		static_assert(EXL3_TC_LANE_BLOCK_N_TILES ==
				      TC_MOE_WARP >> TC_MOE_COLUMN_SHIFT,
			      "a warp's output tiles, then the next warp's");
#pragma unroll
		for (int group = 0; group < groups; group++)
#pragma unroll
			for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++) {
				const int row = TCP_ROW_GROUP * group +
						TC_MOE_LANE_COLUMNS * own_quad +
						pair;
				if (row >= item.rows)
					continue;
				const int64_t position = item.first + row;
				const float
					step = item.step[position *
							 item.step_stride],
					residual =
						item.residual[position *
							      item.step_stride];
				float *const out =
					item.out + position * N + column;
#pragma unroll
				for (int j = 0; j < pairs; j++) {
					const float2 scales = __ldg((
						const float2
							*)(item.row_scales +
							   column +
							   TC_MOE_LANE_COLUMNS *
								   j));
					float value[TC_MOE_LANE_COLUMNS];
#pragma unroll
					for (int half = 0;
					     half < TC_MOE_LANE_COLUMNS;
					     half++) {
						const int at =
							half * TC_MOE_LANE_COLUMNS +
							pair;
						const float total = __fadd_rn(
							__fmul_rn(
								(float)sums[j]
									   [group]
									   [0]
									   [at],
								TC_MOE_I8X2_SECOND_FLOAT),
							(float)sums[j][group][1]
								   [at]);
						value[half] = __fmul_rn(
							__fmul_rn(
								__fadd_rn(
									total,
									residual),
								step),
							half == 0 ? scales.x :
								    scales.y);
					}
					*(float2 *)(out +
						    TC_MOE_LANE_COLUMNS * j) =
						make_float2(value[0], value[1]);
				}
			}
		__syncthreads(); /* the next stretch refills the ring */
	}
}

/* One block item of `groups` row groups at most: (part of the route tile, tile, projection, column block), every
 * tile's first part ahead, so that a block without an item is a late one. trellis_of(expert, projection): the
 * matrix's trellis; projections from first_projection. */
template <int bits_x2, int groups, int warps, int K, int N, int projections,
	  int first_projection, typename trellis_type>
__device__ __forceinline__ void
tcp_lane_product(const struct tcp_lane_call &call, trellis_type trellis_of)
{
	constexpr int item_rows = groups * TCP_ROW_GROUP;
	constexpr int columns = N / (warps * (int)TCP_LANE_COLUMNS),
		      tile_items = projections * columns;
	extern __shared__ __align__(
		TCP_VECTOR_BYTES) unsigned char tcp_lane_ring[];
	__shared__ struct tcp_lane_item slot;
	const int64_t part_items =
		(call.end_tile - call.first_tile) * tile_items;
	if (part_items == 0 ||
	    blockIdx.x >=
		    part_items * ((TCP_TILE_ROWS + item_rows - 1) / item_rows))
		return;
	const int skipped = (int)(blockIdx.x / part_items) * item_rows;
	const int item = (int)(blockIdx.x % part_items),
		  rest = item % tile_items;
	const int4 tile = ((
		const int4 *)(call.table +
			      tcp_tiles_offset(call.pairs)))[call.first_tile +
							     item / tile_items];
	if (tile.z <= skipped)
		return;
	const int rows = min(item_rows, tile.z - skipped),
		  first = tile.y + skipped;
	const int projection = rest / columns, block = rest % columns;
	if (threadIdx.x == 0) {
		const unsigned char *const trellis =
			trellis_of(tile.x, first_projection + projection);
		slot = tcp_lane_item{
			(const uint32_t *)trellis +
				(int64_t)block * warps * EXL3_TC_LANE_LANES *
					(TC_MOE_RING_WORDS_A_BITS_X2 * bits_x2),
			tc_moe_fitq_row_scales(trellis, K, N, bits_x2),
			call.step,
			call.residual,
			call.out + projection * call.out_projection,
			call.step_stride,
			first,
			rows,
			block * warps * (int)TCP_LANE_COLUMNS
		};
	}
	__syncthreads();
	const auto operand_of = [&](int row) {
		const int position = first + row;
		return call.operand +
		       (call.shared_rows ?
				call.table[TCP_TABLE_COUNTS + position] /
					EXL3_TC_MOE_ROUTES_PER_ROW :
				position) *
			       call.operand_bytes;
	};
	const uint32_t shared =
		(uint32_t)__cvta_generic_to_shared(tcp_lane_ring);
	const int row_groups = (rows + TCP_ROW_GROUP_MASK) >>
			       TCP_ROW_GROUP_SHIFT;
	static_assert(groups >= TCP_THREE_GROUPS &&
			      groups <= TCP_LANE_MOST_GROUPS,
		      "an item's row groups");
	if (row_groups == TCP_ONE_GROUP)
		tcp_lane_run<bits_x2, TCP_ONE_GROUP, warps, K, N>(
			&slot, shared, rows, operand_of);
	else if (row_groups == TCP_TWO_GROUPS)
		tcp_lane_run<bits_x2, TCP_TWO_GROUPS, warps, K, N>(
			&slot, shared, rows, operand_of);
	else if (row_groups == TCP_THREE_GROUPS)
		tcp_lane_run<bits_x2, TCP_THREE_GROUPS, warps, K, N>(
			&slot, shared, rows, operand_of);
	else if constexpr (groups == TCP_LANE_MOST_GROUPS)
		tcp_lane_run<bits_x2, TCP_FOUR_GROUPS, warps, K, N>(
			&slot, shared, rows, operand_of);
}

#endif /* KERNEL_EXL3_TCP_LANES_CUH */
