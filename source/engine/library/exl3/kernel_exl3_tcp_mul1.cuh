/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_exl3_tcp_mul1.cuh: the prefill call's expert products of a mul1 map on INT8 operands (exl3_tc_entries.form
 * EXL3_TC_FORM_I8X2, --exl3_prefill_form=1). A weight's integer h, the byte sum of its state's hash (0 to 1,020), is
 * rounded to one byte, u = (h + 2) / 4: the FP16 weight is about 4 x its scale x (u - TCP_MUL1_CENTRE), within 0.8 % of
 * the weights' own spread. An operand is the two planes of the I8X2 forms, a scale a row: q = rint(127 v / peak), then
 * q2 = rint(254 (127 v / peak - q)). The products are m16n8k32 u8 x s8 MMAs over two k16 trellis tiles; each plane's
 * s32 sums run over every input, exact, so no item size changes a bit; an output is ((254 S + S2) + residual) x step,
 * the residual the centre's part of the row's sum. Trellis, route tiles, column blocks and the ring of stages are the
 * FP16 products' (kernel_exl3_tcp.cuh).
 * An operand row: 128 bytes a K chunk of 64, its quads' 16 bytes in turn: at (4 s + t) x 16 lane quad t of k32 step s:
 * its eight bytes q (inputs 32 s + 2 t + 0, 1, 8 and 9, then the same 16 on), then its eight bytes q2: an MMA lane's
 * B words of both planes in one load.
 */
#ifndef KERNEL_EXL3_TCP_MUL1_CUH
#define KERNEL_EXL3_TCP_MUL1_CUH

#include "kernel_exl3_tcp.cuh"
#include "kernel_exl3_tcp_lanes.cuh"

#define TCP_MUL1_BLOCKS 2 /* blocks a multiprocessor */
#define TCP_MUL1_ROW_BYTES 128 /* an operand row's bytes a K chunk */
#define TCP_MUL1_STEPS 2 /* k32 steps a K chunk */
#define TCP_MUL1_STEP_TILES 2 /* k16 trellis tiles a k32 step */
/* h's byte sum times 64, plus 2 times 64: (h + 2) / 4 is the sum's second byte; two weights a word */
#define TCP_MUL1_CODE_ONES 0x40404040u
#define TCP_MUL1_CODE_ROUND 128u
#define TCP_MUL1_CODE_NEXT 65536u
#define TCP_MUL1_CODE_BYTES \
	0x7531 /* __byte_perm: the second bytes of two words' halves */
#define TCP_MUL1_MOST_GROUPS (TCP_TILE_ROWS / TCP_ROW_GROUP)

/* ---- the weights ---- */
/* two weights' codes u, in bytes 1 and 3 */
__device__ __forceinline__ uint32_t tcp_mul1_code_pair(uint32_t first,
						       uint32_t second)
{
	const uint32_t later = __dp4a(second * TC_MOE_MUL1_MULTIPLIER,
				      TCP_MUL1_CODE_ONES, TCP_MUL1_CODE_ROUND);
	return __dp4a(first * TC_MOE_MUL1_MULTIPLIER, TCP_MUL1_CODE_ONES,
		      later * TCP_MUL1_CODE_NEXT + TCP_MUL1_CODE_ROUND);
}
/* a lane's eight codes of a k16 tile: output g's four (inputs 2 t, 2 t + 1, 2 t + 8, 2 t + 9), then output g + 8's:
 * tc_moe_fragment's states, position after position */
template <int bits_x2>
__device__ __forceinline__ void
tcp_mul1_codes(const uint32_t (&words)[tc_moe_ring<bits_x2>::load_words],
	       int shift, uint32_t *codes)
{
	typedef tc_moe_ring<bits_x2> ring;
	uint32_t window[ring::window_words];
#pragma unroll
	for (int index = 0; index < ring::window_words; index++) {
		const uint32_t next =
			index + 1 < ring::load_words ? words[index + 1] : 0u;
		window[index] = __funnelshift_l(next, words[index], shift);
	}
	uint32_t state[TC_MOE_LANE_STATES];
	state[TC_MOE_A0_FIRST] = tc_moe_state<ring::relative(TC_MOE_A0_FIRST),
					      ring::window_words>(window);
	state[TC_MOE_A0_SECOND] = tc_moe_state<ring::relative(TC_MOE_A0_SECOND),
					       ring::window_words>(window);
	state[TC_MOE_A2_FIRST] = tc_moe_state<ring::relative(TC_MOE_A2_FIRST),
					      ring::window_words>(window);
	state[TC_MOE_A2_SECOND] = tc_moe_state<ring::relative(TC_MOE_A2_SECOND),
					       ring::window_words>(window);
	state[TC_MOE_A1_FIRST] = tc_moe_state<ring::relative(TC_MOE_A1_FIRST),
					      ring::window_words>(window);
	state[TC_MOE_A1_SECOND] = tc_moe_state<ring::relative(TC_MOE_A1_SECOND),
					       ring::window_words>(window);
	state[TC_MOE_A3_FIRST] = tc_moe_state<ring::relative(TC_MOE_A3_FIRST),
					      ring::window_words>(window);
	state[TC_MOE_A3_SECOND] = tc_moe_state<ring::relative(TC_MOE_A3_SECOND),
					       ring::window_words>(window);
	codes[0] = __byte_perm(tcp_mul1_code_pair(state[TC_MOE_A0_FIRST],
						  state[TC_MOE_A0_SECOND]),
			       tcp_mul1_code_pair(state[TC_MOE_A2_FIRST],
						  state[TC_MOE_A2_SECOND]),
			       TCP_MUL1_CODE_BYTES);
	codes[1] = __byte_perm(tcp_mul1_code_pair(state[TC_MOE_A1_FIRST],
						  state[TC_MOE_A1_SECOND]),
			       tcp_mul1_code_pair(state[TC_MOE_A3_FIRST],
						  state[TC_MOE_A3_SECOND]),
			       TCP_MUL1_CODE_BYTES);
}

/* ---- the products ---- */
/* K inputs, N outputs. A tile a warp sums a route tile's eight 8-row groups in one pass; two tiles a warp at most
 * TCP_PASS_GROUPS, so a tile of more rows runs as two passes (no register spill) */
template <int K, int N, int projections, int first_projection,
	  int tiles_per_warp, int bits_x2>
struct tcp_mul1_shape {
	static constexpr int k = K, n = N, projection_count = projections,
			     first = first_projection, tpw = tiles_per_warp,
			     bits = bits_x2;
	static constexpr int pass_groups =
		tiles_per_warp == 1 ? TCP_MUL1_MOST_GROUPS : TCP_PASS_GROUPS;
	static constexpr int tile_bytes = TCP_TILE_BYTES_A_BITS_X2 * bits_x2;
	static constexpr int block_tiles = TCP_GEMM_WARPS * tiles_per_warp;
	static constexpr int chunks = K / TCP_K_CHUNK,
			     tiles_n = N / TC_MOE_TILE,
			     column_blocks = tiles_n / block_tiles;
	/* a position's operand bytes: its projections' rows, or the down row in its gate result's place */
	static constexpr int64_t row_bytes =
		first_projection == TCP_DOWN_PROJECTION ?
			(int64_t)K * (int64_t)sizeof(float) :
			(int64_t)K * TCP_MUL1_PLANES * projections;
	static constexpr int64_t weight_chunk =
		(int64_t)TCP_K_STEPS * tiles_n * tile_bytes;
	static constexpr uint32_t stage_weights =
		TCP_TILE_ROWS * TCP_MUL1_ROW_BYTES;
	static constexpr uint32_t stage_bytes =
		stage_weights + TCP_K_STEPS * block_tiles * tile_bytes;
	static_assert(K % TCP_K_CHUNK == 0 && chunks >= TCP_STAGES - 1 &&
			      N % (TC_MOE_TILE * block_tiles) == 0,
		      "an INT8 product's shape");
};

/* The K loop and epilogue of `groups` 8-row groups from group first_group. `load` issues the next chunk's copies. */
template <int groups, int first_group, typename shape, typename load_type>
__device__ __forceinline__ void
tcp_mul1_run(const struct tcp_gemm &p, uint32_t shared, load_type &load,
	     int rows, int first, int first_column, int projection)
{
	constexpr int tpw = shape::tpw;
	typedef tc_moe_ring<shape::bits> ring;
	const int lane = threadIdx.x & TC_MOE_LANE_MASK,
		  warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
	const int quad = lane & TC_MOE_QUAD_MASK,
		  row_of_group = lane >> TC_MOE_COLUMN_SHIFT;
	int sums[tpw][groups][TCP_MUL1_PLANES][TC_MOE_MMA_RESULTS];
#pragma unroll
	for (int j = 0; j < tpw; j++)
#pragma unroll
		for (int group = 0; group < groups; group++)
#pragma unroll
			for (int plane = 0; plane < TCP_MUL1_PLANES; plane++)
#pragma unroll
				for (int index = 0; index < TC_MOE_MMA_RESULTS;
				     index++)
					sums[j][group][plane][index] = 0;
	uint32_t word_at[ring::load_words];
	int shift;
	{
		const tc_moe_window<shape::bits> window(lane);
		shift = window.shift;
#pragma unroll
		for (int index = 0; index < ring::load_words; index++)
			word_at[index] = shared + shape::stage_weights +
					 tpw * warp * shape::tile_bytes +
					 TC_MOE_WORD_BYTES * window.word[index];
	}
	const uint32_t rows_at =
		shared + (first_group * TCP_ROW_GROUP + row_of_group) *
				 TCP_MUL1_ROW_BYTES;
#pragma unroll
	for (int stage = 0; stage < TCP_STAGES - 1; stage++) {
		load();
		tcp_commit();
	}
	uint32_t read = 0;
	for (int chunk = 0; chunk < shape::chunks; chunk++) {
		tcp_wait<TCP_STAGES - TC_MOE_RING_OPEN_STAGES>();
		__syncthreads();
		if (chunk + TCP_STAGES - 1 < shape::chunks)
			load();
		tcp_commit();
#pragma unroll 1
		for (int step = 0; step < TCP_MUL1_STEPS; step++) {
			uint32_t a[tpw][TC_MOE_FRAGMENT_WORDS];
#pragma unroll
			for (int j = 0; j < tpw; j++)
#pragma unroll
				for (int half = 0; half < TCP_MUL1_STEP_TILES;
				     half++) {
					const uint32_t tile =
						read +
						(TCP_MUL1_STEP_TILES * step +
						 half) * (shape::block_tiles *
							  shape::tile_bytes) +
						j * shape::tile_bytes;
					uint32_t words[ring::load_words];
#pragma unroll
					for (int index = 0;
					     index < ring::load_words; index++)
						words[index] = tcp_lds32(
							word_at[index] + tile);
					tcp_mul1_codes<shape::bits>(
						words, shift,
						&a[j]
						  [TCP_MUL1_STEP_TILES * half]);
				}
			const uint32_t from =
				rows_at + read +
				(((TCP_MUL1_STEP_QUADS * step + quad) ^
				  row_of_group) *
				 TCP_VECTOR_BYTES);
			uint32_t b[TCP_B_BUFFERS][TCP_VECTOR_WORDS];
			tcp_load_words<TCP_VECTOR_WORDS>(from, b[0]);
#pragma unroll
			for (int group = 0; group < groups; group++) {
				if (group + 1 < groups)
					tcp_load_words<TCP_VECTOR_WORDS>(
						from + (group + 1) *
								TCP_ROW_GROUP *
								TCP_MUL1_ROW_BYTES,
						b[(group + 1) % TCP_B_BUFFERS]);
				const uint32_t (&rows_b)[TCP_VECTOR_WORDS] =
					b[group % TCP_B_BUFFERS];
#pragma unroll
				for (int j = 0; j < tpw; j++) {
					tc_moe_imma_k32(a[j], rows_b[TCP_X],
							rows_b[TCP_Y],
							sums[j][group][0]);
					tc_moe_imma_k32(a[j], rows_b[TCP_Z],
							rows_b[TCP_W],
							sums[j][group][1]);
				}
			}
		}
		read = tcp_next_stage<shape>(read);
	}
#pragma unroll
	for (int j = 0; j < tpw; j++) {
		const int column = first_column +
				   (tpw * warp + j) * TC_MOE_TILE +
				   row_of_group;
#pragma unroll
		for (int group = 0; group < groups; group++)
#pragma unroll
			for (int pair = 0; pair < TC_MOE_LANE_COLUMNS; pair++) {
				const int row =
					TCP_ROW_GROUP * (first_group + group) +
					TC_MOE_LANE_COLUMNS * quad + pair;
				if (row >= rows)
					continue;
				const int64_t position = first + row;
				const int64_t of =
					position * shape::projection_count +
					projection;
				const float step = p.unscale[of],
					    residual = p.residual[of];
				float *const out =
					p.out + projection * p.out_projection +
					position * shape::n + column;
#pragma unroll
				for (int half = 0; half < TC_MOE_OUTPUT_HALVES;
				     half++) {
					const int at =
						TC_MOE_LANE_COLUMNS * half +
						pair;
					const float total = __fadd_rn(
						__fmul_rn(
							(float)sums[j][group][0]
								   [at],
							TC_MOE_I8X2_SECOND_FLOAT),
						(float)sums[j][group][1][at]);
					out[TC_MOE_HALF_OUTPUTS * half] =
						__fmul_rn(__fadd_rn(total,
								    residual),
							  step);
				}
			}
	}
}

/* One block item (route tile, projection, column block): tcp_gemm_item's items over trellis_of's matrices */
template <typename shape, typename trellis_type>
__device__ __forceinline__ void tcp_mul1_item(const struct tcp_gemm &p,
					      trellis_type trellis_of)
{
	extern __shared__ __align__(
		TCP_VECTOR_BYTES) unsigned char tcp_mul1_shared[];
	constexpr int tile_items =
		shape::projection_count * shape::column_blocks;
	const int64_t item = blockIdx.x;
	if (item >= (p.end_tile - p.first_tile) * tile_items)
		return;
	const uint32_t shared =
		(uint32_t)__cvta_generic_to_shared(tcp_mul1_shared);
	const int4 tile =
		((const int4 *)(p.table +
				tcp_tiles_offset(p.pairs)))[p.first_tile +
							    item / tile_items];
	const int rest = (int)(item % tile_items),
		  projection = rest / shape::column_blocks,
		  column_block = rest % shape::column_blocks;
	const int rows = tile.z, tid = threadIdx.x;
	const unsigned char *const trellis =
		trellis_of(tile.x, shape::first + projection);
	/* a stage's copies: operand vector tid % 8 of rows r0 and r0 + 32 (its place xor the row in its group), the
	 * block's trellis vectors tid + 256 j; rows past the tile inside its 8-row groups are zeros */
	const int r0 = tid >> TCP_ROW_VECTOR_SHIFT, r1 = r0 + TCP_COPY_ROWS,
		  piece = tid & TCP_ROW_VECTOR_MASK;
	const int padded_rows = (rows + TCP_ROW_GROUP_MASK) &
				~TCP_ROW_GROUP_MASK;
	const bool live0 = r0 < padded_rows, live1 = r1 < padded_rows;
	const int size0 = r0 < rows ? TCP_VECTOR_BYTES : 0,
		  size1 = r1 < rows ? TCP_VECTOR_BYTES : 0;
	const unsigned char *const operand =
		(const unsigned char *)p.operand +
		(int64_t)tile.y * shape::row_bytes +
		(int64_t)projection * TCP_MUL1_PLANES * shape::k +
		piece * TCP_VECTOR_BYTES;
	const unsigned char *const row0 =
		operand + (r0 < rows ? r0 : 0) * shape::row_bytes;
	const unsigned char *const row1 =
		operand + (r1 < rows ? r1 : 0) * shape::row_bytes;
	const uint32_t row_at =
		shared + r0 * TCP_MUL1_ROW_BYTES +
		(piece ^ (r0 & TCP_ROW_GROUP_MASK)) * TCP_VECTOR_BYTES;
	constexpr int step_vectors =
		shape::block_tiles * shape::tile_bytes / TCP_VECTOR_BYTES;
	constexpr int weight_vectors = TCP_K_STEPS * step_vectors;
	constexpr int weight_copies =
		(weight_vectors + TCP_GEMM_THREADS - 1) / TCP_GEMM_THREADS;
	const bool last_live = tid + (weight_copies - 1) * TCP_GEMM_THREADS <
			       weight_vectors;
	const unsigned char *weights[weight_copies];
#pragma unroll
	for (int copy = 0; copy < weight_copies; copy++) {
		const int vector = copy + 1 < weight_copies || last_live ?
					   tid + copy * TCP_GEMM_THREADS :
					   tid;
		weights[copy] =
			trellis +
			((int64_t)(vector / step_vectors) * shape::tiles_n +
			 (int64_t)column_block * shape::block_tiles) *
				shape::tile_bytes +
			(vector % step_vectors) * TCP_VECTOR_BYTES;
	}
	const uint32_t weight_at =
		shared + shape::stage_weights + tid * TCP_VECTOR_BYTES;
	uint32_t stage = 0;
	int64_t loaded = 0; /* chunks */
	auto load = [&]() {
		if (live0)
			tcp_copy16(row_at + stage,
				   row0 + loaded * TCP_MUL1_ROW_BYTES, size0);
		if (live1)
			tcp_copy16(row_at + stage +
					   TCP_COPY_ROWS * TCP_MUL1_ROW_BYTES,
				   row1 + loaded * TCP_MUL1_ROW_BYTES, size1);
#pragma unroll
		for (int copy = 0; copy < weight_copies; copy++)
			if (copy + 1 < weight_copies || last_live)
				tcp_copy16(weight_at +
						   copy * TCP_GEMM_THREADS *
							   TCP_VECTOR_BYTES +
						   stage,
					   weights[copy] +
						   loaded * shape::weight_chunk,
					   TCP_VECTOR_BYTES);
		loaded++;
		stage = tcp_next_stage<shape>(stage);
	};
	const int groups = (rows + TCP_ROW_GROUP_MASK) >> TCP_ROW_GROUP_SHIFT,
		  first_column =
			  column_block * shape::block_tiles * TC_MOE_TILE;
	/* a second pass restarts the ring from the tile's first chunk */
	auto rewind = [&]() {
		tcp_wait<0>();
		__syncthreads();
		loaded = 0;
		stage = 0;
	};
	switch (groups) {
#define TCP_GROUPS(count)                                                    \
	case count:                                                          \
		if constexpr (shape::pass_groups >= (count))                 \
			tcp_mul1_run<count, 0, shape>(p, shared, load, rows, \
						      tile.y, first_column,  \
						      projection);           \
		else {                                                       \
			tcp_mul1_run<shape::pass_groups, 0, shape>(          \
				p, shared, load, rows, tile.y, first_column, \
				projection);                                 \
			rewind();                                            \
			tcp_mul1_run<(count) - shape::pass_groups,           \
				     shape::pass_groups, shape>(             \
				p, shared, load, rows, tile.y, first_column, \
				projection);                                 \
		}                                                            \
		break;
		TCP_GROUPS(TCP_ONE_GROUP)
		TCP_GROUPS(TCP_TWO_GROUPS)
		TCP_GROUPS(TCP_THREE_GROUPS)
		TCP_GROUPS(TCP_FOUR_GROUPS)
		TCP_GROUPS(TCP_FIVE_GROUPS)
		TCP_GROUPS(TCP_SIX_GROUPS)
		TCP_GROUPS(TCP_SEVEN_GROUPS)
		TCP_GROUPS(TCP_EIGHT_GROUPS)
#undef TCP_GROUPS
	default:
		break;
	}
}

#endif
