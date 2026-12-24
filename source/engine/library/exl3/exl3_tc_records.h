/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* exl3_tc_records.h: the routed experts of one EXL3 layer on the tensor cores, from the router's job table, one TP
 * rank's intermediate slice: the native rewrite of GNmac's MoE (Morrowmake's `moe_out_v2_try`, Curtis's tc-moe shape,
 * GNmac's kernel_exl3_tc_moe.cuh), selected by --exl3_tc_moe (GNmac numerics, default off). Every result
 * is the original's arithmetic: m16n8k16 FP16 MMAs on exactly decoded weights against a hi/lo FP16 split of the
 * scaled activations, FP64 input, activation and combine transforms, fixed order, a row never depending on another
 * (the experimental INT8 forms: INT8 activations, enum exl3_tc_form). A model's module (sm_80 only). Five
 * launches a layer (exl3_tc.c): operands (block 0 counts the jobs and lays out each pair's down transform and weight),
 * gate/up products, activation, down products, combine. */
#ifndef EXL3_TC_RECORDS_H
#define EXL3_TC_RECORDS_H
#include <stdint.h>

/* the kernels: a model's build of kernel_exl3_tc_moe.cuh, the module its geometry names (exl3_tc.h), whose numbers
 * (the hidden width, routes a row, routed pairs of one call) the geometry holds */
#define EXL3_TC_LAUNCHES 5u
#define EXL3_TC_COMBINE_LAUNCH \
	4u /* the last; a call before an EXL3_TC_KEEP_PAIRS one puts the ones before it */
/* exl3_tc_record.pass of a call (0 else): its operands keep the workspace's pair table that a call before it of the
 * same rows and intermediate filled, without that call's combine (a mixed-width layer's expert groups: the first
 * group's launches before the combine, then the second's at its widths, whose one combine sums every route of both
 * in slot order, an ungrouped call's arithmetic); the operands' _k entries, the others' code unchanged */
#define EXL3_TC_KEEP_PAIRS 1u
#define EXL3_TC_MOST_ROWS \
	64u /* the engine's calls: decode-sized steps (GNmac: 1-64 rows) */
#define EXL3_TC_LONG_PAIRS \
	160u /* from here: long gate/up slices, one down slice */
#define EXL3_TC_GATE_UP_SLICES 16u /* short; the long path's 8 fit its space */
#define EXL3_TC_DOWN_SLICES 2u
#define EXL3_TC_JOB_ROWS 8u /* rows of one job (LINEAR_MAXIMUM_ROWS) */
#define EXL3_TC_OPERAND_THREADS 640u
/* exl3_tc_entries.shared_gate_up_rows (exl3_tc.h; --fitq_shared_operand_rows=2): a call of at most
 * EXL3_TC_SPREAD_MOST_ROWS rows its shared operand rows each over EXL3_TC_SPREAD_PARTS CTAs of EXL3_TC_SPREAD_THREADS
 * (a warp an H128 block), the same bytes; CMP 170HX (12 Dec 2026): -1.8 us a call at 1 row, -1.3 % at 2-8 rows, -0.2 %
 * at 12-16, +0.1 % at 24-64 (the row blocks alone already fill the card), hence 16 */
#define EXL3_TC_SHARED_ROWS_SPREAD 2u
#define EXL3_TC_SPREAD_PARTS 8u
#define EXL3_TC_SPREAD_THREADS 160u
#define EXL3_TC_SPREAD_MOST_ROWS 16u
/* research (31/32, 13 Dec 2026): the bytes of the next kernel's weights one prefetch block of the spread operands or
 * the activation puts in L2 (kernel_exl3_tc_moe.cuh tc_prefetch_weights; exl3_tc.c counts the blocks from a budget) */
#define EXL3_TC_PREFETCH_BLOCK_BYTES 65536u
#define EXL3_TC_PRODUCT_THREADS 256u
#define EXL3_TC_PRODUCT_BLOCKS \
	148u /* CMP 170HX: 74 multiprocessors x 2 resident product blocks */
#define EXL3_TC_FITQ_PRODUCT_BLOCKS \
	74u /* FITQ's FP16 products and I8X2 lane tiles: one resident block a multiprocessor (kernel_exl3_tc_moe.cuh) */
#define EXL3_TC_COMBINE_THREADS \
	192u /* a warp a route: a task a block (the _w entries) or a lane group a task */
#define EXL3_TC_COMBINE_TASKS \
	4u /* (row, H128 block) tasks a combine block: a warp's lane groups (kernel_exl3_tc_moe.cuh) */
#define EXL3_TC_HALVES_WARPS \
	2u /* research P8: an H128 block's warps in the activations' _h entries */
#define EXL3_TC_MOST_BLOCKS 65535u
#define EXL3_TC_ACTIVATE_GRID \
	592u /* activation blocks: one wave (74 x 8); they loop */
#define EXL3_TC_STASH_BYTES \
	4096u /* a paired item's first-slice sums: 8 tiles x 8 values x 16 lanes, FP32 */

/* One call. Matrices (the jobs' offsets) are EXL3: trellis [input/16][output/16][8 bits_x2] uint16, then FP16
 * suh[input], svh[output] (FITQ's: suh_last); gate and up hidden x intermediate, down intermediate x hidden, each
 * 16-byte aligned. */
struct exl3_tc_record {
	uint64_t jobs_offset; /* read: struct expert_job_record [job_capacity], ascending experts, empty ones last */
	uint64_t hidden_offset; /* read: bfloat16 [row_count][hidden] */
	uint64_t workspace_offset; /* scratch: exl3_tc_workspace_bytes(pair_count, intermediate, hidden), 256-aligned */
	uint64_t output_offset; /* written: float32 [row_count][hidden], each row's route-weighted expert sum */
	uint32_t row_count;
	uint32_t job_capacity;
	uint32_t intermediate;     /* 640 or 512 */
	uint32_t bits_x2;          /* 6 (K3) or 4 (K2) */
	float activation_limit;    /* the SwiGLU limit; 0: none */
	uint32_t pass; /* products: 0 gate and up, 1 down; operands: 0 or EXL3_TC_KEEP_PAIRS; others 0 */
	uint32_t rotation; /* 0, or the instance's mixed widths at its wide slice (its EXL3_TC_MOE_WIDTH_OF) */
	/* 0: the combine writes each row's sum FP32 at output_offset; 1: it adds the sum to the shared expert's
	 * bfloat16 rows at shared_offset ([row_count][hidden], read and written in place) and rounds to bfloat16 (the
	 * BF16 ring's input; tp2_join's BFLOAT16_SUM_TO_BFLOAT16 arithmetic: the bits of the FP32 sums and that
	 * join) */
	uint32_t shared_sum;
	uint64_t shared_offset;
	/* 0: each routed gate and up matrix holds its suh. Else (FITQ) the layer's one, FP16 [hidden]: those matrices
	 * are stored without theirs (exl3_storage.h EXL3_INPUT_SCALES_LEFT_OUT). The same values read, the same bits */
	uint64_t gate_up_suh_offset;
	/* the call's codebook's (the prepare sets it): 1, FITQ's matrices as a card holds them: trellis, row
	 * scales, svh, suh (EXL3_INPUT_SCALES_LAST); else 0 */
	uint32_t suh_last;
	uint32_t reserved_zero;
};
/* A call's codebook and B operand form choose its entries, outside the records (exl3_tc.h struct exl3_tc_entries). */

/* The products' B operand (exl3_tc_entries.form): the original's FP16 hi/lo, or an experimental INT8 form of the A4NX
 * codebook's base forms (no rotation, not paired; no knob or axis names one yet). An INT8 form's operand rows hold,
 * in the hi/lo rows' place and lane order, signed bytes: q = rint(v x 127 / peak) of each value v over its scale
 * group's (gate/up) or row's (down) peak, at most 127 in magnitude, and the 2^-e slot its step (peak / 127 a plane).
 * Its products are m16n8k16 u8 x s8 MMAs of the A4NX values plus 15 (s32 sums over a K slice, exact), less 15 times
 * the slice's sum of q, then times the step and EXL3_A4NX_SCALE. */
enum exl3_tc_form {
	EXL3_TC_FORM_F16 = 0,
	/* two planes, the hi and lo rows' places: q and q2 = rint(254 (v x 127 / peak - q)); the step peak / 127 / 254,
	 * the sums 254 S + S2 */
	EXL3_TC_FORM_I8X2 = 1,
	/* one plane in the hi row's place, 8 rows a B tile (one MMA where the hi/lo forms take two); the step
	 * peak / 127 */
	EXL3_TC_FORM_I8 = 2,
	/* I8's operands; the products two MMAs a tile of the hashes' bytes (16 hi + lo) and high nibbles (16 hi) as
	 * they are, less decode work: I8's sums exactly, bit for bit */
	EXL3_TC_FORM_I8_SPLIT = 3,
	EXL3_TC_FORMS = 4
};

/* FITQ's I8X2 products' k order (exl3_tc_entries.k_order; the operand rows the same): the fragment order, each lane's
 * four A bytes the B bytes' inputs 2 t, 2 t + 1, 2 t + 8, 2 t + 9, from four decoded steps of which it keeps two bytes
 * each; or the natural order, a lane's inputs 4 t to 4 t + 3, one step's four bytes a register (two steps a lane,
 * none decoded twice), its B bytes permuted to match; or lane tiles, each lane one whole tile of a 4-step pass loaded
 * straight to registers (its 64 steps decoded once, m16n8k32 MMAs, no ring, kernel_exl3_tc.cuh); or the lane stream,
 * lane tiles over the trellis words repacked as exl3_tc_lane_stream_word places them (a warp's loads 512 contiguous
 * bytes). The s32 sums are exact: the same bits. */
enum exl3_tc_k_order {
	EXL3_TC_FRAGMENT_ORDER = 0,
	EXL3_TC_NATURAL_ORDER = 1,
	EXL3_TC_LANE_TILES = 2,
	EXL3_TC_LANE_STREAM = 3,
	EXL3_TC_K_ORDERS = 4
};

/* The layout functions serve the host's preparation and the kernels alike. */
#ifdef __CUDACC__
#define EXL3_TC_LAYOUT __host__ __device__
#else
#define EXL3_TC_LAYOUT
#endif

/* The lane stream's trellis words (EXL3_TC_LANE_STREAM): a matrix's tiles [k tiles][n tiles] in blocks of a lane pass,
 * 4 k tiles by 8 n tiles, each block 32 lanes' tiles (lane 4 g + t: n tile g, k tile t of the block) as chunks of 4
 * words, chunk c of every lane in turn (a warp's 16-byte loads of one chunk: 512 contiguous bytes). A lane's tile is
 * its words rotated by one, the last first: chunk 0 holds the word before word 0 (its trellis wraps), then words 0 to
 * 2. The blocks of 4 k tiles fill the band of those k tiles' rows, n blocks in order, so the repacking is in place a
 * band at a time. */
#define EXL3_TC_LANE_BAND_K_TILES 4u /* a block's k tiles: a lane pass's */
#define EXL3_TC_LANE_BLOCK_N_TILES 8u /* a block's n tiles: a column group's */
#define EXL3_TC_LANE_CHUNK_WORDS 4u /* a lane's 16-byte load */
#define EXL3_TC_LANE_LANES 32u
/* the stream's word index in the matrix's trellis words of word `word` of tile (k, n), tiles_n n tiles of tile_words
 * words */
EXL3_TC_LAYOUT static inline uint64_t
exl3_tc_lane_stream_word(uint64_t k, uint64_t n, uint32_t word,
			 uint64_t tiles_n, uint32_t tile_words)
{
	const uint64_t lane =
		n % EXL3_TC_LANE_BLOCK_N_TILES * EXL3_TC_LANE_BAND_K_TILES +
		k % EXL3_TC_LANE_BAND_K_TILES;
	const uint64_t place = (word + 1u) % tile_words;
	return (k / EXL3_TC_LANE_BAND_K_TILES * tiles_n *
			EXL3_TC_LANE_BAND_K_TILES +
		n / EXL3_TC_LANE_BLOCK_N_TILES * EXL3_TC_LANE_LANES) *
		       tile_words +
	       (place / EXL3_TC_LANE_CHUNK_WORDS * EXL3_TC_LANE_LANES + lane) *
		       EXL3_TC_LANE_CHUNK_WORDS +
	       place % EXL3_TC_LANE_CHUNK_WORDS;
}
/* The repacking to the lane stream (exl3_tc_lane_stream_prepare): one launch a layer's matrices of one shape, a block
 * a band (its words in shared memory, then written back in place), from the natural order to
 * exl3_tc_lane_stream_word's; once a matrix: a second pass scrambles it. */
#define EXL3_TC_STREAM_THREADS 256u
#define EXL3_TC_STREAM_BAND_ROWS \
	64u /* a band's inputs: EXL3_TC_LANE_BAND_K_TILES k16 tiles */
struct exl3_tc_stream_record {
	uint64_t expert_offsets_offset; /* read: uint64 [experts][3]; the matrices' trellis words rewritten */
	uint32_t first_projection; /* 0: gate and up (hidden x intermediate); 2: down (intermediate x hidden) */
	uint32_t projections; /* gate and up 2, down 1 */
	uint32_t intermediate;
	uint32_t bits_x2; /* the projections' width */
	uint32_t expert_count; /* the table's first experts, each its own matrices (1 to the geometry's experts) */
};

/* The workspace of pair_count = row_count x routes a row pairs at a hidden width: FP32 gate, up and down slice
 * partials; the FP16 hi/lo gate/up and down operands; their 2^-e; the job count; per pair its down svh offset and route
 * weight. Offsets in bytes. */
#define EXL3_TC_PART_ALIGNMENT 256u
#define EXL3_TC_PROJECTIONS 2u /* gate and up */
#define EXL3_TC_HALVES 2u /* an FP16 operand's hi and lo */
#define EXL3_TC_HALF_BYTES 2u /* an FP16 value's */
#define EXL3_TC_BF16_BYTES 2u /* a bfloat16 value's */
#define EXL3_TC_WORD_BYTES 4u /* an FP32 value's or an int32's */
#define EXL3_TC_COUNT_BYTES 16u /* the job count's part */
EXL3_TC_LAYOUT static inline uint64_t exl3_tc_aligned(uint64_t bytes)
{
	return (bytes + EXL3_TC_PART_ALIGNMENT - 1u) / EXL3_TC_PART_ALIGNMENT *
	       EXL3_TC_PART_ALIGNMENT;
}
enum exl3_tc_part {
	EXL3_TC_GATE,
	EXL3_TC_UP,
	EXL3_TC_DOWN,
	EXL3_TC_GATE_UP_HALVES,
	EXL3_TC_DOWN_HALVES,
	EXL3_TC_GATE_UP_UNSCALE,
	EXL3_TC_DOWN_UNSCALE,
	EXL3_TC_COUNT,
	EXL3_TC_BY_PAIR,
	EXL3_TC_PARTS
};
struct exl3_tc_by_pair { /* a pair's down svh (arena offset), route weight, and whether a job holds it */
	uint64_t svh_offset;
	float route_weight;
	uint32_t is_routed;
};
EXL3_TC_LAYOUT static inline uint64_t exl3_tc_part_bytes(uint32_t part,
							 uint64_t pair_count,
							 uint64_t intermediate,
							 uint64_t hidden)
{
	switch (part) {
	case EXL3_TC_GATE:
	case EXL3_TC_UP:
		return EXL3_TC_GATE_UP_SLICES * pair_count * intermediate *
		       EXL3_TC_WORD_BYTES;
	case EXL3_TC_DOWN:
		return EXL3_TC_DOWN_SLICES * pair_count * hidden *
		       EXL3_TC_WORD_BYTES;
	case EXL3_TC_GATE_UP_HALVES:
		return pair_count * EXL3_TC_PROJECTIONS * EXL3_TC_HALVES *
		       hidden * EXL3_TC_HALF_BYTES;
	case EXL3_TC_DOWN_HALVES:
		return pair_count * EXL3_TC_HALVES * intermediate *
		       EXL3_TC_HALF_BYTES;
	case EXL3_TC_GATE_UP_UNSCALE:
		return pair_count * EXL3_TC_PROJECTIONS *
		       EXL3_TC_GATE_UP_SLICES * EXL3_TC_WORD_BYTES;
	case EXL3_TC_DOWN_UNSCALE:
		return pair_count * EXL3_TC_DOWN_SLICES * EXL3_TC_WORD_BYTES;
	case EXL3_TC_COUNT:
		return EXL3_TC_COUNT_BYTES;
	case EXL3_TC_BY_PAIR:
		return pair_count * sizeof(struct exl3_tc_by_pair);
	default:
		return 0;
	}
}
EXL3_TC_LAYOUT static inline uint64_t exl3_tc_part_offset(uint32_t part,
							  uint64_t pair_count,
							  uint64_t intermediate,
							  uint64_t hidden)
{
	uint64_t offset = 0;
	for (uint32_t before = 0; before < part; before++)
		offset += exl3_tc_aligned(exl3_tc_part_bytes(
			before, pair_count, intermediate, hidden));
	return offset;
}
EXL3_TC_LAYOUT static inline uint64_t
exl3_tc_workspace_bytes(uint64_t pair_count, uint64_t intermediate,
			uint64_t hidden)
{
	return exl3_tc_part_offset(EXL3_TC_PARTS, pair_count, intermediate,
				   hidden);
}

/* ---- the prefill form (kernel_exl3_tcp.cuh, Morrowmake's `moe_out_prefill_try`): calls of more than 64 rows ----
 * Six or eight launches a sequence of at most EXL3_TCP_CHUNK_ROWS rows: route (one block, from the router's picks),
 * gate/up operands, gate/up GEMMs (both at once up to EXL3_TCP_JOINT_ROWS rows, and with FITQ's INT8 operands at every
 * row count, else gate then up), down operands, down GEMM, combine (FP32 out). The pass field names the GEMM launch's
 * projections. With half_rows (a joint call's first half: split_overlap mode 7) the route gives an expert's two halves
 * adjacent positions and the gate/up tiles over both (each expert's weights decoded once a tile, as the joint call's),
 * a retile behind the gate/up GEMMs makes the down tiles (an expert of at most 32 pairs one over both halves, else each
 * half's), the down operands run over the whole call, then the down GEMM of the first part (the joint tiles and the
 * first half's) and the first half's combine, then the second half's tiles and combine (part): every row's arithmetic
 * the whole call's, so the first half's FFN sums may begin while the second half's down GEMM runs. */
/* the kernels: a model's build of kernel_exl3_tcp_moe.cuh, the module its geometry names (exl3_tc.h), whose numbers
 * (routes a row, experts and the route's, an expert a half) the geometry holds */
#define EXL3_TCP_TILE_ROWS 64u
#define EXL3_TCP_CHUNK_ROWS 2048u
#define EXL3_TCP_JOINT_ROWS 1024u
#define EXL3_TCP_MOST_LAUNCHES \
	11u /* route, two gate/up operand and GEMM launches, retile, two parts */
#define EXL3_TCP_PART_LAUNCHES \
	3u /* half_rows' first part: down operands (the whole call's), down GEMM,
						combine */
#define EXL3_TCP_SECOND_PART_LAUNCHES \
	2u /* its second part: down GEMM, combine */
#define EXL3_TCP_ROUTE_THREADS 1024u
#define EXL3_TCP_OPERAND_THREADS \
	160u /* 5 warps: two 512-column spans of the hidden row each */
#define EXL3_TCP_DOWN_THREADS 64u
#define EXL3_TCP_GEMM_THREADS 256u
#define EXL3_TCP_COMBINE_THREADS 256u
/* FITQ's INT8 products (kernel_exl3_tcp_lanes.cuh): an item's rows (a part of a route tile), a warp's outputs, a down
 * block's warps (a gate/up block takes its matrix's whole width) */
#define EXL3_TCP_LANE_GATE_UP_ROWS 24u
#define EXL3_TCP_LANE_DOWN_ROWS 32u
#define EXL3_TCP_LANE_WARP_COLUMNS 128u
#define EXL3_TCP_LANE_DOWN_WARPS 4u
#define EXL3_TCP_LANE_WARP_THREADS 32u
/* their ring's bytes: stages of a pass's operand bytes (a row's two planes of 64 inputs) and of a whole tile's words a
 * thread (an item of more row groups holds a part of its tile a stretch: less) */
#define EXL3_TCP_LANE_STAGES 3u
#define EXL3_TCP_LANE_ROW_BYTES 128u
#define EXL3_TCP_LANE_TILE_BYTES_PER_BITS_X2 16u
#define EXL3_TCP_LANE_SHARED_BYTES(rows, warps, bits_x2) \
	(EXL3_TCP_LANE_STAGES *                          \
	 ((rows) * EXL3_TCP_LANE_ROW_BYTES +             \
	  (warps) * EXL3_TCP_LANE_WARP_THREADS *         \
		  EXL3_TCP_LANE_TILE_BYTES_PER_BITS_X2 * (bits_x2)))
enum exl3_tcp_pass {
	EXL3_TCP_GATE_AND_UP = 0,
	EXL3_TCP_GATE = 1,
	EXL3_TCP_UP = 2,
	EXL3_TCP_DOWN = 3
};
/* The rows a down operand, down GEMM or combine launch takes: all, or with half_rows the first half's or the rest. */
enum exl3_tcp_part {
	EXL3_TCP_WHOLE = 0,
	EXL3_TCP_FIRST_HALF = 1,
	EXL3_TCP_SECOND_HALF = 2
};
struct exl3_tcp_record {
	uint64_t picks_offset; /* read: struct router_pick [row_count][routes a row] (expert, route weight) */
	uint64_t expert_offsets_offset; /* read: uint64 [experts][3], each expert's gate, up and down matrix offsets */
	uint64_t hidden_offset; /* read: bfloat16 [row_count][hidden] */
	uint64_t workspace_offset; /* scratch: exl3_tcp_workspace_bytes(row_count, intermediate, ...) */
	uint64_t output_offset; /* written: float32 [row_count][hidden] */
	uint32_t row_count; /* 1 to EXL3_TCP_CHUNK_ROWS */
	uint32_t intermediate;          /* 640 or 512 */
	uint32_t bits_x2;               /* 6 or 4 */
	uint32_t pass; /* the GEMM launches: enum exl3_tcp_pass; the others 0 */
	float activation_limit;
	uint32_t rotation; /* 0, or the instance's mixed widths at its wide slice (its EXL3_TC_MOE_WIDTH_OF) */
	uint32_t half_rows; /* 0, or 1 to row_count - 1: the first half's rows (the route's halves apart) */
	uint32_t part; /* a down operand, down GEMM or combine launch's rows: enum exl3_tcp_part; others 0 */
	uint64_t step_offset; /* with cone_layer: the step area of the call's rows (its block, then its rows) */
	uint32_t cone_layer; /* 0, or a decoder layer: rows step_records.h's STEP_ROW_CONE_SKIPS leaves alone
				 take no route (their sums stay zero) */
	uint32_t two_blocks; /* 0, or 1 (--exl3_tcp_two_blocks): the GEMMs' two-blocks forms (_b2), the same bits */
	/* the call's entries' (exl3_tcp_prepare_entries sets it): 1, FITQ's trellis words as exl3_tc_lane_stream_word
	 * places them (EXL3_TC_LANE_STREAM): each stage's words of a column block one contiguous run; else 0 */
	uint32_t lane_stream;
	/* 0, or 1 (--fitq_prefill_row_sums=1; codebooks other than FITQ ignore it): the operand launches also write
	 * each operand row's centre residual once (its sum in the GEMM's FP32 order, times 1.64453125), which the
	 * GEMMs' _rs forms read instead of summing the rows in every column block: the same bits */
	uint32_t operand_residuals;
	/* 0, or 1 (FITQ, a layer whose gate and up matrices all hold the same suh, the caller's check): one gate/up
	 * operand a row of the call, its 2^-e and residual with it, in one operand launch ahead of the gate/up GEMMs,
	 * which find a position's by its row; else one a (pair, projection): the same bits */
	uint32_t shared_gate_up_rows;
	uint64_t gate_up_suh_offset; /* as struct exl3_tc_record's, and suh_last */
	uint32_t suh_last;
	uint32_t reserved_zero;
};
/* Diagnostics (DIAG_MOE_STATS, exl3_tcp_stats_prepare): behind a call's last launch, each routed pair adds its route
 * weight squared times its rotated operands squared to its expert's FP32 sums at stats_offset, a layer's sums on a
 * rank: the gate/up operand columns [experts][hidden], the down operand columns [experts][EXL3_TCP_STATS_DOWN_COLUMNS]
 * (the rank's slice from 0), then [experts] { routes, squared route weights }. rows_offset (DIAG_MOE_ROWS, 0: none):
 * each of the call's rows also lands in a slot of its own (a uint64 count first, slots from
 * EXL3_TCP_ROWS_HEADER_BYTES, rows_capacity of them, exl3_tcp_row_bytes each): its bfloat16 hidden row, then its
 * struct router_pick routes. */
struct exl3_tcp_stats_record {
	struct exl3_tcp_record call;
	uint64_t stats_offset;
	uint64_t rows_offset;
	uint64_t rows_capacity;
};
#define EXL3_TCP_STATS_DOWN_COLUMNS 640u /* the wider rank slice */
#define EXL3_TCP_STATS_ROUTE_WORDS 2u
#define EXL3_TCP_ROWS_HEADER_BYTES 256u /* the slots' count, then padding */
#define EXL3_TCP_ROW_PICK_BYTES \
	8u /* struct router_pick: uint32 expert, float route weight */
EXL3_TC_LAYOUT static inline uint64_t exl3_tcp_stats_words(uint64_t experts,
							   uint64_t hidden)
{
	return experts * (hidden + EXL3_TCP_STATS_DOWN_COLUMNS +
			  EXL3_TCP_STATS_ROUTE_WORDS);
}
EXL3_TC_LAYOUT static inline uint64_t exl3_tcp_row_bytes(uint64_t hidden,
							 uint64_t routes)
{
	return hidden * EXL3_TC_BF16_BYTES + routes * EXL3_TCP_ROW_PICK_BYTES;
}
#ifdef DIAG_FULL_STEP_ROWS
/* DIAG_FULL_STEP_ROWS builds alone (exl3_tc_rows_prepare; DIAG_MOE_ROWS): a call of the decode TC MoE also lands
 * its prompt rows in the slots of exl3_tcp_stats_record's layout (the count, then rows_capacity slots of
 * exl3_tcp_row_bytes: the bfloat16 hidden row, then its struct router_pick routes, each column of the call's job
 * table at its pair's slot: thin programs keep no picks), in row order from one claim. A decoder layer's rows the
 * prefill cone leaves alone (cone_layer, as exl3_tcp_record's) are not recorded. */
struct exl3_tc_rows_record {
	uint64_t hidden_offset;
	uint64_t jobs_offset; /* the call's: struct expert_job_record [job_capacity] */
	uint64_t step_offset;
	uint64_t rows_offset;
	uint64_t rows_capacity;
	uint32_t row_count;
	uint32_t cone_layer;
	uint32_t job_capacity;
};
#endif
/* The route table's tiles at most over route_experts (every route's: an expert a half, twice the experts). */
EXL3_TC_LAYOUT static inline uint64_t
exl3_tcp_tile_capacity(uint64_t pairs, uint64_t route_experts)
{
	const uint64_t bound = pairs / EXL3_TCP_TILE_ROWS +
			       (route_experts < pairs ? route_experts : pairs) +
			       1u;
	return bound < pairs ? bound : pairs;
}
/* FP32 words: the operand region (the gate/up split rows of the running launch, then the down results), gate results
 * (then the down split rows in place), up results, 2^-e of the running launch, FITQ's row residuals of the running
 * launch (operand_residuals), the route table (int32: its counts, sorted pairs, int4 tiles and positions,
 * kernel_exl3_tcp.cuh). Regions and the tiles start 16-byte aligned. */
#define EXL3_TCP_ALIGNED_WORDS 4u
#define EXL3_TCP_TABLE_COUNTS 4u
#define EXL3_TCP_TILE_WORDS 4u
/* an operand row's words: its 2^-e, its residual */
#define EXL3_TCP_ROW_REGIONS 2u
EXL3_TC_LAYOUT static inline uint64_t
exl3_tcp_sequence_words(uint64_t rows, uint64_t intermediate, uint64_t hidden,
			uint64_t routes_per_row, uint64_t route_experts)
{
	const uint64_t pairs = rows * routes_per_row,
		       projections = rows <= EXL3_TCP_JOINT_ROWS ?
					     EXL3_TC_PROJECTIONS :
					     1u;
	const uint64_t table =
		EXL3_TCP_TABLE_COUNTS +
		(pairs + EXL3_TCP_ALIGNED_WORDS - 1u) / EXL3_TCP_ALIGNED_WORDS *
			EXL3_TCP_ALIGNED_WORDS +
		EXL3_TCP_TILE_WORDS *
			exl3_tcp_tile_capacity(pairs, route_experts) +
		pairs;
	const uint64_t row_words =
		(pairs * projections + EXL3_TCP_ALIGNED_WORDS - 1u) /
		EXL3_TCP_ALIGNED_WORDS *
		EXL3_TCP_ALIGNED_WORDS; /* 2^-e, then the row residuals */
	return pairs * projections * hidden +
	       pairs * EXL3_TC_PROJECTIONS * intermediate +
	       EXL3_TCP_ROW_REGIONS * row_words +
	       (table + EXL3_TCP_ALIGNED_WORDS - 1u) / EXL3_TCP_ALIGNED_WORDS *
		       EXL3_TCP_ALIGNED_WORDS;
}
EXL3_TC_LAYOUT static inline uint64_t
exl3_tcp_workspace_bytes(uint64_t rows, uint64_t intermediate, uint64_t hidden,
			 uint64_t routes_per_row, uint64_t route_experts)
{
	const uint64_t joint = rows < EXL3_TCP_JOINT_ROWS ? rows :
							    EXL3_TCP_JOINT_ROWS;
	const uint64_t first = exl3_tcp_sequence_words(
		rows, intermediate, hidden, routes_per_row, route_experts);
	const uint64_t second = exl3_tcp_sequence_words(
		joint, intermediate, hidden, routes_per_row, route_experts);
	return EXL3_TC_WORD_BYTES * (first > second ? first : second);
}

#endif
