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
#define EXL3_TC_MOST_ROWS \
	64u /* the engine's calls: decode-sized steps (GNmac: 1-64 rows) */
#define EXL3_TC_LONG_PAIRS \
	160u /* from here: long gate/up slices, one down slice */
#define EXL3_TC_GATE_UP_SLICES 16u /* short; the long path's 8 fit its space */
#define EXL3_TC_DOWN_SLICES 2u
#define EXL3_TC_JOB_ROWS 8u /* rows of one job (LINEAR_MAXIMUM_ROWS) */
#define EXL3_TC_OPERAND_THREADS 640u
#define EXL3_TC_PRODUCT_THREADS 256u
#define EXL3_TC_PRODUCT_BLOCKS \
	148u /* CMP 170HX: 74 multiprocessors x 2 resident product blocks */
#define EXL3_TC_COMBINE_THREADS 192u /* a warp a route */
#define EXL3_TC_MOST_BLOCKS 65535u
#define EXL3_TC_ACTIVATE_GRID \
	592u /* activation blocks: one wave (74 x 8); they loop */
#define EXL3_TC_STASH_BYTES \
	4096u /* a paired item's first-slice sums: 8 tiles x 8 values x 16 lanes, FP32 */

/* One call. Matrices (the jobs' offsets) are EXL3: trellis [input/16][output/16][8 bits_x2] uint16, then FP16
 * suh[input], svh[output]; gate and up hidden x intermediate, down intermediate x hidden, each 16-byte aligned. */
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
	uint32_t pass;             /* the products launches: 0 gate and up, 1 down; the others 0 */
	uint32_t rotation; /* 0, or the instance's mixed widths at its wide slice (its EXL3_TC_MOE_WIDTH_OF) */
	/* 0: the combine writes each row's sum FP32 at output_offset; 1: it adds the sum to the shared expert's
	 * bfloat16 rows at shared_offset ([row_count][hidden], read and written in place) and rounds to bfloat16 (the
	 * BF16 ring's input; tp2_join's BFLOAT16_SUM_TO_BFLOAT16 arithmetic: the bits of the FP32 sums and that
	 * join) */
	uint32_t shared_sum;
	uint64_t shared_offset;
};
/* A call's codebook and B operand form choose its entries, outside the records (exl3_tc.h struct exl3_tc_entries):
 * the records' bytes are 4823caa8's, so that mul1's entries keep their instructions. */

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

/* The layout functions serve the host's preparation and the kernels alike. */
#ifdef __CUDACC__
#define EXL3_TC_LAYOUT __host__ __device__
#else
#define EXL3_TC_LAYOUT
#endif

/* The workspace of pair_count = row_count x routes a row pairs at a hidden width: FP32 gate, up and down slice
 * partials; the FP16 hi/lo gate/up and down operands; their 2^-e; the job count; per pair its down svh offset and route
 * weight. Offsets in bytes. */
#define EXL3_TC_PART_ALIGNMENT 256u
#define EXL3_TC_PROJECTIONS 2u /* gate and up */
#define EXL3_TC_HALVES 2u /* an FP16 operand's hi and lo */
#define EXL3_TC_HALF_BYTES 2u /* an FP16 value's */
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
 * Six or eight launches a sequence of at most EXL3_TCP_CHUNK_ROWS rows: route (one block, from the router's
 * picks), gate/up operands, gate/up GEMMs (both at once up to EXL3_TCP_JOINT_ROWS rows, else gate then up),
 * down operands, down GEMM, combine (FP32 out). The pass field names the GEMM launch's projections. With half_rows (a
 * joint call's first half: split_overlap mode 7) the route gives an expert's two halves adjacent positions and the
 * gate/up tiles over both (each expert's weights decoded once a tile, as the joint call's), a retile behind the
 * gate/up GEMMs makes the down tiles (an expert of at most 32 pairs one over both halves, else each half's), the down
 * operands run over the whole call, then the down GEMM of the first part (the joint tiles and the first half's) and
 * the first half's combine, then the second half's tiles and combine (part): every row's arithmetic the whole
 * call's, so the first half's FFN sums may begin while the second half's down GEMM runs. */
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
};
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
 * (then the down split rows in place), up results, 2^-e of the running launch, the route table (int32: its counts,
 * sorted pairs, int4 tiles and positions, kernel_exl3_tcp.cuh). Regions and the tiles start 16-byte aligned. */
#define EXL3_TCP_ALIGNED_WORDS 4u
#define EXL3_TCP_TABLE_COUNTS 4u
#define EXL3_TCP_TILE_WORDS 4u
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
	return pairs * projections * hidden +
	       pairs * EXL3_TC_PROJECTIONS * intermediate +
	       (pairs * projections + EXL3_TCP_ALIGNED_WORDS - 1u) /
		       EXL3_TCP_ALIGNED_WORDS * EXL3_TCP_ALIGNED_WORDS +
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
