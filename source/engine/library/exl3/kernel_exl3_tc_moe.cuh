/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_exl3_tc_moe.cuh: the routed experts of one EXL3 layer on the tensor cores from the router's job table, one
 * TP rank's intermediate slice (exl3_tc_records.h; arithmetic: kernel_exl3_tc.cuh, GNmac's `moe_out_v2_try`). Device
 * code only, sm_80: the body of a model's module, whose unit defines EXL3_TC_MOE_HIDDEN, EXL3_TC_MOE_ROUTES_PER_ROW,
 * EXL3_TC_MOE_WIDE_SLICE, EXL3_TC_MOE_NARROW_SLICE and EXL3_TC_MOE_WIDTH_OF(intermediate, rotation, expert) and
 * includes it once (a generic kernel body); a unit also defining EXL3_TC_MOE_KEEP_PAIRS_MODULE builds the operands'
 * EXL3_TC_KEEP_PAIRS twins alone (operands_*_k), one defining EXL3_TC_MOE_WIDE_ROTATION_MODULE the operands entries and
 * their twins alone, under the same names, at FITQ's 1,024-wide input rotation. A job is a route tile: one expert, at
 * most 8 of its pairs (pair = row x 6 + slot) with their weights, the expert's three matrices by arena offset. Kernels:
 *   operands_{short,long}: block 0 counts the jobs (the table holds the routed experts ascending, the empty jobs last)
 *     and lays out each pair's down svh and weight for the combine; the others form one (pair, projection) gate/up
 *     operand row a work item;
 *   products_t{20,40,16,32}_k{3,2}: the lane-tile products of the gate/up pass (record.pass 0) or the down pass (1),
 *     k_steps 16-steps a K slice; products_t{20,16}x2_k{3,2}: the same slices two an item (exl3_tc_prepare_
 *     paired: the short forms' partials, bit for bit, half the items);
 *   activate_s{16,8}_i{640,512}: one pair a block;
 *   combine_s{2,1}: one (row, 128 outputs) a block, FP32 out (record.shared_sum: added to the shared expert's
 *     bfloat16 rows in place and rounded to bfloat16, tp2_join's BFLOAT16_SUM_TO_BFLOAT16 arithmetic).
 * --exl3_expert_rotation (record.rotation, intermediate 640): each job's expert 640 or 512 wide (job.expert,
 * EXL3_TC_MOE_WIDTH_OF); the _m forms run each job at its width in the 640 layout (operands_{short,long}_m,
 * products_t{20,40}_k{3,2}_m for gate/up, products_t20n16 / t40n32 for down: a narrow job's own K steps a slice, the
 * same slice count; activate_s{16,8}_m640), bitwise the base forms' per route.
 * Experimental INT8 forms of A4NX (exl3_tc.h entries, exl3_tc_records.h enum exl3_tc_form; the base forms):
 * operands_{short,long}_<form>, products_t{20,40,16,32}_a4nx_k{2,2_5,3}_<form>, activate_s{16,8}_i{640,512}_<form>
 * (forms i8x2, i8; i8s: products only, with i8's operands and activation).
 * Split calls (exl3_tc.h entries' down_bits_x2: a layer's w2 at another width than its w1 and w3; the base forms, any
 * codebook): operands_{short,long}_d<width>[_<form>] and activate_s{16,8}_i{640,512,<full>}_d<width>[_<form>] place
 * the down matrices' suh and svh at that width (the record's bits_x2 the gate and up matrices'); the products are the
 * widths'.
 */
#if !defined(EXL3_TC_MOE_HIDDEN) || !defined(EXL3_TC_MOE_ROUTES_PER_ROW) || \
	!defined(EXL3_TC_MOE_WIDE_SLICE) ||                                 \
	!defined(EXL3_TC_MOE_NARROW_SLICE) || !defined(EXL3_TC_MOE_WIDTH_OF)
#error "an EXL3 TC MoE instance defines its geometry before this body"
#endif
#include "exl3_records.h"
#include "engine/formats/weights/exl3_storage.h"
#include "exl3_tc_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/program/step_records.h"
#include "kernel_exl3_tc.cuh"
#include "engine/library/kernel_mma_common.cuh"

#define JOB_ROWS EXL3_TC_JOB_ROWS
#define PAIRS_PER_ROW EXL3_TC_MOE_ROUTES_PER_ROW
#define TC_BITS_X2_A_BYTE 16u /* a byte's 8 bits, twice (bits_x2) */
#define TC_SCAN_GROWTH 2 /* the warp scan's distances 1, 2, 4, ... */
/* the long operand forms: columns of one 2^e, K slices of one scale group, gate/up slices of a row */
#define TC_LONG_SCALE_K 1280
#define TC_LONG_SPLIT 2
#define TC_LONG_GATE_UP_SLICES 8
static_assert(TC_LONG_SCALE_K == TC_MOE_LONG_SCALE_K &&
		      TC_LONG_SPLIT == TC_MOE_LONG_SPLIT,
	      "the long scale groups (kernel_exl3_tc.cuh's integer sums)");
#define TC_DOWN_PROJECTION 2 /* projections: 0 gate, 1 up, 2 down */
#define TC_SHARED_ALIGNMENT 16
#define TC_GROUP_HALVES 2 /* a paired item's column group, half by half */
#define TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR 2
/* research (I7): the quarter blocks' warps and resident blocks a multiprocessor (their CTA shape) */
#define TC_MOE_QUARTER_WARPS 4
#define TC_QUARTER_BLOCKS_PER_MULTIPROCESSOR 4
#define TC_ACTIVATE_AHEAD_BLOCKS \
	1 /* an ahead activation's blocks a multiprocessor (tc_activate) */
/* the quad sums' lane activations' blocks a multiprocessor (at most 64 registers at the wide intermediate's 160
 * threads): a 64-row call's 384 pairs in one wave of 74 x 6 blocks (5 at 70 registers: a wave and 15 blocks) */
#define TC_ACTIVATE_QUAD_BLOCKS 6
/* FITQ's FP16 products: one block a multiprocessor (its decode's six ring words, FP32 sums and column sums take over
 * 128 registers); its INT8 forms two, as every other codebook's (two n8 groups: the column group's halves in turn) */
#define TC_PRODUCT_BLOCKS_OF(codebook) \
	((codebook) == EXL3_CODEBOOK_FITQ ? 1 : TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)
/* FITQ's I8X2 lane tiles: one resident block a multiprocessor (two n8 groups' sums and a pass ahead of words and B
 * take over 128 registers) */
#define TC_PRODUCT_BLOCKS_OF_ORDER(order)                                  \
	((order) == EXL3_TC_LANE_TILES || (order) == EXL3_TC_LANE_STREAM ? \
		 1 :                                                       \
		 TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)
#define TC_WIDE_INTERMEDIATE 640 /* a rank's intermediate slice (the 640/640/512/512 split) */
#define TC_NARROW_INTERMEDIATE 512
/* the products forms' K steps a slice (the t<N> of their names) */
enum tc_k_steps { SIXTEEN_K_STEPS = 16, TWENTY_K_STEPS = 20, THIRTY_TWO_K_STEPS = 32, FORTY_K_STEPS = 40 };
/* tc_products' lean_pass: the pass from the record, or a constant one */
enum tc_lean_pass {
	TC_RUNTIME_PASS = -1,
	TC_LEAN_GATE_UP_PASS = 0,
	TC_LEAN_DOWN_PASS = 1
};
static_assert(JOB_ROWS == LINEAR_MAXIMUM_ROWS && JOB_ROWS == TC_MOE_TILE_ROWS,
	      "a job is a route tile");
static_assert(EXL3_TC_MOE_HIDDEN == TC_MOE_HIDDEN &&
		      EXL3_TC_OPERAND_THREADS == TC_MOE_ROUTE_THREADS &&
		      EXL3_TC_PRODUCT_THREADS == TC_MOE_LANE_THREADS &&
		      EXL3_TC_LONG_PAIRS == TC_MOE_LONG_ASSIGNMENTS &&
		      EXL3_TC_STASH_BYTES ==
			      tc_moe_stash_bytes<TC_MOE_COLUMN_TILES>(),
	      "one geometry");

struct tc_workspace { /* the record's workspace, its parts at their offsets (exl3_tc_records.h) */
	float *gate, *up, *down;
	__half *gate_up_halves, *down_halves;
	float *gate_up_unscale, *down_unscale;
	int32_t *count;
	struct exl3_tc_by_pair *by_pair;
	int64_t pairs;
};

__device__ __forceinline__ struct tc_workspace
tc_workspace_of(const struct exl3_tc_record &record, unsigned char *arena)
{
	const uint64_t pairs = (uint64_t)record.row_count * PAIRS_PER_ROW,
		       inner = record.intermediate, hidden = EXL3_TC_MOE_HIDDEN;
	unsigned char *base = arena + record.workspace_offset;
	struct tc_workspace w;
	w.gate = (float *)(base + exl3_tc_part_offset(EXL3_TC_GATE, pairs,
						      inner, hidden));
	w.up = (float *)(base +
			 exl3_tc_part_offset(EXL3_TC_UP, pairs, inner, hidden));
	w.down = (float *)(base + exl3_tc_part_offset(EXL3_TC_DOWN, pairs,
						      inner, hidden));
	w.gate_up_halves =
		(__half *)(base + exl3_tc_part_offset(EXL3_TC_GATE_UP_HALVES,
						      pairs, inner, hidden));
	w.down_halves =
		(__half *)(base + exl3_tc_part_offset(EXL3_TC_DOWN_HALVES,
						      pairs, inner, hidden));
	w.gate_up_unscale =
		(float *)(base + exl3_tc_part_offset(EXL3_TC_GATE_UP_UNSCALE,
						     pairs, inner, hidden));
	w.down_unscale =
		(float *)(base + exl3_tc_part_offset(EXL3_TC_DOWN_UNSCALE,
						     pairs, inner, hidden));
	w.count = (int32_t *)(base + exl3_tc_part_offset(EXL3_TC_COUNT, pairs,
							 inner, hidden));
	w.by_pair = (struct exl3_tc_by_pair *)(base + exl3_tc_part_offset(
							      EXL3_TC_BY_PAIR,
							      pairs, inner,
							      hidden));
	w.pairs = (int64_t)pairs;
	return w;
}
/* research (I1, the TensorFold-shaped gate/up finish, 13 Dec 2026; tc_fused_activate): the fused activation's rounded
 * values, each H128 block's peak and each pair's arrived blocks in the gate partials' slices 2, 3 and 4 (the quad's
 * int64 sums take slices 0 and 1) */
#define TC_FUSED_ROUNDED_SLICE 2
#define TC_FUSED_PEAK_SLICE 3
#define TC_FUSED_COUNT_SLICE 4
__device__ __forceinline__ uint32_t *
tc_fused_counts(const struct tc_workspace &w, uint32_t inner)
{
	return (uint32_t *)(w.gate +
			    TC_FUSED_COUNT_SLICE * w.pairs * (int64_t)inner);
}
/* research (I3c, the combine in the down's last arrivals, 13 Dec 2026): each (row, H128 block)'s down arrivals left, in
 * the gate partials' slice TC_COMBINE_COUNT_SLICE (P2's integer sums take slices 0 to 13 at most, the fused
 * activation's 2 to 4; the gate partials are read before the down) */
#define TC_COMBINE_COUNT_SLICE 15
#define TC_COMBINE_BLOCKS (TC_MOE_HIDDEN / TC_MOE_TRANSFORM)
__device__ __forceinline__ uint32_t *
tc_combine_counts(const struct tc_workspace &w, uint32_t inner)
{
	return (uint32_t *)(w.gate +
			    TC_COMBINE_COUNT_SLICE * w.pairs * (int64_t)inner);
}

/* An EXL3 matrix at `offset`: its trellis, then FP16 suh[input] and svh[output] (suh_last: tc_moe_suh_place). */
__device__ __forceinline__ uint64_t tc_trellis_bytes(uint64_t input, uint64_t output, uint32_t bits_x2)
{
	return input * output * bits_x2 / TC_BITS_X2_A_BYTE;
}
__device__ __forceinline__ uint64_t tc_suh_offset(uint64_t matrix,
						  uint64_t input,
						  uint64_t output,
						  uint32_t bits_x2,
						  uint32_t suh_last)
{
	return matrix + tc_trellis_bytes(input, output, bits_x2) +
	       tc_moe_suh_place(suh_last, output);
}
__device__ __forceinline__ uint64_t tc_svh_offset(uint64_t matrix,
						  uint64_t input,
						  uint64_t output,
						  uint32_t bits_x2,
						  uint32_t suh_last)
{
	return matrix + tc_trellis_bytes(input, output, bits_x2) +
	       tc_moe_svh_place(suh_last, input, output);
}
/* A routed gate or up matrix's suh, the matrix `width` wide: the layer's one, or its own */
__device__ __forceinline__ uint64_t tc_gate_up_suh(
	const struct exl3_tc_record &record, uint64_t matrix, uint32_t width)
{
	return record.gate_up_suh_offset != 0u ?
		       record.gate_up_suh_offset :
		       tc_suh_offset(matrix, TC_MOE_HIDDEN, width,
				     record.bits_x2, record.suh_last);
}

/* research (31/32, 13 Dec 2026): a prefetch block (`block` among the blocks after a kernel's own) puts its
 * EXL3_TC_PREFETCH_BLOCK_BYTES of the routed jobs' next weights in L2 while the DRAM would idle (the operands: the gate
 * and up trellises for the gate/up; the activation: the down's): line l of the matrices' lines, matrix l % matrices,
 * its line l / matrices, so each matrix's first lines first. The jobs ascending, the empty ones last: a warp's ballot
 * of TC_MOE_WARP jobs a step finds the routed ones. A prefetch changes no byte. */
#define TC_PREFETCH_LINE_BYTES 128u
template <bool down>
__device__ __forceinline__ void
tc_prefetch_weights(const struct exl3_tc_record &record,
		    const unsigned char *arena, uint32_t block)
{
	const struct expert_job_record *const jobs =
		(const struct expert_job_record *)(arena + record.jobs_offset);
	uint32_t routed = 0u;
	for (;;) {
		const uint32_t job = routed + threadIdx.x % TC_MOE_WARP,
			       empty = __ballot_sync(
				       TC_MOE_FULL_MASK,
				       job >= record.job_capacity ||
					       jobs[job].row_count == 0u);
		if (empty != 0u) {
			routed += (uint32_t)__ffs((int)empty) - 1u;
			break;
		}
		routed += TC_MOE_WARP;
	}
	const uint64_t projections =
			       down ? 1u : (uint64_t)TC_MOE_OPERAND_PROJECTIONS,
		       matrices = routed * projections,
		       lines = tc_trellis_bytes(TC_MOE_HIDDEN,
						record.intermediate,
						record.bits_x2) /
			       TC_PREFETCH_LINE_BYTES * matrices,
		       first = (uint64_t)block * (EXL3_TC_PREFETCH_BLOCK_BYTES /
						  TC_PREFETCH_LINE_BYTES),
		       last = min(first + EXL3_TC_PREFETCH_BLOCK_BYTES /
						  TC_PREFETCH_LINE_BYTES,
				  lines);
	for (uint64_t line = first + threadIdx.x; line < last;
	     line += blockDim.x) {
		const uint64_t matrix = line % matrices;
		const struct expert_job_record &job =
			jobs[matrix / projections];
		const uint64_t offset = down ? job.down_offset :
					matrix % projections != 0u ?
					       job.up_offset :
					       job.gate_offset;
		asm volatile("prefetch.global.L2 [%0];" ::"l"(
			arena + offset +
			line / matrices * TC_PREFETCH_LINE_BYTES));
	}
}

/* The routed pair `routed` of the table (pairs counted in job order, the jobs ascending and the empty ones last): its
 * job and row into the block's shared slot; false past the routed pairs. Warp 0 scans the jobs' row counts; every
 * thread of the block calls it (a barrier). GNmac's schedule: a block a (pair, projection) or a pair. */
__device__ __forceinline__ bool
tc_routed_entry(const struct expert_job_record *jobs, uint32_t job_capacity,
		int64_t routed, uint32_t *job_out, uint32_t *row_out)
{
	__shared__ int32_t found_job, found_row;
	if (threadIdx.x < TC_MOE_WARP) {
		const uint32_t lane = threadIdx.x;
		int64_t before = 0; /* the routed pairs of the jobs scanned so far */
		int32_t job_found = -1, row_found = 0;
		for (uint32_t first = 0; first < job_capacity && job_found < 0; first += TC_MOE_WARP) {
			const uint32_t job = first + lane;
			const int64_t rows = job < job_capacity ? (int64_t)jobs[job].row_count : 0;
			int64_t through = rows; /* inclusive scan of the warp's row counts */
			for (int distance = 1; distance < TC_MOE_WARP; distance *= TC_SCAN_GROWTH) {
				const int64_t other = __shfl_up_sync(TC_MOE_FULL_MASK, through, distance);
				through += lane >= (uint32_t)distance ? other : 0;
			}
			const bool holds = rows != 0 && routed >= before + through - rows && routed < before + through;
			const uint32_t ballot = __ballot_sync(TC_MOE_FULL_MASK, holds);
			if (ballot != 0u) {
				const int source = __ffs((int)ballot) - 1;
				const int64_t start = __shfl_sync(TC_MOE_FULL_MASK, before + through - rows, source);
				job_found = (int32_t)(first + (uint32_t)source);
				row_found = (int32_t)(routed - start);
			}
			before += __shfl_sync(TC_MOE_FULL_MASK, through, TC_MOE_WARP - 1);
		}
		if (lane == 0) {
			found_job = job_found;
			found_row = row_found;
		}
	}
	__syncthreads();
	const bool is_routed = found_job >= 0;
	*job_out = (uint32_t)(is_routed ? found_job : 0);
	*row_out = (uint32_t)found_row;
	__syncthreads(); /* the slot's next use */
	return is_routed;
}

/* tc_routed_entry with each warp scanning the jobs' row counts for itself: no shared slot and no barrier (the same
 * job and row in every warp, the row counts from L1 after the first warp's reads); false past the routed pairs. */
__device__ __forceinline__ bool
tc_routed_entry_warp(const struct expert_job_record *jobs,
		     uint32_t job_capacity, int64_t routed, uint32_t *job_out,
		     uint32_t *row_out)
{
	const uint32_t lane = threadIdx.x & TC_MOE_LANE_MASK;
	int64_t before = 0; /* the routed pairs of the jobs scanned so far */
	int32_t job_found = -1, row_found = 0;
	for (uint32_t first = 0; first < job_capacity && job_found < 0;
	     first += TC_MOE_WARP) {
		const uint32_t job = first + lane;
		const int64_t rows =
			job < job_capacity ? (int64_t)jobs[job].row_count : 0;
		/* inclusive scan of the warp's row counts */
		int64_t through = rows;
		for (int distance = 1; distance < TC_MOE_WARP;
		     distance *= TC_SCAN_GROWTH) {
			const int64_t other = __shfl_up_sync(TC_MOE_FULL_MASK,
							     through, distance);
			through += lane >= (uint32_t)distance ? other : 0;
		}
		const bool holds = rows != 0 &&
				   routed >= before + through - rows &&
				   routed < before + through;
		const uint32_t ballot = __ballot_sync(TC_MOE_FULL_MASK, holds);
		if (ballot != 0u) {
			const int source = __ffs((int)ballot) - 1;
			const int64_t start =
				__shfl_sync(TC_MOE_FULL_MASK,
					    before + through - rows, source);
			job_found = (int32_t)(first + (uint32_t)source);
			row_found = (int32_t)(routed - start);
		}
		before +=
			__shfl_sync(TC_MOE_FULL_MASK, through, TC_MOE_WARP - 1);
	}
	*job_out = (uint32_t)(job_found >= 0 ? job_found : 0);
	*row_out = (uint32_t)row_found;
	return job_found >= 0;
}

/* ---- operands: block 0 counts the jobs and lays out the pairs; the others a routed (pair, projection) each ---- */
/* The width of a job's expert: record.intermediate, or a mixed form's per-expert width. */
template <bool mixed>
__device__ __forceinline__ uint32_t
tc_job_width(const struct exl3_tc_record &record,
	     const struct expert_job_record &job)
{
	return mixed ? EXL3_TC_MOE_WIDTH_OF(record.intermediate,
					    record.rotation, job.expert) :
		       record.intermediate;
}

/* The bits_x2 of a call's down matrices: the record's, or a split entry's down_bits_x2 (its _d<width> entries) */
template <int down_bits_x2>
__device__ __forceinline__ uint32_t
tc_down_bits_x2(const struct exl3_tc_record &record)
{
	return down_bits_x2 != 0 ? (uint32_t)down_bits_x2 : record.bits_x2;
}

/* integer sums (research P2, tc_operands' integer_sums): a shared row's pairs' gate and up sums zeroed, an int64 at
 * each scale group's first slice's place, the threads from `from` a `stride` apart */
template <int scale_k, int split>
__device__ __forceinline__ void tc_zero_row_sums(const struct tc_workspace &w,
						 uint32_t inner, int64_t row,
						 int64_t from, int64_t stride)
{
	const int64_t first = row * PAIRS_PER_ROW * inner,
		      count = (int64_t)PAIRS_PER_ROW * inner;
#pragma unroll
	for (int group = 0; group < TC_MOE_HIDDEN / scale_k; group++) {
		const int64_t group_first =
			group * split * w.pairs * inner; /* floats */
		for (int64_t at = from; at < count; at += stride) {
			((unsigned long long *)(w.gate +
						group_first))[first + at] =
				0ull;
			((unsigned long long *)(w.up +
						group_first))[first + at] =
				0ull;
		}
	}
}

/* shared_rows (exl3_tc_entries.shared_gate_up_rows: every routed gate and up matrix of the layer holds the same suh,
 * the host's check at load): one operand row a row of the call, from the first job's gate suh (the table holds the
 * routed experts first), at the row's first pair's gate place (tc_moe_operand_place); each pair's gate and up operand
 * would be this row, bit for bit. keep_pairs (the _k entries, a call of pass EXL3_TC_KEEP_PAIRS): the pair table of
 * the call before it stays; the other entries clear it, their code unchanged. spread (the shared lane operands' _o8
 * entries of the base module, exl3_tc_records.h EXL3_TC_SHARED_ROWS_SPREAD): each row over TC_MOE_SPREAD_PARTS CTAs.
 * integer_sums (research P2, the _sx entries, spread or not): each row's pairs' gate and up integer sums zeroed too
 * (tc_zero_row_sums). sync_threads (research I3b, spread): a spread part run by a block's first sync_threads threads
 * alone, their barriers tc_moe_sync's. */
template <bool keep_pairs, int scale_k, int split, bool mixed, int form,
	  int down_bits_x2 = 0, int order = EXL3_TC_FRAGMENT_ORDER,
	  bool shared_rows = false, bool spread = false,
	  bool integer_sums = false, bool fused = false, bool combine = false,
	  int sync_threads = 0>
__device__ __forceinline__ void tc_operands(const struct exl3_tc_record &record,
					    unsigned char *arena)
{
	const struct tc_workspace w = tc_workspace_of(record, arena);
	const struct expert_job_record *jobs =
		(const struct expert_job_record *)(arena + record.jobs_offset);
	if (blockIdx.x == 0) {
		__shared__ int32_t first_empty;
		if (threadIdx.x == 0)
			first_empty = (int32_t)record.job_capacity;
		if constexpr (!keep_pairs)
			for (int64_t pair = threadIdx.x; pair < w.pairs;
			     pair += blockDim.x)
				w.by_pair[pair].is_routed = 0u;
		if constexpr (fused) /* research I1: each pair's arrived blocks (tc_fused_activate) */
			for (int64_t pair = threadIdx.x; pair < w.pairs;
			     pair += blockDim.x)
				tc_fused_counts(w, record.intermediate)[pair] =
					0u;
		__syncthreads();
		for (uint32_t job = threadIdx.x; job < record.job_capacity; job += blockDim.x) {
			const uint32_t rows = jobs[job].row_count;
			if (rows == 0u)
				atomicMin(&first_empty, (int32_t)job);
		}
		__syncthreads();
		for (uint32_t entry = threadIdx.x; entry < record.job_capacity * JOB_ROWS; entry += blockDim.x) {
			const struct expert_job_record &job =
				jobs[entry / JOB_ROWS];
			const uint32_t row = entry % JOB_ROWS;
			if (row >= job.row_count)
				continue;
			struct exl3_tc_by_pair *by_pair =
				&w.by_pair[job.pair_index[row]];
			by_pair->svh_offset = tc_svh_offset(
				job.down_offset,
				tc_job_width<mixed>(record, job), TC_MOE_HIDDEN,
				tc_down_bits_x2<down_bits_x2>(record),
				record.suh_last);
			by_pair->route_weight = job.route_weight[row];
			by_pair->is_routed = 1u;
		}
		if constexpr (combine) {
			/* research I3c: each (row, H128 block)'s down arrivals, its routed pairs' down slices
			 * (tc_combine_arrive counts them down) */
			constexpr uint32_t down_slices =
				scale_k == TC_MOE_HIDDEN ? EXL3_TC_DOWN_SLICES :
							   1u;
			__syncthreads();
			for (int64_t task = threadIdx.x;
			     task <
			     (int64_t)record.row_count * TC_COMBINE_BLOCKS;
			     task += blockDim.x) {
				const int64_t first = task / TC_COMBINE_BLOCKS *
						      PAIRS_PER_ROW;
				uint32_t live = 0u;
				for (int route = 0; route < (int)PAIRS_PER_ROW;
				     route++)
					live += w.by_pair[first + route]
							.is_routed;
				tc_combine_counts(w,
						  record.intermediate)[task] =
					live * down_slices;
			}
		}
		if (threadIdx.x == 0)
			*w.count = first_empty;
		return;
	}
	if constexpr (shared_rows) {
		static_assert(!mixed, "shared operand rows: the base forms");
		if (jobs[0].row_count == 0u)
			return; /* no routed pair */
		const __half *const suh =
			(const __half *)(arena +
					 tc_gate_up_suh(record,
							jobs[0].gate_offset,
							record.intermediate));
		if constexpr (spread) { /* TC_MOE_SPREAD_PARTS CTAs a row, the row's in block order */
			const int row = (int)((blockIdx.x - 1) /
					      TC_MOE_SPREAD_PARTS),
				  part = (int)((blockIdx.x - 1) %
					       TC_MOE_SPREAD_PARTS);
			const __nv_bfloat16 *const hidden =
				(const __nv_bfloat16 *)(arena +
							record.hidden_offset) +
				(int64_t)row * TC_MOE_HIDDEN;
			if (row < (int)record.row_count) {
				tc_moe_operand_part<scale_k, split, form, order,
						    sync_threads>(
					hidden, suh,
					(int64_t)row * PAIRS_PER_ROW, row, part,
					w.gate_up_halves, w.gate_up_unscale);
				if constexpr (integer_sums)
					tc_zero_row_sums<scale_k, split>(
						w, record.intermediate, row,
						part * (int64_t)blockDim.x +
							threadIdx.x,
						(int64_t)TC_MOE_SPREAD_PARTS *
							blockDim.x);
			}
		} else
			for (int64_t row = blockIdx.x - 1;
			     row < (int64_t)record.row_count;
			     row += gridDim.x - 1) {
				tc_moe_operand_row<scale_k, split, form,
						   down_bits_x2, order,
						   shared_rows, integer_sums>(
					(const __nv_bfloat16
						 *)(arena +
						    record.hidden_offset) +
						row * TC_MOE_HIDDEN,
					suh, row * PAIRS_PER_ROW, 0,
					w.gate_up_halves, w.gate_up_unscale);
				if constexpr (integer_sums)
					tc_zero_row_sums<scale_k, split>(
						w, record.intermediate, row,
						threadIdx.x, blockDim.x);
			}
	} else {
		for (int64_t work = blockIdx.x - 1; work < w.pairs * TC_MOE_OPERAND_PROJECTIONS;
		     work += gridDim.x - 1) {
			uint32_t job_index, row;
			if (!tc_routed_entry(jobs, record.job_capacity, work / TC_MOE_OPERAND_PROJECTIONS,
					     &job_index, &row))
				break; /* uniform a block: past the routed pairs */
			const struct expert_job_record &job = jobs[job_index];
			const int projection = (int)(work & 1);
			const uint32_t pair = job.pair_index[row];
			const uint64_t matrix = projection == 0 ? job.gate_offset : job.up_offset;
			tc_moe_operand_row<scale_k, split, form, down_bits_x2,
					   order, shared_rows>(
				(const __nv_bfloat16 *)(arena +
							record.hidden_offset) +
					(uint64_t)(pair / PAIRS_PER_ROW) *
						TC_MOE_HIDDEN,
				(const __half *)(arena +
						 tc_gate_up_suh(
							 record, matrix,
							 tc_job_width<mixed>(
								 record, job))),
				pair, projection, w.gate_up_halves,
				w.gate_up_unscale);
		}
	}
}

/* Every operands entry, in the order the module has always defined them: ENTRY(name, tc_operands' template arguments
 * after keep_pairs). The base entries: exl3_tc_operands_{short,long}[_m] at F16, _<form> at the experimental INT8
 * forms (enum exl3_tc_form); a split call's at each TC width of its down matrices: _d<width>[_<form>]; lane tiles'
 * (FITQ's I8X2 bytes in the natural k order, tc_moe_lane_item), one width and a split call's at each FITQ width of its
 * down matrices: [_d<width>]_i8x2l, with shared gate/up operand rows (tc_operands' shared_rows) _i8x2l_s. */
#define TC_SPLIT_OPERANDS_WIDTH(width, bits_x2, form, suffix, ENTRY)   \
	ENTRY(exl3_tc_operands_short_d##width##suffix, TC_MOE_HIDDEN,  \
	      EXL3_TC_GATE_UP_SLICES, false, form, bits_x2)            \
	ENTRY(exl3_tc_operands_long_d##width##suffix, TC_LONG_SCALE_K, \
	      TC_LONG_SPLIT, false, form, bits_x2)
#define TC_LANE_OPERANDS(scale_k, split, down_bits_x2, shared_rows, name,   \
			 ENTRY)                                             \
	ENTRY(name, scale_k, split, false, EXL3_TC_FORM_I8X2, down_bits_x2, \
	      EXL3_TC_LANE_TILES, shared_rows)
#define TC_SHARED_LANE_OPERANDS_WIDTH(width, bits_x2, ENTRY)                   \
	TC_LANE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, bits_x2, true, \
			 exl3_tc_operands_short_d##width##_i8x2l_s, ENTRY)     \
	TC_LANE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, bits_x2, true,        \
			 exl3_tc_operands_long_d##width##_i8x2l_s, ENTRY)
#define TC_LANE_OPERANDS_WIDTH(width, bits_x2, ENTRY)                    \
	TC_LANE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, bits_x2, \
			 false, exl3_tc_operands_short_d##width##_i8x2l, \
			 ENTRY)                                          \
	TC_LANE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, bits_x2, false, \
			 exl3_tc_operands_long_d##width##_i8x2l, ENTRY)  \
	TC_SHARED_LANE_OPERANDS_WIDTH(width, bits_x2, ENTRY)
/* research (P2, 12 Dec 2026): the shared rows' operands zeroing their pairs' integer sums (tc_operands'
 * integer_sums; each module's entries take it after spread): exl3_tc_operands_{short,long}[_d<width>]_i8x2l_sx */
#define TC_SUMS_OPERANDS_WIDTH(width, bits_x2, ENTRY)                          \
	TC_LANE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, bits_x2, true, \
			 exl3_tc_operands_short_d##width##_i8x2l_sx, ENTRY)    \
	TC_LANE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, bits_x2, true,        \
			 exl3_tc_operands_long_d##width##_i8x2l_sx, ENTRY)
#define TC_SUMS_OPERANDS_LIST(ENTRY)                                     \
	TC_LANE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, 0, true, \
			 exl3_tc_operands_short_i8x2l_sx, ENTRY)         \
	TC_LANE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, 0, true,        \
			 exl3_tc_operands_long_i8x2l_sx, ENTRY)          \
	EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_SUMS_OPERANDS_WIDTH, ENTRY)
/* the shared-row lane operands alone (_i8x2l_s, a split call's _d<width>_i8x2l_s): the spread entries' */
#define TC_SHARED_LANE_OPERANDS_LIST(ENTRY)                              \
	TC_LANE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, 0, true, \
			 exl3_tc_operands_short_i8x2l_s, ENTRY)          \
	TC_LANE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, 0, true,        \
			 exl3_tc_operands_long_i8x2l_s, ENTRY)           \
	EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_SHARED_LANE_OPERANDS_WIDTH, ENTRY)
#define TC_OPERANDS_LIST(ENTRY)                                                \
	ENTRY(exl3_tc_operands_short, TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES,   \
	      false, EXL3_TC_FORM_F16)                                         \
	ENTRY(exl3_tc_operands_long, TC_LONG_SCALE_K, TC_LONG_SPLIT, false,    \
	      EXL3_TC_FORM_F16)                                                \
	ENTRY(exl3_tc_operands_short_m, TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, \
	      true, EXL3_TC_FORM_F16)                                          \
	ENTRY(exl3_tc_operands_long_m, TC_LONG_SCALE_K, TC_LONG_SPLIT, true,   \
	      EXL3_TC_FORM_F16)                                                \
	ENTRY(exl3_tc_operands_short_i8x2, TC_MOE_HIDDEN,                      \
	      EXL3_TC_GATE_UP_SLICES, false, EXL3_TC_FORM_I8X2)                \
	ENTRY(exl3_tc_operands_long_i8x2, TC_LONG_SCALE_K, TC_LONG_SPLIT,      \
	      false, EXL3_TC_FORM_I8X2)                                        \
	ENTRY(exl3_tc_operands_short_i8, TC_MOE_HIDDEN,                        \
	      EXL3_TC_GATE_UP_SLICES, false, EXL3_TC_FORM_I8)                  \
	ENTRY(exl3_tc_operands_long_i8, TC_LONG_SCALE_K, TC_LONG_SPLIT, false, \
	      EXL3_TC_FORM_I8)                                                 \
	EXL3_WIDTHS(EXL3_TC_WIDTH, TC_SPLIT_OPERANDS_WIDTH, EXL3_TC_FORM_F16,  \
		    , ENTRY)                                                   \
	EXL3_WIDTHS(EXL3_TC_WIDTH, TC_SPLIT_OPERANDS_WIDTH, EXL3_TC_FORM_I8X2, \
		    _i8x2, ENTRY)                                              \
	EXL3_WIDTHS(EXL3_TC_WIDTH, TC_SPLIT_OPERANDS_WIDTH, EXL3_TC_FORM_I8,   \
		    _i8, ENTRY)                                                \
	TC_LANE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, 0, false,      \
			 exl3_tc_operands_short_i8x2l, ENTRY)                  \
	TC_LANE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, 0, false,             \
			 exl3_tc_operands_long_i8x2l, ENTRY)                   \
	TC_LANE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, 0, true,       \
			 exl3_tc_operands_short_i8x2l_s, ENTRY)                \
	TC_LANE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, 0, true,              \
			 exl3_tc_operands_long_i8x2l_s, ENTRY)                 \
	EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_LANE_OPERANDS_WIDTH, ENTRY)
#if defined(EXL3_TC_MOE_KEEP_PAIRS_MODULE) || \
	defined(EXL3_TC_MOE_WIDE_ROTATION_MODULE)
/* the keep-pairs module (the model's second unit of this body): the operands entries' EXL3_TC_KEEP_PAIRS twins alone,
 * name_k; the module above keeps every kernel as it was. The wide-rotation module (the third: kernel_exl3_tc.cuh
 * TC_MOE_INPUT_ROTATION): these twins and the operands entries below, the research ones aside, each under its name */
#define TC_KEEP_PAIRS_OPERANDS(name, ...)                                    \
	extern "C" __global__ void __launch_bounds__(TC_MOE_ROUTE_THREADS)   \
		name##_k(struct exl3_tc_record record, unsigned char *arena) \
	{                                                                    \
		tc_operands<true, __VA_ARGS__>(record, arena);               \
	}
TC_OPERANDS_LIST(TC_KEEP_PAIRS_OPERANDS)
#define TC_KEEP_PAIRS_SUMS_OPERANDS(name, ...)                               \
	extern "C" __global__ void __launch_bounds__(TC_MOE_ROUTE_THREADS)   \
		name##_k(struct exl3_tc_record record, unsigned char *arena) \
	{                                                                    \
		tc_operands<true, __VA_ARGS__, false, true>(record, arena);  \
	}
TC_SUMS_OPERANDS_LIST(TC_KEEP_PAIRS_SUMS_OPERANDS)
#undef TC_KEEP_PAIRS_SUMS_OPERANDS
#undef TC_KEEP_PAIRS_OPERANDS
#endif
#ifndef EXL3_TC_MOE_KEEP_PAIRS_MODULE
#define TC_OPERANDS(name, ...)                                             \
	extern "C" __global__ void __launch_bounds__(TC_MOE_ROUTE_THREADS) \
		name(struct exl3_tc_record record, unsigned char *arena)   \
	{                                                                  \
		tc_operands<false, __VA_ARGS__>(record, arena);            \
	}
TC_OPERANDS_LIST(TC_OPERANDS)
#undef TC_OPERANDS
/* the shared lane operands over TC_MOE_SPREAD_PARTS CTAs of TC_MOE_SPREAD_THREADS (exl3_tc_records.h
 * EXL3_TC_SHARED_ROWS_SPREAD), name_o8, the base module's alone */
#define TC_SPREAD_OPERANDS(name, ...)                                         \
	extern "C" __global__ void __launch_bounds__(TC_MOE_SPREAD_THREADS)   \
		name##_o8(struct exl3_tc_record record, unsigned char *arena) \
	{                                                                     \
		tc_operands<false, __VA_ARGS__, true>(record, arena);         \
	}
TC_SHARED_LANE_OPERANDS_LIST(TC_SPREAD_OPERANDS)
#undef TC_SPREAD_OPERANDS
/* research (P2): the integer sums' operands, name and spread name_o8 */
#define TC_SUMS_OPERANDS(name, ...)                                          \
	extern "C" __global__ void __launch_bounds__(TC_MOE_ROUTE_THREADS)   \
		name(struct exl3_tc_record record, unsigned char *arena)     \
	{                                                                    \
		tc_operands<false, __VA_ARGS__, false, true>(record, arena); \
	}
#define TC_SUMS_SPREAD_OPERANDS(name, ...)                                    \
	extern "C" __global__ void __launch_bounds__(TC_MOE_SPREAD_THREADS)   \
		name##_o8(struct exl3_tc_record record, unsigned char *arena) \
	{                                                                     \
		tc_operands<false, __VA_ARGS__, true, true>(record, arena);   \
	}
TC_SUMS_OPERANDS_LIST(TC_SUMS_OPERANDS)
TC_SUMS_OPERANDS_LIST(TC_SUMS_SPREAD_OPERANDS)
#undef TC_SUMS_SPREAD_OPERANDS
#undef TC_SUMS_OPERANDS
#endif
#undef TC_OPERANDS_LIST
#undef TC_SHARED_LANE_OPERANDS_LIST
#undef TC_SHARED_LANE_OPERANDS_WIDTH
#undef TC_LANE_OPERANDS_WIDTH
#undef TC_SUMS_OPERANDS_LIST
#undef TC_SUMS_OPERANDS_WIDTH
#undef TC_LANE_OPERANDS
#undef TC_SPLIT_OPERANDS_WIDTH
#if !defined(EXL3_TC_MOE_KEEP_PAIRS_MODULE) && \
	!defined(EXL3_TC_MOE_WIDE_ROTATION_MODULE)
/* research (31/32, 13 Dec 2026): the short spread shared lane operands with prefetch blocks after their own (the gate
 * and up weights into L2): exl3_tc_operands_short_i8x2l_s_o8_pf and the integer sums' _sx_o8_pf */
#define TC_SPREAD_OPERANDS_PREFETCH(integer_sums, name)                        \
	extern "C" __global__ void __launch_bounds__(TC_MOE_SPREAD_THREADS)    \
		name(struct exl3_tc_record record, unsigned char *arena)       \
	{                                                                      \
		const uint32_t own_blocks =                                    \
			1u + record.row_count * (uint32_t)TC_MOE_SPREAD_PARTS; \
		if (blockIdx.x >= own_blocks)                                  \
			tc_prefetch_weights<false>(record, arena,              \
						   blockIdx.x - own_blocks);   \
		else                                                           \
			tc_operands<false, TC_MOE_HIDDEN,                      \
				    EXL3_TC_GATE_UP_SLICES, false,             \
				    EXL3_TC_FORM_I8X2, 0, EXL3_TC_LANE_TILES,  \
				    true, true, integer_sums>(record, arena);  \
	}
TC_SPREAD_OPERANDS_PREFETCH(false, exl3_tc_operands_short_i8x2l_s_o8_pf)
TC_SPREAD_OPERANDS_PREFETCH(true, exl3_tc_operands_short_i8x2l_sx_o8_pf)
#undef TC_SPREAD_OPERANDS_PREFETCH
/* research (I1): the fused activation's operands, the short shared rows' with each pair's arrived blocks zeroed:
 * exl3_tc_operands_short_i8x2l_sf and spread _sf_o8; the empty activation launch of a fused call */
#define TC_FUSED_OPERANDS(spread, name)                                      \
	extern "C" __global__ void __launch_bounds__(                        \
		spread ? TC_MOE_SPREAD_THREADS : TC_MOE_ROUTE_THREADS)       \
		name(struct exl3_tc_record record, unsigned char *arena)     \
	{                                                                    \
		tc_operands<false, TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES,    \
			    false, EXL3_TC_FORM_I8X2, 0, EXL3_TC_LANE_TILES, \
			    true, spread, false, true>(record, arena);       \
	}
TC_FUSED_OPERANDS(false, exl3_tc_operands_short_i8x2l_sf)
TC_FUSED_OPERANDS(true, exl3_tc_operands_short_i8x2l_sf_o8)
#undef TC_FUSED_OPERANDS
/* research (I3c): the fused combine's operands, the shared rows' with each (row, H128 block)'s down arrivals set:
 * exl3_tc_operands_{short,long}_i8x2l_sc (P2's plain), short _sxc (its integer sums zeroed), spread _o8 */
#define TC_COMBINE_OPERANDS(scale_k, split, spread, integer_sums, name)        \
	extern "C" __global__ void __launch_bounds__(                          \
		spread ? TC_MOE_SPREAD_THREADS : TC_MOE_ROUTE_THREADS)         \
		name(struct exl3_tc_record record, unsigned char *arena)       \
	{                                                                      \
		tc_operands<false, scale_k, split, false, EXL3_TC_FORM_I8X2,   \
			    0, EXL3_TC_LANE_TILES, true, spread, integer_sums, \
			    false, true>(record, arena);                       \
	}
TC_COMBINE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, false, false,
		    exl3_tc_operands_short_i8x2l_sc)
TC_COMBINE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, true, false,
		    exl3_tc_operands_short_i8x2l_sc_o8)
TC_COMBINE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, false, true,
		    exl3_tc_operands_short_i8x2l_sxc)
TC_COMBINE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, true, true,
		    exl3_tc_operands_short_i8x2l_sxc_o8)
TC_COMBINE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, false, false,
		    exl3_tc_operands_long_i8x2l_sc)
#undef TC_COMBINE_OPERANDS
extern "C" __global__ void exl3_tc_fused_none(struct exl3_tc_record,
					      unsigned char *)
{
}

/* research (I1, 13 Dec 2026): the fused activation of a block's output set (tc_products' fused: the quad's gate quarter
 * and up quarter of one job and column group, each one int64 an output at slice 0, stored before the block's barrier):
 * a warp a row of the job, tc_moe_activate_pair's integer arithmetic for the column group's H128 block (the same
 * operations in the same order), its rounded values and peak to TC_FUSED_ROUNDED_SLICE and TC_FUSED_PEAK_SLICE, then
 * the pair's arrived blocks (tc_fused_counts, zeroed by the _sf operands): the last block takes the row's peak and
 * stores every block's I8X2 bytes and the down steps as the activation does. The same bytes, no activation. */
__device__ __forceinline__ void
tc_fused_activate(const struct exl3_tc_record &record, unsigned char *arena,
		  const struct tc_workspace &w,
		  const struct expert_job_record &job, int column_group)
{
	constexpr int slices = (int)EXL3_TC_GATE_UP_SLICES,
		      down_slices = (int)EXL3_TC_DOWN_SLICES;
	const int lane = threadIdx.x & TC_MOE_LANE_MASK;
	const int64_t inner = record.intermediate,
		      slice_stride = w.pairs * inner;
	const int row_blocks = (int)(inner / TC_MOE_TRANSFORM);
	const uint32_t width = tc_job_width<false>(record, job);
	/* FITQ's matrices alone, in a card's order (exl3_storage.h): the row scales, svh, then the down's suh */
	const float *const gate_rows =
		tc_moe_fitq_row_scales(arena + job.gate_offset, TC_MOE_HIDDEN,
				       width, (int)record.bits_x2);
	const float *const up_rows =
		tc_moe_fitq_row_scales(arena + job.up_offset, TC_MOE_HIDDEN,
				       width, (int)record.bits_x2);
	const __half *const gate_svh = (const __half *)(gate_rows + width);
	const __half *const up_svh = (const __half *)(up_rows + width);
	const __half *const down_suh =
		(const __half *)(tc_moe_fitq_row_scales(
					 arena + job.down_offset, width,
					 TC_MOE_HIDDEN,
					 (int)tc_down_bits_x2<0>(record)) +
				 TC_MOE_HIDDEN) +
		TC_MOE_HIDDEN;
	const double limit = (double)record.activation_limit;
	float *const rounded_values =
		w.gate + TC_FUSED_ROUNDED_SLICE * slice_stride;
	float *const peaks = w.gate + TC_FUSED_PEAK_SLICE * slice_stride;
	uint32_t *const counts = tc_fused_counts(w, record.intermediate);
	const int64_t base = (int64_t)column_group * TC_MOE_TRANSFORM + lane;
	for (int row = threadIdx.x >> TC_MOE_WARP_SHIFT;
	     row < (int)job.row_count;
	     row += TC_MOE_LANE_THREADS / TC_MOE_WARP) {
		const int64_t pair = job.pair_index[row];
		const double step =
			(double)w.gate_up_unscale
				[tc_moe_operand_place<PAIRS_PER_ROW>(
					 pair, TC_MOE_OPERAND_PROJECTIONS, 0) *
				 slices];
		float gate_scale[TC_MOE_LANE_VALUES],
			up_scale[TC_MOE_LANE_VALUES],
			down_scale[TC_MOE_LANE_VALUES];
		double gate_value[TC_MOE_LANE_VALUES],
			up_value[TC_MOE_LANE_VALUES], value[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			gate_scale[index] = __half2float(
				gate_svh[base + TC_MOE_WARP * index]);
			up_scale[index] = __half2float(
				up_svh[base + TC_MOE_WARP * index]);
			down_scale[index] = __half2float(
				down_suh[base + TC_MOE_WARP * index]);
			const int64_t at =
				pair * inner + base + TC_MOE_WARP * index;
			const double gate_sum = __dmul_rn(
				(double)__ldcg((const long long *)w.gate + at),
				step);
			const double up_sum = __dmul_rn(
				(double)__ldcg((const long long *)w.up + at),
				step);
			gate_value[index] = __dmul_rn(
				gate_sum,
				(double)__ldg(gate_rows + base +
					      TC_MOE_WARP * index) *
					(1.0 / EXL3_FITQ_CENTRE_DENOMINATOR));
			up_value[index] = __dmul_rn(
				up_sum,
				(double)__ldg(up_rows + base +
					      TC_MOE_WARP * index) *
					(1.0 / EXL3_FITQ_CENTRE_DENOMINATOR));
		}
		tc_moe_hadamard(gate_value, lane);
		tc_moe_hadamard(up_value, lane);
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			double gated = __dmul_rn(gate_value[index],
						 (double)gate_scale[index]);
			double upped = __dmul_rn(up_value[index],
						 (double)up_scale[index]);
			value[index] = 0.0;
			if (base + TC_MOE_WARP * index < inner) {
				if (limit > 0.0) {
					gated = fmin(gated, limit);
					upped = fmin(fmax(upped, -limit),
						     limit);
				}
				value[index] = __dmul_rn(
					__dmul_rn(tc_moe_silu(gated), upped),
					(double)down_scale[index]);
			}
		}
		tc_moe_hadamard(value, lane);
		float rounded[TC_MOE_LANE_VALUES];
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
			rounded[index] = __double2float_rn(value[index]);
			__stcg(rounded_values + pair * inner + base +
				       TC_MOE_WARP * index,
			       rounded[index]);
		}
		const float peak = tc_moe_warp_peak(rounded);
		if (lane == 0)
			__stcg(peaks + pair * row_blocks + column_group, peak);
		/* the block's values before its arrival; the last arrival reads every block's after it */
		__threadfence();
		__syncwarp();
		uint32_t arrived = 0u;
		if (lane == 0)
			arrived = atomicAdd(counts + pair, 1u);
		arrived = __shfl_sync(TC_MOE_FULL_MASK, arrived, 0);
		if (arrived != (uint32_t)row_blocks - 1u)
			continue;
		__threadfence();
		float row_peak = 0.0f;
		for (int block = 0; block < row_blocks; block++)
			row_peak = fmaxf(
				row_peak,
				__ldcg(peaks + pair * row_blocks + block));
		__half *const high =
			w.down_halves + pair * TC_MOE_HI_LO_ROWS * inner;
		for (int block = 0; block < row_blocks; block++) {
			float values[TC_MOE_LANE_VALUES];
#pragma unroll
			for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
				values[index] =
					__ldcg(rounded_values + pair * inner +
					       block * TC_MOE_TRANSFORM + lane +
					       TC_MOE_WARP * index);
			tc_moe_store_bytes<EXL3_TC_FORM_I8X2,
					   EXL3_TC_LANE_TILES>(
				values, lane, block * TC_MOE_TRANSFORM,
				tc_moe_int8_inverse(row_peak), high,
				high + inner);
		}
		if (lane < down_slices)
			w.down_unscale[pair * down_slices + lane] =
				tc_moe_int8_step<EXL3_TC_FORM_I8X2>(row_peak);
	}
}

/* research (I3c): tc_combine's task (row, H128 block first_column) by one warp, each lane its outputs (lane + 32
 * index): the routes in slot order, each live one's value (tc_moe_route_value of its down partials, read from L2) times
 * its weight added by the same FMA in FP64, rounded once, the shared expert's row added as tc_combine does. The same
 * bytes. */
template <int slices>
__device__ __forceinline__ void
tc_combine_task(const struct exl3_tc_record &record, unsigned char *arena,
		const struct tc_workspace &w, int64_t row, int64_t first_column,
		int lane)
{
	float *const output = (float *)(arena + record.output_offset);
	uint16_t *const shared = (uint16_t *)(arena + record.shared_offset);
	double sum[TC_MOE_LANE_VALUES];
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
		sum[index] = 0.0;
	for (int route = 0; route < (int)PAIRS_PER_ROW; route++) {
		const int64_t pair = row * PAIRS_PER_ROW + route;
		const struct exl3_tc_by_pair entry = w.by_pair[pair];
		if (entry.is_routed == 0u)
			continue;
		float partial[slices][TC_MOE_LANE_VALUES];
#pragma unroll
		for (int slice = 0; slice < slices; slice++)
#pragma unroll
			for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
				partial[slice][index] = __ldcg(
					w.down +
					slice * w.pairs * TC_MOE_HIDDEN +
					pair * TC_MOE_HIDDEN + first_column +
					lane + TC_MOE_WARP * index);
		double value[TC_MOE_LANE_VALUES];
		tc_moe_route_value<slices>(
			partial, first_column,
			(const __half *)(arena + entry.svh_offset), lane,
			value);
		const double weight = (double)entry.route_weight;
#pragma unroll
		for (int index = 0; index < TC_MOE_LANE_VALUES; index++)
			sum[index] = __fma_rn(value[index], weight, sum[index]);
	}
#pragma unroll
	for (int index = 0; index < TC_MOE_LANE_VALUES; index++) {
		const int64_t place = row * TC_MOE_HIDDEN + first_column +
				      lane + TC_MOE_WARP * index;
		const float value = __double2float_rn(sum[index]);
		if (record.shared_sum != 0u)
			shared[place] = (uint16_t)linear_bfloat16_bits(
				__fadd_rn(value, linear_bfloat16_value(
							 shared[place])));
		else
			output[place] = value;
	}
}
/* research (I3c): a down item's arrival (its partials stored) at its column group's H128 block of each of its job's
 * rows: the count of the row's block down by one (tc_combine_counts, set by the _sc/_sxc operands); the item's warp
 * finishes each block it counted last (tc_combine_task) */
template <int slices>
__device__ __forceinline__ void
tc_combine_arrive(const struct exl3_tc_record &record, unsigned char *arena,
		  const struct tc_workspace &w,
		  const struct expert_job_record &job, int rows,
		  int column_group, int lane)
{
	__threadfence();
	__syncwarp();
	const int64_t row =
		lane < rows ? (int64_t)job.pair_index[lane] / PAIRS_PER_ROW : 0;
	const bool last =
		lane < rows &&
		atomicSub(tc_combine_counts(w, record.intermediate) +
				  row * TC_COMBINE_BLOCKS + column_group,
			  1u) == 1u;
	uint32_t finishing = __ballot_sync(TC_MOE_FULL_MASK, last);
	if (finishing == 0u)
		return;
	__threadfence();
	while (finishing != 0u) {
		const int leader = __ffs(finishing) - 1;
		finishing &= finishing - 1u;
		tc_combine_task<slices>(
			record, arena, w,
			__shfl_sync(TC_MOE_FULL_MASK, row, leader),
			(int64_t)column_group * TC_MOE_TRANSFORM, lane);
	}
}

/* a products loop's item index: lane tiles' calls (decode rows, a TC call's jobs) count their items in 32 bits; a
 * 64-bit index and its division call spilled under the 128-register cap */
template <bool narrow_index> struct tc_item_index {
	typedef int64_t type;
};
template <> struct tc_item_index<true> {
	typedef int type;
};

/* n / d for 0 <= n < 2^31 and d fixed across the items' loop: the high word of n times floor(2^32 / d) + 1 is the
 * quotient or one more (n (m - 2^32 / d) / 2^32 < 1 / 2), one less where the remainder came out negative; d a power
 * of two: m = 2^32 / d, exact; d = 1: n. The same quotient and remainder as the division. multiplied false: the
 * division itself (no multiplier held across the loop). */
template <bool multiplied> struct tc_divisor {
	uint32_t divisor, multiplier;
	__device__ __forceinline__ explicit tc_divisor(uint32_t d)
		: divisor(d)
		, multiplier(multiplied && d > 1u ? UINT32_MAX / d + 1u : 0u)
	{
	}
	__device__ __forceinline__ uint32_t quotient(uint32_t n,
						     uint32_t &remainder) const
	{
		if constexpr (!multiplied) {
			const uint32_t q = n / divisor;
			remainder = n - q * divisor;
			return q;
		}
		uint32_t q = divisor > 1u ? __umulhi(n, multiplier) : n;
		int rest = (int)(n - q * divisor);
		if (rest < 0) {
			q -= 1u;
			rest += (int)divisor;
		}
		remainder = (uint32_t)rest;
		return q;
	}
};

/* ---- research (I3b, 13 Dec 2026): the glue fusion, a short call's operands in its gate/up launch ----
 * The gate/up entries _g (exl3_tc.c: pointer pass 44's calls of TC_GLUE_MOST_ROWS rows at most) run the operands'
 * roles in their first blocks, tc_operands' code and arithmetic: block 0 the job layout with all its threads, blocks 1
 * to rows x TC_MOE_SPREAD_PARTS a spread part by their first TC_MOE_SPREAD_THREADS threads (their barriers on
 * TC_MOE_ROLE_BARRIER); every warp then puts its share of the routed gate and up trellises' first
 * TC_GLUE_PREFETCH_BYTES in L2 (tc_prefetch_weights' order), and every block waits for the roles before its products:
 * the same operands, the same products, the same bits, the operands' launch an empty one. The flag:
 * per kind a ticket count and an arrival count in module memory that only grow. A launch adds exactly
 * TC_GLUE_LAUNCH_TICKETS tickets (each block one, block 0 the rest) and TC_GLUE_LAUNCH_ARRIVALS arrivals (each spread
 * part one, the job layout the rest), so a block's ticket over TC_GLUE_LAUNCH_TICKETS is the launch's epoch in any
 * order, and its roles are done when the arrivals reach the next epoch's first: no reset, any number of replays. A
 * role posts its arrival after its threads' barrier by a fence and a gpu-scope release; a block's thread 0 reads it by
 * a gpu-scope acquire, then a fence and the block's barrier before any operand is read. The host launches
 * an _g entry only when the card holds its whole grid at once (backend kernel_resident_blocks); a role's
 * blocks are the lowest, so a block that waits only waits for blocks dispatched before it. One call at a time on a
 * card's module (the workspace's rule). */
#define TC_GLUE_KINDS 2
#define TC_GLUE_OPERANDS 0
#define TC_GLUE_ACTIVATION \
	1 /* research I3a: the activation's roles in the down's _g entries */
#define TC_GLUE_LAUNCH_TICKETS (1ull << 32) /* more than any grid */
#define TC_GLUE_LAUNCH_ARRIVALS (1ull << 32) /* more than any role count */
#define TC_GLUE_POLL_NANOSECONDS 64u
#define TC_GLUE_PREFETCH_BYTES \
	(8ull << 20) /* the operands' ~6 us at ~1 TB/s, and some */
__device__ unsigned long long tc_glue_tickets[TC_GLUE_KINDS];
__device__ unsigned long long tc_glue_arrivals[TC_GLUE_KINDS];
/* The launch's epoch of a kind, for every thread of the block (thread 0 takes the block's tickets) */
template <int kind>
__device__ __forceinline__ unsigned long long tc_glue_epoch()
{
	__shared__ unsigned long long epoch;
	if (threadIdx.x == 0)
		epoch = atomicAdd(&tc_glue_tickets[kind],
				  blockIdx.x == 0 ? TC_GLUE_LAUNCH_TICKETS -
							    (gridDim.x - 1u) :
						    1ull) /
			TC_GLUE_LAUNCH_TICKETS;
	__syncthreads();
	return epoch;
}
/* A role's arrivals, by its thread 0 after its threads' barrier: their stores before, by a fence and a release */
template <int kind>
__device__ __forceinline__ void tc_glue_arrive(unsigned long long count)
{
	__threadfence();
	asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(
			     &tc_glue_arrivals[kind]),
		     "l"(count)
		     : "memory");
}
/* Every thread of the block, once the launch's roles of a kind are done */
template <int kind>
__device__ __forceinline__ void tc_glue_wait(unsigned long long epoch)
{
	if (threadIdx.x == 0) {
		const unsigned long long done =
			(epoch + 1ull) * TC_GLUE_LAUNCH_ARRIVALS;
		for (;;) {
			unsigned long long arrived;
			asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
				     : "=l"(arrived)
				     : "l"(&tc_glue_arrivals[kind])
				     : "memory");
			if (arrived >= done)
				break;
			__nanosleep(TC_GLUE_POLL_NANOSECONDS);
		}
		__threadfence();
	}
	__syncthreads();
}
/* A warp's share of the routed gate and up trellises' (down: the down's) first TC_GLUE_PREFETCH_BYTES to L2
 * (tc_prefetch_weights' lines, the grid's warps a line a lane in turn); no byte changes */
template <bool down>
__device__ __forceinline__ void
tc_glue_prefetch_weights(const struct exl3_tc_record &record,
			 const unsigned char *arena)
{
	const struct expert_job_record *const jobs =
		(const struct expert_job_record *)(arena + record.jobs_offset);
	const uint32_t lane = threadIdx.x % TC_MOE_WARP;
	uint32_t routed = 0u;
	for (;;) {
		const uint32_t job = routed + lane,
			       empty = __ballot_sync(
				       TC_MOE_FULL_MASK,
				       job >= record.job_capacity ||
					       jobs[job].row_count == 0u);
		if (empty != 0u) {
			routed += (uint32_t)__ffs((int)empty) - 1u;
			break;
		}
		routed += TC_MOE_WARP;
	}
	const uint64_t projections =
			       down ? 1u : (uint64_t)TC_MOE_OPERAND_PROJECTIONS,
		       matrices = (uint64_t)routed * projections,
		       lines = min(tc_trellis_bytes(TC_MOE_HIDDEN,
						    record.intermediate,
						    record.bits_x2) /
					   TC_PREFETCH_LINE_BYTES * matrices,
				   (uint64_t)(TC_GLUE_PREFETCH_BYTES /
					      TC_PREFETCH_LINE_BYTES)),
		       warps = (uint64_t)gridDim.x * (blockDim.x / TC_MOE_WARP);
	for (uint64_t line =
		     ((uint64_t)blockIdx.x * (blockDim.x / TC_MOE_WARP) +
		      threadIdx.x / TC_MOE_WARP) *
			     TC_MOE_WARP +
		     lane;
	     line < lines; line += warps * TC_MOE_WARP) {
		const uint64_t matrix = line % matrices;
		const struct expert_job_record &job =
			jobs[matrix / projections];
		const uint64_t offset = down ? job.down_offset :
					matrix % projections != 0u ?
					       job.up_offset :
					       job.gate_offset;
		asm volatile("prefetch.global.L2 [%0];" ::"l"(
			arena + offset +
			line / matrices * TC_PREFETCH_LINE_BYTES));
	}
}
/* The operands' roles, the prefetch and the wait, before an _g entry's products */
__device__ __forceinline__ void
tc_glue_operands(const struct exl3_tc_record &record, unsigned char *arena)
{
	const unsigned long long epoch = tc_glue_epoch<TC_GLUE_OPERANDS>();
	const uint32_t parts = record.row_count * (uint32_t)TC_MOE_SPREAD_PARTS;
	if (blockIdx.x == 0) {
		tc_operands<false, TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, false,
			    EXL3_TC_FORM_I8X2, 0, EXL3_TC_LANE_TILES, true,
			    true>(record, arena);
		__syncthreads();
		if (threadIdx.x == 0)
			tc_glue_arrive<TC_GLUE_OPERANDS>(
				TC_GLUE_LAUNCH_ARRIVALS - parts);
	} else if (blockIdx.x <= parts &&
		   threadIdx.x < (uint32_t)TC_MOE_SPREAD_THREADS) {
		tc_operands<false, TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, false,
			    EXL3_TC_FORM_I8X2, 0, EXL3_TC_LANE_TILES, true,
			    true, false, false, false, TC_MOE_SPREAD_THREADS>(
			record, arena);
		tc_moe_sync<TC_MOE_SPREAD_THREADS>();
		if (threadIdx.x == 0)
			tc_glue_arrive<TC_GLUE_OPERANDS>(1ull);
	}
	tc_glue_prefetch_weights<false>(record, arena);
	tc_glue_wait<TC_GLUE_OPERANDS>(epoch);
}

/* research (47/48, 13 Dec 2026: the gate/up's r64 tail, ncu18's SM active cycles max/avg 1.27 against
 * theirs' 1.04, nsys11's gate/up node +97 us at K2.5 r64): the quad spread's block ranges by cost, not by count. An
 * output set's cost is its job's: one plane (TC_MOE_GROUP_ROWS rows and under) or both group halves (47: twice one
 * plane's, 48: 3/2); block b's range starts at the first set whose cost before it reaches b x the total / blocks. The
 * same items, the same stored sums, any order: the same bits. */
#define TC_RANGES_EQUAL 1 /* I13's equal counts (block_ranges true) */
#define TC_RANGES_COST 2
#define TC_RANGES_COST_LOW 3
#define TC_RANGE_PLANE_COST 2u
#define TC_RANGE_HALVES_COST 4u
#define TC_RANGE_HALVES_COST_LOW 3u
template <int block_ranges>
__device__ __forceinline__ uint32_t tc_range_job_cost(uint32_t rows)
{
	return rows <= TC_MOE_GROUP_ROWS      ? TC_RANGE_PLANE_COST :
	       block_ranges == TC_RANGES_COST ? TC_RANGE_HALVES_COST :
						TC_RANGE_HALVES_COST_LOW;
}
/* The first output set of the cost range starting at target (in set costs): the warp's lanes hold a contiguous chunk
 * of the jobs each (own: its cost, before: the costs of the lanes before it); the crossing lane walks its chunk */
template <int block_ranges>
__device__ __forceinline__ uint64_t
tc_cost_range_start(const struct expert_job_record *jobs, uint32_t first_job,
		    uint32_t last_job, uint32_t own, uint32_t before,
		    uint32_t job_count, uint64_t sets_per_job, uint64_t target)
{
	const uint32_t crossing =
		__ballot_sync(TC_MOE_FULL_MASK,
			      ((uint64_t)before + own) * sets_per_job > target);
	if (crossing == 0u)
		return (uint64_t)job_count * sets_per_job;
	const int owner = __ffs((int)crossing) - 1;
	uint64_t start = 0u;
	if ((int)(threadIdx.x % TC_MOE_WARP) == owner) {
		uint64_t cost = (uint64_t)before * sets_per_job;
		for (uint32_t job = first_job; job < last_job; job++) {
			const uint64_t each = tc_range_job_cost<block_ranges>(
				jobs[job].row_count);
			if (cost + each * sets_per_job > target) {
				start = (uint64_t)job * sets_per_job +
					(target - cost + each - 1u) / each;
				break;
			}
			cost += each * sets_per_job;
		}
	}
	return __shfl_sync(TC_MOE_FULL_MASK, start, owner);
}
/* This block's cost range [first, last) of output sets, every warp its own: a lane's contiguous chunk of the jobs'
 * costs, one warp scan, then each end's crossing */
template <int block_ranges>
__device__ __forceinline__ void
tc_cost_ranges(const struct expert_job_record *jobs, uint32_t job_count,
	       uint64_t sets_per_job, uint64_t *first, uint64_t *last)
{
	const uint32_t lane = threadIdx.x % TC_MOE_WARP,
		       chunk = (job_count + TC_MOE_WARP - 1u) / TC_MOE_WARP,
		       first_job = min(lane * chunk, job_count),
		       last_job = min(first_job + chunk, job_count);
	uint32_t own = 0u;
	for (uint32_t job = first_job; job < last_job; job++)
		own += tc_range_job_cost<block_ranges>(jobs[job].row_count);
	uint32_t before = own;
#pragma unroll
	for (int distance = 1; distance < TC_MOE_WARP; distance <<= 1) {
		const uint32_t other =
			__shfl_up_sync(TC_MOE_FULL_MASK, before, distance);
		if ((int)lane >= distance)
			before += other;
	}
	const uint64_t total = (uint64_t)__shfl_sync(TC_MOE_FULL_MASK, before,
						     TC_MOE_WARP - 1) *
			       sets_per_job;
	before -= own;
	*first = tc_cost_range_start<block_ranges>(
		jobs, first_job, last_job, own, before, job_count, sets_per_job,
		(uint64_t)blockIdx.x * total / gridDim.x);
	*last = tc_cost_range_start<block_ranges>(
		jobs, first_job, last_job, own, before, job_count, sets_per_job,
		(uint64_t)(blockIdx.x + 1u) * total / gridDim.x);
}
/* ---- products: warp items (job, projection, K slice, column group), column groups fastest ----
 * mixed: a narrow job's gate/up column groups past its width exit and its trellis rows hold its own column tiles; its
 * down items run narrow_k_steps k steps a slice (the slice count of the 640 shape). item_slices 2: an item two
 * adjacent slices (tc_moe_item), the warps' stashes behind the rings in the dynamic shared memory. order: FITQ's
 * I8X2 k order (exl3_tc_records.h enum exl3_tc_k_order; lane tiles: tc_moe_lane_item, no ring); rolled: the lane
 * items' passes rolled, for two blocks a multiprocessor (tc_moe_lane_item's); shared_rows: the gate/up launch of a
 * call whose operands are its rows' (exl3_tc_entries.shared_gate_up_rows, tc_operands'): a lane item's B operand its
 * row's (tc_moe_lane_item's shared_pairs; the host never launches it for the down pass). pointer_passes: the rolled
 * lane stream's passes at running pointers (tc_moe_lane_item's); A4NX's I8X2 in the fragment order: its ring steps at
 * running pointers (tc_moe_item's pointer_steps). lean_pass: the lean items' non-shared entries run one of two bodies
 * by record.pass, each with its pass a constant (TC_LEAN_GATE_UP_PASS, TC_LEAN_DOWN_PASS): the items' digits divide by
 * constants, the down's K tiles its slices' (2 at the short forms' 20 and 16 steps, 1 at the long 40 and 32: the
 * host names the entry by intermediate / its steps) and the columns the hidden width's; the same items, the same
 * bits. */
template <int k_steps, int narrow_k_steps, int bits_x2, int codebook,
	  bool mixed, int item_slices = 1, int form = EXL3_TC_FORM_F16,
	  int order = EXL3_TC_FRAGMENT_ORDER, bool rolled = false,
	  bool shared_rows = false, bool pointer_passes = false,
	  bool lean_items = false, int lean_pass = TC_RUNTIME_PASS,
	  int integer_sums = 0, bool paired_down = false,
	  int load_form = TC_MOE_LOAD_LDG, bool fused = false,
	  bool combine = false, int block_ranges = 0,
	  int block_warps = TC_MOE_LANE_THREADS / TC_MOE_WARP,
	  int down_store = TC_DOWN_STORE_PLAIN>
__device__ __forceinline__ void tc_products(const struct exl3_tc_record &record,
					    unsigned char *arena)
{
	constexpr int shared_pairs = shared_rows ? (int)PAIRS_PER_ROW : 0;
	static_assert(!shared_rows || order == EXL3_TC_LANE_TILES ||
			      order == EXL3_TC_LANE_STREAM,
		      "shared operand rows: the lane forms");
	constexpr bool natural = order == EXL3_TC_NATURAL_ORDER,
		       stream = order == EXL3_TC_LANE_STREAM,
		       lane_tiles = order == EXL3_TC_LANE_TILES || stream;
	static_assert(
		order == EXL3_TC_FRAGMENT_ORDER ||
			(codebook == EXL3_CODEBOOK_FITQ &&
			 form == EXL3_TC_FORM_I8X2 && !mixed &&
			 item_slices == 1),
		"the natural k order and lane tiles: FITQ's I8X2 base forms");
	static_assert(item_slices == 1 || !mixed, "two slices an item: the base forms");
	static_assert(form == EXL3_TC_FORM_F16 || !mixed,
		      "an INT8 form: the base forms");
	constexpr int wide_tiles = (int)EXL3_TC_MOE_WIDE_SLICE / TC_MOE_TILE;
	constexpr int narrow_tiles =
		(int)EXL3_TC_MOE_NARROW_SLICE / TC_MOE_TILE;
	static_assert(!mixed || k_steps == narrow_k_steps ||
			      (wide_tiles / k_steps ==
				       narrow_tiles / narrow_k_steps &&
			       narrow_tiles % narrow_k_steps == 0),
		      "a narrow down job keeps the slice count");
	extern __shared__ __align__(TC_SHARED_ALIGNMENT) unsigned char products_rings[];
	constexpr int column_tiles = TC_MOE_COLUMN_TILES;
	const struct tc_workspace w = tc_workspace_of(record, arena);
	const struct expert_job_record *jobs =
		(const struct expert_job_record *)(arena + record.jobs_offset);
	/* shared rows: the gate/up pass alone (a constant pass); lean_pass: the entry's body of one pass */
	static_assert(lean_pass == TC_RUNTIME_PASS ||
			      (lean_items && !shared_rows && !mixed),
		      "a constant pass: the lean items' non-shared entries");
	const bool down = lean_pass != TC_RUNTIME_PASS ?
				  lean_pass == TC_LEAN_DOWN_PASS :
				  !shared_rows && record.pass != 0u;
	constexpr int lean_down_slices =
		k_steps == TWENTY_K_STEPS || k_steps == SIXTEEN_K_STEPS ?
			(int)EXL3_TC_DOWN_SLICES :
			1;
	struct tc_moe_products p;
	p.k_tiles = lean_pass == TC_LEAN_DOWN_PASS ?
			    lean_down_slices * k_steps :
			    (int)((down ? record.intermediate : TC_MOE_HIDDEN) /
				  TC_MOE_TILE);
	p.n_tiles = (int)((down ? TC_MOE_HIDDEN : record.intermediate) / TC_MOE_TILE);
	p.projections = down ? 1 : TC_MOE_OPERAND_PROJECTIONS;
	p.first_projection = down ? TC_DOWN_PROJECTION : 0;
	p.output = down ? w.down : w.gate;
	p.second_output = down ? NULL : w.up;
	p.slice_stride = w.pairs * (down ? TC_MOE_HIDDEN : (int64_t)record.intermediate);
	p.halves = down ? w.down_halves : w.gate_up_halves;
	p.unscale = down ? w.down_unscale : w.gate_up_unscale;
	const int lane = threadIdx.x & TC_MOE_LANE_MASK;
	const tc_moe_window<bits_x2, codebook, natural> window(lane);
	unsigned char *ring = products_rings + (threadIdx.x >> TC_MOE_WARP_SHIFT) *
						       tc_moe_ring_stages(column_tiles, bits_x2) *
						       tc_moe_step_bytes(column_tiles, bits_x2);
	float *const stash = (float *)(products_rings + tc_moe_ring_bytes(column_tiles, bits_x2) +
				       (threadIdx.x >> TC_MOE_WARP_SHIFT) * tc_moe_stash_bytes<column_tiles>());
	/* lean items of shared rows at the short slices (gate/up: the hidden width's 16): adjacent slices an item, its
	 * slices a turn of tc_moe_lane_item's (one item's digits, places and first loads for them): at most
	 * TC_MOE_LANE_ITEM_SLICES, halved while the items would fill less than TC_MOE_LANE_FILL_NUMERATOR /
	 * TC_MOE_LANE_FILL_DENOMINATOR of the warps (a call of 1 row: one slice an item; 2 rows: two; 4 rows on:
	 * four). The down's plain integer sums (L5, a constant down pass): every slice of the intermediate an item. */
	constexpr bool down_sums = integer_sums == TC_MOE_INTEGER_PLAIN &&
				   lean_pass == TC_LEAN_DOWN_PASS;
	/* paired_down (research P4, a constant down pass): the short down's two slices an item, each its own epilogue,
	 * halved by the fill rule below; K2.5's t20 keeps one slice an item (two spilled 4 bytes at 128 registers) */
	static_assert(!paired_down || (lean_pass == TC_LEAN_DOWN_PASS &&
				       integer_sums == 0),
		      "paired down items: the lean down pass, exact");
	/* research (P4): the down stores' sums (tc_moe_lane_item's down_store) the short down's two slices an item at
	 * every width and row count (no halving: the first slice's outputs wait in the stash for the second's) */
	constexpr bool down_sums_pair = down_store >= TC_DOWN_STORE_SUM_FLOAT;
	static_assert(
		down_store == TC_DOWN_STORE_PLAIN ||
			(lean_pass == TC_LEAN_DOWN_PASS && integer_sums == 0 &&
			 !paired_down && !combine &&
			 (!down_sums_pair ||
			  lean_down_slices == (int)EXL3_TC_DOWN_SLICES)),
		"the down stores (research P4): the lean down pass; the sums the short down's two slices");
	constexpr bool paired_slices =
		(paired_down && !(bits_x2 == EXL3_BITS_X2_K2_5 &&
				  k_steps == TWENTY_K_STEPS)) ||
		down_sums_pair;
	/* P2-long2: the long shared forms' plain integer sums, a scale group's TC_MOE_LONG_SPLIT slices an item */
	constexpr bool long_plain = integer_sums == TC_MOE_INTEGER_PLAIN &&
				    !down_sums && k_steps == FORTY_K_STEPS;
	constexpr int lane_slices = down_sums || paired_slices ?
					    lean_down_slices :
				    long_plain ? TC_MOE_LONG_SPLIT :
				    integer_sums == TC_MOE_INTEGER_QUAD_ONE ?
						 1 :
				    lane_tiles && lean_items && shared_rows &&
						    k_steps == TWENTY_K_STEPS ?
						 TC_MOE_LANE_ITEM_SLICES :
						 1;
	static_assert(
		down_sums || paired_slices ||
			EXL3_TC_MOE_HIDDEN / TC_MOE_TILE / k_steps %
					lane_slices ==
				0,
		"slices an item: whole items of the hidden width's slices");
	const int column_groups = p.n_tiles / column_tiles;
	static_assert(
		!fused || (integer_sums == TC_MOE_INTEGER_QUAD && shared_rows &&
			   lane_tiles && !mixed && k_steps == TWENTY_K_STEPS),
		"the fused activation (research I1): the short shared quad");
	static_assert(
		!combine || (lean_pass == TC_LEAN_DOWN_PASS && lane_tiles &&
			     integer_sums == 0 && !paired_down &&
			     column_tiles * TC_MOE_TILE == TC_MOE_TRANSFORM),
		"the fused combine (research I3c): the lean down, a column "
		"group an H128 block");
	/* research (I13, 13 Dec 2026): block_ranges, each block a contiguous range of the items (b x items / blocks
	 * on), its warps the range's items in turn, so one (slice, projection, job)'s column groups (one contiguous
	 * band run of the lane stream) stay in one block; the plain gate/up's sums are stored, in any order the same */
	static_assert(!block_ranges ||
			      (lane_tiles && shared_rows &&
			       (integer_sums == TC_MOE_INTEGER_PLAIN ||
				integer_sums == TC_MOE_INTEGER_QUAD_SPREAD) &&
			       !fused && !combine),
		      "block ranges (research I13): the plain or quad spread "
		      "shared gate/up");
	/* research (I7, 13 Dec 2026): block_warps, the warps of a block (their CTA shape: 4 warps, 4 blocks a
	 * multiprocessor, against 8 and 2); the same items, the same sums */
	static_assert(block_warps == TC_MOE_LANE_THREADS / TC_MOE_WARP ||
			      (block_warps == TC_MOE_QUARTER_WARPS &&
			       lane_tiles && shared_rows &&
			       integer_sums == TC_MOE_INTEGER_PLAIN && !fused &&
			       !combine),
		      "quarter blocks (research I7): the plain shared gate/up");
	typedef typename tc_item_index<lane_tiles>::type item_index;
	const item_index warps = (item_index)gridDim.x * block_warps;
	int item_lane_slices = lane_slices;
	/* plain integer sums: always the four slices (an item's sums at its first slice's place) */
	while (!tc_moe_plain(integer_sums) && !down_sums_pair &&
	       item_lane_slices > 1 &&
	       (item_index)(*w.count) * p.projections * (p.k_tiles / k_steps) *
			       column_groups * TC_MOE_LANE_FILL_DENOMINATOR <
		       warps * TC_MOE_LANE_FILL_NUMERATOR * item_lane_slices)
		item_lane_slices >>= 1;
	const int slices = p.k_tiles / k_steps / item_slices / item_lane_slices;
	const item_index per_job =
		(item_index)p.projections * slices * column_groups;
	const item_index items = (item_index)(*w.count) * per_job;
	constexpr int load = tc_moe_uses_ring(column_tiles, bits_x2) ? TC_MOE_LOAD_RING : TC_MOE_LOAD_WORDS;
	/* K3: the division (the multiplier, held across the items' loop, spills K3's shared rows at 128 registers) */
	const tc_divisor<bits_x2 != EXL3_BITS_X2_K3> column_divisor(
		(uint32_t)column_groups);
	/* the quad spread's block ranges (research qs + I13, 13 Dec 2026): whole output sets of TC_MOE_QUAD_WARPS
	 * items, so a block quarter's warps stay one set's */
	constexpr uint64_t range_unit =
		tc_moe_quad(integer_sums) ? TC_MOE_QUAD_WARPS : 1;
	/* research (47/48): the cost ranges' first and last output sets, each warp's own */
	static_assert(
		block_ranges < TC_RANGES_COST ||
			(tc_moe_quad(integer_sums) &&
			 block_warps == TC_MOE_LANE_THREADS / TC_MOE_WARP),
		"cost ranges (research 47/48): the quad spread's whole output sets");
	uint64_t cost_first = 0u, cost_last = 0u;
	if constexpr (block_ranges >= TC_RANGES_COST)
		tc_cost_ranges<block_ranges>(jobs, (uint32_t)*w.count,
					     (uint64_t)per_job / range_unit,
					     &cost_first, &cost_last);
	const item_index range_first =
		block_ranges >= TC_RANGES_COST ?
			(item_index)(cost_first * range_unit) :
		block_ranges ? (item_index)((uint64_t)blockIdx.x *
					    ((uint64_t)items / range_unit) /
					    gridDim.x * range_unit) :
			       (item_index)blockIdx.x * block_warps;
	const item_index range_last =
		block_ranges >= TC_RANGES_COST ?
			(item_index)(cost_last * range_unit) :
		block_ranges ? (item_index)((uint64_t)(blockIdx.x + 1) *
					    ((uint64_t)items / range_unit) /
					    gridDim.x * range_unit) :
			       items;
	const item_index item_step = block_ranges ? (item_index)block_warps :
						    warps;
	for (item_index item = range_first + (threadIdx.x >> TC_MOE_WARP_SHIFT);
	     item < range_last; item += item_step) {
		int job_index, column_group, slice, projection_index;
		if constexpr (lane_tiles && shared_rows &&
			      tc_moe_quad(integer_sums)) {
			/* the quad: the slice digit first (TC_MOE_QUAD_WARPS items an output set: a block quarter's
			 * warps, the warps' stride a multiple of four), then the column group's, projection, job. I11's
			 * one-slice items: the quarter's digit (slices 4 q to 4 q + 3) after the slice's */
			constexpr unsigned int quarters =
				integer_sums == TC_MOE_INTEGER_QUAD_ONE ?
					EXL3_TC_GATE_UP_SLICES /
						TC_MOE_QUAD_WARPS :
					1;
			uint32_t group_digit;
			const unsigned int quartered = (uint32_t)item /
						       TC_MOE_QUAD_WARPS,
					   set = quartered / quarters;
			if constexpr (fused) {
				/* research I1: the projection digit next (a block's two quarters: one output set's
				 * gate and up), then the column group's, job */
				projection_index =
					(int)(set %
					      (unsigned int)p.projections);
				job_index = (int)column_divisor.quotient(
					set / (unsigned int)p.projections,
					group_digit);
			} else {
				const unsigned int rest =
					column_divisor.quotient(set,
								group_digit);
				projection_index =
					(int)(rest %
					      (unsigned int)p.projections);
				job_index = (int)(rest /
						  (unsigned int)p.projections);
			}
			column_group = (int)group_digit;
			slice = (int)(quartered % quarters * TC_MOE_QUAD_WARPS +
				      (uint32_t)item % TC_MOE_QUAD_WARPS) *
				item_slices * item_lane_slices;
		} else if constexpr (lane_tiles && shared_rows) {
			/* shared rows (gate/up alone): unsigned digits, the column group's (the runtime divisor, by
			 * the loop's multiplier) first, the slice count and projections constants; the same items
			 * (the other lane forms keep three: K3's b2p would spill) */
			uint32_t group_digit;
			const unsigned int run = column_divisor.quotient(
						   (uint32_t)item, group_digit),
					   rest = run / (unsigned int)slices;
			column_group = (int)group_digit;
			slice = (int)(run - rest * (unsigned int)slices) *
				item_slices * item_lane_slices;
			projection_index =
				(int)(rest % (unsigned int)p.projections);
			job_index = (int)(rest / (unsigned int)p.projections);
		} else {
			job_index = (int)(item / per_job);
			int rest = (int)(item % per_job);
			column_group = rest % column_groups;
			rest /= column_groups;
			slice = rest % slices * item_slices * item_lane_slices;
			projection_index = rest / slices;
		}
		const struct expert_job_record &job = jobs[job_index];
		const int projection = p.first_projection + projection_index;
		const uint64_t matrix = projection == 0 ? job.gate_offset :
					projection == 1 ? job.up_offset :
							  job.down_offset;
		const uint16_t *trellis = (const uint16_t *)(arena + matrix);
		/* FITQ: the matrix's row scales (the base forms: its whole width) */
		const float *const row_scales =
			codebook == EXL3_CODEBOOK_FITQ ?
				tc_moe_fitq_row_scales(
					trellis,
					(int64_t)p.k_tiles * TC_MOE_TILE,
					(int64_t)p.n_tiles * TC_MOE_TILE,
					bits_x2) :
				nullptr;
		const int rows = (int)job.row_count;
		const int row_of = lane < rows ? (int)job.pair_index[lane] : 0;
		float *output = (projection_index == 0 ? p.output : p.second_output) + slice * p.slice_stride;
		int tiles_n = p.n_tiles;
		bool narrow = false;
		if constexpr (mixed) {
			const int width_tiles = (int)tc_job_width<mixed>(record, job) / TC_MOE_TILE;
			if (!down && column_group * column_tiles >= width_tiles)
				continue; /* a narrow expert's last column group */
			tiles_n = down ? p.n_tiles : width_tiles;
			narrow = down && width_tiles != p.k_tiles;
		}
		if (narrow) {
			if constexpr (mixed) {
				if (rows <= TC_MOE_GROUP_ROWS)
					tc_moe_item<1, column_tiles,
						    narrow_k_steps, bits_x2,
						    codebook, load>(
						p, projection_index, slice,
						row_of, rows, trellis, tiles_n,
						column_group * column_tiles,
						lane, window, ring, output);
				else
					tc_moe_item<TC_MOE_ROUTE_GROUPS,
						    column_tiles, narrow_k_steps,
						    bits_x2, codebook, load>(
						p, projection_index, slice,
						row_of, rows, trellis, tiles_n,
						column_group * column_tiles,
						lane, window, ring, output);
			}
		} else if constexpr (lane_tiles) {
			if (rows <= TC_MOE_GROUP_ROWS)
				tc_moe_lane_item<1, k_steps, bits_x2,
						 TC_MOE_LANE_OUTPUT_PAIRS,
						 stream, rolled, shared_pairs,
						 pointer_passes, lean_items,
						 lane_slices, integer_sums,
						 load_form, down_store>(
					p, projection_index, slice, row_of,
					rows, trellis, tiles_n,
					column_group * column_tiles, lane, 0,
					output, row_scales,
					item_lane_slices - 1);
			else { /* two n8 groups: each tile's outputs in two stretches, a loop's turns (one stretch's
				  code) */
				constexpr int pairs = TC_MOE_LANE_OUTPUT_PAIRS /
						      TC_GROUP_HALVES;
#pragma unroll 1
				for (int half = 0; half < TC_GROUP_HALVES;
				     half++)
					tc_moe_lane_item<
						TC_MOE_ROUTE_GROUPS, k_steps,
						bits_x2, pairs, stream, rolled,
						shared_pairs, pointer_passes,
						lean_items, lane_slices,
						integer_sums, load_form,
						down_store>(
						p, projection_index, slice,
						row_of, rows, trellis, tiles_n,
						column_group * column_tiles,
						lane, pairs * half, output,
						row_scales,
						item_lane_slices - 1);
			}
		} else if (tc_moe_one_plane(form) ||
			   rows <= TC_MOE_GROUP_ROWS) /* one plane: 8 rows a group */
			tc_moe_item<1, column_tiles, k_steps, bits_x2, codebook,
				    load, item_slices, form, natural, pointer_passes>(
				p, projection_index, slice, row_of, rows,
				trellis, tiles_n, column_group * column_tiles,
				lane, window, ring, output, stash, row_scales);
		else if constexpr (item_slices == TC_MOE_PAIRED_SLICES) {
			/* two n8 groups: the column group's halves in turn, each paired through the ring (whole tiles
			 * or the register path of K2's 256-byte half steps would spill) */
			constexpr int half_tiles = column_tiles / TC_GROUP_HALVES;
#pragma unroll 1
			for (int half = 0; half < TC_GROUP_HALVES; half++)
				tc_moe_item<TC_MOE_ROUTE_GROUPS, half_tiles,
					    k_steps, bits_x2, codebook,
					    TC_MOE_LOAD_RING,
					    TC_MOE_PAIRED_SLICES>(
					p, projection_index, slice, row_of,
					rows, trellis, tiles_n,
					column_group * column_tiles +
						half * half_tiles,
					lane, window, ring, output, stash);
		} else if constexpr (codebook == EXL3_CODEBOOK_FITQ &&
				     form == EXL3_TC_FORM_I8X2) {
			/* FITQ's I8X2, two n8 groups: the column group's halves in turn through the ring (half the
			 * sums live: two resident blocks a multiprocessor; each output tile's sums as the whole
			 * group's) */
			constexpr int half_tiles = column_tiles / TC_GROUP_HALVES;
#pragma unroll 1
			for (int half = 0; half < TC_GROUP_HALVES; half++)
				tc_moe_item<TC_MOE_ROUTE_GROUPS, half_tiles,
					    k_steps, bits_x2, codebook,
					    TC_MOE_LOAD_RING, 1, form, natural>(
					p, projection_index, slice, row_of,
					rows, trellis, tiles_n,
					column_group * column_tiles +
						half * half_tiles,
					lane, window, ring, output, nullptr,
					row_scales);
		} else if constexpr (!tc_moe_one_plane(form))
			tc_moe_item<TC_MOE_ROUTE_GROUPS, column_tiles, k_steps,
				    bits_x2, codebook, load, 1, form, natural, pointer_passes>(
				p, projection_index, slice, row_of, rows,
				trellis, tiles_n, column_group * column_tiles,
				lane, window, ring, output, nullptr,
				row_scales);
		if constexpr (combine)
			tc_combine_arrive<lean_down_slices>(record, arena, w,
							    job, rows,
							    column_group, lane);
		if constexpr (fused) {
			/* research I1: the block's gate and up quarters stored, the block finishes the output set */
			__syncthreads();
			tc_fused_activate(record, arena, w, job, column_group);
		}
	}
}

#define TC_PRODUCTS(k_steps, narrow_k_steps, bits_x2, codebook, mixed, name)    \
	extern "C" __global__ void __launch_bounds__(                           \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_OF(codebook))            \
		name(struct exl3_tc_record record, unsigned char *arena)        \
	{                                                                       \
		tc_products<k_steps, narrow_k_steps, bits_x2, codebook, mixed>( \
			record, arena);                                         \
	}
/* a width's forms: gate/up t20/t40, down t16/t32 (512) or t20/t40 (640); --exl3_expert_rotation: gate/up (record.pass
 * 0) at 640 with narrow jobs' column groups cut, down (pass 1) at 640 with narrow jobs' K steps; mul1's
 * exl3_tc_products_<form>_<width>[_m], A4NX's exl3_tc_products_<form>_a4nx_<width>[_m] */
#define TC_PRODUCTS_WIDTH(width, bits_x2, codebook, part)                      \
	TC_PRODUCTS(TWENTY_K_STEPS, TWENTY_K_STEPS, bits_x2, codebook, false,  \
		    exl3_tc_products_t20_##part##width)                        \
	TC_PRODUCTS(FORTY_K_STEPS, FORTY_K_STEPS, bits_x2, codebook, false,    \
		    exl3_tc_products_t40_##part##width)                        \
	TC_PRODUCTS(SIXTEEN_K_STEPS, SIXTEEN_K_STEPS, bits_x2, codebook,       \
		    false, exl3_tc_products_t16_##part##width)                 \
	TC_PRODUCTS(THIRTY_TWO_K_STEPS, THIRTY_TWO_K_STEPS, bits_x2, codebook, \
		    false, exl3_tc_products_t32_##part##width)                 \
	TC_PRODUCTS(TWENTY_K_STEPS, TWENTY_K_STEPS, bits_x2, codebook, true,   \
		    exl3_tc_products_t20_##part##width##_m)                    \
	TC_PRODUCTS(FORTY_K_STEPS, FORTY_K_STEPS, bits_x2, codebook, true,     \
		    exl3_tc_products_t40_##part##width##_m)                    \
	TC_PRODUCTS(TWENTY_K_STEPS, SIXTEEN_K_STEPS, bits_x2, codebook, true,  \
		    exl3_tc_products_t20n16_##part##width)                     \
	TC_PRODUCTS(FORTY_K_STEPS, THIRTY_TWO_K_STEPS, bits_x2, codebook,      \
		    true, exl3_tc_products_t40n32_##part##width)
EXL3_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_WIDTH, EXL3_CODEBOOK_MUL1, )
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_WIDTH, EXL3_CODEBOOK_A4NX, a4nx_)
/* FITQ: the base forms only (no rotation), exl3_tc_products_<form>_fitq_<width> */
#define TC_PRODUCTS_BASE_WIDTH(width, bits_x2, codebook, part)                \
	TC_PRODUCTS(TWENTY_K_STEPS, TWENTY_K_STEPS, bits_x2, codebook, false, \
		    exl3_tc_products_t20_##part##width)                       \
	TC_PRODUCTS(FORTY_K_STEPS, FORTY_K_STEPS, bits_x2, codebook, false,   \
		    exl3_tc_products_t40_##part##width)                       \
	TC_PRODUCTS(SIXTEEN_K_STEPS, SIXTEEN_K_STEPS, bits_x2, codebook,      \
		    false, exl3_tc_products_t16_##part##width)                \
	TC_PRODUCTS(THIRTY_TWO_K_STEPS, THIRTY_TWO_K_STEPS, bits_x2,          \
		    codebook, false, exl3_tc_products_t32_##part##width)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_BASE_WIDTH, EXL3_CODEBOOK_FITQ,
		 fitq_)
#undef TC_PRODUCTS_BASE_WIDTH
#undef TC_PRODUCTS_WIDTH
#undef TC_PRODUCTS
/* the experimental INT8 forms (enum exl3_tc_form), A4NX's and FITQ's base forms (FITQ: not I8_SPLIT):
 * exl3_tc_products_t{20,40,16,32}_{a4nx,fitq}_<width>_<form>; FITQ's I8X2 in the natural k order _i8x2n, in lane
 * tiles _i8x2l, in lane tiles over the lane stream _i8x2r */
#define TC_PRODUCTS_FORM(k_steps, bits_x2, codebook, form, order, name)    \
	extern "C" __global__ void __launch_bounds__(                      \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_OF_ORDER(order))    \
		name(struct exl3_tc_record record, unsigned char *arena)   \
	{                                                                  \
		tc_products<k_steps, k_steps, bits_x2, codebook, false, 1, \
			    form, order>(record, arena);                   \
	}
#define TC_PRODUCTS_FORM_WIDTH(width, bits_x2, codebook, part, form, order,  \
			       suffix)                                       \
	TC_PRODUCTS_FORM(TWENTY_K_STEPS, bits_x2, codebook, form, order,     \
			 exl3_tc_products_t20_##part##width##suffix)         \
	TC_PRODUCTS_FORM(FORTY_K_STEPS, bits_x2, codebook, form, order,      \
			 exl3_tc_products_t40_##part##width##suffix)         \
	TC_PRODUCTS_FORM(SIXTEEN_K_STEPS, bits_x2, codebook, form, order,    \
			 exl3_tc_products_t16_##part##width##suffix)         \
	TC_PRODUCTS_FORM(THIRTY_TWO_K_STEPS, bits_x2, codebook, form, order, \
			 exl3_tc_products_t32_##part##width##suffix)
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_FORM_WIDTH, EXL3_CODEBOOK_A4NX,
		 a4nx_, EXL3_TC_FORM_I8X2, EXL3_TC_FRAGMENT_ORDER, _i8x2)
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_FORM_WIDTH, EXL3_CODEBOOK_A4NX,
		 a4nx_, EXL3_TC_FORM_I8, EXL3_TC_FRAGMENT_ORDER, _i8)
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_FORM_WIDTH, EXL3_CODEBOOK_A4NX,
		 a4nx_, EXL3_TC_FORM_I8_SPLIT, EXL3_TC_FRAGMENT_ORDER, _i8s)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_FORM_WIDTH, EXL3_CODEBOOK_FITQ,
		 fitq_, EXL3_TC_FORM_I8X2, EXL3_TC_FRAGMENT_ORDER, _i8x2)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_FORM_WIDTH, EXL3_CODEBOOK_FITQ,
		 fitq_, EXL3_TC_FORM_I8X2, EXL3_TC_NATURAL_ORDER, _i8x2n)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_FORM_WIDTH, EXL3_CODEBOOK_FITQ,
		 fitq_, EXL3_TC_FORM_I8X2, EXL3_TC_LANE_TILES, _i8x2l)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_FORM_WIDTH, EXL3_CODEBOOK_FITQ,
		 fitq_, EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM, _i8x2r)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_FORM_WIDTH, EXL3_CODEBOOK_FITQ,
		 fitq_, EXL3_TC_FORM_I8, EXL3_TC_FRAGMENT_ORDER, _i8)
/* A4NX's I8X2 with its ring steps at running pointers (exl3_tc_entries.pointer_passes, tc_moe_item's pointer_steps):
 * exl3_tc_products_t{20,40,16,32}_a4nx_<width>_i8x2p */
#define TC_PRODUCTS_POINTERS(k_steps, bits_x2, name)                                                                 \
	extern "C" __global__ void __launch_bounds__(TC_MOE_LANE_THREADS,                                             \
						     TC_PRODUCT_BLOCKS_OF_ORDER(EXL3_TC_FRAGMENT_ORDER))              \
		name(struct exl3_tc_record record, unsigned char *arena)                                             \
	{                                                                                                             \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_A4NX, false, 1, EXL3_TC_FORM_I8X2,               \
			    EXL3_TC_FRAGMENT_ORDER, false, false, true>(record, arena);                               \
	}
#define TC_PRODUCTS_POINTERS_WIDTH(width, bits_x2, part)                                                              \
	TC_PRODUCTS_POINTERS(TWENTY_K_STEPS, bits_x2, exl3_tc_products_t20_##part##width##_i8x2p)                     \
	TC_PRODUCTS_POINTERS(FORTY_K_STEPS, bits_x2, exl3_tc_products_t40_##part##width##_i8x2p)                      \
	TC_PRODUCTS_POINTERS(SIXTEEN_K_STEPS, bits_x2, exl3_tc_products_t16_##part##width##_i8x2p)                    \
	TC_PRODUCTS_POINTERS(THIRTY_TWO_K_STEPS, bits_x2, exl3_tc_products_t32_##part##width##_i8x2p)
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_POINTERS_WIDTH, a4nx_)
#undef TC_PRODUCTS_POINTERS_WIDTH
#undef TC_PRODUCTS_POINTERS
#undef TC_PRODUCTS_FORM_WIDTH
#undef TC_PRODUCTS_FORM
/* the lane stream at two blocks a multiprocessor (exl3_tc_entries.two_blocks), _i8x2r_b2: the passes rolled, an item's
 * epilogue state in a per-warp shared slot (tc_moe_lane_item's rolled), within 128 registers; _i8x2r_b2p
 * (exl3_tc_entries.pointer_passes): the passes at running pointers (tc_moe_lane_item's pointer_passes) */
#define TC_PRODUCTS_STREAM_B2(k_steps, bits_x2, pointers, name)                                                      \
	extern "C" __global__ void __launch_bounds__(TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)      \
		name(struct exl3_tc_record record, unsigned char *arena)                                             \
	{                                                                                                             \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ, false, 1, EXL3_TC_FORM_I8X2,               \
			    EXL3_TC_LANE_STREAM, true, false, pointers>(record, arena);                               \
	}
#define TC_PRODUCTS_STREAM_B2_WIDTH(width, bits_x2, part)                                                             \
	TC_PRODUCTS_STREAM_B2(TWENTY_K_STEPS, bits_x2, false, exl3_tc_products_t20_##part##width##_i8x2r_b2)          \
	TC_PRODUCTS_STREAM_B2(FORTY_K_STEPS, bits_x2, false, exl3_tc_products_t40_##part##width##_i8x2r_b2)           \
	TC_PRODUCTS_STREAM_B2(SIXTEEN_K_STEPS, bits_x2, false, exl3_tc_products_t16_##part##width##_i8x2r_b2)         \
	TC_PRODUCTS_STREAM_B2(THIRTY_TWO_K_STEPS, bits_x2, false, exl3_tc_products_t32_##part##width##_i8x2r_b2)      \
	TC_PRODUCTS_STREAM_B2(TWENTY_K_STEPS, bits_x2, true, exl3_tc_products_t20_##part##width##_i8x2r_b2p)          \
	TC_PRODUCTS_STREAM_B2(FORTY_K_STEPS, bits_x2, true, exl3_tc_products_t40_##part##width##_i8x2r_b2p)           \
	TC_PRODUCTS_STREAM_B2(SIXTEEN_K_STEPS, bits_x2, true, exl3_tc_products_t16_##part##width##_i8x2r_b2p)         \
	TC_PRODUCTS_STREAM_B2(THIRTY_TWO_K_STEPS, bits_x2, true, exl3_tc_products_t32_##part##width##_i8x2r_b2p)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_STREAM_B2_WIDTH, fitq_)
#undef TC_PRODUCTS_STREAM_B2_WIDTH
#undef TC_PRODUCTS_STREAM_B2
/* the gate/up products of a call's shared operand rows (tc_products' shared_rows), the lane forms' gate/up K steps:
 * exl3_tc_products_t{20,40}_fitq_<width>_{i8x2l,i8x2r,i8x2r_b2,i8x2r_b2p}_s */
#define TC_PRODUCTS_SHARED(k_steps, bits_x2, order, rolled, pointers, name)                                          \
	extern "C" __global__ void __launch_bounds__(TC_MOE_LANE_THREADS,                                             \
						     rolled ? TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR :                  \
							      TC_PRODUCT_BLOCKS_OF_ORDER(order))                      \
		name(struct exl3_tc_record record, unsigned char *arena)                                             \
	{                                                                                                             \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ, false, 1, EXL3_TC_FORM_I8X2, order, rolled, \
			    true, pointers>(record, arena);                                                           \
	}
#define TC_PRODUCTS_SHARED_WIDTH(width, bits_x2, part)                                                                \
	TC_PRODUCTS_SHARED(TWENTY_K_STEPS, bits_x2, EXL3_TC_LANE_TILES, false, false,                                \
			   exl3_tc_products_t20_##part##width##_i8x2l_s)                                              \
	TC_PRODUCTS_SHARED(FORTY_K_STEPS, bits_x2, EXL3_TC_LANE_TILES, false, false,                                 \
			   exl3_tc_products_t40_##part##width##_i8x2l_s)                                              \
	TC_PRODUCTS_SHARED(TWENTY_K_STEPS, bits_x2, EXL3_TC_LANE_STREAM, false, false,                               \
			   exl3_tc_products_t20_##part##width##_i8x2r_s)                                              \
	TC_PRODUCTS_SHARED(FORTY_K_STEPS, bits_x2, EXL3_TC_LANE_STREAM, false, false,                                \
			   exl3_tc_products_t40_##part##width##_i8x2r_s)                                              \
	TC_PRODUCTS_SHARED(TWENTY_K_STEPS, bits_x2, EXL3_TC_LANE_STREAM, true, false,                                \
			   exl3_tc_products_t20_##part##width##_i8x2r_b2_s)                                           \
	TC_PRODUCTS_SHARED(FORTY_K_STEPS, bits_x2, EXL3_TC_LANE_STREAM, true, false,                                 \
			   exl3_tc_products_t40_##part##width##_i8x2r_b2_s)                                           \
	TC_PRODUCTS_SHARED(TWENTY_K_STEPS, bits_x2, EXL3_TC_LANE_STREAM, true, true,                                 \
			   exl3_tc_products_t20_##part##width##_i8x2r_b2p_s)                                          \
	TC_PRODUCTS_SHARED(FORTY_K_STEPS, bits_x2, EXL3_TC_LANE_STREAM, true, true,                                  \
			   exl3_tc_products_t40_##part##width##_i8x2r_b2p_s)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_SHARED_WIDTH, fitq_)
#undef TC_PRODUCTS_SHARED_WIDTH
#undef TC_PRODUCTS_SHARED
/* lean items (exl3_tc_entries.pointer_passes EXL3_TC_LEAN_ITEMS): the pointer passes with tc_moe_lane_item's
 * lean_items, exl3_tc_products_t{20,40,16,32}_fitq_<width>_i8x2r_b2pl, the shared operand rows'
 * gate/up exl3_tc_products_t{20,40}_fitq_<width>_i8x2r_b2pl_s */
#define TC_PRODUCTS_LEAN_PASS(k_steps, bits_x2, shared, pass, integer_sums)  \
	tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ, false, 1, \
		    EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM, true, shared,    \
		    true, true, pass, integer_sums>(record, arena)
#define TC_PRODUCTS_LEAN_SUMS(k_steps, bits_x2, shared, integer_sums, name)   \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)    \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		if constexpr (shared)                                         \
			TC_PRODUCTS_LEAN_PASS(k_steps, bits_x2, shared,       \
					      TC_RUNTIME_PASS, integer_sums); \
		else if (record.pass != 0u)                                   \
			TC_PRODUCTS_LEAN_PASS(k_steps, bits_x2, false,        \
					      TC_LEAN_DOWN_PASS, 0);          \
		else                                                          \
			TC_PRODUCTS_LEAN_PASS(k_steps, bits_x2, false,        \
					      TC_LEAN_GATE_UP_PASS, 0);       \
	}
#define TC_PRODUCTS_LEAN(k_steps, bits_x2, shared, name) \
	TC_PRODUCTS_LEAN_SUMS(k_steps, bits_x2, shared, 0, name)
/* research (idea 2 loads): P2's plain gate/up (_sp) with tc_moe_lane_item's load_form (_spn, _spf, _spd, _spc; I2c
 * and I9: _spe, _spl, _spb) */
#define TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, load_form, name) \
	TC_PRODUCTS_LEAN_ORDERED(k_steps, bits_x2, load_form, false, name)
/* research (I13): the plain gate/up with block ranges (_spa; with the pass-ahead prefetch _spaf, without the stores
 * _spaz, with explicit global stores _spas, with 16-byte stores _spaw) */
#define TC_PRODUCTS_LEAN_ORDERED(k_steps, bits_x2, load_form, block_ranges,   \
				 name)                                        \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)    \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ,    \
			    false, 1, EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM, \
			    true, true, true, true, TC_RUNTIME_PASS,          \
			    TC_MOE_INTEGER_PLAIN, false, load_form, false,    \
			    false, block_ranges>(record, arena);              \
	}
/* research (qs + I13, 13 Dec 2026): the quad spread's short shared gate/up with block ranges of whole
 * output sets (_sqsa, its weight words past L1 as theirs, 14 Dec: NO_ALLOCATE; without the stores _sqsaz; research
 * 47/48: by cost, _sqsb / _sqsc) */
#define TC_PRODUCTS_LEAN_SPREAD_RANGES(bits_x2, load_form, block_ranges, name) \
	extern "C" __global__ void __launch_bounds__(                          \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)     \
		name(struct exl3_tc_record record, unsigned char *arena)       \
	{                                                                      \
		tc_products<TWENTY_K_STEPS, TWENTY_K_STEPS, bits_x2,           \
			    EXL3_CODEBOOK_FITQ, false, 1, EXL3_TC_FORM_I8X2,   \
			    EXL3_TC_LANE_STREAM, true, true, true, true,       \
			    TC_RUNTIME_PASS, TC_MOE_INTEGER_QUAD_SPREAD,       \
			    false, load_form, false, false, block_ranges>(     \
			record, arena);                                        \
	}
/* research (I7): the plain gate/up in quarter blocks (4 warps, 4 blocks a multiprocessor: _spw; with block ranges
 * _spwa) */
#define TC_PRODUCTS_LEAN_QUARTER(k_steps, bits_x2, block_ranges, name)         \
	extern "C" __global__ void __launch_bounds__(                          \
		TC_MOE_QUARTER_WARPS *TC_MOE_WARP,                             \
		TC_QUARTER_BLOCKS_PER_MULTIPROCESSOR)                          \
		name(struct exl3_tc_record record, unsigned char *arena)       \
	{                                                                      \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ,     \
			    false, 1, EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM,  \
			    true, true, true, true, TC_RUNTIME_PASS,           \
			    TC_MOE_INTEGER_PLAIN, false, TC_MOE_LOAD_LDG,      \
			    false, false, block_ranges, TC_MOE_QUARTER_WARPS>( \
			record, arena);                                        \
	}
/* research (I2b with I12's prefetch): the lean down pass alone with the pass-after-next L2 prefetch (_f) */
#define TC_PRODUCTS_LEAN_DOWN_LOADS(k_steps, bits_x2, load_form, name)        \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)    \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ,    \
			    false, 1, EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM, \
			    true, false, true, true, TC_LEAN_DOWN_PASS, 0,    \
			    false, load_form>(record, arena);                 \
	}
/* research (I1): the quad's short shared gate/up with the fused activation (_sqf) */
#define TC_PRODUCTS_LEAN_FUSED(bits_x2, name)                                \
	extern "C" __global__ void __launch_bounds__(                        \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)   \
		name(struct exl3_tc_record record, unsigned char *arena)     \
	{                                                                    \
		tc_products<TWENTY_K_STEPS, TWENTY_K_STEPS, bits_x2,         \
			    EXL3_CODEBOOK_FITQ, false, 1, EXL3_TC_FORM_I8X2, \
			    EXL3_TC_LANE_STREAM, true, true, true, true,     \
			    TC_RUNTIME_PASS, TC_MOE_INTEGER_QUAD, false,     \
			    TC_MOE_LOAD_LDG, true>(record, arena);           \
	}
#define TC_PRODUCTS_LEAN_LOADS_STEPS(k_steps, bits_x2, name)                   \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_NO_ALLOCATE,      \
			       name##n)                                        \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_PREFETCH,         \
			       name##f)                                        \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_DOUBLE, name##d)  \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_SLICE_PREFETCH,   \
			       name##c)                                        \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_EVICT_FIRST,      \
			       name##e)                                        \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_SECTOR, name##l)  \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_EVICT_SECTOR,     \
			       name##b)                                        \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_PREFETCH_NEAR,    \
			       name##g)                                        \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_PREFETCH_FAR,     \
			       name##h)                                        \
	TC_PRODUCTS_LEAN_ORDERED(k_steps, bits_x2, TC_MOE_LOAD_LDG, true,      \
				 name##a)                                      \
	TC_PRODUCTS_LEAN_ORDERED(k_steps, bits_x2, TC_MOE_LOAD_PREFETCH, true, \
				 name##af)                                     \
	TC_PRODUCTS_LEAN_QUARTER(k_steps, bits_x2, false, name##w)             \
	TC_PRODUCTS_LEAN_QUARTER(k_steps, bits_x2, true, name##wa)             \
	TC_PRODUCTS_LEAN_LOADS(k_steps, bits_x2, TC_MOE_LOAD_NO_STORE,         \
			       name##z)                                        \
	TC_PRODUCTS_LEAN_ORDERED(k_steps, bits_x2, TC_MOE_LOAD_NO_STORE, true, \
				 name##az)                                     \
	TC_PRODUCTS_LEAN_ORDERED(k_steps, bits_x2, TC_MOE_LOAD_GLOBAL_STORE,   \
				 true, name##as)                               \
	TC_PRODUCTS_LEAN_ORDERED(k_steps, bits_x2, TC_MOE_LOAD_WIDE_STORE,     \
				 true, name##aw)
/* research (I3c): the down pass alone with the combine in each (row, H128 block)'s last arrival (_c), at the 640-wide
 * intermediate's t20 and t40 (K3's t16 spilled 12 bytes at 128 registers) */
#define TC_PRODUCTS_LEAN_DOWN_COMBINE(k_steps, bits_x2, name)                 \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)    \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ,    \
			    false, 1, EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM, \
			    true, false, true, true, TC_LEAN_DOWN_PASS, 0,    \
			    false, TC_MOE_LOAD_LDG, false, true>(record,      \
								 arena);      \
	}
/* research (P4): the short down pass alone, two slices an item, exact (_d2) */
#define TC_PRODUCTS_LEAN_PAIRED_DOWN(k_steps, bits_x2, name)                  \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)    \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ,    \
			    false, 1, EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM, \
			    true, false, true, true, TC_LEAN_DOWN_PASS, 0,    \
			    true>(record, arena);                             \
	}
/* research (P4, 13 Dec 2026): the short down pass alone with tc_moe_lane_item's down_store: _ds (staged whole
 * stores, the same bits), _df and _db (two slices an item summed once to FP32 or bf16, the one-slice combines') */
#define TC_PRODUCTS_LEAN_DOWN_STORE(k_steps, bits_x2, down_store, name) \
	TC_PRODUCTS_LEAN_DOWN_STORE_LOADS(k_steps, bits_x2, down_store, \
					  TC_MOE_LOAD_LDG, name)
/* research (P7, 13 Dec 2026): _ds with KEEP's evict-last stores (_dsk) */
#define TC_PRODUCTS_LEAN_DOWN_STORE_LOADS(k_steps, bits_x2, down_store,       \
					  load_form, name)                    \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)    \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ,    \
			    false, 1, EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM, \
			    true, false, true, true, TC_LEAN_DOWN_PASS, 0,    \
			    false, load_form, false, false, 0,                \
			    TC_MOE_LANE_THREADS / TC_MOE_WARP, down_store>(   \
			record, arena);                                       \
	}
/* research (L5): the down pass alone, plain integer sums over the whole intermediate an item (_dx) */
#define TC_PRODUCTS_LEAN_DOWN_SUMS(k_steps, bits_x2, name)                 \
	extern "C" __global__ void __launch_bounds__(                      \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR) \
		name(struct exl3_tc_record record, unsigned char *arena)   \
	{                                                                  \
		TC_PRODUCTS_LEAN_PASS(k_steps, bits_x2, false,             \
				      TC_LEAN_DOWN_PASS,                   \
				      TC_MOE_INTEGER_PLAIN);               \
	}
#define TC_PRODUCTS_LEAN_WIDTH(width, bits_x2, part)                          \
	TC_PRODUCTS_LEAN(TWENTY_K_STEPS, bits_x2, false,                      \
			 exl3_tc_products_t20_##part##width##_i8x2r_b2pl)     \
	TC_PRODUCTS_LEAN(FORTY_K_STEPS, bits_x2, false,                       \
			 exl3_tc_products_t40_##part##width##_i8x2r_b2pl)     \
	TC_PRODUCTS_LEAN(SIXTEEN_K_STEPS, bits_x2, false,                     \
			 exl3_tc_products_t16_##part##width##_i8x2r_b2pl)     \
	TC_PRODUCTS_LEAN(THIRTY_TWO_K_STEPS, bits_x2, false,                  \
			 exl3_tc_products_t32_##part##width##_i8x2r_b2pl)     \
	TC_PRODUCTS_LEAN(TWENTY_K_STEPS, bits_x2, true,                       \
			 exl3_tc_products_t20_##part##width##_i8x2r_b2pl_s)   \
	TC_PRODUCTS_LEAN(FORTY_K_STEPS, bits_x2, true,                        \
			 exl3_tc_products_t40_##part##width##_i8x2r_b2pl_s)   \
	TC_PRODUCTS_LEAN_SUMS(                                                \
		TWENTY_K_STEPS, bits_x2, true, true,                          \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sx)           \
	TC_PRODUCTS_LEAN_SUMS(                                                \
		FORTY_K_STEPS, bits_x2, true, true,                           \
		exl3_tc_products_t40_##part##width##_i8x2r_b2pl_sx)           \
	TC_PRODUCTS_LEAN_SUMS(                                                \
		TWENTY_K_STEPS, bits_x2, true, TC_MOE_INTEGER_PLAIN,          \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sp)           \
	TC_PRODUCTS_LEAN_SUMS(                                                \
		FORTY_K_STEPS, bits_x2, true, TC_MOE_INTEGER_PLAIN,           \
		exl3_tc_products_t40_##part##width##_i8x2r_b2pl_sp)           \
	TC_PRODUCTS_LEAN_LOADS_STEPS(                                         \
		TWENTY_K_STEPS, bits_x2,                                      \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sp)           \
	TC_PRODUCTS_LEAN_LOADS_STEPS(                                         \
		FORTY_K_STEPS, bits_x2,                                       \
		exl3_tc_products_t40_##part##width##_i8x2r_b2pl_sp)           \
	TC_PRODUCTS_LEAN_SUMS(                                                \
		TWENTY_K_STEPS, bits_x2, true, TC_MOE_INTEGER_QUAD,           \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sq)           \
	TC_PRODUCTS_LEAN_FUSED(                                               \
		bits_x2, exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sqf) \
	TC_PRODUCTS_LEAN_SUMS(                                                \
		TWENTY_K_STEPS, bits_x2, true, TC_MOE_INTEGER_QUAD_SPREAD,    \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sqs)          \
	TC_PRODUCTS_LEAN_SPREAD_RANGES(                                       \
		bits_x2, TC_MOE_LOAD_NO_ALLOCATE, TC_RANGES_EQUAL,            \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sqsa)         \
	TC_PRODUCTS_LEAN_SPREAD_RANGES(                                       \
		bits_x2, TC_MOE_LOAD_NO_STORE, TC_RANGES_EQUAL,               \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sqsaz)        \
	TC_PRODUCTS_LEAN_SPREAD_RANGES(                                       \
		bits_x2, TC_MOE_LOAD_KEEP, TC_RANGES_EQUAL,                   \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sqsak)        \
	TC_PRODUCTS_LEAN_SPREAD_RANGES(                                       \
		bits_x2, TC_MOE_LOAD_LDG, TC_RANGES_COST,                     \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sqsb)         \
	TC_PRODUCTS_LEAN_SPREAD_RANGES(                                       \
		bits_x2, TC_MOE_LOAD_LDG, TC_RANGES_COST_LOW,                 \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sqsc)         \
	TC_PRODUCTS_LEAN_SUMS(                                                \
		TWENTY_K_STEPS, bits_x2, true, TC_MOE_INTEGER_QUAD_ONE,       \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sq1)          \
	TC_PRODUCTS_LEAN_DOWN_SUMS(                                           \
		TWENTY_K_STEPS, bits_x2,                                      \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_dx)           \
	TC_PRODUCTS_LEAN_DOWN_SUMS(                                           \
		FORTY_K_STEPS, bits_x2,                                       \
		exl3_tc_products_t40_##part##width##_i8x2r_b2pl_dx)           \
	TC_PRODUCTS_LEAN_DOWN_SUMS(                                           \
		SIXTEEN_K_STEPS, bits_x2,                                     \
		exl3_tc_products_t16_##part##width##_i8x2r_b2pl_dx)           \
	TC_PRODUCTS_LEAN_DOWN_SUMS(                                           \
		THIRTY_TWO_K_STEPS, bits_x2,                                  \
		exl3_tc_products_t32_##part##width##_i8x2r_b2pl_dx)           \
	TC_PRODUCTS_LEAN_PAIRED_DOWN(                                         \
		TWENTY_K_STEPS, bits_x2,                                      \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_d2)           \
	TC_PRODUCTS_LEAN_PAIRED_DOWN(                                         \
		SIXTEEN_K_STEPS, bits_x2,                                     \
		exl3_tc_products_t16_##part##width##_i8x2r_b2pl_d2)           \
	TC_PRODUCTS_LEAN_DOWN_STORE(                                          \
		TWENTY_K_STEPS, bits_x2, TC_DOWN_STORE_STAGED,                \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_ds)           \
	TC_PRODUCTS_LEAN_DOWN_STORE_LOADS(                                    \
		TWENTY_K_STEPS, bits_x2, TC_DOWN_STORE_STAGED,                \
		TC_MOE_LOAD_KEEP,                                             \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_dsk)          \
	TC_PRODUCTS_LEAN_DOWN_STORE(                                          \
		TWENTY_K_STEPS, bits_x2, TC_DOWN_STORE_SUM_FLOAT,             \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_df)           \
	TC_PRODUCTS_LEAN_DOWN_STORE(                                          \
		TWENTY_K_STEPS, bits_x2, TC_DOWN_STORE_SUM_BF16,              \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_db)           \
	TC_PRODUCTS_LEAN_DOWN_COMBINE(                                        \
		TWENTY_K_STEPS, bits_x2,                                      \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_c)            \
	TC_PRODUCTS_LEAN_DOWN_COMBINE(                                        \
		FORTY_K_STEPS, bits_x2,                                       \
		exl3_tc_products_t40_##part##width##_i8x2r_b2pl_c)            \
	TC_PRODUCTS_LEAN_DOWN_LOADS(                                          \
		TWENTY_K_STEPS, bits_x2, TC_MOE_LOAD_PREFETCH,                \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_f)            \
	TC_PRODUCTS_LEAN_DOWN_LOADS(                                          \
		SIXTEEN_K_STEPS, bits_x2, TC_MOE_LOAD_PREFETCH,               \
		exl3_tc_products_t16_##part##width##_i8x2r_b2pl_f)            \
	TC_PRODUCTS_LEAN_DOWN_LOADS(                                          \
		FORTY_K_STEPS, bits_x2, TC_MOE_LOAD_PREFETCH,                 \
		exl3_tc_products_t40_##part##width##_i8x2r_b2pl_f)            \
	TC_PRODUCTS_LEAN_DOWN_LOADS(                                          \
		THIRTY_TWO_K_STEPS, bits_x2, TC_MOE_LOAD_PREFETCH,            \
		exl3_tc_products_t32_##part##width##_i8x2r_b2pl_f)
/* research (P2, 12 Dec 2026): ..._t{20,40}_..._i8x2r_b2pl_sx, the shared rows' gate/up as exact integer sums (a scale
 * group's); ..._t20_..._i8x2r_b2pl_sp (P2-s4), the short forms' four-slice items each one int64 an output by a plain
 * store (the _s operands: nothing to zero); ..._t40_..._i8x2r_b2pl_sp (P2-long2), the long forms' items of a scale
 * group's two slices, each one int64 an output at the group's first slice by a plain store (the long _x activation's);
 * (L5) ..._t{20,40,16,32}_..._i8x2r_b2pl_dx, the down's plain int64 sums of the whole intermediate
 * (exl3_tc_combine_s{2,1}_x finishing them); (P4) ..._t{20,16}_..._i8x2r_b2pl_d2, the short down's two-slice items,
 * exact; (I11) ..._t20_..._i8x2r_b2pl_sq1, the quad of one-slice items under 4 rows (the _sp planes); (P4)
 * ..._t20_..._i8x2r_b2pl_ds / _df / _db, the short down's staged stores and slice sums; (P7)
 * ..._t20_..._i8x2r_b2pl_sqsak and _dsk, the spread ranges' sums and the staged down partials kept in L2 (KEEP) */
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_LEAN_WIDTH, fitq_)
#undef TC_PRODUCTS_LEAN_WIDTH
/* research (I3b, 13 Dec 2026): pointer pass 44's gate/up forms with the call's operands in their launch
 * (tc_glue_operands), 33's forms at its rows to TC_GLUE_MOST_ROWS: ..._t20_..._i8x2r_b2pl_sq1_g (I11), _spa_g (the
 * plain block ranges), _sp_g (P2's plain), _sqs_g (the quad spread), _sqsa_g (its block ranges) */
#define TC_PRODUCTS_GLUE_OPERANDS(name, ...)                               \
	extern "C" __global__ void __launch_bounds__(                      \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR) \
		name(struct exl3_tc_record record, unsigned char *arena)   \
	{                                                                  \
		tc_glue_operands(record, arena);                           \
		tc_products<__VA_ARGS__>(record, arena);                   \
	}
#define TC_PRODUCTS_GLUE_SUMS(bits_x2, integer_sums, block_ranges, name)       \
	TC_PRODUCTS_GLUE_OPERANDS(name, TWENTY_K_STEPS, TWENTY_K_STEPS,        \
				  bits_x2, EXL3_CODEBOOK_FITQ, false, 1,       \
				  EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM,      \
				  true, true, true, true, TC_RUNTIME_PASS,     \
				  integer_sums, false, TC_MOE_LOAD_LDG, false, \
				  false, block_ranges)
/* I11's _sq1_g: K2 and K2.5 only (K3's spills 8 bytes at 128 registers; its calls of 1 row keep their operands launch:
 * exl3_tc.c's glue finds no entry) */
#define TC_PRODUCTS_GLUE_SQ1(width, bits_x2, part)       \
	TC_PRODUCTS_GLUE_SUMS(                           \
		bits_x2, TC_MOE_INTEGER_QUAD_ONE, false, \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sq1_g)
#define TC_PRODUCTS_GLUE_SQ1_k2(...) TC_PRODUCTS_GLUE_SQ1(__VA_ARGS__)
#define TC_PRODUCTS_GLUE_SQ1_k2_5(...) TC_PRODUCTS_GLUE_SQ1(__VA_ARGS__)
#define TC_PRODUCTS_GLUE_SQ1_k3(...)
#define TC_PRODUCTS_GLUE_WIDTH(width, bits_x2, part)                                   \
	TC_PRODUCTS_GLUE_SQ1_##width(width, bits_x2, part) TC_PRODUCTS_GLUE_SUMS(      \
		bits_x2, TC_MOE_INTEGER_PLAIN, true,                                   \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_spa_g)                 \
		TC_PRODUCTS_GLUE_SUMS(                                                 \
			bits_x2, TC_MOE_INTEGER_PLAIN, false,                          \
			exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sp_g)          \
			TC_PRODUCTS_GLUE_SUMS(                                         \
				bits_x2, TC_MOE_INTEGER_QUAD_SPREAD, false,            \
				exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sqs_g) \
				TC_PRODUCTS_GLUE_SUMS(                                 \
					bits_x2, TC_MOE_INTEGER_QUAD_SPREAD,           \
					true,                                          \
					exl3_tc_products_t20_##part##width##_i8x2r_b2pl_sqsa_g)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_GLUE_WIDTH, fitq_)
#undef TC_PRODUCTS_GLUE_WIDTH
#undef TC_PRODUCTS_GLUE_SQ1_k3
#undef TC_PRODUCTS_GLUE_SQ1_k2_5
#undef TC_PRODUCTS_GLUE_SQ1_k2
#undef TC_PRODUCTS_GLUE_SQ1
#undef TC_PRODUCTS_GLUE_SUMS
#undef TC_PRODUCTS_GLUE_OPERANDS
#undef TC_PRODUCTS_LEAN_DOWN_SUMS
#undef TC_PRODUCTS_LEAN_PAIRED_DOWN
#undef TC_PRODUCTS_LEAN_DOWN_COMBINE
#undef TC_PRODUCTS_LEAN_SUMS
#undef TC_PRODUCTS_LEAN_LOADS_STEPS
#undef TC_PRODUCTS_LEAN_FUSED
#undef TC_PRODUCTS_LEAN_LOADS
#undef TC_PRODUCTS_LEAN_ORDERED
#undef TC_PRODUCTS_LEAN_QUARTER
#undef TC_PRODUCTS_LEAN_DOWN_LOADS
#undef TC_PRODUCTS_LEAN
#undef TC_PRODUCTS_LEAN_PASS
/* two slices an item (exl3_tc_prepare_paired): gate/up t20x2, down t20x2 (640) or t16x2 (512) */
#define TC_PRODUCTS_PAIRED(k_steps, bits_x2, codebook, name)               \
	extern "C" __global__ void __launch_bounds__(                      \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR) \
		name(struct exl3_tc_record record, unsigned char *arena)   \
	{                                                                  \
		tc_products<k_steps, k_steps, bits_x2, codebook, false,    \
			    TC_MOE_PAIRED_SLICES>(record, arena);          \
	}
#define TC_PRODUCTS_PAIRED_WIDTH(width, bits_x2, codebook, part) \
	TC_PRODUCTS_PAIRED(TWENTY_K_STEPS, bits_x2, codebook,    \
			   exl3_tc_products_t20x2_##part##width) \
	TC_PRODUCTS_PAIRED(SIXTEEN_K_STEPS, bits_x2, codebook,   \
			   exl3_tc_products_t16x2_##part##width)
EXL3_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_PAIRED_WIDTH, EXL3_CODEBOOK_MUL1, )
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_PAIRED_WIDTH, EXL3_CODEBOOK_A4NX,
		 a4nx_)
#undef TC_PRODUCTS_PAIRED_WIDTH
#undef TC_PRODUCTS_PAIRED

/* ---- activation: a routed pair each, the jobs in table order ----
 * ahead: each warp's own lookup (tc_routed_entry_warp: tc_moe_activate_pair's closing barrier keeps its peaks' slot
 * for the next pair) and every slice's partials in flight at once, for an entry of TC_ACTIVATE_AHEAD_BLOCKS blocks a
 * multiprocessor (the registers to hold them); the same sums. sync_threads (research I3a): the first sync_threads
 * threads of a down _g block (tc_glue_activation) with the warps' own lookups, their barriers tc_moe_sync's. */
template <int slices, int row_blocks, bool mixed, int form,
	  int down_bits_x2 = 0, int order = EXL3_TC_FRAGMENT_ORDER,
	  bool ahead = false, int integer_sums = 0, bool prefetch = false,
	  int sync_threads = 0, bool fp32 = false, bool halves = false>
__device__ __forceinline__ void tc_activate(const struct exl3_tc_record &record,
					    unsigned char *arena)
{
	const struct tc_workspace w = tc_workspace_of(record, arena);
	/* research (31/32): the blocks past the activation's own (exl3_tc.c's grid: min(pairs, EXL3_TC_ACTIVATE_GRID))
	 * prefetch the down's weights */
	const int64_t own_blocks =
		prefetch ? min(w.pairs, (int64_t)EXL3_TC_ACTIVATE_GRID) :
			   (int64_t)gridDim.x;
	if constexpr (prefetch) {
		static_assert(
			down_bits_x2 == 0 && !mixed,
			"prefetch blocks: the down at the record's width");
		if ((int64_t)blockIdx.x >= own_blocks) {
			tc_prefetch_weights<true>(
				record, arena,
				(uint32_t)(blockIdx.x - own_blocks));
			return;
		}
	}
	const struct expert_job_record *jobs =
		(const struct expert_job_record *)(arena + record.jobs_offset);
	const uint32_t inner = record.intermediate;
	/* the short forms' 16 gate/up slices go with 2 down slices, the long forms' 8 with one (exl3_tc.c names the
	 * forms by the pairs, or the short ones at every row count: exl3_tc_prepare_short) */
	const int down_slices = slices == (int)EXL3_TC_GATE_UP_SLICES ?
					(int)EXL3_TC_DOWN_SLICES :
					1;
	/* without prefetch blocks the grid's stride read in the loop (the entries' SASS as before 31/32) */
	for (int64_t routed = blockIdx.x; routed < w.pairs;
	     routed += prefetch ? own_blocks : gridDim.x) {
		uint32_t job_index, row;
		if constexpr (ahead || sync_threads != 0) {
			if (!tc_routed_entry_warp(jobs, record.job_capacity,
						  routed, &job_index, &row))
				break; /* uniform a block: past the routed pairs */
		} else if (!tc_routed_entry(jobs, record.job_capacity, routed,
					    &job_index, &row))
			break; /* uniform a block: past the routed pairs */
		const struct expert_job_record &job = jobs[job_index];
		const uint32_t width = tc_job_width<mixed>(record, job); /* the matrices' own shape */
		/* integer sums (shared operand rows): the row's step, one for its slices (the short forms' one scale
		 * group), and the gate and up matrices' FITQ row scales */
		const uint32_t pair = job.pair_index[row];
		const float *const steps =
			integer_sums ?
				w.gate_up_unscale +
					tc_moe_operand_place<PAIRS_PER_ROW>(
						pair,
						TC_MOE_OPERAND_PROJECTIONS, 0) *
						slices :
				nullptr;
		tc_moe_activate_pair<slices, row_blocks, mixed, form,
				     down_bits_x2, order, ahead, integer_sums,
				     sync_threads, fp32, halves>(
			job.pair_index[row], inner, w.gate, w.up,
			w.pairs * inner,
			(const __half *)(arena +
					 tc_svh_offset(job.gate_offset,
						       TC_MOE_HIDDEN, width,
						       record.bits_x2,
						       record.suh_last)),
			(const __half *)(arena +
					 tc_svh_offset(job.up_offset,
						       TC_MOE_HIDDEN, width,
						       record.bits_x2,
						       record.suh_last)),
			(const __half *)(arena +
					 tc_suh_offset(
						 job.down_offset, width,
						 TC_MOE_HIDDEN,
						 tc_down_bits_x2<down_bits_x2>(
							 record),
						 record.suh_last)),
			w.down_halves, w.down_unscale, down_slices,
			(double)record.activation_limit, width, steps,
			integer_sums ?
				tc_moe_fitq_row_scales(arena + job.gate_offset,
						       TC_MOE_HIDDEN, width,
						       (int)record.bits_x2) :
				nullptr,
			integer_sums ?
				tc_moe_fitq_row_scales(arena + job.up_offset,
						       TC_MOE_HIDDEN, width,
						       (int)record.bits_x2) :
				nullptr);
	}
}

#define TC_ACTIVATE(slices, inner, mixed, form, name)                       \
	extern "C" __global__ void __launch_bounds__(                       \
		TC_MOE_WARP *(inner / TC_MOE_TRANSFORM))                    \
		name(struct exl3_tc_record record, unsigned char *arena)    \
	{                                                                   \
		tc_activate<slices, inner / TC_MOE_TRANSFORM, mixed, form>( \
			record, arena);                                     \
	}
TC_ACTIVATE(EXL3_TC_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE, false,
	    EXL3_TC_FORM_F16, exl3_tc_activate_s16_i640)
TC_ACTIVATE(TC_LONG_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE, false,
	    EXL3_TC_FORM_F16, exl3_tc_activate_s8_i640)
TC_ACTIVATE(EXL3_TC_GATE_UP_SLICES, TC_NARROW_INTERMEDIATE, false,
	    EXL3_TC_FORM_F16, exl3_tc_activate_s16_i512)
TC_ACTIVATE(TC_LONG_GATE_UP_SLICES, TC_NARROW_INTERMEDIATE, false,
	    EXL3_TC_FORM_F16, exl3_tc_activate_s8_i512)
TC_ACTIVATE(EXL3_TC_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE, true,
	    EXL3_TC_FORM_F16, exl3_tc_activate_s16_m640)
TC_ACTIVATE(TC_LONG_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE, true,
	    EXL3_TC_FORM_F16, exl3_tc_activate_s8_m640)
/* the experimental INT8 forms' activations (enum exl3_tc_form): exl3_tc_activate_s{16,8}_i{640,512}_<form> */
#define TC_ACTIVATE_FORM(form, suffix)                                         \
	TC_ACTIVATE(EXL3_TC_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE, false, form, \
		    exl3_tc_activate_s16_i640##suffix)                         \
	TC_ACTIVATE(TC_LONG_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE, false, form, \
		    exl3_tc_activate_s8_i640##suffix)                          \
	TC_ACTIVATE(EXL3_TC_GATE_UP_SLICES, TC_NARROW_INTERMEDIATE, false,     \
		    form, exl3_tc_activate_s16_i512##suffix)                   \
	TC_ACTIVATE(TC_LONG_GATE_UP_SLICES, TC_NARROW_INTERMEDIATE, false,     \
		    form, exl3_tc_activate_s8_i512##suffix)
TC_ACTIVATE_FORM(EXL3_TC_FORM_I8X2, _i8x2)
TC_ACTIVATE_FORM(EXL3_TC_FORM_I8, _i8)
#undef TC_ACTIVATE_FORM
/* a split call's activations at each TC width of its down matrices:
 * exl3_tc_activate_s{16,8}_i{640,512}_d<width>[_<form>] */
#define TC_SPLIT_ACTIVATE(slices, inner, form, down_bits_x2, name)         \
	extern "C" __global__ void __launch_bounds__(                      \
		TC_MOE_WARP *(inner / TC_MOE_TRANSFORM))                   \
		name(struct exl3_tc_record record, unsigned char *arena)   \
	{                                                                  \
		tc_activate<slices, inner / TC_MOE_TRANSFORM, false, form, \
			    down_bits_x2>(record, arena);                  \
	}
#define TC_SPLIT_ACTIVATE_WIDTH(width, bits_x2, form, suffix)                  \
	TC_SPLIT_ACTIVATE(EXL3_TC_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE, form,  \
			  bits_x2, exl3_tc_activate_s16_i640_d##width##suffix) \
	TC_SPLIT_ACTIVATE(TC_LONG_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE, form,  \
			  bits_x2, exl3_tc_activate_s8_i640_d##width##suffix)  \
	TC_SPLIT_ACTIVATE(EXL3_TC_GATE_UP_SLICES, TC_NARROW_INTERMEDIATE,      \
			  form, bits_x2,                                       \
			  exl3_tc_activate_s16_i512_d##width##suffix)          \
	TC_SPLIT_ACTIVATE(TC_LONG_GATE_UP_SLICES, TC_NARROW_INTERMEDIATE,      \
			  form, bits_x2,                                       \
			  exl3_tc_activate_s8_i512_d##width##suffix)
EXL3_WIDTHS(EXL3_TC_WIDTH, TC_SPLIT_ACTIVATE_WIDTH, EXL3_TC_FORM_F16, )
EXL3_WIDTHS(EXL3_TC_WIDTH, TC_SPLIT_ACTIVATE_WIDTH, EXL3_TC_FORM_I8X2, _i8x2)
EXL3_WIDTHS(EXL3_TC_WIDTH, TC_SPLIT_ACTIVATE_WIDTH, EXL3_TC_FORM_I8, _i8)
#undef TC_SPLIT_ACTIVATE_WIDTH
#undef TC_SPLIT_ACTIVATE
/* lane tiles' activations: the down operand's I8X2 bytes in the natural k order (tc_moe_lane_item), one width and a
 * split call's at each FITQ width of its down matrices: exl3_tc_activate_s{16,8}_i{640,512}[_d<width>]_i8x2l, and
 * the short ones ahead (exl3_tc_entries.activate_ahead: a call of few pairs, so latency): ..._s16_..._i8x2l_a */
#define TC_LANE_ACTIVATE(slices, inner, down_bits_x2, name)              \
	extern "C" __global__ void __launch_bounds__(                    \
		TC_MOE_WARP *(inner / TC_MOE_TRANSFORM))                 \
		name(struct exl3_tc_record record, unsigned char *arena) \
	{                                                                \
		tc_activate<slices, inner / TC_MOE_TRANSFORM, false,     \
			    EXL3_TC_FORM_I8X2, down_bits_x2,             \
			    EXL3_TC_LANE_TILES>(record, arena);          \
	}
#define TC_LANE_ACTIVATE_AHEAD(inner, down_bits_x2, name)                     \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_WARP *(inner / TC_MOE_TRANSFORM),                      \
		TC_ACTIVATE_AHEAD_BLOCKS)                                     \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		tc_activate<EXL3_TC_GATE_UP_SLICES, inner / TC_MOE_TRANSFORM, \
			    false, EXL3_TC_FORM_I8X2, down_bits_x2,           \
			    EXL3_TC_LANE_TILES, true>(record, arena);         \
	}
#define TC_LANE_ACTIVATE_WIDTH(width, bits_x2, part)                       \
	TC_LANE_ACTIVATE(EXL3_TC_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE,     \
			 bits_x2, exl3_tc_activate_s16_i640##part##_i8x2l) \
	TC_LANE_ACTIVATE(TC_LONG_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE,     \
			 bits_x2, exl3_tc_activate_s8_i640##part##_i8x2l)  \
	TC_LANE_ACTIVATE(EXL3_TC_GATE_UP_SLICES, TC_NARROW_INTERMEDIATE,   \
			 bits_x2, exl3_tc_activate_s16_i512##part##_i8x2l) \
	TC_LANE_ACTIVATE(TC_LONG_GATE_UP_SLICES, TC_NARROW_INTERMEDIATE,   \
			 bits_x2, exl3_tc_activate_s8_i512##part##_i8x2l)  \
	TC_LANE_ACTIVATE_AHEAD(TC_WIDE_INTERMEDIATE, bits_x2,              \
			       exl3_tc_activate_s16_i640##part##_i8x2l_a)  \
	TC_LANE_ACTIVATE_AHEAD(TC_NARROW_INTERMEDIATE, bits_x2,            \
			       exl3_tc_activate_s16_i512##part##_i8x2l_a)
TC_LANE_ACTIVATE_WIDTH(, 0, )
/* research (P2, 12 Dec 2026): the short lane activations of integer sums (tc_moe_activate_pair's integer_sums):
 * exl3_tc_activate_s16_i{640,512}[_d<width>]_i8x2l_x, ahead ..._i8x2l_ax */
#define TC_LANE_ACTIVATE_INTEGER(inner, down_bits_x2, ahead, name)     \
	TC_LANE_ACTIVATE_INTEGER_SLICES(EXL3_TC_GATE_UP_SLICES, inner, \
					down_bits_x2, ahead, true, name)
#define TC_LANE_ACTIVATE_PLAIN(inner, down_bits_x2, ahead, name)       \
	TC_LANE_ACTIVATE_INTEGER_SLICES(EXL3_TC_GATE_UP_SLICES, inner, \
					down_bits_x2, ahead,           \
					TC_MOE_INTEGER_PLAIN, name)
/* research (P2 quad): the quad's one int64 an output (at slice 0), _xq and ahead _axq */
#define TC_LANE_ACTIVATE_QUAD(inner, down_bits_x2, ahead, name)        \
	TC_LANE_ACTIVATE_INTEGER_SLICES(EXL3_TC_GATE_UP_SLICES, inner, \
					down_bits_x2, ahead,           \
					TC_MOE_INTEGER_QUAD, name)
#define TC_LANE_ACTIVATE_INTEGER_SLICES(slices, inner, down_bits_x2, ahead,  \
					integer_sums, name)                  \
	extern "C" __global__ void __launch_bounds__(                        \
		TC_MOE_WARP *(inner / TC_MOE_TRANSFORM),                     \
		ahead ? TC_ACTIVATE_AHEAD_BLOCKS :                           \
		integer_sums == TC_MOE_INTEGER_QUAD ?                        \
			TC_ACTIVATE_QUAD_BLOCKS :                            \
			1)                                                   \
		name(struct exl3_tc_record record, unsigned char *arena)     \
	{                                                                    \
		tc_activate<slices, inner / TC_MOE_TRANSFORM, false,         \
			    EXL3_TC_FORM_I8X2, down_bits_x2,                 \
			    EXL3_TC_LANE_TILES, ahead, integer_sums>(record, \
								     arena); \
	}
#define TC_LANE_ACTIVATE_INTEGER_WIDTH(width, bits_x2, part)                  \
	TC_LANE_ACTIVATE_INTEGER(TC_WIDE_INTERMEDIATE, bits_x2, false,        \
				 exl3_tc_activate_s16_i640##part##_i8x2l_x)   \
	TC_LANE_ACTIVATE_INTEGER(TC_NARROW_INTERMEDIATE, bits_x2, false,      \
				 exl3_tc_activate_s16_i512##part##_i8x2l_x)   \
	TC_LANE_ACTIVATE_INTEGER(TC_WIDE_INTERMEDIATE, bits_x2, true,         \
				 exl3_tc_activate_s16_i640##part##_i8x2l_ax)  \
	TC_LANE_ACTIVATE_INTEGER(TC_NARROW_INTERMEDIATE, bits_x2, true,       \
				 exl3_tc_activate_s16_i512##part##_i8x2l_ax)  \
	TC_LANE_ACTIVATE_INTEGER_SLICES(                                      \
		TC_LONG_GATE_UP_SLICES, TC_WIDE_INTERMEDIATE, bits_x2, false, \
		true, exl3_tc_activate_s8_i640##part##_i8x2l_x)               \
	TC_LANE_ACTIVATE_INTEGER_SLICES(                                      \
		TC_LONG_GATE_UP_SLICES, TC_NARROW_INTERMEDIATE, bits_x2,      \
		false, true, exl3_tc_activate_s8_i512##part##_i8x2l_x)        \
	TC_LANE_ACTIVATE_PLAIN(TC_WIDE_INTERMEDIATE, bits_x2, false,          \
			       exl3_tc_activate_s16_i640##part##_i8x2l_xp)    \
	TC_LANE_ACTIVATE_PLAIN(TC_NARROW_INTERMEDIATE, bits_x2, false,        \
			       exl3_tc_activate_s16_i512##part##_i8x2l_xp)    \
	TC_LANE_ACTIVATE_PLAIN(TC_WIDE_INTERMEDIATE, bits_x2, true,           \
			       exl3_tc_activate_s16_i640##part##_i8x2l_axp)   \
	TC_LANE_ACTIVATE_PLAIN(TC_NARROW_INTERMEDIATE, bits_x2, true,         \
			       exl3_tc_activate_s16_i512##part##_i8x2l_axp)   \
	TC_LANE_ACTIVATE_QUAD(TC_WIDE_INTERMEDIATE, bits_x2, false,           \
			      exl3_tc_activate_s16_i640##part##_i8x2l_xq)     \
	TC_LANE_ACTIVATE_QUAD(TC_NARROW_INTERMEDIATE, bits_x2, false,         \
			      exl3_tc_activate_s16_i512##part##_i8x2l_xq)     \
	TC_LANE_ACTIVATE_QUAD(TC_WIDE_INTERMEDIATE, bits_x2, true,            \
			      exl3_tc_activate_s16_i640##part##_i8x2l_axq)    \
	TC_LANE_ACTIVATE_QUAD(TC_NARROW_INTERMEDIATE, bits_x2, true,          \
			      exl3_tc_activate_s16_i512##part##_i8x2l_axq)    \
	TC_LANE_ACTIVATE_HALVES_INNER(TC_WIDE_INTERMEDIATE, bits_x2,          \
				      i640##part)                             \
	TC_LANE_ACTIVATE_HALVES_INNER(TC_NARROW_INTERMEDIATE, bits_x2,        \
				      i512##part)
/* research (P8, 14 Dec 2026): the short lane activations of plain and quad integer sums with two warps an
 * H128 block (tc_moe_activate_pair's halves, the same bits): exl3_tc_activate_s16_i{640,512}[_d<width>]_i8x2l_{xp,xq,
 * axp,axq}h */
#define TC_LANE_ACTIVATE_HALVES(inner, down_bits_x2, ahead, integer_sums,      \
				name)                                          \
	extern "C" __global__ void __launch_bounds__(                          \
		EXL3_TC_HALVES_WARPS * TC_MOE_WARP *                           \
			(inner / TC_MOE_TRANSFORM),                            \
		ahead ? TC_ACTIVATE_AHEAD_BLOCKS : 1)                          \
		name(struct exl3_tc_record record, unsigned char *arena)       \
	{                                                                      \
		tc_activate<EXL3_TC_GATE_UP_SLICES, inner / TC_MOE_TRANSFORM,  \
			    false, EXL3_TC_FORM_I8X2, down_bits_x2,            \
			    EXL3_TC_LANE_TILES, ahead, integer_sums, false, 0, \
			    false, true>(record, arena);                       \
	}
#define TC_LANE_ACTIVATE_HALVES_INNER(inner, down_bits_x2, part)          \
	TC_LANE_ACTIVATE_HALVES(inner, down_bits_x2, false,               \
				TC_MOE_INTEGER_PLAIN,                     \
				exl3_tc_activate_s16_##part##_i8x2l_xph)  \
	TC_LANE_ACTIVATE_HALVES(inner, down_bits_x2, true,                \
				TC_MOE_INTEGER_PLAIN,                     \
				exl3_tc_activate_s16_##part##_i8x2l_axph) \
	TC_LANE_ACTIVATE_HALVES(inner, down_bits_x2, false,               \
				TC_MOE_INTEGER_QUAD,                      \
				exl3_tc_activate_s16_##part##_i8x2l_xqh)  \
	TC_LANE_ACTIVATE_HALVES(inner, down_bits_x2, true,                \
				TC_MOE_INTEGER_QUAD,                      \
				exl3_tc_activate_s16_##part##_i8x2l_axqh)
TC_LANE_ACTIVATE_INTEGER_WIDTH(, 0, )
/* research (31/32, 13 Dec 2026): the short lane activations of integer sums with prefetch blocks after their own (the
 * down's weights into L2): exl3_tc_activate_s16_i{640,512}_i8x2l_{x,xp,xq,ax,axp,axq}_pf */
#define TC_LANE_ACTIVATE_PREFETCH(inner, ahead, integer_sums, name)           \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_WARP *(inner / TC_MOE_TRANSFORM),                      \
		ahead ? TC_ACTIVATE_AHEAD_BLOCKS : 1)                         \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		tc_activate<EXL3_TC_GATE_UP_SLICES, inner / TC_MOE_TRANSFORM, \
			    false, EXL3_TC_FORM_I8X2, 0, EXL3_TC_LANE_TILES,  \
			    ahead, integer_sums, true>(record, arena);        \
	}
#define TC_LANE_ACTIVATE_PREFETCH_INNER(inner, part)                          \
	TC_LANE_ACTIVATE_PREFETCH(inner, false, true,                         \
				  exl3_tc_activate_s16_##part##_i8x2l_x_pf)   \
	TC_LANE_ACTIVATE_PREFETCH(inner, true, true,                          \
				  exl3_tc_activate_s16_##part##_i8x2l_ax_pf)  \
	TC_LANE_ACTIVATE_PREFETCH(inner, false, TC_MOE_INTEGER_PLAIN,         \
				  exl3_tc_activate_s16_##part##_i8x2l_xp_pf)  \
	TC_LANE_ACTIVATE_PREFETCH(inner, true, TC_MOE_INTEGER_PLAIN,          \
				  exl3_tc_activate_s16_##part##_i8x2l_axp_pf) \
	TC_LANE_ACTIVATE_PREFETCH(inner, false, TC_MOE_INTEGER_QUAD,          \
				  exl3_tc_activate_s16_##part##_i8x2l_xq_pf)  \
	TC_LANE_ACTIVATE_PREFETCH(inner, true, TC_MOE_INTEGER_QUAD,           \
				  exl3_tc_activate_s16_##part##_i8x2l_axq_pf)
TC_LANE_ACTIVATE_PREFETCH_INNER(TC_WIDE_INTERMEDIATE, i640)
TC_LANE_ACTIVATE_PREFETCH_INNER(TC_NARROW_INTERMEDIATE, i512)
#undef TC_LANE_ACTIVATE_PREFETCH_INNER
#undef TC_LANE_ACTIVATE_PREFETCH
/* research (P1, the ported activation, 13 Dec 2026): the short lane activations of plain and quad integer
 * sums in FP32 (tc_moe_activate_pair's fp32): exl3_tc_activate_s16_i{640,512}_i8x2l_{xp,xq,axp,axq}f */
#define TC_LANE_ACTIVATE_FP32(inner, ahead, integer_sums, name)               \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_WARP *(inner / TC_MOE_TRANSFORM),                      \
		ahead ? TC_ACTIVATE_AHEAD_BLOCKS : 1)                         \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		tc_activate<EXL3_TC_GATE_UP_SLICES, inner / TC_MOE_TRANSFORM, \
			    false, EXL3_TC_FORM_I8X2, 0, EXL3_TC_LANE_TILES,  \
			    ahead, integer_sums, false, 0, true>(record,      \
								 arena);      \
	}
#define TC_LANE_ACTIVATE_FP32_INNER(inner, part)                        \
	TC_LANE_ACTIVATE_FP32(inner, false, TC_MOE_INTEGER_PLAIN,       \
			      exl3_tc_activate_s16_##part##_i8x2l_xpf)  \
	TC_LANE_ACTIVATE_FP32(inner, true, TC_MOE_INTEGER_PLAIN,        \
			      exl3_tc_activate_s16_##part##_i8x2l_axpf) \
	TC_LANE_ACTIVATE_FP32(inner, false, TC_MOE_INTEGER_QUAD,        \
			      exl3_tc_activate_s16_##part##_i8x2l_xqf)  \
	TC_LANE_ACTIVATE_FP32(inner, true, TC_MOE_INTEGER_QUAD,         \
			      exl3_tc_activate_s16_##part##_i8x2l_axqf)
TC_LANE_ACTIVATE_FP32_INNER(TC_WIDE_INTERMEDIATE, i640)
TC_LANE_ACTIVATE_FP32_INNER(TC_NARROW_INTERMEDIATE, i512)
#undef TC_LANE_ACTIVATE_FP32_INNER
#undef TC_LANE_ACTIVATE_FP32
/* research (I3a, 13 Dec 2026): pointer passes 45 and 46's down launch with the call's activation
 * in its first blocks (tc_glue_activation: a routed pair a block, its first inner / TC_MOE_TRANSFORM warps on
 * TC_MOE_ROLE_BARRIER, the warps' own lookups), then every warp's share of the routed down trellises' first
 * TC_GLUE_PREFETCH_BYTES in L2 and every block's wait for the roles (tc_glue_operands' flag, its own kind) before the
 * down's products: the same activations, the same products, the same bits, the activation's launch an empty one.
 * The non-ahead activation (the same sums as the ahead one, its registers the products'). */
template <int inner, int integer_sums>
__device__ __forceinline__ void
tc_glue_activation(const struct exl3_tc_record &record, unsigned char *arena)
{
	constexpr int threads = TC_MOE_WARP * (inner / TC_MOE_TRANSFORM);
	const unsigned long long epoch = tc_glue_epoch<TC_GLUE_ACTIVATION>();
	const uint32_t parts = (uint32_t)min(
		tc_workspace_of(record, arena).pairs, (int64_t)gridDim.x);
	if (blockIdx.x < parts && threadIdx.x < (uint32_t)threads) {
		tc_activate<EXL3_TC_GATE_UP_SLICES, inner / TC_MOE_TRANSFORM,
			    false, EXL3_TC_FORM_I8X2, 0, EXL3_TC_LANE_TILES,
			    false, integer_sums, false, threads>(record, arena);
		tc_moe_sync<threads>();
		if (threadIdx.x == 0)
			tc_glue_arrive<TC_GLUE_ACTIVATION>(
				blockIdx.x == 0 ?
					TC_GLUE_LAUNCH_ARRIVALS - (parts - 1u) :
					1ull);
	}
	tc_glue_prefetch_weights<true>(record, arena);
	tc_glue_wait<TC_GLUE_ACTIVATION>(epoch);
}
/* ..._t20_fitq_<width>_i8x2r_b2pl_gxp (the _xp activations: P2's plain and I11's quad of one-slice items) and _gxq (the
 * quad's), the lean down (TC_LEAN_DOWN_PASS) at the 640 intermediate */
#define TC_PRODUCTS_GLUE_DOWN(bits_x2, integer_sums, name)                     \
	extern "C" __global__ void __launch_bounds__(                          \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)     \
		name(struct exl3_tc_record record, unsigned char *arena)       \
	{                                                                      \
		tc_glue_activation<TC_WIDE_INTERMEDIATE, integer_sums>(record, \
								       arena); \
		tc_products<TWENTY_K_STEPS, TWENTY_K_STEPS, bits_x2,           \
			    EXL3_CODEBOOK_FITQ, false, 1, EXL3_TC_FORM_I8X2,   \
			    EXL3_TC_LANE_STREAM, true, false, true, true,      \
			    TC_LEAN_DOWN_PASS, 0>(record, arena);              \
	}
#define TC_PRODUCTS_GLUE_DOWN_WIDTH(width, bits_x2, part)            \
	TC_PRODUCTS_GLUE_DOWN(                                       \
		bits_x2, TC_MOE_INTEGER_PLAIN,                       \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_gxp) \
	TC_PRODUCTS_GLUE_DOWN(                                       \
		bits_x2, TC_MOE_INTEGER_QUAD,                        \
		exl3_tc_products_t20_##part##width##_i8x2r_b2pl_gxq)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_GLUE_DOWN_WIDTH, fitq_)
#undef TC_PRODUCTS_GLUE_DOWN_WIDTH
#undef TC_PRODUCTS_GLUE_DOWN
#define TC_LANE_SPLIT_ACTIVATE_INTEGER_WIDTH(width, bits_x2, unused) \
	TC_LANE_ACTIVATE_INTEGER_WIDTH(width, bits_x2, _d##width)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_LANE_SPLIT_ACTIVATE_INTEGER_WIDTH, )
#undef TC_LANE_SPLIT_ACTIVATE_INTEGER_WIDTH
#undef TC_LANE_ACTIVATE_INTEGER_WIDTH
#undef TC_LANE_ACTIVATE_HALVES_INNER
#undef TC_LANE_ACTIVATE_HALVES
#undef TC_LANE_ACTIVATE_INTEGER_SLICES
#undef TC_LANE_ACTIVATE_PLAIN
#undef TC_LANE_ACTIVATE_QUAD
#undef TC_LANE_ACTIVATE_INTEGER
#define TC_LANE_SPLIT_ACTIVATE_WIDTH(width, bits_x2, unused) \
	TC_LANE_ACTIVATE_WIDTH(width, bits_x2, _d##width)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_LANE_SPLIT_ACTIVATE_WIDTH, )
#undef TC_LANE_SPLIT_ACTIVATE_WIDTH
#undef TC_LANE_ACTIVATE_WIDTH
#undef TC_LANE_ACTIVATE_AHEAD
#undef TC_LANE_ACTIVATE

/* ---- the full intermediate: a pipeline stage's whole experts (no TP slice), A4NX's base forms, FP16 and I8X2 ----
 * A unit that defines EXL3_TC_MOE_FULL_SLICE (its experts' intermediate) also defines the down products' K steps a
 * slice, EXL3_TC_MOE_FULL_SHORT_STEPS (the short forms' two slices) and EXL3_TC_MOE_FULL_LONG_STEPS (the long forms'
 * one), as literals for the names: exl3_tc_products_t<steps>_a4nx_<width>[_i8x2] (down; gate/up take the widths' t20
 * and t40, their K the hidden width) and exl3_tc_activate_s{16,8}_i<full>[_d<width>][_i8x2] (the _d<width> forms a
 * split call's). */
#ifdef EXL3_TC_MOE_FULL_SLICE
static_assert(EXL3_TC_MOE_FULL_SLICE % TC_MOE_TRANSFORM == 0 &&
		      EXL3_TC_MOE_FULL_SHORT_STEPS * TC_MOE_TILE *
				      EXL3_TC_DOWN_SLICES ==
			      EXL3_TC_MOE_FULL_SLICE &&
		      EXL3_TC_MOE_FULL_LONG_STEPS * TC_MOE_TILE ==
			      EXL3_TC_MOE_FULL_SLICE,
	      "the full slice's down K steps");
#define TC_FULL_PASTE(first, second, third) first##second##third
#define TC_FULL_NAME(first, second, third) TC_FULL_PASTE(first, second, third)
#define TC_FULL_PRODUCTS(k_steps, bits_x2, form, name)                     \
	extern "C" __global__ void __launch_bounds__(                      \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR) \
		name(struct exl3_tc_record record, unsigned char *arena)   \
	{                                                                  \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_A4NX, \
			    false, 1, form>(record, arena);                \
	}
#define TC_FULL_DOWN(width, bits_x2, form, suffix)                    \
	TC_FULL_PRODUCTS(EXL3_TC_MOE_FULL_SHORT_STEPS, bits_x2, form, \
			 TC_FULL_NAME(exl3_tc_products_t,             \
				      EXL3_TC_MOE_FULL_SHORT_STEPS,   \
				      _a4nx_##width##suffix))         \
	TC_FULL_PRODUCTS(EXL3_TC_MOE_FULL_LONG_STEPS, bits_x2, form,  \
			 TC_FULL_NAME(exl3_tc_products_t,             \
				      EXL3_TC_MOE_FULL_LONG_STEPS,    \
				      _a4nx_##width##suffix))
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_FULL_DOWN, EXL3_TC_FORM_F16, )
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_FULL_DOWN, EXL3_TC_FORM_I8X2, _i8x2)
#define TC_FULL_ACTIVATE(form, suffix)                                     \
	TC_ACTIVATE(EXL3_TC_GATE_UP_SLICES, EXL3_TC_MOE_FULL_SLICE, false, \
		    form,                                                  \
		    TC_FULL_NAME(exl3_tc_activate_s16_i,                   \
				 EXL3_TC_MOE_FULL_SLICE, suffix))          \
	TC_ACTIVATE(TC_LONG_GATE_UP_SLICES, EXL3_TC_MOE_FULL_SLICE, false, \
		    form,                                                  \
		    TC_FULL_NAME(exl3_tc_activate_s8_i,                    \
				 EXL3_TC_MOE_FULL_SLICE, suffix))
TC_FULL_ACTIVATE(EXL3_TC_FORM_F16, )
TC_FULL_ACTIVATE(EXL3_TC_FORM_I8X2, _i8x2)
/* a split call's (its w2 at another width) at each A4NX width of its down matrices:
 * exl3_tc_activate_s{16,8}_i<full>_d<width>[_i8x2] */
#define TC_FULL_SPLIT(slices, form, down_bits_x2, name)                        \
	extern "C" __global__ void __launch_bounds__(                          \
		TC_MOE_WARP *(EXL3_TC_MOE_FULL_SLICE / TC_MOE_TRANSFORM))      \
		name(struct exl3_tc_record record, unsigned char *arena)       \
	{                                                                      \
		tc_activate<slices, EXL3_TC_MOE_FULL_SLICE / TC_MOE_TRANSFORM, \
			    false, form, down_bits_x2>(record, arena);         \
	}
#define TC_FULL_SPLIT_ACTIVATE(width, bits_x2, form, suffix)                   \
	TC_FULL_SPLIT(EXL3_TC_GATE_UP_SLICES, form, bits_x2,                   \
		      TC_FULL_NAME(exl3_tc_activate_s16_i,                     \
				   EXL3_TC_MOE_FULL_SLICE, _d##width##suffix)) \
	TC_FULL_SPLIT(TC_LONG_GATE_UP_SLICES, form, bits_x2,                   \
		      TC_FULL_NAME(exl3_tc_activate_s8_i,                      \
				   EXL3_TC_MOE_FULL_SLICE, _d##width##suffix))
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_FULL_SPLIT_ACTIVATE, EXL3_TC_FORM_F16, )
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TC_FULL_SPLIT_ACTIVATE, EXL3_TC_FORM_I8X2,
		 _i8x2)
#undef TC_FULL_SPLIT_ACTIVATE
#undef TC_FULL_SPLIT
#undef TC_FULL_ACTIVATE
#undef TC_FULL_DOWN
#undef TC_FULL_PRODUCTS
#undef TC_FULL_NAME
#undef TC_FULL_PASTE
#endif
#undef TC_ACTIVATE

/* ---- combine: one (row, 128 outputs) a block, a warp a route (slot), the routes' FMAs in slot order ----
 * integer (research L5, EXL3_TC_LEAN_INTEGER_DOWN, the _x entries): a route's int64 down sums finished in FP64
 * (tc_moe_route_integer_values: the pair's step, the slices' down_unscale[pair * slices], and the down matrix's row
 * scales right before its svh) instead of the slice partials; round_once (research P4f, _s2f): the slice sum rounded
 * once to FP32 (tc_moe_route_value) */
template <int slices, bool integer = false, bool bf16_partials = false,
	  bool round_once = false>
__device__ __forceinline__ void tc_combine(const struct exl3_tc_record &record,
					   unsigned char *arena)
{
	extern __shared__ __align__(TC_SHARED_ALIGNMENT) unsigned char combine_shared[];
	const struct tc_workspace w = tc_workspace_of(record, arena);
	double *values = (double *)combine_shared; /* [routes][128] */
	/* the routes' FP32 weights, converted once (exact) */
	double *route_weight = values + PAIRS_PER_ROW * TC_MOE_TRANSFORM;
	int *route_live = (int *)(route_weight + PAIRS_PER_ROW);
	float *output = (float *)(arena + record.output_offset);
	uint16_t *const shared = (uint16_t *)(arena + record.shared_offset);
	const int lane = threadIdx.x & TC_MOE_LANE_MASK, warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
	const int64_t blocks = TC_MOE_HIDDEN / TC_MOE_TRANSFORM, tasks = (int64_t)record.row_count * blocks;
	for (int64_t task = blockIdx.x; task < tasks; task += gridDim.x) {
		const int64_t row = task / blocks, first_column = (task % blocks) * TC_MOE_TRANSFORM;
		const int64_t place =
			row * TC_MOE_HIDDEN + first_column + threadIdx.x;
		/* the shared expert's row (an earlier node's; each place this thread's own) read before the routes */
		const bool sum_shared = record.shared_sum != 0u &&
					threadIdx.x < TC_MOE_TRANSFORM;
		const float shared_row =
			sum_shared ? linear_bfloat16_value(shared[place]) :
				     0.0f;
		for (int route = warp; route < (int)PAIRS_PER_ROW; route += (int)(blockDim.x / TC_MOE_WARP)) {
			const int64_t pair = row * PAIRS_PER_ROW + route;
			float partial[slices][TC_MOE_LANE_VALUES];
			long long sums[TC_MOE_LANE_VALUES];
			float step = 0.0f;
			if constexpr (integer) {
#pragma unroll
				for (int index = 0; index < TC_MOE_LANE_VALUES;
				     index++)
					sums[index] =
						((const long long *)w.down)
							[pair * TC_MOE_HIDDEN +
							 first_column + lane +
							 TC_MOE_WARP * index];
				step = w.down_unscale[pair * slices];
			} else
				tc_moe_route_partials<slices, bf16_partials>(
					w.down, w.pairs * TC_MOE_HIDDEN, pair,
					first_column, lane, partial);
			(void)partial; /* the one form's */
			(void)sums;
			(void)step;
			const struct exl3_tc_by_pair entry = w.by_pair[pair];
			if (lane == 0) {
				route_live[route] = entry.is_routed != 0u;
				route_weight[route] =
					(double)entry.route_weight;
			}
			if (entry.is_routed == 0u)
				continue;
			if constexpr (integer)
				tc_moe_route_integer_values(
					sums, step,
					tc_moe_fitq_row_scales_before(
						(const __half
							 *)(arena +
							    entry.svh_offset),
						TC_MOE_HIDDEN),
					first_column,
					(const __half *)(arena +
							 entry.svh_offset),
					lane,
					values + route * TC_MOE_TRANSFORM);
			else
				tc_moe_route_values<slices, round_once>(
					partial, first_column,
					(const __half *)(arena +
							 entry.svh_offset),
					lane,
					values + route * TC_MOE_TRANSFORM);
		}
		__syncthreads();
		if (threadIdx.x < TC_MOE_TRANSFORM) {
			double sum = 0.0;
			for (int route = 0; route < (int)PAIRS_PER_ROW; route++)
				if (route_live[route])
					sum = __fma_rn(
						values[route * TC_MOE_TRANSFORM +
						       threadIdx.x],
						route_weight[route], sum);
			const float value = __double2float_rn(sum);
			if (sum_shared) /* the shared expert's row plus the sum, rounded once */
				shared[place] = (uint16_t)linear_bfloat16_bits(
					__fadd_rn(value, shared_row));
			else
				output[place] = value;
		}
		__syncthreads();
	}
}

/* --exl3_tc_group_combine=0 (the fallback): tc_combine, a warp a route (_w) */
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s2_w(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine<EXL3_TC_DOWN_SLICES>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s1_w(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine<1>(record, arena);
}
/* research (P4f on the slices' own stores, 13 Dec 2026: --fitq_decode_integer_sums=5 batch-invariant):
 * the slice partials summed in FP64 and rounded once to FP32 as _df's down does, then as _s1 (_df's bits) */
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s2f_w(struct exl3_tc_record record,
			      unsigned char *arena)
{
	tc_combine<EXL3_TC_DOWN_SLICES, false, false, true>(record, arena);
}
/* research (P4): the down's slice sums rounded once to bf16 (_db) */
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s1_b_w(struct exl3_tc_record record,
			       unsigned char *arena)
{
	tc_combine<1, false, true>(record, arena);
}
/* research (L5): the integer down sums' (FITQ's lean down _dx) */
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s2_x_w(struct exl3_tc_record record,
			       unsigned char *arena)
{
	tc_combine<EXL3_TC_DOWN_SLICES, true>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s1_x_w(struct exl3_tc_record record,
			       unsigned char *arena)
{
	tc_combine<1, true>(record, arena);
}

/* ---- combine (the default): TC_COMBINE_TASKS (row, 128 outputs) tasks a block, a warp a route (slot) and in it
 * a lane group of TC_COMBINE_GROUP lanes a task, TC_COMBINE_THREAD_VALUES of the route's outputs a lane: the slices'
 * values (as tc_combine), H128's butterflies over the outputs' bits 0 to 3 in registers (index 16 lane + i), one
 * transpose through shared memory (16-byte chunks, XOR-swizzled by row: no bank conflict), bits 4 to 6 in registers
 * (index 16 i + 2 lane + e), the scale and svh; each lane then stores its values in output order and a block's first
 * TC_COMBINE_TASKS warps sum each output's routes in slot order (FMA in FP64 from 0, rounded once). The butterflies
 * take tc_moe_hadamard's levels in its order with its operands (bits 0 to 4 its lane levels: other + own, the upper
 * own negated; 5 and 6 its register levels: v + other, other - v), so the same bits as tc_combine. ---- */
#define TC_COMBINE_TASKS \
	((int)EXL3_TC_COMBINE_TASKS) /* a block's tasks: a warp's lane groups */
#define TC_COMBINE_GROUP 8 /* a task's lanes in a route's warp */
#define TC_COMBINE_THREAD_VALUES \
	16 /* a lane's outputs of a route's H128 block */
#define TC_COMBINE_CHUNK 2 /* doubles a 16-byte shared chunk */
#define TC_COMBINE_SUM_CHUNKS \
	2 /* chunks a summing lane: chunk c and c + 32 of a task */
#define TC_COMBINE_BF16_A_LOAD 8 /* bf16 partials a 16-byte load */
static_assert(
	TC_COMBINE_GROUP *TC_COMBINE_THREAD_VALUES == TC_MOE_TRANSFORM &&
		TC_COMBINE_TASKS * TC_COMBINE_GROUP == TC_MOE_WARP &&
		PAIRS_PER_ROW * TC_MOE_WARP == EXL3_TC_COMBINE_THREADS &&
		TC_COMBINE_TASKS * TC_MOE_TRANSFORM ==
			TC_MOE_WARP * TC_COMBINE_SUM_CHUNKS * TC_COMBINE_CHUNK *
				TC_COMBINE_TASKS,
	"combine: 8 lanes x 16 outputs a route block, 4 tasks a warp, a warp a route");

/* one butterfly of H128's levels on lo (bit clear) and hi: lane_level (bits 0 to 4) as tc_moe_hadamard's lane levels,
 * else as its register levels */
template <bool lane_level>
__device__ __forceinline__ void tc_combine_butterfly(double &lo, double &hi)
{
	const double low = lo, high = hi;
	lo = lane_level ? __dadd_rn(high, low) : __dadd_rn(low, high);
	hi = lane_level ? __dadd_rn(low, -high) : __dsub_rn(low, high);
}

template <int slices, bool integer = false, bool bf16_partials = false,
	  bool round_once = false>
__device__ __forceinline__ void
tc_combine_groups(const struct exl3_tc_record &record, unsigned char *arena)
{
	extern __shared__ __align__(
		TC_SHARED_ALIGNMENT) unsigned char combine_shared[];
	const struct tc_workspace w = tc_workspace_of(record, arena);
	float *output = (float *)(arena + record.output_offset);
	uint16_t *const shared = (uint16_t *)(arena + record.shared_offset);
	const int lane = threadIdx.x & TC_MOE_LANE_MASK,
		  route = threadIdx.x >> TC_MOE_WARP_SHIFT,
		  group = lane / TC_COMBINE_GROUP,
		  member = lane % TC_COMBINE_GROUP;
	const unsigned group_mask = ((1u << TC_COMBINE_GROUP) - 1u)
				    << (group * TC_COMBINE_GROUP);
	const int blocks = TC_MOE_HIDDEN / TC_MOE_TRANSFORM;
	const int tasks = (int)record.row_count * blocks;
	/* [task][route][128]: the transpose's rows, then the route's values in output order */
	double *const route_values =
		(double *)combine_shared +
		(group * PAIRS_PER_ROW + route) * TC_MOE_TRANSFORM;
	for (int first_task = blockIdx.x * TC_COMBINE_TASKS; first_task < tasks;
	     first_task += gridDim.x * TC_COMBINE_TASKS) {
		const int task = first_task + group;
		const int row = task / blocks,
			  first_column = (task % blocks) * TC_MOE_TRANSFORM;
		const int64_t pair = (int64_t)row * PAIRS_PER_ROW + route;
		struct exl3_tc_by_pair entry = {};
		if (task < tasks)
			entry = w.by_pair[pair];
		if (entry.is_routed !=
		    0u) { /* the lane group's own: one task, one route */
			const int64_t first = pair * TC_MOE_HIDDEN +
					      first_column +
					      member * TC_COMBINE_THREAD_VALUES;
			double value[TC_COMBINE_THREAD_VALUES];
			if constexpr (integer) {
				const float step =
					w.down_unscale[pair * slices];
				const double unit = __dmul_rn(
					(double)step,
					1.0 / EXL3_FITQ_CENTRE_DENOMINATOR);
				const float *row_scales =
					tc_moe_fitq_row_scales_before(
						(const __half
							 *)(arena +
							    entry.svh_offset),
						TC_MOE_HIDDEN) +
					first_column +
					member * TC_COMBINE_THREAD_VALUES;
#pragma unroll
				for (int index = 0;
				     index < TC_COMBINE_THREAD_VALUES; index++)
					value[index] = __dmul_rn(
						(double)((const long long *)
								 w.down)[first +
									 index],
						__dmul_rn(unit,
							  (double)__ldg(
								  row_scales +
								  index)));
			} else {
#pragma unroll
				for (int slice = 0; slice < slices; slice++) {
					const int64_t place =
						slice * w.pairs *
							TC_MOE_HIDDEN +
						first;
					float partial[TC_COMBINE_THREAD_VALUES];
					if constexpr (bf16_partials) {
						uint4 packed
							[TC_COMBINE_THREAD_VALUES /
							 TC_COMBINE_BF16_A_LOAD];
#pragma unroll
						for (int part = 0;
						     part <
						     TC_COMBINE_THREAD_VALUES /
							     TC_COMBINE_BF16_A_LOAD;
						     part++)
							packed[part] = ((
								const uint4
									*)((const uint16_t
										    *)
										   w.down +
									   place))
								[part];
						const uint16_t *bits =
							(const uint16_t *)packed;
#pragma unroll
						for (int index = 0;
						     index <
						     TC_COMBINE_THREAD_VALUES;
						     index++)
							partial[index] = __bfloat162float(
								__ushort_as_bfloat16(
									bits[index]));
					} else {
#pragma unroll
						for (int part = 0;
						     part <
						     TC_COMBINE_THREAD_VALUES /
							     TC_MOE_LANE_WIDE_LOAD;
						     part++) {
							const float4 four = ((
								const float4
									*)(w.down +
									   place))
								[part];
							float *const into =
								partial +
								TC_MOE_LANE_WIDE_LOAD *
									part;
							into[TC_MOE_X] = four.x;
							into[TC_MOE_Y] = four.y;
							into[TC_MOE_Z] = four.z;
							into[TC_MOE_W] = four.w;
						}
					}
#pragma unroll
					for (int index = 0;
					     index < TC_COMBINE_THREAD_VALUES;
					     index++)
						value[index] =
							slice == 0 ?
								(double)partial
									[index] :
								__dadd_rn(
									value[index],
									(double)partial
										[index]);
				}
				if constexpr (round_once)
#pragma unroll
					for (int index = 0;
					     index < TC_COMBINE_THREAD_VALUES;
					     index++)
						value[index] = (double)
							__double2float_rn(
								value[index]);
			}
			/* bits 0 to 3 (index 16 member + i): tc_moe_hadamard's lane levels 1, 2, 4, 8 */
#pragma unroll
			for (int distance = 1;
			     distance < TC_COMBINE_THREAD_VALUES;
			     distance <<= 1)
#pragma unroll
				for (int index = 0;
				     index < TC_COMBINE_THREAD_VALUES; index++)
					if ((index & distance) == 0)
						tc_combine_butterfly<true>(
							value[index],
							value[index | distance]);
			/* the transpose: row member, chunk k at k ^ member; read back chunk member of row i at
			 * member ^ i */
#pragma unroll
			for (int chunk = 0; chunk < TC_COMBINE_THREAD_VALUES /
							    TC_COMBINE_CHUNK;
			     chunk++)
				((double2 *)route_values)
					[member * (TC_COMBINE_THREAD_VALUES /
						   TC_COMBINE_CHUNK) +
					 (chunk ^ member)] =
						make_double2(
							value[TC_COMBINE_CHUNK *
							      chunk],
							value[TC_COMBINE_CHUNK *
								      chunk +
							      1]);
			__syncwarp(group_mask);
#pragma unroll
			for (int row_of = 0; row_of < TC_COMBINE_THREAD_VALUES /
							      TC_COMBINE_CHUNK;
			     row_of++) {
				const double2 two = ((
					const double2 *)route_values)
					[row_of * (TC_COMBINE_THREAD_VALUES /
						   TC_COMBINE_CHUNK) +
					 (member ^ row_of)];
				value[TC_COMBINE_CHUNK * row_of] = two.x;
				value[TC_COMBINE_CHUNK * row_of + 1] = two.y;
			}
			/* bits 4 to 6 (index 16 (i / 2) + 2 member + i % 2): the lane level 16, the register levels
			 * 1, 2 */
#pragma unroll
			for (int distance = TC_COMBINE_CHUNK;
			     distance < TC_COMBINE_THREAD_VALUES;
			     distance <<= 1)
#pragma unroll
				for (int index = 0;
				     index < TC_COMBINE_THREAD_VALUES; index++)
					if ((index & distance) == 0) {
						if (distance ==
						    TC_COMBINE_CHUNK)
							tc_combine_butterfly<
								true>(
								value[index],
								value[index |
								      distance]);
						else
							tc_combine_butterfly<
								false>(
								value[index],
								value[index |
								      distance]);
					}
			const __half *svh =
				(const __half *)(arena + entry.svh_offset) +
				first_column + TC_COMBINE_CHUNK * member;
#pragma unroll
			for (int row_of = 0; row_of < TC_COMBINE_THREAD_VALUES /
							      TC_COMBINE_CHUNK;
			     row_of++) {
				const float2 scale = __half22float2(*(
					const __half2
						*)(svh +
						   row_of *
							   TC_COMBINE_THREAD_VALUES));
				value[TC_COMBINE_CHUNK * row_of] = __dmul_rn(
					__dmul_rn(
						value[TC_COMBINE_CHUNK * row_of],
						TC_MOE_TRANSFORM_SCALE),
					(double)scale.x);
				value[TC_COMBINE_CHUNK * row_of + 1] = __dmul_rn(
					__dmul_rn(
						value[TC_COMBINE_CHUNK * row_of +
						      1],
						TC_MOE_TRANSFORM_SCALE),
					(double)scale.y);
			}
			__syncwarp(group_mask);
			/* output order: index 16 i + 2 member at chunk 8 i + member */
#pragma unroll
			for (int row_of = 0; row_of < TC_COMBINE_THREAD_VALUES /
							      TC_COMBINE_CHUNK;
			     row_of++)
				((double2 *)route_values)
					[row_of * (TC_COMBINE_THREAD_VALUES /
						   TC_COMBINE_CHUNK) +
					 member] =
						make_double2(
							value[TC_COMBINE_CHUNK *
							      row_of],
							value[TC_COMBINE_CHUNK *
								      row_of +
							      1]);
		}
		__syncthreads();
		if (threadIdx.x < TC_COMBINE_TASKS * TC_MOE_WARP) {
			/* warp sum_task's task, chunks lane and lane + 32: outputs 2 lane (+1) and 64 + 2 lane (+1) */
			const int sum_task = threadIdx.x >> TC_MOE_WARP_SHIFT,
				  summed = first_task + sum_task;
			if (summed < tasks) {
				const int sum_row = summed / blocks,
					  sum_column = (summed % blocks) *
						       TC_MOE_TRANSFORM;
				const double2 *task_values =
					(const double2 *)combine_shared +
					sum_task * PAIRS_PER_ROW *
						(TC_MOE_TRANSFORM /
						 TC_COMBINE_CHUNK);
				double sum[TC_COMBINE_SUM_CHUNKS *
					   TC_COMBINE_CHUNK] = {};
				for (int slot = 0; slot < (int)PAIRS_PER_ROW;
				     slot++) {
					const struct exl3_tc_by_pair slot_entry =
						w.by_pair[(int64_t)sum_row *
								  PAIRS_PER_ROW +
							  slot];
					if (slot_entry.is_routed == 0u)
						continue;
					const double weight =
						(double)slot_entry.route_weight;
#pragma unroll
					for (int part = 0;
					     part < TC_COMBINE_SUM_CHUNKS;
					     part++) {
						const double2 two = task_values
							[slot * (TC_MOE_TRANSFORM /
								 TC_COMBINE_CHUNK) +
							 lane +
							 part * TC_MOE_WARP];
						sum[TC_COMBINE_CHUNK * part] =
							__fma_rn(
								two.x, weight,
								sum[TC_COMBINE_CHUNK *
								    part]);
						sum[TC_COMBINE_CHUNK * part + 1] =
							__fma_rn(
								two.y, weight,
								sum[TC_COMBINE_CHUNK *
									    part +
								    1]);
					}
				}
#pragma unroll
				for (int part = 0; part < TC_COMBINE_SUM_CHUNKS;
				     part++) {
					const int64_t place =
						(int64_t)sum_row *
							TC_MOE_HIDDEN +
						sum_column +
						TC_COMBINE_CHUNK *
							(lane +
							 part * TC_MOE_WARP);
					const float
						first_value = __double2float_rn(
							sum[TC_COMBINE_CHUNK *
							    part]),
						second_value = __double2float_rn(
							sum[TC_COMBINE_CHUNK *
								    part +
							    1]);
					if (record.shared_sum !=
					    0u) { /* the shared expert's row plus the sum, rounded once */
						shared[place] = (uint16_t)
							linear_bfloat16_bits(__fadd_rn(
								first_value,
								linear_bfloat16_value(
									shared[place])));
						shared[place + 1] = (uint16_t)
							linear_bfloat16_bits(__fadd_rn(
								second_value,
								linear_bfloat16_value(
									shared[place +
									       1])));
					} else
						*(float2 *)(output + place) =
							make_float2(
								first_value,
								second_value);
				}
			}
		}
		__syncthreads();
	}
}

extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s2(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine_groups<EXL3_TC_DOWN_SLICES>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s1(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine_groups<1>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s2f(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine_groups<EXL3_TC_DOWN_SLICES, false, false, true>(record,
								   arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s1_b(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine_groups<1, false, true>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s2_x(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine_groups<EXL3_TC_DOWN_SLICES, true>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s1_x(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine_groups<1, true>(record, arena);
}

/* The lane stream's repacking (exl3_tc_stream_record): block b takes band b % bands of matrix b / bands (expert,
 * projection), its trellis words into shared memory, then each 16-byte vector of the stream from the four words its
 * places hold (exl3_tc_lane_stream_word), written back over the band. Moves words only: each matrix once. */
extern "C" __global__ void __launch_bounds__(EXL3_TC_STREAM_THREADS)
	exl3_tc_lane_stream(struct exl3_tc_stream_record record, unsigned char *arena)
{
	extern __shared__ __align__(TC_SHARED_ALIGNMENT) uint32_t tc_stream_band[];
	const bool down = record.first_projection == TC_DOWN_PROJECTION;
	const int inputs = down ? (int)record.intermediate : TC_MOE_HIDDEN;
	const int outputs = down ? TC_MOE_HIDDEN : (int)record.intermediate;
	const int bands = inputs / (int)EXL3_TC_STREAM_BAND_ROWS, tiles_n = outputs / TC_MOE_TILE;
	const int tile_words = TC_MOE_RING_WORDS_A_BITS_X2 * (int)record.bits_x2;
	const int matrix = blockIdx.x / bands, band = blockIdx.x % bands;
	const int expert = matrix / (int)record.projections;
	const int projection = (int)record.first_projection + matrix % (int)record.projections;
	const uint64_t offset =
		((const uint64_t *)(arena + record.expert_offsets_offset))[expert * TC_MOE_PROJECTIONS + projection];
	const int band_words = (int)EXL3_TC_LANE_BAND_K_TILES * tiles_n * tile_words;
	const int band_vectors = band_words / (int)EXL3_TC_LANE_CHUNK_WORDS;
	uint4 *const words = (uint4 *)(arena + offset) + (int64_t)band * band_vectors;
	for (int vector = threadIdx.x; vector < band_vectors; vector += blockDim.x)
		((uint4 *)tc_stream_band)[vector] = words[vector];
	__syncthreads();
	/* a block of 32 lanes' tiles (8 n tiles x 4 k tiles), chunk by chunk; lane 4 g + t: n tile g, k tile t */
	const int block_vectors = (int)EXL3_TC_LANE_LANES * tile_words / (int)EXL3_TC_LANE_CHUNK_WORDS;
	for (int vector = threadIdx.x; vector < band_vectors; vector += blockDim.x) {
		const int block = vector / block_vectors, rest = vector % block_vectors;
		const int lane = rest % (int)EXL3_TC_LANE_LANES, chunk = rest / (int)EXL3_TC_LANE_LANES;
		const int n_tile = block * (int)EXL3_TC_LANE_BLOCK_N_TILES + lane / (int)EXL3_TC_LANE_BAND_K_TILES;
		const uint32_t *const tile =
			tc_stream_band + ((lane % (int)EXL3_TC_LANE_BAND_K_TILES) * tiles_n + n_tile) * tile_words;
		/* place p holds word p - 1 (the last at place 0) */
		const int place = chunk * (int)EXL3_TC_LANE_CHUNK_WORDS;
		uint4 packed;
		uint32_t *const packed_words = (uint32_t *)&packed;
#pragma unroll
		for (int word = 0; word < (int)EXL3_TC_LANE_CHUNK_WORDS; word++)
			packed_words[word] = tile[(place + word + tile_words - 1) % tile_words];
		words[vector] = packed;
	}
}

#endif /* the base module */
