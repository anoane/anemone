/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_exl3_tc_moe.cuh: the routed experts of one EXL3 layer on the tensor cores from the router's job table, one
 * TP rank's intermediate slice (exl3_tc_records.h; arithmetic: kernel_exl3_tc.cuh, GNmac's `moe_out_v2_try`). Device
 * code only, sm_80: the body of a model's module, whose unit defines EXL3_TC_MOE_HIDDEN, EXL3_TC_MOE_ROUTES_PER_ROW,
 * EXL3_TC_MOE_WIDE_SLICE, EXL3_TC_MOE_NARROW_SLICE and EXL3_TC_MOE_WIDTH_OF(intermediate, rotation, expert) and
 * includes it once (a generic kernel body); a unit also defining EXL3_TC_MOE_KEEP_PAIRS_MODULE builds the operands'
 * EXL3_TC_KEEP_PAIRS twins alone (operands_*_k). A job is a route tile: one expert, at most 8 of its pairs
 * (pair = row x 6 + slot) with their weights, the expert's three matrices by arena offset. Kernels:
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
#define TC_DOWN_PROJECTION 2 /* projections: 0 gate, 1 up, 2 down */
#define TC_SHARED_ALIGNMENT 16
#define TC_GROUP_HALVES 2 /* a paired item's column group, half by half */
#define TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR 2
#define TC_ACTIVATE_AHEAD_BLOCKS \
	1 /* an ahead activation's blocks a multiprocessor (tc_activate) */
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

/* An EXL3 matrix at `offset`: its trellis, then FP16 suh[input], svh[output]. */
__device__ __forceinline__ uint64_t tc_trellis_bytes(uint64_t input, uint64_t output, uint32_t bits_x2)
{
	return input * output * bits_x2 / TC_BITS_X2_A_BYTE;
}
__device__ __forceinline__ uint64_t tc_suh_offset(uint64_t matrix, uint64_t input, uint64_t output, uint32_t bits_x2)
{
	return matrix + tc_trellis_bytes(input, output, bits_x2);
}
__device__ __forceinline__ uint64_t tc_svh_offset(uint64_t matrix, uint64_t input, uint64_t output, uint32_t bits_x2)
{
	return tc_suh_offset(matrix, input, output, bits_x2) + input * sizeof(__half);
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

/* shared_rows (exl3_tc_entries.shared_gate_up_rows: every routed gate and up matrix of the layer holds the same suh,
 * the host's check at load): one operand row a row of the call, from the first job's gate suh (the table holds the
 * routed experts first), at the row's first pair's gate place (tc_moe_operand_place); each pair's gate and up operand
 * would be this row, bit for bit. keep_pairs (the _k entries, a call of pass EXL3_TC_KEEP_PAIRS): the pair table of
 * the call before it stays; the other entries clear it, their code unchanged. */
template <bool keep_pairs, int scale_k, int split, bool mixed, int form,
	  int down_bits_x2 = 0, int order = EXL3_TC_FRAGMENT_ORDER,
	  bool shared_rows = false>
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
				tc_down_bits_x2<down_bits_x2>(record));
			by_pair->route_weight = job.route_weight[row];
			by_pair->is_routed = 1u;
		}
		if (threadIdx.x == 0)
			*w.count = first_empty;
		return;
	}
	if constexpr (shared_rows) {
		static_assert(!mixed, "shared operand rows: the base forms");
		if (jobs[0].row_count == 0u)
			return; /* no routed pair */
		const __half *const suh = (const __half *)(arena + tc_suh_offset(jobs[0].gate_offset,
										   TC_MOE_HIDDEN,
										   record.intermediate,
										   record.bits_x2));
		for (int64_t row = blockIdx.x - 1; row < (int64_t)record.row_count; row += gridDim.x - 1)
			tc_moe_operand_row<scale_k, split, form, down_bits_x2, order, shared_rows>(
				(const __nv_bfloat16 *)(arena + record.hidden_offset) + row * TC_MOE_HIDDEN, suh,
				row * PAIRS_PER_ROW, 0, w.gate_up_halves, w.gate_up_unscale);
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
			tc_moe_operand_row<scale_k, split, form, down_bits_x2, order, shared_rows>(
				(const __nv_bfloat16 *)(arena + record.hidden_offset) +
					(uint64_t)(pair / PAIRS_PER_ROW) *
						TC_MOE_HIDDEN,
				(const __half *)(arena +
						 tc_suh_offset(matrix, TC_MOE_HIDDEN,
							       tc_job_width<mixed>(
								       record, job),
							       record.bits_x2)),
				pair, projection, w.gate_up_halves, w.gate_up_unscale);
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
#define TC_LANE_OPERANDS_WIDTH(width, bits_x2, ENTRY)                          \
	TC_LANE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, bits_x2,       \
			 false, exl3_tc_operands_short_d##width##_i8x2l,       \
			 ENTRY)                                                \
	TC_LANE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, bits_x2, false,       \
			 exl3_tc_operands_long_d##width##_i8x2l, ENTRY)        \
	TC_LANE_OPERANDS(TC_MOE_HIDDEN, EXL3_TC_GATE_UP_SLICES, bits_x2, true, \
			 exl3_tc_operands_short_d##width##_i8x2l_s, ENTRY)     \
	TC_LANE_OPERANDS(TC_LONG_SCALE_K, TC_LONG_SPLIT, bits_x2, true,        \
			 exl3_tc_operands_long_d##width##_i8x2l_s, ENTRY)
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
#ifdef EXL3_TC_MOE_KEEP_PAIRS_MODULE
/* the keep-pairs module (the model's second unit of this body): the operands entries' EXL3_TC_KEEP_PAIRS twins alone,
 * name_k; the module above keeps every kernel as it was */
#define TC_KEEP_PAIRS_OPERANDS(name, ...)                                    \
	extern "C" __global__ void __launch_bounds__(TC_MOE_ROUTE_THREADS)   \
		name##_k(struct exl3_tc_record record, unsigned char *arena) \
	{                                                                    \
		tc_operands<true, __VA_ARGS__>(record, arena);               \
	}
TC_OPERANDS_LIST(TC_KEEP_PAIRS_OPERANDS)
#undef TC_KEEP_PAIRS_OPERANDS
#undef TC_OPERANDS_LIST
#undef TC_LANE_OPERANDS_WIDTH
#undef TC_LANE_OPERANDS
#undef TC_SPLIT_OPERANDS_WIDTH
#else
#define TC_OPERANDS(name, ...)                                             \
	extern "C" __global__ void __launch_bounds__(TC_MOE_ROUTE_THREADS) \
		name(struct exl3_tc_record record, unsigned char *arena)   \
	{                                                                  \
		tc_operands<false, __VA_ARGS__>(record, arena);            \
	}
TC_OPERANDS_LIST(TC_OPERANDS)
#undef TC_OPERANDS
#undef TC_OPERANDS_LIST
#undef TC_LANE_OPERANDS_WIDTH
#undef TC_LANE_OPERANDS
#undef TC_SPLIT_OPERANDS_WIDTH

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

/* ---- products: warp items (job, projection, K slice, column group), column groups fastest ----
 * mixed: a narrow job's gate/up column groups past its width exit and its trellis rows hold its own column tiles; its
 * down items run narrow_k_steps k steps a slice (the slice count of the 640 shape). item_slices 2: an item two
 * adjacent slices (tc_moe_item), the warps' stashes behind the rings in the dynamic shared memory. order: FITQ's
 * I8X2 k order (exl3_tc_records.h enum exl3_tc_k_order; lane tiles: tc_moe_lane_item, no ring); rolled: the lane
 * items' passes rolled, for two blocks a multiprocessor (tc_moe_lane_item's); shared_rows: the gate/up launch of a
 * call whose operands are its rows' (exl3_tc_entries.shared_gate_up_rows, tc_operands'): a lane item's B operand its
 * row's (tc_moe_lane_item's shared_pairs; the host never launches it for the down pass). pointer_passes: the rolled
 * lane stream's passes at running pointers (tc_moe_lane_item's); A4NX's I8X2 in the fragment order: its ring steps at
 * running pointers (tc_moe_item's pointer_steps). */
template <int k_steps, int narrow_k_steps, int bits_x2, int codebook,
	  bool mixed, int item_slices = 1, int form = EXL3_TC_FORM_F16,
	  int order = EXL3_TC_FRAGMENT_ORDER, bool rolled = false,
	  bool shared_rows = false, bool pointer_passes = false,
	  bool lean_items = false>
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
	/* shared rows: the gate/up pass alone (a constant pass) */
	const bool down = !shared_rows && record.pass != 0u;
	struct tc_moe_products p;
	p.k_tiles = (int)((down ? record.intermediate : TC_MOE_HIDDEN) / TC_MOE_TILE);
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
	 * four) */
	constexpr int lane_slices = lane_tiles && lean_items && shared_rows &&
						    k_steps == TWENTY_K_STEPS ?
					    TC_MOE_LANE_ITEM_SLICES :
					    1;
	static_assert(
		EXL3_TC_MOE_HIDDEN / TC_MOE_TILE / k_steps % lane_slices == 0,
		"slices an item: whole items of the hidden width's slices");
	const int column_groups = p.n_tiles / column_tiles;
	typedef typename tc_item_index<lane_tiles>::type item_index;
	const item_index warps =
		(item_index)gridDim.x * (TC_MOE_LANE_THREADS / TC_MOE_WARP);
	int item_lane_slices = lane_slices;
	while (item_lane_slices > 1 &&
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
	for (item_index item = (item_index)blockIdx.x *
				       (TC_MOE_LANE_THREADS / TC_MOE_WARP) +
			       (threadIdx.x >> TC_MOE_WARP_SHIFT);
	     item < items; item += warps) {
		int job_index, column_group, slice, projection_index;
		if constexpr (lane_tiles && shared_rows) {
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
			slice = rest % slices * item_slices;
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
						 lane_slices>(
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
						lean_items, lane_slices>(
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
#define TC_PRODUCTS_LEAN(k_steps, bits_x2, shared, name)                      \
	extern "C" __global__ void __launch_bounds__(                         \
		TC_MOE_LANE_THREADS, TC_PRODUCT_BLOCKS_PER_MULTIPROCESSOR)    \
		name(struct exl3_tc_record record, unsigned char *arena)      \
	{                                                                     \
		tc_products<k_steps, k_steps, bits_x2, EXL3_CODEBOOK_FITQ,    \
			    false, 1, EXL3_TC_FORM_I8X2, EXL3_TC_LANE_STREAM, \
			    true, shared, true, true>(record, arena);         \
	}
#define TC_PRODUCTS_LEAN_WIDTH(width, bits_x2, part)                        \
	TC_PRODUCTS_LEAN(TWENTY_K_STEPS, bits_x2, false,                    \
			 exl3_tc_products_t20_##part##width##_i8x2r_b2pl)   \
	TC_PRODUCTS_LEAN(FORTY_K_STEPS, bits_x2, false,                     \
			 exl3_tc_products_t40_##part##width##_i8x2r_b2pl)   \
	TC_PRODUCTS_LEAN(SIXTEEN_K_STEPS, bits_x2, false,                   \
			 exl3_tc_products_t16_##part##width##_i8x2r_b2pl)   \
	TC_PRODUCTS_LEAN(THIRTY_TWO_K_STEPS, bits_x2, false,                \
			 exl3_tc_products_t32_##part##width##_i8x2r_b2pl)   \
	TC_PRODUCTS_LEAN(TWENTY_K_STEPS, bits_x2, true,                     \
			 exl3_tc_products_t20_##part##width##_i8x2r_b2pl_s) \
	TC_PRODUCTS_LEAN(FORTY_K_STEPS, bits_x2, true,                      \
			 exl3_tc_products_t40_##part##width##_i8x2r_b2pl_s)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TC_PRODUCTS_LEAN_WIDTH, fitq_)
#undef TC_PRODUCTS_LEAN_WIDTH
#undef TC_PRODUCTS_LEAN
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
 * multiprocessor (the registers to hold them); the same sums. */
template <int slices, int row_blocks, bool mixed, int form, int down_bits_x2 = 0,
	  int order = EXL3_TC_FRAGMENT_ORDER, bool ahead = false>
__device__ __forceinline__ void tc_activate(const struct exl3_tc_record &record,
					    unsigned char *arena)
{
	const struct tc_workspace w = tc_workspace_of(record, arena);
	const struct expert_job_record *jobs =
		(const struct expert_job_record *)(arena + record.jobs_offset);
	const uint32_t inner = record.intermediate;
	/* the short forms' 16 gate/up slices go with 2 down slices, the long forms' 8 with one (exl3_tc.c names the
	 * forms by the pairs, or the short ones at every row count: exl3_tc_prepare_short) */
	const int down_slices = slices == (int)EXL3_TC_GATE_UP_SLICES ?
					(int)EXL3_TC_DOWN_SLICES :
					1;
	for (int64_t routed = blockIdx.x; routed < w.pairs; routed += gridDim.x) {
		uint32_t job_index, row;
		if constexpr (ahead) {
			if (!tc_routed_entry_warp(jobs, record.job_capacity,
						  routed, &job_index, &row))
				break; /* uniform a block: past the routed pairs */
		} else if (!tc_routed_entry(jobs, record.job_capacity, routed,
					    &job_index, &row))
			break; /* uniform a block: past the routed pairs */
		const struct expert_job_record &job = jobs[job_index];
		const uint32_t width = tc_job_width<mixed>(record, job); /* the matrices' own shape */
		tc_moe_activate_pair<slices, row_blocks, mixed, form,
				     down_bits_x2, order, ahead>(
			job.pair_index[row], inner, w.gate, w.up,
			w.pairs * inner,
			(const __half *)(arena + tc_svh_offset(job.gate_offset,
							       TC_MOE_HIDDEN,
							       width,
							       record.bits_x2)),
			(const __half *)(arena + tc_svh_offset(job.up_offset,
							       TC_MOE_HIDDEN,
							       width,
							       record.bits_x2)),
			(const __half *)(arena +
					 tc_suh_offset(
						 job.down_offset, width,
						 TC_MOE_HIDDEN,
						 tc_down_bits_x2<down_bits_x2>(
							 record))),
			w.down_halves, w.down_unscale, down_slices,
			(double)record.activation_limit, width);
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

/* ---- combine: one (row, 128 outputs) a block, a warp a route (slot), the routes' FMAs in slot order ---- */
template <int slices>
__device__ __forceinline__ void tc_combine(const struct exl3_tc_record &record,
					   unsigned char *arena)
{
	extern __shared__ __align__(TC_SHARED_ALIGNMENT) unsigned char combine_shared[];
	const struct tc_workspace w = tc_workspace_of(record, arena);
	double *values = (double *)combine_shared; /* [routes][128] */
	float *route_weight = (float *)(values + PAIRS_PER_ROW * TC_MOE_TRANSFORM);
	int *route_live = (int *)(route_weight + PAIRS_PER_ROW);
	float *output = (float *)(arena + record.output_offset);
	const int lane = threadIdx.x & TC_MOE_LANE_MASK, warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
	const int64_t blocks = TC_MOE_HIDDEN / TC_MOE_TRANSFORM, tasks = (int64_t)record.row_count * blocks;
	for (int64_t task = blockIdx.x; task < tasks; task += gridDim.x) {
		const int64_t row = task / blocks, first_column = (task % blocks) * TC_MOE_TRANSFORM;
		for (int route = warp; route < (int)PAIRS_PER_ROW; route += (int)(blockDim.x / TC_MOE_WARP)) {
			const struct exl3_tc_by_pair entry =
				w.by_pair[row * PAIRS_PER_ROW + route];
			if (lane == 0) {
				route_live[route] = entry.is_routed != 0u;
				route_weight[route] = entry.route_weight;
			}
			if (entry.is_routed == 0u)
				continue;
			tc_moe_route_values<slices>(
				w.down, w.pairs * TC_MOE_HIDDEN,
				row * PAIRS_PER_ROW + route, first_column,
				(const __half *)(arena + entry.svh_offset),
				lane, values + route * TC_MOE_TRANSFORM);
		}
		__syncthreads();
		if (threadIdx.x < TC_MOE_TRANSFORM) {
			double sum = 0.0;
			for (int route = 0; route < (int)PAIRS_PER_ROW; route++)
				if (route_live[route])
					sum = __fma_rn(
						values[route * TC_MOE_TRANSFORM +
						       threadIdx.x],
						(double)route_weight[route],
						sum);
			const float value = __double2float_rn(sum);
			const int64_t place = row * TC_MOE_HIDDEN + first_column + threadIdx.x;
			if (record.shared_sum != 0u) { /* the shared expert's row plus the sum, rounded once */
				uint16_t *const shared = (uint16_t *)(arena + record.shared_offset);
				const float row = linear_bfloat16_value(shared[place]);
				shared[place] = (uint16_t)linear_bfloat16_bits(__fadd_rn(value, row));
			} else {
				output[place] = value;
			}
		}
		__syncthreads();
	}
}

extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s2(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine<EXL3_TC_DOWN_SLICES>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TC_COMBINE_THREADS)
	exl3_tc_combine_s1(struct exl3_tc_record record, unsigned char *arena)
{
	tc_combine<1>(record, arena);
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

#endif /* EXL3_TC_MOE_KEEP_PAIRS_MODULE */
