/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_exl3_tcp_moe.cuh: the routed experts of one EXL3 layer on the tensor cores for prefill-sized calls (more than
 * 64 rows), from the router's picks, one TP rank's intermediate slice (exl3_tc_records.h; arithmetic:
 * kernel_exl3_tcp.cuh, Morrowmake's `moe_out_prefill_try`, GNmac's prefill MoE). Device code only, sm_80: the body of a
 * model's module, whose unit defines EXL3_TC_MOE_HIDDEN (these kernels' TC_MOE_HIDDEN, or the build stops),
 * EXL3_TC_MOE_ROUTES_PER_ROW, EXL3_TC_MOE_EXPERTS, EXL3_TC_MOE_ROUTE_EXPERTS (an expert a half: twice the experts),
 * EXL3_TC_MOE_CONE_FIRST_LAYER (a row's cone counts from it) and EXL3_TC_MOE_WIDTH_OF(intermediate, rotation, expert)
 * and includes it once (a generic body); its required traps: EXL3_TCP_REQUIRED_TRAPS. The GEMMs keep one block a
 * multiprocessor (255 registers), or (_b2, --exl3_tcp_two_blocks) two (128 registers, the k16 steps not unrolled): no
 * spill, each output's MMA and add order the same. Kernels:
 *   route: one block, the pairs grouped by local expert into 64-row tiles, the experts by decreasing rows;
 *   retile (half_rows, split_overlap mode 7): one block, the route's tiles a half each for the down GEMMs;
 *   operands: a block a (sorted position, projection) task, or (FITQ, exl3_tcp_record.shared_gate_up_rows) a row;
 *   gemm_{gate_up,gate,up}_i{640,512}_k{3,2}, gemm_down_i{640,512}_k{3,2}: a block an item (tile, projection, column
 *     block);
 *   down_i{640,512}: a warp a sorted position;
 *   FITQ (--fitq_prefill_row_sums=1, exl3_tcp_record.operand_residuals): operands_rs and down_*_rs also write each
 *     operand row's centre residual once, which the GEMMs' _rs forms read instead of summing the rows in every column
 *     block (kernel_exl3_tcp.cuh's tcp_row_residual: the same bits);
 *   FITQ's INT8 operands (exl3_tc_entries.form I8X2, --fitq_prefill_form=1; the lane stream, a gate/up operand a row):
 *     operands_i8x2 and down_i{640,512}[_d<width>]_i8x2 write each row's bytes, step and residual, and
 *     gemm_{gate_up,down}_i{640,512}_fitq_<width>_i8x2 (kernel_exl3_tcp_lanes.cuh) take them, gate and up in one launch
 *     at every row count;
 *   a mul1 map's INT8 operands (form I8X2, --exl3_prefill_form=1): operands_i8x2q and down_i{640,512}[_d<width>]_i8x2q
 *     write each row's bytes in the products' order, and gemm_{gate_up,gate,up,down}_i{640,512}_<width>_i8x2q
 *     (kernel_exl3_tcp_mul1.cuh) take them, two blocks a multiprocessor, the FP16 forms' items;
 *   a unit also defining EXL3_TC_MOE_WIDE_ROTATION_MODULE builds operands, operands_rs, operands_i8x2 and stats alone,
 *     under their names, at FITQ's 1,024-wide input rotation (kernel_exl3_tc.cuh TC_MOE_INPUT_ROTATION);
 *   combine: a warp a (row, 512 outputs), FP32 out.
 * --exl3_expert_rotation (record.rotation, intermediate 640): each expert 640 or 512 wide (EXL3_TC_MOE_WIDTH_OF), the
 * 640 layout throughout; gemm_*_m640_k{3,2} and down_m640 run each tile or position at its expert's width, bitwise the
 * i640 / i512 forms' per route; route, operands and combine read the width with every record.
 * Split calls (exl3_tc.h entries' down_bits_x2: a layer's w2 at another width than its w1 and w3):
 * down_i{640,512,<full>}_d<width> place the down suh at that width (the record's bits_x2 the gate and up matrices');
 * the down GEMM and the combine take records of the down width.
 */
#if !defined(EXL3_TC_MOE_HIDDEN) || !defined(EXL3_TC_MOE_ROUTES_PER_ROW) || \
	!defined(EXL3_TC_MOE_EXPERTS) ||                                    \
	!defined(EXL3_TC_MOE_ROUTE_EXPERTS) ||                              \
	!defined(EXL3_TC_MOE_CONE_FIRST_LAYER) ||                           \
	!defined(EXL3_TC_MOE_WIDTH_OF)
#error "an EXL3 TCP MoE instance defines its geometry before this body"
#endif
#include "exl3_records.h"
#include "engine/formats/weights/exl3_storage.h"
#include "exl3_tc_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/program/step_records.h"
#include "kernel_exl3_tcp.cuh"
#include "kernel_exl3_tcp_lanes.cuh"
#include "kernel_exl3_tcp_mul1.cuh"

#define PAIRS_PER_ROW EXL3_TC_MOE_ROUTES_PER_ROW
#define TCP_BITS_X2_A_BYTE 16u /* a byte's 8 bits, twice (bits_x2) */
#define TCP_WIDE_INTERMEDIATE 640 /* a rank's intermediate slice (the 640/640/512/512 split) */
#define TCP_NARROW_INTERMEDIATE 512
static_assert(EXL3_TC_MOE_HIDDEN == TC_MOE_HIDDEN &&
		      EXL3_TCP_TILE_ROWS == TCP_TILE_ROWS &&
		      EXL3_TCP_JOINT_ROWS == TCP_JOINT_ROWS &&
		      EXL3_TCP_CHUNK_ROWS == TCP_CHUNK_ROWS &&
		      EXL3_TCP_GEMM_THREADS == TCP_GEMM_THREADS &&
		      EXL3_TCP_OPERAND_THREADS ==
			      TC_MOE_WARP *
				      (TC_MOE_HIDDEN / (TCP_SPANS_PER_WARP *
							TCP_SPAN_VALUES)) &&
		      EXL3_TCP_DOWN_THREADS == TC_MOE_WARP * TCP_DOWN_WARPS,
	      "one geometry");

struct tcp_parts { /* the record's workspace (exl3_tc_records.h) */
	__half *operand;
	float *down_result, *gate_result, *up_result, *unscale;
	float *residual; /* FITQ's _rs forms: the running launch's operand rows' centre residuals, as unscale */
	int32_t *table;
	int64_t pairs, projections;
};
__device__ __forceinline__ struct tcp_parts
tcp_parts_of(const struct exl3_tcp_record &record, unsigned char *arena)
{
	struct tcp_parts parts;
	parts.pairs = (int64_t)record.row_count * PAIRS_PER_ROW;
	parts.projections = record.row_count <= TCP_JOINT_ROWS ? TC_MOE_OPERAND_PROJECTIONS : 1;
	float *base = (float *)(arena + record.workspace_offset);
	parts.operand = (__half *)base;
	parts.down_result = base;
	parts.gate_result = base + parts.pairs * parts.projections * TC_MOE_HIDDEN;
	parts.up_result = parts.gate_result + parts.pairs * record.intermediate;
	parts.unscale = parts.up_result + parts.pairs * record.intermediate;
	const int64_t row_words =
		(parts.pairs * parts.projections + TCP_ALIGNED_WORDS - 1) / TCP_ALIGNED_WORDS * TCP_ALIGNED_WORDS;
	parts.residual = parts.unscale + row_words;
	parts.table = (int32_t *)(parts.residual + row_words);
	return parts;
}
__device__ __forceinline__ const struct router_pick &
tcp_pick(const struct exl3_tcp_record &record, unsigned char *arena,
	 int64_t pair)
{
	return ((const struct router_pick *)(arena +
					     record.picks_offset))[pair];
}
/* An expert's matrix (0 gate, 1 up, 2 down): its trellis, then FP16 suh[input], svh[output]; the expert `width`
 * wide (tcp_width). */
__device__ __forceinline__ uint64_t
tcp_matrix(const struct exl3_tcp_record &record, unsigned char *arena,
	   int expert, int projection)
{
	return ((const uint64_t *)(arena + record.expert_offsets_offset))[expert * TC_MOE_PROJECTIONS + projection];
}
__device__ __forceinline__ uint32_t
tcp_width(const struct exl3_tcp_record &record, int expert)
{
	return EXL3_TC_MOE_WIDTH_OF(record.intermediate, record.rotation,
				    (uint32_t)expert);
}
__device__ __forceinline__ uint64_t tcp_suh(const struct exl3_tcp_record &record,
					    int projection, uint64_t matrix,
					    uint32_t width)
{
	const uint64_t input = projection < TCP_DOWN_PROJECTION ? TC_MOE_HIDDEN : width;
	const uint64_t output = projection < TCP_DOWN_PROJECTION ? width : TC_MOE_HIDDEN;
	/* the layer's one gate and up suh */
	if (projection < TCP_DOWN_PROJECTION && record.gate_up_suh_offset != 0u)
		return record.gate_up_suh_offset;
	return matrix + input * output * record.bits_x2 / TCP_BITS_X2_A_BYTE +
	       tc_moe_suh_place(record.suh_last, output);
}
__device__ __forceinline__ uint64_t tcp_svh(const struct exl3_tcp_record &record,
					    int projection, uint64_t matrix,
					    uint32_t width)
{
	return matrix +
	       (uint64_t)TC_MOE_HIDDEN * width * record.bits_x2 /
		       TCP_BITS_X2_A_BYTE +
	       tc_moe_svh_place(
		       record.suh_last,
		       projection < TCP_DOWN_PROJECTION ? TC_MOE_HIDDEN : width,
		       projection < TCP_DOWN_PROJECTION ? width :
							  TC_MOE_HIDDEN);
}

/* A pair's local expert, or -1: a full step's row whose output at the record's decoder layer nothing reads takes no
 * route (cone_layer, the cone); half (half_rows): its route expert 2 e + h, h its row's half (tcp_route_paired). */
__device__ __forceinline__ int
tcp_route_of(const struct exl3_tcp_record &record, unsigned char *arena,
	     int64_t pair, bool half)
{
	const struct step_row_record *const rows =
		(const struct step_row_record *)(arena + record.step_offset +
						 STEP_BLOCK_BYTES_VALUE);
	const uint32_t expert = tcp_pick(record, arena, pair).expert;
	const uint32_t flags = record.cone_layer != 0 ? rows[pair / PAIRS_PER_ROW].flags : 0u;
	if (expert >= EXL3_TC_MOE_EXPERTS ||
	    STEP_ROW_CONE_SKIPS(flags, record.cone_layer -
					       EXL3_TC_MOE_CONE_FIRST_LAYER))
		return -1;
	return half ? TCP_HALVES * (int)expert + (pair / PAIRS_PER_ROW >= record.half_rows ? 1 : 0) : (int)expert;
}

#ifndef EXL3_TC_MOE_WIDE_ROTATION_MODULE
extern "C" __global__ void __launch_bounds__(TCP_ROUTE_THREADS)
	exl3_tcp_route(struct exl3_tcp_record record, unsigned char *arena)
{
	const struct tcp_parts parts = tcp_parts_of(record, arena);
	for (int expert = threadIdx.x; expert < (int)EXL3_TC_MOE_EXPERTS;
	     expert += blockDim.x)
		for (int projection = 0; projection < TC_MOE_PROJECTIONS; projection++)
			if ((tcp_matrix(record, arena, expert, projection) & TCP_VECTOR_MASK) != 0)
				__trap();
	/* half_rows: the gate/up tiles over both halves (tcp_route_paired), the halves' down tiles by retile */
	if (record.half_rows != 0)
		tcp_route_paired<false>(
			parts.pairs, [&](int64_t pair) { return tcp_route_of(record, arena, pair, true); },
			parts.table);
	else
		tcp_route(
			parts.pairs, (int)EXL3_TC_MOE_EXPERTS, 1,
			[&](int64_t pair) {
				return tcp_route_of(record, arena, pair, false);
			},
			parts.table);
}

/* half_rows, behind the gate/up GEMMs: the route table's tiles become each half's down tiles (tcp_route_paired). */
extern "C" __global__ void __launch_bounds__(TCP_ROUTE_THREADS)
	exl3_tcp_retile(struct exl3_tcp_record record, unsigned char *arena)
{
	const struct tcp_parts parts = tcp_parts_of(record, arena);
	tcp_route_paired<true>(
		parts.pairs, [&](int64_t pair) { return tcp_route_of(record, arena, pair, true); }, parts.table);
}

#endif

/* form I8X2: a row's K bytes q, then K bytes q2 (FITQ, shared_gate_up_rows), or the 2 K bytes in mul1's order, in the
 * first half of its FP16 place's bytes; its step and residual, with shared rows at every projection the workspace
 * holds */
template <bool fitq_residuals, int form = EXL3_TC_FORM_F16,
	  int codebook = EXL3_CODEBOOK_FITQ>
__device__ __forceinline__ void
tcp_operands(const struct exl3_tcp_record &record, unsigned char *arena)
{
	const struct tcp_parts parts = tcp_parts_of(record, arena);
	constexpr bool int8 = form == EXL3_TC_FORM_I8X2;
	const int first = record.pass == EXL3_TCP_UP ? 1 : 0;
	const int64_t projections = int8 ? parts.projections :
				    record.pass == EXL3_TCP_GATE_AND_UP ?
					   TC_MOE_OPERAND_PROJECTIONS :
					   1;
	const int32_t *sorted = parts.table + TCP_TABLE_COUNTS;
	const int64_t routed = parts.table[TCP_TABLE_ROUTED];
	/* shared_gate_up_rows: a task a row of the call, by its last routed pair's gate suh (every expert's gate and
	 * up suh the same); a row without a routed pair none. Its scale and residual go to each of the row's
	 * (position, projection)s, where the products read a pair's own */
	const bool shared = record.shared_gate_up_rows != 0;
	const int32_t *positions =
		parts.table +
		tcp_position_offset(parts.pairs, EXL3_TC_MOE_ROUTE_EXPERTS);
	const int64_t tasks = !shared	  ? routed * projections :
			      routed != 0 ? record.row_count :
					    0;
	for (int64_t task = blockIdx.x; task < tasks; task += gridDim.x) {
		int projection = 0;
		int64_t pair, place = task;
		const int64_t first_route = task * PAIRS_PER_ROW;
		if (shared) {
			pair = -1;
			for (int64_t route = first_route;
			     route < first_route + PAIRS_PER_ROW; route++)
				if (positions[route] >= 0)
					pair = route;
			if (pair < 0)
				continue;
			place = positions[pair] * projections;
		} else {
			projection = first + (int)(task % projections);
			pair = sorted[task / projections];
		}
		const int expert = (int)tcp_pick(record, arena, pair).expert;
		tcp_operand_row<TC_MOE_HIDDEN, fitq_residuals, form, codebook>(
			(const __nv_bfloat16 *)(arena + record.hidden_offset) +
				(pair / PAIRS_PER_ROW) * TC_MOE_HIDDEN,
			(const __half *)(arena +
					 tcp_suh(record, projection,
						 tcp_matrix(record, arena,
							    expert, projection),
						 tcp_width(record, expert))),
			parts.operand + task * (int8 ? 1 : TC_MOE_HI_LO_ROWS) *
						TC_MOE_HIDDEN,
			parts.unscale + place, parts.residual + place);
		if (!shared || threadIdx.x != 0)
			continue;
		for (int64_t route = first_route;
		     route < first_route + PAIRS_PER_ROW; route++)
			for (int64_t other = 0;
			     other < projections && positions[route] >= 0;
			     other++) {
				const int64_t copy =
					positions[route] * projections + other;
				parts.unscale[copy] = parts.unscale[place];
				if constexpr (fitq_residuals || int8)
					parts.residual[copy] =
						parts.residual[place];
			}
	}
}
extern "C" __global__ void __launch_bounds__(EXL3_TCP_OPERAND_THREADS)
	exl3_tcp_operands(struct exl3_tcp_record record, unsigned char *arena)
{
	tcp_operands<false>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TCP_OPERAND_THREADS)
	exl3_tcp_operands_rs(struct exl3_tcp_record record, unsigned char *arena)
{
	tcp_operands<true>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TCP_OPERAND_THREADS)
	exl3_tcp_operands_i8x2(struct exl3_tcp_record record,
			       unsigned char *arena)
{
	tcp_operands<false, EXL3_TC_FORM_I8X2>(record, arena);
}

#ifndef EXL3_TC_MOE_WIDE_ROTATION_MODULE
extern "C" __global__ void __launch_bounds__(EXL3_TCP_OPERAND_THREADS)
	exl3_tcp_operands_i8x2q(struct exl3_tcp_record record,
				unsigned char *arena)
{
	tcp_operands<false, EXL3_TC_FORM_I8X2, EXL3_CODEBOOK_MUL1>(record,
								   arena);
}
/* A GEMM launch's parameters: the record's pass reads the gate/up operands or the down operand (the gate results'
 * region) and writes its projections' results. */
__device__ __forceinline__ struct tcp_gemm
tcp_gemm_of(const struct exl3_tcp_record &record, unsigned char *arena)
{
	const struct tcp_parts parts = tcp_parts_of(record, arena);
	const bool down = record.pass == EXL3_TCP_DOWN;
	struct tcp_gemm p;
	p.table = parts.table;
	p.pairs = parts.pairs;
	p.experts = EXL3_TC_MOE_EXPERTS;
	p.operand = down ? (const __half *)parts.gate_result : parts.operand;
	p.unscale = parts.unscale;
	p.residual = parts.residual;
	p.out = down			   ? parts.down_result :
		record.pass == EXL3_TCP_UP ? parts.up_result :
					     parts.gate_result;
	p.out_projection = down ? 0 : parts.up_result - parts.gate_result;
	p.lane_stream = (int)record.lane_stream;
	p.shared_rows = !down && record.shared_gate_up_rows != 0;
	/* a part's tiles: the first half's come first (tcp_route's halves) */
	p.first_tile = record.part == EXL3_TCP_SECOND_HALF ? parts.table[TCP_TABLE_FIRST_TILES] : 0;
	p.end_tile = record.part == EXL3_TCP_FIRST_HALF ? parts.table[TCP_TABLE_FIRST_TILES] :
							  parts.table[TCP_TABLE_TILES];
	return p;
}

/* A route tile's expert: its route expert less the experts of a second half's (tcp_route's halves). */
__device__ __forceinline__ int tcp_route_expert(int route_expert)
{
	return route_expert % (int)EXL3_TC_MOE_EXPERTS;
}

template <typename shape>
__device__ __forceinline__ void
tcp_gemm_launch(const struct exl3_tcp_record &record, unsigned char *arena)
{
	tcp_gemm_item<shape>(
		tcp_gemm_of(record, arena),
		[&](int expert, int projection) {
			return (const unsigned char *)(arena + tcp_matrix(record, arena, tcp_route_expert(expert),
									  projection));
		},
		[&](int expert) { return (int)tcp_width(record, tcp_route_expert(expert)); });
}

template <typename wide, typename narrow>
__device__ __forceinline__ void
tcp_gemm_hybrid_launch(const struct exl3_tcp_record &record,
		       unsigned char *arena)
{
	tcp_gemm_hybrid_item<wide, narrow>(
		tcp_gemm_of(record, arena),
		[&](int expert, int projection) {
			return (const unsigned char *)(arena + tcp_matrix(record, arena, tcp_route_expert(expert),
									  projection));
		},
		[&](int expert) { return (int)tcp_width(record, tcp_route_expert(expert)); });
}

/* --exl3_tcp_two_blocks: each form also at two blocks a multiprocessor (128 registers, compact k16 steps: no spill),
 * named with _b2; the same MMA and add order for every output */
#define TCP_GEMM_TWO_BLOCKS 2
#define TCP_GEMM(name, shape, blocks)                                          \
	extern "C" __global__ void __launch_bounds__(TCP_GEMM_THREADS, blocks) \
		name(struct exl3_tcp_record record, unsigned char *arena)      \
	{                                                                      \
		tcp_gemm_launch<shape>(record, arena);                         \
	}
#define TCP_GATE_UP(inner, bits, two, codebook, residuals)                                      \
	tcp_gate_up_shape<TC_MOE_HIDDEN, inner, bits, TC_MOE_OPERAND_PROJECTIONS, 0, false, two, codebook, \
			  residuals>
#define TCP_GATE(inner, bits, two, codebook, residuals) \
	tcp_gate_up_shape<TC_MOE_HIDDEN, inner, bits, 1, 0, false, two, codebook, residuals>
#define TCP_UP(inner, bits, two, codebook, residuals) \
	tcp_gate_up_shape<TC_MOE_HIDDEN, inner, bits, 1, 1, false, two, codebook, residuals>
#define TCP_DOWN(inner, bits, two, codebook, residuals) \
	tcp_down_shape<TC_MOE_HIDDEN, inner, bits, false, two, codebook, residuals>
/* --exl3_expert_rotation: experts of 640 or 512 columns at the 640 shapes */
#define TCP_GATE_UP_MIXED(bits, two, codebook)                        \
	tcp_gate_up_shape<TC_MOE_HIDDEN, TCP_WIDE_INTERMEDIATE, bits, \
			  TC_MOE_OPERAND_PROJECTIONS, 0, true, two, codebook>
#define TCP_GATE_MIXED(bits, two, codebook)                                 \
	tcp_gate_up_shape<TC_MOE_HIDDEN, TCP_WIDE_INTERMEDIATE, bits, 1, 0, \
			  true, two, codebook>
#define TCP_UP_MIXED(bits, two, codebook)                                   \
	tcp_gate_up_shape<TC_MOE_HIDDEN, TCP_WIDE_INTERMEDIATE, bits, 1, 1, \
			  true, two, codebook>
#define TCP_DOWN_MIXED(bits, two, codebook)                                   \
	tcp_down_shape<TC_MOE_HIDDEN, TCP_WIDE_INTERMEDIATE, bits, true, two, \
		       codebook>
/* the 640 hybrid (tcp_gemm_hybrid_item): two 256-column blocks of two tiles a warp, then 128 columns of one */
#define TCP_GEMM_HYBRID(name, projections, first, bits, codebook, two, blocks, residuals)                        \
	extern "C" __global__ void __launch_bounds__(TCP_GEMM_THREADS, blocks)                                     \
		name(struct exl3_tcp_record record, unsigned char *arena)                                          \
	{                                                                                                          \
		tcp_gemm_hybrid_launch<tcp_shape<TC_MOE_HIDDEN, TCP_WIDE_INTERMEDIATE, projections, first,         \
						 TCP_WIDE_TILES, bits, false, true, two, codebook, residuals>,     \
				       tcp_shape<TC_MOE_HIDDEN, TCP_WIDE_INTERMEDIATE, projections, first, 1, bits, \
						 false, false, two, codebook, residuals> >(record, arena);         \
	}
/* a width's forms (width: its entry part, bits: its bits_x2), each at one or two blocks a multiprocessor; mul1's
 * exl3_tcp_gemm_<projection>_<shape>_<width><suffix>, A4NX's exl3_tcp_gemm_<projection>_<shape>_a4nx_<width><suffix> */
#define TCP_GEMM_WIDTH(width, bits, codebook, part, suffix, two, blocks)                                             \
	TCP_GEMM(exl3_tcp_gemm_gate_up_i640_##part##width##suffix,                                                   \
		 TCP_GATE_UP(TCP_WIDE_INTERMEDIATE, bits, two, codebook, false), blocks)                             \
	TCP_GEMM(exl3_tcp_gemm_gate_i640_##part##width##suffix,                                                      \
		 TCP_GATE(TCP_WIDE_INTERMEDIATE, bits, two, codebook, false), blocks)                                \
	TCP_GEMM(exl3_tcp_gemm_up_i640_##part##width##suffix,                                                        \
		 TCP_UP(TCP_WIDE_INTERMEDIATE, bits, two, codebook, false), blocks)                                  \
	TCP_GEMM(exl3_tcp_gemm_down_i640_##part##width##suffix,                                                      \
		 TCP_DOWN(TCP_WIDE_INTERMEDIATE, bits, two, codebook, false), blocks)                                \
	TCP_GEMM(exl3_tcp_gemm_gate_up_i512_##part##width##suffix,                                                   \
		 TCP_GATE_UP(TCP_NARROW_INTERMEDIATE, bits, two, codebook, false), blocks)                           \
	TCP_GEMM(exl3_tcp_gemm_gate_i512_##part##width##suffix,                                                      \
		 TCP_GATE(TCP_NARROW_INTERMEDIATE, bits, two, codebook, false), blocks)                              \
	TCP_GEMM(exl3_tcp_gemm_up_i512_##part##width##suffix,                                                        \
		 TCP_UP(TCP_NARROW_INTERMEDIATE, bits, two, codebook, false), blocks)                                \
	TCP_GEMM(exl3_tcp_gemm_down_i512_##part##width##suffix,                                                      \
		 TCP_DOWN(TCP_NARROW_INTERMEDIATE, bits, two, codebook, false), blocks)                              \
	TCP_GEMM(exl3_tcp_gemm_gate_up_m640_##part##width##suffix, TCP_GATE_UP_MIXED(bits, two, codebook), blocks)   \
	TCP_GEMM(exl3_tcp_gemm_gate_m640_##part##width##suffix, TCP_GATE_MIXED(bits, two, codebook), blocks)         \
	TCP_GEMM(exl3_tcp_gemm_up_m640_##part##width##suffix, TCP_UP_MIXED(bits, two, codebook), blocks)             \
	TCP_GEMM(exl3_tcp_gemm_down_m640_##part##width##suffix, TCP_DOWN_MIXED(bits, two, codebook), blocks)         \
	TCP_GEMM_HYBRID(exl3_tcp_gemm_gate_up_h640_##part##width##suffix, TC_MOE_OPERAND_PROJECTIONS, 0, bits,       \
			codebook, two, blocks, false)                                                                \
	TCP_GEMM_HYBRID(exl3_tcp_gemm_gate_h640_##part##width##suffix, 1, 0, bits, codebook, two, blocks, false)     \
	TCP_GEMM_HYBRID(exl3_tcp_gemm_up_h640_##part##width##suffix, 1, 1, bits, codebook, two, blocks, false)
/* FITQ's: the base forms (no rotation), exl3_tcp_gemm_<projection>_<shape>_fitq_<width><suffix>; residuals: the _rs
 * forms, which read the operand launches' row residuals */
#define TCP_GEMM_BASE_WIDTH(width, bits, codebook, part, suffix, two, blocks, residuals)                             \
	TCP_GEMM(exl3_tcp_gemm_gate_up_i640_##part##width##suffix,                                                   \
		 TCP_GATE_UP(TCP_WIDE_INTERMEDIATE, bits, two, codebook, residuals), blocks)                         \
	TCP_GEMM(exl3_tcp_gemm_gate_i640_##part##width##suffix,                                                      \
		 TCP_GATE(TCP_WIDE_INTERMEDIATE, bits, two, codebook, residuals), blocks)                            \
	TCP_GEMM(exl3_tcp_gemm_up_i640_##part##width##suffix,                                                        \
		 TCP_UP(TCP_WIDE_INTERMEDIATE, bits, two, codebook, residuals), blocks)                              \
	TCP_GEMM(exl3_tcp_gemm_down_i640_##part##width##suffix,                                                      \
		 TCP_DOWN(TCP_WIDE_INTERMEDIATE, bits, two, codebook, residuals), blocks)                            \
	TCP_GEMM(exl3_tcp_gemm_gate_up_i512_##part##width##suffix,                                                   \
		 TCP_GATE_UP(TCP_NARROW_INTERMEDIATE, bits, two, codebook, residuals), blocks)                       \
	TCP_GEMM(exl3_tcp_gemm_gate_i512_##part##width##suffix,                                                      \
		 TCP_GATE(TCP_NARROW_INTERMEDIATE, bits, two, codebook, residuals), blocks)                          \
	TCP_GEMM(exl3_tcp_gemm_up_i512_##part##width##suffix,                                                        \
		 TCP_UP(TCP_NARROW_INTERMEDIATE, bits, two, codebook, residuals), blocks)                            \
	TCP_GEMM(exl3_tcp_gemm_down_i512_##part##width##suffix,                                                      \
		 TCP_DOWN(TCP_NARROW_INTERMEDIATE, bits, two, codebook, residuals), blocks)                          \
	TCP_GEMM_HYBRID(exl3_tcp_gemm_gate_up_h640_##part##width##suffix, TC_MOE_OPERAND_PROJECTIONS, 0, bits,       \
			codebook, two, blocks, residuals)                                                            \
	TCP_GEMM_HYBRID(exl3_tcp_gemm_gate_h640_##part##width##suffix, 1, 0, bits, codebook, two, blocks, residuals) \
	TCP_GEMM_HYBRID(exl3_tcp_gemm_up_h640_##part##width##suffix, 1, 1, bits, codebook, two, blocks, residuals)
#define TCP_GEMM_FORMS(suffix, two, blocks)                                 \
	EXL3_WIDTHS(EXL3_TC_WIDTH, TCP_GEMM_WIDTH, EXL3_CODEBOOK_MUL1, ,    \
		    suffix, two, blocks)                                    \
	EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TCP_GEMM_WIDTH, EXL3_CODEBOOK_A4NX, \
			 a4nx_, suffix, two, blocks)
TCP_GEMM_FORMS(, false, 1)
TCP_GEMM_FORMS(_b2, true, TCP_GEMM_TWO_BLOCKS)
/* FITQ: _rs, the operand launches' residuals (--fitq_prefill_row_sums=1), the GEMM summing no row, at one block a
 * multiprocessor or two (_rs_b2, --exl3_tcp_two_blocks: the epilogue's tile state in shared memory across the K loop,
 * tcp_run_tile); the forms that sum each row keep one block (the sums take the registers two blocks lack) */
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TCP_GEMM_BASE_WIDTH, EXL3_CODEBOOK_FITQ, fitq_, , false, 1, false)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TCP_GEMM_BASE_WIDTH, EXL3_CODEBOOK_FITQ, fitq_, _rs, false, 1, true)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TCP_GEMM_BASE_WIDTH, EXL3_CODEBOOK_FITQ, fitq_, _rs_b2, true,
		 TCP_GEMM_TWO_BLOCKS, true)
#undef TCP_GEMM_BASE_WIDTH
/* FITQ's INT8 products (kernel_exl3_tcp_lanes.cuh): gate and up in one launch from the call's operand rows, or the down
 * from its rows in the gate results' place, a tile's part of `rows` rows and `warps` groups of 128 outputs a block */
template <int bits_x2, int rows, int warps, int intermediate, bool down>
__device__ __forceinline__ void
tcp_lane_launch(const struct exl3_tcp_record &record, unsigned char *arena)
{
	const struct tcp_parts parts = tcp_parts_of(record, arena);
	const struct tcp_gemm tiles = tcp_gemm_of(record, arena);
	const struct tcp_lane_call call = {
		parts.table,
		parts.pairs,
		tiles.first_tile,
		tiles.end_tile,
		(const int8_t *)tiles.operand,
		down ? (int64_t)intermediate * (int64_t)sizeof(float) :
		       (int64_t)TC_MOE_HIDDEN * TCP_LANE_PLANES,
		!down,
		parts.unscale,
		parts.residual,
		down ? 1 : parts.projections,
		tiles.out,
		tiles.out_projection
	};
	tcp_lane_product<bits_x2, rows / TCP_ROW_GROUP, warps,
			 down ? intermediate : TC_MOE_HIDDEN,
			 down ? TC_MOE_HIDDEN : intermediate,
			 down ? 1 : TC_MOE_OPERAND_PROJECTIONS,
			 down ? TCP_DOWN_PROJECTION : 0>(
		call, [&](int expert, int projection) {
			return (const unsigned char *)(arena +
						       tcp_matrix(
							       record, arena,
							       tcp_route_expert(
								       expert),
							       projection));
		});
}
#define TCP_LANE_PRODUCT(name, bits, rows, warps, inner, down)             \
	extern "C" __global__ void __launch_bounds__(TC_MOE_WARP *(warps), \
						     TCP_LANE_BLOCKS)      \
		name(struct exl3_tcp_record record, unsigned char *arena)  \
	{                                                                  \
		tcp_lane_launch<bits, rows, warps, inner, down>(record,    \
								arena);    \
	}
#define TCP_LANE_GATE_UP_WARPS(inner) ((inner) / EXL3_TCP_LANE_WARP_COLUMNS)
#define TCP_LANE_WIDTH(width, bits, ...)                                       \
	TCP_LANE_PRODUCT(exl3_tcp_gemm_gate_up_i640_fitq_##width##_i8x2, bits, \
			 EXL3_TCP_LANE_GATE_UP_ROWS,                           \
			 TCP_LANE_GATE_UP_WARPS(TCP_WIDE_INTERMEDIATE),        \
			 TCP_WIDE_INTERMEDIATE, false)                         \
	TCP_LANE_PRODUCT(exl3_tcp_gemm_gate_up_i512_fitq_##width##_i8x2, bits, \
			 EXL3_TCP_LANE_GATE_UP_ROWS,                           \
			 TCP_LANE_GATE_UP_WARPS(TCP_NARROW_INTERMEDIATE),      \
			 TCP_NARROW_INTERMEDIATE, false)                       \
	TCP_LANE_PRODUCT(exl3_tcp_gemm_down_i640_fitq_##width##_i8x2, bits,    \
			 EXL3_TCP_LANE_DOWN_ROWS, EXL3_TCP_LANE_DOWN_WARPS,    \
			 TCP_WIDE_INTERMEDIATE, true)                          \
	TCP_LANE_PRODUCT(exl3_tcp_gemm_down_i512_fitq_##width##_i8x2, bits,    \
			 EXL3_TCP_LANE_DOWN_ROWS, EXL3_TCP_LANE_DOWN_WARPS,    \
			 TCP_NARROW_INTERMEDIATE, true)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TCP_LANE_WIDTH, )
#undef TCP_LANE_WIDTH
#undef TCP_LANE_GATE_UP_WARPS
#undef TCP_LANE_PRODUCT
/* a mul1 map's INT8 products (kernel_exl3_tcp_mul1.cuh): gate and up a tile a warp at 640 columns, two at 512, the
 * down two, as the FP16 base forms */
template <typename shape>
__device__ __forceinline__ void
tcp_mul1_launch(const struct exl3_tcp_record &record, unsigned char *arena)
{
	tcp_mul1_item<shape>(tcp_gemm_of(record, arena), [&](int expert,
							     int projection) {
		return (const unsigned char *)(arena +
					       tcp_matrix(
						       record, arena,
						       tcp_route_expert(expert),
						       projection));
	});
}
#define TCP_MUL1_PRODUCT(name, ...)                                           \
	extern "C" __global__ void __launch_bounds__(TCP_GEMM_THREADS,        \
						     TCP_MUL1_BLOCKS)         \
		name(struct exl3_tcp_record record, unsigned char *arena)     \
	{                                                                     \
		tcp_mul1_launch<tcp_mul1_shape<__VA_ARGS__> >(record, arena); \
	}
#define TCP_MUL1_INNER(place, inner, warp_tiles, width, bits)                 \
	TCP_MUL1_PRODUCT(exl3_tcp_gemm_gate_up_##place##_##width##_i8x2q,     \
			 TC_MOE_HIDDEN, inner, TC_MOE_OPERAND_PROJECTIONS, 0, \
			 warp_tiles, bits)                                    \
	TCP_MUL1_PRODUCT(exl3_tcp_gemm_gate_##place##_##width##_i8x2q,        \
			 TC_MOE_HIDDEN, inner, 1, 0, warp_tiles, bits)        \
	TCP_MUL1_PRODUCT(exl3_tcp_gemm_up_##place##_##width##_i8x2q,          \
			 TC_MOE_HIDDEN, inner, 1, 1, warp_tiles, bits)        \
	TCP_MUL1_PRODUCT(exl3_tcp_gemm_down_##place##_##width##_i8x2q, inner, \
			 TC_MOE_HIDDEN, 1, TCP_DOWN_PROJECTION,               \
			 TCP_WIDE_TILES, bits)
#define TCP_MUL1_WIDTH(width, bits, ...)                                     \
	TCP_MUL1_INNER(i640, TCP_WIDE_INTERMEDIATE, 1, width, bits)          \
	TCP_MUL1_INNER(i512, TCP_NARROW_INTERMEDIATE, TCP_WIDE_TILES, width, \
		       bits)
EXL3_WIDTHS(EXL3_TC_WIDTH, TCP_MUL1_WIDTH, )
#undef TCP_MUL1_WIDTH
#undef TCP_MUL1_INNER
#undef TCP_MUL1_PRODUCT
/* the full intermediate (EXL3_TC_MOE_FULL_SLICE, a literal: a pipeline stage's whole experts, no TP slice), A4NX at
 * one block a multiprocessor: exl3_tcp_gemm_<projection>_i<full>_a4nx_<width>, and exl3_tcp_down_i<full> below */
#ifdef EXL3_TC_MOE_FULL_SLICE
#define TCP_FULL_PASTE(first, second, third) first##second##third
#define TCP_FULL_NAME(first, second, third) TCP_FULL_PASTE(first, second, third)
#define TCP_GEMM_FULL(width, bits, codebook)                                 \
	TCP_GEMM(TCP_FULL_NAME(exl3_tcp_gemm_gate_up_i,                      \
			       EXL3_TC_MOE_FULL_SLICE, _a4nx_##width),       \
		 TCP_GATE_UP(EXL3_TC_MOE_FULL_SLICE, bits, false, codebook, false), \
		 1)                                                          \
	TCP_GEMM(TCP_FULL_NAME(exl3_tcp_gemm_gate_i, EXL3_TC_MOE_FULL_SLICE, \
			       _a4nx_##width),                               \
		 TCP_GATE(EXL3_TC_MOE_FULL_SLICE, bits, false, codebook, false), 1) \
	TCP_GEMM(TCP_FULL_NAME(exl3_tcp_gemm_up_i, EXL3_TC_MOE_FULL_SLICE,   \
			       _a4nx_##width),                               \
		 TCP_UP(EXL3_TC_MOE_FULL_SLICE, bits, false, codebook, false), 1)   \
	TCP_GEMM(TCP_FULL_NAME(exl3_tcp_gemm_down_i, EXL3_TC_MOE_FULL_SLICE, \
			       _a4nx_##width),                               \
		 TCP_DOWN(EXL3_TC_MOE_FULL_SLICE, bits, false, codebook, false), 1)
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TCP_GEMM_FULL, EXL3_CODEBOOK_A4NX)
#undef TCP_GEMM_FULL
#endif
#undef TCP_GEMM_WIDTH
#undef TCP_GEMM_FORMS
#undef TCP_GEMM_HYBRID
#undef TCP_GEMM
#undef TCP_GATE_UP
#undef TCP_GATE
#undef TCP_UP
#undef TCP_DOWN
#undef TCP_GATE_UP_MIXED
#undef TCP_GATE_MIXED
#undef TCP_UP_MIXED
#undef TCP_DOWN_MIXED

/* tcp_suh of a call's down matrix: at the record's width, or a split entry's down_bits_x2 (its _d<width> entries) */
template <int down_bits_x2>
__device__ __forceinline__ uint64_t tcp_down_suh(
	const struct exl3_tcp_record &record, uint64_t matrix, uint32_t width)
{
	return down_bits_x2 == 0 ?
		       tcp_suh(record, TCP_DOWN_PROJECTION, matrix, width) :
		       matrix +
			       (uint64_t)width * TC_MOE_HIDDEN *
				       (uint32_t)down_bits_x2 /
				       TCP_BITS_X2_A_BYTE +
			       tc_moe_suh_place(record.suh_last, TC_MOE_HIDDEN);
}

template <int intermediate, bool mixed, int down_bits_x2 = 0,
	  bool fitq_residuals = false, int form = EXL3_TC_FORM_F16,
	  int codebook = EXL3_CODEBOOK_FITQ>
__device__ __forceinline__ void
tcp_down_launch(const struct exl3_tcp_record &record, unsigned char *arena)
{
	const struct tcp_parts parts = tcp_parts_of(record, arena);
	const int32_t *sorted = parts.table + TCP_TABLE_COUNTS;
	/* a part's sorted positions: the first half's come first (tcp_route's halves) */
	const int64_t first =
		record.part == EXL3_TCP_SECOND_HALF ? parts.table[TCP_TABLE_FIRST_ROUTED] : 0;
	const int64_t tasks = record.part == EXL3_TCP_FIRST_HALF ?
				      parts.table[TCP_TABLE_FIRST_ROUTED] :
				      parts.table[TCP_TABLE_ROUTED];
	for (int64_t position = first + (int64_t)blockIdx.x * TCP_DOWN_WARPS + (threadIdx.x >> TC_MOE_WARP_SHIFT);
	     position < tasks;
	     position += (int64_t)gridDim.x * TCP_DOWN_WARPS) {
		const int expert = (int)tcp_pick(record, arena, sorted[position]).expert;
		const uint64_t gate = tcp_matrix(record, arena, expert, 0), up = tcp_matrix(record, arena, expert, 1);
		const uint64_t down = tcp_matrix(record, arena, expert, TCP_DOWN_PROJECTION);
		const uint32_t width = mixed ? tcp_width(record, expert) : (uint32_t)intermediate;
		tcp_down_row<intermediate, mixed, fitq_residuals, form,
			     codebook>(
			parts.gate_result + position * intermediate,
			parts.up_result + position * intermediate,
			(const __half *)(arena +
					 tcp_svh(record, 0, gate, width)),
			(const __half *)(arena + tcp_svh(record, 1, up, width)),
			(const __half *)(arena + tcp_down_suh<down_bits_x2>(
							 record, down, width)),
			record.activation_limit, parts.unscale + position,
			width != intermediate, parts.residual + position);
	}
}
extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)
	exl3_tcp_down_i640(struct exl3_tcp_record record, unsigned char *arena)
{
	tcp_down_launch<TCP_WIDE_INTERMEDIATE, false>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)
	exl3_tcp_down_i512(struct exl3_tcp_record record, unsigned char *arena)
{
	tcp_down_launch<TCP_NARROW_INTERMEDIATE, false>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)
	exl3_tcp_down_m640(struct exl3_tcp_record record, unsigned char *arena)
{
	tcp_down_launch<TCP_WIDE_INTERMEDIATE, true>(record, arena);
}
/* a split call's down rows (exl3_tc.h entries' down_bits_x2: the record's bits_x2 the gate and up matrices', the down
 * suh at the entry's width), each TC width: exl3_tcp_down_i{640,512}_d<width> */
#define TCP_SPLIT_DOWN(width, bits_x2, ...)                                    \
	extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)    \
		exl3_tcp_down_i640_d##width(struct exl3_tcp_record record,     \
					    unsigned char *arena)              \
	{                                                                      \
		tcp_down_launch<TCP_WIDE_INTERMEDIATE, false, bits_x2>(record, \
								       arena); \
	}                                                                      \
	extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)    \
		exl3_tcp_down_i512_d##width(struct exl3_tcp_record record,     \
					    unsigned char *arena)              \
	{                                                                      \
		tcp_down_launch<TCP_NARROW_INTERMEDIATE, false, bits_x2>(      \
			record, arena);                                        \
	}
EXL3_WIDTHS(EXL3_TC_WIDTH, TCP_SPLIT_DOWN, )
#undef TCP_SPLIT_DOWN
/* FITQ's with the row residuals (--fitq_prefill_row_sums=1): exl3_tcp_down_i{640,512}_rs, a split call's
 * exl3_tcp_down_i{640,512}_d<width>_rs */
extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)
	exl3_tcp_down_i640_rs(struct exl3_tcp_record record, unsigned char *arena)
{
	tcp_down_launch<TCP_WIDE_INTERMEDIATE, false, 0, true>(record, arena);
}
extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)
	exl3_tcp_down_i512_rs(struct exl3_tcp_record record, unsigned char *arena)
{
	tcp_down_launch<TCP_NARROW_INTERMEDIATE, false, 0, true>(record, arena);
}
#define TCP_SPLIT_DOWN_RESIDUALS(width, bits_x2, ...)                                                   \
	extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)                             \
		exl3_tcp_down_i640_d##width##_rs(struct exl3_tcp_record record, unsigned char *arena)   \
	{                                                                                               \
		tcp_down_launch<TCP_WIDE_INTERMEDIATE, false, bits_x2, true>(record, arena);            \
	}                                                                                               \
	extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)                             \
		exl3_tcp_down_i512_d##width##_rs(struct exl3_tcp_record record, unsigned char *arena)   \
	{                                                                                               \
		tcp_down_launch<TCP_NARROW_INTERMEDIATE, false, bits_x2, true>(record, arena);          \
	}
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TCP_SPLIT_DOWN_RESIDUALS, )
#undef TCP_SPLIT_DOWN_RESIDUALS
/* the INT8 rows (exl3_tc_entries.form I8X2): FITQ's exl3_tcp_down_i{640,512}_i8x2, a split call's _d<width>_i8x2;
 * mul1's the same with _i8x2q */
#define TCP_DOWN_BYTES(name, inner, bits_x2, codebook)                       \
	extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)  \
		name(struct exl3_tcp_record record, unsigned char *arena)    \
	{                                                                    \
		tcp_down_launch<inner, false, bits_x2, false,                \
				EXL3_TC_FORM_I8X2, codebook>(record, arena); \
	}
#define TCP_SPLIT_DOWN_BYTES(width, bits_x2, codebook, suffix)   \
	TCP_DOWN_BYTES(exl3_tcp_down_i640_d##width##suffix,      \
		       TCP_WIDE_INTERMEDIATE, bits_x2, codebook) \
	TCP_DOWN_BYTES(exl3_tcp_down_i512_d##width##suffix,      \
		       TCP_NARROW_INTERMEDIATE, bits_x2, codebook)
TCP_DOWN_BYTES(exl3_tcp_down_i640_i8x2, TCP_WIDE_INTERMEDIATE, 0,
	       EXL3_CODEBOOK_FITQ)
TCP_DOWN_BYTES(exl3_tcp_down_i512_i8x2, TCP_NARROW_INTERMEDIATE, 0,
	       EXL3_CODEBOOK_FITQ)
EXL3_FITQ_WIDTHS(EXL3_TC_WIDTH, TCP_SPLIT_DOWN_BYTES, EXL3_CODEBOOK_FITQ, _i8x2)
TCP_DOWN_BYTES(exl3_tcp_down_i640_i8x2q, TCP_WIDE_INTERMEDIATE, 0,
	       EXL3_CODEBOOK_MUL1)
TCP_DOWN_BYTES(exl3_tcp_down_i512_i8x2q, TCP_NARROW_INTERMEDIATE, 0,
	       EXL3_CODEBOOK_MUL1)
EXL3_WIDTHS(EXL3_TC_WIDTH, TCP_SPLIT_DOWN_BYTES, EXL3_CODEBOOK_MUL1, _i8x2q)
#undef TCP_SPLIT_DOWN_BYTES
#undef TCP_DOWN_BYTES
#ifdef EXL3_TC_MOE_FULL_SLICE
extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS)
	TCP_FULL_NAME(exl3_tcp_down_i,
		      EXL3_TC_MOE_FULL_SLICE, )(struct exl3_tcp_record record,
						unsigned char *arena)
{
	tcp_down_launch<EXL3_TC_MOE_FULL_SLICE, false>(record, arena);
}
/* a split call's at each A4NX width of its down matrices: exl3_tcp_down_i<full>_d<width> */
#define TCP_FULL_SPLIT_DOWN(width, bits_x2, ...)                            \
	extern "C" __global__ void __launch_bounds__(EXL3_TCP_DOWN_THREADS) \
		TCP_FULL_NAME(exl3_tcp_down_i, EXL3_TC_MOE_FULL_SLICE,      \
			      _d##width)(struct exl3_tcp_record record,     \
					 unsigned char *arena)              \
	{                                                                   \
		tcp_down_launch<EXL3_TC_MOE_FULL_SLICE, false, bits_x2>(    \
			record, arena);                                     \
	}
EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TCP_FULL_SPLIT_DOWN, )
#undef TCP_FULL_SPLIT_DOWN
#undef TCP_FULL_NAME
#undef TCP_FULL_PASTE
#endif

extern "C" __global__ void __launch_bounds__(EXL3_TCP_COMBINE_THREADS)
	exl3_tcp_combine(struct exl3_tcp_record record, unsigned char *arena)
{
	const struct tcp_parts parts = tcp_parts_of(record, arena);
	const int32_t *position =
		parts.table +
		tcp_position_offset(parts.pairs, EXL3_TC_MOE_ROUTE_EXPERTS);
	/* a part's rows: the first half_rows, or the rest */
	const int64_t first =
		record.part == EXL3_TCP_SECOND_HALF ? record.half_rows : 0;
	const int64_t end = record.part == EXL3_TCP_FIRST_HALF ?
				    record.half_rows :
				    record.row_count;
	tcp_combine_task<TC_MOE_HIDDEN>(
		parts.down_result, end - first, (int)PAIRS_PER_ROW,
		[&](int64_t row, int route, int *at, const __half **svh, double *weight) {
			const int64_t pair = (first + row) * PAIRS_PER_ROW + route;
			*at = position[pair];
			if (*at < 0)
				return false;
			const struct router_pick &pick =
				tcp_pick(record, arena, pair);
			*svh = (const __half *)(arena + tcp_svh(record, TCP_DOWN_PROJECTION,
								tcp_matrix(record, arena, (int)pick.expert,
									   TCP_DOWN_PROJECTION),
								tcp_width(record, (int)pick.expert)));
			*weight = pick.route_weight;
			return true;
		},
		(float *)(arena + record.output_offset) + first * TC_MOE_HIDDEN);
}

#endif /* EXL3_TC_MOE_WIDE_ROTATION_MODULE */

/* DIAG_MOE_STATS (struct exl3_tcp_stats_record): behind the call's last launch, a block a sorted position adds
 * w^2 v^2 to its expert's sums, w its route weight: v the gate/up operand (the hidden row times the gate's suh, H128;
 * tcp_input_span, the operands' values before their 2^e) and the down operand (its split row in the gate results'
 * region times its 2^-e, both kept since the down launch). DIAG_MOE_ROWS: then the call's rows and routes. */
extern "C" __global__ void __launch_bounds__(EXL3_TCP_OPERAND_THREADS)
	exl3_tcp_stats(struct exl3_tcp_stats_record stats, unsigned char *arena)
{
	const struct exl3_tcp_record &record = stats.call;
	const struct tcp_parts parts = tcp_parts_of(record, arena);
	const int32_t *sorted = parts.table + TCP_TABLE_COUNTS;
	float *const sums = (float *)(arena + stats.stats_offset);
	float *const down_sums = sums + (int64_t)EXL3_TC_MOE_EXPERTS * TC_MOE_HIDDEN;
	float *const route_sums = down_sums + (int64_t)EXL3_TC_MOE_EXPERTS * EXL3_TCP_STATS_DOWN_COLUMNS;
	const int lane = threadIdx.x & TC_MOE_LANE_MASK, warp = threadIdx.x >> TC_MOE_WARP_SHIFT;
	const int lane_column =
		TC_MOE_TRANSFORM * (lane >> TCP_GROUP_SHIFT) + TCP_VECTOR_VALUES * (lane & TCP_GROUP_LANE_MASK);
	for (int64_t position = blockIdx.x; position < parts.table[TCP_TABLE_ROUTED]; position += gridDim.x) {
		const int64_t pair = sorted[position];
		const struct router_pick pick = tcp_pick(record, arena, pair);
		const int expert = (int)pick.expert;
		const float weight = pick.route_weight * pick.route_weight;
		const __nv_bfloat16 *const row =
			(const __nv_bfloat16 *)(arena + record.hidden_offset) + (pair / PAIRS_PER_ROW) * TC_MOE_HIDDEN;
		const uint64_t gate = tcp_matrix(record, arena, expert, 0);
		const __half *const suh = (const __half *)(arena + tcp_suh(record, 0, gate, tcp_width(record, expert)));
		float *const gate_up = sums + (int64_t)expert * TC_MOE_HIDDEN;
#pragma unroll
		for (int span = 0; span < TCP_SPANS_PER_WARP; span++) {
			float value[TCP_GROUP_VALUES];
			tcp_input_span<TC_MOE_HIDDEN>(row, suh, tcp_aligned(row) && tcp_aligned(suh),
						      TCP_SPANS_PER_WARP * warp + span, lane_column, lane, value);
#pragma unroll
			for (int index = 0; index < TCP_GROUP_VALUES; index++)
				atomicAdd(gate_up + TCP_SPAN_VALUES * (TCP_SPANS_PER_WARP * warp + span) +
						  TCP_HALF_BLOCK * (index / TCP_VECTOR_VALUES) + lane_column +
						  index % TCP_VECTOR_VALUES,
					  weight * value[index] * value[index]);
		}
		const __half *const down = (const __half *)(parts.gate_result + position * record.intermediate);
		const __half *const down_low = down + record.intermediate;
		const float unscale = parts.unscale[position];
		float *const down_expert = down_sums + (int64_t)expert * EXL3_TCP_STATS_DOWN_COLUMNS;
		for (int column = threadIdx.x; column < (int)tcp_width(record, expert); column += blockDim.x) {
			const float value = (__half2float(down[column]) + __half2float(down_low[column])) * unscale;
			atomicAdd(down_expert + column, weight * value * value);
		}
		if (threadIdx.x == 0) {
			atomicAdd(route_sums + EXL3_TCP_STATS_ROUTE_WORDS * expert, 1.0f);
			atomicAdd(route_sums + EXL3_TCP_STATS_ROUTE_WORDS * expert + 1, weight);
		}
	}
	if (stats.rows_offset == 0)
		return;
	/* DIAG_MOE_ROWS: a block a live row (the cone's skipped rows take no route: tcp_route_of), its slot claimed by
	 * one atomic (the slots' order is the claims') */
	constexpr int row_words = (TC_MOE_HIDDEN * EXL3_TC_BF16_BYTES + PAIRS_PER_ROW * EXL3_TCP_ROW_PICK_BYTES) /
				  EXL3_TC_WORD_BYTES;
	constexpr int hidden_words = TC_MOE_HIDDEN * EXL3_TC_BF16_BYTES / EXL3_TC_WORD_BYTES;
	unsigned long long *const count = (unsigned long long *)(arena + stats.rows_offset);
	uint32_t *const slots = (uint32_t *)(arena + stats.rows_offset + EXL3_TCP_ROWS_HEADER_BYTES);
	const struct step_row_record *const step_rows =
		(const struct step_row_record *)(arena + record.step_offset + STEP_BLOCK_BYTES_VALUE);
	__shared__ unsigned long long slot;
	for (int64_t row = blockIdx.x; row < record.row_count; row += gridDim.x) {
		if (record.cone_layer != 0 &&
		    STEP_ROW_CONE_SKIPS(step_rows[row].flags, record.cone_layer - EXL3_TC_MOE_CONE_FIRST_LAYER))
			continue; /* the block's own row: the same branch in every thread */
		if (threadIdx.x == 0)
			slot = atomicAdd(count, 1ull);
		__syncthreads();
		if (slot < stats.rows_capacity) {
			const uint32_t *const hidden =
				(const uint32_t *)(arena + record.hidden_offset) + row * hidden_words;
			const uint32_t *const picks =
				(const uint32_t *)(arena + record.picks_offset) +
				row * (row_words - hidden_words);
			uint32_t *const out = slots + slot * row_words;
			for (int word = threadIdx.x; word < row_words; word += blockDim.x)
				out[word] = word < hidden_words ? hidden[word] : picks[word - hidden_words];
		}
		__syncthreads();
	}
}

#if defined(DIAG_FULL_STEP_ROWS) && !defined(EXL3_TC_MOE_WIDE_ROTATION_MODULE)
/* a row no prompt token owns (past the step's rows, padded, or a draft's proposal), or a decoder layer's row the
 * prefill cone leaves alone (exl3_tcp_stats' rule) */
__device__ __forceinline__ bool
tc_row_skipped(const struct exl3_tc_rows_record &rows,
	       const struct step_block *block,
	       const struct step_row_record *step_rows, int64_t row)
{
	return row >= block->row_count ||
	       (step_rows[row].flags & (STEP_ROW_PADDED | STEP_ROW_PROPOSED)) !=
		       0 ||
	       (rows.cone_layer != 0 &&
		STEP_ROW_CONE_SKIPS(step_rows[row].flags,
				    rows.cone_layer -
					    EXL3_TC_MOE_CONE_FIRST_LAYER));
}
/* DIAG_FULL_STEP_ROWS builds alone (struct exl3_tc_rows_record): a decode TC MoE call's live rows and routes in row
 * order, one block: its first thread counts the live rows and claims their slots at once; each row's skip is the
 * same branch in every thread. Then each thread a column of the job table: its pair's route at the row's slot. */
extern "C" __global__ void __launch_bounds__(EXL3_TCP_OPERAND_THREADS)
	exl3_tc_rows(struct exl3_tc_rows_record rows, unsigned char *arena)
{
	constexpr int row_words = (TC_MOE_HIDDEN * EXL3_TC_BF16_BYTES +
				   PAIRS_PER_ROW * EXL3_TCP_ROW_PICK_BYTES) /
				  EXL3_TC_WORD_BYTES;
	constexpr int hidden_words =
		TC_MOE_HIDDEN * EXL3_TC_BF16_BYTES / EXL3_TC_WORD_BYTES;
	unsigned long long *const count =
		(unsigned long long *)(arena + rows.rows_offset);
	uint32_t *const slots = (uint32_t *)(arena + rows.rows_offset +
					     EXL3_TCP_ROWS_HEADER_BYTES);
	const struct step_block *const block =
		(const struct step_block *)(arena + rows.step_offset);
	const struct step_row_record *const step_rows =
		(const struct step_row_record *)(arena + rows.step_offset +
						 STEP_BLOCK_BYTES_VALUE);
	__shared__ unsigned long long first;
	if (threadIdx.x == 0) {
		unsigned long long live = 0;
		for (int64_t row = 0; row < rows.row_count; row++)
			live += tc_row_skipped(rows, block, step_rows, row) ?
					0ull :
					1ull;
		first = atomicAdd(count, live);
	}
	__syncthreads();
	unsigned long long slot = first;
	for (int64_t row = 0; row < rows.row_count; row++) {
		if (tc_row_skipped(rows, block, step_rows, row))
			continue;
		if (slot < rows.rows_capacity) {
			const uint32_t *const hidden =
				(const uint32_t *)(arena + rows.hidden_offset) +
				row * hidden_words;
			uint32_t *const out = slots + slot * row_words;
			for (int word = threadIdx.x; word < hidden_words;
			     word += blockDim.x)
				out[word] = hidden[word];
		}
		slot++;
	}
	const struct expert_job_record *const jobs =
		(const struct expert_job_record *)(arena + rows.jobs_offset);
	for (uint32_t column = threadIdx.x;
	     column < rows.job_capacity * LINEAR_MAXIMUM_ROWS;
	     column += blockDim.x) {
		const struct expert_job_record &job =
			jobs[column / LINEAR_MAXIMUM_ROWS];
		const uint32_t place = column % LINEAR_MAXIMUM_ROWS;
		const uint32_t pair = job.pair_index[place];
		const int64_t row = pair / PAIRS_PER_ROW;
		if (place >= job.row_count || row >= rows.row_count ||
		    tc_row_skipped(rows, block, step_rows, row))
			continue;
		unsigned long long row_slot = first;
		for (int64_t earlier = 0; earlier < row; earlier++)
			row_slot += tc_row_skipped(rows, block, step_rows,
						   earlier) ?
					    0ull :
					    1ull;
		if (row_slot < rows.rows_capacity) {
			uint32_t *const route = slots + row_slot * row_words +
						hidden_words +
						pair % PAIRS_PER_ROW *
							(EXL3_TCP_ROW_PICK_BYTES /
							 EXL3_TC_WORD_BYTES);
			route[0] = job.expert;
			route[1] = __float_as_uint(job.route_weight[place]);
		}
	}
}
#endif
