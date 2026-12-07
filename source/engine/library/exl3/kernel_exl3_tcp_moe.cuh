/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_exl3_tcp_moe.cuh: the routed experts of one EXL3 layer on the tensor cores for prefill-sized calls (more than
 * 64 rows), from the router's picks, one TP rank's intermediate slice (exl3_tc_records.h; arithmetic:
 * kernel_exl3_tcp.cuh, Morrowmake's `moe_out_prefill_try`, GNmac's prefill MoE). Device code only, sm_80: the body of a
 * model's module, whose unit defines EXL3_TC_MOE_ROUTES_PER_ROW, EXL3_TC_MOE_EXPERTS, EXL3_TC_MOE_ROUTE_EXPERTS (an
 * expert a half: twice the experts), EXL3_TC_MOE_CONE_FIRST_LAYER (a row's cone counts from it) and
 * EXL3_TC_MOE_WIDTH_OF(intermediate, rotation, expert) and includes it once (a generic body); its required traps:
 * EXL3_TCP_REQUIRED_TRAPS. The GEMMs keep one block a multiprocessor (255 registers), or (_b2, --exl3_tcp_two_blocks)
 * two (128 registers, the k16 steps not unrolled): no spill, each output's MMA and add order the same. Kernels:
 *   route: one block, the pairs grouped by local expert into 64-row tiles, the experts by decreasing rows;
 *   retile (half_rows, split_overlap mode 7): one block, the route's tiles a half each for the down GEMMs;
 *   operands: a block a (sorted position, projection) task;
 *   gemm_{gate_up,gate,up}_i{640,512}_k{3,2}, gemm_down_i{640,512}_k{3,2}: a block an item (tile, projection, column
 *     block);
 *   down_i{640,512}: a warp a sorted position;
 *   combine: a warp a (row, 512 outputs), FP32 out.
 * --exl3_expert_rotation (record.rotation, intermediate 640): each expert 640 or 512 wide (EXL3_TC_MOE_WIDTH_OF), the
 * 640 layout throughout; gemm_*_m640_k{3,2} and down_m640 run each tile or position at its expert's width, bitwise the
 * i640 / i512 forms' per route; route, operands and combine read the width with every record.
 */
#if !defined(EXL3_TC_MOE_ROUTES_PER_ROW) || !defined(EXL3_TC_MOE_EXPERTS) || \
	!defined(EXL3_TC_MOE_ROUTE_EXPERTS) ||                               \
	!defined(EXL3_TC_MOE_CONE_FIRST_LAYER) ||                            \
	!defined(EXL3_TC_MOE_WIDTH_OF)
#error "an EXL3 TCP MoE instance defines its geometry before this body"
#endif
#include "exl3_records.h"
#include "engine/formats/weights/exl3_storage.h"
#include "exl3_tc_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/program/step_records.h"
#include "kernel_exl3_tcp.cuh"

#define PAIRS_PER_ROW EXL3_TC_MOE_ROUTES_PER_ROW
#define TCP_BITS_X2_A_BYTE 16u /* a byte's 8 bits, twice (bits_x2) */
#define TCP_WIDE_INTERMEDIATE 640 /* a rank's intermediate slice (the 640/640/512/512 split) */
#define TCP_NARROW_INTERMEDIATE 512
static_assert(EXL3_TCP_TILE_ROWS == TCP_TILE_ROWS &&
		      EXL3_TCP_JOINT_ROWS == TCP_JOINT_ROWS &&
		      EXL3_TCP_CHUNK_ROWS == TCP_CHUNK_ROWS &&
		      EXL3_TCP_GEMM_THREADS == TCP_GEMM_THREADS &&
		      EXL3_TCP_OPERAND_THREADS ==
			      TC_MOE_WARP * (TC_MOE_HIDDEN / (TCP_SPANS_PER_WARP * TCP_SPAN_VALUES)) &&
		      EXL3_TCP_DOWN_THREADS == TC_MOE_WARP * TCP_DOWN_WARPS,
	      "one geometry");

struct tcp_parts { /* the record's workspace (exl3_tc_records.h) */
	__half *operand;
	float *down_result, *gate_result, *up_result, *unscale;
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
	parts.table = (int32_t *)(parts.unscale + (parts.pairs * parts.projections + TCP_ALIGNED_WORDS - 1) /
							   TCP_ALIGNED_WORDS * TCP_ALIGNED_WORDS);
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
	return matrix + input * output * record.bits_x2 / TCP_BITS_X2_A_BYTE;
}
__device__ __forceinline__ uint64_t tcp_svh(const struct exl3_tcp_record &record,
					    int projection, uint64_t matrix,
					    uint32_t width)
{
	return tcp_suh(record, projection, matrix, width) +
	       (projection < TCP_DOWN_PROJECTION ? TC_MOE_HIDDEN : width) * sizeof(__half);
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

extern "C" __global__ void __launch_bounds__(EXL3_TCP_OPERAND_THREADS)
	exl3_tcp_operands(struct exl3_tcp_record record, unsigned char *arena)
{
	const struct tcp_parts parts = tcp_parts_of(record, arena);
	const int first = record.pass == EXL3_TCP_UP ? 1 : 0;
	const int64_t projections = record.pass == EXL3_TCP_GATE_AND_UP ? TC_MOE_OPERAND_PROJECTIONS : 1;
	const int32_t *sorted = parts.table + TCP_TABLE_COUNTS;
	const int64_t tasks = (int64_t)parts.table[TCP_TABLE_ROUTED] * projections;
	for (int64_t task = blockIdx.x; task < tasks; task += gridDim.x) {
		const int64_t position = task / projections;
		const int projection = first + (int)(task % projections);
		const int64_t pair = sorted[position];
		const int expert = (int)tcp_pick(record, arena, pair).expert;
		tcp_operand_row<TC_MOE_HIDDEN>(
			(const __nv_bfloat16 *)(arena + record.hidden_offset) + (pair / PAIRS_PER_ROW) * TC_MOE_HIDDEN,
			(const __half *)(arena + tcp_suh(record, projection,
							 tcp_matrix(record, arena, expert, projection),
							 tcp_width(record, expert))),
			parts.operand + task * TC_MOE_HI_LO_ROWS * TC_MOE_HIDDEN, parts.unscale + task);
	}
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
	p.out = down			   ? parts.down_result :
		record.pass == EXL3_TCP_UP ? parts.up_result :
					     parts.gate_result;
	p.out_projection = down ? 0 : parts.up_result - parts.gate_result;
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
#define TCP_GATE_UP(inner, bits, two, codebook)       \
	tcp_gate_up_shape<TC_MOE_HIDDEN, inner, bits, \
			  TC_MOE_OPERAND_PROJECTIONS, 0, false, two, codebook>
#define TCP_GATE(inner, bits, two, codebook)                            \
	tcp_gate_up_shape<TC_MOE_HIDDEN, inner, bits, 1, 0, false, two, \
			  codebook>
#define TCP_UP(inner, bits, two, codebook)                              \
	tcp_gate_up_shape<TC_MOE_HIDDEN, inner, bits, 1, 1, false, two, \
			  codebook>
#define TCP_DOWN(inner, bits, two, codebook) \
	tcp_down_shape<TC_MOE_HIDDEN, inner, bits, false, two, codebook>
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
#define TCP_GEMM_HYBRID(name, projections, first, bits, codebook, two, blocks) \
	extern "C" __global__ void __launch_bounds__(TCP_GEMM_THREADS, blocks) \
		name(struct exl3_tcp_record record, unsigned char *arena)      \
	{                                                                      \
		tcp_gemm_hybrid_launch<                                        \
			tcp_shape<TC_MOE_HIDDEN, TCP_WIDE_INTERMEDIATE,        \
				  projections, first, TCP_WIDE_TILES, bits,    \
				  false, true, two, codebook>,                 \
			tcp_shape<TC_MOE_HIDDEN, TCP_WIDE_INTERMEDIATE,        \
				  projections, first, 1, bits, false, false,   \
				  two, codebook> >(record, arena);             \
	}
/* a width's forms (width: its entry part, bits: its bits_x2), each at one or two blocks a multiprocessor; mul1's
 * exl3_tcp_gemm_<projection>_<shape>_<width><suffix>, A4NX's exl3_tcp_gemm_<projection>_<shape>_a4nx_<width><suffix> */
#define TCP_GEMM_WIDTH(width, bits, codebook, part, suffix, two, blocks)       \
	TCP_GEMM(exl3_tcp_gemm_gate_up_i640_##part##width##suffix,             \
		 TCP_GATE_UP(TCP_WIDE_INTERMEDIATE, bits, two, codebook),      \
		 blocks)                                                       \
	TCP_GEMM(exl3_tcp_gemm_gate_i640_##part##width##suffix,                \
		 TCP_GATE(TCP_WIDE_INTERMEDIATE, bits, two, codebook), blocks) \
	TCP_GEMM(exl3_tcp_gemm_up_i640_##part##width##suffix,                  \
		 TCP_UP(TCP_WIDE_INTERMEDIATE, bits, two, codebook), blocks)   \
	TCP_GEMM(exl3_tcp_gemm_down_i640_##part##width##suffix,                \
		 TCP_DOWN(TCP_WIDE_INTERMEDIATE, bits, two, codebook), blocks) \
	TCP_GEMM(exl3_tcp_gemm_gate_up_i512_##part##width##suffix,             \
		 TCP_GATE_UP(TCP_NARROW_INTERMEDIATE, bits, two, codebook),    \
		 blocks)                                                       \
	TCP_GEMM(exl3_tcp_gemm_gate_i512_##part##width##suffix,                \
		 TCP_GATE(TCP_NARROW_INTERMEDIATE, bits, two, codebook),       \
		 blocks)                                                       \
	TCP_GEMM(exl3_tcp_gemm_up_i512_##part##width##suffix,                  \
		 TCP_UP(TCP_NARROW_INTERMEDIATE, bits, two, codebook), blocks) \
	TCP_GEMM(exl3_tcp_gemm_down_i512_##part##width##suffix,                \
		 TCP_DOWN(TCP_NARROW_INTERMEDIATE, bits, two, codebook),       \
		 blocks)                                                       \
	TCP_GEMM(exl3_tcp_gemm_gate_up_m640_##part##width##suffix,             \
		 TCP_GATE_UP_MIXED(bits, two, codebook), blocks)               \
	TCP_GEMM(exl3_tcp_gemm_gate_m640_##part##width##suffix,                \
		 TCP_GATE_MIXED(bits, two, codebook), blocks)                  \
	TCP_GEMM(exl3_tcp_gemm_up_m640_##part##width##suffix,                  \
		 TCP_UP_MIXED(bits, two, codebook), blocks)                    \
	TCP_GEMM(exl3_tcp_gemm_down_m640_##part##width##suffix,                \
		 TCP_DOWN_MIXED(bits, two, codebook), blocks)                  \
	TCP_GEMM_HYBRID(exl3_tcp_gemm_gate_up_h640_##part##width##suffix,      \
			TC_MOE_OPERAND_PROJECTIONS, 0, bits, codebook, two,    \
			blocks)                                                \
	TCP_GEMM_HYBRID(exl3_tcp_gemm_gate_h640_##part##width##suffix, 1, 0,   \
			bits, codebook, two, blocks)                           \
	TCP_GEMM_HYBRID(exl3_tcp_gemm_up_h640_##part##width##suffix, 1, 1,     \
			bits, codebook, two, blocks)
#define TCP_GEMM_FORMS(suffix, two, blocks)                                 \
	EXL3_WIDTHS(EXL3_TC_WIDTH, TCP_GEMM_WIDTH, EXL3_CODEBOOK_MUL1, ,    \
		    suffix, two, blocks)                                    \
	EXL3_A4NX_WIDTHS(EXL3_TC_WIDTH, TCP_GEMM_WIDTH, EXL3_CODEBOOK_A4NX, \
			 a4nx_, suffix, two, blocks)
TCP_GEMM_FORMS(, false, 1)
TCP_GEMM_FORMS(_b2, true, TCP_GEMM_TWO_BLOCKS)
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

template <int intermediate, bool mixed>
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
		tcp_down_row<intermediate, mixed>(parts.gate_result + position * intermediate,
						  parts.up_result + position * intermediate,
						  (const __half *)(arena + tcp_svh(record, 0, gate, width)),
						  (const __half *)(arena + tcp_svh(record, 1, up, width)),
						  (const __half *)(arena +
								   tcp_suh(record, TCP_DOWN_PROJECTION, down, width)),
						  record.activation_limit, parts.unscale + position,
						  width != intermediate);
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
