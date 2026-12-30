/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Two independent directions. A single thread commits the completed copy
 * on each stream. A missing or mismatched word stops the graph before the
 * next copy can write over unacknowledged data. */
#include "ds41f_sum_card_records.h"
#include "engine/library/tensor_parallel/tp_join_records.h"
#include "engine/library/kernel_mma_common.cuh"
#include "engine/library/collectives/kernel_mailbox_signal.cuh"

#define SUM_BF16_BITS 16u
#define SUM_BF16_ONES 0x3f803f80u
#define SUM_BACKOFF 128u

struct sum_line {
	uint32_t generation, tag;
	uint64_t sequence;
	uint32_t rows, flags;
};

__device__ static __forceinline__ void
commit(sum_line *line, uint32_t generation, uint32_t tag, uint64_t sequence)
{
	line->tag = tag;
	mailbox_sequence_store(&line->sequence, sequence);
	mailbox_release32(&line->generation, generation);
}

__device__ static __forceinline__ uint64_t acquire(const sum_line *line,
						   uint32_t expected,
						   ds41f_sum_arguments a)
{
	const uint64_t start = clock64();
	for (;;) {
		const uint32_t seen = mailbox_acquire32(&line->generation);
		if (seen == expected)
			break;
		if (seen != expected - 1u || clock64() - start >= a.deadline)
			asm volatile("trap;");
		__nanosleep(SUM_BACKOFF);
	}
	if (__ldcg(&line->tag) != a.tag)
		asm volatile("trap;");
	return mailbox_sequence_load(&line->sequence);
}

extern "C" __global__ void sum_post(ds41f_sum_arguments a, unsigned char *arena)
{
	if (threadIdx.x != 0)
		return;
	ds41f_sum_control *const state =
		(ds41f_sum_control *)(arena + a.control);
	sum_line *const to =
		(sum_line *)(state->peer +
			     DS41F_SUM_LINE *
				     (1u + a.slot * DS41F_SUM_RANKS + a.rank));
	const step_block *const step = (const step_block *)(arena + a.step);
	to->rows = step->row_count;
	to->flags = step->flags;
	commit(to, ++state->generation[a.slot], a.tag, step->sequence);
}

extern "C" __global__ void sum_wait(ds41f_sum_arguments a, unsigned char *arena)
{
	if (threadIdx.x != 0)
		return;
	const ds41f_sum_control *const state =
		(const ds41f_sum_control *)(arena + a.control);
	const sum_line *const line =
		(const sum_line *)(state->host + a.slot * DS41F_SUM_LINE);
	if (acquire(line, state->generation[a.slot], a) !=
	    ((const step_block *)(arena + a.step))->sequence)
		asm volatile("trap;");
}

extern "C" __global__ void sum_arrive(ds41f_sum_arguments a,
				      unsigned char *arena)
{
	ds41f_sum_control *const state = (ds41f_sum_control *)arena;
	const uint32_t rank = threadIdx.x;
	if (rank >= DS41F_SUM_RANKS)
		return;
	const sum_line *const from =
		(const sum_line *)(arena +
				   DS41F_SUM_LINE *
					   (1u + a.slot * DS41F_SUM_RANKS +
					    rank));
	const uint32_t next = state->generation[a.slot] + 1u;
	const uint64_t sequence = acquire(from, next, a);
	const uint32_t mask = (1u << DS41F_SUM_RANKS) - 1u;
	const uint32_t rows = __ldcg(&from->rows), flags = __ldcg(&from->flags);
	const uint32_t vectors = DS41F_SUM_ROW_BYTES / DS41F_SUM_VECTOR_BYTES;
	const uint32_t half = a.stride / vectors;
	const uint32_t first_row = a.first / vectors;
	const uint32_t slab = half / DS41F_SUM_HALF_SLABS;
	const uint32_t head_rows = __shfl_sync(mask, rows, 0);
	const uint32_t head_flags = __shfl_sync(mask, flags, 0);
	if (rows > half || rows != head_rows || flags != head_flags ||
	    (flags & ~STEP_BLOCK_PADDED) != 0)
		asm volatile("trap;");
	const uint64_t first = __shfl_sync((1u << DS41F_SUM_RANKS) - 1u,
					   (unsigned long long)sequence, 0);
	if (sequence == 0 || first != sequence ||
	    (a.tag == 0 ? sequence <= state->sequence :
			  sequence != state->sequence))
		asm volatile("trap;");
	__syncwarp((1u << DS41F_SUM_RANKS) - 1u);
	if (rank == 0) {
		const uint32_t live = rows > first_row ? rows - first_row : 0u;
		*(step_block *)(arena + DS41F_SUM_STEP) =
			step_block{ sequence, live < slab ? live : slab,
				    flags };
		state->sequence = sequence;
		state->generation[a.slot] = next;
	}
}

extern "C" __global__ void sum_reply(ds41f_sum_arguments a,
				     unsigned char *arena)
{
	if (threadIdx.x != 0)
		return;
	const ds41f_sum_control *const state = (const ds41f_sum_control *)arena;
	commit((sum_line *)(state->host + a.slot * DS41F_SUM_LINE),
	       state->generation[a.slot], a.tag, state->sequence);
}

/* Same BF16 pair rounding as owner_ring_add. Rows stay in order here:
 * ring_place assigns each pair in every full eight-row slab to one owner. */
__device__ static __forceinline__ uint32_t ring_add(uint32_t partial,
						    uint32_t input)
{
	uint32_t result;
	asm("fma.rn.bf16x2 %0, %1, %2, %3;"
	    : "=r"(result)
	    : "r"(partial), "r"(SUM_BF16_ONES), "r"(input));
	return result;
}

extern "C" __global__ void __launch_bounds__(DS41F_SUM_THREADS)
	sum_reduce(ds41f_sum_arguments a, unsigned char *arena)
{
	const unsigned pos = blockDim.x * blockIdx.x + threadIdx.x + a.first;
	const uint2 *const in = (const uint2 *)(arena + a.input);
	uint2 *const out = (uint2 *)(arena + a.output);
	const unsigned row =
		pos / (DS41F_SUM_ROW_BYTES / DS41F_SUM_VECTOR_BYTES);
	const unsigned owner = (row % TP2_JOIN_RING_SLAB_ROWS) /
			       (TP2_JOIN_RING_SLAB_ROWS / DS41F_SUM_RANKS);
	const unsigned first = a.ring ? owner + 1u : 0u;
	uint2 part[DS41F_SUM_RANKS];
#pragma unroll
	for (unsigned j = 0; j < DS41F_SUM_RANKS; j++)
		part[j] = __ldcg(
			in + ((first + j) % DS41F_SUM_RANKS) * a.stride + pos);
	if (a.ring) {
		uint2 sum = part[0];
#pragma unroll
		for (unsigned j = 1; j < DS41F_SUM_RANKS; j++) {
			sum.x = ring_add(sum.x, part[j].x);
			sum.y = ring_add(sum.y, part[j].y);
		}
		out[pos] = sum;
	} else {
		float4 sum = {};
#pragma unroll
		for (unsigned j = 0; j < DS41F_SUM_RANKS; j++) {
			sum.x = __fadd_rn(sum.x,
					  linear_bfloat16_value(part[j].x &
								UINT16_MAX));
			sum.y = __fadd_rn(sum.y,
					  linear_bfloat16_value(part[j].x >>
								SUM_BF16_BITS));
			sum.z = __fadd_rn(sum.z,
					  linear_bfloat16_value(part[j].y &
								UINT16_MAX));
			sum.w = __fadd_rn(sum.w,
					  linear_bfloat16_value(part[j].y >>
								SUM_BF16_BITS));
		}
		out[pos] = make_uint2(
			linear_bfloat16_bits(sum.x) |
				linear_bfloat16_bits(sum.y) << SUM_BF16_BITS,
			linear_bfloat16_bits(sum.z) |
				linear_bfloat16_bits(sum.w) << SUM_BF16_BITS);
	}
}
