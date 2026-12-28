/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_router.cuh: what the router's kernels (ds41f_router.cu) share with the FFN front (ds41f_site_front.cu):
 * the reference order of the warp top-k (the key of an expert and the six experts of one row by one warp: the
 * library's kernel_moe_top_k.cuh, which each includer instances after this header), and the select's tail, the
 * picks of the live rows and their job table. Device code only. Contract: ds41f_router_records.h (router_select_entry).
 */
#ifndef DS41F_ROUTER_CUH
#define DS41F_ROUTER_CUH

#include "engine/library/kernel_mma_common.cuh"
#include "engine/program/arena_range.h"

#include "ds41f_router_records.h"
#include "engine/library/moe/moe_dispatch_records.h"

#define DS41F_ROUTER_EXPERTS DS41F_EXPERTS
#define DS41F_ROUTER_PICKS DS41F_EXPERTS_PER_ROW
#define DS41F_ROUTER_MOST_PAIRS (LINEAR_MAXIMUM_ROWS * DS41F_ROUTER_PICKS)
#define DS41F_ROUTER_JOB_WORDS (EXPERT_JOB_BYTES / sizeof(uint32_t))
#define DS41F_ROUTER_ALL_BITS \
	0xFFFFFFFFu /* every lane of a warp; the key of a not-a-number */

enum ds41f_router_place {
	DS41F_ROUTER_FIRST,
	DS41F_ROUTER_SECOND,
	DS41F_ROUTER_THIRD,
	DS41F_ROUTER_FOURTH,
	DS41F_ROUTER_FIFTH,
	DS41F_ROUTER_SIXTH
}; /* of the six in the order of the top-k */

/* The sum of the six picks in the reference order, the warp top-k's (kernel_moe_top_k.cuh) on the model's weights. */
#define DS41F_ROUTER_REFERENCE_SUM(picked)                                 \
	((((picked)[DS41F_ROUTER_FIRST] + (picked)[DS41F_ROUTER_FIFTH]) +  \
	  (picked)[DS41F_ROUTER_THIRD]) +                                  \
	 (((picked)[DS41F_ROUTER_SECOND] + (picked)[DS41F_ROUTER_SIXTH]) + \
	  (picked)[DS41F_ROUTER_FOURTH]))

/* The select behind the affinities of the live rows in shared memory (affinities: [row][384]): each live row's six
 * experts by its warp, then the job table (ds41f_router_records.h): router_select_entry's own statements, a macro so
 * that its module keeps the instructions it had in their order (a function of the same statements, inlined, compiles to
 * them in another schedule on sm_120a, 26 October 2026). arguments is the select's record (an expression of struct
 * ds41f_router_select_arguments), bias the experts' bias (the arena's or a copy). The caller's names: arena,
 * live_rows, warp (the thread's), pair (the thread's index in the block of ROUTER_THREADS), pair_count (6
 * times the live rows), affinities, pair_weights and pair_experts in shared memory.
 * Every thread of the block runs it and passes its barriers.
 * An expert is at most once in a row, so a mask of its rows gives the number of its rows and, by the earlier ones, a
 * pair's column; a bit for each expert with a row gives its job, by the lower experts. The barrier that counts the
 * jobs also publishes those bits. The masks and bits take at most 1,584 bytes of the block's shared memory. */
#define DS41F_ROUTER_SELECT_JOBS(arguments, bias, expert_count, pick_count)    \
	do {                                                                   \
		if (warp < live_rows) {                                        \
			router_row<expert_count, pick_count>(                  \
				affinities + warp * expert_count, (bias),      \
				threadIdx.x % THREADS_PER_WARP,                \
				arguments.reference_order,                     \
				pair_experts + warp * pick_count,              \
				pair_weights + warp * pick_count);             \
		}                                                              \
		__syncthreads();                                               \
		static_assert(LINEAR_MAXIMUM_ROWS <= THREADS_PER_WARP &&       \
				      expert_count % THREADS_PER_WARP == 0,    \
			      "row and expert masks");                         \
		__shared__ uint32_t row_masks[expert_count];                   \
		__shared__ uint32_t                                            \
			active_word[expert_count / THREADS_PER_WARP];          \
		for (uint32_t at = pair; at < expert_count; at += blockDim.x)  \
			row_masks[at] = 0;                                     \
		__syncthreads();                                               \
		const uint32_t expert =                                        \
			pair < pair_count ? pair_experts[pair] : 0u;           \
		const uint32_t row_bit =                                       \
			1u << (pair < pair_count ? pair / pick_count : 0u);    \
		if (pair < pair_count)                                         \
			atomicOr(row_masks + expert, row_bit);                 \
		__syncthreads();                                               \
		const uint32_t pair_lane = pair % THREADS_PER_WARP;            \
		for (uint32_t at = pair; at < expert_count;                    \
		     at += blockDim.x) {                                       \
			const uint32_t group = __ballot_sync(                  \
				DS41F_ROUTER_ALL_BITS, row_masks[at] != 0);    \
			if (pair_lane == 0)                                    \
				active_word[at / THREADS_PER_WARP] = group;    \
		}                                                              \
		const uint32_t mask = row_masks[expert];                       \
		const uint32_t column = __popc(mask & (row_bit - 1u));         \
		const uint32_t rows = __popc(mask);                            \
		const uint32_t used_jobs = (uint32_t)__syncthreads_count(      \
			pair < pair_count && column == 0);                     \
		struct expert_job_record *const jobs =                         \
			(struct expert_job_record *)(arena +                   \
						     arguments.jobs_offset);   \
		uint32_t job = 0;                                              \
		if (pair < pair_count) {                                       \
			for (uint32_t word = 0;                                \
			     word < expert_count / THREADS_PER_WARP; word++) { \
				const uint32_t start =                         \
					word * THREADS_PER_WARP;               \
				const uint32_t before =                        \
					start >= expert ?                      \
						0u :                           \
					expert - start >= THREADS_PER_WARP ?   \
						DS41F_ROUTER_ALL_BITS :        \
						(1u << (expert - start)) - 1u; \
				job += __popc(active_word[word] & before);     \
			}                                                      \
		}                                                              \
		if (pair < pair_count) {                                       \
			jobs[job].pair_index[column] = pair;                   \
			jobs[job].route_weight[column] = pair_weights[pair];   \
		}                                                              \
		if (pair < pair_count && column == 0) {                        \
			const uint64_t *const offsets =                        \
				(const uint64_t                                \
					 *)(arena +                            \
					    arguments.expert_offsets_offset) + \
				(size_t)expert * DS41F_EXPERT_MATRICES;        \
			const uint64_t gate = offsets[ROUTER_GATE],            \
				       up = offsets[ROUTER_UP];                \
			const uint64_t down = offsets[ROUTER_DOWN];            \
			LINEAR_DEVICE_CHECK(                                   \
				linear_entry_is_held(                          \
					gate, arguments.weights_offset,        \
					arguments.gate_up_last_offset) &&      \
				linear_entry_is_held(                          \
					up, arguments.weights_offset,          \
					arguments.gate_up_last_offset) &&      \
				linear_entry_is_held(                          \
					down, arguments.weights_offset,        \
					arguments.down_last_offset));          \
			jobs[job].gate_offset = gate;                          \
			jobs[job].up_offset = up;                              \
			jobs[job].down_offset = down;                          \
			jobs[job].row_count = rows;                            \
			jobs[job].expert = expert;                             \
			for (uint32_t unused = rows;                           \
			     unused < LINEAR_MAXIMUM_ROWS; unused++) {         \
				jobs[job].pair_index[unused] = 0;              \
				jobs[job].route_weight[unused] = 0.0f;         \
			}                                                      \
		}                                                              \
		uint32_t *const empty_words = (uint32_t *)(jobs + used_jobs);  \
		for (size_t word = threadIdx.x;                                \
		     word < (arguments.row_count * pick_count - used_jobs) *   \
				    DS41F_ROUTER_JOB_WORDS;                    \
		     word += blockDim.x) {                                     \
			empty_words[word] = 0;                                 \
		}                                                              \
	} while (0)

#endif
