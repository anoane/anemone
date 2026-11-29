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
 * times the live rows), affinities, pair_weights, pair_experts and pair_is_first (shared memory: the select's arrays).
 * Every thread of the block runs it and passes its barriers. */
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
		const uint32_t expert =                                        \
			pair < pair_count ? pair_experts[pair] : 0u;           \
		uint32_t column = 0, job = 0, rows = 0;                        \
		for (uint32_t earlier = 0;                                     \
		     earlier < pair && pair < pair_count; earlier++) {         \
			column += pair_experts[earlier] == expert ? 1u : 0u;   \
		}                                                              \
		if (pair < pair_count) {                                       \
			pair_is_first[pair] = column == 0 ? 1u : 0u;           \
		}                                                              \
		const uint32_t used_jobs = (uint32_t)__syncthreads_count(      \
			pair < pair_count && column == 0);                     \
		struct expert_job_record *const jobs =                         \
			(struct expert_job_record *)(arena +                   \
						     arguments.jobs_offset);   \
		for (uint32_t other = 0;                                       \
		     other < pair_count && pair < pair_count; other++) {       \
			job += pair_is_first[other] != 0 &&                    \
					       pair_experts[other] < expert ?  \
				       1u :                                    \
				       0u;                                     \
			rows += pair_experts[other] == expert ? 1u : 0u;       \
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
				(gate | up |                                   \
				 down) % LINEAR_OFFSET_ALIGNMENT_BYTES ==      \
					0 &&                                   \
				gate >= arguments.weights_offset &&            \
				gate <= arguments.gate_up_last_offset &&       \
				up >= arguments.weights_offset &&              \
				up <= arguments.gate_up_last_offset &&         \
				down >= arguments.weights_offset &&            \
				down <= arguments.down_last_offset);           \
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
