/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_share.cuh: a row's selection where the cards hold the key tiles in turn (ds41f_index_share_records.h):
 * a card's picks behind its own selection, and the selection from every card's picks. A part of ds41f_index_scan.cu,
 * whose step rows, order keys and selection it uses.
 */
#ifndef DS41F_INDEX_SHARE_CUH
#define DS41F_INDEX_SHARE_CUH

#include "ds41f_index_share_records.h"

#define DS41F_SHARE_WARPS (DS41F_INDEX_SHARE_THREADS / THREADS_PER_WARP)
#define DS41F_SHARED_PICKS (DS41F_KEY_SHARES * SELECTED) /* of a row, every card's */

/* grid (rows, 1), 256 threads */
extern "C" __global__ void
ds41f_index_picks_entry(struct ds41f_index_picks_arguments arguments,
		  unsigned char *arena)
{
	__shared__ uint32_t warp_below[DS41F_SHARE_WARPS];
	const uint32_t thread = threadIdx.x, warp = thread / THREADS_PER_WARP;
	const struct step_row_record *const row =
		index_step_row(arena, arguments.step_offset,
			       arguments.row_first,
			       arguments.context_token_limit);
	LINEAR_DEVICE_CHECK(blockDim.x == DS41F_INDEX_SHARE_THREADS &&
			    arguments.key_share != 0 &&
			    arguments.key_share <= DS41F_KEY_SHARES);
	if (row == NULL)
		return;
	const uint32_t held = index_row_entries(row, arguments.ratio,
						arguments.key_share),
		       count = held < SELECTED ? held : SELECTED;
	const uint32_t *const places =
		(const uint32_t *)(arena + arguments.selection_offset) +
		(size_t)blockIdx.x * SELECTED;
	const uint16_t *const scores =
		(const uint16_t *)(arena + arguments.scores_offset) +
		(size_t)blockIdx.x *
			ds41f_key_entries_held(arguments.context_token_limit /
						       arguments.ratio,
					       arguments.key_share);
	struct ds41f_index_picks *const own =
		(struct ds41f_index_picks *)(arena + arguments.picks_offset) +
		blockIdx.x;
	uint32_t below = 0;
	for (uint32_t pick = thread; pick < count;
	     pick += DS41F_INDEX_SHARE_THREADS) {
		const uint32_t place = places[pick];
		LINEAR_DEVICE_CHECK(place < held);
		own->picks[pick] = (place & DS41F_INDEX_PICK_PLACE_MASK) |
				   (uint32_t)scores[place]
					   << DS41F_INDEX_PICK_SCORE_SHIFT;
		below += place <= DS41F_INDEX_PICK_PLACE_MASK ? 1u : 0u;
	}
	below = __reduce_add_sync(EVERY_LANE, below);
	if (thread % THREADS_PER_WARP == 0)
		warp_below[warp] = below;
	__syncthreads();
	if (thread == 0) {
		below = 0;
#pragma unroll
		for (uint32_t other = 0; other < DS41F_SHARE_WARPS; other++)
			below += warp_below[other];
		own->places_below = below;
	}
}

/* The shared memory of ds41f_index_merge_entry's block: the picks a share and in the entries' order, their entries and
 * score bits, and index_kept_selection's of its warps. */
struct ds41f_index_merge_shared {
	alignas(LOAD_BYTES) uint16_t scores[DS41F_SHARED_PICKS];
	uint16_t share_scores[DS41F_SHARED_PICKS];
	uint32_t entries[DS41F_SHARED_PICKS], share_entries[DS41F_SHARED_PICKS];
	uint32_t chosen[SELECTED];
	uint32_t warp_bins[DS41F_SHARE_WARPS][BINS], bins[BINS], cut[CUT_FIELDS];
	uint32_t warp_greater[DS41F_SHARE_WARPS], warp_ties[DS41F_SHARE_WARPS];
	uint32_t outputs_before[DS41F_SHARE_WARPS], ties_before[DS41F_SHARE_WARPS];
};

/* grid (rows, 1), 256 threads. A pick's rank among every share's is its rank in its own and, by a binary search each,
 * the picks of the others before it. */
extern "C" __global__ void
ds41f_index_merge_entry(struct ds41f_index_merge_arguments arguments,
		  unsigned char *arena)
{
	__shared__ struct ds41f_index_merge_shared own;
	const uint32_t thread = threadIdx.x;
	const struct step_row_record *const row =
		index_step_row(arena, arguments.step_offset,
			       arguments.row_first,
			       arguments.context_token_limit);
	LINEAR_DEVICE_CHECK(blockDim.x == DS41F_INDEX_SHARE_THREADS);
	if (row == NULL)
		return;
	uint32_t counts[DS41F_KEY_SHARES], count = 0;
#pragma unroll
	for (uint32_t share = 0; share < DS41F_KEY_SHARES; share++) {
		const struct ds41f_index_picks *const picks =
			(const struct ds41f_index_picks
				 *)(arena + arguments.picks_offset +
				    share * arguments.share_stride) +
			blockIdx.x;
		const uint32_t held = index_row_entries(row, arguments.ratio,
							share + 1u),
			       below = picks->places_below;
		counts[share] = held < SELECTED ? held : SELECTED;
		count += counts[share];
		for (uint32_t pick = thread; pick < counts[share];
		     pick += DS41F_INDEX_SHARE_THREADS) {
			const uint32_t packed = picks->picks[pick];
			const uint32_t place =
				(packed & DS41F_INDEX_PICK_PLACE_MASK) +
				(pick < below ?
					 0u :
					 DS41F_INDEX_PICK_PLACE_MASK + 1u);
			own.share_entries[share * SELECTED + pick] =
				ds41f_key_share_entry(place, share);
			own.share_scores[share * SELECTED + pick] =
				(uint16_t)(packed >>
					   DS41F_INDEX_PICK_SCORE_SHIFT);
		}
	}
	__syncthreads();
#pragma unroll
	for (uint32_t share = 0; share < DS41F_KEY_SHARES; share++) {
		for (uint32_t pick = thread; pick < counts[share];
		     pick += DS41F_INDEX_SHARE_THREADS) {
			const uint32_t entry =
				own.share_entries[share * SELECTED + pick];
			uint32_t rank = pick;
#pragma unroll
			for (uint32_t other = 0; other < DS41F_KEY_SHARES;
			     other++) {
				uint32_t first = 0,
					 end = other != share ? counts[other] :
								0u;
				while (first < end) {
					const uint32_t middle =
						(first + end) >> 1u;
					const bool is_before =
						own.share_entries
							[other * SELECTED +
							 middle] < entry;
					first = is_before ? middle + 1u : first;
					end = is_before ? end : middle;
				}
				rank += first;
			}
			own.entries[rank] = entry;
			own.scores[rank] =
				own.share_scores[share * SELECTED + pick];
		}
	}
	__syncthreads();
	uint32_t *const selected =
		(uint32_t *)(arena + arguments.selection_offset) +
		(size_t)blockIdx.x * SELECTED;
	const bool is_cut = count > SELECTED;
	if (is_cut) {
		index_kept_selection<DS41F_SHARED_PICKS, DS41F_INDEX_SHARE_THREADS>(
			own.scores, count, NULL, own.chosen, &own);
		__syncthreads();
	}
	for (uint32_t output = thread; output < SELECTED;
	     output += DS41F_INDEX_SHARE_THREADS)
		selected[output] =
			is_cut	       ? own.entries[own.chosen[output]] :
			output < count ? own.entries[output] :
					 INDEX_NOTHING_WRITTEN;
}

#endif
