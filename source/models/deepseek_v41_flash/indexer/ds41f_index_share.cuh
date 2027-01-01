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

#include "engine/library/rings/kernel_cut_through.cuh"

static_assert(DS41F_INDEX_SHARE_THREADS *DS41F_INDEX_RING_PARTS == SELECTED &&
		      LINEAR_MAXIMUM_ROWS * DS41F_INDEX_RING_PARTS <=
			      EXACT_RING_BLOCKS &&
		      DS41F_INDEX_ROW_PACKS ==
			      DS41F_INDEX_RING_PARTS * DS41F_INDEX_SCORE_PACKS +
				      1u,
	      "a block packs half the pairs, or all the scores");

/* With at most 512 entries a share every place is implicit. Otherwise every share has 512 picks and the
 * ascending places cross 65,536 at most once. The last part writes that boundary alongside its own pairs. */
__device__ static __forceinline__ void
index_pack_part(const struct ds41f_index_picks_arguments &arguments,
		unsigned char *arena, uint32_t index, uint32_t entries,
		uint32_t part)
{
	const uint32_t thread = threadIdx.x;
	const uint16_t *const scores =
		(const uint16_t *)(arena + arguments.scores_offset) +
		(size_t)index *
			ds41f_key_entries_held(arguments.context_token_limit /
						       arguments.ratio,
					       arguments.key_share);
	struct ds41f_index_picks *const own =
		(struct ds41f_index_picks *)(arena + arguments.picks_offset) +
		index;
	if (entries <= DS41F_INDEX_ALL_SCORES) {
		const uint32_t held = ds41f_key_share_entries(
			entries, arguments.key_share - 1u);
		const uint32_t low = thread * HALVES_PER_WORD;
		own->picks[thread] =
			(low < held ? scores[low] : 0u) |
			(low + 1u < held ?
				 (uint32_t)scores[low + 1u]
					 << DS41F_INDEX_PICK_SCORE_SHIFT :
				 0u);
		return;
	}
	const uint32_t *const places =
		(const uint32_t *)(arena + arguments.selection_offset) +
		(size_t)index * SELECTED;
	const uint32_t pick = part * DS41F_INDEX_SHARE_THREADS + thread;
	const uint32_t place = places[pick];
	LINEAR_DEVICE_CHECK(place < ds41f_key_share_entries(
					    entries, arguments.key_share - 1u));
	own->picks[pick] = (place & DS41F_INDEX_PICK_PLACE_MASK) |
			   (uint32_t)scores[place]
				   << DS41F_INDEX_PICK_SCORE_SHIFT;
	if (entries > DS41F_INDEX_LOW_ENTRIES && part != 0 && thread == 0) {
		uint32_t first = 0, end = SELECTED;
		while (first < end) {
			const uint32_t middle = (first + end) >> 1u;
			if (places[middle] <= DS41F_INDEX_PICK_PLACE_MASK)
				first = middle + 1u;
			else
				end = middle;
		}
		own->places_below = first;
		for (uint32_t word = 0; word < DS41F_INDEX_PICKS_RESERVED_WORDS;
		     word++)
			own->reserved[word] = 0;
	}
}

/* Copy-engine gather: one block a row. Its fixed copy ranges include unused bytes that no merge reads. */
extern "C" __global__ void
ds41f_index_picks_entry(struct ds41f_index_picks_arguments arguments,
			unsigned char *arena)
{
	const struct step_row_record *const row = index_step_row(
		arena, arguments.step_offset, arguments.row_first,
		arguments.context_token_limit);
	LINEAR_DEVICE_CHECK(blockDim.x == DS41F_INDEX_SHARE_THREADS &&
			    arguments.key_share != 0 &&
			    arguments.key_share <= DS41F_KEY_SHARES);
	if (row == NULL)
		return;
	const uint32_t entries = index_row_entries(row, arguments.ratio, 0);
	for (uint32_t part = 0; part < ds41f_index_ring_parts(entries); part++)
		index_pack_part(arguments, arena, blockIdx.x, entries, part);
}

/* In a slab each block owns the same row, packet range and generation counter across every replay. All ranks
 * take the same branch from the step rows. An inactive block leaves its slots and its counter alone. */
extern "C" __global__ void ds41f_index_ring_entry(
	const struct ds41f_index_ring_arguments __grid_constant__ arguments,
	unsigned char *arena)
{
	const uint32_t index = blockIdx.x / DS41F_INDEX_RING_PARTS,
		       part = blockIdx.x % DS41F_INDEX_RING_PARTS;
	const struct ds41f_index_picks_arguments &picks = arguments.picks;
	const struct step_row_record *const row = index_step_row_at(
		arena, picks.step_offset, picks.row_first + index,
		picks.context_token_limit);
	if (row == NULL)
		return;
	const uint32_t entries = index_row_entries(row, picks.ratio, 0);
	if (part >= ds41f_index_ring_parts(entries))
		return;
	const struct exact_ring_arguments &wire = arguments.ring;
	const struct ordered_collective_peer *const peers =
		(const struct ordered_collective_peer *)(arena +
							 wire.peer_table_offset);
	const uint32_t next = (wire.rank + 1u) % DS41F_KEY_SHARES;
	if (blockDim.x != DS41F_INDEX_SHARE_THREADS ||
	    gridDim.x > EXACT_RING_BLOCKS || wire.rank >= DS41F_KEY_SHARES ||
	    picks.key_share != wire.rank + 1u ||
	    wire.mode != EXACT_RING_GATHER || wire.vectors != 1u ||
	    wire.packs_per_owner <
		    LINEAR_MAXIMUM_ROWS * DS41F_INDEX_ROW_PACKS ||
	    peers[next].route != ORDERED_COLLECTIVE_DIRECT_ROUTE)
		asm volatile("trap;");
	index_pack_part(picks, arena, index, entries, part);
	struct bb_cut_through ring = { 0 };
	ring.input = (uint64_t)(arena + wire.input_offset);
	ring.output = ring.input;
	ring.local_packets = (uint64_t)(arena + wire.bank_offset +
					EXACT_RING_METADATA_BYTES);
	ring.next_packets = peers[next].arena_address +
			    peers[next].region_offset + wire.peer_bank_delta +
			    EXACT_RING_METADATA_BYTES;
	ring.generations = (uint64_t)(arena + wire.bank_offset);
	ring.status = ring.generations + EXACT_RING_BLOCKS * sizeof(uint32_t);
	ring.deadline_cycles = wire.deadline_cycles;
	ring.maximum_packs = wire.packs_per_owner;
	ring.rank = wire.rank;
	ring.mode = BB_RING_LOSSLESS_GATHER;
	ring.output_vectors = 1u;
	const uint32_t base = index * DS41F_INDEX_ROW_PACKS;
	const uint32_t middle = base + DS41F_INDEX_SCORE_PACKS;
	const uint32_t end = base + ds41f_index_ring_packs(entries);
	/* cut_through_execute publishes the generation with a block barrier before reading the packed row. */
	cut_through_execute(ring, part == 0 && middle < end ? middle : end,
			    part == 0 ? base : middle);
	__syncthreads();
	if (*(const volatile uint32_t *)ring.status != 0)
		asm volatile("trap;");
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
	uint32_t *const selected =
		(uint32_t *)(arena + arguments.selection_offset) +
		(size_t)blockIdx.x * SELECTED;
	const uint32_t entries = index_row_entries(row, arguments.ratio, 0);
	if (entries <= SELECTED) {
		for (uint32_t output = thread; output < SELECTED;
		     output += DS41F_INDEX_SHARE_THREADS)
			selected[output] = output < entries ?
						   output :
						   INDEX_NOTHING_WRITTEN;
		return;
	}
	if (entries <= DS41F_INDEX_ALL_SCORES) {
		const uint32_t padded = (entries + KEYS_PER_LOAD - 1u) /
					KEYS_PER_LOAD * KEYS_PER_LOAD;
		for (uint32_t entry = thread; entry < padded;
		     entry += DS41F_INDEX_SHARE_THREADS) {
			const uint32_t share =
				entry / DS41F_KEYS_PER_TILE % DS41F_KEY_SHARES;
			const struct ds41f_index_picks *const picks =
				(const struct ds41f_index_picks
					 *)(arena + arguments.picks_offset +
					    share * arguments.share_stride) +
				blockIdx.x;
			const uint32_t place = ds41f_key_share_place(entry);
			const uint32_t word =
				picks->picks[place / HALVES_PER_WORD];
			own.scores[entry] =
				(uint16_t)(word >>
					   (place % HALVES_PER_WORD *
					    DS41F_INDEX_PICK_SCORE_SHIFT));
		}
		__syncthreads();
		index_kept_selection<DS41F_SHARED_PICKS,
				     DS41F_INDEX_SHARE_THREADS>(
			own.scores, entries, NULL, selected, &own);
		return;
	}
#pragma unroll
	for (uint32_t share = 0; share < DS41F_KEY_SHARES; share++) {
		const struct ds41f_index_picks *const picks =
			(const struct ds41f_index_picks
				 *)(arena + arguments.picks_offset +
				    share * arguments.share_stride) +
			blockIdx.x;
		const uint32_t below = entries > DS41F_INDEX_LOW_ENTRIES ?
					       picks->places_below :
					       SELECTED;
		for (uint32_t pick = thread; pick < SELECTED;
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
		for (uint32_t pick = thread; pick < SELECTED;
		     pick += DS41F_INDEX_SHARE_THREADS) {
			const uint32_t entry =
				own.share_entries[share * SELECTED + pick];
			uint32_t rank = pick;
#pragma unroll
			for (uint32_t other = 0; other < DS41F_KEY_SHARES;
			     other++) {
				uint32_t first = 0,
					 end = other != share ? SELECTED : 0u;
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
	index_kept_selection<DS41F_SHARED_PICKS, DS41F_INDEX_SHARE_THREADS>(
		own.scores, DS41F_SHARED_PICKS, NULL, own.chosen, &own);
	__syncthreads();
	for (uint32_t output = thread; output < SELECTED;
	     output += DS41F_INDEX_SHARE_THREADS)
		selected[output] = own.entries[own.chosen[output]];
}

#endif
