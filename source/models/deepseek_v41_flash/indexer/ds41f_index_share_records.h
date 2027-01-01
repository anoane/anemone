/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_share_records.h: an index layer whose key tiles DS41F_KEY_SHARES cards hold in turn
 * (--tp_index_key_shares): tile t of a session is card t % SHARES's, its place there t / SHARES. C11 and CUDA.
 *
 * Contract:
 *   - Of a row's e entries card s holds ds41f_key_share_entries(e, s), the entries of its own tiles in their order, so
 *     that its scan and selection (ds41f_index_scan_records.h's key_share, s + 1) are those of a pool of so many
 *     entries: its picks are the card's top min(512, own entries) by score descending, then position ascending.
 *   - Through SELECTED entries the selection is local: no picks. Through SELECTED per share, picks holds
 *     the FP16 scores alone, two per word, low score first, in tile order. Above that limit:
 *   - ds41f_index_picks_entry writes a row's picks behind that selection: each pick's place (its low 16 bits) and
 *     score. When a place can reach 65,536 the count below that gives each ascending place its high bit.
 *   - ds41f_index_merge_entry writes a row's selection from the picks of every card, share after share share_stride
 *     apart, in each the launch's rows: the top min(512, e) by score descending, then position ascending, as positions
 *     ascending, then -1: index_select_entry's of the whole pool, bit for bit, since each of those is among the 512
 *     best of its own card.
 *   - Launches (block[1], block[2], grid[1] and grid[2] are 1): grid[0] the rows (twice the rows for the ring),
 *     DS41F_INDEX_SHARE_THREADS threads.
 *     A row at or beyond the step's row_count writes nothing.
 */
#ifndef DS41F_INDEX_SHARE_RECORDS_H
#define DS41F_INDEX_SHARE_RECORDS_H

#include <stdint.h>

#include "common/record_layout.h"
#include "engine/library/rings/exact_ring_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"

#define DS41F_KERNEL_INDEX_PICKS "ds41f_index_picks_entry"
#define DS41F_KERNEL_INDEX_RING "ds41f_index_ring_entry"
#define DS41F_INDEX_RING_ARGUMENT_BYTES 128u
#define DS41F_INDEX_RING_PARTS 2u
#define DS41F_KERNEL_INDEX_MERGE "ds41f_index_merge_entry"
#define DS41F_INDEX_PICKS_ARGUMENT_BYTES 48u
#define DS41F_INDEX_MERGE_ARGUMENT_BYTES 48u
#define DS41F_INDEX_SHARE_THREADS 256u
#define DS41F_KEY_SHARES 4u
#define DS41F_KEY_SHARE_TURN_ENTRIES (DS41F_KEY_SHARES * DS41F_KEYS_PER_TILE)
#define DS41F_INDEX_PICKS_ROW_BYTES 2064u
#define DS41F_INDEX_PICKS_RESERVED_WORDS 3u
#define DS41F_INDEX_PICK_SCORE_SHIFT \
	16u /* a pick: the place's low half, the score's bits above it */
#define DS41F_INDEX_PICK_PLACE_MASK 0xFFFFu

#ifdef __CUDACC__
#define DS41F_KEY_SHARE_FUNCTION static __host__ __device__ __forceinline__
#else
#define DS41F_KEY_SHARE_FUNCTION static inline
#endif

/* Of a session's first `entries` those that share holds: a tile of every whole turn, of the last turn its tile's. */
DS41F_KEY_SHARE_FUNCTION uint32_t ds41f_key_share_entries(uint32_t entries,
							  uint32_t share)
{
	const uint32_t last = entries % DS41F_KEY_SHARE_TURN_ENTRIES,
		       before = share * DS41F_KEYS_PER_TILE;
	const uint32_t own = last > before ? last - before : 0u;
	return entries / DS41F_KEY_SHARE_TURN_ENTRIES * DS41F_KEYS_PER_TILE +
	       (own < DS41F_KEYS_PER_TILE ? own : DS41F_KEYS_PER_TILE);
}

/* The entry at a share's place, and an entry's place in its share. */
DS41F_KEY_SHARE_FUNCTION uint32_t ds41f_key_share_entry(uint32_t place,
							uint32_t share)
{
	return (place / DS41F_KEYS_PER_TILE * DS41F_KEY_SHARES + share) *
		       DS41F_KEYS_PER_TILE +
	       place % DS41F_KEYS_PER_TILE;
}
DS41F_KEY_SHARE_FUNCTION uint32_t ds41f_key_share_place(uint32_t entry)
{
	return entry / DS41F_KEY_SHARE_TURN_ENTRIES * DS41F_KEYS_PER_TILE +
	       entry % DS41F_KEYS_PER_TILE;
}

/* The entries that a card keeps for a session of `entries`: whole tiles, the first share's, the most of any;
 * key_share 0: every one. */
DS41F_KEY_SHARE_FUNCTION uint32_t ds41f_key_entries_held(uint32_t entries,
							 uint32_t key_share)
{
	return key_share == 0 ? entries :
				(entries + DS41F_KEY_SHARE_TURN_ENTRIES - 1u) /
					DS41F_KEY_SHARE_TURN_ENTRIES *
					DS41F_KEYS_PER_TILE;
}

/* Two disjoint ranges per row, each with a generation of its own. The first carries either all the scores
 * or half the pairs. The second carries the remaining pairs and, only if needed, the high-bit boundary. */
#define DS41F_INDEX_ALL_SCORES (DS41F_KEY_SHARES * DS41F_SELECTED)
#define DS41F_INDEX_SCORE_PACKS \
	(DS41F_SELECTED * sizeof(uint16_t) / EXACT_RING_PACK_BYTES)
#define DS41F_INDEX_ROW_PACKS \
	(DS41F_INDEX_PICKS_ROW_BYTES / EXACT_RING_PACK_BYTES)
#define DS41F_INDEX_LOW_ENTRIES \
	((DS41F_INDEX_PICK_PLACE_MASK + 1u) * DS41F_KEY_SHARES)

/* One tile of scores fits a pack. All four ranks send the same number, rounding up a partial turn. */
RECORD_HOLDS(DS41F_KEYS_PER_TILE * sizeof(uint16_t) == EXACT_RING_PACK_BYTES);
DS41F_KEY_SHARE_FUNCTION uint32_t ds41f_index_ring_packs(uint32_t entries)
{
	if (entries <= DS41F_SELECTED)
		return 0;
	if (entries <= DS41F_INDEX_ALL_SCORES)
		return (entries + DS41F_KEY_SHARE_TURN_ENTRIES - 1u) /
		       DS41F_KEY_SHARE_TURN_ENTRIES;
	return DS41F_INDEX_ROW_PACKS -
	       (entries <= DS41F_INDEX_LOW_ENTRIES ? 1u : 0u);
}

DS41F_KEY_SHARE_FUNCTION uint32_t ds41f_index_ring_parts(uint32_t entries)
{
	return entries <= DS41F_SELECTED	 ? 0u :
	       entries <= DS41F_INDEX_ALL_SCORES ? 1u :
						   DS41F_INDEX_RING_PARTS;
}

struct ds41f_index_picks {
	uint32_t picks[DS41F_SELECTED];
	uint32_t places_below; /* the picks whose place is below 65,536 */
	uint32_t reserved[DS41F_INDEX_PICKS_RESERVED_WORDS];
};

/* ds41f_index_picks_entry: a card's picks of each row, from its own selection and scores. */
struct ds41f_index_picks_arguments {
	uint64_t step_offset; /* read: the step block and its rows */
	uint64_t scores_offset; /* read: FP16 [row][held entries] */
	uint64_t selection_offset; /* read: int32 [row][512], places of the card's */
	uint64_t picks_offset; /* written: struct ds41f_index_picks [row] */
	uint32_t context_token_limit;
	uint32_t ratio;
	uint32_t key_share; /* the card's, + 1 */
	uint32_t row_first; /* the step row of the launch's row 0 */
};

/* The slab form packs and sends in the same block. Grid x is row_count times DS41F_INDEX_RING_PARTS. */
struct ds41f_index_ring_arguments {
	struct ds41f_index_picks_arguments picks;
	struct exact_ring_arguments ring;
};

RECORD_HAS(ds41f_index_ring_arguments, DS41F_INDEX_RING_ARGUMENT_BYTES);

/* ds41f_index_merge_entry: each row's selection from every card's picks. */
struct ds41f_index_merge_arguments {
	uint64_t step_offset; /* read: the step block and its rows */
	uint64_t picks_offset; /* read: struct ds41f_index_picks [share][row] */
	uint64_t share_stride; /* bytes from a share's rows to the next one's */
	uint64_t selection_offset; /* written: int32 [row][512] */
	uint32_t context_token_limit;
	uint32_t ratio;
	uint32_t row_first;
	uint32_t reserved_zero;
};

RECORD_HAS(ds41f_index_picks, DS41F_INDEX_PICKS_ROW_BYTES);
RECORD_HAS(ds41f_index_picks_arguments, DS41F_INDEX_PICKS_ARGUMENT_BYTES);
RECORD_HAS(ds41f_index_merge_arguments, DS41F_INDEX_MERGE_ARGUMENT_BYTES);
/* a place takes one bit more than its half; the turns of the longest context end with one */
RECORD_HOLDS(DS41F_CONTEXT_MOST / DS41F_POOLED_RATIO / DS41F_KEY_SHARES <=
	     (DS41F_INDEX_PICK_PLACE_MASK + 1u) << 1u);

#endif
