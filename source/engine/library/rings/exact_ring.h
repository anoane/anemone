/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exact_ring.h: the host's side of the rings of exact_ring_records.h: a bank's bytes and one prepared launch.
 *
 * Contract:
 *   - exact_ring_bank_bytes is what a bank of a mode takes for `packs` packs an owner: whoever plans an arena and
 *     exact_ring_prepare, which refuses a smaller one, take it from here.
 *   - exact_ring_prepare makes the launch of one rank for byte_count bytes, every rank's together: equal owners
 *     (owner_packs all 0: byte_count a multiple of ranks x packs; KERNEL_EXACT_RING), or the lossless gather of
 *     owner_packs[r] packs of rank r (KERNEL_EXACT_RING_UNEQUAL). kernel is the caller's of the two.
 *   - An owner's packs are whole packs of every vector. Equal owners take one vector or more, but for the BF16 sum of
 *     owner quarters, which reads no vectors; unequal ones also 0, an output owner after owner.
 *   - Every rank prepares the same byte_count, vectors, mode and owner_packs, with banks at the same distance from
 *     its region: the peers' table entries name their regions, and the ring adds this card's distance to them.
 *   - The output may be the input itself where every rank's packs stay in their places: a BF16 sum, and a gather of
 *     one vector. Otherwise the two, and the bank beside them, share no byte.
 *   - live_step (byte_count 0: none) is the step's block, for a BF16 sum with column owners whose vectors are the rows
 *     of that step in order: the ring then sums the rows below the block's row_count and leaves the output's rows
 *     behind them as they were, other values on every rank. So only for an array whose readers keep step_records.h's
 *     rule of the rows behind.
 *   - What the kernels trap on in a record, or would divide by zero for, is refused here. It writes nothing on
 *     failure.
 *   - A bank belongs to one site, row count and flight, all zero before its first launch (the records header).
 */
#ifndef EXACT_RING_H
#define EXACT_RING_H

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/program/arena_range.h"
#include "exact_ring_records.h"

/* The slots of one pack: two epochs of the mode's hops */
static inline uint64_t exact_ring_pack_slot_bytes(uint32_t mode)
{
	return mode == EXACT_RING_GATHER ? (uint64_t)EXACT_RING_EPOCH_HOPS *
						   EXACT_RING_PACKET_BYTES :
					   (uint64_t)EXACT_RING_SUM_EPOCH_HOPS *
						   EXACT_RING_PACK_BYTES;
}

static inline uint64_t exact_ring_bank_bytes(uint64_t packs, uint32_t mode)
{
	return EXACT_RING_METADATA_BYTES +
	       packs * exact_ring_pack_slot_bytes(mode);
}

struct exact_ring_description {
	struct linear_range input;
	struct linear_range output;
	struct linear_range bank;
	uint64_t region_offset; /* the channel's, at or before the bank */
	uint64_t peer_table_offset;
	uint64_t deadline_cycles;
	uint32_t byte_count;
	uint32_t vectors;
	uint32_t rank;
	uint32_t mode;
	uint32_t owner_packs[TP_GROUP_MOST_RANKS];
	struct linear_range live_step;
};

MUST_CHECK result_status
exact_ring_prepare(const struct exact_ring_description *description,
		   uint64_t arena_byte_count, uint32_t kernel,
		   struct kernel_launch *launch_out);

#endif
