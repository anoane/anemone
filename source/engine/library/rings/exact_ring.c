/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* exact_ring.c: the checks and the launch of a ring (exact_ring.h). */
#include "exact_ring.h"

#include <stddef.h>

#include "common/hooks.h"
#include "engine/library/prepare_checks.h"
#include "engine/program/step_records.h"

static const char *const what = "the exact ring";

/* The owners' packs of a description: whether they are unequal, their partition of byte_count and the widest; false for
 * a partition the kernels trap on or cannot lay out by the vectors. */
struct ring_owners {
	bool unequal;
	uint32_t first_pack[TP_GROUP_MOST_RANKS];
	uint32_t widest;
};

static bool owners_of(const struct exact_ring_description *description,
		      struct ring_owners *owners)
{
	const uint32_t packs = description->byte_count / EXACT_RING_PACK_BYTES,
		       vectors = description->vectors;
	uint64_t total = 0;
	uint32_t given = 0, widest_owners = 0;
	*owners = (struct ring_owners){ 0 };
	for (uint32_t owner = 0; owner < TP_GROUP_MOST_RANKS; owner++) {
		const uint32_t count = description->owner_packs[owner];
		owners->first_pack[owner] = (uint32_t)total;
		total += count;
		given += count != 0 ? 1u : 0u;
		if (count > owners->widest)
			owners->widest = count;
	}
	owners->unequal = given != 0;
	if (description->byte_count == 0 ||
	    description->byte_count % EXACT_RING_PACK_BYTES != 0)
		return false;
	if (!owners->unequal) {
		owners->widest = packs / TP_GROUP_MOST_RANKS;
		/* the sum of owner quarters reads no vectors; the other modes divide an owner's packs by them */
		return packs % TP_GROUP_MOST_RANKS == 0 &&
		       (description->mode == EXACT_RING_BF16_SUM ||
			(vectors != 0 && owners->widest % vectors == 0));
	}
	bool whole_vectors = true;
	for (uint32_t owner = 0; owner < TP_GROUP_MOST_RANKS; owner++) {
		const uint32_t count = description->owner_packs[owner];
		widest_owners += count == owners->widest ? 1u : 0u;
		whole_vectors = whole_vectors &&
				(vectors == 0 || count % vectors == 0);
	}
	return given == TP_GROUP_MOST_RANKS && total == packs &&
	       whole_vectors &&
	       widest_owners >= EXACT_RING_REQUIRED_MAXIMUM_OWNERS &&
	       description->mode == EXACT_RING_GATHER;
}

result_status
exact_ring_prepare(const struct exact_ring_description *description,
		   uint64_t arena_byte_count, uint32_t kernel,
		   struct kernel_launch *launch_out)
{
	struct ring_owners owners;
	if (description == NULL || launch_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	const struct exact_ring_description *const d = description;
	if (d->rank >= TP_GROUP_MOST_RANKS ||
	    d->mode > EXACT_RING_BF16_SUM_COLUMNS || d->deadline_cycles == 0 ||
	    d->deadline_cycles > EXACT_RING_MAXIMUM_DEADLINE ||
	    !owners_of(d, &owners)) {
		LOG_ERROR("%s: no ring of 4 ranks takes these packs", what);
		return STATUS_INVALID_ARGUMENT;
	}
	if (d->bank.byte_offset < d->region_offset ||
	    d->bank.byte_count <
		    exact_ring_bank_bytes(owners.widest, d->mode)) {
		LOG_ERROR(
			"%s: its bank holds fewer packs or lies before its region",
			what);
		return STATUS_INVALID_ARGUMENT;
	}
	const bool live = d->live_step.byte_count != 0;
	if (live &&
	    (d->mode != EXACT_RING_BF16_SUM_COLUMNS ||
	     d->live_step.byte_offset % _Alignof(struct step_block) != 0)) {
		LOG_ERROR("%s: only a sum with column owners has live rows",
			  what);
		return STATUS_INVALID_ARGUMENT;
	}
	const bool in_place =
		d->input.byte_offset == d->output.byte_offset &&
		(d->mode != EXACT_RING_GATHER || d->vectors == 1u);
	/* the step first and the input last: each left out from its end where the ring has none of its own */
	const struct checked_range ranges[] = {
		{ "step", &d->live_step, STEP_BLOCK_BYTES_VALUE, false },
		{ "output", &d->output, d->byte_count, false },
		{ "bank", &d->bank, d->bank.byte_count, false },
		{ "input", &d->input, d->byte_count, false }
	};
	const uint32_t first_range = live ? 0u : 1u,
		       ranges_end =
			       (uint32_t)(sizeof(ranges) / sizeof(ranges[0])) -
			       (in_place ? 1u : 0u);
	if (!prepare_ranges_are_valid(what, ranges + first_range,
				      ranges_end - first_range,
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	/* enough blocks for a pack a thread, as a power of 2 */
	uint32_t blocks = 1;
	while (blocks < EXACT_RING_BLOCKS &&
	       blocks * ORDERED_COLLECTIVE_THREADS < owners.widest)
		blocks *= EXACT_RING_GRID_GROWTH;
	const uint64_t peer_bank_delta = d->bank.byte_offset - d->region_offset;
	if (!owners.unequal) {
		const struct exact_ring_arguments arguments = {
			.input_offset = d->input.byte_offset,
			.output_offset = d->output.byte_offset,
			.bank_offset = d->bank.byte_offset,
			.peer_table_offset = d->peer_table_offset,
			.peer_bank_delta = peer_bank_delta,
			.deadline_cycles = d->deadline_cycles,
			.packs_per_owner = owners.widest,
			.vectors = d->vectors,
			.rank = d->rank,
			.mode = d->mode,
			.live_step = live ? d->live_step.byte_offset + 1u : 0u
		};
		prepare_launch_fill(launch_out, kernel, blocks, 1u,
				    ORDERED_COLLECTIVE_THREADS, 0, &arguments,
				    sizeof(arguments));
		return STATUS_OK;
	}
	struct exact_ring_unequal_arguments arguments = {
		.input_offset = d->input.byte_offset,
		.output_offset = d->output.byte_offset,
		.bank_offset = d->bank.byte_offset,
		.peer_table_offset = d->peer_table_offset,
		.peer_bank_delta = peer_bank_delta,
		.deadline_cycles = d->deadline_cycles,
		.maximum_packs = owners.widest,
		.vectors = d->vectors,
		.rank = d->rank
	};
	for (uint32_t owner = 0; owner < TP_GROUP_MOST_RANKS; owner++) {
		arguments.first_pack[owner] = owners.first_pack[owner];
		arguments.pack_count[owner] = d->owner_packs[owner];
	}
	prepare_launch_fill(launch_out, kernel, blocks, 1u,
			    ORDERED_COLLECTIVE_THREADS, 0, &arguments,
			    sizeof(arguments));
	return STATUS_OK;
}
