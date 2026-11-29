/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * arena_range.h: a range of a card's arena, and the alignment every range's offset keeps.
 */
#ifndef ARENA_RANGE_H
#define ARENA_RANGE_H

#include <stdint.h>

/* Bytes of the arena set aside for one array. */
struct linear_range {
	uint64_t byte_offset;
	uint64_t byte_count;
};
#define LINEAR_OFFSET_ALIGNMENT_BYTES 16u

#endif
