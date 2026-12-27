/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * arena_cursor.h: laying areas out one behind another in a card's arena.
 *
 * Contract: the cursor counts as common/checked_size.h does: one that has passed 64 bits is UINT64_MAX and stays it, so
 * a layout checks its cursor once, at its end.
 */
#ifndef ARENA_CURSOR_H
#define ARENA_CURSOR_H

#include <stdint.h>

#include "common/checked_size.h"
#include "engine/program/program_records.h"

_Static_assert(sizeof(size_t) == sizeof(uint64_t),
	       "checked_size.h counts an arena's bytes");

/* The offset of byte_count bytes set aside at *next, which moves on by whole alignments; PROGRAM_NOWHERE for none */
static inline uint64_t arena_take(uint64_t *next, uint64_t byte_count,
				  uint64_t alignment)
{
	const uint64_t offset = *next;
	if (byte_count == 0)
		return PROGRAM_NOWHERE;
	*next = size_add(offset, size_round_up(byte_count, alignment));
	return offset;
}

#endif
