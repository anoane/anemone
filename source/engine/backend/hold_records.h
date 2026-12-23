/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * hold_records.h: the record of hold_entry (kernel_hold.cu), under fill_records.h's rules for records.
 *
 * Contract:
 *   - Two queues of a card share an area of HOLD_AREA_BYTES in its arena, zero at first, on a multiple of 8 bytes: at
 *     HOLD_ENTERED_BYTES a word that the queue ahead sets as its work enters the card and clears as it leaves
 *     (fill_words_entry), at HOLD_RELEASED_BYTES the card's time at which the last hold ended.
 *   - A launch of hold_entry on the other queue ends when the word is zero, or when it has run for the least of
 *     most_nanoseconds and percent hundredths of the time since the last hold ended. So it waits for no launch and
 *     no event: whatever becomes of the queue ahead, the queue behind goes on, and it is held for at most percent
 *     hundredths of the time it runs. It reads and writes that area alone.
 *   - It is launched as one block of one thread, without dynamic shared memory.
 */
#ifndef HOLD_RECORDS_H
#define HOLD_RECORDS_H

#include <stdint.h>

#define KERNEL_FILE_HOLD "kernel_hold"
#define KERNEL_HOLD "hold_entry"

#define HOLD_ENTERED_BYTES 0u
#define HOLD_RELEASED_BYTES 8u
#define HOLD_AREA_BYTES 16u
#define HOLD_RECORD_BYTES 16u

struct hold_record {
	uint64_t arena_byte_offset; /* of the area */
	uint32_t most_nanoseconds;
	uint32_t percent;
};

#ifdef __cplusplus
static_assert(sizeof(struct hold_record) == HOLD_RECORD_BYTES,
	      "the hold record has no padding");
#else
_Static_assert(sizeof(struct hold_record) == HOLD_RECORD_BYTES,
	       "the hold record has no padding");
#endif

#endif
