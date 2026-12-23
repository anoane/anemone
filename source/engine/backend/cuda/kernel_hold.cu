/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_hold.cu: a launch that keeps its queue back while another queue of the card is at work (hold_records.h, which
 * says when it ends and what it may touch). One thread that sleeps between its looks: it leaves the card's other
 * thread slots and its memory to the queue it waits for. No result depends on it.
 */
#include <stdint.h>

#include "engine/backend/hold_records.h"

#define LOOK_NANOSECONDS 500u
#define HUNDREDTHS 100u

static __device__ uint64_t card_nanoseconds(void)
{
	uint64_t now;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
	return now;
}

extern "C" __global__ void hold_entry(struct hold_record record,
				      unsigned char *arena)
{
	unsigned char *const area = arena + record.arena_byte_offset;
	const volatile uint32_t *const entered =
		(const volatile uint32_t *)(area + HOLD_ENTERED_BYTES);
	uint64_t *const released = (uint64_t *)(area + HOLD_RELEASED_BYTES);
	if (*entered == 0) {
		return;
	}
	const uint64_t begun = card_nanoseconds();
	const uint64_t share =
		(begun - *released) / HUNDREDTHS * record.percent;
	const uint64_t most = share < record.most_nanoseconds ?
				      share :
				      record.most_nanoseconds;
	uint64_t now = begun;
	while (*entered != 0 && now - begun < most) {
		__nanosleep(LOOK_NANOSECONDS);
		now = card_nanoseconds();
	}
	*released = now;
}
