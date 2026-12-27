/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * counted_wait.h: how long a wait has lasted, for its limit.
 *
 * Contract: a waiter looks again and again, at least once in COUNTED_LOOK_NANOSECONDS, and between two looks at most
 * that much counts. A process that stood still meanwhile (SIGSTOP, a debugger, a frozen group, a virtual machine that
 * was halted) has waited for a look then and not for the time it stood: what it waited for may have needed its own
 * threads, which stood still too, and gets the rest of the limit.
 *
 * A limit near a second or below it needs less than that: a waiter that looks more often says so with
 * counted_wait_look_within, whose most is at least the longest time that passes between two of its looks while the
 * process runs. What lies between two looks and is longer (a machine too full to run the thread) counts as most, and
 * the limit comes that much later.
 */
#ifndef COUNTED_WAIT_H
#define COUNTED_WAIT_H

#include <stdint.h>

#define COUNTED_LOOK_NANOSECONDS 1000000000ull

struct counted_wait {
	uint64_t last; /* the clock at the last look */
	uint64_t waited;
};

static inline struct counted_wait counted_wait_begun(uint64_t now)
{
	return (struct counted_wait){ .last = now };
}

/* A look at the clock's now, of which most nanoseconds count at most: the nanoseconds waited so far. A clock that went
 * back counts nothing. */
static inline uint64_t counted_wait_look_within(struct counted_wait *wait,
						uint64_t now, uint64_t most)
{
	const uint64_t passed = now > wait->last ? now - wait->last : 0;
	wait->waited += passed < most ? passed : most;
	wait->last = now;
	return wait->waited;
}

static inline uint64_t counted_wait_look(struct counted_wait *wait,
					 uint64_t now)
{
	return counted_wait_look_within(wait, now, COUNTED_LOOK_NANOSECONDS);
}

#endif
