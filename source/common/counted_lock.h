/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * counted_lock.h: a mutex waited for within a limit of the time that the process runs.
 *
 * Contract: true with the mutex locked; false, without it, once the wait has lasted limit_nanoseconds by
 * counted_wait.h, or for any other reason the lock is refused. A process that stood still while one of its threads
 * held the mutex waits on for what is left of the limit: the holder stood still too.
 */
#ifndef COUNTED_LOCK_H
#define COUNTED_LOCK_H

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <time.h>

#include "common/counted_wait.h"

#define LOCK_NANOSECONDS_PER_SECOND 1000000000ull

static inline bool counted_lock(pthread_mutex_t *mutex,
				uint64_t limit_nanoseconds)
{
	if (pthread_mutex_trylock(mutex) == 0)
		return true;
	const uint64_t slice = limit_nanoseconds < COUNTED_LOOK_NANOSECONDS ?
				       limit_nanoseconds :
				       COUNTED_LOOK_NANOSECONDS;
	struct counted_wait wait = { 0 };
	for (bool is_begun = false;; is_begun = true) {
		struct timespec now;
		if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
			return false;
		const uint64_t clock =
			(uint64_t)now.tv_sec * LOCK_NANOSECONDS_PER_SECOND +
			(uint64_t)now.tv_nsec;
		if (!is_begun)
			wait = counted_wait_begun(clock);
		else if (counted_wait_look(&wait, clock) >= limit_nanoseconds)
			return false;
		if (clock_gettime(CLOCK_REALTIME, &now) != 0)
			return false;
		const uint64_t until = (uint64_t)now.tv_nsec + slice;
		now.tv_sec += (time_t)(until / LOCK_NANOSECONDS_PER_SECOND);
		now.tv_nsec = (long)(until % LOCK_NANOSECONDS_PER_SECOND);
		const int error = pthread_mutex_timedlock(mutex, &now);
		if (error != ETIMEDOUT)
			return error == 0;
	}
}

#endif
