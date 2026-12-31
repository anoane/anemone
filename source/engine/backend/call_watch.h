/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * call_watch.h: a watch on calls that may never return, as a driver's for a card that hangs. The thread in such a call
 * is lost, with every lock it holds, and nothing that waits for it learns of it: only the process's end helps.
 *
 * Contract:
 *   - A struct watched_calls belongs to an owner that makes one call at a time (a card, under its mutex); all zero is
 *     an owner without a call. Whoever makes a call says call_begins before it, and calls_end behind the last of a row
 *     of calls: a few stores, no lock, no clock, no system call. The texts live, unchanged, as long as the process:
 *     the watch reads them under no lock.
 *   - call_watch_start names the owners and starts the watch's thread, once in a process. It looks once a second. An
 *     owner whose open call is the same one at limit_seconds looks in a row ends the process: a line on stderr for it
 *     and for each other owner with a call open since the look before, then _exit(exit_status). The end takes no lock
 *     and no memory, for the lost thread may hold the allocator's or stderr's; if stderr takes no line, SIGALRM ends
 *     the process after CALL_WATCH_WORDS_SECONDS (call_watch_alarm).
 *   - With an exit_status of 0 the watch only speaks: the owner's line at every limit_seconds looks, and the process
 *     goes on. A start uses it, whose calls may rightly take minutes. A thread of its own writes these lines, so a
 *     stderr that takes none holds up no look; a line that comes due meanwhile replaces the one before it, and a call
 *     that has returned gets none. The call_watch_start that follows, with the same owners, gives the watch its exit
 *     status and limit, both at once; a call open since before it counts with all its looks. From then on they stay:
 *     the next one is refused unless it asks for the same, and then changes nothing.
 *   - Looks are counted, not time: a process that was stopped (SIGSTOP, a debugger, a frozen group) has not looked, so
 *     the time it stood still is no call's.
 *   - call_watch_last: from here on only a call that is open now may end the process, for it holds the end of what the
 *     watch was started for; the calls of that end may rightly take minutes. A later call_watch_last says so again,
 *     for the calls open then. A signal handler may call it.
 */
#ifndef CALL_WATCH_H
#define CALL_WATCH_H

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#include "common/status.h"

#define CALL_OWNER_BYTES 64u
#define CALL_WATCH_WORDS_SECONDS 5u

struct watched_calls {
	_Atomic uint64_t
		number; /* odd: a call is open, and no other had or gets this number; even: none is */
	_Atomic(const char *) call; /* the last one's name */
	_Atomic(const char *) subject; /* what it launches; NULL: nothing named */
	_Atomic(const char *) work; /* what the owner was last given to do */
	_Atomic uint64_t last; /* a number: no later call ends the process */
	uint64_t seen; /* the watch's own: the number at its last look */
	_Atomic uint64_t
		due; /* the line for the writer: the call's number above its looks; 0: none */
	_Atomic uint32_t work_rows;
	uint32_t looks; /* the watch's own: in a row that found the same call open */
	char owner[CALL_OWNER_BYTES];
};

/* One thread at a time writes: no exchange is needed. */
static inline void calls_end(struct watched_calls *calls)
{
	const uint64_t number =
		atomic_load_explicit(&calls->number, memory_order_relaxed);
	atomic_store_explicit(&calls->number, number + (number & 1u),
			      memory_order_release);
}

/* The number is even while the texts change: who reads the same odd number before and after them has that call's. */
static inline void call_begins(struct watched_calls *calls, const char *call,
			       const char *subject)
{
	calls_end(calls);
	atomic_store_explicit(&calls->call, call, memory_order_release);
	atomic_store_explicit(&calls->subject, subject, memory_order_release);
	atomic_store_explicit(
		&calls->number,
		atomic_load_explicit(&calls->number, memory_order_relaxed) + 1u,
		memory_order_release);
}

/* What the owner is given to do next, for the watch's last words: any thread's. */
static inline void call_work_note(struct watched_calls *calls, const char *work,
				  uint32_t rows)
{
	atomic_store_explicit(&calls->work, work, memory_order_relaxed);
	atomic_store_explicit(&calls->work_rows, rows, memory_order_relaxed);
}

/* owners[0, owner_count) with their names set; they stay until the process ends. INVALID_ARGUMENT without an owner or a
 * limit, with an exit status past 255 or to change a watch that ends the process; OUT_OF_MEMORY without its threads. */
MUST_CHECK result_status call_watch_start(struct watched_calls *owners,
					  uint32_t owner_count,
					  uint32_t limit_seconds,
					  int exit_status);
void call_watch_last(void);
/* SIGALRM ends the process in seconds, also where the parent left it ignored or blocked. For the calling thread to say
 * before it does what may never return. */
void call_watch_alarm(uint32_t seconds);

#endif
