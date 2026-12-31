/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * call_watch.h: a watch on calls that may never return, as a driver's for a card that hangs. The thread in such a call
 * is lost, with every lock it holds, and nothing that waits for it learns of it: only the process's end helps.
 *
 * Contract:
 *   - A struct watched_calls belongs to an owner that makes one call at a time (a card, under its mutex); all zero is
 *     an owner without a call. Whoever makes a call says call_begins before it, and calls_end behind the last of a row
 *     of calls: a few stores, no lock, no clock, no system call. The texts live as long as the process.
 *   - call_watch_start names the owners and starts the watch's thread, once in a process. It looks once a second. An
 *     owner whose open call is the same one at limit_seconds looks in a row ends the process: a line on stderr for it
 *     and for each other owner with a call open since the look before, then _exit(exit_status). The end takes no lock
 *     and no memory, for the lost thread may hold the allocator's or stderr's; if stderr takes no line, SIGALRM ends
 *     the process after CALL_WATCH_WORDS_SECONDS.
 *   - With an exit_status of 0 the watch only speaks: the owner's line at every limit_seconds looks, and the process
 *     goes on. A start uses it, whose calls may rightly take minutes. A later call_watch_start with the same owners
 *     changes the limit and the exit status; a call open since before it counts with all its looks.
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
	_Atomic uint64_t begun; /* calls so far */
	_Atomic(const char *) call; /* the open one's name; NULL: none */
	_Atomic(const char *) subject; /* what it launches; NULL: nothing named */
	_Atomic(const char *) work; /* what the owner was last given to do */
	_Atomic uint64_t last; /* of begun: no later call ends the process */
	uint64_t seen; /* the watch's own: begun at its last look */
	_Atomic uint32_t work_rows;
	uint32_t looks; /* the watch's own: in a row that found the same call open */
	char owner[CALL_OWNER_BYTES];
};

static inline void call_begins(struct watched_calls *calls, const char *call,
			       const char *subject)
{
	atomic_store_explicit(&calls->call, call, memory_order_relaxed);
	atomic_store_explicit(&calls->subject, subject, memory_order_relaxed);
	/* one thread at a time writes: no exchange is needed */
	atomic_store_explicit(
		&calls->begun,
		atomic_load_explicit(&calls->begun, memory_order_relaxed) + 1u,
		memory_order_release);
}

static inline void calls_end(struct watched_calls *calls)
{
	atomic_store_explicit(&calls->call, NULL, memory_order_relaxed);
}

/* What the owner is given to do next, for the watch's last words: any thread's. */
static inline void call_work_note(struct watched_calls *calls, const char *work,
				  uint32_t rows)
{
	atomic_store_explicit(&calls->work, work, memory_order_relaxed);
	atomic_store_explicit(&calls->work_rows, rows, memory_order_relaxed);
}

/* owners[0, owner_count) with their names set; they stay until the process ends. A second start changes the limit and
 * the exit status and takes new calls again. INVALID_ARGUMENT without an owner or a limit, OUT_OF_MEMORY without a
 * thread. */
MUST_CHECK result_status call_watch_start(struct watched_calls *owners,
					  uint32_t owner_count,
					  uint32_t limit_seconds,
					  int exit_status);
void call_watch_last(void);

#endif
