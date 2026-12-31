/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* call_watch.c: the watch's thread and its last words (call_watch.h). */
#include "call_watch.h"

#include <inttypes.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

#define LOOK_SECONDS 1
#define LINE_BYTES 512u
#define COUNT_BYTES 32u
#define RULE_LIMIT_SHIFT 32u
/* a due line's word: the low 40 bits of the call's number above 24 of its looks */
#define DUE_LOOKS_BITS 24u
#define DUE_MOST_LOOKS ((UINT32_C(1) << DUE_LOOKS_BITS) - 1u)
#define DUE_NUMBERS (UINT64_MAX >> DUE_LOOKS_BITS)

static struct watched_calls
	*_Atomic watched; /* written before their count; a signal's handler reads it */
static _Atomic uint32_t watched_count;
/* the limit in looks above the exit status: one word, so that no look has one of a start and one of the next */
static _Atomic uint64_t watch_rule;
static sem_t line_due;
static bool has_semaphore, has_writer, has_watch;

/* A call's texts, read while it was open. */
struct open_call {
	const char *call, *subject;
};

/* False where the owner's call of this number has returned: the texts may be the next one's. */
static bool open_call_read(const struct watched_calls *calls, uint64_t number,
			   struct open_call *own)
{
	own->call = atomic_load_explicit(&calls->call, memory_order_acquire);
	own->subject =
		atomic_load_explicit(&calls->subject, memory_order_acquire);
	return ((atomic_load_explicit(&calls->number, memory_order_relaxed) ^
		 number) &
		DUE_NUMBERS) == 0;
}

/* The owner's line. snprintf into a block of the stack takes no lock and, for texts and whole numbers, no memory. */
static void open_call_write(const struct watched_calls *calls,
			    const struct open_call *own, uint32_t looks)
{
	const char *const work =
		atomic_load_explicit(&calls->work, memory_order_relaxed);
	const uint32_t rows =
		atomic_load_explicit(&calls->work_rows, memory_order_relaxed);
	char line[LINE_BYTES], count[COUNT_BYTES] = "";
	if (rows != 0)
		(void)snprintf(count, sizeof(count), ", %" PRIu32 " rows",
			       rows);
	const int length = snprintf(
		line, sizeof(line),
		"%s: %s%s%s has not returned for %" PRIu32 " s%s%s%s\n",
		calls->owner, own->call == NULL ? "a call" : own->call,
		own->subject == NULL ? "" : " of ",
		own->subject == NULL ? "" : own->subject,
		looks * (uint32_t)LOOK_SECONDS,
		work == NULL ? "" : "; its last work: ",
		work == NULL ? "" : work, work == NULL ? "" : count);
	if (length > 0) {
		const ssize_t written = write(STDERR_FILENO, line,
					      (size_t)length < sizeof(line) ?
						      (size_t)length :
						      sizeof(line) - 1u);
		(void)written; /* nothing is left to say it to */
	}
}

void call_watch_alarm(uint32_t seconds)
{
	const struct sigaction ends = { .sa_handler = SIG_DFL };
	sigset_t alarms;
	(void)sigaction(SIGALRM, &ends, NULL);
	if (sigemptyset(&alarms) == 0 && sigaddset(&alarms, SIGALRM) == 0)
		(void)pthread_sigmask(SIG_UNBLOCK, &alarms, NULL);
	/* one timer a process: an earlier end stands */
	const unsigned left = alarm(seconds);
	if (left != 0 && left < seconds)
		(void)alarm(left);
}

/* over: the owner whose call ends the process, own its texts as it was found open. */
_Noreturn static void process_end(uint32_t count, int exit_status,
				  const struct watched_calls *over,
				  const struct open_call *own)
{
	static const char last[] =
		"a driver call that does not return: the process ends, its cards' work and open sessions with it\n";
	call_watch_alarm(CALL_WATCH_WORDS_SECONDS);
	open_call_write(over, own, over->looks);
	for (uint32_t index = 0; index < count; index++) {
		const struct watched_calls *const calls = &watched[index];
		struct open_call other;
		if (calls != over && calls->looks != 0 &&
		    open_call_read(calls, calls->seen, &other))
			open_call_write(calls, &other, calls->looks);
	}
	const ssize_t written = write(STDERR_FILENO, last, sizeof(last) - 1u);
	(void)written;
	_exit(exit_status);
}

/* The looks in a row, this one included, that found the owner's open call the same. */
static uint32_t owner_look(struct watched_calls *calls)
{
	const uint64_t number =
		atomic_load_explicit(&calls->number, memory_order_acquire);
	const bool is_same = number == calls->seen && (number & 1u) != 0;
	calls->looks = is_same ? calls->looks + 1u : 0u;
	calls->seen = number;
	return calls->looks;
}

/* The lines of a watch that only speaks: this thread may wait for its stderr, the looks do not. */
static void *lines_written(void *argument)
{
	(void)argument;
	const uint32_t count =
		atomic_load_explicit(&watched_count, memory_order_relaxed);
	for (;;) {
		while (sem_wait(&line_due) != 0)
			;
		for (uint32_t index = 0; index < count; index++) {
			struct watched_calls *const calls = &watched[index];
			const uint64_t due = atomic_exchange_explicit(
				&calls->due, 0, memory_order_relaxed);
			struct open_call own;
			if (due != 0 &&
			    open_call_read(calls, due >> DUE_LOOKS_BITS, &own))
				open_call_write(calls, &own,
						(uint32_t)due & DUE_MOST_LOOKS);
		}
	}
	return NULL;
}

static void line_asked(struct watched_calls *calls)
{
	const uint32_t looks = calls->looks < DUE_MOST_LOOKS ? calls->looks :
							       DUE_MOST_LOOKS;
	atomic_store_explicit(&calls->due,
			      calls->seen << DUE_LOOKS_BITS | looks,
			      memory_order_relaxed);
	(void)sem_post(&line_due);
}

static void *calls_watched(void *argument)
{
	(void)argument;
	const uint32_t count =
		atomic_load_explicit(&watched_count, memory_order_relaxed);
	for (;;) {
		const struct timespec pause = { .tv_sec = LOOK_SECONDS };
		(void)clock_nanosleep(CLOCK_MONOTONIC, 0, &pause, NULL);
		const uint64_t rule =
			atomic_load_explicit(&watch_rule, memory_order_relaxed);
		const uint32_t limit = (uint32_t)(rule >> RULE_LIMIT_SHIFT);
		const int exit_status = (int)(rule & UINT8_MAX);
		const struct watched_calls *over = NULL;
		struct open_call own = { 0 };
		for (uint32_t index = 0; index < count; index++) {
			struct watched_calls *const calls = &watched[index];
			const uint32_t looks = owner_look(calls);
			if (exit_status == 0) {
				if (looks != 0 && looks % limit == 0)
					line_asked(calls);
			} else if (over == NULL && looks >= limit &&
				   calls->seen <=
					   atomic_load_explicit(
						   &calls->last,
						   memory_order_relaxed) &&
				   open_call_read(calls, calls->seen, &own)) {
				over = calls;
			}
		}
		/* behind the looks at every owner: the others' open calls are named too */
		if (over != NULL)
			process_end(count, exit_status, over, &own);
	}
	return NULL;
}

void call_watch_last(void)
{
	const uint32_t count =
		atomic_load_explicit(&watched_count, memory_order_acquire);
	for (uint32_t index = 0; index < count; index++) {
		struct watched_calls *const calls = &watched[index];
		uint64_t before = atomic_load_explicit(&calls->last,
						       memory_order_relaxed),
			 number;
		/* two may say so at once, a signal's handler and the end: the later call's number stays */
		do {
			number = atomic_load_explicit(&calls->number,
						      memory_order_relaxed);
		} while ((before == UINT64_MAX || before < number) &&
			 !atomic_compare_exchange_weak_explicit(
				 &calls->last, &before, number,
				 memory_order_relaxed, memory_order_relaxed));
	}
}

/* The threads that are not there yet: without both there is no watch, and a further call starts what failed. */
static bool threads_started(void)
{
	pthread_attr_t attributes;
	pthread_t thread;
	if (pthread_attr_init(&attributes) != 0)
		return false;
	const bool is_detached =
		pthread_attr_setdetachstate(&attributes,
					    PTHREAD_CREATE_DETACHED) == 0;
	has_writer = has_writer ||
		     (is_detached && pthread_create(&thread, &attributes,
						    lines_written, NULL) == 0);
	has_watch = has_watch ||
		    (has_writer && pthread_create(&thread, &attributes,
						  calls_watched, NULL) == 0);
	(void)pthread_attr_destroy(&attributes);
	return has_watch;
}

result_status call_watch_start(struct watched_calls *owners,
			       uint32_t owner_count, uint32_t limit_seconds,
			       int exit_status)
{
	const uint64_t rule = (uint64_t)(limit_seconds / LOOK_SECONDS)
				      << RULE_LIMIT_SHIFT |
			      (uint64_t)(exit_status & UINT8_MAX);
	const uint64_t before =
		atomic_load_explicit(&watch_rule, memory_order_relaxed);
	if (owners == NULL || owner_count == 0 || limit_seconds == 0 ||
	    exit_status < 0 || exit_status > UINT8_MAX ||
	    ((before & UINT8_MAX) != 0 && before != rule))
		return STATUS_INVALID_ARGUMENT;
	if (has_watch && before == rule)
		return STATUS_OK;
	atomic_store_explicit(&watch_rule, rule, memory_order_release);
	/* a call_watch_last since the first start stands */
	if (has_watch)
		return STATUS_OK;
	for (uint32_t index = 0; index < owner_count; index++)
		atomic_store_explicit(&owners[index].last, UINT64_MAX,
				      memory_order_relaxed);
	watched = owners;
	atomic_store_explicit(&watched_count, owner_count,
			      memory_order_release);
	has_semaphore = has_semaphore || sem_init(&line_due, 0, 0) == 0;
	/* no signal cuts a look's second short, and none that means the process is taken here */
	sigset_t every, own;
	if (!has_semaphore || sigfillset(&every) != 0 ||
	    pthread_sigmask(SIG_SETMASK, &every, &own) != 0)
		return STATUS_OUT_OF_MEMORY;
	const bool has_started = threads_started();
	(void)pthread_sigmask(SIG_SETMASK, &own, NULL);
	return has_started ? STATUS_OK : STATUS_OUT_OF_MEMORY;
}
