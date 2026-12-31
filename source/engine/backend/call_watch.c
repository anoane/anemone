/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* call_watch.c: the watch's thread and its last words (call_watch.h). */
#include "call_watch.h"

#include <inttypes.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

#define LOOK_SECONDS 1
#define LINE_BYTES 512u
#define COUNT_BYTES 32u

static struct watched_calls *watched; /* written before their count */
static _Atomic uint32_t watched_count;
static _Atomic int ended_status;
static _Atomic uint32_t limit_looks;
static bool is_started;

/* One owner's line. snprintf into a block of the stack takes no lock and, for texts and whole numbers, no memory. */
static void open_call_write(const struct watched_calls *calls)
{
	const char *const call =
		atomic_load_explicit(&calls->call, memory_order_relaxed);
	const char *const subject =
		atomic_load_explicit(&calls->subject, memory_order_relaxed);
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
		calls->owner, call == NULL ? "a call" : call,
		subject == NULL ? "" : " of ", subject == NULL ? "" : subject,
		calls->looks, work == NULL ? "" : "; its last work: ",
		work == NULL ? "" : work, work == NULL ? "" : count);
	if (length > 0) {
		const ssize_t written = write(STDERR_FILENO, line,
					      (size_t)length < sizeof(line) ?
						      (size_t)length :
						      sizeof(line) - 1u);
		(void)written; /* nothing is left to say it to */
	}
}

_Noreturn static void process_end(void)
{
	static const char last[] =
		"a driver call that does not return: the process ends, its cards' work and open sessions with it\n";
	(void)alarm(CALL_WATCH_WORDS_SECONDS);
	const uint32_t count =
		atomic_load_explicit(&watched_count, memory_order_relaxed);
	for (uint32_t index = 0; index < count; index++) {
		if (watched[index].looks != 0)
			open_call_write(&watched[index]);
	}
	const ssize_t written = write(STDERR_FILENO, last, sizeof(last) - 1u);
	(void)written;
	_exit(atomic_load_explicit(&ended_status, memory_order_relaxed));
}

/* The looks in a row, this one included, that found the owner's open call the same. */
static uint32_t owner_look(struct watched_calls *calls)
{
	const uint64_t begun =
		atomic_load_explicit(&calls->begun, memory_order_acquire);
	const bool is_same = begun == calls->seen &&
			     atomic_load_explicit(&calls->call,
						  memory_order_relaxed) != NULL;
	calls->looks = is_same ? calls->looks + 1u : 0u;
	calls->seen = begun;
	return calls->looks;
}

static void *calls_watched(void *argument)
{
	(void)argument;
	const uint32_t count =
		atomic_load_explicit(&watched_count, memory_order_relaxed);
	for (;;) {
		const struct timespec pause = { .tv_sec = LOOK_SECONDS };
		(void)clock_nanosleep(CLOCK_MONOTONIC, 0, &pause, NULL);
		const uint32_t limit = atomic_load_explicit(
			&limit_looks, memory_order_relaxed);
		const bool only_speaks =
			atomic_load_explicit(&ended_status,
					     memory_order_relaxed) == 0;
		bool is_over = false;
		for (uint32_t index = 0; index < count; index++) {
			const uint32_t looks = owner_look(&watched[index]);
			if (only_speaks && looks != 0 && looks % limit == 0)
				open_call_write(&watched[index]);
			is_over = is_over ||
				  (!only_speaks && looks >= limit &&
				   watched[index].seen <=
					   atomic_load_explicit(
						   &watched[index].last,
						   memory_order_relaxed));
		}
		if (is_over)
			process_end();
	}
	return NULL;
}

void call_watch_last(void)
{
	const uint32_t count =
		atomic_load_explicit(&watched_count, memory_order_acquire);
	for (uint32_t index = 0; index < count; index++)
		atomic_store_explicit(
			&watched[index].last,
			atomic_load_explicit(&watched[index].begun,
					     memory_order_relaxed),
			memory_order_relaxed);
}

result_status call_watch_start(struct watched_calls *owners,
			       uint32_t owner_count, uint32_t limit_seconds,
			       int exit_status)
{
	if (owners == NULL || owner_count == 0 || limit_seconds == 0)
		return STATUS_INVALID_ARGUMENT;
	atomic_store_explicit(&ended_status, exit_status, memory_order_relaxed);
	atomic_store_explicit(&limit_looks, limit_seconds / LOOK_SECONDS,
			      memory_order_relaxed);
	for (uint32_t index = 0; index < owner_count; index++)
		atomic_store_explicit(&owners[index].last, UINT64_MAX,
				      memory_order_relaxed);
	if (is_started)
		return STATUS_OK;
	watched = owners;
	atomic_store_explicit(&watched_count, owner_count,
			      memory_order_release);
	/* no signal cuts a look's second short, and none that means the process is taken here */
	sigset_t every, before;
	pthread_attr_t attributes;
	if (sigfillset(&every) != 0 || pthread_attr_init(&attributes) != 0)
		return STATUS_OUT_OF_MEMORY;
	pthread_t thread;
	if (pthread_sigmask(SIG_SETMASK, &every, &before) == 0) {
		is_started = pthread_attr_setdetachstate(
				     &attributes, PTHREAD_CREATE_DETACHED) ==
				     0 &&
			     pthread_create(&thread, &attributes, calls_watched,
					    NULL) == 0;
		(void)pthread_sigmask(SIG_SETMASK, &before, NULL);
	}
	(void)pthread_attr_destroy(&attributes);
	return is_started ? STATUS_OK : STATUS_OUT_OF_MEMORY;
}
