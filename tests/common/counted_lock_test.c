/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* counted_lock.h: a free mutex, one that is not given back within the limit, and one whose holder and waiter are
 * stopped together for longer than the limit, which the waiter still gets. */
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "common/counted_lock.h"

#define SHORT_LIMIT 50000000ull
#define LONG_LIMIT 2000000000ull
#define STOPPED_SECONDS 4
#define MOMENT_NANOSECONDS 100000000l
#define TEST_SECONDS 60u

static int failures;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static _Atomic bool is_held;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* Holds the mutex until a moment behind the process's stop. */
static void *stopped_holder(void *unused)
{
	const struct timespec moment = { 0, MOMENT_NANOSECONDS };
	(void)unused;
	(void)pthread_mutex_lock(&mutex);
	atomic_store(&is_held, true);
	(void)nanosleep(&moment, NULL);
	(void)raise(SIGSTOP);
	(void)nanosleep(&moment, NULL);
	(void)pthread_mutex_unlock(&mutex);
	return NULL;
}

static void stopped_wait(void)
{
	const struct timespec moment = { 0, MOMENT_NANOSECONDS };
	pthread_t holder;
	const bool has_holder =
		pthread_create(&holder, NULL, stopped_holder, NULL) == 0;
	expect(has_holder, "a holder");
	while (has_holder && !atomic_load(&is_held))
		(void)nanosleep(&moment, NULL);
	const bool is_locked = counted_lock(&mutex, LONG_LIMIT);
	expect(is_locked,
	       "a waiter that stood still beside the holder gets it");
	if (is_locked)
		(void)pthread_mutex_unlock(&mutex);
	if (has_holder)
		(void)pthread_join(holder, NULL);
}

static void test_stopped_process(void)
{
	const struct timespec stop = { STOPPED_SECONDS, 0 };
	int status = 0;
	const pid_t child = fork();
	if (child == 0) {
		(void)alarm(TEST_SECONDS);
		stopped_wait();
		_exit(failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
	}
	expect(child > 0 && waitpid(child, &status, WUNTRACED) == child &&
		       WIFSTOPPED(status),
	       "the process stops while one of its threads waits");
	(void)nanosleep(&stop, NULL);
	expect(child > 0 && kill(child, SIGCONT) == 0 &&
		       waitpid(child, &status, 0) == child &&
		       WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS,
	       "and goes on where it was");
}

/* The mutex is this thread's: another one's wait runs out. */
static void *refused_waiter(void *unused)
{
	(void)unused;
	expect(!counted_lock(&mutex, SHORT_LIMIT),
	       "a mutex that is not given back within the limit is refused");
	return NULL;
}

int main(void)
{
	(void)alarm(TEST_SECONDS);
	test_stopped_process();
	expect(counted_lock(&mutex, SHORT_LIMIT), "a free mutex is locked");
	pthread_t waiter;
	const bool has_waiter =
		pthread_create(&waiter, NULL, refused_waiter, NULL) == 0;
	expect(has_waiter && pthread_join(waiter, NULL) == 0, "a waiter");
	(void)pthread_mutex_unlock(&mutex);
	(void)printf("counted_lock_test: %s\n",
		     failures == 0 ? "passed" : "failed");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
