/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The watch on calls that do not return (call_watch.h), each case in a process of its own, all at once: a call that
 * stays open ends the process with the status asked for and a line that names it; calls that follow one another do not,
 * however long their row; a process stopped for longer than the limit with a call open goes on; behind
 * call_watch_last a call that was open still ends the process and none that begins later, until it is said again; a
 * stderr that takes no line does not hold the end, also where the parent left SIGALRM ignored or blocked and where a
 * start's line still waits for it. */
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "engine/backend/call_watch.h"

#define HUNG_STATUS 41
#define TEST_SECONDS 180u /* the alarm of every process here */
#define OWNERS 3u
#define HUNG_OWNER 1u
#define LATE_OWNER 2u
#define HUNG_LIMIT 2u
#define SHORT_LIMIT 1u
#define STOP_LIMIT \
	8u /* far above the looks of the seconds before and after the stop, on a busy machine too */
#define STOPPED_SECONDS 12.0
#define BEFORE_ITS_END_SECONDS \
	1.2 /* the call stays open for a look after the stop */
#define ROW_SECONDS 6.0
#define CALL_SECONDS 0.1
#define OFF_SECONDS 3.0
#define NAMED_SECONDS \
	5.0 /* two limits of one second, and the look that finds the call first */
#define ROWS 1024u
#define TEXT_BYTES 4096u
#define PIPE_ENDS 2
#define NANOSECONDS_A_SECOND 1e9

static struct watched_calls owners[OWNERS];
static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static double seconds_now(void)
{
	struct timespec now = { 0 };
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec / NANOSECONDS_A_SECOND;
}

static void sleep_for(double seconds)
{
	const time_t whole = (time_t)seconds;
	struct timespec left = { .tv_sec = whole,
				 .tv_nsec = (long)((seconds - (double)whole) *
						   NANOSECONDS_A_SECOND) };
	while (nanosleep(&left, &left) != 0 && errno == EINTR)
		;
}

/* ---- the children: what each does with a watch; one that comes back has lived ---- */

struct test_case {
	void (*run)(int from_parent, int to_parent);
	const char *name;
	bool is_hung; /* the watch ends it */
	bool is_stopped; /* the parent stops it for STOPPED_SECONDS */
	bool is_mute; /* its stderr takes nothing */
	bool is_named; /* it lives, and its call is named */
};

static void watch_start(uint32_t limit_seconds)
{
	if (call_watch_start(owners, OWNERS, limit_seconds, HUNG_STATUS) !=
	    STATUS_OK)
		_exit(EXIT_FAILURE);
}

/* A start's watch: an open call is named at every limit and ends nothing; then the end of the start. */
static void named_call(int from_parent, int to_parent)
{
	(void)from_parent;
	(void)to_parent;
	if (call_watch_start(owners, OWNERS, SHORT_LIMIT, 0) != STATUS_OK)
		_exit(EXIT_FAILURE);
	call_begins(&owners[HUNG_OWNER], "cuMemAlloc", NULL);
	sleep_for(NAMED_SECONDS);
	calls_end(&owners[HUNG_OWNER]);
	watch_start(HUNG_LIMIT);
	/* it stays what it is: the same start changes nothing, another is refused */
	watch_start(HUNG_LIMIT);
	if (call_watch_start(owners, OWNERS, SHORT_LIMIT, 0) !=
		    STATUS_INVALID_ARGUMENT ||
	    call_watch_start(owners, OWNERS, SHORT_LIMIT, HUNG_STATUS) !=
		    STATUS_INVALID_ARGUMENT)
		_exit(EXIT_FAILURE);
	sleep_for(OFF_SECONDS);
}

/* One owner's call stays open; another's calls come and go beside it. */
static void hung_call(int from_parent, int to_parent)
{
	(void)from_parent;
	(void)to_parent;
	watch_start(HUNG_LIMIT);
	call_work_note(&owners[HUNG_OWNER], "a step", ROWS);
	call_begins(&owners[HUNG_OWNER], "cuLaunchKernel", "router_entry");
	for (;;) {
		call_begins(&owners[LATE_OWNER], "cuEventQuery", NULL);
		calls_end(&owners[LATE_OWNER]);
		sleep_for(CALL_SECONDS);
	}
}

/* Two owners' calls hang from one look to the next: the line of each, though the first one's ends the process. */
static void hung_calls(int from_parent, int to_parent)
{
	(void)from_parent;
	(void)to_parent;
	call_begins(&owners[HUNG_OWNER], "cuEventQuery", NULL);
	call_begins(&owners[LATE_OWNER], "cuStreamQuery", NULL);
	watch_start(SHORT_LIMIT);
	for (;;)
		(void)pause();
}

/* The end began before the serving did: a call behind it stays open for longer than the limit. */
static void early_end(int from_parent, int to_parent)
{
	(void)from_parent;
	(void)to_parent;
	if (call_watch_start(owners, OWNERS, HUNG_LIMIT, 0) != STATUS_OK)
		_exit(EXIT_FAILURE);
	call_watch_last();
	watch_start(SHORT_LIMIT);
	call_begins(&owners[HUNG_OWNER], "cuMemFree", NULL);
	sleep_for(OFF_SECONDS);
	calls_end(&owners[HUNG_OWNER]);
}

/* A row of calls three times as long as the limit, with no end between them. */
static void long_row(int from_parent, int to_parent)
{
	(void)from_parent;
	(void)to_parent;
	watch_start(HUNG_LIMIT);
	const double begun = seconds_now();
	while (seconds_now() - begun < ROW_SECONDS) {
		call_begins(&owners[HUNG_OWNER], "cuLaunchKernel", NULL);
		sleep_for(CALL_SECONDS);
	}
}

/* The parent stops this process with its call open, for longer than the limit. */
static void stopped_call(int from_parent, int to_parent)
{
	char byte = 0;
	watch_start(STOP_LIMIT);
	call_begins(&owners[HUNG_OWNER], "cuLaunchKernel", NULL);
	if (write(to_parent, &byte, sizeof(byte)) != 1 ||
	    read(from_parent, &byte, sizeof(byte)) != 1)
		_exit(EXIT_FAILURE);
	calls_end(&owners[HUNG_OWNER]);
	sleep_for(OFF_SECONDS);
}

/* The end begins with a call open that does not return. */
static void open_call(int from_parent, int to_parent)
{
	(void)from_parent;
	(void)to_parent;
	watch_start(HUNG_LIMIT);
	call_begins(&owners[HUNG_OWNER], "cuGraphLaunch", NULL);
	call_watch_last();
	for (;;)
		(void)pause();
}

/* A call that begins behind the end's begin stays open for longer than the limit; then the end begins again. */
static void late_call(int from_parent, int to_parent)
{
	(void)from_parent;
	(void)to_parent;
	watch_start(SHORT_LIMIT);
	call_begins(&owners[HUNG_OWNER], "cuLaunchKernel", NULL);
	calls_end(&owners[HUNG_OWNER]);
	call_watch_last();
	call_begins(&owners[HUNG_OWNER], "cuMemFree", NULL);
	sleep_for(OFF_SECONDS);
	(void)fprintf(stderr, "lived behind the end's begin\n");
	call_watch_last();
	for (;;)
		(void)pause();
}

/* The pipe is full and nobody reads it. The test's own alarm is off: the watch's alone may end this process. */
static void stderr_filled(void)
{
	(void)alarm(0);
	static const char filler[TEXT_BYTES];
	const int flags = fcntl(STDERR_FILENO, F_GETFL);
	if (flags < 0 || fcntl(STDERR_FILENO, F_SETFL, flags | O_NONBLOCK) != 0)
		_exit(EXIT_FAILURE);
	while (write(STDERR_FILENO, filler, sizeof(filler)) > 0)
		;
	while (write(STDERR_FILENO, filler, 1) > 0)
		;
	if (fcntl(STDERR_FILENO, F_SETFL, flags) != 0)
		_exit(EXIT_FAILURE);
}

/* The last words cannot be written. */
static void mute_end(int from_parent, int to_parent)
{
	(void)from_parent;
	(void)to_parent;
	stderr_filled();
	watch_start(SHORT_LIMIT);
	call_begins(&owners[HUNG_OWNER], "cuLaunchKernel", NULL);
	for (;;)
		(void)pause();
}

/* As a parent may leave it to the programs it starts. */
static void mute_end_ignored(int from_parent, int to_parent)
{
	const struct sigaction ignored = { .sa_handler = SIG_IGN };
	if (sigaction(SIGALRM, &ignored, NULL) != 0)
		_exit(EXIT_FAILURE);
	mute_end(from_parent, to_parent);
}

static void mute_end_blocked(int from_parent, int to_parent)
{
	sigset_t alarms;
	if (sigemptyset(&alarms) != 0 || sigaddset(&alarms, SIGALRM) != 0 ||
	    sigprocmask(SIG_BLOCK, &alarms, NULL) != 0)
		_exit(EXIT_FAILURE);
	mute_end(from_parent, to_parent);
}

/* A start's line waits for its stderr for good; the server's watch looks on and ends the process. */
static void mute_line(int from_parent, int to_parent)
{
	(void)from_parent;
	(void)to_parent;
	stderr_filled();
	if (call_watch_start(owners, OWNERS, SHORT_LIMIT, 0) != STATUS_OK)
		_exit(EXIT_FAILURE);
	call_begins(&owners[HUNG_OWNER], "cuMemAlloc", NULL);
	sleep_for(OFF_SECONDS);
	calls_end(&owners[HUNG_OWNER]);
	watch_start(SHORT_LIMIT);
	call_begins(&owners[HUNG_OWNER], "cuLaunchKernel", NULL);
	for (;;)
		(void)pause();
}

static const struct test_case cases[] = {
	{ .run = hung_call, .name = "a call that stays open", .is_hung = true },
	{ .run = named_call,
	  .name = "a call that a start's watch names",
	  .is_named = true },
	{ .run = hung_calls,
	  .name = "two calls that stay open",
	  .is_hung = true },
	{ .run = early_end, .name = "an end before the serving" },
	{ .run = long_row, .name = "a long row of calls" },
	{ .run = stopped_call, .name = "a stopped process", .is_stopped = true },
	{ .run = open_call,
	  .name = "a call open as the end begins",
	  .is_hung = true },
	{ .run = late_call,
	  .name = "a call behind the end's begin",
	  .is_hung = true },
	{ .run = mute_end,
	  .name = "a stderr that is full",
	  .is_hung = true,
	  .is_mute = true },
	{ .run = mute_end_ignored,
	  .name = "a stderr that is full, SIGALRM ignored",
	  .is_hung = true,
	  .is_mute = true },
	{ .run = mute_end_blocked,
	  .name = "a stderr that is full, SIGALRM blocked",
	  .is_hung = true,
	  .is_mute = true },
	{ .run = mute_line,
	  .name = "a start's line that waits for a full stderr",
	  .is_hung = true,
	  .is_mute = true }
};
#define CASES (sizeof(cases) / sizeof(cases[0]))

struct child {
	pid_t process;
	int words, to_child, from_child;
};

static struct child child_start(const struct test_case *test)
{
	int words[PIPE_ENDS], down[PIPE_ENDS], up[PIPE_ENDS];
	struct child child = { .process = -1 };
	if (pipe2(words, O_CLOEXEC) != 0 || pipe2(down, O_CLOEXEC) != 0 ||
	    pipe2(up, O_CLOEXEC) != 0) {
		expect(false, "a child's pipes");
		return child;
	}
	child.process = fork();
	if (child.process == 0) {
		(void)alarm(TEST_SECONDS);
		if (dup2(words[1], STDERR_FILENO) < 0)
			_exit(EXIT_FAILURE);
		for (uint32_t index = 0; index < OWNERS; index++)
			(void)snprintf(owners[index].owner,
				       sizeof(owners[index].owner), "card %u",
				       (unsigned)index);
		test->run(down[0], up[1]);
		_exit(EXIT_SUCCESS);
	}
	(void)close(words[1]);
	(void)close(down[0]);
	(void)close(up[1]);
	child.words = words[0];
	child.to_child = down[1];
	child.from_child = up[0];
	return child;
}

/* Stops the child once its call is open, for longer than its limit, and lets the call end a moment after. */
static void child_stopped(const struct child *child)
{
	char byte = 0;
	int status = 0;
	expect(read(child->from_child, &byte, sizeof(byte)) == 1,
	       "the child has a call open");
	expect(kill(child->process, SIGSTOP) == 0 &&
		       waitpid(child->process, &status, WUNTRACED) ==
			       child->process &&
		       WIFSTOPPED(status),
	       "the child is stopped");
	sleep_for(STOPPED_SECONDS);
	expect(kill(child->process, SIGCONT) == 0, "the child goes on");
	sleep_for(BEFORE_ITS_END_SECONDS);
	expect(write(child->to_child, &byte, sizeof(byte)) == 1,
	       "the child's call may end");
}

static void child_ended(const struct test_case *test, const struct child *child)
{
	if (child->process <= 0) {
		expect(false, "a child starts");
		return;
	}
	char words[TEXT_BYTES] = "";
	size_t used = 0;
	int status = 0;
	const bool is_ended = child->process > 0 &&
			      waitpid(child->process, &status, 0) ==
				      child->process;
	ssize_t count = 0;
	while (!test->is_mute && used < sizeof(words) - 1u &&
	       (count = read(child->words, words + used,
			     sizeof(words) - 1u - used)) > 0)
		used += (size_t)count;
	words[used] = '\0';
	(void)printf("call_watch_test: %s: exit %d, signal %d\n%s", test->name,
		     WIFEXITED(status) ? WEXITSTATUS(status) : -1,
		     WIFSIGNALED(status) ? WTERMSIG(status) : 0, words);
	const bool is_right =
		test->is_mute ?
			WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM :
			WIFEXITED(status) &&
				WEXITSTATUS(status) == (test->is_hung ?
								HUNG_STATUS :
								EXIT_SUCCESS);
	expect(is_ended && is_right, test->name);
	if (test->run == hung_call) {
		expect(strstr(words,
			      "card 1: cuLaunchKernel of router_entry has not returned for 2 s;"
			      " its last work: a step, 1024 rows\n") != NULL,
		       "the last words name the card, the call, the kernel, the seconds and the step");
		expect(strstr(words, "card 0") == NULL &&
			       strstr(words, "card 2") == NULL,
		       "they name no card whose calls return");
	}
	if (test->run == hung_calls)
		expect(strstr(words,
			      "card 1: cuEventQuery has not returned for 1 s\n"
			      "card 2: cuStreamQuery has not returned for 1 s\n") !=
			       NULL,
		       "each card whose call stays open has its line");
	if (test->run == open_call)
		expect(strstr(words,
			      "card 1: cuGraphLaunch has not returned for 2 s\n") !=
			       NULL,
		       "a call that is open as the end begins is still counted");
	if (test->run == late_call)
		expect(strstr(words,
			      "lived behind the end's begin\ncard 1: cuMemFree has not returned for ") !=
			       NULL,
		       "a later one ends the process only once the end begins again");
	if (test->is_named)
		expect(strstr(words,
			      "card 1: cuMemAlloc has not returned for 1 s\n"
			      "card 1: cuMemAlloc has not returned for 2 s\n") !=
				       NULL &&
			       strstr(words, "the process ends") == NULL,
		       "a start's watch names the call at every limit and ends nothing");
	if (!test->is_hung && !test->is_named)
		expect(used == 0, "a process that lives says nothing");
	(void)close(child->words);
	(void)close(child->to_child);
	(void)close(child->from_child);
}

int main(void)
{
	struct child children[CASES];
	(void)alarm(TEST_SECONDS);
	expect(call_watch_start(NULL, OWNERS, SHORT_LIMIT, HUNG_STATUS) ==
			       STATUS_INVALID_ARGUMENT &&
		       call_watch_start(owners, 0, SHORT_LIMIT, HUNG_STATUS) ==
			       STATUS_INVALID_ARGUMENT &&
		       call_watch_start(owners, OWNERS, 0, HUNG_STATUS) ==
			       STATUS_INVALID_ARGUMENT &&
		       call_watch_start(owners, OWNERS, SHORT_LIMIT,
					UINT8_MAX + 1) ==
			       STATUS_INVALID_ARGUMENT,
	       "a watch without owners or a limit, or with no exit status, is refused");
	for (size_t index = 0; index < CASES; index++)
		children[index] = child_start(&cases[index]);
	for (size_t index = 0; index < CASES; index++) {
		if (cases[index].is_stopped && children[index].process > 0)
			child_stopped(&children[index]);
	}
	for (size_t index = 0; index < CASES; index++)
		child_ended(&cases[index], &children[index]);
	(void)printf("call_watch_test: %s\n",
		     failures == 0 ? "passed" : "failed");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
