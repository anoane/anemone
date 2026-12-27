/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* counted_wait.h on a clock of its own: looks that follow one another count whole, a gap counts for one look, a clock
 * that goes back for nothing, and a shorter look for a waiter that names one. */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "common/counted_wait.h"

#define BEGUN 5000ull
#define SHORT_LOOK 20000ull
#define LOOKS 100000ull
#define TWO_LOOKS (2ull * COUNTED_LOOK_NANOSECONDS)
#define GAP (1000ull * COUNTED_LOOK_NANOSECONDS)

static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

int main(void)
{
	uint64_t now = BEGUN;
	struct counted_wait wait = counted_wait_begun(now);
	expect(counted_wait_look(&wait, now) == 0, "a wait begins at nothing");
	for (uint64_t look = 0; look < LOOKS; look++) {
		now += SHORT_LOOK;
		(void)counted_wait_look(&wait, now);
	}
	expect(wait.waited == LOOKS * SHORT_LOOK,
	       "looks that follow one another count whole");
	now += COUNTED_LOOK_NANOSECONDS;
	expect(counted_wait_look(&wait, now) ==
		       LOOKS * SHORT_LOOK + COUNTED_LOOK_NANOSECONDS,
	       "so does the longest look");
	now += GAP;
	expect(counted_wait_look(&wait, now) == LOOKS * SHORT_LOOK + TWO_LOOKS,
	       "a process that stood still has waited for one look");
	expect(counted_wait_look(&wait, now - SHORT_LOOK) ==
			       LOOKS * SHORT_LOOK + TWO_LOOKS &&
		       counted_wait_look(&wait, now) ==
			       (LOOKS + 1u) * SHORT_LOOK + TWO_LOOKS,
	       "a clock that goes back counts nothing until it goes on");
	wait = counted_wait_begun(now);
	expect(counted_wait_look_within(&wait, now + GAP, SHORT_LOOK) ==
			       SHORT_LOOK &&
		       counted_wait_look_within(&wait, now + GAP + BEGUN,
						SHORT_LOOK) ==
			       SHORT_LOOK + BEGUN,
	       "a waiter that looks more often counts a gap as its own look");
	(void)printf("counted_wait_test: %s\n",
		     failures == 0 ? "passed" : "failed");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
