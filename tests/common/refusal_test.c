/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* refusal.h: the last reason stands, its place goes in front of it, a long one is cut, and clear leaves nothing. */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/refusal.h"

#define LONG_WIDTH (2 * REFUSAL_CAPACITY)
#define WANTED 34560
#define GIVEN 16384
#define CARD 3

static int failures;

static void expect(const char *text, const char *what)
{
	if (strcmp(refusal_text(), text) != 0) {
		(void)fprintf(stderr, "FAILED: %s: \"%s\"\n", what,
			      refusal_text());
		failures++;
	}
}

int main(void)
{
	expect("", "a thread begins with nothing");
	refusal_place("card %d", CARD);
	expect("card 3", "a place alone");
	refusal_note("holds %d bytes of %d", GIVEN, WANTED);
	expect("holds 16384 bytes of 34560", "the last reason stands");
	refusal_place("layer %d", 0);
	refusal_place("a thin program");
	expect("a thin program: layer 0: holds 16384 bytes of 34560",
	       "each place goes in front");
	refusal_note("again, %s", refusal_text());
	expect("again, a thin program: layer 0: holds 16384 bytes of 34560",
	       "the kept text may be a value");
	refusal_note("%*d", LONG_WIDTH, 1);
	refusal_place("card %d", 1);
	if (strlen(refusal_text()) != REFUSAL_CAPACITY - 1u ||
	    strncmp(refusal_text(), "card 1: ", strlen("card 1: ")) != 0) {
		(void)fprintf(stderr, "FAILED: a long text is cut\n");
		failures++;
	}
	refusal_clear();
	expect("", "clear leaves nothing");
	(void)fprintf(stderr, "refusal_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
