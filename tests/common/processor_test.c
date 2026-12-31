/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* processor_test.c: the start check's answer for sets given by hand (none missing, one, all, a text cut short), then
 * the build's sets on the processor that runs this test. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/processor.h"

#define TEXT_BYTES 512u
#define SHORT_BYTES 8u
#define BUILT "1"
#define TWO_MISSING 2u

static int failures;

static void expect(bool condition, const char *label)
{
	if (!condition) {
		(void)printf("FAILED: %s\n", label);
		failures++;
	}
}

static void missing_sets(void)
{
	static const struct processor_set all_there[] = {
		{ "sse3", true, true },
		{ "avx2", false, true },
		{ "avx512f", false, false }
	};
	static const struct processor_set lacking[] = { { "sse3", true, true },
							{ "avx2", true, false },
							{ "sha", false, false },
							{ "avx512f", true,
							  false } };
	char text[TEXT_BYTES], cut[SHORT_BYTES], none[1] = { 'x' };
	expect(processor_missing_write(text, sizeof(text), all_there,
				       sizeof(all_there) /
					       sizeof(all_there[0])) == 0 &&
		       text[0] == '\0',
	       "a set that is not needed is not missed");
	expect(processor_missing_write(text, sizeof(text), lacking,
				       sizeof(lacking) / sizeof(lacking[0])) ==
			       TWO_MISSING &&
		       strcmp(text, "avx2 avx512f") == 0,
	       "the missing sets are named, in order, and no other");
	expect(processor_missing_write(cut, sizeof(cut), lacking,
				       sizeof(lacking) / sizeof(lacking[0])) ==
			       TWO_MISSING &&
		       strcmp(cut, "avx2 av") == 0,
	       "a text cut at its capacity is ended, and the count is whole");
	expect(processor_missing_write(none, sizeof(none), lacking,
				       sizeof(lacking) / sizeof(lacking[0])) ==
			       TWO_MISSING &&
		       none[0] == '\0',
	       "a capacity of one byte holds the end alone");
}

static void this_build(void)
{
	static const struct {
		const char *name;
		bool is_built;
	} known[] = {
#if defined(__AVX2__)
		{ "avx2", true },
#else
		{ "avx2", false },
#endif
#if defined(__AVX512VBMI__)
		{ "avx512vbmi", true },
#else
		{ "avx512vbmi", false },
#endif
	};
	struct processor_set sets[PROCESSOR_SET_COUNT];
	char text[TEXT_BYTES];
	processor_sets_read(sets);
	for (size_t row = 0; row < sizeof(known) / sizeof(known[0]); row++) {
		bool is_found = false;
		for (size_t index = 0; index < PROCESSOR_SET_COUNT; index++)
			is_found = is_found || (strcmp(sets[index].name,
						       known[row].name) == 0 &&
						sets[index].is_needed ==
							known[row].is_built);
		expect(is_found,
		       "a set is needed when this build's compiler had it");
	}
	for (size_t index = 0; index < PROCESSOR_SET_COUNT; index++)
		expect(strcmp(processor_build_macros[index], BUILT) == 0 ||
			       strncmp(processor_build_macros[index], "__",
				       strlen("__")) == 0,
		       "a macro is 1 or its own name");
	expect(processor_missing_write(text, sizeof(text), sets,
				       PROCESSOR_SET_COUNT) == 0,
	       "the processor that runs this build has its sets");
	expect(strstr(processor_build_name, ", GCC ") != NULL &&
		       strstr(processor_build_name, "unnamed") == NULL,
	       "the build names its processor and its compiler");
}

int main(void)
{
	missing_sets();
	this_build();
	(void)printf("processor: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
