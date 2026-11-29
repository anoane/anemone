/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_test_geometry_test: the numbers the engine's tests stand for (tests/support/test_geometry.h) are DeepSeek V4.1
 * Flash's, so that no generic test's case drifts from the model it stands for.
 *
 *   - Every TEST_MODEL_<name> equals ds41f_geometry.h's DS41F_<name>; TEST_HIDDEN_WIDTH is DS41F_HIDDEN and
 *     TEST_DRAFT_FEATURES_WIDTH is DS41F_DRAFT_FEATURES.
 * A failure is one line on the standard output: the name, and the two values.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "support/test_geometry.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
/* a number of the tests and the model's of the same name */
#define SAME_NAME(name) { #name, TEST_MODEL_##name, DS41F_##name }

struct named_number {
	const char *name;
	uint64_t test, model;
};

int main(void)
{
	static const struct named_number numbers[] = {
		SAME_NAME(DRAFT_BLOCK),
		SAME_NAME(WINDOW),
		SAME_NAME(RING_SLOTS),
		SAME_NAME(POOLED_RATIO),
		SAME_NAME(CONTEXT_WITHOUT_CANDIDATES),
		SAME_NAME(VOCABULARY_VALUE),
		SAME_NAME(EXPERTS_PER_ROW),
		SAME_NAME(ENGRAM_ROWS_PER_TOKEN),
		SAME_NAME(ENGRAM_LAYERS),
		SAME_NAME(STATE_ROW_BYTES),
		SAME_NAME(STREAMS_ROW_BYTES),
		SAME_NAME(SITE_ROW_BYTES),
		{ "HIDDEN_WIDTH: HIDDEN", TEST_HIDDEN_WIDTH, DS41F_HIDDEN },
		{ "DRAFT_FEATURES_WIDTH: DRAFT_FEATURES",
		  TEST_DRAFT_FEATURES_WIDTH, DS41F_DRAFT_FEATURES }
	};
	int failures = 0;
	for (size_t index = 0; index < COUNT_OF(numbers); index++) {
		if (numbers[index].test != numbers[index].model) {
			(void)printf(
				"FAILED: %s: the tests' %llu, the model's %llu\n",
				numbers[index].name,
				(unsigned long long)numbers[index].test,
				(unsigned long long)numbers[index].model);
			failures++;
		}
	}
	if (failures != 0) {
		(void)printf("ds41f_test_geometry_test FAILED: %d failures\n",
			     failures);
		return EXIT_FAILURE;
	}
	(void)printf("ds41f_test_geometry_test passed: %zu numbers\n",
		     COUNT_OF(numbers));
	return EXIT_SUCCESS;
}
