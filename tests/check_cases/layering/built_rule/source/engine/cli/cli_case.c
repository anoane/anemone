/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* layering_lint.py --built's case: a symbol of engine/cli, in a generic object that takes calloc from the C library
 * (the model's test has one of its own: no finding), realloc, which the model's test support defines for every program
 * that links it, and a function that only the model's test has (L3, both refused) */
#include <stdlib.h>

int cli_case_value(void);
int omega_case_test_bytes(void);

int cli_case_value(void)
{
	void *const block =
		realloc(calloc(1, 1), (size_t)omega_case_test_bytes());
	const int held = block != NULL;
	free(block);
	return held;
}
