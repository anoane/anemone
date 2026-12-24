/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* layering_lint.py --built's case: the model's test, which drives the engine and may use engine/cli's symbol, with a
 * calloc of its own program and a function of its own */
#include <stddef.h>

int cli_case_value(void);
int omega_case_test_bytes(void);

static char block[1];

void *calloc(size_t count, size_t bytes)
{
	return count * bytes > sizeof(block) ? NULL : block;
}

int omega_case_test_bytes(void)
{
	return (int)sizeof(block);
}

int main(void)
{
	return cli_case_value() - 1;
}
