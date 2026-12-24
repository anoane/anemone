/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* layering_lint.py --built's case: a model's test support, which is linked into every test program, that defines a name
 * of the C library */
#include <stddef.h>

void *realloc(void *memory, size_t bytes)
{
	(void)bytes;
	return memory;
}
