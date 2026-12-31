/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* processor.c: the processor's instruction sets beside the build's (processor.h). Compiled for every x86-64
 * processor: it calls nothing of this program. */
#include "processor.h"

#include <string.h>

#define MACRO_IS_SET "1"

void processor_sets_read(struct processor_set sets[static PROCESSOR_SET_COUNT])
{
#define PRESENT_SET(macro, name) \
	{ name, false, __builtin_cpu_supports(name) != 0 },
	const struct processor_set present[PROCESSOR_SET_COUNT] = {
		PROCESSOR_SETS(PRESENT_SET)
	};
#undef PRESENT_SET
	for (size_t index = 0; index < PROCESSOR_SET_COUNT; index++) {
		sets[index] = present[index];
		sets[index].is_needed = strcmp(processor_build_macros[index],
					       MACRO_IS_SET) == 0;
	}
}

uint32_t processor_missing_write(char *output, size_t capacity,
				 const struct processor_set *sets, size_t count)
{
	uint32_t missing = 0;
	size_t used = 0;
	for (size_t index = 0; index < count; index++) {
		if (!sets[index].is_needed || sets[index].is_present)
			continue;
		if (missing++ != 0 && used + 1u < capacity)
			output[used++] = ' ';
		for (const char *next = sets[index].name;
		     *next != '\0' && used + 1u < capacity; next++)
			output[used++] = *next;
	}
	output[used] = '\0';
	return missing;
}
