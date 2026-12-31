/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* main.c: the program's entry: the start check (common/processor.h), then the program (engine/cli/cli_main.c). It is
 * compiled for every x86-64 processor, so that a processor without the build's instruction sets reads why the program
 * does not start, and does not end at the first instruction it lacks. */
#include <stdio.h>

#include "common/processor.h"
#include "engine/cli/cli.h"

#define MISSING_TEXT_BYTES 512u

int main(int argument_count, char **arguments)
{
	struct processor_set sets[PROCESSOR_SET_COUNT];
	char missing[MISSING_TEXT_BYTES];
	processor_sets_read(sets);
	if (processor_missing_write(missing, sizeof(missing), sets,
				    PROCESSOR_SET_COUNT) != 0) {
		(void)fprintf(
			stderr,
			"anemone: built for %s; this processor, or its virtual machine, lacks: %s\n"
			"Build it for this machine: make HOST_ARCHITECTURE=native release, or with "
			"HOST_ARCHITECTURE=x86-64-v3\nfor one with AVX2, FMA and BMI2 but no AVX-512 (BUILD.md)\n",
			processor_build_name, missing);
		return PROGRAM_FAILED;
	}
	return program_main(argument_count, arguments);
}
