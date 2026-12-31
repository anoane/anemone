/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* main.c: the program's entry (cli_run.c runs the command): the help topics, then the axes expanded into the
 * arguments run_program reads. */
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "engine/cli/cli_axes.h"
#include "engine/cli/cli.h"

/* Whether the processor has the instructions this build was made for (HOST_ARCHITECTURE): without them the program
 * would end at some instruction, with no word of the reason. */
static bool processor_fits(void)
{
#if defined(__AVX512F__)
	bool fits = __builtin_cpu_supports("avx512f") &&
		    __builtin_cpu_supports("avx512bw") &&
		    __builtin_cpu_supports("avx512dq") &&
		    __builtin_cpu_supports("avx512vl");
#if defined(__AVX512VBMI__)
	fits = fits && __builtin_cpu_supports("avx512vbmi");
#endif
	return fits;
#elif defined(__AVX2__)
	return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
	return true;
#endif
}

/* Keep expanded storage alive through shutdown: text options may refer to its bytes. */
int main(int argument_count, char **arguments)
{
	if (!processor_fits()) {
		(void)fputs(
			"anemone: this build uses instructions that this processor does not have; build with another\n"
			"HOST_ARCHITECTURE, e.g. make clean, then make HOST_ARCHITECTURE=x86-64-v3 (BUILD.md)\n",
			stderr);
		return PROGRAM_FAILED;
	}
	if (argument_count > 1 && strcmp(arguments[1], "help") == 0)
		return help_command(argument_count, arguments);
	struct axis_arguments_record expanded = { 0 };
	if (!axis_expand(argument_count, arguments, &expanded)) {
		axis_arguments_free(&expanded);
		(void)fputs("axes: invalid selection; see anemone help axes\n",
			    stderr);
		return PROGRAM_WRONG_USAGE;
	}
	batch_oracle_start(argument_count, arguments, &expanded);
	const int status =
		run_program(expanded.count, expanded.values, &expanded);
	axis_arguments_free(&expanded);
	return status;
}
