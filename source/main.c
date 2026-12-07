/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* main.c: the program's entry (cli_run.c runs the command): the help topics, then the axes expanded into the
 * arguments run_program reads. */
#include <stdio.h>
#include <string.h>

#include "engine/cli/cli_axes.h"
#include "engine/cli/cli.h"

/* Keep expanded storage alive through shutdown: text options may refer to its bytes. */
int main(int argument_count, char **arguments)
{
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
