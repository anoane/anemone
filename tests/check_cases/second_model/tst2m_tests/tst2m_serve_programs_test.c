/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The stub second model's serve programs (make second_model): serve_programs_choose, as a TP split's serve lists them
 * (tensor), after a stub serve's parse, holds no tail program and no program of 0 rows, its exact plan having no tail
 * program. Built only beside the stub (MODEL_TEST_DIRECTORY_tst2m). */
#include <stdint.h>
#include <stdio.h>

#include "engine/cli/cli.h"
#include "engine/cli/cli_state.h"

int main(void)
{
	char program[] = "anemone", command[] = "serve",
	     model[] = "--model=tst2m", tables[] = "tables",
	     pack_file[] = "pack.anemone";
	char *arguments[] = { program, command, model, tables, pack_file };
	if (!parse_arguments((int)(sizeof(arguments) / sizeof(arguments[0])),
			     arguments)) {
		(void)fprintf(
			stderr,
			"tst2m_serve_programs_test: the stub's serve did not parse\n");
		return 1;
	}
	static struct serve_programs chosen;
	serve_programs_choose(true, &chosen);
	uint32_t wrong = 0;
	for (uint32_t index = 0; index < chosen.count; index++) {
		const struct serve_program *const listed =
			&chosen.programs[index];
		if (listed->rule != SERVE_TAIL && listed->rows != 0)
			continue;
		(void)fprintf(
			stderr,
			"tst2m_serve_programs_test: program %u: rule %d, %u rows\n",
			index, (int)listed->rule, listed->rows);
		wrong++;
	}
	(void)printf(
		"tst2m_serve_programs_test: %u programs, %u a tail or of 0 rows\n",
		chosen.count, wrong);
	return wrong == 0 ? 0 : 1;
}
