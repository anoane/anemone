/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_no_model.h: a build that carries no model (make no_models) refuses every command line in one line, so a test
 * of the command line checks that refusal alone there (P8b.2d): test_no_model says whether this build carries no
 * model, and test_no_model_refused parses a serve command line and holds the parse to its refusal and stderr to
 * exactly that one line. Test support: no part of the engine.
 */
#ifndef TEST_NO_MODEL_H
#define TEST_NO_MODEL_H
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "engine/cli/cli.h"
#include "models/model_registry.h"

#define TEST_NO_MODEL_REFUSAL "refused: --model: this build carries no model\n"
#define TEST_NO_MODEL_STDERR_BYTES 4096u

static inline bool test_no_model(void)
{
	return model_registry_default() == NULL;
}

static inline bool test_no_model_refused(void)
{
	char word_program[] = "anemone", word_command[] = "serve",
	     word_tables[] = "tables", word_pack[] = "pack.anemone";
	char *arguments[] = { word_program, word_command, word_tables,
			      word_pack };
	FILE *const diagnostic = tmpfile();
	const int saved = dup(STDERR_FILENO);
	bool passed = diagnostic != NULL && saved >= 0 && fflush(stderr) == 0 &&
		      dup2(fileno(diagnostic), STDERR_FILENO) == STDERR_FILENO;
	const int count = (int)(sizeof(arguments) / sizeof(arguments[0]));
	passed = passed && !parse_arguments(count, arguments);
	(void)fflush(stderr);
	passed = saved >= 0 && dup2(saved, STDERR_FILENO) == STDERR_FILENO &&
		 passed;
	char text[TEST_NO_MODEL_STDERR_BYTES] = "";
	if (diagnostic != NULL) {
		passed = fseek(diagnostic, 0L, SEEK_SET) == 0 && passed;
		text[fread(text, 1u, sizeof(text) - 1u, diagnostic)] = '\0';
		(void)fclose(diagnostic);
	}
	if (saved >= 0)
		(void)close(saved);
	passed = passed && strcmp(text, TEST_NO_MODEL_REFUSAL) == 0;
	(void)printf("no model: the command line refused in its one line: %s\n",
		     passed ? "PASS" : "FAIL");
	return passed;
}
#endif
