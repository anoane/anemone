/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_no_model.h: a build that carries no model (make no_models) refuses every command line in one line, so a test
 * of the command line checks that refusal alone there: test_no_model says whether this build carries no model,
 * test_no_model_refused parses a serve command line and holds the parse to its refusal and stderr to exactly that one
 * line, and test_no_model_program_refused runs the program as main.c does (the axes, then run_program) on a serve and
 * on a load command line, each in a child: the wrong-usage status, the refusal once, then the usage. Test support: no
 * part of the engine.
 */
#ifndef TEST_NO_MODEL_H
#define TEST_NO_MODEL_H
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
#include "engine/cli/cli.h"
#include "engine/cli/cli_axes.h"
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

/* One command line through main.c's path in a child, stderr in a file: its status and stderr. */
static inline bool test_no_model_program(char **arguments, int count,
					 int *status_out, char *text,
					 size_t text_bytes)
{
	FILE *const diagnostic = tmpfile();
	if (diagnostic == NULL)
		return false;
	if (fflush(stdout) != 0 || fflush(stderr) != 0) {
		(void)fclose(diagnostic);
		return false;
	}
	const pid_t child = fork();
	if (child == 0) {
		if (dup2(fileno(diagnostic), STDERR_FILENO) != STDERR_FILENO)
			_exit(EXIT_FAILURE);
		struct axis_arguments_record expanded = { 0 };
		const int status = axis_expand(count, arguments, &expanded) ?
					   run_program(expanded.count,
						       expanded.values,
						       &expanded) :
					   PROGRAM_FAILED;
		(void)fflush(stderr);
		_exit(status);
	}
	int status = 0;
	bool passed = child > 0 && waitpid(child, &status, 0) == child &&
		      WIFEXITED(status);
	*status_out = passed ? WEXITSTATUS(status) : -1;
	passed = fseek(diagnostic, 0L, SEEK_SET) == 0 && passed;
	text[fread(text, 1u, text_bytes - 1u, diagnostic)] = '\0';
	(void)fclose(diagnostic);
	return passed;
}

static inline bool test_no_model_program_refused(void)
{
	char word_program[] = "anemone", word_serve[] = "serve",
	     word_load[] = "load", word_tables[] = "tables",
	     word_pack[] = "pack.anemone";
	char *serve[] = { word_program, word_serve, word_tables, word_pack };
	char *load[] = { word_program, word_load, word_pack };
	char **const lines[] = { serve, load };
	const int counts[] = { (int)(sizeof(serve) / sizeof(serve[0])),
			       (int)(sizeof(load) / sizeof(load[0])) };
	char text[TEST_NO_MODEL_STDERR_BYTES] = "";
	bool passed = true;
	for (size_t line = 0; line < sizeof(lines) / sizeof(lines[0]); line++) {
		int status = 0;
		passed = test_no_model_program(lines[line], counts[line],
					       &status, text, sizeof(text)) &&
			 status == PROGRAM_WRONG_USAGE &&
			 strncmp(text, TEST_NO_MODEL_REFUSAL,
				 strlen(TEST_NO_MODEL_REFUSAL)) == 0 &&
			 strstr(text + strlen(TEST_NO_MODEL_REFUSAL),
				"refused:") == NULL &&
			 strstr(text, "usage: anemone") != NULL && passed;
	}
	(void)printf(
		"no model: the program refuses serve and load with the wrong-usage status, the refusal once and "
		"the usage: %s\n",
		passed ? "PASS" : "FAIL");
	return passed;
}
#endif
