/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "cli_axes.h"

#include <string.h>

#include "cli_policy.h"
#include "models/model_options.h"
#include "models/model_registry.h"
#include "cli.h" /* after the other headers (its contract) */
#include "engine/cli/cli_knobs.inc"

/* The rows of one owner's table whose names (without --) start with prefix, printed; true when any is */
static bool knob_rows(const struct knob_help *knobs, size_t count,
		      const char *prefix, FILE *stream)
{
	const size_t bytes = strlen(prefix);
	bool found = false;
	for (size_t index = 0; index < count; index++) {
		const char *name = knobs[index].name;
		if (strncmp(name, "--", strlen("--")) == 0)
			name += strlen("--");
		if (strncmp(name, prefix, bytes) != 0)
			continue;
		found = true;
		(void)fprintf(stream, "\n%s\n%s", knobs[index].name,
			      knobs[index].detail);
	}
	return found;
}

int help_knobs(const char *prefix, FILE *stream)
{
	if (strncmp(prefix, "--", strlen("--")) == 0)
		prefix += strlen("--");
	bool found = false;
	const struct model_options_operations *const options = model_options();
	(void)fputs(
		"Knob catalog: current parser; track-only rows are labelled unavailable.\n"
		"G0: --name=value before positional files; command/range/arity/duplicate and runtime gates apply.\n"
		"Numeric lists require distinct elements except batch_rows/batch_verifiers; replicate is last-wins.\n",
		stream);
	(void)fputs(options->knob_help_preface, stream);
	/* the engine's rows, then the model's, each in the catalogue's order */
	found = knob_rows(cli_knobs, sizeof(cli_knobs) / sizeof(cli_knobs[0]),
			  prefix, stream) |
		found;
	found = knob_rows(options->knob_help, options->knob_help_count, prefix,
			  stream) |
		found;
	if (!found)
		(void)fprintf(stream, "No knobs match prefix '%s'.\n", prefix);
	return ferror(stream) != 0 || !found ? 1 : 0;
}

/* anemone help [--model=FOLDER] TOPIC [PREFIX]: the places of the model's word and of the topic, and the words from
 * the topic on */
#define HELP_MODEL_PLACE 2
#define HELP_TOPIC_WORDS 1
#define HELP_PREFIX_WORDS 2

int help_command(int count, char **values)
{
	const char *const model_word = "--model=";
	const bool chosen = count > HELP_MODEL_PLACE &&
			    strncmp(values[HELP_MODEL_PLACE], model_word,
				    strlen(model_word)) == 0;
	if (chosen && model_registry_named(values[HELP_MODEL_PLACE] +
					   strlen(model_word)) == NULL) {
		(void)fprintf(stderr,
			      "help: %s names no model folder of this build\n",
			      values[HELP_MODEL_PLACE]);
		return PROGRAM_WRONG_USAGE;
	}
	model_chosen_resolve(count, values);
	const int topic = HELP_MODEL_PLACE + (chosen ? 1 : 0);
	const int words = count - topic;
	if (words == HELP_TOPIC_WORDS && strcmp(values[topic], "axes") == 0)
		return help_axes(stdout);
	if ((words == HELP_TOPIC_WORDS || words == HELP_PREFIX_WORDS) &&
	    strcmp(values[topic], "knobs") == 0)
		return help_knobs(
			words == HELP_PREFIX_WORDS ? values[topic + 1] : "",
			stdout);
	(void)fputs("usage: anemone help [--model=FOLDER] axes | anemone help "
		    "[--model=FOLDER] knobs [prefix]\n",
		    stderr);
	return PROGRAM_WRONG_USAGE;
}

/* Whether one owner's table holds argument's name (up to its =) */
static bool knob_listed(const struct knob_help *knobs, size_t count,
			const char *argument)
{
	const size_t bytes = strcspn(argument, "=");
	for (size_t index = 0; index < count; index++)
		if (strlen(knobs[index].name) == bytes &&
		    strncmp(knobs[index].name, argument, bytes) == 0)
			return true;
	return false;
}

bool knob_catalogued(const char *argument)
{
	const struct model_options_operations *const options = model_options();
	return knob_listed(cli_knobs, sizeof(cli_knobs) / sizeof(cli_knobs[0]),
			   argument) ||
	       knob_listed(options->knob_help, options->knob_help_count,
			   argument);
}
