/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Startup-only axis selection. Ordinary CLI and model admission stay authoritative. */
#ifndef CLI_AXES_H
#define CLI_AXES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#include "models/model_options.h"

struct axis_domain {
	const char *name, *prefix, *meaning;
	const char *const *values;
	size_t count;
};

struct axis_arguments_record {
	int count;
	char **values;
	char *storage;
	int explicit_count;
	char *const *explicit_values;
	/* choice: the row whose settings were inserted. slots_unmet: the selected row when it did not apply at the
	 * serve's slot count (choice is then its concurrency=balanced row), else NULL. */
	const struct axis_choice *choice, *slots_unmet;
	const char *selected[AXIS_COUNT];
	unsigned selected_count, inserted_count;
	const char *weight_family, *gpu_split;
};

const struct axis_choice *axis_choices_entry(size_t *count_out);
const struct axis_retained_route *axis_retained_routes_entry(size_t *count_out);
const struct axis_base *axis_bases_entry(size_t *count_out);
bool axis_expand(int count, char **values,
		 struct axis_arguments_record *result);
void axis_arguments_free(struct axis_arguments_record *arguments);
/* Whether word is one an axis inserted: a word of a live expansion's storage (from axis_expand to
 * axis_arguments_free), never one of the user's own words, which keep their own memory. */
bool axis_word_inserted(const char *word);
void axis_log(const struct axis_arguments_record *arguments, FILE *stream);
int help_axes(FILE *stream);
int help_knobs(const char *prefix, FILE *stream);
/* anemone help [--model=FOLDER] axes | knobs [PREFIX] (values[1] is "help"): the topic of the model --model chose,
 * the build's first by default; a folder this build does not carry, or another form, is refused (the program's exit
 * status) */
int help_command(int count, char **values);
/* Whether the knob catalogue has a row for the option of argument (its name, up to any "="). */
bool knob_catalogued(const char *argument);

#endif
