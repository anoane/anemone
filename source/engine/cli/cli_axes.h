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

/* A concurrency=balanced serve's rerun (cli_run.c batch_auto_after_fit): the command's own words again, the same
 * process (exec), with this environment word, internal and bound to the process: "batch:N:PID" takes its split's
 * multiple row's BATCH set for the thin fit's N sessions, "thin:PID" its thin row with no further rerun. axis_expand
 * reads it once and clears it; a word that is not this process's own, or that does not apply, is refused. */
#define AXIS_BATCH_AUTO_ENVIRONMENT "ANEMONE_CONCURRENCY_AUTO"
#define AXIS_BATCH_AUTO_BATCH "batch:"
/* "batchwide:N:PID": the same at AXIS_BATCH_WIDE_SETTING's rows, where BATCH's fit holds them (cli_run.c) */
#define AXIS_BATCH_AUTO_BATCH_WIDE "batchwide:"
#define AXIS_BATCH_WIDE_SETTING \
	"--wide_rows=2048" /* thin's prefill rows, in place of the BATCH set's 1024 */
#define AXIS_BATCH_AUTO_THIN "thin:"
#define AXIS_BATCH_AUTO_SEPARATOR ':'
#define AXIS_BATCH_AUTO_LEAST_SESSIONS 2u /* one session keeps thin steps */

struct axis_arguments_record {
	int count;
	char **values;
	char *storage;
	int explicit_count;
	char *const *explicit_values;
	/* choice: the row whose settings were inserted. slots_unmet: the selected row when it did not apply at the
	 * serve's slot count (choice is then its concurrency=balanced row), else NULL. batch_auto: on a
	 * concurrency=balanced serve's first run, its split's multiple row whose BATCH set the run may take once its
	 * thin fit resolves at most that row's most sessions (cli_run.c batch_auto_after_fit), else NULL. */
	const struct axis_choice *choice, *slots_unmet, *batch_auto;
	/* The rerun with that BATCH set (AXIS_BATCH_AUTO_ENVIRONMENT "batch:N"): N, the thin fit's sessions it must
	 * hold (else the command runs again with thin steps); 0: not that rerun. */
	unsigned batch_floor;
	bool batch_wide; /* that rerun (or the oracle's child) at AXIS_BATCH_WIDE_SETTING's rows */
	const char *selected[AXIS_COUNT];
	unsigned selected_count, inserted_count;
	const char *weight_family, *gpu_split;
};

const struct axis_choice *axis_choices_entry(size_t *count_out);
const struct axis_retained_route *axis_retained_routes_entry(size_t *count_out);
const struct axis_base *axis_bases_entry(size_t *count_out);
bool axis_expand(int count, char **values,
		 struct axis_arguments_record *result);
/* In the BATCH fit oracle's child alone (cli_run.c): its axis_expand then takes the BATCH set a concurrency=balanced
 * first run would name (batch_auto), with no rerun of its own. */
void axis_batch_oracle(bool wide);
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
