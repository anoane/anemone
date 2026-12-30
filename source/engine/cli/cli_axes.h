/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Startup-only axis selection. Ordinary CLI and model admission stay authoritative. */
#ifndef CLI_AXES_H
#define CLI_AXES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#include "models/model_options.h"

#define PREFILL_FOCUS_SHARE 1u /* select a split's shares by focus */

struct axis_domain {
	const char *name, *prefix, *meaning;
	const char *const *values;
	size_t count;
};

/* A concurrency=balanced serve's rerun (cli_run.c batch_auto_after_fit): the command's own words again, the same
 * process (exec), with this environment word, internal and bound to the process: "batch:N:PID" takes its split's
 * multiple row's BATCH set for the thin fit's N sessions ("batch:N+:PID", any BATCH word with
 * AXIS_BATCH_AUTO_OVER_RUNG after N: the least sessions taken over the first run's fit ladder rung, cli_run.c
 * batch_over_rung; "batchwide:N-L:PID", AXIS_BATCH_AUTO_BACK and L before that: where the cards then hold fewer
 * than N, the command runs again at the set's own rows with L to hold), "thin:PID" its thin row with no further rerun
 * (also a concurrency=multiple serve's above STEP_BATCH_MAXIMUM_SESSIONS sessions whose BATCH set the parser refused or
 * the fit did not hold: thin_if_refused). axis_expand reads it once and clears it; a word that is not this process's
 * own, or that does not apply, is refused. */
#define AXIS_BATCH_AUTO_ENVIRONMENT "ANEMONE_CONCURRENCY_AUTO"
#define AXIS_BATCH_AUTO_BATCH "batch:"
/* "batchwide:N:PID": the same at AXIS_BATCH_WIDE_SETTING's rows, where BATCH's fit holds them (cli_run.c) */
#define AXIS_BATCH_AUTO_BATCH_WIDE "batchwide:"
#define AXIS_BATCH_WIDE_SETTING \
	"--wide_rows=2048" /* thin's prefill rows, in place of the BATCH set's 1024 */
#define AXIS_BATCH_WIDE_ROWS 2048u /* that setting's */
/* "batchfallback:N:PID" and "batchfallbackwide:N:PID": the same with the row's fallback knobs (struct axis_choice
 * batch_fallback) as the user's own, where only they hold the thin fit's sessions (cli_run.c) */
#define AXIS_BATCH_AUTO_BATCH_FALLBACK "batchfallback:"
#define AXIS_BATCH_AUTO_BATCH_FALLBACK_WIDE "batchfallbackwide:"
#define AXIS_BATCH_AUTO_THIN "thin:"
#define AXIS_BATCH_AUTO_SEPARATOR ':'
#define AXIS_BATCH_AUTO_OVER_RUNG '+'
#define AXIS_BATCH_AUTO_BACK '-'
#define AXIS_BATCH_AUTO_LEAST_SESSIONS \
	2u /* except for the wide set's one-session tie */

struct axis_arguments_record {
	int count;
	char **values;
	char *storage;
	int explicit_count;
	char *const *explicit_values;
	/* choice: the row whose settings were inserted. slots_unmet: the selected row when it did not apply at the
	 * serve's slot count, was refused beside its words or did not hold the count (batch_refused; choice is then
	 * its concurrency=balanced row), else NULL. batch_auto: on a
	 * concurrency=balanced serve's first run, its split's multiple row whose BATCH set the run may take once its
	 * thin fit resolves few enough sessions (cli_fit.c batch_least_over_thin), else NULL. */
	const struct axis_choice *choice, *slots_unmet, *batch_auto;
	/* The rerun with that BATCH set (AXIS_BATCH_AUTO_ENVIRONMENT "batch:N"): N, the sessions it must hold (else the
	 * command runs again with thin steps): the thin fit's, the least taken over the fit ladder's rung
	 * (batch_over_rung: cli_run.c batch_over_rung), or the count the user's --session_slots asks for
	 * (batch_count_asked: cli_run.c batch_auto_explicit); 0: not that rerun. */
	unsigned batch_floor;
	/* at AXIS_BATCH_WIDE_SETTING's rows batch_floor is what the first run chose them for (cli_fit.c
	 * batch_floors_of), and this the sessions the command runs again for at the set's own rows where the cards
	 * hold fewer by then; 0: thin steps follow */
	unsigned batch_back;
	bool batch_count_asked, batch_over_rung;
	bool batch_wide; /* that rerun (or the oracle's child) at AXIS_BATCH_WIDE_SETTING's rows */
	/* that rerun (or the oracle's child) with batch_auto's fallback knobs as the user's own; on a first run with
	 * batch_auto: its row has fallback knobs the user's words leave to it (the fallback oracles may run) */
	bool batch_fallback;
	/* A concurrency=multiple serve whose explicit --session_slots is above STEP_BATCH_MAXIMUM_SESSIONS: where the
	 * parser refuses its BATCH set beside the user's words, or the cards do not hold the count with it (cli_fit.c
	 * batch_unheld_thin), the command runs again with its concurrency=balanced row's thin steps (thin_if_refused);
	 * that run says so (batch_refused). */
	bool thin_if_refused, batch_refused;
	const char *selected[AXIS_COUNT];
	unsigned selected_count, inserted_count;
	/* The split's front settings lead the inserted words. */
	unsigned front_count, dropped_bit;
	const char *weight_family, *gpu_split;
};

const struct axis_choice *axis_choices_entry(size_t *count_out);
const struct axis_retained_route *axis_retained_routes_entry(size_t *count_out);
const struct axis_base *axis_bases_entry(size_t *count_out);
/* Whether the command is anemone serve --help-scheduling, which starts nothing: no axis inserts a word there, and
 * cli_run.c prints the text */
bool scheduling_help_asked(int count, char *const *values);
bool axis_expand(int count, char **values,
		 struct axis_arguments_record *result);
/* Whether the command (count words of values) itself gives option's key: its name, up to any = */
bool explicit_key(const char *option, int count, char *const *values);
/* In the BATCH fit oracle's child alone (cli_run.c): its axis_expand then takes the BATCH set a concurrency=balanced
 * first run would name (batch_auto), with no rerun of its own. */
void axis_batch_oracle(bool wide, bool fallback);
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
