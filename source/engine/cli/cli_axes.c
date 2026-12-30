/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "cli_axes.h"
#include "engine/cli/cli_axes.inc"
#include "cli_policy.h"

#include <ctype.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#include "engine/program/step_records.h"
#include "engine/runtime/scheduler/front_end_seam.h"

#define AXIS_DECIMAL_BASE 10 /* knob values are decimal */

/* AXIS_BOUND_WORD_BYTES: a knob word (key=value) a bound writes; AXIS_BOUND_WORDS_MOST: the bounded knobs one row
 * inserts at most, with a BATCH rerun's wide rows and fallback knobs and the split's own words. */
enum {
	AXIS_OPTION_START = 2,
	AXIS_SOURCE_KEY_BYTES = 64,
	AXIS_BOUND_WORD_BYTES = 64,
	/* a row's fallback knobs (struct axis_choice batch_fallback) */
	AXIS_FALLBACK_WORDS_MOST = 4,
	/* 8 a row's bounds, a BATCH rerun's wide rows (AXIS_BATCH_WIDE_SETTING), twelve of the split's own words
	 * (split_words) and the row's fallback knobs */
	AXIS_FRONT_WORDS = 3, /* width, math and joined tail */
	AXIS_BOUND_WORDS_MOST = 21 + AXIS_FALLBACK_WORDS_MOST + AXIS_FRONT_WORDS
};
enum axis_index { AXIS_CATEGORY, AXIS_EXACTNESS, AXIS_CONCURRENCY, AXIS_FOCUS };
#define AXIS_PLACEMENT_OPTION "--placement="
#define AXIS_WEIGHTS_OPTION "--weights="

_Static_assert(sizeof(axis_domains) / sizeof(axis_domains[0]) == AXIS_COUNT,
	       "axis registry and parser must have the same dimensions");

/* The selected model's axis profiles (its options part) */
static const struct model_axis_profiles *profiles(void)
{
	return model_options()->axis_profiles;
}

const struct axis_choice *axis_choices_entry(size_t *count_out)
{
	*count_out = profiles()->choice_count;
	return profiles()->choices;
}

const struct axis_base *axis_bases_entry(size_t *count_out)
{
	*count_out = profiles()->base_count;
	return profiles()->bases;
}

const struct axis_retained_route *axis_retained_routes_entry(size_t *count_out)
{
	*count_out = profiles()->retained_route_count;
	return profiles()->retained_routes;
}

/* Existing low-level aliases retain their CLI destination and conflict rules. */
static size_t option_key(const char *option, const char **key_out)
{
	const char *end = strchr(option, '=');
	size_t bytes = end != NULL ? (size_t)(end - option) : strlen(option);
	*key_out = option;
	if ((bytes == strlen("--draft") &&
	     strncmp(option, "--draft", bytes) == 0) ||
	    (bytes == strlen("--speculative") &&
	     strncmp(option, "--speculative", bytes) == 0)) {
		*key_out = "--speculative";
		bytes = strlen(*key_out);
	} else if (bytes == strlen("--speculative_depth") &&
		   strncmp(option, "--speculative_depth", bytes) == 0) {
		*key_out = "--draft_positions";
		bytes = strlen(*key_out);
	}
	return bytes;
}

bool explicit_key(const char *option, int count, char *const *values)
{
	const char *key;
	const size_t bytes = option_key(option, &key);
	for (int index = AXIS_OPTION_START;
	     index < count && strncmp(values[index], "--", strlen("--")) == 0;
	     index++) {
		const char *candidate;
		if (option_key(values[index], &candidate) == bytes &&
		    strncmp(key, candidate, bytes) == 0)
			return true;
	}
	return false;
}

/* BATCH runs one pipeline step, and the parser refuses it at any other: an inserted --pipeline_steps of another depth
 * (a split base's) yields to the user's --batch_rows, as an explicit knob wins. The setting ends at its newline. */
static bool yields_to_batch(const char *setting, int count, char *const *values)
{
	static const char depth[] = "--pipeline_steps=";
	if (strncmp(setting, depth, strlen(depth)) != 0)
		return false;
	const char *const value = setting + strlen(depth);
	return !(value[0] == '1' && (value[1] == '\0' || value[1] == '\n')) &&
	       explicit_key("--batch_rows=", count, values);
}

/* A clamp line's next field, and a field's bytes (fields end at a space or
 * at the end of the line). */
static const char *clamp_field(const char *field)
{
	const char *const space = strchr(field, ' ');
	return space != NULL ? space + 1 : field + strlen(field);
}

static int field_bytes(const char *field)
{
	return (int)strcspn(field, " \n");
}

/* The clamp line of the knob with this key, or NULL. */
static const char *clamp_line(const char *clamps, const char *option)
{
	const char *key;
	const size_t bytes = option_key(option, &key);
	for (const char *line = clamps; line[0] != '\0';) {
		const char *candidate;
		if (option_key(line, &candidate) == bytes &&
		    strncmp(candidate, key, bytes) == 0)
			return line;
		const char *const end = strchr(line, '\n');
		if (end == NULL)
			break;
		line = end + 1;
	}
	return NULL;
}

static const char *command_settings(const struct axis_choice *choice,
				    bool serving);

/* The value the command gives key: the user's explicit argument (by_user),
 * else the row's composed setting, else NULL. A composed value ends at its
 * newline. */
static const char *final_value(const char *option,
			       const struct axis_choice *choice, bool serving,
			       int count, char *const *values, bool *by_user)
{
	const char *key;
	const size_t bytes = option_key(option, &key);
	*by_user = false;
	for (int index = AXIS_OPTION_START;
	     index < count && strncmp(values[index], "--", strlen("--")) == 0;
	     index++) {
		const char *candidate;
		if (option_key(values[index], &candidate) == bytes &&
		    strncmp(key, candidate, bytes) == 0) {
			const char *const equals = strchr(values[index], '=');
			*by_user = true;
			return equals != NULL ? equals + 1 : "";
		}
	}
	const char *const composed[] = { command_settings(choice, serving),
					 serving ? choice->serve_settings :
						   "" };
	for (size_t text = 0; text < sizeof(composed) / sizeof(composed[0]);
	     text++)
		for (const char *line = composed[text]; line[0] != '\0';) {
			const char *candidate;
			if (option_key(line, &candidate) == bytes &&
			    strncmp(key, candidate, bytes) == 0)
				return strchr(line, '=') + 1;
			const char *const end = strchr(line, '\n');
			if (end == NULL)
				break;
			line = end + 1;
		}
	return NULL;
}

/* The policy of the GPU split named split where it runs another split's axis rows (gpu_splits.h axes_of); NULL: its
 * rows are its own */
static const struct model_split_support *
borrowed_rows_support(const char *split)
{
	const struct gpu_split *const row = gpu_split_named(split);
	return row != NULL && row->axes_of != NULL ?
		       &model_options()->splits[row - gpu_splits] :
		       NULL;
}

/* The own words of the GPU split named split, from the first (model_split_support.axis_words); NULL: none */
static const struct axis_split_word *split_words(const char *split)
{
	const struct model_split_support *const support =
		borrowed_rows_support(split);
	return support != NULL ? support->axis_words : NULL;
}

/* Whether own goes with choice's --focus and --concurrency. */
static bool split_word_taken(const struct axis_split_word *own,
			     const struct axis_choice *choice)
{
	return (own->focus == NULL ||
		strcmp(own->focus, choice->value[AXIS_FOCUS]) == 0) &&
	       (own->concurrency == NULL ||
		strcmp(own->concurrency, choice->value[AXIS_CONCURRENCY]) == 0);
}

/* The word that split takes in place of word, one of the axis set it runs; NULL: word */
static const char *split_word(const char *split,
			      const struct axis_choice *choice,
			      const char *word)
{
	for (const struct axis_split_word *own = split_words(split);
	     own != NULL && own->here != NULL; own++)
		if (own->word != NULL && strcmp(own->word, word) == 0 &&
		    split_word_taken(own, choice))
			return own->here;
	return NULL;
}

/* Whether a serve of split takes a word of its own with word's key, so that word, one of the axis set it runs, is left
 * out. */
static bool split_key_taken(const char *split, const struct axis_choice *choice,
			    const char *word)
{
	const size_t key_bytes = strcspn(word, "=") + 1u;
	for (const struct axis_split_word *own = split_words(split);
	     own != NULL && own->here != NULL; own++)
		if (own->word == NULL &&
		    strncmp(own->here, word, key_bytes) == 0 &&
		    split_word_taken(own, choice))
			return true;
	return false;
}

/* Whether the GPU split row runs the rows of a split with another count of cards: PP4_FITQ2 */
static bool rows_of_other_cards(const struct gpu_split *row)
{
	const struct gpu_split *const rows =
		row != NULL ? gpu_split_named(row->axes_of) : NULL;
	return rows != NULL && rows->card_count != row->card_count;
}

/* Whether word, of an axis set that split takes from a split with another count of cards, names cards: it is left out,
 * the cards and the cuts being split's own (gpu_split_cards_select, map_layout). */
static bool names_other_cards(const char *split, const char *word)
{
	static const char order_key[] = "--card_order=",
			  layout_key[] = "--layout=";
	return rows_of_other_cards(gpu_split_named(split)) &&
	       (strncmp(word, order_key, strlen(order_key)) == 0 ||
		strncmp(word, layout_key, strlen(layout_key)) == 0);
}

/* The class of choice, a row the GPU split named split runs, and why it is held, both as that split prints them: on
 * another split's rows in its own words */
static const char *row_class(const struct axis_choice *choice,
			     const char *split)
{
	const struct model_split_support *const support =
		borrowed_rows_support(split);
	return support != NULL && support->axis_class != NULL ?
		       support->axis_class :
		       choice->error_class;
}

static const char *row_hold(const struct axis_choice *choice, const char *split)
{
	const struct model_split_support *const support =
		borrowed_rows_support(split);
	return support != NULL && support->axis_exact_refusal != NULL &&
			       strcmp(choice->value[AXIS_EXACTNESS], "exact") ==
				       0 ?
		       support->axis_exact_refusal :
		       choice->hold;
}

/* Whether the command gives its split's order-changing rung key (model_split_support.fit_rung_order_key) a nonzero
 * value, as focus=prefill's TP4_FITQ rotation rung's rerun does: BATCH is unmeasured with it. */
static bool order_key_given(const struct axis_choice *choice, bool serving,
			    int count, char *const *values)
{
	for (uint32_t split = 0; split < GPU_SPLITS; split++) {
		const char *const key =
			model_options()->splits[split].fit_rung_order_key;
		bool by_user = false;
		const char *const value =
			key != NULL && strcmp(gpu_splits[split].name,
					      choice->gpu_split) == 0 ?
				final_value(key, choice, serving, count, values,
					    &by_user) :
				NULL;
		if (value != NULL &&
		    strtoul(value, NULL, AXIS_DECIMAL_BASE) != 0u)
			return true;
	}
	return false;
}

/* Whether a bound's space-separated key list names key. */
static bool key_listed(const char *list, const char *key, size_t bytes)
{
	for (const char *cursor = list; cursor[0] != '\0';) {
		const size_t length = strcspn(cursor, " ");
		if (length == bytes && strncmp(cursor, key, bytes) == 0)
			return true;
		cursor += length + (cursor[length] == ' ' ? 1u : 0u);
	}
	return false;
}

/* What one declared bound makes of a set value, given the bounding knob's final value and, for a floor, the under
 * knob's (NULL where neither the user nor the row gives it): a cap lowers it to the bounding value less the offset,
 * never below the knob's parser least; a floor raises it to its least where the bounding knob
 * holds the floor's value and the under knob is not 0. */
static unsigned long bound_value(const struct axis_bound *bound,
				 unsigned long set, const char *bounding,
				 const char *under)
{
	if (bounding == NULL || !isdigit((unsigned char)bounding[0]))
		return set;
	const unsigned long value = strtoul(bounding, NULL, AXIS_DECIMAL_BASE);
	const unsigned long capped =
		value >= bound->offset ? value - bound->offset : 0u;
	const unsigned long lowest = capped > bound->least ? capped :
							     bound->least;
	if (!bound->floor)
		return set > lowest ? lowest : set;
	return value == strtoul(bound->value, NULL, AXIS_DECIMAL_BASE) &&
			       under != NULL &&
			       strtoul(under, NULL, AXIS_DECIMAL_BASE) != 0 &&
			       set < bound->least ?
		       bound->least :
		       set;
}

/* A bounding or under knob's final value: the user's (by_user), else the row's composed value as the first declared
 * bound of its own that changes it leaves it, written to text (TP4_EXL3: an explicit --tp_head_shards=0 lowers an
 * inserted --tp_draft_shards, which the draft layers' bounds then read). One level: generate_axes.py refuses a bound
 * whose bounding or under knob another bound names when that bound's own bounding or under knob is named by a third,
 * so no chain is longer and nothing recurses. */
static const char *bounding_final_value(const char *option,
					const struct axis_choice *choice,
					bool serving, int count,
					char *const *values, bool *by_user,
					char text[AXIS_BOUND_WORD_BYTES])
{
	const char *const composed =
		final_value(option, choice, serving, count, values, by_user);
	if (*by_user || composed == NULL ||
	    !isdigit((unsigned char)composed[0]))
		return composed;
	const char *key;
	const size_t key_bytes = option_key(option, &key);
	const unsigned long set = strtoul(composed, NULL, AXIS_DECIMAL_BASE);
	for (size_t index = 0; index < profiles()->bound_count; index++) {
		const struct axis_bound *const bound =
			&profiles()->bounds[index];
		if (!key_listed(bound->bounded, key, key_bytes))
			continue;
		bool ignored = false;
		const unsigned long value = bound_value(
			bound, set,
			final_value(bound->bound, choice, serving, count,
				    values, &ignored),
			bound->floor ?
				final_value(bound->under, choice, serving,
					    count, values, &ignored) :
				NULL);
		const int written =
			value != set ? snprintf(text, AXIS_BOUND_WORD_BYTES,
						"%lu", value) :
				       0;
		if (written > 0 && written < AXIS_BOUND_WORD_BYTES)
			return text;
	}
	return composed;
}

/* What the declared bounds make of one inserted setting: they act on
 * the final values, explicit ones included, and change only inserted knobs; a
 * bounding knob is read after its own bounds (bounding_final_value), and a knob
 * several bounds name takes the first, in declared order, that changes it. A
 * cap holds also where the final speculation is off (an inactive
 * draft set keeps its clamp, noted inactive). The set value is the
 * composition's unclamped word where it applied the bound, else the setting's
 * own; where no bound changes it, a composition clamp of its key gives that
 * unclamped word (an explicit knob took the clamp's cause away), else nothing. */
struct bound_outcome {
	char word[AXIS_BOUND_WORD_BYTES];
	const struct axis_bound *bound; /* the bound that changed it, or NULL */
	unsigned long set, value, bounding;
	bool by_user; /* the user set the bounding knob */
	const char *source; /* else the composed bounding knob's source */
	int source_bytes;
};

static bool bound_setting(const struct axis_choice *choice, bool serving,
			  const char *setting, int count, char *const *values,
			  struct bound_outcome *out)
{
	const char *key;
	const size_t key_bytes = option_key(setting, &key);
	const char *const line = clamp_line(
		serving ? choice->clamps : choice->generate_clamps, setting);
	const char *const set_word = line != NULL ? clamp_field(line) : setting;
	const char *const equals =
		memchr(set_word, '=', (size_t)field_bytes(set_word));
	if (equals == NULL || !isdigit((unsigned char)equals[1]))
		return false;
	*out = (struct bound_outcome){ .set = strtoul(equals + 1, NULL,
						      AXIS_DECIMAL_BASE) };
	out->value = out->set;
	bool named = false;
	for (size_t index = 0;
	     out->bound == NULL && index < profiles()->bound_count; index++) {
		const struct axis_bound *const bound =
			&profiles()->bounds[index];
		if (!key_listed(bound->bounded, key, key_bytes))
			continue;
		named = true;
		bool by_user = false, under_by_user = false;
		char bounding_text[AXIS_BOUND_WORD_BYTES],
			under_text[AXIS_BOUND_WORD_BYTES];
		const char *const bounding = bounding_final_value(
			bound->bound, choice, serving, count, values, &by_user,
			bounding_text);
		const char *const under =
			bound->floor ?
				bounding_final_value(bound->under, choice,
						     serving, count, values,
						     &under_by_user,
						     under_text) :
				NULL;
		const unsigned long value =
			bound_value(bound, out->set, bounding, under);
		/* a bound that leaves the set value: a later bound of its key may change it */
		if (value == out->set)
			continue;
		out->value = value;
		out->bound = bound;
		out->bounding = strtoul(bounding, NULL, AXIS_DECIMAL_BASE);
		out->by_user = by_user;
		out->source =
			line != NULL ?
				clamp_field(clamp_field(clamp_field(line))) :
				"the axes";
		out->source_bytes = line != NULL ? field_bytes(out->source) :
						   (int)strlen(out->source);
	}
	if (out->bound == NULL && (!named || line == NULL))
		return false;
	const int written = snprintf(out->word, sizeof(out->word), "%.*s=%lu",
				     (int)(equals - set_word), set_word,
				     out->value);
	return written > 0 && (size_t)written < sizeof(out->word);
}

/* After a bounded key: " 7 -> 5 (bounded by --rows=6 from focus=decode)" or
 * " 0 -> 1 (required by --tp_draft_shards=1 from the user)". */
static void bound_log(const struct bound_outcome *bound, FILE *stream)
{
	(void)fprintf(
		stream, " %lu -> %lu (%s by %s=%lu from %.*s)", bound->set,
		bound->value, bound->bound->floor ? "required" : "bounded",
		bound->bound->bound, bound->bounding,
		bound->by_user ? (int)strlen("the user") : bound->source_bytes,
		bound->by_user ? "the user" : bound->source);
}

/* The row's composed setting with this key, for the command, or NULL. */
static const char *composed_setting(const struct axis_choice *choice,
				    bool serving, const char *option)
{
	const char *key;
	const size_t bytes = option_key(option, &key);
	const char *const composed[] = { command_settings(choice, serving),
					 serving ? choice->serve_settings :
						   "" };
	for (size_t text = 0; text < sizeof(composed) / sizeof(composed[0]);
	     text++)
		for (const char *line = composed[text]; line[0] != '\0';) {
			const char *candidate;
			if (option_key(line, &candidate) == bytes &&
			    strncmp(key, candidate, bytes) == 0)
				return line;
			const char *const end = strchr(line, '\n');
			if (end == NULL)
				break;
			line = end + 1;
		}
	return NULL;
}

static int axis_option(const char *option)
{
	for (unsigned axis = 0; axis < AXIS_COUNT; axis++)
		if (strncmp(option, axis_domains[axis].prefix,
			    strlen(axis_domains[axis].prefix)) == 0)
			return (int)axis;
	return -1;
}

static void selection_log(const struct axis_arguments_record *arguments,
			  FILE *stream)
{
	(void)fputs("axes", stream);
	for (unsigned axis = 0; axis < AXIS_COUNT; axis++)
		(void)fprintf(stream, " %s=%s", axis_domains[axis].name,
			      arguments->selected[axis] != NULL ?
				      arguments->selected[axis] :
				      "unset");
	(void)fprintf(stream, " weight_family=%s\n", arguments->weight_family);
}

/* The split's conditional settings precede the borrowed row. Its own source line yields their keys. */
static void front_source_log(const struct axis_arguments_record *arguments,
			     FILE *stream)
{
	for (unsigned index = 0; index < arguments->front_count; index++) {
		const char *const word =
			arguments->values[AXIS_OPTION_START + index];
		(void)fprintf(stream, " %.*s", (int)strcspn(word, "="), word);
	}
	if (arguments->dropped_bit != 0)
		(void)fprintf(stream,
			      " (dropped bit %u for narrower --wide_rows)",
			      arguments->dropped_bit);
}

/* The knobs each axis value inserted: a source line's keys without the ones
 * the user gave explicitly, each applied bound after its key, then the line's
 * note (an inactive-draft note: dropped when the final speculation is on). A
 * line left without keys is not printed. */
static void sources_log(const struct axis_arguments_record *arguments,
			FILE *stream)
{
	const bool serving = strcmp(arguments->values[1], "serve") == 0;
	const char *line = serving ? arguments->choice->sources :
				     arguments->choice->generate_sources;
	static const char fast[] = "exactness=fast:";
	const struct model_split_support *const front =
		borrowed_rows_support(arguments->gpu_split);
	const bool has_front = front != NULL && front->front_card_key != NULL &&
			       arguments->front_count != 0;
	const bool fast_front =
		has_front &&
		strcmp(arguments->choice->value[AXIS_EXACTNESS], "fast") == 0;
	if (has_front && (!fast_front || strstr(line, fast) == NULL)) {
		const char *const key = front->front_card_key;
		(void)fputs("axes from ", stream);
		if (fast_front)
			(void)fputs(fast, stream);
		else
			(void)fprintf(stream, "%.*s:", (int)strcspn(key, "="),
				      key);
		front_source_log(arguments, stream);
		(void)fputc('\n', stream);
	}
	while (line[0] != '\0') {
		const char *end = strchr(line, '\n');
		const char *last = end != NULL ? end : line + strlen(line);
		const char *key = strstr(line, ": ");
		const char *note =
			key != NULL && key < last ? strstr(key, " (") : NULL;
		note = note != NULL && note < last ? note : last;
		bool printed = false;
		for (const char *cursor = key != NULL && key < last ?
						  key + strlen(": ") :
						  last;
		     cursor < note;) {
			const char *space =
				memchr(cursor, ' ', (size_t)(note - cursor));
			const char *stop = space != NULL ? space : note;
			char option[AXIS_SOURCE_KEY_BYTES];
			const size_t bytes = (size_t)(stop - cursor);
			if (bytes < sizeof(option)) {
				memcpy(option, cursor, bytes);
				option[bytes] = '\0';
				if (!explicit_key(
					    option,
					    AXIS_OPTION_START +
						    (int)arguments->front_count,
					    arguments->values) &&
				    !explicit_key(option,
						  arguments->explicit_count,
						  arguments->explicit_values)) {
					if (!printed)
						(void)fprintf(stream,
							      "axes from %.*s:",
							      (int)(key - line),
							      line);
					(void)fprintf(stream, " %s", option);
					const char *const inserted =
						composed_setting(
							arguments->choice,
							serving, option);
					struct bound_outcome bound;
					if (inserted != NULL &&
					    yields_to_batch(
						    inserted,
						    arguments->explicit_count,
						    arguments->explicit_values))
						(void)fputs(
							" (yields to the user's --batch_rows: "
							"BATCH runs one pipeline step)",
							stream);
					else if (inserted != NULL &&
						 bound_setting(
							 arguments->choice,
							 serving, inserted,
							 arguments->explicit_count,
							 arguments->explicit_values,
							 &bound) &&
						 bound.bound != NULL)
						bound_log(&bound, stream);
					printed = true;
				}
			}
			cursor = space != NULL ? space + 1 : note;
		}
		if (fast_front && strncmp(line, fast, strlen(fast)) == 0) {
			if (!printed)
				(void)fprintf(stream, "axes from %s", fast);
			front_source_log(arguments, stream);
			printed = true;
		}
		/* The inactive-draft note goes only when the final
		 * speculation is on (an explicit --speculative=0 keeps it). */
		bool by_user = false;
		const char *const speculation =
			final_value("--speculative", arguments->choice, serving,
				    arguments->explicit_count,
				    arguments->explicit_values, &by_user);
		const bool speculating =
			speculation != NULL &&
			!(speculation[0] == '0' &&
			  (speculation[1] == '\0' || speculation[1] == '\n'));
		if (printed && note < last && !speculating)
			(void)fprintf(stream, "%.*s", (int)(last - note), note);
		if (printed)
			(void)fputc('\n', stream);
		line = end != NULL ? end + 1 : last;
	}
}

static const char *command_settings(const struct axis_choice *choice,
				    bool serving)
{
	return !serving && choice->generate_settings[0] != '\0' ?
		       choice->generate_settings :
		       choice->settings;
}

/* Two rows insert the same argv, class and hold for the command. */
static bool same_plan(const struct axis_choice *left,
		      const struct axis_choice *right, bool serving)
{
	return strcmp(command_settings(left, serving),
		      command_settings(right, serving)) == 0 &&
	       (!serving ||
		strcmp(left->serve_settings, right->serve_settings) == 0) &&
	       strcmp(left->error_class, right->error_class) == 0 &&
	       strcmp(left->hold, right->hold) == 0;
}

/* The row of the GPU split's table for the selected values. An unset axis
 * takes balanced; under exact, an unset concurrency takes the reference
 * recipe's single session. NULL: the split has no table. */
static const struct axis_choice *
split_row(const struct axis_arguments_record *arguments, const char *split)
{
	const bool exact =
		arguments->selected[AXIS_EXACTNESS] != NULL &&
		strcmp(arguments->selected[AXIS_EXACTNESS], "exact") == 0;
	const char *value[AXIS_COUNT];
	const struct gpu_split *const row = gpu_split_named(split);
	if (row != NULL && row->axes_of != NULL)
		split = row->axes_of;
	for (unsigned axis = 0; axis < AXIS_COUNT; axis++)
		value[axis] = arguments->selected[axis] != NULL ?
				      arguments->selected[axis] :
			      exact && axis == AXIS_CONCURRENCY ? "single" :
								  "balanced";
	for (size_t entry = 0; entry < profiles()->choice_count; entry++) {
		const struct axis_choice *choice = &profiles()->choices[entry];
		bool matches = strcmp(choice->gpu_split, split) == 0;
		for (unsigned axis = 0; matches && axis < AXIS_COUNT; axis++)
			matches = strcmp(choice->value[axis], value[axis]) == 0;
		if (matches)
			return choice;
	}
	return NULL;
}

/* The row of choice's split and values with concurrency=balanced: where a set applies only at one serving slot count,
 * the row a serve at any other count runs (the generator keeps it unheld). NULL: none. */
static const struct axis_choice *balanced_row(const struct axis_choice *choice)
{
	for (size_t entry = 0; entry < profiles()->choice_count; entry++) {
		const struct axis_choice *candidate =
			&profiles()->choices[entry];
		bool matches =
			strcmp(candidate->gpu_split, choice->gpu_split) == 0 &&
			strcmp(candidate->value[AXIS_CONCURRENCY],
			       "balanced") == 0;
		for (unsigned axis = 0; matches && axis < AXIS_COUNT; axis++)
			matches = axis == AXIS_CONCURRENCY ||
				  strcmp(candidate->value[axis],
					 choice->value[axis]) == 0;
		if (matches)
			return candidate;
	}
	return NULL;
}

/* The row of choice's split and values with concurrency=multiple where that row carries a set up to a serving slot
 * count (TP4_EXL3 BATCH's 32) and is not held: what a concurrency=balanced serve takes where its thin fit resolves at
 * most that many sessions and the set fits at least as many and 2 (cli_run.c batch_auto_after_fit). NULL: none. */
static const struct axis_choice *batch_row(const struct axis_choice *choice)
{
	for (size_t entry = 0; entry < profiles()->choice_count; entry++) {
		const struct axis_choice *candidate =
			&profiles()->choices[entry];
		bool matches =
			strcmp(candidate->gpu_split, choice->gpu_split) == 0 &&
			strcmp(candidate->value[AXIS_CONCURRENCY],
			       "multiple") == 0 &&
			candidate->serve_slots_most != 0u &&
			candidate->hold[0] == '\0';
		for (unsigned axis = 0; matches && axis < AXIS_COUNT; axis++)
			matches = axis == AXIS_CONCURRENCY ||
				  strcmp(candidate->value[axis],
					 choice->value[axis]) == 0;
		if (matches)
			return candidate;
	}
	return NULL;
}

/* The user's --session_slots: AXIS_SLOTS_FIT where none is given or max (serve's default: the fit's count), else its
 * count (0 for a value the parser refuses). */
#define AXIS_SLOTS_FIT UINT_MAX
static unsigned slots_given(int option_count, char *const *values)
{
	static const char option[] = "--session_slots=";
	for (int index = AXIS_OPTION_START;
	     index < option_count &&
	     strncmp(values[index], "--", strlen("--")) == 0;
	     index++) {
		if (strncmp(values[index], option, strlen(option)) != 0)
			continue;
		const char *const digits = values[index] + strlen(option);
		if (strcmp(digits, "max") == 0)
			return AXIS_SLOTS_FIT;
		char *end = NULL;
		const unsigned long given =
			strtoul(digits, &end, AXIS_DECIMAL_BASE);
		return isdigit((unsigned char)digits[0]) && end != NULL &&
				       end[0] == '\0' && given < UINT_MAX ?
			       (unsigned)given :
			       0u;
	}
	return AXIS_SLOTS_FIT;
}

/* The BATCH fit oracle's child (cli_run.c batch_oracle_start): its expansion takes the BATCH set where a first run's
 * would name it (batch_auto), with AXIS_BATCH_WIDE_SETTING in place of the set's wide rows when wide, and the row's
 * fallback knobs as the user's own when fallback. Set once, in that child, before its axis_expand. */
static bool batch_oracle_parse, batch_oracle_wide, batch_oracle_fallback;

void axis_batch_oracle(bool wide, bool fallback)
{
	batch_oracle_parse = true;
	batch_oracle_wide = wide;
	batch_oracle_fallback = fallback;
}

/* A newline-separated word list's next word (its end: the list's end). */
static const char *next_word(const char *line)
{
	const char *const end = strchr(line, '\n');
	return end != NULL ? end + 1 : line + strlen(line);
}

/* Whether the BATCH row's fallback knobs (struct axis_choice batch_fallback) are left to it: it has some, at most
 * AXIS_FALLBACK_WORDS_MOST, and the user's words give none of their keys. */
static bool fallback_open(const struct axis_choice *batch, int count,
			  char *const *values)
{
	const char *line = batch->batch_fallback;
	bool open = line != NULL && line[0] != '\0';
	for (unsigned words = 0; open && line[0] != '\0';
	     line = next_word(line))
		open = ++words <= AXIS_FALLBACK_WORDS_MOST &&
		       strcspn(line, "\n") < AXIS_BOUND_WORD_BYTES &&
		       !explicit_key(line, count, values);
	return open;
}

/* The rerun's word (AXIS_BATCH_AUTO_ENVIRONMENT, cli_axes.h), internal to a concurrency=balanced serve's rerun: read
 * once and cleared from the environment (nothing the run starts inherits it), and bound to this process (the rerun is
 * an exec: the same PID), so a word set by hand, or another process's, is refused, named, before anything is
 * inserted. */
enum batch_rerun_kind { BATCH_RERUN_NONE, BATCH_RERUN_THIN, BATCH_RERUN_BATCH };
struct batch_rerun {
	enum batch_rerun_kind kind;
	unsigned floor; /* BATCH_RERUN_BATCH: the sessions it must hold */
	unsigned back; /* AXIS_BATCH_AUTO_BACK: those at the set's own rows where it does not; 0: none */
	bool over_rung; /* AXIS_BATCH_AUTO_OVER_RUNG: floor is the least taken over the first run's fit ladder rung */
	bool wide; /* AXIS_BATCH_AUTO_BATCH_WIDE: AXIS_BATCH_WIDE_SETTING in place of the set's wide rows */
	bool fallback; /* AXIS_BATCH_AUTO_BATCH_FALLBACK: the row's fallback knobs as the user's own */
};
#define AXIS_BATCH_AUTO_WORD_BYTES 64u /* "batch:N-L+:PID" */

/* The word's unsigned number at text, its end at *end_out: false for none or one out of range. */
static bool rerun_number(const char *text, unsigned long most,
			 unsigned long *value_out, const char **end_out)
{
	char *end = NULL;
	if (!isdigit((unsigned char)text[0]))
		return false;
	*value_out = strtoul(text, &end, AXIS_DECIMAL_BASE);
	*end_out = end;
	return end != NULL && *value_out <= most;
}

static bool batch_rerun_take(struct batch_rerun *rerun)
{
	*rerun = (struct batch_rerun){ .kind = BATCH_RERUN_NONE };
	const char *const set = getenv(AXIS_BATCH_AUTO_ENVIRONMENT);
	if (set == NULL)
		return true;
	char word[AXIS_BATCH_AUTO_WORD_BYTES];
	const bool fits = strlen(set) < sizeof(word);
	(void)snprintf(word, sizeof(word), "%s", fits ? set : "");
	(void)unsetenv(AXIS_BATCH_AUTO_ENVIRONMENT);
	/* the BATCH words: at the set's rows or the wide ones, with or without the row's fallback knobs */
	static const struct {
		const char *word;
		bool wide, fallback;
	} batch_words[] = {
		{ AXIS_BATCH_AUTO_BATCH, false, false },
		{ AXIS_BATCH_AUTO_BATCH_WIDE, true, false },
		{ AXIS_BATCH_AUTO_BATCH_FALLBACK, false, true },
		{ AXIS_BATCH_AUTO_BATCH_FALLBACK_WIDE, true, true },
	};
	const bool thin = strncmp(word, AXIS_BATCH_AUTO_THIN,
				  strlen(AXIS_BATCH_AUTO_THIN)) == 0;
	size_t kind = 0;
	while (kind < sizeof(batch_words) / sizeof(batch_words[0]) &&
	       strncmp(word, batch_words[kind].word,
		       strlen(batch_words[kind].word)) != 0)
		kind++;
	const bool batch = kind < sizeof(batch_words) / sizeof(batch_words[0]);
	const bool wide = batch && batch_words[kind].wide,
		   fallback = batch && batch_words[kind].fallback;
	const char *text = word + (thin	 ? strlen(AXIS_BATCH_AUTO_THIN) :
				   batch ? strlen(batch_words[kind].word) :
					   0u);
	unsigned long floor = 0, back = 0, process = 0;
	bool valid = fits && (thin || batch), over_rung = false;
	if (valid && batch) {
		valid = rerun_number(text, STEP_BATCH_MOST_SLOTS, &floor,
				     &text) &&
			(floor >= AXIS_BATCH_AUTO_LEAST_SESSIONS ||
			 (floor == 1u && wide && !fallback));
		if (valid && wide && text[0] == AXIS_BATCH_AUTO_BACK)
			valid = rerun_number(text + 1, floor, &back, &text) &&
				back >= AXIS_BATCH_AUTO_LEAST_SESSIONS;
		over_rung = valid && text[0] == AXIS_BATCH_AUTO_OVER_RUNG;
		text += over_rung ? 1u : 0u;
		valid = valid && text[0] == AXIS_BATCH_AUTO_SEPARATOR;
		text += valid ? 1u : 0u;
	}
	valid = valid &&
		rerun_number(text, (unsigned long)INT_MAX, &process, &text) &&
		text[0] == '\0' && (pid_t)process == getpid();
	if (!valid) {
		(void)fprintf(
			stderr,
			"axes refused: %s is internal to a concurrency=balanced serve's rerun, and this word is "
			"not this process's: unset it\n",
			AXIS_BATCH_AUTO_ENVIRONMENT);
		return false;
	}
	*rerun = (struct batch_rerun){ thin ? BATCH_RERUN_THIN :
					      BATCH_RERUN_BATCH,
				       (unsigned)floor,
				       (unsigned)back,
				       over_rung,
				       wide,
				       fallback };
	return true;
}

/* A rerun word on a command it does not apply to (a hand-made one, or explicit knobs that changed): refused, named. */
static bool rerun_unused(const struct batch_rerun *rerun, const char *why)
{
	if (rerun->kind == BATCH_RERUN_NONE)
		return true;
	(void)fprintf(
		stderr,
		"axes refused: %s (a concurrency=balanced serve's rerun) does not apply to this command: %s\n",
		AXIS_BATCH_AUTO_ENVIRONMENT, why);
	return false;
}

static bool reference_setting_conflicts(const char *setting, int count,
					char *const *values)
{
	const char *key;
	const size_t bytes = option_key(setting, &key);
	for (int index = AXIS_OPTION_START;
	     index < count && strncmp(values[index], "--", strlen("--")) == 0;
	     index++) {
		const char *candidate;
		const char *value = strchr(values[index], '=');
		if (option_key(values[index], &candidate) == bytes &&
		    strncmp(key, candidate, bytes) == 0 &&
		    (value == NULL ||
		     strcmp(strchr(setting, '='), value) != 0)) {
			(void)fprintf(
				stderr,
				"axes refused: exact reference requires %s; conflicting override %s\n",
				setting, values[index]);
			return true;
		}
	}
	return false;
}

/* --axes=off: the raw engine defaults with nothing inserted (stage 3's gates
 * and references); the argv without that word. */
#define AXES_OPTION "--axes="
#define AXES_OFF "--axes=off"

static bool axes_off_expand(int count, char **values, int off_index,
			    struct axis_arguments_record *result)
{
	char **const expanded =
		(char **)calloc((size_t)count, sizeof(*expanded));
	char *const storage = malloc(1u);
	if (expanded == NULL || storage == NULL) {
		free((void *)expanded);
		free(storage);
		return false;
	}
	int kept = 0;
	for (int index = 0; index < count; index++)
		if (index != off_index)
			expanded[kept++] = values[index];
	result->values = expanded;
	result->count = kept;
	result->storage = storage;
	return true;
}

/* The live expansions' storage, where every word an axis inserted lies (axis_word_inserted): each expansion's from
 * axis_expand to axis_arguments_free. A full table records no more, and its words then read as the user's. */
#define LIVE_EXPANSIONS_MOST 8u
static struct {
	uintptr_t first, end;
} live_expansions[LIVE_EXPANSIONS_MOST];

bool axis_word_inserted(const char *word)
{
	const uintptr_t at = (uintptr_t)word;
	for (unsigned index = 0; index < LIVE_EXPANSIONS_MOST; index++)
		if (at >= live_expansions[index].first &&
		    at < live_expansions[index].end)
			return true;
	return false;
}

static void live_expansion_record(const char *storage, size_t bytes)
{
	for (unsigned index = 0; index < LIVE_EXPANSIONS_MOST; index++)
		if (live_expansions[index].end == 0u) {
			live_expansions[index].first = (uintptr_t)storage;
			live_expansions[index].end = (uintptr_t)storage + bytes;
			return;
		}
}

static void live_expansion_drop(const char *storage)
{
	for (unsigned index = 0; index < LIVE_EXPANSIONS_MOST; index++)
		if (live_expansions[index].first == (uintptr_t)storage)
			live_expansions[index].first =
				live_expansions[index].end = 0u;
}

bool scheduling_help_asked(int count, char *const *values)
{
	return count == AXIS_OPTION_START + 1 &&
	       strcmp(values[1], "serve") == 0 &&
	       strcmp(values[AXIS_OPTION_START], "--help-scheduling") == 0;
}

/* The front's width overrides the row's, including on a BATCH rerun. A narrower width given by hand
 * leaves out the upper pass and its join. Explicit math and join options still go through admission. */
static unsigned front_settings(const struct model_split_support *split,
			       bool card, bool serving,
			       struct axis_arguments_record *result,
			       char *words, char **expanded)
{
	const bool fast =
		strcmp(result->choice->value[AXIS_EXACTNESS], "fast") == 0;
	if (split == NULL || split->front_card_key == NULL || (!card && !fast))
		return 0;
	bool given = false;
	const char *const rows = final_value("--wide_rows=", result->choice,
					     serving, result->explicit_count,
					     result->explicit_values, &given);
	const bool wide = !given || strtoul(rows, NULL, AXIS_DECIMAL_BASE) ==
					    split->front_rows;
	/* Explicit sharing applies only on the BATCH pass of a serve. */
	const char *const share = final_value(
		"--prefill_shared_chunks=", result->choice, serving,
		result->explicit_count, result->explicit_values, &given);
	const char *const batch =
		serving && share != NULL &&
				strtoul(share, NULL, AXIS_DECIMAL_BASE) != 0 ?
			final_value("--batch_rows=", result->choice, serving,
				    result->explicit_count,
				    result->explicit_values, &given) :
			NULL;
	const bool sharing = batch != NULL &&
			     strtoul(batch, NULL, AXIS_DECIMAL_BASE) != 0;
	const uint32_t math = card ? split->front_card_fast : split->front_fast;
	const struct {
		const char *key;
		uint32_t value;
	} settings[] = { { "--wide_rows=", split->front_rows },
			 { fast ? split->front_math_key : NULL,
			   wide ? math : math & ~split->front_upper },
			 { fast && wide && !sharing ? "--prefill_join_tail=" :
						      NULL,
			   PREFILL_JOIN_UPPER } };
	_Static_assert(sizeof(settings) / sizeof(settings[0]) ==
			       AXIS_FRONT_WORDS,
		       "front word storage");
	for (unsigned index = 0; index < AXIS_FRONT_WORDS; index++) {
		const char *const key = settings[index].key;
		if (key == NULL || explicit_key(key, result->explicit_count,
						result->explicit_values))
			continue;
		if (key == split->front_math_key && !wide)
			result->dropped_bit = math & split->front_upper;
		char *const word = words + (size_t)result->front_count *
						   AXIS_BOUND_WORD_BYTES;
		(void)snprintf(word, AXIS_BOUND_WORD_BYTES, "%s%u", key,
			       settings[index].value);
		expanded[AXIS_OPTION_START + result->front_count++] = word;
	}
	return result->front_count;
}

bool axis_expand(int count, char **values, struct axis_arguments_record *result)
{
	if (result == NULL || count < 1 || values == NULL)
		return false;
	/* the run's model, before any of its tables is read */
	model_chosen_resolve(count, values);
	struct batch_rerun rerun;
	if (!batch_rerun_take(&rerun))
		return false;
	*result = (struct axis_arguments_record){ .count = count,
						  .values = values,
						  .explicit_count = count,
						  .explicit_values = values,
						  .weight_family = "original" };
	int off_index = 0;
	for (int index = AXIS_OPTION_START;
	     index < count && strncmp(values[index], "--", strlen("--")) == 0;
	     index++) {
		if (strncmp(values[index], AXES_OPTION, strlen(AXES_OPTION)) ==
		    0) {
			if (strcmp(values[index], AXES_OFF) != 0 ||
			    off_index != 0) {
				(void)fputs(
					"axes: --axes takes only off, once\n",
					stderr);
				return false;
			}
			off_index = index;
			continue;
		}
		const int axis = axis_option(values[index]);
		if (axis < 0)
			continue;
		if (result->selected[axis] != NULL) {
			(void)fprintf(stderr, "axes: duplicate --%s\n",
				      axis_domains[axis].name);
			return false;
		}
		const char *value =
			values[index] + strlen(axis_domains[axis].prefix);
		for (size_t entry = 0; entry < axis_domains[axis].count;
		     entry++)
			if (strcmp(value, axis_domains[axis].values[entry]) ==
			    0)
				result->selected[axis] =
					axis_domains[axis].values[entry];
		if (result->selected[axis] == NULL) {
			(void)fprintf(
				stderr,
				"axes: invalid --%s value; see anemone help axes\n",
				axis_domains[axis].name);
			return false;
		}
		result->selected_count++;
	}
	if (off_index != 0 && result->selected_count != 0) {
		(void)fputs("axes refused: --axes=off takes no axis flag\n",
			    stderr);
		return false;
	}
	if (off_index != 0)
		return rerun_unused(&rerun, "--axes=off") &&
		       axes_off_expand(count, values, off_index, result);
	/* Stage 3: without an axis flag, generate and serve take the split's
	 * all-balanced row (its base), capture as generate; other commands insert nothing. */
	if (count < AXIS_OPTION_START || scheduling_help_asked(count, values) ||
	    (strcmp(values[1], "generate") != 0 &&
	     strcmp(values[1], "capture") != 0 &&
	     strcmp(values[1], "serve") != 0))
		return rerun_unused(&rerun, "not a serve") &&
		       result->selected_count == 0;
	/* The table is keyed on (split, weight family): an explicit --placement names the split, --weights alone its
	 * family's default split (EXL3: TP4_EXL3), as the parser resolves them later. */
	int option_end = AXIS_OPTION_START;
	const char *split = NULL, *weights = NULL;
	for (; option_end < count &&
	       strncmp(values[option_end], "--", strlen("--")) == 0;
	     option_end++) {
		if (strncmp(values[option_end], AXIS_PLACEMENT_OPTION,
			    strlen(AXIS_PLACEMENT_OPTION)) == 0)
			split = values[option_end] +
				strlen(AXIS_PLACEMENT_OPTION);
		if (strncmp(values[option_end], AXIS_WEIGHTS_OPTION,
			    strlen(AXIS_WEIGHTS_OPTION)) == 0)
			weights = values[option_end] +
				  strlen(AXIS_WEIGHTS_OPTION);
	}
	/* A value that names no family is refused as such, before any family check. */
	if (weights != NULL && strcmp(weights, "original") != 0 &&
	    strcmp(weights, "exl3") != 0) {
		(void)fprintf(
			stderr,
			"axes refused: --weights=%s is not original or exl3\n",
			weights);
		return false;
	}
	/* a model without an EXL3 split (exl3_split NULL) takes its default split, whose family then refuses */
	if (split == NULL)
		split = weights != NULL && strcmp(weights, "exl3") == 0 &&
					profiles()->exl3_split != NULL ?
				profiles()->exl3_split :
				profiles()->default_split;
	const bool serving = strcmp(values[1], "serve") == 0;
	const struct model_split_support *const share_split =
		borrowed_rows_support(split);
	const bool front_card =
		share_split != NULL && share_split->front_card_key != NULL &&
		explicit_key(share_split->front_card_key, count, values);
	/* The separate card needs the BATCH decoder cap. Capture has a single session and no BATCH heads. */
	if (front_card && result->selected[AXIS_CONCURRENCY] == NULL &&
	    strcmp(values[1], "capture") != 0)
		result->selected[AXIS_CONCURRENCY] = "multiple";
	result->choice = split_row(result, split);
	if (result->choice == NULL && result->selected_count == 0)
		return rerun_unused(
			&rerun,
			"a split without a table"); /* it keeps its raw defaults */
	if (result->choice == NULL) {
		selection_log(result, stderr);
		(void)fprintf(
			stderr,
			"axes refused: GPU split %s has no axis table; the tables are %s.\n",
			split, profiles()->split_names);
		return false;
	}
	if (weights != NULL &&
	    strcmp(weights, result->choice->weight_family) != 0) {
		selection_log(result, stderr);
		(void)fprintf(
			stderr,
			"axes refused: --weights=%s conflicts with GPU split %s, whose table runs %s weights\n",
			weights, split, result->choice->weight_family);
		return false;
	}
	result->weight_family = result->choice->weight_family;
	result->gpu_split = split;
	/* a split on another's rows may refuse one that the other runs (axis_exact_refusal) */
	const char *const hold = row_hold(result->choice, split);
	if (hold[0] != '\0') {
		selection_log(result, stderr);
		(void)fprintf(stderr, "axes refused: %s\n", hold);
		return false;
	}
	/* A set that holds a most session count (TP4_EXL3 BATCH's 32) applies where the user's --session_slots is at
	 * most that count, or max (the default: the fit's count up to it); above it the serve runs the row's
	 * concurrency=balanced row, thin steps for as many sessions as fit, and startup says how many fit. */
	const unsigned slots = serving ? slots_given(count, values) : 0u;
	const unsigned slots_most = serving && slots != AXIS_SLOTS_FIT ?
					    result->choice->serve_slots_most :
					    0u;
	const bool above_set = slots_most != 0u && slots > slots_most;
	/* up to it, above one BATCH step's sessions: thin steps only where the parser refuses the set beside the user's
	 * words, or the cards do not hold the count with it (thin_if_refused, then the rerun) */
	const bool above_step = slots_most != 0u && !above_set &&
				slots > STEP_BATCH_MAXIMUM_SESSIONS;
	result->batch_refused = above_step && rerun.kind == BATCH_RERUN_THIN;
	result->thin_if_refused = above_step && !result->batch_refused;
	if (above_set || result->batch_refused) {
		if (result->batch_refused)
			rerun.kind = BATCH_RERUN_NONE; /* used */
		result->slots_unmet = result->choice;
		result->choice = balanced_row(result->choice);
		if (result->choice == NULL || result->choice->hold[0] != '\0')
			return false;
	} else if (serving && result->slots_unmet == NULL &&
		   strcmp(result->choice->value[AXIS_CONCURRENCY],
			  "balanced") == 0) {
		/* concurrency=balanced: its split's multiple row's set where that holds cli_fit.c
		 * batch_least_over_thin's (cli_run.c batch_auto_after_fit reruns the command for it, which serves as
		 * many as BATCH fits), or where an explicit count thin steps do not hold is one the set holds
		 * (batch_auto_explicit); not where the user's own words already choose BATCH or a pipeline depth BATCH
		 * refuses, give an order-changing rung's key (order_key_given), or one session */
		const struct axis_choice *const batch =
			batch_row(result->choice);
		bool by_user = false;
		const char *const depth =
			batch != NULL ?
				final_value("--pipeline_steps=", result->choice,
					    serving, count, values, &by_user) :
				NULL;
		const bool one = rerun.kind == BATCH_RERUN_BATCH &&
				 rerun.floor == 1u;
		const bool eligible =
			batch != NULL &&
			(!one || (share_split != NULL &&
				  share_split->wide_map != NULL &&
				  result->selected[AXIS_CONCURRENCY] == NULL &&
				  slots == AXIS_SLOTS_FIT)) &&
			!explicit_key("--batch_rows=", count, values) &&
			!(by_user && depth != NULL &&
			  strcmp(depth, "1") != 0) &&
			!order_key_given(result->choice, serving, count,
					 values) &&
			(slots == AXIS_SLOTS_FIT ||
			 (slots >= AXIS_BATCH_AUTO_LEAST_SESSIONS &&
			  slots <= batch->serve_slots_most));
		/* a rerun word where none applies is refused, named; without one the row goes on as it is */
		if (!eligible &&
		    !rerun_unused(
			    &rerun,
			    "no BATCH set, one session, explicit BATCH knobs, an order-changing rung's key or a "
			    "pipeline depth BATCH refuses"))
			return false;
		if (eligible && rerun.kind == BATCH_RERUN_BATCH &&
		    rerun.floor > batch->serve_slots_most &&
		    !rerun_unused(&rerun, "more sessions than BATCH serves"))
			return false;
		const bool open = eligible &&
				  fallback_open(batch, count, values);
		if (eligible && rerun.kind == BATCH_RERUN_BATCH &&
		    rerun.fallback && !open &&
		    !rerun_unused(&rerun,
				  "no BATCH fallback knobs left to the row"))
			return false;
		if (eligible && batch_oracle_parse && batch_oracle_fallback &&
		    !open)
			return false; /* the oracle's child: no fallback knobs, so it answers 0 */
		if (eligible && rerun.kind == BATCH_RERUN_BATCH) {
			result->choice = batch;
			result->batch_floor = rerun.floor;
			result->batch_back = rerun.back;
			result->batch_count_asked = slots != AXIS_SLOTS_FIT;
			result->batch_over_rung = rerun.over_rung;
			result->batch_wide = rerun.wide;
			result->batch_fallback = rerun.fallback;
		} else if (eligible && batch_oracle_parse) {
			/* the oracle's child: BATCH's fit, no rerun of its own */
			result->choice = batch;
			result->batch_wide = batch_oracle_wide;
			result->batch_fallback = batch_oracle_fallback;
		} else if (eligible && rerun.kind == BATCH_RERUN_NONE) {
			result->batch_auto = batch;
			result->batch_fallback = open;
		}
		rerun.kind = BATCH_RERUN_NONE; /* used */
	}
	if (!rerun_unused(&rerun, "not a concurrency=balanced serve"))
		return false;
	const char *settings = command_settings(result->choice, serving);
	const char *serve = serving ? result->choice->serve_settings : "";
	const size_t settings_bytes = strlen(settings),
		     serve_bytes = strlen(serve);
	/* "settings\nserve\0", then the words the bounds write. */
	const size_t words_bytes =
		(size_t)AXIS_BOUND_WORDS_MOST * AXIS_BOUND_WORD_BYTES;
	const size_t separators = sizeof("\n") + words_bytes;
	if (settings_bytes > (size_t)INT_MAX - separators ||
	    serve_bytes > (size_t)INT_MAX - separators - settings_bytes) {
		return false;
	}
	const size_t bytes = settings_bytes + serve_bytes + separators;
	if (count > INT_MAX - (int)bytes) {
		return false;
	}
	char *storage = malloc(bytes);
	char **expanded =
		(char **)calloc((size_t)count + bytes + 1u, sizeof(*expanded));
	if (storage == NULL || expanded == NULL) {
		free(storage);
		free((void *)expanded);
		return false;
	}
	memcpy(storage, settings, settings_bytes);
	storage[settings_bytes] = '\n';
	memcpy(storage + settings_bytes + 1u, serve, serve_bytes);
	storage[settings_bytes + 1u + serve_bytes] = '\0';
	char *const words = storage + settings_bytes + 1u + serve_bytes + 1u;
	unsigned words_used = front_settings(share_split, front_card, serving,
					     result, words, expanded);
	result->inserted_count = words_used;
	/* a BATCH rerun (or its oracle) with the row's fallback knobs: those words the user's own, behind the user's
	 * options (fallback_open bounds them), so every knob check below reads them */
	char **given = NULL;
	if (result->batch_fallback && result->batch_auto == NULL) {
		given = (char **)calloc((size_t)count +
						AXIS_FALLBACK_WORDS_MOST + 1u,
					sizeof(*given));
		if (given == NULL) {
			free(storage);
			free((void *)expanded);
			return false;
		}
		memcpy((void *)given, (const void *)values,
		       (size_t)option_end * sizeof(*given));
		int given_count = option_end;
		for (const char *line = result->choice->batch_fallback;
		     line[0] != '\0'; line = next_word(line)) {
			char *const word =
				words +
				(size_t)(words_used++ * AXIS_BOUND_WORD_BYTES);
			memcpy(word, line, strcspn(line, "\n"));
			word[strcspn(line, "\n")] = '\0';
			given[given_count++] = word;
		}
		memcpy((void *)(given + given_count),
		       (const void *)(values + option_end),
		       (size_t)(count - option_end) * sizeof(*given));
		count += given_count - option_end;
		option_end = given_count;
		values = given;
	}
	int expanded_count = AXIS_OPTION_START + (int)result->front_count;
	expanded[0] = values[0];
	expanded[1] = values[1];
	char *save = NULL;
	for (char *setting = strtok_r(storage, "\n", &save); setting != NULL;
	     setting = strtok_r(NULL, "\n", &save)) {
		if (result->selected[AXIS_EXACTNESS] != NULL &&
		    strcmp(result->selected[AXIS_EXACTNESS], "exact") == 0 &&
		    reference_setting_conflicts(setting, count, values)) {
			free((void *)given);
			free((void *)expanded);
			free(storage);
			return false;
		}
		if (explicit_key(setting,
				 AXIS_OPTION_START + (int)result->front_count,
				 expanded) ||
		    names_other_cards(split, setting) ||
		    (serving &&
		     split_key_taken(split, result->choice, setting)))
			continue;
		const char *const here =
			split_word(split, result->choice, setting);
		if (here != NULL && words_used < AXIS_BOUND_WORDS_MOST)
			setting =
				memcpy(words + (size_t)(words_used++ *
							AXIS_BOUND_WORD_BYTES),
				       here, strlen(here) + 1u);
		/* Each declared bound on the final values (bound_setting). */
		struct bound_outcome bound;
		if (bound_setting(result->choice, serving, setting, count,
				  values, &bound) &&
		    strcmp(bound.word, setting) != 0) {
			if (words_used == AXIS_BOUND_WORDS_MOST) {
				free((void *)given);
				free((void *)expanded);
				free(storage);
				return false;
			}
			setting =
				memcpy(words + (size_t)(words_used++ *
							AXIS_BOUND_WORD_BYTES),
				       bound.word, strlen(bound.word) + 1u);
		}
		/* a BATCH rerun (or its oracle) at wide rows: AXIS_BATCH_WIDE_SETTING in place of the set's */
		static const char wide_key[] = "--wide_rows=";
		if (result->batch_wide &&
		    strncmp(setting, wide_key, strlen(wide_key)) == 0 &&
		    words_used < AXIS_BOUND_WORDS_MOST)
			setting =
				memcpy(words + (size_t)(words_used++ *
							AXIS_BOUND_WORD_BYTES),
				       AXIS_BATCH_WIDE_SETTING,
				       sizeof(AXIS_BATCH_WIDE_SETTING));
		if (!explicit_key(setting, count, values) &&
		    !yields_to_batch(setting, count, values)) {
			expanded[expanded_count++] = setting;
			result->inserted_count++;
		}
	}
	bool given_share = false;
	const char *const share =
		serving && share_split != NULL &&
				share_split->focus_shares != NULL ?
			final_value("--prefill_focus_share=", result->choice,
				    serving, count, values, &given_share) :
			NULL;
	bool given_batch = false;
	const char *const batch =
		serving && share_split != NULL &&
				share_split->batch_words != NULL ?
			final_value("--batch_rows=", result->choice, serving,
				    count, values, &given_batch) :
			NULL;
	const struct axis_split_word *const sets[] = {
		split_words(split),
		given_share && share != NULL &&
				strtoul(share, NULL, AXIS_DECIMAL_BASE) ==
					PREFILL_FOCUS_SHARE ?
			share_split->focus_shares :
		batch != NULL && strtoul(batch, NULL, AXIS_DECIMAL_BASE) != 0 ?
			share_split->batch_words :
			NULL
	};
	for (size_t set = 0; set < sizeof(sets) / sizeof(sets[0]); set++)
		/* the words the split takes with these axis values */
		for (const struct axis_split_word *own = sets[set];
		     serving && own != NULL && own->here != NULL; own++)
			if (own->word == NULL &&
			    split_word_taken(own, result->choice) &&
			    !explicit_key(own->here, count, values) &&
			    words_used < AXIS_BOUND_WORDS_MOST) {
				expanded[expanded_count++] = memcpy(
					words + (size_t)(words_used++ *
							 AXIS_BOUND_WORD_BYTES),
					own->here, strlen(own->here) + 1u);
				result->inserted_count++;
			}
	for (int index = AXIS_OPTION_START; index < count; index++)
		if (index >= option_end || axis_option(values[index]) < 0)
			expanded[expanded_count++] = values[index];
	free((void *)given);
	result->values = expanded;
	result->count = expanded_count;
	result->storage = storage;
	live_expansion_record(storage, bytes);
	return true;
}

void axis_arguments_free(struct axis_arguments_record *arguments)
{
	if (arguments->storage != NULL) {
		live_expansion_drop(arguments->storage);
		free((void *)arguments->values);
		free(arguments->storage);
	}
	*arguments = (struct axis_arguments_record){ 0 };
}

void axis_log(const struct axis_arguments_record *arguments, FILE *stream)
{
	if (arguments == NULL || arguments->choice == NULL)
		return; /* run_program may run with no expansion */
	selection_log(arguments, stream);
	const struct axis_choice *choice = arguments->choice;
	(void)fprintf(stream, "axes gpu_split=%s tuple=%s/%s/%s/%s\n",
		      arguments->gpu_split, choice->value[AXIS_CATEGORY],
		      choice->value[AXIS_EXACTNESS],
		      choice->value[AXIS_CONCURRENCY],
		      choice->value[AXIS_FOCUS]);
	(void)fprintf(stream, "axes class=%s\n",
		      row_class(choice, arguments->gpu_split));
	if (arguments->batch_floor != 0u)
		(void)fprintf(
			stream,
			"axes concurrency=balanced: the %s row's BATCH set, rerun for %s%u session%s%s%s\n",
			choice->value[AXIS_CONCURRENCY],
			arguments->batch_count_asked ? "the " : "at least ",
			arguments->batch_floor,
			arguments->batch_floor == 1u ? "" : "s",
			arguments->batch_count_asked ?
				" --session_slots asks for" :
			arguments->batch_over_rung ?
				", the least taken over the first run's fit ladder rung" :
				"",
			arguments->batch_fallback ?
				", with its fallback knobs as given ones (the set alone holds fewer)" :
				"");
	else if (arguments->batch_auto != NULL) {
		const struct model_split_support *const split =
			borrowed_rows_support(arguments->gpu_split);
		(void)fprintf(
			stream,
			"axes concurrency=balanced: thin steps; 2 to %u sessions take the multiple row's BATCH set "
			"(the command reruns once its fit resolves them)%s\n",
			arguments->batch_auto->serve_slots_most,
			arguments->selected[AXIS_CONCURRENCY] == NULL &&
					split != NULL &&
					split->wide_map != NULL ?
				"; also a tie at one at 2048 rows on the wide map" :
				"");
	}
	if (arguments->batch_refused)
		(void)fputs(
			"axes concurrency=multiple: BATCH was asked for, but its set was refused beside this "
			"command's words or does not hold its sessions (the line above says which): thin steps, the "
			"concurrency=balanced row\n",
			stream);
	for (unsigned index = 0; index < arguments->inserted_count; index++)
		(void)fprintf(stream, "axes set %s\n",
			      arguments->values[AXIS_OPTION_START + index]);
	for (const char *line = arguments->batch_fallback &&
						arguments->batch_auto == NULL ?
					choice->batch_fallback :
					"";
	     line[0] != '\0'; line = next_word(line))
		(void)fprintf(stream, "axes fallback %.*s\n",
			      (int)strcspn(line, "\n"), line);
	sources_log(arguments, stream);
	(void)fputs(
		arguments->selected[AXIS_EXACTNESS] != NULL &&
				strcmp(arguments->selected[AXIS_EXACTNESS],
				       "exact") == 0 ?
			"axes: exact reference recipe values are required; unsupported overrides refuse.\n" :
			"axes: explicit low-level knobs override these settings; "
			"measurements apply to the recorded recipe.\n",
		stream);
}

static void settings_help(FILE *stream, const char *label, const char *settings)
{
	(void)fprintf(stream, "  %s:\n", label);
	if (settings[0] == '\0') {
		(void)fputs("    (none)\n", stream);
		return;
	}
	for (const char *argument = settings; argument[0] != '\0';) {
		const char *end = strchr(argument, '\n');
		const size_t bytes = end != NULL ? (size_t)(end - argument) :
						   strlen(argument);
		(void)fputs("    ", stream);
		(void)fwrite(argument, 1u, bytes, stream);
		(void)fputc('\n', stream);
		if (end == NULL)
			break;
		argument = end + 1;
	}
}

/* Help shows rows of one split with one plan together, keeping every distinct
 * evidence scope attached to that plan. */
static bool same_help(const struct axis_choice *left,
		      const struct axis_choice *right)
{
	return strcmp(left->gpu_split, right->gpu_split) == 0 &&
	       same_plan(left, right, true) && same_plan(left, right, false) &&
	       strcmp(left->evidence, right->evidence) == 0;
}

static void choices_help(FILE *stream, bool available)
{
	for (size_t entry = 0; entry < profiles()->choice_count; entry++) {
		const struct axis_choice *choice = &profiles()->choices[entry];
		if ((choice->hold[0] == '\0') != available)
			continue;
		bool shown = false;
		for (size_t prior = 0; !shown && prior < entry; prior++)
			shown = same_help(choice, &profiles()->choices[prior]);
		if (shown)
			continue;
		(void)fprintf(stream, "\ngpu_split=%s weight_family=%s\n",
			      choice->gpu_split, choice->weight_family);
		for (size_t other = entry; other < profiles()->choice_count;
		     other++) {
			const struct axis_choice *candidate =
				&profiles()->choices[other];
			if (same_help(choice, candidate))
				(void)fprintf(
					stream, "  %s / %s / %s / %s [%s]\n",
					candidate->value[AXIS_CATEGORY],
					candidate->value[AXIS_EXACTNESS],
					candidate->value[AXIS_CONCURRENCY],
					candidate->value[AXIS_FOCUS],
					candidate->buckets);
		}
		(void)fprintf(stream, "  class: %s\n", choice->error_class);
		if (!available) {
			(void)fprintf(stream,
				      "  unavailable: %s\n  evidence: %s\n",
				      choice->hold, choice->evidence);
			(void)fputs(
				"  No settings are applied for a held tuple.\n",
				stream);
			continue;
		}
		(void)fputs(
			"  Settings: one argv token per indented line; spaces stay in the token.\n",
			stream);
		settings_help(stream, "serve base", choice->settings);
		settings_help(stream, "generate base",
			      command_settings(choice, false));
		settings_help(stream, "serve additions",
			      choice->serve_settings);
		(void)fprintf(stream, "  evidence: %s\n", choice->evidence);
	}
}

/* The GPU splits that run another split's rows (gpu_splits.h axes_of) and each one's own words there */
static void borrowed_rows_help(FILE *stream)
{
	(void)fputs(
		"\nGPU splits on another split's rows: its base above and its choices below, with these\n"
		"words of their own (a word given wins; the start prints the words it takes):\n",
		stream);
	for (uint32_t split = 0; split < GPU_SPLITS; split++) {
		if (gpu_splits[split].axes_of == NULL)
			continue;
		(void)fprintf(stream, "\n%s, on the rows of %s:\n",
			      gpu_splits[split].name,
			      gpu_splits[split].axes_of);
		if (rows_of_other_cards(&gpu_splits[split]))
			(void)fputs(
				"  no --card_order and no --layout: its four cards and its cuts are its own\n",
				stream);
		const struct model_split_support *const support =
			borrowed_rows_support(gpu_splits[split].name);
		if (support != NULL && support->front_card_key != NULL)
			(void)fprintf(
				stream,
				"  %sN or exactness=fast gives --wide_rows=%u\n"
				"  exactness=fast gives %s%u (%u with %sN) and --prefill_join_tail=%u\n"
				"  fewer rows omit bit %u and the join\n",
				support->front_card_key, support->front_rows,
				support->front_math_key, support->front_fast,
				support->front_card_fast,
				support->front_card_key,
				(unsigned)PREFILL_JOIN_UPPER,
				support->front_upper);
		if (support != NULL && support->wide_map != NULL)
			(void)fputs(
				"  on the 3.25 bpw map, fast serve fits 4096 then 2048 rows to keep sessions\n"
				"  a tie at one at 2048 rows takes BATCH unless --concurrency is given\n",
				stream);
		for (const struct axis_split_word *own =
			     split_words(gpu_splits[split].name);
		     own != NULL && own->here != NULL; own++)
			(void)fprintf(
				stream, "  %s%s%s%s%s%s%s\n", own->here,
				own->word != NULL ? " in place of " :
						    " (serve only)",
				own->word != NULL ? own->word : "",
				own->focus != NULL ? ", focus=" : "",
				own->focus != NULL ? own->focus : "",
				own->concurrency != NULL ? ", concurrency=" :
							   "",
				own->concurrency != NULL ? own->concurrency :
							   "");
	}
}

int help_axes(FILE *stream)
{
	(void)fputs(
		"Axes on generate/serve. --placement picks the GPU split (default pp5); each split has its own table.\n"
		"Each selected axis value adds its knob set to the split's base (below); each knob belongs to one\n"
		"axis. An unset axis takes balanced, so a generate or serve without axis flags runs the split's\n"
		"all-balanced row. No set pins the context or the slots: by default every session has 1M\n"
		"context and serve takes as many sessions as fit (--session_slots=max), up to the split's served\n"
		"bound. TP4_EXL3's concurrency=multiple runs BATCH up to --session_slots=32 (max: the fit's\n"
		"count up to 32; above it its concurrency=balanced row), 8 sessions a step, more of them in turns;\n"
		"a concurrency=balanced serve runs it where BATCH fits at least as many sessions as thin steps\n"
		"and 2, or at max a full step of 8 (on the elastic pool, and on the static one from 32,768 tokens\n"
		"on); the command reruns once, and BATCH then serves as many as it fits.\n"
		"--axes=off runs the raw engine defaults with nothing inserted.\n"
		"Explicit low-level knobs win in either order; ordinary admission still applies.\n"
		"Exact selects the split's reference recipe, one session (PP5: text/C1 serial M1; TP4_EXL3: exact\n"
		"shaping on quantized weights, not official-exact); conflicting recipe knobs refuse. Use\n"
		"--placement=tp4_exl3 with EXL3; --placement=tp4_a4nx runs its engine on an A4NX map (fast and\n"
		"lossy: golden 435 at R=6 top-1 93.89 %, PPL 1.0996x of exact; no exact row). Original single-user\n"
		"decode is\n"
		"fastest on --placement=tp4_pro. Named presets and preset aliases are removed.\n"
		"\nExamples (replace the uppercase message/table/weight paths):\n"
		"  anemone generate --placement=tp4_exl3 --category=code "
		"--exactness=balanced --concurrency=single --focus=decode "
		"MESSAGES TABLES WEIGHTS\n"
		"  anemone serve --placement=tp4_exl3 --category=code "
		"--exactness=balanced --concurrency=multiple --focus=decode --context_tokens=65536\n"
		"    --session_slots=8 TABLES WEIGHTS\n"
		"  anemone help knobs draft_\n",
		stream);
	for (unsigned axis = 0; axis < AXIS_COUNT; axis++) {
		(void)fprintf(stream, "  --%s=", axis_domains[axis].name);
		for (size_t value = 0; value < axis_domains[axis].count;
		     value++)
			(void)fprintf(stream, "%s%s", value == 0 ? "" : "|",
				      axis_domains[axis].values[value]);
		(void)fprintf(stream, "\n    %s\n", axis_domains[axis].meaning);
	}
	for (size_t tier = 0; tier < profiles()->tier_count; tier++)
		(void)fprintf(
			stream, "\nexactness=%s: %s\n%s%s\n",
			profiles()->tiers[tier].name,
			profiles()->tiers[tier].error_class,
			profiles()->tiers[tier].hold[0] != '\0' ? "HOLD: " : "",
			profiles()->tiers[tier].hold);
	(void)fputs("\nFast error-budget proposal:\n", stream);
	(void)fputs(profiles()->quality_budget_text, stream);
	(void)fputs(
		"\nAll-balanced is the intended general-purpose recommendation; its admission and\n"
		"mixed-user/C1-C8 qualification are stated below. A run without an axis flag is\n"
		"all-balanced: its split's base below (--axes=off runs the raw engine defaults).\n"
		"Tuple order below: category / exactness / concurrency / focus.\n"
		"Equal settings with the same scoped evidence are shown once.\n",
		stream);
	(void)fputs(
		"\nEach split's base (no axis flag, or a knob no set gives):\n",
		stream);
	for (size_t entry = 0; entry < profiles()->base_count; entry++) {
		const struct axis_base *const base = &profiles()->bases[entry];
		(void)fprintf(
			stream,
			"\n%s, from %s:\n%s\n  over the raw defaults: %s\n",
			base->gpu_split, base->route, base->settings,
			base->raw_defaults);
	}
	borrowed_rows_help(stream);
	(void)fputs("\nRunnable axis choices:\n", stream);
	choices_help(stream, true);
	(void)fputs("\nHeld axis choices:\n", stream);
	choices_help(stream, false);
	(void)fputs(
		"\nRetained route proposals (held metadata; never inserted settings):\n",
		stream);
	for (size_t entry = 0; entry < profiles()->retained_route_count;
	     entry++) {
		const struct axis_retained_route *route =
			&profiles()->retained_routes[entry];
		(void)fprintf(stream,
			      "\n%s weight_family=%s\n  proposed: %s\n"
			      "  branch control: %s\n  old fallback: %s\n"
			      "  constraints: %s\n  HOLD: %s\n",
			      route->name, route->weight_family,
			      route->proposed_axes, route->knob,
			      route->fallback, route->constraints, route->hold);
	}
	return ferror(stream) != 0 ? 1 : 0;
}
