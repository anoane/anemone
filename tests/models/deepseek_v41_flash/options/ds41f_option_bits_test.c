/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_option_bits_test: a saved session's identity holds the model's knobs marked CHANGES_BITS (option_table.h,
 * cli_run.c). Each row of ds41f_number_options is marked exactly when its catalogue text (tools/cli/KNOBS.md, the
 * help's exactness line) does not promise the same bits on every split:
 *   - a text that begins with "same bits" promises them, unless it goes on to a sum order, to TP4_EXL3 alone or to the
 *     recorded recipes alone;
 *   - a text that begins with "draft-only" speaks of proposals, which a session's text and state do not follow.
 * A failure is one line on the standard output: the knob and its text.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/option_table.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/model_options.h"

#define TEXT_BYTES 512u

/* The knob's exactness text into text; false when the catalogue has no such knob or line. */
static bool exactness_read(const char *option, char text[TEXT_BYTES])
{
	static const char label[] = "  exactness: ";
	const struct model_options_operations *const model =
		&ds41f_options_operations;
	const size_t name_length = strlen(option) - 1u; /* without its "=" */
	for (uint32_t row = 0; row < model->knob_help_count; row++) {
		const struct knob_help *const help = &model->knob_help[row];
		const char *const line = strstr(help->detail, label);
		if (strncmp(help->name, option, name_length) == 0 &&
		    help->name[name_length] == '\0' && line != NULL) {
			const char *const begin = line + strlen(label);
			(void)snprintf(text, TEXT_BYTES, "%.*s",
				       (int)strcspn(begin, "\n"), begin);
			return true;
		}
	}
	return false;
}

int main(void)
{
	static const char *const narrower[] = { "sum order", "TP4_EXL3",
						"recorded" };
	const struct model_options_operations *const model =
		&ds41f_options_operations;
	uint32_t marked = 0, failures = 0;
	for (uint32_t row = 0; row < model->option_count; row++) {
		const struct number_option *const option = &model->options[row];
		const bool is_marked = (option->commands & CHANGES_BITS) != 0;
		char text[TEXT_BYTES] = "no catalogue text";
		const bool is_read = exactness_read(option->name, text);
		bool changes =
			strncmp(text, "same bits", strlen("same bits")) != 0;
		for (uint32_t index = 0;
		     index < sizeof(narrower) / sizeof(narrower[0]); index++)
			changes = changes ||
				  strstr(text, narrower[index]) != NULL;
		changes = changes && strncmp(text, "draft-only",
					     strlen("draft-only")) != 0;
		marked += is_marked ? 1u : 0u;
		if (!is_read || changes != is_marked) {
			(void)printf(
				"FAILED: %s is %smarked CHANGES_BITS: %s\n",
				option->name, is_marked ? "" : "not ", text);
			failures++;
		}
	}
	(void)printf(
		"ds41f_option_bits_test: %u knobs, %u marked, %u failures\n",
		model->option_count, marked, failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
