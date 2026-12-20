/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_registry_test: models/model_registry.h over the build's model list (model_list.c), of any count (none in
 * make no_models), and the tests' function model (test_function_model.h) beside it: the check passes on the build's
 * list and with the test model registered, and refuses an entry without a descriptor or table, an options table
 * without a call the cli makes (the build's model's, planted), an empty or too long name and a repeated folder or pack
 * model name, one error line each, and passes an entry with no options table (the test model's); the lookups by pack
 * model name and folder name
 * and the default (NULL with no model); the prompt formats' check refuses a planted repeated name, an end of
 * reasoning whose length is not its own, an effort above MODEL_PROMPT_MOST_EFFORT and a checkpoint naming no format
 * of the list, and the lookups by format name; the pre-tokenizers' check refuses a planted repeated kind and a generic
 * class bit of a kind's own; the select's checkpoint rule refuses a planted second checkpoint naming another format
 * than the run took (with a model in the build: the rule finds the run's format in the build's list). The planted
 * entries, formats and pre-tokenizers are the test model's.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "common/status.h"
#include "models/model_options.h"
#include "models/model_registry.h"
#include "support/test_function_model.h"
#include "support/test_pretokenizer.h"
#include "support/test_prompt_format.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define PACK_DIGEST 0x1214u
#define PACK_BYTES 4096u
#define LONG_NAME_BYTES (PACK_MODEL_NAME_CAPACITY + 1u)
#define REPEATS \
	2u /* the planted cases that repeat a name of the first entry (it stands beside them) */

static int failures;

static void expect(bool condition, const char *description)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", description);
		failures++;
	}
}

int main(void)
{
	expect(model_registry_check() == STATUS_OK &&
		       test_function_model_register() == STATUS_OK,
	       "the build's list passes its check, and with the test model registered");
	const struct model_entry *const built = model_registry_default();
	expect(model_list_count == 0 ?
		       built == NULL :
		       built == model_list[0] && built->program != NULL,
	       "the default model is the list's first (none in a build of no model)");
	expect(built == NULL ||
		       (model_registry_find(
				built->descriptor->pack_model_name) == built &&
			model_registry_named(built->descriptor->folder_name) ==
				built &&
			model_registry_program(
				built->descriptor->pack_model_name) ==
				built->program),
	       "the first entry is found by its pack model name and by its folder name");
	const struct model_entry *const first = &test_function_model_entry;
	expect(model_registry_named("no_such_model") == NULL &&
		       model_registry_named(NULL) == NULL &&
		       model_registry_find("No-Such-Model") == NULL,
	       "names this build does not carry find nothing");
	static char long_name[LONG_NAME_BYTES];
	(void)memset(long_name, 'x', sizeof(long_name) - 1u);
	struct model_descriptor same_folder = *first->descriptor,
				same_pack = *first->descriptor,
				empty_folder = *first->descriptor,
				empty_pack = *first->descriptor,
				too_long = *first->descriptor;
	same_pack.folder_name = "another_folder";
	same_folder.pack_model_name = "Another-Model";
	empty_folder.folder_name = "";
	empty_pack.pack_model_name = "";
	too_long.pack_model_name = long_name;
	const struct model_descriptor *const planted[] = {
		&same_folder, &same_pack, &empty_folder, &empty_pack, &too_long
	};
	for (uint32_t index = 0; index < COUNT_OF(planted); index++) {
		struct model_entry entry = *first;
		entry.descriptor = planted[index];
		const struct model_entry *const pair[] = { first, &entry };
		const uint32_t count =
			index < REPEATS ?
				COUNT_OF(pair) :
				1u; /* a repeat needs the first beside it */
		expect(model_registry_check_list(
			       index < REPEATS ? pair : pair + 1, count) ==
			       STATUS_INVALID_ARGUMENT,
		       "a planted repeated, empty or too long name is refused");
	}
	struct model_entry no_table = *first;
	no_table.program = NULL;
	const struct model_entry *const without[] = { &no_table, NULL };
	expect(model_registry_check_list(without, 1u) ==
			       STATUS_INVALID_ARGUMENT &&
		       model_registry_check_list(without + 1, 1u) ==
			       STATUS_INVALID_ARGUMENT,
	       "an entry without a table, or no entry, is refused");
	expect(model_registry_check_list(model_list, 0u) == STATUS_OK,
	       "an empty list passes (a build of no model)");
	struct model_entry no_options = *first;
	no_options.options = NULL;
	const struct model_entry *const optionless[] = { &no_options };
	expect(model_registry_check_list(optionless, 1u) == STATUS_OK,
	       "an entry with no options table passes (the cli refuses its command lines)");
	if (built != NULL && built->options != NULL) {
		struct model_options_operations missing_call = *built->options;
		missing_call.startup_status = NULL;
		struct model_entry without_call = *built;
		without_call.options = &missing_call;
		const struct model_entry *const broken[] = { &without_call };
		expect(model_registry_check_list(broken, 1u) ==
				       STATUS_INVALID_ARGUMENT &&
			       model_registry_check_list(&built, 1u) ==
				       STATUS_OK,
		       "an options table without a call the cli makes is refused, the build's own passes");
	}
	const struct model_prompt_format *const format =
		&test_synthetic_prompt_format;
	expect((built == NULL ||
		model_registry_format(built) ==
			model_prompt_format_named(
				built->checkpoints[0].prompt_format)) &&
		       (model_registry_format(built) != NULL) ==
			       (built != NULL) &&
		       model_prompt_format_named("no_such_format") == NULL &&
		       model_prompt_format_named(NULL) == NULL &&
		       model_registry_format(NULL) == NULL,
	       "the first entry's checkpoint format is found by its name, other names find none");
	struct model_prompt_format long_end = *format, high_effort = *format,
				   many_repairs = *format, no_calls = *format;
	long_end.reasoning_end_bytes++;
	high_effort.effort_highest = MODEL_PROMPT_MOST_EFFORT + 1u;
	/* the repair kinds of the build's default format's calls (none in a build of no model: the synthetic format has
	 * no calls table), planted beyond the most on the synthetic format */
	const struct model_prompt_format *const built_format =
		model_registry_format(built);
	const struct model_tool_calls *const built_calls =
		built_format != NULL ? built_format->calls : NULL;
	struct model_tool_calls calls = built_calls != NULL ?
						*built_calls :
						(struct model_tool_calls){ 0 };
	calls.repair_count = MODEL_PROMPT_MOST_REPAIR_KINDS + 1u;
	many_repairs.calls = &calls;
	no_calls.calls = NULL;
	const struct model_prompt_format
		*const repeated[] = { format, format },
		       *const bad_end[] = { &long_end },
		       *const too_high[] = { &high_effort },
		       *const too_many[] = { &many_repairs },
		       *const without_calls[] = { &no_calls };
	expect((built_calls == NULL ||
		(built_calls->repair_count <= MODEL_PROMPT_MOST_REPAIR_KINDS &&
		 model_registry_check_formats(NULL, 0u, too_many,
					      COUNT_OF(too_many)) ==
			 STATUS_INVALID_ARGUMENT)) &&
		       (built == NULL || built_calls != NULL) &&
		       model_registry_check_formats(NULL, 0u, without_calls,
						    COUNT_OF(without_calls)) ==
			       STATUS_OK,
	       "a format's repair kinds fit the server's count; a planted kind beyond the most is refused, a "
	       "format with no calls passes");
	expect(model_registry_check_formats(
		       model_list, model_list_count, model_prompt_format_list,
		       model_prompt_format_count) == STATUS_OK &&
		       model_registry_check_formats(&first, 1u, &format, 1u) ==
			       STATUS_OK &&
		       model_registry_check_formats(&first, 1u, repeated,
						    COUNT_OF(repeated)) ==
			       STATUS_INVALID_ARGUMENT &&
		       model_registry_check_formats(NULL, 0u, bad_end,
						    COUNT_OF(bad_end)) ==
			       STATUS_INVALID_ARGUMENT &&
		       model_registry_check_formats(NULL, 0u, too_high,
						    COUNT_OF(too_high)) ==
			       STATUS_INVALID_ARGUMENT &&
		       model_registry_check_formats(&first, 1u, too_high, 0u) ==
			       STATUS_INVALID_ARGUMENT,
	       "a planted repeated format, wrong end length, effort above the most or unlisted checkpoint format is "
	       "refused");
	/* the rule finds the run's format in the build's list: the build's model chooses, its checkpoint planted in the
	 * test model's entry beside a second; with no model in the build every checkpoint is refused */
	const struct model_entry *const chooser = built != NULL ? built : first;
	const struct model_checkpoint checkpoints[] = {
		chooser->checkpoints[0],
		{ .release = "second",
		  .display_name = "second",
		  .prompt_format = "no_such_format" }
	};
	struct model_entry two_checkpoints = *first;
	two_checkpoints.checkpoints = checkpoints;
	two_checkpoints.checkpoint_count = COUNT_OF(checkpoints);
	expect(model_registry_checkpoint_check(chooser, &two_checkpoints, 0u) ==
			       (built != NULL ? STATUS_OK :
						STATUS_INVALID_ARGUMENT) &&
		       model_registry_checkpoint_check(chooser,
						       &two_checkpoints, 1u) ==
			       STATUS_INVALID_ARGUMENT &&
		       model_registry_checkpoint_check(chooser,
						       &two_checkpoints,
						       COUNT_OF(checkpoints)) ==
			       STATUS_INVALID_ARGUMENT,
	       "a pack checkpoint naming another format than the run took, or none, is refused");
	static const struct model_checkpoint_pack packs[] = {
		{ PACK_DIGEST, PACK_BYTES }, { PACK_DIGEST + 1u, PACK_BYTES }
	};
	const struct model_checkpoint known[] = { { .release = "first" },
						  { .release = "second",
						    .packs = packs,
						    .pack_count =
							    COUNT_OF(packs) } };
	two_checkpoints.checkpoints = known;
	expect(model_registry_checkpoint(&two_checkpoints, PACK_DIGEST + 1u,
					 PACK_BYTES) == &known[1] &&
		       model_registry_checkpoint(&two_checkpoints, PACK_DIGEST,
						 PACK_BYTES + 1u) == NULL &&
		       model_registry_checkpoint(&two_checkpoints, 0,
						 PACK_BYTES) == NULL &&
		       model_registry_checkpoint(NULL, PACK_DIGEST,
						 PACK_BYTES) == NULL,
	       "a pack's digest and size name its checkpoint, no other does");
	const struct pretokenizer *const own = &test_pretokenizer;
	struct pretokenizer generic_bit = *own;
	generic_bit.kind_classes |= TOKENIZER_CLASS_LETTER;
	const struct pretokenizer *const same_kind[] = { own, own },
					 *const with_generic[] = {
						 &generic_bit
					 };
	expect(model_registry_check_pretokenizers(
		       pretokenizer_list, pretokenizer_count) == STATUS_OK &&
		       model_registry_check_pretokenizers(&own, 1u) ==
			       STATUS_OK &&
		       model_registry_check_pretokenizers(
			       same_kind, COUNT_OF(same_kind)) ==
			       STATUS_INVALID_ARGUMENT &&
		       model_registry_check_pretokenizers(
			       with_generic, COUNT_OF(with_generic)) ==
			       STATUS_INVALID_ARGUMENT,
	       "a planted repeated kind or generic class bit is refused");
	if (failures == 0)
		(void)printf("model_registry_test passed\n");
	return failures == 0 ? 0 : 1;
}
