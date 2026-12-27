/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* model_registry.c: the build's models and prompt formats (model_list.c), their lookup by a pack's model name, a
 * folder's or a format's name, their check, and a run's instance. */
#include "model_registry.h"
#include "model_options.h"

#include <stdio.h>
#include <string.h>

const struct model_entry *model_registry_find(const char *model_name)
{
	if (model_name == NULL ||
	    memchr(model_name, '\0', PACK_MODEL_NAME_CAPACITY) == NULL)
		return NULL;
	for (uint32_t index = 0; index < model_list_count; index++)
		if (strcmp(model_name,
			   model_list[index]->descriptor->pack_model_name) == 0)
			return model_list[index];
	return NULL;
}

const struct model_entry *model_registry_named(const char *folder_name)
{
	if (folder_name == NULL)
		return NULL;
	for (uint32_t index = 0; index < model_list_count; index++)
		if (strcmp(folder_name,
			   model_list[index]->descriptor->folder_name) == 0)
			return model_list[index];
	return NULL;
}

const struct model_entry *model_registry_default(void)
{
	return model_list_count != 0 ? model_list[0] : NULL;
}

const struct model_prompt_format *
model_registry_format(const struct model_entry *entry)
{
	return entry != NULL && entry->checkpoint_count != 0 ?
		       model_prompt_format_named(
			       entry->checkpoints[0].prompt_format) :
		       NULL;
}

/* An options table the cli reads whole (cli_options.c, cli_axes.c, cli_usage.c): every table and every call it makes,
 * the axis profiles' default splits, and rows wherever a count says there are some */
static bool options_are_valid(const struct model_options_operations *options)
{
	const struct model_axis_profiles *const profiles =
		options->axis_profiles;
	return (options->options != NULL || options->option_count == 0) &&
	       options->splits != NULL &&
	       options->tensor_core_moe_selected != NULL &&
	       options->cold_prefix_qualified != NULL &&
	       options->thin_prefix_qualified != NULL &&
	       options->batch_selected != NULL &&
	       options->tensor_images_selected != NULL &&
	       options->one_session_knob != NULL &&
	       options->startup_status != NULL &&
	       options->tail_program_applies != NULL &&
	       options->bounded_batch_recipe != NULL &&
	       options->wide_experts_recipe != NULL &&
	       options->measured_batch_recipe != NULL &&
	       options->scheduling_defaults != NULL &&
	       options->knob_defaults != NULL &&
	       options->batch_cost_defaults != NULL &&
	       options->usage_pieces != NULL &&
	       (options->knob_help != NULL || options->knob_help_count == 0) &&
	       profiles != NULL && profiles->default_split != NULL &&
	       profiles->split_names != NULL &&
	       options->prefill_schedule != NULL &&
	       options->unmeasured_split_defaults != NULL &&
	       options->one_session_unreserved != NULL &&
	       options->limits_words != NULL &&
	       options->expert_rotation != NULL;
}

static bool name_is_valid(const char *name)
{
	return name != NULL && name[0] != '\0' &&
	       strlen(name) < PACK_MODEL_NAME_CAPACITY;
}

result_status
model_registry_check_list(const struct model_entry *const *entries,
			  uint32_t count)
{
	for (uint32_t index = 0; index < count; index++) {
		const struct model_entry *const entry = entries[index];
		bool valid = entry != NULL && entry->descriptor != NULL &&
			     entry->program != NULL &&
			     (entry->options == NULL ||
			      options_are_valid(entry->options)) &&
			     name_is_valid(entry->descriptor->folder_name) &&
			     name_is_valid(entry->descriptor->pack_model_name);
		for (uint32_t other = 0; valid && other < index; other++)
			valid = strcmp(entries[other]->descriptor->folder_name,
				       entry->descriptor->folder_name) != 0 &&
				strcmp(entries[other]
					       ->descriptor->pack_model_name,
				       entry->descriptor->pack_model_name) != 0;
		if (!valid) {
			(void)fprintf(
				stderr,
				"model registry: entry %u of %u has no descriptor or table, an options table "
				"without one of the tables or calls the cli reads, or an empty, too long or "
				"repeated folder or pack model name\n",
				index, count);
			return STATUS_INVALID_ARGUMENT;
		}
	}
	return STATUS_OK;
}

const struct model_prompt_format *model_prompt_format_named(const char *name)
{
	for (uint32_t index = 0;
	     name != NULL && index < model_prompt_format_count; index++)
		if (strcmp(name, model_prompt_format_list[index]->name) == 0)
			return model_prompt_format_list[index];
	return NULL;
}

/* A format's tool calls: every reader, its reference beginning, and at most MODEL_PROMPT_MOST_REPAIR_KINDS named
 * repair kinds, the two the server counts among them */
static bool calls_are_valid(const struct model_tool_calls *calls)
{
	bool valid = calls->reference_begin != NULL &&
		     calls->reference_begin_bytes != 0 &&
		     calls->reference_begin_bytes ==
			     strlen(calls->reference_begin) &&
		     calls->opening_found != NULL && calls->text_end != NULL &&
		     calls->call_read != NULL && calls->block_read != NULL &&
		     calls->block_repairs != NULL &&
		     calls->repair_names != NULL &&
		     calls->repair_count <= MODEL_PROMPT_MOST_REPAIR_KINDS &&
		     calls->repair_stray < calls->repair_count &&
		     calls->repair_as_text < calls->repair_count;
	for (uint32_t kind = 0; valid && kind < calls->repair_count; kind++)
		valid = calls->repair_names[kind] != NULL;
	return valid;
}

static bool format_is_valid(const struct model_prompt_format *format)
{
	bool valid = format != NULL && format->name != NULL &&
		     format->name[0] != '\0' && format->render_spans != NULL &&
		     format->reasoning_end != NULL &&
		     format->reasoning_end_bytes ==
			     strlen(format->reasoning_end) &&
		     format->reasoning_end_bytes != 0 &&
		     format->effort_lowest != 0 &&
		     format->effort_lowest <= format->effort_default &&
		     format->effort_default <= format->effort_highest &&
		     format->effort_highest <= MODEL_PROMPT_MOST_EFFORT;
	for (uint32_t level = 0; valid && level < MODEL_PROMPT_EFFORT_LEVELS;
	     level++)
		valid = format->effort_of_level[level] <=
			format->effort_highest;
	return valid &&
	       (format->calls == NULL || calls_are_valid(format->calls));
}

result_status model_registry_check_formats(
	const struct model_entry *const *entries, uint32_t count,
	const struct model_prompt_format *const *formats, uint32_t format_count)
{
	for (uint32_t index = 0; index < format_count; index++) {
		bool valid = format_is_valid(formats[index]);
		for (uint32_t other = 0; valid && other < index; other++)
			valid = strcmp(formats[other]->name,
				       formats[index]->name) != 0;
		if (!valid) {
			(void)fprintf(
				stderr,
				"model registry: prompt format %u of %u has no name, render or end of reasoning, a "
				"repeated name, efforts out of order or above %u, or tool calls with a reader or "
				"repair name missing or more than %u repair kinds\n",
				index, format_count, MODEL_PROMPT_MOST_EFFORT,
				MODEL_PROMPT_MOST_REPAIR_KINDS);
			return STATUS_INVALID_ARGUMENT;
		}
	}
	for (uint32_t index = 0; index < count; index++)
		for (uint32_t checkpoint = 0;
		     checkpoint < entries[index]->checkpoint_count;
		     checkpoint++) {
			const char *const name =
				entries[index]
					->checkpoints[checkpoint]
					.prompt_format;
			bool listed = false;
			for (uint32_t format = 0;
			     name != NULL && !listed && format < format_count;
			     format++)
				listed = strcmp(name, formats[format]->name) ==
					 0;
			if (!listed) {
				(void)fprintf(
					stderr,
					"model registry: checkpoint %u of %s names no prompt format of the build\n",
					checkpoint,
					entries[index]->descriptor->folder_name);
				return STATUS_INVALID_ARGUMENT;
			}
		}
	return STATUS_OK;
}

result_status model_registry_check_pretokenizers(
	const struct pretokenizer *const *pretokenizers, uint32_t count)
{
	for (uint32_t index = 0; index < count; index++) {
		const struct pretokenizer *const pretokenizer =
			pretokenizers[index];
		bool valid = pretokenizer != NULL &&
			     pretokenizer->tables_check != NULL &&
			     pretokenizer->segment_encode != NULL &&
			     (pretokenizer->kind_classes &
			      (uint32_t)TOKENIZER_CLASS_GENERIC) == 0;
		for (uint32_t other = 0; valid && other < index; other++)
			valid = pretokenizers[other]->tables_kind !=
				pretokenizer->tables_kind;
		if (!valid) {
			(void)fprintf(
				stderr,
				"model registry: pre-tokenizer %u of %u has no check or encoder, a generic class bit "
				"of its own, or a repeated tables kind\n",
				index, count);
			return STATUS_INVALID_ARGUMENT;
		}
	}
	return STATUS_OK;
}

result_status model_registry_check(void)
{
	result_status status =
		model_registry_check_list(model_list, model_list_count);
	status = status != STATUS_OK ? status :
				       model_registry_check_formats(
					       model_list, model_list_count,
					       model_prompt_format_list,
					       model_prompt_format_count);
	return status != STATUS_OK ?
		       status :
		       model_registry_check_pretokenizers(pretokenizer_list,
							  pretokenizer_count);
}

const struct model_program_operations *
model_registry_program(const char *model_name)
{
	const struct model_entry *const entry = model_registry_find(model_name);
	return entry != NULL ? entry->program : NULL;
}

const struct step_model_numbers *
model_step_numbers(const struct model_entry *entry)
{
	return entry != NULL ? entry->step_numbers : NULL;
}

void model_instance_bind(const struct pack_record *pack, const char *map_path,
			 struct model_instance *instance_out)
{
	*instance_out = (struct model_instance){
		.model = pack != NULL ?
				 model_registry_find(
					 pack_header_of(pack)->model_name) :
				 NULL,
		.operations = NULL,
		.map_path = map_path
	};
}

const struct model_checkpoint *
model_registry_checkpoint(const struct model_entry *model,
			  uint64_t header_digest, uint64_t file_byte_count)
{
	for (uint32_t index = 0;
	     model != NULL && index < model->checkpoint_count; index++)
		for (uint32_t known = 0;
		     known < model->checkpoints[index].pack_count; known++)
			if (model->checkpoints[index]
					    .packs[known]
					    .header_digest == header_digest &&
			    model->checkpoints[index]
					    .packs[known]
					    .file_byte_count == file_byte_count)
				return &model->checkpoints[index];
	return NULL;
}

result_status model_registry_select(const struct model_entry *chosen,
				    bool is_named,
				    const struct model_instance *instance,
				    const struct pack_record *pack)
{
	if (instance == NULL || pack == NULL)
		return STATUS_INVALID_ARGUMENT;
	if (chosen == NULL || instance->model == NULL)
		return STATUS_OK;
	const struct pack_header *const header = pack_header_of(pack);
	const struct model_checkpoint *const checkpoint =
		model_registry_checkpoint(instance->model,
					  header->header_digest,
					  header->file_byte_count);
	if (checkpoint != NULL)
		(void)fprintf(stderr, "checkpoint: %s\n",
			      checkpoint->display_name);
	if (instance->model == chosen)
		return model_registry_checkpoint_check(
			chosen, instance->model,
			checkpoint != NULL ?
				(uint32_t)(checkpoint -
					   instance->model->checkpoints) :
				0u);
	(void)fprintf(stderr,
		      "model: the pack holds \"%s\", and %s is \"%s\" (%s)\n",
		      pack_header_of(pack)->model_name,
		      is_named ? "the model --model chose" :
				 "the build's default model (no --model)",
		      chosen->descriptor->pack_model_name,
		      chosen->descriptor->folder_name);
	return STATUS_INVALID_ARGUMENT;
}

result_status model_registry_checkpoint_check(const struct model_entry *chosen,
					      const struct model_entry *model,
					      uint32_t checkpoint)
{
	if (chosen == NULL || model == NULL)
		return STATUS_INVALID_ARGUMENT;
	const struct model_prompt_format *const format =
		model_registry_format(chosen);
	const char *const name =
		checkpoint < model->checkpoint_count ?
			model->checkpoints[checkpoint].prompt_format :
			NULL;
	if (format != NULL && name != NULL &&
	    model_prompt_format_named(name) == format)
		return STATUS_OK;
	(void)fprintf(
		stderr,
		"model: checkpoint %u of %s names the prompt format \"%s\", and the run took \"%s\"\n",
		checkpoint, model->descriptor->folder_name,
		name != NULL ? name : "(none)",
		format != NULL ? format->name : "(none)");
	return STATUS_INVALID_ARGUMENT;
}

result_status model_instance_map_check(const struct model_instance *instance,
				       const struct pack_record *pack,
				       const char *tables,
				       uint64_t table_byte_count,
				       struct exl3_map_admission admission,
				       uint32_t tc_ranks, uint32_t rotation)
{
	if (instance == NULL || instance->map_path == NULL || pack == NULL)
		return STATUS_INVALID_ARGUMENT;
	if (instance->model == NULL || instance->model->exl3 == NULL) {
		/* the pack's open holds its model name to a NUL within PACK_MODEL_NAME_CAPACITY (pack.c) */
		(void)fprintf(
			stderr,
			"exl3 descriptor: %s: the pack names the model \"%s\", of which this build serves no "
			"EXL3 map\n",
			instance->map_path, pack_header_of(pack)->model_name);
		return STATUS_UNSUPPORTED;
	}
	const result_status status = exl3_descriptor_check(
		instance->map_path, pack, instance->model->exl3, tables,
		table_byte_count, admission);
	return status != STATUS_OK || tc_ranks == 0 ?
		       status :
		       exl3_descriptor_tc_check(
			       instance->model->descriptor->pack_model_name,
			       instance->model->exl3, tc_ranks, rotation);
}
