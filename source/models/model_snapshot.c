/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* model_snapshot.c: contract in model_snapshot.h. */
#include "model_snapshot.h"

#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/json.h"
#include "engine/engram/engram_constants.h"
#include "engine/input/tokenizer/tokenizer.h"

#define CONFIG_NAME "config.json"
#define CONFIG_MOST_BYTES 16777216l
#define MODEL_TYPE_KEY "model_type"
#define FRONT_END_TENSOR "front_end.tables"
#define TABLE_UNITS_TENSOR "engram.table_units"
#define DECIMAL_BASE 10u
#define PROBLEM(problem, ...) \
	(void)snprintf(problem, SNAPSHOT_PROBLEM_BYTES, __VA_ARGS__)

/* The member of an object under key, absent (text NULL) when there is none. */
static struct json_value member_of(struct json_value object, const char *key)
{
	const size_t key_bytes = strlen(key);
	struct json_value name, value, found = { 0 };
	if (object.text == NULL || object.text[object.begin] != '{')
		return found;
	for (size_t cursor = object.begin;
	     json_next(object, &cursor, &name, &value);)
		/* a name with its quotes */
		if (name.end - name.begin == key_bytes + 1u + 1u &&
		    memcmp(name.text + name.begin + 1u, key, key_bytes) == 0)
			found = value;
	return found;
}

static bool count_of(struct json_value value, uint64_t *count_out)
{
	uint64_t count = 0;
	if (value.text == NULL)
		return false;
	for (size_t at = value.begin; at < value.end; at++) {
		const char digit = value.text[at];
		if (digit < '0' || digit > '9' ||
		    __builtin_mul_overflow(count, (uint64_t)DECIMAL_BASE,
					   &count) ||
		    __builtin_add_overflow(count, (uint64_t)(digit - '0'),
					   &count))
			return false;
	}
	*count_out = count;
	return true;
}

static bool count_is_at(struct json_value object, const char *key,
			uint32_t *count_out)
{
	uint64_t count = 0;
	if (!count_of(member_of(object, key), &count) || count > UINT32_MAX)
		return false;
	*count_out = (uint32_t)count;
	return true;
}

/* A list of at most ENGRAM_MAXIMUM_TABLES counts. */
static bool counts_at(struct json_value object, const char *key,
		      uint64_t counts[ENGRAM_MAXIMUM_TABLES],
		      uint32_t *count_out)
{
	const struct json_value list = member_of(object, key);
	struct json_value item;
	uint32_t count = 0;
	size_t cursor = list.begin;
	if (list.text == NULL || list.text[list.begin] != '[')
		return false;
	while (json_next(list, &cursor, NULL, &item)) {
		if (count == ENGRAM_MAXIMUM_TABLES ||
		    !count_of(item, &counts[count]))
			return false;
		count++;
	}
	*count_out = count;
	return true;
}

/* The key config.json lacks or gives another kind of value, or NULL with the settings filled. */
static const char *settings_flaw(struct json_value config,
				 const struct model_engram_keys *keys,
				 struct engram_settings *settings)
{
	const struct json_value object = member_of(config, keys->object);
	uint64_t layers[ENGRAM_MAXIMUM_TABLES] = { 0 };
	uint32_t row_count_count = 0, head_bytes = 0, smallest_range = 0;
	const struct {
		const char *key;
		uint32_t *count;
	} counts[] = { { keys->lookback, &settings->lookback },
		       { keys->head_count, &settings->head_count },
		       { keys->head_bytes, &head_bytes },
		       { keys->smallest_range, &smallest_range },
		       { keys->pad_token, &settings->pad_token },
		       { keys->compressed_size, &settings->compressed_size } };
	if (!counts_at(object, keys->layers, layers, &settings->table_count))
		return keys->layers;
	if (!counts_at(object, keys->row_counts, settings->row_counts,
		       &row_count_count) ||
	    row_count_count != settings->table_count)
		return keys->row_counts;
	for (size_t index = 0; index < sizeof(counts) / sizeof(counts[0]);
	     index++)
		if (!count_is_at(object, counts[index].key,
				 counts[index].count))
			return counts[index].key;
	if (head_bytes != ENGRAM_VALUE_BYTES_VALUE)
		return keys->head_bytes;
	settings->smallest_range = smallest_range;
	for (uint32_t table = 0; table < settings->table_count; table++) {
		if (layers[table] > UINT32_MAX)
			return keys->layers;
		settings->layers[table] = (uint32_t)layers[table];
	}
	return NULL;
}

/* The folder's config.json, its text in memory the caller frees. */
MUST_CHECK static result_status config_read(const char *folder_path,
					    char **text_out,
					    struct json_value *config_out,
					    char *problem)
{
	char path[PATH_MAX];
	const int length =
		snprintf(path, sizeof(path), "%s/" CONFIG_NAME, folder_path);
	FILE *const file = length < 0 || (size_t)length >= sizeof(path) ?
				   NULL :
				   fopen(path, "rbe");
	const long byte_count = file != NULL && fseek(file, 0, SEEK_END) == 0 ?
					ftell(file) :
					-1;
	char *const text = byte_count > 0 && byte_count <= CONFIG_MOST_BYTES &&
					   fseek(file, 0, SEEK_SET) == 0 ?
				   malloc((size_t)byte_count) :
				   NULL;
	const bool is_read = text != NULL && fread(text, 1, (size_t)byte_count,
						   file) == (size_t)byte_count;
	if (file != NULL)
		(void)fclose(file);
	if (!is_read || json_read_document(text, (size_t)byte_count,
					   config_out) != JSON_DOCUMENT_VALID) {
		PROBLEM(problem,
			"%s/" CONFIG_NAME " cannot be read as a JSON text",
			folder_path);
		free(text);
		return STATUS_INPUT_OUTPUT_ERROR;
	}
	*text_out = text;
	return STATUS_OK;
}

/* The vocabulary inside the tokenizer's tables, which tokenizer_open has checked. */
static struct engram_vocabulary vocabulary_of(const void *tables,
					      uint64_t table_byte_count)
{
	const struct tokenizer_tables_header *const header = tables;
	return (struct engram_vocabulary){
		.byte_ends = (const void *)(header + 1),
		.bytes = (const unsigned char *)tables + table_byte_count -
			 header->token_byte_count,
		.token_count = header->vocabulary_size
	};
}

result_status model_snapshot_open(const struct model_entry *entry,
				  const char *folder_path, const void *tables,
				  uint64_t table_byte_count,
				  struct snapshot_pack **pack_out,
				  char problem[SNAPSHOT_PROBLEM_BYTES])
{
	if (entry == NULL || folder_path == NULL || tables == NULL ||
	    pack_out == NULL || problem == NULL)
		return STATUS_INVALID_ARGUMENT;
	const struct model_snapshot *const model = entry->snapshot;
	struct safetensors_folder folder = { 0 };
	struct text_tokenizer *tokenizer = NULL;
	struct engram_settings settings = { 0 };
	struct engram_constants constants = { 0 };
	struct snapshot_derived derived[ENGRAM_CONSTANT_TENSORS];
	struct json_value config = { 0 };
	struct snapshot_pack *pack = NULL;
	char *config_text = NULL;
	if (model == NULL) {
		PROBLEM(problem, "%s is served from a pack only",
			entry->descriptor->folder_name);
		return STATUS_UNSUPPORTED;
	}
	result_status status =
		config_read(folder_path, &config_text, &config, problem);
	if (status != STATUS_OK)
		return status;
	char type_bytes[PACK_MODEL_NAME_CAPACITY];
	struct json_scratch scratch = { .bytes = type_bytes,
					.capacity = sizeof(type_bytes) };
	if (!json_string_is(&scratch, member_of(config, MODEL_TYPE_KEY),
			    entry->descriptor->config_model_type)) {
		PROBLEM(problem,
			"%s/" CONFIG_NAME ": its " MODEL_TYPE_KEY " is not %s",
			folder_path, entry->descriptor->config_model_type);
		status = STATUS_UNSUPPORTED;
		goto done;
	}
	status = tokenizer_open(tables, table_byte_count, &tokenizer);
	if (status != STATUS_OK) {
		PROBLEM(problem, "the tokenizer's tables are refused: %s",
			status_text(status));
		goto done;
	}
	if (model->engram.object != NULL) {
		const char *const flaw =
			settings_flaw(config, &model->engram, &settings);
		const struct engram_vocabulary vocabulary =
			vocabulary_of(tables, table_byte_count);
		if (flaw != NULL) {
			PROBLEM(problem,
				"%s/" CONFIG_NAME
				": %s is missing or no setting of these tables",
				folder_path, flaw);
			status = STATUS_CORRUPT_PACK;
			goto done;
		}
		status = settings.table_count == 0 ?
				 STATUS_OK :
				 engram_constants_make(&settings, &vocabulary,
						       &constants);
		if (status != STATUS_OK) {
			PROBLEM(problem,
				"the n-gram tables' constants: %s (the "
				"tokenizer's tables are of another model, or "
				"%s is wrong)",
				status_text(status),
				model->engram.compressed_size);
			goto done;
		}
	}
	for (uint32_t index = 0; index < ENGRAM_CONSTANT_TENSORS; index++) {
		const struct engram_constant *const constant =
			&constants.tensors[index];
		derived[index] = (struct snapshot_derived){
			.name = constant->name,
			.bytes = constant->values,
			.byte_count = constant->byte_count,
			.element_type = constant->element_type,
			.dimension_count = constant->dimension_count
		};
		memcpy(derived[index].dimensions, constant->dimensions,
		       sizeof(derived[index].dimensions));
	}
	const struct snapshot_request request = {
		.model = &model->pack,
		.front_end = { .name = FRONT_END_TENSOR,
			       .bytes = tables,
			       .byte_count = table_byte_count,
			       .element_type = PACK_ELEMENT_UINT8,
			       .dimension_count = 1u,
			       .dimensions = { (uint32_t)table_byte_count } },
		.table_layers = settings.layers,
		.table_count = settings.table_count,
		.constants = derived,
		.constant_count =
			settings.table_count == 0 ? 0 : ENGRAM_CONSTANT_TENSORS,
		.table_units_name = TABLE_UNITS_TENSOR
	};
	status = safetensors_folder_open(folder_path, &folder, problem);
	if (status == STATUS_OK)
		status = snapshot_pack_build(&folder, &request, &pack, problem);
	for (uint32_t table = 0;
	     status == STATUS_OK && table < settings.table_count; table++) {
		const struct snapshot_table *const stored =
			&pack->tables[table];
		if (stored->row_count != settings.row_counts[table] ||
		    stored->value_bytes != ENGRAM_VALUE_BYTES_VALUE ||
		    stored->scale_bytes != ENGRAM_SCALE_BYTES) {
			PROBLEM(problem,
				"the n-gram table of layer %u is not of the "
				"size " CONFIG_NAME " states",
				settings.layers[table]);
			status = STATUS_CORRUPT_PACK;
		}
	}
	if (status == STATUS_OK)
		*pack_out = pack;
	else
		snapshot_pack_free(pack);
done:
	tokenizer_close(tokenizer);
	engram_constants_free(&constants);
	free(config_text);
	return status;
}
