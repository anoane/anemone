/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* safetensors.c: contract in safetensors.h. */
#include "safetensors.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/hooks.h"
#include "common/json.h"

#define FILE_SUFFIX ".safetensors"
#define LENGTH_BYTES 8u /* the header's length, before the header */
#define METADATA_NAME "__metadata__"
#define DECIMAL_BASE 10u
#define FIRST_TENSORS 1024u
#define GROWTH 2u
#define PROBLEM(problem, ...) \
	(void)snprintf(problem, SNAPSHOT_PROBLEM_BYTES, __VA_ARGS__)

static const struct {
	const char *dtype;
	uint32_t element_type;
	uint32_t byte_count;
} element_types[] = {
	{ "F16", PACK_ELEMENT_FLOAT16, sizeof(uint16_t) },
	{ "BF16", PACK_ELEMENT_BFLOAT16, sizeof(uint16_t) },
	{ "F32", PACK_ELEMENT_FLOAT32, sizeof(float) },
	{ "I8", PACK_ELEMENT_INT8, 1 },
	{ "U8", PACK_ELEMENT_UINT8, 1 },
	{ "I16", PACK_ELEMENT_INT16, sizeof(int16_t) },
	{ "I32", PACK_ELEMENT_INT32, sizeof(int32_t) },
	{ "I64", PACK_ELEMENT_INT64, sizeof(int64_t) },
	{ "F8_E4M3", PACK_ELEMENT_FLOAT8_E4M3, 1 },
	{ "F8_E8M0", PACK_ELEMENT_FLOAT8_E8M0, 1 },
};

struct tensor_list {
	struct safetensors_tensor *tensors;
	uint32_t count, capacity;
};

static bool span_is(const char *text, size_t length, const char *word)
{
	return strlen(word) == length && memcmp(text, word, length) == 0;
}

/* The bytes between a JSON string's quotes, or false for another value or a string with an escape. */
static bool plain_string(struct json_value value, const char **text_out,
			 uint32_t *length_out)
{
	const size_t length = value.end - value.begin;
	if (value.text == NULL || length <= 1u ||
	    value.text[value.begin] != '"' ||
	    memchr(value.text + value.begin, '\\', length) != NULL)
		return false;
	*text_out = value.text + value.begin + 1u;
	*length_out = (uint32_t)(length - 1u - 1u);
	return true;
}

static bool count_of(struct json_value value, uint64_t *count_out)
{
	uint64_t count = 0;
	if (value.text == NULL || value.begin == value.end)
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

/* The counts of an array, at most capacity of them; false for anything else. */
static bool counts_of(struct json_value array, uint64_t *counts,
		      uint32_t capacity, uint32_t *count_out)
{
	size_t cursor = array.begin;
	struct json_value item;
	uint32_t count = 0;
	if (array.text == NULL || array.text[array.begin] != '[')
		return false;
	while (json_next(array, &cursor, NULL, &item)) {
		if (count == capacity || !count_of(item, &counts[count]))
			return false;
		count++;
	}
	*count_out = count;
	return true;
}

/* What is wrong with a tensor's entry, or NULL with the tensor filled; data_bytes follow data_start in the file. */
static const char *entry_flaw(struct json_value entry, uint64_t data_start,
			      uint64_t data_bytes,
			      struct safetensors_tensor *tensor)
{
	uint64_t dimensions[PACK_MAXIMUM_DIMENSIONS] = { 0 };
	uint64_t offsets[1u + 1u] = { 0 };
	uint64_t needed = 0;
	uint32_t offset_count = 0;
	struct json_value key, value;
	size_t cursor = entry.begin;
	bool has_shape = false;
	if (entry.text == NULL || entry.text[entry.begin] != '{')
		return "its entry is no object";
	while (json_next(entry, &cursor, &key, &value)) {
		const char *word = NULL, *dtype = NULL;
		uint32_t length = 0, dtype_length = 0;
		if (!plain_string(key, &word, &length))
			return "a key of its entry holds an escape";
		if (span_is(word, length, "dtype")) {
			if (!plain_string(value, &dtype, &dtype_length))
				return "its dtype is no string";
			for (size_t type = 0;
			     type <
			     sizeof(element_types) / sizeof(element_types[0]);
			     type++)
				if (span_is(dtype, dtype_length,
					    element_types[type].dtype)) {
					tensor->element_type =
						element_types[type].element_type;
					needed = element_types[type].byte_count;
				}
		} else if (span_is(word, length, "shape")) {
			has_shape = counts_of(value, dimensions,
					      PACK_MAXIMUM_DIMENSIONS,
					      &tensor->dimension_count);
		} else if (span_is(word, length, "data_offsets") &&
			   !counts_of(value, offsets, 1u + 1u, &offset_count)) {
			return "its data_offsets are no two counts";
		}
	}
	if (needed == 0)
		return "its dtype is none a pack stores";
	if (!has_shape)
		return "its shape is none a pack stores";
	for (uint32_t axis = 0; axis < tensor->dimension_count; axis++) {
		if (dimensions[axis] > UINT32_MAX ||
		    __builtin_mul_overflow(needed, dimensions[axis], &needed))
			return "a dimension or its size is beyond a pack's";
		tensor->dimensions[axis] = (uint32_t)dimensions[axis];
	}
	if (offset_count != 1u + 1u || offsets[0] > offsets[1] ||
	    offsets[1] > data_bytes)
		return "its bytes lie outside the file";
	if (offsets[1] - offsets[0] != needed)
		return "its bytes are not what its shape and dtype need";
	tensor->byte_offset = data_start + offsets[0];
	tensor->byte_count = needed;
	return NULL;
}

static int name_order(const char *first, uint32_t first_bytes,
		      const char *second, uint32_t second_bytes)
{
	const uint32_t shorter = first_bytes < second_bytes ? first_bytes :
							      second_bytes;
	const int order = memcmp(first, second, shorter);
	return order != 0 ? order :
			    (first_bytes > second_bytes) -
				    (first_bytes < second_bytes);
}

/* By name, then by file. */
static int tensor_order(const void *first, const void *second)
{
	const struct safetensors_tensor *const a = first, *const b = second;
	const int order = name_order(a->name, a->name_byte_count, b->name,
				     b->name_byte_count);
	return order != 0 ? order :
			    (a->file_index > b->file_index) -
				    (a->file_index < b->file_index);
}

static int path_order(const void *first, const void *second)
{
	return strcmp(((const struct safetensors_file *)first)->path,
		      ((const struct safetensors_file *)second)->path);
}

static bool read_all(int descriptor, void *bytes, uint64_t count,
		     uint64_t offset)
{
	unsigned char *to = bytes;
	while (count != 0) {
		const ssize_t got = FAULT_POINT(safetensors_read) ?
					    0 :
					    pread(descriptor, to, (size_t)count,
						  (off_t)offset);
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0)
			return false;
		to += got;
		offset += (uint64_t)got;
		count -= (uint64_t)got;
	}
	return true;
}

/* The header's text, with a NUL behind it, and where the data begins. */
MUST_CHECK static result_status header_read(struct safetensors_file *file,
					    uint64_t *header_bytes_out,
					    char *problem)
{
	struct stat status;
	uint64_t header_bytes = 0;
	result_status result = STATUS_INPUT_OUTPUT_ERROR;
	const int descriptor =
		open(file->path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	if (descriptor < 0 || fstat(descriptor, &status) != 0 ||
	    !S_ISREG(status.st_mode)) {
		PROBLEM(problem, "%s cannot be opened as a file", file->path);
		goto done;
	}
	file->byte_count = (uint64_t)status.st_size;
	file->device = status.st_dev;
	file->inode = status.st_ino;
	if (file->byte_count < LENGTH_BYTES ||
	    !read_all(descriptor, &header_bytes, LENGTH_BYTES, 0)) {
		PROBLEM(problem, "%s is too short for a safetensors file",
			file->path);
		goto done;
	}
	if (header_bytes == 0 || header_bytes > SAFETENSORS_HEADER_LIMIT ||
	    header_bytes > file->byte_count - LENGTH_BYTES) {
		PROBLEM(problem, "%s states a header of %" PRIu64 " bytes",
			file->path, header_bytes);
		result = STATUS_CORRUPT_PACK;
		goto done;
	}
	file->header = FAULT_POINT(safetensors_memory) ?
			       NULL :
			       calloc(1, (size_t)header_bytes + 1u);
	if (file->header == NULL) {
		result = STATUS_OUT_OF_MEMORY;
		goto done;
	}
	if (!read_all(descriptor, file->header, header_bytes, LENGTH_BYTES)) {
		PROBLEM(problem, "%s ends inside its header", file->path);
		goto done;
	}
	*header_bytes_out = header_bytes;
	result = STATUS_OK;
done:
	if (descriptor >= 0)
		(void)close(descriptor);
	return result;
}

MUST_CHECK static result_status file_read(struct safetensors_file *file,
					  uint32_t file_index,
					  struct tensor_list *list,
					  char *problem)
{
	uint64_t header_bytes = 0;
	struct json_value document, key, value;
	const result_status status = header_read(file, &header_bytes, problem);
	if (status != STATUS_OK)
		return status;
	if (json_read_document(file->header, (size_t)header_bytes, &document) !=
		    JSON_DOCUMENT_VALID ||
	    file->header[document.begin] != '{') {
		PROBLEM(problem, "%s: its header is no JSON object",
			file->path);
		return STATUS_CORRUPT_PACK;
	}
	const uint64_t data_start = LENGTH_BYTES + header_bytes;
	const uint32_t first = list->count;
	for (size_t cursor = document.begin;
	     json_next(document, &cursor, &key, &value);) {
		struct safetensors_tensor tensor = { .file_index = file_index };
		if (!plain_string(key, &tensor.name, &tensor.name_byte_count)) {
			PROBLEM(problem, "%s: a name holds an escape",
				file->path);
			return STATUS_CORRUPT_PACK;
		}
		if (span_is(tensor.name, tensor.name_byte_count, METADATA_NAME))
			continue;
		const char *const flaw =
			entry_flaw(value, data_start,
				   file->byte_count - data_start, &tensor);
		if (flaw != NULL) {
			PROBLEM(problem, "%s: tensor %.*s: %s", file->path,
				(int)tensor.name_byte_count, tensor.name, flaw);
			return STATUS_CORRUPT_PACK;
		}
		if (list->count == list->capacity) {
			const uint32_t capacity =
				list->capacity == 0 ? FIRST_TENSORS :
						      list->capacity * GROWTH;
			struct safetensors_tensor *const grown =
				FAULT_POINT(safetensors_memory) ?
					NULL :
					realloc(list->tensors,
						capacity * sizeof(*grown));
			if (grown == NULL)
				return STATUS_OUT_OF_MEMORY;
			list->tensors = grown;
			list->capacity = capacity;
		}
		list->tensors[list->count++] = tensor;
	}
	/* a name twice in one file: neighbours once this file's are sorted */
	struct safetensors_tensor *const own = list->tensors + first;
	const uint32_t own_count = list->count - first;
	if (own_count > 1u)
		qsort(own, own_count, sizeof(*own), tensor_order);
	for (uint32_t index = 1; index < own_count; index++)
		if (tensor_order(&own[index - 1u], &own[index]) == 0) {
			PROBLEM(problem, "%s: tensor %.*s is stored twice",
				file->path, (int)own[index].name_byte_count,
				own[index].name);
			return STATUS_CORRUPT_PACK;
		}
	return STATUS_OK;
}

/* The paths of the folder's files, sorted. */
MUST_CHECK static result_status files_list(const char *folder_path,
					   struct safetensors_folder *folder,
					   char *problem)
{
	DIR *const directory = opendir(folder_path);
	result_status status = STATUS_OK;
	if (directory == NULL) {
		PROBLEM(problem, "%s cannot be opened as a folder",
			folder_path);
		return STATUS_INPUT_OUTPUT_ERROR;
	}
	folder->files =
		FAULT_POINT(safetensors_memory) ?
			NULL :
			calloc(SAFETENSORS_FILES_MOST, sizeof(*folder->files));
	if (folder->files == NULL)
		status = STATUS_OUT_OF_MEMORY;
	const struct dirent *entry = NULL;
	while (status == STATUS_OK && (entry = readdir(directory)) != NULL) {
		const size_t length = strlen(entry->d_name);
		char *path = NULL;
		if (entry->d_name[0] == '.' || length < sizeof(FILE_SUFFIX) ||
		    strcmp(entry->d_name + length - (sizeof(FILE_SUFFIX) - 1u),
			   FILE_SUFFIX) != 0)
			continue;
		if (folder->file_count == SAFETENSORS_FILES_MOST) {
			PROBLEM(problem, "%s holds more than %u files",
				folder_path, SAFETENSORS_FILES_MOST);
			status = STATUS_UNSUPPORTED;
		} else if (asprintf(&path, "%s/%s", folder_path,
				    entry->d_name) < 0) {
			status = STATUS_OUT_OF_MEMORY;
		} else {
			folder->files[folder->file_count++].path = path;
		}
	}
	(void)closedir(directory);
	if (status == STATUS_OK && folder->file_count == 0) {
		PROBLEM(problem, "%s holds no *" FILE_SUFFIX " file",
			folder_path);
		status = STATUS_CORRUPT_PACK;
	}
	if (status == STATUS_OK)
		qsort(folder->files, folder->file_count, sizeof(*folder->files),
		      path_order);
	return status;
}

result_status safetensors_folder_open(const char *folder_path,
				      struct safetensors_folder *folder_out,
				      char problem[SNAPSHOT_PROBLEM_BYTES])
{
	struct safetensors_folder folder = { 0 };
	struct tensor_list list = { 0 };
	if (folder_path == NULL || folder_out == NULL || problem == NULL)
		return STATUS_INVALID_ARGUMENT;
	PROBLEM(problem, "%s: no memory", folder_path);
	result_status status = files_list(folder_path, &folder, problem);
	for (uint32_t file = 0; status == STATUS_OK && file < folder.file_count;
	     file++)
		status = file_read(&folder.files[file], file, &list, problem);
	folder.tensors = list.tensors;
	if (status != STATUS_OK) {
		safetensors_folder_close(&folder);
		return status;
	}
	/* the last file's of every name */
	if (list.count > 1u)
		qsort(list.tensors, list.count, sizeof(*list.tensors),
		      tensor_order);
	for (uint32_t index = 0; index < list.count; index++) {
		const struct safetensors_tensor *const tensor =
			&list.tensors[index];
		if (index + 1u == list.count ||
		    name_order(tensor->name, tensor->name_byte_count,
			       tensor[1].name, tensor[1].name_byte_count) != 0)
			list.tensors[folder.tensor_count++] = *tensor;
	}
	*folder_out = folder;
	return STATUS_OK;
}

void safetensors_folder_close(struct safetensors_folder *folder)
{
	if (folder == NULL)
		return;
	for (uint32_t file = 0; file < folder->file_count; file++) {
		free(folder->files[file].path);
		free(folder->files[file].header);
	}
	free(folder->files);
	free(folder->tensors);
	*folder = (struct safetensors_folder){ 0 };
}

const struct safetensors_tensor *
safetensors_find(const struct safetensors_folder *folder, const char *stem,
		 uint32_t stem_byte_count, const char *suffix)
{
	const uint32_t suffix_bytes = (uint32_t)strlen(suffix);
	uint32_t low = 0, high = folder->tensor_count;
	while (low < high) {
		const uint32_t middle = low + ((high - low) >> 1u);
		const struct safetensors_tensor *const tensor =
			&folder->tensors[middle];
		/* the stem against the name's beginning, then the suffix against what is left of it */
		int order =
			name_order(stem, stem_byte_count, tensor->name,
				   tensor->name_byte_count < stem_byte_count ?
					   tensor->name_byte_count :
					   stem_byte_count);
		if (order == 0)
			order = name_order(suffix, suffix_bytes,
					   tensor->name + stem_byte_count,
					   tensor->name_byte_count -
						   stem_byte_count);
		if (order == 0)
			return tensor;
		if (order < 0)
			high = middle;
		else
			low = middle + 1u;
	}
	return NULL;
}
