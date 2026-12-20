/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* safetensors.h over files this test writes: the tensors' places, the order of the names, the last file's tensor of a
 * name two files store, and every refusal with its reason. */
#include <dirent.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "engine/formats/snapshot/safetensors.h"

#define PATH_BYTES 512u
#define LENGTH_BYTES 8u
#define DATA_BYTES 64u
#define SECOND_OFFSET 24u /* of b in the second file */
#define SCALE_BYTES 6u /* of b.scale */
#define FOLDER_PATTERN "/tmp/anemone_safetensors_XXXXXX"
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

static int failures;
static char folder[] = FOLDER_PATTERN;

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", message);
		failures++;
	}
}

/* A file of the folder: the stated length of the header, the header, then DATA_BYTES of data. */
static void file_written(const char *name, const char *header,
			 uint64_t stated_bytes)
{
	static const unsigned char data[DATA_BYTES] = { 0 };
	char path[PATH_BYTES];
	(void)snprintf(path, sizeof(path), "%s/%s", folder, name);
	FILE *const file = fopen(path, "wb");
	bool is_written = file != NULL &&
			  fwrite(&stated_bytes, LENGTH_BYTES, 1, file) == 1u &&
			  fwrite(header, strlen(header), 1, file) == 1u &&
			  fwrite(data, sizeof(data), 1, file) == 1u;
	if (file != NULL)
		is_written = fclose(file) == 0 && is_written;
	expect(is_written, "a file written");
}

static void folder_emptied(void)
{
	DIR *const listing = opendir(folder);
	const struct dirent *entry = NULL;
	while (listing != NULL && (entry = readdir(listing)) != NULL) {
		char path[PATH_BYTES];
		if (entry->d_name[0] == '.')
			continue;
		(void)snprintf(path, sizeof(path), "%s/%s", folder,
			       entry->d_name);
		expect(unlink(path) == 0, "a file removed");
	}
	expect(listing != NULL && closedir(listing) == 0, "a folder listed");
}

static bool is_named(const struct safetensors_tensor *tensor, const char *name)
{
	return tensor->name_byte_count == strlen(name) &&
	       memcmp(tensor->name, name, strlen(name)) == 0;
}

static void test_folder(void)
{
	static const char first[] =
		"{\"__metadata__\":{\"format\":\"pt\"},"
		"\"b.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[2,3],\"data_offsets\":[8,14]},"
		"\"b\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
	static const char second[] =
		"{\"a\":{\"dtype\":\"I64\",\"shape\":[],\"data_offsets\":[16,24]},"
		"\"b\":{\"data_offsets\":[24,32],\"shape\":[1,2],\"dtype\":\"F32\"}} ";
	static const char *const names[] = { "a", "b", "b.scale" };
	struct safetensors_folder opened = { 0 };
	char problem[SNAPSHOT_PROBLEM_BYTES] = "";
	file_written("model-2.safetensors", second, strlen(second));
	file_written("model-1.safetensors", first, strlen(first));
	file_written("model.safetensors.index.json", "{}", 0);
	expect(safetensors_folder_open(folder, &opened, problem) == STATUS_OK,
	       problem);
	expect(opened.file_count == 1u + 1u &&
		       opened.tensor_count == COUNT_OF(names),
	       "two files, a name of both once");
	for (uint32_t index = 0;
	     index < opened.tensor_count && index < COUNT_OF(names); index++)
		expect(is_named(&opened.tensors[index], names[index]),
		       "sorted by name");
	const struct safetensors_tensor *const twice =
		safetensors_find(&opened, "b", 1, "");
	expect(twice != NULL && twice->file_index == 1u &&
		       twice->element_type == PACK_ELEMENT_FLOAT32 &&
		       twice->dimension_count == 1u + 1u &&
		       twice->byte_offset ==
			       LENGTH_BYTES + strlen(second) + SECOND_OFFSET &&
		       twice->byte_count == sizeof(double),
	       "the last file's tensor");
	const struct safetensors_tensor *const scale =
		safetensors_find(&opened, "b", 1, ".scale");
	expect(scale != NULL && scale->file_index == 0 &&
		       scale->element_type == PACK_ELEMENT_FLOAT8_E8M0 &&
		       scale->byte_offset ==
			       LENGTH_BYTES + strlen(first) + sizeof(double) &&
		       scale->byte_count == SCALE_BYTES,
	       "a name found by its stem and suffix");
	expect(safetensors_find(&opened, "b", 1, ".weight") == NULL,
	       "no tensor of another name");
	safetensors_folder_close(&opened);
	safetensors_folder_close(&opened);
	folder_emptied();
}

static void test_refusals(void)
{
	static const struct {
		const char *header, *reason;
		uint64_t added_bytes; /* to the stated length */
	} cases[] = {
		{ "[1]", "no JSON object", 0 },
		{ "{\"a\":", "no JSON object", 0 },
		{ "{}", "states a header", UINT32_MAX },
		{ "{\"a\":1}", "no object", 0 },
		{ "{\"a\\u0041\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
		  "a name holds an escape", 0 },
		{ "{\"a\":{\"dtype\":\"C64\",\"shape\":[1],\"data_offsets\":[0,8]}}",
		  "dtype is none", 0 },
		{ "{\"a\":{\"dtype\":\"I8\",\"data_offsets\":[0,8]}}",
		  "shape is none", 0 },
		{ "{\"a\":{\"dtype\":\"I8\",\"shape\":[1,1,1,1,1,1,1,1,1],\"data_offsets\":[0,1]}}",
		  "shape is none", 0 },
		{ "{\"a\":{\"dtype\":\"I8\",\"shape\":[-1],\"data_offsets\":[0,1]}}",
		  "shape is none", 0 },
		{ "{\"a\":{\"dtype\":\"I8\",\"shape\":[4294967296],\"data_offsets\":[0,1]}}",
		  "beyond a pack's", 0 },
		{ "{\"a\":{\"dtype\":\"I8\",\"shape\":[65],\"data_offsets\":[0,65]}}",
		  "outside the file", 0 },
		{ "{\"a\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[1,0]}}",
		  "outside the file", 0 },
		{ "{\"a\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[0]}}",
		  "outside the file", 0 },
		{ "{\"a\":{\"dtype\":\"I16\",\"shape\":[2],\"data_offsets\":[0,2]}}",
		  "not what its shape", 0 },
		{ "{\"a\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[0,1]},"
		  "\"a\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[1,2]}}",
		  "stored twice", 0 }
	};
	for (uint32_t index = 0; index < COUNT_OF(cases); index++) {
		struct safetensors_folder opened = { 0 };
		char problem[SNAPSHOT_PROBLEM_BYTES] = "";
		file_written("model.safetensors", cases[index].header,
			     strlen(cases[index].header) +
				     cases[index].added_bytes);
		expect(safetensors_folder_open(folder, &opened, problem) ==
				       STATUS_CORRUPT_PACK &&
			       strstr(problem, cases[index].reason) != NULL &&
			       opened.files == NULL,
		       cases[index].reason);
		folder_emptied();
	}
	struct safetensors_folder opened = { 0 };
	char problem[SNAPSHOT_PROBLEM_BYTES] = "";
	expect(safetensors_folder_open(folder, &opened, problem) ==
			       STATUS_CORRUPT_PACK &&
		       strstr(problem, "holds no *.safetensors file") != NULL,
	       "an empty folder");
	expect(safetensors_folder_open("/unused/no_folder", &opened, problem) ==
		       STATUS_INPUT_OUTPUT_ERROR,
	       "no folder");
}

int main(void)
{
	expect(mkdtemp(folder) != NULL, "a folder");
	test_folder();
	test_refusals();
	expect(rmdir(folder) == 0, "the folder removed");
	(void)printf("safetensors_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
