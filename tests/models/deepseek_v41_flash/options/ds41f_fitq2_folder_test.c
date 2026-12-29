/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_fitq2_folder_test: the program on a model folder that holds a (small) original pack, the tokenizer's tables
 * and a FITQ 2.0 folder of one expert's matrix, on each split that reads one, by --model_dir and by the pack's own
 * path: both forms take the matrix from the folder, open the pack the two sources make together and go on to the first
 * step that looks for the model in it. Under --model_dir the original pack is still held to the file
 * the folder named, and the first run leaves the checked shard's receipt in a configuration folder that was not there.
 * No card is asked for before that step.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "common/sha256.h"
#include "engine/cli/cli.h"
#include "engine/cli/cli_axes.h"
#include "engine/formats/pack/pack.h"
#include "engine/formats/weights/weight_format_seam.h"
#include "engine/runtime/placement/placement.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "support/pack_builder.h"
#include "support/test_tokenizer_tables.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define TABLES_KIND 0u /* the model's tables (ds41f_pretokenizer_kind_0) */
#define FOLDER_BYTES 256u
#define PATH_BYTES (FOLDER_BYTES + 64u) /* and a file's name */
#define MANIFEST_BYTES 4096u
#define TEXT_BYTES 65536u /* of what a run prints */
#define DIGEST_TEXT_BYTES (SHA256_DIGEST_BYTES * 2u + 1u)
#define DIGIT_MASK 15u
#define DIGIT_BITS 4u
#define SEED 28122026u
#define EXPERT_BLOCKS 16u /* the matrix takes no more */
#define RECEIPTS "config/anemone/fitq2-checked.txt"

/* The folder: the matrix w2 of an expert in the code fq4 and its input signs, in one shard. A record's text stands in
 * the manifest with its parts and shard, in the digest of the weights without them and with the unit's FP32 bits. */
#define OUTPUTS 128u
#define INPUTS 256u
#define EXPERT_BITS 8u /* of the original's codes */
#define MATRIX_DIMENSIONS 2u
#define TENSOR "layers.0.ffn.experts.0.w2.weight"
#define RECORD "layers.0.ffn.experts.0.down"
#define SIGNS "L0.down.in"
#define SHARD "model-00001-of-00001.safetensors"
#define ZEROS "0000000000000000000000000000000000000000000000000000000000000000"
#define DIGESTS "{\"" SIGNS "\":\"" ZEROS "\",\"" RECORD "\":\"" ZEROS "\"}"
#define SIGNS_HEAD \
	"\"" SIGNS "\":{\"block\":128,\"kind\":\"signs\",\"layer\":0,\"n\":256,"
#define SIGNS_TAIL "\"role\":\"signs\",\"shape\":[256]"
#define DOWN_HEAD                                                      \
	"\"" RECORD "\":{\"code\":\"fq4\",\"effort\":\"1x\",\"kind\":" \
	"\"packed\",\"layer\":0,"
#define DOWN_SHAPE \
	"\"role\":\"expert\",\"rot_in\":128,\"rot_out\":128,\"shape\":[128,256],"
#define DOWN_TAIL "\"sign_in\":\"" SIGNS "\",\"tile_order\":\"input_major\","
#define WEIGHTS                                                              \
	"{\"tensor_sha256\":" DIGESTS ",\"tensors\":{" SIGNS_HEAD SIGNS_TAIL \
	"}," DOWN_HEAD DOWN_SHAPE DOWN_TAIL "\"unit\":\"3e800000\"}}}"
#define MANIFEST                                                              \
	"{\"format\":\"FITQ\",\"meta\":{\"a8_block_size\":128,\"model\":{"    \
	"\"config_sha256\":\"00\",\"model_type\":\"" DS41F_CONFIG_MODEL_TYPE  \
	"\"},\"names\":{\"embedding\":\"embed\",\"experts\":\"ffn.experts\"," \
	"\"head\":\"head\",\"layers\":\"layers.\"},\"partial\":null,"         \
	"\"shards\":[{\"bytes\":32768,\"data_offset\":1024,\"file\":\"" SHARD \
	"\",\"sha256\":\"%s\"}],\"signature\":\"%s\",\"snapshot\":\"2.0\","   \
	"\"tensor_sha256\":" DIGESTS ",\"weights_sha256\":\"%s\"},"           \
	"\"tensors\":{" SIGNS_HEAD                                            \
	"\"parts\":{\"bits\":\"signs\"}," SIGNS_TAIL                          \
	",\"shard\":0}," DOWN_HEAD "\"parts\":{\"out_signs\":\"out_signs\","  \
	"\"s_row\":\"s_row\",\"streams\":\"streams\"}," DOWN_SHAPE            \
	"\"shard\":0," DOWN_TAIL "\"unit\":0.25}},"                           \
	"\"tile_order\":\"input_major\",\"version\":2}"
#define HEADER                                                                \
	"{\"streams\":{\"dtype\":\"U32\",\"shape\":[16,8,32],"                \
	"\"data_offsets\":[0,16384]},\"s_row\":{\"dtype\":\"F32\",\"shape\":" \
	"[128],\"data_offsets\":[16384,16896]},\"out_signs\":{\"dtype\":"     \
	"\"U32\",\"shape\":[4],\"data_offsets\":[16896,16912]},\"signs\":{"   \
	"\"dtype\":\"U32\",\"shape\":[8],\"data_offsets\":[16912,16944]}}"
#define HEADER_BYTES 1016u
#define VALUES_A_BYTE 2u /* fq4 */
#define SIGNS_A_BYTE 8u
#define DATA_BYTES 16944u
#define REST_BYTES 14800u /* a shard is whole 16 KiB */
#define SHARD_BYTES 32768u

/* The shard, a safetensors file */
struct shard_bytes {
	uint64_t header_bytes;
	char header[HEADER_BYTES];
	unsigned char streams[OUTPUTS * INPUTS / VALUES_A_BYTE];
	float s_row[OUTPUTS];
	unsigned char out_signs[OUTPUTS / SIGNS_A_BYTE];
	unsigned char signs[INPUTS / SIGNS_A_BYTE];
	unsigned char rest[REST_BYTES];
};
_Static_assert(sizeof(struct shard_bytes) == SHARD_BYTES &&
		       offsetof(struct shard_bytes, rest) -
				       offsetof(struct shard_bytes, streams) ==
			       DATA_BYTES,
	       "the file as MANIFEST and HEADER describe it");

static int failures;
static const char shard_file[] = "fitq2/" SHARD;
static char folder[FOLDER_BYTES], text[TEXT_BYTES];

static void expect(bool condition, const char *what, const char *which)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s: %s\n", which, what);
		failures++;
	}
}

static void file_written(const char *name, const void *bytes, size_t count)
{
	char path[PATH_BYTES];
	(void)snprintf(path, sizeof(path), "%s/%s", folder, name);
	FILE *const file = fopen(path, "wb");
	bool is_written = file != NULL;
	if (file != NULL) {
		is_written = fwrite(bytes, count, 1, file) == 1u;
		is_written = fclose(file) == 0 && is_written;
	}
	expect(is_written, "written", name);
}

static void digest_text(const void *bytes, size_t count,
			char digits[DIGEST_TEXT_BYTES])
{
	static const char digit[] = "0123456789abcdef";
	unsigned char digest[SHA256_DIGEST_BYTES] = { 0 };
	expect(sha256_of(bytes, count, digest) == STATUS_OK, "digested",
	       "its bytes");
	for (size_t at = 0; at < sizeof(digest); at++) {
		digits[at + at] = digit[digest[at] >> DIGIT_BITS];
		digits[at + at + 1u] = digit[digest[at] & DIGIT_MASK];
	}
	digits[DIGEST_TEXT_BYTES - 1u] = '\0';
}

static void fitq2_written(void)
{
	static struct shard_bytes shard = { .header_bytes = HEADER_BYTES };
	char weights[DIGEST_TEXT_BYTES], signature[DIGEST_TEXT_BYTES],
		sha256[DIGEST_TEXT_BYTES], manifest[MANIFEST_BYTES];
	memset(shard.header, ' ', sizeof(shard.header));
	memcpy(shard.header, HEADER, sizeof(HEADER) - 1u);
	for (uint32_t row = 0; row < OUTPUTS; row++)
		shard.s_row[row] = (float)(row + 1u);
	file_written(shard_file, &shard, sizeof(shard));
	digest_text(&shard, sizeof(shard), sha256);
	digest_text(WEIGHTS, sizeof(WEIGHTS) - 1u, weights);
	/* the signature is the digest of the text with zeros in its place */
	(void)snprintf(manifest, sizeof(manifest), MANIFEST, sha256, ZEROS,
		       weights);
	digest_text(manifest, strlen(manifest), signature);
	const int bytes = snprintf(manifest, sizeof(manifest), MANIFEST, sha256,
				   signature, weights);
	expect(bytes > 0 && (size_t)bytes < sizeof(manifest), "it fits",
	       "the manifest");
	file_written("fitq2/fitq_manifest.json", manifest, strlen(manifest));
}

static void tables_written(void)
{
	static struct test_tokenizer_vocabulary vocabulary;
	static const struct test_tokenizer_recipe recipe = {
		.pretokenizer_kind = TABLES_KIND, .drawn_letters = ""
	};
	const bool is_made =
		test_tokenizer_vocabulary_make(&vocabulary, &recipe);
	const struct test_tokenizer_tables tables =
		is_made ? test_tokenizer_tables_build(&vocabulary, &recipe) :
			  (struct test_tokenizer_tables){ NULL, 0 };
	expect(tables.bytes != NULL, "built", "the tokenizer's tables");
	if (tables.bytes != NULL)
		file_written("tokenizer.bin", tables.bytes, tables.byte_count);
	free(tables.bytes);
}

/* A plain tensor, and the expert's matrix as the original pack has it: the names keep their order */
static void pack_written(void)
{
	static const struct test_pack_unit_plan units[] = {
		{ PLACEMENT_UNIT_STAGE, 0u, 1u, 1u },
		{ PLACEMENT_UNIT_ON_DEMAND, 0u, 1u, EXPERT_BLOCKS }
	};
	const struct test_pack_plan plan = { .model_name = DS41F_MODEL_NAME,
					     .units = units,
					     .unit_count = COUNT_OF(units),
					     .tensors_per_extent = 1u,
					     .content_seed = SEED };
	const struct matrix_shape_record shape = { .output_size = OUTPUTS,
						   .input_size = INPUTS,
						   .bits_per_weight =
							   EXPERT_BITS };
	void *bytes = NULL;
	uint64_t byte_count = 0, matrix_bytes = 0;
	const bool is_built =
		test_pack_build(&plan, &bytes, &byte_count) == STATUS_OK &&
		weight_format_operations_of(WEIGHT_FORMAT_E4M3_SCALED)
				->stored_byte_count(&shape, &matrix_bytes) ==
			STATUS_OK;
	expect(is_built, "built", "the pack");
	if (is_built) {
		const struct pack_header *const header = bytes;
		/* the tables' order: extents, units, tensors, names (pack.h) */
		struct pack_tensor *const tensors =
			(void *)((unsigned char *)bytes + PACK_BLOCK_BYTES +
				 header->extent_count *
					 sizeof(struct pack_extent) +
				 header->unit_count *
					 sizeof(struct pack_unit_record));
		char *const names = (char *)(tensors + header->tensor_count);
		struct pack_tensor *const expert = &tensors[1];
		names[tensors[0].name_byte_offset] = 'a';
		memcpy(names + expert->name_byte_offset, TENSOR,
		       sizeof(TENSOR) - 1u);
		expert->name_byte_count = sizeof(TENSOR) - 1u;
		expert->weight_format = WEIGHT_FORMAT_E4M3_SCALED;
		expert->bits_per_weight = EXPERT_BITS;
		expert->element_type = PACK_ELEMENT_UINT8;
		expert->dimension_count = MATRIX_DIMENSIONS;
		expert->dimensions[0] = OUTPUTS;
		expert->dimensions[1] = INPUTS;
		expert->byte_count = matrix_bytes;
		test_pack_reseal(bytes);
		file_written("original.anemone", bytes, (size_t)byte_count);
	}
	free(bytes);
}

/* The command line through main.c's path in a child, what it prints in text */
static void program_run(char **arguments, int count, const char *which)
{
	FILE *const output = tmpfile();
	text[0] = '\0';
	expect(output != NULL, "an output", which);
	if (output == NULL)
		return;
	(void)fflush(NULL);
	const pid_t child = fork();
	if (child == 0) {
		if (dup2(fileno(output), STDERR_FILENO) != STDERR_FILENO ||
		    dup2(fileno(output), STDOUT_FILENO) != STDOUT_FILENO)
			_exit(PROGRAM_SUCCEEDED);
		struct axis_arguments_record expanded = { 0 };
		const int status = axis_expand(count, arguments, &expanded) ?
					   run_program(expanded.count,
						       expanded.values,
						       &expanded) :
					   PROGRAM_WRONG_USAGE;
		(void)fflush(NULL);
		_exit(status);
	}
	int status = 0;
	expect(child > 0 && waitpid(child, &status, 0) == child &&
		       WIFEXITED(status) &&
		       WEXITSTATUS(status) == PROGRAM_FAILED,
	       "it ends as a failed program", which);
	(void)fseek(output, 0L, SEEK_SET);
	text[fread(text, 1u, sizeof(text) - 1u, output)] = '\0';
	(void)fclose(output);
}

/* last_step: the first step that looks for the model in the pack, and ends there */
static void split_checked(const char *split, const char *last_step,
			  bool is_first)
{
	char program[] = "anemone", command[] = "generate",
	     turbo[] = "--turbo_load=0";
	char placement[PATH_BYTES], model_dir[PATH_BYTES], ids[PATH_BYTES],
		fitq2_dir[PATH_BYTES], tables_path[PATH_BYTES],
		pack_path[PATH_BYTES];
	(void)snprintf(placement, sizeof(placement), "--placement=%s", split);
	(void)snprintf(model_dir, sizeof(model_dir), "--model_dir=%s", folder);
	(void)snprintf(ids, sizeof(ids), "--prompt_token_ids=%s/ids.json",
		       folder);
	(void)snprintf(fitq2_dir, sizeof(fitq2_dir), "--fitq2_dir=%s/fitq2",
		       folder);
	(void)snprintf(tables_path, sizeof(tables_path), "%s/tokenizer.bin",
		       folder);
	(void)snprintf(pack_path, sizeof(pack_path), "%s/original.anemone",
		       folder);
	char *by_folder[] = {
		program, command, placement, turbo, ids, model_dir
	};
	char *by_path[] = { program, command,	placement,   turbo,
			    ids,     fitq2_dir, tables_path, pack_path };
	const struct {
		char **words;
		size_t count;
		const char *form;
		bool names_folder;
	} runs[] = { { by_folder, COUNT_OF(by_folder), "by --model_dir", true },
		     { by_path, COUNT_OF(by_path), "by its path", false } };
	for (size_t run = 0; run < COUNT_OF(runs); run++) {
		const int failed_before = failures;
		char which[PATH_BYTES];
		(void)snprintf(which, sizeof(which), "%s %s", split,
			       runs[run].form);
		program_run(runs[run].words, (int)runs[run].count, which);
		expect(strstr(text, " come from ") != NULL &&
			       strstr(text, ": 1 matrices, ") != NULL,
		       "the expert's matrix is the folder's", which);
		expect(strstr(text, "\nopen the copies ") != NULL &&
			       strstr(text, "\nopen the pack ") != NULL &&
			       strstr(text, "\nprepare the pack's digests ") !=
				       NULL,
		       "the pack of both sources opens", which);
		expect(strstr(text, is_first && run == 0 ?
					    "the next start knows them" :
					    "checked by an earlier start") !=
			       NULL,
		       "the first run alone checks the shard", which);
		expect((strstr(text, "model_dir: original.anemone -> ") !=
			NULL) == runs[run].names_folder,
		       "the folder's pack is held to its file", which);
		expect(strstr(text, last_step) != NULL,
		       "it ends where the model is looked for", which);
		if (failures != failed_before)
			(void)fprintf(stderr, "%s\n", text);
	}
}

int main(void)
{
	static const char *const names[] = {
		"fitq2/fitq_manifest.json", shard_file, "tokenizer.bin",
		"original.anemone",	    "ids.json", RECEIPTS
	};
	static const char *const folders[] = { "fitq2", "config/anemone",
					       "config", "" };
	static const char ids[] = "[1,2,3]";
	const char *const base = getenv("TMPDIR");
	char path[PATH_BYTES];
	(void)snprintf(folder, sizeof(folder), "%s/ds41f_fitq2_folder_XXXXXX",
		       base != NULL ? base : "/tmp");
	expect(mkdtemp(folder) != NULL, "made", "the folder");
	(void)snprintf(path, sizeof(path), "%s/fitq2", folder);
	expect(mkdir(path, S_IRWXU) == 0, "made", "the FITQ 2.0 folder");
	/* no storage profile and no receipt of this machine */
	(void)snprintf(path, sizeof(path), "%s/config", folder);
	expect(setenv("XDG_CONFIG_HOME", path, 1) == 0, "set",
	       "the configuration folder");
	fitq2_written();
	tables_written();
	pack_written();
	file_written("ids.json", ids, sizeof(ids) - 1u);
	if (failures == 0) {
		split_checked("tp4_fitq2",
			      "the step \"match the tokenizer\" failed", true);
		split_checked("pp5_fitq2",
			      "the step \"take the map's layout\" failed",
			      false);
		split_checked("pp4_fitq2",
			      "the step \"take the map's layout\" failed",
			      false);
	}
	for (size_t name = 0; name < COUNT_OF(names); name++) {
		(void)snprintf(path, sizeof(path), "%s/%s", folder,
			       names[name]);
		expect(unlink(path) == 0, "removed", names[name]);
	}
	for (size_t name = 0; name < COUNT_OF(folders); name++) {
		(void)snprintf(path, sizeof(path), "%s/%s", folder,
			       folders[name]);
		expect(rmdir(path) == 0, "removed", path);
	}
	(void)printf("%s\n", failures == 0 ? "ds41f_fitq2_folder_test: PASS" :
					     "ds41f_fitq2_folder_test: FAIL");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
