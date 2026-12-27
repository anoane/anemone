/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_descriptor_test: the EXL3 map descriptor (exl3_descriptor.h) and the run's map check (model_instance_map_check,
 * model_registry.h) on the tests' function model (test_function_model.h), with no model of the build needed. Its
 * pack's routed matrices are EXL3 of TEST_WIDTH, and the descriptor is written as the converter writes it beside a map
 * file in a fresh folder, against the entry's EXL3 map model:
 *   - each rule's refusal is seen with its status and its line, the binding to the open pack (its size, its header
 *     digest, the tables' digest where they were read) included, and a model of a layer less;
 *   - it holds with each quality (none only with the opt-in), through a link to the map, with the tables or without;
 *   - what lies at the sidecar's place: a map path too long for it, a link to nothing, a folder, an empty file, one too
 *     large, bytes that are not JSON;
 *   - with nothing beside the map, a pack the model lists as established (its digest and its size together) is served
 *     and any other only on the opt-in, whatever path opened it, while a descriptor beside it decides;
 *   - the outside world failing through the fault points of the checking builds;
 *   - a pack with one matrix of another width in a layer (the mixed pack) is described as such and refused by the
 *     uniform descriptor; a pack of no EXL3 matrix is refused, naming the first routed matrix by the test model's
 *     name (test_function_model_matrix_name);
 *   - an instance: of the test model (not listed, then opted in), of an entry of no EXL3 map, bound to a pack of a
 *     model the build does not carry, and of nothing;
 *   - format_version 2's codebooks (a codebook a layer and kind): mul1 named as such holds, another word is refused,
 *     and the A4NX pack (test_function_model_a4nx_pack_open) holds only on the opt-in, whatever its quality, and
 *     only under a version 2 descriptor that names it.
 *   - format_version 3's original_layers: the hybrid pack (test_function_model_hybrid_pack_open) holds on the A4NX
 *     splits' admissions alone; a layer of EXL3 matrices named there is refused; pp5_a4nx refuses a map of none.
 * The tensor-core MoE's geometry, the registry's entries and a model's established packs are each model's tests'.
 * A failure is one line on the standard error: the case, the status and the line expected.
 */
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/hooks.h"
#include "common/sha256.h"
#include "engine/formats/exl3/exl3_descriptor.h"
#include "engine/formats/exl3/exl3_format.h"
#include "models/model_registry.h"
#include "support/test_function_model.h"

#define TEST_TEXT_BYTES 65536u
#define TEST_LOG_BYTES 8192u
#define TEST_PATH_BYTES 1024u
/* the pack's routed matrices, and the mixed pack's one matrix of another width */
#define TEST_EXPERT_BITS 3u
#define TEST_WIDTH "K3"
#define OTHER_EXPERT_BITS 2u
#define OTHER_WIDTH "K2"
#define MIXED_LAYER 0u /* the mixed pack's one matrix: layer 0's first w2 */
#define MIXED_EXPERT 0u
#define MIXED_KIND 1u
#define NO_MIXED_LAYER TEST_FUNCTION_MODEL_LAYERS
#define HYBRID_ORIGINAL_LAYER \
	1u /* the hybrid pack's layer of bfloat16 routed matrices */
#define HYBRID_EXL3_LAYER 0u
#define SOME_DIGEST \
	"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
#define HEX_PER_BYTE 2u
#define DIGEST_DIGITS ((size_t)HEX_PER_BYTE * SHA256_DIGEST_BYTES)
#define QUOTE_BYTES 2u
#define TEST_QUALITY_BYTES 4096u
#define TEST_MAP_SUFFIX ".exl3map"
/* map names at the sidecar's edge: the longest with room for its sidecar's name, one byte more, and NAME_MAX */
#define TEST_EDGE_NAMES 3u
#define TEST_MISMATCHED_PACKS \
	2u /* the listed pack's digest at another size, and its size with another digest */
#define NIBBLE_BITS 4u
#define NIBBLE_MASK 15u
#define PUT_FORMAT_PARAMETER 2
#define PUT_VALUES_PARAMETER 3
#define TABLES "the front end's tables"
#define ARCHITECTURES "[\"TestFunctionModel\"]"
#define REFERENCE "the test function model's map, qualified by this test"
#define ESTABLISHED \
	"{\"status\": \"established\", \"reference\": \"" REFERENCE "\"}"
/* a descriptor's own reference beside a listed pack: it goes on the line, not the list's name */
#define OWN_REFERENCE "a listed pack's descriptor, by its own reference"

/* The refusals below spell the test model's numbers and the converter's multiplier */
#define SPELLED_LAYERS 2u
#define SPELLED_EXPERTS 4u
#define SPELLED_HIDDEN 256u
#define SPELLED_INTERMEDIATE 128u
#define SPELLED_MULTIPLIER 0x83DCD12Du
_Static_assert(TEST_FUNCTION_MODEL_LAYERS == SPELLED_LAYERS &&
		       TEST_FUNCTION_MODEL_EXPERTS == SPELLED_EXPERTS &&
		       TEST_FUNCTION_MODEL_HIDDEN == SPELLED_HIDDEN &&
		       TEST_FUNCTION_MODEL_EXPERT_INNER == SPELLED_INTERMEDIATE,
	       "the refusals' numbers are the test function model's");
_Static_assert(EXL3_MUL1_MULTIPLIER == SPELLED_MULTIPLIER,
	       "the refusals' multiplier is the converter's");

struct text {
	char bytes[TEST_TEXT_BYTES];
	size_t used;
	bool is_short;
};

/* The first old_text of the descriptor written as the converter writes it becomes new_text: one rule broken */
struct refusal_case {
	const char *old_text, *new_text;
	result_status status;
	const char *line;
};
static const struct refusal_case refusals[] = {
	{ "\"format_version\": 1", "\"format_version\": 4", STATUS_UNSUPPORTED,
	  "format_version is 4: this build reads 1, 2 and 3" },
	{ "\"format_version\": 1", "\"format_version\": 3",
	  STATUS_INVALID_ARGUMENT, "the descriptor has no codebooks" },
	{ "\"format_version\": 1", "\"format_version\": 2",
	  STATUS_INVALID_ARGUMENT, "the descriptor has no codebooks" },
	{ "\"format_version\": 1,", "\"format_version\": 1, \"codebooks\": {},",
	  STATUS_INVALID_ARGUMENT,
	  "the descriptor holds \"codebooks\", which it does not define" },
	{ "\"format_version\": 1,", "", STATUS_INVALID_ARGUMENT,
	  "the descriptor has no format_version" },
	{ "{", "[", STATUS_INVALID_ARGUMENT, "not one JSON object" },
	{ "\"map\": {", "\"map\": {\"file\": \"twice\", ",
	  STATUS_INVALID_ARGUMENT, "an object holds a key twice" },
	{ "\"codebook\": {", "\"codebook\": {\"other\": 1, ",
	  STATUS_INVALID_ARGUMENT,
	  "codebook holds \"other\", which it does not define" },
	{ "\"native_pack_header_digest\"", "\"native_header_digest\"",
	  STATUS_INVALID_ARGUMENT, "map holds \"native_header_digest\"" },
	{ "\"quantiser\": {\"source\": \"test @ 0\", ", "\"quantiser\": {",
	  STATUS_INVALID_ARGUMENT, "quantiser has no source" },
	{ "\"source\": \"test @ 0\"", "\"source\": \" \\t\"",
	  STATUS_INVALID_ARGUMENT, "quantiser.source is \" \\t\", not a text" },
	{ "\"model_type\": \"" TEST_FUNCTION_MODEL_FOLDER "\"",
	  "\"model_type\": \"other_model\"", STATUS_UNSUPPORTED,
	  "architecture.model_type is \"other_model\", the model's \"" TEST_FUNCTION_MODEL_FOLDER
	  "\"" },
	{ "\"model_type\": \"" TEST_FUNCTION_MODEL_FOLDER "\"",
	  "\"model_type\": null", STATUS_UNSUPPORTED,
	  "architecture.model_type is null" },
	{ "\"0x83DCD12D\"", "\"0x83DCD12E\"", STATUS_UNSUPPORTED,
	  "codebook.mul1_multiplier is \"0x83DCD12E\": this build decodes \"0x83DCD12D\"" },
	{ "\"layers\": 2", "\"layers\": 3", STATUS_INVALID_ARGUMENT,
	  "experts.layers is 3, the model's 2" },
	{ "\"layers\": 2", "\"layers\": \"2\"", STATUS_INVALID_ARGUMENT,
	  "experts.layers is \"2\", not a whole number" },
	{ "\"experts_per_layer\": 4", "\"experts_per_layer\": 8",
	  STATUS_INVALID_ARGUMENT,
	  "experts.experts_per_layer is 8, the model's 4" },
	{ "\"hidden\": 256", "\"hidden\": 512", STATUS_INVALID_ARGUMENT,
	  "experts.hidden is 512, the model's 256" },
	{ "\"intermediate\": 128", "\"intermediate\": 64",
	  STATUS_INVALID_ARGUMENT,
	  "experts.intermediate is 64, the model's 128" },
	{ "\"w2\": [256, 128]", "\"w2\": [128, 256]", STATUS_INVALID_ARGUMENT,
	  "experts.matrices.w2 is 128, the model's 256" },
	{ "\"w2\": [256, 128]", "\"w2\": [256, 128, 1]",
	  STATUS_INVALID_ARGUMENT,
	  "experts.matrices.w2 is not [outputs, inputs]" },
	{ "\"w2\": [256, 128]", "\"w2\": [256]", STATUS_INVALID_ARGUMENT,
	  "experts.matrices.w2 is not [outputs, inputs]" },
	{ "\"w2\": [256, 128]", "\"w2\": 256", STATUS_INVALID_ARGUMENT,
	  "experts.matrices.w2 is not [outputs, inputs]" },
	{ "\"0\": {\"w1\": {\"K3\": 4}", "\"0\": {\"w1\": {\"K3\": 3}",
	  STATUS_INVALID_ARGUMENT,
	  "widths.0.w1 gives 3 of K3, the pack holds 4" },
	{ "\"0\": {\"w1\": {\"K3\": 4}", "\"0\": {\"w1\": {\"K2\": 4}",
	  STATUS_INVALID_ARGUMENT,
	  "widths.0.w1 gives 4 of K2, the pack holds 0" },
	{ "\"0\": {\"w1\": {\"K3\": 4}", "\"0\": {\"w1\": {\"K9\": 4}",
	  STATUS_INVALID_ARGUMENT, "widths.0.w1: \"K9\" names no EXL3 width" },
	{ "\"0\": {\"w1\": {\"K3\": 4}", "\"0\": {\"w1\": {\"K3\": 0}",
	  STATUS_INVALID_ARGUMENT, "widths.0.w1.K3 is 0" },
	{ "{\"w1\": {\"K3\": 4}", "{\"w1\": 4", STATUS_INVALID_ARGUMENT,
	  "widths.0.w1 is 4, not an object" },
	{ "\"0\": {", "\"00\": {", STATUS_INVALID_ARGUMENT,
	  "widths holds the layer \"00\": the model's are 0 to 1" },
	{ "\"1\": {", "\"2\": {", STATUS_INVALID_ARGUMENT,
	  "widths holds the layer \"2\": the model's are 0 to 1" },
	{ "\"w2\": {\"K3\"", "\"w4\": {\"K3\"", STATUS_INVALID_ARGUMENT,
	  "widths.0 holds \"w4\", which it does not define" },
	{ "\"matrices\": {\"K3\": 24", "\"matrices\": {\"K3\": 25",
	  STATUS_INVALID_ARGUMENT,
	  "widths_summary.matrices gives 25 of K3, widths 24" },
	{ "\"matrices\": {\"K3\"", "\"matrices\": {\"mixed\": 1, \"K3\"",
	  STATUS_INVALID_ARGUMENT,
	  "widths_summary.matrices gives 1 of mixed, widths 0" },
	{ "\"layers\": {\"K3\": 2", "\"layers\": {\"K3\": 2, \"mixed\": 1",
	  STATUS_INVALID_ARGUMENT,
	  "widths_summary.layers gives 1 of mixed, widths 0" },
	{ "\"codebook\": {\"mul1_multiplier\": \"0x83DCD12D\"}",
	  "\"codebook\": \"0x83DCD12D\"", STATUS_INVALID_ARGUMENT,
	  "codebook is \"0x83DCD12D\", not an object" },
	{ "\"format_version\": 1,", "\"format_version\": 1, \"extra\": 1,",
	  STATUS_INVALID_ARGUMENT,
	  "the descriptor holds \"extra\", which it does not define" },
	{ "\"status\": \"established\"", "\"status\": \"measured\"",
	  STATUS_UNSUPPORTED,
	  "quality.status is \"measured\": this build serves none, established and recorded" },
	{ "\"quality\": {\"status\": \"established\", ", "\"quality\": {",
	  STATUS_INVALID_ARGUMENT, "quality has no status" },
	{ "\"reference\": \"the test",
	  "\"reference\": \"\", \"was\": \"the test", STATUS_INVALID_ARGUMENT,
	  "quality holds \"was\", which it does not define" },
};

/* another naming of the routed matrices than the model's */
static int other_tensor_name(char *name, size_t bytes, uint32_t layer,
			     uint32_t expert, const char *kind)
{
	return snprintf(name, bytes, "experts.%" PRIu32 ".%" PRIu32 ".%s",
			layer, expert, kind);
}

/* The entry's EXL3 map model (test_function_model_entry.exl3), set before any case */
static const struct exl3_descriptor_model *model;
static char folder[TEST_PATH_BYTES], map[TEST_PATH_BYTES],
	sidecar[TEST_PATH_BYTES], linked_map[TEST_PATH_BYTES],
	capture[TEST_PATH_BYTES];
static unsigned cases_run, failures;

static void put(struct text *text, const char *format, ...)
	__attribute__((format(printf, PUT_FORMAT_PARAMETER,
			      PUT_VALUES_PARAMETER)));
static void put(struct text *text, const char *format, ...)
{
	va_list values;
	va_start(values, format);
	const int written = vsnprintf(text->bytes + text->used,
				      sizeof(text->bytes) - text->used, format,
				      values);
	va_end(values);
	if (written < 0 || (size_t)written >= sizeof(text->bytes) - text->used)
		text->is_short = true;
	else
		text->used += (size_t)written;
}

static void digest_text(const void *bytes, size_t count,
			char text[DIGEST_DIGITS + 1u])
{
	static const char digits[] = "0123456789abcdef";
	unsigned char digest[SHA256_DIGEST_BYTES] = { 0 };
	if (sha256_of(bytes, count, digest) != STATUS_OK)
		failures++;
	for (uint32_t index = 0; index < SHA256_DIGEST_BYTES; index++) {
		text[(size_t)HEX_PER_BYTE * index] =
			digits[digest[index] >> NIBBLE_BITS];
		text[(size_t)HEX_PER_BYTE * index + 1u] =
			digits[digest[index] & NIBBLE_MASK];
	}
	text[DIGEST_DIGITS] = '\0';
}

/* The descriptor of the test model's pack as the converter writes it, its members in the converter's order: its first
 * layers (all but for one case), each matrix of TEST_WIDTH but mixed_layer's first w2 of OTHER_WIDTH (none at
 * NO_MIXED_LAYER); widths, when not NULL, in place of the widths object */
static void descriptor_write_widths(struct text *text,
				    const struct pack_header *header,
				    uint32_t layers, uint32_t mixed_layer,
				    const char *tables_digest,
				    const char *quality, const char *widths)
{
	text->used = 0;
	text->is_short = false;
	put(text,
	    "{\n \"format_version\": 1,\n \"map\": {\"file\": \"map.exl3map\", \"sha256\": \"%s\", "
	    "\"manifest_bytes\": %" PRIu64 ", \"logical_bytes\": %" PRIu64
	    ", \"pack_header_digest\": %" PRIu64
	    ", \"native_pack_header_digest\": %" PRIu64 "},\n",
	    SOME_DIGEST, header->tables_byte_count, header->file_byte_count,
	    header->header_digest, header->tables_digest);
	put(text,
	    " \"architecture\": {\"model_type\": \"%s\", \"architectures\": " ARCHITECTURES
	    ", \"config_sha256\": \"%s\"},\n \"quantiser\": {\"source\": \"test @ 0\", \"index_sha256\": \"%s\", "
	    "\"quantization_config_sha256\": \"%s\"},\n \"codebook\": {\"mul1_multiplier\": \"0x%08X\"},\n"
	    " \"front_end_tables_sha256\": %s,\n",
	    model->model_type, SOME_DIGEST, SOME_DIGEST, SOME_DIGEST,
	    (unsigned)EXL3_MUL1_MULTIPLIER, tables_digest);
	put(text,
	    " \"experts\": {\"layers\": %" PRIu32
	    ", \"experts_per_layer\": %" PRIu32 ", \"hidden\": %" PRIu32
	    ", \"intermediate\": %" PRIu32 ", \"matrices\": {",
	    layers, model->experts_per_layer, model->hidden,
	    model->intermediate);
	for (uint32_t kind = 0; kind < EXL3_DESCRIPTOR_MATRIX_KINDS; kind++)
		put(text, "%s\"%s\": [%" PRIu32 ", %" PRIu32 "]",
		    kind != 0 ? ", " : "", model->matrices[kind].kind,
		    model->matrices[kind].outputs,
		    model->matrices[kind].inputs);
	put(text, "}},\n \"widths\": %s", widths != NULL ? widths : "{");
	for (uint32_t layer = 0; widths == NULL && layer < layers; layer++) {
		put(text, "%s\"%" PRIu32 "\": {", layer != 0 ? ", " : "",
		    layer);
		for (uint32_t kind = 0; kind < EXL3_DESCRIPTOR_MATRIX_KINDS;
		     kind++)
			if (layer == mixed_layer && kind == MIXED_KIND)
				put(text,
				    "%s\"%s\": {\"" TEST_WIDTH "\": %" PRIu32
				    ", \"" OTHER_WIDTH "\": 1}",
				    kind != 0 ? ", " : "",
				    model->matrices[kind].kind,
				    model->experts_per_layer - 1u);
			else
				put(text,
				    "%s\"%s\": {\"" TEST_WIDTH "\": %" PRIu32
				    "}",
				    kind != 0 ? ", " : "",
				    model->matrices[kind].kind,
				    model->experts_per_layer);
		put(text, "}");
	}
	const uint64_t mixed = mixed_layer < layers ? 1u : 0u;
	const uint64_t matrices = (uint64_t)layers * model->experts_per_layer *
				  EXL3_DESCRIPTOR_MATRIX_KINDS;
	put(text,
	    "%s,\n \"widths_summary\": {\"matrices\": {%s\"" TEST_WIDTH
	    "\": %" PRIu64 "}, \"layers\": {\"" TEST_WIDTH "\": %" PRIu64
	    "%s}},\n \"quality\": %s\n}\n",
	    widths != NULL ? "" : "}",
	    mixed != 0 ? "\"" OTHER_WIDTH "\": 1, " : "", matrices - mixed,
	    layers - mixed, mixed != 0 ? ", \"mixed\": 1" : "", quality);
}

static void descriptor_write(struct text *text,
			     const struct pack_header *header, uint32_t layers,
			     uint32_t mixed_layer, const char *tables_digest,
			     const char *quality)
{
	descriptor_write_widths(text, header, layers, mixed_layer,
				tables_digest, quality, NULL);
}

static bool file_put(const char *path, const void *bytes, size_t count)
{
	(void)unlink(path);
	FILE *const file = fopen(path, "wb");
	if (file == NULL)
		return false;
	const bool wrote = fwrite(bytes, 1u, count, file) == count;
	return fclose(file) == 0 && wrote;
}

/* The first old_text in text becomes new_text; false when it is not there or does not fit */
static bool replaced(struct text *text, const char *old_text,
		     const char *new_text)
{
	static char rewritten[TEST_TEXT_BYTES];
	const char *const found = strstr(text->bytes, old_text);
	if (found == NULL)
		return false;
	const int written = snprintf(rewritten, sizeof(rewritten), "%.*s%s%s",
				     (int)(found - text->bytes), text->bytes,
				     new_text, found + strlen(old_text));
	if (written < 0 || (size_t)written >= sizeof(rewritten))
		return false;
	(void)snprintf(text->bytes, sizeof(text->bytes), "%s", rewritten);
	text->used = (size_t)written;
	return true;
}

/* stderr into a file while a check runs, then its lines in log */
struct stderr_capture {
	FILE *diagnostic;
	int saved;
};
static bool capture_start(struct stderr_capture *redirect,
			  char log[TEST_LOG_BYTES])
{
	redirect->diagnostic = tmpfile();
	(void)fflush(stderr);
	redirect->saved = dup(STDERR_FILENO);
	log[0] = '\0';
	if (redirect->diagnostic != NULL && redirect->saved >= 0 &&
	    dup2(fileno(redirect->diagnostic), STDERR_FILENO) == STDERR_FILENO)
		return true;
	failures++;
	if (redirect->diagnostic != NULL)
		(void)fclose(redirect->diagnostic);
	if (redirect->saved >= 0)
		(void)close(redirect->saved);
	return false;
}
static void capture_end(struct stderr_capture *redirect,
			char log[TEST_LOG_BYTES])
{
	(void)fflush(stderr);
	if (dup2(redirect->saved, STDERR_FILENO) != STDERR_FILENO)
		failures++;
	(void)close(redirect->saved);
	if (fseek(redirect->diagnostic, 0L, SEEK_SET) != 0)
		failures++;
	clearerr(redirect->diagnostic);
	log[fread(log, 1u, TEST_LOG_BYTES - 1u, redirect->diagnostic)] = '\0';
	(void)fclose(redirect->diagnostic);
}

/* The admission of a run on that GPU split, without --exl3_unrated_map */
static struct exl3_map_admission on_split(enum gpu_split_code split)
{
	return (struct exl3_map_admission){ .split = &gpu_splits[split] };
}

/* One check of map's descriptor, its stderr in log */
MUST_CHECK static result_status
checked(const char *map_path, const struct pack_record *pack,
	const struct exl3_descriptor_model *checked_model, bool with_tables,
	struct exl3_map_admission admission, char log[TEST_LOG_BYTES])
{
	struct stderr_capture redirect;
	if (!capture_start(&redirect, log))
		return STATUS_INPUT_OUTPUT_ERROR;
	const result_status status = exl3_descriptor_check(
		map_path, pack, checked_model, with_tables ? TABLES : NULL,
		with_tables ? strlen(TABLES) : 0u, admission);
	capture_end(&redirect, log);
	return status;
}

/* The descriptor in text beside the map (none written for NULL), checked under admission: the status and a line in
 * the log */
static void expect_on(const char *label, const struct text *text,
		      const char *map_path, const struct pack_record *pack,
		      const struct exl3_descriptor_model *checked_model,
		      bool with_tables, struct exl3_map_admission admission,
		      result_status status, const char *line)
{
	char log[TEST_LOG_BYTES];
	cases_run++;
	const bool written =
		text == NULL ||
		(!text->is_short && file_put(sidecar, text->bytes, text->used));
	const result_status found =
		written ? checked(map_path, pack, checked_model, with_tables,
				  admission, log) :
			  STATUS_INPUT_OUTPUT_ERROR;
	if (!written || found != status || strstr(log, line) == NULL) {
		(void)fprintf(
			stderr,
			"EXL3 descriptor failure (%s): status %d, expected %d; wanted \"%s\" in: %s\n",
			label, (int)found, (int)status, line, log);
		failures++;
	}
}

/* expect_on on no split whose choice counts, with the opt-in or without it */
static void expect(const char *label, const struct text *text,
		   const char *map_path, const struct pack_record *pack,
		   const struct exl3_descriptor_model *checked_model,
		   bool with_tables, bool admits_unrated, result_status status,
		   const char *line)
{
	expect_on(label, text, map_path, pack, checked_model, with_tables,
		  (struct exl3_map_admission){ .unrated = admits_unrated },
		  status, line);
}

static void refusal_cases(const struct pack_record *pack)
{
	const struct pack_header *const header = pack_header_of(pack);
	char tables[DIGEST_DIGITS + 1u];
	char tables_digest[sizeof(tables) + QUOTE_BYTES];
	char old_text[TEST_PATH_BYTES], new_text[TEST_PATH_BYTES];
	struct text *const text = malloc(sizeof(*text));
	if (text == NULL) {
		failures++;
		return;
	}
	digest_text(TABLES, strlen(TABLES), tables);
	(void)snprintf(tables_digest, sizeof(tables_digest), "\"%s\"", tables);
	for (size_t index = 0; index < sizeof(refusals) / sizeof(refusals[0]);
	     index++) {
		descriptor_write(text, header, model->layers, NO_MIXED_LAYER,
				 tables_digest, ESTABLISHED);
		if (!replaced(text, refusals[index].old_text,
			      refusals[index].new_text)) {
			(void)fprintf(
				stderr,
				"EXL3 descriptor failure: case %zu's text is not in the descriptor\n",
				index);
			failures++;
			continue;
		}
		expect(refusals[index].line, text, map, pack, model, true,
		       false, refusals[index].status, refusals[index].line);
	}
	/* the binding to the open pack: its size and header digest */
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER,
			 tables_digest, ESTABLISHED);
	(void)snprintf(old_text, sizeof(old_text),
		       "\"logical_bytes\": %" PRIu64, header->file_byte_count);
	(void)snprintf(new_text, sizeof(new_text),
		       "\"logical_bytes\": %" PRIu64,
		       header->file_byte_count + PACK_BLOCK_BYTES);
	if (!replaced(text, old_text, new_text))
		failures++;
	expect("another size", text, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT, "map.logical_bytes is");
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER,
			 tables_digest, ESTABLISHED);
	(void)snprintf(old_text, sizeof(old_text),
		       "\"pack_header_digest\": %" PRIu64,
		       header->header_digest);
	(void)snprintf(new_text, sizeof(new_text),
		       "\"pack_header_digest\": %" PRIu64,
		       header->header_digest ^ 1u);
	if (!replaced(text, old_text, new_text))
		failures++;
	expect("another pack", text, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT, "map.pack_header_digest is");
	/* the tables: another digest is refused where the tables were read, and not checked where they were not */
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER,
			 "\"" SOME_DIGEST "\"", ESTABLISHED);
	expect("other tables", text, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT,
	       "front_end_tables_sha256 is \"" SOME_DIGEST "\", the tables'");
	expect("other tables, not read", text, map, pack, model, false, false,
	       STATUS_OK, "quality established");
	/* a layer short */
	descriptor_write(text, header, model->layers - 1u, NO_MIXED_LAYER,
			 tables_digest, ESTABLISHED);
	(void)snprintf(old_text, sizeof(old_text), "\"layers\": %" PRIu32,
		       model->layers - 1u);
	(void)snprintf(new_text, sizeof(new_text), "\"layers\": %" PRIu32,
		       model->layers);
	if (!replaced(text, old_text, new_text))
		failures++;
	expect("a layer short", text, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT, "widths gives 1 layers, the model 2");
	/* the model of one layer less: the pack's last layer holds EXL3 matrices no routed expert of it has */
	struct exl3_descriptor_model shorter = *model;
	shorter.layers = model->layers - 1u;
	descriptor_write(text, header, model->layers - 1u, NO_MIXED_LAYER,
			 tables_digest, ESTABLISHED);
	expect("EXL3 matrices beyond the model's", text, map, pack, &shorter,
	       true, false, STATUS_INVALID_ARGUMENT,
	       "the pack holds 24 EXL3 matrices, the model's routed experts 12");
	descriptor_write_widths(text, header, model->layers, NO_MIXED_LAYER,
				tables_digest, ESTABLISHED, "[]");
	expect("widths not an object", text, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT, "widths is not an object");
	free(text);
}

static void quality_cases(const struct pack_record *pack)
{
	const struct pack_header *const header = pack_header_of(pack);
	struct text *const text = malloc(sizeof(*text));
	char quality[TEST_QUALITY_BYTES], digest[DIGEST_DIGITS + 1u];
	static const char capture_bytes[] =
		"{\"nll\": [], \"scope\": \"test\"}\n";
	if (text == NULL ||
	    !file_put(capture, capture_bytes, strlen(capture_bytes))) {
		failures++;
		free(text);
		return;
	}
	digest_text(capture_bytes, strlen(capture_bytes), digest);
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 ESTABLISHED);
	expect("established", text, map, pack, model, true, false, STATUS_OK,
	       "widths " TEST_WIDTH " 24, quality established (" REFERENCE
	       ")\n");
	expect("established, through a link", NULL, linked_map, pack, model,
	       true, false, STATUS_OK, "quality established");
	/* the model's names of its routed matrices are the ones read: another naming finds none, and none is refused */
	struct exl3_descriptor_model renamed = *model;
	renamed.expert_tensor_name = other_tensor_name;
	expect("routed matrices of another name", text, map, pack, &renamed,
	       true, false, STATUS_INVALID_ARGUMENT,
	       "the pack holds no EXL3 matrix experts.0.0.w1 of (");
	renamed.expert_tensor_name = NULL;
	expect("no names of the routed matrices", text, map, pack, &renamed,
	       true, false, STATUS_INVALID_ARGUMENT, "");
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 "{\"status\": \"none\"}");
	expect("none", text, map, pack, model, true, false, STATUS_UNSUPPORTED,
	       "quality none: no NLL/PPL capture or qualification covers the map");
	expect("none, opted in", text, map, pack, model, true, true, STATUS_OK,
	       "quality none (" EXL3_DESCRIPTOR_OPT_IN ": no quality claim)");
	expect("none, opted in, the whole line's end", text, map, pack, model,
	       false, true, STATUS_OK,
	       ": " TEST_FUNCTION_MODEL_FOLDER ", test @ 0, widths " TEST_WIDTH
	       " 24, quality none (" EXL3_DESCRIPTOR_OPT_IN
	       ": no quality claim)\n");
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 "{\"status\": \"none\", \"reference\": \"x\"}");
	expect("none with a reference", text, map, pack, model, true, true,
	       STATUS_INVALID_ARGUMENT,
	       "quality holds \"reference\", which it does not define");
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 "{\"status\": \"established\", \"reference\": \"\"}");
	expect("established without a reference", text, map, pack, model, true,
	       false, STATUS_INVALID_ARGUMENT,
	       "quality.reference is \"\", not a text");
	descriptor_write(
		text, header, model->layers, NO_MIXED_LAYER, "null",
		"{\"status\": \"established\", \"reference\": \" \\n \"}");
	expect("established by a reference of spaces", text, map, pack, model,
	       true, false, STATUS_INVALID_ARGUMENT,
	       "quality.reference is \" \\n \", not a text");
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 "\"none\"");
	expect("quality not an object", text, map, pack, model, true, true,
	       STATUS_INVALID_ARGUMENT, "quality is \"none\", not an object");
	(void)snprintf(
		quality, sizeof(quality),
		"{\"status\": \"recorded\", \"record\": \"%s\", \"sha256\": \"%s\"}",
		capture, digest);
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 quality);
	expect("recorded", text, map, pack, model, true, false, STATUS_OK,
	       "quality recorded (");
	(void)snprintf(
		quality, sizeof(quality),
		"{\"status\": \"recorded\", \"record\": \"%s\", \"sha256\": \"" SOME_DIGEST
		"\"}",
		capture);
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 quality);
	expect("recorded, another capture", text, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT,
	       "quality.sha256 is \"" SOME_DIGEST "\", the record's");
	(void)snprintf(
		quality, sizeof(quality),
		"{\"status\": \"recorded\", \"record\": \"%s.missing\", \"sha256\": \"%s\"}",
		capture, digest);
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 quality);
	expect("recorded, no capture", text, map, pack, model, true, false,
	       STATUS_INPUT_OUTPUT_ERROR,
	       ".missing cannot be opened: No such file or directory");
	(void)snprintf(
		quality, sizeof(quality),
		"{\"status\": \"recorded\", \"record\": \"%s\", \"sha256\": \"xyz\"}",
		capture);
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 quality);
	expect("recorded, no SHA-256", text, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT,
	       "quality.sha256 is \"xyz\", the record's");
	(void)snprintf(quality, sizeof(quality),
		       "{\"status\": \"recorded\", \"record\": \"%s\"}",
		       capture);
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 quality);
	expect("recorded without its sha256", text, map, pack, model, true,
	       false, STATUS_INVALID_ARGUMENT, "quality has no sha256");
	(void)snprintf(
		quality, sizeof(quality),
		"{\"status\": \"recorded\", \"record\": \"capture.json\", \"sha256\": \"%s\"}",
		digest);
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 quality);
	expect("recorded, a relative path", text, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT,
	       "quality.record is \"capture.json\", not an absolute path");
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 ESTABLISHED);
	if (!replaced(text, ARCHITECTURES, "null"))
		failures++;
	expect("no architectures", text, map, pack, model, false, false,
	       STATUS_OK, "quality established");
	(void)unlink(capture);
	free(text);
}

/* What lies at the sidecar's place: a link to nothing, a folder, an empty file, one too large */
static void file_cases(const struct pack_record *pack)
{
	char *const large = calloc(EXL3_DESCRIPTOR_MOST_BYTES + 1u, 1u);
	char missing[TEST_PATH_BYTES + sizeof("/missing")];
	char *const long_map = malloc(PATH_MAX);
	if (long_map !=
	    NULL) { /* a map path whose sidecar's would not fit PATH_MAX */
		memset(long_map, 'a', PATH_MAX);
		long_map[0] = '/';
		long_map[PATH_MAX - strlen(EXL3_DESCRIPTOR_SUFFIX)] = '\0';
		expect("a map path too long for its sidecar", NULL, long_map,
		       pack, model, true, false, STATUS_INVALID_ARGUMENT,
		       "is too long for its sidecar");
	} else
		failures++;
	free(long_map);
	(void)unlink(sidecar);
	(void)snprintf(missing, sizeof(missing), "%s/missing", folder);
	if (symlink(missing, sidecar) != 0)
		failures++;
	expect("a link to nothing", NULL, map, pack, model, true, false,
	       STATUS_INPUT_OUTPUT_ERROR,
	       "the file cannot be opened: No such file or directory");
	(void)unlink(sidecar);
	if (mkdir(sidecar, S_IRWXU) != 0)
		failures++;
	expect("a folder", NULL, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT,
	       "the file is not a regular file of at most 1048576 bytes");
	(void)rmdir(sidecar);
	if (!file_put(sidecar, "", 0u))
		failures++;
	expect("empty", NULL, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT, "not one JSON object");
	if (large == NULL ||
	    !file_put(sidecar, large, EXL3_DESCRIPTOR_MOST_BYTES + 1u))
		failures++;
	expect("too large", NULL, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT,
	       "the file is not a regular file of at most 1048576 bytes");
	if (large == NULL || !file_put(sidecar, large, PACK_BLOCK_BYTES))
		failures++;
	expect("not JSON", NULL, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT, "not one JSON object");
	(void)unlink(sidecar);
	free(large);
}

/* No sidecar at a map path: listed served, not listed refused, not listed served on the opt-in */
static void absent_at(const char *path, const struct pack_record *pack,
		      const struct exl3_descriptor_model *listed)
{
	expect("absent, listed", NULL, path, pack, listed, true, false,
	       STATUS_OK,
	       ".descriptor.json: the established pack test (header digest");
	expect("absent, not listed", NULL, path, pack, model, true, false,
	       STATUS_UNSUPPORTED,
	       ".descriptor.json: none here, and the pack (header digest");
	expect("absent, not listed, opted in", NULL, path, pack, model, true,
	       true, STATUS_OK, "not list as established (header digest");
}

/* No descriptor beside the map: what the open pack carries decides, whatever the path that opened it names: the map,
 * a flat replica's <digest>.anemone, a source no longer there (the storage profile's fallback to its replica), a map
 * whose name leaves no room for its sidecar's (over NAME_MAX - EXL3_DESCRIPTOR_SUFFIX: nothing can be there). A listed
 * pack is served by default, by its header digest and size together, any other only on the opt-in; a descriptor that
 * is there stays authoritative either way. */
static void absent_cases(const struct pack_record *pack)
{
	const struct pack_header *const header = pack_header_of(pack);
	const struct exl3_established_pack packs[] = {
		{ "test", header->header_digest, header->file_byte_count },
		{ "another size", header->header_digest,
		  header->file_byte_count + PACK_BLOCK_BYTES },
		{ "another digest", header->header_digest ^ 1u,
		  header->file_byte_count }
	};
	struct exl3_descriptor_model listed = *model, mismatched = *model;
	listed.established = packs;
	listed.established_count = 1u;
	mismatched.established = &packs[1];
	mismatched.established_count = TEST_MISMATCHED_PACKS;
	char replica[TEST_PATH_BYTES], gone[TEST_PATH_BYTES],
		edge[TEST_EDGE_NAMES][TEST_PATH_BYTES];
	const size_t edge_bytes[TEST_EDGE_NAMES] = {
		NAME_MAX - strlen(EXL3_DESCRIPTOR_SUFFIX),
		NAME_MAX - strlen(EXL3_DESCRIPTOR_SUFFIX) + 1u, NAME_MAX
	};
	bool made = true;
	for (uint32_t index = 0; index < TEST_EDGE_NAMES; index++) {
		char name[NAME_MAX + 1u];
		const size_t stem = edge_bytes[index] - strlen(TEST_MAP_SUFFIX);
		memset(name, 'm', stem);
		memcpy(name + stem, TEST_MAP_SUFFIX, sizeof(TEST_MAP_SUFFIX));
		made = made &&
		       snprintf(edge[index], sizeof(edge[index]), "%s/%s",
				folder, name) > 0 &&
		       file_put(edge[index], "x", 1u);
	}
	struct text *const text = malloc(sizeof(*text));
	if (text == NULL || !made ||
	    snprintf(replica, sizeof(replica), "%s/%" PRIu64 ".anemone", folder,
		     header->header_digest) <= 0 ||
	    snprintf(gone, sizeof(gone), "%s/gone/map.exl3map", folder) <= 0 ||
	    !file_put(replica, "x", 1u)) {
		failures++;
		free(text);
		return;
	}
	const char *const paths[] = { map, replica, gone };
	(void)unlink(sidecar);
	for (size_t index = 0; index < sizeof(paths) / sizeof(paths[0]);
	     index++)
		absent_at(paths[index], pack, &listed);
	for (uint32_t index = 0; index < TEST_EDGE_NAMES; index++)
		absent_at(edge[index], pack, &listed);
	expect("absent, listed by its digest or its size alone", NULL, map,
	       pack, &mismatched, true, false, STATUS_UNSUPPORTED,
	       "is not listed as established");
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 "{\"status\": \"none\"}");
	expect("none beside a listed pack", text, map, pack, &listed, true,
	       false, STATUS_UNSUPPORTED, "quality none: no NLL/PPL capture");
	descriptor_write(text, header, model->layers, NO_MIXED_LAYER, "null",
			 ESTABLISHED);
	expect("established beside a pack not listed", text, map, pack, model,
	       true, false, STATUS_OK, "quality established");
	/* a descriptor beside a pack the model lists: the sidecar is read and its own quality and reference go on the
	 * line, not the list's name */
	descriptor_write(
		text, header, model->layers, NO_MIXED_LAYER, "null",
		"{\"status\": \"established\", \"reference\": \"" OWN_REFERENCE
		"\"}");
	expect("established beside a listed pack", text, map, pack, &listed,
	       true, false, STATUS_OK,
	       "quality established (" OWN_REFERENCE ")\n");
	(void)unlink(sidecar);
	(void)unlink(replica);
	for (uint32_t index = 0; index < TEST_EDGE_NAMES; index++)
		(void)unlink(edge[index]);
	free(text);
}

/* A fault point armed at its call number, against an established or a recorded descriptor */
struct fault_case {
	const char *name;
	uint64_t call;
	bool recorded;
	result_status status;
	const char *line;
};

/* The outside world failing, through the fault points of the checking builds: the sidecar's status, memory and read,
 * the scratch memory, and a recorded capture's status, memory and read */
static void fault_cases(const struct pack_record *pack)
{
#if CHECKING_HOOKS_ENABLED
	static const struct fault_case faults[] = {
		{ "exl3_descriptor_stat", 1, false, STATUS_INPUT_OUTPUT_ERROR,
		  "the file cannot be opened: its status fails" },
		{ "exl3_descriptor_memory", 1, false, STATUS_OUT_OF_MEMORY,
		  "the file cannot be held in memory" },
		{ "exl3_descriptor_read", 1, false, STATUS_INPUT_OUTPUT_ERROR,
		  "the file cannot be read whole" },
		{ "exl3_descriptor_memory", 2, false, STATUS_OUT_OF_MEMORY,
		  "has no memory to be checked in" },
		{ "exl3_descriptor_stat", 2, true, STATUS_INPUT_OUTPUT_ERROR,
		  "capture.json cannot be opened: its status fails" },
		{ "exl3_descriptor_memory", 3, true, STATUS_OUT_OF_MEMORY,
		  "capture.json cannot be held in memory" },
		{ "exl3_descriptor_read", 2, true, STATUS_INPUT_OUTPUT_ERROR,
		  "capture.json cannot be read whole" },
	};
	static const char capture_bytes[] = "{\"nll\": []}\n";
	struct text *const text = malloc(sizeof(*text));
	char quality[TEST_QUALITY_BYTES], digest[DIGEST_DIGITS + 1u];
	if (text == NULL ||
	    !file_put(capture, capture_bytes, strlen(capture_bytes))) {
		failures++;
		free(text);
		return;
	}
	digest_text(capture_bytes, strlen(capture_bytes), digest);
	(void)snprintf(
		quality, sizeof(quality),
		"{\"status\": \"recorded\", \"record\": \"%s\", \"sha256\": \"%s\"}",
		capture, digest);
	for (size_t index = 0; index < sizeof(faults) / sizeof(faults[0]);
	     index++) {
		descriptor_write(text, pack_header_of(pack), model->layers,
				 NO_MIXED_LAYER, "null",
				 faults[index].recorded ? quality :
							  ESTABLISHED);
		if (!fault_arm(faults[index].name, faults[index].call))
			failures++;
		expect(faults[index].line, text, map, pack, model, true, false,
		       faults[index].status, faults[index].line);
		if (fault_disarm() < faults[index].call) {
			(void)fprintf(
				stderr,
				"EXL3 descriptor failure: fault %s %" PRIu64
				" was not reached\n",
				faults[index].name, faults[index].call);
			failures++;
		}
	}
	(void)unlink(capture);
	free(text);
#else
	(void)pack;
#endif
}

/* The mixed pack: layer 0's first w2 matrix of OTHER_WIDTH in a layer of TEST_WIDTH. Its own descriptor holds, with
 * a mixed layer; the uniform one is refused at that layer and kind. */
static void mixed_cases(void)
{
	static const struct test_function_model_matrix mixed = { MIXED_LAYER,
								 MIXED_EXPERT,
								 MIXED_KIND };
	struct pack_record *pack = NULL;
	struct text *const text = malloc(sizeof(*text));
	if (text == NULL || test_function_model_mixed_pack_open(
				    TEST_EXPERT_BITS, mixed, OTHER_EXPERT_BITS,
				    &pack) != STATUS_OK) {
		failures++;
		free(text);
		return;
	}
	descriptor_write(text, pack_header_of(pack), model->layers, MIXED_LAYER,
			 "null", ESTABLISHED);
	expect("the mixed pack", text, map, pack, model, true, false, STATUS_OK,
	       "widths " OTHER_WIDTH " 1, " TEST_WIDTH " 23");
	descriptor_write(text, pack_header_of(pack), model->layers,
			 NO_MIXED_LAYER, "null", ESTABLISHED);
	expect("the mixed pack, uniformly described", text, map, pack, model,
	       true, false, STATUS_INVALID_ARGUMENT,
	       "widths.0.w2 gives 0 of " OTHER_WIDTH ", the pack holds 1");
	pack_close(pack);
	free(text);
}

/* The text of a version 2 descriptor's head: format_version 2 and codebooks, every (layer, kind) word, but the first
 * layer's first kind's first_word (NULL: word) */
static void version_2_head(char *head, size_t capacity, const char *word,
			   const char *first_word)
{
	size_t used = (size_t)snprintf(
		head, capacity, "\"format_version\": 2, \"codebooks\": {");
	for (uint32_t layer = 0; layer < model->layers && used < capacity;
	     layer++) {
		used += (size_t)snprintf(head + used, capacity - used,
					 "%s\"%" PRIu32 "\": {",
					 layer != 0 ? ", " : "", layer);
		for (uint32_t kind = 0;
		     kind < EXL3_DESCRIPTOR_MATRIX_KINDS && used < capacity;
		     kind++)
			used += (size_t)snprintf(
				head + used, capacity - used,
				"%s\"%s\": \"%s\"", kind != 0 ? ", " : "",
				model->matrices[kind].kind,
				layer == 0 && kind == 0 && first_word != NULL ?
					first_word :
					word);
		if (used < capacity)
			used += (size_t)snprintf(head + used, capacity - used,
						 "}");
	}
	if (used < capacity)
		(void)snprintf(head + used, capacity - used, "},");
}

/* format_version 2: the mul1 pack's codebooks, and the A4NX pack (only on the opt-in, only under version 2) */
static void codebook_cases(void)
{
	char head[TEST_PATH_BYTES], line[TEST_PATH_BYTES];
	struct pack_record *pack = NULL, *a4nx = NULL;
	struct text *const text = malloc(sizeof(*text));
	if (text == NULL ||
	    test_function_model_pack_open(TEST_EXPERT_BITS, false, &pack) !=
		    STATUS_OK) {
		failures++;
		free(text);
		return;
	}
	descriptor_write(text, pack_header_of(pack), model->layers,
			 NO_MIXED_LAYER, "null", ESTABLISHED);
	version_2_head(head, sizeof(head), "mul1", NULL);
	if (!replaced(text, "\"format_version\": 1,", head))
		failures++;
	expect("version 2, mul1 named", text, map, pack, model, true, false,
	       STATUS_OK, "widths " TEST_WIDTH " 24, quality established");
	expect_on("version 2, mul1 on tp4_exl3", text, map, pack, model, true,
		  on_split(GPU_SPLIT_TP4_EXL3), STATUS_OK,
		  "widths " TEST_WIDTH " 24, quality established");
	expect_on("version 2, mul1 on pp5_a4nx", text, map, pack, model, true,
		  on_split(GPU_SPLIT_PP5_A4NX), STATUS_UNSUPPORTED,
		  " holds no A4NX matrix: serve it on --placement=tp4_exl3\n");
	expect_on("version 2, mul1 on tp4_fitq", text, map, pack, model, true,
		  on_split(GPU_SPLIT_TP4_FITQ), STATUS_UNSUPPORTED,
		  "GPU split tp4_fitq serves a FITQ map");
	descriptor_write(text, pack_header_of(pack), model->layers,
			 NO_MIXED_LAYER, "null", ESTABLISHED);
	version_2_head(head, sizeof(head), "mul1", "a4nx");
	(void)snprintf(line, sizeof(line),
		       "codebooks.0.%s is \"a4nx\", the pack's \"mul1\"",
		       model->matrices[0].kind);
	if (!replaced(text, "\"format_version\": 1,", head))
		failures++;
	expect("version 2, a4nx named for mul1", text, map, pack, model, true,
	       false, STATUS_INVALID_ARGUMENT, line);
	pack_close(pack);
	if (test_function_model_a4nx_pack_open(TEST_EXPERT_BITS, &a4nx) !=
	    STATUS_OK) {
		failures++;
		free(text);
		return;
	}
	descriptor_write(text, pack_header_of(a4nx), model->layers,
			 NO_MIXED_LAYER, "null", ESTABLISHED);
	version_2_head(head, sizeof(head), "a4nx", NULL);
	if (!replaced(text, "\"format_version\": 1,", head))
		failures++;
	expect("the A4NX pack, established", text, map, a4nx, model, true,
	       false, STATUS_UNSUPPORTED,
	       "the map holds 24 A4NX matrices, served only with " EXL3_DESCRIPTOR_OPT_IN
	       " (no quality claim yet) or on its own GPU split, --placement=tp4_a4nx or pp5_a4nx\n");
	expect_on(
		"the A4NX pack on tp4_exl3", text, map, a4nx, model, true,
		on_split(GPU_SPLIT_TP4_EXL3), STATUS_UNSUPPORTED,
		"or on its own GPU split, --placement=tp4_a4nx or pp5_a4nx\n");
	expect_on(
		"the A4NX pack on tp4_fitq", text, map, a4nx, model, true,
		on_split(GPU_SPLIT_TP4_FITQ), STATUS_UNSUPPORTED,
		" holds 24 A4NX matrices: serve it on --placement=tp4_a4nx or pp5_a4nx\n");
	expect("the A4NX pack, opted in", text, map, a4nx, model, true, true,
	       STATUS_OK, "widths " TEST_WIDTH " 24, A4NX matrices 24");
	descriptor_write(text, pack_header_of(a4nx), model->layers,
			 NO_MIXED_LAYER, "null", ESTABLISHED);
	(void)snprintf(
		line, sizeof(line),
		"widths.0.%s: the pack holds matrices of another codebook than mul1",
		model->matrices[0].kind);
	expect("the A4NX pack, version 1", text, map, a4nx, model, true, true,
	       STATUS_UNSUPPORTED, line);
	pack_close(a4nx);
	free(text);
}

/* A routed matrix that is no EXL3 matrix: the pack of bfloat16 experts */
static void original_case(void)
{
	static const struct test_function_model_matrix first = { 0, 0, 0 };
	char name[TEST_FUNCTION_MODEL_MATRIX_NAME_BYTES], line[TEST_PATH_BYTES];
	struct pack_record *pack = NULL;
	struct text *const text = malloc(sizeof(*text));
	if (text == NULL ||
	    !test_function_model_matrix_name(first, name, sizeof(name)) ||
	    test_function_model_pack_open(0, false, &pack) != STATUS_OK) {
		failures++;
		free(text);
		return;
	}
	/* the first routed matrix the check reads, of w1's shape */
	(void)snprintf(line, sizeof(line),
		       "the pack holds no EXL3 matrix %s of (%" PRIu32
		       ", %" PRIu32 ")",
		       name, model->matrices[0].outputs,
		       model->matrices[0].inputs);
	descriptor_write(text, pack_header_of(pack), model->layers,
			 NO_MIXED_LAYER, "null", ESTABLISHED);
	expect("a pack of no EXL3 matrix", text, map, pack, model, true, false,
	       STATUS_INVALID_ARGUMENT, line);
	pack_close(pack);
	free(text);
}

static bool fixture(void)
{
	const char *const base = getenv("TMPDIR") != NULL ? getenv("TMPDIR") :
							    "/tmp";
	const int written = snprintf(folder, sizeof(folder),
				     "%s/exl3_descriptor_test.XXXXXX", base);
	return written > 0 && (size_t)written < sizeof(folder) &&
	       mkdtemp(folder) != NULL &&
	       snprintf(map, sizeof(map), "%s/map.exl3map", folder) > 0 &&
	       snprintf(sidecar, sizeof(sidecar), "%s" EXL3_DESCRIPTOR_SUFFIX,
			map) > 0 &&
	       snprintf(linked_map, sizeof(linked_map), "%s/linked.exl3map",
			folder) > 0 &&
	       snprintf(capture, sizeof(capture), "%s/capture.json", folder) >
		       0 &&
	       file_put(map, "x", 1u) && symlink(map, linked_map) == 0;
}

/* The run's check of an instance, the tensor-core MoE not selected: the status and a line in the log */
static void instance_expect(const char *label,
			    const struct model_instance *checked_instance,
			    const struct pack_record *pack, bool admits_unrated,
			    result_status status, const char *line)
{
	char log[TEST_LOG_BYTES];
	struct stderr_capture redirect;
	cases_run++;
	result_status found = STATUS_INPUT_OUTPUT_ERROR;
	if (capture_start(&redirect, log)) {
		found = model_instance_map_check(
			checked_instance, pack, TABLES, strlen(TABLES),
			(struct exl3_map_admission){ .unrated =
							     admits_unrated },
			0, 0);
		capture_end(&redirect, log);
	}
	if (found != status || strstr(log, line) == NULL) {
		(void)fprintf(
			stderr,
			"EXL3 descriptor failure (%s): status %d, expected %d; wanted \"%s\" in: %s\n",
			label, (int)found, (int)status, line, log);
		failures++;
	}
}

/* An instance of the test model's entry (nothing beside the map: not listed as established), of an entry of no EXL3
 * map, bound to a pack of a model the build does not carry (the test model's own and one naming another), and of
 * nothing */
static void instance_cases(const struct pack_record *pack)
{
	struct pack_record *other = NULL;
	struct model_entry no_exl3 = test_function_model_entry;
	no_exl3.exl3 = NULL;
	const struct model_instance instance = {
		.model = &test_function_model_entry,
		.operations = NULL,
		.map_path = map
	};
	struct model_instance changed = instance;
	(void)unlink(sidecar);
	instance_expect(
		"an instance, not listed", &instance, pack, false,
		STATUS_UNSUPPORTED,
		"is not listed as established: it is served only on " EXL3_DESCRIPTOR_OPT_IN);
	instance_expect("an instance, opted in", &instance, pack, true,
			STATUS_OK,
			"a pack the model does not list as established");
	changed.model = &no_exl3;
	instance_expect("an instance of no EXL3 map", &changed, pack, true,
			STATUS_UNSUPPORTED,
			"the pack names the model \"" TEST_FUNCTION_MODEL_NAME
			"\", of which this build serves no EXL3 map\n");
	model_instance_bind(pack, map, &changed);
	cases_run++;
	if (changed.model != NULL || changed.operations != NULL ||
	    changed.map_path != map ||
	    test_function_model_pack_open(TEST_EXPERT_BITS, true, &other) !=
		    STATUS_OK) {
		(void)fputs(
			"EXL3 descriptor failure (an instance bound to a model the build does not carry)\n",
			stderr);
		failures++;
		return;
	}
	instance_expect("an instance of a model the build does not carry",
			&changed, pack, true, STATUS_UNSUPPORTED,
			"the pack names the model \"" TEST_FUNCTION_MODEL_NAME
			"\", of which this build serves no EXL3 map\n");
	model_instance_bind(other, map, &changed);
	instance_expect(
		"a pack naming another model", &changed, other, true,
		STATUS_UNSUPPORTED,
		"the pack names the model \"" TEST_FUNCTION_MODEL_OTHER_NAME
		"\", of which this build serves no EXL3 map\n");
	model_instance_bind(NULL, map, &changed);
	changed.map_path = NULL;
	cases_run++;
	const struct exl3_map_admission unrated = { .unrated = true };
	if (changed.model != NULL ||
	    model_instance_map_check(&changed, pack, NULL, 0, unrated, 0, 0) !=
		    STATUS_INVALID_ARGUMENT ||
	    model_instance_map_check(NULL, pack, NULL, 0, unrated, 0, 0) !=
		    STATUS_INVALID_ARGUMENT ||
	    model_instance_map_check(&instance, NULL, NULL, 0, unrated, 0, 0) !=
		    STATUS_INVALID_ARGUMENT) {
		(void)fputs(
			"EXL3 descriptor failure (an instance of nothing)\n",
			stderr);
		failures++;
	}
	pack_close(other);
}

/* format_version 3: the hybrid pack (A4NX, layer HYBRID_ORIGINAL_LAYER's routed matrices bfloat16) under a descriptor
 * whose original_layers names that layer, its widths and codebooks the others: served on the A4NX splits alone
 * (tp4_a4nx and pp5_a4nx), refused elsewhere and where original_layers names a layer of EXL3 matrices; pp5_a4nx refuses
 * a map of no original layer, tp4_a4nx serves both */
static void hybrid_cases(void)
{
	char head[TEST_PATH_BYTES], widths[TEST_PATH_BYTES],
		line[TEST_PATH_BYTES],
		name[TEST_FUNCTION_MODEL_MATRIX_NAME_BYTES];
	struct pack_record *hybrid = NULL, *a4nx = NULL;
	struct text *const text = malloc(sizeof(*text));
	static const struct test_function_model_matrix first = { 0, 0, 0 };
	if (text == NULL ||
	    !test_function_model_matrix_name(first, name, sizeof(name)) ||
	    test_function_model_hybrid_pack_open(TEST_EXPERT_BITS,
						 HYBRID_ORIGINAL_LAYER,
						 &hybrid) != STATUS_OK) {
		failures++;
		free(text);
		return;
	}
	/* the EXL3 layer's widths and codebooks, the summary of its matrices alone */
	size_t used = (size_t)snprintf(widths, sizeof(widths), "{\"%u\": {",
				       HYBRID_EXL3_LAYER);
	size_t head_used = (size_t)snprintf(
		head, sizeof(head),
		"\"format_version\": 3, \"codebooks\": {\"%u\": {",
		HYBRID_EXL3_LAYER);
	for (uint32_t kind = 0;
	     kind < EXL3_DESCRIPTOR_MATRIX_KINDS && used < sizeof(widths) &&
	     head_used < sizeof(head);
	     kind++) {
		used += (size_t)snprintf(widths + used, sizeof(widths) - used,
					 "%s\"%s\": {\"" TEST_WIDTH
					 "\": %" PRIu32 "}",
					 kind != 0 ? ", " : "",
					 model->matrices[kind].kind,
					 model->experts_per_layer);
		head_used += (size_t)snprintf(head + head_used,
					      sizeof(head) - head_used,
					      "%s\"%s\": \"a4nx\"",
					      kind != 0 ? ", " : "",
					      model->matrices[kind].kind);
	}
	if (used < sizeof(widths))
		(void)snprintf(widths + used, sizeof(widths) - used, "}}");
	if (head_used < sizeof(head))
		(void)snprintf(head + head_used, sizeof(head) - head_used,
			       "}}, \"original_layers\": [%u],",
			       HYBRID_ORIGINAL_LAYER);
	char summary[TEST_PATH_BYTES], exl3_summary[TEST_PATH_BYTES];
	const uint32_t layer_matrices =
		model->experts_per_layer * EXL3_DESCRIPTOR_MATRIX_KINDS;
	(void)snprintf(summary, sizeof(summary),
		       "\"matrices\": {\"" TEST_WIDTH "\": %" PRIu32
		       "}, \"layers\": {\"" TEST_WIDTH "\": %" PRIu32 "}",
		       model->layers * layer_matrices, model->layers);
	(void)snprintf(exl3_summary, sizeof(exl3_summary),
		       "\"matrices\": {\"" TEST_WIDTH "\": %" PRIu32
		       "}, \"layers\": {\"" TEST_WIDTH "\": 1}",
		       layer_matrices);
	const struct pack_header *const header = pack_header_of(hybrid);
	descriptor_write_widths(text, header, model->layers, NO_MIXED_LAYER,
				"null", ESTABLISHED, widths);
	if (!replaced(text, "\"format_version\": 1,", head) ||
	    !replaced(text, summary, exl3_summary))
		failures++;
	(void)snprintf(line, sizeof(line),
		       "widths " TEST_WIDTH " %" PRIu32
		       ", A4NX matrices %" PRIu32
		       ", 1 layers in the original format",
		       layer_matrices, layer_matrices);
	expect_on("the hybrid map on tp4_a4nx", text, map, hybrid, model, true,
		  on_split(GPU_SPLIT_TP4_A4NX), STATUS_OK, line);
	expect_on("the hybrid map on pp5_a4nx", text, map, hybrid, model, true,
		  on_split(GPU_SPLIT_PP5_A4NX), STATUS_OK, line);
	expect_on("the hybrid A4NX map on tp4_fitq", text, map, hybrid, model,
		  true, on_split(GPU_SPLIT_TP4_FITQ), STATUS_UNSUPPORTED,
		  "GPU split tp4_fitq serves a FITQ map");
	expect("the hybrid map, opted in", text, map, hybrid, model, true, true,
	       STATUS_UNSUPPORTED,
	       "GPU splits tp4_a4nx, pp5_a4nx and tp4_fitq alone serve such a hybrid map");
	expect("the hybrid map, established", text, map, hybrid, model, true,
	       false, STATUS_UNSUPPORTED,
	       "A4NX matrices, served only with " EXL3_DESCRIPTOR_OPT_IN);
	/* original_layers naming the layer of EXL3 matrices: the pack holds no original matrix there */
	char wrong[TEST_PATH_BYTES], named[TEST_PATH_BYTES];
	(void)snprintf(wrong, sizeof(wrong), "\"original_layers\": [%u]",
		       HYBRID_ORIGINAL_LAYER);
	(void)snprintf(named, sizeof(named), "\"original_layers\": [%u]",
		       HYBRID_EXL3_LAYER);
	if (!replaced(text, wrong, named))
		failures++;
	(void)snprintf(
		line, sizeof(line),
		"original_layers holds %u, and the pack holds no original matrix %s",
		HYBRID_EXL3_LAYER, name);
	expect_on("original_layers naming an EXL3 layer", text, map, hybrid,
		  model, true, on_split(GPU_SPLIT_TP4_A4NX),
		  STATUS_INVALID_ARGUMENT, line);
	pack_close(hybrid);
	/* the A4NX map of no original layer: tp4_a4nx's, never pp5_a4nx's */
	if (test_function_model_a4nx_pack_open(TEST_EXPERT_BITS, &a4nx) !=
	    STATUS_OK) {
		failures++;
		free(text);
		return;
	}
	descriptor_write(text, pack_header_of(a4nx), model->layers,
			 NO_MIXED_LAYER, "null", ESTABLISHED);
	version_2_head(head, sizeof(head), "a4nx", NULL);
	if (!replaced(text, "\"format_version\": 1,", head))
		failures++;
	expect_on("the A4NX map on tp4_a4nx", text, map, a4nx, model, true,
		  on_split(GPU_SPLIT_TP4_A4NX), STATUS_OK,
		  "widths " TEST_WIDTH " 24, A4NX matrices 24, quality");
	expect_on(
		"the A4NX map on pp5_a4nx", text, map, a4nx, model, true,
		on_split(GPU_SPLIT_PP5_A4NX), STATUS_UNSUPPORTED,
		"GPU split pp5_a4nx serves a hybrid map whose PRO layers keep the original format");
	pack_close(a4nx);
	free(text);
}

int main(void)
{
	struct pack_record *pack = NULL;
	model = test_function_model_entry.exl3;
	if (model == NULL || !fixture() ||
	    test_function_model_pack_open(TEST_EXPERT_BITS, false, &pack) !=
		    STATUS_OK) {
		(void)fputs("EXL3 descriptor: FAIL (fixture)\n", stderr);
		return EXIT_FAILURE;
	}
	refusal_cases(pack);
	quality_cases(pack);
	file_cases(pack);
	absent_cases(pack);
	fault_cases(pack);
	instance_cases(pack);
	pack_close(pack);
	mixed_cases();
	codebook_cases();
	original_case();
	hybrid_cases();
	(void)unlink(sidecar);
	(void)unlink(linked_map);
	(void)unlink(map);
	(void)rmdir(folder);
	(void)printf(
		"EXL3 descriptor %s: %u cases on the test function model (each refusal, each quality, the sidecar's "
		"place, the absent rule, the faults, the mixed pack, an instance)\n",
		failures == 0 ? "PASS" : "FAIL", cases_run);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
