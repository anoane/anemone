/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_container.c: contract in fitq2_container.h. */
#include "fitq2_container.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/hooks.h"
#include "common/json.h"

#define MANIFEST_NAME "fitq_manifest.json"
#define SHARD_SUFFIX ".safetensors"
#define TEXT_LIMIT \
	1073741824ull /* the bytes of a manifest or of a shard's header */
#define HEADER_LENGTH_BYTES 8u /* before a shard's header */
#define PLACE_ALIGNMENT \
	256u /* of a shard's data, and of every part of as many bytes */
#define SHARD_ALIGNMENT 16384u
#define TILE 16u
#define RING_VALUES 256u
#define WORD_BITS 32u
#define MILLIBITS_A_BYTE 8000u
#define PHASES 4u
#define DEFAULT_A8_BLOCK 128u
#define LEAST_A8_BLOCK 16u
#define MATRIX_DIMENSIONS 2u
#define PART_DIMENSIONS 3u
#define DECIMAL_BASE 10u
#define HEX_BASE 16u
#define LETTER_DIGIT 10 /* 'a' in hexadecimal */
#define HEX_DIGITS (SHA256_DIGEST_BYTES + SHA256_DIGEST_BYTES)
#define UNIT_HEX_BYTES 9u
#define CONTAINER_VERSION 2u
#define FORMAT_PARAMETER 3
#define VALUES_PARAMETER 4
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

/* The strings of a record that name other things: its parts in the shard, its input signs */
struct record_names {
	bool used;
	struct json_value name, sign_in, parts[FITQ2_PARTS];
};
struct shard_text {
	struct json_value file_name;
	uint64_t data_start; /* by the manifest */
};
/* What an open holds until it is done */
struct reading {
	struct fitq2_container container;
	struct record_names *names; /* a record's */
	struct shard_text *shard_texts;
	struct json_value model_type;
	const struct fitq2_expert_shape *experts;
	bool partial;
	uint64_t manifest_bytes;
	struct sha256_stream weights; /* the text of weights_sha256 */
	result_status status;
	char *problem;
};

/* ---- refusals, and a text's small values ---- */

static bool refuse(struct reading *reading, result_status status,
		   const char *format, ...)
	__attribute__((format(printf, FORMAT_PARAMETER, VALUES_PARAMETER)));
/* The first refusal's status and line are kept. Always false. */
static bool refuse(struct reading *reading, result_status status,
		   const char *format, ...)
{
	if (reading->status != STATUS_OK)
		return false;
	va_list values;
	va_start(values, format);
	(void)vsnprintf(reading->problem, FITQ2_PROBLEM_BYTES, format, values);
	va_end(values);
	reading->status = status;
	return false;
}

static bool is_kind(struct json_value value, char first)
{
	return value.text != NULL && value.text[value.begin] == first;
}

static bool is_null(struct json_value value)
{
	return value.text == NULL || is_kind(value, 'n');
}

/* A string's bytes between its quotes, for a line */
static int shown_bytes(struct json_value string)
{
	const size_t count = string.text != NULL ? string.end - string.begin :
						   0;
	return count <= 1u		   ? 0 :
	       count < FITQ2_PROBLEM_BYTES ? (int)(count - 1u - 1u) :
					     (int)FITQ2_PROBLEM_BYTES;
}
static const char *shown(struct json_value string)
{
	return string.text != NULL ? string.text + string.begin + 1u : "";
}

static bool is_string(struct json_value value)
{
	return is_kind(value, '"') && value.end - value.begin > 1u + 1u &&
	       memchr(value.text + value.begin, '\\',
		      value.end - value.begin) == NULL;
}

static bool is_word(struct json_value value, const char *word)
{
	const size_t bytes = strlen(word);
	return is_kind(value, '"') &&
	       value.end - value.begin == bytes + 1u + 1u &&
	       memcmp(value.text + value.begin + 1u, word, bytes) == 0;
}

/* Two strings' order by their bytes, which is their code points' */
static int string_order(struct json_value first, struct json_value second)
{
	const size_t first_bytes = first.end - first.begin,
		     second_bytes = second.end - second.begin;
	const int order = memcmp(
		first.text + first.begin, second.text + second.begin,
		(first_bytes < second_bytes ? first_bytes : second_bytes) - 1u);
	return order != 0 ? order :
			    (first_bytes > second_bytes) -
				    (first_bytes < second_bytes);
}

static bool count_of(struct json_value value, uint64_t most,
		     uint64_t *count_out)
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
	return count <= most;
}

static bool count32_of(struct json_value value, uint32_t *count_out)
{
	uint64_t count = 0;
	if (!count_of(value, UINT32_MAX, &count))
		return false;
	*count_out = (uint32_t)count;
	return true;
}

static bool digest_of(struct json_value value,
		      unsigned char digest[SHA256_DIGEST_BYTES])
{
	if (!is_string(value) ||
	    value.end - value.begin != HEX_DIGITS + 1u + 1u)
		return false;
	for (uint32_t index = 0; index < HEX_DIGITS; index++) {
		const char digit = shown(value)[index];
		int part = 0;
		if (digit >= '0' && digit <= '9')
			part = digit - '0';
		else if (digit >= 'a' && digit <= 'f')
			part = digit - 'a' + LETTER_DIGIT;
		else
			return false;
		unsigned char *const byte = &digest[index >> 1u];
		*byte = (unsigned char)((index & 1u) == 0 ?
						part * (int)HEX_BASE :
						*byte + part);
	}
	return true;
}

/* An array's counts: at most capacity of them, all of them folded into the first and the rest's product where fold is
 * set; false for anything else */
static bool shape_of(struct json_value array, bool fold, uint32_t capacity,
		     uint32_t *dimensions, uint32_t *count_out)
{
	size_t cursor = array.begin;
	struct json_value item;
	uint32_t count = 0, size = 0;
	if (!is_kind(array, '['))
		return false;
	if (fold)
		dimensions[0] = dimensions[1] = 1u;
	for (; json_next(array, &cursor, NULL, &item); count++) {
		if (!count32_of(item, &size) || size == 0 ||
		    (!fold && count == capacity))
			return false;
		if (!fold || count == 0)
			dimensions[count] = size;
		else if (__builtin_mul_overflow(dimensions[1], size,
						&dimensions[1]))
			return false;
	}
	*count_out = fold ? MATRIX_DIMENSIONS : count;
	return true;
}

/* The items of an array or the members of an object */
static uint32_t items_of(struct json_value container)
{
	size_t cursor = container.begin;
	struct json_value item;
	uint32_t count = 0;
	while (json_next(container, &cursor, NULL, &item))
		count++;
	return count;
}

/* Zeroed entries, at least one, or a refusal */
static void *entries_new(struct reading *reading, uint32_t count,
			 size_t entry_bytes)
{
	void *const entries = FAULT_POINT(fitq2_container_memory) ?
				      NULL :
				      calloc((size_t)count + 1u, entry_bytes);
	if (entries == NULL)
		(void)refuse(reading, STATUS_OUT_OF_MEMORY,
			     "no memory for a FITQ 2.0 folder's records");
	return entries;
}

/* An object's members by their names, a value of no text for one that is absent; the keys are in the canonical order,
 * so none is there twice. mask_out: the names found. what names the object in a refusal. */
static bool members_of(struct reading *reading, struct json_value object,
		       const char *const *names, uint32_t name_count,
		       bool others_allowed, struct json_value *values,
		       uint32_t *mask_out, struct json_value owner,
		       const char *what)
{
	struct json_value key, value, before = { 0 };
	uint32_t mask = 0;
	for (uint32_t name = 0; name < name_count; name++)
		values[name] = (struct json_value){ 0 };
	if (!is_kind(object, '{'))
		return refuse(reading, STATUS_CORRUPT_PACK,
			      "%.*s: %s is no object", shown_bytes(owner),
			      shown(owner), what);
	for (size_t cursor = object.begin;
	     json_next(object, &cursor, &key, &value); before = key) {
		uint32_t name = 0;
		if (before.text != NULL && string_order(before, key) >= 0)
			return refuse(
				reading, STATUS_CORRUPT_PACK,
				"%.*s: %s: the key %.*s is out of the canonical order",
				shown_bytes(owner), shown(owner), what,
				shown_bytes(key), shown(key));
		while (name < name_count && !is_word(key, names[name]))
			name++;
		if (name < name_count) {
			values[name] = value;
			mask |= 1u << name;
		} else if (!others_allowed) {
			return refuse(
				reading, STATUS_UNSUPPORTED,
				"%.*s: %s holds the key %.*s, which version 2 does not have",
				shown_bytes(owner), shown(owner), what,
				shown_bytes(key), shown(key));
		}
	}
	*mask_out = mask;
	return true;
}

/* ---- the kinds ---- */

enum record_key {
	KEY_BLOCK,
	KEY_CODE,
	KEY_DTYPE,
	KEY_EFFORT,
	KEY_KIND,
	KEY_LAYER,
	KEY_N,
	KEY_PARTS,
	KEY_ROLE,
	KEY_ROT_IN,
	KEY_ROT_OUT,
	KEY_SHAPE,
	KEY_SHARD,
	KEY_SIGN_IN,
	KEY_TILE_ORDER,
	KEY_UNIT,
	RECORD_KEYS
};
static const char *const record_keys[RECORD_KEYS] = { [KEY_BLOCK] = "block",
						      [KEY_CODE] = "code",
						      [KEY_DTYPE] = "dtype",
						      [KEY_EFFORT] = "effort",
						      [KEY_KIND] = "kind",
						      [KEY_LAYER] = "layer",
						      [KEY_N] = "n",
						      [KEY_PARTS] = "parts",
						      [KEY_ROLE] = "role",
						      [KEY_ROT_IN] = "rot_in",
						      [KEY_ROT_OUT] = "rot_out",
						      [KEY_SHAPE] = "shape",
						      [KEY_SHARD] = "shard",
						      [KEY_SIGN_IN] = "sign_in",
						      [KEY_TILE_ORDER] =
							      "tile_order",
						      [KEY_UNIT] = "unit" };
#define KEY(key) (1u << KEY_##key)
#define COMMON_KEYS                                                     \
	(KEY(KIND) | KEY(LAYER) | KEY(PARTS) | KEY(ROLE) | KEY(SHAPE) | \
	 KEY(SHARD))

/* A kind's word, the keys its records hold (a sign_in of null may be left out), its parts and their dtypes, and whether
 * its values are in tiles or rings of a code, or a matrix with rotations */
static const struct kind_rule {
	const char *word, *parts[FITQ2_PARTS], *dtypes[FITQ2_PARTS];
	uint32_t keys;
	bool has_code, is_matrix;
} kinds[FITQ2_KINDS] = {
	[FITQ2_PACKED] = { .word = "packed",
			   .parts = { "streams", "s_row", "out_signs" },
			   .dtypes = { "U32", "F32", "U32" },
			   .keys = COMMON_KEYS | KEY(CODE) | KEY(EFFORT) |
				   KEY(ROT_IN) | KEY(ROT_OUT) | KEY(SIGN_IN) |
				   KEY(TILE_ORDER) | KEY(UNIT),
			   .has_code = true,
			   .is_matrix = true },
	[FITQ2_PLAIN8] = { .word = "plain8",
			   .parts = { "u8", "s_row", "out_signs" },
			   .dtypes = { "U8", "F32", "U32" },
			   .keys = COMMON_KEYS | KEY(ROT_IN) | KEY(ROT_OUT) |
				   KEY(SIGN_IN),
			   .is_matrix = true },
	[FITQ2_INT8ROW] = { .word = "int8row",
			    .parts = { "u8", "scale" },
			    .dtypes = { "U8", "F16" },
			    .keys = COMMON_KEYS },
	[FITQ2_PACKEDROW] = { .word = "packedrow",
			      .parts = { "streams", "scale" },
			      .dtypes = { "U32", "F16" },
			      .keys = COMMON_KEYS | KEY(CODE) | KEY(EFFORT) |
				      KEY(UNIT),
			      .has_code = true },
	[FITQ2_EXACT] = { .word = "exact",
			  .parts = { "data" },
			  .keys = COMMON_KEYS | KEY(DTYPE) },
	[FITQ2_SIGNS] = { .word = "signs",
			  .parts = { "bits" },
			  .dtypes = { "U32" },
			  .keys = COMMON_KEYS | KEY(BLOCK) | KEY(N) }
};
static const struct dtype {
	const char *word;
	uint32_t byte_count;
} dtypes[] = { { "BOOL", 1 },
	       { "U8", 1 },
	       { "I8", 1 },
	       { "U16", sizeof(uint16_t) },
	       { "I16", sizeof(int16_t) },
	       { "U32", sizeof(uint32_t) },
	       { "I32", sizeof(int32_t) },
	       { "U64", sizeof(uint64_t) },
	       { "I64", sizeof(int64_t) },
	       { "F16", sizeof(uint16_t) },
	       { "BF16", sizeof(uint16_t) },
	       { "F32", sizeof(float) },
	       { "F64", sizeof(double) },
	       { "F8_E4M3", 1 },
	       { "F8_E5M2", 1 } };

/* The dtype of a string, or of a word of kinds' */
static const struct dtype *dtype_of(struct json_value value)
{
	for (uint32_t index = 0; index < COUNT_OF(dtypes); index++)
		if (is_word(value, dtypes[index].word))
			return &dtypes[index];
	return NULL;
}
static uint32_t dtype_bytes(const char *word)
{
	for (uint32_t index = 0; index < COUNT_OF(dtypes); index++)
		if (strcmp(word, dtypes[index].word) == 0)
			return dtypes[index].byte_count;
	return 0;
}

static uint32_t divided_up(uint32_t count, uint32_t by)
{
	return count / by + (count % by != 0 ? 1u : 0u);
}

/* The words of a packedrow row of so many values: whole rings, then one of what is left; 0 for a width that makes no
 * ring */
static uint32_t row_words(const struct fitq2_code_shape *shape, uint32_t width)
{
	const uint32_t tail = width % RING_VALUES;
	const uint32_t steps = tail / shape->step_values;
	if (tail % shape->step_values != 0 || steps % PHASES != 0 ||
	    width % WORD_BITS != 0 ||
	    (tail != 0 && steps * shape->step_bits < shape->state_bits))
		return 0;
	return width / RING_VALUES * shape->tile_words +
	       divided_up(steps * shape->step_bits, WORD_BITS) +
	       divided_up(tail * shape->fine_bits, WORD_BITS);
}

/* The dimensions of a record's part in its shard, and their number; 0 where the record has no such part */
static uint32_t part_shape(const struct fitq2_record *record,
			   enum fitq2_part part,
			   uint32_t dimensions[PART_DIMENSIONS])
{
	const struct fitq2_code_shape *const shape =
		fitq2_code_shape(record->code);
	if (kinds[record->kind].parts[part] == NULL ||
	    (part == FITQ2_PART_OUT_SIGNS && record->rot_out == 1u))
		return 0;
	dimensions[0] = part == FITQ2_PART_OUT_SIGNS ?
				divided_up(record->outputs, WORD_BITS) :
				record->outputs;
	if (part != FITQ2_PART_VALUES)
		return 1u;
	dimensions[1] = record->inputs;
	switch (record->kind) {
	case FITQ2_PACKED:
		dimensions[0] = record->inputs / TILE;
		dimensions[1] = record->outputs / TILE;
		dimensions[MATRIX_DIMENSIONS] = shape->tile_words;
		return PART_DIMENSIONS;
	case FITQ2_PACKEDROW:
		dimensions[1] = row_words(shape, record->inputs);
		return MATRIX_DIMENSIONS;
	case FITQ2_SIGNS:
		dimensions[0] = divided_up(record->inputs, WORD_BITS);
		return 1u;
	case FITQ2_PLAIN8:
	case FITQ2_INT8ROW:
	case FITQ2_EXACT:
	case FITQ2_KINDS:
		break;
	}
	return MATRIX_DIMENSIONS;
}

/* ---- files ---- */

static bool bytes_read(int descriptor, void *bytes, uint64_t count,
		       uint64_t offset)
{
	unsigned char *to = bytes;
	while (count != 0) {
		const ssize_t got = FAULT_POINT(fitq2_container_read) ?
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

/* A text of the file, with a NUL behind it */
static char *text_read(struct reading *reading, int descriptor,
		       const char *name, uint64_t offset, uint64_t bytes)
{
	char *const text = FAULT_POINT(fitq2_container_memory) ?
				   NULL :
				   malloc((size_t)bytes + 1u);
	if (text == NULL) {
		(void)refuse(reading, STATUS_OUT_OF_MEMORY, "%s: no memory",
			     name);
		return NULL;
	}
	text[bytes] = '\0';
	if (bytes_read(descriptor, text, bytes, offset))
		return text;
	free(text);
	(void)refuse(reading, STATUS_INPUT_OUTPUT_ERROR,
		     "%s cannot be read whole", name);
	return NULL;
}

/* A folder's file, or -1: absent_out set where there is none, a refusal for every other reason */
static int file_opened(struct reading *reading, const char *folder_path,
		       const char *name, uint64_t *byte_count_out,
		       bool *absent_out)
{
	char *path = NULL;
	struct stat status;
	*absent_out = false;
	if (asprintf(&path, "%s/%s", folder_path, name) < 0) {
		(void)refuse(reading, STATUS_OUT_OF_MEMORY, "%s: no memory",
			     name);
		return -1;
	}
	const int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	*absent_out = descriptor < 0 && errno == ENOENT;
	free(path);
	if (descriptor >= 0 && fstat(descriptor, &status) == 0 &&
	    S_ISREG(status.st_mode)) {
		*byte_count_out = (uint64_t)status.st_size;
		return descriptor;
	}
	if (descriptor >= 0)
		(void)close(descriptor);
	if (!*absent_out)
		(void)refuse(reading, STATUS_INPUT_OUTPUT_ERROR,
			     "%s/%s cannot be opened as a file", folder_path,
			     name);
	return -1;
}

/* ---- the manifest's meta ---- */

enum meta_key {
	META_A8_BLOCK,
	META_MODEL,
	META_NAMES,
	META_PARTIAL,
	META_FEATURES,
	META_SHARDS,
	META_SIGNATURE,
	META_SIZES,
	META_STATS,
	META_TENSOR_DIGESTS,
	META_TRIM,
	META_WEIGHTS_DIGEST,
	META_KEYS
};
static const char *const meta_keys[META_KEYS] = {
	[META_A8_BLOCK] = "a8_block_size",
	[META_MODEL] = "model",
	[META_NAMES] = "names",
	[META_PARTIAL] = "partial",
	[META_FEATURES] = "required_features",
	[META_SHARDS] = "shards",
	[META_SIGNATURE] = "signature",
	[META_SIZES] = "sizes",
	[META_STATS] = "stats",
	[META_TENSOR_DIGESTS] = "tensor_sha256",
	[META_TRIM] = "trim",
	[META_WEIGHTS_DIGEST] = "weights_sha256"
};
#define META_BIT(key) (1u << META_##key)
#define META_REQUIRED                                             \
	(META_BIT(NAMES) | META_BIT(PARTIAL) | META_BIT(SHARDS) | \
	 META_BIT(SIGNATURE) | META_BIT(TENSOR_DIGESTS) |         \
	 META_BIT(WEIGHTS_DIGEST))
/* what refusals about the manifest's own parts name */
static const struct json_value manifest_owner = { "\"" MANIFEST_NAME "\"", 0,
						  sizeof(MANIFEST_NAME) + 1u };

/* The signature: the digest of the manifest's bytes with its own digits as zeros */
static bool signature_holds(struct reading *reading,
			    struct json_value signature)
{
	const char *const text = reading->container.manifest;
	unsigned char stated[SHA256_DIGEST_BYTES], own[SHA256_DIGEST_BYTES];
	char zeros[HEX_DIGITS];
	struct sha256_stream stream;
	memset(zeros, '0', sizeof(zeros));
	sha256_begin(&stream);
	return (digest_of(signature, stated) &&
		sha256_feed(&stream, text, signature.begin + 1u) == STATUS_OK &&
		sha256_feed(&stream, zeros, sizeof(zeros)) == STATUS_OK &&
		sha256_feed(&stream, text + signature.end - 1u,
			    (size_t)reading->manifest_bytes - signature.end +
				    1u) == STATUS_OK &&
		sha256_finish(&stream, own) == STATUS_OK &&
		memcmp(own, stated, sizeof(own)) == 0) ||
	       refuse(reading, STATUS_CORRUPT_PACK,
		      MANIFEST_NAME ": its signature does not hold");
}

static bool shards_read(struct reading *reading, struct json_value shards)
{
	static const char *const keys[] = { "bytes", "data_offset", "file",
					    "group", "sha256" };
	enum { BYTES, DATA_OFFSET, FILE_NAME, GROUP, DIGEST, SHARD_KEYS };
	struct fitq2_container *const container = &reading->container;
	struct json_value shard, values[SHARD_KEYS];
	size_t cursor = shards.begin;
	uint32_t mask = 0;
	if (!is_kind(shards, '['))
		return refuse(reading, STATUS_CORRUPT_PACK,
			      MANIFEST_NAME ": meta.shards is no array");
	const uint32_t shard_count = items_of(shards);
	container->shards =
		entries_new(reading, shard_count, sizeof(*container->shards));
	reading->shard_texts = entries_new(reading, shard_count,
					   sizeof(*reading->shard_texts));
	while (reading->status == STATUS_OK &&
	       json_next(shards, &cursor, NULL, &shard)) {
		struct fitq2_shard read = { 0 };
		uint64_t data_start = 0;
		if (!members_of(reading, shard, keys, SHARD_KEYS, false, values,
				&mask, manifest_owner, "a shard"))
			return false;
		const struct json_value name = values[FILE_NAME];
		const size_t suffix = sizeof(SHARD_SUFFIX); /* and the quote */
		if (!is_string(name) || shown(name)[0] == '.' ||
		    memchr(shown(name), '/', (size_t)shown_bytes(name)) !=
			    NULL ||
		    name.end - name.begin <= suffix ||
		    memcmp(name.text + name.end - suffix, SHARD_SUFFIX,
			   suffix - 1u) != 0 ||
		    !count_of(values[BYTES], INT64_MAX, &read.byte_count) ||
		    !count_of(values[DATA_OFFSET], read.byte_count,
			      &data_start) ||
		    !digest_of(values[DIGEST], read.sha256) ||
		    data_start < HEADER_LENGTH_BYTES ||
		    data_start % PLACE_ALIGNMENT != 0 ||
		    read.byte_count % SHARD_ALIGNMENT != 0)
			return refuse(
				reading, STATUS_CORRUPT_PACK,
				MANIFEST_NAME
				": shard %" PRIu32
				": its file, bytes, data_offset or sha256 is none a shard has",
				container->shard_count);
		reading->shard_texts[container->shard_count] =
			(struct shard_text){ name, data_start };
		container->shards[container->shard_count++] = read;
	}
	return reading->status == STATUS_OK;
}

/* A layer set may stand beside the original only if it names every layer in order, without the ends. */
static bool all_layers(struct reading *reading, struct json_value partial)
{
	const struct fitq2_expert_shape *const shape = reading->experts;
	struct json_value key, layers, item;
	size_t cursor = partial.begin;
	if (shape == NULL || shape->module == NULL || !shape->layers ||
	    !shape->per_layer || !is_kind(partial, '{') ||
	    !json_next(partial, &cursor, &key, &layers) ||
	    !is_word(key, "layers") || !is_kind(layers, '[') ||
	    items_of(partial) != 1u)
		return refuse(
			reading, STATUS_UNSUPPORTED,
			MANIFEST_NAME
			": a part of a model (expected only meta.partial.layers)");
	cursor = layers.begin;
	for (uint32_t layer = 0; layer < shape->layers; layer++) {
		uint32_t value = 0;
		if (!json_next(layers, &cursor, NULL, &item) ||
		    !count32_of(item, &value) || value != layer)
			return refuse(
				reading, STATUS_UNSUPPORTED,
				"meta.partial.layers: expected layer %" PRIu32,
				layer);
	}
	return !json_next(layers, &cursor, NULL, &item) ||
	       refuse(reading, STATUS_UNSUPPORTED,
		      "meta.partial.layers: too many layers");
}

static bool meta_read(struct reading *reading, struct json_value meta,
		      struct json_value *tensor_digests_out)
{
	static const char *const name_keys[] = { "embedding", "experts", "head",
						 "layers" };
	static const char *const model_keys[] = { "model_type" };
	struct fitq2_container *const container = &reading->container;
	struct json_value values[META_KEYS], names[COUNT_OF(name_keys)],
		feature;
	uint32_t mask = 0, held = 0;
	if (!members_of(reading, meta, meta_keys, META_KEYS, true, values,
			&mask, manifest_owner, "meta"))
		return false;
	if ((mask & META_REQUIRED) != META_REQUIRED ||
	    (mask & (META_BIT(SIZES) | META_BIT(STATS))) != 0)
		return refuse(
			reading, STATUS_CORRUPT_PACK,
			MANIFEST_NAME
			": meta lacks a key of version 2 or holds sizes or stats");
	if (!signature_holds(reading, values[META_SIGNATURE]))
		return false;
	reading->partial = !is_null(values[META_PARTIAL]);
	if (reading->partial && !all_layers(reading, values[META_PARTIAL]))
		return false;
	if (!is_null(values[META_TRIM]))
		return refuse(
			reading, STATUS_UNSUPPORTED,
			MANIFEST_NAME
			": a part of a model (meta.partial or meta.trim)");
	size_t cursor = values[META_FEATURES].begin;
	if (!is_null(values[META_FEATURES]) &&
	    (!is_kind(values[META_FEATURES], '[') ||
	     json_next(values[META_FEATURES], &cursor, NULL, &feature)))
		return refuse(
			reading, STATUS_UNSUPPORTED,
			MANIFEST_NAME
			": meta.required_features names one that this build does not have");
	if (!members_of(reading, values[META_NAMES], name_keys,
			COUNT_OF(name_keys), false, names, &held,
			manifest_owner, "meta.names"))
		return false;
	for (uint32_t name = 0; name < COUNT_OF(name_keys); name++)
		if (!is_string(names[name]))
			return refuse(reading, STATUS_CORRUPT_PACK,
				      MANIFEST_NAME ": meta.names lacks %s",
				      name_keys[name]);
	const struct json_value block = values[META_A8_BLOCK];
	container->a8_block_size = block.text == NULL ? DEFAULT_A8_BLOCK : 0u;
	if (!is_null(block) &&
	    (!count32_of(block, &container->a8_block_size) ||
	     container->a8_block_size < LEAST_A8_BLOCK ||
	     (container->a8_block_size & (container->a8_block_size - 1u)) != 0))
		return refuse(
			reading, STATUS_CORRUPT_PACK,
			MANIFEST_NAME
			": meta.a8_block_size is no power of two from 16");
	if (is_kind(values[META_MODEL], '{')) {
		if (!members_of(reading, values[META_MODEL], model_keys,
				COUNT_OF(model_keys), true,
				&reading->model_type, &held, manifest_owner,
				"meta.model"))
			return false;
	}
	if (!digest_of(values[META_WEIGHTS_DIGEST], container->weights_sha256))
		return refuse(reading, STATUS_CORRUPT_PACK,
			      MANIFEST_NAME
			      ": meta.weights_sha256 is no digest");
	*tensor_digests_out = values[META_TENSOR_DIGESTS];
	return shards_read(reading, values[META_SHARDS]);
}

/* ---- the records ---- */

static void weights_feed(struct reading *reading, const char *bytes,
			 size_t count)
{
	if (reading->status == STATUS_OK)
		reading->status = sha256_feed(&reading->weights, bytes, count);
}

/* A record's text in the preimage of weights_sha256: without its parts and shard, its unit the eight hexadecimal digits
 * of its FP32 bits */
static void record_feed(struct reading *reading, struct json_value name,
			struct json_value record, float unit, bool is_first)
{
	struct json_value key, value;
	bool has_before = false;
	if (!is_first)
		weights_feed(reading, ",", 1u);
	weights_feed(reading, name.text + name.begin, name.end - name.begin);
	weights_feed(reading, ":{", sizeof(":{") - 1u);
	for (size_t cursor = record.begin;
	     json_next(record, &cursor, &key, &value);) {
		if (is_word(key, record_keys[KEY_PARTS]) ||
		    is_word(key, record_keys[KEY_SHARD]))
			continue;
		if (has_before)
			weights_feed(reading, ",", 1u);
		has_before = true;
		if (!is_word(key, record_keys[KEY_UNIT])) {
			weights_feed(reading, key.text + key.begin,
				     value.end - key.begin);
			continue;
		}
		char digits[UNIT_HEX_BYTES];
		uint32_t bits = 0;
		memcpy(&bits, &unit, sizeof(bits));
		(void)snprintf(digits, sizeof(digits), "%08" PRIx32, bits);
		weights_feed(reading, "\"unit\":\"",
			     sizeof("\"unit\":\"") - 1u);
		weights_feed(reading, digits, sizeof(digits) - 1u);
		weights_feed(reading, "\"", 1u);
	}
	weights_feed(reading, "}", 1u);
}

static bool is_power_of_two(uint32_t value)
{
	return value != 0 && (value & (value - 1u)) == 0;
}

/* A normal positive FP32 number, written exactly */
static bool unit_of(struct json_value value, float *unit_out)
{
	char *end = NULL;
	if (value.text == NULL)
		return false;
	const double unit = strtod(value.text + value.begin, &end);
	*unit_out = (float)unit;
	return end == value.text + value.end && isfinite(*unit_out) &&
	       *unit_out >= FLT_MIN && (double)*unit_out >= unit &&
	       (double)*unit_out <= unit;
}

/* What a record's own numbers break, or NULL */
static const char *record_flaw(const struct fitq2_record *record,
			       const struct json_value *values,
			       uint32_t dimension_count)
{
	const struct kind_rule *const rule = &kinds[record->kind];
	uint32_t count = 0;
	if (record->kind == FITQ2_SIGNS)
		return dimension_count != 1u ||
				       !count32_of(values[KEY_N], &count) ||
				       count != record->inputs ||
				       !is_power_of_two(record->rot_in) ||
				       record->inputs % record->rot_in != 0 ?
			       "its shape, n and block are none of a sign vector" :
			       NULL;
	if (dimension_count != MATRIX_DIMENSIONS)
		return "its shape has not two dimensions";
	if (rule->is_matrix) {
		if (record->outputs % TILE != 0 || record->inputs % TILE != 0)
			return "its shape is not whole tiles";
		if (!is_power_of_two(record->rot_in) ||
		    !is_power_of_two(record->rot_out) ||
		    record->inputs % record->rot_in != 0 ||
		    record->outputs % record->rot_out != 0)
			return "a rotation does not divide its shape";
		if (is_null(values[KEY_SIGN_IN]) != (record->rot_in == 1u))
			return "a sign_in goes with an input rotation";
	}
	if (record->kind == FITQ2_PACKED &&
	    !is_word(values[KEY_TILE_ORDER], "input_major"))
		return "its tile_order is not input_major";
	if (record->kind == FITQ2_PACKEDROW &&
	    row_words(fitq2_code_shape(record->code), record->inputs) == 0)
		return "its rows make no rings of its code";
	return NULL;
}

/* A record from its members; the names of its parts and its signs are kept for later */
static bool record_read(struct reading *reading, struct json_value name,
			struct json_value text, struct fitq2_record *record,
			struct record_names *names)
{
	struct json_value values[RECORD_KEYS], own_parts[FITQ2_PARTS];
	uint32_t mask = 0, dimensions[MATRIX_DIMENSIONS] = { 1u, 1u },
		 dimension_count = 0, held = 0;
	uint64_t layer = 0;
	*record = (struct fitq2_record){ .kind = FITQ2_KINDS,
					 .code = FITQ2_CODES,
					 .rot_in = 1u,
					 .rot_out = 1u,
					 .unit = 1.0f,
					 .layer = FITQ2_NO_LAYER,
					 .sign_in = FITQ2_NO_RECORD };
	if (!is_string(name))
		return refuse(reading, STATUS_CORRUPT_PACK,
			      MANIFEST_NAME
			      ": a tensor's name is empty or holds an escape");
	if (!members_of(reading, text, record_keys, RECORD_KEYS, false, values,
			&mask, name, "its record"))
		return false;
	uint32_t kind = 0;
	while (kind < FITQ2_KINDS &&
	       !is_word(values[KEY_KIND], kinds[kind].word))
		kind++;
	if (kind == FITQ2_KINDS)
		return refuse(reading, STATUS_UNSUPPORTED,
			      "%.*s: the kind %.*s is none of version 2",
			      shown_bytes(name), shown(name),
			      shown_bytes(values[KEY_KIND]),
			      shown(values[KEY_KIND]));
	const struct kind_rule *const rule = &kinds[kind];
	record->kind = (enum fitq2_kind)kind;
	if (reading->partial &&
	    !(kind == FITQ2_SIGNS && is_word(values[KEY_ROLE], "signs")) &&
	    !(kind == FITQ2_PACKED && is_word(values[KEY_ROLE], "experts")))
		return refuse(
			reading, STATUS_UNSUPPORTED,
			"meta.partial: %.*s is no packed expert or input signs",
			shown_bytes(name), shown(name));
	if ((mask | (rule->keys & KEY(SIGN_IN))) != rule->keys)
		return refuse(
			reading, STATUS_CORRUPT_PACK,
			"%.*s: its record has not the keys of the kind %s",
			shown_bytes(name), shown(name), rule->word);
	for (uint32_t code = 0; rule->has_code && code < FITQ2_CODES; code++)
		if (is_word(values[KEY_CODE], fitq2_code_shape(code)->name))
			record->code = (enum fitq2_code)code;
	if (rule->has_code && record->code == FITQ2_CODES)
		return refuse(reading, STATUS_UNSUPPORTED,
			      "%.*s: the code %.*s is none of version 2",
			      shown_bytes(name), shown(name),
			      shown_bytes(values[KEY_CODE]),
			      shown(values[KEY_CODE]));
	if (kind == FITQ2_EXACT) {
		const struct dtype *const dtype = dtype_of(values[KEY_DTYPE]);
		record->dtype = dtype != NULL ? dtype->word : NULL;
	}
	const struct json_value layer_text = values[KEY_LAYER];
	const bool no_layer = layer_text.end - layer_text.begin ==
				      sizeof("-1") - 1u &&
			      memcmp(layer_text.text + layer_text.begin, "-1",
				     sizeof("-1") - 1u) == 0;
	if ((!no_layer && !count_of(layer_text, INT32_MAX, &layer)) ||
	    !shape_of(values[KEY_SHAPE], kind == FITQ2_EXACT, MATRIX_DIMENSIONS,
		      dimensions, &dimension_count) ||
	    !count32_of(values[KEY_SHARD], &record->shard) ||
	    record->shard >= reading->container.shard_count ||
	    (kind == FITQ2_EXACT && record->dtype == NULL) ||
	    (rule->has_code && !unit_of(values[KEY_UNIT], &record->unit)) ||
	    (rule->is_matrix &&
	     (!count32_of(values[KEY_ROT_IN], &record->rot_in) ||
	      !count32_of(values[KEY_ROT_OUT], &record->rot_out))) ||
	    (kind == FITQ2_SIGNS &&
	     !count32_of(values[KEY_BLOCK], &record->rot_in)))
		return refuse(
			reading, STATUS_CORRUPT_PACK,
			"%.*s: its layer, shape, shard, dtype, unit or rotation is none a record has",
			shown_bytes(name), shown(name));
	record->layer = no_layer ? FITQ2_NO_LAYER : (int32_t)layer;
	record->outputs = kind == FITQ2_SIGNS ? 1u : dimensions[0];
	record->inputs = dimensions[kind == FITQ2_SIGNS ? 0 : 1];
	const char *const flaw = record_flaw(record, values, dimension_count);
	if (flaw != NULL)
		return refuse(reading, STATUS_CORRUPT_PACK, "%.*s: %s",
			      shown_bytes(name), shown(name), flaw);
	uint32_t part_count = 0;
	while (part_count < FITQ2_PARTS && rule->parts[part_count] != NULL)
		part_count++;
	if (!members_of(reading, values[KEY_PARTS], rule->parts, part_count,
			false, own_parts, &held, name, "its parts"))
		return false;
	*names = (struct record_names){ .name = name,
					.sign_in = values[KEY_SIGN_IN] };
	for (uint32_t part = 0; part < part_count; part++) {
		uint32_t shape[PART_DIMENSIONS];
		const bool wanted =
			part_shape(record, (enum fitq2_part)part, shape) != 0;
		if (wanted != ((held >> part & 1u) != 0) ||
		    (wanted && !is_string(own_parts[part])))
			return refuse(reading, STATUS_CORRUPT_PACK,
				      "%.*s: its part %s is missing or unknown",
				      shown_bytes(name), shown(name),
				      rule->parts[part]);
		names->parts[part] = own_parts[part];
	}
	record_feed(reading, name, text, record->unit,
		    reading->container.record_count == 0);
	return reading->status == STATUS_OK;
}

/* A string of the manifest as a C string: its closing quote becomes the NUL. Only once the text is walked. */
static const char *closed(struct reading *reading, struct json_value string)
{
	reading->container.manifest[string.end - 1u] = '\0';
	return shown(string);
}

/* Every record with its digest, weights_sha256 over them, then the names as C strings and the input signs by them */
static bool records_read(struct reading *reading, struct json_value tensors,
			 struct json_value digests)
{
	struct fitq2_container *const container = &reading->container;
	struct json_value key, value, digest_key, digest, before = { 0 };
	size_t cursor = tensors.begin, digest_cursor = digests.begin;
	unsigned char own[SHA256_DIGEST_BYTES];
	if (!is_kind(tensors, '{') || !is_kind(digests, '{'))
		return refuse(reading, STATUS_CORRUPT_PACK,
			      MANIFEST_NAME
			      ": tensors or meta.tensor_sha256 is no object");
	sha256_begin(&reading->weights);
	weights_feed(reading,
		     "{\"tensor_sha256\":", sizeof("{\"tensor_sha256\":") - 1u);
	weights_feed(reading, digests.text + digests.begin,
		     digests.end - digests.begin);
	weights_feed(reading, ",\"tensors\":{", sizeof(",\"tensors\":{") - 1u);
	/* as many records as digests, which are the shorter text; a record beyond them is refused below */
	const uint32_t record_count = items_of(digests);
	container->records =
		entries_new(reading, record_count, sizeof(*container->records));
	reading->names =
		entries_new(reading, record_count, sizeof(*reading->names));
	for (; reading->status == STATUS_OK &&
	       json_next(tensors, &cursor, &key, &value);
	     before = key) {
		struct fitq2_record *const record =
			&container->records[container->record_count];
		if (!record_read(reading, key, value, record,
				 &reading->names[container->record_count]))
			return false;
		if ((before.text != NULL && string_order(before, key) >= 0) ||
		    !json_next(digests, &digest_cursor, &digest_key, &digest) ||
		    string_order(digest_key, key) != 0 ||
		    !digest_of(digest, record->sha256))
			return refuse(
				reading, STATUS_CORRUPT_PACK,
				"%.*s: out of the canonical order, or without a digest at its place",
				shown_bytes(key), shown(key));
		container->record_count++;
	}
	weights_feed(reading, "}}", sizeof("}}") - 1u);
	if (json_next(digests, &digest_cursor, &digest_key, &digest) ||
	    reading->status != STATUS_OK ||
	    sha256_finish(&reading->weights, own) != STATUS_OK ||
	    memcmp(own, container->weights_sha256, sizeof(own)) != 0)
		return refuse(reading, STATUS_CORRUPT_PACK,
			      MANIFEST_NAME
			      ": its weights_sha256 does not hold");
	return true;
}

static bool names_close(struct reading *reading)
{
	struct fitq2_container *const container = &reading->container;
	if (is_string(reading->model_type))
		container->model_type = closed(reading, reading->model_type);
	for (uint32_t shard = 0; shard < container->shard_count; shard++)
		container->shards[shard].file_name =
			closed(reading, reading->shard_texts[shard].file_name);
	for (uint32_t index = 0; index < container->record_count; index++)
		container->records[index].name =
			closed(reading, reading->names[index].name);
	for (uint32_t index = 0; index < container->record_count; index++) {
		struct fitq2_record *const record = &container->records[index];
		if (is_null(reading->names[index].sign_in))
			continue;
		const struct fitq2_record *const signs = fitq2_container_find(
			container,
			closed(reading, reading->names[index].sign_in));
		if (signs == NULL || signs->kind != FITQ2_SIGNS ||
		    signs->inputs != record->inputs ||
		    signs->rot_in != record->rot_in)
			return refuse(
				reading, STATUS_CORRUPT_PACK,
				"%s: its sign_in names no sign vector of its inputs and rotation",
				record->name);
		record->sign_in = (uint32_t)(signs - container->records);
	}
	return true;
}

/* Check even the layers a placement might keep original. Record names are unique. */
static bool experts_present(struct reading *reading)
{
	const struct fitq2_expert_shape *const shape = reading->experts;
	const struct fitq2_container *const container = &reading->container;
	uint32_t matrices = 0;
	for (uint32_t layer = 0; layer < shape->layers; layer++)
		for (uint32_t expert = 0; expert < shape->per_layer; expert++) {
			static const char *const projections[] = { "down",
								   "gate_up" };
			for (uint32_t part = 0; part < COUNT_OF(projections);
			     part++) {
				char name[FITQ2_PROBLEM_BYTES];
				(void)snprintf(name, sizeof(name),
					       "layers.%" PRIu32 ".%s.%" PRIu32
					       ".%s",
					       layer, shape->module, expert,
					       projections[part]);
				const struct fitq2_record *const r =
					fitq2_container_find(container, name);
				if (r == NULL || r->kind != FITQ2_PACKED ||
				    r->layer != (int32_t)layer ||
				    r->inputs != (part == 0 ? shape->inner :
							      shape->hidden) ||
				    r->outputs !=
					    (part == 0 ?
						     shape->hidden :
						     shape->inner +
							     shape->inner) ||
				    r->sign_in == FITQ2_NO_RECORD ||
				    container->records[r->sign_in].layer !=
					    r->layer)
					return refuse(
						reading, STATUS_CORRUPT_PACK,
						"meta.partial: missing or invalid %s",
						name);
				reading->names[r->sign_in].used = true;
				matrices++;
			}
		}
	for (uint32_t i = 0; i < container->record_count; i++)
		if (container->records[i].kind == FITQ2_SIGNS &&
		    reading->names[i].used)
			matrices++;
	return matrices == container->record_count ||
	       refuse(reading, STATUS_UNSUPPORTED,
		      "meta.partial: unexpected tensors beside the experts");
}

/* ---- the shards ---- */

struct shard_entry {
	const char *name;
	struct json_value value;
};
struct shard_header {
	char *text;
	struct shard_entry *entries;
	uint32_t count;
};

static int entry_order(const void *first, const void *second)
{
	return strcmp(((const struct shard_entry *)first)->name,
		      ((const struct shard_entry *)second)->name);
}

/* The header's entries, sorted by name */
static bool header_read(struct reading *reading, int descriptor,
			const struct fitq2_shard *shard, uint64_t data_start,
			struct shard_header *header)
{
	const uint64_t bytes = data_start - HEADER_LENGTH_BYTES;
	uint64_t stated = 0;
	struct json_value document, key, value;
	if (!bytes_read(descriptor, &stated, HEADER_LENGTH_BYTES, 0))
		return refuse(reading, STATUS_INPUT_OUTPUT_ERROR,
			      "%s cannot be read", shard->file_name);
	if (stated != bytes || bytes > TEXT_LIMIT)
		return refuse(
			reading, STATUS_CORRUPT_PACK,
			"%s: its header of %" PRIu64
			" bytes does not end at the manifest's data_offset",
			shard->file_name, stated);
	header->text = text_read(reading, descriptor, shard->file_name,
				 HEADER_LENGTH_BYTES, bytes);
	if (header->text == NULL)
		return false;
	if (json_read_document(header->text, (size_t)bytes, &document) !=
		    JSON_DOCUMENT_VALID ||
	    !is_kind(document, '{'))
		return refuse(reading, STATUS_CORRUPT_PACK,
			      "%s: its header is no JSON object",
			      shard->file_name);
	const uint32_t entry_count = items_of(document);
	header->entries =
		entries_new(reading, entry_count, sizeof(*header->entries));
	if (header->entries == NULL)
		return false;
	bool is_sorted = true;
	struct json_value before = { 0 };
	for (size_t cursor = document.begin;
	     header->count < entry_count &&
	     json_next(document, &cursor, &key, &value);
	     before = key) {
		header->entries[header->count++] =
			(struct shard_entry){ shown(key), value };
		is_sorted = is_sorted && (before.text == NULL ||
					  string_order(before, key) < 0);
		if (before.text != NULL)
			header->text[before.end - 1u] = '\0';
	}
	if (before.text != NULL)
		header->text[before.end - 1u] = '\0';
	if (!is_sorted && header->count > 1u)
		qsort(header->entries, header->count, sizeof(*header->entries),
		      entry_order);
	for (uint32_t index = 1; index < header->count; index++)
		if (!is_sorted && entry_order(&header->entries[index - 1u],
					      &header->entries[index]) == 0)
			return refuse(reading, STATUS_CORRUPT_PACK,
				      "%s: tensor %s is stored twice",
				      shard->file_name,
				      header->entries[index].name);
	return true;
}

/* A part's place in the file: its entry has the dtype and the shape its record gives it, and lies inside the shard */
static bool part_place(struct reading *reading,
		       const struct shard_header *header, uint64_t data_start,
		       struct fitq2_record *record, enum fitq2_part part,
		       const char *name)
{
	static const char *const keys[] = { "data_offsets", "dtype", "shape" };
	enum { OFFSETS, DTYPE, SHAPE, ENTRY_KEYS };
	const struct fitq2_shard *const shard =
		&reading->container.shards[record->shard];
	const struct shard_entry wanted = { .name = name };
	const struct shard_entry *const entry =
		header->entries == NULL ?
			NULL :
			bsearch(&wanted, header->entries, header->count,
				sizeof(*header->entries), entry_order);
	const char *const dtype = record->kind == FITQ2_EXACT ?
					  record->dtype :
					  kinds[record->kind].dtypes[part];
	uint32_t shape[PART_DIMENSIONS] = { 0 },
		 stored[PART_DIMENSIONS] = { 0 }, stored_count = 0;
	const uint32_t count = part_shape(record, part, shape);
	const uint64_t bytes = record->parts[part].byte_count;
	uint64_t offsets[MATRIX_DIMENSIONS] = { 0 };
	struct json_value values[ENTRY_KEYS] = { { 0 } }, item;
	bool holds = entry != NULL && is_kind(entry->value, '{');
	size_t cursor = holds ? entry->value.begin : 0;
	struct json_value key, value;
	while (holds && json_next(entry->value, &cursor, &key, &value))
		for (uint32_t index = 0; index < ENTRY_KEYS; index++)
			if (is_word(key, keys[index]))
				values[index] = value;
	holds = holds && is_word(values[DTYPE], dtype) &&
		shape_of(values[SHAPE], record->kind == FITQ2_EXACT,
			 PART_DIMENSIONS, stored, &stored_count) &&
		stored_count == count &&
		memcmp(stored, shape, count * sizeof(shape[0])) == 0 &&
		is_kind(values[OFFSETS], '[');
	uint32_t offset_count = 0;
	cursor = values[OFFSETS].begin;
	while (holds && json_next(values[OFFSETS], &cursor, NULL, &item)) {
		holds = offset_count < COUNT_OF(offsets) &&
			count_of(item, shard->byte_count - data_start,
				 &offsets[offset_count]);
		offset_count++;
	}
	if (!holds || offset_count != COUNT_OF(offsets) ||
	    offsets[0] > offsets[1] || offsets[1] - offsets[0] != bytes ||
	    (bytes >= PLACE_ALIGNMENT &&
	     (data_start + offsets[0]) % PLACE_ALIGNMENT != 0))
		return refuse(
			reading, STATUS_CORRUPT_PACK,
			"%s: %s in %s has not the dtype, shape and place its record needs",
			record->name, name, shard->file_name);
	record->parts[part].byte_offset = data_start + offsets[0];
	return true;
}

/* One shard: its size, its header, and the place of every part of its records. The parts' byte counts are the records'
 * own, so that an absent shard's are known too. */
static bool shard_open(struct reading *reading, const char *folder_path,
		       uint32_t index)
{
	struct fitq2_container *const container = &reading->container;
	struct fitq2_shard *const shard = &container->shards[index];
	const uint64_t data_start = reading->shard_texts[index].data_start;
	struct shard_header header = { 0 };
	uint64_t byte_count = 0;
	bool is_absent = false;
	const int descriptor = file_opened(reading, folder_path,
					   shard->file_name, &byte_count,
					   &is_absent);
	if (descriptor < 0)
		return is_absent;
	shard->is_present = true;
	bool holds = byte_count == shard->byte_count ?
			     header_read(reading, descriptor, shard, data_start,
					 &header) :
			     refuse(reading, STATUS_CORRUPT_PACK,
				    "%s holds %" PRIu64
				    " bytes, the manifest gives it %" PRIu64,
				    shard->file_name, byte_count,
				    shard->byte_count);
	(void)close(descriptor);
	for (uint32_t at = 0; holds && at < container->record_count; at++) {
		struct fitq2_record *const record = &container->records[at];
		if (record->shard != index)
			continue;
		for (uint32_t part = 0; holds && part < FITQ2_PARTS; part++)
			if (reading->names[at].parts[part].text != NULL)
				holds = part_place(
					reading, &header, data_start, record,
					(enum fitq2_part)part,
					shown(reading->names[at].parts[part]));
	}
	free(header.entries);
	free(header.text);
	return holds;
}

/* The parts' byte counts, and their names as C strings */
static bool parts_count(struct reading *reading)
{
	struct fitq2_container *const container = &reading->container;
	for (uint32_t index = 0; index < container->record_count; index++) {
		struct fitq2_record *const record = &container->records[index];
		for (uint32_t part = 0; part < FITQ2_PARTS; part++) {
			const struct json_value name =
				reading->names[index].parts[part];
			uint32_t shape[PART_DIMENSIONS];
			if (name.text == NULL)
				continue;
			(void)closed(reading, name);
			const uint32_t count = part_shape(
				record, (enum fitq2_part)part, shape);
			uint64_t bytes = dtype_bytes(
				record->kind == FITQ2_EXACT ?
					record->dtype :
					kinds[record->kind].dtypes[part]);
			for (uint32_t axis = 0; axis < count; axis++)
				if (__builtin_mul_overflow(bytes, shape[axis],
							   &bytes))
					return refuse(
						reading, STATUS_CORRUPT_PACK,
						"%s: more bytes than 64 bits count",
						record->name);
			record->parts[part].byte_count = bytes;
		}
	}
	return true;
}

/* ---- the folder ---- */

static bool manifest_read(struct reading *reading, const char *folder_path,
			  struct json_value *document_out)
{
	bool is_absent = false;
	const int descriptor = file_opened(reading, folder_path, MANIFEST_NAME,
					   &reading->manifest_bytes,
					   &is_absent);
	if (descriptor < 0)
		return refuse(reading, STATUS_INPUT_OUTPUT_ERROR,
			      "%s holds no " MANIFEST_NAME, folder_path);
	if (reading->manifest_bytes <= TEXT_LIMIT)
		reading->container.manifest =
			text_read(reading, descriptor, MANIFEST_NAME, 0,
				  reading->manifest_bytes);
	(void)close(descriptor);
	if (reading->container.manifest == NULL)
		return refuse(reading, STATUS_CORRUPT_PACK,
			      MANIFEST_NAME " is no manifest's size");
	return json_read_document(reading->container.manifest,
				  (size_t)reading->manifest_bytes,
				  document_out) == JSON_DOCUMENT_VALID ||
	       refuse(reading, STATUS_CORRUPT_PACK,
		      MANIFEST_NAME " is no JSON text");
}

static bool folder_read(struct reading *reading, const char *folder_path)
{
	static const char *const keys[] = { "format", "meta", "tensors",
					    "tile_order", "version" };
	enum { FORMAT, META, TENSORS, TILE_ORDER, VERSION, ROOT_KEYS };
	struct json_value document, values[ROOT_KEYS], digests = { 0 };
	uint32_t mask = 0;
	uint64_t version = 0;
	if (!manifest_read(reading, folder_path, &document) ||
	    !members_of(reading, document, keys, ROOT_KEYS, false, values,
			&mask, manifest_owner, "the manifest"))
		return false;
	if (!is_word(values[FORMAT], "FITQ") ||
	    !count_of(values[VERSION], UINT64_MAX, &version) ||
	    version != CONTAINER_VERSION ||
	    !is_word(values[TILE_ORDER], "input_major") ||
	    mask != (1u << ROOT_KEYS) - 1u)
		return refuse(reading, STATUS_UNSUPPORTED,
			      MANIFEST_NAME
			      " is not of FITQ's container version 2");
	if (!meta_read(reading, values[META], &digests) ||
	    !records_read(reading, values[TENSORS], digests) ||
	    !names_close(reading) ||
	    (reading->partial && !experts_present(reading)) ||
	    !parts_count(reading))
		return false;
	for (uint32_t shard = 0; shard < reading->container.shard_count;
	     shard++) {
		if (!shard_open(reading, folder_path, shard))
			return false;
		if (reading->partial &&
		    !reading->container.shards[shard].is_present)
			return refuse(
				reading, STATUS_CORRUPT_PACK,
				"meta.partial: missing shard %s",
				reading->container.shards[shard].file_name);
	}
	return true;
}

result_status fitq2_container_open(const char *folder_path,
				   const struct fitq2_expert_shape *experts,
				   struct fitq2_container *container_out,
				   char problem[FITQ2_PROBLEM_BYTES])
{
	if (folder_path == NULL || container_out == NULL || problem == NULL)
		return STATUS_INVALID_ARGUMENT;
	struct reading reading = { .problem = problem, .experts = experts };
	const bool is_read = folder_read(&reading, folder_path);
	free(reading.names);
	free(reading.shard_texts);
	if (!is_read) {
		fitq2_container_close(&reading.container);
		return reading.status;
	}
	*container_out = reading.container;
	return STATUS_OK;
}

void fitq2_container_close(struct fitq2_container *container)
{
	if (container == NULL)
		return;
	free(container->manifest);
	free(container->shards);
	free(container->records);
	*container = (struct fitq2_container){ 0 };
}

uint32_t fitq2_container_millibits(const struct fitq2_container *container)
{
	uint64_t weights = 0, bytes = 0;
	for (uint32_t index = 0; index < container->record_count; index++) {
		const struct fitq2_record *const record =
			&container->records[index];
		if (record->kind != FITQ2_PACKED)
			continue;
		weights += (uint64_t)record->outputs * record->inputs;
		bytes += record->parts[FITQ2_PART_VALUES].byte_count;
	}
	return weights == 0 ? 0 :
			      (uint32_t)(bytes * MILLIBITS_A_BYTE / weights);
}

const struct fitq2_record *
fitq2_container_find(const struct fitq2_container *container, const char *name)
{
	uint32_t low = 0, high = container->record_count;
	while (low < high) {
		const uint32_t middle = low + ((high - low) >> 1u);
		const int order = strcmp(name, container->records[middle].name);
		if (order == 0)
			return &container->records[middle];
		if (order < 0)
			high = middle;
		else
			low = middle + 1u;
	}
	return NULL;
}
