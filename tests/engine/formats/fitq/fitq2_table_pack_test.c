/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_table_pack_test: an n-gram table of a pack taken from a FITQ 2.0 container (fitq2_pack.h), over a small pack
 * and a shard made here.
 *   - For every code, tables longer and shorter than the pack's: the tensor states the code, the unit and its blocks;
 *     read through storage_snapshot, whole and a block a time, each row lies at its place as the shard has it, its
 *     ring and then its scale, zeros behind a block's last row and behind the table's. A unit beside it keeps its
 *     bytes.
 *   - Refused with a reason: no record, one of another kind, of another width, one of no rows.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/fitq/fitq2_container.h"
#include "engine/formats/fitq/fitq2_pack.h"
#include "engine/formats/pack/pack.h"
#include "engine/formats/snapshot/overlay_pack.h"
#include "engine/formats/snapshot/snapshot_pack.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/storage/io/storage_snapshot.h"
#include "support/memory_storage.h"
#include "support/pack_builder.h"

#define PATH_BYTES 256u
#define TABLES \
	2u /* the units of the base: a table each, then one of plain bytes */
#define UNITS (TABLES + 1u)
#define BASE_BLOCKS 4u
#define KEPT_BLOCKS 3u
#define LONG_ROWS 1000u
#define SHORT_ROWS 23u
#define SHARD_HEAD 48u /* nothing's */
#define SCALE_BYTES 2u
#define UNIT 0.375f
#define SEED UINT64_C(20261227)
#define SHARD_STREAM 77u
#define MATRIX_DIMENSIONS 2u
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

static const uint32_t row_counts[TABLES] = { LONG_ROWS, SHORT_ROWS };
static unsigned char
	shard[SHARD_HEAD +
	      (LONG_ROWS + SHORT_ROWS) *
		      (FITQ2_MOST_TILE_WORDS * sizeof(uint32_t) + SCALE_BYTES)];
static struct fitq2_shard shards[] = { { .file_name = "shard.safetensors",
					 .byte_count = sizeof(shard),
					 .is_present = true } };
static struct fitq2_record records[TABLES] = {
	{ .name = "table0", .kind = FITQ2_PACKEDROW },
	{ .name = "table1", .kind = FITQ2_PACKEDROW }
};
static struct fitq2_container container = { .shards = shards,
					    .records = records,
					    .shard_count = COUNT_OF(shards),
					    .record_count = COUNT_OF(records) };
static int failures;
static char folder[] = "/tmp/anemone_fitq2_table_XXXXXX";
static char base_path[PATH_BYTES], shard_path[PATH_BYTES];
static char problem[SNAPSHOT_PROBLEM_BYTES];

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s (%s)\n", what, problem);
		failures++;
	}
}

/* unit0000U.*: table U of the container; the last unit is none of its */
static bool place(const char *name, uint32_t name_byte_count,
		  struct fitq2_source *source_out)
{
	static const char first[] = "unit00000.", second[] = "unit00001.";
	const bool is_first = strncmp(name, first, strlen(first)) == 0;
	(void)name_byte_count;
	if (!is_first && strncmp(name, second, strlen(second)) != 0)
		return false;
	(void)snprintf(source_out->record, sizeof(source_out->record), "%s",
		       is_first ? "table0" : "table1");
	source_out->first_output = 0;
	source_out->sign_group = FITQ2_OWN_SIGNS;
	return true;
}
static const struct fitq2_pack_model model = { .model_type = "toy",
					       .place = place };
static struct fitq2_pack_request request = { .container = &container,
					     .folder = folder,
					     .model = &model };

static bool file_written(const char *path, const void *bytes, size_t byte_count)
{
	FILE *const file = fopen(path, "wb");
	if (file == NULL)
		return false;
	const bool is_written = fwrite(bytes, byte_count, 1, file) == 1u;
	return fclose(file) == 0 && is_written;
}

/* Two host units of a table each, UINT8 [blocks, a block's bytes], and a third of plain bytes. */
static unsigned char *base_built(uint64_t *byte_count_out)
{
	static const struct test_pack_unit_plan units[UNITS] = {
		{ PLACEMENT_UNIT_HOST_ONLY, 0u, 1u, BASE_BLOCKS },
		{ PLACEMENT_UNIT_HOST_ONLY, 0u, 1u, BASE_BLOCKS },
		{ PLACEMENT_UNIT_STAGE, 0u, 1u, KEPT_BLOCKS }
	};
	const struct test_pack_plan plan = { .model_name = "toy",
					     .units = units,
					     .unit_count = UNITS,
					     .tensors_per_extent = 1u,
					     .content_seed = SEED };
	void *bytes = NULL;
	if (test_pack_build(&plan, &bytes, byte_count_out) != STATUS_OK)
		return NULL;
	const struct pack_header *const header = bytes;
	/* the tables' order: extents, units, tensors, names (pack.h) */
	struct pack_tensor *const tensors =
		(void *)((unsigned char *)bytes + PACK_BLOCK_BYTES +
			 (size_t)header->extent_count *
				 sizeof(struct pack_extent) +
			 (size_t)header->unit_count *
				 sizeof(struct pack_unit_record));
	for (uint32_t index = 0; index < TABLES; index++) {
		tensors[index].element_type = PACK_ELEMENT_UINT8;
		tensors[index].weight_format = WEIGHT_FORMAT_NONE;
		tensors[index].bits_per_weight = 0;
		tensors[index].dimension_count = MATRIX_DIMENSIONS;
		tensors[index].dimensions[0] = BASE_BLOCKS;
		tensors[index].dimensions[1] = PACK_BLOCK_BYTES;
		tensors[index].byte_offset_in_extent = 0;
		tensors[index].byte_count =
			(uint64_t)BASE_BLOCKS * PACK_BLOCK_BYTES;
	}
	test_pack_reseal(bytes);
	return bytes;
}

/* Both records in the shard: rings of all rows, then their scales. */
static void records_set(enum fitq2_code code)
{
	const uint64_t ring_bytes =
		fitq2_code_shape(code)->tile_words * sizeof(uint32_t);
	uint64_t at = SHARD_HEAD;
	for (uint32_t table = 0; table < TABLES; table++) {
		struct fitq2_record *const record = &records[table];
		record->kind = FITQ2_PACKEDROW;
		record->code = code;
		record->outputs = row_counts[table];
		record->inputs = FITQ2_TILE_VALUES;
		record->rot_in = record->rot_out = 1u;
		record->unit = UNIT * (float)(table + 1u);
		record->sign_in = FITQ2_NO_RECORD;
		record->parts[FITQ2_PART_VALUES].byte_offset = at;
		record->parts[FITQ2_PART_VALUES].byte_count =
			row_counts[table] * ring_bytes;
		at += row_counts[table] * ring_bytes;
		record->parts[FITQ2_PART_SCALES].byte_offset = at;
		record->parts[FITQ2_PART_SCALES].byte_count =
			(uint64_t)row_counts[table] * SCALE_BYTES;
		at += (uint64_t)row_counts[table] * SCALE_BYTES;
	}
}

/* A table's blocks as they have to be. */
static void blocks_expected(uint32_t table, uint32_t ring_bytes,
			    uint32_t in_block, uint64_t byte_count,
			    unsigned char *blocks)
{
	const struct fitq2_record *const record = &records[table];
	memset(blocks, 0, (size_t)byte_count);
	for (uint32_t row = 0; row < row_counts[table]; row++) {
		unsigned char *const to =
			blocks + (size_t)(row / in_block) * PACK_BLOCK_BYTES +
			(size_t)(row % in_block) * (ring_bytes + SCALE_BYTES);
		memcpy(to,
		       shard + record->parts[FITQ2_PART_VALUES].byte_offset +
			       (size_t)row * ring_bytes,
		       ring_bytes);
		memcpy(to + ring_bytes,
		       shard + record->parts[FITQ2_PART_SCALES].byte_offset +
			       (size_t)row * SCALE_BYTES,
		       SCALE_BYTES);
	}
}

static uint32_t bits_of(float value)
{
	uint32_t bits = 0;
	memcpy(&bits, &value, sizeof(bits));
	return bits;
}

static void table_expect(const struct pack_record *opened,
			 const unsigned char *whole, uint32_t table,
			 enum fitq2_code code)
{
	const struct pack_tensor *const tensor =
		&pack_tensors_of(opened)[table];
	const uint32_t ring_bytes = fitq2_code_shape(code)->tile_words *
				    (uint32_t)sizeof(uint32_t),
		       in_block = PACK_BLOCK_BYTES / (ring_bytes + SCALE_BYTES),
		       blocks = (row_counts[table] - 1u) / in_block + 1u;
	const uint64_t byte_count = (uint64_t)blocks * PACK_BLOCK_BYTES;
	unsigned char *const expected = malloc((size_t)byte_count);
	expect(tensor->weight_format == WEIGHT_FORMAT_NONE &&
		       tensor->element_type == PACK_ELEMENT_UINT8 &&
		       tensor->bits_per_weight ==
			       (uint32_t)code + EXL3_FITQ2_FQ0P5 &&
		       tensor->row_unit_bits == bits_of(records[table].unit) &&
		       tensor->dimensions[0] == blocks &&
		       tensor->dimensions[1] == PACK_BLOCK_BYTES &&
		       tensor->byte_count == byte_count,
	       "the tensor says what its rows are");
	if (expected == NULL || tensor->byte_count != byte_count) {
		free(expected);
		failures++;
		return;
	}
	blocks_expected(table, ring_bytes, in_block, byte_count, expected);
	expect(memcmp(whole +
			      pack_extents_of(opened)[tensor->extent_index]
				      .byte_offset +
			      tensor->byte_offset_in_extent,
		      expected, (size_t)byte_count) == 0,
	       "each row at its place, zeros behind the last");
	free(expected);
}

/* The pack once more, a block a call: a call begins and ends within rows */
static void blocks_read(struct storage_reader *reader,
			const unsigned char *whole, uint64_t byte_count)
{
	unsigned char *const block =
		aligned_alloc(PACK_BLOCK_BYTES, PACK_BLOCK_BYTES);
	bool is_same = block != NULL;
	for (uint64_t at = 0; is_same && at < byte_count;
	     at += PACK_BLOCK_BYTES)
		is_same = storage_snapshot.reader_read(reader, 0, at, block,
						       PACK_BLOCK_BYTES) ==
				  STATUS_OK &&
			  memcmp(block, whole + at, PACK_BLOCK_BYTES) == 0;
	expect(is_same, "the same bytes a block at a time");
	free(block);
}

/* The tables come whatever matrices the folder gives beside them. */
static void rests_checked(void)
{
	static const enum fitq2_pack_rest rests[] = {
		FITQ2_PACK_REST_NARROWER, FITQ2_PACK_REST_NARROWER_UNBOUND
	};
	bool is_right = true;
	for (uint32_t rest = 0; rest < sizeof(rests) / sizeof(rests[0]);
	     rest++) {
		struct snapshot_pack *pack = NULL;
		struct fitq2_pack_summary summary = { 0 };
		request.rest = rests[rest];
		is_right = fitq2_pack_build(&request, &pack, &summary,
					    problem) == STATUS_OK &&
			   summary.tables.matrix_count == TABLES && is_right;
		snapshot_pack_free(pack);
	}
	request.rest = FITQ2_PACK_REST_WHOLE;
	expect(is_right, "the tables with the narrower matrices alone");
}

static void code_checked(enum fitq2_code code, const unsigned char *base_bytes)
{
	const char *const paths[] = { folder };
	struct snapshot_pack *pack = NULL;
	struct fitq2_pack_summary summary = { 0 };
	struct storage_reader *reader = NULL;
	struct pack_record *opened = NULL;
	records_set(code);
	problem[0] = '\0';
	const result_status status =
		fitq2_pack_build(&request, &pack, &summary, problem);
	expect(status == STATUS_OK && pack->table_source.file_byte_count == 0 &&
		       summary.tables.matrix_count == TABLES &&
		       summary.table_code == code &&
		       summary.on_demand.matrix_count == 0 &&
		       summary.rest.matrix_count == 0,
	       fitq2_code_shape(code)->name);
	if (status != STATUS_OK)
		return;
	unsigned char *const whole = malloc((size_t)pack->byte_count);
	storage_snapshot_use(pack, folder);
	const bool is_open =
		whole != NULL &&
		storage_snapshot.reader_open(paths, 1, &reader) == STATUS_OK &&
		pack_open_entry(&storage_snapshot, reader, &opened) ==
			STATUS_OK &&
		storage_snapshot.reader_read(reader, 0, 0, whole,
					     pack->byte_count) == STATUS_OK;
	expect(is_open, "the pack opens and reads");
	if (is_open) {
		uint64_t blocks = 0;
		for (uint32_t table = 0; table < TABLES; table++) {
			table_expect(opened, whole, table, code);
			blocks += pack_tensors_of(opened)[table].dimensions[0];
		}
		expect(summary.tables.byte_count == blocks * PACK_BLOCK_BYTES,
		       "the bytes it names");
		const struct pack_extent *const kept = &pack_extents_of(
							opened)[TABLES],
						*const from = &pack_extents_of(
							request.base)[TABLES];
		expect(kept->byte_count == from->byte_count &&
			       memcmp(whole + kept->byte_offset,
				      base_bytes + from->byte_offset,
				      (size_t)from->byte_count) == 0,
		       "the unit beside the tables keeps its bytes");
		blocks_read(reader, whole, pack->byte_count);
	}
	pack_close(opened);
	if (reader != NULL)
		storage_snapshot.reader_close(reader);
	storage_snapshot_use(NULL, NULL);
	snapshot_pack_free(pack);
	free(whole);
}

static void refused(const char *what)
{
	struct snapshot_pack *pack = NULL;
	struct fitq2_pack_summary summary = { 0 };
	problem[0] = '\0';
	expect(fitq2_pack_build(&request, &pack, &summary, problem) ==
			       STATUS_UNSUPPORTED &&
		       pack == NULL && problem[0] != '\0',
	       what);
	snapshot_pack_free(pack);
	records_set(FITQ2_FQ6);
}

static void refusals_checked(void)
{
	records_set(FITQ2_FQ6);
	records[1].name = "tablf1";
	refused("a table the container has not");
	records[1].name = "table1";
	records[0].kind = FITQ2_INT8ROW;
	refused("rows of plain bytes");
	records[0].kind = FITQ2_PACKED;
	refused("a matrix in a table's place");
	records[0].inputs = FITQ2_TILE_VALUES / TABLES;
	refused("rows of half a ring");
	records[0].outputs = 0;
	refused("a table of no rows");
}

int main(void)
{
	uint64_t byte_count = 0, sum = 0;
	struct storage_reader *reader = NULL;
	struct pack_record *base = NULL;
	struct snapshot_pack *flat = NULL;
	const char *const paths[] = { base_path };
	for (size_t at = 0; at < sizeof(shard); at++)
		shard[at] = test_pack_content_byte(SEED, SHARD_STREAM, at);
	unsigned char *const bytes = base_built(&byte_count);
	expect(bytes != NULL && mkdtemp(folder) != NULL, "the base built");
	if (failures != 0)
		return EXIT_FAILURE;
	(void)snprintf(shard_path, sizeof(shard_path), "%s/%s", folder,
		       shards[0].file_name);
	(void)snprintf(base_path, sizeof(base_path), "%s/base", folder);
	test_memory_storage_set_pack(bytes, byte_count);
	expect(file_written(shard_path, shard, sizeof(shard)) &&
		       file_written(base_path, bytes, (size_t)byte_count) &&
		       test_memory_storage.reader_open(paths, 1, &reader) ==
			       STATUS_OK &&
		       pack_open_entry(&test_memory_storage, reader, &base) ==
			       STATUS_OK &&
		       test_pack_walk(base, bytes, byte_count, &sum) == NULL &&
		       snapshot_pack_of_file(base_path, &flat, problem) ==
			       STATUS_OK,
	       "the base opens");
	if (failures == 0) {
		request.base = base;
		request.base_bytes = flat;
		for (uint32_t code = 0; code < FITQ2_CODES; code++)
			code_checked((enum fitq2_code)code, bytes);
		rests_checked();
		refusals_checked();
	}
	snapshot_pack_free(flat);
	pack_close(base);
	if (reader != NULL)
		test_memory_storage.reader_close(reader);
	expect(unlink(shard_path) == 0 && unlink(base_path) == 0 &&
		       rmdir(folder) == 0,
	       "the folder removed");
	free(bytes);
	(void)printf("fitq2_table_pack_test: %s\n",
		     failures == 0 ? "passed" : "FAILED");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
