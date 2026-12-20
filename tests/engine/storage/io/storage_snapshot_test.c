/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* storage_snapshot.h over a small checkpoint this test writes into two safetensors files: the pack opens, every byte of
 * it is what weight_format_reference.h and the table's rule say, any range reads the same bytes as the whole, the
 * learnt digests are the extents' own, and a scale that is no number is refused. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/hooks.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/formats/pack/pack.h"
#include "engine/formats/snapshot/snapshot_pack.h"
#include "engine/storage/io/storage_snapshot.h"
#include "engine/formats/weights/weight_format_reference.h"

#define PATH_BYTES 512u
#define HEADER_BYTES 8192u
#define FILE_BYTES 262144u
#define FILES 2u
#define BLOCKS 2u
#define EXPERTS 2u
#define PARTS 2u /* a matrix in its files: the codes and the scales */
#define CODES_PER_BYTE 2u /* of a 4-bit matrix */
#define NORM_BYTES 14u
#define DENSE_OUTPUTS 48u
#define DENSE_INPUTS 96u
#define DENSE_SCALE_ROWS 2u
#define EXPERT_OUTPUTS 32u
#define EXPERT_INPUTS 128u
#define INPUTS_PER_SCALE 32u
#define E2M1_BITS 4u
#define E4M3_BITS 8u
#define MOST_FAULT_CALLS 4096u
#define MOST_CODES (DENSE_OUTPUTS * DENSE_INPUTS)
#define TABLE_ROWS 100u
#define TABLE_VALUES 256u
#define TABLE_SCALES 8u
#define TABLE_ROW_BYTES (TABLE_VALUES + TABLE_SCALES)
#define TABLE_LAYER 1u
#define TABLES_BYTES 100u
#define RANDOM_READS 400u
#define MOST_RANGE 20000u
#define SEED 0x9E3779B9u
#define MULTIPLIER 1664525u
#define INCREMENT 1013904223u
#define TOP_BITS 8u
#define TOP_BYTE 24u
#define NUMBER_CODES 0x77u /* a mask that leaves no code without a number */
#define NO_NUMBER 0xFFu
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

static int failures;
static uint32_t state = SEED;
static char folder[] = "/tmp/anemone_snapshot_storage_XXXXXX";

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", message);
		failures++;
	}
}

static uint32_t drawn(void)
{
	state = state * MULTIPLIER + INCREMENT;
	return state >> TOP_BITS;
}

/* A file being written: its header's JSON and its data. */
struct shard {
	char header[HEADER_BYTES];
	unsigned char data[FILE_BYTES];
	size_t header_bytes, data_bytes;
};
static struct shard shards[FILES];

/* A tensor of random bytes, each a number in every format; its data. */
static unsigned char *tensor_added(uint32_t shard_index, const char *name,
				   const char *dtype, const char *shape,
				   uint32_t byte_count)
{
	struct shard *const shard = &shards[shard_index];
	unsigned char *const bytes = shard->data + shard->data_bytes;
	for (size_t at = 0; at < byte_count; at++)
		bytes[at] = (unsigned char)(drawn() & NUMBER_CODES);
	shard->header_bytes += (size_t)snprintf(
		shard->header + shard->header_bytes,
		sizeof(shard->header) - shard->header_bytes,
		"%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%zu,%zu]}",
		shard->header_bytes == 0 ? "{" : ",", name, dtype, shape,
		shard->data_bytes, shard->data_bytes + byte_count);
	shard->data_bytes += byte_count;
	return bytes;
}

static void shards_written(void)
{
	for (uint32_t index = 0; index < FILES; index++) {
		const struct shard *const shard = &shards[index];
		const uint64_t header_bytes = shard->header_bytes + 1u;
		char path[PATH_BYTES];
		(void)snprintf(path, sizeof(path), "%s/%u.safetensors", folder,
			       index);
		FILE *const file = fopen(path, "wb");
		expect(file != NULL &&
			       fwrite(&header_bytes, sizeof(header_bytes), 1,
				      file) == 1u &&
			       fwrite(shard->header, shard->header_bytes, 1,
				      file) == 1u &&
			       fputc('}', file) == '}' &&
			       fwrite(shard->data, shard->data_bytes, 1,
				      file) == 1u &&
			       fclose(file) == 0,
		       "a file of the checkpoint");
	}
}

static void folder_removed(void)
{
	for (uint32_t index = 0; index < FILES; index++) {
		char path[PATH_BYTES];
		(void)snprintf(path, sizeof(path), "%s/%u.safetensors", folder,
			       index);
		expect(unlink(path) == 0, "a file removed");
	}
	expect(rmdir(folder) == 0, "the folder removed");
}

/* "layer.B.norm", "layer.B.dense.weight" and .scale, "layer.B.expert.E.weight" and .scale, "table.weight" and
 * .scale. */
static struct snapshot_place place_of(const char *name,
				      uint32_t name_byte_count)
{
	struct snapshot_place place = { .role = SNAPSHOT_NO_ROLE };
	char text[PATH_BYTES], word[PATH_BYTES] = "";
	(void)snprintf(text, sizeof(text), "%.*s", (int)name_byte_count, name);
	if (strcmp(text, "table.weight") == 0)
		return (struct snapshot_place){ .role = SNAPSHOT_TABLE_VALUES,
						.block = TABLE_LAYER };
	if (strcmp(text, "table.scale") == 0)
		return (struct snapshot_place){ .role = SNAPSHOT_TABLE_SCALES,
						.block = TABLE_LAYER };
	/* the numbers are one digit each */
	static const char prefix[] = "layer.", expert[] = ".expert.";
	if (strncmp(text, prefix, sizeof(prefix) - 1u) != 0)
		return place;
	place.role = SNAPSHOT_STAGE;
	place.block = (uint32_t)(text[sizeof(prefix) - 1u] - '0');
	(void)snprintf(word, sizeof(word), "%s", text + sizeof(prefix));
	if (strncmp(word, expert, sizeof(expert) - 1u) == 0) {
		place.role = SNAPSHOT_EXPERT;
		place.expert = (uint32_t)(word[sizeof(expert) - 1u] - '0');
	}
	return place;
}

/* What the pack must hold for a matrix, from the bytes of its file. */
static bool matrix_is(const unsigned char *stored, bool is_packed,
		      const unsigned char *codes, const unsigned char *scales)
{
	static uint8_t unpacked[MOST_CODES], laid[MOST_CODES * PARTS];
	const struct matrix_shape_record shape = {
		.output_size = is_packed ? EXPERT_OUTPUTS : DENSE_OUTPUTS,
		.input_size = is_packed ? EXPERT_INPUTS : DENSE_INPUTS,
		.bits_per_weight = is_packed ? E2M1_BITS : E4M3_BITS
	};
	const enum weight_format_code format =
		is_packed ? WEIGHT_FORMAT_E2M1_SCALED :
			    WEIGHT_FORMAT_E4M3_SCALED;
	struct test_weight_format_sizes sizes = { 0 };
	if (test_weight_format_sizes_of(format, &shape, &sizes) != STATUS_OK)
		return false;
	for (uint64_t at = 0; at < sizes.weight_count; at++)
		unpacked[at] =
			(uint8_t)(!is_packed ?
					  codes[at] :
					  ((uint32_t)codes[at >> 1u] >>
						   ((at & 1u) * E2M1_BITS) &
					   (TEST_WEIGHT_FORMAT_E2M1_CODE_COUNT -
					    1u)));
	return test_weight_format_lay_out(format, &shape, unpacked,
					  sizes.weight_count, scales,
					  sizes.scale_count, laid,
					  sizes.stored_byte_count) ==
		       STATUS_OK &&
	       memcmp(stored, laid, sizes.stored_byte_count) == 0;
}

/* The bytes of a tensor in the pack's bytes. */
static const unsigned char *tensor_in(const struct pack_record *pack,
				      const unsigned char *whole,
				      const char *name)
{
	const uint32_t index =
		pack_find_tensor(pack, name, (uint32_t)strlen(name));
	expect(index != PACK_NOT_FOUND, name);
	if (index == PACK_NOT_FOUND)
		return whole;
	const struct pack_tensor *const tensor = &pack_tensors_of(pack)[index];
	return whole + pack_extents_of(pack)[tensor->extent_index].byte_offset +
	       tensor->byte_offset_in_extent;
}

static void whole_checked(const struct pack_record *pack,
			  const unsigned char *whole,
			  unsigned char *const norms[BLOCKS],
			  unsigned char *dense[BLOCKS][PARTS],
			  unsigned char *experts[BLOCKS][EXPERTS][PARTS],
			  unsigned char *const table[PARTS])
{
	char name[PATH_BYTES];
	for (uint32_t block = 0; block < BLOCKS; block++) {
		(void)snprintf(name, sizeof(name), "layer.%u.norm", block);
		expect(memcmp(tensor_in(pack, whole, name), norms[block],
			      NORM_BYTES) == 0,
		       "a plain tensor as its file has it");
		(void)snprintf(name, sizeof(name), "layer.%u.dense.weight",
			       block);
		expect(matrix_is(tensor_in(pack, whole, name), false,
				 dense[block][0], dense[block][1]),
		       "an 8-bit matrix as the reference lays it out");
		for (uint32_t expert = 0; expert < EXPERTS; expert++) {
			(void)snprintf(name, sizeof(name),
				       "layer.%u.expert.%u.weight", block,
				       expert);
			expect(matrix_is(tensor_in(pack, whole, name), true,
					 experts[block][expert][0],
					 experts[block][expert][1]),
			       "a 4-bit matrix as the reference lays it out");
		}
	}
	const unsigned char *const rows = tensor_in(pack, whole, "table.rows");
	const uint32_t rows_per_block = PACK_BLOCK_BYTES / TABLE_ROW_BYTES;
	bool is_table = true;
	for (uint32_t row = 0; row < TABLE_ROWS; row++) {
		const unsigned char *const at =
			rows +
			(size_t)(row / rows_per_block) * PACK_BLOCK_BYTES +
			(size_t)(row % rows_per_block) * TABLE_ROW_BYTES;
		is_table = is_table &&
			   memcmp(at, table[0] + (size_t)row * TABLE_VALUES,
				  TABLE_VALUES) == 0 &&
			   memcmp(at + TABLE_VALUES,
				  table[1] + (size_t)row * TABLE_SCALES,
				  TABLE_SCALES) == 0;
	}
	expect(is_table, "a table's rows, each its values then its scales");
}

static void ranges_checked(const struct storage_reader *reader,
			   const unsigned char *whole, uint64_t byte_count)
{
	static unsigned char part[MOST_RANGE];
	bool is_same = true;
	for (uint32_t index = 0; index < RANDOM_READS; index++) {
		const uint32_t count = 1u + drawn() % (MOST_RANGE - 1u);
		const uint64_t offset = drawn() % (byte_count - count);
		is_same = storage_snapshot.reader_read(reader, 0, offset, part,
						       count) == STATUS_OK &&
			  memcmp(part, whole + offset, count) == 0 && is_same;
	}
	expect(is_same, "any range reads the bytes the whole has there");
	expect(storage_snapshot.reader_read(reader, 0, byte_count - 1u, part,
					    1u + 1u) != STATUS_OK &&
		       storage_snapshot.reader_read(reader, 1u, 0, part, 1u) !=
			       STATUS_OK,
	       "a range past the end and a copy it has not are refused");
}

/* Every extent read once, its blocks in two parts and the later first. */
static void digests_checked(struct storage_reader *reader,
			    struct pack_record *pack,
			    const unsigned char *whole)
{
	const struct pack_header *const header = pack_header_of(pack);
	unsigned char *const part = malloc((size_t)header->file_byte_count);
	expect(part != NULL && pack_extents_to_learn(pack) != NULL &&
		       storage_snapshot_learn(reader, pack) == STATUS_OK &&
		       !pack_digests_seal(pack),
	       "digests to learn, none known yet");
	bool is_read = part != NULL;
	for (uint32_t index = 0; is_read && index < header->extent_count;
	     index++) {
		const struct pack_extent *const extent =
			&pack_extents_of(pack)[index];
		const uint64_t first = extent->byte_count / PACK_BLOCK_BYTES /
				       PARTS * PACK_BLOCK_BYTES;
		is_read = storage_snapshot.reader_read(
				  reader, 0, extent->byte_offset + first, part,
				  extent->byte_count - first) == STATUS_OK &&
			  (first == 0 || storage_snapshot.reader_read(
						 reader, 0, extent->byte_offset,
						 part, first) == STATUS_OK);
	}
	expect(is_read && pack_digests_seal(pack), "every extent read");
	bool is_own = true;
	for (uint32_t index = 0; index < header->extent_count; index++) {
		const struct pack_extent *const extent =
			&pack_extents_of(pack)[index];
		uint64_t digest = 0;
		is_own = pack_digest_of_host_bytes(whole + extent->byte_offset,
						   extent->byte_count,
						   &digest) == STATUS_OK &&
			 digest == extent->digest && is_own;
	}
	expect(is_own, "each learnt digest is its extent's");
	free(part);
}

/* The folder as a pack, or NULL with the reason in problem. */
static struct snapshot_pack *pack_of_folder(char *problem)
{
	static const struct snapshot_model model = { .pack_name = "toy",
						     .group_count = 1,
						     .place = place_of };
	static const uint32_t table_layers[] = { TABLE_LAYER };
	static const unsigned char tables[TABLES_BYTES] = { 1 };
	static const int32_t constant = 1;
	const struct snapshot_derived constants[] = {
		{ .name = "constant",
		  .bytes = &constant,
		  .byte_count = sizeof(constant),
		  .element_type = PACK_ELEMENT_INT32,
		  .dimension_count = 1,
		  .dimensions = { 1 } }
	};
	const struct snapshot_request request = {
		.model = &model,
		.front_end = { .name = "front_end",
			       .bytes = tables,
			       .byte_count = sizeof(tables),
			       .element_type = PACK_ELEMENT_UINT8,
			       .dimension_count = 1,
			       .dimensions = { sizeof(tables) } },
		.table_layers = table_layers,
		.table_count = COUNT_OF(table_layers),
		.constants = constants,
		.constant_count = COUNT_OF(constants),
		.table_units_name = "table_units"
	};
	struct safetensors_folder opened = { 0 };
	struct snapshot_pack *pack = NULL;
	if (safetensors_folder_open(folder, &opened, problem) != STATUS_OK ||
	    snapshot_pack_build(&opened, &request, &pack, problem) != STATUS_OK)
		return NULL;
	return pack;
}

/* Each a checkpoint whose names or shapes are not the model's: the folder still parses, and no pack is made of it. */
static void damages_checked(void)
{
	static const struct {
		const char *written, *damaged, *what;
	} damages[] = {
		{ "layer.0.norm", "layxr.0.norm", "a name no rule takes" },
		{ "layer.1.", "layer.2.", "a block that is missing" },
		{ "layer.1.expert.1.", "layer.1.expert.2.",
		  "an expert that is missing" },
		{ "layer.0.expert.0.scale", "layer.0.expert.0.scald",
		  "a quantized weight without its scales" },
		{ "layer.1.dense.weight", "layer.1.dense.weighs",
		  "scales without their weight" },
		{ "[2,3]", "[3,2]", "scales of another shape" },
		{ "table.scale", "tabel.scale", "a table without its scales" }
	};
	static struct shard sound[FILES];
	memcpy(sound, shards, sizeof(sound));
	for (uint32_t index = 0; index < COUNT_OF(damages); index++) {
		const size_t length = strlen(damages[index].written);
		char problem[SNAPSHOT_PROBLEM_BYTES] = "";
		bool is_damaged = false;
		for (uint32_t shard = 0; shard < FILES; shard++)
			for (char *at = shards[shard].header;
			     (at = strstr(at, damages[index].written)) != NULL;
			     at += length) {
				memcpy(at, damages[index].damaged, length);
				is_damaged = true;
			}
		shards_written();
		struct snapshot_pack *const pack = pack_of_folder(problem);
		expect(is_damaged && pack == NULL && problem[0] != '\0',
		       damages[index].what);
		snapshot_pack_free(pack);
		memcpy(shards, sound, sizeof(sound));
	}
}

#if CHECKING_HOOKS_ENABLED
/* The folder described, opened and read whole, its digests learnt: whether all of it worked. */
static bool folder_reads(void)
{
	char problem[SNAPSHOT_PROBLEM_BYTES] = "";
	const char *const paths[] = { folder };
	struct storage_reader *reader = NULL;
	struct pack_record *pack = NULL;
	struct snapshot_pack *const described = pack_of_folder(problem);
	unsigned char *const whole =
		described != NULL ? malloc((size_t)described->byte_count) :
				    NULL;
	storage_snapshot_use(described, folder);
	const bool is_read =
		whole != NULL &&
		storage_snapshot.reader_open(paths, 1, &reader) == STATUS_OK &&
		pack_open_entry(&storage_snapshot, reader, &pack) ==
			STATUS_OK &&
		pack_extents_to_learn(pack) != NULL &&
		storage_snapshot_learn(reader, pack) == STATUS_OK &&
		storage_snapshot.reader_read(reader, 0, 0, whole,
					     described->byte_count) ==
			STATUS_OK &&
		pack_digests_seal(pack);
	pack_close(pack);
	if (reader != NULL)
		storage_snapshot.reader_close(reader);
	storage_snapshot_use(NULL, NULL);
	snapshot_pack_free(described);
	free(whole);
	return is_read;
}

/* Each fault point, at its first call, its second and so on until a run no longer reaches it: a run it fired in fails
 * and leaks nothing, or, where the code has another way, works; the one it did not fire in works. */
static void faults_checked(void)
{
	static const struct {
		const char *name;
		bool has_other_way;
	} points[] = { { "safetensors_read", false },
		       { "safetensors_memory", false },
		       { "snapshot_memory", false },
		       { "snapshot_open",
			 true }, /* no direct reads: buffered ones */
		       { "snapshot_read", false },
		       { "snapshot_window", false } };
	for (uint32_t point = 0; point < COUNT_OF(points); point++) {
		uint64_t call = 0;
		bool is_right = true, has_fired = true;
		while (is_right && has_fired && call < MOST_FAULT_CALLS) {
			is_right = fault_arm(points[point].name, ++call);
			const bool is_read = folder_reads();
			has_fired = fault_disarm() >= call;
			is_right = is_right &&
				   is_read == (!has_fired ||
					       points[point].has_other_way);
		}
		expect(is_right && !has_fired && call > 1u, points[point].name);
	}
}
#endif

int main(void)
{
	unsigned char *norms[BLOCKS], *dense[BLOCKS][PARTS],
		*experts[BLOCKS][EXPERTS][PARTS], *table[PARTS];
	char name[PATH_BYTES], problem[SNAPSHOT_PROBLEM_BYTES] = "";
	for (uint32_t block = 0; block < BLOCKS; block++) {
		const uint32_t own = block % FILES,
			       other = (block + 1u) % FILES;
		for (uint32_t expert = 0; expert < EXPERTS; expert++) {
			(void)snprintf(name, sizeof(name),
				       "layer.%u.expert.%u.weight", block,
				       expert);
			experts[block][expert][0] =
				tensor_added(own, name, "I8", "32,64",
					     EXPERT_OUTPUTS * EXPERT_INPUTS /
						     CODES_PER_BYTE);
			(void)snprintf(name, sizeof(name),
				       "layer.%u.expert.%u.scale", block,
				       expert);
			experts[block][expert][1] =
				tensor_added(other, name, "F8_E8M0", "32,4",
					     EXPERT_OUTPUTS * EXPERT_INPUTS /
						     INPUTS_PER_SCALE);
		}
		(void)snprintf(name, sizeof(name), "layer.%u.norm", block);
		norms[block] = tensor_added(own, name, "BF16", "7", NORM_BYTES);
		(void)snprintf(name, sizeof(name), "layer.%u.dense.weight",
			       block);
		dense[block][0] = tensor_added(own, name, "F8_E4M3", "48,96",
					       DENSE_OUTPUTS * DENSE_INPUTS);
		(void)snprintf(name, sizeof(name), "layer.%u.dense.scale",
			       block);
		dense[block][1] = tensor_added(own, name, "F8_E8M0", "2,3",
					       DENSE_SCALE_ROWS * DENSE_INPUTS /
						       INPUTS_PER_SCALE);
	}
	table[1] = tensor_added(0, "table.scale", "F8_E8M0", "100,8",
				TABLE_ROWS * TABLE_SCALES);
	table[0] = tensor_added(1, "table.weight", "F8_E4M3", "100,256",
				TABLE_ROWS * TABLE_VALUES);
	expect(mkdtemp(folder) != NULL, "a folder");
	shards_written();
	struct snapshot_pack *described = pack_of_folder(problem);
	expect(described != NULL, problem);
	const char *const paths[] = { folder };
	struct storage_reader *reader = NULL;
	struct pack_record *pack = NULL;
	storage_snapshot_use(described, folder);
	expect(described != NULL && storage_snapshot_is(folder) &&
		       storage_snapshot.reader_open(paths, 1, &reader) ==
			       STATUS_OK &&
		       pack_open_entry(&storage_snapshot, reader, &pack) ==
			       STATUS_OK,
	       "the folder opens as a pack");
	unsigned char *const whole =
		described != NULL ? malloc((size_t)described->byte_count) :
				    NULL;
	if (pack != NULL && whole != NULL) {
		expect(storage_snapshot.reader_read(reader, 0, 0, whole,
						    described->byte_count) ==
			       STATUS_OK,
		       "the whole pack read");
		whole_checked(pack, whole, norms, dense, experts, table);
		ranges_checked(reader, whole, described->byte_count);
		digests_checked(reader, pack, whole);
	}
	pack_close(pack);
	if (reader != NULL)
		storage_snapshot.reader_close(reader);
	/* a scale that is no number: described, and refused when read */
	experts[1][0][1][0] = NO_NUMBER;
	shards_written();
	reader = NULL;
	expect(whole != NULL &&
		       storage_snapshot.reader_open(paths, 1, &reader) ==
			       STATUS_OK &&
		       storage_snapshot.reader_read(reader, 0, 0, whole,
						    described->byte_count) ==
			       STATUS_CORRUPT_PACK,
	       "a scale that is no number is refused");
	if (reader != NULL)
		storage_snapshot.reader_close(reader);
	storage_snapshot_use(NULL, NULL);
	snapshot_pack_free(described);
	experts[1][0][1][0] = 0;
	shards_written();
#if CHECKING_HOOKS_ENABLED
	faults_checked();
#endif
	damages_checked();
	free(whole);
	folder_removed();
	(void)printf("storage_snapshot_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
