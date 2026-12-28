/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* storage_snapshot.h over a small checkpoint this test writes into two safetensors files: the pack opens, every byte of
 * it is what weight_format_reference.h and the table's rule say, any range reads the same bytes as the whole, the
 * learnt digests are the extents' own, and a scale that is no number is refused. Then overlay_pack.h over that pack and
 * over the file it converts to: the matrices replaced hold what their segments say, every other byte is the base's, and
 * a second copy of the files reads the same. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/hooks.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/formats/fitq/fitq2_order.h"
#include "engine/formats/pack/pack.h"
#include "engine/formats/snapshot/overlay_pack.h"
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
/* The matrix put in an expert's place, E4M3 with its scales, by segments: halves of FITQ2 tiles, signs, factors,
 * bytes. */
#define OVERLAY_BYTES \
	(EXPERT_OUTPUTS * EXPERT_INPUTS + EXPERT_INPUTS / INPUTS_PER_SCALE)
#define HALVES 2u /* of a fused record's outputs, 128 each */
#define TILES_A_SIDE 8u
#define TILE_BYTES 16u /* fq0p5's */
#define HALF_BYTES ((uint64_t)TILES_A_SIDE * TILES_A_SIDE * TILE_BYTES)
#define ROW_BYTES (HALVES * TILES_A_SIDE * TILE_BYTES)
#define OTHER_HALF \
	((uint64_t)TILES_A_SIDE * TILE_BYTES) /* where it begins in a row */
#define SIGNS 256u
#define FLOATS 128u
#define FACTOR 0.375f
#define FLOAT16_ONE 0x3C00u
#define FLOAT16_MINUS_ONE 0xBC00u
#define BYTE_BITS 8u
#define COPIES 2u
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
			   uint32_t copy_count, const unsigned char *whole,
			   uint64_t byte_count)
{
	static unsigned char part[MOST_RANGE];
	bool is_same = true;
	for (uint32_t index = 0; index < RANDOM_READS; index++) {
		const uint32_t count = 1u + drawn() % (MOST_RANGE - 1u);
		const uint64_t offset = drawn() % (byte_count - count);
		is_same = storage_snapshot.reader_read(reader,
						       index % copy_count,
						       offset, part,
						       count) == STATUS_OK &&
			  memcmp(part, whole + offset, count) == 0 && is_same;
	}
	expect(is_same, "any range reads the bytes the whole has there");
	expect(storage_snapshot.reader_read(reader, 0, byte_count - 1u, part,
					    1u + 1u) != STATUS_OK &&
		       storage_snapshot.reader_read(reader, copy_count, 0, part,
						    1u) != STATUS_OK,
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

/* The replacement's file, written once, and what its matrix must hold. */
struct overlay_file {
	char path[PATH_BYTES];
	unsigned char tiles[HALVES * HALF_BYTES];
	unsigned char signs[SIGNS / BYTE_BITS];
	float floats[FLOATS];
	unsigned char rest[OVERLAY_BYTES];
};
static struct overlay_file overlay_file;
static unsigned char overlay_expected[OVERLAY_BYTES];
static struct snapshot_segment overlay_segments[] = {
	{ .byte_count = HALF_BYTES,
	  .kind = SNAPSHOT_FITQ2_TILES,
	  .input_size = EXL3_TRANSFORM,
	  .stored_width = EXL3_FITQ2_FQ0P5,
	  .row_bytes = ROW_BYTES },
	{ .byte_count = HALF_BYTES,
	  .kind = SNAPSHOT_FITQ2_TILES,
	  .input_size = EXL3_TRANSFORM,
	  .stored_width = EXL3_FITQ2_FQ0P5,
	  .row_bytes = ROW_BYTES,
	  .file_offset = OTHER_HALF },
	{ .byte_count = SIGNS * sizeof(uint16_t), .kind = SNAPSHOT_SIGN_BITS },
	{ .byte_count = FLOATS * sizeof(float),
	  .kind = SNAPSHOT_SCALED_FLOATS,
	  .factor = FACTOR },
	{ .kind = SNAPSHOT_FILE_BYTES }
};
static const char overlay_name[] = "layer.0.expert.1.weight";
static struct overlay_tensor overlay_tensors[] = {
	{ .name = overlay_name,
	  .name_byte_count = sizeof(overlay_name) - 1u,
	  .weight_format = WEIGHT_FORMAT_E4M3_SCALED,
	  .outputs = EXPERT_OUTPUTS,
	  .inputs = EXPERT_INPUTS,
	  .bits_per_weight = E4M3_BITS,
	  .byte_count = OVERLAY_BYTES,
	  .segment_count = COUNT_OF(overlay_segments) }
};

static void overlay_written(void)
{
	struct overlay_file *const file = &overlay_file;
	unsigned char *to = overlay_expected;
	for (size_t at = 0; at < sizeof(file->tiles); at++)
		file->tiles[at] = (unsigned char)drawn();
	for (size_t at = 0; at < sizeof(file->signs); at++)
		file->signs[at] = (unsigned char)drawn();
	for (size_t at = 0; at < FLOATS; at++)
		file->floats[at] = (float)drawn();
	for (size_t at = 0; at < sizeof(file->rest); at++)
		file->rest[at] = (unsigned char)drawn();
	const struct fitq2_file_matrix matrix = { EXL3_FITQ2_FQ0P5, ROW_BYTES };
	for (uint32_t half = 0; half < HALVES; half++, to += HALF_BYTES)
		fitq2_cells_from_file(&matrix,
				      file->tiles + (size_t)half * OTHER_HALF,
				      0, 1u, to);
	for (uint32_t sign = 0; sign < SIGNS; sign++, to += sizeof(uint16_t)) {
		const uint16_t value =
			file->signs[sign / BYTE_BITS] >> sign % BYTE_BITS & 1 ?
				FLOAT16_MINUS_ONE :
				FLOAT16_ONE;
		memcpy(to, &value, sizeof(value));
	}
	for (uint32_t at = 0; at < FLOATS; at++, to += sizeof(float)) {
		const float value = file->floats[at] * FACTOR;
		memcpy(to, &value, sizeof(value));
	}
	const size_t rest = (size_t)(overlay_expected + OVERLAY_BYTES - to);
	memcpy(to, file->rest, rest);
	uint64_t byte_offset = 0;
	static const size_t offsets[] = { offsetof(struct overlay_file, tiles),
					  offsetof(struct overlay_file, tiles),
					  offsetof(struct overlay_file, signs),
					  offsetof(struct overlay_file, floats),
					  offsetof(struct overlay_file, rest) };
	overlay_segments[COUNT_OF(overlay_segments) - 1u].byte_count = rest;
	for (uint32_t index = 0; index < COUNT_OF(overlay_segments); index++) {
		overlay_segments[index].byte_offset = byte_offset;
		overlay_segments[index].file_offset += offsets[index];
		byte_offset += overlay_segments[index].byte_count;
	}
	expect(byte_offset == OVERLAY_BYTES, "the segments fill their matrix");
}

/* At path, the bytes given; at most the last of them short of a block, as a file ends. */
static void file_written(const char *path, const void *bytes, size_t byte_count)
{
	FILE *const file = fopen(path, "wb");
	const bool is_written = file != NULL &&
				fwrite(bytes, byte_count, 1, file) == 1u,
		   is_closed = file != NULL && fclose(file) == 0;
	expect(is_written && is_closed, path);
}

static struct snapshot_pack *overlay_of(const struct pack_record *pack,
					const struct snapshot_pack *base,
					char *problem)
{
	const char *const paths[] = { overlay_file.path };
	const struct overlay_request request = {
		.base = pack,
		.base_bytes = base,
		.paths = paths,
		.path_count = COUNT_OF(paths),
		.tensors = overlay_tensors,
		.tensor_count = COUNT_OF(overlay_tensors),
		.segments = overlay_segments,
		.segment_count = COUNT_OF(overlay_segments)
	};
	struct snapshot_pack *overlay = NULL;
	return overlay_pack_build(&request, &overlay, problem) == STATUS_OK ?
		       overlay :
		       NULL;
}

/* The base's pack with one matrix replaced: every tensor's bytes, any range, a second copy, the learnt digests. */
static void overlay_checked(const struct pack_record *pack,
			    const struct snapshot_pack *base,
			    const unsigned char *base_whole)
{
	char problem[SNAPSHOT_PROBLEM_BYTES] = "", copy[PATH_BYTES + 1u];
	const char *const paths[] = { folder };
	struct storage_reader *reader = NULL;
	struct pack_record *opened = NULL;
	struct storage_description description = { 0 };
	struct snapshot_pack *const overlay = overlay_of(pack, base, problem);
	expect(overlay != NULL, problem);
	if (overlay == NULL)
		return;
	(void)snprintf(copy, sizeof(copy), "%s2", overlay_file.path);
	file_written(copy, &overlay_file, sizeof(overlay_file));
	const uint32_t last = overlay->folder.file_count - 1u;
	expect(snapshot_pack_locate(overlay, 1u, last, folder, problem) ==
			       STATUS_CORRUPT_PACK &&
		       snapshot_pack_locate(overlay, 1u, last, copy, problem) ==
			       STATUS_OK,
	       "a copy is a file of the same size");
	unsigned char *const whole = malloc((size_t)overlay->byte_count);
	storage_snapshot_use(overlay, folder);
	expect(whole != NULL &&
		       storage_snapshot.reader_open(paths, 1, &reader) ==
			       STATUS_OK &&
		       storage_snapshot.reader_describe(reader, &description) ==
			       STATUS_OK &&
		       description.copy_count == COPIES &&
		       pack_open_entry(&storage_snapshot, reader, &opened) ==
			       STATUS_OK &&
		       storage_snapshot.reader_read(reader, 0, 0, whole,
						    overlay->byte_count) ==
			       STATUS_OK,
	       "the overlay opens as a pack and reads");
	if (opened != NULL && whole != NULL) {
		bool is_same = true;
		for (uint32_t index = 0;
		     index < pack_header_of(pack)->tensor_count; index++) {
			const struct pack_tensor *const from =
				&pack_tensors_of(pack)[index];
			char name[PATH_BYTES];
			(void)snprintf(name, sizeof(name), "%.*s",
				       (int)from->name_byte_count,
				       pack_name_bytes_of(pack) +
					       from->name_byte_offset);
			const bool is_other = strcmp(name, overlay_name) == 0;
			is_same = memcmp(tensor_in(opened, whole, name),
					 is_other ? overlay_expected :
						    tensor_in(pack, base_whole,
							      name),
					 is_other ? OVERLAY_BYTES :
						    (size_t)from->byte_count) ==
					  0 &&
				  is_same;
		}
		expect(is_same, "each tensor its own source's bytes");
		ranges_checked(reader, COPIES, whole, overlay->byte_count);
		digests_checked(reader, opened, whole);
	}
	pack_close(opened);
	if (reader != NULL)
		storage_snapshot.reader_close(reader);
	storage_snapshot_use(NULL, NULL);
	snapshot_pack_free(overlay);
	free(whole);
	expect(unlink(copy) == 0, "the copy removed");
}

/* What an overlay is refused for, each with its reason. */
static void overlay_refusals_checked(const struct pack_record *pack,
				     const struct snapshot_pack *base)
{
	const struct overlay_tensor sound = overlay_tensors[0];
	const struct snapshot_segment first = overlay_segments[0];
	char problem[SNAPSHOT_PROBLEM_BYTES] = "";
	overlay_tensors[0].name_byte_count--;
	expect(overlay_of(pack, base, problem) == NULL && problem[0] != '\0',
	       "a matrix the base has not is refused");
	overlay_tensors[0] = sound;
	overlay_tensors[0].inputs = DENSE_INPUTS;
	problem[0] = '\0';
	expect(overlay_of(pack, base, problem) == NULL && problem[0] != '\0',
	       "a matrix of another shape is refused");
	overlay_tensors[0] = sound;
	overlay_segments[0].byte_count = OVERLAY_BYTES;
	problem[0] = '\0';
	expect(overlay_of(pack, base, problem) == NULL && problem[0] != '\0',
	       "segments that overlap are refused");
	overlay_segments[0] = first;
}

/* Over the folder's pack, and over a file that holds the same bytes. */
static void overlays_checked(const struct pack_record *pack,
			     const struct snapshot_pack *described,
			     const unsigned char *whole)
{
	char path[PATH_BYTES], problem[SNAPSHOT_PROBLEM_BYTES] = "";
	struct snapshot_pack *flat = NULL;
	(void)snprintf(path, sizeof(path), "%s.converted", folder);
	file_written(path, whole, (size_t)described->byte_count);
	overlay_checked(pack, described, whole);
	overlay_refusals_checked(pack, described);
	expect(snapshot_pack_of_file(folder, &flat, problem) ==
			       STATUS_CORRUPT_PACK &&
		       snapshot_pack_of_file(path, &flat, problem) == STATUS_OK,
	       "a converted pack's file as a base, and no folder");
	if (flat != NULL)
		overlay_checked(pack, flat, whole);
	snapshot_pack_free(flat);
	expect(unlink(path) == 0, "the converted file removed");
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
	struct storage_reader *other = NULL;
	struct snapshot_pack *const overlay =
		is_read ? overlay_of(pack, described, problem) : NULL;
	bool is_laid = false;
	if (overlay != NULL) {
		storage_snapshot_use(overlay, folder);
		is_laid = snapshot_pack_locate(overlay, 1u, 0,
					       overlay->folder.files[0].path,
					       problem) == STATUS_OK &&
			  storage_snapshot.reader_open(paths, 1, &other) ==
				  STATUS_OK &&
			  storage_snapshot.reader_read(other, 1u, 0, whole,
						       described->byte_count) ==
				  STATUS_OK;
	}
	pack_close(pack);
	if (other != NULL)
		storage_snapshot.reader_close(other);
	if (reader != NULL)
		storage_snapshot.reader_close(reader);
	storage_snapshot_use(NULL, NULL);
	snapshot_pack_free(overlay);
	snapshot_pack_free(described);
	free(whole);
	return is_laid;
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
	overlay_written();
	(void)snprintf(overlay_file.path, sizeof(overlay_file.path),
		       "%s.overlay", folder);
	file_written(overlay_file.path, &overlay_file, sizeof(overlay_file));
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
		ranges_checked(reader, 1u, whole, described->byte_count);
		overlays_checked(pack, described, whole);
		storage_snapshot_use(described, folder);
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
	expect(unlink(overlay_file.path) == 0,
	       "the replacements' file removed");
	folder_removed();
	(void)printf("storage_snapshot_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
