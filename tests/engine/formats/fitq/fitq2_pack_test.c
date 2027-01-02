/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_pack.h over a small pack and a container made here, one shard of random bytes: a fused record's halves and a
 * record of its own, one of a code and one of plain bytes, read through storage_snapshot, hold the tiles, the signs and
 * the scales their records' parts say; the plain unit's BF16 matrices from a table, a matrix rotated on its inputs and
 * one rotated on both sides are fitq2_rows.h's; a unit kept original keeps its bytes; and each refusal. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/hooks.h"
#include "engine/formats/fitq/fitq2_container.h"
#include "engine/formats/fitq/fitq2_order.h"
#include "engine/formats/fitq/fitq2_pack.h"
#include "engine/formats/fitq/fitq2_rows.h"
#include "engine/formats/fitq/fitq_codes.h"
#include "engine/formats/pack/pack.h"
#include "engine/formats/snapshot/overlay_pack.h"
#include "engine/formats/snapshot/snapshot_pack.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/formats/weights/weight_format_seam.h"
#include "engine/storage/io/storage_snapshot.h"
#include "support/memory_storage.h"
#include "support/pack_builder.h"

#define PATH_BYTES 256u
#define TILE 16u
#define HALF_OUTPUTS 128u /* of a gate or up matrix */
#define FUSED_MATRICES 2u
#define FUSED_OUTPUTS (FUSED_MATRICES * HALF_OUTPUTS)
#define INPUTS 256u
#define SIGN_BYTES 32u /* a bit an input or a fused output */
#define BYTE_BITS 8u
#define FUSED_WORDS 20u /* fq2p5's */
#define FUSED_TILE_BYTES (FUSED_WORDS * 4u)
#define DOWN_TILE_BYTES 128u /* fq4's; plain8's bytes take twice them */
#define FUSED_UNIT 0.375f
#define DOWN_UNIT 1.25f
#define FLOAT16_ONE 0x3C00u
#define FLOAT16_MINUS_ONE 0xBC00u
#define E4M3_BITS 8u
#define MATRIX_DIMENSIONS 2u
#define INPUT_SIGNS 3u /* the index of their record */
#define OTHER_SIGNS 4u /* of a second record of signs */
#define HEAD 2u /* and those of the plain unit's own */
#define TABLE 5u
#define MATRICES 3u /* an extent's: gate, up, down */
#define EXPERTS 2u /* a unit of one extent each */
#define UNITS (1u + EXPERTS)
#define EXTENT_BLOCKS 32u
#define ROWS_EXTENT_BLOCKS 64u
#define HEAD_UNIT 0.5f
#define HEAD_FACTOR (HEAD_UNIT * 0x1.6a09e6p-4f) /* 1 / sqrt(128) */
#define FIRST_EXPERT_EXTENT 1u
#define SEED UINT64_C(20261226)
#define MOST_FAULT_CALLS 64u
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

/* The shard: every part at its offset, as a container's places name it. */
struct shard_bytes {
	unsigned char head[TILE]; /* nothing's */
	unsigned char fused[(size_t)(INPUTS / TILE) *
			    (size_t)(FUSED_OUTPUTS / TILE) *
			    (size_t)FUSED_TILE_BYTES];
	float fused_scales[FUSED_OUTPUTS];
	unsigned char fused_signs[SIGN_BYTES];
	unsigned char down[(size_t)INPUTS * HALF_OUTPUTS];
	float down_scales[HALF_OUTPUTS];
	unsigned char down_signs[SIGN_BYTES];
	unsigned char input_signs[SIGN_BYTES];
	unsigned char table[(size_t)INPUTS * HALF_OUTPUTS];
	uint16_t table_scales[HALF_OUTPUTS];
};
#define PLACE(part)                                      \
	{                                                \
		offsetof(struct shard_bytes, part),      \
		sizeof(((struct shard_bytes *)0)->part), \
	}

static struct shard_bytes shard;
static struct fitq2_shard shards[] = { { .file_name = "shard.safetensors",
					 .byte_count = sizeof(shard),
					 .is_present = true } };
/* sorted by name, as a container's are */
static struct fitq2_record records[] = {
	{ .name = "down",
	  .kind = FITQ2_PACKED,
	  .code = FITQ2_FQ4,
	  .outputs = HALF_OUTPUTS,
	  .inputs = INPUTS,
	  .rot_in = EXL3_TRANSFORM,
	  .rot_out = EXL3_TRANSFORM,
	  .unit = DOWN_UNIT,
	  .sign_in = INPUT_SIGNS,
	  .parts = { PLACE(down), PLACE(down_scales), PLACE(down_signs) } },
	{ .name = "gate_up",
	  .kind = FITQ2_PACKED,
	  .code = FITQ2_FQ2P5,
	  .outputs = FUSED_OUTPUTS,
	  .inputs = INPUTS,
	  .rot_in = EXL3_TRANSFORM,
	  .rot_out = EXL3_TRANSFORM,
	  .unit = FUSED_UNIT,
	  .sign_in = INPUT_SIGNS,
	  .parts = { PLACE(fused), PLACE(fused_scales), PLACE(fused_signs) } },
	{ .name = "head",
	  .kind = FITQ2_PLAIN8,
	  .code = FITQ2_CODES,
	  .outputs = HALF_OUTPUTS,
	  .inputs = INPUTS,
	  .rot_in = EXL3_TRANSFORM,
	  .rot_out = 1u,
	  .unit = HEAD_UNIT,
	  .sign_in = INPUT_SIGNS,
	  .parts = { PLACE(down), PLACE(down_scales) } },
	{ .name = "signs",
	  .kind = FITQ2_SIGNS,
	  .code = FITQ2_CODES,
	  .outputs = 1u,
	  .inputs = INPUTS,
	  .rot_in = EXL3_TRANSFORM,
	  .rot_out = 1u,
	  .unit = 1.0f,
	  .sign_in = FITQ2_NO_RECORD,
	  .parts = { PLACE(input_signs) } },
	{ .name = "signs_other",
	  .kind = FITQ2_SIGNS,
	  .code = FITQ2_CODES,
	  .outputs = 1u,
	  .inputs = INPUTS,
	  .rot_in = EXL3_TRANSFORM,
	  .rot_out = 1u,
	  .unit = 1.0f,
	  .sign_in = FITQ2_NO_RECORD,
	  .parts = { PLACE(input_signs) } },
	{ .name = "table",
	  .kind = FITQ2_INT8ROW,
	  .code = FITQ2_CODES,
	  .outputs = HALF_OUTPUTS,
	  .inputs = INPUTS,
	  .rot_in = 1u,
	  .rot_out = 1u,
	  .unit = 1.0f,
	  .sign_in = FITQ2_NO_RECORD,
	  .parts = { PLACE(table), PLACE(table_scales) } }
};
static uint32_t down_group = FITQ2_OWN_SIGNS; /* gate and up are group 0 */
static bool are_bound; /* an expert's matrices */
static struct fitq2_container container = { .shards = shards,
					    .records = records,
					    .shard_count = COUNT_OF(shards),
					    .record_count = COUNT_OF(records) };

static int failures;
static char folder[] = "/tmp/anemone_fitq2_pack_XXXXXX";
static char base_path[PATH_BYTES], shard_path[PATH_BYTES];
static char problem[SNAPSHOT_PROBLEM_BYTES];

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s (%s)\n", what, problem);
		failures++;
	}
}

/* The base's names say extent and tensor: of an expert's extent gate, up and down, from both experts one container. */
static bool place(const char *name, uint32_t name_byte_count,
		  struct fitq2_source *source_out)
{
	static const char *const rows[MATRICES] = { "table", "head", "down" };
	const uint32_t matrix = (uint32_t)(name[name_byte_count - 1u] - '0');
	if (strncmp(name, "unit00000.", strlen("unit00000.")) == 0) {
		(void)snprintf(source_out->record, sizeof(source_out->record),
			       "%s", rows[matrix]);
		source_out->sign_group = FITQ2_OWN_SIGNS;
		return true;
	}
	(void)snprintf(source_out->record, sizeof(source_out->record), "%s",
		       matrix + 1u == MATRICES ? "down" : "gate_up");
	source_out->first_output = matrix == 1u ? HALF_OUTPUTS : 0u;
	source_out->sign_group = matrix + 1u == MATRICES ? down_group : 0u;
	source_out->is_bound = are_bound;
	return true;
}

static void file_written(const char *path, const void *bytes, size_t byte_count)
{
	FILE *const file = fopen(path, "wb");
	bool is_written = file != NULL;
	if (file != NULL) {
		is_written = fwrite(bytes, byte_count, 1, file) == 1u;
		is_written = fclose(file) == 0 && is_written;
	}
	expect(is_written, path);
}

/* A plain unit of BF16 matrices and two of an expert each, whose tensors are made matrices of E4M3 codes. */
static unsigned char *base_built(uint64_t *byte_count_out)
{
	static const struct test_pack_unit_plan units[] = {
		{ PLACEMENT_UNIT_STAGE, 0u, 1u, ROWS_EXTENT_BLOCKS },
		{ PLACEMENT_UNIT_ON_DEMAND, 0u, 1u, EXTENT_BLOCKS },
		{ PLACEMENT_UNIT_ON_DEMAND, 0u, 1u, EXTENT_BLOCKS }
	};
	const struct test_pack_plan plan = { .model_name = "toy",
					     .units = units,
					     .unit_count = COUNT_OF(units),
					     .tensors_per_extent = MATRICES,
					     .content_seed = SEED };
	const struct matrix_shape_record shape = { .output_size = HALF_OUTPUTS,
						   .input_size = INPUTS,
						   .bits_per_weight =
							   E4M3_BITS };
	void *bytes = NULL;
	uint64_t matrix_bytes = 0;
	if (test_pack_build(&plan, &bytes, byte_count_out) != STATUS_OK ||
	    weight_format_operations_of(WEIGHT_FORMAT_E4M3_SCALED)
			    ->stored_byte_count(&shape, &matrix_bytes) !=
		    STATUS_OK)
		return NULL;
	const struct pack_header *const header = bytes;
	/* the tables' order: extents, units, tensors, names (pack.h) */
	struct pack_tensor *const tensors =
		(void *)((unsigned char *)bytes + PACK_BLOCK_BYTES +
			 (size_t)header->extent_count *
				 sizeof(struct pack_extent) +
			 (size_t)header->unit_count *
				 sizeof(struct pack_unit_record));
	for (uint32_t index = 0; index < header->tensor_count; index++) {
		struct pack_tensor *const tensor = &tensors[index];
		const bool is_plain = tensor->extent_index <
				      FIRST_EXPERT_EXTENT;
		tensor->weight_format = is_plain ? WEIGHT_FORMAT_NONE :
						   WEIGHT_FORMAT_E4M3_SCALED;
		tensor->bits_per_weight = is_plain ? 0 : E4M3_BITS;
		tensor->element_type = is_plain ? PACK_ELEMENT_BFLOAT16 :
						  PACK_ELEMENT_UINT8;
		tensor->dimension_count = MATRIX_DIMENSIONS;
		tensor->dimensions[0] = HALF_OUTPUTS;
		tensor->dimensions[1] = INPUTS;
		tensor->byte_count = is_plain ?
					     (uint64_t)HALF_OUTPUTS * INPUTS *
						     sizeof(uint16_t) :
					     matrix_bytes;
	}
	test_pack_reseal(bytes);
	return bytes;
}

static void signs_expect(const unsigned char *stored, const unsigned char *bits,
			 uint32_t first, uint32_t count, const char *what)
{
	bool is_same = true;
	for (uint32_t index = 0; index < count; index++) {
		const uint32_t bit = first + index;
		uint16_t value = 0;
		memcpy(&value, stored + index * sizeof(value), sizeof(value));
		is_same = is_same &&
			  value == ((bits[bit / BYTE_BITS] >> bit % BYTE_BITS &
				     1) != 0 ?
					    FLOAT16_MINUS_ONE :
					    FLOAT16_ONE);
	}
	expect(is_same, what);
}

/* One matrix's stored bytes against its record: outputs [first, first + HALF_OUTPUTS) of the file's values, in the
 * cards' order. */
static void matrix_expect(const unsigned char *stored,
			  const struct fitq2_file_matrix *matrix,
			  const unsigned char *values, uint32_t first,
			  const unsigned char *output_signs,
			  const float *scales, float unit)
{
	static unsigned char cells[INPUTS * HALF_OUTPUTS];
	const size_t bytes = (size_t)exl3_tiles_bytes(
		INPUTS, HALF_OUTPUTS,
		exl3_tile_words(EXL3_CODEBOOK_FITQ2, matrix->stored_width));
	fitq2_cells_from_file(matrix, values, 0, INPUTS / EXL3_TRANSFORM,
			      cells);
	bool is_same = memcmp(stored, cells, bytes) == 0;
	expect(is_same, "the tiles");
	stored += bytes;
	for (uint32_t output = 0; output < HALF_OUTPUTS; output++) {
		const float expected =
			unit / (float)EXL3_TRANSFORM * scales[first + output];
		uint32_t bits, expected_bits;
		memcpy(&bits, stored + output * sizeof(bits), sizeof(bits));
		memcpy(&expected_bits, &expected, sizeof(expected_bits));
		is_same = bits == expected_bits && is_same;
	}
	expect(is_same, "the row scales with the unit in them");
	stored += HALF_OUTPUTS * sizeof(float);
	signs_expect(stored, output_signs, first, HALF_OUTPUTS,
		     "the output signs");
	stored += HALF_OUTPUTS * sizeof(uint16_t);
	signs_expect(stored, shard.input_signs, 0, INPUTS, "the input signs");
}

/* A plain unit's matrix: the table's rows, the head's and the down matrix's, by fitq2_rows.h from the parts. */
static void rows_expect(const unsigned char *stored, uint32_t matrix,
			uint32_t down_width)
{
	static uint16_t rows[HALF_OUTPUTS * INPUTS];
	float signs[INPUTS], output_signs[HALF_OUTPUTS], scales[HALF_OUTPUTS];
	for (uint32_t at = 0; at < INPUTS; at++)
		signs[at] =
			(shard.input_signs[at / BYTE_BITS] >> at % BYTE_BITS &
			 1) != 0 ?
				-1.0f :
				1.0f;
	for (uint32_t row = 0; row < HALF_OUTPUTS; row++) {
		output_signs[row] =
			(shard.down_signs[row / BYTE_BITS] >> row % BYTE_BITS &
			 1) != 0 ?
				-1.0f :
				1.0f;
		scales[row] = shard.down_scales[row] *
			      (records[0].unit / (float)EXL3_TRANSFORM);
	}
	for (uint32_t row = 0; matrix + 1u < MATRICES && row < HALF_OUTPUTS;
	     row++) {
		const bool is_table = matrix == 0;
		fitq2_row_from_bytes(
			(is_table ? shard.table : shard.down) +
				(size_t)row * INPUTS,
			INPUTS,
			is_table ? fitq_half_to_float(shard.table_scales[row]) :
				   shard.down_scales[row] * HEAD_FACTOR,
			is_table ? NULL : signs, &rows[(size_t)row * INPUTS]);
	}
	const struct fitq2_rotated_matrix rotated = {
		.stored_width = down_width,
		.outputs = HALF_OUTPUTS,
		.inputs = INPUTS,
		.values = shard.down,
		.row_scales = scales,
		.output_signs = output_signs,
		.input_signs = signs
	};
	expect((matrix + 1u < MATRICES ||
		fitq2_rows_from_matrix(&rotated, rows) == STATUS_OK) &&
		       memcmp(stored, rows, sizeof(rows)) == 0,
	       "a plain matrix's rows");
}

/* The pack once more, a block a call: a call begins and ends within rows */
static void blocks_read(struct storage_reader *reader,
			const unsigned char *whole, uint64_t byte_count)
{
	unsigned char *const block =
		aligned_alloc(PACK_BLOCK_BYTES, PACK_BLOCK_BYTES);
	bool is_same = block != NULL && whole != NULL;
	for (uint64_t at = 0; is_same && at < byte_count;
	     at += PACK_BLOCK_BYTES)
		is_same = storage_snapshot.reader_read(reader, 0, at, block,
						       PACK_BLOCK_BYTES) ==
				  STATUS_OK &&
			  memcmp(block, whole + at, PACK_BLOCK_BYTES) == 0;
	expect(is_same, "the same bytes a block at a time");
	free(block);
}

static const struct fitq2_pack_model model = { .model_type = "toy",
					       .place = place };
static struct fitq2_pack_request request = { .container = &container,
					     .folder = folder,
					     .model = &model };

/* The pack read back whole: the experts from the container, the last one from the base where its unit is kept. */
static void read_checked(const unsigned char *base_bytes, bool last_is_kept)
{
	const bool is_original[UNITS] = { [UNITS - 1u] = last_is_kept };
	const char *const paths[] = { folder };
	const bool is_plain = records[0].kind == FITQ2_PLAIN8;
	const struct fitq2_file_matrix
		fused = { EXL3_FITQ2_FQ2P5,
			  FUSED_OUTPUTS / TILE * FUSED_TILE_BYTES },
		down = { is_plain ? EXL3_FITQ2_PLAIN8 : EXL3_FITQ2_FQ4,
			 is_plain ? INPUTS :
				    HALF_OUTPUTS / TILE * DOWN_TILE_BYTES };
	struct snapshot_pack *pack = NULL;
	struct fitq2_pack_summary summary = { 0 };
	struct storage_reader *reader = NULL;
	struct pack_record *opened = NULL;
	uint64_t matrix_bytes = 0;
	problem[0] = '\0';
	request.unit_is_original = is_original;
	const result_status status =
		fitq2_pack_build(&request, &pack, &summary, problem);
	request.unit_is_original = NULL;
	expect(status == STATUS_OK &&
		       summary.on_demand.matrix_count ==
			       (EXPERTS - (last_is_kept ? 1u : 0u)) *
				       MATRICES &&
		       summary.base_file_count == 1u,
	       "every matrix of the experts not kept from the container");
	if (status != STATUS_OK)
		return;
	expect(memcmp(&pack->table_source, pack_header_of(request.base),
		      sizeof(pack->table_source)) == 0,
	       "the host tables still name the original pack for both storage stages");
	unsigned char *const whole = malloc((size_t)pack->byte_count);
	storage_snapshot_use(pack, folder);
	expect(whole != NULL &&
		       storage_snapshot.reader_open(paths, 1, &reader) ==
			       STATUS_OK &&
		       pack_open_entry(&storage_snapshot, reader, &opened) ==
			       STATUS_OK &&
		       storage_snapshot.reader_read(reader, 0, 0, whole,
						    pack->byte_count) ==
			       STATUS_OK,
	       "the pack opens and reads");
	for (uint32_t index = 0; whole != NULL && opened != NULL &&
				 index < pack_header_of(opened)->tensor_count;
	     index++) {
		const struct pack_tensor *const tensor = &pack_tensors_of(
							opened)[index],
						*const from = &pack_tensors_of(
							request.base)[index];
		const unsigned char *const stored =
			whole +
			pack_extents_of(opened)[tensor->extent_index]
				.byte_offset +
			tensor->byte_offset_in_extent;
		const uint32_t matrix = index % MATRICES;
		const bool is_down = matrix + 1u == MATRICES;
		if (tensor->extent_index < FIRST_EXPERT_EXTENT) {
			expect(tensor->byte_count == from->byte_count &&
				       tensor->weight_format ==
					       WEIGHT_FORMAT_NONE,
			       "a plain matrix keeps its shape");
			rows_expect(stored, matrix, down.stored_width);
			continue;
		}
		if ((last_is_kept && tensor->extent_index == UNITS - 1u)) {
			expect(tensor->byte_count == from->byte_count &&
				       tensor->weight_format ==
					       from->weight_format &&
				       memcmp(stored,
					      base_bytes +
						      pack_extents_of(
							      request.base)
							      [from->extent_index]
								      .byte_offset +
						      from->byte_offset_in_extent,
					      (size_t)from->byte_count) == 0,
			       "a unit kept original has its own bytes");
			continue;
		}
		matrix_bytes += tensor->byte_count;
		expect(tensor->weight_format == WEIGHT_FORMAT_FITQ2 &&
			       tensor->bits_per_weight ==
				       (is_down ? down.stored_width :
						  fused.stored_width),
		       "the format and the code's width");
		if (is_down)
			matrix_expect(stored, &down, shard.down, 0,
				      shard.down_signs, shard.down_scales,
				      records[0].unit);
		else
			matrix_expect(stored, &fused,
				      shard.fused +
					      (size_t)matrix *
						      (HALF_OUTPUTS / TILE) *
						      (size_t)FUSED_TILE_BYTES,
				      matrix * HALF_OUTPUTS, shard.fused_signs,
				      shard.fused_scales, FUSED_UNIT);
	}
	expect(matrix_bytes == summary.on_demand.byte_count &&
		       summary.rest.matrix_count == MATRICES &&
		       summary.rest.byte_count ==
			       (uint64_t)MATRICES * HALF_OUTPUTS * INPUTS *
				       sizeof(uint16_t),
	       "the bytes it names");
	if (failures == 0)
		blocks_read(reader, whole, pack->byte_count);
	pack_close(opened);
	if (reader != NULL)
		storage_snapshot.reader_close(reader);
	storage_snapshot_use(NULL, NULL);
	snapshot_pack_free(pack);
	free(whole);
}

static void refused(result_status expected, const char *what)
{
	struct snapshot_pack *pack = NULL;
	struct fitq2_pack_summary summary = { 0 };
	problem[0] = '\0';
	expect(fitq2_pack_build(&request, &pack, &summary, problem) ==
			       expected &&
		       pack == NULL && problem[0] != '\0',
	       what);
	snapshot_pack_free(pack);
}

static void built(const char *what)
{
	struct snapshot_pack *pack = NULL;
	struct fitq2_pack_summary summary = { 0 };
	expect(fitq2_pack_build(&request, &pack, &summary, problem) ==
			       STATUS_OK &&
		       pack != NULL,
	       what);
	snapshot_pack_free(pack);
}

static void refusals_checked(void)
{
	const struct fitq2_record fused = records[1];
	const struct fitq2_shard whole = shards[0];
	static const bool all_kept[UNITS] = { true, true, true };
	request.unit_is_original = all_kept;
	refused(STATUS_UNSUPPORTED, "a container that gives nothing");
	request.unit_is_original = NULL;
	records[1].name = "gate_uq";
	refused(STATUS_UNSUPPORTED, "a record the container has not");
	records[1] = fused;
	records[1].kind = FITQ2_EXACT;
	refused(STATUS_UNSUPPORTED, "an exact tensor in a matrix's place");
	records[1] = fused;
	records[1].inputs = INPUTS / FUSED_MATRICES;
	refused(STATUS_UNSUPPORTED, "a record of other inputs");
	records[1] = fused;
	records[1].outputs = HALF_OUTPUTS;
	refused(STATUS_UNSUPPORTED, "a record short of the second half");
	records[1] = fused;
	records[1].rot_in = 1u;
	refused(STATUS_UNSUPPORTED, "a matrix without the input rotation");
	records[1] = fused;
	records[1].sign_in = FITQ2_NO_RECORD;
	refused(STATUS_UNSUPPORTED, "a matrix without input signs");
	records[1] = fused;
	records[0].sign_in = OTHER_SIGNS;
	down_group = 0;
	refused(STATUS_UNSUPPORTED, "two input signs in one group");
	down_group = FITQ2_OWN_SIGNS;
	built("a matrix read with its own signs may name others");
	records[0].sign_in = INPUT_SIGNS;
	const struct fitq2_record table = records[TABLE], head = records[HEAD];
	records[TABLE].kind = FITQ2_EXACT;
	records[TABLE].dtype = "F32";
	refused(STATUS_UNSUPPORTED, "an exact tensor of another type");
	records[TABLE].dtype = "BF16";
	refused(STATUS_UNSUPPORTED, "an exact tensor of fewer bytes");
	records[TABLE].parts[0].byte_count *= sizeof(uint16_t);
	records[TABLE].parts[0].byte_offset = 0;
	built("an exact tensor of the matrix's shape and type");
	records[TABLE] = table;
	records[TABLE].sign_in = INPUT_SIGNS;
	refused(STATUS_UNSUPPORTED, "a table with signs");
	records[TABLE] = table;
	records[TABLE].outputs--;
	refused(STATUS_UNSUPPORTED, "a table short of a row");
	records[TABLE] = table;
	records[HEAD].sign_in = FITQ2_NO_RECORD;
	refused(STATUS_UNSUPPORTED, "a head without its signs");
	records[HEAD] = head;
	shards[0].is_present = false;
	refused(STATUS_INPUT_OUTPUT_ERROR, "a shard that is not there");
	shards[0] = whole;
	shards[0].byte_count++;
	refused(STATUS_INPUT_OUTPUT_ERROR, "a shard that changed");
	shards[0] = whole;
}

/* The matrices a build takes from the container beside the units on demand, and of those */
static void taken(uint32_t rest, uint32_t on_demand, const char *what)
{
	struct snapshot_pack *pack = NULL;
	struct fitq2_pack_summary summary = { 0 };
	expect(fitq2_pack_build(&request, &pack, &summary, problem) ==
			       STATUS_OK &&
		       summary.rest.matrix_count == rest &&
		       summary.on_demand.matrix_count == on_demand,
	       what);
	snapshot_pack_free(pack);
}

/* enum fitq2_pack_rest, the last expert's unit made one that is not on demand: what would save nothing stays the base's
 * there, and only there. */
static void narrower_checked(unsigned char *bytes)
{
	const struct pack_record *const base = request.base;
	const char *const paths[] = { base_path };
	const struct pack_header *const header = (const void *)bytes;
	struct pack_unit_record *const units =
		(void *)(bytes + PACK_BLOCK_BYTES +
			 (size_t)header->extent_count *
				 sizeof(struct pack_extent));
	struct storage_reader *reader = NULL;
	struct pack_record *other = NULL;
	units[UNITS - 1u].unit_kind = PLACEMENT_UNIT_STAGE;
	test_pack_reseal(bytes);
	expect(test_memory_storage.reader_open(paths, 1, &reader) ==
			       STATUS_OK &&
		       pack_open_entry(&test_memory_storage, reader, &other) ==
			       STATUS_OK,
	       "the base with one expert on demand opens");
	if (other != NULL) {
		const struct fitq2_record coded = records[0];
		request.base = other;
		taken(MATRICES + MATRICES, MATRICES,
		      "every matrix of both units");
		request.rest = FITQ2_PACK_REST_NARROWER;
		taken(MATRICES, MATRICES, "a unit's BF16 matrices stay");
		records[0].kind = FITQ2_PLAIN8;
		records[0].code = FITQ2_CODES;
		taken(MATRICES - 1u, MATRICES, "a plain8 matrix stays too");
		are_bound = true;
		taken(MATRICES, MATRICES, "a bound one comes with the others");
		request.rest = FITQ2_PACK_REST_NARROWER_UNBOUND;
		taken(0u, MATRICES, "and stays with them");
		are_bound = false;
		taken(MATRICES - 1u, MATRICES,
		      "one that is bound to none comes");
		records[0] = coded;
		records[1].name = "gate_uq";
		refused(STATUS_UNSUPPORTED, "a record the container has not");
		records[1].name = "gate_up";
		request.rest = FITQ2_PACK_REST_WHOLE;
		request.base = base;
	}
	pack_close(other);
	if (reader != NULL)
		test_memory_storage.reader_close(reader);
}

#if CHECKING_HOOKS_ENABLED
static void faults_checked(void)
{
	uint64_t call = 0;
	bool is_right = true, has_fired = true;
	while (is_right && has_fired && call < MOST_FAULT_CALLS) {
		struct snapshot_pack *pack = NULL;
		struct fitq2_pack_summary summary = { 0 };
		is_right = fault_arm("fitq2_pack_memory", ++call);
		const result_status status =
			fitq2_pack_build(&request, &pack, &summary, problem);
		has_fired = fault_disarm() >= call;
		is_right = is_right && (status == STATUS_OK) == !has_fired &&
			   (status == STATUS_OK ||
			    (status == STATUS_OUT_OF_MEMORY && pack == NULL));
		snapshot_pack_free(pack);
	}
	expect(is_right && !has_fired && call > 1u,
	       "each allocation's failure");
}
#endif

int main(void)
{
	uint64_t byte_count = 0, sum = 0;
	struct storage_reader *reader = NULL;
	struct pack_record *base = NULL;
	struct snapshot_pack *flat = NULL;
	const char *const paths[] = { base_path };
	for (size_t at = 0; at < sizeof(shard); at++)
		((unsigned char *)&shard)[at] =
			test_pack_content_byte(SEED, COUNT_OF(records), at);
	for (uint32_t row = 0; row < FUSED_OUTPUTS; row++)
		shard.fused_scales[row] = (float)(row + 1u) / TILE;
	for (uint32_t row = 0; row < HALF_OUTPUTS; row++) {
		shard.down_scales[row] = (float)(row + 1u) * DOWN_UNIT;
		shard.table_scales[row] = (uint16_t)(FLOAT16_ONE + row);
	}
	expect(mkdtemp(folder) != NULL, "a folder");
	(void)snprintf(shard_path, sizeof(shard_path), "%s/%s", folder,
		       shards[0].file_name);
	(void)snprintf(base_path, sizeof(base_path), "%s/base", folder);
	unsigned char *const bytes = base_built(&byte_count);
	expect(bytes != NULL, "the base built");
	if (bytes == NULL)
		return 1;
	file_written(shard_path, &shard, sizeof(shard));
	file_written(base_path, bytes, (size_t)byte_count);
	test_memory_storage_set_pack(bytes, byte_count);
	expect(test_memory_storage.reader_open(paths, 1, &reader) ==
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
		read_checked(bytes, false);
		read_checked(bytes, true);
		const struct fitq2_record coded = records[0];
		records[0].kind = FITQ2_PLAIN8;
		records[0].code = FITQ2_CODES;
		records[0].unit = 1.0f;
		read_checked(bytes, false);
		records[0] = coded;
		refusals_checked();
#if CHECKING_HOOKS_ENABLED
		faults_checked();
#endif
		narrower_checked(bytes);
	}
	snapshot_pack_free(flat);
	pack_close(base);
	if (reader != NULL)
		test_memory_storage.reader_close(reader);
	expect(unlink(shard_path) == 0 && unlink(base_path) == 0 &&
		       rmdir(folder) == 0,
	       "the folder removed");
	free(bytes);
	(void)printf("%s\n", failures == 0 ? "fitq2_pack_test: PASS" :
					     "fitq2_pack_test: FAIL");
	return failures == 0 ? 0 : 1;
}
