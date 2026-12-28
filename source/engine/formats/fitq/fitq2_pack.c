/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_pack.c: contract in fitq2_pack.h. */
#include "fitq2_pack.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/checked_size.h"
#include "common/hooks.h"
#include "engine/formats/fitq/fitq2_rows.h"
#include "engine/formats/fitq/fitq_codes.h"
#include "engine/formats/snapshot/overlay_pack.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/formats/weights/weight_format_seam.h"

#define SEGMENTS_PER_MATRIX 4u /* tiles, the scales, both rows of signs */
#define NO_PATH UINT32_MAX
#define BITS_PER_BYTE 8u
#define MOST_SIGNS 32768u /* more than any matrix has inputs or outputs */
#define TRANSFORM_SCALE 0x1.6a09e6p-4f /* 1 / sqrt(EXL3_TRANSFORM) */
#define PROBLEM(problem, ...) \
	(void)snprintf(problem, SNAPSHOT_PROBLEM_BYTES, __VA_ARGS__)

struct builder {
	const struct fitq2_pack_request *request;
	char *problem;
	struct overlay_tensor *tensors;
	struct snapshot_segment *segments;
	const char *
		*paths; /* of the shards in use, in the order of their first */
	uint32_t *path_of_shard; /* or NO_PATH */
	const struct fitq2_record *first_of_group[FITQ2_SIGN_GROUPS];
	uint32_t tensor_count, segment_count, path_count;
	unsigned char *memory; /* the overlay's */
	uint64_t memory_byte_count;
	struct snapshot_table tables[SNAPSHOT_TABLES_MOST];
	uint32_t table_count;
	struct fitq2_pack_share on_demand, tables_share, rest;
	enum fitq2_code table_code;
};

/* The path of the shard a record lies in, taken into the list at its first record. */
MUST_CHECK static result_status shard_path(struct builder *builder,
					   const struct fitq2_record *record,
					   uint32_t *path_out)
{
	const char *const folder = builder->request->folder;
	const struct fitq2_shard *const shard =
		&builder->request->container->shards[record->shard];
	uint32_t *const path = &builder->path_of_shard[record->shard];
	if (*path != NO_PATH) {
		*path_out = *path;
		return STATUS_OK;
	}
	if (!shard->is_present) {
		PROBLEM(builder->problem, "%s/%s is missing: %s lies in it",
			folder, shard->file_name, record->name);
		return STATUS_INPUT_OUTPUT_ERROR;
	}
	const size_t bytes =
		strlen(folder) + strlen(shard->file_name) + sizeof("/");
	char *const text = FAULT_POINT(fitq2_pack_memory) ? NULL :
							    malloc(bytes);
	if (text == NULL)
		return STATUS_OUT_OF_MEMORY;
	(void)snprintf(text, bytes, "%s/%s", folder, shard->file_name);
	builder->paths[builder->path_count] = text;
	*path_out = *path = builder->path_count++;
	return STATUS_OK;
}

/* One segment behind the last of the matrix being added. */
static void segment_add(struct builder *builder, uint64_t *filled,
			struct snapshot_segment segment)
{
	segment.byte_offset = *filled;
	*filled += segment.byte_count;
	builder->segments[builder->segment_count++] = segment;
}

static uint32_t stored_width_of(const struct fitq2_record *record)
{
	return record->kind == FITQ2_PLAIN8 ?
		       (uint32_t)EXL3_FITQ2_PLAIN8 :
		       EXL3_FITQ2_FQ0P5 + (uint32_t)record->code;
}

/* Whether record can be the matrix of the base: its outputs [first_output, first_output + outputs). */
static bool record_fits(const struct fitq2_container *container,
			const struct fitq2_record *record,
			uint32_t first_output, uint32_t outputs,
			uint32_t inputs)
{
	return (record->kind == FITQ2_PACKED || record->kind == FITQ2_PLAIN8) &&
	       record->inputs == inputs && first_output <= record->outputs &&
	       outputs <= record->outputs - first_output &&
	       (first_output | outputs) % EXL3_TRANSFORM == 0 &&
	       record->rot_in == EXL3_TRANSFORM &&
	       record->rot_out == EXL3_TRANSFORM &&
	       record->sign_in != FITQ2_NO_RECORD &&
	       container->records[record->sign_in].outputs *
			       container->records[record->sign_in].inputs ==
		       inputs;
}

/* Whether record names the input signs of its group's first (struct fitq2_source.sign_group). */
static bool signs_are_the_groups(struct builder *builder,
				 const struct fitq2_record *record,
				 uint32_t group)
{
	if (group == FITQ2_OWN_SIGNS)
		return true;
	ASSERT(group < FITQ2_SIGN_GROUPS);
	const struct fitq2_record **const first =
		&builder->first_of_group[group];
	*first = *first != NULL ? *first : record;
	if ((*first)->sign_in == record->sign_in)
		return true;
	PROBLEM(builder->problem,
		"%s and %s name different input signs: this build reads them with one vector",
		(*first)->name, record->name);
	return false;
}

/* A matrix of the base as the record's outputs from first_output on, in exl3_storage.h's order: tiles, scales, svh,
 * suh. */
MUST_CHECK static result_status
matrix_add(struct builder *builder, const char *name, uint32_t name_byte_count,
	   const uint32_t *dimensions, const struct fitq2_source *source)
{
	const struct fitq2_container *const container =
		builder->request->container;
	const struct fitq2_record *const record =
		fitq2_container_find(container, source->record);
	const uint32_t outputs = dimensions[0], inputs = dimensions[1];
	const uint32_t first = source->first_output;
	if (record == NULL ||
	    !record_fits(container, record, first, outputs, inputs)) {
		PROBLEM(builder->problem,
			"%s: %s the matrix %.*s of %u outputs and %u inputs",
			source->record,
			record == NULL ? "a record is missing, that of" :
					 "a record that is not",
			(int)name_byte_count, name, outputs, inputs);
		return STATUS_UNSUPPORTED;
	}
	if (!signs_are_the_groups(builder, record, source->sign_group))
		return STATUS_UNSUPPORTED;
	const bool is_plain = record->kind == FITQ2_PLAIN8;
	const struct matrix_shape_record shape = {
		.output_size = outputs,
		.input_size = inputs,
		.bits_per_weight = stored_width_of(record)
	};
	const struct fitq2_record *const signs =
		&container->records[record->sign_in];
	uint64_t byte_count = 0, filled = 0;
	uint32_t path = 0, signs_path = 0;
	result_status status =
		exl3_fitq2_stored_byte_count(&shape, &byte_count);
	if (status == STATUS_OK)
		status = shard_path(builder, record, &path);
	if (status == STATUS_OK)
		status = shard_path(builder, signs, &signs_path);
	if (status != STATUS_OK)
		return status;
	builder->tensors[builder->tensor_count++] = (struct overlay_tensor){
		.name = name,
		.name_byte_count = name_byte_count,
		.weight_format = WEIGHT_FORMAT_FITQ2,
		.outputs = outputs,
		.inputs = inputs,
		.bits_per_weight = shape.bits_per_weight,
		.byte_count = byte_count,
		.first_segment = builder->segment_count,
		.segment_count = SEGMENTS_PER_MATRIX
	};
	const uint32_t tile_bytes =
		exl3_tile_words(EXL3_CODEBOOK_FITQ2, shape.bits_per_weight) *
		(uint32_t)sizeof(uint32_t);
	segment_add(
		builder, &filled,
		(struct snapshot_segment){
			.byte_count = (uint64_t)(inputs / EXL3_TILE) *
				      (outputs / EXL3_TILE) * tile_bytes,
			.file_offset =
				record->parts[FITQ2_PART_VALUES].byte_offset +
				(is_plain ? (uint64_t)first * inputs :
					    (uint64_t)(first / EXL3_TILE) *
						    tile_bytes),
			.file_index = path,
			.kind = SNAPSHOT_FITQ2_TILES,
			.input_size = inputs,
			.stored_width = shape.bits_per_weight,
			.row_bytes = is_plain ? inputs :
						record->outputs / EXL3_TILE *
							tile_bytes });
	segment_add(
		builder, &filled,
		(struct snapshot_segment){
			.byte_count = (uint64_t)outputs * sizeof(float),
			.file_offset =
				record->parts[FITQ2_PART_SCALES].byte_offset +
				(uint64_t)first * sizeof(float),
			.file_index = path,
			.kind = SNAPSHOT_SCALED_FLOATS,
			.factor = record->unit / (float)EXL3_TRANSFORM });
	segment_add(builder, &filled,
		    (struct snapshot_segment){
			    .byte_count = (uint64_t)outputs * sizeof(uint16_t),
			    .file_offset = record->parts[FITQ2_PART_OUT_SIGNS]
						   .byte_offset +
					   first / BITS_PER_BYTE,
			    .file_index = path,
			    .kind = SNAPSHOT_SIGN_BITS });
	segment_add(builder, &filled,
		    (struct snapshot_segment){
			    .byte_count = (uint64_t)inputs * sizeof(uint16_t),
			    .file_offset =
				    signs->parts[FITQ2_PART_VALUES].byte_offset,
			    .file_index = signs_path,
			    .kind = SNAPSHOT_SIGN_BITS });
	return filled == byte_count ? STATUS_OK : STATUS_INVALID_ARGUMENT;
}

/* byte_count more bytes of the overlay's memory, at *offset_out of it: earlier pointers into it are void. */
MUST_CHECK static result_status
memory_take(struct builder *builder, uint64_t byte_count, uint64_t *offset_out)
{
	const uint64_t end = size_round_up(
		builder->memory_byte_count + byte_count, sizeof(uint64_t));
	unsigned char *const memory =
		FAULT_POINT(fitq2_pack_memory) ?
			NULL :
			realloc(builder->memory, (size_t)end);
	if (memory == NULL)
		return STATUS_OUT_OF_MEMORY;
	*offset_out = builder->memory_byte_count;
	memset(memory + builder->memory_byte_count, 0,
	       (size_t)(end - builder->memory_byte_count));
	builder->memory = memory;
	builder->memory_byte_count = end;
	return STATUS_OK;
}

MUST_CHECK static result_status bytes_read(struct builder *builder,
					   uint32_t path, uint64_t byte_offset,
					   void *to, size_t byte_count)
{
	FILE *const file = fopen(builder->paths[path], "rb");
	const bool is_read = file != NULL &&
			     fseeko(file, (off_t)byte_offset, SEEK_SET) == 0 &&
			     fread(to, byte_count, 1, file) == 1;
	if (file != NULL)
		(void)fclose(file);
	if (is_read)
		return STATUS_OK;
	PROBLEM(builder->problem, "%s: %zu bytes at %llu cannot be read",
		builder->paths[path], byte_count,
		(unsigned long long)byte_offset);
	return STATUS_INPUT_OUTPUT_ERROR;
}

/* count signs from sign `first` of a part on, as +-1 */
MUST_CHECK static result_status signs_read(struct builder *builder,
					   uint32_t path,
					   const struct fitq2_place *part,
					   uint32_t first, uint32_t count,
					   float *signs)
{
	unsigned char bits[MOST_SIGNS / BITS_PER_BYTE];
	if (count > MOST_SIGNS)
		return STATUS_UNSUPPORTED;
	const result_status status = bytes_read(
		builder, path, part->byte_offset + first / BITS_PER_BYTE, bits,
		count / BITS_PER_BYTE);
	for (uint32_t at = 0; status == STATUS_OK && at < count; at++)
		signs[at] = (bits[at / BITS_PER_BYTE] >> at % BITS_PER_BYTE &
			     1) != 0 ?
				    -1.0f :
				    1.0f;
	return status;
}

/* count row scales from row `first` on, each times factor: FP32, a table's FP16 */
MUST_CHECK static result_status scales_read(struct builder *builder,
					    uint32_t path,
					    const struct fitq2_record *record,
					    uint32_t first, uint32_t count,
					    float factor, float *scales)
{
	const bool is_half = record->kind == FITQ2_INT8ROW;
	const size_t scale_bytes = is_half ? sizeof(uint16_t) : sizeof(float);
	/* halves go to the end of their floats, which then overtake none */
	unsigned char *const bytes =
		(unsigned char *)scales + count * (sizeof(float) - scale_bytes);
	const result_status status =
		bytes_read(builder, path,
			   record->parts[FITQ2_PART_SCALES].byte_offset +
				   (uint64_t)first * scale_bytes,
			   bytes, count * scale_bytes);
	bool is_whole = true;
	for (uint32_t row = 0; status == STATUS_OK && row < count; row++) {
		uint16_t half = 0;
		if (is_half) {
			memcpy(&half, bytes + row * sizeof(half), sizeof(half));
			scales[row] = fitq_half_to_float(half);
		}
		scales[row] *= factor;
		is_whole = is_whole && isfinite(scales[row]);
	}
	if (is_whole)
		return status;
	PROBLEM(builder->problem, "%s: a scale that is no number",
		record->name);
	return STATUS_CORRUPT_PACK;
}

/* A matrix rotated on both sides as BF16 rows, whole in the overlay's memory. */
MUST_CHECK static result_status
rotated_rows_make(struct builder *builder, const struct fitq2_record *record,
		  uint32_t path, uint32_t signs_path,
		  struct snapshot_segment *segment)
{
	const struct fitq2_record *const signs =
		&builder->request->container->records[record->sign_in];
	const uint32_t outputs = record->outputs, inputs = record->inputs;
	const size_t value_bytes =
		(size_t)record->parts[FITQ2_PART_VALUES].byte_count;
	const size_t float_count = (size_t)outputs + outputs + inputs;
	float *const floats =
		FAULT_POINT(fitq2_pack_memory) ?
			NULL :
			malloc(float_count * sizeof(*floats) + value_bytes);
	if (floats == NULL)
		return STATUS_OUT_OF_MEMORY;
	float *const output_signs = floats + outputs, *const input_signs =
							      output_signs +
							      outputs;
	unsigned char *const values = (unsigned char *)(floats + float_count);
	result_status status = scales_read(builder, path, record, 0, outputs,
					   record->unit / (float)EXL3_TRANSFORM,
					   floats);
	if (status == STATUS_OK)
		status = signs_read(builder, path,
				    &record->parts[FITQ2_PART_OUT_SIGNS], 0,
				    outputs, output_signs);
	if (status == STATUS_OK)
		status = signs_read(builder, signs_path,
				    &signs->parts[FITQ2_PART_VALUES], 0, inputs,
				    input_signs);
	if (status == STATUS_OK)
		status =
			bytes_read(builder, path,
				   record->parts[FITQ2_PART_VALUES].byte_offset,
				   values, value_bytes);
	if (status == STATUS_OK)
		status = memory_take(builder, segment->byte_count,
				     &segment->file_offset);
	if (status == STATUS_OK) {
		const struct fitq2_rotated_matrix matrix = {
			.stored_width = stored_width_of(record),
			.outputs = outputs,
			.inputs = inputs,
			.values = values,
			.row_scales = floats,
			.output_signs = output_signs,
			.input_signs = input_signs
		};
		status = fitq2_rows_from_matrix(
			&matrix,
			(void *)(builder->memory + segment->file_offset));
	}
	free(floats);
	segment->kind = SNAPSHOT_MEMORY_BYTES;
	return status;
}

/* The scales and signs of rows of bytes, in the overlay's memory; the bytes are the reader's. */
MUST_CHECK static result_status
byte_rows_make(struct builder *builder, const struct fitq2_record *record,
	       uint32_t path, uint32_t signs_path, uint32_t first,
	       uint32_t rows, struct snapshot_segment *segment)
{
	const bool is_turned = record->sign_in != FITQ2_NO_RECORD;
	result_status status = memory_take(
		builder,
		((uint64_t)rows + (is_turned ? record->inputs : 0u)) *
			sizeof(float),
		&segment->memory_offset);
	if (status != STATUS_OK)
		return status;
	float *const scales =
		(void *)(builder->memory + segment->memory_offset);
	status = scales_read(builder, path, record, first, rows,
			     is_turned ? record->unit * TRANSFORM_SCALE : 1.0f,
			     scales);
	if (status == STATUS_OK && is_turned)
		status = signs_read(builder, signs_path,
				    &builder->request->container
					     ->records[record->sign_in]
					     .parts[FITQ2_PART_VALUES],
				    0, record->inputs, scales + rows);
	segment->kind = SNAPSHOT_BYTE_ROWS;
	segment->file_index = path;
	segment->file_offset = record->parts[FITQ2_PART_VALUES].byte_offset +
			       (uint64_t)first * record->inputs;
	segment->input_size = record->inputs;
	segment->is_turned = is_turned;
	return status;
}

/* Whether record can be the BF16 rows [first, first + rows) of the base: a table's, or those of a plain8 matrix whose
 * inputs alone are rotated. */
static bool byte_rows_fit(const struct fitq2_container *container,
			  const struct fitq2_record *record, uint32_t first,
			  uint32_t rows, uint32_t inputs)
{
	const bool has_signs = record->sign_in != FITQ2_NO_RECORD;
	return record->inputs == inputs && inputs % EXL3_TRANSFORM == 0 &&
	       first <= record->outputs && rows <= record->outputs - first &&
	       (record->kind == FITQ2_INT8ROW ?
			!has_signs :
			record->kind == FITQ2_PLAIN8 && record->rot_out == 1u &&
				record->rot_in == EXL3_TRANSFORM && has_signs &&
				container->records[record->sign_in].inputs ==
					inputs);
}

/* Whether record is the BF16 matrix itself, unquantized */
static bool plain_rows_fit(const struct fitq2_record *record, uint32_t first,
			   const struct pack_tensor *tensor)
{
	return record->kind == FITQ2_EXACT && record->dtype != NULL &&
	       strcmp(record->dtype, "BF16") == 0 && first == 0 &&
	       record->outputs == tensor->dimensions[0] &&
	       record->inputs == tensor->dimensions[1] &&
	       record->parts[FITQ2_PART_VALUES].byte_count ==
		       tensor->byte_count;
}

/* BF16 rows of the base from a record. */
MUST_CHECK static result_status rows_add(struct builder *builder,
					 const struct pack_tensor *tensor,
					 const char *name,
					 const struct fitq2_source *source)
{
	const struct fitq2_container *const container =
		builder->request->container;
	const struct fitq2_record *const record =
		fitq2_container_find(container, source->record);
	const uint32_t rows = tensor->dimensions[0],
		       inputs = tensor->dimensions[1],
		       first = source->first_output;
	const bool is_plain = record != NULL &&
			      plain_rows_fit(record, first, tensor);
	const bool is_bytes =
		record != NULL &&
		byte_rows_fit(container, record, first, rows, inputs);
	if (tensor->element_type != PACK_ELEMENT_BFLOAT16 || record == NULL ||
	    (!is_plain && !is_bytes &&
	     (first != 0 || rows != record->outputs ||
	      !record_fits(container, record, first, rows, inputs)))) {
		PROBLEM(builder->problem,
			"%s: %s the BF16 matrix %.*s of %u rows of %u",
			source->record,
			record == NULL ? "a record is missing, that of" :
					 "a record that is not",
			(int)tensor->name_byte_count, name, rows, inputs);
		return STATUS_UNSUPPORTED;
	}
	struct snapshot_segment segment = {
		.byte_count = tensor->byte_count,
		.file_offset = record->parts[FITQ2_PART_VALUES].byte_offset,
		.kind = SNAPSHOT_FILE_BYTES
	};
	uint32_t path = 0, signs_path = 0;
	result_status status = shard_path(builder, record, &path);
	segment.file_index = path;
	if (status == STATUS_OK && !is_plain &&
	    record->sign_in != FITQ2_NO_RECORD)
		status = shard_path(builder,
				    &container->records[record->sign_in],
				    &signs_path);
	if (status == STATUS_OK && !is_plain)
		status = is_bytes ? byte_rows_make(builder, record, path,
						   signs_path, first, rows,
						   &segment) :
				    rotated_rows_make(builder, record, path,
						      signs_path, &segment);
	if (status != STATUS_OK)
		return status;
	builder->tensors[builder->tensor_count++] = (struct overlay_tensor){
		.name = name,
		.name_byte_count = tensor->name_byte_count,
		.weight_format = WEIGHT_FORMAT_NONE,
		.outputs = rows,
		.inputs = inputs,
		.bits_per_weight = tensor->bits_per_weight,
		.byte_count = tensor->byte_count,
		.first_segment = builder->segment_count,
		.segment_count = 1u
	};
	builder->segments[builder->segment_count++] = segment;
	return STATUS_OK;
}

/* Whether enum fitq2_pack_rest leaves the tensor the base's own: its record's form would take no less room, or it is
 * bound to others. A record that is missing is for the add to refuse. */
static bool keeps_the_base(const struct builder *builder,
			   const struct pack_tensor *tensor,
			   const struct fitq2_source *source)
{
	const enum fitq2_pack_rest rest = builder->request->rest;
	if (rest == FITQ2_PACK_REST_WHOLE)
		return false;
	if (source->is_bound)
		return rest == FITQ2_PACK_REST_NARROWER_UNBOUND;
	const struct fitq2_record *const record = fitq2_container_find(
		builder->request->container, source->record);
	return tensor->weight_format == WEIGHT_FORMAT_NONE ||
	       (record != NULL && record->kind == FITQ2_PLAIN8);
}

/* An n-gram table's rows in blocks, as the record's: its shard holds the rings, then a scale a row. */
MUST_CHECK static result_status table_add(struct builder *builder,
					  const struct pack_tensor *tensor,
					  const char *name,
					  const struct fitq2_source *source)
{
	const struct fitq2_record *const record = fitq2_container_find(
		builder->request->container, source->record);
	const bool is_table = record != NULL &&
			      record->kind == FITQ2_PACKEDROW &&
			      record->inputs == FITQ2_TILE_VALUES &&
			      record->outputs != 0 && source->first_output == 0;
	if (!is_table || builder->table_count == SNAPSHOT_TABLES_MOST) {
		PROBLEM(builder->problem, "%s: %s the n-gram table %.*s",
			source->record,
			record == NULL ? "a record is missing, that of" :
					 "a record that is not",
			(int)tensor->name_byte_count, name);
		return STATUS_UNSUPPORTED;
	}
	const uint32_t value_bytes =
			       fitq2_code_shape(record->code)->tile_words *
			       (uint32_t)sizeof(uint32_t),
		       scale_bytes = (uint32_t)sizeof(uint16_t),
		       in_block =
			       PACK_BLOCK_BYTES / (value_bytes + scale_bytes),
		       blocks = (record->outputs - 1u) / in_block + 1u;
	uint32_t path = 0;
	const result_status status = shard_path(builder, record, &path);
	if (status != STATUS_OK)
		return status;
	struct overlay_tensor *const rows =
		&builder->tensors[builder->tensor_count++];
	*rows = (struct overlay_tensor){
		.name = name,
		.name_byte_count = tensor->name_byte_count,
		.weight_format = WEIGHT_FORMAT_NONE,
		.outputs = blocks,
		.inputs = PACK_BLOCK_BYTES,
		.bits_per_weight = stored_width_of(record),
		.byte_count = (uint64_t)blocks * PACK_BLOCK_BYTES,
		.first_segment = builder->segment_count,
		.segment_count = 1u
	};
	memcpy(&rows->row_unit_bits, &record->unit, sizeof(record->unit));
	builder->segments[builder->segment_count++] =
		(struct snapshot_segment){ .byte_count = rows->byte_count,
					   .file_index = builder->table_count,
					   .kind = SNAPSHOT_TABLE_ROWS };
	builder->tables[builder->table_count++] = (struct snapshot_table){
		.row_count = record->outputs,
		.values_offset = record->parts[FITQ2_PART_VALUES].byte_offset,
		.scales_offset = record->parts[FITQ2_PART_SCALES].byte_offset,
		.values_file = path,
		.scales_file = path,
		.value_bytes = value_bytes,
		.scale_bytes = scale_bytes
	};
	builder->table_code = record->code;
	return STATUS_OK;
}

/* Every matrix of the base that place gives a record, that no unit of the original's holds and that keeps_the_base does
 * not leave. */
MUST_CHECK static result_status matrices_add(struct builder *builder)
{
	const struct fitq2_pack_request *const request = builder->request;
	const char *const names = pack_name_bytes_of(request->base);
	const uint32_t count = pack_header_of(request->base)->tensor_count;
	result_status status = STATUS_OK;
	for (uint32_t index = 0; status == STATUS_OK && index < count;
	     index++) {
		const struct pack_tensor *const tensor =
			&pack_tensors_of(request->base)[index];
		const char *const name = names + tensor->name_byte_offset;
		const uint32_t unit =
			pack_extents_of(request->base)[tensor->extent_index]
				.unit_index;
		const bool is_on_demand =
			pack_units_of(request->base)[unit].unit_kind ==
			PLACEMENT_UNIT_ON_DEMAND;
		const bool is_table =
			tensor->weight_format == WEIGHT_FORMAT_NONE &&
			tensor->element_type == PACK_ELEMENT_UINT8;
		struct fitq2_source source = { .sign_group = FITQ2_OWN_SIGNS };
		if ((request->unit_is_original != NULL &&
		     request->unit_is_original[unit]) ||
		    !request->model->place(name, tensor->name_byte_count,
					   &source) ||
		    (!is_on_demand && !is_table &&
		     keeps_the_base(builder, tensor, &source)))
			continue;
		status = is_table ? table_add(builder, tensor, name, &source) :
			 tensor->weight_format == WEIGHT_FORMAT_NONE ?
				    rows_add(builder, tensor, name, &source) :
				    matrix_add(builder, name,
					       tensor->name_byte_count,
					       tensor->dimensions, &source);
		if (status != STATUS_OK)
			break;
		struct fitq2_pack_share *const share =
			is_table     ? &builder->tables_share :
			is_on_demand ? &builder->on_demand :
				       &builder->rest;
		share->matrix_count++;
		share->byte_count +=
			builder->tensors[builder->tensor_count - 1u].byte_count;
	}
	return status;
}

/* The shards are the files the container read the headers of. */
static bool shards_hold(const struct builder *builder,
			const struct snapshot_pack *pack, uint32_t base_files)
{
	const struct fitq2_container *const container =
		builder->request->container;
	for (uint32_t shard = 0; shard < container->shard_count; shard++) {
		const uint32_t path = builder->path_of_shard[shard];
		if (path != NO_PATH &&
		    pack->folder.files[base_files + path].byte_count !=
			    container->shards[shard].byte_count) {
			PROBLEM(builder->problem,
				"%s changed since the manifest was read",
				builder->paths[path]);
			return false;
		}
	}
	return true;
}

result_status fitq2_pack_build(const struct fitq2_pack_request *request,
			       struct snapshot_pack **pack_out,
			       struct fitq2_pack_summary *summary_out,
			       char problem[SNAPSHOT_PROBLEM_BYTES])
{
	if (request == NULL || request->base == NULL ||
	    request->base_bytes == NULL || request->container == NULL ||
	    request->folder == NULL || request->model == NULL ||
	    pack_out == NULL || summary_out == NULL || problem == NULL)
		return STATUS_INVALID_ARGUMENT;
	struct builder builder = { .request = request, .problem = problem };
	const size_t tensor_count = pack_header_of(request->base)->tensor_count;
	const uint32_t shard_count = request->container->shard_count;
	const uint32_t base_files = request->base_bytes->folder.file_count;
	struct snapshot_pack *pack = NULL;
	builder.tensors = calloc(tensor_count, sizeof(*builder.tensors));
	builder.segments = calloc(tensor_count * SEGMENTS_PER_MATRIX,
				  sizeof(*builder.segments));
	builder.paths = (const char **)calloc((size_t)shard_count + 1u,
					      sizeof(*builder.paths));
	builder.path_of_shard = calloc((size_t)shard_count + 1u,
				       sizeof(*builder.path_of_shard));
	result_status status = FAULT_POINT(fitq2_pack_memory) ||
					       builder.tensors == NULL ||
					       builder.segments == NULL ||
					       builder.paths == NULL ||
					       builder.path_of_shard == NULL ?
				       STATUS_OUT_OF_MEMORY :
				       STATUS_OK;
	for (uint32_t shard = 0; status == STATUS_OK && shard < shard_count;
	     shard++)
		builder.path_of_shard[shard] = NO_PATH;
	if (status == STATUS_OK)
		status = matrices_add(&builder);
	if (status == STATUS_OK && builder.tensor_count == 0) {
		PROBLEM(problem, "no matrix of the model comes from %s",
			request->folder);
		status = STATUS_UNSUPPORTED;
	}
	if (status == STATUS_OK) {
		const struct overlay_request overlay = {
			.base = request->base,
			.base_bytes = request->base_bytes,
			.paths = builder.paths,
			.path_count = builder.path_count,
			.tensors = builder.tensors,
			.tensor_count = builder.tensor_count,
			.segments = builder.segments,
			.segment_count = builder.segment_count,
			.tables = builder.tables,
			.table_count = builder.table_count,
			.memory = builder.memory,
			.memory_byte_count = builder.memory_byte_count
		};
		status = overlay_pack_build(&overlay, &pack, problem);
	}
	if (status == STATUS_OK && !shards_hold(&builder, pack, base_files)) {
		snapshot_pack_free(pack);
		status = STATUS_INPUT_OUTPUT_ERROR;
	}
	if (status == STATUS_OK) {
		*pack_out = pack;
		*summary_out = (struct fitq2_pack_summary){
			.on_demand = builder.on_demand,
			.tables = builder.tables_share,
			.table_code = builder.table_code,
			.rest = builder.rest,
			.base_file_count = base_files
		};
	}
	for (uint32_t path = 0; path < builder.path_count; path++)
		free((void *)(uintptr_t)builder.paths[path]);
	free((void *)builder.paths);
	free(builder.path_of_shard);
	free(builder.memory);
	free(builder.segments);
	free(builder.tensors);
	return status;
}
