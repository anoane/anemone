/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* snapshot_pack.c: contract in snapshot_pack.h; the layout is tools/convert/make_pack.py's lay_out. */
#include "snapshot_pack.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/checked_size.h"
#include "common/hooks.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/formats/weights/weight_format_seam.h"

#define WEIGHT_SUFFIX ".weight"
#define SCALE_SUFFIX ".scale"
#define ROWS_SUFFIX ".rows"
#define E2M1_BITS 4u
#define E4M3_BITS 8u
#define E2M1_CODES_PER_BYTE 2u
#define INPUTS_PER_SCALE 32u
#define OUTPUTS_PER_E4M3_SCALE 32u
#define NO_PARTNER UINT32_MAX
#define SEGMENTS_PER_TENSOR 2u /* codes and scales */
#define DERIVED_UNITS 2u /* the front end's and the constants' */
#define PROBLEM(problem, ...) \
	(void)snprintf(problem, SNAPSHOT_PROBLEM_BYTES, __VA_ARGS__)

/* A stored tensor with its place, and as a quantized weight with its scales. */
struct entry {
	const struct safetensors_tensor *tensor, *scales;
	struct snapshot_place place;
	enum weight_format_code format;
};
/* A tensor record whose name still lies where it came from. */
struct named_tensor {
	struct pack_tensor record;
	const char *name;
	const char *suffix; /* behind the name, or NULL */
};
struct builder {
	const struct snapshot_request *request;
	struct snapshot_pack *pack;
	char *problem;
	struct entry *entries;
	struct named_tensor *tensors;
	struct pack_extent *extents;
	struct pack_unit_record *units;
	uint32_t *table_units;
	uint32_t entry_count, tensor_count, unit_count, unit_capacity;
	uint64_t extent_bytes; /* of all so far, before the tables' size is known */
	uint64_t derived_first; /* the first derived unit's place among them */
	uint64_t name_bytes;
};

static bool name_ends(const struct safetensors_tensor *tensor,
		      const char *suffix, uint32_t *stem_out)
{
	const uint32_t length = (uint32_t)strlen(suffix);
	if (tensor->name_byte_count <= length ||
	    memcmp(tensor->name + tensor->name_byte_count - length, suffix,
		   length) != 0)
		return false;
	*stem_out = tensor->name_byte_count - length;
	return true;
}

/* What a quantized weight is stored as; NONE for a plain tensor (make_pack.py's rule: float8 codes, or bytes under
 * a weight's name, which hold two 4-bit codes each). */
static enum weight_format_code
quantized_format(const struct safetensors_tensor *tensor)
{
	uint32_t stem = 0;
	return tensor->element_type == PACK_ELEMENT_FLOAT8_E4M3 ?
		       WEIGHT_FORMAT_E4M3_SCALED :
	       tensor->element_type == PACK_ELEMENT_INT8 &&
			       name_ends(tensor, WEIGHT_SUFFIX, &stem) ?
		       WEIGHT_FORMAT_E2M1_SCALED :
		       WEIGHT_FORMAT_NONE;
}

static struct matrix_shape_record
matrix_shape(const struct safetensors_tensor *tensor,
	     enum weight_format_code format)
{
	const bool is_packed = format == WEIGHT_FORMAT_E2M1_SCALED;
	const uint64_t inputs = (uint64_t)tensor->dimensions[1] *
				(is_packed ? E2M1_CODES_PER_BYTE : 1u);
	return (struct matrix_shape_record){
		.output_size = tensor->dimensions[0],
		.input_size = inputs > UINT32_MAX ? 0 : (uint32_t)inputs,
		.bits_per_weight = is_packed ? E2M1_BITS : E4M3_BITS
	};
}

MUST_CHECK static result_status refused(struct builder *builder,
					const struct safetensors_tensor *tensor,
					const char *rule)
{
	PROBLEM(builder->problem, "tensor %.*s of %s: %s",
		(int)tensor->name_byte_count, tensor->name,
		builder->pack->folder.files[tensor->file_index].path, rule);
	return STATUS_CORRUPT_PACK;
}

/* The table of a layer the request names, or NULL. */
static struct snapshot_table *table_of(struct builder *builder, uint32_t layer)
{
	const struct snapshot_request *const request = builder->request;
	for (uint32_t table = 0; table < request->table_count; table++)
		if (request->table_layers[table] == layer)
			return &builder->pack->tables[table];
	return NULL;
}

/* One half of a table: its values or its scales. */
MUST_CHECK static result_status
table_take(struct builder *builder, const struct safetensors_tensor *tensor,
	   struct snapshot_place place)
{
	struct snapshot_table *const table = table_of(builder, place.block);
	const bool is_values = place.role == SNAPSHOT_TABLE_VALUES;
	if (table == NULL)
		return refused(builder, tensor,
			       "no setting of the model names its table");
	if (tensor->element_type != (is_values ? PACK_ELEMENT_FLOAT8_E4M3 :
						 PACK_ELEMENT_FLOAT8_E8M0) ||
	    tensor->dimension_count != 1u + 1u || tensor->byte_count == 0 ||
	    (table->row_count != 0 &&
	     table->row_count != tensor->dimensions[0]))
		return refused(builder, tensor,
			       "no half of an n-gram table of one size");
	table->row_count = tensor->dimensions[0];
	if (is_values) {
		table->values_file = tensor->file_index;
		table->values_offset = tensor->byte_offset;
		table->value_bytes = tensor->dimensions[1];
	} else {
		table->scales_file = tensor->file_index;
		table->scales_offset = tensor->byte_offset;
		table->scale_bytes = tensor->dimensions[1];
	}
	return STATUS_OK;
}

/* A quantized weight with its scales, both in the shapes a checkpoint stores for a size the format has. */
MUST_CHECK static result_status matrix_take(struct builder *builder,
					    struct entry *entry)
{
	const struct safetensors_tensor *const codes = entry->tensor;
	uint32_t stem = 0;
	uint64_t stored = 0;
	const struct weight_format_operations *const operations =
		weight_format_operations_of(entry->format);
	if (!name_ends(codes, WEIGHT_SUFFIX, &stem) ||
	    codes->dimension_count != 1u + 1u || operations == NULL)
		return refused(builder, codes,
			       "a quantized weight is a matrix named .weight");
	const struct matrix_shape_record shape =
		matrix_shape(codes, entry->format);
	const struct safetensors_tensor *const scales = safetensors_find(
		&builder->pack->folder, codes->name, stem, SCALE_SUFFIX);
	if (operations->stored_byte_count(&shape, &stored) != STATUS_OK)
		return refused(builder, codes,
			       "its format stores no matrix of its size");
	const uint32_t scale_rows =
		entry->format == WEIGHT_FORMAT_E2M1_SCALED ?
			shape.output_size :
			(uint32_t)(((uint64_t)shape.output_size +
				    OUTPUTS_PER_E4M3_SCALE - 1u) /
				   OUTPUTS_PER_E4M3_SCALE);
	if (scales == NULL ||
	    scales->element_type != PACK_ELEMENT_FLOAT8_E8M0 ||
	    scales->dimension_count != 1u + 1u ||
	    scales->dimensions[0] != scale_rows ||
	    scales->dimensions[1] != shape.input_size / INPUTS_PER_SCALE)
		return refused(builder, codes,
			       "its scales are missing or of another shape");
	entry->scales = scales;
	return STATUS_OK;
}

static int entry_order(const void *first, const void *second)
{
	const struct entry *const a = first, *const b = second;
	const uint32_t keys[][1u + 1u] = {
		{ a->place.group, b->place.group },
		{ a->place.block, b->place.block },
		{ (uint32_t)a->place.role, (uint32_t)b->place.role },
		{ a->place.expert, b->place.expert },
	};
	for (size_t key = 0; key < sizeof(keys) / sizeof(keys[0]); key++)
		if (keys[key][0] != keys[key][1])
			return keys[key][0] < keys[key][1] ? -1 : 1;
	return (a->tensor > b->tensor) - (a->tensor < b->tensor);
}

/* Every stored tensor under its place; the folder's order is the names'. */
MUST_CHECK static result_status entries_collect(struct builder *builder)
{
	const struct safetensors_folder *const folder = &builder->pack->folder;
	for (uint32_t index = 0; index < folder->tensor_count; index++) {
		const struct safetensors_tensor *const tensor =
			&folder->tensors[index];
		const struct snapshot_place place =
			builder->request->model->place(tensor->name,
						       tensor->name_byte_count);
		struct entry entry = { .tensor = tensor,
				       .place = place,
				       .format = quantized_format(tensor) };
		uint32_t stem = 0;
		result_status status = STATUS_OK;
		if (place.role == SNAPSHOT_NO_ROLE ||
		    ((place.role == SNAPSHOT_STAGE ||
		      place.role == SNAPSHOT_EXPERT) &&
		     place.group >= builder->request->model->group_count))
			return refused(builder, tensor,
				       "no rule of the model takes its name");
		if (place.role == SNAPSHOT_TABLE_VALUES ||
		    place.role == SNAPSHOT_TABLE_SCALES) {
			status = table_take(builder, tensor, place);
			if (status != STATUS_OK)
				return status;
			continue;
		}
		if (tensor->element_type == PACK_ELEMENT_FLOAT8_E8M0) {
			const struct safetensors_tensor *const weight =
				name_ends(tensor, SCALE_SUFFIX, &stem) ?
					safetensors_find(folder, tensor->name,
							 stem, WEIGHT_SUFFIX) :
					NULL;
			if (weight == NULL ||
			    quantized_format(weight) == WEIGHT_FORMAT_NONE)
				return refused(builder, tensor,
					       "scales that no weight takes");
			continue;
		}
		if (entry.format != WEIGHT_FORMAT_NONE)
			status = matrix_take(builder, &entry);
		if (status != STATUS_OK)
			return status;
		builder->entries[builder->entry_count++] = entry;
	}
	if (builder->entry_count != 0)
		qsort(builder->entries, builder->entry_count,
		      sizeof(*builder->entries), entry_order);
	for (uint32_t table = 0; table < builder->request->table_count;
	     table++) {
		const struct snapshot_table *const stored =
			&builder->pack->tables[table];
		if (stored->value_bytes == 0 || stored->scale_bytes == 0 ||
		    (uint64_t)stored->value_bytes + stored->scale_bytes >
			    PACK_BLOCK_BYTES) {
			PROBLEM(builder->problem,
				"the n-gram table of layer %" PRIu32
				" is missing or is no table of rows",
				builder->request->table_layers[table]);
			return STATUS_CORRUPT_PACK;
		}
	}
	return STATUS_OK;
}

/* Grows nothing: the capacity counts a unit for every entry and the ones behind the model's. */
static void unit_begin(struct builder *builder,
		       enum placement_unit_kind unit_kind, uint32_t layer_index)
{
	builder->units[builder->unit_count] =
		(struct pack_unit_record){ .unit_kind = unit_kind,
					   .layer_index = layer_index };
	builder->extents[builder->unit_count] =
		(struct pack_extent){ .byte_offset = builder->extent_bytes,
				      .unit_index = builder->unit_count };
	builder->unit_count++;
}

/* The place of a tensor of byte_count bytes in the unit begun last: aligned, behind what it holds. */
static uint64_t tensor_place(struct builder *builder, uint64_t byte_count)
{
	struct pack_extent *const extent =
		&builder->extents[builder->unit_count - 1u];
	const uint64_t at = size_round_up(extent->byte_count,
					  WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES);
	extent->byte_count = at + byte_count;
	return at;
}

static void unit_end(struct builder *builder)
{
	struct pack_extent *const extent =
		&builder->extents[builder->unit_count - 1u];
	extent->byte_count =
		size_round_up(extent->byte_count, PACK_BLOCK_BYTES);
	builder->extent_bytes += extent->byte_count;
}

static struct pack_tensor *tensor_add(struct builder *builder, const char *name,
				      uint32_t name_bytes, const char *suffix,
				      uint64_t place, uint64_t byte_count)
{
	struct named_tensor *const tensor =
		&builder->tensors[builder->tensor_count++];
	const uint32_t suffix_bytes = suffix == NULL ? 0 :
						       (uint32_t)strlen(suffix);
	*tensor = (struct named_tensor){
		.record = { .byte_offset_in_extent = place,
			    .byte_count = byte_count,
			    .extent_index = builder->unit_count - 1u,
			    .name_byte_count = name_bytes + suffix_bytes },
		.name = name,
		.suffix = suffix
	};
	builder->name_bytes += name_bytes + suffix_bytes;
	return &tensor->record;
}

/* At a place in the unit begun last; its offset counts from the first extent until the tables' size is known. */
static void segment_add(struct builder *builder,
			struct snapshot_segment segment)
{
	if (segment.byte_count == 0)
		return;
	segment.extent_index = builder->unit_count - 1u;
	segment.byte_offset +=
		builder->extents[segment.extent_index].byte_offset;
	builder->pack->segments[builder->pack->segment_count++] = segment;
}

static void entry_lay_out(struct builder *builder, const struct entry *entry)
{
	const struct safetensors_tensor *const tensor = entry->tensor;
	if (entry->format == WEIGHT_FORMAT_NONE) {
		const uint64_t place =
			tensor_place(builder, tensor->byte_count);
		struct pack_tensor *const record = tensor_add(
			builder, tensor->name, tensor->name_byte_count, NULL,
			place, tensor->byte_count);
		record->element_type = tensor->element_type;
		record->dimension_count = tensor->dimension_count;
		memcpy(record->dimensions, tensor->dimensions,
		       sizeof(record->dimensions));
		segment_add(builder, (struct snapshot_segment){
					     .byte_offset = place,
					     .byte_count = tensor->byte_count,
					     .file_offset = tensor->byte_offset,
					     .file_index = tensor->file_index,
					     .kind = SNAPSHOT_FILE_BYTES });
		return;
	}
	const struct matrix_shape_record shape =
		matrix_shape(tensor, entry->format);
	const bool is_packed = entry->format == WEIGHT_FORMAT_E2M1_SCALED;
	const uint64_t byte_count =
		tensor->byte_count + entry->scales->byte_count;
	const uint64_t place = tensor_place(builder, byte_count);
	struct pack_tensor *const record = tensor_add(builder, tensor->name,
						      tensor->name_byte_count,
						      NULL, place, byte_count);
	record->element_type = PACK_ELEMENT_UINT8;
	record->dimension_count = 1u + 1u;
	record->dimensions[0] = shape.output_size;
	record->dimensions[1] = shape.input_size;
	record->weight_format = entry->format;
	record->bits_per_weight = shape.bits_per_weight;
	builder->pack->matrix_count++;
	segment_add(builder, (struct snapshot_segment){
				     .byte_offset = place,
				     .byte_count = tensor->byte_count,
				     .file_offset = tensor->byte_offset,
				     .file_index = tensor->file_index,
				     .input_size = shape.input_size,
				     .kind = is_packed ? SNAPSHOT_E2M1_CODES :
							 SNAPSHOT_E4M3_CODES });
	segment_add(builder,
		    (struct snapshot_segment){
			    .byte_offset = place + tensor->byte_count,
			    .byte_count = entry->scales->byte_count,
			    .file_offset = entry->scales->byte_offset,
			    .file_index = entry->scales->file_index,
			    .input_size = shape.input_size,
			    .kind = is_packed ? SNAPSHOT_E2M1_SCALES :
						SNAPSHOT_FILE_SCALES });
}

/* The model's units, from the sorted entries. */
MUST_CHECK static result_status units_lay_out(struct builder *builder)
{
	const struct snapshot_model *const model = builder->request->model;
	struct snapshot_place last = { .role = SNAPSHOT_NO_ROLE };
	uint32_t experts_of_first = 0, experts = 0;
	for (uint32_t index = 0; index <= builder->entry_count; index++) {
		const bool is_end = index == builder->entry_count;
		const struct entry *const entry =
			is_end ? NULL : &builder->entries[index];
		const struct snapshot_place place =
			is_end ?
				(struct snapshot_place){
					.role = SNAPSHOT_STAGE,
					.group = model->group_count
				} :
				entry->place;
		const bool is_new_group = last.role == SNAPSHOT_NO_ROLE ||
					  place.group != last.group;
		const bool is_new_block = is_new_group ||
					  place.block != last.block;
		const bool is_new_unit = is_end || is_new_block ||
					 place.role != last.role ||
					 place.expert != last.expert;
		if (is_new_unit) {
			const char *flaw = NULL;
			if (is_new_block && last.role != SNAPSHOT_NO_ROLE) {
				if (last.block != 0 &&
				    experts != experts_of_first)
					flaw = "its group's blocks hold different numbers of experts";
				experts_of_first = last.block == 0 ?
							   experts :
							   experts_of_first;
				experts = 0;
			}
			const uint32_t wanted_group =
				last.role == SNAPSHOT_NO_ROLE ? 0 :
				is_new_group ? last.group + 1u :
					       last.group;
			const uint32_t wanted_block =
				is_new_group ? 0 :
				is_new_block ? last.block + 1u :
					       last.block;
			if (place.group != wanted_group ||
			    place.block != wanted_block)
				flaw = "a group or a block before it is missing";
			else if (is_new_block && place.role != SNAPSHOT_STAGE)
				flaw = "its block holds experts only";
			else if (place.role == SNAPSHOT_EXPERT &&
				 place.expert != experts++)
				flaw = "an expert before it is missing";
			if (flaw != NULL && is_end) {
				PROBLEM(builder->problem,
					"behind the last tensor: %s", flaw);
				return STATUS_CORRUPT_PACK;
			}
			if (flaw != NULL)
				return refused(builder, entry->tensor, flaw);
			if (last.role != SNAPSHOT_NO_ROLE) {
				if (builder->extents[builder->unit_count - 1u]
					    .byte_count == 0)
					return refused(
						builder,
						builder->entries[index - 1u]
							.tensor,
						"its unit holds no bytes");
				unit_end(builder);
			}
			if (is_end)
				break;
			unit_begin(builder,
				   place.role == SNAPSHOT_STAGE ?
					   PLACEMENT_UNIT_STAGE :
					   PLACEMENT_UNIT_ON_DEMAND,
				   place.group == model->layer_group ?
					   place.block :
					   PACK_NO_LAYER);
			last = place;
		}
		entry_lay_out(builder, entry);
	}
	return STATUS_OK;
}

static void derived_lay_out(struct builder *builder,
			    const struct snapshot_derived *derived)
{
	const uint64_t place = tensor_place(builder, derived->byte_count);
	struct pack_tensor *const record = tensor_add(
		builder, derived->name, (uint32_t)strlen(derived->name), NULL,
		place, derived->byte_count);
	record->element_type = derived->element_type;
	record->dimension_count = derived->dimension_count;
	memcpy(record->dimensions, derived->dimensions,
	       sizeof(record->dimensions));
}

static int derived_order(const void *first, const void *second)
{
	return strcmp((*(const struct snapshot_derived *const *)first)->name,
		      (*(const struct snapshot_derived *const *)second)->name);
}

/* The host's units behind the model's: the front end's tables, each n-gram table, the constants of their hashing. */
MUST_CHECK static result_status
host_units_lay_out(struct builder *builder,
		   const struct snapshot_derived **constants)
{
	const struct snapshot_request *const request = builder->request;
	struct snapshot_pack *const pack = builder->pack;
	if (request->front_end.name != NULL) {
		unit_begin(builder, PLACEMENT_UNIT_HOST_ONLY, PACK_NO_LAYER);
		derived_lay_out(builder, &request->front_end);
		unit_end(builder);
	}
	for (uint32_t table = 0; table < request->table_count; table++) {
		const struct snapshot_table *const rows = &pack->tables[table];
		const uint32_t rows_per_block =
			PACK_BLOCK_BYTES /
			(rows->value_bytes + rows->scale_bytes);
		const uint64_t blocks =
			(rows->row_count + rows_per_block - 1u) /
			rows_per_block;
		const struct safetensors_tensor *values = NULL;
		for (uint32_t index = 0;
		     values == NULL && index < pack->folder.tensor_count;
		     index++) {
			const struct safetensors_tensor *const tensor =
				&pack->folder.tensors[index];
			if (tensor->file_index == rows->values_file &&
			    tensor->byte_offset == rows->values_offset)
				values = tensor;
		}
		uint32_t stem = 0;
		if (values == NULL || !name_ends(values, WEIGHT_SUFFIX, &stem))
			return STATUS_CORRUPT_PACK;
		builder->table_units[table] = builder->unit_count;
		unit_begin(builder, PLACEMENT_UNIT_HOST_ONLY,
			   request->table_layers[table]);
		const uint64_t byte_count = blocks * PACK_BLOCK_BYTES;
		const uint64_t place = tensor_place(builder, byte_count);
		struct pack_tensor *const record =
			tensor_add(builder, values->name, stem, ROWS_SUFFIX,
				   place, byte_count);
		record->element_type = PACK_ELEMENT_UINT8;
		record->dimension_count = 1u + 1u;
		record->dimensions[0] = (uint32_t)blocks;
		record->dimensions[1] = PACK_BLOCK_BYTES;
		segment_add(builder, (struct snapshot_segment){
					     .byte_offset = place,
					     .byte_count = byte_count,
					     .file_index = table,
					     .kind = SNAPSHOT_TABLE_ROWS });
		unit_end(builder);
	}
	if (request->constant_count != 0) {
		unit_begin(builder, PLACEMENT_UNIT_HOST_ONLY, PACK_NO_LAYER);
		for (uint32_t index = 0; index <= request->constant_count;
		     index++)
			derived_lay_out(builder, constants[index]);
		unit_end(builder);
	}
	return STATUS_OK;
}

static int named_order(const void *first, const void *second)
{
	const struct named_tensor *const a = first, *const b = second;
	const uint32_t shorter = a->record.name_byte_count <
						 b->record.name_byte_count ?
					 a->record.name_byte_count :
					 b->record.name_byte_count;
	const uint32_t a_stem =
		a->record.name_byte_count -
		(a->suffix == NULL ? 0 : (uint32_t)strlen(a->suffix));
	const uint32_t b_stem =
		b->record.name_byte_count -
		(b->suffix == NULL ? 0 : (uint32_t)strlen(b->suffix));
	for (uint32_t byte = 0; byte < shorter; byte++) {
		const int one =
			(unsigned char)(byte < a_stem ?
						a->name[byte] :
						a->suffix[byte - a_stem]);
		const int other =
			(unsigned char)(byte < b_stem ?
						b->name[byte] :
						b->suffix[byte - b_stem]);
		if (one != other)
			return one - other;
	}
	return (a->record.name_byte_count > b->record.name_byte_count) -
	       (a->record.name_byte_count < b->record.name_byte_count);
}

/* The derived extents' bytes behind the head in pack->memory, each with its segment and its digest. */
MUST_CHECK static result_status
derived_fill(struct builder *builder, uint32_t unit_index, uint64_t *memory_at,
	     const struct snapshot_derived *const *derived, uint32_t count)
{
	struct snapshot_pack *const pack = builder->pack;
	struct pack_extent *const extent = &builder->extents[unit_index];
	unsigned char *const bytes = pack->memory + *memory_at;
	uint64_t at = 0;
	for (uint32_t index = 0; index < count; index++) {
		at = size_round_up(at, WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES);
		memcpy(bytes + at, derived[index]->bytes,
		       (size_t)derived[index]->byte_count);
		at += derived[index]->byte_count;
	}
	pack->segments[pack->segment_count++] =
		(struct snapshot_segment){ .byte_offset = extent->byte_offset,
					   .byte_count = extent->byte_count,
					   .file_offset = *memory_at,
					   .kind = SNAPSHOT_MEMORY_BYTES,
					   .extent_index = unit_index };
	*memory_at += extent->byte_count;
	return pack_digest_of_host_bytes(bytes, extent->byte_count,
					 &extent->digest);
}

static int segment_order(const void *first, const void *second)
{
	const uint64_t
		a = ((const struct snapshot_segment *)first)->byte_offset,
		b = ((const struct snapshot_segment *)second)->byte_offset;
	return (a > b) - (a < b);
}

/* Block 0 and the tables, the derived extents, and every offset now that the tables' size is known. */
MUST_CHECK static result_status
pack_finish(struct builder *builder, const struct snapshot_derived **constants)
{
	const struct snapshot_request *const request = builder->request;
	struct snapshot_pack *const pack = builder->pack;
	const uint64_t record_bytes =
		(uint64_t)builder->unit_count *
			(PACK_EXTENT_RECORD_BYTES + PACK_UNIT_RECORD_BYTES) +
		(uint64_t)builder->tensor_count * PACK_TENSOR_RECORD_BYTES;
	const uint64_t tables_bytes = size_round_up(
		record_bytes + builder->name_bytes, PACK_BLOCK_BYTES);
	const uint64_t head_bytes = PACK_BLOCK_BYTES + tables_bytes;
	uint64_t memory_bytes = head_bytes, memory_at = head_bytes;
	uint32_t front_end_unit = 0;
	result_status status = STATUS_OK;
	if (builder->name_bytes > UINT32_MAX ||
	    tables_bytes > PACK_MAXIMUM_TABLES_BYTES) {
		PROBLEM(builder->problem,
			"the tables of its pack would be above their limit");
		return STATUS_UNSUPPORTED;
	}
	for (uint32_t unit = 0; unit < builder->unit_count; unit++) {
		const bool is_derived = builder->units[unit].unit_kind ==
						PLACEMENT_UNIT_HOST_ONLY &&
					builder->units[unit].layer_index ==
						PACK_NO_LAYER;
		builder->extents[unit].byte_offset += head_bytes;
		if (is_derived) {
			memory_bytes += builder->extents[unit].byte_count;
			front_end_unit = front_end_unit == 0 ? unit :
							       front_end_unit;
		}
	}
	for (uint32_t segment = 0; segment < pack->segment_count; segment++)
		pack->segments[segment].byte_offset += head_bytes;
	pack->byte_count = head_bytes + builder->extent_bytes;
	pack->memory =
		FAULT_POINT(snapshot_memory) ?
			NULL :
			aligned_alloc(PACK_BLOCK_BYTES, (size_t)memory_bytes);
	if (pack->memory == NULL)
		return STATUS_OUT_OF_MEMORY;
	pack->memory_byte_count = memory_bytes;
	memset(pack->memory, 0, (size_t)memory_bytes);
	pack->segments[pack->segment_count++] =
		(struct snapshot_segment){ .byte_count = head_bytes,
					   .kind = SNAPSHOT_MEMORY_BYTES,
					   .extent_index = UINT32_MAX };
	if (request->front_end.name != NULL) {
		const struct snapshot_derived *const front_end =
			&request->front_end;
		status = derived_fill(builder, front_end_unit, &memory_at,
				      &front_end, 1u);
	}
	if (status == STATUS_OK && request->constant_count != 0)
		status = derived_fill(builder, builder->unit_count - 1u,
				      &memory_at, constants,
				      request->constant_count + 1u);
	if (status != STATUS_OK)
		return status;
	qsort(pack->segments, pack->segment_count, sizeof(*pack->segments),
	      segment_order);
	/* the tables */
	unsigned char *at = pack->memory + PACK_BLOCK_BYTES;
	const size_t extent_bytes =
		(size_t)builder->unit_count * sizeof(*builder->extents);
	const size_t unit_bytes =
		(size_t)builder->unit_count * sizeof(*builder->units);
	memcpy(at, builder->extents, extent_bytes);
	at += extent_bytes;
	memcpy(at, builder->units, unit_bytes);
	at += unit_bytes;
	qsort(builder->tensors, builder->tensor_count,
	      sizeof(*builder->tensors), named_order);
	char *const names =
		(char *)at + (size_t)builder->tensor_count *
				     sizeof(builder->tensors->record);
	uint32_t name_at = 0;
	for (uint32_t index = 0; index < builder->tensor_count; index++) {
		struct named_tensor *const tensor = &builder->tensors[index];
		const uint32_t suffix_bytes =
			tensor->suffix == NULL ?
				0 :
				(uint32_t)strlen(tensor->suffix);
		const uint32_t stem_bytes =
			tensor->record.name_byte_count - suffix_bytes;
		tensor->record.name_byte_offset = name_at;
		memcpy(at, &tensor->record, sizeof(tensor->record));
		at += sizeof(tensor->record);
		memcpy(names + name_at, tensor->name, stem_bytes);
		if (suffix_bytes != 0)
			memcpy(names + name_at + stem_bytes, tensor->suffix,
			       suffix_bytes);
		name_at += tensor->record.name_byte_count;
	}
	struct pack_header header = { .format_version = PACK_FORMAT_VERSION,
				      .block_byte_count = PACK_BLOCK_BYTES,
				      .file_byte_count = pack->byte_count,
				      .tables_byte_count = tables_bytes,
				      .extent_count = builder->unit_count,
				      .unit_count = builder->unit_count,
				      .tensor_count = builder->tensor_count,
				      .name_byte_count =
					      (uint32_t)builder->name_bytes };
	memcpy(header.magic, PACK_MAGIC, sizeof(header.magic));
	memcpy(header.model_name, request->model->pack_name,
	       strlen(request->model->pack_name));
	status = pack_digest_of_host_bytes(pack->memory + PACK_BLOCK_BYTES,
					   tables_bytes, &header.tables_digest);
	memcpy(pack->memory, &header, sizeof(header));
	if (status == STATUS_OK)
		status = pack_digest_of_host_bytes(
			pack->memory, PACK_BLOCK_BYTES, &header.header_digest);
	memcpy(pack->memory, &header, sizeof(header));
	return status;
}

static void builder_free(struct builder *builder)
{
	free(builder->entries);
	free(builder->tensors);
	free(builder->extents);
	free(builder->units);
	free(builder->table_units);
}

MUST_CHECK static result_status builder_open(struct builder *builder)
{
	const struct snapshot_request *const request = builder->request;
	const size_t tensor_capacity =
		(size_t)builder->pack->folder.tensor_count +
		request->table_count + request->constant_count + DERIVED_UNITS;
	const size_t unit_capacity = tensor_capacity;
	builder->entries = calloc(tensor_capacity, sizeof(*builder->entries));
	builder->tensors = calloc(tensor_capacity, sizeof(*builder->tensors));
	builder->extents = calloc(unit_capacity, sizeof(*builder->extents));
	builder->units = calloc(unit_capacity, sizeof(*builder->units));
	builder->table_units = calloc((size_t)request->table_count + 1u,
				      sizeof(*builder->table_units));
	builder->pack->segments = calloc(tensor_capacity * SEGMENTS_PER_TENSOR +
						 DERIVED_UNITS + 1u,
					 sizeof(*builder->pack->segments));
	return FAULT_POINT(snapshot_memory) || builder->entries == NULL ||
			       builder->tensors == NULL ||
			       builder->extents == NULL ||
			       builder->units == NULL ||
			       builder->table_units == NULL ||
			       builder->pack->segments == NULL ?
		       STATUS_OUT_OF_MEMORY :
		       STATUS_OK;
}

result_status snapshot_pack_build(struct safetensors_folder *folder,
				  const struct snapshot_request *request,
				  struct snapshot_pack **pack_out,
				  char problem[SNAPSHOT_PROBLEM_BYTES])
{
	if (folder == NULL)
		return STATUS_INVALID_ARGUMENT;
	struct snapshot_pack *const pack =
		FAULT_POINT(snapshot_memory) ? NULL : calloc(1, sizeof(*pack));
	if (pack == NULL) {
		safetensors_folder_close(folder);
		return STATUS_OUT_OF_MEMORY;
	}
	pack->folder = *folder;
	*folder = (struct safetensors_folder){ 0 };
	struct builder builder = { .request = request,
				   .pack = pack,
				   .problem = problem };
	const struct snapshot_derived **constants = NULL;
	struct snapshot_derived table_units = { 0 };
	result_status status =
		request == NULL || pack_out == NULL || problem == NULL ||
				request->model == NULL ||
				request->model->place == NULL ||
				strlen(request->model->pack_name) >=
					PACK_MODEL_NAME_CAPACITY ||
				request->table_count > SNAPSHOT_TABLES_MOST ||
				(request->table_count != 0) !=
					(request->constant_count != 0) ?
			STATUS_INVALID_ARGUMENT :
			STATUS_OK;
	if (status == STATUS_OK) {
		PROBLEM(problem, "no memory to lay its pack out");
		pack->table_count = request->table_count;
		status = builder_open(&builder);
	}
	if (status == STATUS_OK) {
		table_units = (struct snapshot_derived){
			.name = request->table_units_name,
			.bytes = builder.table_units,
			.byte_count = request->table_count *
				      sizeof(*builder.table_units),
			.element_type = PACK_ELEMENT_INT32,
			.dimension_count = 1u,
			.dimensions = { request->table_count }
		};
		constants = (const struct snapshot_derived **)malloc(
			((size_t)request->constant_count + 1u) *
			sizeof(*constants));
		status = constants == NULL ? STATUS_OUT_OF_MEMORY : STATUS_OK;
	}
	if (status == STATUS_OK && request->constant_count != 0) {
		for (uint32_t index = 0; index < request->constant_count;
		     index++)
			constants[index] = &request->constants[index];
		constants[request->constant_count] = &table_units;
		qsort((void *)constants, (size_t)request->constant_count + 1u,
		      sizeof(*constants), derived_order);
	}
	if (status == STATUS_OK)
		status = entries_collect(&builder);
	if (status == STATUS_OK)
		status = units_lay_out(&builder);
	if (status == STATUS_OK)
		status = host_units_lay_out(&builder, constants);
	if (status == STATUS_OK)
		status = pack_finish(&builder, constants);
	free((void *)constants);
	builder_free(&builder);
	if (status != STATUS_OK) {
		snapshot_pack_free(pack);
		return status;
	}
	*pack_out = pack;
	return STATUS_OK;
}

void snapshot_pack_free(struct snapshot_pack *pack)
{
	if (pack == NULL)
		return;
	for (size_t place = 0; pack->locations != NULL &&
			       place < (size_t)(STORAGE_MAXIMUM_COPIES - 1) *
					       pack->folder.file_count;
	     place++)
		free(pack->locations[place].path);
	free(pack->locations);
	safetensors_folder_close(&pack->folder);
	free(pack->memory);
	free(pack->segments);
	free(pack);
}
