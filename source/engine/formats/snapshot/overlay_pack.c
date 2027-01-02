/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* overlay_pack.c: contract in overlay_pack.h. */
#include "overlay_pack.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "common/checked_size.h"
#include "common/hooks.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/formats/weights/exl3_storage.h"

#define NOT_REPLACED UINT32_MAX
#define MATRIX_DIMENSIONS 2u
#define ENDS 2u /* a run cuts the base's segments at each of its ends */
#define PROBLEM(problem, ...) \
	(void)snprintf(problem, SNAPSHOT_PROBLEM_BYTES, __VA_ARGS__)

/* A tensor of the base by its place, and what replaces it. */
struct placed {
	uint64_t byte_offset;
	uint32_t extent_index, tensor_index;
	uint32_t replacement; /* of the request's tensors, or NOT_REPLACED */
};
struct builder {
	const struct overlay_request *request;
	struct snapshot_pack *pack;
	char *problem;
	struct pack_extent *extents; /* the result's, in its tables */
	struct pack_tensor *tensors;
	struct placed *placed; /* by extent and offset */
	uint64_t memory_begin; /* the request's, in the result's */
};

/* The file at path, its size and what names it; false when it is no regular file. */
static bool file_stated(const char *path, uint64_t *byte_count,
			uint64_t *device, uint64_t *inode)
{
	struct stat status;
	if (path == NULL || stat(path, &status) != 0 ||
	    !S_ISREG(status.st_mode))
		return false;
	*byte_count = (uint64_t)status.st_size;
	*device = (uint64_t)status.st_dev;
	*inode = status.st_ino;
	return true;
}

MUST_CHECK static result_status file_add(struct snapshot_pack *pack,
					 const char *path, char *problem)
{
	struct safetensors_file *const file =
		&pack->folder.files[pack->folder.file_count];
	if (!file_stated(path, &file->byte_count, &file->device,
			 &file->inode)) {
		PROBLEM(problem, "%s is no regular file", path);
		return STATUS_CORRUPT_PACK;
	}
	file->path = FAULT_POINT(snapshot_memory) ? NULL : strdup(path);
	if (file->path == NULL)
		return STATUS_OUT_OF_MEMORY;
	pack->folder.file_count++;
	return STATUS_OK;
}

result_status snapshot_pack_of_file(const char *path,
				    struct snapshot_pack **pack_out,
				    char problem[SNAPSHOT_PROBLEM_BYTES])
{
	if (path == NULL || pack_out == NULL || problem == NULL)
		return STATUS_INVALID_ARGUMENT;
	struct snapshot_pack *const pack =
		FAULT_POINT(snapshot_memory) ? NULL : calloc(1, sizeof(*pack));
	if (pack == NULL)
		return STATUS_OUT_OF_MEMORY;
	pack->folder.files = calloc(1, sizeof(*pack->folder.files));
	pack->segments = calloc(1, sizeof(*pack->segments));
	const result_status status = pack->folder.files == NULL ||
						     pack->segments == NULL ?
					     STATUS_OUT_OF_MEMORY :
					     file_add(pack, path, problem);
	if (status != STATUS_OK) {
		snapshot_pack_free(pack);
		return status;
	}
	pack->byte_count = pack->folder.files[0].byte_count;
	pack->segments[pack->segment_count++] =
		(struct snapshot_segment){ .byte_count = pack->byte_count,
					   .kind = SNAPSHOT_FILE_BYTES,
					   .extent_index = UINT32_MAX };
	*pack_out = pack;
	return STATUS_OK;
}

result_status snapshot_pack_locate(struct snapshot_pack *pack, uint32_t copy,
				   uint32_t file, const char *path,
				   char problem[SNAPSHOT_PROBLEM_BYTES])
{
	if (pack == NULL || path == NULL || problem == NULL || copy == 0 ||
	    copy >= STORAGE_MAXIMUM_COPIES || file >= pack->folder.file_count)
		return STATUS_INVALID_ARGUMENT;
	if (pack->locations == NULL && !FAULT_POINT(snapshot_memory))
		pack->locations = calloc((size_t)(STORAGE_MAXIMUM_COPIES - 1) *
						 pack->folder.file_count,
					 sizeof(*pack->locations));
	if (pack->locations == NULL)
		return STATUS_OUT_OF_MEMORY;
	struct snapshot_location *const place =
		&pack->locations[(size_t)(copy - 1u) * pack->folder.file_count +
				 file];
	uint64_t byte_count = 0;
	if (place->path != NULL)
		return STATUS_INVALID_ARGUMENT;
	if (!file_stated(path, &byte_count, &place->device, &place->inode) ||
	    byte_count != pack->folder.files[file].byte_count) {
		PROBLEM(problem,
			"%s is no copy of %s: another size, or no file", path,
			pack->folder.files[file].path);
		return STATUS_CORRUPT_PACK;
	}
	place->path = strdup(path);
	if (place->path == NULL)
		return STATUS_OUT_OF_MEMORY;
	pack->copy_count = copy >= pack->copy_count ? copy + 1u :
						      pack->copy_count;
	return STATUS_OK;
}

static int names_order(const char *first, uint32_t first_bytes,
		       const char *second, uint32_t second_bytes)
{
	const uint32_t both = first_bytes < second_bytes ? first_bytes :
							   second_bytes;
	const int order = memcmp(first, second, both);
	return order != 0 ? order :
			    (first_bytes > second_bytes) -
				    (first_bytes < second_bytes);
}

static int place_order(const void *first, const void *second)
{
	const struct placed *const a = first, *const b = second;
	return a->extent_index != b->extent_index ?
		       (a->extent_index < b->extent_index ? -1 : 1) :
		       (a->byte_offset > b->byte_offset) -
			       (a->byte_offset < b->byte_offset);
}

/* Whether the replacement can take the tensor's place: the shape and the kind are the tensor's, the blocks of a
 * table's rows its own. */
static bool takes_place_of(const struct overlay_tensor *other,
			   const struct pack_tensor *tensor)
{
	const bool is_plain = other->weight_format == WEIGHT_FORMAT_NONE;
	if (tensor->dimension_count != MATRIX_DIMENSIONS ||
	    (tensor->weight_format == WEIGHT_FORMAT_NONE) != is_plain ||
	    tensor->dimensions[1] != other->inputs)
		return false;
	if (is_plain && other->bits_per_weight != 0)
		return tensor->element_type == PACK_ELEMENT_UINT8 &&
		       other->inputs == PACK_BLOCK_BYTES &&
		       other->byte_count ==
			       (uint64_t)other->outputs * PACK_BLOCK_BYTES;
	return tensor->dimensions[0] == other->outputs &&
	       (!is_plain || other->byte_count == tensor->byte_count);
}

/* Which tensor of the base each replacement takes the place of: both lists by name, walked together. */
MUST_CHECK static result_status replacements_find(struct builder *builder)
{
	const struct overlay_request *const request = builder->request;
	const char *const names = pack_name_bytes_of(request->base);
	const uint32_t count = pack_header_of(request->base)->tensor_count;
	uint32_t next = 0;
	for (uint32_t index = 0; index < count; index++) {
		const struct pack_tensor *const tensor =
			&pack_tensors_of(request->base)[index];
		const struct overlay_tensor *const other =
			next < request->tensor_count ? &request->tensors[next] :
						       NULL;
		builder->placed[index] =
			(struct placed){ .byte_offset =
						 tensor->byte_offset_in_extent,
					 .extent_index = tensor->extent_index,
					 .tensor_index = index,
					 .replacement = NOT_REPLACED };
		if (other == NULL ||
		    names_order(names + tensor->name_byte_offset,
				tensor->name_byte_count, other->name,
				other->name_byte_count) != 0)
			continue;
		if (!takes_place_of(other, tensor))
			break;
		builder->placed[index].replacement = next++;
	}
	if (next == request->tensor_count) {
		qsort(builder->placed, count, sizeof(*builder->placed),
		      place_order);
		return STATUS_OK;
	}
	PROBLEM(builder->problem,
		"%.*s: the original weights hold no matrix of that name and "
		"%" PRIu32 " x %" PRIu32,
		(int)request->tensors[next].name_byte_count,
		request->tensors[next].name, request->tensors[next].outputs,
		request->tensors[next].inputs);
	return STATUS_CORRUPT_PACK;
}

/* The base's bytes [from, from + byte_count) at byte_offset of the result, cut out of the base's segments. */
MUST_CHECK static result_status
base_bytes_add(struct builder *builder, uint64_t from, uint64_t byte_count,
	       uint64_t byte_offset, uint32_t extent_index)
{
	const struct snapshot_pack *const base = builder->request->base_bytes;
	const uint64_t from_end = from + byte_count;
	uint32_t low = 0, high = base->segment_count;
	while (low < high) {
		const uint32_t middle = low + ((high - low) >> 1u);
		const struct snapshot_segment *const segment =
			&base->segments[middle];
		if (segment->byte_offset + segment->byte_count <= from)
			low = middle + 1u;
		else
			high = middle;
	}
	for (uint32_t index = low; index < base->segment_count &&
				   base->segments[index].byte_offset < from_end;
	     index++) {
		struct snapshot_segment segment = base->segments[index];
		const uint64_t end = segment.byte_offset + segment.byte_count;
		const uint64_t skipped = segment.byte_offset < from ?
						 from - segment.byte_offset :
						 0;
		if ((skipped != 0 || end > from_end) &&
		    segment.kind != SNAPSHOT_FILE_BYTES &&
		    segment.kind != SNAPSHOT_MEMORY_BYTES) {
			PROBLEM(builder->problem,
				"a tensor of the original weights shares its "
				"bytes with another");
			return STATUS_CORRUPT_PACK;
		}
		segment.byte_offset += skipped;
		segment.file_offset += skipped;
		segment.byte_count =
			(end < from_end ? end : from_end) - segment.byte_offset;
		segment.byte_offset =
			byte_offset + (segment.byte_offset - from);
		segment.extent_index = extent_index;
		builder->pack->segments[builder->pack->segment_count++] =
			segment;
	}
	return STATUS_OK;
}

/* Whether the segment's source is one the request has. */
static bool source_is_known(const struct overlay_request *request,
			    const struct snapshot_segment *segment)
{
	const uint64_t row_bytes =
		(uint64_t)segment->input_size * sizeof(uint16_t);
	switch (segment->kind) {
	case SNAPSHOT_MEMORY_BYTES:
		return segment->file_offset <= request->memory_byte_count &&
		       segment->byte_count <= request->memory_byte_count -
						      segment->file_offset;
	case SNAPSHOT_BYTE_ROWS:
		return row_bytes != 0 && segment->byte_count % row_bytes == 0 &&
		       segment->file_index < request->path_count &&
		       segment->memory_offset <= request->memory_byte_count &&
		       (segment->byte_count / row_bytes +
			(segment->is_turned ? segment->input_size : 0u)) *
				       sizeof(float) <=
			       request->memory_byte_count -
				       segment->memory_offset;
	case SNAPSHOT_FITQ2_TILES:
		return segment->input_size != 0 && segment->row_bytes != 0 &&
		       exl3_tile_words(EXL3_CODEBOOK_FITQ2,
				       segment->stored_width) != 0 &&
		       segment->file_index < request->path_count;
	case SNAPSHOT_TABLE_ROWS:
		return segment->file_index < request->table_count &&
		       request->tables[segment->file_index].values_file <
			       request->path_count &&
		       request->tables[segment->file_index].scales_file <
			       request->path_count;
	case SNAPSHOT_FILE_BYTES:
	case SNAPSHOT_FILE_SCALES:
	case SNAPSHOT_E2M1_CODES:
	case SNAPSHOT_E2M1_SCALES:
	case SNAPSHOT_E4M3_CODES:
	case SNAPSHOT_SIGN_BITS:
	case SNAPSHOT_SCALED_FLOATS:
		break;
	}
	return segment->file_index < request->path_count;
}

/* A replacement's record in the place of the base's, and its segments. */
MUST_CHECK static result_status
replacement_add(struct builder *builder, const struct overlay_tensor *from,
		struct pack_tensor *tensor, uint64_t byte_offset)
{
	const struct overlay_request *const request = builder->request;
	uint64_t filled_to = 0;
	tensor->byte_count = from->byte_count;
	tensor->weight_format = from->weight_format;
	tensor->bits_per_weight = from->bits_per_weight;
	tensor->row_unit_bits = from->row_unit_bits;
	tensor->dimensions[0] = from->outputs;
	for (uint32_t index = 0; index < from->segment_count; index++) {
		struct snapshot_segment segment =
			request->segments[from->first_segment + index];
		if (segment.byte_count == 0 ||
		    segment.byte_offset < filled_to ||
		    segment.byte_offset > from->byte_count ||
		    segment.byte_count >
			    from->byte_count - segment.byte_offset ||
		    !source_is_known(request, &segment)) {
			PROBLEM(builder->problem,
				"%.*s: a source of its bytes lies outside it",
				(int)from->name_byte_count, from->name);
			return STATUS_CORRUPT_PACK;
		}
		filled_to = segment.byte_offset + segment.byte_count;
		segment.byte_offset += byte_offset;
		segment.file_index +=
			segment.kind == SNAPSHOT_TABLE_ROWS ?
				request->base_bytes->table_count :
				request->base_bytes->folder.file_count;
		if (segment.kind == SNAPSHOT_MEMORY_BYTES)
			segment.file_offset += builder->memory_begin;
		if (segment.kind == SNAPSHOT_BYTE_ROWS)
			segment.memory_offset += builder->memory_begin;
		segment.extent_index = tensor->extent_index;
		builder->pack->segments[builder->pack->segment_count++] =
			segment;
	}
	return STATUS_OK;
}

/* One extent whose tensors are placed[0 .. count), at byte_offset of the result. */
MUST_CHECK static result_status extent_lay_out(struct builder *builder,
					       struct pack_extent *extent,
					       const struct placed *placed,
					       uint32_t count,
					       uint64_t byte_offset)
{
	const struct overlay_request *const request = builder->request;
	const uint32_t extent_index = (uint32_t)(extent - builder->extents);
	const uint64_t base_offset = extent->byte_offset;
	uint64_t at = 0;
	bool is_replaced = false;
	for (uint32_t index = 0; index < count; index++)
		is_replaced |= placed[index].replacement != NOT_REPLACED;
	extent->byte_offset = byte_offset;
	if (!is_replaced)
		return base_bytes_add(builder, base_offset, extent->byte_count,
				      byte_offset, extent_index);
	for (uint32_t index = 0; index < count; index++) {
		struct pack_tensor *const tensor =
			&builder->tensors[placed[index].tensor_index];
		at = size_round_up(at, WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES);
		tensor->byte_offset_in_extent = at;
		const result_status status =
			placed[index].replacement == NOT_REPLACED ?
				base_bytes_add(
					builder,
					base_offset + placed[index].byte_offset,
					tensor->byte_count, byte_offset + at,
					extent_index) :
				replacement_add(
					builder,
					&request->tensors[placed[index]
								  .replacement],
					tensor, byte_offset + at);
		if (status != STATUS_OK)
			return status;
		at += tensor->byte_count;
	}
	extent->byte_count = size_round_up(at, PACK_BLOCK_BYTES);
	extent->digest = 0;
	return STATUS_OK;
}

/* Block 0 and the tables as the base has them, and behind them what the base makes in memory, then the request's: both
 * heads have one size, so the base's segments' places hold. */
MUST_CHECK static result_status head_copy(struct builder *builder)
{
	const struct pack_record *const base = builder->request->base;
	const struct snapshot_pack *const base_bytes =
		builder->request->base_bytes;
	const struct pack_header *const header = pack_header_of(base);
	struct snapshot_pack *const pack = builder->pack;
	const uint64_t head_bytes =
		PACK_BLOCK_BYTES + header->tables_byte_count;
	builder->memory_begin =
		size_round_up(base_bytes->memory_byte_count > head_bytes ?
				      base_bytes->memory_byte_count :
				      head_bytes,
			      PACK_BLOCK_BYTES);
	pack->memory_byte_count = size_round_up(
		builder->memory_begin + builder->request->memory_byte_count,
		PACK_BLOCK_BYTES);
	pack->memory = FAULT_POINT(snapshot_memory) ?
			       NULL :
			       aligned_alloc(PACK_BLOCK_BYTES,
					     (size_t)pack->memory_byte_count);
	if (pack->memory == NULL)
		return STATUS_OUT_OF_MEMORY;
	memset(pack->memory, 0, (size_t)head_bytes);
	if (base_bytes->memory_byte_count > head_bytes)
		memcpy(pack->memory + head_bytes,
		       base_bytes->memory + head_bytes,
		       (size_t)(base_bytes->memory_byte_count - head_bytes));
	if (builder->request->memory_byte_count != 0)
		memcpy(pack->memory + builder->memory_begin,
		       builder->request->memory,
		       (size_t)builder->request->memory_byte_count);
	builder->extents = (void *)(pack->memory + PACK_BLOCK_BYTES);
	struct pack_unit_record *const units =
		(struct pack_unit_record *)(builder->extents +
					    header->extent_count);
	builder->tensors = (void *)(units + header->unit_count);
	memcpy(builder->extents, pack_extents_of(base),
	       (size_t)header->extent_count * sizeof(*builder->extents));
	for (uint32_t unit = 0; unit < header->unit_count; unit++) {
		const struct pack_unit_record_2 *const from =
			&pack_units_of(base)[unit];
		units[unit] =
			(struct pack_unit_record){ .unit_kind = from->unit_kind,
						   .layer_index =
							   from->layer_index };
	}
	memcpy(builder->tensors, pack_tensors_of(base),
	       (size_t)header->tensor_count * sizeof(*builder->tensors));
	memcpy(builder->tensors + header->tensor_count,
	       pack_name_bytes_of(base), header->name_byte_count);
	return STATUS_OK;
}

/* The header behind its tables, both digests over what they now hold. */
MUST_CHECK static result_status head_seal(struct builder *builder)
{
	struct snapshot_pack *const pack = builder->pack;
	struct pack_header header = *pack_header_of(builder->request->base);
	header.file_byte_count = pack->byte_count;
	header.header_digest = 0;
	result_status status = pack_digest_of_host_bytes(
		pack->memory + PACK_BLOCK_BYTES, header.tables_byte_count,
		&header.tables_digest);
	if (status != STATUS_OK)
		return status;
	memcpy(pack->memory, &header, sizeof(header));
	status = pack_digest_of_host_bytes(pack->memory, PACK_BLOCK_BYTES,
					   &header.header_digest);
	if (status == STATUS_OK)
		memcpy(pack->memory, &header, sizeof(header));
	return status;
}

MUST_CHECK static result_status pack_fill(struct builder *builder)
{
	const struct overlay_request *const request = builder->request;
	const struct snapshot_pack *const base = request->base_bytes;
	const struct pack_header *const header = pack_header_of(request->base);
	struct snapshot_pack *const pack = builder->pack;
	uint32_t next = 0;
	pack->folder.files =
		calloc((size_t)base->folder.file_count + request->path_count,
		       sizeof(*pack->folder.files));
	pack->segments = calloc((size_t)base->segment_count +
					(size_t)ENDS * header->extent_count +
					(size_t)ENDS * header->tensor_count +
					request->segment_count + 1u,
				sizeof(*pack->segments));
	builder->placed =
		calloc(header->tensor_count, sizeof(*builder->placed));
	if (FAULT_POINT(snapshot_memory) || pack->folder.files == NULL ||
	    pack->segments == NULL || builder->placed == NULL)
		return STATUS_OUT_OF_MEMORY;
	pack->matrix_count = base->matrix_count;
	pack->table_count = base->table_count;
	/* snapshot_pack_of_file has no memory segments. Its header still names the tables unless replaced. */
	if (base->memory == NULL && request->table_count == 0)
		pack->table_source = *header;
	memcpy(pack->tables, base->tables, sizeof(pack->tables));
	for (uint32_t table = 0; table < request->table_count; table++) {
		struct snapshot_table *const added =
			&pack->tables[pack->table_count++];
		*added = request->tables[table];
		added->values_file += base->folder.file_count;
		added->scales_file += base->folder.file_count;
	}
	result_status status = replacements_find(builder);
	for (uint32_t file = 0;
	     status == STATUS_OK &&
	     file < base->folder.file_count + request->path_count;
	     file++)
		status = file_add(
			pack,
			file < base->folder.file_count ?
				base->folder.files[file].path :
				request->paths[file - base->folder.file_count],
			builder->problem);
	if (status == STATUS_OK)
		status = head_copy(builder);
	pack->byte_count = PACK_BLOCK_BYTES + header->tables_byte_count;
	pack->segments[pack->segment_count++] =
		(struct snapshot_segment){ .byte_count = pack->byte_count,
					   .kind = SNAPSHOT_MEMORY_BYTES,
					   .extent_index = UINT32_MAX };
	for (uint32_t extent = 0;
	     status == STATUS_OK && extent < header->extent_count; extent++) {
		const uint32_t first = next;
		while (next < header->tensor_count &&
		       builder->placed[next].extent_index == extent)
			next++;
		status = extent_lay_out(builder, &builder->extents[extent],
					&builder->placed[first], next - first,
					pack->byte_count);
		pack->byte_count += builder->extents[extent].byte_count;
	}
	return status == STATUS_OK ? head_seal(builder) : status;
}

result_status overlay_pack_build(const struct overlay_request *request,
				 struct snapshot_pack **pack_out,
				 char problem[SNAPSHOT_PROBLEM_BYTES])
{
	if (request == NULL || request->base == NULL ||
	    request->base_bytes == NULL || request->paths == NULL ||
	    request->path_count == 0 || request->tensors == NULL ||
	    request->segments == NULL || pack_out == NULL || problem == NULL ||
	    (request->memory == NULL && request->memory_byte_count != 0) ||
	    (request->tables == NULL && request->table_count != 0) ||
	    request->table_count >
		    SNAPSHOT_TABLES_MOST - request->base_bytes->table_count ||
	    request->base_bytes->byte_count !=
		    pack_header_of(request->base)->file_byte_count)
		return STATUS_INVALID_ARGUMENT;
	struct builder builder = { .request = request, .problem = problem };
	builder.pack = FAULT_POINT(snapshot_memory) ?
			       NULL :
			       calloc(1, sizeof(*builder.pack));
	if (builder.pack == NULL)
		return STATUS_OUT_OF_MEMORY;
	const result_status status = pack_fill(&builder);
	free(builder.placed);
	if (status == STATUS_OK)
		*pack_out = builder.pack;
	else
		snapshot_pack_free(builder.pack);
	return status;
}
