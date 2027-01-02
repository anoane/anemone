/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "storage_parts.h"
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
#include <sys/xattr.h>
#define ROW_DIMENSIONS 2u

bool storage_part_at(int directory, const char *name)
{
	int file = openat(directory, name,
			  O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
	if (file < 0)
		return false;
	const bool marked = fgetxattr(file, STORAGE_PARTS_ATTRIBUTE, NULL, 0) >=
			    0;
	(void)close(file);
	return marked;
}

bool storage_parts_read(int descriptor, struct storage_parts *parts)
{
	*parts = (struct storage_parts){ 0 };
	const ssize_t length = fgetxattr(descriptor, STORAGE_PARTS_ATTRIBUTE,
					 parts, sizeof(*parts));
	if (length < 0)
		return errno == ENODATA || errno == ENOTSUP;
	if (length != (ssize_t)sizeof(*parts) ||
	    parts->count > STORAGE_TABLES_MOST ||
	    (parts->held != STORAGE_WEIGHTS && parts->held != STORAGE_ENGRAMS))
		return false;
	uint64_t previous = parts->index_end;
	for (uint32_t table = 0; table < parts->count; table++) {
		if (parts->start[table] < previous ||
		    parts->end[table] <= parts->start[table])
			return false;
		previous = parts->end[table];
	}
	return true;
}

/* The index survives on either part, including after the source disappears. The rows have one host
 * extent and one UINT8 [blocks, block bytes] tensor. Tokenizer and hashing constants stay with weights. */
bool storage_parts_layout(const struct pack_record *pack,
			  struct storage_parts *parts)
{
	const struct pack_header *header = pack_header_of(pack);
	*parts = (struct storage_parts){
		.digest = header->header_digest,
		.index_end = PACK_BLOCK_BYTES + header->tables_byte_count
	};
	const char suffix[] = ".rows";
	for (uint32_t index = 0; index < header->tensor_count; index++) {
		const struct pack_tensor *tensor =
			&pack_tensors_of(pack)[index];
		const struct pack_extent *extent =
			&pack_extents_of(pack)[tensor->extent_index];
		const struct pack_unit_record_2 *unit =
			&pack_units_of(pack)[extent->unit_index];
		if (unit->unit_kind != PLACEMENT_UNIT_HOST_ONLY ||
		    tensor->name_byte_count <= sizeof(suffix) - 1u ||
		    memcmp(pack_name_bytes_of(pack) + tensor->name_byte_offset +
				   tensor->name_byte_count -
				   (sizeof(suffix) - 1u),
			   suffix, sizeof(suffix) - 1u) != 0)
			continue;
		if (parts->count == STORAGE_TABLES_MOST ||
		    unit->extent_count != 1 ||
		    tensor->byte_offset_in_extent != 0 ||
		    tensor->element_type != PACK_ELEMENT_UINT8 ||
		    tensor->dimension_count != ROW_DIMENSIONS ||
		    tensor->dimensions[1] != PACK_BLOCK_BYTES ||
		    tensor->byte_count != extent->byte_count)
			return false;
		uint32_t slot = parts->count;
		while (slot > 0 &&
		       parts->start[slot - 1u] > extent->byte_offset) {
			parts->start[slot] = parts->start[slot - 1u];
			parts->end[slot] = parts->end[slot - 1u];
			slot--;
		}
		parts->start[slot] = extent->byte_offset;
		parts->end[slot] = extent->byte_offset + extent->byte_count;
		parts->count++;
	}
	return true;
}

bool storage_parts_cover(const struct storage_parts *parts, uint64_t offset,
			 uint64_t bytes)
{
	if (parts->held == 0 || parts->held == STORAGE_ALL ||
	    (offset <= parts->index_end && bytes <= parts->index_end - offset))
		return true;
	for (uint32_t table = 0; table < parts->count; table++) {
		if (offset >= parts->end[table])
			continue;
		if (offset < parts->start[table])
			return parts->held == STORAGE_WEIGHTS &&
			       bytes <= parts->start[table] - offset;
		return parts->held == STORAGE_ENGRAMS &&
		       bytes <= parts->end[table] - offset;
	}
	return parts->held == STORAGE_WEIGHTS;
}
