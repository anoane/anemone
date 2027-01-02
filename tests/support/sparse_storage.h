/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Run the ordinary load fixtures with a hole in each part copy. A stray read fails
 * immediately even if a different reader could have served it. */
#ifndef TEST_SPARSE_STORAGE_H
#define TEST_SPARSE_STORAGE_H
#include "support/memory_storage.h"
#include "engine/storage/io/storage_parts.h"

static struct storage_parts test_parts[STORAGE_MAXIMUM_COPIES];
static struct storage_operations_record sparse_storage;
MUST_CHECK static result_status
sparse_describe(const struct storage_reader *reader,
		struct storage_description *out)
{
	result_status status = test_memory_storage.reader_describe(reader, out);
	if (status == STATUS_OK)
		out->parts = test_parts;
	return status;
}
MUST_CHECK static result_status sparse_read(const struct storage_reader *reader,
					    uint32_t copy, uint64_t offset,
					    void *destination, uint64_t bytes)
{
	if (copy >= STORAGE_MAXIMUM_COPIES ||
	    !storage_parts_cover(&test_parts[copy], offset, bytes))
		return STATUS_INVALID_ARGUMENT;
	return test_memory_storage.reader_read(reader, copy, offset,
					       destination, bytes);
}
static void sparse_set(const struct pack_extent *table, uint32_t first,
		       uint32_t second)
{
	sparse_storage = test_memory_storage;
	sparse_storage.reader_describe = sparse_describe;
	sparse_storage.reader_read = sparse_read;
	test_parts[0] = (struct storage_parts){ .count = 1,
						.start = { table->byte_offset },
						.end = { table->byte_offset +
							 table->byte_count },
						.held = first };
	test_parts[1] = test_parts[0];
	test_parts[1].held = second;
}
#endif
