/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* storage_direct.h: the direct reader's table-mapped form (storage_direct_linux.c), which a caller that finds tables of
 * a pack on independent copies builds from direct readers of one copy each. */
#ifndef STORAGE_DIRECT_H
#define STORAGE_DIRECT_H

#include <stdint.h>

#include "common/status.h"
#include "engine/storage/storage_seam.h"

#define STORAGE_DIRECT_MOST_TABLES \
	4u /* the tables one table-mapped reader maps */
/* Table t: table_bytes[t] bytes at logical_starts[t] of a pack of byte_count bytes, at physical_starts[c][t] of copy
 * c. */
struct storage_direct_tables {
	uint64_t byte_count;
	uint32_t table_count;
	uint64_t logical_starts[STORAGE_DIRECT_MOST_TABLES];
	uint64_t table_bytes[STORAGE_DIRECT_MOST_TABLES];
	uint64_t physical_starts[STORAGE_MAXIMUM_COPIES]
				[STORAGE_DIRECT_MOST_TABLES];
};
/* A table-mapped direct reader of count copies (1..STORAGE_MAXIMUM_COPIES), copy c read through singles[c], a direct
 * reader of one copy (storage_direct.reader_open): it takes each single's descriptor, so that the single closes none
 * (its caller still closes it), and it reads the tables alone, its block alignment the largest of the singles'. It is
 * storage_direct's to read and close. STATUS_INVALID_ARGUMENT for no table or more than STORAGE_DIRECT_MOST_TABLES, or
 * a single that is no direct reader of one copy; STATUS_OUT_OF_MEMORY. */
MUST_CHECK result_status storage_direct_tables_join(
	struct storage_reader *const *singles, uint32_t count,
	const struct storage_direct_tables *tables,
	struct storage_reader **reader_out);

#endif
