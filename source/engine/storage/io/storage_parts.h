/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef STORAGE_PARTS_H
#define STORAGE_PARTS_H
#include <stdint.h>
#include <stdbool.h>
#include "engine/formats/pack/pack.h"

#define STORAGE_WEIGHTS 1u
#define STORAGE_ENGRAMS 2u
#define STORAGE_ALL (STORAGE_WEIGHTS | STORAGE_ENGRAMS)
#define STORAGE_TABLES_MOST 4u
#define STORAGE_PARTS_ATTRIBUTE "user.anemone.parts"

/* A sparse file carries the same choice as its search receipt, on the inode. The offsets are those of
 * the original flat pack, including under an overlay. A zero choice is an ordinary file. */
struct storage_parts {
	uint64_t digest, index_end;
	uint64_t start[STORAGE_TABLES_MOST], end[STORAGE_TABLES_MOST];
	uint32_t count, held;
};

bool storage_part_at(int directory, const char *name);
bool storage_parts_read(int descriptor, struct storage_parts *parts);
bool storage_parts_layout(const struct pack_record *pack,
			  struct storage_parts *parts);
bool storage_parts_cover(const struct storage_parts *parts, uint64_t offset,
			 uint64_t bytes);
#endif
