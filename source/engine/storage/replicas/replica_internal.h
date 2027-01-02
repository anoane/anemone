/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef REPLICA_INTERNAL_H
#define REPLICA_INTERNAL_H
#include "replicas.h"
#include "engine/storage/io/storage_parts.h"
#include <sys/stat.h>
#include <inttypes.h>
#define REPLICA_LAYOUTS 3u
#define MOUNTS_MOST 64u
#define REPLICA_NAME_FORMAT "%016" PRIx64 ".anemone"
#define RECEIPT_CAPACITY (REPLICA_PATH_CAPACITY + 256)
#define RECEIPT_FORMAT                                 \
	"anemone replica 1\nsource %s\nbytes %" PRIu64 \
	"\nheader_digest %016" PRIx64 "\n"
#define PART_RECEIPT_FORMAT                            \
	"anemone replica 2\nsource %s\nbytes %" PRIu64 \
	"\nheader_digest %016" PRIx64 "\nparts %s\ninode %" PRIu64 "\n"
bool replica_copy_sidecar(int descriptor, bool journal, uint64_t inode,
			  uint64_t bytes, const char *pack);
bool next_mount_point(FILE *mounts, dev_t *seen, uint32_t *seen_count,
		      char point[REPLICA_PATH_CAPACITY]);
uint32_t
replica_directories(const char *point,
		    char directories[REPLICA_LAYOUTS][REPLICA_PATH_CAPACITY]);
bool replica_verified(const char *path, const struct pack_header *source_header,
		      uint32_t *differing_out, uint32_t parts);
const char *replica_parts_name(uint32_t parts);
bool replica_part_text(char text[RECEIPT_CAPACITY], const char *source,
		       const struct pack_header *header, uint32_t parts,
		       uint64_t inode);
uint32_t replicas_search_mounts(bool sparse, FILE *mounts,
				const char *const *copies, uint32_t count,
				const struct pack_header *header,
				char (*paths)[REPLICA_PATH_CAPACITY],
				uint32_t capacity, bool external);
#endif
