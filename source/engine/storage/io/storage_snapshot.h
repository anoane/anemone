/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * storage_snapshot.h: an unmodified safetensors folder read as the pack it would convert to.
 *
 * Contract:
 *   - storage_snapshot is a storage (storage_seam.h) whose copy 0 is the pack snapshot_pack.h describes: the bytes of
 *     original.anemone, made from the folder's files as they are read. storage_snapshot_use names the pack for the
 *     whole process, before any reader is opened; its owner keeps it until every reader is closed. The path of copy 0
 *     is the folder's. Copies 1.. are converted packs of the same size, read through storage_direct, or, where the
 *     pack itself names further places of its files (snapshot_pack_locate), those: not both.
 *   - A read takes the whole tiles and rows it touches from the files with direct reads of whole blocks, the gaps
 *     between near ranges read along, and lays them out (checkpoint_layout.h, snapshot_pack.h's segment kinds) into
 *     the destination. Its working memory stays with the reader: SNAPSHOT_WINDOW_BYTES for every read at the same
 *     time, or what the pack's largest FITQ 2.0 matrix in a trellis code takes, if that is more, since a row of such
 *     a matrix's cells lies all over it in its file and a read of any part of it takes it whole. A file that does not
 *     open for direct reads is read through the page cache, which then drops it.
 *   - Beside the seam's rules, copy 0 takes any byte range at any address, as storage_exl3 needs for a map over the
 *     pack. A weight code or a scale that is no number is STATUS_CORRUPT_PACK.
 *   - Its description says lacks_digests, unless it has converted copies beside it: an extent record's digest 0 is none
 *     (snapshot_pack.h). storage_snapshot_learn, called once after the pack has opened and before any other read, lets
 *     the reader set them: it digests every block it delivers for the first time.
 */
#ifndef STORAGE_SNAPSHOT_H
#define STORAGE_SNAPSHOT_H

#include "engine/formats/snapshot/snapshot_pack.h"
#include "engine/storage/storage_seam.h"

#define SNAPSHOT_WINDOW_BYTES 25165824u /* 24 MiB */

extern const struct storage_operations_record storage_snapshot;

/* The pack the process serves from, and the folder it was built from, as the command line gives it; NULL for none. */
void storage_snapshot_use(const struct snapshot_pack *pack,
			  const char *folder_path);
const struct snapshot_pack *storage_snapshot_in_use(void);
const char *storage_snapshot_folder(void); /* NULL for none */
/* Whether path is the folder in use. */
bool storage_snapshot_is(const char *path);

/* reader: an open one of storage_snapshot, whose pack is pack. Nothing for a pack that states its digests.
 * STATUS_OUT_OF_MEMORY leaves both as they were. */
MUST_CHECK result_status storage_snapshot_learn(struct storage_reader *reader,
						struct pack_record *pack);

/* Bytes supplied by each physical drive for each possible choice of a role's copy. */
#define SNAPSHOT_DRIVES_MOST (STORAGE_MAXIMUM_COPIES * 2u)
struct snapshot_work {
	uint64_t host[STORAGE_MAXIMUM_COPIES][SNAPSHOT_DRIVES_MOST];
	uint64_t cards[STORAGE_MAXIMUM_COPIES][SNAPSHOT_DRIVES_MOST];
};
struct storage_roles storage_snapshot_roles(const struct snapshot_work *work,
					    uint32_t copies);
void storage_snapshot_balance(struct snapshot_pack *pack,
			      const struct pack_record *original);
#endif
