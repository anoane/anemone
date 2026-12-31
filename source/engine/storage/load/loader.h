/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * loader.h: brings the extents of a pack to where a placement puts them, and proves that they arrived.
 *
 * Contract:
 *   - A layout says where each extent goes: the extents of one destination (a card's arena, or the host arena)
 *     follow one another in the order of the pack, from offset 0, with nothing between them. So the weights are
 *     the first card_byte_count bytes of a card's arena; what a model keeps beside them lies behind.
 *   - load_run_entry reads every extent from the copies of the pack and delivers it: into the arena of its
 *     card through page-locked staging memory, or straight into a host arena that the loader maps itself on
 *     2 MiB pages. The host arena is plain memory: nothing registers it with the cards during the load, because
 *     registering a large block holds every upload for as long as it takes (measured: 8 s of two slow links lost
 *     for 94 GiB). The mapping is layout->host_byte_count rounded up to whole 2 MiB pages, the bytes behind the
 *     last extent zero; where the kernel refuses such pages the load goes on with small ones (one warning). Its
 *     pages come at first touch inside the reads: STATUS_OUT_OF_MEMORY answers for the mapping alone. A
 *     card that is to read an extent of it later gets it through a staging slot.
 *   - Work is cut into pieces of at most piece_bytes (0: LOADER_CHUNK_BYTES), each read by one direct pread and
 *     carried in one staging slot of that size. reader_threads_per_copy threads read each
 *     copy. A thread takes its next piece for the destination that would finish last (bytes left over the nominal
 *     rate of its link; host memory counts as the fastest), skipping a card whose
 *     LOADER_STAGING_SLOTS_PER_CARD staging slots are all in use: a slow link is kept busy from the first
 *     byte and never holds a reader. No thread waits for an upload while another destination has work.
 *   - Nothing is trusted until checked: when all bytes are delivered, the digest of every extent is computed
 *     where it lies (on its card by the backend, in host memory by pack_digest_of_host_bytes) and
 *     compared with the pack's. An extent that differs is read again, from each copy in turn, until one gives
 *     the digest; if none does the load fails with STATUS_CORRUPT_PACK.
 *   - A copy whose read fails with STATUS_INPUT_OUTPUT_ERROR is dropped for the rest of the load (one
 *     warning) and its threads read the live copy of the lowest index; when no copy is left the load fails with
 *     that status. Any other status of a read fails the load with it.
 *   - Every wait has a bound: the load fails with STATUS_TIMED_OUT when stall_limit_nanoseconds pass and
 *     no piece arrives anywhere. The limit must be above the storage's own bound for one read
 *     (STORAGE_READ_LIMIT_SECONDS), or a slow drive is taken for a stall.
 *   - On success the result holds the host arena (NULL when the layout puts nothing in host memory); the caller
 *     owns it and returns it with load_host_arena_release. On failure the result is untouched, the bytes
 *     of the arenas are unspecified and the loader has released everything it obtained, the host arena included,
 *     except staging memory of an upload that it could not see finish or that its card reported failed: that is
 *     left allocated (one error line), because only closing its card makes it safe to free.
 *   - The request is checked first (STATUS_INVALID_ARGUMENT): a NULL member, a layout of another pack or
 *     card count or whose byte counts are not what its extents occupy, a missing card or description where the
 *     layout places bytes, a reader whose copies or block alignment do not fit the pack and the staging memory, a
 *     thread count of 0 or above LOADER_MAXIMUM_READER_THREADS_PER_COPY, a piece that is not whole pack blocks or is
 *     above LOADER_PIECE_BYTES_MOST, a reserved field that is not zero, a stall limit of zero. A reader that cannot
 *     be described fails the load with the reader's status.
 */
#ifndef LOADER_H
#define LOADER_H

#include <stddef.h>
#include <stdint.h>

#include "engine/backend/backend_seam.h"
#include "engine/formats/pack/pack.h"
#include "common/status.h"
#include "engine/storage/storage_seam.h"

#define LOADER_CHUNK_BYTES \
	16777216ull /* 16 MiB: one read and one upload, the piece unless a request names another */
#define LOADER_PIECE_BYTES_MOST \
	67108864ull /* 64 MiB: the largest piece a request may name (8 slots a card of it are page-locked) */
#define LOADER_STAGING_SLOTS_PER_CARD \
	8 /* half of a card's uploads in flight (backend_seam.h) */
/* Readers a copy by default: measured on 15 Nov 2026 (real PP5 serve loads of 195.32 GiB from the source and three
 * replicas, every extent's digest checked, A D D A), the transfer took 16.442 and 16.399 s with 4 against 16.854 and
 * 17.207 s with 2 (+3.58 %, a 2.07 % spread). `--reader_threads_per_copy=2` is the earlier default. */
#define LOADER_DEFAULT_READER_THREADS_PER_COPY 4
/* From a safetensors folder, whose matrices the readers also put into the pack's layout: 20 Dec 2026, PP5 at 1M ready
 * after 69.0 s with 4, 61.4 with 8, 56.5 with 12 and 54.7 with 16 (52.6 from the pack). */
#define LOADER_FOLDER_READER_THREADS_PER_COPY 16
#define LOADER_MAXIMUM_READER_THREADS_PER_COPY 16
#define LOADER_DEFAULT_STALL_LIMIT_NANOSECONDS \
	240000000000ull /* a third above the storage's read bound */

#define LOADER_PROGRESS_NANOSECONDS 30000000000ull

struct load_layout {
	uint64_t *byte_offset_of_extent; /* per extent: where it begins in its destination */
	uint32_t *card_of_extent; /* per extent: a card, or PLACEMENT_IN_HOST_MEMORY */
	uint64_t card_byte_count
		[BACKEND_MAXIMUM_CARDS]; /* what the extents of each card occupy */
	uint64_t host_byte_count;
	uint32_t extent_count;
	uint32_t card_count;
};

/* First user: the program's load, which sizes the arenas from it before it opens a card. Fails with
 * STATUS_INVALID_ARGUMENT for a NULL argument, a card count above BACKEND_MAXIMUM_CARDS and a
 * placement that pack_placement_is_valid refuses, with STATUS_OUT_OF_MEMORY for a lack of memory. */
MUST_CHECK result_status load_layout_create(const struct pack_record *pack,
					    const uint32_t *card_of_unit,
					    uint32_t unit_count,
					    uint32_t card_count,
					    struct load_layout **layout_out);
void load_layout_destroy(struct load_layout *layout); /* accepts NULL */

struct load_request {
	const struct storage_operations_record *storage;
	const struct storage_reader *reader;
	const struct backend_operations *backend;
	const struct pack_record *pack;
	const struct load_layout *layout;
	const uint8_t *
		external_host_extents; /* optional extent_count bytes; borrowed immutable tables owned elsewhere */
	/* layout->card_count entries each. A card that receives bytes is open with an arena of at least its
     * card_byte_count and has its description (the loader reads the link); the others may be NULL. */
	struct device_card *const *cards;
	const struct card_description_record *card_descriptions;
	uint32_t reader_threads_per_copy;
	/* the piece: 0 is LOADER_CHUNK_BYTES; else whole pack blocks, at most LOADER_PIECE_BYTES_MOST */
	uint64_t piece_bytes;
	/* Optional measured aggregate shares, in reader copy order. All zero preserves the original reader route. */
	uint32_t copy_weights[STORAGE_MAXIMUM_COPIES];
	/* 1: a piece ends before an extent that fits a piece but not what is left of this one (a source that makes an
	 * extent out of others reads and turns all of it for any part). 0: pieces are cut wherever they are full. */
	uint32_t whole_extents;
	uint64_t stall_limit_nanoseconds;
	/* NULL, or told how far the load is: with 0 once the staging memory is held and the readers begin, then as
	 * pieces arrive, at most once in LOADER_PROGRESS_NANOSECONDS. Called under the loader's mutex, from any
	 * thread. */
	void (*progress)(uint64_t delivered_bytes, uint64_t all_bytes);
};

struct load_result {
	void *host_arena; /* layout->host_byte_count bytes mapped by the loader, or NULL */
	uint64_t byte_count_read_of_copy[STORAGE_MAXIMUM_COPIES];
	uint64_t transfer_nanoseconds; /* from the first read to the last piece delivered */
	/* When the last piece of each destination arrived, counted like transfer_nanoseconds; 0 where nothing went. */
	uint64_t card_arrival_nanoseconds[BACKEND_MAXIMUM_CARDS];
	uint64_t host_arrival_nanoseconds;
	uint64_t check_nanoseconds; /* the digests, and whatever had to be read again */
	uint32_t extents_read_again;
	uint32_t copies_dropped;
};

MUST_CHECK result_status load_run_entry(const struct load_request *request,
					struct load_result *result_out);

/* Returns the host arena of a result to the system. host_byte_count must be the layout's (it cannot be checked);
 * a failure to unmap is one error line and the arena stays. Accepts NULL. */
void load_host_arena_release(void *host_arena, uint64_t host_byte_count);

/* A host arena holds every host-only extent, the external (disk) tables' too, whose pages are never touched. With
 * external tables (below 100 % of the n-gram tables in RAM) both arenas, the PP loader's and the TP one
 * (tp_host_arena_allocate), are mapped MAP_NORESERVE: Linux's overcommit heuristic refuses one accounted mapping
 * larger than RAM + swap, which is the host the disk tables are for. Every table in RAM maps as before. Checking builds
 * record the last arena's request here for the tests: its mmap flags (0: TP's posix_memalign) and its length. */
#if CHECKING_HOOKS_ENABLED
struct load_host_arena_record {
	int flags;
	size_t byte_count;
};
extern struct load_host_arena_record load_host_arena_last;
#endif

#endif
