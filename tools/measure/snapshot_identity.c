/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * snapshot_identity.c: whether a published safetensors folder, read as the pack it would convert to, gives a converted
 * pack's bytes. It reads the whole folder through storage_snapshot, digests every extent on the host and compares the
 * digests, the records and the names with the pack's tables; of the pack it reads the tables only. No card.
 *
 *     snapshot_identity <snapshot folder> <tokenizer.bin> <pack> [threads] [first extent] [extents]
 */
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine/formats/digest/pack_digest.h"
#include "engine/storage/io/storage_snapshot.h"
#include "models/model_registry.h"
#include "models/model_snapshot.h"

#define PIECE_BYTES (16ull << 20u)
#define THREADS_MOST 64u

struct shared {
	const struct storage_reader *reader;
	const struct pack_extent *extents;
	uint64_t *sums;
	uint32_t first, count;
	_Atomic uint64_t next; /* piece in the range's pieces */
	_Atomic uint32_t failures;
	_Atomic uint64_t bytes;
};
struct piece {
	uint32_t extent;
	uint64_t offset;
};
static struct piece *pieces;
static uint64_t piece_count;

static double seconds_now(void)
{
	struct timespec now;
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

static void *worker(void *argument)
{
	struct shared *const shared = argument;
	unsigned char *const bytes =
		aligned_alloc(PACK_BLOCK_BYTES, PIECE_BYTES);
	if (bytes == NULL)
		return NULL;
	for (;;) {
		const uint64_t index = atomic_fetch_add(&shared->next, 1u);
		if (index >= piece_count)
			break;
		const struct piece *const piece = &pieces[index];
		const struct pack_extent *const extent =
			&shared->extents[piece->extent];
		const uint64_t left = extent->byte_count - piece->offset;
		const uint64_t count = left < PIECE_BYTES ? left : PIECE_BYTES;
		const result_status status = storage_snapshot.reader_read(
			shared->reader, 0, extent->byte_offset + piece->offset,
			bytes, count);
		if (status != STATUS_OK) {
			(void)fprintf(stderr, "extent %u at %" PRIu64 ": %s\n",
				      piece->extent, piece->offset,
				      status_text(status));
			atomic_fetch_add(&shared->failures, 1u);
			continue;
		}
		const uint64_t sum = pack_digest_of_piece(
			bytes, count, piece->offset / PACK_DIGEST_WORD_BYTES);
		__atomic_fetch_add(&shared->sums[piece->extent], sum,
				   __ATOMIC_RELAXED);
		atomic_fetch_add(&shared->bytes, count);
	}
	free(bytes);
	return NULL;
}

static void *file_bytes(const char *path, uint64_t *count_out)
{
	FILE *const file = fopen(path, "rb");
	long count = -1;
	void *bytes = NULL;
	*count_out = 0;
	if (file == NULL)
		return NULL;
	if (fseek(file, 0, SEEK_END) == 0)
		count = ftell(file);
	if (count > 0 && fseek(file, 0, SEEK_SET) == 0)
		bytes = malloc((size_t)count);
	if (bytes != NULL &&
	    fread(bytes, 1, (size_t)count, file) != (size_t)count) {
		free(bytes);
		bytes = NULL;
	}
	(void)fclose(file);
	*count_out = bytes != NULL ? (uint64_t)count : 0;
	return bytes;
}

int main(int count, char **arguments)
{
	char problem[SNAPSHOT_PROBLEM_BYTES] = "";
	struct snapshot_pack *snapshot = NULL;
	struct storage_reader *reader = NULL, *pack_reader = NULL;
	struct pack_record *made = NULL, *pack = NULL;
	uint64_t table_bytes = 0;
	if (count < 4) {
		(void)fprintf(stderr,
			      "usage: %s <folder> <tokenizer.bin> "
			      "<pack> [threads] [first] [extents]\n",
			      arguments[0]);
		return 1;
	}
	const uint32_t threads =
		count > 4 ? (uint32_t)strtoul(arguments[4], NULL, 10) : 8u;
	void *const tables = file_bytes(arguments[2], &table_bytes);
	const double began = seconds_now();
	result_status status =
		tables == NULL || threads == 0 || threads > THREADS_MOST ?
			STATUS_INVALID_ARGUMENT :
			model_snapshot_open(model_registry_default(),
					    arguments[1], tables, table_bytes,
					    &snapshot, problem);
	const double built = seconds_now();
	if (status != STATUS_OK) {
		(void)fprintf(stderr, "refused (%s): %s\n", status_text(status),
			      problem);
		return 1;
	}
	(void)printf("described in %.3f s: %u files, %u segments, %u matrices, "
		     "%" PRIu64 " bytes\n",
		     built - began, snapshot->folder.file_count,
		     snapshot->segment_count, snapshot->matrix_count,
		     snapshot->byte_count);
	storage_snapshot_use(snapshot, arguments[1]);
	const char *const folder = arguments[1], *const pack_path =
							 arguments[3];
	if (storage_snapshot.reader_open(&folder, 1, &reader) != STATUS_OK ||
	    pack_open_entry(&storage_snapshot, reader, &made) != STATUS_OK ||
	    storage_direct.reader_open(&pack_path, 1, &pack_reader) !=
		    STATUS_OK ||
	    pack_open_entry(&storage_direct, pack_reader, &pack) != STATUS_OK) {
		(void)fprintf(stderr, "a pack does not open\n");
		return 1;
	}
	const struct pack_header *const a = pack_header_of(made),
					*const b = pack_header_of(pack);
	(void)printf("extents %u %u, units %u %u, tensors %u %u, names %u %u, "
		     "bytes %" PRIu64 " %" PRIu64 "\n",
		     a->extent_count, b->extent_count, a->unit_count,
		     b->unit_count, a->tensor_count, b->tensor_count,
		     a->name_byte_count, b->name_byte_count, a->file_byte_count,
		     b->file_byte_count);
	if (a->extent_count != b->extent_count ||
	    a->tensor_count != b->tensor_count ||
	    a->name_byte_count != b->name_byte_count)
		return 1;
	uint32_t different = 0;
	for (uint32_t index = 0; index < a->extent_count; index++) {
		struct pack_extent one = pack_extents_of(made)[index],
				   two = pack_extents_of(pack)[index];
		if (one.digest != 0 && one.digest != two.digest) {
			(void)printf("derived extent %u differs\n", index);
			different++;
		}
		one.digest = two.digest;
		different += memcmp(&one, &two, sizeof(one)) != 0;
	}
	const int tensors_differ =
		memcmp(pack_tensors_of(made), pack_tensors_of(pack),
		       a->tensor_count * sizeof(struct pack_tensor)) != 0;
	const int names_differ = memcmp(pack_name_bytes_of(made),
					pack_name_bytes_of(pack),
					a->name_byte_count) != 0;
	(void)printf("extent records that differ: %u; tensor records %s; names "
		     "%s\n",
		     different, tensors_differ ? "DIFFER" : "equal",
		     names_differ ? "DIFFER" : "equal");
	struct shared shared = {
		.reader = reader,
		.extents = pack_extents_of(made),
		.sums = calloc(a->extent_count, sizeof(uint64_t)),
		.first = count > 5 ? (uint32_t)strtoul(arguments[5], NULL, 10) :
				     0,
		.count = count > 6 ? (uint32_t)strtoul(arguments[6], NULL, 10) :
				     a->extent_count
	};
	const uint32_t end = shared.count < a->extent_count - shared.first ?
				     shared.first + shared.count :
				     a->extent_count;
	for (uint32_t pass = 0; pass <= 1u; pass++) {
		uint64_t at = 0;
		for (uint32_t extent = shared.first; extent < end; extent++)
			for (uint64_t offset = 0;
			     offset < shared.extents[extent].byte_count;
			     offset += PIECE_BYTES) {
				if (pass != 0)
					pieces[at] = (struct piece){ extent,
								     offset };
				at++;
			}
		if (pass == 0)
			pieces = calloc(at, sizeof(*pieces));
		piece_count = at;
	}
	if (shared.sums == NULL || pieces == NULL)
		return 1;
	pthread_t handles[THREADS_MOST];
	const double started = seconds_now();
	for (uint32_t thread = 0; thread < threads; thread++)
		(void)pthread_create(&handles[thread], NULL, worker, &shared);
	for (uint32_t thread = 0; thread < threads; thread++)
		(void)pthread_join(handles[thread], NULL);
	const double took = seconds_now() - started;
	uint32_t wrong = 0;
	for (uint32_t extent = shared.first; extent < end; extent++)
		if (shared.sums[extent] !=
		    pack_extents_of(pack)[extent].digest) {
			if (wrong++ == 0)
				(void)printf("first extent that differs: %u\n",
					     extent);
		}
	(void)printf("extents [%u, %u): %u differ, %u reads failed; %.3f GB in "
		     "%.2f s, %.2f GB/s with %u threads\n",
		     shared.first, end, wrong, atomic_load(&shared.failures),
		     (double)atomic_load(&shared.bytes) * 1e-9, took,
		     (double)atomic_load(&shared.bytes) * 1e-9 / took, threads);
	return wrong != 0 || different != 0 || tensors_differ || names_differ;
}
