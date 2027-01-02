/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_check.h: the shards of a FITQ 2.0 folder against the digests of its manifest, once a file.
 *
 * Contract:
 *   - fitq2_shards_check reads every shard needed asks for and compares its SHA-256 with the manifest's; then it writes
 *     a line for it into the receipts file: the digest, the size, the time of the last change, the inode and the real
 *     path. A shard whose line is there is not read again: a file that was replaced or written to has another line.
 *   - thread_count threads read, a file each, past the page cache where the filesystem allows it.
 *   - A shard with another digest is STATUS_CORRUPT_PACK, one that cannot be read STATUS_INPUT_OUTPUT_ERROR, each named
 *     in problem; the shards found right before keep their lines.
 *   - A receipts file that cannot be read or written is no error (receipts_kept is false): the next start checks again.
 *     receipts_path NULL: none is kept. Its folder is made, with every parent it lacks.
 */
#ifndef FITQ2_CHECK_H
#define FITQ2_CHECK_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/formats/fitq/fitq2_container.h"

struct fitq2_check_request {
	const struct fitq2_container *container;
	const char *folder;
	const bool *needed; /* one a shard; NULL: every shard that is there */
	const char *receipts_path;
	uint32_t thread_count;
};
struct fitq2_check_summary {
	uint32_t read_count, known_count; /* shards */
	uint64_t read_bytes;
	bool receipts_kept;
};

/* First user: the command line's --fitq2_dir. On failure summary_out is untouched. */
MUST_CHECK result_status
fitq2_shards_check(const struct fitq2_check_request *request,
		   struct fitq2_check_summary *summary_out,
		   char problem[FITQ2_PROBLEM_BYTES]);

/* Read the whole open shard or manifest with a single aligned buffer. */
MUST_CHECK result_status
fitq2_file_digest(int descriptor, uint64_t byte_count,
		  unsigned char digest[SHA256_DIGEST_BYTES]);
#endif
