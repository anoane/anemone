/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * overlay_pack.h: a pack some of whose tensors come from other files than the rest, described without being written.
 *
 * Contract:
 *   - overlay_pack_build takes a base, an open pack and where its bytes come from, and tensors that take the place of
 *     the base's of the same names in another form: another weight format, size and source. The result has the base's
 *     units, extents and names. An extent none of whose tensors is replaced is the base's, its digest too; any other
 *     is laid out anew, its tensors in the base's order, and its digest is 0, for the reader to learn
 *     (engine/storage/io/storage_snapshot.h, which reads the result).
 *   - What a tensor comes from is thus said tensor by tensor, and nothing here knows a format's meaning: whoever makes
 *     the replacements (engine/formats/fitq/fitq2_pack.h) says from which bytes of which file each is made, as
 *     segments counted from the tensor's beginning.
 *   - A replacement is of the base's kind: a quantized matrix for a quantized one, plain rows for plain rows of the
 *     same element type and size. The rows of an n-gram table (UINT8 [blocks, PACK_BLOCK_BYTES],
 *     engine/engram/engram.h) alone may take other blocks: their rows in a code, bits_per_weight and row_unit_bits as
 *     pack_tensor has them.
 *   - The base's files come first in the result, then the request's; the result owns its own names of them and keeps
 *     nothing of the base or the request.
 *   - Refused with STATUS_CORRUPT_PACK and the reason in problem: replacements that are not sorted by name, one the
 *     base has no tensor for or has as no matrix of that shape, segments beyond their tensor or out of order, a file
 *     that is none.
 */
#ifndef OVERLAY_PACK_H
#define OVERLAY_PACK_H

#include <stdint.h>

#include "common/status.h"
#include "engine/formats/pack/pack.h"
#include "engine/formats/snapshot/snapshot_pack.h"

struct overlay_tensor {
	const char *name; /* not NUL-terminated */
	uint32_t name_byte_count;
	uint32_t weight_format; /* enum weight_format_code, a matrix's */
	uint32_t outputs, inputs, bits_per_weight;
	uint32_t row_unit_bits; /* pack_tensor's: a table's rows alone */
	uint64_t byte_count;
	uint32_t first_segment, segment_count; /* of the request's */
};
struct overlay_request {
	const struct pack_record *base;
	const struct snapshot_pack *base_bytes; /* described as the base */
	const char *const *paths; /* the replacements' files */
	uint32_t path_count;
	const struct overlay_tensor *tensors; /* by name, as a pack's */
	uint32_t tensor_count, segment_count;
	/* byte_offset from their tensor's beginning, file_index among paths (SNAPSHOT_TABLE_ROWS': among tables); the
	 * extents are the builder's */
	const struct snapshot_segment *segments;
	const struct snapshot_table *tables; /* their files among paths */
	uint32_t table_count;
	/* what SNAPSHOT_MEMORY_BYTES' file_offset and SNAPSHOT_BYTE_ROWS' memory_offset count from; copied */
	const void *memory;
	uint64_t memory_byte_count;
};

/* First user: the command line's FITQ 2.0 folder. On failure pack_out is untouched. */
MUST_CHECK result_status overlay_pack_build(
	const struct overlay_request *request, struct snapshot_pack **pack_out,
	char problem[SNAPSHOT_PROBLEM_BYTES]);

/* A converted pack's file as a base's bytes: every byte the file's. On failure pack_out is untouched. */
MUST_CHECK result_status
snapshot_pack_of_file(const char *path, struct snapshot_pack **pack_out,
		      char problem[SNAPSHOT_PROBLEM_BYTES]);
/* One more place of a file's bytes: a read of that copy (1 to STORAGE_MAXIMUM_COPIES - 1) takes the file there, and
 * every file given no place for it at copy 0's. A path that is no regular file of the file's size is
 * STATUS_CORRUPT_PACK, with the reason in problem; that the bytes are the same is the caller's word. */
MUST_CHECK result_status
snapshot_pack_locate(struct snapshot_pack *pack, uint32_t copy, uint32_t file,
		     const char *path, char problem[SNAPSHOT_PROBLEM_BYTES]);

#endif
