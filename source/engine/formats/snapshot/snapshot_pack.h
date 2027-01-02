/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * snapshot_pack.h: the pack a checkpoint's safetensors folder converts to, described without being written.
 *
 * Contract:
 *   - snapshot_pack_build lays the folder's tensors out exactly as tools/convert/make_pack.py does: the same units,
 *     extents, tensor records and names at the same offsets. The result holds block 0 and the tables, and for every
 *     other byte of that file where it comes from: SEGMENTS, sorted by their place in the pack and disjoint; a byte
 *     no segment holds is zero. engine/storage/io/storage_snapshot.h reads the pack through them.
 *   - What belongs to a model, the names of its tensors and the order of its units, is struct snapshot_model: place
 *     says for each name which unit of which block of which group holds it. Groups run in order, a group's blocks from
 *     0, and a block's stage unit before its experts from 0. An n-gram table is the two tensors place calls its values
 *     and its scales.
 *   - Bytes no file stores, the tokenizer's tables and the constants of the n-gram hashing, are the caller's
 *     (struct snapshot_derived) and are copied. The tensor table_units_name of the constants, the unit of each table,
 *     is the builder's.
 *   - The checkpoint states no digests. An extent made of derived bytes has its digest; every other holds 0, which a
 *     reader's description says (lacks_digests), so the tables' and the header's digest are of this provisional form
 *     and become the converted pack's once the loader has learned the extents' (pack_digests_learn).
 *   - Refused with STATUS_CORRUPT_PACK and the reason in problem: a name place does not take; a group, block or
 *     expert that is missing, blocks of a group with different numbers of experts; a quantized weight without its
 *     scales, scales without their weight, a size its format does not store; a table that is not float8 values with
 *     scales, or not one of table_layers.
 */
#ifndef SNAPSHOT_PACK_H
#define SNAPSHOT_PACK_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/formats/pack/pack.h"
#include "engine/formats/snapshot/safetensors.h"

#define SNAPSHOT_TABLES_MOST 8u

enum snapshot_role {
	SNAPSHOT_NO_ROLE, /* no rule takes the name */
	SNAPSHOT_STAGE, /* of the stage unit of a block */
	SNAPSHOT_EXPERT, /* of one of its on-demand units */
	SNAPSHOT_TABLE_VALUES, /* of the n-gram table of layer block */
	SNAPSHOT_TABLE_SCALES
};
struct snapshot_place {
	enum snapshot_role role;
	uint32_t group, block, expert; /* block 0 in a group of one block */
};
struct snapshot_model {
	const char *pack_name; /* the model_name of its packs */
	uint32_t group_count;
	uint32_t layer_group; /* the group whose blocks are the layers */
	struct snapshot_place (*place)(const char *name,
				       uint32_t name_byte_count);
};

struct snapshot_derived {
	const char *name;
	const void *bytes;
	uint64_t byte_count;
	uint32_t element_type; /* enum pack_element_type */
	uint32_t dimension_count;
	uint32_t dimensions[PACK_MAXIMUM_DIMENSIONS];
};
struct snapshot_request {
	const struct snapshot_model *model;
	struct snapshot_derived
		front_end; /* a unit of its own behind the model's */
	const uint32_t *table_layers; /* the tables in the order of their units */
	uint32_t table_count; /* 0: the folder stores none */
	const struct snapshot_derived
		*constants; /* of the last unit, table units excluded */
	uint32_t constant_count;
	const char *table_units_name;
};

enum snapshot_segment_kind {
	SNAPSHOT_FILE_BYTES, /* as the file has them */
	SNAPSHOT_FILE_SCALES, /* the same, refused when one is no number */
	SNAPSHOT_MEMORY_BYTES, /* file_offset into snapshot_pack.memory */
	SNAPSHOT_E2M1_CODES, /* these three by tiles: checkpoint_layout.h */
	SNAPSHOT_E2M1_SCALES,
	SNAPSHOT_E4M3_CODES,
	SNAPSHOT_TABLE_ROWS, /* file_index: the table's */
	SNAPSHOT_FITQ2_TILES, /* a matrix's, in the cards' order: fitq2_order.h */
	/* FP16 +-1 from a bit each, 1 for minus, a word's lowest first */
	SNAPSHOT_SIGN_BITS,
	SNAPSHOT_SCALED_FLOATS, /* FP32, each times factor */
	SNAPSHOT_BYTE_ROWS /* rows of bfloat16 from bytes: fitq2_rows.h */
};
struct snapshot_segment {
	uint64_t byte_offset, byte_count; /* in the pack */
	uint64_t file_offset;
	/* SNAPSHOT_BYTE_ROWS': in snapshot_pack.memory float32 [rows], their scales, then, where the rows are turned
	 * back, float32 [input_size], their input signs */
	uint64_t memory_offset;
	uint32_t file_index;
	uint32_t input_size; /* of a matrix kept by tiles or cells */
	enum snapshot_segment_kind kind;
	uint32_t extent_index;
	uint32_t stored_width, row_bytes; /* SNAPSHOT_FITQ2_TILES' */
	float factor; /* SNAPSHOT_SCALED_FLOATS' */
	bool is_turned;
};
struct snapshot_table {
	uint64_t row_count;
	uint64_t values_offset, scales_offset; /* in their files */
	uint32_t values_file, scales_file;
	uint32_t value_bytes, scale_bytes; /* of a row */
};
/* Where a further copy of the pack finds a file (snapshot_pack_locate, overlay_pack.h); path NULL: at copy 0's place */
struct snapshot_location {
	char *path;
	uint64_t device, inode;
};
struct snapshot_pack {
	struct storage_roles preferred;
	struct safetensors_folder folder;
	/* A flat pack supplying the host tables under an overlay, for the two storage stages. Zero otherwise. */
	struct pack_header table_source;
	/* further copies: [copy - 1][file], copy_count - 1 of them in use; NULL and 0 for none */
	struct snapshot_location *locations;
	uint32_t copy_count;
	unsigned char *memory; /* block 0, the tables, then the derived extents */
	uint64_t memory_byte_count;
	uint64_t byte_count; /* of the pack */
	struct snapshot_segment *segments;
	uint32_t segment_count;
	uint32_t matrix_count;
	struct snapshot_table tables[SNAPSHOT_TABLES_MOST];
	uint32_t table_count;
};

/* First user: the command line's snapshot source. The pack takes *folder over, which is empty afterwards, whatever
 * the status. On failure pack_out is untouched. */
MUST_CHECK result_status snapshot_pack_build(
	struct safetensors_folder *folder,
	const struct snapshot_request *request, struct snapshot_pack **pack_out,
	char problem[SNAPSHOT_PROBLEM_BYTES]);
void snapshot_pack_free(struct snapshot_pack *pack); /* accepts NULL */

#endif
