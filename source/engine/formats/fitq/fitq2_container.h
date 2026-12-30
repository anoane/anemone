/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_container.h: what a FITQ 2.0 folder (container version 2: fitq_manifest.json beside safetensors shards) holds,
 * and where. Written from the format's FORMAT.md (github.com/Morrowmake/fitq, 2.0.2) alone.
 *
 * Contract:
 *   - fitq2_container_open reads the manifest and the shards' headers and no tensor byte. It checks the manifest's
 *     signature and its weights_sha256, every record against its kind's rules, every shard's size and header against
 *     the manifest, and the dtype, the shape and the place of every part.
 *   - A partial folder is accepted only with the model's expert shape, for its complete set of routed experts and
 *     their input signs. Its declared layers, tensors and shards must all be present. No trim or ends are accepted.
 *   - A full manifest can name absent shards. Their is_present is false and their parts have byte_offset zero.
 *     A reader that needs one of them refuses. Every other file that differs is an error.
 *   - It refuses, with the reason in problem: STATUS_UNSUPPORTED for a part of a model (partial, trim), a required
 *     feature, another container version, and a kind or a code that version 2 does not have (version 1's t2 to t6
 *     among them); STATUS_CORRUPT_PACK for what contradicts the format or a digest; STATUS_INPUT_OUTPUT_ERROR for a
 *     file that cannot be read.
 *   - The tensors' own digests are the loader's to check, a record at a time: sha256 is over the record's parts from
 *     the last one it has to the first.
 *   - meta.source_files are not looked at: nothing here is read from them.
 *   - Records are sorted by name. The container owns its names until fitq2_container_close, which accepts an all-zero
 *     one; after open it is only read, by any thread.
 */
#ifndef FITQ2_CONTAINER_H
#define FITQ2_CONTAINER_H

#include <stdbool.h>
#include <stdint.h>

#include "common/sha256.h"
#include "common/status.h"
#include "engine/formats/fitq/fitq2_codes.h"

#define FITQ2_PROBLEM_BYTES \
	512u /* of the line that says why a folder is refused */
#define FITQ2_NO_RECORD UINT32_MAX
#define FITQ2_NO_LAYER (-1)

enum fitq2_kind {
	FITQ2_PACKED, /* a matrix in one of the fifteen codes */
	FITQ2_PLAIN8, /* a matrix of bytes u, the value u - 128 */
	FITQ2_INT8ROW, /* a table of rows of bytes, an FP16 scale a row */
	FITQ2_PACKEDROW, /* a table of rows of rings, an FP16 scale a row */
	FITQ2_EXACT, /* a tensor in its own dtype */
	FITQ2_SIGNS, /* the input signs of one or more matrices: 1 is minus, the lowest bit of a uint32 first */
	FITQ2_KINDS
};

/* A record's parts. Its values: streams (packed: tiles [inputs / 16][outputs / 16][words]; packedrow: rows of rings), q
 * (plain8 and int8row: bytes [outputs][inputs]), an exact tensor's data, the signs' bits. Its scales: s_row (a matrix:
 * FP32[outputs]) or scales (a table: FP16[outputs]). Its output signs, bits as the input signs', where rot_out is above
 * 1. */
enum fitq2_part {
	FITQ2_PART_VALUES,
	FITQ2_PART_SCALES,
	FITQ2_PART_OUT_SIGNS,
	FITQ2_PARTS
};

struct fitq2_shard {
	const char *file_name; /* in the folder */
	uint64_t byte_count;
	unsigned char sha256[SHA256_DIGEST_BYTES];
	bool is_present;
};

struct fitq2_place {
	uint64_t byte_offset; /* in the shard's file */
	uint64_t byte_count; /* 0: the record has no such part */
};

struct fitq2_record {
	const char *name;
	const char *
		dtype; /* of an exact tensor, as safetensors spells it; NULL for the other kinds */
	enum fitq2_kind kind;
	enum fitq2_code
		code; /* packed and packedrow; FITQ2_CODES for the others */
	int32_t layer; /* FITQ2_NO_LAYER: none */
	uint32_t shard;
	/* A matrix's outputs and inputs, a table's rows and their width; signs: 1 and their count; an exact tensor: its
	 * first dimension and the others' product */
	uint32_t outputs, inputs;
	uint32_t rot_in,
		rot_out; /* 1: not rotated; signs: rot_in is their block */
	float unit; /* packed and packedrow; 1 for the others */
	uint32_t sign_in; /* the record of a matrix's input signs; FITQ2_NO_RECORD where rot_in is 1 */
	struct fitq2_place parts[FITQ2_PARTS];
	unsigned char sha256[SHA256_DIGEST_BYTES];
};

struct fitq2_container {
	char *manifest; /* the text the names lie in */
	struct fitq2_shard *shards;
	struct fitq2_record *records;
	uint32_t shard_count, record_count;
	uint32_t a8_block_size; /* an activation block's inputs; 0: the whole row is one */
	const char *model_type; /* meta.model's; NULL where it names none */
	unsigned char weights_sha256[SHA256_DIGEST_BYTES];
};

struct fitq2_expert_shape {
	const char *module; /* NULL without support for an experts-only folder */
	uint32_t layers, per_layer, hidden, inner;
};

/* First user: the pack over a FITQ 2.0 folder (fitq2_pack.h). On failure container_out is untouched. */
MUST_CHECK result_status fitq2_container_open(
	const char *folder_path, const struct fitq2_expert_shape *experts,
	struct fitq2_container *container_out,
	char problem[FITQ2_PROBLEM_BYTES]);
void fitq2_container_close(struct fitq2_container *container);
/* What the values of its matrices in a code (FITQ2_PACKED) hold in all, in thousandths of a bit a weight; 0: it has
 * none */
uint32_t fitq2_container_millibits(const struct fitq2_container *container);
/* The record of a name, or NULL */
const struct fitq2_record *
fitq2_container_find(const struct fitq2_container *container, const char *name);

#endif
