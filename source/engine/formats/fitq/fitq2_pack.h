/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_pack.h: a model's pack with matrices of a FITQ 2.0 folder in the place of its own, the folder unconverted.
 *
 * Contract:
 *   - fitq2_pack_build takes a pack of the original weights and an open container (fitq2_container.h) and describes the
 *     pack in which every matrix that fitq2_pack_model's place gives a record, in the units the request picks, is that
 *     record's: a quantized matrix as WEIGHT_FORMAT_FITQ2 stores it (exl3_storage.h), a BF16 one as BF16 rows
 *     (fitq2_rows.h). Everything else is the original's (overlay_pack.h). A unit left out, and a matrix place gives no
 *     record, thus keeps the original weights: which source a matrix has is a choice a unit, and of one that
 *     is not on demand by what it saves (enum fitq2_pack_rest). Nothing is written.
 *   - A matrix may be a run of a record's outputs: a fused record's halves are two matrices, each a strided cut of the
 *     record's tiles. The signs become FP16 +-1, a row's scale the record's unit times its s_row, as they are read.
 *   - The rows of an int8row table and of a plain8 matrix without output rotation are made while they are read, their
 *     scales and signs read here; a matrix rotated on both sides is made whole here (the index keys': 65,536 weights).
 *   - An n-gram table (the base's rows, UINT8 in blocks: engine/engram/engram.h) becomes a packedrow record's rows as
 *     the file has them, a ring and an FP16 scale each, laid into blocks while they are read; its tensor states the
 *     code and the unit.
 *   - The summary says how many matrices came from the container and how many bytes they hold: of the on-demand units,
 *     of the tables, and of the others.
 *   - Refused with the reason in problem: a record place names and the container lacks, one that is no packed or
 *     plain8 matrix of 128-blocks with input signs (of BF16 rows: none of the three above; of a table: no packedrow
 *     of 256 values a row), of other inputs or fewer
 *     outputs than the matrix; two records of one sign group that name different input signs; a scale that is no
 *     number; a shard it needs that is not in the folder or changed since the container was opened.
 */
#ifndef FITQ2_PACK_H
#define FITQ2_PACK_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/formats/fitq/fitq2_container.h"
#include "engine/formats/pack/pack.h"
#include "engine/formats/snapshot/snapshot_pack.h"

#define FITQ2_RECORD_NAME_BYTES 128u
#define FITQ2_SIGN_GROUPS 128u
#define FITQ2_OWN_SIGNS UINT32_MAX

/* What a matrix of the model's packs is in its containers: a record's outputs from first_output on. */
struct fitq2_source {
	char record[FITQ2_RECORD_NAME_BYTES];
	uint32_t first_output;
	/* Below FITQ2_SIGN_GROUPS: the kernels read the matrices of a group with one vector of input signs, so their
	 * records must name the same. FITQ2_OWN_SIGNS: the matrix is read with its own. */
	uint32_t sign_group;
	/* its launches read matrices of one source: enum fitq2_pack_rest does not part them */
	bool is_bound;
};
/* Of the units that are not on demand, which of the container's matrices a pack takes: every one; those whose record's
 * code has fewer bits than the base's bytes (a plain8 record and BF16 rows would take the room of the original's) and
 * the bound ones; or the first of these alone */
enum fitq2_pack_rest {
	FITQ2_PACK_REST_WHOLE,
	FITQ2_PACK_REST_NARROWER,
	FITQ2_PACK_REST_NARROWER_UNBOUND
};
/* What a model says of its FITQ 2.0 containers. */
struct fitq2_pack_model {
	const char *model_type; /* the containers' */
	struct fitq2_expert_shape experts;
	/* false: the containers hold no such matrix, or not one the engine takes from them */
	bool (*place)(const char *name, uint32_t name_byte_count,
		      struct fitq2_source *source_out);
};
struct fitq2_pack_request {
	const struct pack_record *base;
	const struct snapshot_pack *base_bytes; /* overlay_pack.h's */
	const struct fitq2_container *container;
	const char *folder;
	const struct fitq2_pack_model *model;
	const bool *unit_is_original; /* one a unit of the base; NULL: none is */
	enum fitq2_pack_rest rest;
};
struct fitq2_pack_share {
	uint32_t matrix_count; /* from the container */
	uint64_t byte_count; /* that these hold in the pack */
};
struct fitq2_pack_summary {
	struct fitq2_pack_share on_demand, tables,
		rest; /* by their units' kind */
	enum fitq2_code table_code; /* of the last table taken */
	uint32_t base_file_count; /* the base's files are the pack's first */
};

/* First user: the command line's --fitq2_dir. On failure pack_out and summary_out are untouched. */
MUST_CHECK result_status fitq2_pack_build(
	const struct fitq2_pack_request *request,
	struct snapshot_pack **pack_out, struct fitq2_pack_summary *summary_out,
	char problem[SNAPSHOT_PROBLEM_BYTES]);

#endif
