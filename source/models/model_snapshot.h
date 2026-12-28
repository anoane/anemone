/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_snapshot.h: a model served from its checkpoint as published: a folder of safetensors files and config.json.
 *
 * Contract:
 *   - struct model_snapshot is what a model says of its checkpoints: the units its tensors belong to (snapshot_pack.h)
 *     and where config.json holds the settings of its n-gram tables (a NULL object name: the model has none). The
 *     engine reads no other file of the folder and runs none of its code. Beside them, which record of a FITQ 2.0
 *     folder each matrix of its packs is (fitq2_pack.h; a NULL place: it takes none).
 *   - model_snapshot_open describes the pack the folder converts to (tools/convert/make_pack.py), the tokenizer's
 *     tables given as a pack carries them. The tables keep being tools/convert/front_end_tables.py's: they are not
 *     copied from the folder, and the pack holds them as given.
 *   - STATUS_UNSUPPORTED for a model without such a part or a config.json of another model_type. Every refusal leaves
 *     its reason in problem and pack_out untouched.
 */
#ifndef MODEL_SNAPSHOT_H
#define MODEL_SNAPSHOT_H

#include <stdint.h>

#include "common/status.h"
#include "engine/formats/fitq/fitq2_pack.h"
#include "engine/formats/snapshot/snapshot_pack.h"
#include "model_entry.h"

/* The names config.json gives the settings engram_constants.h needs. */
struct model_engram_keys {
	const char *object; /* the member that holds the others */
	const char *layers, *row_counts;
	const char *lookback, *head_count, *head_bytes;
	const char *smallest_range, *pad_token, *compressed_size;
};
struct model_snapshot {
	struct snapshot_model pack;
	struct model_engram_keys engram;
	struct fitq2_pack_model fitq2;
};

/* First user: the command line's model source. */
MUST_CHECK result_status model_snapshot_open(
	const struct model_entry *entry, const char *folder_path,
	const void *tables, uint64_t table_byte_count,
	struct snapshot_pack **pack_out, char problem[SNAPSHOT_PROBLEM_BYTES]);

#endif
