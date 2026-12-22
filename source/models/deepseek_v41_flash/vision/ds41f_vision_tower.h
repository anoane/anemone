/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_vision_tower.h: optional, complete official tower on one card. Absence preserves legacy text-only arenas.
 * Partial towers, wrong tensor types/shapes and a split placement are refused before opening a card.
 * Scratch is one serialized encoder; output spans/metadata are private to each session and snapshot identity.
 * A layer split has the tower and the sessions' rows on card 0, whose embedding they follow. A TP split with images
 * (ds41f_tp_vision.h) has the tower on one rank and the sessions' rows on every rank, which each embed their own.
 */
#ifndef DS41F_VISION_TOWER_H
#define DS41F_VISION_TOWER_H

#include <stdbool.h>

#include "engine/storage/load/loader.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "ds41f_vision.h"

#define DS41F_VISION_TOWER_TENSORS 266u /* the tower's and the projector's */
#define DS41F_VISION_TENSORS          \
	(DS41F_VISION_TOWER_TENSORS + \
	 DS41F_LAYERS) /* and a routing bias a layer */

/* One of the pack's DS41F_VISION_TENSORS: its place in the plan, its index in the pack and the layer whose routing
 * bias it is (DS41F_LAYERS: the tower's) */
struct ds41f_vision_tensor {
	struct linear_range *range;
	uint32_t pack_index;
	uint32_t layer;
};

struct ds41f_model_vision {
	struct ds41f_vision_weights weights;
	struct linear_range router_bias[DS41F_LAYERS];
	struct linear_range patches;
	struct linear_range scratch;
	struct linear_range encoded;
	struct linear_range session_embeddings;
	struct linear_range session_metadata;
	uint64_t session_embedding_stride;
	uint64_t text_arena_bytes;
	uint32_t session_rows; /* a session's window of embedding rows */
	uint32_t encoder_card; /* the tower's, its scratch's, patches' and encoded rows' */
	/* a TP split's: an image's rows on encoder_card, before they go to each rank's session_embeddings (its own
	 * arena's offsets below, rank_count ranks); empty and 0 on a layer split, which writes the session's rows */
	struct linear_range merged;
	uint32_t rank_count;
	uint64_t rank_embeddings[BACKEND_MAXIMUM_CARDS];
	uint64_t rank_metadata[BACKEND_MAXIMUM_CARDS];
	bool enabled;
};

/* Whether pack holds the tower; tensors of a partial one are refused. */
MUST_CHECK result_status
ds41f_vision_tower_present(const struct pack_record *pack, bool *present_out);
/* The index-th of the tower's tensors, checked against the official shapes: its range in vision to fill. */
MUST_CHECK result_status
ds41f_vision_tensor_find(const struct pack_record *pack, uint32_t index,
			 struct ds41f_model_vision *vision,
			 struct ds41f_vision_tensor *tensor_out);

MUST_CHECK result_status ds41f_model_vision_weights(
	const struct pack_record *pack, const struct load_layout *layout,
	const uint32_t *layer_cards, struct ds41f_model_vision *vision_out);
MUST_CHECK result_status
ds41f_model_vision_arena(struct ds41f_model_vision *vision, uint32_t sessions,
			 uint64_t arena_offset, uint64_t *arena_end_out);
/* The encoder's areas alone from arena_offset on: scratch, patches and encoded rows. */
MUST_CHECK result_status
ds41f_vision_encoder_arena(struct ds41f_model_vision *vision,
			   uint64_t arena_offset, uint64_t *arena_end_out);
/* The sessions' windows of session_rows rows and their records from arena_offset on. */
MUST_CHECK result_status ds41f_vision_session_arena(
	struct ds41f_model_vision *vision, uint32_t sessions,
	uint32_t session_rows, uint64_t arena_offset, uint64_t *arena_end_out);

#endif
