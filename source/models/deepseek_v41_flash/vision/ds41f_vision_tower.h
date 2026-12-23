/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_vision_tower.h: optional, complete official tower on one card. Absence preserves legacy text-only arenas.
 * Partial towers, wrong tensor types/shapes and a split placement are refused before opening a card.
 * Scratch is one serialized encoder; output spans/metadata are private to each session and snapshot identity.
 * A layer split has the sessions' rows on card 0, whose embedding they follow, and the tower where the layout puts it:
 * there too, or on another card, from which the step driver carries each image's rows to card 0 (step_images.c), as
 * from a TP split's tower (ds41f_tp_vision.h) to its ranks, which each embed their own.
 */
#ifndef DS41F_VISION_TOWER_H
#define DS41F_VISION_TOWER_H

#include <stdbool.h>

#include "engine/program/program_records.h"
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
	/* an image's rows on encoder_card, before they go to the session_embeddings of the first rank_count cards
	 * (their own arenas' offsets below): a TP split's ranks, or card 0 of a layer split whose tower is on another
	 * card. Empty and 0 where the tower shares card 0 with the sessions' rows and writes them itself */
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
/* The fewest rows a session's window holds in a plan of steps of row_capacity rows: the images the widest step can
 * reach at once (the one its first row lies in, those that begin in its rows) and the rest of the window an image that
 * does not fit its end leaves. */
uint32_t ds41f_vision_session_rows_least(uint32_t row_capacity);
/* A layer split's areas on card from arena_offset on, its cards one after another: the encoder's on encoder_card, the
 * sessions' on card 0, windows of limits' image_rows (0: DS41F_VISION_SESSION_ROWS); none on the others. */
MUST_CHECK result_status
ds41f_model_vision_arena(struct ds41f_model_vision *vision, uint32_t card,
			 const struct program_limits *limits,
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
