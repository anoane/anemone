/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_entry.h: what a model folder provides the engine: its descriptor, its checkpoints and its entry, one constant
 * object <prefix>_model_entry the build lists. The descriptor is constant, from the model's own macros by designated
 * initializers; a checkpoint is one released checkpoint the code serves (a pack without a checkpoint word holds
 * checkpoint 0); a part is present exactly when its table is.
 */
#ifndef MODEL_ENTRY_H
#define MODEL_ENTRY_H

#include <stdint.h>

#include "engine/formats/exl3/exl3_descriptor.h"

#define MODEL_NO_TOKEN \
	UINT32_MAX /* in place of a token id a model has none of */

/* The prefill cone: decoder layer first_layer + j computes a prompt row only while its window still reaches a row a
 * later layer or the head reads. */
struct model_cone_numbers {
	uint32_t layer_count; /* decoder layers in the cone; 0: no cone */
	uint32_t first_layer; /* the cone's first layer */
	uint32_t window_behind; /* rows before its own a cone layer's row reads */
	uint32_t rows; /* a prompt's last rows that some cone layer reads: 1 + (layer_count - 1) window_behind */
};

/* The device draft and its measured cost priors: the model's own draft on these cards. */
struct model_draft_numbers {
	uint32_t least_positions,
		most_positions; /* draft_positions a plan admits; 0, 0: none */
	uint32_t block; /* positions a round proposes by default */
	uint32_t base_us, tail_us, row_us; /* the cost priors */
	uint32_t fixed_base_us, fixed_row_us; /* the fixed objective's */
};

/* The exact plan: how the reference arithmetic chunks a prompt's full rows, so the exact recipe reproduces it. */
struct model_exact_plan {
	uint32_t tail_from; /* fewer full rows the reference halves into chunks alone */
	uint32_t tail_rows; /* the tail program every plan takes */
	uint32_t tail_long_rows; /* the tail beside the longest */
	uint32_t tail_most_rows; /* a tail program's rows at most */
};

struct model_descriptor {
	const char *folder_name; /* --model, logs */
	const char *
		pack_model_name; /* a pack header's model name; packs store it */
	const char *
		config_model_type; /* config.json's model_type, an EXL3 map's architecture */
	uint32_t context_granule; /* a context limit is a multiple of it */
	uint32_t context_most; /* tokens a session may hold */
	uint32_t candidate_context; /* a context at or above it needs the candidate stage; 0: none */
	uint32_t kept_granule; /* a kept prefix ends on a multiple of it */
	uint32_t kept_lag; /* and at most so many rows behind its slot's reach; UINT32_MAX: any */
	uint32_t image_token_id; /* MODEL_NO_TOKEN without vision */
	struct model_cone_numbers cone;
	struct model_draft_numbers draft;
	struct model_exact_plan exact;
};

/* A converted pack of a checkpoint (tools/convert/make_pack.py), by what its header states: the digest covers the
 * digest of every extent, so no other weights have it. */
struct model_checkpoint_pack {
	uint64_t header_digest, file_byte_count;
};
/* One released checkpoint the code serves. Its stop set is the description's end token. */
struct model_checkpoint {
	const char *release;
	const char *display_name; /* help, the startup line */
	const char *
		prompt_format; /* its prompt format's name in the build's format list (models/model_prompt.h) */
	const struct exl3_established_pack
		*established; /* EXL3 packs whose quality is established */
	uint32_t established_count;
	const struct model_checkpoint_pack *packs; /* its converted packs */
	uint32_t pack_count;
};

struct model_program_operations; /* models/model_program.h */
struct step_model_numbers; /* engine/program/program_records.h: the step driver's numbers */
struct model_tensor_operations; /* models/model_tensor.h */
struct model_head_offload_operations; /* models/model_head_offload.h; NULL: the head stays on its stage card */
struct model_encoder_operations; /* models/model_encoder.h: the step side */
struct model_options_operations; /* models/model_options.h */
struct model_snapshot; /* models/model_snapshot.h: its published checkpoints */

struct model_entry {
	const struct model_descriptor *descriptor;
	const struct model_checkpoint
		*checkpoints; /* a pack none of them knows is taken as [0]'s */
	uint32_t checkpoint_count;
	const struct model_program_operations
		*program; /* required: the pipeline plan, arena and programs */
	const struct model_tensor_operations
		*tensor; /* NULL: pipeline splits only */
	const struct model_head_offload_operations
		*head_offload; /* NULL: the head stays on its stage card */
	const struct model_encoder_operations *encoder; /* NULL: text only */
	const struct model_options_operations
		*options; /* its knobs, split support and profiles */
	const struct exl3_descriptor_model *exl3; /* NULL: no EXL3 maps */
	const struct model_snapshot *snapshot; /* NULL: packs only */
	const struct step_model_numbers *
		step_numbers; /* required: the descriptor's kept granule and image token, the limits identity */
};

/* The step driver's numbers of an entry (step_driver_create); NULL for a NULL entry. */
const struct step_model_numbers *
model_step_numbers(const struct model_entry *entry);

#endif
