/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_vision_tower.c: weights already packed verbatim by the vision stage unit; shapes pinned to config.json. */
#include "ds41f_vision_tower.h"

#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "common/hooks.h"

#define VISION_NAME_CAPACITY 128
#define VISION_MATRIX_DIMENSIONS 2u
#define VISION_LAYER_WEIGHT_COUNT 8u
#define VISION_GLOBAL_WEIGHT_COUNT 10u
#define VISION_NORM_WEIGHT_ELEMENT PACK_ELEMENT_TYPE_COUNT

struct vision_tensor_rule {
	const char *name;
	uint32_t output_width;
	uint32_t input_width;
	uint32_t element_type;
};

#define VISION_WIDTH DS41F_VISION_MAXIMUM_WIDTH
#define VISION_LANGUAGE DS41F_VISION_MAXIMUM_LANGUAGE_WIDTH
#define VISION_PATCH_WIDTH                                 \
	(DS41F_VISION_CHANNELS * DS41F_VISION_PATCH_SIZE * \
	 DS41F_VISION_PATCH_SIZE)
#define VISION_UNFOLDED                                 \
	(VISION_WIDTH * DS41F_VISION_DOWNSAMPLE_RATIO * \
	 DS41F_VISION_DOWNSAMPLE_RATIO)
static const struct vision_tensor_rule global_rules[VISION_GLOBAL_WEIGHT_COUNT] = {
	{ "vision.patch_embed.proj.weight", VISION_WIDTH, VISION_PATCH_WIDTH,
	  PACK_ELEMENT_BFLOAT16 },
	{ "vision.patch_embed.proj.bias", VISION_WIDTH, 0,
	  PACK_ELEMENT_BFLOAT16 },
	{ "vision.norm.weight", VISION_WIDTH, 0, VISION_NORM_WEIGHT_ELEMENT },
	{ "aligner.w1.weight", VISION_LANGUAGE, VISION_UNFOLDED,
	  PACK_ELEMENT_BFLOAT16 },
	{ "aligner.w1.bias", VISION_LANGUAGE, 0, PACK_ELEMENT_BFLOAT16 },
	{ "aligner.w2.weight", VISION_LANGUAGE, VISION_LANGUAGE,
	  PACK_ELEMENT_BFLOAT16 },
	{ "aligner.w2.bias", VISION_LANGUAGE, 0, PACK_ELEMENT_BFLOAT16 },
	{ "image_start", VISION_LANGUAGE, 0, PACK_ELEMENT_BFLOAT16 },
	{ "image_newline", VISION_LANGUAGE, 0, PACK_ELEMENT_BFLOAT16 },
	{ "image_end", VISION_LANGUAGE, 0, PACK_ELEMENT_BFLOAT16 }
};
static const struct vision_tensor_rule layer_rules[VISION_LAYER_WEIGHT_COUNT] = {
	{ "norm1.weight", VISION_WIDTH, 0, VISION_NORM_WEIGHT_ELEMENT },
	{ "attn.wqkv.weight", DS41F_VISION_QKV_COMPONENTS * VISION_WIDTH,
	  VISION_WIDTH, PACK_ELEMENT_BFLOAT16 },
	{ "attn.wqkv.bias", DS41F_VISION_QKV_COMPONENTS * VISION_WIDTH, 0,
	  PACK_ELEMENT_BFLOAT16 },
	{ "attn.wo.weight", VISION_WIDTH, VISION_WIDTH, PACK_ELEMENT_BFLOAT16 },
	{ "attn.wo.bias", VISION_WIDTH, 0, PACK_ELEMENT_BFLOAT16 },
	{ "norm2.weight", VISION_WIDTH, 0, VISION_NORM_WEIGHT_ELEMENT },
	{ "mlp.w1.weight",
	  DS41F_VISION_GATE_COMPONENTS * DS41F_VISION_MAXIMUM_INTERMEDIATE,
	  VISION_WIDTH, PACK_ELEMENT_BFLOAT16 },
	{ "mlp.w2.weight", VISION_WIDTH, DS41F_VISION_MAXIMUM_INTERMEDIATE,
	  PACK_ELEMENT_BFLOAT16 }
};
static const struct vision_tensor_rule bias_rule = { "ffn.gate.bias_vl",
						     DS41F_EXPERTS, 0,
						     PACK_ELEMENT_FLOAT32 };
_Static_assert(DS41F_VISION_TENSORS ==
			       DS41F_VISION_TOWER_TENSORS + DS41F_LAYERS &&
		       DS41F_VISION_TOWER_TENSORS ==
			       VISION_GLOBAL_WEIGHT_COUNT +
				       DS41F_VISION_MAXIMUM_LAYERS *
					       VISION_LAYER_WEIGHT_COUNT,
	       "the tower's tensors and each layer's bias");

/* The index-th tensor's range in vision (ds41f_vision_tensor_find's order) */
static struct linear_range *tensor_range(struct ds41f_model_vision *vision,
					 uint32_t index)
{
	struct ds41f_vision_weights *const weights = &vision->weights;
	struct linear_range *const globals[VISION_GLOBAL_WEIGHT_COUNT] = {
		&weights->patch,	   &weights->patch_bias,
		&weights->final_norm,	   &weights->projector1,
		&weights->projector1_bias, &weights->projector2,
		&weights->projector2_bias, &weights->image_start,
		&weights->image_newline,   &weights->image_end
	};
	if (index < VISION_GLOBAL_WEIGHT_COUNT)
		return globals[index];
	if (index >= DS41F_VISION_TOWER_TENSORS)
		return &vision->router_bias[index - DS41F_VISION_TOWER_TENSORS];
	struct ds41f_vision_layer_weights *const layer =
		&weights->layers[(index - VISION_GLOBAL_WEIGHT_COUNT) /
				 VISION_LAYER_WEIGHT_COUNT];
	struct linear_range *const ranges[VISION_LAYER_WEIGHT_COUNT] = {
		&layer->norm1,
		&layer->qkv,
		&layer->qkv_bias,
		&layer->attention_output,
		&layer->attention_output_bias,
		&layer->norm2,
		&layer->gate_up,
		&layer->down
	};
	return ranges[(index - VISION_GLOBAL_WEIGHT_COUNT) %
		      VISION_LAYER_WEIGHT_COUNT];
}

result_status ds41f_vision_tensor_find(const struct pack_record *pack,
				       uint32_t index,
				       struct ds41f_model_vision *vision,
				       struct ds41f_vision_tensor *tensor_out)
{
	if (pack == NULL || vision == NULL || tensor_out == NULL ||
	    index >= DS41F_VISION_TENSORS)
		return STATUS_INVALID_ARGUMENT;
	const bool is_global = index < VISION_GLOBAL_WEIGHT_COUNT,
		   is_bias = index >= DS41F_VISION_TOWER_TENSORS;
	const uint32_t in_layers = index - VISION_GLOBAL_WEIGHT_COUNT;
	const struct vision_tensor_rule *const rule =
		is_global ? &global_rules[index] :
		is_bias	  ? &bias_rule :
			    &layer_rules[in_layers % VISION_LAYER_WEIGHT_COUNT];
	char name[VISION_NAME_CAPACITY];
	const int count =
		is_global ? snprintf(name, sizeof(name), "%s", rule->name) :
		is_bias	  ? snprintf(name, sizeof(name), "layers.%u.%s",
				     index - DS41F_VISION_TOWER_TENSORS,
				     rule->name) :
			    snprintf(name, sizeof(name), "vision.blocks.%u.%s",
				     in_layers / VISION_LAYER_WEIGHT_COUNT,
				     rule->name);
	const uint32_t found =
		count > 0 && count < VISION_NAME_CAPACITY ?
			pack_find_tensor(pack, name, (uint32_t)count) :
			PACK_NOT_FOUND;
	if (found == PACK_NOT_FOUND) {
		LOG_ERROR("vision: missing tensor %s", name);
		return STATUS_CORRUPT_PACK;
	}
	const struct pack_tensor *const tensor = &pack_tensors_of(pack)[found];
	const bool element_matches =
		rule->element_type == VISION_NORM_WEIGHT_ELEMENT ?
			tensor->element_type == PACK_ELEMENT_FLOAT32 ||
				tensor->element_type == PACK_ELEMENT_BFLOAT16 :
			tensor->element_type == rule->element_type;
	if (!element_matches || tensor->weight_format != WEIGHT_FORMAT_NONE ||
	    tensor->bits_per_weight != 0 ||
	    tensor->dimension_count !=
		    (rule->input_width == 0 ? 1u : VISION_MATRIX_DIMENSIONS) ||
	    tensor->dimensions[0] != rule->output_width ||
	    tensor->dimensions[1] != rule->input_width) {
		LOG_ERROR("vision: tensor %s has an incompatible type or shape",
			  name);
		return STATUS_CORRUPT_PACK;
	}
	*tensor_out = (struct ds41f_vision_tensor){
		.range = tensor_range(vision, index),
		.pack_index = found,
		.layer = is_bias ? index - DS41F_VISION_TOWER_TENSORS :
				   DS41F_LAYERS
	};
	return STATUS_OK;
}

result_status ds41f_vision_tower_present(const struct pack_record *pack,
					 bool *present_out)
{
	if (pack == NULL || present_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	const char *const first = global_rules[0].name;
	*present_out = pack_find_tensor(pack, first, (uint32_t)strlen(first)) !=
		       PACK_NOT_FOUND;
	static const char *const prefixes[] = { "vision.", "aligner.",
						"image_" };
	const struct pack_tensor *const tensors = pack_tensors_of(pack);
	const char *const names = pack_name_bytes_of(pack);
	for (uint32_t index = 0;
	     !*present_out && index < pack_header_of(pack)->tensor_count;
	     index++) {
		const char *const name =
			names + tensors[index].name_byte_offset;
		for (uint32_t prefix = 0;
		     prefix < sizeof(prefixes) / sizeof(prefixes[0]);
		     prefix++) {
			const size_t size = strlen(prefixes[prefix]);
			if (tensors[index].name_byte_count >= size &&
			    memcmp(name, prefixes[prefix], size) == 0) {
				LOG_ERROR(
					"vision: a partial tower has no patch projection");
				return STATUS_CORRUPT_PACK;
			}
		}
	}
	return STATUS_OK;
}

/* The card layout gave the pack's tensor: the tower's first one names the whole tower's */
MUST_CHECK static result_status card_of(const struct pack_record *pack,
					const struct load_layout *layout,
					const struct ds41f_vision_tensor *found,
					uint32_t *card_out)
{
	const uint32_t extent =
		pack_tensors_of(pack)[found->pack_index].extent_index;
	if (extent >= layout->extent_count)
		return STATUS_CORRUPT_PACK;
	*card_out = layout->card_of_extent[extent];
	return STATUS_OK;
}

/* The range of the pack's tensor where layout placed its extent, which must be on card */
MUST_CHECK static result_status place(const struct pack_record *pack,
				      const struct load_layout *layout,
				      const struct ds41f_vision_tensor *found,
				      uint32_t card)
{
	const struct pack_tensor *const tensor =
		&pack_tensors_of(pack)[found->pack_index];
	const uint32_t extent = tensor->extent_index;
	if (extent >= layout->extent_count)
		return STATUS_CORRUPT_PACK;
	const uint64_t start = layout->byte_offset_of_extent[extent];
	if (card >= layout->card_count ||
	    layout->card_of_extent[extent] != card) {
		LOG_ERROR("vision: tensor %" PRIu32
			  " of the pack is not on its required card %" PRIu32,
			  found->pack_index, card);
		return STATUS_UNSUPPORTED;
	}
	if (tensor->byte_offset_in_extent > UINT64_MAX - start) {
		return STATUS_CORRUPT_PACK;
	}
	const uint64_t offset = start + tensor->byte_offset_in_extent;
	if (offset % DS41F_VISION_ALIGNMENT != 0 ||
	    offset > layout->card_byte_count[card] ||
	    tensor->byte_count > layout->card_byte_count[card] - offset) {
		return STATUS_CORRUPT_PACK;
	}
	*found->range =
		(struct linear_range){ .byte_offset = offset,
				       .byte_count = tensor->byte_count };
	return STATUS_OK;
}

result_status ds41f_model_vision_weights(const struct pack_record *pack,
					 const struct load_layout *layout,
					 const uint32_t *layer_cards,
					 struct ds41f_model_vision *vision_out)
{
	if (pack == NULL || layout == NULL || layer_cards == NULL ||
	    vision_out == NULL || layout->card_count == 0 ||
	    layout->card_count > BACKEND_MAXIMUM_CARDS ||
	    layout->byte_offset_of_extent == NULL ||
	    layout->card_of_extent == NULL ||
	    layout->extent_count != pack_header_of(pack)->extent_count) {
		return STATUS_INVALID_ARGUMENT;
	}
	struct ds41f_model_vision vision = { 0 };
	bool present = false;
	result_status status = ds41f_vision_tower_present(pack, &present);
	for (uint32_t index = 0;
	     present && index < DS41F_VISION_TENSORS && status == STATUS_OK;
	     index++) {
		struct ds41f_vision_tensor tensor;
		status =
			ds41f_vision_tensor_find(pack, index, &vision, &tensor);
		if (status == STATUS_OK && index == 0)
			status = card_of(pack, layout, &tensor,
					 &vision.encoder_card);
		if (status == STATUS_OK)
			status = place(pack, layout, &tensor,
				       tensor.layer < DS41F_LAYERS ?
					       layer_cards[tensor.layer] :
					       vision.encoder_card);
	}
	if (status == STATUS_OK) {
		vision.enabled = present;
		*vision_out = vision;
	}
	return status;
}

/* All sizes are bounded by configuration; only the caller's starting offset can approach UINT64_MAX. */
static bool take(struct linear_range *range, uint64_t *next, uint64_t bytes)
{
	const uint64_t aligned = (bytes + DS41F_VISION_ALIGNMENT - 1u) /
				 DS41F_VISION_ALIGNMENT *
				 DS41F_VISION_ALIGNMENT;
	if (aligned > UINT64_MAX - *next) {
		return false;
	}
	*range = (struct linear_range){ .byte_offset = *next,
					.byte_count = bytes };
	*next += aligned;
	return true;
}

#define EMBEDDING_CARD 0u /* a layer split's, which takes the image rows in */
#define VISION_OUTPUT_BYTES                      \
	((uint64_t)DS41F_VISION_MAXIMUM_TOKENS * \
	 DS41F_VISION_MAXIMUM_LANGUAGE_WIDTH *   \
	 DS41F_VISION_BFLOAT16_BYTES) /* an image of the most tokens */
/* A rectangular maximum supplies the longest legal sequence and hence bounds every scratch array.
 * 3 x 3063 patches gives 1 x 1021 cells, exactly 1024 language tokens. */
#define VISION_MAXIMUM_GRID_HEIGHT 3u
#define VISION_MAXIMUM_GRID_WIDTH 3063u

result_status ds41f_vision_encoder_arena(struct ds41f_model_vision *vision,
					 uint64_t arena_offset,
					 uint64_t *arena_end_out)
{
	if (vision == NULL || arena_end_out == NULL ||
	    arena_offset % DS41F_VISION_ALIGNMENT != 0)
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_model_vision prepared = *vision;
	const struct ds41f_vision_config config =
		ds41f_vision_official_config();
	struct ds41f_vision_scratch scratch;
	const result_status status = ds41f_vision_scratch_plan(
		&config, VISION_MAXIMUM_GRID_HEIGHT, VISION_MAXIMUM_GRID_WIDTH,
		arena_offset, &scratch);
	if (status != STATUS_OK)
		return status;
	uint64_t next = arena_offset;
	const uint64_t patch_bytes =
		(uint64_t)DS41F_VISION_MAXIMUM_PATCHES * DS41F_VISION_CHANNELS *
		DS41F_VISION_PATCH_SIZE * DS41F_VISION_PATCH_SIZE *
		DS41F_VISION_BFLOAT16_BYTES;
	if (!take(&prepared.scratch, &next, scratch.byte_count) ||
	    !take(&prepared.patches, &next, patch_bytes) ||
	    !take(&prepared.encoded, &next, VISION_OUTPUT_BYTES))
		return STATUS_INVALID_ARGUMENT;
	*vision = prepared;
	*arena_end_out = next;
	return STATUS_OK;
}

result_status ds41f_vision_session_arena(struct ds41f_model_vision *vision,
					 uint32_t sessions,
					 uint32_t session_rows,
					 uint64_t arena_offset,
					 uint64_t *arena_end_out)
{
	if (vision == NULL || arena_end_out == NULL || sessions == 0 ||
	    session_rows < DS41F_VISION_MAXIMUM_TOKENS ||
	    session_rows > DS41F_VISION_SESSION_ROWS ||
	    arena_offset % DS41F_VISION_ALIGNMENT != 0)
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_model_vision prepared = *vision;
	uint64_t next = arena_offset;
	prepared.session_rows = session_rows;
	prepared.session_embedding_stride =
		(uint64_t)session_rows * DS41F_VISION_MAXIMUM_LANGUAGE_WIDTH *
		DS41F_VISION_BFLOAT16_BYTES;
	if (!take(&prepared.session_embeddings, &next,
		  prepared.session_embedding_stride * sessions) ||
	    !take(&prepared.session_metadata, &next,
		  (uint64_t)sessions * DS41F_VISION_SESSION_METADATA_BYTES))
		return STATUS_INVALID_ARGUMENT;
	*vision = prepared;
	*arena_end_out = next;
	return STATUS_OK;
}

#define IMAGES_BESIDE_A_STEP \
	3u /* the step's first row's image, the last that begins in it, and the window's unused end */

uint32_t ds41f_vision_session_rows_least(uint32_t row_capacity)
{
	const uint32_t beside =
		IMAGES_BESIDE_A_STEP * DS41F_VISION_MAXIMUM_TOKENS;
	return row_capacity < DS41F_VISION_SESSION_ROWS - beside ?
		       row_capacity + beside :
		       DS41F_VISION_SESSION_ROWS;
}

result_status ds41f_model_vision_arena(struct ds41f_model_vision *vision,
				       uint32_t card,
				       const struct program_limits *limits,
				       uint64_t arena_offset,
				       uint64_t *arena_end_out)
{
	if (vision == NULL || limits == NULL || arena_end_out == NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (!vision->enabled ||
	    (card != EMBEDDING_CARD && card != vision->encoder_card)) {
		*arena_end_out = arena_offset;
		return STATUS_OK;
	}
	struct ds41f_model_vision prepared = *vision;
	const bool is_apart = prepared.encoder_card != EMBEDDING_CARD;
	uint64_t next = arena_offset;
	result_status status = STATUS_OK;
	if (card == prepared.encoder_card)
		status = ds41f_vision_encoder_arena(&prepared, next, &next);
	if (status == STATUS_OK && card == prepared.encoder_card && is_apart &&
	    !take(&prepared.merged, &next, prepared.encoded.byte_count))
		status = STATUS_INVALID_ARGUMENT;
	if (status == STATUS_OK && card == EMBEDDING_CARD) {
		prepared.text_arena_bytes = arena_offset;
		status = ds41f_vision_session_arena(
			&prepared, limits->session_capacity,
			limits->image_rows != 0 ? limits->image_rows :
						  DS41F_VISION_SESSION_ROWS,
			next, &next);
		prepared.rank_count = is_apart ? 1u : 0u;
		prepared.rank_embeddings[0] =
			is_apart ? prepared.session_embeddings.byte_offset : 0u;
		prepared.rank_metadata[0] =
			is_apart ? prepared.session_metadata.byte_offset : 0u;
	}
	if (status != STATUS_OK)
		return status;
	*vision = prepared;
	*arena_end_out = next;
	return STATUS_OK;
}
