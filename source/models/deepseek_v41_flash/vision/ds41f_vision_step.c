/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_vision_step.c: DeepSeek-V4.1-Flash's encoder table (models/model_encoder.h): its vision tower's kernels and an
 * image's launches for the step driver, an image's admission against its grid, and a session's device record
 * (struct ds41f_vision_session, what its kernels read) from the engine's spans.
 */
#include <stdlib.h>
#include <string.h>

#include "ds41f_vision_step.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_processor.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_records.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_tower.h"

#define ENCODER_LAUNCH_CAPACITY \
	(DS41F_VISION_MAXIMUM_LAUNCHES + 1u) /* the tower's and the merge */

_Static_assert(
	DS41F_VISION_MAXIMUM_SPANS <= MODEL_IMAGE_RESIDENT_MOST &&
		DS41F_VISION_SESSION_METADATA_BYTES <=
			MODEL_IMAGE_SESSION_MOST_BYTES &&
		sizeof(struct ds41f_vision_session) <=
			DS41F_VISION_SESSION_METADATA_BYTES &&
		DS41F_IMAGE_MAX_TOKENS == DS41F_VISION_MAXIMUM_TOKENS &&
		DS41F_VISION_SESSION_ROWS == MODEL_IMAGE_SESSION_MOST_ROWS,
	"the engine's spans and record buffer hold the vision session record");

struct model_encoder {
	struct ds41f_vision_kernels kernels;
	struct kernel_launch launches[ENCODER_LAUNCH_CAPACITY];
};

static struct model_encoder_description
encoder_describe(const struct model_plan *model_plan)
{
	const struct ds41f_plan *const plan = (const void *)model_plan;
	struct model_encoder_description description = {
		.enabled = plan->vision.enabled,
		.session_offset = plan->vision.session_metadata.byte_offset,
		.session_bytes = DS41F_VISION_SESSION_METADATA_BYTES,
		.patches_offset = plan->vision.patches.byte_offset,
		.patch_bytes_most = (uint64_t)DS41F_IMAGE_MAX_PATCHES *
				    DS41F_IMAGE_PATCH_ELEMENTS *
				    sizeof(uint16_t),
		.quantum = DS41F_VISION_PASSES_PER_LAYER,
		.context_token_limit = plan->limits.context_token_limit,
		.session_capacity = plan->limits.session_capacity,
		.embedding_rows = plan->vision.session_rows,
		.resident_most = DS41F_VISION_MAXIMUM_SPANS,
		.encoder_card = plan->vision.encoder_card,
		.rank_count = plan->vision.rank_count,
		.row_bytes = DS41F_HIDDEN_ROW_BYTES,
		.image_rows_most = DS41F_VISION_MAXIMUM_TOKENS,
		.image_rows_offset = plan->vision.merged.byte_offset
	};
	for (uint32_t rank = 0; rank < plan->vision.rank_count; rank++) {
		description.rank_rows[rank] =
			plan->vision.rank_embeddings[rank];
		description.rank_sessions[rank] =
			plan->vision.rank_metadata[rank];
	}
	return description;
}

MUST_CHECK static result_status
encoder_create(const struct backend_operations *backend,
	       struct device_card *card, uint32_t arithmetic_class,
	       struct model_encoder **encoder_out)
{
	struct model_encoder *const encoder = calloc(1, sizeof(*encoder));
	if (encoder == NULL)
		return STATUS_OUT_OF_MEMORY;
	const result_status status = ds41f_vision_kernels_prepare(
		backend, card, arithmetic_class, &encoder->kernels);
	if (status != STATUS_OK) {
		free(encoder);
		return status;
	}
	encoder->kernels.is_narrow = ds41f_image_wide_blocks == 0;
	*encoder_out = encoder;
	return STATUS_OK;
}

static void encoder_destroy(struct model_encoder *encoder)
{
	free(encoder);
}

static const struct kernel_launch *
encoder_launches(const struct model_encoder *encoder)
{
	return encoder->launches;
}

static bool encoder_image_admitted(const struct image_plan *image)
{
	return !(image->vit_height >
			 DS41F_IMAGE_MAX_PATCHES / image->vit_width ||
		 image->llm_height !=
			 (image->vit_height + DS41F_IMAGE_DOWNSAMPLE - 1u) /
				 DS41F_IMAGE_DOWNSAMPLE ||
		 image->llm_width !=
			 (image->vit_width + DS41F_IMAGE_DOWNSAMPLE - 1u) /
				 DS41F_IMAGE_DOWNSAMPLE ||
		 image->patch_elements != (size_t)image->vit_height *
						  image->vit_width *
						  DS41F_IMAGE_PATCH_ELEMENTS ||
		 image->token_count !=
			 image->llm_height * (image->llm_width + 1u) +
				 DS41F_VISION_HALF_DIVISOR ||
		 image->token_count > DS41F_IMAGE_MAX_TOKENS);
}

/* One image into shared scratch, its merged rows into the session's own embeddings from embedding_row, or into the
 * encoder card's image rows on a split whose ranks each embed (image_started's launches) */
MUST_CHECK static result_status
encoder_image_prepare(struct model_encoder *encoder,
		      const struct model_plan *model_plan,
		      const struct image_plan *image, uint32_t slot,
		      uint32_t embedding_row, uint32_t *launch_count_out)
{
	const struct ds41f_plan *const plan = (const void *)model_plan;
	const struct ds41f_model_vision *const planned = &plan->vision;
	const uint64_t arena_bytes =
		plan->cards[planned->encoder_card].arena_byte_count;
	const struct ds41f_vision_description description = {
		.config = ds41f_vision_official_config(),
		.weights = &planned->weights,
		.patches = { planned->patches.byte_offset,
			     image->patch_elements * sizeof(uint16_t) },
		.output = planned->encoded,
		.scratch = planned->scratch,
		.grid_height = image->vit_height,
		.grid_width = image->vit_width
	};
	result_status status = ds41f_vision_prepare(
		&description, arena_bytes, &encoder->kernels, encoder->launches,
		DS41F_VISION_MAXIMUM_LAUNCHES, launch_count_out);
	const struct linear_range output = {
		.byte_offset =
			planned->rank_count != 0 ?
				planned->merged.byte_offset :
				planned->session_embeddings.byte_offset +
					(uint64_t)slot *
						planned->session_embedding_stride +
					(uint64_t)embedding_row *
						DS41F_HIDDEN_ROW_BYTES,
		.byte_count =
			(uint64_t)image->token_count * DS41F_HIDDEN_ROW_BYTES
	};
	if (status == STATUS_OK &&
	    (embedding_row > planned->session_rows ||
	     image->token_count > planned->session_rows - embedding_row))
		status = STATUS_INVALID_ARGUMENT; /* past the session's rows */
	if (status == STATUS_OK) {
		status = ds41f_vision_merge_prepare(
			&planned->weights, &planned->encoded, &output,
			DS41F_HIDDEN, image->llm_height, image->llm_width, 1,
			arena_bytes, &encoder->kernels,
			&encoder->launches[*launch_count_out]);
	}
	if (status == STATUS_OK)
		(*launch_count_out)++;
	return status;
}

static void encoder_session_write(const struct model_image_session *session,
				  unsigned char *bytes)
{
	struct ds41f_vision_session record = {
		.image_count = session->image_count <
					       DS41F_VISION_MAXIMUM_SPANS ?
				       session->image_count :
				       DS41F_VISION_MAXIMUM_SPANS
	};
	for (uint32_t index = 0; index < record.image_count; index++)
		record.spans[index] = (struct ds41f_vision_span){
			.token_begin = session->spans[index].token_begin,
			.token_count =
				(uint16_t)session->spans[index].token_count,
			.embedding_row =
				(uint16_t)session->spans[index].embedding_row
		};
	memcpy(bytes, &record, sizeof(record));
}

static struct model_image_rows encoder_session_rows(uint32_t row_capacity)
{
	return (struct model_image_rows){
		.least = ds41f_vision_session_rows_least(row_capacity),
		.most = DS41F_VISION_SESSION_ROWS,
		.granule = DS41F_VISION_MAXIMUM_TOKENS
	};
}

const struct model_encoder_operations ds41f_encoder_operations = {
	.session_rows = encoder_session_rows,
	.describe = encoder_describe,
	.create = encoder_create,
	.destroy = encoder_destroy,
	.launches = encoder_launches,
	.image_admitted = encoder_image_admitted,
	.image_prepare = encoder_image_prepare,
	.session_write = encoder_session_write,
	.processor = &ds41f_image_processor,
};
