/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_tp_vision.c: the tower's tensors and the image areas of a TP split's stages (ds41f_tp_vision.h). */
#include "ds41f_tp_vision.h"

#define IMAGES_BESIDE_A_STEP \
	3u /* the step's first row's image, the last that begins in it, and the window's unused end */

uint32_t ds41f_tp_vision_session_rows(uint32_t row_capacity)
{
	const uint32_t beside =
		IMAGES_BESIDE_A_STEP * DS41F_VISION_MAXIMUM_TOKENS;
	return row_capacity < DS41F_VISION_SESSION_ROWS - beside ?
		       row_capacity + beside :
		       DS41F_VISION_SESSION_ROWS;
}

uint32_t
ds41f_tp_vision_jobs(const struct ds41f_tp2_stage_description *description)
{
	return !description->images	  ? 0u :
	       description->image_encoder ? DS41F_VISION_TENSORS :
					    DS41F_LAYERS;
}

result_status
ds41f_tp_vision_job(const struct pack_record *pack,
		    const struct ds41f_tp2_stage_description *description,
		    uint32_t left, struct ds41f_model_vision *vision,
		    struct ds41f_tp2_pending_tensor *pending)
{
	if (left == 0 || left > ds41f_tp_vision_jobs(description))
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_vision_tensor found;
	const result_status status = ds41f_vision_tensor_find(
		pack, DS41F_VISION_TENSORS - left, vision, &found);
	if (status != STATUS_OK)
		return status;
	const struct pack_tensor *const source =
		&pack_tensors_of(pack)[found.pack_index];
	*pending = (struct ds41f_tp2_pending_tensor){
		.job = { .tensor_index = found.pack_index,
			 .card = description->card,
			 .mode = TP_LOAD_FULL },
		.stored = found.range,
		.byte_count = source->byte_count,
		.extent = source->extent_index
	};
	return STATUS_OK;
}

result_status ds41f_tp_vision_areas(struct ds41f_tp2_stage_plan *stage)
{
	const struct ds41f_tp2_stage_description *const description =
		&stage->description;
	struct ds41f_card *const card = &stage->model->cards[description->card];
	struct ds41f_model_vision *const vision = &stage->model->vision;
	uint64_t next = card->arena_byte_count;
	vision->text_arena_bytes = next;
	result_status status = ds41f_vision_session_arena(
		vision, description->limits.session_capacity,
		ds41f_tp_vision_session_rows(description->limits.row_capacity),
		next, &next);
	if (status == STATUS_OK && description->image_encoder) {
		status = ds41f_vision_encoder_arena(vision, next, &next);
		vision->encoder_card = description->card;
		vision->merged = (struct linear_range){
			ds41f_take(&next, vision->encoded.byte_count),
			vision->encoded.byte_count
		};
	}
	if (status != STATUS_OK || next == UINT64_MAX)
		return status != STATUS_OK ? status : STATUS_INVALID_ARGUMENT;
	vision->enabled = true;
	card->arena_byte_count = next;
	for (uint32_t index = 0; index < stage->channel_count; index++)
		stage->channels[index].collective.arena_byte_count = next;
	return STATUS_OK;
}

void ds41f_tp_vision_merge(struct ds41f_model_vision *canonical,
			   struct ds41f_tp2_stage_plan *const *stages,
			   uint32_t image_card)
{
	const struct ds41f_model_vision *const encoder =
		&stages[image_card]->model->vision;
	canonical->weights = encoder->weights;
	canonical->patches = encoder->patches;
	canonical->scratch = encoder->scratch;
	canonical->encoded = encoder->encoded;
	canonical->merged = encoder->merged;
	canonical->encoder_card = image_card;
	canonical->rank_count = DS41F_TP4_RANKS;
	for (uint32_t rank = 0; rank < DS41F_TP4_RANKS; rank++) {
		const struct ds41f_model_vision *const own =
			&stages[rank]->model->vision;
		canonical->rank_embeddings[rank] =
			own->session_embeddings.byte_offset;
		canonical->rank_metadata[rank] =
			own->session_metadata.byte_offset;
	}
}
