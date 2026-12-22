/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The worker's serialized image scratch and per-session results. No card is opened here.
 * A session's embeddings hold a window of its request's images: embedding_rows rows, images back to back in prompt
 * order (one that does not fit before the end starts at row 0), at most resident_most of them. A refill (advance,
 * with every flight landed) lets go of the images that end at or before the session's position, skips those that
 * lie wholly before it, and encodes the next ones while they fit. Up to a window's worth of images, the window is
 * the request's whole set from row 0.
 * The encoder runs on one card. Where every rank of a split embeds its own rows (the description's rank_count), an
 * image's rows go from there through the staging to each rank's copy of the window once its launches ended. */
#include <stdlib.h>
#include <string.h>

#include "engine/input/image/request_images.h"
#include "common/hooks.h"
#include "step_images.h"
#include "step_driver.h"
#include "models/model_encoder.h"

#define IMAGE_NO_OWNER UINT32_MAX
#define BINARY_SEARCH_RADIX 2u

struct image_slot {
	const struct chat_images *inputs;
	uint32_t image_count;
	uint32_t first_resident,
		next_image; /* resident: [first_resident, next_image) */
	bool record_current; /* the device record holds the resident window */
	struct model_image_span spans
		[IMAGE_MAX_IMAGES]; /* every image's; embedding_row once placed */
};

struct step_images {
	const struct model_plan *plan;
	const struct model_encoder_operations *encoder_ops;
	struct model_encoder
		*encoder; /* the model's kernels and an image's launches */
	const struct kernel_launch
		*launches; /* the encoder's, taken once at attach */
	struct model_encoder_description description;
	unsigned char *staging;
	uint64_t staging_bytes; /* an image's patches or rows, or a session's record: the largest */
	uint32_t owner, launch_count, next_launch;
	uint32_t slot_count; /* the plan's sessions */
	struct image_slot slots[]; /* [session slot], sized at attach */
};

bool step_images_supported(const struct step_driver *driver)
{
	return driver != NULL && driver->images != NULL;
}

result_status step_images_attach(struct step_driver *driver,
				 const struct model_encoder_operations *encoder,
				 const struct model_plan *plan,
				 uint32_t arithmetic_class)
{
	if (driver == NULL || plan == NULL || driver->images != NULL ||
	    driver->sequence != 0 || driver->pipeline != NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (encoder == NULL) {
		return STATUS_OK; /* a model without an encoder: text only */
	}
	const struct model_encoder_description description =
		encoder->describe(plan);
	if (description.session_capacity > SERVING_SLOTS_MOST ||
	    (description.enabled &&
	     (description.session_bytes == 0 ||
	      description.session_bytes > MODEL_IMAGE_SESSION_MOST_BYTES ||
	      description.embedding_rows == 0 ||
	      description.resident_most == 0 ||
	      description.resident_most > MODEL_IMAGE_RESIDENT_MOST ||
	      description.rank_count > driver->programs[0]->card_count ||
	      description.encoder_card >= driver->programs[0]->card_count))) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (!description.enabled) {
		return STATUS_OK;
	}
	const uint32_t slot_count = description.session_capacity;
	struct step_images *const images =
		FAULT_POINT(step_driver_memory) ?
			NULL :
			calloc(1, sizeof(*images) +
					  (size_t)slot_count *
						  sizeof(images->slots[0]));
	if (images == NULL) {
		return STATUS_OUT_OF_MEMORY;
	}
	images->slot_count = slot_count;
	images->plan = plan;
	images->encoder_ops = encoder;
	images->description = description;
	images->owner = IMAGE_NO_OWNER;
	const uint64_t rows_bytes = description.rank_count == 0 ?
					    0u :
					    (uint64_t)description.row_bytes *
						    description.image_rows_most;
	images->staging_bytes = description.patch_bytes_most >
						description.session_bytes ?
					description.patch_bytes_most :
					description.session_bytes;
	images->staging_bytes = rows_bytes > images->staging_bytes ?
					rows_bytes :
					images->staging_bytes;
	result_status status = encoder->create(
		driver->backend, driver->cards[description.encoder_card],
		arithmetic_class, &images->encoder);
	if (status == STATUS_OK) {
		images->launches = encoder->launches(images->encoder);
		status = driver->backend->staging_allocate(
			images->staging_bytes, (void **)&images->staging);
	}
	if (status != STATUS_OK) {
		encoder->destroy(images->encoder);
		free(images);
		return status;
	}
	driver->images = images;
	return STATUS_OK;
}

MUST_CHECK static result_status image_upload(struct step_driver *driver,
					     uint32_t card, uint64_t offset,
					     const void *bytes,
					     uint64_t byte_count)
{
	struct step_images *const images = driver->images;
	if (byte_count > images->staging_bytes || bytes == NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	memcpy(images->staging, bytes, (size_t)byte_count);
	result_status status = step_copy_begin(
		driver, card, offset, images->staging, byte_count, false);
	if (status == STATUS_OK) {
		status = card_wait(driver, card);
	}
	if (status != STATUS_OK) {
		driver->failure = status;
	}
	return status;
}

/* The staging's first byte_count bytes to every rank, offset into its part bases[rank]; every copy waited for, also
 * behind a failed one, since the staging is written again next */
MUST_CHECK static result_status staging_to_ranks(struct step_driver *driver,
						 const uint64_t *bases,
						 uint64_t offset,
						 uint64_t byte_count)
{
	struct step_images *const images = driver->images;
	const uint32_t ranks = images->description.rank_count;
	result_status status = STATUS_OK;
	uint32_t begun = 0;
	for (; begun < ranks && status == STATUS_OK; begun++)
		status = step_copy_begin(driver, begun, bases[begun] + offset,
					 images->staging, byte_count, false);
	for (uint32_t rank = 0; rank < begun; rank++) {
		const result_status waited = card_wait(driver, rank);
		status = status == STATUS_OK ? waited : status;
	}
	if (status != STATUS_OK)
		driver->failure = status;
	return status;
}

/* The slot's just encoded image, its rows on the encoder's card, to every rank's window */
MUST_CHECK static result_status image_rows_sent(struct step_driver *driver,
						uint32_t slot)
{
	struct step_images *const images = driver->images;
	const struct model_encoder_description *const description =
		&images->description;
	const struct image_slot *const session = &images->slots[slot];
	const struct model_image_span *const span =
		&session->spans[session->next_image];
	const uint64_t bytes =
		(uint64_t)span->token_count * description->row_bytes;
	if (description->rank_count == 0)
		return STATUS_OK;
	if (bytes > images->staging_bytes)
		return STATUS_INVALID_ARGUMENT;
	TIMER_BEGIN(image_rows_copy);
	const uint32_t card = description->encoder_card;
	result_status status = step_copy_begin(driver, card,
					       description->image_rows_offset,
					       images->staging, bytes, true);
	if (status == STATUS_OK)
		status = card_wait(driver, card);
	if (status != STATUS_OK)
		driver->failure = status;
	else
		status = staging_to_ranks(
			driver, description->rank_rows,
			((uint64_t)slot * description->embedding_rows +
			 span->embedding_row) *
				description->row_bytes,
			bytes);
	TIMER_END(image_rows_copy);
	return status;
}

/* The slot's resident window into its device record */
MUST_CHECK static result_status record_written(struct step_driver *driver,
					       uint32_t slot)
{
	struct step_images *const images = driver->images;
	struct image_slot *const session = &images->slots[slot];
	struct model_image_session window = {
		.image_count = session->next_image - session->first_resident
	};
	memcpy(window.spans, session->spans + session->first_resident,
	       (size_t)window.image_count * sizeof(window.spans[0]));
	unsigned char record[MODEL_IMAGE_SESSION_MOST_BYTES] = { 0 };
	images->encoder_ops->session_write(&window, record);
	const uint64_t into =
		(uint64_t)slot * images->description.session_bytes;
	result_status status;
	if (images->description.rank_count == 0) {
		status = image_upload(driver, 0,
				      images->description.session_offset + into,
				      record,
				      images->description.session_bytes);
	} else {
		memcpy(images->staging, record,
		       images->description.session_bytes);
		status = staging_to_ranks(driver,
					  images->description.rank_sessions,
					  into,
					  images->description.session_bytes);
	}
	session->record_current = status == STATUS_OK;
	return status;
}

result_status step_images_begin(struct step_driver *driver, uint32_t slot,
				const struct chat_images *inputs)
{
	if (driver == NULL ||
	    slot >= driver->programs[0]->limits.session_capacity ||
	    !step_pipeline_is_idle(driver) ||
	    (inputs != NULL &&
	     (inputs->count > IMAGE_MAX_IMAGES || driver->images == NULL))) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (driver->images == NULL) {
		return STATUS_OK;
	}
	if (driver->failure != STATUS_OK) {
		return driver->failure;
	}
	struct step_images *const images = driver->images;
	if (images->owner == slot) {
		return STATUS_BUSY_VALUE;
	}
	struct image_slot *const session = &images->slots[slot];
	const uint32_t count = inputs == NULL ? 0 : inputs->count;
	uint32_t previous_end = 0;
	for (uint32_t index = 0; index < count; index++) {
		const struct chat_image_input *const image =
			&inputs->images[index];
		if (image->patches == NULL || image->bytes == NULL ||
		    image->byte_count == 0 ||
		    image->byte_count > IMAGE_MAX_BYTES ||
		    image->token_begin < previous_end ||
		    image->token_begin >=
			    images->description.context_token_limit ||
		    image->plan.token_count == 0 ||
		    image->plan.token_count >
			    images->description.context_token_limit -
				    image->token_begin ||
		    image->plan.token_count >
			    images->description.embedding_rows ||
		    image->plan.width == 0 || image->plan.height == 0 ||
		    image->plan.vit_height == 0 || image->plan.vit_width == 0 ||
		    !images->encoder_ops->image_admitted(&image->plan)) {
			return STATUS_INVALID_ARGUMENT;
		}
		previous_end = image->token_begin + image->plan.token_count;
	}
	*session =
		(struct image_slot){ .inputs = inputs, .image_count = count };
	for (uint32_t index = 0; index < count; index++)
		session->spans[index] = (struct model_image_span){
			.token_begin = inputs->images[index].token_begin,
			.token_count = inputs->images[index].plan.token_count
		};
	result_status status = record_written(driver, slot);
	/* and none into every record not written yet: no slot's first request without images has one to write */
	for (uint32_t other = 0;
	     other < images->slot_count && status == STATUS_OK; other++)
		if (!images->slots[other].record_current &&
		    images->slots[other].inputs == NULL &&
		    images->owner != other)
			status = record_written(driver, other);
	return status;
}

bool step_images_none(struct step_driver *driver, uint32_t slot)
{
	struct step_images *const images = driver->images;
	if (images == NULL)
		return true;
	if (driver->failure != STATUS_OK || slot >= images->slot_count ||
	    images->owner == slot || !images->slots[slot].record_current ||
	    images->slots[slot].first_resident !=
		    images->slots[slot].next_image)
		return false;
	images->slots[slot] = (struct image_slot){ .record_current = true };
	return true;
}

/* Prepare one image into shared scratch, its rows from embedding_row of this slot's own output. */
MUST_CHECK static result_status image_started(struct step_driver *driver,
					      uint32_t slot)
{
	struct step_images *const images = driver->images;
	const struct image_slot *const session = &images->slots[slot];
	const struct chat_image_input *const image =
		&session->inputs->images[session->next_image];
	result_status status = images->encoder_ops->image_prepare(
		images->encoder, images->plan, &image->plan, slot,
		session->spans[session->next_image].embedding_row,
		&images->launch_count);
	if (status == STATUS_OK) {
		TIMER_BEGIN(image_patch_upload);
		status = image_upload(driver, images->description.encoder_card,
				      images->description.patches_offset,
				      image->patches,
				      (uint64_t)image->plan.patch_elements *
					      sizeof(uint16_t));
		TIMER_END(image_patch_upload);
	}
	if (status == STATUS_OK) {
		images->next_launch = 0;
		images->owner = slot;
	}
	return status;
}

/* The first image that ends after position, or the count */
static uint32_t image_after(const struct image_slot *session, uint32_t position)
{
	uint32_t low = 0, high = session->image_count;
	while (low < high) {
		const uint32_t middle =
			low + (high - low) / BINARY_SEARCH_RADIX;
		if (session->spans[middle].token_begin +
			    session->spans[middle].token_count <=
		    position)
			low = middle + 1u;
		else
			high = middle;
	}
	return low;
}

/* The window's next image placed, if it fits: true and its embedding_row set */
static bool image_placed(const struct step_images *images,
			 struct image_slot *session)
{
	const uint32_t rows = images->description.embedding_rows,
		       size = session->spans[session->next_image].token_count;
	if (session->next_image - session->first_resident >=
	    images->description.resident_most)
		return false;
	uint32_t start = 0;
	if (session->next_image != session->first_resident) {
		const struct model_image_span *const oldest =
			&session->spans[session->first_resident];
		const struct model_image_span *const newest =
			&session->spans[session->next_image - 1u];
		const uint32_t end =
			newest->embedding_row + newest->token_count;
		/* unwrapped: room after the newest, else before the oldest; wrapped: between them */
		start = end > oldest->embedding_row ?
				(size <= rows - end ? end : 0u) :
				end;
		const uint32_t limit = end > oldest->embedding_row &&
						       start == end ?
					       rows :
					       oldest->embedding_row;
		if (size > limit - start)
			return false;
	}
	session->spans[session->next_image].embedding_row = start;
	return true;
}

/* A refill's plan, with no image of the slot in scratch: the window from position on, and its next image placed if one
 * fits; false when the window is complete */
static bool refill_planned(struct step_images *images, uint32_t slot,
			   uint32_t position)
{
	struct image_slot *const session = &images->slots[slot];
	const uint32_t first = session->first_resident,
		       next = session->next_image,
		       needed = image_after(session, position);
	if (needed < session->first_resident || session->next_image < needed) {
		/* behind the window (a session read again), or wholly read: the window starts over at needed */
		session->first_resident = needed;
		session->next_image = needed;
	}
	if (session->first_resident < needed)
		session->first_resident =
			needed; /* every row of those read and landed */
	session->record_current = session->record_current &&
				  session->first_resident == first &&
				  session->next_image == next;
	return session->inputs != NULL &&
	       session->next_image < session->image_count &&
	       image_placed(images, session);
}

result_status step_images_advance(struct step_driver *driver, uint32_t slot,
				  uint32_t position, bool *finished_out)
{
	if (driver == NULL || finished_out == NULL ||
	    slot >= driver->programs[0]->limits.session_capacity ||
	    !step_pipeline_is_idle(driver)) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (driver->failure != STATUS_OK) {
		return driver->failure;
	}
	struct step_images *const images = driver->images;
	if (images == NULL) {
		*finished_out = true;
		return STATUS_OK;
	}
	struct image_slot *const session = &images->slots[slot];
	result_status status = STATUS_OK;
	if (images->owner != slot) {
		if (!refill_planned(images, slot, position)) {
			/* a cancelled slot's record waits for its next begin */
			status = session->record_current ||
						 session->inputs == NULL ?
					 STATUS_OK :
					 record_written(driver, slot);
			*finished_out = status == STATUS_OK;
			return status;
		}
		if (images->owner != IMAGE_NO_OWNER) {
			return STATUS_BUSY_VALUE; /* another slot's image holds the scratch */
		}
		session->record_current = false;
		status = image_started(driver, slot);
	}
	const uint32_t remaining = images->launch_count - images->next_launch;
	const uint32_t count = remaining > images->description.quantum ?
				       images->description.quantum :
				       remaining;
	const uint32_t card = images->description.encoder_card;
	if (status == STATUS_OK) {
		/* Summing these completed quanta gives encoder occupancy without intervening session turns. */
		TIMER_BEGIN(image_encoder_quantum);
		driver->uncovered_work[card] = true;
		status = driver->backend->launch_run(
			driver->cards[card],
			images->launches + images->next_launch, count);
		if (status == STATUS_OK) {
			status = card_wait(driver, card);
		}
		TIMER_END(image_encoder_quantum);
	}
	if (status != STATUS_OK && driver->uncovered_work[card]) {
		driver->failure = status;
	}
	if (status == STATUS_OK &&
	    images->next_launch + count == images->launch_count)
		status = image_rows_sent(driver, slot);
	if (status == STATUS_OK) {
		images->next_launch += count;
		*finished_out = false;
		if (images->next_launch == images->launch_count) {
			session->next_image++;
			images->owner = IMAGE_NO_OWNER;
			COUNTER_ADD(image_encoder_completed, 1u);
			/* the window complete: its record now, so its last quantum finishes it */
			if (!refill_planned(images, slot, position)) {
				status = record_written(driver, slot);
				*finished_out = status == STATUS_OK;
			}
		}
	}
	return status;
}

uint32_t step_images_end(const struct step_driver *driver, uint32_t slot)
{
	if (driver == NULL || driver->images == NULL ||
	    slot >= driver->images->slot_count) {
		return UINT32_MAX;
	}
	const struct image_slot *const session = &driver->images->slots[slot];
	return session->inputs != NULL &&
			       session->next_image < session->image_count ?
		       session->spans[session->next_image].token_begin :
		       UINT32_MAX;
}

bool step_images_short(const struct step_driver *driver, uint32_t slot,
		       uint32_t next, uint32_t rows)
{
	const uint32_t end = step_images_end(driver, slot);
	return end != UINT32_MAX && (end < next || end - next < rows);
}

void step_images_cancel(struct step_driver *driver, uint32_t slot)
{
	if (driver != NULL && driver->images != NULL &&
	    slot < driver->images->slot_count) {
		struct step_images *const images = driver->images;
		struct image_slot *const session = &images->slots[slot];
		images->owner = images->owner == slot ? IMAGE_NO_OWNER :
							images->owner;
		session->inputs = NULL;
		session->first_resident = session->next_image;
		session->record_current = false;
	}
}

enum step_image_row step_image_row(const struct step_driver *driver,
				   uint32_t slot, uint32_t position)
{
	if (driver == NULL || driver->images == NULL ||
	    slot >= driver->images->slot_count) {
		return STEP_IMAGE_TEXT;
	}
	const struct image_slot *const session = &driver->images->slots[slot];
	const uint32_t index = image_after(session, position);
	return index == session->image_count ||
			       position < session->spans[index].token_begin ?
		       STEP_IMAGE_TEXT :
	       index >= session->first_resident &&
			       index < session->next_image &&
			       session->record_current ?
		       STEP_IMAGE_RESIDENT :
		       STEP_IMAGE_ABSENT;
}

bool step_image_position(const struct step_driver *driver, uint32_t slot,
			 uint32_t position)
{
	return step_image_row(driver, slot, position) != STEP_IMAGE_TEXT;
}

void step_images_free(struct step_driver *driver, bool staging_is_read)
{
	if (driver != NULL && driver->images != NULL) {
		struct step_images *const images = driver->images;
		if (!staging_is_read) {
			driver->backend->staging_free(images->staging);
		} else if (driver->backend->staging_retire != NULL) {
			driver->backend->staging_retire(images->staging);
		}
		images->encoder_ops->destroy(images->encoder);
		free(images);
		driver->images = NULL;
	}
}
