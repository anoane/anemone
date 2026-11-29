/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_encoder.h: what the step driver shares with a model's image encoder (DESIGN_v2 section 4.6, the step side):
 * each session's image spans as the engine keeps them (8 bytes a span, read on the hot path), the encoder's device
 * areas and sizes, its kernels and launches (opaque), an image's admission and launches, and a session's device
 * record, which the model's kernels read.
 */
#ifndef MODEL_ENCODER_H
#define MODEL_ENCODER_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/input/image/image.h"

struct model_plan;
struct model_encoder; /* the model's encoder on a card: its kernels and an image's launches */

#define MODEL_IMAGE_SESSION_MOST_BYTES \
	256u /* a session's device record at most (the upload's buffer) */

/* One image's tokens in a session: the prompt positions token_begin .. token_begin + token_count - 1 */
struct model_image_span {
	uint32_t token_begin, token_count;
};

/* A session's images as the engine keeps them, in prompt order */
struct model_image_session {
	uint32_t image_count;
	struct model_image_span spans[IMAGE_MAX_IMAGES];
};

/* The encoder of a plan: whether it has one, its sessions' device records (slot s at session_offset + s *
 * session_bytes), its patches' device area and an image's patch bytes at most (the staging), the launches an advance
 * runs at most, and the plan's context limit and sessions */
struct model_encoder_description {
	bool enabled;
	uint64_t session_offset;
	uint32_t session_bytes;
	uint64_t patches_offset, patch_bytes_most;
	uint32_t quantum;
	uint32_t context_token_limit, session_capacity;
};

struct model_encoder_operations {
	struct model_encoder_description (*describe)(
		const struct model_plan *plan);
	/* the encoder's kernels on card for arithmetic_class, and its launches' storage; destroy accepts NULL */
	MUST_CHECK result_status (*create)(
		const struct backend_operations *backend,
		struct device_card *card, uint32_t arithmetic_class,
		struct model_encoder **encoder_out);
	void (*destroy)(struct model_encoder *encoder);
	const struct kernel_launch *(*launches)(
		const struct model_encoder *encoder);
	/* whether an image's plan fits the model's grid (its patches, its downsampled grid and its tokens) */
	bool (*image_admitted)(const struct image_plan *image);
	/* image image_index of session slot: its launches (the tower and the merge into the session's rows), their
	 * count written to launch_count_out */
	MUST_CHECK result_status (*image_prepare)(
		struct model_encoder *encoder, const struct model_plan *plan,
		const struct image_plan *image, uint32_t slot,
		uint32_t image_index, uint32_t *launch_count_out);
	/* a session's device record from its spans, into bytes (session_bytes of them, zeroed by the caller) */
	void (*session_write)(const struct model_image_session *session,
			      unsigned char *bytes);
	/* request time: its image processor (engine/input/image/image.h), which a request's preparation calls */
	const struct image_processor *processor;
};

#endif
