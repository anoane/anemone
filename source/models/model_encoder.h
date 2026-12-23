/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_encoder.h: what the step driver shares with a model's image encoder (the step side):
 * a session's resident image spans (the window of its images whose embeddings its rows hold), the encoder's device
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

#define MODEL_IMAGE_SESSION_MOST_ROWS \
	8192u /* a session's window of image rows; a model's own range is its encoder's session_rows */
#define MODEL_IMAGE_SESSION_MOST_BYTES \
	512u /* a session's device record at most (the upload's buffer on the host) */
#define MODEL_IMAGE_RESIDENT_MOST \
	30u /* resident spans a session's record holds at most */

/* One resident image's tokens in a session: the prompt positions token_begin .. token_begin + token_count - 1, their
 * embeddings at the session's rows embedding_row onward */
struct model_image_span {
	uint32_t token_begin, token_count, embedding_row;
};

/* A session's resident images, in prompt order */
struct model_image_session {
	uint32_t image_count;
	struct model_image_span spans[MODEL_IMAGE_RESIDENT_MOST];
};

/* The encoder of a plan: whether it has one, its sessions' device records (slot s at session_offset + s *
 * session_bytes, on card 0), its patches' device area and an image's patch bytes at most (the staging), the launches
 * an advance runs at most, the plan's context limit and sessions, and the window a session's embeddings hold:
 * embedding_rows rows (an image's token_count rows, back to back) of at most resident_most images */
struct model_encoder_description {
	bool enabled;
	uint64_t session_offset;
	uint32_t session_bytes;
	uint64_t patches_offset, patch_bytes_most;
	uint32_t quantum;
	uint32_t context_token_limit, session_capacity;
	uint32_t embedding_rows, resident_most;
	uint32_t encoder_card; /* the launches' and the patches' card */
	/* rank_count cards (0: the launches write the sessions' rows, card 0's, themselves; 1: a layer split whose
	 * encoder is on another card than its sessions' rows; or a TP split's ranks): an image's rows, of
	 * row_bytes each and image_rows_most at most, lie at image_rows_offset on encoder_card, and the driver carries
	 * them to every one of those cards, its slots' windows from rank_rows[c] on, its records from
	 * rank_sessions[c] on */
	uint32_t rank_count, row_bytes, image_rows_most;
	uint64_t image_rows_offset;
	uint64_t rank_rows[BACKEND_MAXIMUM_CARDS];
	uint64_t rank_sessions[BACKEND_MAXIMUM_CARDS];
};

/* What a session's window of image rows may be: least of them hold every image a step of the plan's widest rows can
 * reach, so that no step ends sooner for it, most all the window's images at their largest; granule: the largest
 * image's, a step between two windows worth trying */
struct model_image_rows {
	uint32_t least, most, granule;
};

struct model_encoder_operations {
	/* the windows a plan of steps of row_capacity rows may have (program_limits' image_rows) */
	struct model_image_rows (*session_rows)(uint32_t row_capacity);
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
	/* an image of session slot: its launches (the tower and the merge into the session's rows from embedding_row),
	 * their count written to launch_count_out */
	MUST_CHECK result_status (*image_prepare)(
		struct model_encoder *encoder, const struct model_plan *plan,
		const struct image_plan *image, uint32_t slot,
		uint32_t embedding_row, uint32_t *launch_count_out);
	/* a session's device record from its resident spans, into bytes (session_bytes of them, zeroed by caller) */
	void (*session_write)(const struct model_image_session *session,
			      unsigned char *bytes);
	/* request time: its image processor (engine/input/image/image.h), which a request's preparation calls */
	const struct image_processor *processor;
};

#endif
