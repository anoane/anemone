/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * card_state.h: a card's state as a load leaves it: behind the weights an image of the host's bytes, then zeros to
 * the arena's end, proved by the card's digest. Whoever plans an arena says where; no tensor and no model is named.
 *
 * Contract:
 *   - card_state_set proves first that the arena reaches the state's end (the card's digest of its last word), writes
 *     the zeros by the backend's fill, sends the image up through staging (image_byte_count bytes of page-locked
 *     memory at least) and holds the card's digest of the state to the host's. It returns once the card is done.
 *   - image_offset, image_byte_count and end are multiples of PACK_DIGEST_WORD_BYTES, the image inside [.., end).
 *   - holes (NULL: none) are an elastic arena's extents without memory (backend_seam.h's card_open_elastic: its pool
 *     backs them with zeros as its sessions grow): sorted, apart, on digest words, behind the image, inside the end;
 *     others are STATUS_INVALID_ARGUMENT. The zeros and the digests then take each stretch between them on its own and
 *     no byte of a hole is touched, the last word's proof left out where a hole holds it.
 *   - *staging_is_read is set true while an upload began that was not seen to finish: staging then stays allocated.
 *   - A digest that differs is STATUS_DEVICE_ERROR. Every failure has one error line, which names card_index.
 */
#ifndef CARD_STATE_H
#define CARD_STATE_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"

struct arena_holes {
	const uint64_t (*extents)[BACKEND_EXTENT_WORDS]; /* [from, to) */
	uint32_t count;
};

struct card_state {
	uint64_t image_offset;
	uint64_t image_byte_count; /* 0: zeros alone */
	uint64_t end;
	const void *image;
	const struct arena_holes *holes;
};

MUST_CHECK result_status card_state_set(
	const struct card_state *state, uint32_t card_index,
	const struct backend_operations *backend, struct device_card *card,
	void *staging, uint64_t wait_limit_nanoseconds, bool *staging_is_read);

#endif
