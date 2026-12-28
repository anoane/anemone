/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* card_state.c: the image and the zeros of a card's state, and their proof (card_state.h). */
#include "card_state.h"

#include <inttypes.h>
#include <pthread.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/backend/fill_records.h"
#include "engine/formats/digest/pack_digest.h"

#define ZERO_WORDS 512u /* a block of zeros, digested again and again */
#define ZERO_THREADS 8u
#define ZERO_THREADS_LEAST_WORDS \
	1048576u /* fewer are done before a thread would start */

/* fill_words_entry's zeros over arena bytes [from, to) of the card */
MUST_CHECK static result_status
zeros_launch(const struct backend_operations *backend, struct device_card *card,
	     uint32_t kernel, uint64_t from, uint64_t to)
{
	const struct fill_record zeros = { from, (to - from) / FILL_WORD_BYTES,
					   0, 0 };
	const uint64_t blocks =
		(zeros.word_count + FILL_THREADS_PER_BLOCK_VALUE - 1u) /
		FILL_THREADS_PER_BLOCK_VALUE;
	const uint32_t grid = blocks == 0		? 1u :
			      blocks < FILL_MOST_BLOCKS ? (uint32_t)blocks :
							  FILL_MOST_BLOCKS;
	struct kernel_launch fill = { .kernel = kernel,
				      .grid = { grid, 1u, 1u },
				      .block = { FILL_THREADS_PER_BLOCK_VALUE,
						 1u, 1u },
				      .argument_byte_count = sizeof(zeros) };
	memcpy(fill.argument, &zeros, sizeof(zeros));
	return backend->launch_run(card, &fill, 1);
}

/* Digest words [first, end) of zeros, and their digest */
struct zeros_part {
	uint64_t first, end, digest;
};

static void *zeros_part_run(void *argument)
{
	static const uint64_t zeros[ZERO_WORDS];
	struct zeros_part *const part = argument;
	for (uint64_t word = part->first; word < part->end;
	     word += ZERO_WORDS) {
		const uint64_t left = part->end - word;
		part->digest += pack_digest_of_piece(
			zeros,
			(left < ZERO_WORDS ? left : ZERO_WORDS) *
				PACK_DIGEST_WORD_BYTES,
			word);
	}
	return NULL;
}

/* The host's digest of digest words [first, end) that hold zeros, in equal parts on threads of its own: the states of
 * a start have some 20 thousand million of them. A part whose thread cannot be created is done here. */
static uint64_t zeros_digest(uint64_t first, uint64_t end)
{
	struct zeros_part parts[ZERO_THREADS];
	pthread_t threads[ZERO_THREADS];
	bool is_apart[ZERO_THREADS];
	const uint64_t share = (end - first) / ZERO_THREADS + 1u;
	uint64_t sum = 0;
	for (uint32_t index = 0; index < ZERO_THREADS; index++) {
		const uint64_t from = first + index * share;
		parts[index] = (struct zeros_part){
			.first = from < end ? from : end,
			.end = end > from && end - from > share ? from + share :
								  end
		};
		is_apart[index] = end - first > ZERO_THREADS_LEAST_WORDS &&
				  pthread_create(&threads[index], NULL,
						 zeros_part_run,
						 &parts[index]) == 0;
		if (!is_apart[index])
			(void)zeros_part_run(&parts[index]);
	}
	for (uint32_t index = 0; index < ZERO_THREADS; index++) {
		if (is_apart[index])
			(void)pthread_join(threads[index], NULL);
		sum += parts[index].digest;
	}
	return sum;
}

/* True when holes are sorted, apart, on digest words, inside the arena's end and clear of the image [image, from). */
static bool holes_fit(const struct arena_holes *holes, uint64_t image,
		      uint64_t from, uint64_t end)
{
	uint64_t before = 0;
	for (uint32_t hole = 0; holes != NULL && hole < holes->count; hole++) {
		const uint64_t *const extent = holes->extents[hole];
		if (extent[0] < before || extent[1] <= extent[0] ||
		    extent[1] > end ||
		    (extent[0] | extent[1]) % PACK_DIGEST_WORD_BYTES != 0 ||
		    (extent[1] > image && extent[0] < from))
			return false;
		before = extent[1];
	}
	return true;
}

/* Stretch index of [from, end) between the holes (holes->count + 1 of them, some empty): *first_out, *last_out. */
static void stretch_of(const struct arena_holes *holes, uint32_t index,
		       uint64_t from, uint64_t end, uint64_t *first_out,
		       uint64_t *last_out)
{
	const uint32_t count = holes != NULL ? holes->count : 0;
	const uint64_t after = index == 0 || holes == NULL ?
				       from :
				       holes->extents[index - 1u][1];
	const uint64_t before = index < count ? holes->extents[index][0] : end;
	*first_out = after > from ? after : from;
	*last_out = before > *first_out ? before : *first_out;
}

result_status card_state_set(const struct card_state *state,
			     uint32_t card_index,
			     const struct backend_operations *backend,
			     struct device_card *card, void *staging,
			     uint64_t wait_limit_nanoseconds,
			     bool *staging_is_read)
{
	const struct arena_holes *const holes = state->holes;
	const uint64_t image_bytes = state->image_byte_count;
	const uint64_t image_offset = state->image_offset;
	const uint64_t end = state->end;
	const uint64_t state_bytes = end - image_offset;
	const uint64_t word_bytes = PACK_DIGEST_WORD_BYTES;
	const uint32_t hole_count = holes != NULL ? holes->count : 0;
	const uint64_t zeros_from = image_offset + image_bytes;
	const bool last_held = hole_count == 0 ||
			       holes->extents[hole_count - 1u][1] <=
				       end - word_bytes;
	uint64_t ticket = 0, expected = 0, digest = 0;
	uint32_t kernel = BACKEND_NO_KERNEL;
	result_status status = holes_fit(holes, image_offset, zeros_from, end) ?
				       STATUS_OK :
				       STATUS_INVALID_ARGUMENT;
	status = status == STATUS_OK ?
			 backend->kernel_prepare(card, KERNEL_FILE_FILL,
						 KERNEL_FILL_WORDS,
						 FILL_RECORD_BYTES, &kernel) :
			 status;
	status = status == STATUS_OK && last_held ?
			 backend->digest(card, end - word_bytes, word_bytes,
					 wait_limit_nanoseconds, &digest) :
			 status;
	for (uint32_t hole = 0; status == STATUS_OK && hole <= hole_count;
	     hole++) {
		uint64_t first = 0, last = 0;
		stretch_of(holes, hole, zeros_from, end, &first, &last);
		status = last > first || hole_count == 0 ?
				 zeros_launch(backend, card, kernel, first,
					      last) :
				 status;
	}
	if (status == STATUS_OK && image_bytes != 0) {
		memcpy(staging, state->image, (size_t)image_bytes);
		status = backend->upload_begin(card, image_offset, staging,
					       image_bytes, &ticket);
		*staging_is_read = status == STATUS_OK;
		status = status == STATUS_OK ?
				 pack_digest_of_host_bytes(
					 state->image, image_bytes, &expected) :
				 status;
	}
	expected += hole_count == 0 ? zeros_digest(image_bytes / word_bytes,
						   state_bytes / word_bytes) :
				      0;
	if (status == STATUS_OK && image_bytes != 0) {
		status = backend->upload_wait(card, ticket,
					      wait_limit_nanoseconds);
		*staging_is_read = status != STATUS_OK;
	}
	status = status == STATUS_OK ?
			 backend->launch_wait(card, wait_limit_nanoseconds) :
			 status;
	/* without holes one digest of the state; with them the image's, then each stretch's of zeros */
	const uint64_t whole = hole_count == 0 ? state_bytes : image_bytes;
	status = status == STATUS_OK && whole != 0 ?
			 backend->digest(card, image_offset, whole,
					 wait_limit_nanoseconds, &digest) :
			 status;
	bool differs = status == STATUS_OK && whole != 0 && digest != expected;
	for (uint32_t hole = 0; hole_count != 0 && !differs &&
				status == STATUS_OK && hole <= hole_count;
	     hole++) {
		uint64_t first = 0, last = 0;
		stretch_of(holes, hole, zeros_from, end, &first, &last);
		status = last > first ?
				 backend->digest(card, first, last - first,
						 wait_limit_nanoseconds,
						 &digest) :
				 status;
		differs = status == STATUS_OK && last > first &&
			  digest !=
				  zeros_digest(0, (last - first) / word_bytes);
	}
	status = differs ? STATUS_DEVICE_ERROR : status;
	if (status != STATUS_OK) {
		LOG_ERROR(
			"card %" PRIu32 ": its state, arena bytes %" PRIu64
			" to %" PRIu64 ", was not set%s: %s",
			card_index, image_offset, end,
			differs ?
				", the card's digest of it differs from the host's" :
				"",
			status_text(status));
	}
	return status;
}
