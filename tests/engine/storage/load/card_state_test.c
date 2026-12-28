/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A card's state (card_state.h) on the host-memory backend: the image and the zeros over garbage, holes left as they
 * were, an extent that is no hole refused, an upload that arrives wrong, and a state long enough for the threads of
 * the zeros' digest, whole and with one word that is no zero. */
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "engine/backend/fill_records.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/storage/load/card_state.h"
#include "support/host_memory_backend.h"

#define TEST_IMAGE_OFFSET 4096u
#define TEST_IMAGE_BYTES 1024u
#define TEST_END 65536u
#define TEST_LONG_END \
	12582936u /* 12 MiB and three words: no equal parts, no whole vectors */
#define TEST_MIDDLE 32768u
#define TEST_GARBAGE 0xC3
#define TEST_WAIT_NANOSECONDS 1000000000ull
#define TEST_MOST_HOLES 3u
#define TEST_VALUE_STEP 7u

typedef uint64_t test_extent[BACKEND_EXTENT_WORDS];

static unsigned char image[TEST_IMAGE_BYTES];
static struct device_card *card;
static unsigned failures, states, refused;
static uint64_t left_byte; /* 0, or a byte of the arena the zeros leave out */

static void expect(bool value, const char *message)
{
	if (!value) {
		(void)fprintf(stderr, "FAILED: %s\n", message);
		failures++;
	}
}

/* fill_words_entry in host memory */
static bool fill_stand_in(const struct kernel_launch *launch,
			  uint32_t card_index, unsigned char *arena,
			  uint64_t arena_byte_count, void *context)
{
	struct fill_record record;
	memcpy(&record, launch->argument, sizeof(record));
	(void)card_index;
	(void)context;
	const uint64_t bytes = record.word_count * FILL_WORD_BYTES;
	if (record.value != 0 || record.arena_byte_offset > arena_byte_count ||
	    bytes > arena_byte_count - record.arena_byte_offset)
		return false;
	const unsigned char left = arena[left_byte];
	memset(arena + record.arena_byte_offset, 0, (size_t)bytes);
	arena[left_byte] = left_byte != 0 ? left : arena[left_byte];
	return true;
}

/* The card open, every byte garbage; its staging. NULL where that failed. */
static void *card_opened(uint64_t arena_bytes)
{
	const struct backend_operations *const backend =
		&test_host_memory_backend;
	const uint64_t staging_bytes = arena_bytes > TEST_END ? arena_bytes :
								TEST_END;
	void *staging = NULL;
	uint64_t ticket = 0;
	test_host_memory_backend_reset(1u, staging_bytes);
	test_host_memory_backend_set_arithmetic_class(0,
						      ARITHMETIC_CLASS_SM_80);
	const bool ready =
		test_host_memory_backend_set_stand_in(KERNEL_FILE_FILL,
						      KERNEL_FILL_WORDS,
						      fill_stand_in,
						      NULL) == STATUS_OK &&
		backend->staging_allocate(staging_bytes, &staging) ==
			STATUS_OK &&
		backend->card_open(0, arena_bytes, &card) == STATUS_OK;
	if (ready)
		memset(staging, TEST_GARBAGE, staging_bytes);
	expect(ready &&
		       backend->upload_begin(card, 0, staging, arena_bytes,
					     &ticket) == STATUS_OK &&
		       backend->upload_wait(card, ticket,
					    TEST_WAIT_NANOSECONDS) == STATUS_OK,
	       "a card opens on garbage");
	return staging;
}

static void card_closed(void *staging)
{
	test_host_memory_backend.staging_free(staging);
	expect(test_host_memory_backend.card_close(card, TEST_WAIT_NANOSECONDS),
	       "the card closes");
	card = NULL;
}

MUST_CHECK static result_status state_set_to(uint64_t end,
					     const struct arena_holes *holes,
					     void *staging,
					     bool *staging_is_read)
{
	const struct card_state state = { .image_offset = TEST_IMAGE_OFFSET,
					  .image_byte_count = TEST_IMAGE_BYTES,
					  .end = end,
					  .image = image,
					  .holes = holes };
	return card_state_set(&state, 0, &test_host_memory_backend, card,
			      staging, TEST_WAIT_NANOSECONDS, staging_is_read);
}

MUST_CHECK static result_status state_set(const struct arena_holes *holes,
					  void *staging, bool *staging_is_read)
{
	return state_set_to(TEST_END, holes, staging, staging_is_read);
}

/* What byte `at` of the arena holds behind card_state_set: garbage before the state and in a hole */
static unsigned char byte_expected(const struct arena_holes *holes, uint64_t at)
{
	if (at < TEST_IMAGE_OFFSET)
		return TEST_GARBAGE;
	if (at < TEST_IMAGE_OFFSET + TEST_IMAGE_BYTES)
		return image[at - TEST_IMAGE_OFFSET];
	for (uint32_t hole = 0; holes != NULL && hole < holes->count; hole++)
		if (at >= holes->extents[hole][0] &&
		    at < holes->extents[hole][1])
			return TEST_GARBAGE;
	return 0;
}

static void takes(const struct arena_holes *holes, const char *message)
{
	void *const staging = card_opened(TEST_END);
	bool staging_is_read = false;
	bool same = state_set(holes, staging, &staging_is_read) == STATUS_OK &&
		    !staging_is_read;
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(card);
	for (uint64_t at = 0; same && at < TEST_END; at++)
		same = arena[at] == byte_expected(holes, at);
	expect(same, message);
	states++;
	card_closed(staging);
}

static void refuses(const struct arena_holes *holes, const char *message)
{
	void *const staging = card_opened(TEST_END);
	bool staging_is_read = false, untouched = true;
	const result_status status =
		state_set(holes, staging, &staging_is_read);
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(card);
	for (uint64_t at = 0; at < TEST_END; at++)
		untouched = untouched && arena[at] == TEST_GARBAGE;
	expect(status == STATUS_INVALID_ARGUMENT && untouched &&
		       !staging_is_read,
	       message);
	refused++;
	card_closed(staging);
}

static void long_state(uint64_t left, result_status wanted, const char *message)
{
	void *const staging = card_opened(TEST_LONG_END);
	bool staging_is_read = false;
	left_byte = left;
	bool holds = state_set_to(TEST_LONG_END, NULL, staging,
				  &staging_is_read) == wanted &&
		     !staging_is_read;
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(card);
	for (uint64_t at = 0; holds && at < TEST_LONG_END; at++)
		holds = arena[at] == (left != 0 && at == left ?
					      TEST_GARBAGE :
					      byte_expected(NULL, at));
	expect(holds, message);
	left_byte = 0;
	states++;
	card_closed(staging);
}

int main(void)
{
	const uint64_t from = TEST_IMAGE_OFFSET + TEST_IMAGE_BYTES,
		       word = PACK_DIGEST_WORD_BYTES,
		       after = from + word + word;
	for (uint32_t at = 0; at < TEST_IMAGE_BYTES; at++)
		image[at] = (unsigned char)(at * TEST_VALUE_STEP + 1u);

	takes(NULL, "the image, then zeros, over garbage");
	const test_extent inside[TEST_MOST_HOLES] = { { from, from + word },
						      { after, TEST_MIDDLE },
						      { TEST_MIDDLE,
							TEST_END - word } };
	const struct arena_holes three = { inside, TEST_MOST_HOLES };
	takes(&three,
	      "holes at the image's end, side by side and before the last word");
	const test_extent last[] = { { TEST_MIDDLE, TEST_END } };
	const struct arena_holes to_the_end = { last, 1u };
	takes(&to_the_end, "a hole to the arena's end");
	const test_extent all[] = { { from, TEST_END } };
	const struct arena_holes whole = { all, 1u };
	takes(&whole, "a hole of every byte behind the image");
	const struct arena_holes none = { NULL, 0 };
	takes(&none, "a list of no holes");

	const test_extent bad[][BACKEND_EXTENT_WORDS] = {
		{ { from + word, after }, { from, from + word } },
		{ { from, after }, { from + word, TEST_END } },
		{ { from, from }, { from + word, TEST_END } },
		{ { from, from + 1u }, { from + word, TEST_END } },
		{ { from - word, from + word }, { TEST_MIDDLE, TEST_END } },
		{ { from, from + word }, { TEST_MIDDLE, TEST_END + word } }
	};
	static const char *const why[] = {
		"holes out of order",  "holes that overlap",
		"a hole of no bytes",  "a hole off the digest's words",
		"a hole in the image", "a hole past the end"
	};
	for (uint32_t index = 0; index < sizeof(bad) / sizeof(bad[0]);
	     index++) {
		const struct arena_holes holes = { bad[index],
						   BACKEND_EXTENT_WORDS };
		refuses(&holes, why[index]);
	}

	void *staging = card_opened(TEST_END);
	bool staging_is_read = false;
	test_host_memory_backend_flip_bit_in_next_upload(
		0, TEST_IMAGE_OFFSET + TEST_IMAGE_BYTES - 1u);
	expect(state_set(&three, staging, &staging_is_read) ==
			       STATUS_DEVICE_ERROR &&
		       !staging_is_read,
	       "an image that arrives with a bit turned, beside holes");
	card_closed(staging);
	staging = card_opened(TEST_END - word);
	expect(state_set(NULL, staging, &staging_is_read) != STATUS_OK,
	       "an arena a word short of the state");
	card_closed(staging);
	long_state(0, STATUS_OK, "a long state");
	long_state(TEST_LONG_END - 1u, STATUS_DEVICE_ERROR,
		   "a long state whose last word is no zero");
	long_state(TEST_LONG_END / TEST_MOST_HOLES, STATUS_DEVICE_ERROR,
		   "a long state with a word in the middle that is no zero");
	(void)printf("card_state_test: %u states, %u refused, %u failures\n",
		     states, refused, failures);
	return failures == 0 ? 0 : 1;
}
