/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * request_images.h: bounded data URLs and the request-owned vision inputs in rendered prompt order.
 *
 * The decoder validates base64 without allocating when decoded is NULL. A zero count means an HTTP(S)
 * source, fetched only in prepare after validation of all sources. Raw base64 is for typed image blocks.
 * Prepare receives a checked template result's image sources and the same messages JSON, and the model's processor
 * (NULL: a model without one, which refuses a decodable image as unsupported). It decodes and preprocesses only after
 * request_read checks inline sizes, URL syntax and the image count. Success transfers buffers to the
 * caller. Destroy releases them. On failure the output is untouched and refusal names the image error.
 * Expand replaces each trusted image token (the model's, image_token) by its planned span, all positions retaining
 * it. Literal payload spellings do not produce that added token. The image spans are in order and token_begin is
 * their first position. It validates all capacity/count bounds before changing either the token array or image
 * metadata.
 */
#ifndef REQUEST_IMAGES_H
#define REQUEST_IMAGES_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "image.h"
#include "image_fetch.h"
#include "common/json.h"
#include "common/status.h"

#define CHAT_IMAGE_IDENTITY_BYTES 32u
#define CHAT_IMAGE_URL_INVALID "invalid_image_url"
#define CHAT_IMAGE_URL_REMOTE "remote_image_url"
#define CHAT_IMAGE_FORMAT_UNSUPPORTED "unsupported_image_format"
#define CHAT_IMAGE_BYTES_LIMIT "image_bytes_limit"
#define CHAT_IMAGE_PIXELS_LIMIT "image_pixels_limit"
#define CHAT_IMAGE_COUNT_LIMIT "image_count_limit"
#define CHAT_IMAGE_SCANS_LIMIT "image_scans_limit"
#define CHAT_IMAGE_MEMORY_LIMIT "image_memory_limit"
#define CHAT_IMAGE_ROLE_INVALID "image_role_not_allowed"
#define CHAT_IMAGE_DATA_INVALID "invalid_image_data"
#define CHAT_IMAGES_UNSUPPORTED "images_not_supported"

/* A refusal of a request's images: the server's own failure (internal, with no message or code), or the
 * request's, with the code and the message its error carries. The front end answers the first as a server
 * error and the rest as a bad request. */
struct image_refusal {
	bool internal;
	const char *message;
	const char *code;
};
/* One image of a rendered prompt: the URL or raw payload, including JSON quotes (none: url_end 0, with the
 * refusal its part names, or NULL), and whether its part asks for detail "low" (every other value is the default) */
struct chat_image_source {
	size_t url_begin, url_end;
	bool raw_base64;
	bool low_detail;
	const char *refusal;
};

struct chat_image_input {
	uint8_t *bytes;
	uint16_t *patches;
	size_t byte_count;
	struct image_plan plan;
	uint32_t token_begin;
	bool low_detail;
	uint8_t digest
		[CHAT_IMAGE_IDENTITY_BYTES]; /* of bytes (chat_images_process) */
	/* of the images up to this one (chat_images_identity) */
	uint8_t identity[CHAT_IMAGE_IDENTITY_BYTES];
};

struct chat_images {
	struct chat_image_input images[IMAGE_MAX_IMAGES];
	uint32_t count;
	/* --image_prefix=0: a prompt is compared with all its images, never with its first ones */
	bool is_whole;
};

bool chat_image_part_read(struct json_scratch *scratch, struct json_value part,
			  struct json_value type,
			  struct chat_image_source *source);
MUST_CHECK uint32_t chat_image_source_decode(const char *url, size_t url_bytes,
					     bool raw, uint8_t *decoded,
					     size_t decoded_capacity,
					     size_t *byte_count_out,
					     struct image_refusal *refusal_out);
/* Load owns the original bytes. Process adds patches and the originals' digests, refusing a request whose originals
 * and patches together pass IMAGE_MAX_REQUEST_BYTES before allocating the patches that would, and one whose headers
 * together declare more than IMAGE_MAX_REQUEST_PIXELS before decoding any. most_tokens is the server's most of one
 * image (0: the model's). Both run on an image worker, never on the server's polling thread. Always destroy after a
 * successful load. A load takes images one after another and stops at the first whose original brings the request's
 * past IMAGE_MAX_REQUEST_BYTES, so it never holds more than that and one image. load_through: through a fetch that
 * is not image_fetch (a test's). Both look at is_cancelled (NULL: never) before each image and end with an internal
 * refusal once it is set: another thread sets it when nobody waits for the images any more. */
MUST_CHECK uint32_t chat_images_load(const char *messages_json,
				     size_t messages_byte_count,
				     const struct chat_image_source *sources,
				     uint32_t source_count, bool allow_private,
				     const atomic_bool *is_cancelled,
				     struct chat_images *images_out,
				     struct image_refusal *refusal_out);
MUST_CHECK uint32_t chat_images_load_through(
	image_fetch_function fetch, const char *messages_json,
	size_t messages_byte_count, const struct chat_image_source *sources,
	uint32_t source_count, bool allow_private,
	const atomic_bool *is_cancelled, struct chat_images *images_out,
	struct image_refusal *refusal_out);
MUST_CHECK uint32_t chat_images_process(struct chat_images *images,
					const struct image_processor *processor,
					uint32_t most_tokens,
					const atomic_bool *is_cancelled,
					struct image_refusal *refusal_out);
MUST_CHECK uint32_t chat_images_prepare(
	const char *messages_json, size_t messages_byte_count,
	const struct chat_image_source *sources, uint32_t source_count,
	bool allow_private, const struct image_processor *processor,
	uint32_t most_tokens, struct chat_images *images_out,
	struct image_refusal *refusal_out);
MUST_CHECK result_status chat_images_expand(struct chat_images *images,
					    uint32_t image_token,
					    uint32_t *tokens,
					    uint32_t token_capacity,
					    uint32_t *token_count);
/* The identity of prepared images in a prompt, and in each image's own field that of the images up to it: SHA-256
 * over the encoder revision domain, the math identity, and each image's token offset, planned width and height,
 * limits and digest, in order. So an image's identity holds everything before it, and a changed early image changes
 * every later one. The originals are not read: this runs on the polling thread. Scalars are uint64 little-endian.
 * math_identity binds the encoder's selected arithmetic class/mode. With no images the identity is all zero for
 * every math identity, as a text-only prompt's or session's always was. */
MUST_CHECK result_status
chat_images_identity(struct chat_images *images, uint64_t math_identity,
		     uint8_t identity_out[CHAT_IMAGE_IDENTITY_BYTES]);
/* What a prompt (its images, or NULL; its whole identity) is compared with held tokens of identity held under: held's
 * own where it is that of the prompt's first images, none of them included, and token_count then falls to one behind
 * the next image's place, so that the prompt keeps no more than the tokens before it; else, and where the images are
 * is_whole, the whole identity. The comparison of the tokens decides together with it. */
const uint8_t *chat_images_lineage(const struct chat_images *images,
				   const uint8_t *identity, const uint8_t *held,
				   uint32_t *token_count);
/* A kept prefix never ends inside an image: kept, or where that is behind an image's first token and before its end,
 * the image's place down to a multiple of granule (a power of two), and so on where that lies inside the image before
 * it. */
uint32_t chat_images_cut(const struct chat_images *images, uint32_t kept,
			 uint32_t granule);
/* The first image's place in the prompt, where a beginning it shares with others ends: 0 where the images are is_whole,
 * UINT32_MAX without images */
uint32_t chat_images_first(const struct chat_images *images);
void chat_images_destroy(struct chat_images *images);
/* The host memory the images hold: their originals and prepared patches */
size_t chat_images_bytes(const struct chat_images *images);

#endif
