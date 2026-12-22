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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "image.h"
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
 * refusal its part names, or NULL) */
struct chat_image_source {
	size_t url_begin, url_end;
	bool raw_base64;
	const char *refusal;
};

struct chat_image_input {
	uint8_t *bytes;
	uint16_t *patches;
	size_t byte_count;
	struct image_plan plan;
	uint32_t token_begin;
};

struct chat_images {
	struct chat_image_input images[IMAGE_MAX_IMAGES];
	uint32_t count;
};

bool chat_image_part_read(struct json_scratch *scratch, struct json_value part,
			  struct json_value type,
			  struct chat_image_source *source);
MUST_CHECK uint32_t chat_image_source_decode(const char *url, size_t url_bytes,
					     bool raw, uint8_t *decoded,
					     size_t decoded_capacity,
					     size_t *byte_count_out,
					     struct image_refusal *refusal_out);
/* Load owns the original bytes. Process adds patches, refusing a request whose originals and patches together pass
 * IMAGE_MAX_REQUEST_BYTES before allocating the patches that would. Both run on an image worker, never on the
 * server's polling thread. Always destroy after a successful load. */
MUST_CHECK uint32_t chat_images_load(const char *messages_json,
				     size_t messages_byte_count,
				     const struct chat_image_source *sources,
				     uint32_t source_count, bool allow_private,
				     struct chat_images *images_out,
				     struct image_refusal *refusal_out);
MUST_CHECK uint32_t chat_images_process(struct chat_images *images,
					const struct image_processor *processor,
					struct image_refusal *refusal_out);
MUST_CHECK uint32_t chat_images_prepare(
	const char *messages_json, size_t messages_byte_count,
	const struct chat_image_source *sources, uint32_t source_count,
	bool allow_private, const struct image_processor *processor,
	struct chat_images *images_out, struct image_refusal *refusal_out);
MUST_CHECK result_status chat_images_expand(struct chat_images *images,
					    uint32_t image_token,
					    uint32_t *tokens,
					    uint32_t token_capacity,
					    uint32_t *token_count);
/* SHA-256 over the encoder revision domain, math identity, image count, ordered token offsets and
 * length-delimited original bytes. Scalars are uint64 little-endian. math_identity binds the encoder's
 * selected arithmetic class/mode. With no images the identity is all zero for every math identity,
 * preserving existing text-only reuse and snapshot keys. */
MUST_CHECK result_status
chat_images_identity(const struct chat_images *images, uint64_t math_identity,
		     uint8_t identity_out[CHAT_IMAGE_IDENTITY_BYTES]);
void chat_images_destroy(struct chat_images *images);
/* The host memory the images hold: their originals and prepared patches */
size_t chat_images_bytes(const struct chat_images *images);

#endif
