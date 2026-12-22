/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* WebP RIFF framing (RFC 9649, section 2). All slices borrow the input.
 * Skip metadata and retain only the first image of an animation. */
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "common/hooks.h"
#include "image_webp.h"
#include "image_vp8.h"
#include "image_vp8l.h"

#define RIFF_BYTES 12u
#define CHUNK_HEADER 8u
#define FOURCC 4u
#define VP8X_BYTES 10u
#define VP8X_ANIMATED 2u
#define VP8X_WIDTH 4u
#define VP8X_HEIGHT 7u
#define ANIM_BYTES 6u
#define FRAME_HEADER 16u
#define FRAME_VERTICAL 3u
#define FRAME_WIDTH 6u
#define FRAME_HEIGHT 9u
#define FRAME_OFFSET_SCALE 2u
#define ALPHA_COMPRESSION_MASK 3u
#define ALPHA_PREPROCESSING_MASK 0x30u
#define ALPHA_LEVEL_REDUCTION 0x10u
#define ALPHA_FILTER_SHIFT 2u
#define ALPHA_FILTER_MASK 3u
#define BYTE_BITS 8u
#define RGB_BYTES 3u
#define FIELD_BYTES 3u
#define INVALID STATUS_INVALID_ARGUMENT

struct slice {
	const uint8_t *bytes;
	size_t size;
};

struct frame {
	struct slice alpha, payload;
	uint32_t left, top, width, height;
	bool lossless;
};

static uint32_t little_endian(const uint8_t *bytes, unsigned count)
{
	uint32_t value = 0;
	for (unsigned index = 0; index < count; ++index)
		value |= (uint32_t)bytes[index] << (index * BYTE_BITS);
	return value;
}

static bool next_chunk(struct slice *stream, struct slice *chunk)
{
	if (stream->size < CHUNK_HEADER)
		return false;
	size_t size = little_endian(stream->bytes + FOURCC, FOURCC);
	if (size > stream->size - CHUNK_HEADER)
		return false;
	/* the last chunk may omit its pad byte */
	size_t padded = size + (size & 1u);
	padded = padded > stream->size - CHUNK_HEADER ? size : padded;
	const uint8_t *bytes = stream->bytes + CHUNK_HEADER;
	*chunk = (struct slice){ .bytes = bytes, .size = size };
	stream->bytes = bytes + padded;
	stream->size -= CHUNK_HEADER + padded;
	return true;
}

static bool frame_chunk(struct frame *frame, const uint8_t *kind,
			struct slice chunk)
{
	if (memcmp(kind, "ALPH", FOURCC) == 0) {
		if (frame->alpha.bytes || frame->payload.bytes ||
		    !frame->width || chunk.size <= 1u)
			return false;
		frame->alpha = chunk;
	} else if (memcmp(kind, "VP8L", FOURCC) == 0 ||
		   memcmp(kind, "VP8 ", FOURCC) == 0) {
		bool lossless = memcmp(kind, "VP8L", FOURCC) == 0;
		if (frame->payload.bytes || !chunk.size ||
		    (lossless && frame->alpha.bytes))
			return false;
		frame->payload = chunk;
		frame->lossless = lossless;
	}
	return true;
}

static bool animation_frame(struct slice chunk, uint32_t width, uint32_t height,
			    struct frame *first)
{
	if (chunk.size < FRAME_HEADER)
		return false;
	struct frame frame = {
		.left = FRAME_OFFSET_SCALE *
			little_endian(chunk.bytes, FIELD_BYTES),
		.top = FRAME_OFFSET_SCALE *
		       little_endian(chunk.bytes + FRAME_VERTICAL, FIELD_BYTES),
		.width = 1u +
			 little_endian(chunk.bytes + FRAME_WIDTH, FIELD_BYTES),
		.height = 1u +
			  little_endian(chunk.bytes + FRAME_HEIGHT, FIELD_BYTES)
	};
	if (frame.left + frame.width > width ||
	    frame.top + frame.height > height)
		return false;
	chunk.bytes += FRAME_HEADER;
	chunk.size -= FRAME_HEADER;
	while (chunk.size) {
		const uint8_t *kind = chunk.bytes;
		struct slice part;
		if (!next_chunk(&chunk, &part))
			return false;
		if (!frame_chunk(&frame, kind, part))
			return false;
	}
	if (!frame.payload.bytes)
		return false;
	if (!first->payload.bytes)
		*first = frame;
	return true;
}

enum alpha_filter { ALPHA_PLAIN, ALPHA_LEFT, ALPHA_ABOVE, ALPHA_GRADIENT };

/* Undo the plane's prediction (RFC 9649, ALPH): the first row and column are predicted from their one neighbor */
static void unfilter(uint8_t *plane, uint32_t width, uint32_t height,
		     unsigned filter)
{
	for (uint32_t row = 0; filter != ALPHA_PLAIN && row < height; ++row) {
		uint8_t *const line = plane + (size_t)row * width;
		const uint8_t *const above = row != 0 ? line - width : NULL;
		for (uint32_t column = 0; column < width; ++column) {
			int estimate = 0;
			if (column == 0) {
				estimate = above ? above[0] : 0;
			} else if (!above || filter == ALPHA_LEFT) {
				estimate = line[column - 1u];
			} else if (filter == ALPHA_ABOVE) {
				estimate = above[column];
			} else {
				estimate = line[column - 1u] + above[column] -
					   above[column - 1u];
				estimate = estimate < 0		? 0 :
					   estimate > UINT8_MAX ? UINT8_MAX :
								  estimate;
			}
			line[column] = (uint8_t)(line[column] + estimate);
		}
	}
}

MUST_CHECK static result_status decode_alpha(const struct frame *frame,
					     uint8_t **plane_out)
{
	const uint8_t *const alpha = frame->alpha.bytes;
	const unsigned compression = alpha[0] & ALPHA_COMPRESSION_MASK;
	const size_t count = (size_t)frame->width * frame->height;
	uint8_t *plane = NULL;
	if ((alpha[0] & ALPHA_PREPROCESSING_MASK) > ALPHA_LEVEL_REDUCTION ||
	    compression > 1u || count == 0 ||
	    (!compression && frame->alpha.size - 1u != count))
		return INVALID;
	if (compression) {
		const result_status status =
			image_vp8l_alpha(alpha + 1, frame->alpha.size - 1u,
					 frame->width, frame->height, &plane);
		if (status != STATUS_OK)
			return status;
	} else {
		plane = FAULT_POINT(webp_alpha) ? NULL : malloc(count);
		if (!plane)
			return STATUS_OUT_OF_MEMORY;
		memcpy(plane, alpha + 1, count);
	}
	unfilter(plane, frame->width, frame->height,
		 (alpha[0] >> ALPHA_FILTER_SHIFT) & ALPHA_FILTER_MASK);
	*plane_out = plane;
	return STATUS_OK;
}

MUST_CHECK static result_status decode_frame(const struct frame *frame,
					     struct image_rgb *image)
{
	const struct slice payload = frame->payload;
	if (frame->lossless)
		return image_vp8l_decode(payload.bytes, payload.size, image);
	uint8_t *plane = NULL;
	result_status status =
		frame->alpha.bytes ? decode_alpha(frame, &plane) : STATUS_OK;
	if (status == STATUS_OK)
		status = image_vp8_decode(payload.bytes, payload.size, image);
	/* The caller refuses a payload whose size is not the frame's */
	if (status == STATUS_OK && plane && image->width == frame->width &&
	    image->height == frame->height)
		for (size_t index = 0;
		     index < (size_t)image->width * image->height; ++index)
			for (unsigned channel = 0; channel < RGB_BYTES;
			     ++channel) {
				uint8_t *const color = image->pixels +
						       index * RGB_BYTES +
						       channel;
				*color = image_blend(*color, plane[index]);
			}
	free(plane);
	return status;
}

result_status image_webp_decode(const uint8_t *bytes, size_t byte_count,
				struct image_rgb *image_out)
{
	if (!bytes || !image_out || byte_count < RIFF_BYTES ||
	    byte_count > IMAGE_MAX_BYTES ||
	    memcmp(bytes, "RIFF", FOURCC) != 0 ||
	    memcmp(bytes + CHUNK_HEADER, "WEBP", FOURCC) != 0)
		return INVALID;
	/* As libwebp: the RIFF size bounds the chunks, and bytes after it are ignored */
	const size_t riff_size = little_endian(bytes + FOURCC, FOURCC);
	if (riff_size < FOURCC || riff_size > byte_count - CHUNK_HEADER)
		return INVALID;
	struct slice stream = { .bytes = bytes + RIFF_BYTES,
				.size = riff_size - FOURCC };
	struct frame frame = { 0 };
	bool animated = false, have_control = false;
	uint32_t width = 0, height = 0;
	while (stream.size) {
		const uint8_t *kind = stream.bytes;
		struct slice chunk;
		if (!next_chunk(&stream, &chunk))
			return INVALID;
		if (memcmp(kind, "VP8X", FOURCC) == 0) {
			if (kind != bytes + RIFF_BYTES ||
			    chunk.size < VP8X_BYTES)
				return INVALID;
			width = 1u + little_endian(chunk.bytes + VP8X_WIDTH,
						   FIELD_BYTES);
			height = 1u + little_endian(chunk.bytes + VP8X_HEIGHT,
						    FIELD_BYTES);
			if (width > IMAGE_MAX_DIMENSION ||
			    height > IMAGE_MAX_DIMENSION ||
			    (uint64_t)width * height > IMAGE_MAX_PIXELS)
				return INVALID;
			animated = (chunk.bytes[0] & VP8X_ANIMATED) != 0;
			frame.width = width;
			frame.height = height;
		} else if (animated) {
			if (memcmp(kind, "ANIM", FOURCC) == 0) {
				if (have_control || chunk.size != ANIM_BYTES)
					return INVALID;
				have_control = true;
			} else if (memcmp(kind, "ANMF", FOURCC) == 0) {
				if (!have_control)
					return INVALID;
				if (!animation_frame(chunk, width, height,
						     &frame))
					return INVALID;
			} else if (memcmp(kind, "VP8 ", FOURCC) == 0 ||
				   memcmp(kind, "VP8L", FOURCC) == 0 ||
				   memcmp(kind, "ALPH", FOURCC) == 0) {
				return INVALID;
			}
		} else if (!frame_chunk(&frame, kind, chunk)) {
			return INVALID;
		}
	}
	const size_t canvas_pixels = (size_t)width * height;
	if (!frame.payload.bytes || (animated && !canvas_pixels))
		return INVALID;
	struct image_rgb image = { 0 };
	result_status status = decode_frame(&frame, &image);
	if (status != STATUS_OK)
		return status;
	if (frame.width &&
	    (frame.width != image.width || frame.height != image.height)) {
		image_rgb_destroy(&image);
		return INVALID;
	}
	if (animated && (image.width != width || image.height != height)) {
		/* The canvas around the first frame is transparent. At most two 96 MiB RGB buffers coexist during
		 * this copy. */
		uint8_t *canvas = FAULT_POINT(webp_canvas) ?
					  NULL :
					  malloc(canvas_pixels * RGB_BYTES);
		if (!canvas) {
			image_rgb_destroy(&image);
			return STATUS_OUT_OF_MEMORY;
		}
		memset(canvas, IMAGE_BACKGROUND, canvas_pixels * RGB_BYTES);
		const size_t row_bytes = (size_t)image.width * RGB_BYTES;
		for (size_t row = 0; row < image.height; ++row)
			memcpy(canvas + ((frame.top + row) * width +
					 frame.left) *
						RGB_BYTES,
			       image.pixels + row * row_bytes, row_bytes);
		image_rgb_destroy(&image);
		image = (struct image_rgb){ .pixels = canvas,
					    .width = width,
					    .height = height };
	}
	*image_out = image;
	return STATUS_OK;
}
