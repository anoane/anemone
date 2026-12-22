/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Bounded RGB8 readers. Both formats need at most one 96 MiB output and
 * the GIF reader uses another 16 KiB of stack for its LZW dictionary. */
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "common/hooks.h"
#include "image_bitmap.h"

#define BYTE_BITS 8u
#define WORD_BYTES 2u
#define WORD_BITS 16u
#define RGB_BYTES 3u
#define BLUE_INDEX 2u
#define GIF_SIGNATURE 6u
#define GIF_HEADER 13u
#define GIF_WIDTH 6u
#define GIF_HEIGHT 8u
#define GIF_FLAGS 10u
#define GIF_BACKGROUND 11u
#define GIF_HAS_COLORS 0x80u
#define GIF_TABLE_BITS 7u
#define GIF_INTERLACED 0x40u
#define GIF_EXTENSION 0x21u
#define GIF_CONTROL 0xf9u
#define GIF_CONTROL_BYTES 4u
#define GIF_CONTROL_TRANSPARENT \
	1u /* the flag of a control block that names a transparent index */
#define GIF_DESCRIPTOR 0x2cu
#define GIF_TRAILER 0x3bu
#define GIF_FRAME_BYTES 9u
#define FRAME_TOP 2u
#define FRAME_WIDTH 4u
#define FRAME_HEIGHT 6u
#define FRAME_FLAGS 8u
#define GIF_MIN_BITS 2u
#define GIF_MAX_BITS 12u
#define GIF_CODES (1u << GIF_MAX_BITS)
#define GIF_PASSES 4u
#define BMP_HEADER 14u
#define BMP_DIB_MIN 40u
#define BMP_SIZE 2u
#define BMP_START 10u
#define BMP_WIDTH 18u
#define BMP_HEIGHT 22u
#define BMP_PLANES 26u
#define BMP_DEPTH 28u
#define BMP_COMPRESSION 30u
#define BMP_PIXEL_SIZE 34u
#define BMP_BGR 24u
#define BMP_BGRX 32u
#define BMP_ALIGNMENT 4u
#define INVALID STATUS_INVALID_ARGUMENT

static unsigned read_word(const uint8_t *bytes)
{
	return bytes[0] | ((unsigned)bytes[1] << BYTE_BITS);
}

static uint32_t read_dword(const uint8_t *bytes)
{
	return read_word(bytes) | (read_word(bytes + WORD_BYTES) << WORD_BITS);
}

static bool dimensions_valid(unsigned width, unsigned height)
{
	return width && height && width <= IMAGE_MAX_DIMENSION &&
	       height <= IMAGE_MAX_DIMENSION &&
	       (uint64_t)width * height <= IMAGE_MAX_PIXELS;
}

result_status image_bmp_decode(const uint8_t *bytes, size_t byte_count,
			       struct image_rgb *image_out)
{
	if (!bytes || !image_out || byte_count < BMP_HEADER + BMP_DIB_MIN ||
	    byte_count > IMAGE_MAX_BYTES || bytes[0] != 'B' ||
	    bytes[1] != 'M' || read_dword(bytes + BMP_SIZE) != byte_count)
		return INVALID;
	uint32_t start = read_dword(bytes + BMP_START);
	uint32_t header = read_dword(bytes + BMP_HEADER);
	if (start > byte_count || header > byte_count - BMP_HEADER ||
	    BMP_HEADER + header > start)
		return INVALID;
	unsigned depth = read_word(bytes + BMP_DEPTH);
	if (header < BMP_DIB_MIN || read_dword(bytes + BMP_COMPRESSION) != 0 ||
	    (depth != BMP_BGR && depth != BMP_BGRX))
		return STATUS_UNSUPPORTED;
	uint32_t width = read_dword(bytes + BMP_WIDTH),
		 height = read_dword(bytes + BMP_HEIGHT);
	bool top_down = height > INT32_MAX;
	if (top_down)
		height = 0u - height;
	if (!dimensions_valid(width, height) ||
	    read_word(bytes + BMP_PLANES) != 1)
		return INVALID;
	unsigned channels = depth / BYTE_BITS;
	size_t stride = ((size_t)width * channels + BMP_ALIGNMENT - 1u) &
			~(size_t)(BMP_ALIGNMENT - 1u);
	uint32_t declared = read_dword(bytes + BMP_PIXEL_SIZE);
	if (stride * height > byte_count - start ||
	    (declared && stride * height != declared))
		return INVALID;
	uint8_t *pixels = FAULT_POINT(bmp_pixels) ?
				  NULL :
				  malloc((size_t)width * height * RGB_BYTES);
	if (!pixels)
		return STATUS_OUT_OF_MEMORY;
	for (unsigned row = 0; row < height; ++row) {
		unsigned source = top_down ? row : height - 1u - row;
		const uint8_t *input = bytes + start + source * stride;
		uint8_t *output = pixels + (size_t)row * width * RGB_BYTES;
		for (unsigned column = 0; column < width; ++column) {
			output[0] = input[BLUE_INDEX];
			output[1] = input[1];
			output[BLUE_INDEX] = input[0];
			output += RGB_BYTES;
			input += channels;
		}
	}
	*image_out = (struct image_rgb){ .pixels = pixels,
					 .width = width,
					 .height = height };
	return STATUS_OK;
}

struct gif_frame {
	const uint8_t *colors, *blocks, *end;
	unsigned count, width, height, left, top, initial_bits;
	unsigned transparent; /* its transparent index; GIF_CODES: none */
	bool interlaced;
};

struct gif_stream {
	const uint8_t *cursor, *end;
	unsigned block_left, pending, bits;
};

static unsigned palette_count(unsigned flags)
{
	return (flags & GIF_HAS_COLORS) ?
		       1u << ((flags & GIF_TABLE_BITS) + 1u) :
		       0;
}

/* Return the first byte after the zero-size terminator. All data blocks
 * must fit, including extensions and frames beyond the displayed one. */
static const uint8_t *skip_blocks(const uint8_t *cursor, const uint8_t *end)
{
	while (cursor < end) {
		unsigned count = *cursor;
		++cursor;
		if (count == 0)
			return cursor;
		if (count > (size_t)(end - cursor))
			return NULL;
		cursor += count;
	}
	return NULL;
}

static bool first_frame(const uint8_t *cursor, const uint8_t *end,
			const uint8_t *colors, unsigned count, unsigned width,
			unsigned height, struct gif_frame *first)
{
	unsigned transparent = GIF_CODES;
	while (cursor < end) {
		unsigned marker = *cursor;
		++cursor;
		if (marker == GIF_TRAILER)
			return first->blocks && cursor == end;
		if (marker == GIF_EXTENSION) {
			if (cursor == end)
				return false;
			unsigned label = *cursor;
			++cursor;
			if (label == GIF_CONTROL &&
			    ((size_t)(end - cursor) <
				     GIF_CONTROL_BYTES + WORD_BYTES ||
			     cursor[0] != GIF_CONTROL_BYTES ||
			     cursor[GIF_CONTROL_BYTES + 1u] != 0))
				return false;
			if (label == GIF_CONTROL)
				transparent =
					(cursor[1] & GIF_CONTROL_TRANSPARENT) !=
							0 ?
						cursor[GIF_CONTROL_BYTES] :
						GIF_CODES;
			cursor = skip_blocks(cursor, end);
			if (!cursor)
				return false;
			continue;
		}
		if (marker != GIF_DESCRIPTOR ||
		    (size_t)(end - cursor) < GIF_FRAME_BYTES)
			return false;
		struct gif_frame frame = {
			.left = read_word(cursor),
			.top = read_word(cursor + FRAME_TOP),
			.width = read_word(cursor + FRAME_WIDTH),
			.height = read_word(cursor + FRAME_HEIGHT),
			.interlaced = (cursor[FRAME_FLAGS] & GIF_INTERLACED) !=
				      0,
			.colors = colors,
			.count = count,
			.transparent = transparent
		};
		transparent =
			GIF_CODES; /* a control block is the next frame's alone */
		if (!frame.width || !frame.height ||
		    frame.left + frame.width > width ||
		    frame.top + frame.height > height)
			return false;
		unsigned local = palette_count(cursor[FRAME_FLAGS]);
		cursor += GIF_FRAME_BYTES;
		if (local) {
			const size_t table_bytes = (size_t)local * RGB_BYTES;
			if ((size_t)(end - cursor) < table_bytes)
				return false;
			frame.colors = cursor;
			frame.count = local;
			cursor += table_bytes;
		}
		if (!frame.count || cursor == end || *cursor < GIF_MIN_BITS ||
		    *cursor > BYTE_BITS)
			return false;
		frame.initial_bits = *cursor;
		++cursor;
		if (cursor == end || !*cursor)
			return false;
		frame.blocks = cursor;
		cursor = skip_blocks(cursor, end);
		if (!cursor)
			return false;
		frame.end = cursor;
		if (!first->blocks)
			*first = frame;
	}
	return false;
}

static unsigned gif_code(struct gif_stream *stream, unsigned width)
{
	while (stream->bits < width) {
		if (!stream->block_left) {
			if (stream->cursor == stream->end || !*stream->cursor)
				return GIF_CODES;
			stream->block_left = *stream->cursor;
			++stream->cursor;
		}
		/* skip_blocks already checked this entire data block. */
		stream->pending |= (unsigned)*stream->cursor << stream->bits;
		++stream->cursor;
		--stream->block_left;
		stream->bits += BYTE_BITS;
	}
	unsigned code = stream->pending & ((1u << width) - 1u);
	stream->pending >>= width;
	stream->bits -= width;
	return code;
}

static bool gif_pixels(const struct gif_frame *frame, unsigned stride,
		       uint8_t *pixels)
{
	static const uint8_t starts[GIF_PASSES] = { 0, 4, 2, 1 };
	static const uint8_t steps[GIF_PASSES] = { 8, 8, 4, 2 };
	uint16_t parents[GIF_CODES];
	uint8_t tails[GIF_CODES], phrase[GIF_CODES];
	unsigned clear = 1u << frame->initial_bits, finish = clear + 1u;
	unsigned width = frame->initial_bits + 1u, next = finish + 1u,
		 previous = GIF_CODES;
	unsigned row = 0, column = 0, pass = 0, first = 0;
	unsigned remaining = frame->width * frame->height;
	struct gif_stream stream = { .cursor = frame->blocks,
				     .end = frame->end };
	for (;;) {
		unsigned code = gif_code(&stream, width);
		if (code == finish)
			return remaining == 0;
		if (code == clear) {
			next = finish + 1u;
			width = frame->initial_bits + 1u;
			previous = GIF_CODES;
			continue;
		}
		if (code >= GIF_CODES || code > next || (!remaining))
			return false;
		unsigned depth = 0, link = code;
		if (code == next) {
			/* The next entry is the previous phrase followed by its own first color. */
			if (previous == GIF_CODES)
				return false;
			phrase[depth] = (uint8_t)first;
			++depth;
			link = previous;
		}
		/* Every parent is a smaller, already defined code in the current dictionary. */
		while (link > finish) {
			if (link >= next || depth == GIF_CODES)
				return false;
			phrase[depth] = tails[link];
			++depth;
			link = parents[link];
		}
		if (link >= clear || depth == GIF_CODES || depth >= remaining)
			return false;
		first = link;
		phrase[depth] = (uint8_t)first;
		++depth;
		if (previous != GIF_CODES && next < GIF_CODES) {
			parents[next] = (uint16_t)previous;
			tails[next] = (uint8_t)first;
			++next;
			if (next == (1u << width) && width < GIF_MAX_BITS)
				++width;
		}
		previous = code;
		remaining -= depth;
		while (depth) {
			--depth;
			size_t color = phrase[depth];
			if (color >= frame->count || row >= frame->height)
				return false;
			size_t position = ((size_t)frame->top + row) * stride +
					  frame->left + column;
			if (color == frame->transparent)
				memset(pixels + position * RGB_BYTES,
				       IMAGE_BACKGROUND, RGB_BYTES);
			else
				memcpy(pixels + position * RGB_BYTES,
				       frame->colors + color * RGB_BYTES,
				       RGB_BYTES);
			++column;
			if (column == frame->width) {
				column = 0;
				row += frame->interlaced ? steps[pass] : 1u;
				while (frame->interlaced &&
				       row >= frame->height &&
				       pass + 1u < GIF_PASSES) {
					++pass;
					row = starts[pass];
				}
			}
		}
	}
}

result_status image_gif_decode(const uint8_t *bytes, size_t byte_count,
			       struct image_rgb *image_out)
{
	if (!bytes || !image_out || byte_count < GIF_HEADER ||
	    byte_count > IMAGE_MAX_BYTES ||
	    (memcmp(bytes, "GIF87a", GIF_SIGNATURE) != 0 &&
	     memcmp(bytes, "GIF89a", GIF_SIGNATURE) != 0))
		return INVALID;
	unsigned width = read_word(bytes + GIF_WIDTH),
		 height = read_word(bytes + GIF_HEIGHT);
	unsigned count = palette_count(bytes[GIF_FLAGS]);
	const size_t table_bytes = (size_t)count * RGB_BYTES;
	if (!dimensions_valid(width, height) ||
	    table_bytes > byte_count - GIF_HEADER)
		return INVALID;
	const uint8_t *colors = bytes + GIF_HEADER;
	struct gif_frame frame = { 0 };
	if (!first_frame(colors + table_bytes, bytes + byte_count, colors,
			 count, width, height, &frame))
		return INVALID;
	uint8_t *pixels = FAULT_POINT(gif_pixels) ?
				  NULL :
				  malloc((size_t)width * height * RGB_BYTES);
	if (!pixels)
		return STATUS_OUT_OF_MEMORY;
	if (frame.width != width || frame.height != height) {
		/* Around a frame with a transparent index the canvas is transparent too */
		size_t background = bytes[GIF_BACKGROUND];
		if (frame.transparent != GIF_CODES) {
			memset(pixels, IMAGE_BACKGROUND,
			       (size_t)width * height * RGB_BYTES);
		} else if (background < count) {
			for (size_t index = 0; index < (size_t)width * height;
			     ++index)
				memcpy(pixels + index * RGB_BYTES,
				       colors + background * RGB_BYTES,
				       RGB_BYTES);
		} else {
			memset(pixels, 0, (size_t)width * height * RGB_BYTES);
		}
	}
	if (!gif_pixels(&frame, width, pixels)) {
		free(pixels);
		return INVALID;
	}
	*image_out = (struct image_rgb){ .pixels = pixels,
					 .width = width,
					 .height = height };
	return STATUS_OK;
}
