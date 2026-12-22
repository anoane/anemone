/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* WebP lossless (RFC 9649, section 3). The main image and all its side
 * images share the same bounded entropy reader. Only the main image can
 * name transforms or a spatial map of codes, so decoding never recurses. */
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "common/hooks.h"
#include "image_vp8l.h"

#define VP8L_SIGNATURE 0x2fu
#define DIMENSION_BITS 14u
#define VERSION_BITS 3u
#define BYTE_BITS 8u
#define RGB_BYTES 3u
#define BLUE_INDEX 2u
#define RED_SHIFT 16u
#define GREEN_SHIFT 8u
#define ALPHA_SHIFT 24u
#define PIXEL_BITS 32u
#define OPAQUE_BLACK UINT32_C(0xff000000)
#define RED_BLUE_MASK UINT32_C(0x00ff00ff)
#define ALPHA_GREEN_MASK UINT32_C(0xff00ff00)
#define CHANNEL_HIGH_BITS UINT32_C(0x80808080)
#define COLOR_FRACTION_BITS 5u
#define TRANSFORM_BITS 2u
#define TILE_SIZE_BITS 3u
#define TILE_MIN_SHIFT 2u
#define CACHE_SIZE_BITS 4u
#define CACHE_MAX_SHIFT 11u
#define CACHE_MULTIPLIER UINT32_C(0x1e35a7bd)
#define PREFIX_MAX_DEPTH 15u
#define DEPTH_VALUES 19u
#define DEPTH_COUNT_BITS 4u
#define DEPTH_MIN_COUNT 4u
#define DEPTH_BITS 3u
#define LIMIT_BITS 3u
#define LIMIT_STEP 2u
#define DEPTH_REPEAT 16u
#define DEPTH_ZERO_LONG 18u
#define DEPTH_REPEAT_MIN 3u
#define DEPTH_ZERO_LONG_MIN 11u
#define INITIAL_REPEAT_DEPTH 8u
#define CHANNEL_VALUES 256u
#define LENGTH_PREFIXES 24u
#define CACHE_FIRST (CHANNEL_VALUES + LENGTH_PREFIXES)
#define GREEN_VALUES (CACHE_FIRST + (1u << CACHE_MAX_SHIFT))
#define DISTANCE_VALUES 40u
#define DIRECT_PREFIXES 4u
#define PREFIX_PAIR 2u
#define NEAR_DISTANCES 120u
#define PALETTE_MAX_PACK_SHIFT 3u
#define HALF_DIVISOR 2
#define GROUP_LIMIT 4096u

enum transform_type {
	PREDICT,
	COLOR,
	SUBTRACT_GREEN,
	PALETTE,
	TRANSFORM_COUNT
};
enum alphabet { GREEN, RED, BLUE, ALPHA, DISTANCE, ALPHABET_COUNT };

struct bit_stream {
	const uint8_t *next;
	size_t left;
	uint32_t pending;
	unsigned available;
	bool failed;
};

struct prefix {
	uint16_t count[PREFIX_MAX_DEPTH + 1u];
	uint16_t *symbols;
};

/* At most 26 MiB for all groups. The symbol storage is disjoint for
 * each alphabet, sized by its actual maximum, independent of code depths. */
struct prefix_group {
	struct prefix codes[ALPHABET_COUNT];
	uint16_t symbols[GREEN_VALUES + RGB_BYTES * CHANNEL_VALUES +
			 DISTANCE_VALUES];
};

struct tile_map {
	uint32_t *pixels;
	unsigned width, shift;
};

struct transform {
	unsigned type, width;
	struct tile_map map;
};

static uint32_t read_bits(struct bit_stream *stream, unsigned count)
{
	/* A distance needs at most 18 bits, leaving room for the last byte. */
	while (stream->available < count) {
		if (!stream->left) {
			stream->failed = true;
			return 0;
		}
		stream->pending |= (uint32_t)*stream->next << stream->available;
		++stream->next;
		--stream->left;
		stream->available += BYTE_BITS;
	}
	uint32_t value = stream->pending & ((1u << count) - 1u);
	stream->pending >>= count;
	stream->available -= count;
	return value;
}

/* Subtract each depth's leaves from the available slots. Exactly one
 * depth-one leaf is the special zero-bit encoding of a constant. */
static bool build_prefix(struct prefix *code, uint16_t *symbols,
			 const uint8_t *depths, unsigned size)
{
	unsigned starts[PREFIX_MAX_DEPTH + 1u] = { 0 };
	*code = (struct prefix){ .symbols = symbols };
	for (unsigned index = 0; index < size; ++index)
		++code->count[depths[index]];
	unsigned slots = 1, total = 0;
	for (unsigned depth = 1; depth <= PREFIX_MAX_DEPTH; ++depth) {
		slots <<= 1;
		if (slots < code->count[depth])
			return false;
		slots -= code->count[depth];
		starts[depth] = total;
		total += code->count[depth];
	}
	if (slots && !(total == 1 && code->count[1] == 1))
		return false;
	for (unsigned index = 0; index < size; ++index) {
		unsigned depth = depths[index];
		if (depth) {
			symbols[starts[depth]] = (uint16_t)index;
			++starts[depth];
		}
	}
	code->count[0] = (uint16_t)(total == 1);
	return true;
}

static unsigned read_symbol(struct bit_stream *stream,
			    const struct prefix *code)
{
	if (code->count[0])
		return code->symbols[0];
	unsigned slot = 0, offset = 0;
	for (unsigned depth = 1; depth <= PREFIX_MAX_DEPTH; ++depth) {
		slot = (slot << 1) | read_bits(stream, 1);
		if (slot < code->count[depth])
			return code->symbols[offset + slot];
		slot -= code->count[depth];
		offset += code->count[depth];
	}
	stream->failed = true;
	return 0;
}

static bool read_depths(struct bit_stream *stream, uint8_t *depths,
			unsigned size)
{
	static const uint8_t depth_order[DEPTH_VALUES] = {
		17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
	};
	static const uint8_t repeat_bits[] = { 2, 3, 7 };
	uint8_t lower_depths[DEPTH_VALUES] = { 0 };
	uint16_t symbols[DEPTH_VALUES];
	struct prefix lower;
	unsigned count = DEPTH_MIN_COUNT + read_bits(stream, DEPTH_COUNT_BITS);
	for (unsigned index = 0; index < count; ++index)
		lower_depths[depth_order[index]] =
			(uint8_t)read_bits(stream, DEPTH_BITS);
	if (!build_prefix(&lower, symbols, lower_depths, DEPTH_VALUES))
		return false;
	/* The optional limit counts symbols consumed, not expanded lengths. */
	unsigned limit = size;
	if (read_bits(stream, 1)) {
		unsigned width =
			LIMIT_STEP * (1u + read_bits(stream, LIMIT_BITS));
		limit = LIMIT_STEP + read_bits(stream, width);
		if (limit > size)
			return false;
	}
	unsigned position = 0, previous = INITIAL_REPEAT_DEPTH;
	for (unsigned index = 0; index < limit && position < size; ++index) {
		unsigned value = read_symbol(stream, &lower);
		if (value < DEPTH_REPEAT) {
			if (value)
				previous = value;
			depths[position] = (uint8_t)value;
			++position;
		} else {
			unsigned run = value == DEPTH_ZERO_LONG ?
					       DEPTH_ZERO_LONG_MIN :
					       DEPTH_REPEAT_MIN;
			run += read_bits(stream,
					 repeat_bits[value - DEPTH_REPEAT]);
			if (run > size - position)
				return false;
			memset(depths + position,
			       value == DEPTH_REPEAT ? (int)previous : 0, run);
			position += run;
		}
	}
	return !stream->failed;
}

static bool read_prefix(struct bit_stream *stream, struct prefix *code,
			uint16_t *symbols, unsigned size)
{
	uint8_t depths[GREEN_VALUES];
	memset(depths, 0, size);
	if (read_bits(stream, 1)) {
		unsigned count = 1u + read_bits(stream, 1);
		unsigned width = read_bits(stream, 1) ? BYTE_BITS : 1;
		for (unsigned index = 0; index < count; ++index) {
			unsigned value = read_bits(stream, width);
			if (value >= size)
				return false;
			depths[value] = 1;
			width = BYTE_BITS;
		}
	} else if (!read_depths(stream, depths, size)) {
		return false;
	}
	if (stream->failed)
		return false;
	return build_prefix(code, symbols, depths, size);
}

static unsigned read_integer(struct bit_stream *stream, unsigned prefix)
{
	if (prefix < DIRECT_PREFIXES)
		return prefix + 1u;
	unsigned extra = (prefix >> 1) - 1u;
	unsigned leading = PREFIX_PAIR + (prefix & 1u);
	return (leading << extra) + read_bits(stream, extra) + 1u;
}

static unsigned backward_distance(unsigned value, unsigned width)
{
	/* RFC 9649, section 3.6.2.2. Each offset has rows in the high nibble,
	 * columns biased by seven in the low nibble. A narrow row may wrap. */
	static const uint8_t offsets[NEAR_DISTANCES] = {
		0x17, 0x08, 0x18, 0x16, 0x27, 0x09, 0x28, 0x26, 0x19, 0x15,
		0x29, 0x25, 0x37, 0x0a, 0x38, 0x36, 0x1a, 0x14, 0x39, 0x35,
		0x2a, 0x24, 0x47, 0x0b, 0x48, 0x46, 0x1b, 0x13, 0x3a, 0x34,
		0x49, 0x45, 0x2b, 0x23, 0x57, 0x4a, 0x44, 0x3b, 0x33, 0x0c,
		0x58, 0x56, 0x1c, 0x12, 0x59, 0x55, 0x2c, 0x22, 0x4b, 0x43,
		0x5a, 0x54, 0x3c, 0x32, 0x67, 0x0d, 0x68, 0x66, 0x1d, 0x11,
		0x69, 0x65, 0x2d, 0x21, 0x5b, 0x53, 0x4c, 0x42, 0x6a, 0x64,
		0x3d, 0x31, 0x77, 0x0e, 0x78, 0x76, 0x5c, 0x52, 0x1e, 0x10,
		0x6b, 0x63, 0x4d, 0x41, 0x79, 0x75, 0x2e, 0x20, 0x7a, 0x74,
		0x3e, 0x30, 0x6c, 0x62, 0x5d, 0x51, 0x0f, 0x7b, 0x73, 0x4e,
		0x40, 0x1f, 0x2f, 0x6d, 0x61, 0x3f, 0x7c, 0x72, 0x5e, 0x50,
		0x4f, 0x7d, 0x71, 0x6e, 0x60, 0x5f, 0x7e, 0x70, 0x6f, 0x7f
	};
	enum { ROW_SHIFT = 4, COLUMN_MASK = 15, COLUMN_BIAS = 7 };
	if (value > NEAR_DISTANCES)
		return value - NEAR_DISTANCES;
	unsigned packed = offsets[value - 1u];
	unsigned biased =
		(packed >> ROW_SHIFT) * width + (packed & COLUMN_MASK);
	return biased > COLUMN_BIAS ? biased - COLUMN_BIAS : 1;
}

static unsigned tile_count(unsigned extent, unsigned shift)
{
	return ((extent - 1u) >> shift) + 1u;
}

static uint32_t tile(const struct tile_map *map, unsigned column, unsigned row)
{
	return map->pixels[(row >> map->shift) * map->width +
			   (column >> map->shift)];
}

static unsigned read_cache_bits(struct bit_stream *stream)
{
	if (!read_bits(stream, 1))
		return 0;
	unsigned width = read_bits(stream, CACHE_SIZE_BITS);
	if (!width || width > CACHE_MAX_SHIFT) {
		stream->failed = true;
		return 0;
	}
	return width;
}

static bool read_pixels(struct bit_stream *stream, unsigned width,
			unsigned height, unsigned cache_bits,
			const struct tile_map *map,
			const struct prefix_group *groups, uint32_t *pixels)
{
	uint32_t cache[1u << CACHE_MAX_SHIFT] = { 0 };
	unsigned position = 0, total = width * height;
	while (position < total) {
		unsigned group =
			map ? tile(map, position % width, position / width) : 0;
		const struct prefix *codes = groups[group].codes;
		unsigned token = read_symbol(stream, &codes[GREEN]);
		uint32_t color = 0;
		unsigned distance = 0, length = 1;
		if (token < CHANNEL_VALUES) {
			unsigned red = read_symbol(stream, &codes[RED]);
			unsigned blue = read_symbol(stream, &codes[BLUE]);
			unsigned alpha = read_symbol(stream, &codes[ALPHA]);
			color = (alpha << ALPHA_SHIFT) | (red << RED_SHIFT) |
				(token << GREEN_SHIFT) | blue;
		} else if (token < CACHE_FIRST) {
			length = read_integer(stream, token - CHANNEL_VALUES);
			unsigned prefix = read_symbol(stream, &codes[DISTANCE]);
			distance = backward_distance(
				read_integer(stream, prefix), width);
			if (distance > position || length > total - position)
				return false;
		} else {
			color = cache[token - CACHE_FIRST];
		}
		if (stream->failed)
			return false;
		/* Forward copies can overlap and every copied pixel participates in the cache. */
		for (unsigned index = 0; index < length; ++index) {
			if (distance)
				color = pixels[position - distance];
			pixels[position] = color;
			++position;
			if (cache_bits)
				cache[(color * CACHE_MULTIPLIER) >>
				      (PIXEL_BITS - cache_bits)] = color;
		}
	}
	return true;
}

MUST_CHECK static result_status
entropy_image(struct bit_stream *stream, unsigned width, unsigned height,
	      unsigned cache_bits, struct tile_map *map, uint32_t *pixels)
{
	unsigned group_count = 1;
	if (map) {
		unsigned count = map->width * tile_count(height, map->shift);
		for (unsigned index = 0; index < count; ++index) {
			unsigned group = (map->pixels[index] >> GREEN_SHIFT) &
					 UINT16_MAX;
			map->pixels[index] = group;
			if (group >= GROUP_LIMIT)
				return STATUS_UNSUPPORTED;
			if (group >= group_count)
				group_count = group + 1u;
		}
	}
	if (stream->failed)
		return STATUS_INVALID_ARGUMENT;
	struct prefix_group *groups =
		FAULT_POINT(vp8l_groups) ?
			NULL :
			malloc(group_count * sizeof(*groups));
	if (!groups)
		return STATUS_OUT_OF_MEMORY;
	const unsigned sizes[ALPHABET_COUNT] = {
		CACHE_FIRST + (cache_bits ? 1u << cache_bits : 0),
		CHANNEL_VALUES, CHANNEL_VALUES, CHANNEL_VALUES, DISTANCE_VALUES
	};
	result_status status = STATUS_INVALID_ARGUMENT;
	for (unsigned index = 0; index < group_count; ++index) {
		uint16_t *symbols = groups[index].symbols;
		for (unsigned kind = 0; kind < ALPHABET_COUNT; ++kind) {
			if (!read_prefix(stream, &groups[index].codes[kind],
					 symbols, sizes[kind]))
				goto cleanup;
			symbols += sizes[kind];
		}
	}
	if (read_pixels(stream, width, height, cache_bits, map, groups, pixels))
		status = STATUS_OK;
cleanup:
	free(groups);
	return status;
}

MUST_CHECK static result_status read_map(struct bit_stream *stream,
					 unsigned width, unsigned height,
					 bool palette, struct tile_map *map)
{
	if (palette) {
		map->width = 1u + read_bits(stream, BYTE_BITS);
		/* Pack as many power-of-two sized indices as fit in a byte. */
		while (map->shift < PALETTE_MAX_PACK_SHIFT &&
		       map->width <= (1u << (BYTE_BITS >> (map->shift + 1u))))
			++map->shift;
		height = 1;
	} else {
		map->shift = TILE_MIN_SHIFT + read_bits(stream, TILE_SIZE_BITS);
		map->width = tile_count(width, map->shift);
		height = tile_count(height, map->shift);
	}
	unsigned cache_bits = read_cache_bits(stream);
	if (stream->failed)
		return STATUS_INVALID_ARGUMENT;
	map->pixels = FAULT_POINT(vp8l_map) ?
			      NULL :
			      malloc((size_t)map->width * height *
				     sizeof(*map->pixels));
	if (!map->pixels)
		return STATUS_OUT_OF_MEMORY;
	return entropy_image(stream, map->width, height, cache_bits, NULL,
			     map->pixels);
}

/* Add independently modulo 256. The alternating masks absorb the carry of
 * the adjacent channel. Average removes each channel's discarded low bit. */
static uint32_t add_channels(uint32_t first, uint32_t second)
{
	uint32_t red_blue = (first & RED_BLUE_MASK) + (second & RED_BLUE_MASK);
	uint32_t alpha_green =
		(first & ALPHA_GREEN_MASK) + (second & ALPHA_GREEN_MASK);
	return (red_blue & RED_BLUE_MASK) | (alpha_green & ALPHA_GREEN_MASK);
}

static uint32_t average(uint32_t first, uint32_t second)
{
	return (first & second) +
	       (((first ^ second) >> 1) & ~CHANNEL_HIGH_BITS);
}

enum predictor_mode {
	BLACK,
	LEFT,
	ABOVE,
	UPPER_RIGHT,
	UPPER_LEFT,
	SKEWED,
	LEFT_EDGE,
	CORNER,
	TOP_EDGE,
	RIGHT_EDGE,
	ALL_NEIGHBORS,
	SELECT_EDGE,
	GRADIENT,
	HALF_GRADIENT
};

static uint32_t predict(unsigned mode, uint32_t left, uint32_t above,
			uint32_t diagonal, uint32_t right)
{
	switch (mode) {
	case BLACK:
		return OPAQUE_BLACK;
	case LEFT:
		return left;
	case ABOVE:
		return above;
	case UPPER_RIGHT:
		return right;
	case UPPER_LEFT:
		return diagonal;
	case SKEWED:
		return average(average(left, right), above);
	case LEFT_EDGE:
		return average(left, diagonal);
	case CORNER:
		return average(left, above);
	case TOP_EDGE:
		return average(diagonal, above);
	case RIGHT_EDGE:
		return average(above, right);
	case ALL_NEIGHBORS:
		return average(average(left, diagonal), average(above, right));
	default:
		break;
	}
	int edge = 0;
	uint32_t gradient = 0;
	for (unsigned shift = 0; shift < PIXEL_BITS; shift += BYTE_BITS) {
		int horizontal = (uint8_t)(left >> shift);
		int vertical = (uint8_t)(above >> shift);
		int origin = (uint8_t)(diagonal >> shift);
		if (mode == SELECT_EDGE) {
			edge += abs(vertical - origin) -
				abs(horizontal - origin);
		} else {
			int sum = horizontal + vertical;
			int mean = sum / HALF_DIVISOR;
			int value =
				mode == GRADIENT ?
					sum - origin :
					mean + (mean - origin) / HALF_DIVISOR;
			value = value < 0 ?
					0 :
					(value > UINT8_MAX ? UINT8_MAX : value);
			gradient |= (uint32_t)value << shift;
		}
	}
	return mode == SELECT_EDGE ? (edge < 0 ? left : above) : gradient;
}

static unsigned color_delta(uint32_t factor, uint32_t channel)
{
	/* Sign-extend both bytes before multiplication. Only the low byte
	 * after shifting matters, so the shift itself can be unsigned. */
	int coefficient = (int)(factor & UINT8_MAX);
	int value = (int)(channel & UINT8_MAX);
	if (coefficient > INT8_MAX)
		coefficient -= (int)CHANNEL_VALUES;
	if (value > INT8_MAX)
		value -= (int)CHANNEL_VALUES;
	return (uint8_t)((unsigned)(coefficient * value) >>
			 COLOR_FRACTION_BITS);
}

static uint32_t restore_color(uint32_t pixel, uint32_t factors)
{
	unsigned green = pixel >> GREEN_SHIFT;
	unsigned red =
		(uint8_t)((pixel >> RED_SHIFT) + color_delta(factors, green));
	unsigned blue =
		(uint8_t)(pixel + color_delta(factors >> GREEN_SHIFT, green) +
			  color_delta(factors >> RED_SHIFT, red));
	return (pixel & ALPHA_GREEN_MASK) | (red << RED_SHIFT) | blue;
}

static void expand_palette(const struct tile_map *map, unsigned width,
			   unsigned height, uint32_t *pixels)
{
	for (unsigned index = 1; index < map->width; ++index)
		map->pixels[index] = add_channels(map->pixels[index],
						  map->pixels[index - 1u]);
	unsigned stride = tile_count(width, map->shift);
	unsigned depth = BYTE_BITS >> map->shift;
	unsigned mask = (1u << depth) - 1u;
	/* Expand from the bottom right so unread packed pixels stay intact. */
	for (unsigned row = height; row != 0; --row) {
		for (unsigned column = width; column != 0; --column) {
			unsigned offset = column - 1u;
			uint32_t packed = pixels[(row - 1u) * stride +
						 (offset >> map->shift)];
			unsigned shift =
				GREEN_SHIFT + (offset * depth) % BYTE_BITS;
			unsigned index = (packed >> shift) & mask;
			pixels[(row - 1u) * width + offset] =
				index < map->width ? map->pixels[index] : 0;
		}
	}
}

static bool invert(const struct transform *step, unsigned height,
		   uint32_t *pixels)
{
	unsigned width = step->width;
	if (step->type == PALETTE) {
		expand_palette(&step->map, width, height, pixels);
		return true;
	}
	if (step->type == SUBTRACT_GREEN) {
		for (unsigned index = 0; index < width * height; ++index) {
			unsigned green =
				(uint8_t)(pixels[index] >> GREEN_SHIFT);
			pixels[index] = add_channels(
				pixels[index], green | (green << RED_SHIFT));
		}
		return true;
	}
	for (unsigned row = 0; row < height; ++row) {
		for (unsigned column = 0; column < width; ++column) {
			unsigned position = row * width + column;
			uint32_t value = tile(&step->map, column, row);
			if (step->type == COLOR) {
				pixels[position] =
					restore_color(pixels[position], value);
				continue;
			}
			unsigned mode = (uint8_t)(value >> GREEN_SHIFT);
			if (mode > HALF_GRADIENT)
				return false;
			uint32_t estimate = OPAQUE_BLACK;
			if (!row) {
				if (column)
					estimate = pixels[position - 1u];
			} else if (!column) {
				estimate = pixels[position - width];
			} else {
				/* On the last column the upper-right neighbor is
				 * the first decoded pixel of the current row. */
				unsigned above = position - width;
				estimate = predict(mode, pixels[position - 1u],
						   pixels[above],
						   pixels[above - 1u],
						   pixels[above + 1u]);
			}
			pixels[position] =
				add_channels(pixels[position], estimate);
		}
	}
	return true;
}

/* The full ARGB allocation (128 MiB) also holds the packed image. Three
 * tile maps (under 26 MiB total), a 256-entry palette and prefix groups
 * are released before the RGB allocation (96 MiB). Peak is 224 MiB. */
MUST_CHECK static result_status decode_stream(struct bit_stream *stream,
					      unsigned width, unsigned height,
					      uint32_t **pixels_out)
{
	if (!width || !height || width > IMAGE_MAX_DIMENSION ||
	    height > IMAGE_MAX_DIMENSION ||
	    (uint64_t)width * height > IMAGE_MAX_PIXELS)
		return STATUS_INVALID_ARGUMENT;
	struct transform steps[TRANSFORM_COUNT] = { 0 };
	struct tile_map groups = { 0 };
	unsigned count = 0, seen = 0, encoded_width = width;
	uint32_t *pixels = NULL;
	result_status status = STATUS_INVALID_ARGUMENT;
	while (read_bits(stream, 1)) {
		unsigned type = read_bits(stream, TRANSFORM_BITS);
		if ((seen & (1u << type)) || count == TRANSFORM_COUNT) {
			status = STATUS_INVALID_ARGUMENT;
			goto cleanup;
		}
		seen |= 1u << type;
		struct transform *step = &steps[count];
		++count;
		step->type = type;
		step->width = encoded_width;
		if (type != SUBTRACT_GREEN) {
			status = read_map(stream, encoded_width, height,
					  type == PALETTE, &step->map);
			if (status != STATUS_OK)
				goto cleanup;
			if (type == PALETTE)
				encoded_width = tile_count(encoded_width,
							   step->map.shift);
		}
	}
	unsigned cache_bits = read_cache_bits(stream);
	if (read_bits(stream, 1)) {
		status =
			read_map(stream, encoded_width, height, false, &groups);
		if (status != STATUS_OK)
			goto cleanup;
	}
	if (stream->failed) {
		status = STATUS_INVALID_ARGUMENT;
		goto cleanup;
	}
	pixels = FAULT_POINT(vp8l_pixels) ?
			 NULL :
			 malloc((size_t)width * height * sizeof(*pixels));
	if (!pixels) {
		status = STATUS_OUT_OF_MEMORY;
		goto cleanup;
	}
	status = entropy_image(stream, encoded_width, height, cache_bits,
			       groups.pixels ? &groups : NULL, pixels);
	if (status != STATUS_OK)
		goto cleanup;
	for (unsigned index = count; index != 0; --index) {
		if (!invert(&steps[index - 1u], height, pixels)) {
			status = STATUS_INVALID_ARGUMENT;
			goto cleanup;
		}
	}
	*pixels_out = pixels;
	pixels = NULL;
cleanup:
	free(pixels);
	free(groups.pixels);
	for (unsigned index = 0; index < count; ++index)
		free(steps[index].map.pixels);
	return status;
}

result_status image_vp8l_alpha(const uint8_t *bytes, size_t byte_count,
			       uint32_t width, uint32_t height,
			       uint8_t **alpha_out)
{
	if (!alpha_out || !bytes || !byte_count || byte_count > IMAGE_MAX_BYTES)
		return STATUS_INVALID_ARGUMENT;
	struct bit_stream stream = { .next = bytes, .left = byte_count };
	uint32_t *pixels = NULL;
	result_status status = decode_stream(&stream, width, height, &pixels);
	if (status != STATUS_OK)
		return status;
	const size_t count = (size_t)width * height;
	uint8_t *const alpha = FAULT_POINT(vp8l_alpha) ? NULL : malloc(count);
	if (alpha != NULL)
		for (size_t index = 0; index < count; ++index)
			alpha[index] = (uint8_t)(pixels[index] >> GREEN_SHIFT);
	free(pixels);
	if (alpha == NULL)
		return STATUS_OUT_OF_MEMORY;
	*alpha_out = alpha;
	return STATUS_OK;
}

result_status image_vp8l_decode(const uint8_t *bytes, size_t byte_count,
				struct image_rgb *image_out)
{
	if (!bytes || !image_out || !byte_count ||
	    byte_count > IMAGE_MAX_BYTES || bytes[0] != VP8L_SIGNATURE)
		return STATUS_INVALID_ARGUMENT;
	struct bit_stream stream = { .next = bytes + 1,
				     .left = byte_count - 1u };
	unsigned width = read_bits(&stream, DIMENSION_BITS) + 1u;
	unsigned height = read_bits(&stream, DIMENSION_BITS) + 1u;
	/* As libwebp: without the header's alpha bit the channel's values are nothing */
	const bool transparent = read_bits(&stream, 1) != 0;
	if (read_bits(&stream, VERSION_BITS) || stream.failed)
		return STATUS_INVALID_ARGUMENT;
	uint32_t *pixels = NULL;
	result_status status = decode_stream(&stream, width, height, &pixels);
	if (status != STATUS_OK)
		return status;
	uint8_t *rgb = FAULT_POINT(vp8l_rgb) ?
			       NULL :
			       malloc((size_t)width * height * RGB_BYTES);
	if (!rgb) {
		free(pixels);
		return STATUS_OUT_OF_MEMORY;
	}
	for (size_t index = 0; index < (size_t)width * height; ++index) {
		const uint32_t pixel = pixels[index];
		const unsigned alpha = transparent ? pixel >> ALPHA_SHIFT :
						     IMAGE_OPAQUE;
		rgb[index * RGB_BYTES] =
			image_blend((uint8_t)(pixel >> RED_SHIFT), alpha);
		rgb[index * RGB_BYTES + 1u] =
			image_blend((uint8_t)(pixel >> GREEN_SHIFT), alpha);
		rgb[index * RGB_BYTES + BLUE_INDEX] =
			image_blend((uint8_t)pixel, alpha);
	}
	free(pixels);
	*image_out = (struct image_rgb){ .pixels = rgb,
					 .width = width,
					 .height = height };
	return STATUS_OK;
}
