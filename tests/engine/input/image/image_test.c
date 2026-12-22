/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The image decoder's intrinsic hostile-input cases. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engine/input/image/image.h"

#define TEST_PAIR 2u
#define TEST_TRIPLE 3u
#define TEST_QUAD 4u
#define TEST_BYTE_BITS 8u
#define TEST_WORD_BITS 16u
#define TEST_TOP_SHIFT 24u
#define TEST_BYTE_MAXIMUM 255u
#define TEST_BUFFER_BYTES 1024u
#define TEST_PNG_SIGNATURE_BYTES 8u
#define TEST_CRC_POLYNOMIAL UINT32_C(0xedb88320)
#define TEST_ADLER_MODULUS 65521u
#define TEST_PNG_HEADER_BYTES 13u
#define TEST_PNG_RGB 2u
#define TEST_PNG_IHDR_OFFSET 16u
#define TEST_PNG_CRC_OFFSET 29u
#define TEST_PNG_IDAT_DATA 41u
#define TEST_PNG_ZLIB_BYTES 15u
#define TEST_DEFLATE_STORED_LENGTH 3u
#define TEST_DEFLATE_STORED_COMPLEMENT 5u
#define TEST_PNG_DEPTH_OFFSET 24u
#define TEST_PNG_COLOR_OFFSET 25u
#define TEST_PNG_16_DEPTH 16u
#define TEST_PNG_RGBA_COLOR 6u
#define TEST_PNG_INDEXED_COLOR 3u
#define TEST_PNG_GREY_ALPHA_COLOR 4u
#define TEST_ROW_BYTES 64u
#define TEST_PNG_WIDTH_BYTE 3u /* of the header chunk */
#define TEST_PNG_COLOR_BYTE 9u
#define TEST_DECOMPRESSED_WIDTH 4096u
#define TEST_DECOMPRESSED_HEIGHT 4096u
#define TEST_ZLIB_HEADER_BYTES 2u
#define TEST_BAD_DYNAMIC_HEADER UINT32_C(0x04920005)
#define TEST_DEFLATE_TOO_LONG 5u
#define TEST_DEFLATE_TOO_LONG_COMPLEMENT 250u
#define TEST_JPEG_DHT_COUNT_OFFSET 89u
#define TEST_JPEG_BAD_HUFFMAN_COUNT 3u
#define TEST_JPEG_ENTROPY_FROM_END 3u
#define TEST_JPEG_BLOCK 8u
#define TEST_JPEG_COEFFICIENTS 64u
#define TEST_JPEG_DQT_BYTES 67u
#define TEST_JPEG_DHT_BYTES 38u
#define TEST_JPEG_GRAY 128u
#define TEST_BAD_WIDTH 32769u
#define TEST_CORRUPT_MASK 128u
#define TEST_FUZZ_CASES 1000u
#define TEST_FUZZ_STEP 1103515245u
#define TEST_FUZZ_SEED 12345u
#define TEST_FUZZ_SHIFT 16u
#define TEST_EXPECTED_RED 17u
#define TEST_EXPECTED_GREEN 131u
#define TEST_EXPECTED_BLUE 249u
#define TEST_HUFFMAN_WIDTH 4u
#define TEST_PNG_END_BYTES 12u /* IEND: decoded data is whole without it */
#define TEST_JPEG_END_BYTES 2u /* EOI: decoded data is whole without it */
#define TEST_JPEG_PROGRESSIVE 0xc2u
#define TEST_JPEG_LATER_SCAN_BYTES \
	13u /* the AC scan and EOI: a prefix with the DC scan decodes, as libjpeg does */
#define TEST_JPEG_FRAME_MARKER 1u

static unsigned failures;
static void image_test_require(bool condition, const char *case_name)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: image %s\n", case_name);
		++failures;
	}
}
static void image_test_u32be(uint8_t *bytes, uint32_t value)
{
	bytes[0] = (uint8_t)(value >> TEST_TOP_SHIFT);
	bytes[1] = (uint8_t)(value >> TEST_WORD_BITS);
	bytes[TEST_PAIR] = (uint8_t)(value >> TEST_BYTE_BITS);
	bytes[TEST_TRIPLE] = (uint8_t)value;
}
static uint32_t image_test_crc(const uint8_t *bytes, size_t count)
{
	uint32_t crc = UINT32_MAX;
	for (size_t offset = 0; offset < count; ++offset) {
		crc ^= bytes[offset];
		for (unsigned bit = 0; bit < TEST_BYTE_BITS; ++bit)
			crc = (crc >> 1u) ^
			      ((crc & 1u) != 0 ? TEST_CRC_POLYNOMIAL : 0);
	}
	return ~crc;
}
static size_t image_test_chunk(uint8_t *output, const char *kind,
			       const uint8_t *bytes, size_t count)
{
	image_test_u32be(output, (uint32_t)count);
	memcpy(output + TEST_QUAD, kind, TEST_QUAD);
	if (count != 0)
		memcpy(output + (size_t)TEST_PAIR * TEST_QUAD, bytes, count);
	image_test_u32be(output + (size_t)TEST_PAIR * TEST_QUAD + count,
			 image_test_crc(output + TEST_QUAD, count + TEST_QUAD));
	return count + (size_t)TEST_TRIPLE * TEST_QUAD;
}
static const uint8_t test_png_signature[] = { 137, 80, 78, 71, 13, 10, 26, 10 };
static size_t image_test_png(uint8_t *output)
{
	static const uint8_t header[] = {
		0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0
	};
	static const uint8_t zlib_template[] = { 0x78,
						 0x01,
						 0x01,
						 0x04,
						 0x00,
						 0xfb,
						 0xff,
						 0x00,
						 TEST_EXPECTED_RED,
						 TEST_EXPECTED_GREEN,
						 TEST_EXPECTED_BLUE,
						 0,
						 0,
						 0,
						 0 };
	uint8_t zlib[sizeof(zlib_template)];
	memcpy(zlib, zlib_template, sizeof(zlib));
	uint32_t first = 1, second = 0;
	for (unsigned offset = 0; offset < TEST_QUAD; ++offset) {
		first = (first + zlib[sizeof(zlib) -
				      (size_t)TEST_PAIR * TEST_QUAD + offset]) %
			TEST_ADLER_MODULUS;
		second = (second + first) % TEST_ADLER_MODULUS;
	}
	image_test_u32be(zlib + sizeof(zlib) - TEST_QUAD,
			 (second << TEST_WORD_BITS) | first);
	memcpy(output, test_png_signature, sizeof(test_png_signature));
	size_t length = sizeof(test_png_signature);
	length += image_test_chunk(output + length, "IHDR", header,
				   sizeof(header));
	length += image_test_chunk(output + length, "IDAT", zlib, sizeof(zlib));
	length += image_test_chunk(output + length, "IEND", NULL, 0);
	return length;
}
/* A TEST_HUFFMAN_WIDTH x 1 RGB PNG whose IDAT is one fixed-Huffman block (RFC 1951 3.2.6): the literals 0 (filter
 * none), TEST_EXPECTED_RED, _GREEN and _BLUE, then a copy of 9 bytes from 3 back (the other three pixels: the copy
 * reads what it writes), then the block's end; the zlib header 78 da and the Adler-32 24bf0635 around it. */
static size_t image_test_huffman_png(uint8_t *output)
{
	static const uint8_t header[] = {
		0, 0, 0, 4, 0, 0, 0, 1, 8, 2, 0, 0, 0
	};
	static const uint8_t zlib[] = { 0x78, 0xda, 0x63, 0x10, 0x6c,
					0xfe, 0x09, 0x47, 0x00, 0x24,
					0xbf, 0x06, 0x35 };
	memcpy(output, test_png_signature, sizeof(test_png_signature));
	size_t length = sizeof(test_png_signature);
	length += image_test_chunk(output + length, "IHDR", header,
				   sizeof(header));
	length += image_test_chunk(output + length, "IDAT", zlib, sizeof(zlib));
	length += image_test_chunk(output + length, "IEND", NULL, 0);
	return length;
}
struct test_bytes {
	const uint8_t *bytes;
	size_t count;
};
#define TEST_BYTES(array) { (array), sizeof(array) }
/* One row of 8-bit samples (a zero filter byte first), its zlib stream stored; absent chunks have no bytes */
static size_t image_test_row_png(uint8_t *output, uint8_t width, uint8_t color,
				 struct test_bytes palette,
				 struct test_bytes opacity,
				 struct test_bytes row)
{
	static const uint8_t square[] = {
		0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0
	};
	uint8_t header[sizeof(square)];
	memcpy(header, square, sizeof(header));
	header[TEST_PNG_WIDTH_BYTE] = width;
	header[TEST_PNG_COLOR_BYTE] = color;
	static const uint8_t stored[] = { 0x78, 0x01, 0x01 };
	uint8_t zlib[TEST_ROW_BYTES] = { 0 };
	memcpy(zlib, stored, sizeof(stored));
	zlib[TEST_TRIPLE] = (uint8_t)row.count;
	zlib[TEST_TRIPLE + TEST_PAIR] = (uint8_t)~row.count;
	zlib[TEST_QUAD] = 0;
	zlib[TEST_TRIPLE + TEST_TRIPLE] = UINT8_MAX;
	const size_t begin = TEST_TRIPLE + TEST_QUAD;
	memcpy(zlib + begin, row.bytes, row.count);
	uint32_t first = 1, second = 0;
	for (size_t offset = 0; offset < row.count; ++offset) {
		first = (first + row.bytes[offset]) % TEST_ADLER_MODULUS;
		second = (second + first) % TEST_ADLER_MODULUS;
	}
	image_test_u32be(zlib + begin + row.count,
			 (second << TEST_WORD_BITS) | first);
	memcpy(output, test_png_signature, sizeof(test_png_signature));
	size_t length = sizeof(test_png_signature);
	length += image_test_chunk(output + length, "IHDR", header,
				   sizeof(header));
	if (palette.count != 0)
		length += image_test_chunk(output + length, "PLTE",
					   palette.bytes, palette.count);
	if (opacity.count != 0)
		length += image_test_chunk(output + length, "tRNS",
					   opacity.bytes, opacity.count);
	length += image_test_chunk(output + length, "IDAT", zlib,
				   begin + row.count + TEST_QUAD);
	length += image_test_chunk(output + length, "IEND", NULL, 0);
	return length;
}
/* What is transparent shows IMAGE_BACKGROUND, (color * alpha + 253 * (255 - alpha) + 127) / 255; an opaque pixel is
 * itself, and a tRNS chunk its color type does not allow is ignored */
static void image_test_transparency(void)
{
	static const uint8_t rgba[] = { 0,  0,	 0,  0,	  0,   0,   0,	 0, 255,
					10, 200, 30, 128, 255, 255, 255, 1 };
	static const uint8_t rgba_shown[] = { 253, 253, 253, 0,	  0,   0,
					      131, 226, 141, 253, 253, 253 };
	static const uint8_t grey_alpha[] = { 0, 0, 0, 40, 128, 40, 255 };
	static const uint8_t grey_alpha_shown[] = { 253, 253, 253, 146, 146,
						    146, 40,  40,  40 };
	static const uint8_t rgb[] = { 0, 17, 131, 249, 17, 131, 248 };
	static const uint8_t rgb_key[] = { 0, 17, 0, 131, 0, 249 };
	static const uint8_t rgb_shown[] = { 253, 253, 253, 17, 131, 248 };
	static const uint8_t grey[] = { 0, 9, 8 };
	static const uint8_t grey_key[] = { 0, 9 };
	static const uint8_t grey_shown[] = { 253, 253, 253, 8, 8, 8 };
	static const uint8_t grey_plain[] = { 9, 9, 9, 8, 8, 8 };
	static const uint8_t palette[] = { 0, 0, 0, 17, 131, 249 };
	static const uint8_t indexed[] = { 0, 0, 1 };
	static const uint8_t entry[] = { 0 };
	static const uint8_t entries[] = { 0, 0, 0 };
	static const uint8_t indexed_shown[] = { 253, 253, 253, 17, 131, 249 };
	const struct {
		const char *name;
		uint8_t width, color;
		struct test_bytes palette, opacity, row;
		const uint8_t *shown;
	} cases[] = { { "RGBA",
			TEST_QUAD,
			TEST_PNG_RGBA_COLOR,
			{ 0 },
			{ 0 },
			TEST_BYTES(rgba),
			rgba_shown },
		      { "gray and alpha",
			TEST_TRIPLE,
			TEST_PNG_GREY_ALPHA_COLOR,
			{ 0 },
			{ 0 },
			TEST_BYTES(grey_alpha),
			grey_alpha_shown },
		      { "RGB key",
			TEST_PAIR,
			TEST_PNG_RGB,
			{ 0 },
			TEST_BYTES(rgb_key),
			TEST_BYTES(rgb),
			rgb_shown },
		      { "gray key",
			TEST_PAIR,
			0,
			{ 0 },
			TEST_BYTES(grey_key),
			TEST_BYTES(grey),
			grey_shown },
		      { "gray key of a wrong length",
			TEST_PAIR,
			0,
			{ 0 },
			TEST_BYTES(entry),
			TEST_BYTES(grey),
			grey_plain },
		      { "palette opacity", TEST_PAIR, TEST_PNG_INDEXED_COLOR,
			TEST_BYTES(palette), TEST_BYTES(entry),
			TEST_BYTES(indexed), indexed_shown },
		      { "palette opacity past the palette", TEST_PAIR,
			TEST_PNG_INDEXED_COLOR, TEST_BYTES(palette),
			TEST_BYTES(entries), TEST_BYTES(indexed), palette } };
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     ++index) {
		uint8_t bytes[TEST_BUFFER_BYTES];
		const size_t length = image_test_row_png(
			bytes, cases[index].width, cases[index].color,
			cases[index].palette, cases[index].opacity,
			cases[index].row);
		struct image_rgb image = { 0 };
		image_test_require(
			image_decode(bytes, length, &image) == STATUS_OK &&
				image.width == cases[index].width &&
				image.height == 1 &&
				memcmp(image.pixels, cases[index].shown,
				       (size_t)cases[index].width *
					       TEST_TRIPLE) == 0,
			cases[index].name);
		image_rgb_destroy(&image);
	}
}
/* A 1x1 gray JPEG with one-code Huffman tables (the code 0: DC difference 0, AC end of block). The progressive
 * form sends the same block in a DC scan and an AC scan (an end-of-band run of one). */
static size_t image_test_jpeg(uint8_t *output, bool progressive)
{
	static const uint8_t frame[] = { 0xff, 0xc0, 0, 11, 8,	  0, 1,
					 0,    1,    1, 1,  0x11, 0 };
	static const uint8_t scan[] = { 0xff, 0xda, 0, 8,    1,	   1,	0,
					0,    63,   0, 0x3f, 0xff, 0xd9 };
	static const uint8_t progressive_scans[] = {
		0xff, 0xda, 0, 8, 1, 1, 0, 0,  0, 0,	0x7f, 0xff,
		0xda, 0,    8, 1, 1, 0, 1, 63, 0, 0x7f, 0xff, 0xd9
	};
	static const uint8_t start[] = { 0xff, 0xd8, 0xff,
					 0xdb, 0,    TEST_JPEG_DQT_BYTES,
					 0 };
	static const uint8_t huffman_start[] = { 0xff, 0xc4, 0,
						 TEST_JPEG_DHT_BYTES };
	memcpy(output, start, sizeof(start));
	size_t position = sizeof(start);
	memset(output + position, 1, TEST_JPEG_COEFFICIENTS);
	position += TEST_JPEG_COEFFICIENTS;
	memcpy(output + position, frame, sizeof(frame));
	if (progressive)
		output[position + TEST_JPEG_FRAME_MARKER] =
			TEST_JPEG_PROGRESSIVE;
	position += sizeof(frame);
	memcpy(output + position, huffman_start, sizeof(huffman_start));
	position += sizeof(huffman_start);
	for (unsigned table = 0; table < TEST_PAIR; ++table) {
		output[position++] = (uint8_t)(table << TEST_QUAD);
		output[position++] = 1;
		memset(output + position, 0, TEST_WORD_BITS - 1u);
		position += TEST_WORD_BITS - 1u;
		output[position++] = 0;
	}
	const uint8_t *scans = progressive ? progressive_scans : scan;
	const size_t scan_bytes = progressive ? sizeof(progressive_scans) :
						sizeof(scan);
	memcpy(output + position, scans, scan_bytes);
	return position + scan_bytes;
}
/* Every prefix fails but those that drop only the end marker (tail bytes): their data is whole, as libpng and
 * libjpeg read them, and they decode. */
static void image_test_truncations(const uint8_t *bytes, size_t length,
				   size_t tail)
{
	for (size_t count = length - tail; count < length; ++count) {
		struct image_rgb image = { 0 };
		result_status status = image_decode(bytes, count, &image);
		image_test_require(status == STATUS_OK,
				   "missing end marker accepted");
		image_rgb_destroy(&image);
	}
	for (size_t count = 0; count < length - tail; ++count) {
		struct image_rgb sentinel = { .pixels = NULL,
					      .width = TEST_BAD_WIDTH,
					      .height = 1 };
		result_status status = image_decode(bytes, count, &sentinel);
		image_test_require(status != STATUS_OK, "truncation refused");
		if (status == STATUS_OK)
			image_rgb_destroy(&sentinel);
		else
			image_test_require(sentinel.pixels == NULL &&
						   sentinel.width ==
							   TEST_BAD_WIDTH &&
						   sentinel.height == 1,
					   "decode leaves outputs untouched");
	}
}
static void image_test_mutations(const uint8_t *source, size_t length)
{
	uint8_t bytes[TEST_BUFFER_BYTES];
	uint32_t random = TEST_FUZZ_SEED;
	for (unsigned attempt = 0; attempt < TEST_FUZZ_CASES; ++attempt) {
		memcpy(bytes, source, length);
		random = random * TEST_FUZZ_STEP + TEST_FUZZ_SEED;
		size_t offset = (random >> TEST_FUZZ_SHIFT) % length;
		random = random * TEST_FUZZ_STEP + TEST_FUZZ_SEED;
		bytes[offset] ^= (uint8_t)(1u << ((random >> TEST_FUZZ_SHIFT) %
						  TEST_BYTE_BITS));
		struct image_rgb image = { 0 };
		result_status status = image_decode(bytes, length, &image);
		if (status == STATUS_OK) {
			image_test_require(
				image.width != 0 && image.height != 0 &&
					(uint64_t)image.width * image.height <=
						IMAGE_MAX_PIXELS,
				"mutation success dimensions");
			image_rgb_destroy(&image);
		} else {
			image_test_require(
				image.pixels == NULL && image.width == 0 &&
					image.height == 0,
				"mutation failure leaves output untouched");
		}
	}
}
static void image_test_intrinsic(void)
{
	uint8_t bytes[TEST_BUFFER_BYTES];
	size_t length = image_test_png(bytes);
	struct image_rgb image = { 0 };
	result_status status = image_decode(bytes, length, &image);
	image_test_require(status == STATUS_OK && image.width == 1 &&
				   image.height == 1,
			   "stored PNG decode");
	if (status == STATUS_OK) {
		image_test_require(
			image.pixels[0] == TEST_EXPECTED_RED &&
				image.pixels[1] == TEST_EXPECTED_GREEN &&
				image.pixels[TEST_PAIR] == TEST_EXPECTED_BLUE,
			"PNG RGB values");
		image_rgb_destroy(&image);
	}
	image_test_truncations(bytes, length, TEST_PNG_END_BYTES);
	image_test_mutations(bytes, length);
	bytes[TEST_PNG_CRC_OFFSET] ^= TEST_CORRUPT_MASK;
	status = image_decode(bytes, length, &image);
	image_test_require(status == STATUS_INVALID_ARGUMENT,
			   "bad PNG checksum");
	length = image_test_png(bytes);
	image_test_u32be(bytes + TEST_PNG_IHDR_OFFSET, TEST_BAD_WIDTH);
	image_test_u32be(
		bytes + TEST_PNG_CRC_OFFSET,
		image_test_crc(bytes + TEST_PNG_IHDR_OFFSET - TEST_QUAD,
			       TEST_PNG_HEADER_BYTES + TEST_QUAD));
	status = image_decode(bytes, length, &image);
	image_test_require(
		status == STATUS_INVALID_ARGUMENT &&
			image_oversized(bytes, length) &&
			strstr(image_decode_error(bytes, length, status),
			       "limits") != NULL,
		"dimension bound before inflate, named as a limit");
	length = image_test_png(bytes);
	bytes[TEST_PNG_IDAT_DATA + TEST_PNG_ZLIB_BYTES - 1u] ^= 1u;
	image_test_u32be(bytes + TEST_PNG_IDAT_DATA + TEST_PNG_ZLIB_BYTES,
			 image_test_crc(bytes + TEST_PNG_IDAT_DATA - TEST_QUAD,
					TEST_PNG_ZLIB_BYTES + TEST_QUAD));
	status = image_decode(bytes, length, &image);
	image_test_require(status == STATUS_INVALID_ARGUMENT,
			   "bad zlib Adler with valid PNG CRC");
	length = image_test_png(bytes);
	bytes[TEST_PNG_IDAT_DATA + TEST_DEFLATE_STORED_LENGTH] =
		TEST_DEFLATE_TOO_LONG;
	bytes[TEST_PNG_IDAT_DATA + TEST_DEFLATE_STORED_COMPLEMENT] =
		TEST_DEFLATE_TOO_LONG_COMPLEMENT;
	image_test_u32be(bytes + TEST_PNG_IDAT_DATA + TEST_PNG_ZLIB_BYTES,
			 image_test_crc(bytes + TEST_PNG_IDAT_DATA - TEST_QUAD,
					TEST_PNG_ZLIB_BYTES + TEST_QUAD));
	status = image_decode(bytes, length, &image);
	image_test_require(status == STATUS_INVALID_ARGUMENT,
			   "inflate output bound with valid PNG CRC");
	length = image_test_png(bytes);
	uint32_t bad_dynamic = TEST_BAD_DYNAMIC_HEADER;
	for (unsigned offset = 0; offset < TEST_QUAD; ++offset)
		bytes[TEST_PNG_IDAT_DATA + TEST_ZLIB_HEADER_BYTES + offset] =
			(uint8_t)(bad_dynamic >> (offset * TEST_BYTE_BITS));
	image_test_u32be(bytes + TEST_PNG_IDAT_DATA + TEST_PNG_ZLIB_BYTES,
			 image_test_crc(bytes + TEST_PNG_IDAT_DATA - TEST_QUAD,
					TEST_PNG_ZLIB_BYTES + TEST_QUAD));
	status = image_decode(bytes, length, &image);
	image_test_require(status == STATUS_INVALID_ARGUMENT,
			   "oversubscribed deflate Huffman tree");
	length = image_test_png(bytes);
	image_test_u32be(bytes + TEST_PNG_IHDR_OFFSET, TEST_DECOMPRESSED_WIDTH);
	image_test_u32be(bytes + TEST_PNG_IHDR_OFFSET + TEST_QUAD,
			 TEST_DECOMPRESSED_HEIGHT);
	bytes[TEST_PNG_DEPTH_OFFSET] = TEST_PNG_16_DEPTH;
	bytes[TEST_PNG_COLOR_OFFSET] = TEST_PNG_RGBA_COLOR;
	image_test_u32be(
		bytes + TEST_PNG_CRC_OFFSET,
		image_test_crc(bytes + TEST_PNG_IHDR_OFFSET - TEST_QUAD,
			       TEST_PNG_HEADER_BYTES + TEST_QUAD));
	status = image_decode(bytes, length, &image);
	image_test_require(status == STATUS_INVALID_ARGUMENT,
			   "decompressed-byte limit before inflate");
	length = image_test_huffman_png(bytes);
	status = image_decode(bytes, length, &image);
	image_test_require(status == STATUS_OK &&
				   image.width == TEST_HUFFMAN_WIDTH &&
				   image.height == 1,
			   "fixed-Huffman PNG decode");
	if (status == STATUS_OK) {
		bool copied = true;
		for (unsigned pixel = 0; pixel < TEST_HUFFMAN_WIDTH; ++pixel) {
			const uint8_t *const rgb =
				image.pixels + (size_t)pixel * TEST_TRIPLE;
			copied = copied && rgb[0] == TEST_EXPECTED_RED &&
				 rgb[1] == TEST_EXPECTED_GREEN &&
				 rgb[TEST_PAIR] == TEST_EXPECTED_BLUE;
		}
		image_test_require(copied, "PNG back-reference RGB values");
		image_rgb_destroy(&image);
	}
	image_test_truncations(bytes, length, TEST_PNG_END_BYTES);
	image_test_mutations(bytes, length);
	memcpy(bytes + length, "trailer", sizeof("trailer"));
	status = image_decode(bytes, length + sizeof("trailer"), &image);
	image_test_require(status == STATUS_OK, "bytes after IEND ignored");
	image_rgb_destroy(&image);
	for (unsigned progressive = 0; progressive <= 1u; ++progressive) {
		length = image_test_jpeg(bytes, progressive != 0);
		status = image_decode(bytes, length, &image);
		image_test_require(status == STATUS_OK && image.width == 1 &&
					   image.height == 1 &&
					   image.pixels[0] == TEST_JPEG_GRAY &&
					   image.pixels[1] == TEST_JPEG_GRAY &&
					   image.pixels[TEST_PAIR] ==
						   TEST_JPEG_GRAY,
				   "baseline and progressive JPEG gray");
		image_rgb_destroy(&image);
		if (progressive != 0)
			image_test_truncations(
				bytes, length - TEST_JPEG_LATER_SCAN_BYTES, 0);
		else
			image_test_truncations(bytes, length,
					       TEST_JPEG_END_BYTES);
		image_test_mutations(bytes, length);
		memcpy(bytes + length, "trailer", sizeof("trailer"));
		status =
			image_decode(bytes, length + sizeof("trailer"), &image);
		image_test_require(status == STATUS_OK,
				   "bytes after EOI ignored");
		image_rgb_destroy(&image);
	}
	length = image_test_jpeg(bytes, false);
	bytes[TEST_JPEG_DHT_COUNT_OFFSET] = TEST_JPEG_BAD_HUFFMAN_COUNT;
	status = image_decode(bytes, length, &image);
	image_test_require(status == STATUS_INVALID_ARGUMENT,
			   "oversubscribed JPEG Huffman table");
	length = image_test_jpeg(bytes, false);
	/* A marker inside entropy data ends the segment: the scan reads zero bits after it, as libjpeg does */
	bytes[length - TEST_JPEG_ENTROPY_FROM_END] = TEST_BYTE_MAXIMUM;
	status = image_decode(bytes, length, &image);
	image_test_require(status == STATUS_OK &&
				   image.pixels[0] == TEST_JPEG_GRAY,
			   "marker inside JPEG entropy");
	image_rgb_destroy(&image);
	status = image_decode(bytes, IMAGE_MAX_BYTES + 1u, &image);
	image_test_require(status == STATUS_INVALID_ARGUMENT,
			   "byte bound before read");
	status = image_decode("noformat", sizeof("noformat") - 1u, &image);
	image_test_require(status == STATUS_UNSUPPORTED, "unknown format");
	status = image_decode(NULL, 1, &image);
	image_test_require(status == STATUS_INVALID_ARGUMENT, "null bytes");
}
int main(int argument_count, char **arguments)
{
	(void)arguments;
	image_test_intrinsic();
	image_test_transparency();
	image_test_require(argument_count == 1, "usage: image_test");
	(void)printf("image_test: %u failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
