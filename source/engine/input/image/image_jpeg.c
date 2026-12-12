/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Huffman JPEG of 8-bit samples: baseline, extended sequential and progressive frames, interleaved and component
 * scans, restart intervals. Every scan decodes into the components' coefficient planes; the integer IDCT then fixes
 * every rounding point, and upsampling and color conversion follow libjpeg's arithmetic. Planes and coefficients are
 * bounded before allocation; entropy, table and progression bounds are independent of the dimensions, and each
 * coefficient band is decoded at most once per successive-approximation bit. As libjpeg does, a marker inside
 * entropy data ends it with zero bits and stray bytes before a marker are skipped; entropy data that ends with the
 * input is corrupt. Bytes after EOI are ignored. Arithmetic, lossless, hierarchical and 12-bit frames, and more than
 * IMAGE_MAX_JPEG_SCANS scans, are unsupported, named by image_jpeg_unsupported. */
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "image_jpeg.h"

#define JPEG_MARKER_PREFIX 255u
#define JPEG_SOI 0xd8u
#define JPEG_EOI 0xd9u
#define JPEG_SOF_BASELINE 0xc0u
#define JPEG_SOF_EXTENDED 0xc1u
#define JPEG_SOF_PROGRESSIVE 0xc2u
#define JPEG_SOF_LOSSLESS 0xc3u
#define JPEG_SOF_HIERARCHICAL_FIRST 0xc5u
#define JPEG_SOF_HIERARCHICAL_LAST 0xc7u
#define JPEG_SOF_ARITHMETIC_FIRST 0xc9u
#define JPEG_SOF_LAST 0xcfu
#define JPEG_LOSSLESS_LOW_BITS 3u
#define JPEG_DHT 0xc4u
#define JPEG_JPG 0xc8u
#define JPEG_DAC 0xccu
#define JPEG_DQT 0xdbu
#define JPEG_DRI 0xddu
#define JPEG_SOS 0xdau
#define JPEG_APP14 0xeeu
#define JPEG_TEM 1u
#define JPEG_RESTART_FIRST 0xd0u
#define JPEG_RESTART_LAST 0xd7u
#define JPEG_PRECISION 8u
#define JPEG_BLOCK 8u
#define JPEG_COEFFICIENTS 64u
#define JPEG_COMPONENTS 4u
#define JPEG_TABLES 4u
#define JPEG_HUFFMAN_BITS 16u
#define JPEG_HUFFMAN_SYMBOLS 256u
#define JPEG_FAST_BITS 9u
#define JPEG_FAST_ENTRIES (1u << JPEG_FAST_BITS)
#define JPEG_BUFFER_BITS 64u
#define JPEG_REFILL_LIMIT 56u
#define JPEG_MAX_SAMPLING 4u
#define JPEG_MAX_MCU_BLOCKS 10u
#define JPEG_DC_MAX_BITS 11u
#define JPEG_AC_MAX_BITS 10u
#define JPEG_DC_BOUND 2048
#define JPEG_MAX_SUCCESSIVE 13u
#define JPEG_UNSEEN (-1)
#define JPEG_SAMPLE_MAXIMUM 255
#define JPEG_SAMPLE_CENTER 128
#define JPEG_SPECTRAL_END 63u
#define JPEG_AC_ZERO_RUN 15u
#define JPEG_ZERO_RUN_LENGTH 16u
#define JPEG_LOW_NIBBLE 15u
#define JPEG_HALF_BYTE 4u
#define JPEG_SEGMENT_LENGTH_BYTES 2u
#define JPEG_FRAME_FIXED_BYTES 6u
#define JPEG_FRAME_COMPONENT_BYTES 3u
#define JPEG_SCAN_FIXED_BYTES 4u
#define JPEG_SCAN_COMPONENT_BYTES 2u
#define JPEG_ADOBE_BYTES 12u
#define JPEG_ADOBE_TRANSFORM_INDEX 11u
#define JPEG_ADOBE_YCCK 2
#define JPEG_COLOR_CHANNELS 3u
#define JPEG_PAIR 2u
#define JPEG_WORD_BITS 16u
#define JPEG_FIXED_HALF 32768
#define JPEG_RED_CR 91881
#define JPEG_GREEN_CB 22554
#define JPEG_GREEN_CR 46802
#define JPEG_BLUE_CB 116130
#define JPEG_BYTE_BITS 8u
#define JPEG_IDCT_CONSTANT_BITS 13u
#define JPEG_IDCT_PASS_BITS 2u
#define JPEG_IDCT_ROW_SHIFT (JPEG_IDCT_CONSTANT_BITS + JPEG_IDCT_PASS_BITS + 3u)
#define JPEG_IDCT_COLUMN_SHIFT (JPEG_IDCT_CONSTANT_BITS - JPEG_IDCT_PASS_BITS)
#define JPEG_FIX_0_298631336 2446
#define JPEG_FIX_0_390180644 3196
#define JPEG_FIX_0_541196100 4433
#define JPEG_FIX_0_765366865 6270
#define JPEG_FIX_0_899976223 7373
#define JPEG_FIX_1_175875602 9633
#define JPEG_FIX_1_501321110 12299
#define JPEG_FIX_1_847759065 15137
#define JPEG_FIX_1_961570560 16069
#define JPEG_FIX_2_053119869 16819
#define JPEG_FIX_2_562915447 20995
#define JPEG_FIX_3_072711026 25172
#define JPEG_IDCT_FREQUENCY_2 2u
#define JPEG_IDCT_FREQUENCY_3 3u
#define JPEG_IDCT_FREQUENCY_4 4u
#define JPEG_IDCT_FREQUENCY_5 5u
#define JPEG_IDCT_FREQUENCY_6 6u
#define JPEG_IDCT_FREQUENCY_7 7u
#define JPEG_UPSAMPLE_EVEN_BIAS 1u
#define JPEG_UPSAMPLE_ODD_BIAS 2u
#define JPEG_UPSAMPLE_H2V2_EVEN 8u
#define JPEG_UPSAMPLE_H2V2_ODD 7u
#define JPEG_UPSAMPLE_NEAR_WEIGHT 3u
#define JPEG_UPSAMPLE_SINGLE_SCALE 4u
#define JPEG_UPSAMPLE_COMBINED_SCALE 16u
#define JPEG_COLOR_UNSPECIFIED (-1)
#define JPEG_COLOR_RGB 0
#define JPEG_CORRUPT STATUS_INVALID_ARGUMENT

struct jpeg_huffman {
	uint8_t fast_symbol[JPEG_FAST_ENTRIES];
	uint8_t fast_length[JPEG_FAST_ENTRIES];
	int32_t maximum_code[JPEG_HUFFMAN_BITS + 1u];
	int32_t symbol_offset[JPEG_HUFFMAN_BITS + 1u];
	uint8_t symbol[JPEG_HUFFMAN_SYMBOLS];
	unsigned symbol_count;
	bool present;
};
/* A component's samples (stride by rows, padded to whole MCUs) and its quantized coefficients, one block of
 * JPEG_COEFFICIENTS for each 8 by 8 block of samples */
struct jpeg_component {
	uint8_t *pixels;
	int16_t *coefficients;
	uint32_t width;
	uint32_t height;
	uint32_t stride;
	uint32_t rows;
	unsigned identifier;
	unsigned horizontal;
	unsigned vertical;
	unsigned quantizer;
	unsigned dc_table;
	unsigned ac_table;
	int dc;
	bool decoded;
	bool latched;
	uint16_t quantizer_values[JPEG_COEFFICIENTS];
	int8_t successive
		[JPEG_COEFFICIENTS]; /* the next expected high bit of each band, JPEG_UNSEEN before its first */
};
struct jpeg_decoder {
	const uint8_t *data;
	size_t bytes;
	size_t position;
	uint64_t bit_buffer;
	unsigned bit_count;
	unsigned zero_bytes;
	bool marker_hit;
	bool ended;
	bool failed;
	bool allocation_failed;
	bool progressive;
	bool frame_seen;
	uint32_t width;
	uint32_t height;
	uint32_t mcu_columns;
	uint32_t mcu_rows;
	unsigned component_count;
	unsigned max_horizontal;
	unsigned max_vertical;
	unsigned restart_interval;
	unsigned spectral_start;
	unsigned spectral_end;
	unsigned successive_high;
	unsigned successive_low;
	uint32_t end_of_band_run;
	int adobe_transform;
	bool quantizer_present[JPEG_TABLES];
	uint16_t quantizer[JPEG_TABLES][JPEG_COEFFICIENTS];
	struct jpeg_huffman huffman[JPEG_PAIR][JPEG_TABLES];
	struct jpeg_component components[JPEG_COMPONENTS];
};
static const uint8_t jpeg_zigzag[JPEG_COEFFICIENTS] = {
	0,  1,	8,  16, 9,  2,	3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
	12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,	7,  14, 21, 28,
	35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
	58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};
static unsigned jpeg_u16(const uint8_t *bytes)
{
	return ((unsigned)bytes[0] << JPEG_BYTE_BITS) | bytes[1];
}
/* Top the bit buffer up to more than JPEG_REFILL_LIMIT bits: entropy bytes with their stuffed zeros removed, then
 * zero bytes once a marker or the end of the input is reached (counted, so an overrun can be told). */
static void jpeg_fill(struct jpeg_decoder *decoder)
{
	while (decoder->bit_count <= JPEG_REFILL_LIMIT) {
		unsigned byte = 0;
		if (decoder->marker_hit ||
		    decoder->position >= decoder->bytes) {
			decoder->ended = !decoder->marker_hit;
			++decoder->zero_bytes;
		} else {
			byte = decoder->data[decoder->position];
			const bool stuffed =
				byte == JPEG_MARKER_PREFIX &&
				decoder->position + 1u < decoder->bytes &&
				decoder->data[decoder->position + 1u] == 0;
			if (byte != JPEG_MARKER_PREFIX) {
				++decoder->position;
			} else if (stuffed) {
				decoder->position += JPEG_PAIR;
			} else {
				decoder->marker_hit = true;
				byte = 0;
				++decoder->zero_bytes;
			}
		}
		decoder->bit_buffer |= (uint64_t)byte << (JPEG_REFILL_LIMIT -
							  decoder->bit_count);
		decoder->bit_count += JPEG_BYTE_BITS;
	}
}
static void jpeg_bits_reset(struct jpeg_decoder *decoder)
{
	decoder->bit_buffer = 0;
	decoder->bit_count = 0;
	decoder->zero_bytes = 0;
	decoder->marker_hit = false;
	decoder->ended = false;
}
/* Zero bits taken past the end of the input: the entropy data was cut short */
static bool jpeg_overran(const struct jpeg_decoder *decoder)
{
	return decoder->ended &&
	       (uint64_t)decoder->zero_bytes * JPEG_BYTE_BITS >
		       decoder->bit_count;
}
static unsigned jpeg_bits(struct jpeg_decoder *decoder, unsigned count)
{
	if (count == 0)
		return 0;
	if (decoder->bit_count < count)
		jpeg_fill(decoder);
	const unsigned value =
		(unsigned)(decoder->bit_buffer >> (JPEG_BUFFER_BITS - count));
	decoder->bit_buffer <<= count;
	decoder->bit_count -= count;
	return value;
}
static unsigned jpeg_symbol(struct jpeg_decoder *decoder,
			    const struct jpeg_huffman *table)
{
	if (decoder->bit_count < JPEG_HUFFMAN_BITS)
		jpeg_fill(decoder);
	const unsigned look = (unsigned)(decoder->bit_buffer >>
					 (JPEG_BUFFER_BITS - JPEG_FAST_BITS));
	unsigned length = table->fast_length[look];
	unsigned symbol = table->fast_symbol[look];
	if (length == 0) {
		symbol = JPEG_HUFFMAN_SYMBOLS; /* none yet */
		for (length = JPEG_FAST_BITS + 1u; length <= JPEG_HUFFMAN_BITS;
		     ++length) {
			const int32_t code =
				(int32_t)(decoder->bit_buffer >>
					  (JPEG_BUFFER_BITS - length));
			if (code <= table->maximum_code[length]) {
				const int32_t index =
					code + table->symbol_offset[length];
				if (index >= 0 &&
				    (uint32_t)index < table->symbol_count)
					symbol = table->symbol[index];
				break;
			}
		}
		if (symbol == JPEG_HUFFMAN_SYMBOLS) {
			decoder->failed = true;
			return 0;
		}
	}
	decoder->bit_buffer <<= length;
	decoder->bit_count -= length;
	return symbol;
}
static int jpeg_extend(unsigned value, unsigned size)
{
	if (size == 0)
		return 0;
	return value < (1u << (size - 1u)) ?
		       (int)value - (int)((1u << size) - 1u) :
		       (int)value;
}
static bool jpeg_store(int16_t *coefficient, int value, unsigned shift)
{
	const int64_t scaled = (int64_t)value * (INT64_C(1) << shift);
	if (scaled < INT16_MIN || scaled > INT16_MAX)
		return false;
	*coefficient = (int16_t)scaled;
	return true;
}
/* One correction bit of a nonzero coefficient: its magnitude gains the scan's bit, once */
static bool jpeg_correct(struct jpeg_decoder *decoder, int16_t *coefficient,
			 int bit)
{
	if (jpeg_bits(decoder, 1) == 0 || (*coefficient & bit) != 0)
		return true;
	return jpeg_store(coefficient,
			  *coefficient + (*coefficient >= 0 ? bit : -bit), 0);
}
static bool jpeg_dc(struct jpeg_decoder *decoder,
		    struct jpeg_component *component, int16_t *block)
{
	if (decoder->successive_high != 0)
		return jpeg_bits(decoder, 1) == 0 ||
		       jpeg_store(block,
				  block[0] | (1 << decoder->successive_low), 0);
	const unsigned size =
		jpeg_symbol(decoder, &decoder->huffman[0][component->dc_table]);
	if (size > JPEG_DC_MAX_BITS)
		return false;
	component->dc += jpeg_extend(jpeg_bits(decoder, size), size);
	return component->dc >= -JPEG_DC_BOUND &&
	       component->dc < JPEG_DC_BOUND &&
	       jpeg_store(block, component->dc, decoder->successive_low);
}
/* A first band: a sequential block's whole AC band, or a progressive band with its end-of-band runs */
static bool jpeg_ac_first(struct jpeg_decoder *decoder,
			  const struct jpeg_component *component,
			  int16_t *block)
{
	if (decoder->end_of_band_run != 0) {
		--decoder->end_of_band_run;
		return true;
	}
	const struct jpeg_huffman *table =
		&decoder->huffman[1][component->ac_table];
	for (unsigned position = decoder->spectral_start == 0 ?
					 1u :
					 decoder->spectral_start;
	     position <= decoder->spectral_end && !decoder->failed;) {
		const unsigned symbol = jpeg_symbol(decoder, table);
		const unsigned run = symbol >> JPEG_HALF_BYTE,
			       size = symbol & JPEG_LOW_NIBBLE;
		if (size == 0 && run != JPEG_AC_ZERO_RUN) {
			if (decoder->progressive)
				decoder->end_of_band_run =
					(1u << run) - 1u +
					jpeg_bits(decoder, run);
			break;
		}
		position += size == 0 ? JPEG_ZERO_RUN_LENGTH : run;
		if (size == 0)
			continue;
		if (size > JPEG_AC_MAX_BITS ||
		    position > decoder->spectral_end ||
		    !jpeg_store(&block[jpeg_zigzag[position]],
				jpeg_extend(jpeg_bits(decoder, size), size),
				decoder->successive_low))
			return false;
		++position;
	}
	return !decoder->failed;
}
/* A refinement band (libjpeg's decode_mcu_AC_refine): correction bits for the nonzero coefficients, newly nonzero
 * coefficients of one bit, and end-of-band runs that still carry their correction bits */
static bool jpeg_ac_refine(struct jpeg_decoder *decoder,
			   const struct jpeg_component *component,
			   int16_t *block)
{
	const int bit = 1 << decoder->successive_low;
	const struct jpeg_huffman *table =
		&decoder->huffman[1][component->ac_table];
	unsigned position = decoder->spectral_start;
	for (; decoder->end_of_band_run == 0 &&
	       position <= decoder->spectral_end && !decoder->failed;
	     ++position) {
		const unsigned symbol = jpeg_symbol(decoder, table);
		unsigned run = symbol >> JPEG_HALF_BYTE;
		int value = 0;
		if ((symbol & JPEG_LOW_NIBBLE) != 0) {
			value = jpeg_bits(decoder, 1) != 0 ? bit : -bit;
		} else if (run != JPEG_AC_ZERO_RUN) {
			decoder->end_of_band_run =
				(1u << run) + jpeg_bits(decoder, run);
			break;
		}
		for (; position <= decoder->spectral_end; ++position) {
			int16_t *coefficient = &block[jpeg_zigzag[position]];
			if (*coefficient != 0) {
				if (!jpeg_correct(decoder, coefficient, bit))
					return false;
			} else if (run == 0) {
				break;
			} else {
				--run;
			}
		}
		if (value != 0) {
			if (position > decoder->spectral_end)
				return false;
			block[jpeg_zigzag[position]] = (int16_t)value;
		}
	}
	if (decoder->end_of_band_run != 0) {
		for (; position <= decoder->spectral_end; ++position) {
			int16_t *coefficient = &block[jpeg_zigzag[position]];
			if (*coefficient != 0 &&
			    !jpeg_correct(decoder, coefficient, bit))
				return false;
		}
		--decoder->end_of_band_run;
	}
	return !decoder->failed;
}
static bool jpeg_block(struct jpeg_decoder *decoder,
		       struct jpeg_component *component, uint32_t block_x,
		       uint32_t block_y)
{
	int16_t *block =
		component->coefficients +
		((size_t)block_y * (component->stride / JPEG_BLOCK) + block_x) *
			JPEG_COEFFICIENTS;
	if (decoder->spectral_start == 0 && !jpeg_dc(decoder, component, block))
		return false;
	if (decoder->spectral_end == 0)
		return !decoder->failed;
	return decoder->successive_high == 0 ?
		       jpeg_ac_first(decoder, component, block) :
		       jpeg_ac_refine(decoder, component, block);
}
/* Factor the eight-point inverse transform into even/odd butterflies.
 * Multipliers are rounded Q13 cosines. The column pass retains two extra bits;
 * the row pass rounds those bits and the transform's factor of eight together.
 * int64 intermediates preserve the result and defined behavior on corrupt input. */
static int64_t jpeg_descale(int64_t value, unsigned shift)
{
	int64_t divisor = INT64_C(1) << shift;
	value += divisor / JPEG_PAIR;
	return value >= 0 ? value / divisor :
			    -((-value + divisor - 1) / divisor);
}
static void jpeg_idct_line(const int64_t *input, size_t stride, int64_t *output,
			   unsigned shift)
{
	int64_t frequency_2 = input[JPEG_IDCT_FREQUENCY_2 * stride];
	int64_t frequency_6 = input[JPEG_IDCT_FREQUENCY_6 * stride];
	int64_t rotation = (frequency_2 + frequency_6) * JPEG_FIX_0_541196100;
	int64_t even_2 = rotation - frequency_6 * JPEG_FIX_1_847759065;
	int64_t even_3 = rotation + frequency_2 * JPEG_FIX_0_765366865;
	int64_t even_0 = (input[0] + input[JPEG_IDCT_FREQUENCY_4 * stride]) *
			 (INT64_C(1) << JPEG_IDCT_CONSTANT_BITS);
	int64_t even_1 = (input[0] - input[JPEG_IDCT_FREQUENCY_4 * stride]) *
			 (INT64_C(1) << JPEG_IDCT_CONSTANT_BITS);
	int64_t sum_0 = even_0 + even_3, sum_3 = even_0 - even_3;
	int64_t sum_1 = even_1 + even_2, sum_2 = even_1 - even_2;
	int64_t odd_0 = input[JPEG_IDCT_FREQUENCY_7 * stride];
	int64_t odd_1 = input[JPEG_IDCT_FREQUENCY_5 * stride];
	int64_t odd_2 = input[JPEG_IDCT_FREQUENCY_3 * stride];
	int64_t odd_3 = input[stride];
	int64_t rotate_1 = odd_0 + odd_3, rotate_2 = odd_1 + odd_2;
	int64_t rotate_3 = odd_0 + odd_2, rotate_4 = odd_1 + odd_3;
	int64_t rotate_5 = (rotate_3 + rotate_4) * JPEG_FIX_1_175875602;
	rotate_1 *= -JPEG_FIX_0_899976223;
	rotate_2 *= -JPEG_FIX_2_562915447;
	rotate_3 = rotate_3 * -JPEG_FIX_1_961570560 + rotate_5;
	rotate_4 = rotate_4 * -JPEG_FIX_0_390180644 + rotate_5;
	odd_0 = odd_0 * JPEG_FIX_0_298631336 + rotate_1 + rotate_3;
	odd_1 = odd_1 * JPEG_FIX_2_053119869 + rotate_2 + rotate_4;
	odd_2 = odd_2 * JPEG_FIX_3_072711026 + rotate_2 + rotate_3;
	odd_3 = odd_3 * JPEG_FIX_1_501321110 + rotate_1 + rotate_4;
	output[0] = jpeg_descale(sum_0 + odd_3, shift);
	output[JPEG_IDCT_FREQUENCY_7] = jpeg_descale(sum_0 - odd_3, shift);
	output[1] = jpeg_descale(sum_1 + odd_2, shift);
	output[JPEG_IDCT_FREQUENCY_6] = jpeg_descale(sum_1 - odd_2, shift);
	output[JPEG_IDCT_FREQUENCY_2] = jpeg_descale(sum_2 + odd_1, shift);
	output[JPEG_IDCT_FREQUENCY_5] = jpeg_descale(sum_2 - odd_1, shift);
	output[JPEG_IDCT_FREQUENCY_3] = jpeg_descale(sum_3 + odd_0, shift);
	output[JPEG_IDCT_FREQUENCY_4] = jpeg_descale(sum_3 - odd_0, shift);
}
/* Dequantize one block with the component's latched table and write its 8 by 8 samples */
static void jpeg_idct_block(const struct jpeg_component *component,
			    const int16_t *block, uint8_t *output)
{
	int64_t coefficients[JPEG_COEFFICIENTS], workspace[JPEG_COEFFICIENTS],
		transformed[JPEG_BLOCK];
	for (unsigned index = 0; index < JPEG_COEFFICIENTS; ++index)
		coefficients[index] = (int64_t)block[index] *
				      component->quantizer_values[index];
	for (unsigned column = 0; column < JPEG_BLOCK; ++column) {
		jpeg_idct_line(coefficients + column, JPEG_BLOCK, transformed,
			       JPEG_IDCT_COLUMN_SHIFT);
		for (unsigned row = 0; row < JPEG_BLOCK; ++row)
			workspace[(size_t)row * JPEG_BLOCK + column] =
				transformed[row];
	}
	for (unsigned row = 0; row < JPEG_BLOCK; ++row) {
		jpeg_idct_line(workspace + (size_t)row * JPEG_BLOCK, 1,
			       transformed, JPEG_IDCT_ROW_SHIFT);
		for (unsigned column = 0; column < JPEG_BLOCK; ++column) {
			const int64_t value =
				transformed[column] + JPEG_SAMPLE_CENTER;
			output[(size_t)row * component->stride + column] =
				(uint8_t)(value < 0 ? 0 :
					  value > JPEG_SAMPLE_MAXIMUM ?
						      JPEG_SAMPLE_MAXIMUM :
						      value);
		}
	}
}
static bool jpeg_tables(struct jpeg_decoder *decoder, unsigned marker,
			const uint8_t *segment, size_t length)
{
	for (size_t offset = 0; offset < length;) {
		unsigned identifier = segment[offset];
		unsigned table_index = identifier & JPEG_LOW_NIBBLE;
		unsigned table_class = identifier >> JPEG_HALF_BYTE;
		++offset;
		if (table_index >= JPEG_TABLES)
			return false;
		if (marker == JPEG_DQT) {
			if (table_class != 0 ||
			    length - offset < JPEG_COEFFICIENTS)
				return false;
			for (unsigned index = 0; index < JPEG_COEFFICIENTS;
			     ++index) {
				if (segment[offset + index] == 0)
					return false;
				decoder->quantizer[table_index]
						  [jpeg_zigzag[index]] =
					segment[offset + index];
			}
			decoder->quantizer_present[table_index] = true;
			offset += JPEG_COEFFICIENTS;
			continue;
		}
		if (table_class >= JPEG_PAIR ||
		    length - offset < JPEG_HUFFMAN_BITS)
			return false;
		struct jpeg_huffman *table =
			&decoder->huffman[table_class][table_index];
		memset(table, 0, sizeof(*table));
		const uint8_t *counts = segment + offset;
		unsigned total = 0, remaining = 1;
		for (unsigned bits = 1; bits <= JPEG_HUFFMAN_BITS; ++bits) {
			remaining *= JPEG_PAIR;
			if (counts[bits - 1u] > remaining)
				return false;
			remaining -= counts[bits - 1u];
			total += counts[bits - 1u];
		}
		offset += JPEG_HUFFMAN_BITS;
		if (total == 0 || total > JPEG_HUFFMAN_SYMBOLS ||
		    total > length - offset || remaining == 0)
			return false;
		memcpy(table->symbol, segment + offset, total);
		offset += total;
		/* Canonical codes: a code's symbol is its value plus its length's offset; codes of up to
		 * JPEG_FAST_BITS also fill every table entry they prefix. */
		uint32_t code = 0;
		unsigned index = 0;
		for (unsigned bits = 1; bits <= JPEG_HUFFMAN_BITS; ++bits) {
			table->symbol_offset[bits] =
				(int32_t)index - (int32_t)code;
			for (unsigned count = 0; count < counts[bits - 1u];
			     ++count) {
				if (bits <= JPEG_FAST_BITS) {
					const unsigned shift =
						JPEG_FAST_BITS - bits;
					for (uint32_t fill = 0;
					     fill < (1u << shift); ++fill) {
						table->fast_symbol[(code
								    << shift) +
								   fill] =
							table->symbol[index];
						table->fast_length[(code
								    << shift) +
								   fill] =
							(uint8_t)bits;
					}
				}
				++code;
				++index;
			}
			table->maximum_code[bits] =
				counts[bits - 1u] != 0 ? (int32_t)code - 1 : -1;
			code <<= 1u;
		}
		table->symbol_count = total;
		table->present = true;
	}
	return true;
}
static MUST_CHECK result_status jpeg_frame(struct jpeg_decoder *decoder,
					   unsigned marker,
					   const uint8_t *segment,
					   size_t length)
{
	if (decoder->frame_seen || length < JPEG_FRAME_FIXED_BYTES)
		return JPEG_CORRUPT;
	decoder->frame_seen = true;
	if (segment[0] != JPEG_PRECISION)
		return STATUS_UNSUPPORTED;
	decoder->progressive = marker == JPEG_SOF_PROGRESSIVE;
	uint32_t height = jpeg_u16(segment + 1u),
		 width = jpeg_u16(segment + JPEG_COLOR_CHANNELS);
	unsigned count = segment[JPEG_FRAME_FIXED_BYTES - 1u];
	if (width == 0 || height == 0 || width > IMAGE_MAX_DIMENSION ||
	    height > IMAGE_MAX_DIMENSION ||
	    (uint64_t)width * height > IMAGE_MAX_PIXELS ||
	    (count != 1 && count != JPEG_COLOR_CHANNELS &&
	     count != JPEG_COMPONENTS) ||
	    length !=
		    JPEG_FRAME_FIXED_BYTES + count * JPEG_FRAME_COMPONENT_BYTES)
		return JPEG_CORRUPT;
	decoder->width = width;
	decoder->height = height;
	decoder->component_count = count;
	unsigned mcu_blocks = 0;
	for (unsigned index = 0; index < count; ++index) {
		const uint8_t *record =
			segment + JPEG_FRAME_FIXED_BYTES +
			(size_t)index * JPEG_FRAME_COMPONENT_BYTES;
		struct jpeg_component *component = &decoder->components[index];
		component->identifier = record[0];
		component->horizontal = record[1] >> JPEG_HALF_BYTE;
		component->vertical = record[1] & JPEG_LOW_NIBBLE;
		component->quantizer = record[JPEG_PAIR];
		memset(component->successive, JPEG_UNSEEN,
		       sizeof(component->successive));
		if (component->horizontal == 0 ||
		    component->horizontal > JPEG_MAX_SAMPLING ||
		    component->vertical == 0 ||
		    component->vertical > JPEG_MAX_SAMPLING ||
		    component->quantizer >= JPEG_TABLES)
			return JPEG_CORRUPT;
		for (unsigned previous = 0; previous < index; ++previous)
			if (decoder->components[previous].identifier ==
			    component->identifier)
				return JPEG_CORRUPT;
		if (component->horizontal > decoder->max_horizontal)
			decoder->max_horizontal = component->horizontal;
		if (component->vertical > decoder->max_vertical)
			decoder->max_vertical = component->vertical;
		mcu_blocks += component->horizontal * component->vertical;
	}
	if (mcu_blocks > JPEG_MAX_MCU_BLOCKS)
		return JPEG_CORRUPT;
	decoder->mcu_columns =
		(width + decoder->max_horizontal * JPEG_BLOCK - 1u) /
		(decoder->max_horizontal * JPEG_BLOCK);
	decoder->mcu_rows = (height + decoder->max_vertical * JPEG_BLOCK - 1u) /
			    (decoder->max_vertical * JPEG_BLOCK);
	/* Each padded sample takes one byte of plane and two of coefficient */
	size_t allocated = 0;
	for (unsigned index = 0; index < count; ++index) {
		struct jpeg_component *component = &decoder->components[index];
		component->width = (width * component->horizontal +
				    decoder->max_horizontal - 1u) /
				   decoder->max_horizontal;
		component->height = (height * component->vertical +
				     decoder->max_vertical - 1u) /
				    decoder->max_vertical;
		component->stride = decoder->mcu_columns *
				    component->horizontal * JPEG_BLOCK;
		component->rows =
			decoder->mcu_rows * component->vertical * JPEG_BLOCK;
		const size_t samples =
			(size_t)component->stride * component->rows;
		if (samples * (sizeof(int16_t) + 1u) >
		    IMAGE_MAX_DECOMPRESSED_BYTES - allocated)
			return JPEG_CORRUPT;
		allocated += samples * (sizeof(int16_t) + 1u);
		component->pixels = malloc(samples);
		component->coefficients = calloc(samples, sizeof(int16_t));
		if (component->pixels == NULL ||
		    component->coefficients == NULL) {
			decoder->allocation_failed = true;
			return STATUS_OUT_OF_MEMORY;
		}
	}
	return STATUS_OK;
}
/* Past a restart interval: the next marker must be a restart marker; its predictions and runs start again */
static bool jpeg_restart(struct jpeg_decoder *decoder, const unsigned *indices,
			 unsigned count)
{
	if (jpeg_overran(decoder))
		return false;
	jpeg_bits_reset(decoder);
	while (decoder->position + 1u < decoder->bytes &&
	       (decoder->data[decoder->position] != JPEG_MARKER_PREFIX ||
		decoder->data[decoder->position + 1u] == 0 ||
		decoder->data[decoder->position + 1u] == JPEG_MARKER_PREFIX))
		++decoder->position;
	if (decoder->position + 1u >= decoder->bytes ||
	    decoder->data[decoder->position + 1u] < JPEG_RESTART_FIRST ||
	    decoder->data[decoder->position + 1u] > JPEG_RESTART_LAST)
		return false;
	decoder->position += JPEG_PAIR;
	decoder->end_of_band_run = 0;
	for (unsigned index = 0; index < count; ++index)
		decoder->components[indices[index]].dc = 0;
	return true;
}
/* The scan's parameters against the frame and the progression so far: sequential scans take each component
 * once, whatever spectral fields they carry; a progressive band follows its components' bits (libjpeg's checks). */
static bool jpeg_scan_header(struct jpeg_decoder *decoder,
			     const uint8_t *segment, size_t length,
			     unsigned *indices, unsigned *count_out)
{
	if (length < JPEG_SCAN_FIXED_BYTES || decoder->component_count == 0)
		return false;
	const unsigned count = segment[0];
	if (count == 0 || count > decoder->component_count ||
	    length != JPEG_SCAN_FIXED_BYTES + count * JPEG_SCAN_COMPONENT_BYTES)
		return false;
	const uint8_t *tail = segment + length - JPEG_COLOR_CHANNELS;
	decoder->spectral_start = decoder->progressive ? tail[0] : 0;
	decoder->spectral_end = decoder->progressive ? tail[1] :
						       JPEG_SPECTRAL_END;
	decoder->successive_high =
		decoder->progressive ? tail[JPEG_PAIR] >> JPEG_HALF_BYTE : 0;
	decoder->successive_low =
		decoder->progressive ? tail[JPEG_PAIR] & JPEG_LOW_NIBBLE : 0;
	if (decoder->spectral_end > JPEG_SPECTRAL_END ||
	    decoder->spectral_start > decoder->spectral_end ||
	    (decoder->spectral_start == 0 && decoder->progressive &&
	     decoder->spectral_end != 0) ||
	    (decoder->spectral_start != 0 && count != 1) ||
	    decoder->successive_low > JPEG_MAX_SUCCESSIVE ||
	    (decoder->successive_high != 0 &&
	     decoder->successive_high != decoder->successive_low + 1u))
		return false;
	for (unsigned index = 0; index < count; ++index) {
		const unsigned identifier = segment[1u + index * JPEG_PAIR];
		unsigned found = decoder->component_count;
		for (unsigned search = 0; search < decoder->component_count;
		     ++search)
			if (decoder->components[search].identifier ==
			    identifier)
				found = search;
		if (found == decoder->component_count)
			return false;
		for (unsigned previous = 0; previous < index; ++previous)
			if (indices[previous] == found)
				return false;
		indices[index] = found;
		struct jpeg_component *component = &decoder->components[found];
		const unsigned tables = segment[JPEG_PAIR + index * JPEG_PAIR];
		component->dc_table = tables >> JPEG_HALF_BYTE;
		component->ac_table = tables & JPEG_LOW_NIBBLE;
		component->dc = 0;
		const bool needs_dc = decoder->spectral_start == 0 &&
				      decoder->successive_high == 0,
			   needs_ac = decoder->spectral_end != 0;
		if (component->dc_table >= JPEG_TABLES ||
		    component->ac_table >= JPEG_TABLES ||
		    (needs_dc &&
		     !decoder->huffman[0][component->dc_table].present) ||
		    (needs_ac &&
		     !decoder->huffman[1][component->ac_table].present) ||
		    (!decoder->progressive && component->decoded))
			return false;
		for (unsigned band = decoder->spectral_start;
		     band <= decoder->spectral_end; ++band)
			if (component->successive[band] !=
			    (decoder->successive_high == 0 ?
				     JPEG_UNSEEN :
				     (int)decoder->successive_high))
				return false;
		for (unsigned band = decoder->spectral_start;
		     band <= decoder->spectral_end; ++band)
			component->successive[band] =
				(int8_t)decoder->successive_low;
		if (!component->latched) {
			if (!decoder->quantizer_present[component->quantizer])
				return false;
			memcpy(component->quantizer_values,
			       decoder->quantizer[component->quantizer],
			       sizeof(component->quantizer_values));
			component->latched = true;
		}
		component->decoded = component->decoded ||
				     decoder->spectral_start == 0;
	}
	*count_out = count;
	return true;
}
static bool jpeg_scan(struct jpeg_decoder *decoder, const uint8_t *segment,
		      size_t length)
{
	unsigned indices[JPEG_COMPONENTS] = { 0 }, count = 0;
	if (!jpeg_scan_header(decoder, segment, length, indices, &count))
		return false;
	/* A one-component scan walks that component's own blocks; an interleaved one walks the padded MCU grid */
	const struct jpeg_component *first = &decoder->components[indices[0]];
	const uint32_t columns =
		count == 1 ? (first->width + JPEG_BLOCK - 1u) / JPEG_BLOCK :
			     decoder->mcu_columns;
	const uint32_t rows =
		count == 1 ? (first->height + JPEG_BLOCK - 1u) / JPEG_BLOCK :
			     decoder->mcu_rows;
	jpeg_bits_reset(decoder);
	decoder->end_of_band_run = 0;
	unsigned since_restart = 0;
	for (uint32_t row = 0; row < rows; ++row)
		for (uint32_t column = 0; column < columns; ++column) {
			if (decoder->restart_interval != 0 &&
			    since_restart == decoder->restart_interval) {
				if (!jpeg_restart(decoder, indices, count))
					return false;
				since_restart = 0;
			}
			for (unsigned index = 0; index < count; ++index) {
				struct jpeg_component *component =
					&decoder->components[indices[index]];
				const unsigned horizontal =
					count == 1 ? 1u : component->horizontal;
				const unsigned vertical =
					count == 1 ? 1u : component->vertical;
				for (unsigned block_y = 0; block_y < vertical;
				     ++block_y)
					for (unsigned block_x = 0;
					     block_x < horizontal; ++block_x)
						if (!jpeg_block(
							    decoder, component,
							    column * horizontal +
								    block_x,
							    row * vertical +
								    block_y))
							return false;
			}
			++since_restart;
		}
	return !jpeg_overran(decoder);
}
/* One output sample of a component: libjpeg's fancy upsampling for 2:1 in either or both directions, and
 * bilinear interpolation between sample centers for any other ratio */
static unsigned jpeg_sample(const struct jpeg_decoder *decoder, unsigned index,
			    uint32_t column, uint32_t row)
{
	const struct jpeg_component *component = &decoder->components[index];
	const uint8_t *pixels = component->pixels;
	const size_t stride = component->stride;
	const bool half_wide = decoder->max_horizontal ==
			       component->horizontal * JPEG_PAIR;
	const bool half_high = decoder->max_vertical ==
			       component->vertical * JPEG_PAIR;
	const bool full_wide = decoder->max_horizontal == component->horizontal;
	const bool full_high = decoder->max_vertical == component->vertical;
	if (full_wide && full_high)
		return pixels[(size_t)row * stride + column];
	if ((half_wide && (full_high || half_high)) ||
	    (full_wide && half_high)) {
		const uint32_t source_column = half_wide ? column / JPEG_PAIR :
							   column;
		const uint32_t source_row = half_high ? row / JPEG_PAIR : row;
		const uint32_t neighbor_column =
			!half_wide ? source_column :
			(column & 1u) != 0 ?
				     (source_column + 1u < component->width ?
					      source_column + 1u :
					      source_column) :
			source_column != 0 ? source_column - 1u :
					     0;
		const uint32_t neighbor_row =
			!half_high	? source_row :
			(row & 1u) != 0 ? (source_row + 1u < component->height ?
						   source_row + 1u :
						   source_row) :
			source_row != 0 ? source_row - 1u :
					  0;
		if (half_wide != half_high) {
			const unsigned near_value =
				pixels[source_row * stride + source_column];
			const unsigned far_value =
				pixels[neighbor_row * stride + neighbor_column];
			const unsigned odd = half_wide ? column & 1u : row & 1u;
			return (JPEG_UPSAMPLE_NEAR_WEIGHT * near_value +
				far_value +
				(odd != 0 ? JPEG_UPSAMPLE_ODD_BIAS :
					    JPEG_UPSAMPLE_EVEN_BIAS)) /
			       JPEG_UPSAMPLE_SINGLE_SCALE;
		}
		const unsigned near_value =
			JPEG_UPSAMPLE_NEAR_WEIGHT *
				pixels[source_row * stride + source_column] +
			pixels[neighbor_row * stride + source_column];
		const unsigned far_value =
			JPEG_UPSAMPLE_NEAR_WEIGHT *
				pixels[source_row * stride + neighbor_column] +
			pixels[neighbor_row * stride + neighbor_column];
		const unsigned bias = (column & 1u) != 0 ?
					      JPEG_UPSAMPLE_H2V2_ODD :
					      JPEG_UPSAMPLE_H2V2_EVEN;
		return (JPEG_UPSAMPLE_NEAR_WEIGHT * near_value + far_value +
			bias) /
		       JPEG_UPSAMPLE_COMBINED_SCALE;
	}
	/* Other whole ratios replicate each sample, as libjpeg's int_upsample does */
	if (decoder->max_horizontal % component->horizontal == 0 &&
	    decoder->max_vertical % component->vertical == 0)
		return pixels[(size_t)(row / (decoder->max_vertical /
					      component->vertical)) *
				      stride +
			      column / (decoder->max_horizontal /
					component->horizontal)];
	/* Fractional ratios, which libjpeg refuses, interpolate between sample centers. The two-axis
	 * interpolation rounds once; integral and edge coordinates reduce exactly. */
	int horizontal_denominator = (int)(JPEG_PAIR * decoder->max_horizontal);
	int vertical_denominator = (int)(JPEG_PAIR * decoder->max_vertical);
	int horizontal_position =
		(int)((JPEG_PAIR * column + 1u) * component->horizontal) -
		(int)decoder->max_horizontal;
	int vertical_position =
		(int)((JPEG_PAIR * row + 1u) * component->vertical) -
		(int)decoder->max_vertical;
	if (horizontal_position < 0)
		horizontal_position = 0;
	if (vertical_position < 0)
		vertical_position = 0;
	unsigned left =
		(unsigned)(horizontal_position / horizontal_denominator);
	unsigned top = (unsigned)(vertical_position / vertical_denominator);
	unsigned right = left + 1u < component->width ? left + 1u : left;
	unsigned bottom = top + 1u < component->height ? top + 1u : top;
	unsigned horizontal_fraction =
		(unsigned)(horizontal_position % horizontal_denominator);
	unsigned vertical_fraction =
		(unsigned)(vertical_position % vertical_denominator);
	unsigned horizontal_scale = (unsigned)horizontal_denominator,
		 vertical_scale = (unsigned)vertical_denominator;
	unsigned top_value =
		pixels[(size_t)top * stride + left] *
			(horizontal_scale - horizontal_fraction) +
		pixels[(size_t)top * stride + right] * horizontal_fraction;
	unsigned bottom_value =
		pixels[(size_t)bottom * stride + left] *
			(horizontal_scale - horizontal_fraction) +
		pixels[(size_t)bottom * stride + right] * horizontal_fraction;
	unsigned denominator = horizontal_scale * vertical_scale;
	return (top_value * (vertical_scale - vertical_fraction) +
		bottom_value * vertical_fraction + denominator / JPEG_PAIR) /
	       denominator;
}
static uint8_t jpeg_clamp(int value)
{
	return (uint8_t)(value < 0		     ? 0 :
			 value > JPEG_SAMPLE_MAXIMUM ? JPEG_SAMPLE_MAXIMUM :
						       value);
}
static int jpeg_fixed_round(int value)
{
	value += JPEG_FIXED_HALF;
	return value >= 0 ? value / (1 << JPEG_WORD_BITS) :
			    -((-value + (1 << JPEG_WORD_BITS) - 1) /
			      (1 << JPEG_WORD_BITS));
}
static MUST_CHECK result_status jpeg_rgb(struct jpeg_decoder *decoder,
					 struct image_rgb *image_out)
{
	for (unsigned index = 0; index < decoder->component_count; ++index) {
		const struct jpeg_component *component =
			&decoder->components[index];
		if (!component->decoded)
			return JPEG_CORRUPT;
		const uint32_t blocks_wide = component->stride / JPEG_BLOCK,
			       blocks_high = component->rows / JPEG_BLOCK;
		for (uint32_t block_y = 0; block_y < blocks_high; ++block_y)
			for (uint32_t block_x = 0; block_x < blocks_wide;
			     ++block_x)
				jpeg_idct_block(
					component,
					component->coefficients +
						((size_t)block_y * blocks_wide +
						 block_x) *
							JPEG_COEFFICIENTS,
					component->pixels +
						(size_t)block_y * JPEG_BLOCK *
							component->stride +
						(size_t)block_x * JPEG_BLOCK);
	}
	uint8_t *pixels = malloc((size_t)decoder->width * decoder->height *
				 JPEG_COLOR_CHANNELS);
	if (pixels == NULL)
		return STATUS_OUT_OF_MEMORY;
	bool rgb = decoder->adobe_transform == JPEG_COLOR_RGB ||
		   (decoder->adobe_transform == JPEG_COLOR_UNSPECIFIED &&
		    decoder->component_count == JPEG_COLOR_CHANNELS &&
		    decoder->components[0].identifier == 'R' &&
		    decoder->components[1].identifier == 'G' &&
		    decoder->components[JPEG_PAIR].identifier == 'B');
	for (uint32_t row = 0; row < decoder->height; ++row)
		for (uint32_t column = 0; column < decoder->width; ++column) {
			uint8_t *output =
				pixels +
				((size_t)row * decoder->width + column) *
					JPEG_COLOR_CHANNELS;
			int first = (int)jpeg_sample(decoder, 0, column, row);
			if (decoder->component_count == 1) {
				output[0] = output[1] = output[JPEG_PAIR] =
					(uint8_t)first;
				continue;
			}
			int second = (int)jpeg_sample(decoder, 1, column, row);
			int third = (int)jpeg_sample(decoder, JPEG_PAIR, column,
						     row);
			/* Four components are Adobe's inverted CMYK, with or
			 * without its marker, as Pillow reads them */
			if (decoder->component_count == JPEG_COMPONENTS &&
			    decoder->adobe_transform != JPEG_ADOBE_YCCK) {
				int black = (int)jpeg_sample(
					decoder, JPEG_COLOR_CHANNELS, column,
					row);
				output[0] = (uint8_t)((first * black +
						       JPEG_SAMPLE_CENTER) /
						      JPEG_SAMPLE_MAXIMUM);
				output[1] = (uint8_t)((second * black +
						       JPEG_SAMPLE_CENTER) /
						      JPEG_SAMPLE_MAXIMUM);
				output[JPEG_PAIR] =
					(uint8_t)((third * black +
						   JPEG_SAMPLE_CENTER) /
						  JPEG_SAMPLE_MAXIMUM);
				continue;
			}
			if (!rgb) {
				second -= JPEG_SAMPLE_CENTER;
				third -= JPEG_SAMPLE_CENTER;
				output[0] = jpeg_clamp(
					first +
					jpeg_fixed_round(JPEG_RED_CR * third));
				output[1] = jpeg_clamp(
					first +
					jpeg_fixed_round(
						-JPEG_GREEN_CB * second -
						JPEG_GREEN_CR * third));
				output[JPEG_PAIR] = jpeg_clamp(
					first + jpeg_fixed_round(JPEG_BLUE_CB *
								 second));
			} else {
				output[0] = (uint8_t)first;
				output[1] = (uint8_t)second;
				output[JPEG_PAIR] = (uint8_t)third;
			}
			if (decoder->component_count == JPEG_COMPONENTS) {
				unsigned black = jpeg_sample(
					decoder, JPEG_COLOR_CHANNELS, column,
					row);
				for (unsigned channel = 0;
				     channel < JPEG_COLOR_CHANNELS; ++channel)
					output[channel] =
						(uint8_t)(((unsigned)(JPEG_SAMPLE_MAXIMUM -
								      output[channel]) *
								   black +
							   JPEG_SAMPLE_CENTER) /
							  JPEG_SAMPLE_MAXIMUM);
			}
		}
	*image_out = (struct image_rgb){ .pixels = pixels,
					 .width = decoder->width,
					 .height = decoder->height };
	return STATUS_OK;
}
static bool jpeg_frame_marker(unsigned marker)
{
	return marker >= JPEG_SOF_BASELINE && marker <= JPEG_SOF_LAST &&
	       marker != JPEG_DHT && marker != JPEG_JPG && marker != JPEG_DAC;
}
/* The first frame or arithmetic-conditioning marker before any scan, and its segment's position; 0 if none */
static unsigned jpeg_first_frame(const uint8_t *bytes, size_t byte_count,
				 size_t *position_out)
{
	size_t position = JPEG_PAIR;
	while (bytes != NULL &&
	       position + JPEG_PAIR + JPEG_FRAME_FIXED_BYTES < byte_count) {
		if (bytes[position] != JPEG_MARKER_PREFIX ||
		    bytes[position + 1u] == JPEG_MARKER_PREFIX) {
			++position;
			continue;
		}
		const unsigned marker = bytes[position + 1u];
		if (marker == JPEG_DAC || jpeg_frame_marker(marker)) {
			*position_out = position + JPEG_PAIR +
					JPEG_SEGMENT_LENGTH_BYTES;
			return marker;
		}
		if (marker == JPEG_SOS || marker == JPEG_EOI)
			break;
		const bool standalone = marker == 0 || marker == JPEG_TEM ||
					marker == JPEG_SOI ||
					(marker >= JPEG_RESTART_FIRST &&
					 marker <= JPEG_RESTART_LAST);
		position += JPEG_PAIR +
			    (standalone ?
				     0 :
				     jpeg_u16(bytes + position + JPEG_PAIR));
	}
	return 0;
}
/* The scans a JPEG holds, its markers walked as decode walks them (entropy bytes, fill and restarts skipped), counted
 * up to one past IMAGE_MAX_JPEG_SCANS */
static unsigned jpeg_scan_count(const uint8_t *bytes, size_t byte_count)
{
	unsigned scans = 0;
	size_t position = JPEG_PAIR;
	while (bytes != NULL && position + 1u < byte_count &&
	       scans <= IMAGE_MAX_JPEG_SCANS) {
		if (bytes[position] != JPEG_MARKER_PREFIX) {
			const uint8_t *next = memchr(bytes + position,
						     JPEG_MARKER_PREFIX,
						     byte_count - position);
			position = next == NULL ? byte_count :
						  (size_t)(next - bytes);
			continue;
		}
		const unsigned marker = bytes[position + 1u];
		if (marker == JPEG_MARKER_PREFIX) {
			++position;
			continue;
		}
		position += JPEG_PAIR;
		if (marker == 0 || marker == JPEG_TEM ||
		    (marker >= JPEG_RESTART_FIRST &&
		     marker <= JPEG_RESTART_LAST))
			continue;
		if (marker == JPEG_EOI || marker == JPEG_SOI ||
		    byte_count - position < JPEG_SEGMENT_LENGTH_BYTES)
			break;
		const unsigned length = jpeg_u16(bytes + position);
		if (length < JPEG_SEGMENT_LENGTH_BYTES ||
		    length > byte_count - position)
			break;
		position += length;
		scans += marker == JPEG_SOS ? 1u : 0u;
	}
	return scans;
}
bool image_jpeg_over_scans(const uint8_t *bytes, size_t byte_count)
{
	return jpeg_scan_count(bytes, byte_count) > IMAGE_MAX_JPEG_SCANS;
}
bool image_jpeg_dimensions(const uint8_t *bytes, size_t byte_count,
			   uint32_t *width_out, uint32_t *height_out)
{
	size_t position = 0;
	if (!jpeg_frame_marker(jpeg_first_frame(bytes, byte_count, &position)))
		return false;
	*height_out = jpeg_u16(bytes + position + 1u);
	*width_out = jpeg_u16(bytes + position + JPEG_COLOR_CHANNELS);
	return true;
}
const char *image_jpeg_unsupported(const uint8_t *bytes, size_t byte_count)
{
	/* The frame names the coding; a sequential or progressive Huffman frame is refused only for its precision */
	size_t position = 0;
	const unsigned marker = jpeg_first_frame(bytes, byte_count, &position);
	const bool frame = jpeg_frame_marker(marker);
	if (marker == JPEG_DAC ||
	    (frame && marker >= JPEG_SOF_ARITHMETIC_FIRST))
		return "unsupported JPEG: arithmetic coding";
	if (frame &&
	    (marker & JPEG_LOSSLESS_LOW_BITS) == JPEG_LOSSLESS_LOW_BITS)
		return "unsupported JPEG: lossless";
	if (marker >= JPEG_SOF_HIERARCHICAL_FIRST &&
	    marker <= JPEG_SOF_HIERARCHICAL_LAST)
		return "unsupported JPEG: hierarchical";
	if (frame && bytes[position] != JPEG_PRECISION)
		return "unsupported JPEG: sample precision other than 8 bits";
	if (image_jpeg_over_scans(bytes, byte_count))
		return "a JPEG of more than 256 scans (IMAGE_MAX_JPEG_SCANS)";
	return "unsupported JPEG profile";
}
MUST_CHECK result_status image_jpeg_decode(const uint8_t *bytes,
					   size_t byte_count,
					   struct image_rgb *image_out)
{
	if (bytes == NULL || image_out == NULL || byte_count < JPEG_PAIR ||
	    byte_count > IMAGE_MAX_BYTES || bytes[0] != JPEG_MARKER_PREFIX ||
	    bytes[1] != JPEG_SOI)
		return JPEG_CORRUPT;
	/* Each scan walks its components' blocks: their number bounds the work before any is decoded */
	if (image_jpeg_over_scans(bytes, byte_count))
		return STATUS_UNSUPPORTED;
	struct jpeg_decoder decoder = { .data = bytes,
					.bytes = byte_count,
					.position = JPEG_PAIR,
					.adobe_transform =
						JPEG_COLOR_UNSPECIFIED };
	result_status status = JPEG_CORRUPT;
	bool scanned = false, failed = false;
	while (!failed && decoder.position + 1u < byte_count) {
		/* Stray bytes and fill before a marker are skipped, as libjpeg does */
		if (bytes[decoder.position] != JPEG_MARKER_PREFIX ||
		    bytes[decoder.position + 1u] == JPEG_MARKER_PREFIX) {
			++decoder.position;
			continue;
		}
		const unsigned marker = bytes[decoder.position + 1u];
		decoder.position += JPEG_PAIR;
		if (marker == 0 || marker == JPEG_TEM ||
		    (marker >= JPEG_RESTART_FIRST &&
		     marker <= JPEG_RESTART_LAST))
			continue;
		if (marker == JPEG_EOI || marker == JPEG_SOI)
			break;
		/* An unsupported coding is named whole or cut short */
		if ((jpeg_frame_marker(marker) || marker == JPEG_DAC) &&
		    marker != JPEG_SOF_BASELINE &&
		    marker != JPEG_SOF_EXTENDED &&
		    marker != JPEG_SOF_PROGRESSIVE) {
			status = STATUS_UNSUPPORTED;
			failed = true;
			break;
		}
		if (byte_count - decoder.position < JPEG_SEGMENT_LENGTH_BYTES) {
			failed = true;
			break;
		}
		unsigned length = jpeg_u16(bytes + decoder.position);
		if (length < JPEG_SEGMENT_LENGTH_BYTES ||
		    length > byte_count - decoder.position) {
			failed = true;
			break;
		}
		const uint8_t *segment =
			bytes + decoder.position + JPEG_SEGMENT_LENGTH_BYTES;
		size_t payload = length - JPEG_SEGMENT_LENGTH_BYTES;
		decoder.position += length;
		if (marker == JPEG_DQT || marker == JPEG_DHT) {
			failed = !jpeg_tables(&decoder, marker, segment,
					      payload);
		} else if (marker == JPEG_SOF_BASELINE ||
			   marker == JPEG_SOF_EXTENDED ||
			   marker == JPEG_SOF_PROGRESSIVE) {
			status = jpeg_frame(&decoder, marker, segment, payload);
			failed = status != STATUS_OK;
			status = failed ? status : JPEG_CORRUPT;
		} else if (marker == JPEG_DRI) {
			failed = payload != JPEG_PAIR;
			decoder.restart_interval = failed ? 0 :
							    jpeg_u16(segment);
		} else if (marker == JPEG_APP14) {
			if (payload >= JPEG_ADOBE_BYTES &&
			    memcmp(segment, "Adobe", sizeof("Adobe") - 1u) == 0)
				decoder.adobe_transform =
					segment[JPEG_ADOBE_TRANSFORM_INDEX];
		} else if (marker == JPEG_SOS) {
			failed = !jpeg_scan(&decoder, segment, payload);
			scanned = !failed;
		}
	}
	/* The image ends at EOI or with the input: a frame whose every component was scanned is decoded */
	if (!failed && scanned && decoder.component_count != 0)
		status = jpeg_rgb(&decoder, image_out);
	for (unsigned index = 0; index < JPEG_COMPONENTS; ++index) {
		free(decoder.components[index].pixels);
		free(decoder.components[index].coefficients);
	}
	return decoder.allocation_failed ? STATUS_OUT_OF_MEMORY : status;
}
