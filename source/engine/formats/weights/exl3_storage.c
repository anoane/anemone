/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_storage.c: the EXL3 stored layout: a matrix's slices and its stored byte count.
 */
#include "exl3_storage.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "common/status.h"
#include "weight_format_seam.h"

/* A matrix's bytes in its source: tiles, suh, svh, row scales */
static uint64_t matrix_bytes(uint64_t inputs, uint64_t outputs,
			     uint32_t codebook, uint32_t stored_width)
{
	return exl3_tiles_bytes(inputs, outputs,
				exl3_tile_words(codebook, stored_width)) +
	       (inputs + outputs) * EXL3_HALF_BYTES +
	       exl3_row_scale_bytes(codebook, outputs);
}

result_status exl3_matrix_slice_prepare(const struct exl3_matrix_slice *slice,
					struct exl3_slice_sizes *sizes_out)
{
	return exl3_codebook_slice_prepare(slice, EXL3_CODEBOOK_MUL1,
					   sizes_out);
}

result_status exl3_codebook_slice_prepare(const struct exl3_matrix_slice *slice,
					  uint32_t codebook,
					  struct exl3_slice_sizes *sizes_out)
{
	if (slice == NULL || sizes_out == NULL || slice->reserved_zero != 0 ||
	    slice->input_count == 0 || slice->output_count == 0 ||
	    slice->input_size % EXL3_TRANSFORM != 0 ||
	    slice->output_size % EXL3_TRANSFORM != 0 ||
	    slice->input_begin % EXL3_TRANSFORM != 0 ||
	    slice->input_count % EXL3_TRANSFORM != 0 ||
	    slice->output_begin % EXL3_TRANSFORM != 0 ||
	    slice->output_count % EXL3_TRANSFORM != 0 ||
	    slice->input_begin > slice->input_size ||
	    slice->input_count > slice->input_size - slice->input_begin ||
	    slice->output_begin > slice->output_size ||
	    slice->output_count > slice->output_size - slice->output_begin ||
	    !exl3_codebook_width_supported(codebook, slice->bits_per_weight)) {
		return STATUS_INVALID_ARGUMENT;
	}
	const struct exl3_slice_sizes sizes = {
		.source_bytes = matrix_bytes(slice->input_size,
					     slice->output_size, codebook,
					     slice->bits_per_weight),
		.packed_bytes = matrix_bytes(slice->input_count,
					     slice->output_count, codebook,
					     slice->bits_per_weight)
	};
	*sizes_out = sizes;
	return STATUS_OK;
}

/* Two spans that end inside the address space and share no byte */
static bool spans_apart(const void *source, size_t source_bytes,
			const void *destination, size_t destination_bytes)
{
	const uintptr_t source_address = (uintptr_t)source;
	const uintptr_t destination_address = (uintptr_t)destination;
	return source_bytes <= UINTPTR_MAX - source_address &&
	       destination_bytes <= UINTPTR_MAX - destination_address &&
	       (source_address >= destination_address + destination_bytes ||
		destination_address >= source_address + source_bytes);
}

/* The slice's tiles of the source's, a row of tiles at a time; FITQ2's, whose cells of 128 x 128 lie by rows of
 * outputs, a row of cells */
static void tiles_copy(const struct exl3_matrix_slice *slice, uint32_t codebook,
		       uint32_t tile_words, const unsigned char *source,
		       unsigned char *destination)
{
	if (codebook == EXL3_CODEBOOK_FITQ2) {
		const uint64_t source_row = exl3_tiles_bytes(slice->input_size,
							     EXL3_TRANSFORM,
							     tile_words),
			       copied_row = exl3_tiles_bytes(slice->input_count,
							     EXL3_TRANSFORM,
							     tile_words),
			       first = exl3_tiles_bytes(slice->input_begin,
							EXL3_TRANSFORM,
							tile_words);
		for (uint32_t row = 0;
		     row < slice->output_count / EXL3_TRANSFORM; row++)
			memcpy(destination + row * copied_row,
			       source + first +
				       (slice->output_begin / EXL3_TRANSFORM +
					row) * source_row,
			       (size_t)copied_row);
		return;
	}
	const uint64_t source_row_bytes =
		exl3_tiles_bytes(EXL3_TILE, slice->output_size, tile_words);
	const uint64_t copied_row_bytes =
		exl3_tiles_bytes(EXL3_TILE, slice->output_count, tile_words);
	const uint64_t first_byte =
		(uint64_t)(slice->input_begin / EXL3_TILE) * source_row_bytes +
		exl3_tiles_bytes(EXL3_TILE, slice->output_begin, tile_words);
	const uint32_t rows = slice->input_count / EXL3_TILE;
	for (uint32_t row = 0; row < rows; row++)
		memcpy(destination + (uint64_t)row * copied_row_bytes,
		       source + first_byte + (uint64_t)row * source_row_bytes,
		       (size_t)copied_row_bytes);
}

result_status exl3_matrix_slice_copy(const struct exl3_matrix_slice *slice,
				     const void *source, size_t source_bytes,
				     void *destination,
				     size_t destination_bytes)
{
	return exl3_codebook_slice_copy(slice, EXL3_CODEBOOK_MUL1, source,
					source_bytes, destination,
					destination_bytes);
}

result_status exl3_codebook_slice_copy(const struct exl3_matrix_slice *slice,
				       uint32_t codebook, const void *source,
				       size_t source_bytes, void *destination,
				       size_t destination_bytes)
{
	return exl3_placed_slice_copy(slice, codebook,
				      EXL3_INPUT_SCALES_IN_PLACE, NULL, source,
				      source_bytes, destination,
				      destination_bytes);
}

result_status exl3_placed_slice_prepare(const struct exl3_matrix_slice *slice,
					uint32_t codebook,
					enum exl3_input_scales place,
					struct exl3_slice_sizes *sizes_out)
{
	struct exl3_slice_sizes sizes;
	const result_status status =
		sizes_out == NULL || place >= EXL3_INPUT_SCALES_PLACES ?
			STATUS_INVALID_ARGUMENT :
			exl3_codebook_slice_prepare(slice, codebook, &sizes);
	if (status != STATUS_OK)
		return status;
	if (place == EXL3_INPUT_SCALES_LEFT_OUT)
		sizes.packed_bytes -=
			(uint64_t)slice->input_count * EXL3_HALF_BYTES;
	*sizes_out = sizes;
	return STATUS_OK;
}

/* A part of the source behind the parts copied before it */
static unsigned char *part_copy(unsigned char *next, const unsigned char *part,
				uint64_t bytes)
{
	memcpy(next, part, (size_t)bytes);
	return next + bytes;
}

result_status
exl3_placed_slice_copy(const struct exl3_matrix_slice *slice, uint32_t codebook,
		       enum exl3_input_scales place, const void *input_scales,
		       const void *source, size_t source_bytes,
		       void *destination, size_t destination_bytes)
{
	if (slice == NULL)
		return STATUS_INVALID_ARGUMENT;
	/* Snapshot metadata before touching a destination that may contain it. */
	const struct exl3_matrix_slice description = *slice;
	const bool in_place = place == EXL3_INPUT_SCALES_IN_PLACE &&
			      codebook != EXL3_CODEBOOK_FITQ2;
	struct exl3_slice_sizes sizes;
	if ((input_scales == NULL && place == EXL3_INPUT_SCALES_LEFT_OUT) ||
	    source == NULL || destination == NULL ||
	    exl3_placed_slice_prepare(&description, codebook, place, &sizes) !=
		    STATUS_OK ||
	    sizes.source_bytes > source_bytes ||
	    sizes.packed_bytes > destination_bytes ||
	    !spans_apart(source, source_bytes, destination, destination_bytes))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t tile_words =
		exl3_tile_words(codebook, description.bits_per_weight);
	/* the source's vectors: suh, svh, row scales; FITQ2's in a card's order: row scales, svh, suh */
	const uint64_t
		suh_at =
			exl3_stored_suh_offset(codebook, description.input_size,
					       description.output_size,
					       description.bits_per_weight),
		row_scales_at =
			codebook == EXL3_CODEBOOK_FITQ2 ?
				exl3_tiles_bytes(description.input_size,
						 description.output_size,
						 tile_words) :
				suh_at + ((uint64_t)description.input_size +
					  description.output_size) *
						 EXL3_HALF_BYTES,
		svh_at = codebook == EXL3_CODEBOOK_FITQ2 ?
				 row_scales_at +
					 exl3_row_scale_bytes(
						 codebook,
						 description.output_size) :
				 suh_at + (uint64_t)description.input_size *
						  EXL3_HALF_BYTES;
	const unsigned char *const bytes = source;
	const unsigned char *const suh =
		bytes + suh_at +
		(uint64_t)description.input_begin * EXL3_HALF_BYTES;
	const unsigned char *const svh =
		bytes + svh_at +
		(uint64_t)description.output_begin * EXL3_HALF_BYTES;
	const unsigned char *const row_scales =
		bytes + row_scales_at +
		exl3_row_scale_bytes(codebook, description.output_begin);
	const uint64_t suh_bytes = (uint64_t)description.input_count *
				   EXL3_HALF_BYTES,
		       svh_bytes = (uint64_t)description.output_count *
				   EXL3_HALF_BYTES,
		       row_scale_bytes = exl3_row_scale_bytes(
			       codebook, description.output_count);
	if (!in_place && input_scales != NULL &&
	    memcmp(suh, input_scales, (size_t)suh_bytes) != 0)
		return STATUS_UNSUPPORTED;
	tiles_copy(&description, codebook, tile_words, source, destination);
	unsigned char *next = (unsigned char *)destination +
			      exl3_tiles_bytes(description.input_count,
					       description.output_count,
					       tile_words);
	if (in_place) {
		next = part_copy(next, suh, suh_bytes);
		next = part_copy(next, svh, svh_bytes);
		(void)part_copy(next, row_scales, row_scale_bytes);
		return STATUS_OK;
	}
	next = part_copy(next, row_scales, row_scale_bytes);
	next = part_copy(next, svh, svh_bytes);
	if (place != EXL3_INPUT_SCALES_LEFT_OUT)
		(void)part_copy(next, suh, suh_bytes);
	return STATUS_OK;
}

/* A codebook's matrix in a pack. A shape or a width the format does not define is STATUS_INVALID_ARGUMENT (a pack's
 * corrupt record), a width this build does not decode STATUS_UNSUPPORTED. */
MUST_CHECK static result_status
codebook_byte_count(const struct matrix_shape_record *shape, uint32_t codebook,
		    uint64_t *byte_count_out)
{
	if (shape == NULL || byte_count_out == NULL ||
	    shape->reserved_must_be_zero != 0 || shape->input_size == 0 ||
	    shape->output_size == 0 ||
	    shape->input_size % EXL3_TRANSFORM != 0 ||
	    shape->output_size % EXL3_TRANSFORM != 0 ||
	    exl3_tile_words(codebook, shape->bits_per_weight) == 0) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (!exl3_codebook_width_supported(codebook, shape->bits_per_weight)) {
		return STATUS_UNSUPPORTED;
	}
	/* The tiles are counted before they are multiplied: at a byte a weight the largest uint32 shape still fits. */
	const uint64_t tiles = exl3_tiles_bytes(
		shape->input_size, shape->output_size,
		exl3_tile_words(codebook, shape->bits_per_weight));
	const uint64_t vectors =
		((uint64_t)shape->input_size + shape->output_size) *
			EXL3_HALF_BYTES +
		exl3_row_scale_bytes(codebook, shape->output_size);
	if (tiles > UINT64_MAX - vectors) {
		return STATUS_INVALID_ARGUMENT;
	}
	*byte_count_out = tiles + vectors;
	return STATUS_OK;
}

result_status exl3_stored_byte_count(const struct matrix_shape_record *shape,
				     uint64_t *byte_count_out)
{
	return codebook_byte_count(shape, EXL3_CODEBOOK_MUL1, byte_count_out);
}

result_status
exl3_a4nx_stored_byte_count(const struct matrix_shape_record *shape,
			    uint64_t *byte_count_out)
{
	return codebook_byte_count(shape, EXL3_CODEBOOK_A4NX, byte_count_out);
}

result_status
exl3_fitq_stored_byte_count(const struct matrix_shape_record *shape,
			    uint64_t *byte_count_out)
{
	return codebook_byte_count(shape, EXL3_CODEBOOK_FITQ, byte_count_out);
}

result_status
exl3_fitq2_stored_byte_count(const struct matrix_shape_record *shape,
			     uint64_t *byte_count_out)
{
	return codebook_byte_count(shape, EXL3_CODEBOOK_FITQ2, byte_count_out);
}

uint32_t exl3_codebook_of_format(enum weight_format_code format)
{
	const struct weight_format_operations *const entry =
		weight_format_operations_of(format);
	return entry != NULL ? entry->codebook : (uint32_t)EXL3_CODEBOOKS;
}

bool exl3_format_is_trellis(enum weight_format_code format)
{
	return exl3_codebook_of_format(format) != EXL3_CODEBOOKS;
}

uint32_t exl3_rotation_of_format(enum weight_format_code format)
{
	const struct weight_format_operations *const entry =
		weight_format_operations_of(format);
	return entry != NULL ? entry->input_rotation : 0u;
}

uint64_t exl3_card_suh_offset(struct exl3_card_order order, uint32_t codebook,
			      uint64_t inputs, uint64_t outputs,
			      uint32_t stored_width)
{
	const uint64_t tiles = exl3_tiles_bytes(
		inputs, outputs, exl3_tile_words(codebook, stored_width));
	return order.suh_last == 0u ?
		       tiles :
		       tiles + outputs * EXL3_HALF_BYTES +
			       exl3_row_scale_bytes(codebook, outputs);
}

uint64_t exl3_stored_suh_offset(uint32_t codebook, uint64_t inputs,
				uint64_t outputs, uint32_t stored_width)
{
	return exl3_card_suh_offset(
		(struct exl3_card_order){
			.suh_last = codebook == EXL3_CODEBOOK_FITQ2 ? 1u : 0u },
		codebook, inputs, outputs, stored_width);
}

enum weight_format_code exl3_format_of_rotation(uint32_t codebook,
						uint32_t input_rotation)
{
	for (uint32_t code = 0;
	     codebook < EXL3_CODEBOOKS && code < WEIGHT_FORMAT_COUNT; code++) {
		const enum weight_format_code format =
			(enum weight_format_code)code;
		if (exl3_codebook_of_format(format) == codebook &&
		    exl3_rotation_of_format(format) == input_rotation)
			return format;
	}
	return WEIGHT_FORMAT_NONE;
}
