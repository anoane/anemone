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

static uint64_t exl3_matrix_bytes(uint32_t inputs, uint32_t outputs,
				  uint32_t bits_x2)
{
	return exl3_code_bytes(inputs, outputs, bits_x2) +
	       ((uint64_t)inputs + outputs) * EXL3_HALF_BYTES;
}

result_status exl3_matrix_slice_prepare(const struct exl3_matrix_slice *slice,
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
	    !exl3_width_supported(slice->bits_per_weight)) {
		return STATUS_INVALID_ARGUMENT;
	}
	const uint32_t bits_x2 = exl3_bits_x2(slice->bits_per_weight);
	const struct exl3_slice_sizes sizes = {
		.source_bytes = exl3_matrix_bytes(slice->input_size,
						  slice->output_size, bits_x2),
		.packed_bytes = exl3_matrix_bytes(slice->input_count,
						  slice->output_count, bits_x2)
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

/* The slice's tiles of the source's trellis, a row of tiles at a time */
static void trellis_copy(const struct exl3_matrix_slice *slice,
			 uint32_t bits_x2, const unsigned char *source,
			 unsigned char *destination)
{
	const uint64_t source_row_bytes =
		exl3_code_bytes(EXL3_TILE, slice->output_size, bits_x2);
	const uint64_t copied_row_bytes =
		exl3_code_bytes(EXL3_TILE, slice->output_count, bits_x2);
	const uint64_t first_code_byte =
		(uint64_t)(slice->input_begin / EXL3_TILE) * source_row_bytes +
		exl3_code_bytes(EXL3_TILE, slice->output_begin, bits_x2);
	const uint32_t code_rows = slice->input_count / EXL3_TILE;
	for (uint32_t row = 0; row < code_rows; row++)
		memcpy(destination + (uint64_t)row * copied_row_bytes,
		       source + first_code_byte +
			       (uint64_t)row * source_row_bytes,
		       (size_t)copied_row_bytes);
}

result_status exl3_matrix_slice_copy(const struct exl3_matrix_slice *slice,
				     const void *source, size_t source_bytes,
				     void *destination,
				     size_t destination_bytes)
{
	if (slice == NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	/* Snapshot metadata before touching a destination that may contain it. */
	const struct exl3_matrix_slice description = *slice;
	slice = &description;
	struct exl3_slice_sizes sizes;
	if (source == NULL || destination == NULL ||
	    exl3_matrix_slice_prepare(slice, &sizes) != STATUS_OK ||
	    sizes.source_bytes > source_bytes ||
	    sizes.packed_bytes > destination_bytes) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (!spans_apart(source, source_bytes, destination, destination_bytes))
		return STATUS_INVALID_ARGUMENT;
	const unsigned char *const source_values = source;
	unsigned char *const destination_values = destination;
	const uint32_t bits_x2 = exl3_bits_x2(slice->bits_per_weight);
	trellis_copy(slice, bits_x2, source_values, destination_values);
	const uint64_t source_codes =
		exl3_code_bytes(slice->input_size, slice->output_size, bits_x2);
	const uint64_t destination_codes = exl3_code_bytes(
		slice->input_count, slice->output_count, bits_x2);
	const size_t input_scale_bytes =
		(size_t)slice->input_count * EXL3_HALF_BYTES;
	const size_t output_scale_bytes =
		(size_t)slice->output_count * EXL3_HALF_BYTES;
	memcpy(destination_values + destination_codes,
	       source_values + source_codes +
		       (uint64_t)slice->input_begin * EXL3_HALF_BYTES,
	       input_scale_bytes);
	memcpy(destination_values + destination_codes + input_scale_bytes,
	       source_values + source_codes +
		       ((uint64_t)slice->input_size + slice->output_begin) *
			       EXL3_HALF_BYTES,
	       output_scale_bytes);
	return STATUS_OK;
}

result_status exl3_codebook_slice_prepare(const struct exl3_matrix_slice *slice,
					  uint32_t codebook,
					  struct exl3_slice_sizes *sizes_out)
{
	struct exl3_slice_sizes sizes;
	if (sizes_out == NULL || codebook >= EXL3_CODEBOOKS ||
	    exl3_matrix_slice_prepare(slice, &sizes) != STATUS_OK ||
	    !exl3_codebook_width_supported(codebook, slice->bits_per_weight))
		return STATUS_INVALID_ARGUMENT;
	sizes.source_bytes +=
		exl3_row_scale_bytes(codebook, slice->output_size);
	sizes.packed_bytes +=
		exl3_row_scale_bytes(codebook, slice->output_count);
	*sizes_out = sizes;
	return STATUS_OK;
}

result_status exl3_codebook_slice_copy(const struct exl3_matrix_slice *slice,
				       uint32_t codebook, const void *source,
				       size_t source_bytes, void *destination,
				       size_t destination_bytes)
{
	if (slice == NULL)
		return STATUS_INVALID_ARGUMENT;
	const struct exl3_matrix_slice description = *slice;
	struct exl3_slice_sizes sizes;
	if (exl3_codebook_slice_prepare(&description, codebook, &sizes) !=
		    STATUS_OK ||
	    sizes.source_bytes > source_bytes ||
	    sizes.packed_bytes > destination_bytes)
		return STATUS_INVALID_ARGUMENT;
	const result_status status =
		exl3_matrix_slice_copy(&description, source, source_bytes,
				       destination, destination_bytes);
	const uint64_t row_scales =
		exl3_row_scale_bytes(codebook, description.output_count);
	if (status != STATUS_OK || row_scales == 0)
		return status;
	/* the row scales follow svh in both: the source's whole, the slice's outputs */
	const uint32_t bits_x2 = exl3_bits_x2(description.bits_per_weight);
	memcpy((unsigned char *)destination +
		       exl3_matrix_bytes(description.input_count,
					 description.output_count, bits_x2),
	       (const unsigned char *)source +
		       exl3_matrix_bytes(description.input_size,
					 description.output_size, bits_x2) +
		       exl3_row_scale_bytes(codebook, description.output_begin),
	       (size_t)row_scales);
	return STATUS_OK;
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

result_status
exl3_placed_slice_copy(const struct exl3_matrix_slice *slice, uint32_t codebook,
		       enum exl3_input_scales place, const void *input_scales,
		       const void *source, size_t source_bytes,
		       void *destination, size_t destination_bytes)
{
	if (slice == NULL)
		return STATUS_INVALID_ARGUMENT;
	const struct exl3_matrix_slice description = *slice;
	if (place == EXL3_INPUT_SCALES_IN_PLACE)
		return exl3_codebook_slice_copy(&description, codebook, source,
						source_bytes, destination,
						destination_bytes);
	struct exl3_slice_sizes sizes;
	if ((input_scales == NULL && place != EXL3_INPUT_SCALES_LAST) ||
	    source == NULL || destination == NULL ||
	    exl3_placed_slice_prepare(&description, codebook, place, &sizes) !=
		    STATUS_OK ||
	    sizes.source_bytes > source_bytes ||
	    sizes.packed_bytes > destination_bytes ||
	    !spans_apart(source, source_bytes, destination, destination_bytes))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t bits_x2 = exl3_bits_x2(description.bits_per_weight);
	const unsigned char *const vectors =
		(const unsigned char *)source +
		exl3_code_bytes(description.input_size, description.output_size,
				bits_x2);
	const unsigned char *const suh =
		vectors + (uint64_t)description.input_begin * EXL3_HALF_BYTES;
	const size_t suh_bytes =
		(size_t)description.input_count * EXL3_HALF_BYTES;
	if (input_scales != NULL && memcmp(suh, input_scales, suh_bytes) != 0)
		return STATUS_UNSUPPORTED;
	trellis_copy(&description, bits_x2, source, destination);
	unsigned char *next = (unsigned char *)destination +
			      exl3_code_bytes(description.input_count,
					      description.output_count,
					      bits_x2);
	const size_t row_scales = (size_t)exl3_row_scale_bytes(
		codebook, description.output_count);
	memcpy(next,
	       (const unsigned char *)source +
		       exl3_matrix_bytes(description.input_size,
					 description.output_size, bits_x2) +
		       exl3_row_scale_bytes(codebook, description.output_begin),
	       row_scales);
	next += row_scales;
	const size_t svh_bytes =
		(size_t)description.output_count * EXL3_HALF_BYTES;
	memcpy(next,
	       vectors + ((uint64_t)description.input_size +
			  description.output_begin) *
				 EXL3_HALF_BYTES,
	       svh_bytes);
	if (place == EXL3_INPUT_SCALES_LAST)
		memcpy(next + svh_bytes, suh, suh_bytes);
	return STATUS_OK;
}

MUST_CHECK result_status exl3_stored_byte_count(
	const struct matrix_shape_record *shape, uint64_t *byte_count_out)
{
	if (shape == NULL || byte_count_out == NULL ||
	    shape->reserved_must_be_zero != 0 || shape->input_size == 0 ||
	    shape->output_size == 0 ||
	    shape->input_size % EXL3_TRANSFORM != 0 ||
	    shape->output_size % EXL3_TRANSFORM != 0 ||
	    exl3_bits_x2(shape->bits_per_weight) == 0) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (!exl3_width_supported(shape->bits_per_weight)) {
		return STATUS_UNSUPPORTED;
	}
	/* Divide before multiplying: even the largest uint32 shapes cannot overflow. */
	const uint64_t codes =
		exl3_code_bytes(shape->input_size, shape->output_size,
				exl3_bits_x2(shape->bits_per_weight));
	const uint64_t vectors =
		((uint64_t)shape->input_size + shape->output_size) *
		EXL3_HALF_BYTES;
	if (codes > UINT64_MAX - vectors) {
		return STATUS_INVALID_ARGUMENT;
	}
	*byte_count_out = codes + vectors;
	return STATUS_OK;
}

MUST_CHECK result_status exl3_a4nx_stored_byte_count(
	const struct matrix_shape_record *shape, uint64_t *byte_count_out)
{
	/* mul1's rules first (a shape it refuses is invalid at any width: a pack's corrupt record), then the width */
	uint64_t byte_count = 0;
	const result_status status =
		byte_count_out == NULL ?
			STATUS_INVALID_ARGUMENT :
			exl3_stored_byte_count(shape, &byte_count);
	if (status != STATUS_OK)
		return status;
	if (!exl3_codebook_width_supported(EXL3_CODEBOOK_A4NX,
					   shape->bits_per_weight))
		return STATUS_UNSUPPORTED;
	*byte_count_out = byte_count;
	return STATUS_OK;
}

MUST_CHECK result_status exl3_fitq_stored_byte_count(
	const struct matrix_shape_record *shape, uint64_t *byte_count_out)
{
	uint64_t byte_count = 0;
	const result_status status =
		byte_count_out == NULL ?
			STATUS_INVALID_ARGUMENT :
			exl3_stored_byte_count(shape, &byte_count);
	if (status != STATUS_OK)
		return status;
	if (!exl3_codebook_width_supported(EXL3_CODEBOOK_FITQ,
					   shape->bits_per_weight))
		return STATUS_UNSUPPORTED;
	*byte_count_out = byte_count + exl3_row_scale_bytes(EXL3_CODEBOOK_FITQ,
							    shape->output_size);
	return STATUS_OK;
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
			      uint32_t bits_x2)
{
	const uint64_t code = exl3_code_bytes(inputs, outputs, bits_x2);
	return order.suh_last == 0u ?
		       code :
		       code + outputs * EXL3_HALF_BYTES +
			       exl3_row_scale_bytes(codebook, outputs);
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
