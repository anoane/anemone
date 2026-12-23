/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * expert_scales.c: the launches of kernel_expert_scales.cu. Contract: expert_scales.h.
 */
#include "expert_scales.h"

#include <inttypes.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/library/prepare_checks.h"

#define BITS_PER_BYTE 8u
#define SCALE_WORDS_MULTIPLE 8u /* a tile's load of codes */

static const char *const kernel_names[EXPERT_SCALES_LAUNCHES] = {
	[EXPERT_SCALES_MEASURE] = KERNEL_EXPERT_SCALES_MEASURE,
	[EXPERT_SCALES_PACK] = KERNEL_EXPERT_SCALES_PACK,
	[EXPERT_SCALES_CHECK] = KERNEL_EXPERT_SCALES_CHECK
};

result_status
expert_scales_kernels_prepare(const struct backend_operations *backend,
			      struct device_card *card,
			      struct expert_scales_kernels *kernels_out)
{
	struct expert_scales_kernels kernels;
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels_out == NULL) {
		LOG_ERROR("expert_scales_kernels_prepare: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	result_status status = STATUS_OK;
	for (uint32_t launch = 0;
	     launch < EXPERT_SCALES_LAUNCHES && status == STATUS_OK; launch++) {
		status = backend->kernel_prepare(
			card, KERNEL_FILE_EXPERT_SCALES, kernel_names[launch],
			EXPERT_SCALES_RECORD_BYTES, &kernels.of[launch]);
	}
	if (status == STATUS_OK) {
		*kernels_out = kernels;
	}
	return status;
}

result_status expert_scales_prepare(const struct expert_scales_record *record,
				    uint64_t arena_byte_count,
				    const struct expert_scales_kernels *kernels,
				    struct kernel_launch *launches_out)
{
	static const char what[] = "the packed expert scales";
	if (!prepare_arguments_are_given(what, record, kernels, launches_out) ||
	    !prepare_reserved_is_zero(what, record->reserved_zero)) {
		return STATUS_INVALID_ARGUMENT;
	}
	for (uint32_t launch = 0; launch < EXPERT_SCALES_LAUNCHES; launch++) {
		if (!prepare_kernel_is_prepared(what, kernels->of[launch],
						kernel_names[launch])) {
			return STATUS_INVALID_ARGUMENT;
		}
	}
	const uint64_t scale_bytes =
		(uint64_t)record->scale_words * sizeof(uint32_t);
	if (record->form != EXPERT_SCALE_NIBBLES || record->matrix_count == 0 ||
	    record->scale_words == 0 ||
	    record->scale_words % SCALE_WORDS_MULTIPLE != 0 ||
	    record->weight_bytes == 0 ||
	    record->weight_bytes % EXPERT_SCALES_PIECE_BYTES != 0 ||
	    record->weight_bytes > arena_byte_count ||
	    record->matrix_count >
		    arena_byte_count / (record->weight_bytes + scale_bytes)) {
		LOG_ERROR("%s: %" PRIu32 " matrices of %" PRIu64
			  " bytes of weights and %" PRIu32
			  " words of codes in form %" PRIu32
			  " are none the kernels take",
			  what, record->matrix_count, record->weight_bytes,
			  record->scale_words, record->form);
		return STATUS_INVALID_ARGUMENT;
	}
	const struct linear_range
		full = { record->full_offset,
			 record->matrix_count *
				 (record->weight_bytes + scale_bytes) },
		packed = { record->packed_offset,
			   record->matrix_count *
				   (record->weight_bytes +
				    (scale_bytes >> record->form)) },
		results = { record->result_offset,
			    (uint64_t)record->matrix_count *
				    EXPERT_SCALES_RESULT_BYTES };
	const struct checked_range ranges[] = {
		{ "the full matrices", &full, full.byte_count, false },
		{ "the packed matrices", &packed, packed.byte_count, false },
		{ "the results", &results, results.byte_count, false }
	};
	if (!prepare_ranges_are_valid(
		    what, ranges,
		    (uint32_t)(sizeof(ranges) / sizeof(ranges[0])),
		    arena_byte_count)) {
		return STATUS_INVALID_ARGUMENT;
	}
	for (uint32_t launch = 0; launch < EXPERT_SCALES_LAUNCHES; launch++) {
		const bool is_measure = launch == EXPERT_SCALES_MEASURE;
		prepare_launch_fill(&launches_out[launch], kernels->of[launch],
				    is_measure ? record->matrix_count :
						 EXPERT_SCALES_BLOCKS,
				    is_measure ? 1u : record->matrix_count,
				    EXPERT_SCALES_THREADS, 0, record,
				    sizeof(*record));
	}
	return STATUS_OK;
}

void expert_scales_unpack(const unsigned char *packed, uint32_t scale_words,
			  uint64_t entry, unsigned char *codes_out)
{
	const uint32_t form = EXPERT_SCALE_FORM_OF(entry), groups = 1u << form,
		       code_bits = BITS_PER_BYTE >> form;
	const uint32_t base_word = form == EXPERT_SCALE_BYTES ?
					   0u :
					   EXPERT_SCALE_ENTRY_BASE(entry) *
						   EXPERT_SCALE_EVERY_BYTE;
	const uint32_t code_mask =
		((1u << code_bits) - 1u) * EXPERT_SCALE_EVERY_BYTE;
	for (uint32_t word = 0; word < scale_words; word++) {
		uint32_t stored;
		memcpy(&stored, packed + (word >> form) * sizeof(stored),
		       sizeof(stored));
		const uint32_t codes =
			((stored >> (word % groups * code_bits)) & code_mask) +
			base_word;
		memcpy(codes_out + (size_t)word * sizeof(codes), &codes,
		       sizeof(codes));
	}
}
