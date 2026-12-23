/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * expert_scales_card_test: kernel_expert_scales.cu on card 0 on matrices of an expert's size with a pattern for weights
 * and scale codes from the least and largest codes the official 1214 weights have. The packed bytes are those worked
 * out here from expert_scale_form.h, nothing else in the arena changes, and the results give each matrix's codes, its
 * base and 0 wrong; a matrix whose codes do not fit counts its words, and one byte changed behind the packing is
 * counted once.
 */
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/expert_scales.h"

#define VALUES (5120ull * 2304ull)
#define WEIGHT_BYTES (VALUES / 2u)
#define SCALE_BYTES (VALUES / EXPERT_SCALE_VALUES)
#define FULL_BYTES (WEIGHT_BYTES + SCALE_BYTES)
#define MATRICES 5u
#define UNFIT_MATRIX 3u
#define PACKED_AT (MATRICES * FULL_BYTES + GUARD_BYTES)
#define RESULTS_AT (PACKED_AT + MATRICES * FULL_BYTES + GUARD_BYTES)
#define ARENA_BYTES (RESULTS_AT + GUARD_BYTES)
#define GUARD_BYTES 4096u
#define GUARD 0x5Au
#define WAIT_LIMIT 10000000000ull
#define TIME_LIMIT_SECONDS 120u
#define UNFIT_CODE 200u
#define UNFIT_BYTE 1001u
#define CHANGED_BYTE (WEIGHT_BYTES + 77u)
#define PATTERN_PRIME 0x9E3779B1u
#define PATTERN_SHIFT 19u

static const uint32_t least_codes[MATRICES] = { 111u, 121u, 119u, 117u, 120u };
static const uint32_t spreads[] = { 1u, 14u, 4u }; /* by form */

static uint32_t pattern_of(uint32_t index)
{
	return index * PATTERN_PRIME >> PATTERN_SHIFT;
}

/* The full matrices, a guard over everything else. */
static void arena_fill(unsigned char *bytes, uint32_t form)
{
	memset(bytes, GUARD, ARENA_BYTES);
	for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
		unsigned char *const full = bytes + matrix * FULL_BYTES;
		for (uint32_t byte = 0; byte < FULL_BYTES; byte++) {
			const uint32_t value = pattern_of(byte + matrix);
			full[byte] =
				(unsigned char)(byte < WEIGHT_BYTES ?
							value :
							least_codes[matrix] +
								value % spreads[form]);
		}
	}
	bytes[UNFIT_MATRIX * FULL_BYTES + WEIGHT_BYTES + UNFIT_BYTE] =
		UNFIT_CODE;
}

/* What the kernels have to leave: the full matrices, then what expert_scale_form.h says of each but the unfit one. */
static bool arena_check(const unsigned char *bytes, unsigned char *expected,
			uint32_t form)
{
	const uint64_t packed_bytes = WEIGHT_BYTES + (SCALE_BYTES >> form);
	const uint32_t groups = 1u << form, bits = CHAR_BIT >> form;
	struct expert_scales_result results[MATRICES];
	bool is_right = true;
	arena_fill(expected, form);
	memcpy(results, bytes + RESULTS_AT, sizeof(results));
	for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
		const unsigned char *const full =
			expected + matrix * FULL_BYTES;
		unsigned char *const packed =
			expected + PACKED_AT + matrix * packed_bytes;
		memcpy(packed, full, WEIGHT_BYTES);
		memset(packed + WEIGHT_BYTES, 0, SCALE_BYTES >> form);
		for (uint32_t byte = 0; byte < SCALE_BYTES; byte++) {
			const uint32_t word = byte / sizeof(uint32_t),
				       code = full[WEIGHT_BYTES + byte] -
					      least_codes[matrix];
			packed[WEIGHT_BYTES +
			       (uint64_t)(word / groups) * sizeof(uint32_t) +
			       byte % sizeof(uint32_t)] |=
				(unsigned char)((code & ((1u << bits) - 1u))
						<< word % groups * bits);
		}
		const bool is_unfit = matrix == UNFIT_MATRIX;
		const uint32_t largest =
			is_unfit ? UNFIT_CODE :
				   least_codes[matrix] + spreads[form] - 1u;
		const bool is_named =
			results[matrix].least == least_codes[matrix] &&
			results[matrix].largest == largest &&
			results[matrix].base == least_codes[matrix] &&
			results[matrix].wrong == (is_unfit ? 1u : 0u);
		const uint64_t compared = is_unfit ? WEIGHT_BYTES :
						     packed_bytes;
		const bool is_packed =
			memcmp(bytes + PACKED_AT + matrix * packed_bytes,
			       packed, compared) == 0;
		if (!is_named || !is_packed) {
			(void)printf("FAILED: form %" PRIu32 " matrix %" PRIu32
				     ": codes %" PRIu32 " to %" PRIu32
				     ", base %" PRIu32 ", %" PRIu32
				     " wrong, bytes %s\n",
				     form, matrix, results[matrix].least,
				     results[matrix].largest,
				     results[matrix].base,
				     results[matrix].wrong,
				     is_packed ? "right" : "differ");
			is_right = false;
		}
	}
	const uint64_t packed_end = PACKED_AT + MATRICES * packed_bytes;
	const bool is_untouched =
		memcmp(bytes, expected, PACKED_AT) == 0 &&
		memcmp(bytes + packed_end, expected + packed_end,
		       RESULTS_AT - packed_end) == 0 &&
		memcmp(bytes + RESULTS_AT + sizeof(results),
		       expected + RESULTS_AT + sizeof(results),
		       ARENA_BYTES - RESULTS_AT - sizeof(results)) == 0;
	if (!is_untouched) {
		(void)printf("FAILED: form %" PRIu32
			     ": bytes outside the packed matrices changed\n",
			     form);
	}
	return is_right && is_untouched;
}

static MUST_CHECK result_status moved(const struct backend_operations *backend,
				      struct device_card *card,
				      unsigned char *bytes, uint64_t offset,
				      uint64_t byte_count, bool is_up)
{
	uint64_t ticket = 0;
	const result_status status =
		is_up ? backend->upload_begin(card, offset, bytes, byte_count,
					      &ticket) :
			backend->download_begin(card, offset, bytes, byte_count,
						&ticket);
	return status == STATUS_OK ?
		       backend->upload_wait(card, ticket, WAIT_LIMIT) :
		       status;
}

static bool form_run(const struct backend_operations *backend,
		     struct device_card *card,
		     const struct expert_scales_kernels *kernels,
		     unsigned char *bytes, unsigned char *expected,
		     uint32_t form)
{
	const struct expert_scales_record record = {
		.packed_offset = PACKED_AT,
		.result_offset = RESULTS_AT,
		.weight_bytes = WEIGHT_BYTES,
		.scale_words = (uint32_t)(SCALE_BYTES / sizeof(uint32_t)),
		.matrix_count = MATRICES,
		.form = form
	};
	struct kernel_launch launches[EXPERT_SCALES_LAUNCHES];
	arena_fill(bytes, form);
	result_status status =
		moved(backend, card, bytes, 0, ARENA_BYTES, true);
	status = status == STATUS_OK ?
			 expert_scales_prepare(&record, ARENA_BYTES, kernels,
					       launches) :
			 status;
	status = status == STATUS_OK ?
			 backend->launch_run(card, launches,
					     EXPERT_SCALES_LAUNCHES) :
			 status;
	status = status == STATUS_OK ? backend->launch_wait(card, WAIT_LIMIT) :
				       status;
	status = status == STATUS_OK ?
			 moved(backend, card, bytes, 0, ARENA_BYTES, false) :
			 status;
	if (status != STATUS_OK) {
		(void)printf("FAILED: form %" PRIu32 ": %s\n", form,
			     status_text(status));
		return false;
	}
	bool is_right = arena_check(bytes, expected, form);
	/* a byte of matrix 0's packed codes changes: the check counts its word on top of what the results hold */
	struct expert_scales_result result;
	bytes[PACKED_AT + CHANGED_BYTE] ^= 1u;
	status = moved(backend, card, bytes, 0, ARENA_BYTES, true);
	status = status == STATUS_OK ?
			 backend->launch_run(
				 card, &launches[EXPERT_SCALES_CHECK], 1) :
			 status;
	status = status == STATUS_OK ? backend->launch_wait(card, WAIT_LIMIT) :
				       status;
	status = status == STATUS_OK ?
			 moved(backend, card, bytes, 0, ARENA_BYTES, false) :
			 status;
	memcpy(&result, bytes + RESULTS_AT, sizeof(result));
	if (status != STATUS_OK || result.wrong != 1u) {
		(void)printf("FAILED: form %" PRIu32
			     ": a changed byte is counted %" PRIu32 " times\n",
			     form, result.wrong);
		is_right = false;
	}
	return is_right;
}

int main(void)
{
	(void)alarm(TIME_LIMIT_SECONDS);
	const struct backend_operations *const backend = &backend_cuda_value;
	struct card_description_record description = { 0 };
	struct expert_scales_kernels kernels;
	struct device_card *card = NULL;
	void *bytes = NULL;
	unsigned char *const expected = malloc(ARENA_BYTES);
	result_status status = expected == NULL ?
				       STATUS_OUT_OF_MEMORY :
				       backend->card_describe(0, &description);
	status = status == STATUS_OK ?
			 backend->card_open(0, ARENA_BYTES, &card) :
			 status;
	status = status == STATUS_OK ?
			 backend->staging_allocate(ARENA_BYTES, &bytes) :
			 status;
	status =
		status == STATUS_OK ?
			expert_scales_kernels_prepare(backend, card, &kernels) :
			status;
	const bool is_right = status == STATUS_OK &&
			      form_run(backend, card, &kernels, bytes, expected,
				       EXPERT_SCALE_NIBBLES);
	backend->card_close(card, WAIT_LIMIT);
	backend->staging_free(bytes);
	free(expected);
	(void)printf("expert_scales_card_test: %s: %s\n", description.name,
		     is_right ? "passed" : "FAILED");
	return is_right ? EXIT_SUCCESS : EXIT_FAILURE;
}
