/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * capture_score.c: the launch of the capture scorer. Contract: capture_score.h; the kernel: capture_score_records.h.
 */
#include "capture_score.h"

#include <inttypes.h>
#include <stdbool.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/prepare_checks.h"
#include "sampler_records.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

result_status
capture_score_prepare_entry(const struct capture_score_description *description,
			    uint64_t arena_byte_count, uint32_t kernel,
			    struct kernel_launch *launch_out)
{
	static const char what[] = "the capture scorer";
	const uint32_t handles[] = { kernel };
	if (!prepare_arguments_are_given(what, description, handles,
					 launch_out) ||
	    !prepare_kernel_is_prepared(what, kernel, KERNEL_CAPTURE_SCORE) ||
	    !prepare_reserved_is_zero(what, description->reserved_zero))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t rows = description->row_count,
		       tokens = description->token_count;
	const bool scores = description->mode == CAPTURE_SCORE_SCORES;
	if (rows == 0 || rows > LINEAR_MAXIMUM_ROWS ||
	    tokens < CAPTURE_SCORE_LEAST_TOKENS ||
	    tokens > CAPTURE_SCORE_MOST_TOKENS ||
	    tokens % SAMPLER_TOKENS_PER_LOAD_VALUE != 0 ||
	    description->first_token > UINT32_MAX - tokens ||
	    (!scores && description->mode != CAPTURE_SCORE_REFERENCE)) {
		LOG_ERROR("%s: %" PRIu32 " rows, %" PRIu32
			  " tokens from %" PRIu32 ", mode %" PRIu32
			  ": 1 to %u rows, %u to %u tokens in %us below "
			  "2^32, mode %u or %u",
			  what, rows, tokens, description->first_token,
			  description->mode, LINEAR_MAXIMUM_ROWS,
			  CAPTURE_SCORE_LEAST_TOKENS, CAPTURE_SCORE_MOST_TOKENS,
			  SAMPLER_TOKENS_PER_LOAD_VALUE, CAPTURE_SCORE_SCORES,
			  CAPTURE_SCORE_REFERENCE);
		return STATUS_INVALID_ARGUMENT;
	}
	const struct checked_range ranges[] = {
		{ "the logits", &description->logits,
		  (uint64_t)rows * tokens * sizeof(float), false },
		{ "the input", &description->input,
		  (uint64_t)rows * CAPTURE_SCORE_INPUT_BYTES, false },
	};
	if (!prepare_ranges_are_valid(what, ranges,
				      scores ? COUNT_OF(ranges) : 1u,
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	struct capture_score_arguments record = {
		.logits_offset = description->logits.byte_offset,
		.input_offset = scores ? description->input.byte_offset : 0,
		.first_token = description->first_token,
		.token_count = tokens,
		.mode = description->mode,
	};
	memcpy(record.scored, description->scored, sizeof(record.scored));
	prepare_launch_fill(launch_out, kernel, 1, rows, CAPTURE_SCORE_THREADS,
			    capture_score_shared_bytes(tokens), &record,
			    CAPTURE_SCORE_ARGUMENT_BYTES);
	return STATUS_OK;
}
