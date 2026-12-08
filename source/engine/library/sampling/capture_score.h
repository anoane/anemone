/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * capture_score.h: the launch of the capture scorer (capture_score_records.h) over one part's landed rows. Contract:
 * linear.h's for the prepare functions (arithmetic on a description, one error line for a refusal, the launch
 * untouched). Refused with STATUS_INVALID_ARGUMENT: a NULL argument; the kernel not prepared; a reserved field not
 * zero; a row_count of 0 or above LINEAR_MAXIMUM_ROWS; a token_count below CAPTURE_SCORE_LEAST_TOKENS, above
 * CAPTURE_SCORE_MOST_TOKENS or no multiple of SAMPLER_TOKENS_PER_LOAD_VALUE; a part that passes 2^32 tokens; a mode
 * that is neither CAPTURE_SCORE_SCORES nor CAPTURE_SCORE_REFERENCE; a range that breaks a rule of prepare_checks.h
 * (the input is checked in CAPTURE_SCORE_SCORES alone; the reference reads none).
 */
#ifndef CAPTURE_SCORE_H
#define CAPTURE_SCORE_H

#include <stdint.h>

#include "engine/backend/backend_seam.h"
#include "engine/program/arena_range.h"
#include "capture_score_records.h"
#include "common/status.h"

struct capture_score_description {
	struct linear_range
		logits; /* read: float32 [row_count][token_count]; written: each row's answer over its first bytes */
	struct linear_range
		input; /* read in CAPTURE_SCORE_SCORES: uint32 [row_count][CAPTURE_SCORE_TOP_K] */
	uint32_t first_token;
	uint32_t token_count;
	uint32_t row_count;
	uint32_t mode;
	uint32_t reserved_zero;
	uint32_t scored[LINEAR_MAXIMUM_ROWS]; /* each row's scored token, global */
};
/* kernel: the handle kernel_prepare gave for KERNEL_FILE_CAPTURE_SCORE's KERNEL_CAPTURE_SCORE on the card. */
MUST_CHECK result_status
capture_score_prepare_entry(const struct capture_score_description *description,
			    uint64_t arena_byte_count, uint32_t kernel,
			    struct kernel_launch *launch_out);

#endif
