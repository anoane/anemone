/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_head_screen.h: the launches of the screened target head (--head_screen; ds41f_head_screen_records.h) on the
 * card that samples.
 *
 * Contract:
 *   - ds41f_head_screen_pack_prepare: the launch that packs the head's codes, steps, plane and bounds, in place of
 *     ds41f_draft_head.h's pack of the head; once, behind the weights.
 *   - ds41f_head_screen_prepare: the launches in place of the head's dense product: the product by codes, the
 *     selection, the candidates' exact logits. Behind them the caller runs the dense product gated by the state's gate
 *     (ds41f_head_screen_gate), then the sampler on the same step area.
 *   - The keys are scratch of the step: the sampler's weights, which it writes behind these launches.
 *   - Errors: a missing argument, a range outside the arena or too short, rows outside 1 .. DS41F_SCREEN_ROWS or no
 *     session are STATUS_INVALID_ARGUMENT with one error line, and nothing is written.
 */
#ifndef DS41F_HEAD_SCREEN_H
#define DS41F_HEAD_SCREEN_H

#include <stdint.h>

#include "common/status.h"
#include "ds41f_head_screen_records.h"
#include "engine/backend/backend_seam.h"
#include "engine/program/arena_range.h"

#define DS41F_SCREEN_LAUNCHES 3u

struct ds41f_head_screen_kernels {
	uint32_t pack, product, select, exact;
};

struct ds41f_head_screen_description {
	struct linear_range codes; /* DRAFT_CODES: the head's codes and steps */
	struct linear_range screen; /* HEAD_SCREEN */
	struct linear_range head; /* head.weight, bfloat16 */
	struct linear_range hidden; /* bfloat16 [rows][K] */
	struct linear_range step;
	struct linear_range sessions;
	struct linear_range logits; /* float32 [rows][V] */
	struct linear_range keys; /* likewise: scratch */
	struct linear_range state; /* SCREEN_STATE */
	uint32_t rows;
	uint32_t session_capacity;
};

/* STATUS_UNSUPPORTED, named, for a class whose tensor cores' rounding the bounds do not cover. */
MUST_CHECK result_status
ds41f_head_screen_class_check(uint32_t arithmetic_class);
MUST_CHECK result_status ds41f_head_screen_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	struct ds41f_head_screen_kernels *kernels_out);
MUST_CHECK result_status ds41f_head_screen_pack_prepare(
	struct linear_range head, struct linear_range codes,
	struct linear_range screen, uint64_t arena_byte_count,
	const struct ds41f_head_screen_kernels *kernels,
	struct kernel_launch *launch_out);
MUST_CHECK result_status ds41f_head_screen_prepare(
	const struct ds41f_head_screen_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_head_screen_kernels *kernels,
	struct kernel_launch launches_out[DS41F_SCREEN_LAUNCHES]);

/* The step area that asks for the logits the screen left to the dense product. */
static inline struct linear_range
ds41f_head_screen_gate(struct linear_range state)
{
	return (struct linear_range){ state.byte_offset +
					      DS41F_SCREEN_GATE_OFFSET,
				      DS41F_SCREEN_GATE_BYTES };
}

#endif
