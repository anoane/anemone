/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_chunk.h: the fast launches of a chunk of a FITQ 2.0 layer's routed experts (kernel_fitq2_chunk.cuh), for every
 * code: what fitq2_moe_prepare takes for a call from the wide select's tiles, and for a step of more rows than
 * FITQ2_MOE_FEW_ROWS.
 *
 * Contract: in order, the operands; gate and up with the activation, a launch for each set of codes the layer needs;
 * down, the same; the rows' sums. The sets are chosen so that a layer whose codes lie in one takes one launch. Where a
 * chunk's long tiles take runs of their own (fitq2_chunk.c's long_runs), each of the two takes one for them and one
 * for the short tiles.
 */
#ifndef FITQ2_CHUNK_H
#define FITQ2_CHUNK_H

#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/fitq2/fitq2_moe.h"

/* The PRO's steps use the same decoder and module as the chunks. Called for a job table with step scratch.
 * No launches for a shape or codes outside its range. The caller then takes the plain launches. */
MUST_CHECK result_status fitq2_pro_step_prepare(
	const struct fitq2_moe_description *description,
	const struct fitq2_moe_geometry *geometry,
	const struct fitq2_moe_record *call,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
	uint32_t *launch_count_out);

/* A chunk's launches with the call's record; description is one that fitq2_moe_prepare has checked */
MUST_CHECK result_status fitq2_chunk_prepare(
	const struct fitq2_moe_description *description,
	const struct fitq2_moe_geometry *geometry,
	const struct fitq2_moe_record *call,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
	uint32_t *launch_count_out);

#endif
