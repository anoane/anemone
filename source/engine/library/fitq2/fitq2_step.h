/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_step.h: whether a FITQ 2.0 call is a step's that the fast launches take (fitq2_step_records.h), and those
 * launches: fitq2_moe_prepare's first choice.
 */
#ifndef FITQ2_STEP_H
#define FITQ2_STEP_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/fitq2/fitq2_moe.h"
#include "engine/library/fitq2/fitq2_step_records.h"

/* A call from a job table with the scratch */
bool fitq2_step_takes(const struct fitq2_moe_description *description,
		      uint32_t routes_per_row);
/* Its launches with the call's record: on class 80 those of kernel_fitq2_rows.cuh, one or two a pass, for every code
 * and the model's widths, on class 120 those of kernel_fitq2_pro.cuh; none for a width they do not know: the plain
 * launches' call then. description is one that fitq2_step_takes and that fitq2_moe_prepare has checked */
MUST_CHECK result_status fitq2_step_prepare(
	const struct fitq2_moe_description *description,
	const struct fitq2_moe_geometry *geometry,
	const struct fitq2_moe_record *call,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
	uint32_t *launch_count_out);

#endif
