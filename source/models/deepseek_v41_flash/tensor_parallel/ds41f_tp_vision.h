/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_tp_vision.h: images on a TP split whose ranks each embed their own rows (--tp_images=1).
 * One rank, the encoder's, holds the tower, its scratch, an image's patches and the image's rows; every rank holds
 * the routing biases of its layers (the routers are whole on each) and its own window of each session's image rows
 * (the limits' image_rows, or the least a plan may have: 50 MiB a session a card at 2,048-row steps, 40 at 1,024),
 * so an image step's programs have the text programs' segments: each rank writes the image rows over its own
 * embedding. The step driver carries an image's rows from the encoder's card to every rank (step_images.c).
 * Without images a stage has none of this, and its plan is the text plan byte for byte.
 */
#ifndef DS41F_TP_VISION_H
#define DS41F_TP_VISION_H

#include <stdint.h>

#include "common/status.h"
#include "ds41f_tp_plan_internal.h"
#include "ds41f_tp_stage.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_tower.h"

/* The load jobs a stage's images add: the encoder's rank the tower's tensors and the biases, the others the biases */
uint32_t
ds41f_tp_vision_jobs(const struct ds41f_tp2_stage_description *description);
/* The job with left of them to go (itself among them), for vision's ranges */
MUST_CHECK result_status
ds41f_tp_vision_job(const struct pack_record *pack,
		    const struct ds41f_tp2_stage_description *description,
		    uint32_t left, struct ds41f_model_vision *vision,
		    struct ds41f_tp2_pending_tensor *pending);
/* The stage's image areas behind its whole text arena */
MUST_CHECK result_status
ds41f_tp_vision_areas(struct ds41f_tp2_stage_plan *stage);
/* The split's vision: canonical's own ranges are rank 0's, the encoder's those of image_card, and each rank's rows */
void ds41f_tp_vision_merge(struct ds41f_model_vision *canonical,
			   struct ds41f_tp2_stage_plan *const *stages,
			   uint32_t image_card);

#endif
