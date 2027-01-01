/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* --prefill_row_owners: a front (ds41f_tp_row_front.h) in DS41F_ROW_STAGES stages of four lower layers, from captured
 * graphs of the WIDE program's launches. Other steps may run between two stages. */
#ifndef DS41F_TP_ROW_RUN_H
#define DS41F_TP_ROW_RUN_H

#include "ds41f_tp_model.h"
#include "ds41f_tp_row_front.h"

struct ds41f_tp_row_run;

/* UNSUPPORTED, with nothing held, where the placement, the program or the cards' graph room do not take fronts: the
 * ordinary steps stay as they are. */
MUST_CHECK result_status ds41f_tp_row_prepare(
	const struct ds41f_tp2_model *model,
	const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct card_description_record *descriptions,
	const struct execution_program *wide, uint64_t wait_limit_nanoseconds,
	struct ds41f_tp_row_run **run_out, uint32_t *stages_out);

/* A stage of the front of row_count rows (ds41f_tp_row_front.h's three counts) from first_position on, done on every
 * card when it returns. The caller writes the step's views and a new common sequence before each stage. refresh_keys:
 * the session's state changed since the last front. A failed stage leaves the session's state undefined. */
MUST_CHECK result_status ds41f_tp_row_stage(struct ds41f_tp_row_run *run,
					    uint32_t first_position,
					    uint32_t row_count,
					    uint32_t session_slot,
					    uint32_t stage, bool refresh_keys);
struct step_front_supply *ds41f_tp_row_supply(struct ds41f_tp_row_run *run);
void ds41f_tp_row_destroy(struct ds41f_tp_row_run *run); /* accepts NULL */

#endif
