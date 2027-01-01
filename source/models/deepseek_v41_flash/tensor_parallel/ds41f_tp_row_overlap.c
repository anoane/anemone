/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "ds41f_tp_row_overlap.h"
#include "ds41f_tp_stage.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"

enum worker_wave { WAVE_A0, WAVE_A1, WAVE_B0, WAVE_B1 };

bool ds41f_tp_row_return_split(uint32_t layer, uint32_t wave)
{
	return ds41f_prefill_row_waits == DS41F_ROW_WAITS_STRIPED &&
	       wave == WAVE_B0 &&
	       ((layer + 1u) % DS41F_ROW_STAGE_LAYERS ||
		layer + 1u == DS41F_CANDIDATE_SOURCE);
}

static uint32_t append(struct ds41f_row_schedule *plan,
		       enum ds41f_row_task_kind kind, uint32_t layer,
		       uint32_t part, uint32_t after)
{
	/* One past the capacity: a task was dropped, and the caller refuses the plan. */
	if (plan->count >= DS41F_ROW_TASKS) {
		plan->count = DS41F_ROW_TASKS + 1u;
		return 0;
	}
	plan->tasks[plan->count] =
		(struct ds41f_row_task){ kind, layer, part, after };
	return ++plan->count;
}

/* Short remainder. Capture nothing extra. Only A is live, with two
 * striped workers. Publish its ring once all heads have read the halo. */
bool ds41f_tp_row_single_schedule(uint32_t stage,
				  struct ds41f_row_schedule *plan)
{
	if (!plan || stage >= DS41F_CANDIDATE_SOURCE / DS41F_ROW_STAGE_LAYERS)
		return false;
	const uint32_t first = stage * DS41F_ROW_STAGE_LAYERS;
	const uint32_t end = first + DS41F_ROW_STAGE_LAYERS;
	plan->count = 0;
	for (uint32_t layer = first;
	     layer < end + (end == DS41F_CANDIDATE_SOURCE); layer++) {
		if ((DS41F_ENGRAM_LAYERS & DS41F_BIT(layer)) != 0)
			append(plan, DS41F_ROW_GATE, layer, 0, 0);
		const uint32_t ready =
			append(plan, DS41F_ROW_APPEND, layer, 0, 0);
		const uint32_t border =
			append(plan, DS41F_ROW_BORDER, layer, 0, ready);
		if (layer == DS41F_CANDIDATE_SOURCE) {
			append(plan, DS41F_ROW_PUBLISH, layer, 0, 0);
			break;
		}
		const uint32_t heads =
			append(plan, DS41F_ROW_HEADS, layer, 0, border);
		const uint32_t a =
			append(plan, DS41F_ROW_REQUEST, layer, WAVE_A0, heads);
		const uint32_t b =
			append(plan, DS41F_ROW_REQUEST, layer, WAVE_A1, 0);
		append(plan, DS41F_ROW_PUBLISH, layer, 0, 0);
		const uint32_t first_worker =
			append(plan, DS41F_ROW_WORK, layer, WAVE_A0, a);
		append(plan, DS41F_ROW_RETURN, layer, WAVE_A0, first_worker);
		const uint32_t second =
			append(plan, DS41F_ROW_WORK, layer, WAVE_A1, b);
		const uint32_t done =
			append(plan, DS41F_ROW_RETURN, layer, WAVE_A1, second);
		append(plan, DS41F_ROW_FOLD_POST, layer, 0, done);
	}
	for (uint32_t l = first; l < end; l++)
		if ((DS41F_KEY_SHARE_LAYERS & DS41F_BIT(l)) != 0)
			append(plan, DS41F_ROW_SHARES, l, 0, 0);
	return plan->count <= DS41F_ROW_TASKS;
}

bool ds41f_tp_row_group_schedule(uint32_t stage,
				 struct ds41f_row_schedule *plan)
{
	if (!plan || stage >= DS41F_CANDIDATE_SOURCE / DS41F_ROW_STAGE_LAYERS)
		return false;
	const uint32_t first = stage * DS41F_ROW_STAGE_LAYERS;
	const uint32_t last = first + DS41F_ROW_STAGE_LAYERS;
	const uint32_t end = last + (last == DS41F_CANDIDATE_SOURCE);
	plan->count = 0;
	uint32_t returned = 0, last_worker = 0;
	for (uint32_t layer = first; layer < end; layer++) {
		uint32_t heads = 0, request[DS41F_CHUNK_HALVES] = { 0 };
		for (uint32_t half = 0; half < DS41F_CHUNK_HALVES; half++) {
			if (layer != first)
				append(plan, DS41F_ROW_FOLD_POST, layer - 1u,
				       half, returned);
			if ((DS41F_ENGRAM_LAYERS & DS41F_BIT(layer)) != 0)
				append(plan, DS41F_ROW_GATE, layer, half, 0);
			const uint32_t ready =
				append(plan, DS41F_ROW_APPEND, layer, half, 0);
			const uint32_t border = append(plan, DS41F_ROW_BORDER,
						       layer, half, ready);
			/* The previous B1 partial stays in the second worker slot.
			 * The first append only needs the A result and the new halo. */
			if (layer != first && !half) {
				/* The first stripe already waited for local B0.
				 * This queue still owns its source until the last
				 * stripe. The B fold waits for every B1 return. */
				if (ds41f_tp_row_return_split(layer - 1u,
							      WAVE_B0))
					append(plan, DS41F_ROW_RETURN_REST,
					       layer - 1u, WAVE_B0, 0);
				returned = append(plan, DS41F_ROW_RETURN,
						  layer - 1u, WAVE_B1,
						  last_worker);
			}
			if (layer == DS41F_CANDIDATE_SOURCE)
				continue;
			if (half) {
				request[0] = append(plan, DS41F_ROW_REQUEST,
						    layer, WAVE_A0, heads);
				request[1] = append(plan, DS41F_ROW_REQUEST,
						    layer, WAVE_A1, 0);
			}
			heads = append(plan, DS41F_ROW_HEADS, layer, half,
				       border);
		}
		append(plan, DS41F_ROW_PUBLISH, layer, 0, heads);
		if (layer == DS41F_CANDIDATE_SOURCE)
			break;
		append(plan, DS41F_ROW_REQUEST, layer, WAVE_B0, 0);
		const uint32_t a0 = append(plan, DS41F_ROW_WORK, layer, WAVE_A0,
					   request[0]);
		const uint32_t released =
			append(plan, DS41F_ROW_RETURN, layer, WAVE_A0, a0);
		const uint32_t b1 =
			append(plan, DS41F_ROW_REQUEST, layer, WAVE_B1, 0);
		const uint32_t a1 = append(plan, DS41F_ROW_WORK, layer, WAVE_A1,
					   request[1]);
		returned = append(plan, DS41F_ROW_RETURN, layer, WAVE_A1, a1);
		/* B0 waits for request B0 and reuse of A0's output. Avoid waiting
		 * for request B1. With private B1 output, A1 can still be returning. */
		const uint32_t b0 =
			append(plan, DS41F_ROW_WORK, layer, WAVE_B0, released);
		append(plan, DS41F_ROW_RETURN, layer, WAVE_B0, b0);
		last_worker = append(plan, DS41F_ROW_WORK, layer, WAVE_B1,
				     ds41f_prefill_row_waits ? b1 : returned);
	}
	/* Yield only after both halves have consumed every partial. */
	if (end <= DS41F_CANDIDATE_SOURCE) {
		const uint32_t final = end - 1u;
		const uint32_t tail = append(plan, DS41F_ROW_RETURN, final,
					     WAVE_B1, last_worker);
		append(plan, DS41F_ROW_FOLD_POST, final, 0, returned);
		append(plan, DS41F_ROW_FOLD_POST, final, 1, tail);
	}
	for (uint32_t source = first;
	     source < end && source < DS41F_CANDIDATE_SOURCE; source++)
		if ((DS41F_KEY_SHARE_LAYERS & DS41F_BIT(source)) != 0)
			append(plan, DS41F_ROW_SHARES, source, 0, 0);
	return plan->count <= DS41F_ROW_TASKS;
}
