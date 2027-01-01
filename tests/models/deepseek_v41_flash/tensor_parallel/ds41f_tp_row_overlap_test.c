/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A front's stages: under each of --prefill_row_waits' values every request, worker, return and sum finds what it reads
 * finished, and a missing wait is found. */
#include <stdio.h>
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_row_overlap.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_row_front.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"

#define CHECK(x)                                                         \
	do {                                                             \
		if (!(x)) {                                              \
			(void)fprintf(stderr,                            \
				      "front check failed on line %d\n", \
				      __LINE__);                         \
			return 1;                                        \
		}                                                        \
	} while (0)
#define QUEUES 2u

/* What each queue has finished when the given task ends, one-based. */
struct finished {
	uint32_t task[QUEUES];
};
static bool ordered(const struct ds41f_row_schedule *plan, uint32_t layers)
{
	struct finished end[DS41F_ROW_TASKS + 1u] = { 0 };
	uint32_t last[QUEUES] = { 0 };
	uint32_t work[DS41F_ROW_OWNERS] = { 0 },
		 request[DS41F_ROW_OWNERS] = { 0 };
	uint32_t returned[DS41F_ROW_OWNERS] = { 0 }, posts = 0;
	for (uint32_t i = 0; i < plan->count; i++) {
		const struct ds41f_row_task t = plan->tasks[i];
		const uint32_t q = ds41f_tp_row_wire(t.kind) ? 1u : 0u;
		const uint32_t n = i + 1u;
		if (t.after > i || t.kind >= DS41F_ROW_TASK_KINDS ||
		    t.part >= DS41F_ROW_OWNERS)
			return false;
		end[n] = end[last[q]];
		for (uint32_t j = 0; j < QUEUES; j++)
			if (end[t.after].task[j] > end[n].task[j])
				end[n].task[j] = end[t.after].task[j];
		last[q] = end[n].task[q] = n;
		if (t.kind == DS41F_ROW_REQUEST)
			request[t.part] = n;
		if (t.kind == DS41F_ROW_WORK) {
			if (!request[t.part] ||
			    request[t.part] > end[n].task[1])
				return false;
			request[t.part] = 0;
			work[t.part] = n;
		}
		if (t.kind == DS41F_ROW_RETURN) {
			if (!work[t.part] || work[t.part] > end[n].task[0])
				return false;
			work[t.part] = 0;
			returned[t.part] = n;
		}
		if (t.kind == DS41F_ROW_FOLD_POST) {
			if (t.part >= DS41F_CHUNK_HALVES)
				return false;
			for (uint32_t j = 0; j < DS41F_CHUNK_HALVES; j++) {
				uint32_t *done =
					&returned[t.part * DS41F_CHUNK_HALVES +
						  j];
				if (!*done || *done > end[n].task[1])
					return false;
				*done = 0;
			}
			posts++;
		}
	}
	return posts == layers * DS41F_CHUNK_HALVES;
}

/* The second part of B0 is on the copy queue between the next A
 * border and B1. The B fold must include it, even at the last handoff. */
static bool stripes(const struct ds41f_row_schedule *plan, uint32_t first,
		    uint32_t end)
{
	uint32_t expected = 0, found = 0;
	for (uint32_t layer = first; layer < end; layer++)
		if ((layer + 1u) % DS41F_ROW_STAGE_LAYERS ||
		    layer + 1u == DS41F_CANDIDATE_SOURCE)
			expected |= 1u << layer;
	for (uint32_t i = 0; i < plan->count; i++) {
		const struct ds41f_row_task *t = &plan->tasks[i];
		if (t->kind != DS41F_ROW_RETURN_REST)
			continue;
		if (!i || i + 1u >= plan->count || t->after ||
		    t->part != DS41F_CHUNK_HALVES || t->layer < first ||
		    t->layer >= end || (found & (1u << t->layer)))
			return false;
		const struct ds41f_row_task *before = t - 1, *after = t + 1;
		if (before->kind != DS41F_ROW_BORDER || before->part ||
		    before->layer != t->layer + 1u ||
		    after->kind != DS41F_ROW_RETURN ||
		    after->part + 1u != DS41F_ROW_OWNERS ||
		    after->layer != t->layer)
			return false;
		found |= 1u << t->layer;
	}
	return expected == found;
}

/* The serving adapter drains at every cut. A wait missing at the
 * end of a stage must be found without borrowing the next one. */
static int stage_checked(uint32_t stage)
{
	const uint32_t first = stage * DS41F_ROW_STAGE_LAYERS;
	const uint32_t end = first + DS41F_ROW_STAGE_LAYERS;
	const bool striped = ds41f_prefill_row_waits == DS41F_ROW_WAITS_STRIPED;
	struct ds41f_row_schedule plan, broken;
	CHECK(ds41f_tp_row_group_schedule(stage, &plan));
	CHECK(ordered(&plan, DS41F_ROW_STAGE_LAYERS));
	CHECK(stripes(&plan, first, striped ? end : first));
	bool saving = false;
	uint32_t posts = 0;
	broken = plan;
	for (uint32_t i = 0; i < plan.count; i++) {
		const struct ds41f_row_task *const task = &plan.tasks[i];
		CHECK(task->layer >= first &&
		      (task->layer < end ||
		       (end == DS41F_CANDIDATE_SOURCE && task->layer == end)));
		if (task->kind == DS41F_ROW_SHARES)
			saving = true;
		else
			CHECK(!saving);
		if (task->kind == DS41F_ROW_FOLD_POST &&
		    task->layer + 1u == end) {
			posts++;
			if (task->part != 0)
				broken.tasks[i].after = 0;
		}
	}
	CHECK(posts == DS41F_CHUNK_HALVES &&
	      !ordered(&broken, DS41F_ROW_STAGE_LAYERS));
	for (uint32_t i = 1; i < plan.count; i++) {
		if (plan.tasks[i].kind != DS41F_ROW_RETURN_REST)
			continue;
		broken = plan;
		broken.tasks[i] = plan.tasks[i - 1u];
		CHECK(!stripes(&broken, first, end));
		broken.tasks[i - 1u] = plan.tasks[i];
		CHECK(!stripes(&broken, first, end));
	}
	CHECK(ds41f_tp_row_single_schedule(stage, &plan));
	CHECK(stripes(&plan, 0, 0));
	return 0;
}

int main(void)
{
	const uint32_t stages = DS41F_CANDIDATE_SOURCE / DS41F_ROW_STAGE_LAYERS;
	struct ds41f_row_schedule plan;
	for (ds41f_prefill_row_waits = 0;
	     ds41f_prefill_row_waits <= DS41F_ROW_WAITS_STRIPED;
	     ds41f_prefill_row_waits++)
		for (uint32_t stage = 0; stage < stages; stage++)
			if (stage_checked(stage) != 0)
				return 1;
	CHECK(!ds41f_tp_row_group_schedule(stages, &plan) &&
	      !ds41f_tp_row_single_schedule(stages, &plan) &&
	      !ds41f_tp_row_group_schedule(0, NULL));
	puts("PASS a front's stages, queue dependencies and missing waits");
	return 0;
}
