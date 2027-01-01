/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Paired WIDE. Each rank stores 1024 rows from each chronological half.
 * Both queues are FIFO. An explicit dependency waits for the event of that
 * task on every rank except for optional local worker returns. An empty rank must still publish its completion. */
#ifndef DS41F_TP_ROW_OVERLAP_H
#define DS41F_TP_ROW_OVERLAP_H
#include <stdbool.h>
#include <stdint.h>

enum ds41f_row_task_kind {
	DS41F_ROW_FOLD_POST,
	DS41F_ROW_GATE,
	DS41F_ROW_APPEND,
	DS41F_ROW_HEADS,
	DS41F_ROW_WORK,
	DS41F_ROW_BORDER,
	DS41F_ROW_PUBLISH,
	DS41F_ROW_REQUEST,
	DS41F_ROW_RETURN,
	DS41F_ROW_SHARES,
	DS41F_ROW_RETURN_REST,
	DS41F_ROW_TASK_KINDS
};
struct ds41f_row_task {
	enum ds41f_row_task_kind kind;
	uint32_t layer, part;
	uint32_t after; /* one-based, zero means FIFO alone */
};
#define DS41F_ROW_TASKS 128u /* a stage takes at most 93 */
struct ds41f_row_schedule {
	uint32_t count;
	struct ds41f_row_task tasks[DS41F_ROW_TASKS];
};
static inline bool ds41f_tp_row_wire(enum ds41f_row_task_kind kind)
{
	return kind >= DS41F_ROW_BORDER;
}
#define DS41F_ROW_STAGE_LAYERS 4u
/* One peer stripe precedes the following A border. At a yield there is
 * no following border. The final group includes the layer 20 handover. */
bool ds41f_tp_row_return_split(uint32_t layer, uint32_t wave);
bool ds41f_tp_row_single_schedule(uint32_t stage,
				  struct ds41f_row_schedule *plan);
bool ds41f_tp_row_group_schedule(uint32_t stage,
				 struct ds41f_row_schedule *plan);
#endif
