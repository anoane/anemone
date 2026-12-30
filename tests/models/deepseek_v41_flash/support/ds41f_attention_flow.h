/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_flow.h: whether a tensor-parallel program's attention reads, on each card, what its own layer wrote.
 * Test support: no part of the engine.
 *
 * Contract:
 *   - A TP card's launches are one segment, so the program does not say where a layer ends. A site's first launch
 *     writes its hidden rows; every row of the arrays held keeps which launch wrote the hidden row it descends from and
 *     which row of the program that is, through what its launch read. A launch that reads the row must find the hidden
 *     row of now, of the program's row it works on: the one its record's step rows name, else its first read's. A row
 *     that a layer reads and does not write descends from the layer before's and counts as wrong, as does one no launch
 *     wrote (but for the rows of a slab's launch of 8 behind a program's or a draft's last row, which nobody reads
 *     after).
 *   - Held: the arrays of ds41f_attention_flow.c's table, as the kernels of its second table name them in their
 *     records, and a stage's compact rows: what was written there last, a rank's heads or its core's output, is all
 *     they hold, and it is read once. The experts of a chunk that take the heads', queries' and output's rows as their
 *     workspace (--tp_compact_scratch) leave nothing there. Followed through a place not held: a product's operands and
 *     partial sums. A launch that names one of the arrays, but for the hidden rows, where the second table knows none
 *     fails the check: a new kernel takes its rows of that table. Not held: the exchanges' inboxes. A gather's rows of
 *     the compressor's products (--tp_pool_gather) are taken as the peers' copies bring them: each card computes its
 *     own and copies them out.
 *   - The program is made on test_host_memory_backend, which knows a handle's function, over the card's view of its
 *     stage (ds41f_tp2_program_description's views and stages). Any kind of program of at most
 *     DS41F_ATTENTION_FLOW_MOST_ROWS rows.
 */
#ifndef DS41F_ATTENTION_FLOW_H
#define DS41F_ATTENTION_FLOW_H

#include <stdint.h>

#include "engine/program/program_records.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"

#define DS41F_ATTENTION_FLOW_ARRAYS 15u
#define DS41F_ATTENTION_FLOW_MOST_ROWS DS41F_TP_LARGE_ROWS

/* What the checks of one test found, added up */
struct ds41f_attention_flow_totals {
	uint64_t reads
		[DS41F_ATTENTION_FLOW_ARRAYS]; /* the launches that read each array */
	uint64_t altered; /* the wrong reads of the altered copies */
};

/* The failures of program on its cards, views[card] and stages[card] each card's view and stage, each printed to stderr
 * under title: wrong reads of a card (the first is named); launches that name an array held where the table knows none;
 * a launch of the router's cone that is not found with the heads' address planted as its picks' or its step rows'
 * place, or that is with it as its row count and layer;
 * an altered copy that is not found wrong (left out is the last write that is read of the normed query rows, qr, of the
 * compact heads or of the compact output, or the last launch with step rows reads them one row on); a card whose core
 * reads queries without a known read of qr; and a program of which no card runs an attention. */
uint32_t
ds41f_attention_flow_failures(const struct execution_program *program,
			      const struct ds41f_plan *const *views,
			      const struct ds41f_tp2_stage_plan *const *stages,
			      const char *title,
			      struct ds41f_attention_flow_totals *totals);

#endif
