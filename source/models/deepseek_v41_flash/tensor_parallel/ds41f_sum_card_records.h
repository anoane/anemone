/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* One graph per card. A rank posts a slab after its upload, before waiting for
 * a reply. The sum card publishes to the same pinned block as its copy, once
 * for all four readers. A new post acknowledges that rank's previous download
 * on the slot. Neither sequence nor generation comes from the step number
 * modulo the slot count. All three control areas start zero and live until
 * every stream has retired. */
#ifndef DS41F_SUM_CARD_RECORDS_H
#define DS41F_SUM_CARD_RECORDS_H

#include "engine/program/step_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"

#define DS41F_SUM_MODULE "ds41f_sum_card"
#define DS41F_SUM_RANKS 4u
#define DS41F_SUM_BANKS 2u
#define DS41F_SUM_SLAB 256u
#define DS41F_SUM_HALF_SLABS 4u
#define DS41F_SUM_THREADS 256u
#define DS41F_SUM_WAIT_THREADS 32u
#define DS41F_SUM_LINE 128u
#define DS41F_SUM_SLOTS (DS41F_SUM_BANKS * DS41F_SUM_HALF_SLABS)
#define DS41F_SUM_ROW_BYTES (DS41F_HIDDEN * LINEAR_BFLOAT16_BYTES)
#define DS41F_SUM_SLAB_BYTES (DS41F_SUM_SLAB * DS41F_SUM_ROW_BYTES)
#define DS41F_SUM_HEADER (DS41F_SUM_SLOTS * DS41F_SUM_LINE)
#define DS41F_SUM_STEP (DS41F_SUM_LINE + DS41F_SUM_RANKS * DS41F_SUM_HEADER)
#define DS41F_SUM_INPUT (DS41F_SUM_STEP + DS41F_SUM_LINE)
#define DS41F_SUM_SITES 2u
#define DS41F_SUM_NODES 4u
#define DS41F_SUM_VECTOR_BYTES 8u

/* A rank's own control line, or the sum card's first. Each slot has a
 * single outbound writer per card and a single local counter. */
struct ds41f_sum_control {
	uint64_t host, peer, sequence;
	uint32_t generation[DS41F_SUM_SLOTS];
};

/* Input [bank][rank][stride] and output [bank][stride] on the sum card.
 * The stride is in vectors of four BF16. One slab starts at vector first.
 * Tag 0 starts the graph. Every rank sends the same sequence and tag. */
struct ds41f_sum_arguments {
	uint64_t control, step, deadline, input, output;
	uint32_t slot, rank, tag, stride, first, ring;
};
RECORD_HOLDS(sizeof(struct ds41f_sum_control) <= DS41F_SUM_LINE);
#define DS41F_SUM_ARGUMENT_BYTES 64u
RECORD_HOLDS(sizeof(struct ds41f_sum_arguments) == DS41F_SUM_ARGUMENT_BYTES);
#endif
