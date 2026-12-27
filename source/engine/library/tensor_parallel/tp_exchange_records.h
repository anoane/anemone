/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* TP-only phase and active-row adaptation of the existing ordered push protocol. */
#ifndef TP_EXCHANGE_RECORDS_H
#define TP_EXCHANGE_RECORDS_H

#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/collectives/ordered_push_records.h"

#define KERNEL_TP_EXCHANGE "tp_exchange"
/* tp_exchange.h's wide form: four launches, the first and third over TP_EXCHANGE_WIDE_BLOCKS CTAs */
#define KERNEL_TP_EXCHANGE_PUBLISH "tp_exchange_publish"
#define KERNEL_TP_EXCHANGE_READY "tp_exchange_ready"
#define KERNEL_TP_EXCHANGE_SUM "tp_exchange_sum"
#define KERNEL_TP_EXCHANGE_DONE "tp_exchange_done"
/* the owner sums' and owner ring sums' PUBLISH and SUM (tp_exchange.h) */
#define KERNEL_TP_EXCHANGE_OWNER_PUBLISH "tp_exchange_owner_publish"
#define KERNEL_TP_EXCHANGE_OWNER_SUM "tp_exchange_owner_sum"
#define KERNEL_TP_EXCHANGE_OWNER_RING_PUBLISH "tp_exchange_owner_ring_publish"
#define KERNEL_TP_EXCHANGE_OWNER_RING_SUM "tp_exchange_owner_ring_sum"
#define TP_EXCHANGE_FORM_PUSH 0u
#define TP_EXCHANGE_FORM_OWNER_SUMS 1u
#define TP_EXCHANGE_FORM_OWNER_RING_SUMS 2u
#define TP_EXCHANGE_FORM_CE_OWNER_SUMS \
	3u /* the owner sums, the bytes moved by copy engines (no PUBLISH) */
#define KERNEL_TP_EXCHANGE_CE_OWNER_SUM "tp_exchange_ce_owner_sum"
#define TP_EXCHANGE_FORM_CE_OWNER_RING_SUMS \
	4u /* the owner ring sums by copy engines (no PUBLISH) */
#define KERNEL_TP_EXCHANGE_CE_OWNER_RING_SUM "tp_exchange_ce_owner_ring_sum"
#define TP_EXCHANGE_OWNER_RING_RANKS \
	4u /* the BF16 ring's ranks (kernel_cut_through.cuh) */
#define TP_EXCHANGE_OWNER_ALIGNMENT 16u
#define TP_EXCHANGE_WIDE_LAUNCHES 4u
/* the most phases an exchange's region takes (its layer_count): a model's phase protocol must fit. A bound of the
 * arguments' checks alone, no array has this length: 128 layers of eight phases */
#define TP_EXCHANGE_MOST_PHASES 1024u
#define TP_EXCHANGE_WIDE_BLOCKS 64u
#define TP_EXCHANGE_ARGUMENT_BYTES 112u
/* split_overlap's chunk: two wide launches, an exchange a half */
#define TP_EXCHANGE_CHUNK_LAUNCHES 2u
/* a channel's rows of row_elements values: a chunk's */
#define TP_EXCHANGE_MAXIMUM_ELEMENTS(row_elements) \
	((row_elements) * TP_EXCHANGE_CHUNK_LAUNCHES * LINEAR_WIDE_MOST_ROWS)

struct tp_exchange_arguments {
	struct ordered_push_arguments collective;
	uint32_t layer;
	uint32_t layer_count;
	uint64_t reserved_zero;
};

RECORD_HOLDS(sizeof(struct tp_exchange_arguments) ==
	     TP_EXCHANGE_ARGUMENT_BYTES);

#endif
