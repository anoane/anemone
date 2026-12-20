/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * gpu_splits.h: the GPU splits the engine runs, --placement's values, as shapes over the machine (machine_topology.h):
 * each with the cards it spans, its rank groups, its tail and the weights family it serves. A model says which splits
 * it supports and its policy on each (its options' split table).
 */
#ifndef GPU_SPLITS_H
#define GPU_SPLITS_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"

enum gpu_split_code {
	GPU_SPLIT_PP5,
	GPU_SPLIT_TP5,
	GPU_SPLIT_TP4_PRO,
	GPU_SPLIT_TP2_PP2_PRO,
	GPU_SPLIT_TP2_SINGLE_SINGLE_PRO,
	GPU_SPLIT_TP4_EXL3,
	GPU_SPLIT_TP4_A4NX, /* TP4_EXL3's engine on an A4NX map, its own split (v0.0.10-beta) */
	GPU_SPLIT_TP4_FITQ, /* TP4_EXL3's engine on a FITQ map, its own split (R&D, never a release default) */
	GPU_SPLIT_PP5_A4NX, /* PP5 with the CMPs' layers on an A4NX map, the PRO's original (owner, 2 Dec 2026) */
	GPU_SPLITS /* the splits' count: a row each in gpu_splits[], in the codes' order */
};
#define GPU_SPLIT_PIPELINE 0u /* layers in sequence over the cards */
#define GPU_SPLIT_TENSOR \
	1u /* tensor-parallel rank groups, then a tail stage on the PRO when the split has one */
#define GPU_SPLIT_TP2_RANKS 2u /* a TP2 group's ranks */
#define GPU_SPLIT_TP4_RANKS 4u /* a TP4 group's ranks */

/* The pack family a split serves (--weights; unset: the split's own): the original pack, or the EXL3 maps */
enum weights_family { WEIGHTS_UNSET, WEIGHTS_ORIGINAL, WEIGHTS_EXL3 };

struct gpu_split {
	const char *
		name; /* --placement's value: "pp5", "tp4_pro", "tp4_exl3", ... */
	uint32_t shape; /* GPU_SPLIT_PIPELINE or GPU_SPLIT_TENSOR */
	uint32_t card_count; /* MACHINE_MOST_CARDS, or MACHINE_CMP_CARDS: the TP4 map splits' four class-80 cards */
	/* a tensor split's rank group, GPU_SPLIT_TP2_RANKS or GPU_SPLIT_TP4_RANKS; 0 on the pipeline split, and on tp5,
	 * whose design this build does not hold (its policy refuses it) */
	uint32_t group_ranks;
	bool tail_on_pro; /* a tail stage, the head and the draft on the PRO card */
	enum weights_family weights_family; /* WEIGHTS_ORIGINAL or WEIGHTS_EXL3 */
	bool a4nx_map; /* it serves an A4NX map only, and that map's choice is its opt-in (tp4_a4nx, pp5_a4nx) */
	bool fitq_map; /* it serves a FITQ map only, and that map's choice is its opt-in (tp4_fitq) */
};

extern const struct gpu_split gpu_splits[GPU_SPLITS];

/* Whether split runs TP4_EXL3's engine (its TP plan, programs and recipes): tp4_exl3, and tp4_a4nx and tp4_fitq,
 * the same engine on an A4NX or a FITQ map. */
bool gpu_split_tp4_exl3_engine(enum gpu_split_code split);

/* The split --placement names, or NULL for a name no split has (and for NULL). */
const struct gpu_split *gpu_split_named(const char *name);

/* With no --card_order, the split's cards in logical order, of the cards_found the backend numbers: a split of
 * MACHINE_CMP_CARDS cards (the TP4 splits without a tail) takes class-80 cards whatever their name, read from their
 * descriptions alone (a PRO is skipped without opening its arena): those with the most memory, the earlier of equal
 * ones, in the backend's order, and STATUS_UNSUPPORTED for fewer than that many; whether the model fits them is the
 * plan's to say. Every other split takes every card, 0 .. cards_found - 1. Refused (STATUS_INVALID_ARGUMENT): a
 * missing argument, or more cards than BACKEND_MAXIMUM_CARDS. The outputs are written only on success. */
MUST_CHECK result_status gpu_split_cards_select(
	const struct gpu_split *split, const struct backend_operations *backend,
	uint32_t cards_found, uint32_t card_order_out[BACKEND_MAXIMUM_CARDS],
	uint32_t *card_count_out);

#endif
