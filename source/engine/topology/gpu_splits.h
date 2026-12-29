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
#include "engine/formats/weights/weight_format_seam.h"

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
	GPU_SPLIT_TP4_FITQ2, /* TP4_EXL3's engine over a FITQ 2.0 folder (owner, 26 Dec 2026) */
	GPU_SPLIT_PP5_FITQ2, /* PP5 with the CMPs' layers from a FITQ 2.0 folder (owner, 26 Dec 2026) */
	GPU_SPLIT_PP4_FITQ2, /* the same pipeline over the four CMPs alone, no PRO (28 Dec 2026) */
	GPU_SPLITS /* the splits' count: a row each in gpu_splits[], in the codes' order */
};
#define GPU_SPLIT_PIPELINE 0u /* layers in sequence over the cards */
#define GPU_SPLIT_TENSOR \
	1u /* tensor-parallel rank groups, then a tail stage on the PRO when the split has one */
#define GPU_SPLIT_TP2_RANKS 2u /* a TP2 group's ranks */
#define GPU_SPLIT_TP4_RANKS 4u /* a TP4 group's ranks */

/* What a split does with a hybrid map, whose original_layers keep the original format: refuse it (the splits of the
 * original pack too), take it, or take no other map (its PRO has no kernels for the map's format) */
enum split_original_layers {
	ORIGINAL_LAYERS_REFUSED,
	ORIGINAL_LAYERS_ADMITTED,
	ORIGINAL_LAYERS_NEEDED
};

/* The pack family a split serves (--weights; unset: the split's own): the original pack, the EXL3 maps, or a FITQ 2.0
 * folder beside the original pack (--fitq2_dir) */
enum weights_family {
	WEIGHTS_UNSET,
	WEIGHTS_ORIGINAL,
	WEIGHTS_EXL3,
	WEIGHTS_FITQ2
};

struct gpu_split {
	const char *
		name; /* --placement's value: "pp5", "tp4_pro", "tp4_exl3", ... */
	uint32_t shape; /* GPU_SPLIT_PIPELINE or GPU_SPLIT_TENSOR */
	/* MACHINE_MOST_CARDS, or MACHINE_CMP_CARDS: four class-80 cards alone, the TP4 map splits' and PP4_FITQ2's */
	uint32_t card_count;
	/* a tensor split's rank group, GPU_SPLIT_TP2_RANKS or GPU_SPLIT_TP4_RANKS; 0 on the pipeline split, and on tp5,
	 * whose design this build does not hold (its policy refuses it) */
	uint32_t group_ranks;
	bool tail_on_pro; /* a tail stage, the head and the draft on the PRO card */
	enum weights_family weights_family; /* any but WEIGHTS_UNSET */
	/* of the EXL3 family and the FITQ2 one: the format of the maps it serves (its codebook's entry,
	 * weight_format_seam.h) and of no other codebook; WEIGHT_FORMAT_NONE on the original pack's splits */
	enum weight_format_code map_format;
	/* its map's name in the model folder without an --exl3_map, before the suffix; NULL: --exl3_map's default */
	const char *map_name;
	/* its choice is the map's opt-in (its help states the measured quality); false: the map's own record decides */
	bool map_is_opt_in;
	enum split_original_layers original_layers;
	/* the split whose axis rows it takes (--category and the others) in place of its own; NULL: it has its own. Of
	 * rows for another count of cards it takes no word that names cards (--card_order, --layout) */
	const char *axes_of;
};

extern const struct gpu_split gpu_splits[GPU_SPLITS];

/* Whether split runs TP4_EXL3's engine (its TP plan, programs and recipes): a tensor split of a map, whatever its
 * format: tp4_exl3, tp4_a4nx, tp4_fitq and tp4_fitq2. */
bool gpu_split_tp4_exl3_engine(enum gpu_split_code split);

/* The split --placement names, or NULL for a name no split has (and for NULL). */
const struct gpu_split *gpu_split_named(const char *name);

/* With no --card_order, the split's cards in logical order, of the cards_found the backend numbers: a split of
 * MACHINE_CMP_CARDS cards (the TP4 splits without a tail, PP4_FITQ2) takes class-80 cards whatever their name, read
 * from their descriptions alone (a PRO is skipped without opening its arena): those with the most memory, the earlier
 * of equal ones, in the backend's order, and STATUS_UNSUPPORTED for fewer than that many; whether the model fits them
 * is the plan's to say. Every other split takes every card, 0 .. cards_found - 1. Refused (STATUS_INVALID_ARGUMENT): a
 * missing argument, or more cards than BACKEND_MAXIMUM_CARDS. The outputs are written only on success. */
MUST_CHECK result_status gpu_split_cards_select(
	const struct gpu_split *split, const struct backend_operations *backend,
	uint32_t cards_found, uint32_t card_order_out[BACKEND_MAXIMUM_CARDS],
	uint32_t *card_count_out);

#endif
