/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * gpu_splits.c: the GPU splits' table, in the codes' order, and the lookup by --placement's name.
 */
#include "gpu_splits.h"

#include <stddef.h>
#include <string.h>

#include "machine_topology.h"

const struct gpu_split gpu_splits[GPU_SPLITS] = {
	[GPU_SPLIT_PP5] = { .name = "pp5",
			    .shape = GPU_SPLIT_PIPELINE,
			    .card_count = MACHINE_MOST_CARDS,
			    .weights_family = WEIGHTS_ORIGINAL },
	[GPU_SPLIT_TP5] = { .name = "tp5",
			    .shape = GPU_SPLIT_TENSOR,
			    .card_count = MACHINE_MOST_CARDS,
			    .weights_family = WEIGHTS_ORIGINAL },
	[GPU_SPLIT_TP4_PRO] = { .name = "tp4_pro",
				.shape = GPU_SPLIT_TENSOR,
				.card_count = MACHINE_MOST_CARDS,
				.group_ranks = GPU_SPLIT_TP4_RANKS,
				.tail_on_pro = true,
				.weights_family = WEIGHTS_ORIGINAL },
	[GPU_SPLIT_TP2_PP2_PRO] = { .name = "tp2_pp2_pro",
				    .shape = GPU_SPLIT_TENSOR,
				    .card_count = MACHINE_MOST_CARDS,
				    .group_ranks = GPU_SPLIT_TP2_RANKS,
				    .tail_on_pro = true,
				    .weights_family = WEIGHTS_ORIGINAL },
	[GPU_SPLIT_TP2_SINGLE_SINGLE_PRO] = { .name = "tp2_single_single_pro",
					      .shape = GPU_SPLIT_TENSOR,
					      .card_count = MACHINE_MOST_CARDS,
					      .group_ranks =
						      GPU_SPLIT_TP2_RANKS,
					      .tail_on_pro = true,
					      .weights_family =
						      WEIGHTS_ORIGINAL },
	[GPU_SPLIT_TP4_EXL3] = { .name = "tp4_exl3",
				 .shape = GPU_SPLIT_TENSOR,
				 .card_count = MACHINE_CMP_CARDS,
				 .group_ranks = GPU_SPLIT_TP4_RANKS,
				 .weights_family = WEIGHTS_EXL3,
				 .map_format = WEIGHT_FORMAT_EXL3 },
	[GPU_SPLIT_TP4_A4NX] = { .name = "tp4_a4nx",
				 .shape = GPU_SPLIT_TENSOR,
				 .card_count = MACHINE_CMP_CARDS,
				 .group_ranks = GPU_SPLIT_TP4_RANKS,
				 .weights_family = WEIGHTS_EXL3,
				 .map_format = WEIGHT_FORMAT_EXL3_A4NX,
				 .map_name = "a4nx",
				 .map_is_opt_in = true,
				 .original_layers = ORIGINAL_LAYERS_ADMITTED },
	[GPU_SPLIT_TP4_FITQ] = { .name = "tp4_fitq",
				 .shape = GPU_SPLIT_TENSOR,
				 .card_count = MACHINE_CMP_CARDS,
				 .group_ranks = GPU_SPLIT_TP4_RANKS,
				 .weights_family = WEIGHTS_EXL3,
				 .map_format = WEIGHT_FORMAT_EXL3_FITQ,
				 .map_name = "fitq",
				 .map_is_opt_in = true,
				 .original_layers = ORIGINAL_LAYERS_ADMITTED },
	/* PP5 over a hybrid map: the CMPs' layers A4NX, the PRO's in the original format (its original_layers) */
	[GPU_SPLIT_PP5_A4NX] = { .name = "pp5_a4nx",
				 .shape = GPU_SPLIT_PIPELINE,
				 .card_count = MACHINE_MOST_CARDS,
				 .weights_family = WEIGHTS_EXL3,
				 .map_format = WEIGHT_FORMAT_EXL3_A4NX,
				 .map_name = "pp5_a4nx",
				 .map_is_opt_in = true,
				 .original_layers = ORIGINAL_LAYERS_NEEDED },
	/* both over one FITQ 2.0 folder beside the original weights; PP5's PRO keeps the original format */
	[GPU_SPLIT_TP4_FITQ2] = { .name = "tp4_fitq2",
				  .shape = GPU_SPLIT_TENSOR,
				  .card_count = MACHINE_CMP_CARDS,
				  .group_ranks = GPU_SPLIT_TP4_RANKS,
				  .weights_family = WEIGHTS_FITQ2,
				  .map_format = WEIGHT_FORMAT_FITQ2,
				  .original_layers = ORIGINAL_LAYERS_ADMITTED,
				  .axes_of = "tp4_fitq" },
	[GPU_SPLIT_PP5_FITQ2] = { .name = "pp5_fitq2",
				  .shape = GPU_SPLIT_PIPELINE,
				  .card_count = MACHINE_MOST_CARDS,
				  .weights_family = WEIGHTS_FITQ2,
				  .map_format = WEIGHT_FORMAT_FITQ2,
				  .original_layers = ORIGINAL_LAYERS_NEEDED,
				  .axes_of = "pp5_a4nx" },
	/* no PRO: every layer's experts from the folder unless --fitq2_original_from keeps some; NEEDED for the
	 * layouts of its own, which a map's original tail and width choose */
	[GPU_SPLIT_PP4_FITQ2] = { .name = "pp4_fitq2",
				  .shape = GPU_SPLIT_PIPELINE,
				  .card_count = MACHINE_CMP_CARDS,
				  .weights_family = WEIGHTS_FITQ2,
				  .map_format = WEIGHT_FORMAT_FITQ2,
				  .original_layers = ORIGINAL_LAYERS_NEEDED,
				  .axes_of = "pp5_a4nx" },
};

bool gpu_split_tp4_exl3_engine(enum gpu_split_code split)
{
	return split < GPU_SPLITS &&
	       gpu_splits[split].shape == GPU_SPLIT_TENSOR &&
	       gpu_splits[split].map_format != WEIGHT_FORMAT_NONE;
}

const struct gpu_split *gpu_split_named(const char *name)
{
	for (uint32_t split = 0; name != NULL && split < GPU_SPLITS; split++)
		if (strcmp(name, gpu_splits[split].name) == 0)
			return &gpu_splits[split];
	return NULL;
}

result_status gpu_split_cards_select(
	const struct gpu_split *split, const struct backend_operations *backend,
	uint32_t cards_found, uint32_t card_order_out[BACKEND_MAXIMUM_CARDS],
	uint32_t *card_count_out)
{
	if (split == NULL || backend == NULL || card_order_out == NULL ||
	    card_count_out == NULL || cards_found > BACKEND_MAXIMUM_CARDS)
		return STATUS_INVALID_ARGUMENT;
	if (split->card_count != MACHINE_CMP_CARDS) {
		for (uint32_t card = 0; card < cards_found; card++)
			card_order_out[card] = card;
		*card_count_out = cards_found;
		return STATUS_OK;
	}
	/* the four class-80 cards with the most memory, the earlier of equal ones, kept in the backend's order */
	uint32_t selected[MACHINE_CMP_CARDS + 1u], count = 0;
	uint64_t memory[MACHINE_CMP_CARDS + 1u];
	for (uint32_t ordinal = 0; ordinal < cards_found; ordinal++) {
		struct card_description_record description = { 0 };
		const result_status status =
			backend->card_describe(ordinal, &description);
		if (status != STATUS_OK)
			return status;
		if (description.arithmetic_class != ARITHMETIC_CLASS_SM_80)
			continue;
		selected[count] = ordinal;
		memory[count++] = description.memory_total_bytes;
		if (count <= MACHINE_CMP_CARDS)
			continue;
		uint32_t least = 0;
		for (uint32_t place = 1; place < count; place++)
			least = memory[place] <= memory[least] ? place : least;
		count--;
		for (uint32_t place = least; place < count; place++) {
			selected[place] = selected[place + 1u];
			memory[place] = memory[place + 1u];
		}
	}
	if (count != MACHINE_CMP_CARDS)
		return STATUS_UNSUPPORTED;
	(void)memcpy(card_order_out, selected,
		     MACHINE_CMP_CARDS * sizeof(*selected));
	*card_count_out = count;
	return STATUS_OK;
}
