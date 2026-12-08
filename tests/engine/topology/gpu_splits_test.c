/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* gpu_splits.h's table and lookup: every code's row, its name found again, the shapes' groups and the families. */
#include <stdio.h>
#include <string.h>

#include "engine/topology/gpu_splits.h"
#include "engine/topology/machine_topology.h"

static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

int main(void)
{
	static const char *const names[GPU_SPLITS] = { "pp5",
						       "tp5",
						       "tp4_pro",
						       "tp2_pp2_pro",
						       "tp2_single_single_pro",
						       "tp4_exl3",
						       "tp4_a4nx",
						       "tp4_fitq",
						       "pp5_a4nx" };
	for (uint32_t split = 0; split < GPU_SPLITS; split++) {
		const struct gpu_split *const row = &gpu_splits[split];
		expect(row->name != NULL &&
			       strcmp(row->name, names[split]) == 0 &&
			       gpu_split_named(names[split]) == row,
		       "each code's row has --placement's name, which finds it");
		expect(row->card_count == MACHINE_MOST_CARDS ||
			       row->card_count == MACHINE_CMP_CARDS,
		       "a split spans the machine's cards, or its CMPs");
		expect(row->group_ranks == 0 ||
			       (row->shape == GPU_SPLIT_TENSOR &&
				row->card_count >= row->group_ranks &&
				(row->group_ranks == GPU_SPLIT_TP2_RANKS ||
				 row->group_ranks == GPU_SPLIT_TP4_RANKS)),
		       "only a tensor split has rank groups, of two or four ranks");
		expect(row->weights_family ==
			       (gpu_split_tp4_exl3_engine(
					(enum gpu_split_code)split) ||
						split == GPU_SPLIT_PP5_A4NX ?
					WEIGHTS_EXL3 :
					WEIGHTS_ORIGINAL),
		       "TP4_EXL3, TP4_A4NX, TP4_FITQ and PP5_A4NX alone serve the EXL3 maps");
		expect(row->a4nx_map == (split == GPU_SPLIT_TP4_A4NX ||
					 split == GPU_SPLIT_PP5_A4NX),
		       "TP4_A4NX and PP5_A4NX alone serve an A4NX map only");
		expect(row->fitq_map == (split == GPU_SPLIT_TP4_FITQ),
		       "TP4_FITQ alone serves a FITQ map only");
		expect(!row->tail_on_pro ||
			       (row->shape == GPU_SPLIT_TENSOR &&
				row->card_count == MACHINE_MOST_CARDS),
		       "a tail on the PRO is a tensor split's over every card");
	}
	expect(gpu_splits[GPU_SPLIT_PP5_A4NX].shape == GPU_SPLIT_PIPELINE &&
		       !gpu_split_tp4_exl3_engine(GPU_SPLIT_PP5_A4NX),
	       "PP5_A4NX is a pipeline split, not TP4_EXL3's engine");
	expect(gpu_splits[GPU_SPLIT_PP5].shape == GPU_SPLIT_PIPELINE &&
		       gpu_splits[GPU_SPLIT_TP5].group_ranks == 0 &&
		       gpu_splits[GPU_SPLIT_TP4_PRO].group_ranks ==
			       GPU_SPLIT_TP4_RANKS &&
		       gpu_splits[GPU_SPLIT_TP2_PP2_PRO].group_ranks ==
			       GPU_SPLIT_TP2_RANKS,
	       "PP5 is the pipeline, TP5 has no group, TP4_PRO's are four ranks and TP2_PP2_PRO's two");
	expect(gpu_split_named(NULL) == NULL && gpu_split_named("") == NULL &&
		       gpu_split_named("PP5") == NULL &&
		       gpu_split_named("pp5 ") == NULL &&
		       gpu_split_named("tp4") == NULL,
	       "no other name, and no NULL, names a split");
	(void)printf("%s\n", failures == 0 ? "gpu_splits_test: PASS" :
					     "gpu_splits_test: FAIL");
	return failures == 0 ? 0 : 1;
}
