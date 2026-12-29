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
						       "pp5_a4nx",
						       "tp4_fitq2",
						       "pp5_fitq2",
						       "pp4_fitq2" };
	for (uint32_t split = 0; split < GPU_SPLITS; split++) {
		const struct gpu_split *const row = &gpu_splits[split];
		const bool is_fitq2 = split == GPU_SPLIT_TP4_FITQ2 ||
				      split == GPU_SPLIT_PP5_FITQ2 ||
				      split == GPU_SPLIT_PP4_FITQ2;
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
			       (is_fitq2 ? WEIGHTS_FITQ2 :
				gpu_split_tp4_exl3_engine(
					(enum gpu_split_code)split) ||
						split == GPU_SPLIT_PP5_A4NX ?
					   WEIGHTS_EXL3 :
					   WEIGHTS_ORIGINAL),
		       "TP4_EXL3, TP4_A4NX, TP4_FITQ and PP5_A4NX alone serve the EXL3 maps, TP4_FITQ2, PP5_FITQ2 and "
		       "PP4_FITQ2 a FITQ 2.0 folder");
		const enum weight_format_code map_format =
			split == GPU_SPLIT_TP4_EXL3 ? WEIGHT_FORMAT_EXL3 :
			split == GPU_SPLIT_TP4_FITQ ? WEIGHT_FORMAT_EXL3_FITQ :
			is_fitq2		    ? WEIGHT_FORMAT_FITQ2 :
			split == GPU_SPLIT_TP4_A4NX ||
					split == GPU_SPLIT_PP5_A4NX ?
				   WEIGHT_FORMAT_EXL3_A4NX :
				   WEIGHT_FORMAT_NONE;
		expect(row->map_format == map_format,
		       "TP4_EXL3 serves mul1 maps, TP4_A4NX and PP5_A4NX A4NX maps, TP4_FITQ FITQ maps, the FITQ2 "
		       "splits FITQ 2.0 folders, no other any");
		expect((row->map_format != WEIGHT_FORMAT_NONE) ==
			       (row->weights_family != WEIGHTS_ORIGINAL),
		       "the splits of the original weights alone serve no map's format");
		const struct weight_format_operations *const format =
			weight_format_operations_of(row->map_format);
		expect(map_format == WEIGHT_FORMAT_NONE || is_fitq2 ||
			       (format != NULL && format->map_word != NULL &&
				format->map_title != NULL &&
				format->input_rotation == 0),
		       "a split's map format is one a descriptor names, its codebook's own");
		const bool opts_in = map_format != WEIGHT_FORMAT_NONE &&
				     map_format != WEIGHT_FORMAT_EXL3 &&
				     !is_fitq2;
		expect(row->map_is_opt_in == opts_in &&
			       (row->map_name != NULL) == opts_in,
		       "the A4NX and FITQ splits' choice is their maps' opt-in, each with a map name of its own");
		expect(row->original_layers ==
			       (split == GPU_SPLIT_PP5_A4NX ||
						split == GPU_SPLIT_PP5_FITQ2 ||
						split == GPU_SPLIT_PP4_FITQ2 ?
					ORIGINAL_LAYERS_NEEDED :
				opts_in || is_fitq2 ? ORIGINAL_LAYERS_ADMITTED :
						      ORIGINAL_LAYERS_REFUSED),
		       "those splits take layers of the original weights, the pipelines ask for a layout by them");
		const struct gpu_split *const axes =
			row->axes_of != NULL ? gpu_split_named(row->axes_of) :
					       row;
		expect(is_fitq2 == (row->axes_of != NULL) && axes != NULL &&
			       axes->axes_of == NULL &&
			       axes->shape == row->shape &&
			       (axes->card_count == row->card_count ||
				split == GPU_SPLIT_PP4_FITQ2),
		       "a split that takes another's axis rows takes those of one of its own shape, which has rows; "
		       "PP4_FITQ2 alone those of a split with more cards");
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
