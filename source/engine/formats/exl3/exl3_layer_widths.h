/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_layer_widths: the stored widths of a layer's routed experts in an EXL3 map. An expert has a pair of them: its
 * gate and up matrices' one width and its down matrix's. A layer holds a short list of different pairs, in the order
 * its experts first hold them, and each expert's place in it. Who runs the layer reads the list and asks for no
 * width by name; nothing here is of a model.
 */
#ifndef EXL3_LAYER_WIDTHS_H
#define EXL3_LAYER_WIDTHS_H

#include <stdbool.h>
#include <stdint.h>

#define EXL3_LAYER_MOST_EXPERTS 384u
/* the pairs a layer may hold in this build: a call each (engine/library/moe/moe_groups_records.h MOE_GROUPS); where a
 * job names its matrices' widths and one call runs them all, every pair the format has (EXL3_FITQ2_WIDTHS) */
#define EXL3_LAYER_GROUP_PAIRS 2u
#define EXL3_LAYER_JOB_WIDTHS 16u
#define EXL3_LAYER_WIDTH_PAIRS (EXL3_LAYER_JOB_WIDTHS * EXL3_LAYER_JOB_WIDTHS)

struct exl3_width_pair {
	uint32_t gate_up, down; /* stored widths (exl3_records.h) */
};
struct exl3_layer_widths {
	uint32_t pair_count; /* 0: no layer of a map */
	bool is_width_a_job; /* its kernels' (exl3_codebooks.h width_a_job), set before the first pair */
	struct exl3_width_pair pairs
		[EXL3_LAYER_WIDTH_PAIRS]; /* the first pair_count; the others zero */
	uint8_t pair_of[EXL3_LAYER_MOST_EXPERTS]; /* each expert's place in pairs */
};

/* The expert's pair, added to the list where the layer does not hold it yet; false, and nothing changed, where the list
 * is full (EXL3_LAYER_GROUP_PAIRS, or EXL3_LAYER_WIDTH_PAIRS with a width a job) or the expert is past its places */
bool exl3_layer_widths_add(struct exl3_layer_widths *widths, uint32_t expert,
			   struct exl3_width_pair pair);
/* A bit an expert, set for the experts of pairs[pair], into mask[words]. An expert the layer does not have counts as
 * the first pair's. */
void exl3_layer_widths_mask(const struct exl3_layer_widths *widths,
			    uint32_t pair, uint64_t *mask, uint32_t words);
/* The narrowest pair's widths, each kind for itself; zeros where the layer holds none */
struct exl3_width_pair
exl3_layer_widths_least(const struct exl3_layer_widths *widths);
bool exl3_layer_widths_equal(const struct exl3_layer_widths *one,
			     const struct exl3_layer_widths *other);

#endif
