/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_tc_choices: how a layer's matrices lie on a card and which tensor-core MoE entries (struct exl3_tc_entries) its
 * calls take, from the layer's facts and the user's choices. Pure functions: nothing of a model, a plan or a card.
 */
#ifndef ENGINE_LIBRARY_EXL3_TC_CHOICES_H
#define ENGINE_LIBRARY_EXL3_TC_CHOICES_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/library/exl3/exl3_tc.h"

/* A layer as its map holds it */
struct exl3_tc_layer {
	uint32_t codebook;
	uint32_t down_bits_x2; /* the down's width where it differs from the gate and up's; else 0 */
	uint32_t input_rotation; /* exl3_tc_entries.input_rotation */
	uint32_t rotation; /* the calls' (exl3_tc_record.rotation); 0 none */
	bool shared_suh; /* the routed gate and up matrices all hold one suh (exl3_tc_suh_rows_shared) */
	struct exl3_card_order order; /* its matrices on the card */
};
/* What a caller may choose for every layer alike; a choice outside its layer's scope has no effect */
struct exl3_tc_choices {
	/* the decode calls' B operand (enum exl3_tc_form): A4NX's and FITQ's without rotation; FP16 elsewhere */
	uint32_t form;
	uint32_t product_blocks; /* exl3_tc_entries.product_blocks */
	bool group_combine; /* false: the combine a warp a route (exl3_tc_entries.warp_combine) */
	bool a4nx_pointer_steps; /* A4NX's I8X2 products at running pointers */
	/* FITQ's I8X2 products: their k order (enum exl3_tc_k_order), and with a lane order the rest */
	uint32_t k_order;
	bool two_blocks, pointer_passes, lean_items, activate_ahead;
	uint32_t shared_rows; /* exl3_tc_entries.shared_gate_up_rows on a layer of shared_suh */
	/* on shared rows with lean items, below EXL3_TC_INTEGER_SUMS_VALUES: 0 off, 1 the gate/up sums as exact
	 * integers, 2 the down's too, 3 and 4 those with the row table, 5 3 with the TensorFold port's FP32 down sums
	 * at every row (the down's _df from 4 rows on, the combine's _s2f under), 6 to 8 3 with one port node at every
	 * row: the FP32 activation, the down's slice sum rounded once to FP32 or to bf16 */
	uint32_t integer_sums;
	bool down_stash,
		half_activation; /* integer_sums 3: false their fallbacks (EXL3_TC_LEAN_P2_TABLE2_*) */
	/* the prefill calls' operands, by the codebook's planes (enum exl3_prompt_planes): over the lane stream of a
	 * layer of shared rows; over the trellis as stored, without rotation (mul1's). FP16 elsewhere */
	uint32_t prefill_form, mul1_prefill_form;
};
#define EXL3_TC_INTEGER_SUMS_VALUES 9u

/* The order the tensor-parallel load gives a codebook's matrices, the only one its calls are admitted over: the suh
 * where its kernels read it (exl3_codebooks.h), and the trellis repacked where the calls read the lane stream
 * (reads_lane_stream) and the codebook has it */
struct exl3_card_order exl3_card_order_of(uint32_t codebook,
					  bool reads_lane_stream);
/* Whether a rank's experts of both slice widths (rotation: its records', 0 none) run a call a slice width: where the
 * codebook's calls take one, or the trellises are repacked, since the lane orders have one a call */
bool exl3_tc_slices_part(uint32_t codebook, struct exl3_card_order order,
			 uint32_t rotation);
/* The entries of a layer's decode calls */
struct exl3_tc_entries
exl3_tc_decode_entries(const struct exl3_tc_layer *layer,
		       const struct exl3_tc_choices *choices);
/* The entries of its prefill calls: the lane stream's where the load repacked the trellis; shared_gate_up_rows other
 * than 0 for the record's (exl3_tcp_record.shared_gate_up_rows) */
struct exl3_tc_entries
exl3_tc_prefill_entries(const struct exl3_tc_layer *layer,
			const struct exl3_tc_choices *choices);

#endif
