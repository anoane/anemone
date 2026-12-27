/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <stddef.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_codebooks.h"
#include "engine/library/exl3/exl3_tc_choices.h"

/* integer_sums' pointer passes (exl3_tc.h); 0 the lean items alone */
static const uint32_t integer_pointers[EXL3_TC_INTEGER_SUMS_VALUES] = {
	EXL3_TC_LEAN_ITEMS,
	EXL3_TC_LEAN_INTEGER_SUMS,
	EXL3_TC_LEAN_INTEGER_DOWN,
	EXL3_TC_LEAN_P2_TABLE2,
	EXL3_TC_LEAN_P2_TABLE2_INTEGER_DOWN,
	EXL3_TC_LEAN_PORT_BANDS,
	EXL3_TC_LEAN_PORT_ACTIVATION,
	EXL3_TC_LEAN_PORT_DOWN_FLOAT,
	EXL3_TC_LEAN_PORT_DOWN_BF16
};

struct exl3_card_order exl3_card_order_of(uint32_t codebook,
					  bool reads_lane_stream)
{
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(codebook);
	return (struct exl3_card_order){
		.suh_last = kernels != NULL && kernels->suh_last ? 1u : 0u,
		.lane_stream = kernels != NULL && kernels->lane_orders &&
					       reads_lane_stream ?
				       1u :
				       0u
	};
}

bool exl3_tc_slices_part(uint32_t codebook, struct exl3_card_order order,
			 uint32_t rotation)
{
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(codebook);
	return rotation != 0u && kernels != NULL &&
	       (!kernels->slices_in_a_call || order.lane_stream != 0u);
}

static uint32_t lean_pointer(const struct exl3_tc_choices *choices,
			     uint32_t shared_rows)
{
	const uint32_t pointer =
		integer_pointers[shared_rows != 0 ? choices->integer_sums : 0u];
	if (pointer != EXL3_TC_LEAN_P2_TABLE2)
		return pointer;
	if (!choices->down_stash)
		return choices->half_activation ?
			       EXL3_TC_LEAN_P2_TABLE2_PLAIN_STORES :
			       EXL3_TC_LEAN_P2_TABLE2_PLAIN_ONE_WARP;
	return choices->half_activation ? pointer :
					  EXL3_TC_LEAN_P2_TABLE2_ONE_WARP;
}

/* FP16 in the fragment order, the trellis as stored: every codebook's */
static struct exl3_tc_entries base_entries(const struct exl3_tc_layer *layer)
{
	return (struct exl3_tc_entries){ .codebook = layer->codebook,
					 .form = EXL3_TC_FORM_F16,
					 .down_bits_x2 = layer->down_bits_x2,
					 .k_order = EXL3_TC_FRAGMENT_ORDER,
					 .input_rotation =
						 layer->input_rotation,
					 .order = layer->order };
}

struct exl3_tc_entries
exl3_tc_decode_entries(const struct exl3_tc_layer *layer,
		       const struct exl3_tc_choices *choices)
{
	struct exl3_tc_entries entries = base_entries(layer);
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(layer->codebook);
	if (kernels == NULL)
		return entries;
	/* a form the codebook has, without rotation; I8_SPLIT is I8 where it has no split of its own; else FP16 */
	const uint32_t form =
		choices->form == EXL3_TC_FORM_I8_SPLIT &&
				!exl3_codebook_takes(kernels->step_forms,
						     EXL3_TC_FORM_I8_SPLIT) ?
			EXL3_TC_FORM_I8 :
			choices->form;
	if (layer->rotation == 0 &&
	    exl3_codebook_takes(kernels->step_forms, form))
		entries.form = form;
	entries.two_blocks = choices->two_blocks ? 1u : 0u;
	entries.warp_combine = choices->group_combine ? 0u : 1u;
	entries.product_blocks = choices->product_blocks;
	if (!kernels->lane_orders) {
		entries.pointer_passes = choices->a4nx_pointer_steps ? 1u : 0u;
		return entries;
	}
	if (entries.form == EXL3_TC_FORM_I8X2)
		entries.k_order = choices->k_order;
	const bool stream = entries.k_order == EXL3_TC_LANE_STREAM,
		   lanes = stream || entries.k_order == EXL3_TC_LANE_TILES;
	entries.shared_gate_up_rows =
		lanes && layer->shared_suh ? choices->shared_rows : 0u;
	entries.activate_ahead = lanes && choices->activate_ahead ? 1u : 0u;
	entries.pointer_passes =
		!choices->pointer_passes ?
			0u :
		stream && choices->two_blocks && choices->lean_items ?
			lean_pointer(choices, entries.shared_gate_up_rows) :
			1u;
	return entries;
}

struct exl3_tc_entries
exl3_tc_prefill_entries(const struct exl3_tc_layer *layer,
			const struct exl3_tc_choices *choices)
{
	struct exl3_tc_entries entries = base_entries(layer);
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(layer->codebook);
	entries.shared_gate_up_rows = layer->order.suh_last != 0 &&
						      layer->shared_suh ?
					      choices->shared_rows :
					      0u;
	if (layer->order.lane_stream != 0) {
		entries.k_order = EXL3_TC_LANE_STREAM;
		if (entries.shared_gate_up_rows != 0 && kernels != NULL &&
		    kernels->prompt_planes == EXL3_PROMPT_STREAM_PLANES)
			entries.form = choices->prefill_form;
	} else if (kernels != NULL &&
		   kernels->prompt_planes == EXL3_PROMPT_STORED_PLANES &&
		   layer->rotation == 0) {
		entries.form = choices->mul1_prefill_form;
	}
	return entries;
}
