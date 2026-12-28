/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_codebooks: what the kernels of an EXL3 codebook (enum exl3_codebook, exl3_storage.h) can do, a row each. The
 * calls' prepare functions admit a call by it, a layer's entries are chosen by it (exl3_tc_choices.h), and the load
 * lays its matrices on the cards by it. A new codebook on a tensor split is a row here, its weight format's entry
 * (weight_format.c), its storage (exl3_storage.h) and its kernels. Two things a model still asks by name: what it has
 * measured on one GPU split alone (its options' defaults), and which codebook its pipelines' whole experts take.
 */
#ifndef ENGINE_LIBRARY_EXL3_CODEBOOKS_H
#define ENGINE_LIBRARY_EXL3_CODEBOOKS_H

#include <stdbool.h>
#include <stdint.h>

/* A prompt call's INT8 operands (I8X2) */
enum exl3_prompt_planes {
	EXL3_PROMPT_NO_PLANES, /* FP16 alone */
	EXL3_PROMPT_STORED_PLANES, /* over the trellis as stored */
	EXL3_PROMPT_STREAM_PLANES /* over the lane stream, one gate/up operand a row */
};
struct exl3_codebook_kernels {
	const char *part; /* in the kernels' names */
	/* a step's operand forms, bits 1 << enum exl3_tc_form; and where a card holds whole experts
	 * (exl3_moe_geometry.full_slice): 0 none */
	uint32_t step_forms, whole_forms;
	enum exl3_prompt_planes prompt_planes;
	/* I8X2 in the k orders beside the fragment's (enum exl3_tc_k_order), with them shared operand rows and lean
	 * items */
	bool lane_orders;
	bool ring_pointers; /* I8X2's ring steps at running pointers */
	/* both slice widths in one call (exl3_tc_record.rotation), and two slices an item */
	bool slices_in_a_call;
	bool wide_rotation; /* operands at EXL3_FITQ_WIDE_ROTATION */
	bool half_one_block; /* a step's FP16 products at one block a multiprocessor */
	/* a prompt's operand rows with their centre's residual (exl3_tcp_record.operand_residuals) */
	bool row_residuals;
	/* the kernels read a matrix's suh behind its row scales and svh, so that a card may keep one a layer; else
	 * behind its trellis, as the source has it */
	bool suh_last;
	/* a layer may mix experts of two width pairs: served and measured */
	bool mixed_layers;
	bool width_a_job; /* a job names its matrices' widths: a layer mixes any (exl3_layer_widths.h) */
	bool tensor_cores_only; /* none of the other families' products (exl3.h) */
};
/* The codebook's row; NULL for a value that is none */
const struct exl3_codebook_kernels *exl3_codebook_kernels_of(uint32_t codebook);
/* Whether a row's forms (step_forms, whole_forms) hold a form */
bool exl3_codebook_takes(uint32_t forms, uint32_t form);
/* The kernel names' part before the width ("" for mul1); NULL for a value that is no codebook */
const char *exl3_codebook_part(uint32_t codebook);

#endif
