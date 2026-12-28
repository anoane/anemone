/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * expert_scale_form.h: how a routed expert's E2M1 matrix keeps its scale codes on a card. C11 and CUDA.
 *
 * Contract:
 *   - A matrix of a pack keeps a scale code (E8M0) in a byte: weight_format_seam.h, a word [tile][load][g] of the four
 *     codes of lane group g. That is form 0.
 *   - The packed form 1 keeps code - base in 4 bits, base a code of the matrix's own. A word then holds the codes of
 *     two adjacent lane groups: code i (byte i of the pack's word) of lane group g is at bit 8 i + 4 (g mod 2). A
 *     tile's load has 16 bytes, not 32. The weights before the scales are the pack's.
 *   - An expert table's entry names the form: a matrix's offset is a multiple of WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES,
 *     whose lowest bits hold the form (bits 0 and 1) and base - EXPERT_SCALE_BASE_SMALLEST (bits 2 to 5). An entry
 *     without them is form 0's.
 *   - Form 2 is no packing of an E2M1 matrix: a FITQ 2.0 matrix, whose code (its stored width less one, exl3_storage.h
 *     EXL3_FITQ2_WIDTHS) stands in the base's bits, so that a job names it with the matrix.
 */
#ifndef EXPERT_SCALE_FORM_H
#define EXPERT_SCALE_FORM_H

#include <stdint.h>

#define EXPERT_SCALE_FORM_MASK 63u /* of an entry: the form and the base */
#define EXPERT_SCALE_GROUPS_MASK 3u
#define EXPERT_SCALE_BASE_SHIFT 2u
/* a base is 108 to 123: the least codes of the official 1214 weights' 47,232 experts' matrices are 111 to 121, and no
 * matrix's codes span more than 13 */
#define EXPERT_SCALE_BASE_SMALLEST 108u
#define EXPERT_SCALE_BASE_LARGEST     \
	(EXPERT_SCALE_BASE_SMALLEST + \
	 (EXPERT_SCALE_FORM_MASK >> EXPERT_SCALE_BASE_SHIFT))
#define EXPERT_SCALE_EVERY_BYTE 0x01010101u
#define EXPERT_SCALE_VALUES 32u /* a scale code's weights */
#define EXPERT_SCALE_CODE_BITS 8u /* in form 0 */

enum expert_scale_form {
	EXPERT_SCALE_BYTES = 0,
	EXPERT_SCALE_NIBBLES = 1,
	EXPERT_SCALE_CODED = 2
};

/* Of a table's entry (uint64): where its matrix begins, its form, and whether its low bits name a form at all */
#define EXPERT_SCALE_MATRIX_OFFSET(entry) \
	((entry) & ~(uint64_t)EXPERT_SCALE_FORM_MASK)
#define EXPERT_SCALE_FORM_OF(entry) \
	((uint32_t)(entry) & EXPERT_SCALE_GROUPS_MASK)
#define EXPERT_SCALE_ENTRY_IS_NAMED(entry)                           \
	(((entry) & EXPERT_SCALE_FORM_MASK) == EXPERT_SCALE_BYTES || \
	 EXPERT_SCALE_FORM_OF(entry) == EXPERT_SCALE_NIBBLES ||      \
	 EXPERT_SCALE_FORM_OF(entry) == EXPERT_SCALE_CODED)
/* The entry of a coded matrix at offset, and the code of one */
#define EXPERT_SCALE_CODED_ENTRY(offset, code)               \
	((uint64_t)(offset) | (uint64_t)EXPERT_SCALE_CODED | \
	 (uint64_t)(code) << EXPERT_SCALE_BASE_SHIFT)
#define EXPERT_SCALE_ENTRY_CODE(entry)                   \
	(((uint32_t)(entry) & EXPERT_SCALE_FORM_MASK) >> \
	 EXPERT_SCALE_BASE_SHIFT)
/* The entry of a matrix at offset, base its codes' (0 where it is not known yet) */
#define EXPERT_SCALE_ENTRY(offset, form, base)                    \
	((uint64_t)(offset) | (uint64_t)(form) |                  \
	 (uint64_t)((base) > EXPERT_SCALE_BASE_SMALLEST ?         \
			    (base) - EXPERT_SCALE_BASE_SMALLEST : \
			    0u)                                   \
		 << EXPERT_SCALE_BASE_SHIFT)
#define EXPERT_SCALE_ENTRY_BASE(entry)                    \
	(EXPERT_SCALE_BASE_SMALLEST +                     \
	 (((uint32_t)(entry) & EXPERT_SCALE_FORM_MASK) >> \
	  EXPERT_SCALE_BASE_SHIFT))
/* What a matrix of value_count weights takes less in a form than in form 0 */
#define EXPERT_SCALE_SAVED_BYTES(value_count, form)      \
	((uint64_t)(value_count) / EXPERT_SCALE_VALUES - \
	 ((uint64_t)(value_count) / EXPERT_SCALE_VALUES >> (form)))

#endif
