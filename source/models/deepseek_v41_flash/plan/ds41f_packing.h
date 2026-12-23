/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_packing.h: a pipeline plan's routed experts with packed scale codes (--expert_scale_bits,
 * expert_scale_form.h): where each extent of the pack ends up on its card, and the cards' packing behind the load.
 *
 * Contract:
 *   - The loader is untouched: it puts the pack's bytes where the pack's layout says and checks their digests there. A
 *     plan with a packing then holds the placed layout: on each card the extents in the same order, each expert's
 *     extent shorter by what its three matrices save, so that every byte ends up where it was or lower. Every array of
 *     the plan lies behind the placed weights, not behind the pack's.
 *   - An extent is an expert's when it holds three E2M1 matrices of the experts' size, one after another from its first
 *     byte, no other tensor, and lies on a card; what fills its last block is left out. Every other extent keeps the
 *     pack's bytes.
 *   - The experts' kernels read one form (LINEAR_SCALE_FORM), so a plan packs every expert matrix of the original
 *     format or none: with one in host memory, whose slot on the card has the pack's bytes, there is no packing.
 *   - ds41f_packing_run does it once, behind the load and before the state is written: each card takes its extents in
 *     ascending order through a scratch behind the pack's weights (ds41f_packing_arena_bytes counts it), packs the
 *     matrices there (kernel_expert_scales.cu) and compares each with what the pack holds. The expert tables' entries
 *     and the cards' images then name each matrix's form and base. A matrix whose codes do not fit the form is
 *     STATUS_UNSUPPORTED behind one error line that names it, one that is not as it should be STATUS_DEVICE_ERROR; the
 *     arenas' bytes are then unspecified, as after a failed load.
 */
#ifndef DS41F_PACKING_H
#define DS41F_PACKING_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/formats/pack/pack.h"
#include "engine/formats/weights/expert_scale_form.h"
#include "engine/storage/load/loader.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"

struct ds41f_plan;

/* A stretch of a card's weights that moves as one: matrix_count matrices to pack, or none of them (0). */
struct ds41f_move {
	uint64_t from;
	uint64_t to;
	uint64_t byte_count; /* at from */
	uint32_t matrix_count;
	uint32_t first_matrix; /* its first one's number on the card */
};

struct ds41f_packing {
	uint32_t form; /* enum expert_scale_form, a packed one */
	bool is_begun; /* the arenas no longer hold the pack's bytes */
	bool is_done;
	uint64_t pack_byte_count
		[BACKEND_MAXIMUM_CARDS]; /* the weights as the loader puts them */
	uint32_t matrix_count[BACKEND_MAXIMUM_CARDS];
	uint32_t first_move[BACKEND_MAXIMUM_CARDS + 1u];
	struct ds41f_move moves[]; /* card by card, ascending */
};

/* A layout as a plan places its tensors: the pack's own, or the placed one of a packing. */
struct ds41f_placed_layout {
	struct load_layout
		layout; /* its tables are owned with is_expert, else another layout's */
	uint8_t *is_expert; /* per extent: its matrices are packed; NULL without a packing */
	uint32_t form;
};

/* placed_out is layout itself and *packing_out NULL for form EXPERT_SCALE_BYTES and for a layout with no expert of the
 * original format or one that cannot be packed. */
MUST_CHECK result_status ds41f_packing_create(
	const struct pack_record *pack, const struct load_layout *layout,
	uint32_t form, struct ds41f_placed_layout *placed_out,
	struct ds41f_packing **packing_out);
void ds41f_placed_layout_release(struct ds41f_placed_layout *placed);
/* Where the placed layout puts a tensor of the pack: *stored_out, and its form. */
uint32_t ds41f_placed_range(const struct ds41f_placed_layout *placed,
			    const struct pack_tensor *tensor,
			    struct linear_range *stored_out);
/* The least arena of a card: the pack's weights, the kernels' results and the scratch. */
uint64_t ds41f_packing_arena_bytes(const struct ds41f_packing *packing,
				   uint32_t card);
/* The bytes of page-locked staging that ds41f_packing_run needs. */
uint64_t ds41f_packing_staging_bytes(const struct ds41f_packing *packing);
/* staging_is_read: a download began that was not seen to finish. */
MUST_CHECK result_status ds41f_packing_run(
	struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, void *staging,
	uint64_t wait_limit_nanoseconds, bool *staging_is_read);

#endif
