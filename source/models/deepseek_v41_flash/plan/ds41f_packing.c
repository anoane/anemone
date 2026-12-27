/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_packing.c: the placed layout of a plan with packed expert scales, and the packing. Contract: ds41f_packing.h.
 */
#include "ds41f_packing.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "common/checked_size.h"
#include "common/hooks.h"
#include "engine/backend/copy_records.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/library/block_scaled_linear/expert_scales.h"
#include "engine/library/prepare_checks.h"

#include "ds41f_plan.h"

#define EXPERT_VALUES ((uint64_t)DS41F_HIDDEN * DS41F_EXPERT_INNER)
#define E2M1_VALUES_PER_BYTE 2u
#define WEIGHT_BYTES (EXPERT_VALUES / E2M1_VALUES_PER_BYTE)
#define SCALE_BYTES (EXPERT_VALUES / EXPERT_SCALE_VALUES)
#define MATRIX_BYTES (WEIGHT_BYTES + SCALE_BYTES)
#define EXTENT_BYTES    \
	(MATRIX_BYTES * \
	 DS41F_EXPERT_MATRICES) /* an expert's, its last block's fill left out */
#define SCRATCH_MATRICES \
	24u /* ours: what the scratch holds of a move, 143 MiB */
#define PACK_BLOCK_LAUNCHES (1u + EXPERT_SCALES_LAUNCHES)
#define PLAIN_MOVE_LAUNCHES 2u
_Static_assert(MATRIX_BYTES % WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES == 0 &&
		       SCRATCH_MATRICES % DS41F_EXPERT_MATRICES == 0,
	       "an expert's matrices lie one after another");

static uint64_t whole_blocks(uint64_t byte_count)
{
	return (byte_count + PACK_BLOCK_BYTES - 1u) / PACK_BLOCK_BYTES *
	       PACK_BLOCK_BYTES;
}

static uint64_t packed_matrix_bytes(uint32_t form)
{
	return MATRIX_BYTES - EXPERT_SCALE_SAVED_BYTES(EXPERT_VALUES, form);
}

static uint64_t results_offset_of(const struct ds41f_packing *packing,
				  uint32_t card)
{
	return whole_blocks(packing->pack_byte_count[card]);
}

static uint64_t scratch_offset_of(const struct ds41f_packing *packing,
				  uint32_t card)
{
	return results_offset_of(packing, card) +
	       whole_blocks((uint64_t)packing->matrix_count[card] *
			    EXPERT_SCALES_RESULT_BYTES);
}

uint64_t ds41f_packing_arena_bytes(const struct ds41f_packing *packing,
				   uint32_t card)
{
	return packing->matrix_count[card] == 0 ?
		       packing->pack_byte_count[card] :
		       scratch_offset_of(packing, card) +
			       SCRATCH_MATRICES * MATRIX_BYTES;
}

uint64_t ds41f_packing_staging_bytes(const struct ds41f_packing *packing)
{
	uint64_t most = 0;
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++) {
		const uint64_t results = (uint64_t)packing->matrix_count[card] *
					 EXPERT_SCALES_RESULT_BYTES;
		most = results > most ? results : most;
	}
	return most;
}

static bool is_expert_matrix(const struct pack_tensor *tensor)
{
	return tensor->weight_format == WEIGHT_FORMAT_E2M1_SCALED &&
	       tensor->byte_count == MATRIX_BYTES;
}

/* Marks the extents that hold an expert's three matrices and nothing else: each matrix's place gives a bit. Whether
 * there are expert matrices and each lies in a marked extent. */
static bool experts_mark(const struct pack_record *pack,
			 const struct load_layout *layout, uint8_t *is_expert)
{
	const struct pack_extent *const extents = pack_extents_of(pack);
	const struct pack_tensor *const tensors = pack_tensors_of(pack);
	const uint32_t tensor_count = pack_header_of(pack)->tensor_count;
	const uint8_t every = (uint8_t)((1u << DS41F_EXPERT_MATRICES) - 1u),
		      other = (uint8_t)(1u << DS41F_EXPERT_MATRICES);
	for (uint32_t index = 0; index < tensor_count; index++) {
		const struct pack_tensor *const tensor = &tensors[index];
		const uint32_t extent = tensor->extent_index;
		if (extent >= layout->extent_count) {
			continue;
		}
		const uint64_t place =
			tensor->byte_offset_in_extent / MATRIX_BYTES;
		const bool is_matrix =
			is_expert_matrix(tensor) &&
			tensor->byte_offset_in_extent % MATRIX_BYTES == 0 &&
			place < DS41F_EXPERT_MATRICES;
		is_expert[extent] =
			(uint8_t)(is_expert[extent] |
				  (is_matrix ? 1u << place : other));
	}
	for (uint32_t extent = 0; extent < layout->extent_count; extent++) {
		is_expert[extent] =
			is_expert[extent] == every &&
			extents[extent].byte_count >= EXTENT_BYTES &&
			layout->card_of_extent[extent] < layout->card_count;
	}
	uint32_t matrix_count = 0;
	for (uint32_t index = 0; index < tensor_count; index++) {
		const uint32_t extent = tensors[index].extent_index;
		if (!is_expert_matrix(&tensors[index])) {
			continue;
		}
		if (extent >= layout->extent_count || is_expert[extent] == 0) {
			return false;
		}
		matrix_count++;
	}
	return matrix_count != 0;
}

/* One card's extents, in the pack's order, to their places; their moves behind the packing's. */
static void card_place(const struct pack_record *pack,
		       const struct load_layout *layout, uint32_t card,
		       struct ds41f_placed_layout *placed,
		       struct ds41f_packing *packing, uint32_t *move_count)
{
	const struct pack_extent *const extents = pack_extents_of(pack);
	uint64_t next = 0;
	packing->first_move[card] = *move_count;
	for (uint32_t extent = 0; extent < layout->extent_count; extent++) {
		if (layout->card_of_extent[extent] != card) {
			continue;
		}
		const bool is_expert = placed->is_expert[extent] != 0;
		const struct ds41f_move move = {
			.from = layout->byte_offset_of_extent[extent],
			.to = is_expert ? next : whole_blocks(next),
			.byte_count = is_expert ? EXTENT_BYTES :
						  extents[extent].byte_count,
			.matrix_count = is_expert ? DS41F_EXPERT_MATRICES : 0u,
			.first_matrix = packing->matrix_count[card]
		};
		placed->layout.byte_offset_of_extent[extent] = move.to;
		next = move.to +
		       (is_expert ? DS41F_EXPERT_MATRICES *
					    packed_matrix_bytes(placed->form) :
				    move.byte_count);
		packing->matrix_count[card] += move.matrix_count;
		struct ds41f_move *const last =
			*move_count > packing->first_move[card] ?
				&packing->moves[*move_count - 1u] :
				NULL;
		if (!is_expert && move.from == move.to) {
			continue; /* before the card's first expert */
		}
		if (last != NULL && (last->matrix_count != 0) == is_expert &&
		    last->from + last->byte_count == move.from &&
		    last->to + (is_expert ? last->matrix_count *
						    packed_matrix_bytes(
							    placed->form) :
					    last->byte_count) ==
			    move.to) {
			last->byte_count += move.byte_count;
			last->matrix_count += move.matrix_count;
		} else {
			packing->moves[(*move_count)++] = move;
		}
	}
	placed->layout.card_byte_count[card] = whole_blocks(next);
	packing->pack_byte_count[card] = layout->card_byte_count[card];
}

result_status ds41f_packing_create(const struct pack_record *pack,
				   const struct load_layout *layout,
				   uint32_t form,
				   struct ds41f_placed_layout *placed_out,
				   struct ds41f_packing **packing_out)
{
	*placed_out = (struct ds41f_placed_layout){ .layout = *layout };
	*packing_out = NULL;
	if (form == EXPERT_SCALE_BYTES || layout->extent_count == 0) {
		return STATUS_OK;
	}
	const size_t extent_count = layout->extent_count;
	struct ds41f_packing *packing = NULL;
	uint64_t *offsets = NULL;
	uint8_t *const is_expert = FAULT_POINT(model_v41_plan_memory) ?
					   NULL :
					   calloc(extent_count, 1u);
	if (is_expert != NULL) {
		if (!experts_mark(pack, layout, is_expert)) {
			free(is_expert);
			return STATUS_OK;
		}
		offsets = malloc(extent_count * sizeof(*offsets));
		packing = calloc(1, sizeof(*packing) +
					    extent_count *
						    sizeof(packing->moves[0]));
	}
	if (offsets == NULL || packing == NULL) {
		free(is_expert);
		free(offsets);
		free(packing);
		return STATUS_OUT_OF_MEMORY;
	}
	memcpy(offsets, layout->byte_offset_of_extent,
	       extent_count * sizeof(*offsets));
	placed_out->layout.byte_offset_of_extent = offsets;
	placed_out->is_expert = is_expert;
	placed_out->form = form;
	packing->form = form;
	uint32_t move_count = 0;
	for (uint32_t card = 0; card < layout->card_count; card++) {
		card_place(pack, layout, card, placed_out, packing,
			   &move_count);
	}
	for (uint32_t card = layout->card_count; card <= BACKEND_MAXIMUM_CARDS;
	     card++) {
		packing->first_move[card] = move_count;
	}
	*packing_out = packing;
	return STATUS_OK;
}

void ds41f_placed_layout_release(struct ds41f_placed_layout *placed)
{
	if (placed->is_expert != NULL) {
		free(placed->layout.byte_offset_of_extent);
		free(placed->is_expert);
	}
	*placed = (struct ds41f_placed_layout){ 0 };
}

uint32_t ds41f_placed_range(const struct ds41f_placed_layout *placed,
			    const struct pack_tensor *tensor,
			    struct linear_range *stored_out)
{
	const uint64_t start =
		placed->layout.byte_offset_of_extent[tensor->extent_index];
	const bool is_packed = placed->is_expert != NULL &&
			       placed->is_expert[tensor->extent_index] != 0;
	const uint64_t saved =
		is_packed ?
			EXPERT_SCALE_SAVED_BYTES(EXPERT_VALUES, placed->form) :
			0u;
	*stored_out = (struct linear_range){
		size_add(start, tensor->byte_offset_in_extent -
					tensor->byte_offset_in_extent /
						MATRIX_BYTES * saved),
		tensor->byte_count - saved
	};
	return is_packed ? placed->form : (uint32_t)EXPERT_SCALE_BYTES;
}

/* A copy inside the card's arena by its copy engine. */
static void copy_fill(struct kernel_launch *launch, uint64_t from, uint64_t to,
		      uint64_t byte_count)
{
	const struct exchange_copy_arguments record = {
		.source = { EXCHANGE_OWN_ARENA, from },
		.destination = { EXCHANGE_OWN_ARENA, to },
		.byte_count = byte_count
	};
	prepare_launch_fill(launch, BACKEND_COPY, 1, 1, 1, 0, &record,
			    sizeof(record));
}

/* Queues a move's launches: a scratch of it at a time, each whole before the next one's bytes are written over. */
MUST_CHECK static result_status
move_run(const struct ds41f_packing *packing, uint32_t card_index,
	 const struct ds41f_move *move, uint64_t arena_byte_count,
	 const struct expert_scales_kernels *kernels,
	 const struct backend_operations *backend, struct device_card *card)
{
	const uint64_t scratch = scratch_offset_of(packing, card_index),
		       scratch_bytes = SCRATCH_MATRICES * MATRIX_BYTES;
	struct kernel_launch launches[PACK_BLOCK_LAUNCHES];
	result_status status = STATUS_OK;
	for (uint64_t done = 0; done < move->byte_count && status == STATUS_OK;
	     done += scratch_bytes) {
		const uint64_t byte_count = move->byte_count - done <
							    scratch_bytes ?
						    move->byte_count - done :
						    scratch_bytes;
		copy_fill(&launches[0], move->from + done, scratch, byte_count);
		if (move->matrix_count == 0) {
			copy_fill(&launches[1], scratch, move->to + done,
				  byte_count);
		} else {
			const uint64_t first = done / MATRIX_BYTES;
			const struct expert_scales_record record = {
				.full_offset = scratch,
				.packed_offset = move->to +
						 first * packed_matrix_bytes(
								 packing->form),
				.result_offset =
					results_offset_of(packing, card_index) +
					(move->first_matrix + first) *
						EXPERT_SCALES_RESULT_BYTES,
				.weight_bytes = WEIGHT_BYTES,
				.scale_words = (uint32_t)(SCALE_BYTES /
							  sizeof(uint32_t)),
				.matrix_count =
					(uint32_t)(byte_count / MATRIX_BYTES),
				.form = packing->form
			};
			status = expert_scales_prepare(&record,
						       arena_byte_count,
						       kernels, &launches[1]);
		}
		status = status == STATUS_OK ?
				 backend->launch_run(
					 card, launches,
					 move->matrix_count == 0 ?
						 PLAIN_MOVE_LAUNCHES :
						 PACK_BLOCK_LAUNCHES) :
				 status;
	}
	return status;
}

/* The number on its card of the matrix at a placed offset; the plan's own tables name none that is not there. */
static uint32_t matrix_number(const struct ds41f_packing *packing,
			      uint32_t card, uint64_t offset)
{
	for (uint32_t index = packing->first_move[card];
	     index < packing->first_move[card + 1u]; index++) {
		const struct ds41f_move *const move = &packing->moves[index];
		const uint64_t bytes = packed_matrix_bytes(packing->form);
		if (offset >= move->to &&
		    offset - move->to < move->matrix_count * bytes) {
			return move->first_matrix +
			       (uint32_t)((offset - move->to) / bytes);
		}
	}
	return UINT32_MAX;
}

/* The entries of a layer's table and image with the bases of its matrices, once each is found as the pack has it. */
MUST_CHECK static result_status
layer_name(struct ds41f_plan *plan, uint32_t card_index, uint32_t layer,
	   const struct expert_scales_result *results)
{
	const struct ds41f_packing *const packing = plan->packing;
	struct ds41f_card *const card = &plan->cards[card_index];
	const uint32_t span =
		(1u << (EXPERT_SCALE_CODE_BITS >> packing->form)) - 1u;
	for (uint32_t index = 0; index < DS41F_EXPERTS * DS41F_EXPERT_MATRICES;
	     index++) {
		const uint32_t expert = index / DS41F_EXPERT_MATRICES,
			       matrix = index % DS41F_EXPERT_MATRICES;
		uint64_t *const entry =
			&plan->expert_tables[layer][expert][matrix];
		if (EXPERT_SCALE_FORM_OF(*entry) == EXPERT_SCALE_BYTES) {
			continue;
		}
		const uint64_t offset = EXPERT_SCALE_MATRIX_OFFSET(*entry);
		const uint32_t number =
			matrix_number(packing, card_index, offset);
		if (number >= packing->matrix_count[card_index]) {
			return STATUS_INVALID_ARGUMENT;
		}
		const struct expert_scales_result *const result =
			&results[number];
		const bool fits = result->base <= result->least &&
				  result->largest <= result->base + span;
		if (!fits || result->wrong != 0) {
			LOG_ERROR(
				"layers.%" PRIu32 ".ffn.experts.%" PRIu32
				".%s: %s (scale codes %" PRIu32 " to %" PRIu32
				", base %" PRIu32 ", %" PRIu32
				" parts differ)%s",
				layer, expert, ds41f_expert_rules[matrix].name,
				fits ? "its packed form is not the pack's matrix" :
				       "its scale codes do not fit the packed form",
				result->least, result->largest, result->base,
				result->wrong,
				fits ? "" :
				       ": --expert_scale_bits=8 loads this pack (a serve's "
				       "--concurrency=multiple sets 4 on its own)");
			return fits ? STATUS_DEVICE_ERROR : STATUS_UNSUPPORTED;
		}
		*entry =
			EXPERT_SCALE_ENTRY(offset, packing->form, result->base);
	}
	memcpy(card->image + (card->expert_table_offset[layer] -
			      ds41f_image_offset_of(card)),
	       plan->expert_tables[layer], sizeof(plan->expert_tables[layer]));
	return STATUS_OK;
}

result_status ds41f_packing_run(struct ds41f_plan *plan,
				const struct backend_operations *backend,
				struct device_card *const *cards, void *staging,
				uint64_t wait_limit_nanoseconds,
				bool *staging_is_read)
{
	struct ds41f_packing *const packing = plan->packing;
	if (packing == NULL || packing->is_done) {
		return STATUS_OK;
	}
	if (packing->is_begun || backend->download_begin == NULL) {
		LOG_ERROR(
			"the packed expert scales: %s",
			packing->is_begun ?
				"an earlier packing failed: the weights must be loaded again" :
				"the backend downloads nothing");
		return STATUS_INVALID_ARGUMENT;
	}
	result_status status = STATUS_OK;
	for (uint32_t card = 0; card < plan->card_count && status == STATUS_OK;
	     card++) {
		if (packing->matrix_count[card] == 0) {
			continue;
		}
		/* the arena holds what the plan says, before a byte of it changes */
		const uint64_t end = plan->cards[card].arena_byte_count;
		uint64_t last_word = 0;
		struct expert_scales_kernels kernels;
		status = cards[card] == NULL ?
				 STATUS_INVALID_ARGUMENT :
				 expert_scales_kernels_prepare(
					 backend, cards[card], &kernels);
		status = status == STATUS_OK ?
				 backend->digest(cards[card],
						 end - PACK_DIGEST_WORD_BYTES,
						 PACK_DIGEST_WORD_BYTES,
						 wait_limit_nanoseconds,
						 &last_word) :
				 status;
		packing->is_begun = packing->is_begun || status == STATUS_OK;
		for (uint32_t move = packing->first_move[card];
		     move < packing->first_move[card + 1u] &&
		     status == STATUS_OK;
		     move++) {
			status = move_run(packing, card, &packing->moves[move],
					  end, &kernels, backend, cards[card]);
		}
	}
	for (uint32_t card = 0; card < plan->card_count && status == STATUS_OK;
	     card++) {
		if (packing->matrix_count[card] == 0) {
			continue;
		}
		uint64_t ticket = 0;
		status = backend->launch_wait(cards[card],
					      wait_limit_nanoseconds);
		status = status == STATUS_OK ?
				 backend->download_begin(
					 cards[card],
					 results_offset_of(packing, card),
					 staging,
					 (uint64_t)packing->matrix_count[card] *
						 EXPERT_SCALES_RESULT_BYTES,
					 &ticket) :
				 status;
		*staging_is_read = status == STATUS_OK;
		status = status == STATUS_OK ?
				 backend->upload_wait(cards[card], ticket,
						      wait_limit_nanoseconds) :
				 status;
		*staging_is_read = *staging_is_read && status != STATUS_OK;
		for (uint32_t layer = 0;
		     layer < DS41F_WALK_LAYERS && status == STATUS_OK;
		     layer++) {
			status =
				(ds41f_walk_layers(&plan->cards[card]) &
				 DS41F_BIT(layer)) != 0 ?
					layer_name(plan, card, layer, staging) :
					STATUS_OK;
		}
	}
	packing->is_done = status == STATUS_OK;
	return status;
}
