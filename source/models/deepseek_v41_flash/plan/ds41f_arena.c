/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_arena.c: state and arena bytes, initialisation, folds, the embedding copy.
 *
 */
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/official/ds41f_official_hc.h"
#include "models/deepseek_v41_flash/official/ds41f_official_reference.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_layer.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/library/exl3/exl3.h"
#include "engine/library/fitq2/fitq2_moe.h"
#include "models/deepseek_v41_flash/draft/ds41f_draft_head.h"
#include "models/deepseek_v41_flash/head_screen/ds41f_head_screen.h"
#include "models/deepseek_v41_flash/draft/ds41f_dspark_records.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_draft_share_records.h"
#include "engine/library/sampling/sampler_shard_records.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/checked_size.h"
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "engine/library/block_scaled_linear/expert_scales.h"
#include "common/hooks.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/library/block_scaled_linear/relaxed_linear.h"
#include "engine/library/prepare_checks.h"

#include "ds41f_packing.h"
#include "ds41f_plan.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "engine/storage/load/loader.h"

#define E2M1_VALUES_PER_BYTE 2u
#define BFLOAT16_SHIFT \
	16u /* a bfloat16's bits: the upper half of a float32's */
#define BFLOAT16_BYTES 2u /* a value's; its int8 code takes one */
#define PACKED_AND_WHOLE \
	2u /* a matrix's scale codes twice in staging: read, then unpacked */

result_status ds41f_state_byte_count(const struct pack_record *pack,
				     const struct placement_record *placement,
				     const struct program_limits *limits,
				     uint32_t card_index,
				     uint64_t *byte_count_out)
{
	struct load_layout *layout = NULL;
	struct ds41f_plan *plan = NULL;
	if (pack == NULL || placement == NULL || limits == NULL ||
	    byte_count_out == NULL ||
	    (card_index >= placement->card_count &&
	     card_index != PLACEMENT_IN_HOST_MEMORY)) {
		LOG_ERROR(
			"state_byte_count: a missing argument, or no card %" PRIu32
			" in the placement",
			card_index);
		return STATUS_INVALID_ARGUMENT;
	}
	result_status status = ds41f_model_check(pack);
	status = status == STATUS_OK ? ds41f_limits_check(limits) : status;
	status = status == STATUS_OK ?
			 load_layout_create(pack, placement->card_of_unit,
					    placement->unit_count,
					    placement->card_count, &layout) :
			 status;
	status = status == STATUS_OK ?
			 ds41f_plan_create(pack, layout, limits, &plan) :
			 status;
	if (status ==
	    STATUS_OK) { /* in host memory: the page-locked copies of its experts there */
		const struct ds41f_card *const card =
			&plan->cards[card_index < placement->card_count ?
					     card_index :
					     0];
		uint64_t host_bytes = 0;
		for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
			host_bytes = size_add(
				host_bytes,
				size_multiply(plan->host_expert_count[layer],
					      plan->expert_byte_count));
		}
		*byte_count_out =
			card_index < placement->card_count ?
				card->arena_byte_count -
					layout->card_byte_count[card_index] :
				host_bytes;
	}
	ds41f_plan_destroy(plan);
	load_layout_destroy(layout);
	return status;
}

result_status ds41f_arena_byte_count(const struct ds41f_plan *plan,
				     uint32_t card_index,
				     uint64_t *byte_count_out)
{
	if (plan == NULL || byte_count_out == NULL ||
	    card_index >= plan->card_count) {
		LOG_ERROR(
			"arena_byte_count: a missing argument, or no card %" PRIu32
			" in the plan",
			card_index);
		return STATUS_INVALID_ARGUMENT;
	}
	*byte_count_out = plan->cards[card_index].arena_byte_count;
	return STATUS_OK;
}

/* bytes of card from offset on into host, seen to arrive; staging_is_read as card_state_set sets it */
MUST_CHECK static result_status
copy_down(const struct backend_operations *backend, struct device_card *card,
	  uint64_t offset, void *host, uint64_t bytes,
	  uint64_t wait_limit_nanoseconds, bool *staging_is_read)
{
	uint64_t ticket = 0;
	result_status status =
		backend->download_begin(card, offset, host, bytes, &ticket);
	*staging_is_read = status == STATUS_OK;
	status = status == STATUS_OK ?
			 backend->upload_wait(card, ticket,
					      wait_limit_nanoseconds) :
			 status;
	*staging_is_read = *staging_is_read && status != STATUS_OK;
	return status;
}

/* Whether the relaxed CMP order reads the scales of layer's experts: E2M1's on the layer's card. The layers of an EXL3
 * or FITQ map have none and keep the map's own launches. */
static bool expert_folds_are_read(const struct ds41f_plan *plan, uint32_t layer)
{
	return plan->experts[layer].byte_count != 0 &&
	       plan->host_expert_count[layer] == 0 &&
	       !ds41f_exl3_layer(plan, layer);
}

/* The scales follow the weight bytes (weight_format_seam.h). A failed fold is an arithmetic fallback, while a
 * failed download still fails load. Only the CMP selection reads these folds; the PRO keeps its own arithmetic. */
MUST_CHECK static result_status
expert_folds_prepare(struct ds41f_plan *plan,
		     const struct backend_operations *backend,
		     struct device_card *const *cards, void *staging,
		     uint64_t wait_limit_nanoseconds, bool *staging_is_read)
{
	const uint64_t values = (uint64_t)DS41F_HIDDEN * DS41F_EXPERT_INNER;
	const uint64_t weight_bytes = values / E2M1_VALUES_PER_BYTE;
	const uint64_t scale_bytes = values / LINEAR_VALUES_PER_BLOCK;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
		plan->expert_folds_admitted[layer] = false;
		if (!expert_folds_are_read(plan, layer))
			continue;
		const uint32_t card = plan->layer_card[layer];
		result_status status = STATUS_OK;
		bool admitted = true;
		const uint32_t expert_count = layer < DS41F_LAYERS ?
						      DS41F_EXPERTS :
						      DS41F_DRAFT_EXPERTS;
		for (uint32_t expert = 0; expert < expert_count && admitted;
		     expert++) {
			for (uint32_t matrix = 0;
			     matrix < DS41F_EXPERT_MATRICES && admitted;
			     matrix++) {
				const uint64_t entry =
					plan->expert_tables[layer][expert]
							   [matrix];
				const uint32_t form =
					EXPERT_SCALE_FORM_OF(entry);
				status = copy_down(
					backend, cards[card],
					EXPERT_SCALE_MATRIX_OFFSET(entry) +
						weight_bytes,
					staging, scale_bytes >> form,
					wait_limit_nanoseconds,
					staging_is_read);
				if (status != STATUS_OK)
					return status;
				const void *codes = staging;
				if (form != EXPERT_SCALE_BYTES) {
					unsigned char *const unpacked =
						(unsigned char *)staging +
						scale_bytes;
					expert_scales_unpack(
						staging,
						(uint32_t)(scale_bytes /
							   sizeof(uint32_t)),
						entry, unpacked);
					codes = unpacked;
				}
				status = expert_relaxed_fold_check(codes,
								   scale_bytes);
				if (status == STATUS_INVALID_ARGUMENT) {
					LOG_WARNING_ENTRY(
						"layers.%" PRIu32
						".ffn.experts.%" PRIu32
						".%s: scales refuse the fold; "
						"reference CMP order",
						layer, expert,
						ds41f_expert_rules[matrix].name);
					admitted = false;
				} else if (status != STATUS_OK) {
					return status;
				}
			}
		}
		plan->expert_folds_admitted[layer] = admitted;
	}
	return STATUS_OK;
}

MUST_CHECK static result_status
folds_prepare(struct ds41f_plan *plan, const struct backend_operations *backend,
	      struct device_card *const *cards, void *staging,
	      uint64_t wait_limit_nanoseconds, bool *staging_is_read)
{
	result_status status = STATUS_OK;
	for (uint32_t layer = 0; layer < DS41F_LAYERS && status == STATUS_OK;
	     layer++) {
		for (uint32_t index = 0;
		     index < DS41F_TENSOR_LAYER_COUNT && status == STATUS_OK;
		     index++) {
			struct ds41f_tensor *const tensor =
				&plan->layer_tensors[layer][index];
			tensor->fold_reference = 0;
			if (tensor->weight_format !=
			    WEIGHT_FORMAT_E4M3_SCALED) {
				continue;
			}
			const uint64_t weight_bytes =
				(uint64_t)tensor->shape.output_size *
				tensor->shape.input_size;
			const uint64_t scale_bytes =
				tensor->stored.byte_count - weight_bytes;
			status = copy_down(
				backend, cards[tensor->card],
				tensor->stored.byte_offset + weight_bytes,
				staging, scale_bytes, wait_limit_nanoseconds,
				staging_is_read);
			if (status != STATUS_OK)
				break;
			status = relaxed_fold_check(
				index == DS41F_TENSOR_OUTPUT_GROUPS ?
					RELAXED_BFLOAT16_ROWS :
					RELAXED_QUANTIZED_ROWS,
				staging, scale_bytes, &tensor->fold_reference);
			if (status == STATUS_INVALID_ARGUMENT) {
				LOG_WARNING_ENTRY(
					"layers.%" PRIu32
					".%s: scales refuse the exact fold; reference CMP order",
					layer, ds41f_layer_rules[index].name);
				status = STATUS_OK;
			}
		}
	}
	return status;
}

static float bfloat16_value(uint16_t half)
{
	const uint32_t bits = (uint32_t)half << BFLOAT16_SHIFT;
	float value;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

/* The least activation step (ds41f_plan.fitq2_step_floor) of each layer of ds41f_fitq2_ffn, from its norm in front of
 * the experts as its card holds it; a norm that gives none ends the load, the layer named. */
MUST_CHECK static result_status
fitq2_step_floors(struct ds41f_plan *plan,
		  const struct backend_operations *backend,
		  struct device_card *const *cards, void *staging,
		  uint64_t wait_limit_nanoseconds, bool *staging_is_read)
{
	result_status status = STATUS_OK;
	for (uint32_t layer = 0;
	     layer < DS41F_WALK_LAYERS && status == STATUS_OK; layer++) {
		plan->fitq2_step_floor[layer] = 0.0f;
		if (!ds41f_fitq2_ffn(plan, layer))
			continue;
		const struct ds41f_tensor *const norm =
			&plan->layer_tensors[layer][DS41F_TENSOR_FFN_NORM];
		uint16_t halves[DS41F_HIDDEN];
		float weights[DS41F_HIDDEN];
		status = norm->stored.byte_count < sizeof(halves) ?
				 STATUS_INVALID_ARGUMENT :
				 copy_down(backend, cards[norm->card],
					   norm->stored.byte_offset, staging,
					   sizeof(halves),
					   wait_limit_nanoseconds,
					   staging_is_read);
		if (status != STATUS_OK)
			break;
		memcpy(halves, staging, sizeof(halves));
		for (uint32_t index = 0; index < DS41F_HIDDEN; index++)
			weights[index] = bfloat16_value(halves[index]);
		plan->fitq2_step_floor[layer] =
			fitq2_moe_step_floor(weights, DS41F_HIDDEN);
		if (!(plan->fitq2_step_floor[layer] > 0.0f)) {
			LOG_ERROR(
				"layers.%" PRIu32
				".%s: gives the FITQ 2.0 experts behind it no least "
				"activation step: a value that is no number, or zeros alone",
				layer,
				ds41f_layer_rules[DS41F_TENSOR_FFN_NORM].name);
			status = STATUS_INVALID_ARGUMENT;
		}
	}
	return status;
}

/* --draft_quantized_embedding: rows of bfloat16 [rows][5,120] at bytes into int8 codes in place, a row's at its index's
 * 5,120 bytes (before its own row: each row is read whole first), its float32 scale at its index's 4 bytes of scales
 * (ds41f_plan.h) */
static void embedding_rows_quantize(unsigned char *bytes, uint64_t rows,
				    unsigned char *scales)
{
	for (uint64_t row = 0; row < rows; row++) {
		uint16_t halves[DS41F_HIDDEN];
		memcpy(halves, bytes + row * DS41F_HIDDEN_ROW_BYTES,
		       sizeof(halves));
		float most = 0.0f;
		for (uint32_t index = 0; index < DS41F_HIDDEN; index++) {
			const float value = bfloat16_value(halves[index]);
			most = fabsf(value) > most ? fabsf(value) : most;
		}
		const float scale = most / DS41F_EMBEDDING_CODE_MOST;
		signed char *const codes =
			(signed char *)bytes + row * DS41F_HIDDEN;
		for (uint32_t index = 0; index < DS41F_HIDDEN; index++) {
			const float value = bfloat16_value(halves[index]);
			codes[index] =
				(signed char)(scale > 0.0f ?
						      rintf(value / scale) :
						      0.0f);
		}
		memcpy(scales + row * sizeof(float), &scale, sizeof(scale));
	}
}

/* bytes at host up into card at offset, seen to arrive; staging_is_read as card_state_set sets it */
MUST_CHECK static result_status
copy_up(const struct backend_operations *backend, struct device_card *card,
	uint64_t offset, const unsigned char *host, uint64_t bytes,
	uint64_t wait_limit_nanoseconds, bool *staging_is_read)
{
	uint64_t ticket = 0;
	result_status status =
		backend->upload_begin(card, offset, host, bytes, &ticket);
	*staging_is_read = status == STATUS_OK;
	status = status == STATUS_OK ?
			 backend->upload_wait(card, ticket,
					      wait_limit_nanoseconds) :
			 status;
	*staging_is_read = *staging_is_read && status != STATUS_OK;
	return status;
}

/* The draft's copy of embed.weight (ds41f_tensors.h): from the embedding card's weights into DRAFT_EMBEDDING of the
 * result card through staging, a piece at a time, each piece seen to arrive before the next; then the cards' digests of
 * both ranges, held equal. By codes (embedding_codes) a piece is whole rows, turned into codes before it goes up, the
 * scales gathered in the staging's last bytes and sent behind every code; the cards' digests are then held equal to
 * the host's of what it read and what it sent. staging_is_read as card_state_set sets it. */
MUST_CHECK static result_status
embedding_copy(const struct ds41f_plan *plan,
	       const struct backend_operations *backend,
	       struct device_card *const *cards, unsigned char *staging,
	       uint64_t wait_limit_nanoseconds, bool *staging_is_read)
{
	const struct linear_range source =
		plan->globals[DS41F_TENSOR_EMBEDDING].stored;
	const uint64_t copy =
		plan->cards[plan->result_card]
			.array_offset[DS41F_ARRAY_DRAFT_EMBEDDING];
	const bool codes = plan->embedding_codes != 0;
	const uint64_t rows = source.byte_count / DS41F_HIDDEN_ROW_BYTES,
		       scale_bytes = codes ? rows * sizeof(float) : 0;
	const uint64_t piece =
		codes ? (DS41F_EMBEDDING_COPY_PIECE_BYTES - scale_bytes) /
				DS41F_HIDDEN_ROW_BYTES *
				DS41F_HIDDEN_ROW_BYTES :
			DS41F_EMBEDDING_COPY_PIECE_BYTES;
	unsigned char *const scales =
		staging + DS41F_EMBEDDING_COPY_PIECE_BYTES - scale_bytes;
	struct device_card *const from = cards[plan->embedding_card],
				  *const to = cards[plan->result_card];
	uint64_t source_digest = 0, copy_digest = 0, read_digest = 0,
		 sent_digest = 0;
	result_status status = STATUS_OK;
	for (uint64_t done = 0; done < source.byte_count && status == STATUS_OK;
	     done += piece) {
		const uint64_t bytes = source.byte_count - done < piece ?
					       source.byte_count - done :
					       piece;
		status = copy_down(backend, from, source.byte_offset + done,
				   staging, bytes, wait_limit_nanoseconds,
				   staging_is_read);
		if (status == STATUS_OK && codes) {
			read_digest += pack_digest_of_piece(
				staging, bytes, done / PACK_DIGEST_WORD_BYTES);
			embedding_rows_quantize(
				staging, bytes / DS41F_HIDDEN_ROW_BYTES,
				scales + done / DS41F_HIDDEN_ROW_BYTES *
						 sizeof(float));
			sent_digest += pack_digest_of_piece(
				staging, bytes / BFLOAT16_BYTES,
				done / BFLOAT16_BYTES / PACK_DIGEST_WORD_BYTES);
		}
		status = status == STATUS_OK ?
				 copy_up(backend, to,
					 copy + (codes ? done / BFLOAT16_BYTES :
							 done),
					 staging,
					 codes ? bytes / BFLOAT16_BYTES : bytes,
					 wait_limit_nanoseconds,
					 staging_is_read) :
				 status;
	}
	if (codes && status == STATUS_OK) {
		sent_digest += pack_digest_of_piece(
			scales, scale_bytes,
			rows * DS41F_HIDDEN / PACK_DIGEST_WORD_BYTES);
		status = copy_up(backend, to, copy + rows * DS41F_HIDDEN,
				 scales, scale_bytes, wait_limit_nanoseconds,
				 staging_is_read);
	}
	status = status == STATUS_OK ? backend->digest(from, source.byte_offset,
						       source.byte_count,
						       wait_limit_nanoseconds,
						       &source_digest) :
				       status;
	status = status == STATUS_OK ?
			 backend->digest(to, copy,
					 codes ? rows * DS41F_HIDDEN +
							 scale_bytes :
						 source.byte_count,
					 wait_limit_nanoseconds, &copy_digest) :
			 status;
	const bool differs = status == STATUS_OK &&
			     (codes ? source_digest != read_digest ||
					      copy_digest != sent_digest :
				      source_digest != copy_digest);
	status = differs ? STATUS_DEVICE_ERROR : status;
	if (status != STATUS_OK) {
		LOG_ERROR(
			"the draft's copy of embed.weight%s, %" PRIu64
			" bytes from card %" PRIu32 " to byte %" PRIu64
			" of card %" PRIu32 ", was not made%s: %s",
			codes ? " by codes" : "", source.byte_count,
			plan->embedding_card, copy, plan->result_card,
			!differs ? "" :
			codes ? ", a card's digest is not the host's of what it read or sent" :
				", the cards' digests of the two ranges differ",
			status_text(status));
	}
	return status;
}

/* DRAFT_CODES and HEAD_SCREEN: the heads by codes (ds41f_draft_head_records.h, ds41f_head_screen_records.h), by the
 * result card from its own weights; with the screen, its pack of the target's head in place of the draft's. */
MUST_CHECK static result_status
head_codes_pack(const struct ds41f_plan *plan,
		const struct backend_operations *backend,
		struct device_card *card, uint64_t wait_limit_nanoseconds)
{
	enum { TARGET, MARKOV, PACKS };
	const struct ds41f_card *const planned =
		&plan->cards[plan->result_card];
	const struct linear_range
		head = plan->globals[DS41F_TENSOR_HEAD].stored,
		codes = { planned->array_offset[DS41F_ARRAY_DRAFT_CODES],
			  DS41F_DRAFT_CODES_BYTES },
		screen = { planned->array_offset[DS41F_ARRAY_HEAD_SCREEN],
			   DS41F_SCREEN_BYTES };
	const bool has_draft = plan->draft_codes != 0 &&
			       plan->limits.draft_positions != 0;
	struct ds41f_draft_head_kernels kernels;
	struct ds41f_head_screen_kernels screens;
	struct kernel_launch launches[DS41F_DRAFT_PACK_LAUNCHES];
	_Static_assert(PACKS == DS41F_DRAFT_PACK_LAUNCHES,
		       "the target's head, then the Markov head");
	result_status status = STATUS_OK;
	if (has_draft) {
		status = ds41f_draft_head_kernels_prepare(backend, card,
							  &kernels);
		status =
			status == STATUS_OK ?
				ds41f_draft_codes_pack_prepare(
					head,
					plan->draft_globals
						[DS41F_TENSOR_DRAFT_MARKOV_HEAD]
							.stored,
					codes, planned->arena_byte_count,
					&kernels, launches) :
				status;
	}
	if (plan->head_screen != 0 && status == STATUS_OK) {
		status = ds41f_head_screen_kernels_prepare(backend, card,
							   &screens);
		status = status == STATUS_OK ?
				 ds41f_head_screen_pack_prepare(
					 head, codes, screen,
					 planned->arena_byte_count, &screens,
					 &launches[TARGET]) :
				 status;
	}
	status = status == STATUS_OK ?
			 backend->launch_run(card, launches,
					     has_draft ? PACKS : MARKOV) :
			 status;
	return status == STATUS_OK ?
		       backend->launch_wait(card, wait_limit_nanoseconds) :
		       status;
}

/* A plan's copy of embed.weight lies whole in the embedding card's weights and in the result card's state behind its
 * image, in whole digest words, on cards given, with a backend that downloads. */
static bool copy_is_planned(const struct ds41f_plan *plan,
			    const struct backend_operations *backend,
			    struct device_card *const *cards)
{
	if (plan->embedding_card >= plan->card_count ||
	    plan->result_card >= plan->card_count) {
		return false;
	}
	const struct linear_range source =
		plan->globals[DS41F_TENSOR_EMBEDDING].stored;
	const struct ds41f_card *const from =
		&plan->cards[plan->embedding_card];
	const struct ds41f_card *const to = &plan->cards[plan->result_card];
	const uint64_t copy = to->array_offset[DS41F_ARRAY_DRAFT_EMBEDDING];
	/* by codes: whole rows, codes and scales of whole digest words, the scales and a row in a piece of staging */
	const uint64_t rows = source.byte_count / DS41F_HIDDEN_ROW_BYTES;
	const bool codes = plan->embedding_codes != 0;
	const uint64_t copy_bytes =
		codes ? rows * (DS41F_HIDDEN + sizeof(float)) :
			source.byte_count;
	return cards[plan->embedding_card] != NULL &&
	       cards[plan->result_card] != NULL && backend != NULL &&
	       backend->download_begin != NULL && source.byte_count != 0 &&
	       source.byte_count <= DS41F_DRAFT_EMBEDDING_BYTES &&
	       source.byte_offset <= from->state_offset &&
	       source.byte_count <= from->state_offset - source.byte_offset &&
	       copy >= ds41f_image_offset_of(to) + to->image_byte_count &&
	       copy <= to->arena_byte_count &&
	       copy_bytes <= to->arena_byte_count - copy &&
	       (source.byte_offset | source.byte_count | copy | copy_bytes) %
			       PACK_DIGEST_WORD_BYTES ==
		       0 &&
	       (!codes || (source.byte_count % DS41F_HIDDEN_ROW_BYTES == 0 &&
			   rows * sizeof(float) + DS41F_HIDDEN_ROW_BYTES <=
				   DS41F_EMBEDDING_COPY_PIECE_BYTES));
}

static uint64_t larger_of(uint64_t left, uint64_t right)
{
	return left > right ? left : right;
}

/* A card's image and zeros lie in its state, in whole digest words. */
static bool state_is_planned(const struct ds41f_card *planned)
{
	return planned->state_offset <= planned->arena_byte_count &&
	       planned->slots_byte_count <=
		       planned->arena_byte_count - planned->state_offset &&
	       planned->image_byte_count <=
		       planned->arena_byte_count -
			       ds41f_image_offset_of(planned) &&
	       (planned->image != NULL || planned->image_byte_count == 0) &&
	       (planned->state_offset | planned->slots_byte_count |
		planned->arena_byte_count | planned->image_byte_count) %
			       PACK_DIGEST_WORD_BYTES ==
		       0;
}

/* The scales folds_prepare reads of layer's tensors lie behind their weights; staging_bytes grows to the most. */
static bool trunk_folds_are_planned(const struct ds41f_plan *plan,
				    uint32_t layer, uint64_t *staging_bytes)
{
	for (uint32_t index = 0; index < DS41F_TENSOR_LAYER_COUNT; index++) {
		const struct ds41f_tensor *const tensor =
			&plan->layer_tensors[layer][index];
		const uint64_t weight_bytes =
			(uint64_t)tensor->shape.output_size *
			tensor->shape.input_size;
		if (tensor->weight_format != WEIGHT_FORMAT_E4M3_SCALED)
			continue;
		if (tensor->card >= plan->card_count ||
		    tensor->stored.byte_count <= weight_bytes)
			return false;
		*staging_bytes =
			larger_of(*staging_bytes,
				  tensor->stored.byte_count - weight_bytes);
	}
	return true;
}

/* Every matrix expert_folds_prepare reads the scales of lies in layer's range, the range in its card's weights;
 * staging_bytes grows to a matrix's scales, with a packing to the packed ones and what they unpack to. */
static bool expert_folds_are_planned(const struct ds41f_plan *plan,
				     uint32_t layer, uint64_t *staging_bytes)
{
	const uint64_t values = (uint64_t)DS41F_HIDDEN * DS41F_EXPERT_INNER;
	const uint64_t scale_bytes = values / LINEAR_VALUES_PER_BLOCK;
	const uint64_t matrix_bytes =
		values / E2M1_VALUES_PER_BYTE + scale_bytes;
	const struct linear_range *const range = &plan->experts[layer];
	const uint32_t expert_count =
		layer < DS41F_LAYERS ? DS41F_EXPERTS : DS41F_DRAFT_EXPERTS;
	bool planned =
		plan->layer_card[layer] < plan->card_count &&
		range->byte_offset <= UINT64_MAX - range->byte_count &&
		range->byte_offset + range->byte_count <=
			plan->cards[plan->layer_card[layer]].state_offset;
	for (uint32_t index = 0;
	     planned && index < expert_count * DS41F_EXPERT_MATRICES; index++) {
		const uint64_t entry =
			plan->expert_tables[layer][index / DS41F_EXPERT_MATRICES]
					   [index % DS41F_EXPERT_MATRICES];
		const uint64_t offset = EXPERT_SCALE_MATRIX_OFFSET(entry);
		const uint64_t stored_bytes =
			matrix_bytes -
			EXPERT_SCALE_SAVED_BYTES(values,
						 EXPERT_SCALE_FORM_OF(entry));
		planned = offset >= range->byte_offset &&
			  offset - range->byte_offset <= range->byte_count &&
			  stored_bytes <= range->byte_count -
						  (offset - range->byte_offset);
	}
	*staging_bytes = larger_of(*staging_bytes,
				   plan->packing != NULL ?
					   scale_bytes * PACKED_AND_WHOLE :
					   scale_bytes);
	return planned;
}

bool ds41f_arena_is_planned(const struct ds41f_plan *plan,
			    uint64_t *staging_bytes_out)
{
	const bool check_folds = plan->limits.cmp_order == CMP_ORDER_RELAXED;
	uint64_t staging_bytes = 0;
	bool planned = plan->card_count - 1u < BACKEND_MAXIMUM_CARDS;
	for (uint32_t card = 0; planned && card < plan->card_count; card++) {
		planned = state_is_planned(&plan->cards[card]);
		staging_bytes = larger_of(staging_bytes,
					  plan->cards[card].image_byte_count);
	}
	for (uint32_t layer = 0; planned && layer < DS41F_WALK_LAYERS;
	     layer++) {
		planned = !check_folds || layer >= DS41F_LAYERS ||
			  trunk_folds_are_planned(plan, layer, &staging_bytes);
		if (planned && check_folds &&
		    expert_folds_are_read(plan, layer))
			planned = expert_folds_are_planned(plan, layer,
							   &staging_bytes);
		if (ds41f_fitq2_ffn(plan, layer))
			staging_bytes = larger_of(staging_bytes,
						  (uint64_t)DS41F_HIDDEN *
							  BFLOAT16_BYTES);
	}
	if (planned && plan->packing != NULL) {
		const uint64_t results =
			ds41f_packing_staging_bytes(plan->packing);
		planned = results != 0;
		staging_bytes = larger_of(staging_bytes, results);
	}
	*staging_bytes_out = staging_bytes;
	return planned;
}

result_status ds41f_arena_initialise(struct ds41f_plan *plan,
				     const struct backend_operations *backend,
				     struct device_card *const *cards,
				     uint64_t wait_limit_nanoseconds)
{
	return ds41f_arena_initialise_holes(plan, backend, cards,
					    wait_limit_nanoseconds, NULL);
}

result_status ds41f_arena_initialise_holes(
	struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds,
	const struct arena_holes *holes)
{
	void *staging = NULL;
	bool staging_is_read = false;
	uint64_t staging_bytes = 0;
	const bool is_planned = plan != NULL && cards != NULL &&
				ds41f_arena_is_planned(plan, &staging_bytes) &&
				(plan->packing == NULL || holes == NULL);
	/* the draft's copy of embed.weight, but on a result card that embeds and plans none (a TP4 rank 0: the draft
	 * reads its own embed.weight) */
	const bool has_draft =
		is_planned && plan->limits.draft_positions != 0 &&
		!(plan->result_card == plan->embedding_card &&
		  plan->result_card < plan->card_count &&
		  plan->cards[plan->result_card]
				  .array_offset[DS41F_ARRAY_DRAFT_EMBEDDING] ==
			  PROGRAM_NOWHERE);
	const bool check_folds = is_planned &&
				 plan->limits.cmp_order == CMP_ORDER_RELAXED;
	bool cards_are_given = is_planned;
	for (uint32_t card = 0; cards_are_given && card < plan->card_count;
	     card++)
		cards_are_given = cards[card] != NULL ||
				  plan->cards[card].arena_byte_count ==
					  plan->cards[card].state_offset;
	bool has_fitq2 = false;
	for (uint32_t layer = 0; is_planned && layer < DS41F_WALK_LAYERS;
	     layer++)
		has_fitq2 = has_fitq2 || ds41f_fitq2_ffn(plan, layer);
	if (!cards_are_given || backend == NULL ||
	    backend->staging_allocate == NULL ||
	    backend->staging_free == NULL || backend->upload_begin == NULL ||
	    backend->upload_wait == NULL || backend->digest == NULL ||
	    backend->kernel_prepare == NULL || backend->launch_run == NULL ||
	    backend->launch_wait == NULL ||
	    ((check_folds || has_fitq2) && backend->download_begin == NULL) ||
	    (has_draft && !copy_is_planned(plan, backend, cards))) {
		LOG_ERROR(
			"arena_initialise: a missing argument, card or function of the backend, or not a plan");
		return STATUS_INVALID_ARGUMENT;
	}
	if (has_draft)
		staging_bytes = larger_of(staging_bytes,
					  DS41F_EMBEDDING_COPY_PIECE_BYTES);
	result_status status =
		staging_bytes == 0 ?
			STATUS_OK :
			backend->staging_allocate(staging_bytes, &staging);
	status = status == STATUS_OK && plan->packing != NULL ?
			 ds41f_packing_run(plan, backend, cards, staging,
					   wait_limit_nanoseconds,
					   &staging_is_read) :
			 status;
	for (uint32_t card = 0; card < plan->card_count && status == STATUS_OK;
	     card++) {
		const struct ds41f_card *const planned = &plan->cards[card];
		const struct card_state state = {
			.image_offset = ds41f_image_offset_of(planned),
			.image_byte_count = planned->image_byte_count,
			.end = planned->arena_byte_count,
			.image = planned->image,
			.holes = holes != NULL ? &holes[card] : NULL
		};
		if (planned->arena_byte_count != planned->state_offset)
			status = card_state_set(&state, card, backend,
						cards[card], staging,
						wait_limit_nanoseconds,
						&staging_is_read);
	}
	status = check_folds && status == STATUS_OK ?
			 folds_prepare(plan, backend, cards, staging,
				       wait_limit_nanoseconds,
				       &staging_is_read) :
			 status;
	status = check_folds && status == STATUS_OK ?
			 expert_folds_prepare(plan, backend, cards, staging,
					      wait_limit_nanoseconds,
					      &staging_is_read) :
			 status;
	status = has_fitq2 && status == STATUS_OK ?
			 fitq2_step_floors(plan, backend, cards, staging,
					   wait_limit_nanoseconds,
					   &staging_is_read) :
			 status;
	status = status == STATUS_OK && has_draft ?
			 embedding_copy(plan, backend, cards, staging,
					wait_limit_nanoseconds,
					&staging_is_read) :
			 status;
	status =
		status == STATUS_OK && (plan->head_screen != 0 ||
					(plan->draft_codes != 0 && has_draft)) ?
			head_codes_pack(plan, backend, cards[plan->result_card],
					wait_limit_nanoseconds) :
			status;
	if (staging_is_read) {
		LOG_ERROR(
			"arena_initialise: staging memory stays allocated: an upload may still read it");
	} else if (staging != NULL) {
		backend->staging_free(staging);
	}
	return status;
}
