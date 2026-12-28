/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_draft_head.h: the launches of the draft's 4-bit head (--draft_quantized_head; ds41f_draft_head_records.h):
 * the codes of the two heads, packed once behind the load from their bfloat16 matrices on the same card, the product
 * of the draft's rows, and the one launch of each position in place of its Markov bias and sampler.
 *
 * Contract: ds41f_dspark.h's for the prepare functions, and: rows a multiple of DS41F_DRAFT_BLOCK_ROWS, inputs of
 * DS41F_DRAFT_CODE_LOAD_INPUTS; the codes range is DRAFT_CODES whole (ds41f_tensors.h).
 */
#ifndef DS41F_DRAFT_HEAD_H
#define DS41F_DRAFT_HEAD_H

#include <stdint.h>

#include "common/status.h"
#include "ds41f_draft_head_records.h"
#include "engine/backend/backend_seam.h"
#include "engine/program/arena_range.h"

struct ds41f_draft_head_kernels {
	uint32_t pack;
	uint32_t product;
	uint32_t pair;
	uint32_t position;
};
MUST_CHECK result_status ds41f_draft_head_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	struct ds41f_draft_head_kernels *kernels_out);

/* The codes of the head and of the Markov head: two launches. */
#define DS41F_DRAFT_PACK_LAUNCHES 2u
MUST_CHECK result_status ds41f_draft_codes_pack_prepare(
	struct linear_range head, struct linear_range markov_head,
	struct linear_range codes, uint64_t arena_byte_count,
	const struct ds41f_draft_head_kernels *kernels,
	struct kernel_launch launches_out[DS41F_DRAFT_PACK_LAUNCHES]);

/* --draft_race_percent: what it may be, and its default: of 70, 85, 100, 120 and 150 the one with the most accepted
 * drafts a round at temperature 1 and top_p 1 (23 December 2026; 100 up to v0.0.17) */
#define DS41F_DRAFT_RACE_LEAST_PERCENT 50u
#define DS41F_DRAFT_RACE_MOST_PERCENT 200u
#define DS41F_DRAFT_RACE_PERCENT 120u

struct ds41f_draft_head_description {
	struct linear_range codes; /* read: DRAFT_CODES */
	struct linear_range
		head; /* read: head.weight, bfloat16 [V][5,120], exactly */
	struct linear_range
		embedding; /* read: markov_head.embed.weight, bfloat16 [V][256], exactly */
	struct linear_range
		markov_head; /* read: markov_head.head.weight, bfloat16 [V][256], exactly */
	struct linear_range
		hidden; /* read: the draft's rows, bfloat16 [draft_positions][5,120] */
	struct linear_range
		draft_step; /* read: the draft's step area, its block and row 0 */
	struct linear_range
		views; /* read: draft_positions views of STEP_DRAFT_VIEW_BYTES */
	struct linear_range sessions; /* read: the settings [session_capacity] */
	struct linear_range
		logits; /* written by the product, read: float32 [draft_positions][V] */
	struct linear_range
		results; /* written: draft_positions areas of STEP_DRAFT_RESULT_BYTES */
	struct linear_range markov; /* written: bfloat16 [draft_positions][256] */
	struct linear_range
		scratch; /* DS41F_DRAFT_SCRATCH_BYTES, nothing kept in them between steps */
	uint32_t draft_positions;
	uint32_t session_capacity;
	uint32_t race_percent; /* the race's w in percent: DS41F_DRAFT_RACE_LEAST_PERCENT to _MOST_ */
};
/* The product, then the draft_positions launches of the positions: 1 + draft_positions of launches_out. */
MUST_CHECK result_status
ds41f_draft_head_prepare(const struct ds41f_draft_head_description *description,
			 uint64_t arena_byte_count,
			 const struct ds41f_draft_head_kernels *kernels,
			 struct kernel_launch *launches_out);
/* The products of two to DS41F_DRAFT_GROUP drafts, each as ds41f_draft_head_prepare gave it, in one launch that reads
 * the codes once. They share nothing they write; launch_out may be one of them. */
MUST_CHECK result_status ds41f_draft_products_prepare(
	const struct kernel_launch *const *products, uint32_t count,
	const struct ds41f_draft_head_kernels *kernels,
	struct kernel_launch *launch_out);

#endif
