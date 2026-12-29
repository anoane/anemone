/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_core.h: the launch of the attention core of one layer (ds41f_attention_core_records.h), prepared once
 * at load from a description that names every arena offset and count, in the order it names.
 *
 * Contract:
 *   - linear.h's rules for a prepare function hold: nothing here runs per token, touches a card, allocates or reads
 *     an arena; the launch is run as it is, as often as the model likes; any thread may call either function.
 *   - ds41f_attention_core_kernels_prepare asks a card for its kernels once: the fixed order's, then the
 *     reference order's two (of DS41F_MODULE_ATTENTION_CORE_NATIVE on a card of class
 *     ARITHMETIC_CLASS_SM_120_NATIVE), then on class 80 the two of the softmax once a row. A NULL argument or a table
 *     without kernel_prepare is INVALID_ARGUMENT; a kernel_prepare that fails ends it with its status behind one error
 *     line that names the kernel. On failure kernels_out is untouched.
 *   - ds41f_attention_core_prepare fills the order's launches (one for the fixed order, two for the reference
 *     order, three with softmax_once: ds41f_attention_core_records.h; window_mode BLOCK: the block core's one) and
 *     their count. It refuses, with STATUS_INVALID_ARGUMENT, one error line and the launches left untouched:
 *       arguments  a NULL argument; the handle of one of the order's kernels BACKEND_NO_KERNEL;
 *       records    a pool_records other than 0 or 1 (INVALID_ARGUMENT); 1 without a pool, in the fixed order or on
 *                  class 120's emulation of class 80 (STATUS_UNSUPPORTED);
 *       counts     (one line that states them all) an order outside enum linear_order_code; a row_count of 0
 *                  or above LINEAR_WIDE_MOST_ROWS (the block core: 64, a BATCH step's, each block of a
 *                  launch a draft's rows); a session_capacity of 0; a context_token_limit of 0, not a
 *                  multiple of DS41F_CONTEXT_GRANULE or above DS41F_CONTEXT_MOST; a
 *                  pool_ratio other than 0, DS41F_DIRECT_RATIO and DS41F_POOLED_RATIO; a first_head
 *                  or head_count that is no multiple of DS41F_ATTENTION_CORE_HEADS_PER_BLOCK, a head_count of 0,
 *                  heads beyond DS41F_HEADS_VALUE; a window_mode other than CAUSAL and BLOCK, or BLOCK with a pool
 *                  or in the reference order;
 *       ranges     prepare_checks.h's rules: on a multiple of LINEAR_OFFSET_ALIGNMENT_BYTES, inside the
 *                  arena, at least the bytes of its whole array (the step area of row_count rows, every array of
 *                  row_count rows, of session_capacity sessions, of the 64 heads and the 3 uses), no two sharing a
 *                  byte. Without a pool, pool and selection are neither read nor checked; in the fixed order
 *                  neither are the scores.
 *   - The rotation's use follows the pool, as the layer's theta does (REF:680-687): use 0 for the window alone, use 1
 *     with a pool. A session's ring and pool follow the previous session's, nothing between (ds41f_geometry.h).
 *   - Not checked here, as it is not known at load: the step rows (the step driver checks them) and the entries of
 *     a selection (its writer's contract): ds41f_attention_core_records.h says what the kernel does with a broken one.
 */
#ifndef DS41F_ATTENTION_CORE_H
#define DS41F_ATTENTION_CORE_H

#include <stdint.h>

#include "ds41f_attention_core_records.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/program/numerics.h"
#include "engine/program/arena_range.h"
#include "common/status.h"

struct ds41f_attention_core_kernels {
	uint32_t attention_core;
	uint32_t attention_core_scores; /* of LINEAR_ORDER_REFERENCE, then the next */
	uint32_t attention_core_values;
	uint32_t attention_core_block; /* the draft's: ds41f_draft_kernels_prepare (ds41f_dspark.h) */
	uint32_t attention_core_scores_records; /* the pool's FP4 records': ds41f_attention_core_records_prepare */
	uint32_t attention_core_values_records;
	uint32_t attention_core_softmax; /* once a row, then the next: class 80 alone, else BACKEND_NO_KERNEL */
	uint32_t attention_core_weighted_values;
	uint32_t attention_core_row_scores; /* the row form's, then the next: class 80 alone */
	uint32_t attention_core_row_values;
	uint32_t attention_core_row_joined_values; /* in place of the row form's softmax and values: class 80 alone */
	uint32_t attention_core_span_scores; /* the row form's scores by two blocks a row: class 80 alone */
	uint32_t attention_core_rank_scores; /* the row form of a tensor split's rank, then the next: class 80 alone */
	uint32_t attention_core_rank_values;
};

/* First user: the model's load, once for each open card that runs an attention core. It prepares the first three, on
 * class 80 the last eight as well, and leaves attention_core_block and the records' BACKEND_NO_KERNEL (a card without
 * the draft keeps its handles: ds41f_dspark.h; a plan without the pool's FP4 records needs no records' kernels). */
MUST_CHECK result_status ds41f_attention_core_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class,
	struct ds41f_attention_core_kernels *kernels_out);
/* The records' two kernels into kernels (a plan with the pool's FP4 records), of the class's module as above:
 * STATUS_UNSUPPORTED on class 120's emulation of class 80, else as ds41f_attention_core_kernels_prepare. */
MUST_CHECK result_status ds41f_attention_core_records_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class,
	struct ds41f_attention_core_kernels *kernels);

/* The core of one layer for steps of up to row_count rows: one launch of attention_core_entry, or in the
 * reference order (P as the oracle's stand-in rounds it) the launches of its scores and of its values; with
 * window_mode DS41F_ATTENTION_CORE_WINDOW_BLOCK the draft's block core (fixed order, no pool). */
#define DS41F_ATTENTION_CORE_WINDOW_CAUSAL \
	0u /* the backbone's window: positions p - 127 .. p of a row */
#define DS41F_ATTENTION_CORE_WINDOW_BLOCK \
	1u /* the draft's block (ds41f_attention_core_records.h: the block core) */
struct ds41f_attention_core_description {
	struct linear_range
		step; /* read: the step area, its block and row_count rows */
	struct linear_range queries; /* read: FP16 [row_count][64][512] */
	struct linear_range
		ring; /* read: FP16 [session_capacity][ring slots][512] */
	struct linear_range
		pool; /* read: FP16 [session_capacity][context / pool_ratio][512] */
	struct linear_range selection; /* read: int32 [row_count][512] */
	struct linear_range sinks; /* read: float32 [64] */
	struct linear_range rotation; /* read: float32 [row_count][3][32][2] */
	struct linear_range
		output; /* written: bfloat16 [row_count][64][512] (output_compact:
                                                   [row_count][head_count][512], the launch's heads alone) */
	struct linear_range
		scores; /* the reference order's scratch: float32 [row_count][64][640] */
	uint32_t row_count;
	uint32_t session_capacity;
	uint32_t context_token_limit;
	uint32_t pool_ratio; /* 0: the window alone */
	uint32_t first_head;
	uint32_t head_count;
	enum linear_order_code order;
	uint32_t arithmetic_class; /* of the card (backend_seam.h): the launch of the exact profile */
	uint32_t window_mode; /* DS41F_ATTENTION_CORE_WINDOW_CAUSAL or _BLOCK */
	uint32_t output_compact; /* 0 or 1: a TP rank's output rows of its own heads */
	uint32_t cone_layer; /* 0, or the layer (a decoder layer, ds41f_geometry.h) whose rows the
                                                   step flags STEP_ROW_CONE past it skip (step_records.h) */
	uint32_t most_heads_per_block; /* 0, or the reference order's most heads a block (a multiple of 8):
                                                   more blocks, the same bits (ds41f_attention_core_records.h) */
	uint32_t pool_records; /* 0, or 1: the pool holds FP4 records (--attention_pool_fp4), read by the
                                                   records' kernels */
	uint32_t step_row_first; /* the step's row that the launch's row 0 is (a span of a chunk, --span_core): step
				    then holds its block and step_row_first + row_count rows; 0 with the block core */
	uint32_t softmax_once; /* 0, or 1 (--core_softmax_once): the reference order's softmax once a row, then the
				  values, the same bits, where it applies (class 80, an FP16 pool, whole blocks of
				  16 heads, most_heads_per_block 0); elsewhere the launches without it. The scores
				  are overwritten. */
	uint32_t row_blocks; /* 0, or 1 (--core_row_blocks): with softmax_once where that applies and all 64 heads: the
				scores and the values of a row by one block each, the same bits; elsewhere the launches
				without it. DS41F_ATTENTION_CORE_ROWS_JOINED: the softmax by the values' block too, two
				launches, and the scores stay. DS41F_ATTENTION_CORE_ROWS_SPAN: so too, the scores by
				two blocks a row. DS41F_ATTENTION_CORE_ROWS_RANK: so too for a launch of a rank's
				DS41F_STEP_CORE_HEADS heads */
};
/* The core of a step of up to eight rows, whose scores array nothing else holds behind its layer's scan. A tensor-
 * parallel rank's 16 heads with a pool, in the fixed order on class 80, take two launches by way of the scores
 * (DS41F_STEP_CORE_*): the same bits as the one launch. Every other description: ds41f_attention_core_prepare. */
MUST_CHECK result_status ds41f_attention_core_step_prepare(
	const struct ds41f_attention_core_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_attention_core_kernels *kernels,
	struct kernel_launch launches_out[DS41F_ATTENTION_CORE_MOST_LAUNCHES],
	uint32_t *launch_count_out);
/* The values' launch of a prepared core with the scores held (--step_shell_kernels; ds41f_attention_core_records.h):
 * held_kernel's in the place of attention_core_values', the same bits, where the launches are the reference order's two
 * on class 80 over an FP16 pool and the values' blocks take 16 heads. False, and the launches as they were, elsewhere
 * and with BACKEND_NO_KERNEL. */
bool ds41f_attention_core_scores_hold(
	const struct ds41f_attention_core_description *description,
	uint32_t held_kernel, struct kernel_launch *launches,
	uint32_t launch_count);
MUST_CHECK result_status ds41f_attention_core_prepare(
	const struct ds41f_attention_core_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_attention_core_kernels *kernels,
	struct kernel_launch launches_out[DS41F_ATTENTION_CORE_MOST_LAUNCHES],
	uint32_t *launch_count_out);

#endif
