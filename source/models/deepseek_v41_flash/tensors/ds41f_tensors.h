/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tensors.h: the tensor rules the plan and the TP plans read.
 */
#ifndef DS41F_TENSORS_H
#define DS41F_TENSORS_H

#include <stdbool.h>

#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/product_records.h"
#include "engine/program/step_records.h"
#include "engine/program/arena_range.h"
#include "engine/formats/weights/weight_format_seam.h"
#include "models/deepseek_v41_flash/head_screen/ds41f_head_screen_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_router_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/library/block_scaled_linear/expert_tile_records.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_site_front_records.h"
#include "engine/engram/engram.h"

#define DS41F_ARRAY_ALIGNMENT_BYTES \
	256u /* ours: what the cards' allocations give an array */
#define DS41F_CHECKPOINT_SESSION_BYTES \
	((uint64_t)(DS41F_WINDOW - 1u) * DS41F_STATE_ROW_BYTES)
#define DS41F_COMPRESSOR_SESSION_BYTES \
	65536u /* = DS41F_ATTENTION_SLOTS_SESSION_BYTES: ds41f_program_views.c */
#define DS41F_SPAN_ROWS \
	64u /* ours: 8 slabs, the rows of a chunk's queries launch */
#define DS41F_CORE_SPAN_ROWS \
	512u /* ours: --core_row_blocks: the most rows of a span, whose scratch lies in the pair arrays */
#define DS41F_HALF_VIEWS \
	2u /* ours: a wide plan's views of the chunk's two halves */
#define DS41F_PRODUCER_ARRIVALS_BYTES                            \
	((uint64_t)LINEAR_MAXIMUM_ROWS * DS41F_EXPERTS_PER_ROW * \
	 (DS41F_EXPERT_INNER / LINEAR_VALUES_PER_BLOCK) * sizeof(uint32_t))
#define DS41F_FUSED_SCRATCH_BYTES \
	(DS41F_SITE_FRONT_SCRATCH_BYTES + DS41F_PRODUCER_ARRIVALS_BYTES)
#define DS41F_ENGRAM_WIDTH \
	(DS41F_ENGRAM_ROWS_PER_TOKEN * ENGRAM_VALUE_BYTES_VALUE)
#define DS41F_BF16 LINEAR_BFLOAT16_BYTES
#define DS41F_F32 LINEAR_SUM_BYTES
#define DS41F_DRAFT_EMBEDDING_BYTES \
	((uint64_t)DS41F_VOCABULARY_VALUE * DS41F_HIDDEN_ROW_BYTES)
/* --draft_quantized_embedding: the copy's rows in int8, then a float32 scale a row (ds41f_hyper_embed_arguments) */
#define DS41F_DRAFT_EMBEDDING_CODES_BYTES \
	((uint64_t)DS41F_VOCABULARY_VALUE * (DS41F_HIDDEN + sizeof(float)))
#define DS41F_EMBEDDING_CODE_MOST \
	127.0f /* ours: a row's codes -127..127, its scale its largest magnitude / 127 */
#define DS41F_EMBEDDING_COPY_PIECE_BYTES \
	(16ull << 20u) /* ours: what the draft's copy stages at a time */

/* The tensors of a layer, of a routed expert (in the order of an expert table's row) and outside the layers. */
enum ds41f_layer_tensor {
	DS41F_TENSOR_ATTENTION_NORM,
	DS41F_TENSOR_FFN_NORM,
	DS41F_TENSOR_ATTENTION_MIX,
	DS41F_TENSOR_ATTENTION_MIX_BASE,
	DS41F_TENSOR_ATTENTION_MIX_SCALE,
	DS41F_TENSOR_FFN_MIX,
	DS41F_TENSOR_FFN_MIX_BASE,
	DS41F_TENSOR_FFN_MIX_SCALE,
	DS41F_TENSOR_SINK,
	DS41F_TENSOR_QUERY_DOWN,
	DS41F_TENSOR_QUERY_NORM,
	DS41F_TENSOR_QUERY_UP,
	DS41F_TENSOR_WINDOW,
	DS41F_TENSOR_WINDOW_NORM,
	DS41F_TENSOR_OUTPUT_GROUPS,
	DS41F_TENSOR_OUTPUT,
	DS41F_TENSOR_ROUTER,
	DS41F_TENSOR_ROUTER_BIAS,
	DS41F_TENSOR_SHARED_GATE,
	DS41F_TENSOR_SHARED_UP,
	DS41F_TENSOR_SHARED_DOWN,
	DS41F_TENSOR_COMPRESSOR,
	DS41F_TENSOR_COMPRESSOR_GATE,
	DS41F_TENSOR_COMPRESSOR_NORM,
	DS41F_TENSOR_KEY,
	DS41F_TENSOR_KEY_NORM,
	DS41F_TENSOR_INDEX_QUERY_UP,
	DS41F_TENSOR_INDEX_WEIGHTS,
	DS41F_TENSOR_ENGRAM,
	DS41F_TENSOR_ENGRAM_QUERY,
	DS41F_TENSOR_ENGRAM_KEY,
	DS41F_TENSOR_ENGRAM_VALUE, /* engram_split (ds41f_plan.h): engram.wkv's rows of the value, apart */
	DS41F_TENSOR_LAYER_COUNT
};
enum ds41f_expert_tensor {
	DS41F_TENSOR_GATE,
	DS41F_TENSOR_UP,
	DS41F_TENSOR_DOWN,
	DS41F_TENSOR_EXPERT_COUNT
};
enum ds41f_global_tensor {
	DS41F_TENSOR_EMBEDDING,
	DS41F_TENSOR_NORM,
	DS41F_TENSOR_HEAD,
	DS41F_TENSOR_GLOBALS
};
/* The draft's tensors outside its stages: main_proj and main_norm (stage 0's), its final norm, the Markov head's two
 * matrices and the confidence projection (stage 2's). */
enum ds41f_draft_global {
	DS41F_TENSOR_DRAFT_MAIN_PROJECTION,
	DS41F_TENSOR_DRAFT_MAIN_NORM,
	DS41F_TENSOR_DRAFT_NORM,
	DS41F_TENSOR_DRAFT_MARKOV_EMBEDDING,
	DS41F_TENSOR_DRAFT_MARKOV_HEAD,
	DS41F_TENSOR_DRAFT_CONFIDENCE,
	DS41F_TENSOR_DRAFT_GLOBALS
};

/* Which cards hold an array: those that run the embedding, a layer or the head; a layer; an index layer; a source;
 * a 2-to-1 source; an n-gram layer; the head (the card that samples); the candidate source or a layer that reads its
 * candidates; the draft (the result card, with the draft admitted; with draft_layers every rank of a TP stage); the
 * draft's copy of the embedding (the result card); the heads by codes (the result card, --draft_quantized_head or
 * --head_screen); what the screened head holds beside them, and its state of a step (likewise, --head_screen). */
enum ds41f_holder {
	DS41F_HOLDER_TRUNK,
	DS41F_HOLDER_LAYER,
	DS41F_HOLDER_INDEX,
	DS41F_HOLDER_SOURCE,
	DS41F_HOLDER_POOLED,
	DS41F_HOLDER_ENGRAM,
	DS41F_HOLDER_RESULT,
	DS41F_HOLDER_CANDIDATES,
	DS41F_HOLDER_DRAFT,
	DS41F_HOLDER_DRAFT_COPY,
	DS41F_HOLDER_DRAFT_CODES,
	DS41F_HOLDER_HEAD_SCREEN,
	DS41F_HOLDER_SCREEN_STATE
};

/* Which rows an array has: a chunk's, the plan's row capacity (what a wide step carries whole: the streams and what a
 * launch over the whole chunk reads or writes); a span's, DS41F_SPAN_ROWS at most (what a launch over a span of
 * a chunk's slabs writes for those slabs to read at their rows before the next span's launch); a slab's, the rows a
 * thin launch takes (at most LINEAR_MAXIMUM_ROWS: scratch the slabs of a wide step reuse one after another); or those
 * of a draft's site, DS41F_SITE_ROWS at most (its slabs at their rows). */
enum ds41f_rows {
	DS41F_ROWS_CHUNK,
	DS41F_ROWS_SPAN,
	DS41F_ROWS_SLAB,
	DS41F_ROWS_SITE,
	DS41F_ROWS_DRAFT
}; /* configured draft block, never a chunk */

/* A slab's rows under a row capacity: the most rows a thin step carries. */
static inline uint32_t ds41f_slab_rows(uint32_t row_capacity)
{
	return row_capacity < LINEAR_MAXIMUM_ROWS ? row_capacity :
						    LINEAR_MAXIMUM_ROWS;
}

/* A span's rows under a row capacity. */
static inline uint32_t ds41f_span_rows(uint32_t row_capacity)
{
	return row_capacity < DS41F_SPAN_ROWS ? row_capacity : DS41F_SPAN_ROWS;
}

/* A draft's site's rows under a row capacity: a BATCH step's sessions times their block, at most 48. */
#define DS41F_SITE_ROWS 64u
static inline uint32_t ds41f_site_rows(uint32_t row_capacity)
{
	return row_capacity < DS41F_SITE_ROWS ? row_capacity : DS41F_SITE_ROWS;
}

/* X(array, bytes a row, bytes besides, holder, rows). Apart: SESSIONS has STEP_SESSION_BYTES a session slot,
 * INDEX_SCORES FP16 [row][the most entries an index layer of the card scores], plus the split selection annex
 * described in ds41f_index_scan.h where its capacity is eligible; ENGRAM_ROWS uint8 [table of the card]
 * [row][24][ENGRAM_ROW_BYTES] (model_program.h); JOBS the more of a thin step's 6 a row and the wide select's
 * table for the row capacity, ROUTER_COUNTS and ROUTER_TILES the wide select's for it (ds41f_router.h); VIEWS a step
 * view's block and rows (model_program.h) for each slab of a chunk, none where a chunk is one slab; COMPRESSOR_KV half
 * its
 * row on a card that holds no 2-to-1 source. The output of a product is named for it. An array that a chunk's launches
 * read or write across its slabs is a chunk's: what a launch over the chunk (a piece of it: linear.h's and
 * dense_linear.h's wide launches) reads or writes, which its slabs' launches write or read at their rows (the query
 * rank, the window input, the heads and the indexer's, the attention output, the groups, the sublayer output, the
 * shared expert's gate and up, the n-gram values and projection, the indexer's weights, the compressor's products;
 * ds41f_program_walk.c's chunk walk), and what a full program reads across its slabs: QUERY_NORMED from layer 20's
 * front to the rest of it, CANDIDATES from layer 20 to the candidate readers. The queries and the index queries are a
 * span's, the core's scratch a span's or a slab's, in a TP plan a chunk's (ds41f_array_rows). A product's rows lie
 * packed at its output's row: COMPRESSOR_KV of a 1-to-1 source, bfloat16, at half its row. The draft's
 * (dspark_v1/DESIGN.md 5.2): ROUND, the round record (step_records.h) right behind RESULT, so that one download takes
 * both; DRAFT_EMBEDDING, the copy of embed.weight (with embedding_codes, in int8 a row); DRAFT_CODES, the two heads in
 * 4 bits (ds41f_draft_head_records.h); HEAD_SCREEN and SCREEN_STATE, the head's fifth bits and bounds and what a step's
 * screen leaves (ds41f_head_screen_records.h); DRAFT_TAPS (model layout's draft taps) and what the context makes of
 * them, main_proj's quantized rows (a piece's packed at their width), its output, main_norm's and each stage's wkv
 * product, a chunk's; the step area the draft's launches read, its one-row views, logits, one-row result areas,
 * pre-norm collapse and Markov rows of the block's positions. On a TP plan DRAFT_TAP_CODES to DRAFT_MAIN_X lie in
 * ATTENTION_SCORES (ds41f_card_lay_out_attention). */
#define DS41F_OFFICIAL_SCRATCH_BYTES (128ull * 1024ull)
#define DS41F_ARRAYS(X)                                                               \
	X(FREQUENCIES, 0, sizeof(float[DS41F_THETAS][DS41F_FREQUENCIES]),             \
	  DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)                                       \
	X(STEP, STEP_ROW_BYTES_VALUE, STEP_BLOCK_BYTES_VALUE,                         \
	  DS41F_HOLDER_TRUNK, DS41F_ROWS_CHUNK)                                       \
	X(VIEWS, 0, 0, DS41F_HOLDER_TRUNK, DS41F_ROWS_CHUNK)                          \
	X(RESULT, STEP_ROW_RESULT_BYTES, STEP_RESULT_BYTES,                           \
	  DS41F_HOLDER_RESULT, DS41F_ROWS_SLAB)                                       \
	X(ROUND, 0, STEP_ROUND_BYTES, DS41F_HOLDER_DRAFT, DS41F_ROWS_CHUNK)           \
	X(SESSIONS, 0, 0, DS41F_HOLDER_RESULT, DS41F_ROWS_CHUNK)                      \
	X(STREAMS, DS41F_STREAMS_ROW_BYTES, 0, DS41F_HOLDER_TRUNK,                    \
	  DS41F_ROWS_CHUNK)                                                           \
	X(CARRIED_PRE, DS41F_SITE_ROW_BYTES, 0, DS41F_HOLDER_TRUNK,                   \
	  DS41F_ROWS_CHUNK)                                                           \
	X(HIDDEN, DS41F_HIDDEN_ROW_BYTES, 0, DS41F_HOLDER_TRUNK,                      \
	  DS41F_ROWS_CHUNK) /* a site's normed input */                               \
	X(ROTATION, DS41F_ROTATION_ROW_BYTES, 0, DS41F_HOLDER_LAYER,                  \
	  DS41F_ROWS_CHUNK)                                                           \
	X(MIXES, DS41F_MIXES_ROW_BYTES, 0, DS41F_HOLDER_LAYER,                        \
	  DS41F_ROWS_CHUNK)                                                           \
	X(POST, DS41F_SITE_ROW_BYTES, 0, DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)        \
	X(COMB, DS41F_COMB_ROW_BYTES, 0, DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)        \
	X(ROW_CODES, DS41F_WIDEST_ROW, 0, DS41F_HOLDER_LAYER,                         \
	  DS41F_ROWS_CHUNK) /* every quantized row: linear.h */                       \
	X(ROW_EXPONENTS, DS41F_WIDEST_ROW / LINEAR_VALUES_PER_BLOCK, 0,               \
	  DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)                                       \
	X(ROW_OPERANDS, DS41F_WIDEST_ROW *DS41F_BF16, 0, DS41F_HOLDER_LAYER,          \
	  DS41F_ROWS_CHUNK)                                                           \
	X(QUERY_RANK, DS41F_QUERY_RANK *DS41F_BF16, 0, DS41F_HOLDER_LAYER,            \
	  DS41F_ROWS_CHUNK) /* wq_a */                                                \
	X(WINDOW_INPUT, DS41F_HEAD_DIMS *DS41F_BF16, 0, DS41F_HOLDER_LAYER,           \
	  DS41F_ROWS_CHUNK) /* wkv */                                                 \
	X(QUERY_NORMED, DS41F_QUERY_RANK *DS41F_BF16, 0, DS41F_HOLDER_LAYER,          \
	  DS41F_ROWS_CHUNK) /* qr */                                                  \
	X(HEADS, DS41F_HEADS_ROW_BYTES, 0, DS41F_HOLDER_LAYER,                        \
	  DS41F_ROWS_CHUNK) /* wq_b */                                                \
	X(QUERIES, DS41F_HEADS_ROW_BYTES, 0, DS41F_HOLDER_LAYER,                      \
	  DS41F_ROWS_CHUNK) /* a span at a time; chunk_core's */                      \
	X(ATTENTION_OUTPUT, DS41F_HEADS_ROW_BYTES, 0, DS41F_HOLDER_LAYER,             \
	  DS41F_ROWS_CHUNK)                                                           \
	X(ATTENTION_SCORES,                                                           \
	  DS41F_HEADS_VALUE *(DS41F_WINDOW + DS41F_SELECTED) * DS41F_F32, 0,          \
	  DS41F_HOLDER_LAYER,                                                         \
	  DS41F_ROWS_CHUNK) /* the core's scratch: a slab's, a span's or a chunk's */ \
	X(GROUPS, DS41F_WIDEST_ROW *DS41F_BF16, 0, DS41F_HOLDER_LAYER,                \
	  DS41F_ROWS_CHUNK) /* wo_a */                                                \
	X(SUBLAYER_OUTPUT, DS41F_HIDDEN_ROW_BYTES, 0, DS41F_HOLDER_LAYER,             \
	  DS41F_ROWS_CHUNK) /* wo_b */                                                \
	X(ROUTER_SCORES, DS41F_ROUTER_ROW_BYTES, 0, DS41F_HOLDER_LAYER,               \
	  DS41F_ROWS_CHUNK)                                                           \
	X(AFFINITIES, DS41F_ROUTER_ROW_BYTES, 0, DS41F_HOLDER_LAYER,                  \
	  DS41F_ROWS_CHUNK) /* the router's, of each expert */                        \
	X(ROUTER_PICKS, DS41F_EXPERTS_PER_ROW * sizeof(struct router_pick), 0,        \
	  DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)                                       \
	X(ROUTER_COUNTS, 0, 0, DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)                  \
	X(ROUTER_PAIRS, DS41F_EXPERTS_PER_ROW * sizeof(struct wide_pair), 0,          \
	  DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)                                       \
	X(ROUTER_RUNS, 0, DS41F_EXPERTS * sizeof(struct wide_run),                    \
	  DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)                                       \
	X(ROUTER_TILES, 0, 0, DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)                   \
	X(JOBS, DS41F_EXPERTS_PER_ROW *EXPERT_JOB_BYTES, 0,                           \
	  DS41F_HOLDER_LAYER, DS41F_ROWS_SLAB)                                        \
	X(PAIR_HIDDEN, DS41F_PAIR_WIDTH *DS41F_BF16, 0, DS41F_HOLDER_LAYER,           \
	  DS41F_ROWS_CHUNK) /* the shared expert's too */                             \
	X(PAIR_CODES, DS41F_PAIR_WIDTH, 0, DS41F_HOLDER_LAYER,                        \
	  DS41F_ROWS_CHUNK)                                                           \
	X(PAIR_EXPONENTS, DS41F_PAIR_WIDTH / LINEAR_VALUES_PER_BLOCK, 0,              \
	  DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)                                       \
	X(PAIR_OPERANDS, DS41F_PAIR_WIDTH *DS41F_BF16, 0, DS41F_HOLDER_LAYER,         \
	  DS41F_ROWS_CHUNK)                                                           \
	X(PAIR_OUTPUT, DS41F_EXPERTS_PER_ROW *DS41F_HIDDEN_ROW_BYTES, 0,              \
	  DS41F_HOLDER_LAYER, DS41F_ROWS_CHUNK)                                       \
	X(ROW_SUMS, DS41F_HIDDEN *DS41F_F32, 0, DS41F_HOLDER_LAYER,                   \
	  DS41F_ROWS_CHUNK)                                                           \
	X(SHARED_GATE, DS41F_EXPERT_INNER *DS41F_BF16, 0, DS41F_HOLDER_LAYER,         \
	  DS41F_ROWS_CHUNK)                                                           \
	X(SHARED_UP, DS41F_EXPERT_INNER *DS41F_BF16, 0, DS41F_HOLDER_LAYER,           \
	  DS41F_ROWS_CHUNK)                                                           \
	X(SHARED_OUTPUT, DS41F_HIDDEN_ROW_BYTES, 0, DS41F_HOLDER_LAYER,               \
	  DS41F_ROWS_CHUNK)                                                           \
	X(INDEX_HEADS, DS41F_INDEX_QUERIES_ROW_BYTES, 0, DS41F_HOLDER_INDEX,          \
	  DS41F_ROWS_CHUNK) /* the indexer's wq_b */                                  \
	X(INDEX_QUERIES, DS41F_INDEX_QUERIES_ROW_BYTES, 0, DS41F_HOLDER_INDEX,        \
	  DS41F_ROWS_CHUNK)                                                           \
	X(INDEX_WEIGHTS, DS41F_INDEX_WEIGHTS_ROW_BYTES, 0, DS41F_HOLDER_INDEX,        \
	  DS41F_ROWS_CHUNK)                                                           \
	X(INDEX_SCORES, 0, 0, DS41F_HOLDER_INDEX, DS41F_ROWS_SLAB)                    \
	X(CANDIDATES, DS41F_CANDIDATES_ROW_BYTES, 0, DS41F_HOLDER_CANDIDATES,         \
	  DS41F_ROWS_CHUNK) /* uint32 [row][2,048] */                                 \
	X(COMPRESSOR_KV, DS41F_HEAD_DIMS *DS41F_F32, 0, DS41F_HOLDER_SOURCE,          \
	  DS41F_ROWS_CHUNK)                                                           \
	X(COMPRESSOR_SCORE, DS41F_HEAD_DIMS *DS41F_F32, 0,                            \
	  DS41F_HOLDER_POOLED, DS41F_ROWS_CHUNK)                                      \
	X(LATENT, DS41F_HEAD_DIMS *DS41F_BF16, 0, DS41F_HOLDER_SOURCE,                \
	  DS41F_ROWS_CHUNK) /* bfloat16, for wk */                                    \
	X(KEY_INPUT, DS41F_KEY_BYTES, 0, DS41F_HOLDER_SOURCE,                         \
	  DS41F_ROWS_CHUNK) /* wk */                                                  \
	X(ENGRAM_ROWS, 0, 0, DS41F_HOLDER_ENGRAM, DS41F_ROWS_CHUNK)                   \
	X(ENGRAM_VALUES, DS41F_ENGRAM_WIDTH *DS41F_BF16, 0,                           \
	  DS41F_HOLDER_ENGRAM, DS41F_ROWS_CHUNK)                                      \
	X(ENGRAM_PROJECTION, (DS41F_STREAMS + 1u) * DS41F_HIDDEN_ROW_BYTES, 0,        \
	  DS41F_HOLDER_ENGRAM, DS41F_ROWS_CHUNK)                                      \
	X(LOGITS, DS41F_LOGITS_ROW_BYTES, 0, DS41F_HOLDER_RESULT,                     \
	  DS41F_ROWS_SLAB)                                                            \
	X(SAMPLER_WEIGHTS, DS41F_LOGITS_ROW_BYTES, 0, DS41F_HOLDER_RESULT,            \
	  DS41F_ROWS_SLAB)                                                            \
	X(DRAFT_EMBEDDING, 0, DS41F_DRAFT_EMBEDDING_BYTES,                            \
	  DS41F_HOLDER_DRAFT_COPY, DS41F_ROWS_CHUNK)                                  \
	X(DRAFT_CODES, 0, DS41F_DRAFT_CODES_BYTES, DS41F_HOLDER_DRAFT_CODES,          \
	  DS41F_ROWS_CHUNK) /* ds41f_draft_head_records.h */                          \
	X(HEAD_SCREEN, 0, DS41F_SCREEN_BYTES, DS41F_HOLDER_HEAD_SCREEN,               \
	  DS41F_ROWS_CHUNK)                                                           \
	X(SCREEN_STATE, 0, DS41F_SCREEN_STATE_BYTES,                                  \
	  DS41F_HOLDER_SCREEN_STATE, DS41F_ROWS_CHUNK)                                \
	X(DRAFT_TAPS, DS41F_DRAFT_TAP_ROW_BYTES, 0, DS41F_HOLDER_DRAFT,               \
	  DS41F_ROWS_CHUNK)                                                           \
	X(DRAFT_TAP_CODES, DS41F_DRAFT_FEATURES, 0, DS41F_HOLDER_DRAFT,               \
	  DS41F_ROWS_CHUNK)                                                           \
	X(DRAFT_TAP_EXPONENTS, DS41F_DRAFT_FEATURES / LINEAR_VALUES_PER_BLOCK,        \
	  0, DS41F_HOLDER_DRAFT, DS41F_ROWS_CHUNK)                                    \
	X(DRAFT_TAP_OPERANDS, DS41F_DRAFT_FEATURES *DS41F_BF16, 0,                    \
	  DS41F_HOLDER_DRAFT, DS41F_ROWS_CHUNK)                                       \
	X(DRAFT_MAIN, DS41F_HIDDEN_ROW_BYTES, 0, DS41F_HOLDER_DRAFT,                  \
	  DS41F_ROWS_CHUNK) /* main_proj */                                           \
	X(DRAFT_MAIN_X, DS41F_HIDDEN_ROW_BYTES, 0, DS41F_HOLDER_DRAFT,                \
	  DS41F_ROWS_CHUNK) /* main_norm */                                           \
	X(DRAFT_WINDOW_0, DS41F_HEAD_DIMS *DS41F_BF16, 0, DS41F_HOLDER_DRAFT,         \
	  DS41F_ROWS_CHUNK) /* mtp.0.attn.wkv */                                      \
	X(DRAFT_WINDOW_1, DS41F_HEAD_DIMS *DS41F_BF16, 0, DS41F_HOLDER_DRAFT,         \
	  DS41F_ROWS_CHUNK)                                                           \
	X(DRAFT_WINDOW_2, DS41F_HEAD_DIMS *DS41F_BF16, 0, DS41F_HOLDER_DRAFT,         \
	  DS41F_ROWS_CHUNK)                                                           \
	X(DRAFT_STEP, STEP_ROW_BYTES_VALUE, STEP_BLOCK_BYTES_VALUE,                   \
	  DS41F_HOLDER_DRAFT, DS41F_ROWS_DRAFT)                                       \
	X(DRAFT_VIEWS, STEP_DRAFT_VIEW_BYTES, 0, DS41F_HOLDER_DRAFT,                  \
	  DS41F_ROWS_DRAFT)                                                           \
	X(DRAFT_LOGITS, DS41F_LOGITS_ROW_BYTES, 0, DS41F_HOLDER_DRAFT,                \
	  DS41F_ROWS_DRAFT)                                                           \
	X(DRAFT_RESULTS, STEP_DRAFT_RESULT_BYTES, 0, DS41F_HOLDER_DRAFT,              \
	  DS41F_ROWS_DRAFT)                                                           \
	X(DRAFT_COLLAPSE, DS41F_HIDDEN_ROW_BYTES, 0, DS41F_HOLDER_DRAFT,              \
	  DS41F_ROWS_DRAFT)                                                           \
	X(DRAFT_MARKOV, DS41F_MARKOV_RANK *DS41F_BF16, 0, DS41F_HOLDER_DRAFT,         \
	  DS41F_ROWS_DRAFT)
#define DS41F_ENUMERATOR(array, ...) DS41F_ARRAY_##array,
enum ds41f_array { DS41F_ARRAYS(DS41F_ENUMERATOR) DS41F_ARRAY_COUNT };
#undef DS41F_ENUMERATOR

/* The rows an array has in a plan (enum ds41f_rows): kind, its DS41F_ARRAYS entry's, but in a PP plan (no
 * chunk_attention_arrays: neither TP's chunk_core nor its queries_piece runs) the attention core's scratch is a span's
 * with span_core, else a slab's, as each span's or slab's core takes it in turn, and the queries and the index queries
 * are a span's, as the chunk walk writes each span's ahead of its first slab. With core_overlay (--core_row_blocks) all
 * three are a slab's, a thin step's: a chunk's lie in the pair arrays (ds41f_plan.h). pairs_narrow (ds41f_plan.h, a TP
 * stage's alone): the pair arrays are a draft's site's; heads_narrow the same for wq_b's outputs. The plan sizes an
 * array by it and the programs lay a view's rows into the array by it. */
static inline enum ds41f_rows
ds41f_array_rows(bool chunk_attention_arrays, bool span_core, bool core_overlay,
		 bool pairs_narrow, bool heads_narrow, enum ds41f_array array,
		 enum ds41f_rows kind)
{
	if ((pairs_narrow && array >= DS41F_ARRAY_PAIR_HIDDEN &&
	     array <= DS41F_ARRAY_PAIR_OUTPUT) ||
	    (heads_narrow && array == DS41F_ARRAY_HEADS))
		return DS41F_ROWS_SITE;
	if (chunk_attention_arrays)
		return kind;
	const bool scores = array == DS41F_ARRAY_ATTENTION_SCORES;
	if (!scores && array != DS41F_ARRAY_QUERIES &&
	    array != DS41F_ARRAY_INDEX_QUERIES)
		return kind;
	return core_overlay || (scores && !span_core) ? DS41F_ROWS_SLAB :
							DS41F_ROWS_SPAN;
}

/* Where a tensor lies: the arena of card, from stored.byte_offset; a vector has input_size 1. All zero for a tensor
 * of a layer that has none. */
struct ds41f_tensor {
	struct linear_range stored;
	struct matrix_shape_record shape;
	enum weight_format_code weight_format;
	uint32_t card;
	int32_t fold_reference; /* 0: reference order; set at relaxed load after scale checks */
	uint32_t scale_form; /* of a routed expert's E2M1 matrix: enum expert_scale_form */
};
#define DS41F_MATRIX_DIMENSIONS 2u

/* A tensor as the programs read it: element type, outputs and inputs (0 for a vector), format and its bits, the
 * layers that have it. The shapes are REF's and CFG's (ds41f_geometry.h); the formats the converter's. */
struct ds41f_tensor_rule {
	const char *name;
	uint32_t element_type;
	uint32_t dimensions[DS41F_MATRIX_DIMENSIONS];
	uint32_t weight_format;
	uint32_t bits_per_weight;
	uint64_t layers;
};

extern const struct ds41f_tensor_rule
	ds41f_layer_rules[DS41F_TENSOR_LAYER_COUNT];
extern const struct ds41f_tensor_rule
	ds41f_expert_rules[DS41F_TENSOR_EXPERT_COUNT];
extern const struct ds41f_tensor_rule ds41f_global_rules[DS41F_TENSOR_GLOBALS];
/* Whether a pack's tensor is its rule's, or for a dense matrix of the original weights the same matrix in a code of a
 * FITQ 2.0 folder (--fitq2_dense). */
struct pack_tensor;
bool ds41f_tensor_fits(const struct ds41f_tensor_rule *rule,
		       const struct pack_tensor *tensor);
extern const struct ds41f_tensor_rule
	ds41f_draft_router_rules[DS41F_TENSOR_ROUTER_BIAS -
				 DS41F_TENSOR_ROUTER + 1u];
extern const struct ds41f_tensor_rule
	ds41f_draft_rules[DS41F_TENSOR_DRAFT_GLOBALS];

#endif
