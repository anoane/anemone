/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_core_records.h: the record of the attention core and what its kernels compute. C11 and CUDA,
 * including of the engine ds41f_geometry.h and step_records.h alone: for ds41f_attention_core.cu, the host code that
 * prepares their launch (ds41f_attention_core.h), the tests. REF is the reference's inference/model.py, KER its
 * kernel.py.
 *
 * Contract:
 *   - attention_core_entry(record, arena) in ds41f_attention_core.cu: the sparse attention of one layer
 *     (REF:780, KER:311-403) for each row r below the row_count of the step block at step_offset (step_records.h)
 *     and each head of first_head .. first_head + 8 grid[1] - 1. A row at position p of session s reads 640 keys
 *     in this order: the window, keys 0 .. 127 the positions p - 127 .. p, none below 0 (the decode order of
 *     REF:422-424), from slot q mod DS41F_RING_SLOTS of session s's ring; then the pool, keys 128 .. 639
 *     the entries the row's selection names, -1 for none, from session s's pool. Rows from row_count on are not
 *     touched: neither what their step rows nor their selections hold is read.
 *   - Arrays (ds41f_geometry.h), whatever heads a launch covers: queries FP16 [row][64][512]; ring FP16
 *     [session][ring slots][512]; pool FP16 [session][context_token_limit / pool_ratio][512]; selection int32
 *     [row][512]:
 *     entries ascending, -1 behind, each below (p + 1) / pool_ratio, all of them where at most 512 are
 *     (REF:561-580); sinks float32 [64] (REF:639); rotation float32 [row][3 uses][32][cos, sin], the record's offset
 *     that of row 0's use: theta 0 at p for the window alone, theta 1 at p with a pool (REF:680-687); output
 *     bfloat16 [row][64][512]; the reference order's scores float32 [row][64][640]
 *     (DS41F_ATTENTION_CORE_SCORES_ROW_BYTES a row: the step's scratch, which nothing else reads or keeps).
 *     Session s's ring lies at ring_offset + s ring_session_stride, its pool at pool_offset + s pool_session_stride.
 *     pool_ratio 0 is the window alone (REF:775): pool and selection are not read.
 *   - Per row and head, in float32 with no fused multiply-add but the tensor cores' and the two of the turning back:
 *       score    q . k as 4 slices of 128 dims, each one chain from +0 of 8 tensor-core instructions of 16
 *                products; the slices added from +0 in ascending order; times DS41F_ATTENTION_CORE_SCALE (REF:651);
 *                -infinity for a key of index -1.
 *       softmax  over groups of 16 keys in key order, a running maximum m from DS41F_ATTENTION_CORE_SCORE_FLOOR
 *                (KER:355). g the group's largest score: where g > m + DS41F_ATTENTION_CORE_RESCALE_STEP, the
 *                output and the sum are multiplied by expf(m - g) and m = g. p = expf(s - m), 0 for no key;
 *                the 16 p of a group are added (key j with key j + 8, then the eight sums 1, 2 and 4 apart) and
 *                sum = sum x factor + that. A group of no key adds nothing and is not run: the window's groups
 *                before position 0 and the pool's beyond the first min(512, (p + 1) / pool_ratio) entries.
 *       values   O += P V: p rounded to FP16 (KER:377 rounds it to bfloat16: the owner's choice), the tensor cores
 *                adding the 16 keys of a group to O.
 *       output   d = sum + expf(sink - m) (KER:383); each value O / d, rounded to bfloat16 (KER:385-387); dims 448
 *                .. 511 then turned back from those bfloat16 values as REF:781 does: x (cos - i sin), the
 *                reference's complex product with the conjugate angle in ds41f_attention_state_records.h's
 *                contractions, (fmaf(x0, cos, x1 sin), fmaf(x1, cos, -(x0 sin))); rounded to bfloat16 again (REF:405).
 *     A value of the output depends on its row's inputs alone: not on the other rows of a launch, its grid or the
 *     heads a launch covers. So a launch may take a chunk's rows from step_row_first on (--span_core): its row r is
 *     the step's row step_row_first + r, and row r of every other array.
 *   - The block core (dspark_v1/DESIGN.md C3), attention_core_block_entry in the fixed order's launch: the draft's
 *     block window. A row's block is the run of the step's rows of its session at consecutive positions b .. e around
 *     it (a thin draft's rows are one block; a BATCHED draft's slab holds several verifiers' blocks), and pool_ratio
 *     is 0. Every row of a block reads the same keys k = 0 .. 128 + e - b, key k the position b - 128 + k (none below
 *     0), from slot q mod DS41F_RING_SLOTS of the session's ring: the 128 positions before the block and the
 *     whole block, which is not causal (REF:1023-1031).
 *     Every step of a row is the fixed order's above (groups of 16 keys in key order, the sink, the output turned
 *     back by the row's own rotation, use 0); the keys run in chronological order, not the reference's slot order.
 *   - The reference order (linear.h), with P as the oracle's stand-in rounds it, is two launches of the same record:
 *     attention_core_scores_entry forms every score of the row's groups as above into scores; then
 *     attention_core_values_entry takes each head's largest, m, from DS41F_ATTENTION_CORE_SCORE_FLOOR up: the
 *     stand-in's maximum (its wide_sparse_attention, state_precision_true.py:324; KER:369's is a running one per 64
 *     keys), and runs the softmax above with that m, which no group's score then passes: p = expf(s - m) is added
 *     unrounded to the sum, and for the values rounded to bfloat16 (KER:339, KER:377), held in FP16 times
 *     DS41F_ATTENTION_CORE_WEIGHT_SCALE: exact from p = 2^-31 up, below that rounded again on FP16's subnormal
 *     grid. Each value O times 1 / that scale (exact) is divided by d. Every other step is the first kernel's.
 *   - The softmax once a row (--core_softmax_once; the reference order on class 80 over FP16 pools): behind the
 *     scores, attention_core_softmax_entry runs the softmax alone and writes the weights and d over the scores it
 *     read; attention_core_weighted_values_entry forms the values of them. The same sums of the same weights: the
 *     same bits. After it the scores array holds no scores.
 *   - The row form (--core_row_blocks; where the softmax runs once a row, a launch of all 64 heads):
 *     attention_core_row_scores_entry forms the scores and attention_core_row_values_entry the values, a block a row
 *     each, around the softmax's launch: every chain and every sum above in the same order, the same bits. With the
 *     softmax joined (row_blocks DS41F_ATTENTION_CORE_ROWS_JOINED) attention_core_row_joined_values_entry forms the
 *     weights and d itself, from the scores into its shared memory, and the scores stay: the same sums again. For the
 *     few rows of a chunk beside decoders (DS41F_ATTENTION_CORE_ROWS_SPAN) attention_core_span_scores_entry shares a
 *     row's groups of keys among two blocks: each score has its whole sum in one of them.
 *     DS41F_ATTENTION_CORE_ROWS_RANK is the joined form of a tensor split's rank, its DS41F_STEP_CORE_HEADS heads from
 *     first_head on: attention_core_rank_scores_entry, two blocks a row that share its groups of keys as above, and
 *     attention_core_rank_values_entry.
 *   - The values with the scores held (--step_shell_kernels; the reference order on class 80 over an FP16 pool, blocks
 *     of 16 heads): attention_core_values_held_entry in place of attention_core_values_entry, the same record and grid,
 *     DS41F_ATTENTION_CORE_HELD_SHARED_BYTES: the same sums in the same order, the same bits.
 *   - The pool's FP4 records (--attention_pool_fp4; ds41f_attention_state_records.h), the reference order alone:
 *     attention_core_scores_records_entry and attention_core_values_records_entry, the same launches over a pool of
 *     DS41F_POOL_FP4_ENTRY_BYTES an entry, the values' blocks DS41F_ATTENTION_CORE_VALUES_RECORDS_BYTES more shared
 *     memory. Each record is turned into the FP16 row above exactly (a code's magnitude times its scale, at most 6
 *     significant bits from 2^-10 to 2688): every later step is the FP16 kernels', so a pool of the records' values
 *     in FP16 gives the same bits. The window's keys stay FP16. Not on class 120's emulation of class 80.
 *   - The launches, each block of DS41F_ATTENTION_CORE_THREADS threads and its dynamic shared memory (above 48
 *     KiB: the backend opts every function in); heads_per_block the heads of a block, first_head the first of the
 *     launch:
 *       fixed order   grid (rows of the program, head_count / 8), DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE.
 *       scores        grid (rows, head_count / (8 t), 640 / DS41F_ATTENTION_CORE_TILE_KEYS),
 *                     DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(t), heads_per_block 8 t: t tiles of 8 heads, the
 *                     largest power of 2 not above the rows (a key a row read once at 8 rows) that divides head_count
 *                     / 8, at most 2 on a card of class 120 native (backend_seam.h).
 *       values        grid (rows, head_count / (8 t), 512 / DS41F_ATTENTION_CORE_TILE_DIMS), blocks of
 *                     DS41F_ATTENTION_CORE_VALUE_THREADS threads, DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(t),
 *                     heads_per_block 8 t: t = 2 from 4 rows where it divides head_count / 8 (not on 120 native), else
 *                     1.
 *       softmax once  in place of the values' launch, two of blocks of DS41F_ATTENTION_CORE_VALUE_THREADS threads:
 *                     grid (rows, head_count / 16, 1), DS41F_ATTENTION_CORE_SOFTMAX_SHARED_BYTES; then grid (rows,
 *                     head_count / (8 t), 512 / DS41F_ATTENTION_CORE_TILE_DIMS),
 *                     DS41F_ATTENTION_CORE_WEIGHTED_SHARED_BYTES(t), heads_per_block 8 t: t = 8 where it divides
 *                     head_count / 8 (PP: a row's keys read once a tile of dims), else 2 (a rank of 16 heads).
 *       row form      the scores: grid (rows, 1, 1), blocks of DS41F_ATTENTION_CORE_ROW_SCORE_THREADS threads,
 *                     DS41F_ATTENTION_CORE_ROW_SCORES_SHARED_BYTES; the softmax's launch as above; the values: grid
 *                     (rows, 1, 1), blocks of DS41F_ATTENTION_CORE_ROW_VALUE_THREADS threads,
 *                     DS41F_ATTENTION_CORE_ROW_VALUES_SHARED_BYTES; heads_per_block 64. Joined: two launches, the
 *                     scores and the values with DS41F_ATTENTION_CORE_ROW_JOINED_SHARED_BYTES; the scores of
 *                     DS41F_ATTENTION_CORE_ROWS_SPAN with grid (rows, 1, DS41F_ATTENTION_CORE_SPAN_SCORE_BLOCKS).
 *                     A rank's: grid (rows, 1, DS41F_ATTENTION_CORE_SPAN_SCORE_BLOCKS), blocks of
 *                     DS41F_ATTENTION_CORE_THREADS threads, DS41F_ATTENTION_CORE_RANK_SCORES_SHARED_BYTES; then grid
 *                     (rows, 1, 1), blocks of DS41F_ATTENTION_CORE_ROW_VALUE_THREADS threads,
 *                     DS41F_ATTENTION_CORE_RANK_VALUES_SHARED_BYTES; heads_per_block DS41F_STEP_CORE_HEADS.
 *       rank online   in place of both rank launches, grid (rows, 1, 1), DS41F_ATTENTION_CORE_ONLINE_THREADS,
 *                     DS41F_ATTENTION_CORE_ONLINE_SHARED_BYTES. Each 32 keys set a new maximum before rounding
 *                     their weights. Earlier values rescale in FP32, so the results can differ.
 *     On a card of class 120 (a PRO that emulates class 80: cli_options.c --pro_emulation=1) the reference order
 *     computes class 80's sums without its tensor cores, its blocks of other shapes:
 *       scores        grid (rows, head_count / DS41F_ATTENTION_CORE_EXACT_SCORE_HEADS, 640 /
 *                     DS41F_ATTENTION_CORE_EXACT_TILE_KEYS), DS41F_ATTENTION_CORE_EXACT_SCORES_SHARED_BYTES.
 *       values        grid (rows, head_count / h, 512 / DS41F_ATTENTION_CORE_TILE_DIMS),
 *                     DS41F_ATTENTION_CORE_EXACT_VALUES_SHARED_BYTES, heads_per_block h: 1, 2, 4 and 2 at 1, 2, up
 *                     to 4 and more rows (measured), the largest that divides head_count.
 *   - The kernel checks nothing. Whoever prepares a launch has checked its record and ranges (ds41f_attention_core.h);
 *     the step driver the step (1 to grid[0] rows, a position below context_token_limit, a slot below
 *     session_capacity); the selection's writer its entries. The checked modules trap where the step or an entry
 *     breaks that, the release modules read no key for an entry outside the session's pool. No atomic operation; no
 *     result depends on timing.
 *   - The record has no padding and the size asserted below, C11 and CUDA.
 */
#ifndef DS41F_ATTENTION_CORE_RECORDS_H
#define DS41F_ATTENTION_CORE_RECORDS_H

#include <stdint.h>

#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "engine/program/step_records.h"

#define DS41F_MODULE_ATTENTION_CORE "ds41f_attention_core"
#define DS41F_MODULE_ATTENTION_CORE_NATIVE \
	"ds41f_attention_core_native" /* class 120 native */
#define DS41F_KERNEL_ATTENTION_CORE "attention_core_entry"
#define DS41F_KERNEL_ATTENTION_CORE_SCORES "attention_core_scores_entry"
#define DS41F_KERNEL_ATTENTION_CORE_VALUES "attention_core_values_entry"
#define DS41F_KERNEL_ATTENTION_CORE_VALUES_HELD \
	"attention_core_values_held_entry"
#define DS41F_KERNEL_ATTENTION_CORE_SOFTMAX "attention_core_softmax_entry"
#define DS41F_KERNEL_ATTENTION_CORE_WEIGHTED_VALUES \
	"attention_core_weighted_values_entry"
#define DS41F_KERNEL_ATTENTION_CORE_ROW_SCORES "attention_core_row_scores_entry"
#define DS41F_KERNEL_ATTENTION_CORE_ROW_VALUES "attention_core_row_values_entry"
#define DS41F_KERNEL_ATTENTION_CORE_ROW_JOINED_VALUES \
	"attention_core_row_joined_values_entry"
#define DS41F_KERNEL_ATTENTION_CORE_SPAN_SCORES \
	"attention_core_span_scores_entry"
#define DS41F_KERNEL_ATTENTION_CORE_PAIR_SCORES \
	"attention_core_pair_scores_entry"
#define DS41F_KERNEL_ATTENTION_CORE_PAIR_VALUES \
	"attention_core_pair_values_entry"
#define DS41F_KERNEL_ATTENTION_CORE_RANK_SCORES \
	"attention_core_rank_scores_entry"
#define DS41F_KERNEL_ATTENTION_CORE_RANK_ONLINE \
	"attention_core_rank_online_entry"
#define DS41F_KERNEL_ATTENTION_CORE_RANK_VALUES \
	"attention_core_rank_values_entry"
#define DS41F_KERNEL_ATTENTION_CORE_BLOCK "attention_core_block_entry"
#define DS41F_KERNEL_ATTENTION_CORE_SCORES_RECORDS \
	"attention_core_scores_records_entry"
#define DS41F_KERNEL_ATTENTION_CORE_VALUES_RECORDS \
	"attention_core_values_records_entry"

/* The fixed order of a tensor-parallel rank's step on class 80 (ds41f_attention_core_step_prepare): the reference
 * order's scores, then attention_core_entry with a grid z of strips of the values. A block forms its heads'
 * probabilities group by group while its strip loads */
#define DS41F_STEP_CORE_GROUPS 40u /* of 16 keys */
#define DS41F_STEP_CORE_HEADS 16u /* a rank's */
#define DS41F_STEP_CORE_STRIP_DIMS 64u /* of a head's 512 */
#define DS41F_STEP_CORE_WIDE_TILES 2u /* of 8 heads in a block, from */
#define DS41F_STEP_CORE_WIDE_ROWS 5u /* these rows on; one tile below */
/* 8 heads' FP16 weights, three float tables of their groups and the denominators */
#define DS41F_STEP_CORE_TILE_BYTES 14112u
#define DS41F_STEP_CORE_SHARED_BYTES(tiles)                       \
	(DS41F_ATTENTION_CORE_KEYS * DS41F_STEP_CORE_STRIP_DIMS * \
		 (uint32_t)sizeof(uint16_t) +                     \
	 DS41F_STEP_CORE_TILE_BYTES * (tiles))

#define DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES \
	2u /* its scores, its softmax and values */
#define DS41F_ATTENTION_CORE_SOFTMAX_LAUNCHES \
	2u /* behind the scores with the softmax once a row: it, the values */
#define DS41F_ATTENTION_CORE_ROWS_JOINED \
	2u /* row_blocks: the row form, its softmax in the values' block */
#define DS41F_ATTENTION_CORE_ROWS_SPAN \
	3u /* row_blocks: the same for few rows, its scores by the next's blocks a row */
#define DS41F_ATTENTION_CORE_ROWS_RANK \
	4u /* row_blocks: the same of a rank's DS41F_STEP_CORE_HEADS heads */
#define DS41F_ATTENTION_CORE_SPAN_SCORE_BLOCKS 2u
#define DS41F_ATTENTION_CORE_MOST_LAUNCHES \
	(1u + DS41F_ATTENTION_CORE_SOFTMAX_LAUNCHES)
#define DS41F_ATTENTION_CORE_ARGUMENT_BYTES 120u
#define DS41F_ATTENTION_CORE_KEYS (DS41F_WINDOW + DS41F_SELECTED)
#define DS41F_ATTENTION_CORE_SCORES_ROW_BYTES \
	163840u /* float32 [64][640]: ds41f_attention_core.cu asserts it */
#define DS41F_ATTENTION_CORE_HEADS_PER_BLOCK \
	8u /* the columns of the instruction: batch i11b's heads:8 */
#define DS41F_ATTENTION_CORE_THREADS \
	128u /* 4 warps: a warp a slice of 128 dims */
/* ds41f_attention_core.cu lays out each kernel's shared memory and asserts these sizes */
#define DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE 36256u
#define DS41F_ATTENTION_CORE_TILE_KEYS \
	64u /* of a score block: a group of 16 keys a warp */
#define DS41F_ATTENTION_CORE_SCORE_TILES_MOST \
	8u /* tiles of 8 heads a score block: 1, 2, 4 or 8 */
#define DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(tiles) \
	(DS41F_ATTENTION_CORE_SCORES_FIXED_BYTES +      \
	 (tiles) * DS41F_ATTENTION_CORE_SCORES_TILE_BYTES)
#define DS41F_ATTENTION_CORE_SCORES_FIXED_BYTES \
	66048u /* the warps' stages, the tile's rows */
#define DS41F_ATTENTION_CORE_SCORES_TILE_BYTES 8320u /* a tile's queries */
#define DS41F_ATTENTION_CORE_VALUE_THREADS 256u /* of a value block: 8 warps */
#define DS41F_ATTENTION_CORE_TILE_DIMS \
	128u /* of a value block: an instruction's 16 rows a warp */
#define DS41F_ATTENTION_CORE_VALUE_TILES_MOST \
	2u /* tiles of 8 heads a value block: 1 or 2 */
#define DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(tiles) \
	(DS41F_ATTENTION_CORE_VALUES_FIXED_BYTES +      \
	 (tiles) * DS41F_ATTENTION_CORE_VALUES_TILE_BYTES)
#define DS41F_ATTENTION_CORE_VALUES_FIXED_BYTES \
	37888u /* the row's keys' rows, the warps' rings */
#define DS41F_ATTENTION_CORE_VALUES_TILE_BYTES \
	32064u /* a tile's scores, weights and sums */
#define DS41F_ATTENTION_CORE_HELD_SHARED_BYTES            \
	(DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(        \
		 DS41F_ATTENTION_CORE_VALUE_TILES_MOST) - \
	 DS41F_ATTENTION_CORE_VALUE_TILES_MOST *          \
		 DS41F_ATTENTION_CORE_HEADS_PER_BLOCK *   \
		 DS41F_ATTENTION_CORE_KEYS * (uint32_t)sizeof(float))
#define DS41F_ATTENTION_CORE_SOFTMAX_TILES \
	2u /* tiles of 8 heads of the softmax's block, once a row */
#define DS41F_ATTENTION_CORE_SOFTMAX_SHARED_BYTES \
	(DS41F_ATTENTION_CORE_SOFTMAX_TILES *     \
	 DS41F_ATTENTION_CORE_VALUES_TILE_BYTES)
#define DS41F_ATTENTION_CORE_WEIGHTED_TILES_MOST \
	8u /* tiles of 8 heads of a value block of its weights: 2 or 8 */
#define DS41F_ATTENTION_CORE_WEIGHTED_SHARED_BYTES(tiles) \
	(DS41F_ATTENTION_CORE_VALUES_FIXED_BYTES +        \
	 (tiles) * DS41F_ATTENTION_CORE_WEIGHTED_TILE_BYTES)
#define DS41F_ATTENTION_CORE_WEIGHTED_TILE_BYTES \
	10272u /* a tile's weights and denominators */
#define DS41F_ATTENTION_CORE_ROW_SCORE_THREADS 256u /* the row form alone */
#define DS41F_ATTENTION_CORE_ROW_SCORES_SHARED_BYTES \
	74752u /* the row form's stages, slice sums and key pointers */
#define DS41F_ATTENTION_CORE_ROW_VALUE_THREADS 512u /* the row form alone */
#define DS41F_ATTENTION_CORE_ROW_VALUE_STAGES 3u /* groups in flight */
#define DS41F_ATTENTION_CORE_ROW_VALUES_SHARED_BYTES \
	136448u /* its weights, keys' rows, denominators, rings */
#define DS41F_ATTENTION_CORE_ROW_JOINED_STAGES 4u /* with its own softmax */
#define DS41F_ATTENTION_CORE_ROW_JOINED_SHARED_BYTES \
	152832u /* the same with the longer rings */
/* Two adjacent tensor ranks in a single row-owner block. The scores
 * retain the four slice handoffs. The value block keeps two groups
 * in flight and uses each staged key for four tiles of eight heads. */
#define DS41F_ATTENTION_PAIR_HEADS (2u * DS41F_STEP_CORE_HEADS)
#define DS41F_ATTENTION_PAIR_VALUE_THREADS 256u
#define DS41F_ATTENTION_PAIR_VALUE_STAGES 2u
#define DS41F_ATTENTION_PAIR_SCORES_BYTES 50176u
#define DS41F_ATTENTION_PAIR_VALUES_BYTES 78976u
#define DS41F_ATTENTION_CORE_RANK_SCORES_SHARED_BYTES \
	44032u /* a rank's row form: the stages, slice sums and key pointers */
#define DS41F_ATTENTION_CORE_ONLINE_THREADS 256u
#define DS41F_ATTENTION_CORE_ONLINE_SHARED_BYTES 80000u
#define DS41F_ATTENTION_CORE_RANK_VALUES_SHARED_BYTES \
	74816u /* its weights, keys' rows, denominators, rings */
#define DS41F_ATTENTION_CORE_EXACT_TILE_KEYS \
	32u /* class 120's score block in the exact profile: 4 lanes a key */
#define DS41F_ATTENTION_CORE_EXACT_SCORE_HEADS 4u
#define DS41F_ATTENTION_CORE_EXACT_SCORES_SHARED_BYTES 25472u
#define DS41F_ATTENTION_CORE_EXACT_VALUE_HEADS \
	4u /* the most of a value block */
#define DS41F_ATTENTION_CORE_EXACT_VALUES_SHARED_BYTES 36528u
/* the pool's FP4 records: a value block's warps' rings of the records' codes and scale words, behind the rest */
#define DS41F_ATTENTION_CORE_VALUES_RECORDS_BYTES 12288u
#define DS41F_ATTENTION_CORE_SCALE \
	0.044194173824159216f /* 512^-0.5 in float32 (REF:651, KER:320) */
#define DS41F_ATTENTION_CORE_RESCALE_STEP \
	8.0f /* a rise of the maximum that rescales: p stays below e^8 */
#define DS41F_ATTENTION_CORE_SCORE_FLOOR \
	(-1.0e30f) /* KER:355: no exp(-inf - -inf) */
/* 2^14: a bfloat16 p of at most 1 times it stays below FP16's largest, its 8 significant bits whole from p = 2^-31 */
#define DS41F_ATTENTION_CORE_WEIGHT_SCALE 16384.0f
#define DS41F_ATTENTION_CORE_WEIGHT_UNSCALE 6.103515625e-05f /* 2^-14 */

struct ds41f_attention_core_arguments_record {
	uint64_t step_offset; /* the step area: its block, then its rows */
	uint64_t queries_offset;
	uint64_t ring_offset;
	uint64_t ring_session_stride; /* DS41F_RING_SLOTS rows */
	uint64_t pool_offset; /* 0 where pool_ratio is 0 */
	uint64_t pool_session_stride; /* context_token_limit / pool_ratio rows; 0 where pool_ratio is 0 */
	uint64_t selection_offset; /* 0 where pool_ratio is 0 */
	uint64_t sinks_offset;
	uint64_t rotation_offset; /* row 0's use */
	uint64_t output_offset;
	uint64_t scores_offset; /* scratch of a split launch, else 0 */
	uint32_t context_token_limit; /* of a session: with pool_ratio, the entries of its pool */
	uint32_t session_capacity;
	uint32_t pool_ratio; /* 0, DS41F_DIRECT_RATIO or DS41F_POOLED_RATIO */
	uint32_t first_head;
	uint32_t heads_per_block; /* of the launch (above) */
	uint32_t output_row_heads; /* 0: output rows of every head, head h at h; else rows of this
                                                   many heads, head h at h - first_head (a TP rank's own) */
	uint32_t cone_layer; /* 0, or a decoder layer: its rows that step_records.h's
                                                   STEP_ROW_CONE_SKIPS leaves alone run no block */
	uint32_t step_row_first; /* the step's row that the launch's row 0 is; every other array begins at row 0 */
};

/* Values stay as two independent [row][16][512] arrays for the
 * original projections. Scores use the ordinary 64-head stride. */
struct ds41f_attention_pair_arguments {
	struct ds41f_attention_core_arguments_record core;
	uint64_t second_output_offset;
};

RECORD_HOLDS(sizeof(struct ds41f_attention_core_arguments_record) ==
	     DS41F_ATTENTION_CORE_ARGUMENT_BYTES);

#endif
