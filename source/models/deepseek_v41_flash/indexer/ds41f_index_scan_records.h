/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_scan_records.h: the records of the index scan and its selection (ds41f_index_scan.cu). C11 and CUDA,
 * of the engine linear_records.h alone: for the kernel file, the host code that prepares its launches, the tests.
 *
 * Contract:
 *   - linear_records.h's rules for a kernel and its record hold: offsets into the arena that whoever prepares a launch
 *     has checked, no atomic operation but integer counts in a warp's own bins of shared memory (their order does not
 *     show), nothing that depends on timing. The arrays are ds41f_geometry.h's (the step area of step_records.h, index
 *     queries and weights, key tiles, the selection); scores FP16 [row][entry_capacity].
 *   - Rows. Block row r serves row r of the step area at step_offset; at or beyond the step's row_count it reads
 *     nothing more and writes nothing. Row r at position p of session s sees e = (p + 1) / ratio entries (REF:561-567)
 *     of the key tiles at keys_offset + s keys_session_stride. The checked modules trap on a row step_records.h
 *     forbids: p below 0 or from context_token_limit on, s from session_capacity on (the scan).
 *   - The score of an entry below e (REF:554-557): per head the dot of query and key, the m16n8k16 instruction's
 *     float32 sum over the 8 steps of 16 dims in ascending order from +0; r is the dot where it is above 0, else +0;
 *     r times the head's weight (bfloat16, exact in float32); v_g = (r w of head g + of g + 8) + (r w of 16 + g + of
 *     24 + g) for g = 0 .. 7; then ((v_0 + v_1) + (v_2 + v_3)) + ((v_4 + v_5) + (v_6 + v_7)) rounded once to FP16, to
 *     nearest, a tie to even. Its bits depend on its row's query and weights and its key alone (11a's class R). In a
 *     tile that holds an entry below e, one at or beyond e scores -inf; no tile from ceil(e / 8) on is written. This
 *     is the one order: the reference's (an einsum, then a sum over heads) is the library's and cannot be repeated,
 *     so there is no reference-order knob; the selection is held to picks shared (first_token_plan.md 3.2).
 *   - index_scan_records_entry (--index_keys_fp4): the same scores of keys kept as FP4 records
 *     (ds41f_attention_state_records.h), DS41F_KEY_FP4_BYTES a key, one behind the other: their values in FP16 are the
 *     operands B, so the scores are index_scan_entry's of those values, bit for bit.
 *   - The selection of a row (REF:577-580): of its e scores the top min(512, e) by score descending, then position
 *     ascending (ours: among equal scores the lowest position wins), written as positions ascending, then -1 up to
 *     512. Scores are ordered by their FP16 bits with the sign flipped, or every bit flipped where it is set: a
 *     not-a-number beyond the infinity of its sign, and -0 below +0, the order of the float32 sums (a -0 is a
 *     negative one rounded, or a row whose weights are all negative, which holds no +0).
 *   - The candidate stage (REF:570-576, 584-611): after the candidate source's selection, index_candidates
 *     keeps for each row the min(2,048, b) of its b = ceil(e / 8) blocks of 8 entries (a key tile each) whose
 *     largest score is highest, the block of its newest entry (b - 1) first whatever it scores, then blocks by
 *     score descending and number ascending (ours, as the selection's ties), written ascending, then
 *     DS41F_NO_CANDIDATE up to 2,048. A row of e at most 16,384 keeps every block, as the reference does.
 *     A layer that reads candidates (candidates_offset not DS41F_INDEX_NO_CANDIDATES) scores its row's kept tiles
 *     alone, tile k at scores k * 8 .. k * 8 + 7 of a row of DS41F_CONTEXT_WITHOUT_CANDIDATES, and selects
 *     among the first min(e, 16,384) of them, written as the entries they stand for (block * 8 + k % 8): the
 *     reference's masking of every other entry to -inf, with positions above e still -inf.
 *   - With a key_share (a layer without candidates whose key tiles the cards hold in turn, ds41f_index_share_records.h)
 *     the row's entries are those of the card's share alone, a row of scores holds as many as the card keeps, and the
 *     selection is of places in it.
 *   - Launches (grid[2], block[1] and block[2] are 1; rows: those a launch serves):
 *       kernel                    grid[0]  grid[1]                                     block[0]  dynamic shared
 *       index_scan_entry        rows     ceil(entry_capacity / 8 / SEGMENT_TILES)    128       8,192
 *         (without candidates: grid[0] ceil(rows / DS41F_INDEX_GROUP_ROWS), a block's warps a row each;
 *          index_scan_records_entry alike)
 *       index_select_entry      rows     1                                           1,024     0
 *       index_candidates  rows     1                                           1,024     0
 *       index_span_scan         as index_scan_entry's without candidates         128       INDEX_SPAN_SHARED_BYTES
 *     where a layer that reads candidates has an entry_capacity of 16,384.
 *   - The span forms (--index_span_kernels; class 80 alone, keys in FP16, no candidates read or written): an
 *     index_span_* kernel takes the record, the grid and the threads of the kernel whose place it takes and writes
 *     every byte that one writes, at any row count and extent. They are made for the 32 to 64 rows of one session
 *     that a prompt chunk scans at a time; a group of rows of several sessions, or with a row beyond the step, is
 *     scored as index_scan_entry scores it. The two cuts have no form of their own.
 */
#ifndef DS41F_INDEX_SCAN_RECORDS_H
#define DS41F_INDEX_SCAN_RECORDS_H

#include <stdint.h>

#include "engine/library/block_scaled_linear/linear_records.h"

#define DS41F_MODULE_INDEX_SCAN "ds41f_index_scan"
#define DS41F_MODULE_INDEX_SCAN_NATIVE \
	"ds41f_index_scan_native" /* class 120 native (backend_seam.h) */
#define DS41F_KERNEL_INDEX_SCAN "index_scan_entry"
#define DS41F_KERNEL_INDEX_SCAN_RECORDS "index_scan_records_entry"
#define DS41F_KERNEL_INDEX_SELECT "index_select_entry"
#define DS41F_KERNEL_INDEX_CANDIDATES "index_candidates"
#define DS41F_KERNEL_INDEX_SPLIT_HISTOGRAM_HIGH "index_split_histogram_high"
#define DS41F_KERNEL_INDEX_SPLIT_CUT_HIGH "index_split_cut_high"
#define DS41F_KERNEL_INDEX_SPLIT_HISTOGRAM_LOW "index_split_histogram_low"
#define DS41F_KERNEL_INDEX_SPLIT_CUT_LOW "index_split_cut_low"
#define DS41F_KERNEL_INDEX_SPLIT_OUTPUT "index_split_output"
#define DS41F_KERNEL_INDEX_SPAN_SCAN "index_span_scan"
#define DS41F_KERNEL_INDEX_SPAN_HISTOGRAM_HIGH "index_span_histogram_high"
#define DS41F_KERNEL_INDEX_SPAN_HISTOGRAM_LOW "index_span_histogram_low"
#define DS41F_KERNEL_INDEX_SPAN_OUTPUT "index_span_output"
#define DS41F_INDEX_SCAN_ARGUMENT_BYTES 88u
#define DS41F_INDEX_SELECT_ARGUMENT_BYTES 48u
#define DS41F_INDEX_CANDIDATES_ARGUMENT_BYTES 40u
#define DS41F_INDEX_SPLIT_ARGUMENT_BYTES 64u
#define DS41F_INDEX_SPLIT_SEGMENTS 64u
#define DS41F_INDEX_SPLIT_THREADS 256u
#define DS41F_INDEX_SPLIT_BINS 256u
#define DS41F_INDEX_SPLIT_ROW_BYTES 66560u
#define DS41F_INDEX_SPLIT_PADDING_WORDS 60u
#define DS41F_INDEX_SPLIT_LAUNCH_COUNT 5u
#define DS41F_INDEX_NO_CANDIDATES \
	UINT64_MAX /* a candidates_offset: the layer reads none */
#define DS41F_INDEX_SCAN_THREADS \
	128u /* 4 warps, a tile of 8 keys a warp at a time */
#define DS41F_INDEX_GROUP_ROWS \
	4u /* without candidates: a scan block's rows, a warp each, sharing each key tile */
#define DS41F_INDEX_SELECT_THREADS_VALUE \
	1024u /* 32 warps: a lane of warp 0 for each warp */
#define DS41F_INDEX_SPAN_STAGES \
	3u /* index_span_scan: of key tiles in shared memory */
#define DS41F_INDEX_SPAN_TILES 4u /* a stage */
#define DS41F_INDEX_SPAN_SHARED_BYTES                       \
	(DS41F_INDEX_SPAN_STAGES * DS41F_INDEX_SPAN_TILES * \
	 DS41F_TILE_BYTES) /* of ds41f_geometry.h */
/* A segment's tiles at a whole pool, a shorter row spread over all: 512 keys, fastest of 512, 2,048, 8,192 (i11a) */
#define DS41F_INDEX_SEGMENT_TILES \
	16u /* a row in 4 times the blocks of 64: for the PRO's emulation */
#define DS41F_INDEX_SCORE_BYTES 2u
#define DS41F_INDEX_NEGATIVE_INFINITY_VALUE 0xFC00u /* of FP16 */
#define DS41F_INDEX_NO_POSITION (-1)

/* ds41f_index_scan, index_scan_entry: the scores of a segment of the tiles of each row. */
struct ds41f_index_scan_arguments_record {
	uint64_t step_offset; /* read: the step block and its rows */
	uint64_t keys_offset; /* read: key tiles of session 0 */
	uint64_t keys_session_stride; /* entry_capacity * DS41F_KEY_ENTRY_BYTES */
	uint64_t queries_offset; /* read: index queries [row][8,192 B] */
	uint64_t weights_offset; /* read: index weights bfloat16 [row][32] */
	uint64_t scores_offset; /* written: FP16 [row][entry_capacity], the tiles below e */
	uint64_t candidates_offset; /* read: uint32 [row][2,048], or DS41F_INDEX_NO_CANDIDATES */
	uint32_t entry_capacity; /* a row of scores: context / ratio, or 16,384 with candidates */
	uint32_t ratio; /* positions an entry holds */
	uint32_t context_token_limit;
	uint32_t session_capacity;
	uint32_t row_first; /* the step row of the launch's row 0 (every record's alike) */
	uint32_t row_count; /* the launch's rows: without candidates, a group's warps from here on score none */
	uint32_t key_share; /* 0, or the card's share of the key tiles + 1 (ds41f_index_share_records.h) */
	uint32_t reserved_zero;
};

/* ds41f_index_scan, index_select_entry: each row's selection from its scores. */
struct ds41f_index_select_arguments_record {
	uint64_t step_offset; /* read: the step block and its rows */
	uint64_t scores_offset; /* read: FP16 [row][context / ratio, or 16,384 with candidates] */
	uint64_t selection_offset; /* written: int32 [row][512] */
	uint64_t candidates_offset; /* read: uint32 [row][2,048], or DS41F_INDEX_NO_CANDIDATES */
	uint32_t context_token_limit;
	uint32_t ratio;
	uint32_t row_first;
	uint32_t key_share; /* as the scan's */
};

/* ds41f_index_scan, index_candidates: each row's kept blocks from the candidate source's scores. */
struct ds41f_index_candidates_arguments {
	uint64_t step_offset; /* read: the step block and its rows */
	uint64_t scores_offset; /* read: FP16 [row][entry_capacity], the first e of a row */
	uint64_t candidates_offset; /* written: uint32 [row][2,048] */
	uint32_t entry_capacity; /* context_token_limit: the source's ratio is 1 */
	uint32_t context_token_limit;
	uint32_t row_first;
	uint32_t reserved_zero;
};

/* Five ordered launches: histogram high byte, reduce high cut, histogram low byte, reduce exact cut and segment
 * prefixes, output. Histogram/output grids are (rows, segments); cuts are (rows, 1), all with SPLIT_THREADS.
 * is_block is 0 for ordinary selection (candidates_offset may map positions), 1 for candidate-source blocks
 * (ratio is 1 and candidates_offset is NO_CANDIDATES). output_offset names the corresponding output array.
 * segments is 1..SPLIT_SEGMENTS. Scratch is disjoint, linear-record aligned, ROW_BYTES per prepared row; its lifetime
 * spans all five launches. Only live rows are accessed. Every pass overwrites the scratch it next consumes.
 * Integer, fixed-order reductions preserve the legacy cut, first tied positions, ascending output and fill.
 * No inter-block wait is used, no atomic operation on the arena. A segment owns a contiguous run of whole warp turns;
 * the final pass uses its prefix before applying the same position-ordered local tie/output prefixes.
 */
struct ds41f_index_split_arguments {
	uint64_t step_offset;
	uint64_t scores_offset;
	uint64_t output_offset;
	uint64_t candidates_offset;
	uint64_t scratch_offset;
	uint32_t context_token_limit;
	uint32_t ratio;
	uint32_t segments;
	uint32_t is_block;
	uint32_t row_first;
	uint32_t key_share; /* as the scan's; 0 with is_block */
};

struct ds41f_index_split_segment {
	uint32_t bins[DS41F_INDEX_SPLIT_BINS];
	uint32_t greater_high;
	uint32_t ties_before;
	uint32_t outputs_before;
};

struct ds41f_index_split_scratch {
	uint32_t threshold;
	uint32_t ties_needed;
	uint32_t above_high;
	uint32_t reserved;
	struct ds41f_index_split_segment segment[DS41F_INDEX_SPLIT_SEGMENTS];
	uint32_t padding[DS41F_INDEX_SPLIT_PADDING_WORDS];
};

RECORD_HAS(ds41f_index_scan_arguments_record, DS41F_INDEX_SCAN_ARGUMENT_BYTES);
RECORD_HAS(ds41f_index_select_arguments_record,
	   DS41F_INDEX_SELECT_ARGUMENT_BYTES);
RECORD_HAS(ds41f_index_candidates_arguments,
	   DS41F_INDEX_CANDIDATES_ARGUMENT_BYTES);
RECORD_HAS(ds41f_index_split_arguments, DS41F_INDEX_SPLIT_ARGUMENT_BYTES);
RECORD_HAS(ds41f_index_split_scratch, DS41F_INDEX_SPLIT_ROW_BYTES);

#define DS41F_INDEX_WEIGHTS_SCALE \
	0x1p-6f /* REF:515, 555: 128^-0.5 x 32^-0.5 (CFG:34-35) in float32 */

#endif
