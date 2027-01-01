/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_scan.h: the index scan and its selection on the cards: the launches of ds41f_index_scan_records.h for one
 * index layer, prepared once at load from a description that names every arena offset and count.
 *
 * Contract: linear.h's rules for prepare functions and the checks of prepare_checks.h hold, and:
 *   - A description is one index layer's (2, 8, 14, 20, 24, 28, 32, 36): its index queries, weights and scores, the
 *     key tiles of its own group's owner (no shared slot), and the selection the layers of its group read. The key
 *     tiles of a session follow the previous session's, (context_token_limit / ratio) * DS41F_KEY_ENTRY_BYTES on,
 *     nothing between (ds41f_geometry.h).
 *   - A launch may take a view's rows from step_row_first on (its records' row_first); split_rows (a slab's rows over
 *     several slabs) keeps each row's selection by the kernels a launch of so many rows would take.
 *   - Refused also: a row_count of 0 or above STEP_WIDE_MOST_ROWS, with step_row_first or split_rows above
 *     it; a ratio other than
 *     DS41F_DIRECT_RATIO and DS41F_POOLED_RATIO; a context_token_limit of 0, not a multiple of
 *     DS41F_CONTEXT_GRANULE or above DS41F_CONTEXT_MOST; a session_capacity of 0; a candidate role
 *     with a ratio other than DS41F_DIRECT_RATIO.
 *   - The candidate source (layer 20) also writes its rows' candidates; a candidate reader (24, 28, 32, 36) scores
 *     and selects among them (ds41f_index_scan_records.h), with scores of DS41F_CONTEXT_WITHOUT_CANDIDATES a row.
 *   - The step rows are the step driver's (step_records.h); the checked modules trap on a row it forbids.
 *   - At most DS41F_INDEX_SPLIT_MAX_ROWS rows and at least DS41F_INDEX_SPLIT_MIN_ENTRIES score slots per row
 *     use split ordinary selection; other shapes retain the legacy selection. A candidate source splits its
 *     block selection from DS41F_INDEX_SPLIT_MIN_CANDIDATE_ENTRIES score slots. Readers retain legacy selection.
 *     From DS41F_INDEX_SPLIT_DEEP_MIN_ENTRIES slots, rows through DS41F_INDEX_SPLIT_DEEP_MAX_ROWS also split.
 *     Split shapes require a scratch annex immediately AFTER the declared scores range, of
 *     row_count * DS41F_INDEX_SPLIT_ROW_BYTES. The scores range itself names only the payload (possibly padded).
 *     The annex is checked against the arena and every other range, and is reused by ordinary and candidate
 *     selection in stream order. No other launch may use it concurrently. ds41f_plan.c reserves it at load.
 *     A missing split handle, annex overflow, truncation or overlap is refused before publishing any output.
 *   - by_span takes the span forms (ds41f_index_scan_records.h) for the scan and, where the selection splits, for its
 *     histograms and output: the same grids, records and bytes written. Refused with a candidate role, with key
 *     records or without the handles of ds41f_index_span_kernels_prepare.
 */
#ifndef DS41F_INDEX_SCAN_H
#define DS41F_INDEX_SCAN_H

#include <stdint.h>

#include "engine/backend/backend_seam.h"
#include "ds41f_index_scan_records.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/program/arena_range.h"
#include "common/status.h"

#define DS41F_INDEX_SPLIT_MIN_ENTRIES 32768u
#define DS41F_INDEX_SPLIT_MIN_CANDIDATE_ENTRIES 131072u
#define DS41F_INDEX_SPLIT_MAX_ROWS 8u
#define DS41F_INDEX_SPLIT_DEEP_MIN_ENTRIES 524288u
#define DS41F_INDEX_SPLIT_DEEP_MAX_ROWS 32u
#define DS41F_INDEX_CUT_LEAST_ROWS \
	16u /* --index_scan_segments: a scan launch of fewer rows keeps the context limit's segments */

/* The scratch of a row of entries scores: the scores and, where its selection splits, its part of the annex. */
static inline uint64_t ds41f_index_score_row_bytes(uint64_t entries)
{
	return entries * DS41F_INDEX_SCORE_BYTES +
	       (entries >= DS41F_INDEX_SPLIT_MIN_ENTRIES ?
			DS41F_INDEX_SPLIT_ROW_BYTES :
			0u);
}

/* The rows a scan launch over a span takes, at most `most`: whole slabs whose scores and annex fit scratch_bytes. */
static inline uint32_t ds41f_index_span_rows(uint64_t scratch_bytes,
					     uint64_t entries, uint32_t most)
{
	const uint64_t fit = scratch_bytes /
			     ds41f_index_score_row_bytes(entries) /
			     LINEAR_MAXIMUM_ROWS * LINEAR_MAXIMUM_ROWS;
	return fit < most ? (uint32_t)fit : most;
}
#define DS41F_INDEX_SCAN_KERNEL_COUNT (3u + DS41F_INDEX_SPLIT_LAUNCH_COUNT)

enum ds41f_index_split_launch {
	DS41F_INDEX_SPLIT_HISTOGRAM_HIGH = 0,
	DS41F_INDEX_SPLIT_CUT_HIGH,
	DS41F_INDEX_SPLIT_HISTOGRAM_LOW,
	DS41F_INDEX_SPLIT_CUT_LOW,
	DS41F_INDEX_SPLIT_OUTPUT
};

/* The legacy handles, then the five split stages, on one card; then those of the prepare functions of their own. */
struct ds41f_index_scan_kernels {
	uint32_t scan;
	uint32_t select;
	uint32_t candidates;
	uint32_t split[DS41F_INDEX_SPLIT_LAUNCH_COUNT];
	uint32_t scan_records; /* --index_keys_fp4's: ds41f_index_scan_records_prepare */
	uint32_t picks, merge,
		ring; /* --tp_index_key_shares': ds41f_index_share_kernels_prepare */
	uint32_t span_scan; /* --index_span_kernels': ds41f_index_span_kernels_prepare */
	uint32_t span_split
		[DS41F_INDEX_SPLIT_LAUNCH_COUNT]; /* likewise; the cuts are split's */
};

/* First user: the model's load, once for each open card that runs an index layer; on a card of class
 * ARITHMETIC_CLASS_SM_120_NATIVE of the file's native build. Fails as linear_kernels_prepare does. */
MUST_CHECK result_status ds41f_index_scan_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class,
	struct ds41f_index_scan_kernels *kernels_out);
/* scan_records into kernels (a plan with the index keys' FP4 records), which the function above leaves
 * BACKEND_NO_KERNEL. */
MUST_CHECK result_status ds41f_index_scan_records_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class, struct ds41f_index_scan_kernels *kernels);

#define DS41F_INDEX_SPAN_LEAST_ROWS \
	32u /* ours: the builders give launches of so many rows and more the span forms: half a span, as a card scans
	     * them of a TP split's chunk of 512 rows at 1M; a decode step's launches have fewer */

/* span_scan and span_split into kernels, whose split the first function above has prepared and which it leaves
 * BACKEND_NO_KERNEL. Only a card of class ARITHMETIC_CLASS_SM_80 has them; another class is refused. */
MUST_CHECK result_status ds41f_index_span_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class, struct ds41f_index_scan_kernels *kernels);

enum ds41f_index_scan_launch {
	DS41F_INDEX_SCAN_LAUNCH_SCAN =
		0, /* index_scan_entry: queries, weights and key tiles to scores */
	DS41F_INDEX_SCAN_LAUNCH_SELECT =
		1, /* index_select_entry: scores to the selection */
	DS41F_INDEX_SCAN_LAUNCH_CANDIDATES =
		2, /* index_candidates: the candidate source's alone */
	DS41F_INDEX_SCAN_LEGACY_LAUNCH_COUNT = 3,
	DS41F_INDEX_SCAN_LAUNCH_COUNT = 1 +
		2 * DS41F_INDEX_SPLIT_LAUNCH_COUNT /* scan, selection, candidates */
};

enum ds41f_index_candidate_role {
	DS41F_INDEX_CANDIDATES_NONE = 0,
	DS41F_INDEX_CANDIDATES_SOURCE =
		1, /* writes the candidates behind its selection */
	DS41F_INDEX_CANDIDATES_READER =
		2 /* scores and selects among the candidates */
};

struct ds41f_index_scan_description {
	struct linear_range
		step; /* read: the step block and row_count rows (step_records.h) */
	struct linear_range
		keys; /* read: key tiles [session_capacity][context / ratio / 8][2,048 B], or records */
	struct linear_range
		queries; /* read: index queries [row_count][8,192 B] */
	struct linear_range
		weights; /* read: index weights bfloat16 [row_count][32] */
	struct linear_range
		scores; /* scratch: FP16 [row_count][context / ratio, or 16,384: a reader] */
	struct linear_range selection; /* written: int32 [row_count][512] */
	struct linear_range
		candidates; /* uint32 [row_count][2,048]: written by the source, else read */
	uint32_t context_token_limit; /* every position lies below it */
	uint32_t session_capacity;
	uint32_t ratio; /* positions an entry holds */
	uint32_t row_count;
	uint32_t candidate_role; /* enum ds41f_index_candidate_role */
	uint32_t step_row_first; /* the step row of row 0: step covers it and row_count rows more */
	uint32_t split_rows; /* the rows whose shape picks split or legacy selection; 0: row_count */
	uint32_t most_segments; /* the most segments a scan without candidates cuts its rows' tiles into; 0: one per
				 * DS41F_INDEX_SEGMENT_TILES tiles of the context limit. The bits are the same at any */
	uint32_t key_records; /* 1: the keys are FP4 records (--index_keys_fp4), by scan_records; else 0 */
	uint32_t key_share; /* 0, or the card's share of a layer's key tiles + 1 (ds41f_index_share_records.h), without
			     * candidates: keys, scores and the selection are of its entries alone */
	uint32_t by_span; /* 1: by the span forms (--index_span_kernels); else 0. The bits are the same */
};
/* launches_out holds DS41F_INDEX_SCAN_LAUNCH_COUNT slots: run the published count in order. Legacy shapes have
 * two launches (three for a source); split shapes six (seven or eleven for a source). A refusal leaves both intact. */
MUST_CHECK result_status ds41f_index_scan_prepare(
	const struct ds41f_index_scan_description *description,
	uint64_t arena_byte_count,
	const struct ds41f_index_scan_kernels *kernels,
	struct kernel_launch *launches_out, uint32_t *launch_count_out);

#endif
