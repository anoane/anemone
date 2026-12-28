/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_span_card_test: the span forms of the index scan and of its split selection (--index_span_kernels,
 * ds41f_index_scan_records.h) on every class-80 card the test sees, each held to the kernel whose place it takes, which
 * ds41f_index_scan_card_test holds to the host's reference. Launches of 64 rows, a prompt chunk's span, 32 and 40:
 *   - the same step, queries, weights and keys through both, each with scores, scratch and selection of its own that
 *     begin as the same bytes: behind the scan with the first histogram, the second histogram and the output every
 *     byte of the three is the same, those that no launch writes included;
 *   - rows of one session one behind another, as a chunk's; of one session far apart, some without an entry or with no
 *     more than 512; of three sessions, whose change falls inside a group; a step of fewer rows than the launch (63, 7,
 *     1, none) and one whose rows begin at row 64 of a step; a card's share of the keys;
 *   - segments of one to four loads a thread, and of eight, for which the output has no span form; scans of the context
 *     limit's segments, of 256 and of 3;
 *   - values whose scores tie by the thousand (small ones, and a row in five with queries of zero), and values of many
 *     exponents and both signs;
 *   - planted, a fault for each kernel that it alone can show: a key of zeros before the scan changes that entry's
 *     scores and no others; a changed score before the first histogram, a changed threshold before the second and one
 *     tie less before the output each change that row's bytes and no other row's;
 *   - TIME lines: microseconds of the six launches as a graph, by the tokens a session holds.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/program/step_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_share_records.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "support/card_timing.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define TIME_LIMIT_SECONDS 1200
#define WORK_CAPACITY (640ull << 20u)
#define ROWS DS41F_SPAN_ROWS
#define HALF_ROWS \
	DS41F_INDEX_SPAN_LEAST_ROWS /* a launch of a 512-row chunk over four cards */
#define TAIL_ROWS \
	(HALF_ROWS + LINEAR_MAXIMUM_ROWS) /* one of a chunk's last rows */
#define SESSIONS 3u
#define SESSION_ROWS \
	21u /* so that rows 20 and 21, of one group, are two sessions' */
#define SENTINEL 0x5A
#define SENTINEL_BYTES 65536u
#define PERIOD_TILES 61u
#define TILE_VALUES (DS41F_TILE_BYTES / sizeof(uint16_t))
#define QUERY_VALUES (DS41F_INDEX_QUERIES_ROW_BYTES / sizeof(uint16_t))
#define KEY_STREAM 0x7100u
#define QUERY_STREAM 0x7200u
#define WEIGHT_STREAM 0x7300u
#define SMALL_VALUES 7u /* -3 to 3 sixteenths, FP16 */
#define ZERO_ROWS_APART 5u
#define WEIGHT_ONE 0x3F80u /* bfloat16 */
#define HALF_SIGN_AND_FRACTION 0x83FFu
#define HALF_EXPONENT_BIT 10u
#define HALF_LEAST_EXPONENT 6u
#define HALF_EXPONENTS 12u
#define BFLOAT_SIGN_AND_FRACTION 0x807Fu
#define BFLOAT_EXPONENT_BIT 7u
#define BFLOAT_LEAST_EXPONENT 116u
#define BFLOAT_EXPONENTS 13u
#define EXPONENT_HASH_BIT 32u
#define MIDDLE_CONTEXT (DS41F_CONTEXT_MOST / 4u)
#define DEEP_CONTEXT (DS41F_CONTEXT_MOST / 4u * 3u)
#define CHUNK_SEGMENTS 256u /* --index_scan_segments' default */
#define FEW_SEGMENTS 3u
#define FAULT_ROW 37u
#define FAULT_ENTRY 1003u
#define LARGEST_HALF 0x7BFFu
#define CUT_HIGH_BIT 8u /* the lowest bit of a threshold's high byte */
#define STEP_FIRST ROWS
#define SHARE_LAST DS41F_KEY_SHARES
#define WARM_RUNS 2u
#define TIMED_RUNS 4u
#define SAMPLES 15u

enum { USUAL_FORM, SPAN_FORM, FORMS };
enum row_layout {
	ROWS_OF_CHUNK, /* one session, one behind another up to the case's last token */
	ROWS_APART, /* one session, from none to all of the context's tokens */
	ROWS_OF_SESSIONS /* SESSION_ROWS rows of each session, one behind another */
};
enum value_kind { VALUES_SMALL, VALUES_WIDE };
enum plant {
	PLANT_NONE,
	PLANT_KEY, /* before the scan */
	PLANT_SCORE, /* before the first histogram */
	PLANT_THRESHOLD, /* before the second */
	PLANT_TIES, /* before the output */
	PLANTS
};
/* the launches of a split selection behind the scan's */
enum span_launch {
	LAUNCH_SCAN,
	LAUNCH_HIGH,
	LAUNCH_CUT_HIGH,
	LAUNCH_LOW,
	LAUNCH_CUT_LOW,
	LAUNCH_OUTPUT,
	LAUNCHES
};
static const enum span_launch planted_launches[PLANTS] = {
	[PLANT_NONE] = LAUNCHES,
	[PLANT_KEY] = LAUNCH_SCAN,
	[PLANT_SCORE] = LAUNCH_HIGH,
	[PLANT_THRESHOLD] = LAUNCH_LOW,
	[PLANT_TIES] = LAUNCH_OUTPUT
};

struct span_case {
	const char *name;
	uint32_t rows; /* the launch's */
	uint32_t context, ratio;
	uint32_t tokens; /* of the last row of a chunk, or of a session's */
	uint32_t step_rows; /* the launch's rows that the step holds */
	uint32_t step_first; /* the step's rows before them */
	uint32_t segments;
	uint32_t key_share;
	enum row_layout layout;
	enum value_kind values;
};

static const struct span_case cases[] = {
	{ "a chunk at the end of 1M", ROWS, DS41F_CONTEXT_MOST,
	  DS41F_POOLED_RATIO, DS41F_CONTEXT_MOST, ROWS, 0, CHUNK_SEGMENTS, 0,
	  ROWS_OF_CHUNK, VALUES_WIDE },
	{ "the same, small values", ROWS, DS41F_CONTEXT_MOST,
	  DS41F_POOLED_RATIO, DS41F_CONTEXT_MOST, ROWS, 0, CHUNK_SEGMENTS, 0,
	  ROWS_OF_CHUNK, VALUES_SMALL },
	{ "rows apart at 1M", ROWS, DS41F_CONTEXT_MOST, DS41F_POOLED_RATIO, 0,
	  ROWS, 0, CHUNK_SEGMENTS, 0, ROWS_APART, VALUES_WIDE },
	{ "rows apart at 1M, the limit's segments", ROWS, DS41F_CONTEXT_MOST,
	  DS41F_POOLED_RATIO, 0, ROWS, 0, 0, 0, ROWS_APART, VALUES_SMALL },
	{ "a chunk across 128K entries", ROWS, DS41F_CONTEXT_MOST,
	  DS41F_POOLED_RATIO, MIDDLE_CONTEXT + ROWS / 2u, ROWS, 0,
	  CHUNK_SEGMENTS, 0, ROWS_OF_CHUNK, VALUES_WIDE },
	{ "a chunk across 384K entries", ROWS, DS41F_CONTEXT_MOST,
	  DS41F_POOLED_RATIO, DEEP_CONTEXT + ROWS / 2u, ROWS, 0, CHUNK_SEGMENTS,
	  0, ROWS_OF_CHUNK, VALUES_SMALL },
	{ "a chunk across 512 entries", ROWS, DS41F_CONTEXT_MOST,
	  DS41F_POOLED_RATIO, DS41F_SELECTED * DS41F_POOLED_RATIO + ROWS / 2u,
	  ROWS, 0, CHUNK_SEGMENTS, 0, ROWS_OF_CHUNK, VALUES_WIDE },
	{ "a chunk from the first token", ROWS, DS41F_CONTEXT_MOST,
	  DS41F_POOLED_RATIO, ROWS, ROWS, 0, CHUNK_SEGMENTS, 0, ROWS_OF_CHUNK,
	  VALUES_WIDE },
	{ "three sessions", ROWS, MIDDLE_CONTEXT, DS41F_POOLED_RATIO,
	  MIDDLE_CONTEXT, ROWS, 0, CHUNK_SEGMENTS, 0, ROWS_OF_SESSIONS,
	  VALUES_WIDE },
	{ "three sessions, few segments, 63 rows", ROWS, MIDDLE_CONTEXT,
	  DS41F_POOLED_RATIO, MIDDLE_CONTEXT, ROWS - 1u, 0, FEW_SEGMENTS, 0,
	  ROWS_OF_SESSIONS, VALUES_SMALL },
	{ "7 rows behind 64", ROWS, MIDDLE_CONTEXT, DS41F_POOLED_RATIO,
	  MIDDLE_CONTEXT, LINEAR_MAXIMUM_ROWS - 1u, STEP_FIRST, CHUNK_SEGMENTS,
	  0, ROWS_OF_CHUNK, VALUES_WIDE },
	{ "one row", ROWS, MIDDLE_CONTEXT, DS41F_POOLED_RATIO, MIDDLE_CONTEXT,
	  1u, 0, CHUNK_SEGMENTS, 0, ROWS_OF_CHUNK, VALUES_WIDE },
	{ "no row", ROWS, MIDDLE_CONTEXT, DS41F_POOLED_RATIO, MIDDLE_CONTEXT, 0,
	  0, CHUNK_SEGMENTS, 0, ROWS_OF_CHUNK, VALUES_WIDE },
	{ "a share of the keys", ROWS, DS41F_CONTEXT_MOST, DS41F_POOLED_RATIO,
	  DS41F_CONTEXT_MOST, ROWS, 0, CHUNK_SEGMENTS, 1u, ROWS_OF_CHUNK,
	  VALUES_WIDE },
	{ "the last share, rows apart behind 64", ROWS, DS41F_CONTEXT_MOST,
	  DS41F_POOLED_RATIO, 0, ROWS, STEP_FIRST, CHUNK_SEGMENTS, SHARE_LAST,
	  ROWS_APART, VALUES_SMALL },
	{ "a short context, whose selection is whole", ROWS,
	  DS41F_CONTEXT_WITHOUT_CANDIDATES, DS41F_POOLED_RATIO,
	  DS41F_CONTEXT_WITHOUT_CANDIDATES, ROWS, 0, CHUNK_SEGMENTS, 0,
	  ROWS_OF_CHUNK, VALUES_WIDE },
	{ "a launch of 32 rows", HALF_ROWS, DS41F_CONTEXT_MOST,
	  DS41F_POOLED_RATIO, DS41F_CONTEXT_MOST, HALF_ROWS, 0, CHUNK_SEGMENTS,
	  0, ROWS_OF_CHUNK, VALUES_WIDE },
	{ "a launch of 40 rows, three sessions", TAIL_ROWS, MIDDLE_CONTEXT,
	  DS41F_POOLED_RATIO, MIDDLE_CONTEXT, TAIL_ROWS, 0, CHUNK_SEGMENTS, 0,
	  ROWS_OF_SESSIONS, VALUES_SMALL },
	{ "segments beyond the output's span form", ROWS, DS41F_CONTEXT_MOST,
	  DS41F_DIRECT_RATIO, DS41F_CONTEXT_MOST, ROWS, 0, CHUNK_SEGMENTS, 0,
	  ROWS_OF_CHUNK, VALUES_WIDE }
};
static const struct span_case planted_case = { "planted",
					       ROWS,
					       MIDDLE_CONTEXT,
					       DS41F_POOLED_RATIO,
					       MIDDLE_CONTEXT,
					       ROWS,
					       0,
					       CHUNK_SEGMENTS,
					       0,
					       ROWS_OF_CHUNK,
					       VALUES_WIDE };
static const uint32_t timed_tokens[] = { 8000u,	  60000u,  125000u, 250000u,
					 375000u, 500000u, 900000u };
/* tokens before the context's end (from_end) or from its start */
static const uint32_t token_counts[] = { 0, 2, 16, 66, 1024, 1028, 4160 };
static const uint32_t tokens_from_end[] = { 0, 1, 17, 66, 1030, 5000 };

struct span_ranges {
	struct linear_range step, queries, weights, keys;
	struct linear_range scores[FORMS], scratch[FORMS], selection[FORMS];
};
struct span_launches {
	struct kernel_launch launches[FORMS][DS41F_INDEX_SCAN_LAUNCH_COUNT];
	uint32_t count;
};

static uint32_t held_of(const struct span_case *made)
{
	return ds41f_key_entries_held(made->context / made->ratio,
				      made->key_share);
}

static uint32_t sessions_of(const struct span_case *made)
{
	return made->layout == ROWS_OF_SESSIONS ? SESSIONS : 1u;
}

/* The tokens a row's session holds with it, at least 1. */
static uint32_t tokens_of(const struct span_case *made, uint32_t row)
{
	const uint32_t from_start = COUNT_OF(token_counts),
		       kinds = from_start + COUNT_OF(tokens_from_end);
	const uint32_t kind = row % kinds;
	uint32_t tokens = 0;
	switch (made->layout) {
	case ROWS_OF_CHUNK:
		tokens = made->tokens - (made->rows - 1u - row);
		break;
	case ROWS_APART:
		tokens = kind < from_start ?
				 token_counts[kind] :
				 made->context -
					 tokens_from_end[kind - from_start];
		break;
	case ROWS_OF_SESSIONS:
		tokens = made->tokens / (row / SESSION_ROWS % SESSIONS + 1u) -
			 (SESSION_ROWS - 1u - row % SESSION_ROWS);
		break;
	default:
		break;
	}
	return tokens == 0 ? 1u : tokens;
}

/* The entries of a row that the card holds: a half's, a share's (ds41f_index_share_records.h). */
static uint32_t entries_of(const struct span_case *made, uint32_t row)
{
	const uint32_t entries = tokens_of(made, row) / made->ratio;
	return made->key_share == 0 ?
		       entries :
		       ds41f_key_share_entries(entries, made->key_share - 1u);
}

static uint16_t half_of(uint64_t stream, uint64_t at, enum value_kind values)
{
	static const uint16_t small[SMALL_VALUES] = { 0xB200, 0xB000, 0xAC00, 0,
						      0x2C00, 0x3000, 0x3200 };
	const uint64_t hash = test_linear_hash(stream, at);
	const uint64_t exponent = HALF_LEAST_EXPONENT +
				  (hash >> EXPONENT_HASH_BIT) % HALF_EXPONENTS;
	return values == VALUES_SMALL ?
		       small[hash % SMALL_VALUES] :
		       (uint16_t)((hash & HALF_SIGN_AND_FRACTION) |
				  exponent << HALF_EXPONENT_BIT);
}

static uint16_t weight_of(uint64_t stream, uint64_t at, enum value_kind values)
{
	const uint64_t hash = test_linear_hash(stream, at);
	const uint64_t exponent =
		BFLOAT_LEAST_EXPONENT +
		(hash >> EXPONENT_HASH_BIT) % BFLOAT_EXPONENTS;
	return values == VALUES_SMALL ?
		       (uint16_t)WEIGHT_ONE :
		       (uint16_t)((hash & BFLOAT_SIGN_AND_FRACTION) |
				  exponent << BFLOAT_EXPONENT_BIT);
}

/* The step with its rows, those before the launch's first included, and the queries and weights of each row. */
static bool rows_put(struct test_linear_card *card,
		     const struct span_case *made,
		     const struct span_ranges *own)
{
	const struct step_block block = {
		.sequence = 1, .row_count = made->step_first + made->step_rows
	};
	bool is_put =
		test_linear_card_put(card, own->step, 0, &block, sizeof(block));
	for (uint32_t row = 0; is_put && row < made->step_first + made->rows;
	     row++) {
		const uint32_t of_launch =
			row < made->step_first ? 0u : row - made->step_first;
		const struct step_row_record step_row = {
			.position = (int32_t)(tokens_of(made, of_launch) - 1u),
			.session_slot =
				of_launch / SESSION_ROWS % sessions_of(made)
		};
		is_put = test_linear_card_put(
			card, own->step,
			STEP_BLOCK_BYTES_VALUE +
				(uint64_t)row * STEP_ROW_BYTES_VALUE,
			&step_row, sizeof(step_row));
	}
	for (uint32_t row = 0; is_put && row < made->rows; row++) {
		static uint16_t queries[QUERY_VALUES];
		uint16_t weights[DS41F_INDEX_HEADS];
		const bool is_zero = made->values == VALUES_SMALL &&
				     row % ZERO_ROWS_APART == 1u;
		for (uint32_t at = 0; at < QUERY_VALUES; at++)
			queries[at] = is_zero ? (uint16_t)0 :
						half_of(QUERY_STREAM + row, at,
							made->values);
		for (uint32_t head = 0; head < DS41F_INDEX_HEADS; head++)
			weights[head] = weight_of(WEIGHT_STREAM + row, head,
						  made->values);
		is_put = test_linear_card_put(card, own->queries,
					      (uint64_t)row * sizeof(queries),
					      queries, sizeof(queries)) &&
			 test_linear_card_put(card, own->weights,
					      (uint64_t)row * sizeof(weights),
					      weights, sizeof(weights));
	}
	return is_put;
}

/* The key tiles, one period of them from another place on in each session; the sentinel in what a form writes. */
static bool keys_put(struct test_linear_card *card,
		     const struct span_case *made,
		     const struct span_ranges *own)
{
	static uint16_t period[PERIOD_TILES][TILE_VALUES];
	static unsigned char sentinel[SENTINEL_BYTES];
	const uint32_t tiles = held_of(made) / DS41F_KEYS_PER_TILE;
	bool is_put = true;
	for (uint32_t tile = 0; tile < PERIOD_TILES; tile++)
		for (uint32_t at = 0; at < TILE_VALUES; at++)
			period[tile][at] =
				half_of(KEY_STREAM + tile, at, made->values);
	for (uint32_t slot = 0; is_put && slot < sessions_of(made); slot++)
		for (uint32_t tile = 0; is_put && tile < tiles; tile++)
			is_put = test_linear_card_put(
				card, own->keys,
				((uint64_t)slot * tiles + tile) *
					DS41F_TILE_BYTES,
				period[(tile + slot) % PERIOD_TILES],
				DS41F_TILE_BYTES);
	memset(sentinel, SENTINEL, sizeof(sentinel));
	for (uint32_t form = 0; form < FORMS; form++) {
		const struct linear_range *const written[] = {
			&own->scores[form], &own->scratch[form],
			&own->selection[form]
		};
		for (uint32_t range = 0; range < COUNT_OF(written); range++)
			for (uint64_t at = 0;
			     is_put && at < written[range]->byte_count;) {
				const uint64_t left =
					written[range]->byte_count - at;
				const uint64_t bytes = left < sizeof(sentinel) ?
							       left :
							       sizeof(sentinel);
				is_put = test_linear_card_put(card,
							      *written[range],
							      at, sentinel,
							      bytes);
				at += bytes;
			}
	}
	return is_put;
}

/* The ranges and both forms' launches of a case, on the card. */
static bool case_load(struct test_linear_card *card,
		      const struct ds41f_index_scan_kernels *kernels,
		      const struct span_case *made, struct span_ranges *own,
		      struct span_launches *forms)
{
	const uint64_t held = held_of(made), sessions = sessions_of(made),
		       score_bytes =
			       made->rows * held * DS41F_INDEX_SCORE_BYTES,
		       scratch_bytes = (uint64_t)made->rows *
				       DS41F_INDEX_SPLIT_ROW_BYTES;
	test_linear_card_clear(card);
	own->step = test_linear_card_work(
		card, STEP_BLOCK_BYTES_VALUE +
			      (uint64_t)(made->step_first + made->rows) *
				      STEP_ROW_BYTES_VALUE);
	own->queries = test_linear_card_work(
		card, (uint64_t)made->rows * DS41F_INDEX_QUERIES_ROW_BYTES);
	own->weights = test_linear_card_work(
		card, (uint64_t)made->rows * DS41F_INDEX_WEIGHTS_ROW_BYTES);
	own->keys =
		test_linear_card_work(card, sessions * held * DS41F_KEY_BYTES);
	for (uint32_t form = 0; form < FORMS; form++) {
		own->scores[form] = test_linear_card_work(
			card, score_bytes + scratch_bytes);
		own->scores[form].byte_count = score_bytes;
		own->scratch[form] =
			(struct linear_range){ own->scores[form].byte_offset +
						       score_bytes,
					       scratch_bytes };
		own->selection[form] = test_linear_card_work(
			card, (uint64_t)made->rows * DS41F_SELECTION_ROW_BYTES);
	}
	if (!test_linear_card_has_room(card) || !rows_put(card, made, own) ||
	    !keys_put(card, made, own))
		return false;
	uint32_t counts[FORMS] = { 0, 0 };
	for (uint32_t form = 0; form < FORMS; form++) {
		const struct ds41f_index_scan_description scan = {
			.step = own->step,
			.keys = own->keys,
			.queries = own->queries,
			.weights = own->weights,
			.scores = own->scores[form],
			.selection = own->selection[form],
			.context_token_limit = made->context,
			.session_capacity = (uint32_t)sessions,
			.ratio = made->ratio,
			.row_count = made->rows,
			.step_row_first = made->step_first,
			.split_rows = LINEAR_MAXIMUM_ROWS,
			.most_segments = made->segments,
			.key_share = made->key_share,
			.by_span = form == SPAN_FORM ? 1u : 0u
		};
		if (!test_linear_expect_status(
			    ds41f_index_scan_prepare(
				    &scan, card->arena_byte_count, kernels,
				    forms->launches[form], &counts[form]),
			    STATUS_OK, "a form's launches are prepared"))
			return false;
	}
	forms->count = counts[SPAN_FORM];
	return test_linear_expect(
		       counts[USUAL_FORM] == counts[SPAN_FORM] &&
			       forms->launches[SPAN_FORM][0].kernel ==
				       kernels->span_scan &&
			       forms->launches[USUAL_FORM][0].kernel ==
				       kernels->scan,
		       "as many launches of either form, the scans' two") &&
	       test_linear_card_load(card);
}

/* Both forms' scores, scratches or selections, every byte. */
static void written_held(const struct test_linear_card *card,
			 const struct linear_range written[FORMS],
			 const char *what)
{
	(void)test_linear_card_expect_same(card, written[SPAN_FORM], 0,
					   written[USUAL_FORM], 0,
					   written[USUAL_FORM].byte_count,
					   what);
}

/* The trace of a fault of FAULT_ROW in what the next launch wrote, a row's bytes from `skipped` on: that row differs
 * and no other. */
static void row_fault_held(const struct test_linear_card *card,
			   const struct linear_range written[FORMS],
			   uint64_t skipped, const char *what)
{
	const uint64_t row_bytes = written[USUAL_FORM].byte_count / ROWS;
	uint32_t others = 0;
	uint64_t of_fault = 0;
	for (uint32_t row = 0; row < ROWS; row++) {
		uint64_t first = 0;
		const uint64_t start = row * row_bytes + skipped;
		const uint64_t differing = test_linear_card_differing(
			card, written[SPAN_FORM], start, written[USUAL_FORM],
			start, row_bytes - skipped, &first);
		if (row == FAULT_ROW)
			of_fault = differing;
		else
			others += differing != 0 ? 1u : 0u;
	}
	(void)test_linear_expect(of_fault != 0 && others == 0, what);
}

/* PLANT_KEY's trace: the entry's score differs in every row that holds it, and nothing else does. */
static void key_fault_held(const struct test_linear_card *card,
			   const struct span_case *made,
			   const struct linear_range scores[FORMS])
{
	const uint64_t row_bytes = scores[USUAL_FORM].byte_count / ROWS,
		       place = (uint64_t)FAULT_ENTRY * DS41F_INDEX_SCORE_BYTES,
		       behind = place + DS41F_INDEX_SCORE_BYTES;
	uint32_t wrong = 0;
	for (uint32_t row = 0; row < ROWS; row++) {
		uint64_t first = 0;
		const uint64_t start = row * row_bytes;
		const bool is_changed =
			test_linear_card_differing(
				card, scores[SPAN_FORM], start + place,
				scores[USUAL_FORM], start + place,
				DS41F_INDEX_SCORE_BYTES, &first) != 0;
		const uint64_t others =
			test_linear_card_differing(card, scores[SPAN_FORM],
						   start, scores[USUAL_FORM],
						   start, place, &first) +
			test_linear_card_differing(card, scores[SPAN_FORM],
						   start + behind,
						   scores[USUAL_FORM],
						   start + behind,
						   row_bytes - behind, &first);
		wrong += is_changed == (entries_of(made, row) > FAULT_ENTRY) &&
					 others == 0 ?
				 0u :
				 1u;
	}
	(void)test_linear_expect(
		wrong == 0,
		"PLANTED: a key of zeros changes its entry's scores and no others");
}

/* The plant's change of what the span form reads next, on the card. */
static bool plant_put(struct test_linear_card *card,
		      const struct span_ranges *own, enum plant plant)
{
	static const unsigned char zeros[DS41F_KEY_BYTES];
	const uint64_t row_scores = own->scores[SPAN_FORM].byte_count / ROWS,
		       scratch = (uint64_t)FAULT_ROW *
				 DS41F_INDEX_SPLIT_ROW_BYTES;
	if (plant == PLANT_KEY) {
		const uint64_t key = (uint64_t)FAULT_ENTRY * DS41F_KEY_BYTES;
		return test_linear_card_put(card, own->keys, key, zeros,
					    sizeof(zeros)) &&
		       test_linear_card_upload(card, own->keys, key,
					       sizeof(zeros));
	}
	if (plant == PLANT_SCORE) {
		const uint16_t score = LARGEST_HALF;
		const uint64_t place = FAULT_ROW * row_scores +
				       (uint64_t)FAULT_ENTRY * sizeof(score);
		return test_linear_card_put(card, own->scores[SPAN_FORM], place,
					    &score, sizeof(score)) &&
		       test_linear_card_upload(card, own->scores[SPAN_FORM],
					       place, sizeof(score));
	}
	/* a word of the scratch, as it came back from the card */
	const uint64_t place =
		scratch +
		(plant == PLANT_THRESHOLD ?
			 offsetof(struct ds41f_index_split_scratch, threshold) :
			 offsetof(struct ds41f_index_split_scratch,
				  ties_needed));
	uint32_t word = 0;
	if (!test_linear_card_fetch(card) ||
	    !test_linear_card_get(card, own->scratch[SPAN_FORM], place, &word,
				  sizeof(word)))
		return false;
	/* another high byte of the cut; one tie less, so that the output stays inside its row */
	word = plant == PLANT_THRESHOLD ? word ^ (1u << CUT_HIGH_BIT) :
					  word - 1u;
	return test_linear_card_put(card, own->scratch[SPAN_FORM], place, &word,
				    sizeof(word)) &&
	       test_linear_card_upload(card, own->scratch[SPAN_FORM], place,
				       sizeof(word));
}

static void plant_held(const struct test_linear_card *card,
		       const struct span_case *made,
		       const struct span_ranges *own, enum plant plant)
{
	switch (plant) {
	case PLANT_KEY:
		key_fault_held(card, made, own->scores);
		break;
	case PLANT_SCORE:
		row_fault_held(
			card, own->scratch, 0,
			"PLANTED: a changed score is in its row's first histogram");
		break;
	case PLANT_THRESHOLD: /* the bins: the changed word lies before them */
		row_fault_held(
			card, own->scratch,
			offsetof(struct ds41f_index_split_scratch, segment),
			"PLANTED: a changed threshold is in its row's second histogram");
		break;
	case PLANT_TIES:
		row_fault_held(card, own->selection, 0,
			       "PLANTED: a tie less is in its row's selection");
		break;
	case PLANT_NONE:
	case PLANTS:
	default:
		break;
	}
}

/* The launches of both forms in turn, and what they wrote behind each launch whose bytes the next ones write over. */
static void case_run(struct test_linear_card *card,
		     const struct ds41f_index_scan_kernels *kernels,
		     const struct span_case *made, enum plant plant)
{
	struct span_ranges own;
	struct span_launches forms;
	test_linear_context("card %" PRIu32 ", %s", card->card_index,
			    made->name);
	if (!case_load(card, kernels, made, &own, &forms))
		return;
	for (uint32_t launch = 0; launch < forms.count; launch++) {
		const bool is_planted = launch == planted_launches[plant];
		const bool is_read = launch == LAUNCH_HIGH ||
				     launch == LAUNCH_LOW ||
				     launch + 1u == forms.count || is_planted;
		if (!test_linear_card_run(
			    card, &forms.launches[USUAL_FORM][launch], 1) ||
		    (is_planted && !plant_put(card, &own, plant)) ||
		    !test_linear_card_run(
			    card, &forms.launches[SPAN_FORM][launch], 1) ||
		    (is_read && !test_linear_card_fetch(card)))
			return;
		if (is_planted) {
			plant_held(card, made, &own, plant);
			return;
		}
		if (is_read) {
			written_held(card, own.scores, "the scores");
			written_held(card, own.scratch,
				     "the selection's scratch");
			written_held(card, own.selection, "the selection");
		}
	}
	(void)test_linear_expect(plant == PLANT_NONE,
				 "the planted launch is one of the case's");
}

/* Both forms' microseconds at a depth, each as a graph. */
static void depth_time(struct test_linear_card *card,
		       const struct ds41f_index_scan_kernels *kernels,
		       uint32_t rows, uint32_t tokens)
{
	static double samples[TEST_CARD_TIMING_FORMS * SAMPLES],
		savings[SAMPLES];
	const struct span_case made = { "timed",
					rows,
					DS41F_CONTEXT_MOST,
					DS41F_POOLED_RATIO,
					tokens,
					rows,
					0,
					CHUNK_SEGMENTS,
					0,
					ROWS_OF_CHUNK,
					VALUES_WIDE };
	struct span_ranges own;
	struct span_launches forms;
	uint32_t graphs[FORMS];
	test_linear_context("card %" PRIu32 ", %" PRIu32 " tokens, %" PRIu32
			    " rows, timed",
			    card->card_index, tokens, rows);
	if (!case_load(card, kernels, &made, &own, &forms))
		return;
	for (uint32_t form = 0; form < FORMS; form++)
		if (!test_linear_expect_status(
			    backend_cuda_value.graph_capture(
				    card->card, forms.launches[form],
				    forms.count, &graphs[form]),
			    STATUS_OK, "the launches are captured as a graph"))
			return;
	const struct test_card_timing_form timed[TEST_CARD_TIMING_FORMS] = {
		{ &graphs[USUAL_FORM], 1 }, { &graphs[SPAN_FORM], 1 }
	};
	if (!test_card_timing_pair(card->card, timed, WARM_RUNS, TIMED_RUNS,
				   SAMPLES, samples, savings))
		return;
	(void)printf("TIME span rows=%" PRIu32 " tokens=%" PRIu32, rows,
		     tokens);
	test_card_timing_print(samples, SAMPLES, 1.0, "usual");
	test_card_timing_print(samples + SAMPLES, SAMPLES, 1.0, "span");
	test_card_timing_print(savings, SAMPLES, 1.0, "saving");
	(void)printf("\n");
}

/* false: the card has no span form */
static bool card_run(uint32_t card_index)
{
	struct test_linear_card card;
	struct ds41f_index_scan_kernels kernels;
	struct card_description_record description;
	test_linear_context("card %" PRIu32, card_index);
	if (!test_linear_expect_status(
		    backend_cuda_value.card_describe(card_index, &description),
		    STATUS_OK, "the card is described") ||
	    description.arithmetic_class != ARITHMETIC_CLASS_SM_80)
		return false;
	if (test_linear_card_open(&card, card_index, WORK_CAPACITY, 0) &&
	    test_linear_expect_status(ds41f_index_scan_kernels_prepare(
					      &backend_cuda_value, card.card,
					      card.arithmetic_class, &kernels),
				      STATUS_OK, "the scan's kernels") &&
	    test_linear_expect_status(ds41f_index_span_kernels_prepare(
					      &backend_cuda_value, card.card,
					      card.arithmetic_class, &kernels),
				      STATUS_OK, "the span forms")) {
		for (uint32_t made = 0; made < COUNT_OF(cases); made++)
			case_run(&card, &kernels, &cases[made], PLANT_NONE);
		for (uint32_t plant = PLANT_KEY; plant < PLANTS; plant++)
			case_run(&card, &kernels, &planted_case,
				 (enum plant)plant);
		for (uint32_t depth = 0; depth < COUNT_OF(timed_tokens);
		     depth++) {
			depth_time(&card, &kernels, ROWS, timed_tokens[depth]);
			depth_time(&card, &kernels, HALF_ROWS,
				   timed_tokens[depth]);
		}
		(void)printf("card %" PRIu32 ": digest %016" PRIx64 "\n",
			     card_index, card.digest);
	}
	test_linear_card_close(&card);
	return true;
}

int main(void)
{
	uint32_t card_count = 0, span_cards = 0;
	(void)alarm(TIME_LIMIT_SECONDS);
	test_linear_context("the cards");
	if (test_linear_expect_status(backend_cuda_value.card_count(&card_count),
				      STATUS_OK, "the cards are counted") &&
	    test_linear_expect(card_count > 0 &&
				       card_count <= BACKEND_MAXIMUM_CARDS,
			       "the machine has cards"))
		for (uint32_t card = 0; card < card_count; card++)
			span_cards += card_run(card) ? 1u : 0u;
	(void)printf("ds41f_index_span_card_test: %" PRIu32
		     " cards of class 80, %u cases and %u plants each, "
		     "%d failures\n",
		     span_cards, COUNT_OF(cases), PLANTS - 1u,
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
