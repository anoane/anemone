/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_share_card_test: an index layer whose key tiles four cards hold in turn (ds41f_index_share_records.h),
 * on every card of the machine: the card scans the whole pool as today, then each of the four shares of the same pool
 * with its key_share, packs every share's picks into one picks area and merges them once a share. Each merged
 * selection is the whole pool's, every byte.
 *
 * At a context of 16,384 tokens and at the longest, whose places take the high bit; keys in FP16 and as FP4 records; a
 * launch of one row, of eight with one beyond the step, and of 48, their picks packed and merged in one launch and
 * eight rows at a time. The keys repeat after 61 tiles, so that equal scores lie in every share and at every cut; a
 * row in five has queries of zero, whose scores are all equal; the rows' entries end inside a tile, at a tile, at a
 * turn of the cards and just past 512.
 * Prints a digest per card of every byte it fetched. No break option: the whole pool's selection is held to the host's
 * by ds41f_index_scan_card_test.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/checked_size.h"
#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/program/step_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_share.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"

#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define TIME_LIMIT_SECONDS 1200
#define WORK_CAPACITY (512ull << 20u)
#define SHARES DS41F_KEY_SHARES
#define SHARE_STEPS 2u /* the picks, the merges */
#define SENTINEL 0x5A
#define KEY_PERIOD_TILES 61u
#define KEY_FORMS 2u
#define KEY_STREAM 0x6100u
#define QUERY_STREAM 0x6200u
#define KEY_VALUES 7u /* -3 to 3 sixteenths, FP16 */
#define RECORD_SCALE 0x2Cu /* 2^-4 as the high byte of its FP16 bits */
#define WEIGHT_ONE 0x3F80u /* bfloat16 */
#define ZERO_ROWS_APART 5u
#define MOST_ROWS 48u
#define MOST_LAUNCHES                                    \
	((SHARES + 1u) * DS41F_INDEX_SCAN_LAUNCH_COUNT + \
	 SHARE_STEPS * SHARES * MOST_ROWS / LINEAR_MAXIMUM_ROWS)

struct share_shape {
	uint32_t rows; /* of the launches */
	uint32_t step_rows;
	uint32_t piece; /* rows of a picks and a merge launch */
};
static const struct share_shape shapes[] = {
	{ 1u, 1u, 1u },
	{ LINEAR_MAXIMUM_ROWS, LINEAR_MAXIMUM_ROWS - 1u, LINEAR_MAXIMUM_ROWS },
	{ MOST_ROWS, MOST_ROWS, MOST_ROWS },
	{ MOST_ROWS, MOST_ROWS - 1u, LINEAR_MAXIMUM_ROWS }
};
static const uint32_t contexts[] = { DS41F_CONTEXT_WITHOUT_CANDIDATES,
				     DS41F_CONTEXT_MOST };
/* tokens before the context's end (from_end) or from its start: the entries are half of them */
static const uint32_t token_counts[] = { 0,    2,    16,   66,	 1022, 1024,
					 1026, 1028, 4094, 4096, 4098, 4160 };
static const uint32_t tokens_from_end[] = { 0, 1, 17, 66, 1030, 5000 };

struct share_ranges {
	struct linear_range step, queries, weights, keys, scores, selection;
};

static uint64_t key_tile_bytes(uint32_t key_records)
{
	return (uint64_t)DS41F_KEYS_PER_TILE *
	       DS41F_KEY_ENTRY_BYTES(key_records);
}

static uint32_t position_of(uint32_t row, uint32_t context)
{
	const uint32_t from_start = COUNT_OF(token_counts),
		       kinds = from_start + COUNT_OF(tokens_from_end);
	const uint32_t kind = (kinds - 1u) - row % kinds;
	const uint32_t tokens =
		kind < from_start ?
			token_counts[kind] :
			context - tokens_from_end[kind - from_start];
	return tokens == 0 ? 0u : tokens - 1u;
}

/* The bytes of one period of key tiles: small FP16 values, or records of random codes at one scale. */
static void keys_make(unsigned char *tiles, uint32_t key_records)
{
	static const uint16_t values[KEY_VALUES] = { 0xB200, 0xB000, 0xAC00, 0,
						     0x2C00, 0x3000, 0x3200 };
	const uint64_t bytes = KEY_PERIOD_TILES * key_tile_bytes(key_records);
	if (key_records == 0) {
		for (uint64_t at = 0; at < bytes / sizeof(uint16_t); at++)
			memcpy(tiles + at * sizeof(uint16_t),
			       &values[test_linear_hash(KEY_STREAM, at) %
				       KEY_VALUES],
			       sizeof(uint16_t));
		return;
	}
	for (uint64_t at = 0; at < bytes; at++)
		tiles[at] =
			at % DS41F_KEY_FP4_BYTES < DS41F_KEY_FP4_CODES_BYTES ?
				(unsigned char)test_linear_hash(KEY_STREAM + 1u,
								at) :
				(unsigned char)RECORD_SCALE;
}

/* The step's rows, the queries and the weights of every row, and the sentinel in what the launches write. */
static bool operands_put(struct test_linear_card *card,
			 const struct share_ranges *whole,
			 const struct share_shape *shape, uint32_t context)
{
	static const uint16_t values[KEY_VALUES] = { 0xB600, 0xB400, 0xB000, 0,
						     0x3000, 0x3400, 0x3600 };
	const struct step_block block = { .sequence = 1,
					  .row_count = shape->step_rows };
	bool is_put = test_linear_card_put(card, whole->step, 0, &block,
					   sizeof(block));
	for (uint32_t row = 0; row < shape->rows; row++) {
		const struct step_row_record step_row = {
			.position = (int32_t)position_of(row, context)
		};
		uint16_t queries[DS41F_INDEX_QUERIES_ROW_BYTES /
				 sizeof(uint16_t)] = { 0 };
		uint16_t weights[DS41F_INDEX_HEADS];
		for (uint32_t at = 0;
		     at < COUNT_OF(queries) && row % ZERO_ROWS_APART != 1u;
		     at++)
			queries[at] =
				values[test_linear_hash(QUERY_STREAM + row, at) %
				       KEY_VALUES];
		for (uint32_t head = 0; head < DS41F_INDEX_HEADS; head++)
			weights[head] = WEIGHT_ONE;
		is_put = is_put &&
			 test_linear_card_put(
				 card, whole->step,
				 STEP_BLOCK_BYTES_VALUE +
					 (uint64_t)row * STEP_ROW_BYTES_VALUE,
				 &step_row, sizeof(step_row)) &&
			 test_linear_card_put(card, whole->queries,
					      (uint64_t)row * sizeof(queries),
					      queries, sizeof(queries)) &&
			 test_linear_card_put(card, whole->weights,
					      (uint64_t)row * sizeof(weights),
					      weights, sizeof(weights));
	}
	return is_put;
}

/* The scan of the pool, or of one share of it (key_share), its ranges set aside with the operands of whole. */
static bool scan_put(struct test_linear_card *card,
		     const struct ds41f_index_scan_kernels *kernels,
		     const struct share_shape *shape, uint32_t context,
		     uint32_t key_records, uint32_t key_share,
		     const unsigned char *period, struct share_ranges *own,
		     struct kernel_launch *launches, uint32_t *count)
{
	const uint32_t held =
		ds41f_key_entries_held(context / DS41F_POOLED_RATIO, key_share);
	const uint64_t tile_bytes = key_tile_bytes(key_records),
		       score_bytes = (uint64_t)shape->rows * held *
				     DS41F_INDEX_SCORE_BYTES;
	unsigned char sentinel[DS41F_SELECTION_ROW_BYTES];
	uint32_t made = 0;
	memset(sentinel, SENTINEL, sizeof(sentinel));
	own->keys = test_linear_card_work(
		card, (uint64_t)held * DS41F_KEY_ENTRY_BYTES(key_records));
	own->scores = test_linear_card_work(
		card, score_bytes + (uint64_t)shape->rows *
					    DS41F_INDEX_SPLIT_ROW_BYTES);
	own->scores.byte_count = score_bytes;
	own->selection = test_linear_card_work(
		card, (uint64_t)shape->rows * DS41F_SELECTION_ROW_BYTES);
	bool is_put = test_linear_card_has_room(card);
	for (uint32_t tile = 0; is_put && tile < held / DS41F_KEYS_PER_TILE;
	     tile++) {
		const uint32_t of_pool =
			key_share == 0 ? tile : tile * SHARES + key_share - 1u;
		is_put = test_linear_card_put(
			card, own->keys, tile * tile_bytes,
			period + of_pool % KEY_PERIOD_TILES * tile_bytes,
			tile_bytes);
	}
	for (uint32_t row = 0; is_put && row < shape->rows; row++)
		is_put = test_linear_card_put(card, own->selection,
					      (uint64_t)row * sizeof(sentinel),
					      sentinel, sizeof(sentinel));
	const struct ds41f_index_scan_description scan = {
		.step = own->step,
		.keys = own->keys,
		.queries = own->queries,
		.weights = own->weights,
		.scores = own->scores,
		.selection = own->selection,
		.context_token_limit = context,
		.session_capacity = 1,
		.ratio = DS41F_POOLED_RATIO,
		.row_count = shape->rows,
		.key_records = key_records,
		.key_share = key_share
	};
	is_put = is_put &&
		 test_linear_expect_status(
			 ds41f_index_scan_prepare(&scan, card->arena_byte_count,
						  kernels, &launches[*count],
						  &made),
			 STATUS_OK, "a scan is prepared");
	*count += made;
	return is_put;
}

static void case_run(struct test_linear_card *card,
		     const struct ds41f_index_scan_kernels *kernels,
		     const struct share_shape *shape, uint32_t context,
		     uint32_t key_records, const unsigned char *period)
{
	struct kernel_launch launches[MOST_LAUNCHES];
	struct ds41f_index_share_description own[SHARES];
	struct share_ranges whole = { 0 };
	uint32_t count = 0;
	test_linear_context("card %" PRIu32 ", %" PRIu32 " tokens, %" PRIu32
			    " rows (%" PRIu32 " a launch of the picks), key "
			    "records %" PRIu32,
			    card->card_index, context, shape->rows,
			    shape->piece, key_records);
	test_linear_card_clear(card);
	const uint64_t rows = shape->rows,
		       stride =
			       size_round_up(rows * DS41F_INDEX_PICKS_ROW_BYTES,
					     DS41F_ARRAY_ALIGNMENT_BYTES);
	whole.step = test_linear_card_work(
		card, STEP_BLOCK_BYTES_VALUE + rows * STEP_ROW_BYTES_VALUE);
	whole.queries = test_linear_card_work(
		card, rows * DS41F_INDEX_QUERIES_ROW_BYTES);
	whole.weights = test_linear_card_work(
		card, rows * DS41F_INDEX_WEIGHTS_ROW_BYTES);
	const struct linear_range picks =
		test_linear_card_work(card, SHARES * stride);
	bool is_put = test_linear_card_has_room(card) &&
		      operands_put(card, &whole, shape, context) &&
		      scan_put(card, kernels, shape, context, key_records, 0,
			       period, &whole, launches, &count);
	for (uint32_t share = 0; share < SHARES && is_put; share++) {
		struct share_ranges ranges = whole;
		is_put = scan_put(card, kernels, shape, context, key_records,
				  share + 1u, period, &ranges, launches,
				  &count);
		own[share] = (struct ds41f_index_share_description){
			.step = ranges.step,
			.scores = ranges.scores,
			.selection = ranges.selection,
			.picks = picks,
			.share_stride = stride,
			.context_token_limit = context,
			.ratio = DS41F_POOLED_RATIO,
			.key_share = share + 1u
		};
	}
	/* every share's picks, then the merges, each over the selection its share's picks came from */
	for (uint32_t step = 0; step < SHARE_STEPS * SHARES && is_put; step++) {
		const bool merges = step >= SHARES;
		const struct ds41f_index_share_description *const share =
			&own[step % SHARES];
		const uint64_t score_row = share->scores.byte_count / rows;
		for (uint32_t first = 0; first < shape->rows && is_put;
		     first += shape->piece) {
			struct ds41f_index_share_description part = *share;
			part.row_count = shape->piece;
			part.step_row_first = first;
			part.scores = (struct linear_range){
				share->scores.byte_offset + first * score_row,
				shape->piece * score_row
			};
			part.selection = (struct linear_range){
				share->selection.byte_offset +
					(uint64_t)first *
						DS41F_SELECTION_ROW_BYTES,
				(uint64_t)shape->piece *
					DS41F_SELECTION_ROW_BYTES
			};
			part.picks.byte_offset +=
				(uint64_t)first * DS41F_INDEX_PICKS_ROW_BYTES;
			part.picks.byte_count =
				(SHARES - 1u) * stride +
				(uint64_t)shape->piece *
					DS41F_INDEX_PICKS_ROW_BYTES;
			is_put = test_linear_expect_status(
				merges ? ds41f_index_merge_prepare(
						 &part, card->arena_byte_count,
						 kernels, &launches[count]) :
					 ds41f_index_picks_prepare(
						 &part, card->arena_byte_count,
						 kernels, &launches[count]),
				STATUS_OK, "the shares' launches are prepared");
			count++;
		}
	}
	if (!is_put || !test_linear_card_load(card) ||
	    !test_linear_card_run(card, launches, count) ||
	    !test_linear_card_fetch(card))
		return;
	for (uint32_t share = 0; share < SHARES; share++)
		(void)test_linear_card_expect_same(
			card, own[share].selection, 0, whole.selection, 0,
			rows * DS41F_SELECTION_ROW_BYTES,
			"a merged selection against the whole pool's");
}

static void card_run(uint32_t card_index, unsigned char *const *periods)
{
	struct test_linear_card card;
	struct ds41f_index_scan_kernels kernels;
	test_linear_context("card %" PRIu32, card_index);
	if (test_linear_card_open(&card, card_index, WORK_CAPACITY, 0) &&
	    test_linear_expect_status(ds41f_index_scan_kernels_prepare(
					      &backend_cuda_value, card.card,
					      card.arithmetic_class, &kernels),
				      STATUS_OK, "the scan's kernels") &&
	    test_linear_expect_status(ds41f_index_scan_records_prepare(
					      &backend_cuda_value, card.card,
					      card.arithmetic_class, &kernels),
				      STATUS_OK, "the records' scan") &&
	    test_linear_expect_status(ds41f_index_share_kernels_prepare(
					      &backend_cuda_value, card.card,
					      card.arithmetic_class, &kernels),
				      STATUS_OK, "the shares' kernels")) {
		for (uint32_t context = 0; context < COUNT_OF(contexts);
		     context++)
			for (uint32_t shape = 0; shape < COUNT_OF(shapes);
			     shape++)
				for (uint32_t form = 0; form < KEY_FORMS;
				     form++)
					case_run(&card, &kernels,
						 &shapes[shape],
						 contexts[context], form,
						 periods[form]);
		(void)printf("card %" PRIu32 ": digest %016" PRIx64 "\n",
			     card_index, card.digest);
	}
	test_linear_card_close(&card);
}

int main(void)
{
	unsigned char *periods[KEY_FORMS] = { NULL, NULL };
	uint32_t card_count = 0;
	(void)alarm(TIME_LIMIT_SECONDS);
	test_linear_context("the keys");
	for (uint32_t form = 0; form < KEY_FORMS; form++) {
		periods[form] = malloc(KEY_PERIOD_TILES * key_tile_bytes(form));
		if (periods[form] != NULL)
			keys_make(periods[form], form);
		(void)test_linear_expect(periods[form] != NULL,
					 "the host holds a period of keys");
	}
	if (test_linear_failures() == 0 &&
	    test_linear_expect_status(backend_cuda_value.card_count(&card_count),
				      STATUS_OK, "the cards are counted") &&
	    test_linear_expect(card_count > 0 &&
				       card_count <= BACKEND_MAXIMUM_CARDS,
			       "the machine has cards"))
		for (uint32_t card = 0; card < card_count; card++)
			card_run(card, periods);
	for (uint32_t form = 0; form < KEY_FORMS; form++)
		free(periods[form]);
	if (test_linear_failures() != 0) {
		(void)fprintf(
			stderr,
			"index_share_card_test FAILED: %d failure lines\n",
			test_linear_failures());
		return EXIT_FAILURE;
	}
	(void)printf("index_share_card_test passed on %" PRIu32 " cards\n",
		     card_count);
	return EXIT_SUCCESS;
}
