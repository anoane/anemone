/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_scan_time: what the engine's index scan costs a launch on one card. The kernel is the one the build
 * embeds (ds41f_index_scan.cu), its launch the engine's own (ds41f_index_scan_prepare, unchanged, with every check it
 * makes), the card the card tests' fixture (linear_card_fixture.h).
 *
 *     ds41f_index_scan_time <card> <rows> <entries> <sessions> <ratio>
 *
 * A case: `rows` rows in `sessions` runs of consecutive rows, each run the last positions of its session's context
 * of entries x ratio tokens (its last row sees every entry), the scan without candidates. Keys, queries and weights
 * are hashed FP16 and bfloat16 values of 2^-12 to 2 and of 2^-10 to 2^-3, both signs (the card test's WIDE range):
 * finite, so the exact profile's emulation takes its plain path. One scan, then the download of the work region,
 * whose digest every build of the same bits prints alike; then ROUNDS rounds of LAUNCHES_PER_ROUND scans queued back
 * to back, each timed by the host's monotonic clock from the queueing to the end of the wait.
 *   TIME card= class= rows= entries= sessions= ratio= median_ms= min_ms= tflops= digest=
 * tflops: 2 x 32 heads x 128 dims a key of each row's ceil(e / 8) tiles of 8 keys, over the median.
 * Measurement tool: not part of the engine.
 * Build: make -f tools/models/deepseek_v41_flash/measure/ds41f_index_scan_time.mk
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/program/step_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"

#define ARGUMENTS 6
#define ROUNDS 7u
#define LAUNCHES_PER_ROUND 4u
#define WAIT_LIMIT_NANOSECONDS 600000000000ull
#define NANOSECONDS_PER_SECOND 1000000000ull
#define MILLISECONDS_PER_SECOND 1e3
#define FLOPS_PER_KEY (2.0 * DS41F_INDEX_HEADS * DS41F_INDEX_HEAD_DIMS)
#define TERA 1e12
#define WORK_SLACK_BYTES \
	(1ull << 20u) /* the guards and alignments of the ranges */
#define KEY_STREAM 0x5100u
#define QUERY_STREAM 0x5200u
#define WEIGHT_STREAM 0x5300u
#define SIGN_SHIFT 15u
#define FRACTION_SHIFT 8u
#define HALF_FIELD_SHIFT 10u
#define HALF_FIELD_FIRST 3u /* FP16 exponent fields 3 .. 15: 2^-12 to below 2 */
#define HALF_FIELDS 13u
#define HALF_FRACTION_MASK 0x3FFu
#define BFLOAT16_FIELD_SHIFT 7u
#define BFLOAT16_FIELD_FIRST \
	117u /* bfloat16 fields 117 .. 124: 2^-10 to below 2^-2 */
#define BFLOAT16_FIELDS 8u
#define BFLOAT16_FRACTION_MASK 0x7Fu

enum argument_index {
	CARD_ARGUMENT = 1,
	ROWS_ARGUMENT,
	ENTRIES_ARGUMENT,
	SESSIONS_ARGUMENT,
	RATIO_ARGUMENT
};

static uint16_t half_of(uint64_t stream, uint64_t index)
{
	const uint64_t hash = test_linear_hash(stream, index);
	return (uint16_t)((((uint32_t)hash & 1u) << SIGN_SHIFT) |
			  ((HALF_FIELD_FIRST +
			    (uint32_t)(hash >> 1) % HALF_FIELDS)
			   << HALF_FIELD_SHIFT) |
			  ((uint32_t)(hash >> FRACTION_SHIFT) &
			   HALF_FRACTION_MASK));
}

static uint16_t bfloat16_of(uint64_t index)
{
	const uint64_t hash = test_linear_hash(WEIGHT_STREAM, index);
	return (uint16_t)((((uint32_t)hash & 1u) << SIGN_SHIFT) |
			  ((BFLOAT16_FIELD_FIRST +
			    (uint32_t)(hash >> 1) % BFLOAT16_FIELDS)
			   << BFLOAT16_FIELD_SHIFT) |
			  ((uint32_t)(hash >> FRACTION_SHIFT) &
			   BFLOAT16_FRACTION_MASK));
}

/* count FP16 values of a stream into a range of the work region, through a host buffer */
static bool halves_put(struct test_linear_card *card, struct linear_range range,
		       uint64_t stream)
{
	const uint64_t count = range.byte_count / sizeof(uint16_t);
	uint16_t *const values = malloc(range.byte_count);
	for (uint64_t index = 0; values != NULL && index < count; index++) {
		values[index] = stream == WEIGHT_STREAM ?
					bfloat16_of(index) :
					half_of(stream, index);
	}
	const bool is_put =
		values != NULL &&
		test_linear_card_put(card, range, 0, values, range.byte_count);
	free(values);
	return test_linear_expect(is_put, "the values are laid out");
}

static double seconds_now(void)
{
	struct timespec now;
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec +
	       (double)now.tv_nsec / (double)NANOSECONDS_PER_SECOND;
}

static int ascending(const void *first, const void *second)
{
	const double a = *(const double *)first, b = *(const double *)second;
	return (a > b) - (a < b);
}

int main(int argument_count, char **arguments)
{
	if (argument_count != ARGUMENTS) {
		(void)fprintf(
			stderr,
			"usage: ds41f_index_scan_time <card> <rows> <entries> <sessions> <ratio>\n");
		return EXIT_FAILURE;
	}
	const uint32_t card_index =
		(uint32_t)strtoul(arguments[CARD_ARGUMENT], NULL, 0);
	const uint32_t rows =
		(uint32_t)strtoul(arguments[ROWS_ARGUMENT], NULL, 0);
	const uint32_t entries =
		(uint32_t)strtoul(arguments[ENTRIES_ARGUMENT], NULL, 0);
	const uint32_t sessions =
		(uint32_t)strtoul(arguments[SESSIONS_ARGUMENT], NULL, 0);
	const uint32_t ratio =
		(uint32_t)strtoul(arguments[RATIO_ARGUMENT], NULL, 0);
	if (rows == 0 || rows > STEP_WIDE_MOST_ROWS || sessions == 0 ||
	    rows % sessions != 0 || ratio == 0 || entries == 0 ||
	    entries % DS41F_KEYS_PER_TILE != 0 ||
	    (uint64_t)entries * ratio > DS41F_CONTEXT_MOST ||
	    rows / sessions > entries * ratio) {
		(void)fprintf(
			stderr,
			"ds41f_index_scan_time: 1 to %u rows, whole runs of them a session, entries a "
			"multiple of %u, entries x ratio at most %u tokens and no fewer than a run\n",
			STEP_WIDE_MOST_ROWS, DS41F_KEYS_PER_TILE,
			DS41F_CONTEXT_MOST);
		return EXIT_FAILURE;
	}
	const uint32_t context = entries * ratio, run_rows = rows / sessions;
	const uint64_t score_bytes =
		(uint64_t)rows * entries * DS41F_INDEX_SCORE_BYTES;
	const uint64_t annex_bytes =
		rows <= DS41F_INDEX_SPLIT_DEEP_MAX_ROWS &&
				entries >= DS41F_INDEX_SPLIT_MIN_ENTRIES ?
			(uint64_t)rows * DS41F_INDEX_SPLIT_ROW_BYTES :
			0;
	const uint64_t needed =
		STEP_BLOCK_BYTES_VALUE + (uint64_t)rows * STEP_ROW_BYTES_VALUE +
		(uint64_t)sessions * entries * DS41F_KEY_BYTES +
		(uint64_t)rows * (DS41F_INDEX_QUERIES_ROW_BYTES +
				  DS41F_INDEX_WEIGHTS_ROW_BYTES +
				  DS41F_SELECTION_ROW_BYTES) +
		score_bytes + annex_bytes + WORK_SLACK_BYTES;
	const uint64_t capacity =
		(needed + BACKEND_STAGING_ALIGNMENT_BYTES - 1u) /
		BACKEND_STAGING_ALIGNMENT_BYTES *
		BACKEND_STAGING_ALIGNMENT_BYTES;
	static struct test_linear_card card;
	struct ds41f_index_scan_kernels kernels = { 0 };
	struct kernel_launch launches[DS41F_INDEX_SCAN_LAUNCH_COUNT];
	uint32_t launch_count = 0;
	if (!test_linear_card_open(&card, card_index, capacity, 0) ||
	    !test_linear_expect_status(
		    ds41f_index_scan_kernels_prepare(
			    &backend_cuda_value, card.card,
			    card.arithmetic_class, &kernels),
		    STATUS_OK, "the kernels of the index scan are prepared")) {
		test_linear_card_close(&card);
		return EXIT_FAILURE;
	}
	const struct linear_range step = test_linear_card_work(
		&card,
		STEP_BLOCK_BYTES_VALUE + (uint64_t)rows * STEP_ROW_BYTES_VALUE);
	const struct linear_range keys = test_linear_card_work(
		&card, (uint64_t)sessions * entries * DS41F_KEY_BYTES);
	const struct linear_range queries = test_linear_card_work(
		&card, (uint64_t)rows * DS41F_INDEX_QUERIES_ROW_BYTES);
	const struct linear_range weights = test_linear_card_work(
		&card, (uint64_t)rows * DS41F_INDEX_WEIGHTS_ROW_BYTES);
	struct linear_range scores =
		test_linear_card_work(&card, score_bytes + annex_bytes);
	scores.byte_count = score_bytes;
	const struct linear_range selection = test_linear_card_work(
		&card, (uint64_t)rows * DS41F_SELECTION_ROW_BYTES);
	const struct step_block block = { .sequence = 1,
					  .row_count = rows,
					  .flags = 0 };
	bool is_laid_out =
		test_linear_card_has_room(&card) &&
		test_linear_card_put(&card, step, 0, &block, sizeof(block));
	double flops = 0.0;
	for (uint32_t row = 0; row < rows; row++) {
		const struct step_row_record step_row = {
			.position =
				(int32_t)(context - run_rows + row % run_rows),
			.token_id = 0,
			.session_slot = row / run_rows,
			.flags = 0
		};
		const uint32_t extent =
			((uint32_t)step_row.position + 1u) / ratio;
		flops += FLOPS_PER_KEY *
			 (double)((extent + DS41F_KEYS_PER_TILE - 1u) /
				  DS41F_KEYS_PER_TILE * DS41F_KEYS_PER_TILE);
		is_laid_out =
			is_laid_out &&
			test_linear_card_put(
				&card, step,
				STEP_BLOCK_BYTES_VALUE +
					(uint64_t)row * STEP_ROW_BYTES_VALUE,
				&step_row, sizeof(step_row));
	}
	is_laid_out = is_laid_out && halves_put(&card, keys, KEY_STREAM) &&
		      halves_put(&card, queries, QUERY_STREAM) &&
		      halves_put(&card, weights, WEIGHT_STREAM);
	const struct ds41f_index_scan_description description = {
		.step = step,
		.keys = keys,
		.queries = queries,
		.weights = weights,
		.scores = scores,
		.selection = selection,
		.context_token_limit = context,
		.session_capacity = sessions,
		.ratio = ratio,
		.row_count = rows
	};
	const struct kernel_launch *const scan =
		&launches[DS41F_INDEX_SCAN_LAUNCH_SCAN];
	if (!is_laid_out ||
	    !test_linear_expect_status(
		    ds41f_index_scan_prepare(&description,
					     card.arena_byte_count, &kernels,
					     launches, &launch_count),
		    STATUS_OK, "the launches are prepared") ||
	    !test_linear_card_load(&card) ||
	    !test_linear_card_run(&card, scan, 1) ||
	    !test_linear_card_fetch(&card)) {
		test_linear_card_close(&card);
		return EXIT_FAILURE;
	}
	struct kernel_launch queued[LAUNCHES_PER_ROUND];
	double seconds[ROUNDS];
	for (uint32_t launch = 0; launch < LAUNCHES_PER_ROUND; launch++) {
		queued[launch] = *scan;
	}
	for (uint32_t round = 0; round < ROUNDS; round++) {
		const double start = seconds_now();
		if (!test_linear_expect_status(
			    backend_cuda_value.launch_run(card.card, queued,
							  LAUNCHES_PER_ROUND),
			    STATUS_OK, "the scans are queued") ||
		    !test_linear_expect_status(backend_cuda_value.launch_wait(
						       card.card,
						       WAIT_LIMIT_NANOSECONDS),
					       STATUS_OK, "the scans finish")) {
			test_linear_card_close(&card);
			return EXIT_FAILURE;
		}
		seconds[round] = (seconds_now() - start) / LAUNCHES_PER_ROUND;
	}
	qsort(seconds, ROUNDS, sizeof(seconds[0]), ascending);
	const double median = seconds[ROUNDS / 2u];
	(void)printf(
		"TIME card=%" PRIu32 " class=%" PRIu32 " rows=%" PRIu32
		" entries=%" PRIu32 " sessions=%" PRIu32 " ratio=%" PRIu32
		" median_ms=%.3f min_ms=%.3f tflops=%.1f digest=%016" PRIx64
		"\n",
		card_index, card.arithmetic_class, rows, entries, sessions,
		ratio, median * MILLISECONDS_PER_SECOND,
		seconds[0] * MILLISECONDS_PER_SECOND, flops / median / TERA,
		card.digest);
	test_linear_card_close(&card);
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
