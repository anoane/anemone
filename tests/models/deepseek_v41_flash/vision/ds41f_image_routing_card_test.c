/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Deferred card test: mixed text/image rows select independent VL bias and suppress image Engram gates; a slab's view
 * without a row gives no job.
 * Select exactly one approved physical card using CUDA_VISIBLE_DEVICES before running this executable.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "models/deepseek_v41_flash/vision/ds41f_image_routing.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "models/deepseek_v41_flash/moe/ds41f_router_reference.h"

#define TEST_ROWS 2u
#define IMAGE_ROW 1u
#define WORK_BYTES (2ull << 20u)
#define WEIGHT_BYTES 65536u
#define MATRIX_BYTES 2176u
#define TEST_SECONDS 120u
#define HIGH_BIAS 100.0f
#define BF16_ONE 0x3f80u
#define BF16_HALF 0x3f00u
#define TEST_JOBS (TEST_ROWS * DS41F_EXPERTS_PER_ROW)
#define TABLE_ENTRIES (DS41F_EXPERTS * DS41F_EXPERT_MATRICES)
#define STREAM_VALUES (DS41F_STREAMS * DS41F_HIDDEN)
#define ROW_VALUES DS41F_ENGRAM_ROWS_PROJECTION
#define VALUES_OF_RANKS_AT \
	((uint64_t)STREAM_VALUES * sizeof(uint16_t)) /* the first row's value */
#define GATE_ROWS 8u
#define LANES LINEAR_THREADS_PER_WARP

static void launch_fill(struct kernel_launch *launch, uint32_t kernel,
			uint32_t columns, uint32_t rows, uint32_t threads,
			const void *record, uint32_t bytes)
{
	*launch = (struct kernel_launch){ .kernel = kernel,
					  .grid = { columns, rows, 1 },
					  .block = { threads, 1, 1 },
					  .argument_byte_count = bytes };
	memcpy(launch->argument, record, bytes);
}

static bool router_run(struct test_linear_card *card,
		       const struct ds41f_image_routing_kernels *kernels)
{
	struct step_block block = { .sequence = 1, .row_count = TEST_ROWS };
	struct step_row_record rows[TEST_ROWS] = { { 0 } };
	rows[IMAGE_ROW].flags = STEP_ROW_IMAGE;
	const struct linear_range step =
		test_linear_card_work(card, sizeof(block) + sizeof(rows));
	const struct linear_range scores = test_linear_card_work(
		card, (uint64_t)TEST_ROWS * DS41F_ROUTER_ROW_BYTES);
	const struct linear_range bias =
		test_linear_card_work(card, DS41F_ROUTER_ROW_BYTES);
	const struct linear_range image_bias =
		test_linear_card_work(card, DS41F_ROUTER_ROW_BYTES);
	const struct linear_range offsets_range =
		test_linear_card_work(card, DS41F_EXPERT_OFFSETS_BYTES);
	const struct linear_range affinities = test_linear_card_work(
		card, (uint64_t)TEST_ROWS * DS41F_ROUTER_ROW_BYTES);
	const struct linear_range jobs = test_linear_card_work(
		card, (uint64_t)TEST_JOBS * EXPERT_JOB_BYTES);
	const struct linear_range picks = test_linear_card_work(
		card, (uint64_t)TEST_JOBS * ROUTER_PICK_BYTES);
	const struct linear_range weights =
		test_linear_card_weights(card, MATRIX_BYTES);
	float text_bias[DS41F_EXPERTS] = { 0 },
	      vision_bias[DS41F_EXPERTS] = { 0 };
	for (uint32_t index = 0; index < DS41F_EXPERTS_PER_ROW; index++) {
		text_bias[index] = HIGH_BIAS;
		vision_bias[DS41F_EXPERTS - DS41F_EXPERTS_PER_ROW + index] =
			HIGH_BIAS;
	}
	uint64_t offsets[TABLE_ENTRIES] = { 0 };
	for (uint32_t index = 0; index < TABLE_ENTRIES; index++) {
		offsets[index] = weights.byte_offset;
	}
	struct ds41f_image_router_arguments record = {
		.base = { .step_offset = step.byte_offset,
			  .scores_offset = scores.byte_offset,
			  .bias_offset = bias.byte_offset,
			  .expert_offsets_offset = offsets_range.byte_offset,
			  .affinities_offset = affinities.byte_offset,
			  .jobs_offset = jobs.byte_offset,
			  .weights_offset = weights.byte_offset,
			  .gate_up_last_offset = weights.byte_offset,
			  .down_last_offset = weights.byte_offset,
			  .row_count = TEST_ROWS },
		.vision_bias_offset = image_bias.byte_offset
	};
	struct kernel_launch launch;
	launch_fill(&launch, kernels->select, 1, 1, ROUTER_THREADS, &record,
		    sizeof(record));
	if (!test_linear_card_has_room(card) ||
	    !test_linear_card_put(card, step, 0, &block, sizeof(block)) ||
	    !test_linear_card_put(card, step, sizeof(block), rows,
				  sizeof(rows)) ||
	    !test_linear_card_put(card, bias, 0, text_bias,
				  sizeof(text_bias)) ||
	    !test_linear_card_put(card, image_bias, 0, vision_bias,
				  sizeof(vision_bias)) ||
	    !test_linear_card_put(card, offsets_range, 0, offsets,
				  sizeof(offsets)) ||
	    !test_linear_card_load(card) ||
	    !test_linear_card_run(card, &launch, 1) ||
	    !test_linear_card_fetch(card)) {
		return false;
	}
	float actual_affinities[TEST_ROWS][DS41F_EXPERTS] = { { 0 } };
	struct expert_job_record actual[TEST_JOBS], expected[TEST_JOBS];
	uint32_t expected_experts[TEST_ROWS][DS41F_EXPERTS_PER_ROW] = { { 0 } };
	float expected_weights[TEST_ROWS][DS41F_EXPERTS_PER_ROW] = { { 0 } };
	if (!test_linear_card_get(card, affinities, 0, actual_affinities,
				  sizeof(actual_affinities)) ||
	    !test_linear_card_get(card, jobs, 0, actual, sizeof(actual))) {
		return false;
	}
	for (uint32_t row = 0; row < TEST_ROWS; row++) {
		ds41f_test_router_select(
			actual_affinities[row],
			row == IMAGE_ROW ? vision_bias : text_bias, false,
			expected_experts[row], expected_weights[row]);
	}
	ds41f_test_router_jobs(
		(const uint32_t (*)[DS41F_EXPERTS_PER_ROW])expected_experts,
		(const float (*)[DS41F_EXPERTS_PER_ROW])expected_weights,
		TEST_ROWS, TEST_ROWS, offsets, expected);
	if (!test_linear_expect(
		    ds41f_test_router_jobs_differ(actual, expected,
						  TEST_JOBS) == 0,
		    "mixed image rows use the reference VL bias independently") ||
	    !test_linear_card_expect_untouched(card, step,
					       "step rows are read only") ||
	    !test_linear_card_expect_untouched(card, bias,
					       "text bias is read only") ||
	    !test_linear_card_expect_untouched(card, image_bias,
					       "image bias is read only")) {
		return false;
	}
	struct ds41f_image_router_wide_arguments wide = {
		.base = { .step_offset = step.byte_offset,
			  .scores_offset = scores.byte_offset,
			  .bias_offset = bias.byte_offset,
			  .affinities_offset = affinities.byte_offset,
			  .picks_offset = picks.byte_offset,
			  .row_count = TEST_ROWS },
		.vision_bias_offset = image_bias.byte_offset
	};
	launch_fill(&launch, kernels->wide_select, 1, 1, ROUTER_THREADS, &wide,
		    sizeof(wide));
	struct router_pick actual_picks[TEST_ROWS][DS41F_EXPERTS_PER_ROW];
	if (!test_linear_card_run(card, &launch, 1) ||
	    !test_linear_card_fetch(card) ||
	    !test_linear_card_get(card, picks, 0, actual_picks,
				  sizeof(actual_picks))) {
		return false;
	}
	bool valid = true;
	for (uint32_t row = 0; row < TEST_ROWS; row++) {
		for (uint32_t slot = 0; slot < DS41F_EXPERTS_PER_ROW; slot++) {
			valid = valid &&
				actual_picks[row][slot].expert ==
					expected_experts[row][slot] &&
				actual_picks[row][slot].route_weight ==
					expected_weights[row][slot];
		}
	}
	if (!test_linear_expect(
		    valid,
		    "wide image select keeps the thin select's experts and weights")) {
		return false;
	}
	/* a slab's view may hold no row (step_records.h) */
	block.row_count = 0;
	launch_fill(&launch, kernels->select, 1, 1, ROUTER_THREADS, &record,
		    sizeof(record));
	ds41f_test_router_jobs(
		(const uint32_t (*)[DS41F_EXPERTS_PER_ROW])expected_experts,
		(const float (*)[DS41F_EXPERTS_PER_ROW])expected_weights, 0,
		TEST_ROWS, offsets, expected);
	return test_linear_card_put(card, step, 0, &block, sizeof(block)) &&
	       test_linear_card_load(card) &&
	       test_linear_card_run(card, &launch, 1) &&
	       test_linear_card_fetch(card) &&
	       test_linear_card_get(card, jobs, 0, actual, sizeof(actual)) &&
	       test_linear_expect(ds41f_test_router_jobs_differ(
					  actual, expected, TEST_JOBS) == 0,
				  "a view without a row gives no job");
}

/* The text row took half its value in every stream, the image row nothing */
static bool engram_rows_hold(struct test_linear_card *card,
			     struct linear_range streams, const char *what)
{
	static uint16_t output[TEST_ROWS][STREAM_VALUES];
	bool valid =
		test_linear_card_get(card, streams, 0, output, sizeof(output));
	for (uint32_t index = 0; index < STREAM_VALUES; index++)
		valid = valid && output[0][index] == BF16_HALF &&
			output[IMAGE_ROW][index] == 0;
	return test_linear_expect(valid, what);
}

/* rank: the gate as four ranks make it (--tp_engram_split), all four here */
static bool engram_run(struct test_linear_card *card,
		       const struct ds41f_image_routing_kernels *kernels,
		       const struct ds41f_engram_rows_kernels *rows_kernels,
		       bool rank)
{
	test_linear_card_clear(card);
	struct step_block block = { .sequence = 1, .row_count = TEST_ROWS };
	struct step_row_record rows[TEST_ROWS] = { { 0 } };
	rows[IMAGE_ROW].flags = STEP_ROW_IMAGE;
	const struct linear_range step =
		test_linear_card_work(card, sizeof(block) + sizeof(rows));
	const struct linear_range projection = test_linear_card_work(
		card, (uint64_t)TEST_ROWS * ROW_VALUES * sizeof(uint16_t));
	const struct linear_range query = test_linear_card_work(
		card, (uint64_t)STREAM_VALUES * sizeof(uint16_t));
	const struct linear_range key = test_linear_card_work(
		card, (uint64_t)STREAM_VALUES * sizeof(uint16_t));
	const struct linear_range streams = test_linear_card_work(
		card, (uint64_t)TEST_ROWS * (uint64_t)STREAM_VALUES *
			      sizeof(uint16_t));
	const struct linear_range gates = test_linear_card_work(
		card, (uint64_t)DS41F_STREAMS * GATE_ROWS * sizeof(float));
	static uint16_t projection_values[TEST_ROWS][ROW_VALUES],
		weight_values[STREAM_VALUES];
	memset(projection_values, 0, sizeof(projection_values));
	for (uint32_t index = 0; index < STREAM_VALUES; index++) {
		weight_values[index] = BF16_ONE;
	}
	for (uint32_t row = 0; row < TEST_ROWS; row++) {
		/* the image row's keys too: they lie where a rank's value of it does */
		for (uint32_t index = row == IMAGE_ROW ? 0 : STREAM_VALUES;
		     index < ROW_VALUES; index++) {
			projection_values[row][index] = BF16_ONE;
		}
	}
	const struct ds41f_image_engram_arguments record = {
		.base = { .projection_offset = projection.byte_offset,
			  .query_weight_offset = query.byte_offset,
			  .key_weight_offset = key.byte_offset,
			  .streams_offset = streams.byte_offset },
		.step_offset = step.byte_offset
	};
	const struct ds41f_engram_add_arguments add = {
		.gates_offset = gates.byte_offset,
		.addend_offset = projection.byte_offset + VALUES_OF_RANKS_AT,
		.streams_offset = streams.byte_offset,
		.gate_rows = GATE_ROWS
	};
	struct kernel_launch launches[DS41F_STREAMS + 1u];
	launch_fill(&launches[0], kernels->engram_gate, DS41F_STREAMS,
		    TEST_ROWS, DS41F_ENGRAM_ROWS_GATE_THREADS, &record,
		    sizeof(record));
	for (uint32_t stream = 0; rank && stream < DS41F_STREAMS; stream++) {
		const struct ds41f_image_engram_own_arguments own = {
			.base = { .key_offset = projection.byte_offset,
				  .query_weight_offset = query.byte_offset,
				  .key_weight_offset = key.byte_offset,
				  .streams_offset = streams.byte_offset,
				  .gates_offset = gates.byte_offset,
				  .stream = stream,
				  .gate_rows = GATE_ROWS },
			.step_offset = step.byte_offset
		};
		launch_fill(&launches[stream], kernels->engram_own_gate, 1,
			    TEST_ROWS, DS41F_ENGRAM_ROWS_GATE_THREADS, &own,
			    sizeof(own));
	}
	launch_fill(&launches[DS41F_STREAMS], rows_kernels->add, DS41F_STREAMS,
		    TEST_ROWS, DS41F_ENGRAM_ROWS_GATE_THREADS, &add,
		    sizeof(add));
	if (!test_linear_card_has_room(card) ||
	    !test_linear_card_put(card, step, 0, &block, sizeof(block)) ||
	    !test_linear_card_put(card, step, sizeof(block), rows,
				  sizeof(rows)) ||
	    !test_linear_card_put(card, projection, 0, projection_values,
				  sizeof(projection_values)) ||
	    !test_linear_card_put(card, query, 0, weight_values,
				  sizeof(weight_values)) ||
	    !test_linear_card_put(card, key, 0, weight_values,
				  sizeof(weight_values)) ||
	    !test_linear_card_load(card) ||
	    !test_linear_card_run(card, launches,
				  rank ? DS41F_STREAMS + 1u : 1u) ||
	    !test_linear_card_fetch(card))
		return false;
	return engram_rows_hold(
		card, streams,
		rank ? "the ranks' gates leave image Engram rows unchanged and give text rows their gate" :
		       "image Engram rows remain unchanged while text rows receive their gate");
}

int main(void)
{
	(void)alarm(TEST_SECONDS);
	uint32_t count = 0;
	struct card_description_record description = { 0 };
	if (!test_linear_expect_status(backend_cuda_value.card_count(&count),
				       STATUS_OK, "count cards") ||
	    !test_linear_expect(count == 1u,
				"exactly one approved card must be visible") ||
	    !test_linear_expect_status(
		    backend_cuda_value.card_describe(0, &description),
		    STATUS_OK, "describe selected card") ||
	    !test_linear_expect(strstr(description.name, "170HX") != NULL ||
					strstr(description.name,
					       "RTX PRO 6000") != NULL,
				"selected card has an approved device name")) {
		return EXIT_FAILURE;
	}
	static struct test_linear_card card;
	struct ds41f_image_routing_kernels kernels = { 0 };
	struct ds41f_engram_rows_kernels rows_kernels = { 0 };
	bool valid =
		test_linear_card_open(&card, 0, WORK_BYTES, WEIGHT_BYTES) &&
		test_linear_expect_status(
			ds41f_image_routing_kernels_prepare(
				&backend_cuda_value, card.card, &kernels),
			STATUS_OK, "prepare image routing kernels") &&
		test_linear_expect_status(
			ds41f_image_engram_split_kernel_prepare(
				&backend_cuda_value, card.card, &kernels),
			STATUS_OK, "prepare a rank's image gate") &&
		test_linear_expect_status(
			ds41f_engram_split_kernels_prepare(
				&backend_cuda_value, card.card, &rows_kernels),
			STATUS_OK, "prepare a rank's gate and the add");
	valid = valid && router_run(&card, &kernels) &&
		engram_run(&card, &kernels, &rows_kernels, false) &&
		engram_run(&card, &kernels, &rows_kernels, true);
	test_linear_card_close(&card);
	return valid && test_linear_failures() == 0 ? EXIT_SUCCESS :
						      EXIT_FAILURE;
}
