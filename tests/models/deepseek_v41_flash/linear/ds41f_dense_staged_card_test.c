/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_dense_staged_card_test.c: the staged wide dense form (--dense_staged, dense_linear_records.h) against the wide
 * form the card's class takes without it, on one card: every output byte the same, and times (TIME lines: microseconds
 * a launch of each form as a graph, sampled in turn on the card's clock, card_timing.h). The model's wide dense
 * products at their shapes: the compressor's wkv and wgate (512 outputs, 5,120 inputs, float32 out), the indexer's
 * weights (32 outputs), the keys (128 outputs of 512 inputs, fewer than the slices of a set's warps, bfloat16 out) and
 * the routers (384 outputs), at the least 64 rows, 67 (a last group of 3), 256, a tail's 448, 1,024 and 2,048. Random
 * bfloat16 rows and weights (linear_card_fixture.h's plain values). A form's width is the most outputs a block: a
 * product takes the widest whose blocks its outputs fill. Behind the widths the routers of whole groups of 8 rows once
 * more by their own form (DS41F_KERNEL_DENSE_ROUTER), at a rank's shares (128, 256 rows) and whole. It needs the cards
 * free (gpu_run).
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/bf16_linear/dense_linear.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "engine/library/bf16_linear/dense_linear_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "support/card_timing.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"

#define WORK_CAPACITY (192ull << 20)
#define WEIGHTS_CAPACITY (32ull << 20)
#define MOST_ROWS 2048u
#define MOST_INPUTS 5120u
#define MOST_OUTPUTS 512u
#define BFLOAT16_BYTES 2u
#define FLOAT_BYTES 4u
#define WEIGHT_STREAM 0x51u
#define ROW_STREAM 0x77u
#define FLOAT_MANTISSA_BITS 23u
#define FLOAT_WEIGHT_EXPONENT 0x3C000000u /* a float32 weight of magnitude 2^-7 to 2^-6, either sign */
#define FLOAT_SIGN 0x80000000u
#define WARM_RUNS 3u
#define TIME_SAMPLES 11u
#define FIRST_STREAM 17u /* the cases' streams from here on */
#define SIGN_SHIFT 32 /* the hash bit that signs a value */
enum { WIDE_FORM, STAGED_FORM, FORMS };

struct dense_case {
    const char *name;
    uint32_t outputs, inputs, rows, weight_type, output_type;
};
static const struct dense_case cases[] = {
	{ "compressor", 512, 5120, 64, DENSE_BFLOAT16, DENSE_FLOAT32 },
	{ "compressor", 512, 5120, 448, DENSE_BFLOAT16, DENSE_FLOAT32 },
	{ "compressor", 512, 5120, 1024, DENSE_BFLOAT16, DENSE_FLOAT32 },
	{ "compressor", 512, 5120, 2048, DENSE_BFLOAT16, DENSE_FLOAT32 },
	{ "index_weights", 32, 5120, 1024, DENSE_BFLOAT16, DENSE_BFLOAT16 },
	{ "keys", 128, 512, 64, DENSE_BFLOAT16, DENSE_BFLOAT16 },
	{ "keys", 128, 512, 1024, DENSE_BFLOAT16, DENSE_BFLOAT16 },
	{ "router", 384, 5120, 67, DENSE_BFLOAT16, DENSE_FLOAT32 },
	{ "router", 384, 5120, 128, DENSE_BFLOAT16, DENSE_FLOAT32 },
	{ "router", 384, 5120, 256, DENSE_BFLOAT16, DENSE_FLOAT32 },
	{ "router", 384, 5120, 448, DENSE_BFLOAT16, DENSE_FLOAT32 },
	{ "router", 384, 5120, 1024, DENSE_BFLOAT16, DENSE_FLOAT32 },
	{ "router", 384, 5120, 2048, DENSE_BFLOAT16, DENSE_FLOAT32 },
};

static bool case_run(struct test_linear_card *card,
		     const struct dense_linear_kernels kernels[FORMS],
		     const struct dense_case *dense, uint64_t stream,
		     uint32_t staged_outputs, uint32_t fixed_kernel)
{
	const bool mix = dense->weight_type == DENSE_FLOAT32;
	const bool is_router = !mix && fixed_kernel != BACKEND_NO_KERNEL;
	if (is_router && (dense->outputs != DS41F_EXPERTS ||
			  dense->rows % LINEAR_MAXIMUM_ROWS != 0))
		return true;
	test_linear_context(
		"%s, %u outputs, %u inputs, %u rows, at most %u outputs a block",
		dense->name, dense->outputs, dense->inputs, dense->rows,
		staged_outputs);
	test_linear_card_clear(card);
	const uint64_t weight_bytes = (uint64_t)dense->outputs * dense->inputs *
				      (dense->weight_type == DENSE_FLOAT32 ?
					       FLOAT_BYTES :
					       BFLOAT16_BYTES);
	const uint64_t row_bytes =
		(uint64_t)dense->rows * dense->inputs * BFLOAT16_BYTES;
	const uint64_t output_bytes = (uint64_t)dense->rows * dense->outputs *
				      (dense->output_type == DENSE_FLOAT32 ?
					       FLOAT_BYTES :
					       BFLOAT16_BYTES);
	const struct linear_range weights =
		test_linear_card_weights(card, weight_bytes);
	unsigned char *const stored = test_linear_card_writable(card, weights);
	if (stored == NULL)
		return test_linear_expect(false, "room for the weights");
	if (dense->weight_type == DENSE_FLOAT32) {
		for (uint64_t index = 0; index < weight_bytes / FLOAT_BYTES;
		     index++) {
			const uint64_t hash =
				test_linear_hash(stream ^ WEIGHT_STREAM, index);
			const uint32_t bits =
				FLOAT_WEIGHT_EXPONENT |
				(uint32_t)(hash &
					   ((1u << FLOAT_MANTISSA_BITS) - 1u)) |
				((hash >> SIGN_SHIFT) & 1u ? FLOAT_SIGN : 0u);
			memcpy(stored + index * FLOAT_BYTES, &bits,
			       FLOAT_BYTES);
		}
	} else {
		static uint16_t weight_row[MOST_INPUTS];
		for (uint32_t output = 0; output < dense->outputs; output++) {
			test_linear_values(weight_row, dense->inputs,
					   (stream ^ WEIGHT_STREAM) *
							   MOST_OUTPUTS +
						   output,
					   TEST_LINEAR_VALUES_PLAIN);
			memcpy(stored + (uint64_t)output * dense->inputs *
						BFLOAT16_BYTES,
			       weight_row,
			       (size_t)dense->inputs * BFLOAT16_BYTES);
		}
	}
	static uint16_t rows[DS41F_PROMPT_ROWS * DS41F_HIDDEN * DS41F_STREAMS];
	for (uint32_t row = 0; row < dense->rows; row++)
		test_linear_values(rows + (size_t)row * dense->inputs,
				   dense->inputs,
				   (stream ^ ROW_STREAM) * MOST_ROWS + row,
				   TEST_LINEAR_VALUES_PLAIN);
	const struct linear_range values =
		test_linear_card_work(card, row_bytes);
	struct linear_range outputs[FORMS];
	for (uint32_t form = 0; form < FORMS; form++)
		outputs[form] = test_linear_card_work(card, output_bytes);
	bool passed = test_linear_card_has_room(card) &&
		      test_linear_card_put(card, values, 0, rows, row_bytes) &&
		      test_linear_card_load(card);
	struct kernel_launch launches[FORMS];
	for (uint32_t form = 0; form < FORMS && passed; form++) {
		const struct dense_linear_description description = {
			.weights = weights,
			.rows = values,
			.output = outputs[form],
			.step = { 0, 0 },
			.output_size = dense->outputs,
			.input_size = dense->inputs,
			.row_count = dense->rows,
			.weight_type = dense->weight_type,
			.output_type = dense->output_type,
			.flags = mix ? DENSE_ROW_SCALE : 0u,
			.output_scale = 1.0f,
			.epsilon = mix ? DS41F_NORM_EPSILON : 0.0f,
			.cone_layer = 0
		};
		passed = test_linear_expect_status(
			dense_linear_prepare(&description,
					     card->arena_byte_count,
					     &kernels[form], &launches[form]),
			STATUS_OK, "the product prepares");
		if (passed && fixed_kernel != BACKEND_NO_KERNEL &&
		    form == STAGED_FORM) {
			launches[form].kernel = fixed_kernel;
			launches[form].grid[0] =
				dense->outputs / staged_outputs;
			if (mix)
				launches[form].grid[1] =
					dense->rows / DS41F_MIX_BLOCK_ROWS;
		}
		passed = passed &&
			 test_linear_card_run(card, &launches[form], 1);
	}
	uint32_t taken = staged_outputs;
	while (dense->outputs % taken != 0)
		taken >>= 1u;
	passed =
		passed &&
		test_linear_expect(
			launches[STAGED_FORM].grid[0] ==
					dense->outputs / taken &&
				launches[STAGED_FORM].block[0] ==
					(mix ? DENSE_THREADS_VALUE :
					       DENSE_STAGED_THREADS_VALUE),
			"the widest staged form whose blocks the outputs fill takes the product") &&
		test_linear_card_fetch(card) &&
		test_linear_card_expect_same(
			card, outputs[WIDE_FORM], 0, outputs[STAGED_FORM], 0,
			output_bytes,
			"every output byte of the staged form is the wide form's");
	uint32_t graphs[FORMS];
	for (uint32_t form = 0; form < FORMS && passed; form++)
		passed = test_linear_expect_status(
			backend_cuda_value.graph_capture(
				card->card, &launches[form], 1, &graphs[form]),
			STATUS_OK, "a launch is captured as a graph");
	static double samples[TEST_CARD_TIMING_FORMS * TIME_SAMPLES],
		savings[TIME_SAMPLES];
	const struct test_card_timing_form timed[TEST_CARD_TIMING_FORMS] = {
		{ &graphs[WIDE_FORM], 1 }, { &graphs[STAGED_FORM], 1 }
	};
	if (passed && test_card_timing_pair(card->card, timed, WARM_RUNS, 1,
					    TIME_SAMPLES, samples, savings)) {
		(void)printf(
			"TIME %s block_outputs=%u outputs=%u inputs=%u rows=%u",
			dense->name, staged_outputs, dense->outputs,
			dense->inputs, dense->rows);
		test_card_timing_print(samples, TIME_SAMPLES, 1.0, "wide");
		test_card_timing_print(samples + TIME_SAMPLES, TIME_SAMPLES,
				       1.0, "staged");
		test_card_timing_print(savings, TIME_SAMPLES, 1.0,
				       "staged_saving");
		(void)printf("\n");
	}
	return passed;
}

int main(void)
{
    struct test_linear_card card;
    if (!test_linear_card_open(&card, 0, WORK_CAPACITY, WEIGHTS_CAPACITY))
        return EXIT_FAILURE;
    struct dense_linear_kernels kernels[FORMS];
    bool ready = true;
    for (uint32_t form = 0; form < FORMS && ready; form++)
	    ready = test_linear_expect_status(
			    dense_linear_kernels_prepare(
				    &backend_cuda_value, card.card,
				    DS41F_MODULE_DENSE_LINEAR, &kernels[form]),
			    STATUS_OK, "the dense kernels prepare") &&
		    test_linear_expect_status(
			    dense_linear_wide_kernels_prepare(
				    &backend_cuda_value, card.card,
				    DS41F_MODULE_DENSE_LINEAR,
				    ARITHMETIC_CLASS_SM_80, &kernels[form]),
			    STATUS_OK, "the wide dense kernels prepare");
    static const uint32_t block_outputs[] = { 8, 16, 32, 64 };
    const uint32_t widths = sizeof(block_outputs) / sizeof(block_outputs[0]);
    uint32_t router_kernel = BACKEND_NO_KERNEL;
    for (uint32_t form = 0; ready && form <= widths; form++) {
	    const bool is_router = form == widths;
	    const uint32_t outputs = is_router ? DS41F_DENSE_ROUTER_OUTPUTS :
						 block_outputs[form];
	    ready = is_router ?
			    test_linear_expect_status(
				    backend_cuda_value.kernel_prepare(
					    card.card,
					    DS41F_MODULE_DENSE_LINEAR,
					    DS41F_KERNEL_DENSE_ROUTER,
					    DENSE_ARGUMENT_BYTES,
					    &router_kernel),
				    STATUS_OK, "the router's form prepares") :
			    test_linear_expect_status(
				    dense_linear_staged_kernels_prepare(
					    &backend_cuda_value, card.card,
					    DS41F_MODULE_DENSE_LINEAR, outputs,
					    &kernels[STAGED_FORM]),
				    STATUS_OK, "the staged forms prepare");
	    for (uint32_t index = 0;
		 ready && index < sizeof(cases) / sizeof(cases[0]); index++)
		    (void)case_run(&card, kernels, &cases[index],
				   FIRST_STREAM + index, outputs,
				   router_kernel);
    }
    if (ready && card.arithmetic_class == ARITHMETIC_CLASS_SM_80) {
	    const struct dense_case mix = { "mix",
					    DS41F_MIXES,
					    DS41F_STREAMS * DS41F_HIDDEN,
					    DS41F_PROMPT_ROWS,
					    DENSE_FLOAT32,
					    DENSE_FLOAT32 };
	    uint32_t kernel;
	    if (test_linear_expect_status(
			backend_cuda_value.kernel_prepare(
				card.card, DS41F_MODULE_DENSE_LINEAR,
				DS41F_KERNEL_DENSE_MIX, DENSE_ARGUMENT_BYTES,
				&kernel),
			STATUS_OK, "the site's mix prepares"))
		    (void)case_run(&card, kernels, &mix, FIRST_STREAM,
				   DS41F_MIX_BLOCK_OUTPUTS, kernel);
    }
    test_linear_card_close(&card);
    (void)printf("ds41f_dense_staged_card_test: %d failures\n",
		 test_linear_failures());
    return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
