/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_tcp_forms_card_test.c: the prefill tensor-core MoE's hybrid 640-column gate/up form (h640,
 * exl3_tcp_prepare_hybrid: two 256-column blocks of two tiles a warp, then 128 columns of one) against the i640
 * form (exl3_tcp_prepare_base: five 128-column blocks of one tile a warp) on one card, bit for bit, and times;
 * and the default call with the halves' route (half_rows: split_overlap mode 7's, the down operands, down GEMM and
 * combine a half each) against the base call, bit for bit, and its time against the default call's.
 * Synthetic EXL3 experts of 640 columns (EXPERT_SETS distinct sets of random mul1 trellis words and scales of both
 * signs, expert e taking set e % EXPERT_SETS, so a call streams most of its weights from memory, not from L2), each row
 * six distinct experts of the 384 with weights. A case runs both forms' whole call (route, operands, gate/up GEMMs,
 * down, combine) on the same rows and picks: every output row of the hybrid call must equal the base call's. Then each
 * form's call as one graph, the two sampled in turn on the card's clock (card_timing.h): microseconds a call. Rows
 * 512 and 1,024 (gate and up in one launch), 2,048 (gate, then up); K3, K2 at 1,024, K2.5 at 1,024 and 2,048 (the
 * prefill tensor-core MoE takes no K4); then the A4NX codebook's entries (exl3_storage.h: the same random words read
 * as A4NX states) at K2 and K2.5 (1,024 and 2,048 rows) and K3 (1,024), bit for bit across the forms, and timed. It
 * needs the cards free (gpu_run).
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/exl3/exl3_records.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/formats/exl3/exl3_format.h"
#include "engine/library/exl3/exl3_tc.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/moe/ds41f_router_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "support/card_timing.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "support/byte_identity.h"

/* the model's EXL3 tensor-core MoE modules (ds41f_exl3_tc_geometry.h) */
static const struct exl3_moe_geometry exl3_moe_geometry =
	DS41F_EXL3_MOE_GEOMETRY;

#define HIDDEN DS41F_EXL3_TC_HIDDEN
#define EXPERTS DS41F_EXL3_TCP_EXPERTS
#define PAIRS DS41F_EXL3_TC_PAIRS_PER_ROW
#define WIDTH DS41F_EXL3_TC_MIXED_WIDTH /* the 640-column rank's intermediate */
#define EXPERT_SETS 96u
#define ACTIVATION_LIMIT 10.0f
#define WORK_CAPACITY (768ull << 20)
#define WEIGHTS_CAPACITY (384ull << 20)
#define HALF_ONE 0x3C00u
#define HALF_SIGN 0x8000u
#define HALF_MANTISSA_MASK 0x03FFu
#define HALF_BYTES 2u
#define FLOAT_BYTES 4u
#define WEIGHT_BASE 0.05f
#define WEIGHT_STEPS 1000u
#define WEIGHT_SCALE 2500.0f
#define SCALE_STREAM 0x5u
#define WEIGHT_STREAM 0x9u
#define STREAM_STRIDE 131u
#define ROW_STREAM_STRIDE 977u
#define DRAW_STRIDE 1000u
#define FORMS 4u /* the base i640 call, the hybrid h640 call, the default call with the halves' route, the default
		    call with the two-blocks GEMMs */
#define HALVES_FORM 2u
#define TWO_BLOCKS_FORM 3u
#define WARM_RUNS 3u
#define TIME_SAMPLES 9u
#define SIGN_SHIFT 16 /* the hash bit that signs a scale */
#define DOWN_MATRIX \
	2u /* an expert's down matrix, after gate and up: its place and its stream */
#define HALVES 2u
#define TIMED_PAIR 2u /* a timing pair's two forms */
#define FIRST_STREAM 41u

struct test_case {
	uint32_t rows, bits; /* bits: the stored width (exl3_records.h) */
	uint32_t codebook; /* enum exl3_codebook */
};
static const struct test_case cases[] = {
	{ 512, EXL3_K3, EXL3_CODEBOOK_MUL1 },
	{ 1024, EXL3_K3, EXL3_CODEBOOK_MUL1 },
	{ 2048, EXL3_K3, EXL3_CODEBOOK_MUL1 },
	{ 1024, EXL3_K2, EXL3_CODEBOOK_MUL1 },
	{ 1024, EXL3_K2_5, EXL3_CODEBOOK_MUL1 },
	{ 2048, EXL3_K2_5, EXL3_CODEBOOK_MUL1 },
	{ 1024, EXL3_K2, EXL3_CODEBOOK_A4NX },
	{ 2048, EXL3_K2, EXL3_CODEBOOK_A4NX },
	{ 1024, EXL3_K2_5, EXL3_CODEBOOK_A4NX },
	{ 2048, EXL3_K2_5, EXL3_CODEBOOK_A4NX },
	{ 1024, EXL3_K3, EXL3_CODEBOOK_A4NX }
};

static uint64_t matrix_bytes(uint64_t input, uint64_t output, uint32_t bits)
{
	return exl3_code_bytes(input, output, exl3_bits_x2(bits)) +
	       (input + output) * HALF_BYTES;
}

/* random trellis words; suh and svh FP16 of magnitude 1 to 2 and either sign */
static void matrix_fill(unsigned char *stored, uint64_t input, uint64_t output, uint32_t bits, uint64_t stream)
{
	const uint64_t trellis =
		exl3_code_bytes(input, output, exl3_bits_x2(bits));
	for (uint64_t word = 0; word < trellis / HALF_BYTES; word++) {
		const uint16_t value = (uint16_t)test_linear_hash(stream, word);
		memcpy(stored + HALF_BYTES * word, &value, HALF_BYTES);
	}
	for (uint64_t value = 0; value < input + output; value++) {
		const uint64_t hash = test_linear_hash(stream ^ SCALE_STREAM, value);
		const uint16_t half =
			(uint16_t)(HALF_ONE | (hash & HALF_MANTISSA_MASK) |
				   ((hash >> SIGN_SHIFT) & 1u ? HALF_SIGN :
								0u));
		memcpy(stored + trellis + HALF_BYTES * value, &half, HALF_BYTES);
	}
}

/* each row's six distinct experts (ascending) and their weights */
static void picks_fill(struct router_pick *picks, uint32_t rows,
		       uint64_t stream)
{
	for (uint32_t row = 0; row < rows; row++) {
		uint32_t count = 0;
		for (uint64_t draw = 0; count < PAIRS; draw++) {
			const uint32_t expert =
				(uint32_t)(test_linear_hash(stream, (uint64_t)(row * DRAW_STRIDE) + draw) % EXPERTS);
			bool taken = false;
			for (uint32_t slot = 0; slot < count; slot++)
				taken = taken || picks[row * PAIRS + slot].expert == expert;
			if (!taken)
				picks[row * PAIRS + count++].expert = expert;
		}
		for (uint32_t first = 0; first < PAIRS; first++)
			for (uint32_t second = first + 1u; second < PAIRS; second++)
				if (picks[row * PAIRS + second].expert < picks[row * PAIRS + first].expert) {
					const uint32_t swap = picks[row * PAIRS + first].expert;
					picks[row * PAIRS + first].expert = picks[row * PAIRS + second].expert;
					picks[row * PAIRS + second].expert = swap;
				}
		for (uint32_t slot = 0; slot < PAIRS; slot++)
			picks[row * PAIRS + slot].route_weight =
				WEIGHT_BASE +
				(float)(test_linear_hash(stream ^ WEIGHT_STREAM, row * PAIRS + slot) % WEIGHT_STEPS) /
					WEIGHT_SCALE;
	}
}

static bool case_run(struct test_linear_card *card, const struct test_case *test, uint64_t stream)
{
	test_linear_context("rows %u, stored width %u, codebook %u", test->rows,
			    test->bits, test->codebook);
	test_linear_card_clear(card);
	const uint64_t gate_up = matrix_bytes(HIDDEN, WIDTH, test->bits);
	const uint64_t expert =
		DOWN_MATRIX * gate_up + matrix_bytes(WIDTH, HIDDEN, test->bits);
	static uint64_t offsets[EXPERTS][DS41F_EXPERT_MATRICES];
	uint64_t sets[EXPERT_SETS];
	for (uint32_t set = 0; set < EXPERT_SETS; set++) {
		const struct linear_range range =
			test_linear_card_weights(card, expert);
		unsigned char *const stored = test_linear_card_writable(card, range);
		if (stored == NULL)
			return test_linear_expect(false, "room for the experts");
		sets[set] = range.byte_offset;
		const uint64_t base =
			stream * STREAM_STRIDE + (uint64_t)(set * DS41F_EXPERT_MATRICES);
		matrix_fill(stored, HIDDEN, WIDTH, test->bits, base);
		matrix_fill(stored + gate_up, HIDDEN, WIDTH, test->bits, base + 1u);
		matrix_fill(stored + DOWN_MATRIX * gate_up, WIDTH, HIDDEN,
			    test->bits, base + DOWN_MATRIX);
	}
	for (uint32_t index = 0; index < EXPERTS; index++) {
		offsets[index][0] = sets[index % EXPERT_SETS];
		offsets[index][1] = sets[index % EXPERT_SETS] + gate_up;
		offsets[index][DOWN_MATRIX] =
			sets[index % EXPERT_SETS] + DOWN_MATRIX * gate_up;
	}
	const uint32_t pairs = test->rows * PAIRS;
	struct router_pick *const picks = malloc(sizeof(*picks) * pairs);
	uint16_t *const rows = malloc((size_t)test->rows * HIDDEN * HALF_BYTES);
	float *const outputs = malloc((size_t)test->rows * HIDDEN * FLOAT_BYTES * FORMS);
	if (picks == NULL || rows == NULL || outputs == NULL) {
		free(picks);
		free(rows);
		free(outputs);
		return test_linear_expect(false, "host memory");
	}
	bool passed = true;
	picks_fill(picks, test->rows, stream);
	for (uint32_t row = 0; row < test->rows; row++)
		test_linear_values(rows + (size_t)row * HIDDEN, HIDDEN,
				   stream * ROW_STREAM_STRIDE + row,
				   TEST_LINEAR_VALUES_PLAIN);
	const struct linear_range pick_range =
		test_linear_card_work(card, sizeof(*picks) * pairs);
	const struct linear_range offset_range =
		test_linear_card_work(card, sizeof(offsets));
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)test->rows * HIDDEN * HALF_BYTES);
	const struct linear_range workspace = test_linear_card_work(
		card, exl3_tcp_workspace_bytes(test->rows, WIDTH, HIDDEN,
					       DS41F_EXL3_TC_PAIRS_PER_ROW,
					       DS41F_EXL3_TCP_ROUTE_EXPERTS));
	struct linear_range output_ranges[FORMS];
	for (uint32_t form = 0; form < FORMS; form++)
		output_ranges[form] = test_linear_card_work(card, (uint64_t)test->rows * HIDDEN * FLOAT_BYTES);
	passed = passed && test_linear_card_has_room(card) &&
		 test_linear_card_put(card, hidden, 0, rows, (uint64_t)test->rows * HIDDEN * HALF_BYTES) &&
		 test_linear_card_put(card, offset_range, 0, offsets, sizeof(offsets)) &&
		 test_linear_card_put(card, pick_range, 0, picks, sizeof(*picks) * pairs) &&
		 test_linear_card_load(card);
	struct kernel_launch launches[FORMS][EXL3_TCP_MOST_LAUNCHES];
	uint32_t counts[FORMS] = { 0 };
	for (uint32_t form = 0; form < FORMS && passed; form++) {
		const struct exl3_tcp_record tcp = {
			.picks_offset = pick_range.byte_offset,
			.expert_offsets_offset = offset_range.byte_offset,
			.hidden_offset = hidden.byte_offset,
			.workspace_offset = workspace.byte_offset,
			.output_offset = output_ranges[form].byte_offset,
			.row_count = test->rows,
			.intermediate = WIDTH,
			.bits_x2 = exl3_bits_x2(test->bits),
			.activation_limit = ACTIVATION_LIMIT,
			.rotation = 0,
			.half_rows = form == HALVES_FORM ? test->rows / HALVES :
							   0u,
			.two_blocks = form == TWO_BLOCKS_FORM ? 1u : 0u
		};
		const struct exl3_tc_entries entries = { test->codebook,
							 EXL3_TC_FORM_F16,
							 0,
							 EXL3_TC_FRAGMENT_ORDER,
							 0,
							 0,
							 0,
							 0,
							 0,
							 0u };
		passed = test_linear_expect_status(
				 exl3_tcp_prepare_entries(
					 &tcp, entries,
					 form == 0 ? EXL3_TCP_BASE_FORM :
					 form == 1 ? EXL3_TCP_HYBRID_FORM :
						     EXL3_TCP_DEFAULT_FORM,
					 &exl3_moe_geometry,
					 card->arena_byte_count,
					 &backend_cuda_value, card->card,
					 launches[form], &counts[form]),
				 STATUS_OK,
				 "the prefill tensor-core MoE prepares") &&
			 test_linear_card_run(card, launches[form],
					      counts[form]);
	}
	passed = passed && test_linear_card_fetch(card);
	for (uint32_t form = 0; form < FORMS && passed; form++)
		passed = test_linear_card_get(card, output_ranges[form], 0,
					      outputs + (size_t)form * test->rows * HIDDEN,
					      (uint64_t)test->rows * HIDDEN * FLOAT_BYTES);
	for (uint32_t form = 1; form < FORMS && passed; form++) {
		uint32_t differing_rows = 0, first_differing = UINT32_MAX;
		for (uint32_t row = 0; row < test->rows; row++) {
			const float *const base = outputs + (size_t)row * HIDDEN;
			const float *const other = outputs + ((size_t)form * test->rows + row) * HIDDEN;
			if (!bytes_identical(base, other, (size_t)(HIDDEN * FLOAT_BYTES))) {
				differing_rows++;
				first_differing = first_differing == UINT32_MAX ? row : first_differing;
			}
		}
		(void)printf(
			"rows %u width %u: %u rows of the %s call differ from the i640 call (first %d)\n",
			test->rows, test->bits, differing_rows,
			form == HALVES_FORM	? "halves" :
			form == TWO_BLOCKS_FORM ? "two-blocks" :
						  "hybrid",
			first_differing == UINT32_MAX ? -1 :
							(int)first_differing);
		passed = test_linear_expect(differing_rows == 0, "every row is the i640 call's, bit for bit");
	}
	uint32_t graphs[FORMS] = { 0 };
	for (uint32_t form = 0; form < FORMS && passed; form++)
		passed = test_linear_expect_status(
			backend_cuda_value.graph_capture(
				card->card, launches[form], counts[form],
				&graphs[form]),
			STATUS_OK, "a call is captured as a graph");
	static double samples[TIMED_PAIR * TIME_SAMPLES], savings[TIME_SAMPLES];
	const struct test_card_timing_form timed[TIMED_PAIR] = {
		{ &graphs[0], 1 }, { &graphs[1], 1 }
	};
	if (passed && test_card_timing_pair(card->card, timed, WARM_RUNS, 1, TIME_SAMPLES, samples, savings)) {
		(void)printf("TIME rows=%u width=%u codebook=%u", test->rows,
			     test->bits, test->codebook);
		test_card_timing_print(samples, TIME_SAMPLES, 1.0, "i640");
		test_card_timing_print(samples + TIME_SAMPLES, TIME_SAMPLES, 1.0, "h640");
		test_card_timing_print(savings, TIME_SAMPLES, 1.0, "saving");
		(void)printf("\n");
	}
	/* the halves' call against the default call (h640 up to the joint rows, else i640): what the second launch of
	 * the down GEMM and its tiles a half cost */
	const struct test_card_timing_form halves_timed[TIMED_PAIR] = {
		{ &graphs[test->rows <= EXL3_TCP_JOINT_ROWS ? 1u : 0u], 1 },
		{ &graphs[HALVES_FORM], 1 }
	};
	if (passed && test_card_timing_pair(card->card, halves_timed, WARM_RUNS, 1, TIME_SAMPLES, samples, savings)) {
		(void)printf("TIME rows=%u width=%u codebook=%u", test->rows,
			     test->bits, test->codebook);
		test_card_timing_print(samples, TIME_SAMPLES, 1.0, "default");
		test_card_timing_print(samples + TIME_SAMPLES, TIME_SAMPLES, 1.0, "halves");
		test_card_timing_print(savings, TIME_SAMPLES, 1.0, "saving");
		(void)printf("\n");
	}
	/* the two-blocks GEMMs' call against the default call: two blocks a multiprocessor */
	const struct test_card_timing_form two_timed[TIMED_PAIR] = {
		{ &graphs[test->rows <= EXL3_TCP_JOINT_ROWS ? 1u : 0u], 1 },
		{ &graphs[TWO_BLOCKS_FORM], 1 }
	};
	if (passed && test_card_timing_pair(card->card, two_timed, WARM_RUNS, 1, TIME_SAMPLES, samples, savings)) {
		(void)printf("TIME rows=%u width=%u codebook=%u", test->rows,
			     test->bits, test->codebook);
		test_card_timing_print(samples, TIME_SAMPLES, 1.0, "default");
		test_card_timing_print(samples + TIME_SAMPLES, TIME_SAMPLES, 1.0, "two_blocks");
		test_card_timing_print(savings, TIME_SAMPLES, 1.0, "saving");
		(void)printf("\n");
	}
	free(picks);
	free(rows);
	free(outputs);
	return passed;
}

int main(void)
{
	struct test_linear_card card;
	if (!test_linear_card_open(&card, 0, WORK_CAPACITY, WEIGHTS_CAPACITY))
		return EXIT_FAILURE;
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]); index++)
		(void)case_run(&card, &cases[index], FIRST_STREAM + index);
	test_linear_card_close(&card);
	(void)printf("exl3_tcp_forms_card_test: %d failures\n", test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
