/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_tc_a4nx_forms_card_test.c: the A4NX codebook's tensor-core MoE (exl3_tc.h) in each B operand form
 * (exl3_tc_records.h enum exl3_tc_form: FP16 hi/lo and the experimental INT8 forms) against mul1's on one card, the
 * same random words read as either codebook: EXPERT_SETS sets of random trellis words and FP16 scales of both signs,
 * expert e taking set e % EXPERT_SETS (a call streams most of its weights from memory), each row six distinct experts
 * of the 384 with weights. A case (rows, intermediate, width) runs mul1's call and A4NX's call in each form by the
 * short forms (exl3_tc_prepare_short) and, from EXL3_TC_LONG_PAIRS pairs on, by the default ones (exl3_tc_prepare):
 *   - each INT8 form's rows against A4NX's FP16 rows of the same forms: the largest difference relative to the largest
 *     magnitude and the rms relative difference within the form's bounds; I8_SPLIT's rows I8's, I8X2's at running
 *     pointers (exl3_tc_entries.pointer_passes) I8X2's, and FP16's and I8X2's with the combine a warp a route
 *     (exl3_tc_entries.warp_combine, --exl3_tc_group_combine=0: the _w entries) the lane groups' rows, bit for bit;
 *   - then each A4NX call as a graph against mul1's, sampled in turn on the card's clock (card_timing.h): TIME lines
 *     (microseconds a call: mul1's, the form's, mul1's less the form's) and LAUNCH lines of the two product launches.
 * Rows 1, 8, 16, 32 and 64 of the 384 experts and 8 and 64 of FEW_EXPERTS (jobs of up to 8 rows: two n8 groups);
 * intermediate 640 and 512; K2, K2.5 and K3, the card opened again for each width (its graphs,
 * BACKEND_MAXIMUM_GRAPHS). It needs the cards free (gpu_run).
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/formats/exl3/exl3_format.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/exl3/exl3_records.h"
#include "engine/library/exl3/exl3_tc.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "support/byte_identity.h"
#include "support/card_timing.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"

/* the model's EXL3 tensor-core MoE modules (ds41f_exl3_tc_geometry.h) */
static const struct exl3_moe_geometry exl3_moe_geometry =
	DS41F_EXL3_MOE_GEOMETRY;

#define HIDDEN DS41F_EXL3_TC_HIDDEN
#define EXPERTS DS41F_EXL3_TCP_EXPERTS
#define FEW_EXPERTS \
	8u /* a case's few experts: each a run of rows, jobs of up to 8 */
#define PAIRS DS41F_EXL3_TC_PAIRS_PER_ROW
#define MOST_ROWS 64u
#define EXPERT_SETS 96u
#define ACTIVATION_LIMIT 10.0f
#define WORK_CAPACITY (256ull << 20)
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
#define SIGN_SHIFT 16 /* the hash bit that signs a scale */
#define DOWN_MATRIX 2u /* an expert's down matrix, after gate and up */
#define WARM_RUNS 3u
#define TIME_SAMPLES 9u
#define FIRST_STREAM 211u
/* exl3_tc.c's launches: operands, gate/up products, activation, down products, combine */
#define GATE_UP_LAUNCH 1u
#define DOWN_LAUNCH 3u
#define TIMED_PARTS 3u /* the call, its gate/up products, its down products */
/* an INT8 form's bounds against A4NX's FP16 rows: I8X2's two planes hold about 15 bits of each activation; I8's one
 * plane 8 (ds41f_exl3_tc_cases.c's bounds) */
#define MOST_RELATIVE_TWO_PLANES 2e-2
#define MOST_RMS_TWO_PLANES 2e-3
#define MOST_RELATIVE_ONE_PLANE 0.15
#define MOST_RMS_ONE_PLANE 0.1

/* A case's calls: mul1's (FP16), then A4NX's in each form, then I8X2 at running pointers, then FP16 and I8X2 with the
 * combine a warp a route */
static const uint32_t forms[] = { EXL3_TC_FORM_F16,  EXL3_TC_FORM_I8X2,
				  EXL3_TC_FORM_I8,   EXL3_TC_FORM_I8_SPLIT,
				  EXL3_TC_FORM_I8X2, EXL3_TC_FORM_F16,
				  EXL3_TC_FORM_I8X2 };
static const char *const call_names[] = { "mul1", "f16",   "i8x2", "i8",
					  "i8s",  "i8x2p", "f16w", "i8x2w" };
#define I8X2_CALL 2u
#define I8_CALL 3u /* calls 3 and 4: I8 and I8_SPLIT, the same sums */
#define I8_SPLIT_CALL 4u
#define POINTER_CALL 5u /* I8X2 at running pointers: I8X2's sums */
#define F16_WARP_CALL \
	6u /* calls 6 and 7: FP16 and I8X2 with the combine a warp a route, their rows */
#define I8X2_WARP_CALL 7u
#define FORM_COUNT ((uint32_t)(sizeof(forms) / sizeof(forms[0])))
#define CALLS (1u + FORM_COUNT)
#define A4NX_F16_CALL 1u
enum { SHORT_FORMS, DEFAULT_FORMS, PREPARES };
static const char *const prepare_names[PREPARES] = { "short", "default" };

struct test_case {
	uint32_t rows, inner,
		width; /* width: the stored width (exl3_records.h) */
	uint32_t experts; /* the experts the rows pick from */
};

static uint64_t matrix_bytes(uint64_t input, uint64_t output, uint32_t width)
{
	return exl3_code_bytes(input, output, exl3_bits_x2(width)) +
	       (input + output) * HALF_BYTES;
}

/* random trellis words; suh and svh FP16 of magnitude 1 to 2 and either sign */
static void matrix_fill(unsigned char *stored, uint64_t input, uint64_t output,
			uint32_t width, uint64_t stream)
{
	const uint64_t trellis =
		exl3_code_bytes(input, output, exl3_bits_x2(width));
	for (uint64_t word = 0; word < trellis / HALF_BYTES; word++) {
		const uint16_t value = (uint16_t)test_linear_hash(stream, word);
		memcpy(stored + HALF_BYTES * word, &value, HALF_BYTES);
	}
	for (uint64_t value = 0; value < input + output; value++) {
		const uint64_t hash =
			test_linear_hash(stream ^ SCALE_STREAM, value);
		const uint16_t half =
			(uint16_t)(HALF_ONE | (hash & HALF_MANTISSA_MASK) |
				   ((hash >> SIGN_SHIFT) & 1u ? HALF_SIGN :
								0u));
		memcpy(stored + trellis + HALF_BYTES * value, &half,
		       HALF_BYTES);
	}
}

/* each row's six distinct experts (ascending) and their weights */
static void picks_fill(uint32_t (*picks)[PAIRS], float (*weights)[PAIRS],
		       uint32_t rows, uint32_t experts, uint64_t stream)
{
	for (uint32_t row = 0; row < rows; row++) {
		uint32_t count = 0;
		for (uint64_t draw = 0; count < PAIRS; draw++) {
			const uint32_t expert =
				(uint32_t)(test_linear_hash(
						   stream,
						   (uint64_t)(row *
							      DRAW_STRIDE) +
							   draw) %
					   experts);
			bool taken = false;
			for (uint32_t slot = 0; slot < count; slot++)
				taken = taken || picks[row][slot] == expert;
			if (!taken)
				picks[row][count++] = expert;
		}
		for (uint32_t first = 0; first < PAIRS; first++)
			for (uint32_t second = first + 1u; second < PAIRS;
			     second++)
				if (picks[row][second] < picks[row][first]) {
					const uint32_t swap = picks[row][first];
					picks[row][first] = picks[row][second];
					picks[row][second] = swap;
				}
		for (uint32_t slot = 0; slot < PAIRS; slot++)
			weights[row][slot] =
				WEIGHT_BASE +
				(float)(test_linear_hash(stream ^ WEIGHT_STREAM,
							 row * PAIRS + slot) %
					WEIGHT_STEPS) /
					WEIGHT_SCALE;
	}
}

/* the router's job table (ds41f_router_records.h): the routed experts ascending, a run of an expert's pairs cut in jobs
 * of at most 8, then empty jobs */
static void jobs_fill(struct expert_job_record *jobs, uint32_t capacity,
		      uint32_t rows, const uint32_t (*picks)[PAIRS],
		      const float (*weights)[PAIRS], const uint64_t *offsets,
		      uint64_t gate_up_bytes)
{
	memset(jobs, 0, sizeof(*jobs) * capacity);
	uint32_t job = 0;
	for (uint32_t expert = 0; expert < EXPERTS; expert++) {
		for (uint32_t row = 0; row < rows; row++)
			for (uint32_t slot = 0; slot < PAIRS; slot++) {
				if (picks[row][slot] != expert)
					continue;
				if (jobs[job].row_count == EXL3_TC_JOB_ROWS)
					job++;
				struct expert_job_record *const at = &jobs[job];
				at->gate_offset = offsets[expert % EXPERT_SETS];
				at->up_offset = offsets[expert % EXPERT_SETS] +
						gate_up_bytes;
				at->down_offset =
					offsets[expert % EXPERT_SETS] +
					DOWN_MATRIX * gate_up_bytes;
				at->pair_index[at->row_count] =
					row * PAIRS + slot;
				at->route_weight[at->row_count] =
					weights[row][slot];
				at->row_count++;
			}
		if (job < capacity && jobs[job].row_count != 0)
			job++;
	}
}

/* the form's rows against A4NX's FP16 rows: the largest difference over the largest magnitude, the rms relative */
static bool rows_agree(const float *candidate, const float *reference,
		       uint32_t rows, uint32_t form, const char *name,
		       uint32_t prepare)
{
	double largest = 0.0, difference = 0.0, squares = 0.0, magnitudes = 0.0;
	for (uint64_t value = 0; value < (uint64_t)rows * HIDDEN; value++) {
		const double gap = fabs((double)candidate[value] -
					(double)reference[value]);
		largest = fmax(largest, fabs((double)reference[value]));
		difference = gap > difference || isnan(gap) ? gap : difference;
		squares += gap * gap;
		magnitudes +=
			(double)reference[value] * (double)reference[value];
	}
	const double relative = largest > 0.0 ? difference / largest :
						difference;
	const double rms = magnitudes > 0.0 ? sqrt(squares / magnitudes) :
					      sqrt(squares);
	(void)printf(
		"form %s (%s forms): largest relative difference %.3e, rms relative %.3e\n",
		name, prepare_names[prepare], relative, rms);
	const bool one_plane = form == EXL3_TC_FORM_I8 ||
			       form == EXL3_TC_FORM_I8_SPLIT;
	return test_linear_expect(
		relative <= (one_plane ? MOST_RELATIVE_ONE_PLANE :
					 MOST_RELATIVE_TWO_PLANES) &&
			rms <= (one_plane ? MOST_RMS_ONE_PLANE :
					    MOST_RMS_TWO_PLANES),
		"an INT8 form's rows agree with the FP16 form's");
}

static bool case_run(struct test_linear_card *card,
		     const struct test_case *test, uint64_t stream)
{
	test_linear_context(
		"rows %u of %u experts, intermediate %u, stored width %u",
		test->rows, test->experts, test->inner, test->width);
	test_linear_card_clear(card);
	const uint64_t gate_up = matrix_bytes(HIDDEN, test->inner, test->width);
	const uint64_t expert = DOWN_MATRIX * gate_up +
				matrix_bytes(test->inner, HIDDEN, test->width);
	uint64_t sets[EXPERT_SETS];
	for (uint32_t set = 0; set < EXPERT_SETS; set++) {
		const struct linear_range range =
			test_linear_card_weights(card, expert);
		unsigned char *const stored =
			test_linear_card_writable(card, range);
		if (stored == NULL)
			return test_linear_expect(false,
						  "room for the experts");
		sets[set] = range.byte_offset;
		const uint64_t base = stream * STREAM_STRIDE +
				      (uint64_t)(set * DS41F_EXPERT_MATRICES);
		matrix_fill(stored, HIDDEN, test->inner, test->width, base);
		matrix_fill(stored + gate_up, HIDDEN, test->inner, test->width,
			    base + 1u);
		matrix_fill(stored + DOWN_MATRIX * gate_up, test->inner, HIDDEN,
			    test->width, base + DOWN_MATRIX);
	}
	static uint32_t picks[MOST_ROWS][PAIRS];
	static float weights[MOST_ROWS][PAIRS];
	static struct expert_job_record jobs_table[MOST_ROWS * PAIRS];
	static uint16_t rows[MOST_ROWS * HIDDEN];
	static float outputs[PREPARES][CALLS][MOST_ROWS * HIDDEN];
	picks_fill(picks, weights, test->rows, test->experts, stream);
	for (uint32_t row = 0; row < test->rows; row++)
		test_linear_values(rows + (size_t)row * HIDDEN, HIDDEN,
				   stream * ROW_STREAM_STRIDE + row,
				   TEST_LINEAR_VALUES_PLAIN);
	const uint32_t capacity = test->rows * PAIRS;
	jobs_fill(jobs_table, capacity, test->rows,
		  (const uint32_t (*)[PAIRS])picks,
		  (const float (*)[PAIRS])weights, sets, gate_up);
	const uint64_t output_bytes =
		(uint64_t)test->rows * HIDDEN * FLOAT_BYTES;
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)test->rows * HIDDEN * HALF_BYTES);
	const struct linear_range jobs =
		test_linear_card_work(card, sizeof(*jobs_table) * capacity);
	const struct linear_range workspace = test_linear_card_work(
		card, exl3_tc_workspace_bytes(capacity, test->inner, HIDDEN));
	struct linear_range output_ranges[PREPARES][CALLS];
	for (uint32_t prepare = 0; prepare < PREPARES; prepare++)
		for (uint32_t call = 0; call < CALLS; call++)
			output_ranges[prepare][call] =
				test_linear_card_work(card, output_bytes);
	bool passed = test_linear_card_has_room(card) &&
		      test_linear_card_put(card, hidden, 0, rows,
					   (uint64_t)test->rows * HIDDEN *
						   HALF_BYTES) &&
		      test_linear_card_put(card, jobs, 0, jobs_table,
					   sizeof(*jobs_table) * capacity) &&
		      test_linear_card_load(card);
	/* below EXL3_TC_LONG_PAIRS pairs the default forms are the short ones */
	const uint32_t prepares = capacity >= EXL3_TC_LONG_PAIRS ? PREPARES :
								   1u;
	static struct kernel_launch launches[PREPARES][CALLS][EXL3_TC_LAUNCHES];
	for (uint32_t prepare = 0; prepare < prepares && passed; prepare++)
		for (uint32_t call = 0; call < CALLS && passed; call++) {
			const struct exl3_tc_record record = {
				.jobs_offset = jobs.byte_offset,
				.hidden_offset = hidden.byte_offset,
				.workspace_offset = workspace.byte_offset,
				.output_offset =
					output_ranges[prepare][call].byte_offset,
				.row_count = test->rows,
				.job_capacity = capacity,
				.intermediate = test->inner,
				.bits_x2 = exl3_bits_x2(test->width),
				.activation_limit = ACTIVATION_LIMIT
			};
			const struct exl3_tc_entries entries = {
				.codebook = call == 0 ? EXL3_CODEBOOK_MUL1 :
							EXL3_CODEBOOK_A4NX,
				.form = call == 0 ? EXL3_TC_FORM_F16 :
						    forms[call - 1u],
				.pointer_passes = call == POINTER_CALL ? 1u :
									 0u,
				.warp_combine = call >= F16_WARP_CALL ? 1u : 0u
			};
			passed =
				test_linear_expect_status(
					exl3_tc_prepare_entries(
						&record, entries,
						prepare == SHORT_FORMS ?
							EXL3_TC_SHORT_FORMS :
							EXL3_TC_DEFAULT_FORMS,
						&exl3_moe_geometry,
						card->arena_byte_count,
						&backend_cuda_value, card->card,
						launches[prepare][call]),
					STATUS_OK, "a call prepares") &&
				test_linear_card_run(card,
						     launches[prepare][call],
						     EXL3_TC_LAUNCHES);
		}
	passed = passed && test_linear_card_fetch(card);
	for (uint32_t prepare = 0; prepare < prepares && passed; prepare++)
		for (uint32_t call = 0; call < CALLS && passed; call++)
			passed = test_linear_card_get(
				card, output_ranges[prepare][call], 0,
				outputs[prepare][call], output_bytes);
	for (uint32_t prepare = 0; prepare < prepares && passed; prepare++)
		for (uint32_t call = A4NX_F16_CALL + 1u; call < CALLS; call++)
			passed = rows_agree(outputs[prepare][call],
					    outputs[prepare][A4NX_F16_CALL],
					    test->rows, forms[call - 1u],
					    call_names[call], prepare) &&
				 passed;
	for (uint32_t prepare = 0; prepare < prepares && passed; prepare++)
		passed = test_linear_expect(
			bytes_identical(outputs[prepare][I8_SPLIT_CALL],
					outputs[prepare][I8_CALL],
					output_bytes),
			"I8_SPLIT's rows are I8's, bit for bit");
	for (uint32_t prepare = 0; prepare < prepares && passed; prepare++)
		passed = test_linear_expect(
			bytes_identical(outputs[prepare][POINTER_CALL],
					outputs[prepare][I8X2_CALL],
					output_bytes),
			"I8X2's rows at running pointers are I8X2's, bit for bit");
	for (uint32_t prepare = 0; prepare < prepares && passed; prepare++)
		passed =
			test_linear_expect(
				bytes_identical(outputs[prepare][F16_WARP_CALL],
						outputs[prepare][A4NX_F16_CALL],
						output_bytes),
				"FP16's rows with the combine a warp a route are the lane groups', bit for bit") &&
			test_linear_expect(
				bytes_identical(outputs[prepare][I8X2_WARP_CALL],
						outputs[prepare][I8X2_CALL],
						output_bytes),
				"I8X2's rows with the combine a warp a route are the lane groups', bit for bit");
	/* graph 0 of a call: the whole call; 1 and 2: its gate/up and its down products alone */
	static uint32_t graphs[PREPARES][CALLS][TIMED_PARTS];
	static const uint32_t parts[TIMED_PARTS] = { 0, GATE_UP_LAUNCH,
						     DOWN_LAUNCH };
	for (uint32_t prepare = 0; prepare < prepares && passed; prepare++)
		for (uint32_t call = 0; call < CALLS && passed; call++) {
			passed = test_linear_expect_status(
				backend_cuda_value.graph_capture(
					card->card, launches[prepare][call],
					EXL3_TC_LAUNCHES,
					&graphs[prepare][call][0]),
				STATUS_OK, "a call is captured as a graph");
			for (uint32_t part = 1; part < TIMED_PARTS && passed;
			     part++)
				passed = test_linear_expect_status(
					backend_cuda_value.graph_capture(
						card->card,
						&launches[prepare][call]
							 [parts[part]],
						1,
						&graphs[prepare][call][part]),
					STATUS_OK,
					"a product launch is captured as a graph");
		}
	static double samples[TEST_CARD_TIMING_FORMS * TIME_SAMPLES],
		savings[TIME_SAMPLES];
	for (uint32_t prepare = 0; prepare < prepares && passed; prepare++)
		for (uint32_t call = A4NX_F16_CALL; call < CALLS && passed;
		     call++)
			for (uint32_t part = 0; part < TIMED_PARTS && passed;
			     part++) {
				const struct test_card_timing_form
					timed[TEST_CARD_TIMING_FORMS] = {
						{ &graphs[prepare][0][part],
						  1 },
						{ &graphs[prepare][call][part],
						  1 }
					};
				passed = test_card_timing_pair(
					card->card, timed, WARM_RUNS, 1,
					TIME_SAMPLES, samples, savings);
				if (!passed)
					break;
				const char *const name = call_names[call];
				(void)printf(
					"%s rows=%u intermediate=%u bits_x2=%u forms=%s form=%s",
					part == 0 ? "TIME" : "LAUNCH",
					test->rows, test->inner,
					exl3_bits_x2(test->width),
					prepare_names[prepare], name);
				if (part != 0)
					(void)printf(
						" launch=%s",
						parts[part] == GATE_UP_LAUNCH ?
							"gate_up" :
							"down");
				test_card_timing_print(samples, TIME_SAMPLES,
						       1.0, "mul1");
				test_card_timing_print(samples + TIME_SAMPLES,
						       TIME_SAMPLES, 1.0, name);
				test_card_timing_print(savings, TIME_SAMPLES,
						       1.0, "saving");
				(void)printf("\n");
			}
	return passed;
}

int main(void)
{
	static const uint32_t widths[] = { EXL3_K2, EXL3_K2_5, EXL3_K3 };
	static const uint32_t row_counts[] = { 1, 8, 16, 32, 64 };
	static const uint32_t few_row_counts[] = { 8, 64 };
	static const uint32_t inners[] = { 640, 512 };
	uint64_t stream = FIRST_STREAM;
	for (uint32_t width = 0; width < sizeof(widths) / sizeof(widths[0]);
	     width++) {
		struct test_linear_card
			card; /* a card a width: its graphs stay till it closes */
		if (!test_linear_card_open(&card, 0, WORK_CAPACITY,
					   WEIGHTS_CAPACITY))
			return EXIT_FAILURE;
		for (uint32_t rows = 0;
		     rows < sizeof(row_counts) / sizeof(row_counts[0]); rows++)
			for (uint32_t inner = 0;
			     inner < sizeof(inners) / sizeof(inners[0]);
			     inner++) {
				const struct test_case test = {
					row_counts[rows], inners[inner],
					widths[width], EXPERTS
				};
				(void)case_run(&card, &test, stream++);
			}
		for (uint32_t rows = 0;
		     rows < sizeof(few_row_counts) / sizeof(few_row_counts[0]);
		     rows++)
			for (uint32_t inner = 0;
			     inner < sizeof(inners) / sizeof(inners[0]);
			     inner++) {
				const struct test_case test = {
					few_row_counts[rows], inners[inner],
					widths[width], FEW_EXPERTS
				};
				(void)case_run(&card, &test, stream++);
			}
		test_linear_card_close(&card);
	}
	(void)printf("exl3_tc_a4nx_forms_card_test: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
