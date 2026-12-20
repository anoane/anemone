/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_tc_full_card_test.c: the A4NX tensor-core MoE at the full intermediate (DS41F_EXL3_TC_FULL_SLICE, a
 * pipeline stage's whole experts: PP5_A4NX, exl3_tc.h) on one card against the same experts cut in TP4's four chunks
 * (512, 640, 512 and 640 columns, chunk c at 1,152 c / 2 columns ... as ds41f_exl3_tc_geometry.h cuts them), each
 * chunk a call at its width and the four calls' rows summed in double: the chunks hold the full matrices' own tiles
 * and scales (gate and up their column tiles of every row of tiles and their svh, down its rows of tiles and its suh),
 * and the H128 blocks lie inside a chunk, so the two compute one sum in another order. EXPERT_SETS sets of random
 * trellis words and FP16 scales of both signs, expert e taking set e % EXPERT_SETS, each row six distinct experts
 * of the 384 with weights. A case (rows, width) runs:
 *   - rows up to 64: the decode form (exl3_tc_prepare_entries, the default forms) at FP16 and at I8X2 over the full
 *     intermediate, and the four chunks' FP16 calls; FP16's rows against the chunks' sum within MOST_RELATIVE and
 *     MOST_RMS, I8X2's against FP16's within the two planes' bounds (ds41f_exl3_tc_a4nx_forms_card_test.c's);
 *   - from 64 rows: the prefill form (exl3_tcp_prepare_entries) over the full intermediate against its four chunks'
 *     calls, the same bounds;
 * then each full call and its four chunks' calls as two graphs sampled in turn on the card's clock (card_timing.h):
 * TIME lines, microseconds. K2 and K2.5 (the A4NX map's widths). It needs the cards free (gpu_run).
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
#include "engine/library/moe/moe_dispatch_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "models/deepseek_v41_flash/moe/ds41f_router_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "support/card_timing.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"

static const struct exl3_moe_geometry exl3_moe_geometry =
	DS41F_EXL3_MOE_GEOMETRY;

#define HIDDEN DS41F_EXL3_TC_HIDDEN
#define EXPERTS DS41F_EXL3_TCP_EXPERTS
#define PAIRS DS41F_EXL3_TC_PAIRS_PER_ROW
#define FULL ((uint32_t)DS41F_EXL3_TC_FULL_SLICE)
#define CHUNKS 4u /* TP4's: 512, 640, 512, 640 */
#define CALLS \
	(CHUNKS + 2u) /* the full FP16 call, the chunks', the full I8X2 call */
#define NARROW_CHUNKS 2u /* the narrow chunks before the last */
#define NARROW_CHUNK 512u
#define WIDE_CHUNK 640u
#define TILE 16u
#define EXPERT_SETS 24u
#define MOST_ROWS 1024u
#define TC_MOST_ROWS 64u
#define ACTIVATION_LIMIT 10.0f
#define WORK_CAPACITY (1536ull << 20)
#define WEIGHTS_CAPACITY (640ull << 20)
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
#define TIMED_PAIR 2u
#define FIRST_STREAM 307u
/* the full call against the chunks' sum: one sum in another order (FP32 slices, FP64 transforms) */
#define MOST_RELATIVE 1e-4
#define MOST_RMS 1e-5
/* I8X2 against FP16: two planes hold about 15 bits of each activation (the A4NX forms test's bounds) */
#define MOST_RELATIVE_TWO_PLANES 2e-2
#define MOST_RMS_TWO_PLANES 2e-3

struct test_case {
	uint32_t rows, width; /* width: the stored width (exl3_records.h) */
};
static const struct test_case cases[] = { { 1, EXL3_K2 },     { 8, EXL3_K2 },
					  { 64, EXL3_K2 },    { 8, EXL3_K2_5 },
					  { 64, EXL3_K2_5 },  { 1024, EXL3_K2 },
					  { 1024, EXL3_K2_5 } };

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

/* chunk [first, first + width) of a full matrix (input x output; columns: of the output, or with by_input of the
 * input): its tiles, then suh and svh, as a matrix of its own */
static void chunk_cut(unsigned char *chunk, const unsigned char *full,
		      uint64_t input, uint64_t output, uint32_t stored_width,
		      uint32_t first, uint32_t width, bool by_input)
{
	const uint64_t tile_bytes =
		exl3_code_bytes(TILE, TILE, exl3_bits_x2(stored_width));
	const uint64_t row_tiles = output / TILE,
		       trellis = exl3_code_bytes(input, output,
						 exl3_bits_x2(stored_width));
	const uint64_t chunk_input = by_input ? width : input,
		       chunk_output = by_input ? output : width;
	const uint64_t chunk_trellis = exl3_code_bytes(
		chunk_input, chunk_output, exl3_bits_x2(stored_width));
	if (by_input) /* rows of tiles first / 16 .. */
		memcpy(chunk, full + first / TILE * row_tiles * tile_bytes,
		       chunk_trellis);
	else
		for (uint64_t row = 0; row < input / TILE; row++)
			memcpy(chunk + row * (width / TILE) * tile_bytes,
			       full + (row * row_tiles + first / TILE) *
					       tile_bytes,
			       width / TILE * tile_bytes);
	const unsigned char *const suh = full + trellis,
				   *const svh = suh + input * HALF_BYTES;
	memcpy(chunk + chunk_trellis,
	       suh + (size_t)(by_input ? first : 0) * HALF_BYTES,
	       chunk_input * HALF_BYTES);
	memcpy(chunk + chunk_trellis + chunk_input * HALF_BYTES,
	       svh + (size_t)(by_input ? 0 : first) * HALF_BYTES,
	       chunk_output * HALF_BYTES);
}

/* each row's six distinct experts (ascending) and their weights */
static void picks_fill(struct router_pick *picks, uint32_t rows,
		       uint64_t stream)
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
					   EXPERTS);
			bool taken = false;
			for (uint32_t slot = 0; slot < count; slot++)
				taken = taken ||
					picks[row * PAIRS + slot].expert ==
						expert;
			if (!taken)
				picks[row * PAIRS + count++].expert = expert;
		}
		for (uint32_t first = 0; first < PAIRS; first++)
			for (uint32_t second = first + 1u; second < PAIRS;
			     second++)
				if (picks[row * PAIRS + second].expert <
				    picks[row * PAIRS + first].expert) {
					const uint32_t swap =
						picks[row * PAIRS + first]
							.expert;
					picks[row * PAIRS + first].expert =
						picks[row * PAIRS + second]
							.expert;
					picks[row * PAIRS + second].expert =
						swap;
				}
		for (uint32_t slot = 0; slot < PAIRS; slot++)
			picks[row * PAIRS + slot].route_weight =
				WEIGHT_BASE +
				(float)(test_linear_hash(stream ^ WEIGHT_STREAM,
							 row * PAIRS + slot) %
					WEIGHT_STEPS) /
					WEIGHT_SCALE;
	}
}

/* the router's job table (ds41f_router_records.h) of the picks over an expert table: the routed experts ascending, a
 * run of an expert's pairs cut in jobs of at most 8, then empty jobs */
static void jobs_fill(struct expert_job_record *jobs, uint32_t capacity,
		      uint32_t rows, const struct router_pick *picks,
		      const uint64_t (*offsets)[DS41F_EXPERT_MATRICES])
{
	memset(jobs, 0, sizeof(*jobs) * capacity);
	uint32_t job = 0;
	for (uint32_t expert = 0; expert < EXPERTS; expert++) {
		for (uint32_t pair = 0; pair < rows * PAIRS; pair++) {
			if (picks[pair].expert != expert)
				continue;
			if (jobs[job].row_count == EXL3_TC_JOB_ROWS)
				job++;
			struct expert_job_record *const at = &jobs[job];
			at->expert = expert;
			at->gate_offset = offsets[expert][0];
			at->up_offset = offsets[expert][1];
			at->down_offset = offsets[expert][DOWN_MATRIX];
			at->pair_index[at->row_count] = pair;
			at->route_weight[at->row_count] =
				picks[pair].route_weight;
			at->row_count++;
		}
		if (job < capacity && jobs[job].row_count != 0)
			job++;
	}
}

/* rows against reference rows: the largest difference over the largest magnitude, and the rms relative */
static bool rows_agree(const float *candidate, const double *reference,
		       uint32_t rows, double most_relative, double most_rms,
		       const char *what)
{
	double largest = 0.0, difference = 0.0, squares = 0.0, magnitudes = 0.0;
	for (uint64_t value = 0; value < (uint64_t)rows * HIDDEN; value++) {
		const double gap =
			fabs((double)candidate[value] - reference[value]);
		largest = fmax(largest, fabs(reference[value]));
		difference = gap > difference || isnan(gap) ? gap : difference;
		squares += gap * gap;
		magnitudes += reference[value] * reference[value];
	}
	const double relative = largest > 0.0 ? difference / largest :
						difference;
	const double rms = magnitudes > 0.0 ? sqrt(squares / magnitudes) :
					      sqrt(squares);
	(void)printf(
		"rows %u %s: largest relative difference %.3e, rms relative %.3e\n",
		rows, what, relative, rms);
	return test_linear_expect(relative <= most_relative && rms <= most_rms,
				  what);
}

static bool case_run(struct test_linear_card *card,
		     const struct test_case *test, uint64_t stream)
{
	test_linear_context("rows %u, stored width %u", test->rows,
			    test->width);
	test_linear_card_clear(card);
	const uint32_t chunk_first[CHUNKS] = { 0, NARROW_CHUNK,
					       NARROW_CHUNK + WIDE_CHUNK,
					       NARROW_CHUNKS * NARROW_CHUNK +
						       WIDE_CHUNK };
	const uint32_t chunk_width[CHUNKS] = { NARROW_CHUNK, WIDE_CHUNK,
					       NARROW_CHUNK, WIDE_CHUNK };
	static uint64_t offsets[CHUNKS + 1u][EXPERTS][DS41F_EXPERT_MATRICES];
	static unsigned char *full_host[EXPERT_SETS];
	const uint64_t full_gate = matrix_bytes(HIDDEN, FULL, test->width);
	const uint64_t full_expert = DOWN_MATRIX * full_gate +
				     matrix_bytes(FULL, HIDDEN, test->width);
	for (uint32_t set = 0; set < EXPERT_SETS; set++) {
		const struct linear_range range =
			test_linear_card_weights(card, full_expert);
		full_host[set] = test_linear_card_writable(card, range);
		if (full_host[set] == NULL)
			return test_linear_expect(false,
						  "room for the experts");
		const uint64_t base = stream * STREAM_STRIDE +
				      (uint64_t)(set * DS41F_EXPERT_MATRICES);
		matrix_fill(full_host[set], HIDDEN, FULL, test->width, base);
		matrix_fill(full_host[set] + full_gate, HIDDEN, FULL,
			    test->width, base + 1u);
		matrix_fill(full_host[set] + DOWN_MATRIX * full_gate, FULL,
			    HIDDEN, test->width, base + DOWN_MATRIX);
		for (uint32_t expert = set; expert < EXPERTS;
		     expert += EXPERT_SETS)
			for (uint32_t matrix = 0;
			     matrix < DS41F_EXPERT_MATRICES; matrix++)
				offsets[0][expert][matrix] =
					range.byte_offset + matrix * full_gate;
	}
	for (uint32_t chunk = 0; chunk < CHUNKS; chunk++) {
		const uint32_t width = chunk_width[chunk];
		const uint64_t gate = matrix_bytes(HIDDEN, width, test->width);
		for (uint32_t set = 0; set < EXPERT_SETS; set++) {
			const struct linear_range range =
				test_linear_card_weights(
					card,
					DOWN_MATRIX * gate +
						matrix_bytes(width, HIDDEN,
							     test->width));
			unsigned char *const stored =
				test_linear_card_writable(card, range);
			if (stored == NULL)
				return test_linear_expect(
					false, "room for the chunks");
			for (uint32_t matrix = 0;
			     matrix < DS41F_EXPERT_MATRICES; matrix++)
				chunk_cut(stored + matrix * gate,
					  full_host[set] + matrix * full_gate,
					  matrix == DOWN_MATRIX ? FULL : HIDDEN,
					  matrix == DOWN_MATRIX ? HIDDEN : FULL,
					  test->width, chunk_first[chunk],
					  width, matrix == DOWN_MATRIX);
			for (uint32_t expert = set; expert < EXPERTS;
			     expert += EXPERT_SETS)
				for (uint32_t matrix = 0;
				     matrix < DS41F_EXPERT_MATRICES; matrix++)
					offsets[chunk + 1u][expert][matrix] =
						range.byte_offset +
						matrix * gate;
		}
	}
	const uint32_t pairs = test->rows * PAIRS;
	const bool decode = test->rows <= TC_MOST_ROWS;
	/* calls: full FP16, chunks 0-3 FP16, then full I8X2 (decode only) */
	const uint32_t calls = CHUNKS + 1u + (decode ? 1u : 0u);
	struct router_pick *const picks = malloc(sizeof(*picks) * pairs);
	struct expert_job_record *const jobs_table =
		malloc(sizeof(*jobs_table) * pairs * (CHUNKS + 1u));
	uint16_t *const rows = malloc((size_t)test->rows * HIDDEN * HALF_BYTES);
	float *const outputs =
		malloc((size_t)test->rows * HIDDEN * FLOAT_BYTES * calls);
	double *const sums =
		calloc((size_t)test->rows * HIDDEN, sizeof(double));
	if (picks == NULL || jobs_table == NULL || rows == NULL ||
	    outputs == NULL || sums == NULL) {
		free(picks);
		free(jobs_table);
		free(rows);
		free(outputs);
		free(sums);
		return test_linear_expect(false, "host memory");
	}
	picks_fill(picks, test->rows, stream);
	for (uint32_t row = 0; row < test->rows; row++)
		test_linear_values(rows + (size_t)row * HIDDEN, HIDDEN,
				   stream * ROW_STREAM_STRIDE + row,
				   TEST_LINEAR_VALUES_PLAIN);
	for (uint32_t table = 0; table <= CHUNKS; table++)
		jobs_fill(jobs_table + (size_t)table * pairs, pairs, test->rows,
			  picks,
			  (const uint64_t (*)[DS41F_EXPERT_MATRICES])
				  offsets[table]);
	const uint64_t output_bytes =
		(uint64_t)test->rows * HIDDEN * FLOAT_BYTES;
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)test->rows * HIDDEN * HALF_BYTES);
	const struct linear_range pick_range =
		test_linear_card_work(card, sizeof(*picks) * pairs);
	const struct linear_range jobs = test_linear_card_work(
		card, sizeof(*jobs_table) * pairs * (CHUNKS + 1u));
	const struct linear_range offset_range =
		test_linear_card_work(card, sizeof(offsets));
	const struct linear_range workspace = test_linear_card_work(
		card, decode ? exl3_tc_workspace_bytes(pairs, FULL, HIDDEN) :
			       exl3_tcp_workspace_bytes(
				       test->rows, FULL, HIDDEN, PAIRS,
				       DS41F_EXL3_TCP_ROUTE_EXPERTS));
	struct linear_range output_ranges[CALLS];
	for (uint32_t call = 0; call < calls; call++)
		output_ranges[call] = test_linear_card_work(card, output_bytes);
	bool passed = test_linear_card_has_room(card) &&
		      test_linear_card_put(card, hidden, 0, rows,
					   (uint64_t)test->rows * HIDDEN *
						   HALF_BYTES) &&
		      test_linear_card_put(card, pick_range, 0, picks,
					   sizeof(*picks) * pairs) &&
		      test_linear_card_put(card, jobs, 0, jobs_table,
					   sizeof(*jobs_table) * pairs *
						   (CHUNKS + 1u)) &&
		      test_linear_card_put(card, offset_range, 0, offsets,
					   sizeof(offsets)) &&
		      test_linear_card_load(card);
	static struct kernel_launch launches[CALLS][EXL3_TCP_MOST_LAUNCHES];
	uint32_t counts[CALLS] = { 0 };
	for (uint32_t call = 0; call < calls && passed; call++) {
		const uint32_t table = call <= CHUNKS ? call : 0u;
		const uint32_t inner = table == 0 ? FULL :
						    chunk_width[table - 1u];
		if (decode) {
			const struct exl3_tc_record record = {
				.jobs_offset = jobs.byte_offset +
					       (uint64_t)table * pairs *
						       sizeof(*jobs_table),
				.hidden_offset = hidden.byte_offset,
				.workspace_offset = workspace.byte_offset,
				.output_offset =
					output_ranges[call].byte_offset,
				.row_count = test->rows,
				.job_capacity = pairs,
				.intermediate = inner,
				.bits_x2 = exl3_bits_x2(test->width),
				.activation_limit = ACTIVATION_LIMIT
			};
			const struct exl3_tc_entries entries = {
				EXL3_CODEBOOK_A4NX,
				call > CHUNKS ? EXL3_TC_FORM_I8X2 :
						EXL3_TC_FORM_F16,
				0,
				EXL3_TC_FRAGMENT_ORDER,
				0,
				0,
				0,
				0,
				0,
				0u
			};
			counts[call] = EXL3_TC_LAUNCHES;
			passed = test_linear_expect_status(
				exl3_tc_prepare_entries(
					&record, entries, EXL3_TC_DEFAULT_FORMS,
					&exl3_moe_geometry,
					card->arena_byte_count,
					&backend_cuda_value, card->card,
					launches[call]),
				STATUS_OK, "a decode call prepares");
		} else {
			const struct exl3_tcp_record record = {
				.picks_offset = pick_range.byte_offset,
				.expert_offsets_offset =
					offset_range.byte_offset +
					(uint64_t)table * sizeof(offsets[0]),
				.hidden_offset = hidden.byte_offset,
				.workspace_offset = workspace.byte_offset,
				.output_offset =
					output_ranges[call].byte_offset,
				.row_count = test->rows,
				.intermediate = inner,
				.bits_x2 = exl3_bits_x2(test->width),
				.activation_limit = ACTIVATION_LIMIT
			};
			passed = test_linear_expect_status(
				exl3_tcp_prepare_entries(
					&record,
					(struct exl3_tc_entries){
						EXL3_CODEBOOK_A4NX,
						EXL3_TC_FORM_F16, 0,
						EXL3_TC_FRAGMENT_ORDER, 0, 0, 0,
						0, 0, 0u },
					EXL3_TCP_DEFAULT_FORM,
					&exl3_moe_geometry,
					card->arena_byte_count,
					&backend_cuda_value, card->card,
					launches[call], &counts[call]),
				STATUS_OK, "a prefill call prepares");
		}
		passed = passed && test_linear_card_run(card, launches[call],
							counts[call]);
	}
	passed = passed && test_linear_card_fetch(card);
	for (uint32_t call = 0; call < calls && passed; call++)
		passed = test_linear_card_get(
			card, output_ranges[call], 0,
			outputs + (size_t)call * test->rows * HIDDEN,
			output_bytes);
	for (uint32_t chunk = 1; chunk <= CHUNKS && passed; chunk++)
		for (uint64_t value = 0; value < (uint64_t)test->rows * HIDDEN;
		     value++)
			sums[value] += (double)
				outputs[(size_t)chunk * test->rows * HIDDEN +
					value];
	passed = passed &&
		 rows_agree(outputs, sums, test->rows, MOST_RELATIVE, MOST_RMS,
			    decode ?
				    "decode full FP16 against the chunks' sum" :
				    "prefill full against the chunks' sum");
	if (passed && decode) {
		for (uint64_t value = 0; value < (uint64_t)test->rows * HIDDEN;
		     value++)
			sums[value] = (double)outputs[value];
		passed = rows_agree(outputs + (size_t)(CHUNKS + 1u) *
						      test->rows * HIDDEN,
				    sums, test->rows, MOST_RELATIVE_TWO_PLANES,
				    MOST_RMS_TWO_PLANES,
				    "decode full I8X2 against full FP16");
	}
	/* the full call (the I8X2 one where there is one) against the four chunks' calls, each as one graph */
	static struct kernel_launch chunked[CHUNKS * EXL3_TCP_MOST_LAUNCHES];
	uint32_t chunked_count = 0;
	for (uint32_t chunk = 1; chunk <= CHUNKS; chunk++)
		for (uint32_t launch = 0; launch < counts[chunk]; launch++)
			chunked[chunked_count++] = launches[chunk][launch];
	const uint32_t timed_call = decode ? CHUNKS + 1u : 0u;
	uint32_t graphs[TIMED_PAIR] = { 0 };
	passed = passed &&
		 test_linear_expect_status(backend_cuda_value.graph_capture(
						   card->card, chunked,
						   chunked_count, &graphs[0]),
					   STATUS_OK,
					   "the chunks' calls are captured") &&
		 test_linear_expect_status(
			 backend_cuda_value.graph_capture(
				 card->card, launches[timed_call],
				 counts[timed_call], &graphs[1]),
			 STATUS_OK, "the full call is captured");
	static double samples[TIMED_PAIR * TIME_SAMPLES], savings[TIME_SAMPLES];
	const struct test_card_timing_form timed[TIMED_PAIR] = {
		{ &graphs[0], 1 }, { &graphs[1], 1 }
	};
	if (passed && test_card_timing_pair(card->card, timed, WARM_RUNS, 1,
					    TIME_SAMPLES, samples, savings)) {
		(void)printf("TIME rows=%u bits_x2=%u", test->rows,
			     exl3_bits_x2(test->width));
		test_card_timing_print(samples, TIME_SAMPLES, 1.0,
				       "four_chunks_f16");
		test_card_timing_print(samples + TIME_SAMPLES, TIME_SAMPLES,
				       1.0, decode ? "full_i8x2" : "full_f16");
		test_card_timing_print(savings, TIME_SAMPLES, 1.0, "saving");
		(void)printf("\n");
	}
	free(picks);
	free(jobs_table);
	free(rows);
	free(outputs);
	free(sums);
	return passed;
}

int main(void)
{
	uint64_t stream = FIRST_STREAM;
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct test_linear_card
			card; /* a card a case: its graphs stay till it closes */
		if (!test_linear_card_open(&card, 0, WORK_CAPACITY,
					   WEIGHTS_CAPACITY))
			return EXIT_FAILURE;
		(void)case_run(&card, &cases[index], stream++);
		test_linear_card_close(&card);
	}
	(void)printf("exl3_tc_full_card_test: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
