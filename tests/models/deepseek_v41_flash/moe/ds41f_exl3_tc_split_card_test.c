/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_tc_split_card_test.c: the tensor-core MoE's split calls (exl3_tc.h entries' down_bits_x2: a layer's w1 and
 * w3 at one width and its w2 at another, the 3.0 bpw A4NX delta pack's 2.5d3.0 layers) on one card, bit for bit
 * against calls of one width, the entries each part of a split call shares with them:
 *   - S, the split call, over experts of gate and up matrices at the gate's width and a down matrix at the down width;
 *   - A, a call of the gate's width over the same gate and up matrices and a down matrix of that width with the same
 *     scales (its trellis another): its operands, gate/up products and activation; the activation's down operands and
 *     their 2^-e (the workspace's down halves and unscale) must equal S's, which read the down suh at its own width;
 *   - B, a call of the down width over other gate and up matrices and S's down matrix: its operands, gate/up products
 *     and activation, then S's down operands in its workspace, then its down products and combine; its rows must
 *     equal S's, whose block-0 table must place each routed pair's down svh at the down width.
 * Cases: rows 8 (6 live: a thin K5 verify, the short forms) and 64 (the long forms), intermediates 640 and 512 (TP
 * ranks' slices) and the full 2304 (PP5_A4NX's pipeline stages: the 3.0 bpw map's split layers on PP5_A4NX); A4NX
 * K2.5 gate/up with K3 down (the delta pack's) in FP16 and the INT8 form I8X2, A4NX K3 with K2.5 down, mul1 K2 with K3
 * down, the paired forms; FITQ t2p5 gate/up with t3 down (TP4_FITQ's map of B's layout), FP16 and I8X2, its matrices
 * in a card's order. Then the prefill form's split call (exl3_tcp, the _dk<width> down rows, the down GEMM and
 * combine at the down width) over S's experts and rows (64 live rows, as router picks) against S's rows, within the tc
 * card test's bounds (another order of arithmetic). It needs the cards free (gpu_run).
 */
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/formats/exl3/exl3_format.h"
#include "engine/library/exl3/exl3.h"
#include "engine/library/exl3/exl3_tc_choices.h"
#include "engine/library/exl3/exl3_records.h"
#include "engine/library/exl3/exl3_tc.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/program/step_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"

/* the model's EXL3 tensor-core MoE modules (ds41f_exl3_tc_geometry.h) */
static const struct exl3_moe_geometry exl3_moe_geometry =
	DS41F_EXL3_MOE_GEOMETRY;

#define HIDDEN DS41F_EXL3_TC_HIDDEN
#define PAIRS DS41F_EXL3_TC_PAIRS_PER_ROW
#define EXPERTS 48u
#define TABLE_EXPERTS \
	DS41F_EXL3_TCP_EXPERTS /* the prefill form's expert table: expert e is expert e % EXPERTS */
#define MATRICES 3u /* an expert's gate, up and down, in that order */
#define DOWN_MATRIX 2u
#define WORK_CAPACITY (512ull << 20)
#define WEIGHTS_CAPACITY \
	(2048ull << 20) /* three expert sets at the full intermediate: 1.7 GB */
#define ACTIVATION_LIMIT 10.0f
#define MOST_RELATIVE \
	2e-2 /* the prefill form against the decode form: the tc card test's bounds */
#define MOST_RMS 2e-3
#define HALF_ONE 0x3C00u
#define HALF_SIGN 0x8000u
#define HALF_MANTISSA_MASK 0x03FFu
#define HALF_BYTES 2u
#define WORD_BYTES 2u
#define BF16_BYTES 2u
#define FLOAT_BYTES 4u
#define SIGN_SHIFT 16
#define SCALES_SALT 0x5u
#define ROW_SCALES_SALT 0xBu
#define ROW_SCALE_FRACTION \
	65536.0f /* a FITQ row scale: 2^ROW_SCALE_EXPONENT x (1 + its hash's 16 bits / this) */
#define ROW_SCALE_EXPONENT (-7)
#define WEIGHTS_SALT 0x9u
#define DRAWS_A_ROW 1000u
#define WEIGHT_LEAST 0.05f
#define WEIGHT_STEPS 1000u
#define WEIGHT_STEP_DIVISOR 2500.0f
#define MOST_ROWS 64u
/* the three expert sets' matrix streams: S's gate, up and down, B's gate and up (A's down: S's down stream) */
#define STREAMS_A_CASE 1000u
#define OTHER_GATE_UP 500u
#define FIRST_STREAM 61u
#define TCP_LAUNCH_MOST EXL3_TCP_MOST_LAUNCHES
#define WIDTHS_A_CALL 2u /* its gate and up matrices', its down matrices' */
#define SET_A 1u /* the expert sets: S, A, B */
#define SET_B 2u

#define MUL1 EXL3_CODEBOOK_MUL1
#define A4NX EXL3_CODEBOOK_A4NX
#define FITQ EXL3_CODEBOOK_FITQ
#define F16 EXL3_TC_FORM_F16
#define I8X2 EXL3_TC_FORM_I8X2
#define FULL DS41F_EXL3_TC_FULL_SLICE
struct split_case {
	uint32_t rows, live, inner;
	uint32_t gate_width, down_width; /* stored widths (exl3_records.h) */
	uint32_t codebook, form;
	enum exl3_tc_call_forms forms;
	bool prefill; /* also the prefill form's split call against S */
};
static const struct split_case cases[] = {
	{ 8, 6, 640, EXL3_K2_5, EXL3_K3, A4NX, F16, EXL3_TC_DEFAULT_FORMS,
	  false },
	{ 8, 6, 512, EXL3_K2_5, EXL3_K3, A4NX, I8X2, EXL3_TC_DEFAULT_FORMS,
	  false },
	{ 64, 64, 640, EXL3_K2_5, EXL3_K3, A4NX, I8X2, EXL3_TC_DEFAULT_FORMS,
	  false },
	{ 64, 64, 512, EXL3_K2_5, EXL3_K3, A4NX, F16, EXL3_TC_DEFAULT_FORMS,
	  true },
	{ 64, 64, 640, EXL3_K2_5, EXL3_K3, A4NX, F16, EXL3_TC_SHORT_FORMS,
	  true },
	{ 8, 6, 640, EXL3_K3, EXL3_K2_5, A4NX, F16, EXL3_TC_DEFAULT_FORMS,
	  false },
	{ 64, 64, 512, EXL3_K2, EXL3_K3, MUL1, F16, EXL3_TC_DEFAULT_FORMS,
	  false },
	{ 64, 64, 640, EXL3_K2_5, EXL3_K3, A4NX, F16, EXL3_TC_PAIRED_FORMS,
	  false },
	{ 8, 6, FULL, EXL3_K2_5, EXL3_K3, A4NX, I8X2, EXL3_TC_DEFAULT_FORMS,
	  false },
	{ 8, 6, FULL, EXL3_K3, EXL3_K2_5, A4NX, F16, EXL3_TC_DEFAULT_FORMS,
	  false },
	{ 64, 64, FULL, EXL3_K2_5, EXL3_K3, A4NX, F16, EXL3_TC_DEFAULT_FORMS,
	  true },
	{ 64, 64, FULL, EXL3_K2_5, EXL3_K3, A4NX, I8X2, EXL3_TC_DEFAULT_FORMS,
	  false },
	{ 8, 6, 640, EXL3_K2_5, EXL3_K3, FITQ, I8X2, EXL3_TC_DEFAULT_FORMS,
	  false },
	{ 64, 64, 512, EXL3_K2_5, EXL3_K3, FITQ, F16, EXL3_TC_DEFAULT_FORMS,
	  true },
	{ 64, 64, 640, EXL3_K2_5, EXL3_K3, FITQ, I8X2, EXL3_TC_SHORT_FORMS,
	  true }
};

static uint64_t matrix_bytes(uint64_t input, uint64_t output, uint32_t width,
			     uint32_t codebook)
{
	return exl3_code_bytes(input, output, exl3_bits_x2(width)) +
	       (input + output) * HALF_BYTES +
	       exl3_row_scale_bytes(codebook, output);
}

/* where a matrix's svh lies behind its trellis: after suh; FITQ's in a card's order (row scales, svh, suh:
 * EXL3_INPUT_SCALES_LAST) after its row scales */
static uint64_t svh_place(uint64_t input, uint64_t output, uint32_t codebook)
{
	return codebook == FITQ ? exl3_row_scale_bytes(codebook, output) :
				  input * HALF_BYTES;
}

/* random trellis words of the stream; suh and svh FP16 of magnitude 1 to 2 and either sign, FITQ's row scales FP32
 * positive, of the stream alone (a matrix of the same stream at another width has the same scales) */
static void matrix_fill(unsigned char *stored, uint64_t input, uint64_t output,
			uint32_t width, uint32_t codebook, uint64_t stream)
{
	const uint64_t trellis =
		exl3_code_bytes(input, output, exl3_bits_x2(width));
	const uint64_t svh = svh_place(input, output, codebook),
		       suh = codebook == FITQ ? svh + output * HALF_BYTES : 0u;
	for (uint64_t word = 0; word < trellis / WORD_BYTES; word++) {
		const uint16_t bits = (uint16_t)test_linear_hash(stream, word);
		memcpy(stored + WORD_BYTES * word, &bits, WORD_BYTES);
	}
	for (uint64_t value = 0; value < input + output; value++) {
		const uint64_t hash =
			test_linear_hash(stream ^ SCALES_SALT, value);
		const uint16_t half =
			(uint16_t)(HALF_ONE | (hash & HALF_MANTISSA_MASK) |
				   ((hash >> SIGN_SHIFT) & 1u ? HALF_SIGN :
								0u));
		memcpy(stored + trellis +
			       (value < input ?
					suh + HALF_BYTES * value :
					svh + HALF_BYTES * (value - input)),
		       &half, HALF_BYTES);
	}
	for (uint64_t row = 0;
	     row < exl3_row_scale_bytes(codebook, output) / FLOAT_BYTES;
	     row++) {
		const float scale = ldexpf(
			1.0f + (float)(test_linear_hash(
					       stream ^ ROW_SCALES_SALT, row) &
				       UINT16_MAX) /
					ROW_SCALE_FRACTION,
			ROW_SCALE_EXPONENT);
		memcpy(stored + trellis + FLOAT_BYTES * row, &scale,
		       FLOAT_BYTES);
	}
}

/* An expert set: each expert's gate, up and down matrices back to back at its widths and streams, their offsets
 * [expert][matrix]; false when the weights do not fit */
static bool experts_lay_out(struct test_linear_card *card, uint32_t inner,
			    uint32_t gate_width, uint32_t down_width,
			    uint32_t codebook, const uint64_t streams[MATRICES],
			    uint64_t offsets[EXPERTS][MATRICES])
{
	const uint64_t gate_bytes =
		matrix_bytes(HIDDEN, inner, gate_width, codebook);
	const uint64_t expert_bytes =
		DOWN_MATRIX * gate_bytes +
		matrix_bytes(inner, HIDDEN, down_width, codebook);
	for (uint32_t expert = 0; expert < EXPERTS; expert++) {
		const struct linear_range range =
			test_linear_card_weights(card, expert_bytes);
		unsigned char *const stored =
			test_linear_card_writable(card, range);
		if (stored == NULL)
			return false;
		const uint64_t stream_base = (uint64_t)expert * MATRICES;
		for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
			const bool down = matrix == DOWN_MATRIX;
			offsets[expert][matrix] =
				range.byte_offset + matrix * gate_bytes;
			matrix_fill(stored + matrix * gate_bytes,
				    down ? inner : HIDDEN,
				    down ? HIDDEN : inner,
				    down ? down_width : gate_width, codebook,
				    streams[matrix] + stream_base);
		}
	}
	return true;
}

/* each live row's six distinct experts, ascending, and their weights */
static void picks_fill(uint32_t live, uint64_t stream,
		       uint32_t picks[MOST_ROWS][PAIRS],
		       float weights[MOST_ROWS][PAIRS])
{
	for (uint32_t row = 0; row < live; row++) {
		uint32_t count = 0;
		for (uint64_t draw = 0; count < PAIRS; draw++) {
			const uint32_t expert =
				(uint32_t)(test_linear_hash(
						   stream,
						   (uint64_t)row * DRAWS_A_ROW +
							   draw) %
					   EXPERTS);
			bool taken = false;
			for (uint32_t slot = 0; slot < count; slot++)
				taken = taken || picks[row][slot] == expert;
			if (!taken)
				picks[row][count++] = expert;
		}
		for (uint32_t a = 0; a < PAIRS; a++)
			for (uint32_t b = a + 1u; b < PAIRS; b++)
				if (picks[row][b] < picks[row][a]) {
					const uint32_t swap = picks[row][a];
					picks[row][a] = picks[row][b];
					picks[row][b] = swap;
				}
		for (uint32_t slot = 0; slot < PAIRS; slot++)
			weights[row][slot] =
				WEIGHT_LEAST +
				(float)(test_linear_hash(stream ^ WEIGHTS_SALT,
							 row * PAIRS + slot) %
					WEIGHT_STEPS) /
					WEIGHT_STEP_DIVISOR;
	}
}

/* the router's table of an expert set: the routed experts ascending, each run of an expert's pairs in jobs of at most
 * 8, then empty jobs; the jobs used */
static uint32_t jobs_fill(struct expert_job_record *jobs, uint32_t capacity,
			  uint32_t live, uint32_t picks[MOST_ROWS][PAIRS],
			  float weights[MOST_ROWS][PAIRS],
			  uint64_t offsets[EXPERTS][MATRICES])
{
	memset(jobs, 0, sizeof(*jobs) * capacity);
	uint32_t job = 0;
	for (uint32_t expert = 0; expert < EXPERTS && job < capacity;
	     expert++) {
		for (uint32_t row = 0; row < live; row++)
			for (uint32_t slot = 0; slot < PAIRS; slot++) {
				if (picks[row][slot] != expert)
					continue;
				if (jobs[job].row_count == LINEAR_MAXIMUM_ROWS)
					job++;
				if (job >= capacity)
					return job;
				struct expert_job_record *const at = &jobs[job];
				at->gate_offset = offsets[expert][0];
				at->up_offset = offsets[expert][1];
				at->down_offset = offsets[expert][DOWN_MATRIX];
				at->expert = expert;
				at->pair_index[at->row_count] =
					row * PAIRS + slot;
				at->route_weight[at->row_count] =
					weights[row][slot];
				at->row_count++;
			}
		if (job < capacity && jobs[job].row_count != 0)
			job++;
	}
	return job;
}

/* A call's five launches (split: the entries' down width) */
static bool call_prepare(const struct test_linear_card *card,
			 const struct split_case *test,
			 const struct exl3_tc_record *record,
			 uint32_t down_width,
			 struct kernel_launch launches[EXL3_TC_LAUNCHES])
{
	const uint32_t down_bits_x2 = exl3_bits_x2(down_width);
	const struct exl3_tc_entries entries = {
		.codebook = test->codebook,
		.form = test->form,
		.down_bits_x2 = down_bits_x2 != record->bits_x2 ? down_bits_x2 :
								  0u,
		.order = exl3_card_order_of(test->codebook, false)
	};
	return test_linear_expect_status(
		exl3_tc_prepare_entries(
			record, entries, test->forms, &exl3_moe_geometry,
			card->arena_byte_count, &backend_cuda_value, card->card,
			launches),
		STATUS_OK, "a call prepares");
}

/* The prefill form's ranges of a case: S's rows as router picks (every row live), S's experts as the expert table
 * (expert e's matrices, e % EXPERTS's), its workspace */
struct prefill_ranges {
	struct linear_range picked, table, workspace;
};

/* The ranges set aside and filled in the image (before the load); false when they do not fit */
static bool prefill_lay_out(struct test_linear_card *card,
			    const struct split_case *test,
			    uint64_t offsets[EXPERTS][MATRICES],
			    uint32_t picks[MOST_ROWS][PAIRS],
			    float weights[MOST_ROWS][PAIRS],
			    struct prefill_ranges *ranges)
{
	const uint64_t pairs = (uint64_t)test->rows * PAIRS;
	ranges->picked =
		test_linear_card_work(card, pairs * sizeof(struct router_pick));
	ranges->table = test_linear_card_work(
		card, (uint64_t)TABLE_EXPERTS * MATRICES * sizeof(uint64_t));
	ranges->workspace = test_linear_card_work(
		card,
		exl3_tcp_workspace_bytes(test->rows, test->inner, HIDDEN, PAIRS,
					 DS41F_EXL3_TCP_ROUTE_EXPERTS));
	bool passed = test_linear_card_has_room(card);
	for (uint32_t row = 0; row < test->rows && passed; row++)
		for (uint32_t slot = 0; slot < PAIRS && passed; slot++) {
			const struct router_pick pick = { picks[row][slot],
							  weights[row][slot] };
			passed = test_linear_card_put(
				card, ranges->picked,
				((uint64_t)row * PAIRS + slot) * sizeof(pick),
				&pick, sizeof(pick));
		}
	for (uint32_t expert = 0; expert < TABLE_EXPERTS && passed; expert++)
		passed = test_linear_card_put(
			card, ranges->table,
			(uint64_t)expert * MATRICES * sizeof(uint64_t),
			offsets[expert % EXPERTS], MATRICES * sizeof(uint64_t));
	return passed;
}

/* The prefill form's split call over S's experts and rows, its FP32 rows against S's within the bounds */
static bool prefill_case(struct test_linear_card *card,
			 const struct split_case *test,
			 const struct prefill_ranges *ranges,
			 struct linear_range hidden, struct linear_range output,
			 struct linear_range candidate)
{
	bool passed = true;
	const struct linear_range picked = ranges->picked,
				  table = ranges->table,
				  workspace = ranges->workspace;
	const struct exl3_tcp_record record = {
		.picks_offset = picked.byte_offset,
		.expert_offsets_offset = table.byte_offset,
		.hidden_offset = hidden.byte_offset,
		.workspace_offset = workspace.byte_offset,
		.output_offset = candidate.byte_offset,
		.row_count = test->rows,
		.intermediate = test->inner,
		.bits_x2 = exl3_bits_x2(test->gate_width),
		.activation_limit = ACTIVATION_LIMIT
	};
	const struct exl3_tc_entries entries = {
		.codebook = test->codebook,
		.form = EXL3_TC_FORM_F16,
		.down_bits_x2 = exl3_bits_x2(test->down_width),
		.order = exl3_card_order_of(test->codebook, false)
	};
	struct kernel_launch launches[TCP_LAUNCH_MOST];
	uint32_t count = 0;
	passed = passed &&
		 test_linear_expect_status(
			 exl3_tcp_prepare_entries(
				 &record, entries, EXL3_TCP_DEFAULT_FORM,
				 &exl3_moe_geometry, card->arena_byte_count,
				 &backend_cuda_value, card->card, launches,
				 &count),
			 STATUS_OK, "the prefill split call prepares") &&
		 test_linear_card_run(card, launches, count) &&
		 test_linear_card_fetch(card);
	const uint64_t values = (uint64_t)test->live * HIDDEN;
	float *const expected = malloc(values * FLOAT_BYTES),
		     *const actual = malloc(values * FLOAT_BYTES);
	passed = passed && expected != NULL && actual != NULL &&
		 test_linear_card_get(card, output, 0, expected,
				      values * FLOAT_BYTES) &&
		 test_linear_card_get(card, candidate, 0, actual,
				      values * FLOAT_BYTES);
	if (passed) {
		double largest = 0.0, difference = 0.0, squares = 0.0,
		       magnitudes = 0.0;
		for (uint64_t value = 0; value < values; value++) {
			const double gap = fabs((double)actual[value] -
						(double)expected[value]);
			largest = fmax(largest, fabs((double)expected[value]));
			difference = isnan(gap) ? (double)INFINITY :
						  fmax(difference, gap);
			squares += gap * gap;
			magnitudes += (double)expected[value] *
				      (double)expected[value];
		}
		const double relative = largest > 0.0 ? difference / largest :
							difference,
			     rms = magnitudes > 0.0 ?
					   sqrt(squares / magnitudes) :
					   sqrt(squares);
		(void)printf(
			"prefill split call: largest relative difference %.3e, rms relative %.3e\n",
			relative, rms);
		passed = test_linear_expect(
			relative <= MOST_RELATIVE && rms <= MOST_RMS,
			"the prefill split call's rows agree");
	}
	free(expected);
	free(actual);
	return passed;
}

static bool case_run(struct test_linear_card *card,
		     const struct split_case *test, uint64_t stream)
{
	test_linear_context(
		"rows %u (live %u), intermediate %u, widths %u/%u, codebook %u, form %u, forms %u",
		test->rows, test->live, test->inner, test->gate_width,
		test->down_width, test->codebook, test->form,
		(unsigned)test->forms);
	test_linear_card_clear(card);
	const uint32_t pairs = test->rows * PAIRS;
	const uint64_t base = stream * STREAMS_A_CASE;
	const uint64_t split_streams[MATRICES] = { base,
						   base + (uint64_t)EXPERTS *
								   MATRICES,
						   base + (uint64_t)DOWN_MATRIX *
								   EXPERTS *
								   MATRICES },
		       other_streams[MATRICES] = { base + OTHER_GATE_UP,
						   base + OTHER_GATE_UP +
							   (uint64_t)EXPERTS *
								   MATRICES,
						   split_streams[DOWN_MATRIX] };
	static uint64_t split_offsets[EXPERTS][MATRICES],
		a_offsets[EXPERTS][MATRICES], b_offsets[EXPERTS][MATRICES];
	if (!experts_lay_out(card, test->inner, test->gate_width,
			     test->down_width, test->codebook, split_streams,
			     split_offsets) ||
	    !experts_lay_out(card, test->inner, test->gate_width,
			     test->gate_width, test->codebook, split_streams,
			     a_offsets) ||
	    !experts_lay_out(card, test->inner, test->down_width,
			     test->down_width, test->codebook, other_streams,
			     b_offsets))
		return test_linear_expect(false, "room for the experts");
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)test->rows * HIDDEN * BF16_BYTES);
	struct linear_range jobs[MATRICES];
	for (uint32_t set = 0; set < MATRICES; set++)
		jobs[set] = test_linear_card_work(
			card, sizeof(struct expert_job_record) * pairs);
	const struct linear_range workspace = test_linear_card_work(
		card, exl3_tc_workspace_bytes(pairs, test->inner, HIDDEN));
	const struct linear_range output = test_linear_card_work(
		card, (uint64_t)test->rows * HIDDEN * FLOAT_BYTES);
	const struct linear_range candidate = test_linear_card_work(
		card, (uint64_t)test->rows * HIDDEN * FLOAT_BYTES);
	if (!test_linear_card_has_room(card))
		return false;
	struct prefill_ranges prefill = { { 0, 0 }, { 0, 0 }, { 0, 0 } };
	static uint16_t rows[MOST_ROWS * HIDDEN];
	static struct expert_job_record table[MOST_ROWS * PAIRS];
	static uint32_t picks[MOST_ROWS][PAIRS];
	static float weights[MOST_ROWS][PAIRS];
	for (uint32_t row = 0; row < test->rows; row++)
		test_linear_values(rows + (size_t)row * HIDDEN, HIDDEN,
				   stream * DRAWS_A_ROW + row,
				   TEST_LINEAR_VALUES_PLAIN);
	picks_fill(test->live, stream, picks, weights);
	if (test->prefill && (test->live != test->rows ||
			      !prefill_lay_out(card, test, split_offsets, picks,
					       weights, &prefill)))
		return test_linear_expect(
			false,
			"room for the prefill call's picks and table, every row live");
	bool passed = test_linear_card_put(card, hidden, 0, rows,
					   (uint64_t)test->rows * HIDDEN *
						   BF16_BYTES);
	uint64_t (*const offsets[MATRICES])[MATRICES] = { split_offsets,
							  a_offsets,
							  b_offsets };
	for (uint32_t set = 0; set < MATRICES && passed; set++)
		passed = test_linear_expect(jobs_fill(table, pairs, test->live,
						      picks, weights,
						      offsets[set]) < pairs,
					    "the table holds the jobs") &&
			 test_linear_card_put(card, jobs[set], 0, table,
					      sizeof(*table) * pairs);
	passed = passed && test_linear_card_load(card);
	/* S, A and B: the same rows, the same picks, their own experts */
	const uint32_t widths[MATRICES][WIDTHS_A_CALL] = {
		{ test->gate_width, test->down_width },
		{ test->gate_width, test->gate_width },
		{ test->down_width, test->down_width }
	};
	struct kernel_launch launches[MATRICES][EXL3_TC_LAUNCHES];
	for (uint32_t set = 0; set < MATRICES && passed; set++) {
		const struct exl3_tc_record record = {
			.jobs_offset = jobs[set].byte_offset,
			.hidden_offset = hidden.byte_offset,
			.workspace_offset = workspace.byte_offset,
			.output_offset = set == 0 ? output.byte_offset :
						    candidate.byte_offset,
			.row_count = test->rows,
			.job_capacity = pairs,
			.intermediate = test->inner,
			.bits_x2 = exl3_bits_x2(widths[set][0]),
			.activation_limit = ACTIVATION_LIMIT
		};
		passed = call_prepare(card, test, &record, widths[set][1],
				      launches[set]);
	}
	/* S whole; its down operands, their 2^-e and its table */
	const uint64_t down_halves = exl3_tc_part_offset(
			       EXL3_TC_DOWN_HALVES, pairs, test->inner, HIDDEN),
		       down_unscale = exl3_tc_part_offset(EXL3_TC_DOWN_UNSCALE,
							  pairs, test->inner,
							  HIDDEN),
		       by_pair = exl3_tc_part_offset(EXL3_TC_BY_PAIR, pairs,
						     test->inner, HIDDEN);
	const uint64_t halves_bytes = exl3_tc_part_bytes(
		EXL3_TC_DOWN_HALVES, pairs, test->inner, HIDDEN);
	const uint64_t unscale_bytes = exl3_tc_part_bytes(
		EXL3_TC_DOWN_UNSCALE, pairs, test->inner, HIDDEN);
	unsigned char *const split_halves = halves_bytes != 0 ?
						    malloc(halves_bytes) :
						    NULL,
			     *const split_unscale =
				     unscale_bytes != 0 ?
					     malloc(unscale_bytes) :
					     NULL;
	struct exl3_tc_by_pair *const split_pairs =
		pairs != 0 ? malloc(pairs * sizeof(*split_pairs)) : NULL;
	passed = passed && split_halves != NULL && split_unscale != NULL &&
		 split_pairs != NULL &&
		 test_linear_card_run(card, launches[0], EXL3_TC_LAUNCHES) &&
		 test_linear_card_fetch(card) &&
		 test_linear_card_get(card, workspace, down_halves,
				      split_halves, halves_bytes) &&
		 test_linear_card_get(card, workspace, down_unscale,
				      split_unscale, unscale_bytes) &&
		 test_linear_card_get(card, workspace, by_pair, split_pairs,
				      pairs * sizeof(*split_pairs));
	/* S's table: each routed pair's down svh at the down width */
	uint64_t misplaced = 0;
	for (uint32_t row = 0; row < test->live && passed; row++)
		for (uint32_t slot = 0; slot < PAIRS; slot++)
			misplaced +=
				split_pairs[row * PAIRS + slot].svh_offset !=
				split_offsets[picks[row][slot]][DOWN_MATRIX] +
					exl3_code_bytes(
						test->inner, HIDDEN,
						exl3_bits_x2(
							test->down_width)) +
					svh_place(test->inner, HIDDEN,
						  test->codebook);
	passed =
		passed &&
		test_linear_expect(
			misplaced == 0,
			"the split call's table: every routed pair's down svh at the down width");
	/* A: its activation's down operands are S's */
	passed =
		passed &&
		test_linear_card_run(card, launches[SET_A],
				     EXL3_TC_LAUNCHES - DOWN_MATRIX) &&
		test_linear_card_fetch(card) &&
		test_linear_card_expect_bytes(
			card, workspace, down_halves, split_halves,
			halves_bytes,
			"the gate's width's activation: the split call's down operands") &&
		test_linear_card_expect_bytes(
			card, workspace, down_unscale, split_unscale,
			unscale_bytes,
			"the gate's width's activation: the split call's 2^-e");
	/* B: its down products and combine over S's down operands give S's rows */
	passed =
		passed &&
		test_linear_card_run(card, launches[SET_B],
				     EXL3_TC_LAUNCHES - DOWN_MATRIX) &&
		test_linear_card_put(card, workspace, down_halves, split_halves,
				     halves_bytes) &&
		test_linear_card_put(card, workspace, down_unscale,
				     split_unscale, unscale_bytes) &&
		test_linear_card_upload(card, workspace, down_halves,
					halves_bytes) &&
		test_linear_card_upload(card, workspace, down_unscale,
					unscale_bytes) &&
		test_linear_card_run(
			card, launches[SET_B] + EXL3_TC_LAUNCHES - DOWN_MATRIX,
			DOWN_MATRIX) &&
		test_linear_card_fetch(card) &&
		test_linear_card_expect_same(
			card, output, 0, candidate, 0,
			(uint64_t)test->live * HIDDEN * FLOAT_BYTES,
			"the down width's down products and combine: the split call's rows");
	free(split_halves);
	free(split_unscale);
	free(split_pairs);
	return passed &&
	       (!test->prefill ||
		prefill_case(card, test, &prefill, hidden, output, candidate));
}

int main(void)
{
	struct test_linear_card card;
	if (!test_linear_card_open(&card, 0, WORK_CAPACITY, WEIGHTS_CAPACITY))
		return EXIT_FAILURE;
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		(void)case_run(&card, &cases[index], FIRST_STREAM + index);
	test_linear_card_close(&card);
	(void)printf("exl3_tc_split_card_test: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
