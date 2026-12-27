/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_tc_groups_card_test.c: a mixed-width layer's two expert groups (moe_groups.h: the even experts at one
 * width pair, the odd ones at another) on the tensor-core MoE, on one card, as TP4_FITQ's programs run them
 * (ds41f_program_experts.c):
 *   - the decode form: the job table split on the card (moe_group_jobs; each group's table must equal the host's
 *     masked table byte for byte), a call a group at its widths into one workspace, the first's launches before its
 *     combine, the second's keeping the first's pairs (EXL3_TC_KEEP_PAIRS) with the one combine of both: bit for
 *     bit that route over the host's masked tables, which agrees within the tc card test's bounds with each group's
 *     masked call whole, summed (a row routed to one group alone holds zeros in the other group's call);
 *   - the prefill form (exl3_tcp): the picks copied for each group (moe_group_picks: the host's masked picks, the
 *     other group's experts MOE_GROUP_NO_EXPERT), the second group's call whole, the first's whole or in split_overlap
 *     mode 7's halves (the front, then each half's part and that half's add): bit for bit the masked calls summed in
 *     a fixed order (the first group's FP32 rows plus the second's);
 *   - each path twice, the same bits (run-to-run determinism).
 * Cases: FITQ K3 with K2.5 gate and up and K3 down (the test pack's mixed map), at 8 rows (6 live: a thin K5 verify)
 * in F16 and I8X2 and at 64 rows (the prefill form too); a same-width split (both groups K3, v3's layout), whose
 * decode route must equal the one call over every expert bit for bit, its prefill path that call within the bounds
 * (the groups' rows rounded to FP32 apart); and a rotation's width split (one width pair, the second group's experts
 * 128 columns narrower: --exl3_expert_rotation's FITQ layers, ds41f_exl3_tc_narrow_mask), whose decode form runs as
 * its prefill form: each group a whole call at its width over the card's split, the second's sums added into the
 * first's, bit for bit the masked calls summed. It needs the cards free (gpu_run).
 */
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
#include "engine/library/moe/moe_groups.h"
#include "engine/program/step_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"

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
#define WEIGHTS_CAPACITY (1024ull << 20)
#define ACTIVATION_LIMIT 10.0f
#define MOST_RELATIVE \
	2e-2 /* the groups against the one call or the masked calls summed: the tc card test's bounds */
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
#define ROW_SCALE_FRACTION 65536.0f
#define ROW_SCALE_EXPONENT (-7)
#define WEIGHTS_SALT 0x9u
#define DRAWS_A_ROW 1000u
#define WEIGHT_LEAST 0.05f
#define WEIGHT_STEPS 1000u
#define WEIGHT_STEP_DIVISOR 2500.0f
#define MOST_ROWS 64u
#define STREAMS_A_CASE 1000u
#define FIRST_STREAM 71u
#define GROUP_PARITY 2u /* the odd experts: the second group */
#define ONE_GROUP_ROWS \
	2u /* row 0's picks the first group's alone, row 1's the second's */
#define RUNS 2u /* each path twice: the same bits */
#define TCP_SHAPES 2u /* the first group's prefill call whole, then in halves */
#define HALVES 2u /* a mode 7 call's */
#define ODD_EXPERTS \
	0xAAAAAAAAAAAAAAAAull /* a mask word of the second group's experts */
#define WIDTHS_A_GROUP 2u /* its gate and up matrices', its down matrices' */

#define FITQ EXL3_CODEBOOK_FITQ
#define F16 EXL3_TC_FORM_F16
#define I8X2 EXL3_TC_FORM_I8X2
struct groups_case {
	uint32_t rows, live, inner;
	uint32_t widths[MOE_GROUPS]
		       [WIDTHS_A_GROUP]; /* stored widths (exl3_records.h) */
	uint32_t form;
	bool prefill; /* also the prefill form's groups */
	bool one_width; /* both groups at one width: also against the one call */
	bool width_split; /* the second group's intermediate 128 narrower */
};
static const struct groups_case cases[] = {
	{ 8,
	  6,
	  512,
	  { { EXL3_K3, EXL3_K3 }, { EXL3_K2_5, EXL3_K3 } },
	  F16,
	  false,
	  false,
	  false },
	{ 8,
	  6,
	  640,
	  { { EXL3_K3, EXL3_K3 }, { EXL3_K2_5, EXL3_K3 } },
	  I8X2,
	  false,
	  false,
	  false },
	{ 64,
	  64,
	  512,
	  { { EXL3_K3, EXL3_K3 }, { EXL3_K2_5, EXL3_K3 } },
	  F16,
	  true,
	  false,
	  false },
	{ 8,
	  6,
	  512,
	  { { EXL3_K3, EXL3_K3 }, { EXL3_K3, EXL3_K3 } },
	  F16,
	  false,
	  true,
	  false },
	{ 64,
	  64,
	  512,
	  { { EXL3_K3, EXL3_K3 }, { EXL3_K3, EXL3_K3 } },
	  F16,
	  true,
	  true,
	  false },
	{ 8,
	  6,
	  640,
	  { { EXL3_K2_5, EXL3_K3 }, { EXL3_K2_5, EXL3_K3 } },
	  F16,
	  false,
	  false,
	  true },
	{ 8,
	  6,
	  640,
	  { { EXL3_K2_5, EXL3_K3 }, { EXL3_K2_5, EXL3_K3 } },
	  I8X2,
	  false,
	  false,
	  true },
	{ 64,
	  64,
	  640,
	  { { EXL3_K2_5, EXL3_K3 }, { EXL3_K2_5, EXL3_K3 } },
	  F16,
	  true,
	  false,
	  true }
};

static uint32_t group_of(uint32_t expert)
{
	return expert % GROUP_PARITY;
}

/* a group's intermediate: the case's, the second group's of a width split 128 narrower */
static uint32_t inner_of(const struct groups_case *test, uint32_t group)
{
	return test->width_split && group != 0 ?
		       test->inner - DS41F_EXL3_TC_NARROWER :
		       test->inner;
}

static uint64_t matrix_bytes(uint64_t input, uint64_t output, uint32_t width)
{
	return exl3_code_bytes(input, output, exl3_bits_x2(width)) +
	       (input + output) * HALF_BYTES +
	       exl3_row_scale_bytes(FITQ, output);
}

/* random trellis words of the stream; the row scales FP32 positive, svh and suh FP16 of magnitude 1 to 2 and
 * either sign behind them (a card's order, EXL3_INPUT_SCALES_LAST; ds41f_exl3_tc_split_card_test.c's) */
static void matrix_fill(unsigned char *stored, uint64_t input, uint64_t output,
			uint32_t width, uint64_t stream)
{
	const uint64_t trellis = exl3_code_bytes(input, output,
						 exl3_bits_x2(width)),
		       svh = exl3_row_scale_bytes(FITQ, output),
		       suh = svh + output * HALF_BYTES;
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
	     row < exl3_row_scale_bytes(FITQ, output) / FLOAT_BYTES; row++) {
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

/* Each expert's gate, up and down matrices back to back at its group's widths, their offsets [expert][matrix]; false
 * when the weights do not fit */
static bool experts_lay_out(struct test_linear_card *card,
			    const struct groups_case *test, uint64_t stream,
			    uint64_t offsets[EXPERTS][MATRICES])
{
	for (uint32_t expert = 0; expert < EXPERTS; expert++) {
		const uint32_t *const widths = test->widths[group_of(expert)];
		const uint32_t inner = inner_of(test, group_of(expert));
		const uint64_t gate_bytes =
			matrix_bytes(HIDDEN, inner, widths[0]);
		const struct linear_range range = test_linear_card_weights(
			card, DOWN_MATRIX * gate_bytes +
				      matrix_bytes(inner, HIDDEN, widths[1]));
		unsigned char *const stored =
			test_linear_card_writable(card, range);
		if (stored == NULL)
			return false;
		for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
			const bool down = matrix == DOWN_MATRIX;
			offsets[expert][matrix] =
				range.byte_offset + matrix * gate_bytes;
			matrix_fill(stored + matrix * gate_bytes,
				    down ? inner : HIDDEN,
				    down ? HIDDEN : inner, widths[down ? 1 : 0],
				    stream + (uint64_t)expert * MATRICES +
					    matrix);
		}
	}
	return true;
}

/* each live row's six distinct experts, ascending, and their weights; row 0's the first group's alone, row 1's the
 * second's */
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
			if (!taken &&
			    (row >= ONE_GROUP_ROWS || group_of(expert) == row))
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

/* the router's table: the routed experts of the groups in mask (bit g: group g) ascending, each run of an expert's
 * pairs in jobs of at most 8, then empty jobs (every byte zero) to capacity */
static void jobs_fill(struct expert_job_record *jobs, uint32_t capacity,
		      uint32_t live, uint32_t mask,
		      uint32_t picks[MOST_ROWS][PAIRS],
		      float weights[MOST_ROWS][PAIRS],
		      uint64_t offsets[EXPERTS][MATRICES])
{
	memset(jobs, 0, sizeof(*jobs) * capacity);
	uint32_t job = 0;
	for (uint32_t expert = 0; expert < EXPERTS && job < capacity;
	     expert++) {
		if ((mask >> group_of(expert) & 1u) == 0)
			continue;
		for (uint32_t row = 0; row < live; row++)
			for (uint32_t slot = 0; slot < PAIRS; slot++) {
				if (picks[row][slot] != expert)
					continue;
				if (jobs[job].row_count == LINEAR_MAXIMUM_ROWS)
					job++;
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
		if (jobs[job].row_count != 0)
			job++;
	}
}

/* A group's entries: the codebook, the case's form, its down width where it differs */
static struct exl3_tc_entries entries_of(const struct groups_case *test,
					 uint32_t group, uint32_t form)
{
	const uint32_t gate = test->widths[group][0],
		       down = test->widths[group][1];
	return (struct exl3_tc_entries){
		.codebook = FITQ,
		.form = form,
		.down_bits_x2 = down != gate ? exl3_bits_x2(down) : 0u,
		.order = exl3_card_order_of(FITQ, false)
	};
}

/* A decode call over a table into output: whole (its five launches), or a mixed layer's group's
 * (ds41f_program_experts.c): the first's launches before its combine, the second's keeping the first's pairs */
enum tc_part { TC_WHOLE, TC_FIRST_GROUP, TC_SECOND_GROUP };
static bool tc_call(struct test_linear_card *card,
		    const struct groups_case *test, uint32_t group,
		    enum tc_part part, struct linear_range jobs,
		    struct linear_range hidden, struct linear_range workspace,
		    struct linear_range output)
{
	const uint32_t pairs = test->rows * PAIRS;
	const struct exl3_tc_record record = {
		.jobs_offset = jobs.byte_offset,
		.hidden_offset = hidden.byte_offset,
		.workspace_offset = workspace.byte_offset,
		.output_offset = output.byte_offset,
		.row_count = test->rows,
		.job_capacity = pairs,
		.intermediate = inner_of(test, group),
		.bits_x2 = exl3_bits_x2(test->widths[group][0]),
		.activation_limit = ACTIVATION_LIMIT,
		.pass = part == TC_SECOND_GROUP ? EXL3_TC_KEEP_PAIRS : 0u
	};
	struct kernel_launch launches[EXL3_TC_LAUNCHES];
	return test_linear_expect_status(
		       exl3_tc_prepare_entries(
			       &record, entries_of(test, group, test->form),
			       EXL3_TC_DEFAULT_FORMS, &exl3_moe_geometry,
			       card->arena_byte_count, &backend_cuda_value,
			       card->card, launches),
		       STATUS_OK, "a group's call prepares") &&
	       test_linear_card_run(card, launches,
				    part == TC_FIRST_GROUP ?
					    EXL3_TC_COMBINE_LAUNCH :
					    EXL3_TC_LAUNCHES);
}

/* The decode form's groups over their tables into output: the first group's call, then the second's */
static bool tc_groups(struct test_linear_card *card,
		      const struct groups_case *test,
		      const struct linear_range jobs[MOE_GROUPS],
		      struct linear_range hidden, struct linear_range workspace,
		      struct linear_range output)
{
	return tc_call(card, test, 0, TC_FIRST_GROUP, jobs[0], hidden,
		       workspace, output) &&
	       tc_call(card, test, 1, TC_SECOND_GROUP, jobs[1], hidden,
		       workspace, output);
}

/* moe_rows_add over rows [first, first + rows) of sums and addend */
static bool rows_add(struct test_linear_card *card, struct linear_range sums,
		     struct linear_range addend, uint32_t first, uint32_t rows);

/* A width split's decode form (ds41f_program_experts.c's rotation groups): each group a whole call at its width over
 * its table, the first's into output, the second's into sums, then added into the first's */
static bool
tc_width_groups(struct test_linear_card *card, const struct groups_case *test,
		const struct linear_range jobs[MOE_GROUPS],
		struct linear_range hidden, struct linear_range workspace,
		struct linear_range output, struct linear_range sums)
{
	return tc_call(card, test, 0, TC_WHOLE, jobs[0], hidden, workspace,
		       output) &&
	       tc_call(card, test, 1, TC_WHOLE, jobs[1], hidden, workspace,
		       sums) &&
	       rows_add(card, output, sums, 0, test->rows);
}

/* moe_rows_add over rows [first, first + rows) of sums and addend */
static bool rows_add(struct test_linear_card *card, struct linear_range sums,
		     struct linear_range addend, uint32_t first, uint32_t rows)
{
	const uint64_t row_bytes = (uint64_t)HIDDEN * FLOAT_BYTES;
	const struct moe_rows_add_description add = {
		{ sums.byte_offset + first * row_bytes, rows * row_bytes },
		{ addend.byte_offset + first * row_bytes, rows * row_bytes },
		(uint64_t)rows * HIDDEN
	};
	struct kernel_launch launch;
	return test_linear_expect_status(
		       moe_rows_add_prepare(&add, card->arena_byte_count,
					    &backend_cuda_value, card->card,
					    &launch),
		       STATUS_OK, "the add prepares") &&
	       test_linear_card_run(card, &launch, 1);
}

/* The prefill form's call of a group over picks into output: whole, or with halves (mode 7) its front, then each
 * half's part followed by that half's add of addend's rows */
static bool tcp_call(struct test_linear_card *card,
		     const struct groups_case *test, uint32_t group,
		     struct linear_range picks, struct linear_range table,
		     struct linear_range hidden, struct linear_range workspace,
		     struct linear_range output, bool halves,
		     struct linear_range addend)
{
	const uint32_t half_rows = halves ? test->rows / HALVES : 0u;
	const struct exl3_tcp_record record = {
		.picks_offset = picks.byte_offset,
		.expert_offsets_offset = table.byte_offset,
		.hidden_offset = hidden.byte_offset,
		.workspace_offset = workspace.byte_offset,
		.output_offset = output.byte_offset,
		.row_count = test->rows,
		.intermediate = inner_of(test, group),
		.bits_x2 = exl3_bits_x2(test->widths[group][0]),
		.activation_limit = ACTIVATION_LIMIT,
		.half_rows = half_rows
	};
	struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
	uint32_t count = 0;
	bool passed = test_linear_expect_status(
		exl3_tcp_prepare_entries(
			&record, entries_of(test, group, F16),
			EXL3_TCP_DEFAULT_FORM, &exl3_moe_geometry,
			card->arena_byte_count, &backend_cuda_value, card->card,
			launches, &count),
		STATUS_OK, "a group's prefill call prepares");
	if (!halves)
		return passed && test_linear_card_run(card, launches, count);
	const uint32_t front =
		count - EXL3_TCP_PART_LAUNCHES - EXL3_TCP_SECOND_PART_LAUNCHES;
	return passed && test_linear_card_run(card, launches, front) &&
	       test_linear_card_run(card, launches + front,
				    EXL3_TCP_PART_LAUNCHES) &&
	       rows_add(card, output, addend, 0, half_rows) &&
	       test_linear_card_run(card,
				    launches + front + EXL3_TCP_PART_LAUNCHES,
				    EXL3_TCP_SECOND_PART_LAUNCHES) &&
	       rows_add(card, output, addend, half_rows,
			test->rows - half_rows);
}

/* A range's bytes zero on the card (an output before a path writes it) */
static bool range_clear(struct test_linear_card *card,
			struct linear_range range)
{
	unsigned char *const zeros = calloc(1, range.byte_count);
	const bool passed =
		zeros != NULL &&
		test_linear_card_put(card, range, 0, zeros, range.byte_count) &&
		test_linear_card_upload(card, range, 0, range.byte_count);
	free(zeros);
	return passed;
}

/* The live rows of a range (fetched) against expected, bit for bit */
static bool rows_expect(const struct test_linear_card *card,
			const struct groups_case *test,
			struct linear_range range, const float *expected,
			const char *what)
{
	return test_linear_card_expect_bytes(
		card, range, 0, expected,
		(uint64_t)test->live * HIDDEN * FLOAT_BYTES, what);
}

/* The live rows of two groups' ranges summed on the host in the fixed order (the first's plus the second's), and
 * each one-group row of the other group's range zero; false when they cannot be read */
static bool rows_sum(const struct test_linear_card *card,
		     const struct groups_case *test,
		     const struct linear_range groups[MOE_GROUPS], float *sums)
{
	const uint64_t values = (uint64_t)test->live * HIDDEN;
	float *const second = malloc(values * FLOAT_BYTES);
	bool passed = sums != NULL && second != NULL &&
		      test_linear_card_get(card, groups[0], 0, sums,
					   values * FLOAT_BYTES) &&
		      test_linear_card_get(card, groups[1], 0, second,
					   values * FLOAT_BYTES);
	uint64_t stray = 0;
	for (uint64_t value = 0; passed && value < values; value++) {
		const uint64_t row = value / HIDDEN;
		stray += row < ONE_GROUP_ROWS &&
					 (row == 0 ? second[value] :
						     sums[value]) != 0.0f ?
				 1u :
				 0u;
		sums[value] = sums[value] + second[value];
	}
	free(second);
	return passed &&
	       test_linear_expect(
		       stray == 0,
		       "a row routed to one group alone: zeros in the other group's call");
}

/* A path's rows against a reference's within the bounds */
static bool bounds_expect(const struct groups_case *test, const float *actual,
			  const float *reference, const char *what)
{
	double largest = 0.0, difference = 0.0, squares = 0.0, magnitudes = 0.0;
	for (uint64_t value = 0; value < (uint64_t)test->live * HIDDEN;
	     value++) {
		const double gap =
			fabs((double)actual[value] - (double)reference[value]);
		largest = fmax(largest, fabs((double)reference[value]));
		difference = isnan(gap) ? (double)INFINITY :
					  fmax(difference, gap);
		squares += gap * gap;
		magnitudes +=
			(double)reference[value] * (double)reference[value];
	}
	const double relative = largest > 0.0 ? difference / largest :
						difference,
		     rms = magnitudes > 0.0 ? sqrt(squares / magnitudes) :
					      sqrt(squares);
	(void)printf(
		"%s: largest relative difference %.3e, rms relative %.3e\n",
		what, relative, rms);
	return test_linear_expect(relative <= MOST_RELATIVE && rms <= MOST_RMS,
				  what);
}

static bool case_run(struct test_linear_card *card,
		     const struct groups_case *test, uint64_t stream)
{
	test_linear_context(
		"rows %u (live %u), intermediate %u/%u, widths %u/%u and %u/%u, form %u",
		test->rows, test->live, test->inner, inner_of(test, 1),
		test->widths[0][0], test->widths[0][1], test->widths[1][0],
		test->widths[1][1], test->form);
	test_linear_card_clear(card);
	const uint32_t pairs = test->rows * PAIRS;
	const uint64_t row_bytes = (uint64_t)test->rows * HIDDEN * FLOAT_BYTES,
		       job_bytes = sizeof(struct expert_job_record) * pairs,
		       pick_bytes = sizeof(struct router_pick) * pairs;
	static uint64_t offsets[EXPERTS][MATRICES];
	if (!experts_lay_out(card, test, stream * STREAMS_A_CASE, offsets))
		return test_linear_expect(false, "room for the experts");
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)test->rows * HIDDEN * BF16_BYTES);
	/* the whole table, the host's masked tables, the card's split; the picks likewise */
	const struct linear_range jobs = test_linear_card_work(card, job_bytes),
				  picked = test_linear_card_work(card,
								 pick_bytes),
				  table = test_linear_card_work(
					  card, (uint64_t)TABLE_EXPERTS *
							MATRICES *
							sizeof(uint64_t));
	struct linear_range masked_jobs[MOE_GROUPS], split_jobs[MOE_GROUPS],
		masked_picks[MOE_GROUPS], split_picks[MOE_GROUPS],
		masked_rows[MOE_GROUPS];
	for (uint32_t group = 0; group < MOE_GROUPS; group++) {
		masked_jobs[group] = test_linear_card_work(card, job_bytes);
		split_jobs[group] = test_linear_card_work(card, job_bytes);
		masked_picks[group] = test_linear_card_work(card, pick_bytes);
		split_picks[group] = test_linear_card_work(card, pick_bytes);
		masked_rows[group] = test_linear_card_work(card, row_bytes);
	}
	const struct linear_range
		workspace = test_linear_card_work(
			card,
			exl3_tc_workspace_bytes(pairs, test->inner, HIDDEN)),
		tcp_workspace = test_linear_card_work(
			card, exl3_tcp_workspace_bytes(
				      test->rows, test->inner, HIDDEN, PAIRS,
				      DS41F_EXL3_TCP_ROUTE_EXPERTS)),
		output = test_linear_card_work(card, row_bytes),
		sums = test_linear_card_work(card, row_bytes),
		one = test_linear_card_work(card, row_bytes);
	if (!test_linear_card_has_room(card))
		return false;
	static uint16_t rows[MOST_ROWS * HIDDEN];
	static struct expert_job_record host_jobs[MOST_ROWS * PAIRS];
	static struct router_pick host_picks[MOST_ROWS * PAIRS];
	static uint32_t picks[MOST_ROWS][PAIRS];
	static float weights[MOST_ROWS][PAIRS];
	for (uint32_t row = 0; row < test->rows; row++)
		test_linear_values(rows + (size_t)row * HIDDEN, HIDDEN,
				   stream * DRAWS_A_ROW + row,
				   TEST_LINEAR_VALUES_PLAIN);
	picks_fill(test->live, stream, picks, weights);
	bool passed = test_linear_card_put(card, hidden, 0, rows,
					   (uint64_t)test->rows * HIDDEN *
						   BF16_BYTES);
	const uint32_t both = (1u << MOE_GROUPS) - 1u;
	jobs_fill(host_jobs, pairs, test->live, both, picks, weights, offsets);
	passed = passed &&
		 test_linear_card_put(card, jobs, 0, host_jobs, job_bytes);
	for (uint32_t group = 0; group < MOE_GROUPS && passed; group++) {
		jobs_fill(host_jobs, pairs, test->live, 1u << group, picks,
			  weights, offsets);
		passed = test_linear_card_put(card, masked_jobs[group], 0,
					      host_jobs, job_bytes);
	}
	/* the picks (every row live in a prefill case), each group's masked copy, the expert table */
	static struct router_pick group_picks[MOE_GROUPS][MOST_ROWS * PAIRS];
	for (uint32_t pair = 0; pair < pairs; pair++) {
		const uint32_t row = pair / PAIRS, slot = pair % PAIRS;
		host_picks[pair] = (struct router_pick){
			row < test->live ? picks[row][slot] : 0u,
			row < test->live ? weights[row][slot] : 0.0f
		};
		for (uint32_t group = 0; group < MOE_GROUPS; group++)
			group_picks[group][pair] = (struct router_pick){
				group_of(host_picks[pair].expert) == group ?
					host_picks[pair].expert :
					MOE_GROUP_NO_EXPERT,
				host_picks[pair].route_weight
			};
	}
	passed = passed &&
		 test_linear_card_put(card, picked, 0, host_picks, pick_bytes);
	for (uint32_t group = 0; group < MOE_GROUPS && passed; group++)
		passed = test_linear_card_put(card, masked_picks[group], 0,
					      group_picks[group], pick_bytes);
	for (uint32_t expert = 0; expert < TABLE_EXPERTS && passed; expert++)
		passed = test_linear_card_put(
			card, table,
			(uint64_t)expert * MATRICES * sizeof(uint64_t),
			offsets[expert % EXPERTS], MATRICES * sizeof(uint64_t));
	passed = passed && test_linear_card_load(card);
	uint64_t mask[MOE_GROUP_MASK_WORDS];
	for (uint32_t word = 0; word < MOE_GROUP_MASK_WORDS; word++)
		mask[word] = ODD_EXPERTS;
	/* a width split: the four-way rotation's records whose odd experts are narrow, the builder's mask */
	uint64_t narrow[MOE_GROUP_MASK_WORDS];
	ds41f_exl3_tc_narrow_mask(DS41F_EXL3_TC_FOUR_WAY_ODD_NARROW,
				  MOE_GROUP_MASK_WORDS *
					  DS41F_EXL3_TC_MASK_WORD_BITS,
				  narrow, MOE_GROUP_MASK_WORDS);
	passed = passed &&
		 (!test->width_split ||
		  test_linear_expect(
			  memcmp(narrow, mask, sizeof(mask)) == 0,
			  "the rotation's narrow mask: the odd experts"));
	/* the decode form: each group's masked call, summed on the host */
	const uint64_t values = (uint64_t)test->live * HIDDEN;
	float *const expected = malloc(values * FLOAT_BYTES),
		     *const actual = malloc(values * FLOAT_BYTES),
		     *const single = malloc(values * FLOAT_BYTES);
	if (expected == NULL || actual == NULL || single == NULL) {
		free(expected);
		free(actual);
		free(single);
		return test_linear_expect(false, "room for the host rows");
	}
	/* the decode form: each group's masked call whole, summed on the host; the groups' route over the masked
	 * tables (the reference) within the bounds of that sum */
	for (uint32_t group = 0; group < MOE_GROUPS && passed; group++)
		passed = tc_call(card, test, group, TC_WHOLE,
				 masked_jobs[group], hidden, workspace,
				 masked_rows[group]);
	passed =
		passed && test_linear_card_fetch(card) &&
		rows_sum(card, test, masked_rows,
			 test->width_split ? expected : single) &&
		(test->width_split ||
		 (tc_groups(card, test, masked_jobs, hidden, workspace, sums) &&
		  test_linear_card_fetch(card) &&
		  test_linear_card_get(card, sums, 0, expected,
				       values * FLOAT_BYTES) &&
		  bounds_expect(
			  test, expected, single,
			  "the decode form's groups against the masked calls summed")));
	/* the programs' path: the split, the groups' route; twice, each into a cleared output */
	struct moe_group_jobs_description split = { .jobs = jobs,
						    .job_count = pairs };
	memcpy(split.group_jobs, split_jobs, sizeof(split.group_jobs));
	memcpy(split.mask, mask, sizeof(split.mask));
	struct kernel_launch split_launch;
	passed = passed &&
		 test_linear_expect_status(
			 moe_group_jobs_prepare(&split, card->arena_byte_count,
						&backend_cuda_value, card->card,
						&split_launch),
			 STATUS_OK, "the job split prepares");
	for (uint32_t run = 0; run < RUNS && passed; run++) {
		passed =
			range_clear(card, output) &&
			test_linear_card_run(card, &split_launch, 1) &&
			(test->width_split ?
				 tc_width_groups(card, test, split_jobs, hidden,
						 workspace, output, sums) :
				 tc_groups(card, test, split_jobs, hidden,
					   workspace, output)) &&
			test_linear_card_fetch(card);
		for (uint32_t group = 0; group < MOE_GROUPS && passed; group++)
			passed = test_linear_card_expect_same(
				card, split_jobs[group], 0, masked_jobs[group],
				0, job_bytes,
				"the card's split: each group's table the host's masked one");
		passed =
			passed &&
			rows_expect(
				card, test, output, expected,
				test->width_split ?
					"the decode form's width groups: the masked calls summed" :
					"the decode form's groups: the route over the masked tables");
	}
	if (passed && test->one_width)
		passed =
			tc_call(card, test, 0, TC_WHOLE, jobs, hidden,
				workspace, one) &&
			test_linear_card_fetch(card) &&
			rows_expect(
				card, test, one, expected,
				"the decode form's same-width split: the one call's bits");
	/* the prefill form: each group's masked call, summed; the picks copied, the second whole, the first whole or in
	 * halves; twice */
	struct moe_group_picks_description copies = { .picks = picked,
						      .pick_count = pairs };
	memcpy(copies.group_picks, split_picks, sizeof(copies.group_picks));
	memcpy(copies.mask, mask, sizeof(copies.mask));
	struct kernel_launch copy_launch;
	for (uint32_t group = 0; group < MOE_GROUPS && passed && test->prefill;
	     group++)
		passed = tcp_call(card, test, group, masked_picks[group], table,
				  hidden, tcp_workspace, masked_rows[group],
				  false, sums);
	passed = passed &&
		 (!test->prefill ||
		  (test_linear_card_fetch(card) &&
		   rows_sum(card, test, masked_rows, expected) &&
		   test_linear_expect_status(
			   moe_group_picks_prepare(&copies,
						   card->arena_byte_count,
						   &backend_cuda_value,
						   card->card, &copy_launch),
			   STATUS_OK, "the picks' copies prepare")));
	for (uint32_t run = 0;
	     run < RUNS * TCP_SHAPES && passed && test->prefill; run++) {
		const bool halves = run % TCP_SHAPES != 0;
		passed = test_linear_card_run(card, &copy_launch, 1) &&
			 tcp_call(card, test, 1, split_picks[1], table, hidden,
				  tcp_workspace, sums, false, sums) &&
			 tcp_call(card, test, 0, split_picks[0], table, hidden,
				  tcp_workspace, output, halves, sums) &&
			 (halves ||
			  rows_add(card, output, sums, 0, test->rows)) &&
			 test_linear_card_fetch(card);
		for (uint32_t group = 0; group < MOE_GROUPS && passed; group++)
			passed = test_linear_card_expect_same(
				card, split_picks[group], 0,
				masked_picks[group], 0, pick_bytes,
				"the card's copies: each group's picks the host's masked ones");
		passed =
			passed &&
			rows_expect(
				card, test, output, expected,
				halves ?
					"the prefill form's groups in halves: the masked calls summed" :
					"the prefill form's groups: the masked calls summed");
	}
	if (passed && test->prefill && test->one_width)
		passed =
			tcp_call(card, test, 0, picked, table, hidden,
				 tcp_workspace, one, false, sums) &&
			test_linear_card_fetch(card) &&
			test_linear_card_get(card, one, 0, single,
					     values * FLOAT_BYTES) &&
			test_linear_card_get(card, output, 0, actual,
					     values * FLOAT_BYTES) &&
			bounds_expect(
				test, actual, single,
				"the prefill form's same-width split against the one call");
	free(expected);
	free(actual);
	free(single);
	return passed;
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
	(void)printf("exl3_tc_groups_card_test: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
