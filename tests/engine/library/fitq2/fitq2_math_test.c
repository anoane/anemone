/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_math_test.c: the arithmetic the FITQ 2.0 kernels and their host reference share (fitq2_math.h), and what the
 * launches' prepare asks of a layer (fitq2_moe.h).
 *   - The transform is the 128 x 128 Hadamard matrix of signs (-1)^bits(i and j).
 *   - Steps: a power of two, no less than the quotient and less than twice it, every code within 127; a block of
 *     zeros: the least step and codes 0; a block below the floor and one whose step is the floor.
 *   - Quanta: every k of a normed row, 0 to 8 from the floor to the largest step, and of any other, 7 down to 0, and 0
 *     below that, where every value is under half of the row's largest step.
 *   - Which sums are wide: of the fifteen codes and plain8, fq5, fq5p5, fq6 and plain8, for a normed row and for down's
 *     2,304 inputs; the bound is the code table's own largest |2 value - centre_x2|.
 *   - The worst rows a code allows, in 32 bits against 64: a row with its own unit, every code at 127, every weight at
 *     its largest, every k at 7, and the same with signs that alternate by block; the worst row of a norm (one heavy
 *     weight a block, the row's power on these inputs alone, every weight of the matrix along it). The narrow codes
 *     give the same number and the same output; the wide ones' down sum leaves 32 bits, so none is wide for nothing.
 *   - The exponential within 1.5 units in the last place of the double one, the hidden value within 4e-7 of its own.
 *   - A layer's floor holds for the row of a norm that makes a block's transform largest.
 *   - Prepare refuses a floor of 0 or that is no power of two, rows, slices and codes it has no launches for, short
 *     ranges.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/library/fitq2/fitq2_chunk_records.h"
#include "engine/library/fitq2/fitq2_math.h"
#include "engine/library/fitq2/fitq2_moe.h"
#include "engine/library/moe/moe_dispatch_records.h"

#define BLOCK FITQ2_BLOCK
#define DRAWS 200000u
#define NORMS 64u
#define HIDDEN 5120u
#define ROUTES 6u
#define SLICE 640u
#define LARGEST_CODE 127
#define PLAIN8_CENTRE_X2 256
#define EXP_STEPS 2000000u
#define EXP_MOST_ULPS 1.5
#define HIDDEN_MOST_ERROR 4e-7
#define LIMIT 10.0f
#define MULTIPLIER 6364136223846793005ull
#define INCREMENT 1442695040888963407ull
#define DRAW_SHIFT 33u
#define DRAW_SPAN 2147483648.0 /* 2^31 */
#define EXPONENTS 40u
#define CODES (FITQ2_CODES + 1u) /* plain8 behind them */
#define DOWN_INPUTS 2304u
#define FOUR_USERS_ROWS 24u /* a wide step's */
#define HALF_STEP 0.5f
#define EVEN_CHANCE 0.5
#define WHOLE_SPAN 1024.0 /* whole numbers of -512 to 511 */
#define TWICE 2
#define ROUNDED_BELOW (1.0 - 0x1p-24)
#define EXACT_STEP 0x1p-3f
#define UNDER_FLOOR 0x1p-4f /* a block's peak over the floor's */
#define UNDER_FLOOR_CODE 8 /* 127 / 2^4, to the nearest even */
#define SUM_UNIT 0x1p-9f
#define SUM_ROW_SCALE 0x1.5p-3f
#define UP_MOST 12.0 /* beyond the limit on both sides */
#define LEAST_HIDDEN 1e-30
#define UNLIMITED 20.0f
#define FLOORS_A_STEP 0x1p8
#define ARENA_BYTES (1ull << 32)
#define A_KERNEL 7u
#define PLAIN_LAUNCHES 4u
#define PRO_LAUNCHES 3u
#define CHUNK_LAUNCHES 4u /* of codes that lie in one set */
#define GATE_UP_LAUNCH 1u
#define DOWN_LAUNCH 2u
#define OUTER_LAUNCHES 2u /* the operands and the sums */
#define LONG_CHUNK_LAUNCHES 6u /* long tiles and short ones apart */
#define LONG_DOWN_LAUNCH 3u
#define CHUNK_ROWS 4096u
#define TALL_ROWS 3072u
#define NARROW_SLICE 512u
#define RANGE_ALIGNMENT 256u
#define SCRATCH_AT (1ull << 26)
/* the prepared step's ranges */
#define HIDDEN_AT (1ull << 16)
#define SIGNS_AT (1ull << 17)
#define OUTPUT_AT (1ull << 18)
#define WORKSPACE_AT (1ull << 20)

static int failures;
static void expect(bool holds, const char *what)
{
	if (!holds) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}
static uint64_t state = 1;
static double drawn(void) /* 0 to 1 */
{
	state = state * MULTIPLIER + INCREMENT;
	return (double)(state >> DRAW_SHIFT) / DRAW_SPAN;
}
/* either sign, a magnitude from 2^-EXPONENTS to 1 */
static float drawn_value(void)
{
	const double sign = drawn() < EVEN_CHANCE ? -1.0 : 1.0;
	return (float)(sign * exp2(-(double)EXPONENTS * drawn()));
}

static void transform_case(void)
{
	float values[BLOCK], out[BLOCK];
	for (uint32_t at = 0; at < BLOCK; at++)
		out[at] = values[at] =
			(float)floor(drawn() * WHOLE_SPAN - WHOLE_SPAN / TWICE);
	fitq2_transform(out);
	bool same = true;
	for (uint32_t i = 0; i < BLOCK; i++) {
		float sum = 0.0f;
		for (uint32_t j = 0; j < BLOCK; j++)
			sum += (__builtin_popcount(i & j) & 1) != 0 ?
				       -values[j] :
				       values[j];
		same = same && sum == out[i];
	}
	expect(same, "the transform is the Hadamard matrix's");
}

static bool is_power_of_two(float value)
{
	return (fitq2_bits_of(value) & FITQ2_FRACTION_FIELD) == 0;
}

static void step_cases(void)
{
	bool holds = true;
	for (uint32_t draw = 0; draw < DRAWS; draw++) {
		const float peak = fabsf(drawn_value()),
			    step = fitq2_step(peak, 0.0f);
		const double quotient =
			fmax((double)peak, (double)FITQ2_LEAST_PEAK) /
			(double)FITQ2_MOST_CODE;
		holds = holds && is_power_of_two(step) &&
			(double)step >= quotient * ROUNDED_BELOW &&
			(double)step < TWICE * quotient &&
			fitq2_code_of_value(peak, 1.0f / step) <=
				LARGEST_CODE &&
			fitq2_code_of_value(-peak, 1.0f / step) >=
				-LARGEST_CODE;
	}
	expect(holds,
	       "a step is a power of two, its size and the codes' range");
	expect(fitq2_step(FITQ2_MOST_CODE * EXACT_STEP, 0.0f) == EXACT_STEP,
	       "a quotient that is a power of two is the step");
	float zeros[BLOCK] = { 0 }, small[BLOCK];
	int8_t codes[BLOCK];
	int32_t sum = 1;
	const float least = fitq2_step(0.0f, 0.0f);
	bool is_zero = fitq2_block_codes(zeros, 0.0f, codes, &sum) == least &&
		       sum == 0;
	for (uint32_t at = 0; at < BLOCK; at++)
		is_zero = is_zero && codes[at] == 0;
	expect(is_zero, "a block of zeros: the least step, codes 0");
	/* under the floor by 2^4: the floor is its step, its codes small */
	const float floor = fitq2_step_floor(1.0f);
	for (uint32_t at = 0; at < BLOCK; at++)
		small[at] = (at & 1u) != 0 ?
				    -floor * FITQ2_MOST_CODE * UNDER_FLOOR :
				    floor * FITQ2_MOST_CODE * UNDER_FLOOR;
	expect(fitq2_block_codes(small, floor, codes, &sum) == floor &&
		       codes[0] == UNDER_FLOOR_CODE &&
		       codes[1] == -UNDER_FLOOR_CODE && sum == 0,
	       "a block below the floor takes the floor as its step");
	small[0] = floor * FITQ2_MOST_CODE;
	expect(fitq2_block_codes(small, floor, codes, &sum) == floor &&
		       codes[0] == LARGEST_CODE,
	       "a block whose own step is the floor");
}

static void quantum_cases(void)
{
	bool whole = true, is_down_whole = true, is_small = true;
	uint32_t normed_seen = 0, down_seen = 0;
	for (uint32_t draw = 0; draw < DRAWS; draw++) {
		const float bound = fabsf(drawn_value()),
			    floor = fitq2_step_floor(bound),
			    peak = fabsf(drawn_value()) * bound,
			    step = fitq2_step(peak, floor);
		const int32_t quantum = fitq2_quantum(step, floor);
		whole = whole && quantum >= 1 &&
			quantum <= 1 << FITQ2_NORMED_SHIFT &&
			(double)quantum * (double)floor == (double)step;
		normed_seen |= (uint32_t)quantum;
		const float largest = fitq2_step(bound, 0.0f),
			    unit = fitq2_unit(largest),
			    own = fitq2_step(peak, 0.0f);
		const int32_t down = fitq2_quantum(own, unit);
		is_down_whole = is_down_whole && down <= 1 << FITQ2_ROW_SHIFT &&
				(own < unit ? down == 0 :
					      (double)down * (double)unit ==
						      (double)own);
		is_small = is_small &&
			   (down != 0 || peak < HALF_STEP * largest);
		down_seen |= (uint32_t)down;
	}
	expect(whole && normed_seen == (TWICE << FITQ2_NORMED_SHIFT) - 1u,
	       "a normed row's quanta are 2^0 to 2^8, every one seen");
	expect(is_down_whole && down_seen == (TWICE << FITQ2_ROW_SHIFT) - 1u,
	       "another row's quanta are 2^7 down to 2^0, then 0, every one seen");
	expect(is_small,
	       "a block that counts 0 is under half of the largest step");
	const float unit = fitq2_step_floor(1.0f),
		    last = fitq2_power_shifted(
			    unit, (int32_t)FITQ2_QUANTUM_SHIFTS - 1);
	expect(fitq2_quantum(last, unit) == 1 << (FITQ2_QUANTUM_SHIFTS - 1u) &&
		       fitq2_quantum(TWICE * last, unit) == 0 &&
		       fitq2_quantum(fitq2_step(INFINITY, unit), unit) == 0,
	       "past an int32's binades, as a step that is not finite, 0");
}

/* A code's largest |2 value - centre_x2|: over the values it has, from the decoder's table */
static uint32_t largest_of(uint32_t code)
{
	if (code == FITQ2_CODES)
		return PLAIN8_CENTRE_X2;
	const struct fitq2_code_shape *const shape = fitq2_code_shape(code);
	const int32_t above = TWICE * (int32_t)shape->most - shape->centre_x2;
	return (uint32_t)(above > shape->centre_x2 ? above : shape->centre_x2);
}

/* Blocks of 128 inputs, each at quantum x (2 S - centre_x2 T): in 32 bits as the narrow kernels, and in 64 */
static bool sums_agree(const int32_t *quanta, const int32_t *twice,
		       uint32_t blocks, int64_t *wide_out)
{
	uint32_t narrow = 0;
	int64_t wide = 0;
	for (uint32_t block = 0; block < blocks; block++) {
		narrow = fitq2_sum_add(narrow, quanta[block], twice[block]);
		wide += (int64_t)quanta[block] * twice[block];
	}
	*wide_out = wide;
	return (int64_t)(int32_t)narrow == wide &&
	       fitq2_output((int32_t)narrow, SUM_UNIT, SUM_ROW_SCALE) ==
		       fitq2_wide_output(wide, SUM_UNIT, SUM_ROW_SCALE);
}

static void worst_row_cases(uint32_t code)
{
	const uint32_t most = largest_of(code), blocks = DOWN_INPUTS / BLOCK;
	const bool is_wide = code >= FITQ2_FQ5;
	expect(fitq2_normed_sum_is_wide(most) == is_wide &&
		       fitq2_row_sum_is_wide(most, DOWN_INPUTS) == is_wide,
	       "the wide sums are those of fq5, fq5p5, fq6 and plain8");
	int32_t quanta[HIDDEN / BLOCK], twice[HIDDEN / BLOCK];
	int64_t sum = 0;
	/* a row with its own unit: one sign, then alternating */
	for (int32_t other = 1; other >= -1; other -= TWICE) {
		for (uint32_t block = 0; block < blocks; block++) {
			quanta[block] = 1 << FITQ2_ROW_SHIFT;
			twice[block] = (int32_t)(most * LARGEST_CODE * BLOCK) *
				       ((block & 1u) != 0 ? other : 1);
		}
		const bool agree = sums_agree(quanta, twice, blocks, &sum);
		expect(agree || (is_wide && other == 1),
		       "down's worst row is the same in 32 bits");
		expect(other == -1 || !is_wide || sum > INT32_MAX,
		       "a wide code's worst row needs more");
	}
	/* a norm's: a weight of 1 a block, the others 0, the row's power on them: x w = sqrt(128), and the block's
	 * transform is that value 128 times */
	static float weights[HIDDEN];
	memset(weights, 0, sizeof(weights));
	for (uint32_t first = 0; first < HIDDEN; first += BLOCK)
		weights[first] = 1.0f;
	const float floor = fitq2_moe_step_floor(weights, HIDDEN);
	float values[BLOCK] = { sqrtf((float)BLOCK) };
	int8_t codes[BLOCK];
	int32_t code_sum = 0;
	fitq2_transform(values);
	const float step = fitq2_block_codes(values, floor, codes, &code_sum);
	for (uint32_t block = 0; block < HIDDEN / BLOCK; block++) {
		quanta[block] = fitq2_quantum(step, floor);
		twice[block] = (int32_t)most * code_sum;
	}
	const bool agree = sums_agree(quanta, twice, HIDDEN / BLOCK, &sum);
	expect(agree || is_wide, "a norm's worst row is the same in 32 bits");
	expect(sum > 0 && (uint64_t)sum <= FITQ2_NORMED_SUM_MOST(most),
	       "a norm's worst row is within the bound");
}

static void activation_cases(void)
{
	double worst = 0.0, hidden_worst = 0.0;
	for (uint32_t step = 0; step <= EXP_STEPS; step++) {
		const float x = (float)(-(double)FITQ2_EXP_MOST +
					TWICE * (double)FITQ2_EXP_MOST * step /
						EXP_STEPS);
		const double exact = exp((double)x);
		const float rounded = (float)exact;
		const double ulp =
			(double)nextafterf(rounded, INFINITY) - (double)rounded;
		worst = fmax(worst, fabs((double)fitq2_exp(x) - exact) / ulp);
		const float up = (float)((drawn() * TWICE - 1.0) * UP_MOST);
		const double gated = fmin((double)x, (double)LIMIT),
			     upped = fmax(fmin((double)up, (double)LIMIT),
					  -(double)LIMIT),
			     hidden = gated / (1.0 + exp(-gated)) * upped;
		if (gated > -(double)FITQ2_EXP_MOST)
			hidden_worst =
				fmax(hidden_worst,
				     fabs((double)fitq2_hidden(x, up, LIMIT) -
					  hidden) /
					     fmax(fabs(hidden), LEAST_HIDDEN));
	}
	(void)printf(
		"exponential: %.3f units in the last place at most; hidden value: %.2e of itself\n",
		worst, hidden_worst);
	expect(worst <= EXP_MOST_ULPS, "the exponential's error");
	expect(hidden_worst <= HIDDEN_MOST_ERROR, "the hidden value's error");
	expect(fitq2_hidden(UNLIMITED, -UNLIMITED, 0.0f) ==
		       UNLIMITED / (1.0f + fitq2_exp(-UNLIMITED)) * -UNLIMITED,
	       "no limit");
}

static void floor_cases(void)
{
	static float weights[HIDDEN];
	bool holds = true;
	for (uint32_t norm = 0; norm < NORMS; norm++) {
		for (uint32_t at = 0; at < HIDDEN; at++)
			weights[at] = drawn_value();
		const float floor = fitq2_moe_step_floor(weights, HIDDEN);
		const double most_step = (double)floor * FLOORS_A_STEP;
		/* x along one block's weights alone: rms(x) = |w_b| / sqrt(hidden), so the block's values are
		 * w_i^2 sqrt(hidden) / |w_b|, their sum the transform's largest value */
		for (uint32_t first = 0; first < HIDDEN; first += BLOCK) {
			double squares = 0.0;
			for (uint32_t at = first; at < first + BLOCK; at++)
				squares += (double)weights[at] *
					   (double)weights[at];
			const float peak =
				(float)(sqrt(squares) * sqrt(HIDDEN));
			holds = holds &&
				(double)fitq2_step(peak, floor) <= most_step;
		}
		holds = holds && floor > 0.0f;
	}
	expect(holds, "no row of a norm has a step above 2^8 floors");
	memset(weights, 0, sizeof(weights));
	expect(fitq2_moe_step_floor(weights, HIDDEN) == 0.0f,
	       "a norm of zeros has no floor");
	weights[0] = NAN;
	expect(fitq2_moe_step_floor(weights, HIDDEN) == 0.0f,
	       "a norm of no numbers has no floor");
}

/* ---- prepare, over a backend that names every kernel ---- */

struct device_card {
	int unused;
};
MUST_CHECK static result_status
kernel_named(struct device_card *card, const char *module, const char *name,
	     uint32_t argument_bytes, uint32_t *kernel_out)
{
	(void)card;
	(void)module;
	(void)name;
	(void)argument_bytes;
	*kernel_out = A_KERNEL;
	return STATUS_OK;
}

/* A step's passes on class 80 (fitq2_step.h): a launch a group of codes, the rows without a job in the last */
enum {
	ONE_GROUP_A_PASS = 2,
	TWO_GROUPS_IN_ONE_PASS = 3,
	TWO_GROUPS_A_PASS = 4
};
static void group_cases(const struct fitq2_moe_description *good,
			const struct fitq2_moe_geometry *geometry,
			const struct backend_operations *backend,
			struct device_card *card)
{
	static const struct {
		uint32_t gate_up_codes, down_codes, inner, launches;
		bool is_by_last;
	} cases[] = { { 1u << FITQ2_FQ2P5, 1u << FITQ2_FQ2 | 1u << FITQ2_FQ3,
			SLICE, ONE_GROUP_A_PASS, true },
		      { 1u << FITQ2_FQ2 | 1u << FITQ2_FQ5,
			1u << FITQ2_FQ2 | 1u << FITQ2_FQ6, SLICE,
			TWO_GROUPS_A_PASS, false },
		      { 1u << FITQ2_FQ0P75 | 1u << FITQ2_FQ2,
			1u << FITQ2_FQ0P75 | 1u << FITQ2_FQ2, SLICE,
			TWO_GROUPS_IN_ONE_PASS, true },
		      { 1u << FITQ2_FQ0P75,
			1u << FITQ2_FQ0P75 | 1u << FITQ2_FQ2, FITQ2_DOWN_INPUTS,
			TWO_GROUPS_IN_ONE_PASS, false },
		      { 1u << FITQ2_CODES, 1u << FITQ2_CODES, FITQ2_DOWN_INPUTS,
			ONE_GROUP_A_PASS, true } };
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct fitq2_moe_geometry whole = *geometry;
		whole.slices[0] = cases[index].inner;
		struct fitq2_moe_description step = *good;
		step.arithmetic_class = ARITHMETIC_CLASS_SM_80;
		step.intermediate = cases[index].inner;
		step.workspace.byte_count = fitq2_moe_workspace_byte_count(
			&whole, step.row_count, step.intermediate);
		step.scratch = (struct linear_range){
			SCRATCH_AT, (uint64_t)FITQ2_MOE_SCRATCH_PLACES *
					    HIDDEN * sizeof(int64_t)
		};
		step.gate_up_codes = cases[index].gate_up_codes;
		step.down_codes = cases[index].down_codes;
		struct kernel_launch launches[FITQ2_MOE_LAUNCHES] = { 0 };
		uint32_t count = 0, longer = 0;
		expect(fitq2_moe_prepare(&step, &whole, ARENA_BYTES, backend,
					 card, launches, &count) == STATUS_OK &&
			       count == cases[index].launches,
		       "a step has a launch a pass and group of codes");
		for (uint32_t at = 0; at < count; at++)
			longer += launches[at].grid[1] == ROUTES + 1u ? 1u : 0u;
		expect(longer == 1u && count != 0 &&
			       launches[count - 1u].grid[1] == ROUTES + 1u,
		       "the last launch alone has the rows without a job");
		expect(fitq2_moe_rows_by_last(&step) == cases[index].is_by_last,
		       "whether the last launch alone writes the rows");
	}
}

static void prepare_cases(void)
{
	static const struct fitq2_moe_geometry geometry = {
		.module = "a_model",
		.hidden = HIDDEN,
		.routes_per_row = ROUTES,
		.most_step_rows = 64u,
		.most_rows = 2048u,
		.slices = { SLICE }
	};
	const struct backend_operations backend = { .kernel_prepare =
							    kernel_named };
	struct device_card card = { 0 };
	const struct fitq2_moe_description good = {
		.jobs = { 0, ROUTES * sizeof(struct expert_job_record) },
		.hidden = { HIDDEN_AT, HIDDEN * sizeof(uint16_t) },
		.input_signs = { SIGNS_AT, HIDDEN * sizeof(uint16_t) },
		.workspace = { WORKSPACE_AT, fitq2_moe_workspace_byte_count(
						     &geometry, 1, SLICE) },
		.output = { OUTPUT_AT, HIDDEN * sizeof(float) },
		.row_count = 1,
		.intermediate = SLICE,
		.gate_up_codes = 1u,
		.down_codes = 1u << FITQ2_CODES,
		.activation_limit = LIMIT,
		.step_floor = fitq2_step_floor(1.0f)
	};
	struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
	uint32_t count = 0;
	expect(fitq2_moe_prepare(&good, &geometry, ARENA_BYTES, &backend, &card,
				 launches, &count) == STATUS_OK &&
		       count == PLAIN_LAUNCHES &&
		       launches[0].kernel == A_KERNEL,
	       "a step of one row prepares");
	/* The launch array is a capacity. Check the actual counts for both a whole PRO step and its fallback. */
	struct fitq2_moe_geometry whole = geometry;
	whole.chunk_down_module = geometry.module;
	whole.slices[0] = FITQ2_DOWN_INPUTS;
	struct fitq2_moe_description pro = good;
	pro.arithmetic_class = ARITHMETIC_CLASS_SM_120;
	pro.intermediate = FITQ2_DOWN_INPUTS;
	pro.workspace.byte_count =
		fitq2_moe_workspace_byte_count(&whole, 1u, pro.intermediate);
	pro.scratch =
		(struct linear_range){ SCRATCH_AT,
				       (uint64_t)FITQ2_MOE_SCRATCH_PLACES *
					       HIDDEN * sizeof(int64_t) };
	pro.gate_up_codes = 1u << FITQ2_FQ2P5;
	pro.down_codes = 1u << FITQ2_FQ3;
	expect(fitq2_moe_prepare(&pro, &whole, ARENA_BYTES, &backend, &card,
				 launches, &count) == STATUS_OK &&
		       count == PRO_LAUNCHES,
	       "the PRO step has three grids");
	pro.down_codes = 1u << FITQ2_CODES;
	expect(fitq2_moe_prepare(&pro, &whole, ARENA_BYTES, &backend, &card,
				 launches, &count) == STATUS_OK &&
		       count == PRO_LAUNCHES,
	       "the PRO's down of wide sums beside a gate and up of narrow ones");
	pro.down_codes |= 1u << FITQ2_FQ2;
	expect(fitq2_moe_prepare(&pro, &whole, ARENA_BYTES, &backend, &card,
				 launches, &count) == STATUS_OK &&
		       count == PRO_LAUNCHES,
	       "a pass of narrow and wide sums has a PRO step too");
	group_cases(&good, &geometry, &backend, &card);
	struct fitq2_moe_description wrong[] = { good, good, good, good, good,
						 good, good, good, good, good };
	uint32_t at = 0;
	wrong[at++].step_floor = 0.0f;
	wrong[at++].step_floor =
		fitq2_float_of(fitq2_bits_of(good.step_floor) + 1u);
	wrong[at++].row_count = 0;
	wrong[at++].row_count = geometry.most_step_rows + 1u;
	wrong[at++].intermediate = SLICE + BLOCK;
	wrong[at++].workspace.byte_count -= 1u;
	wrong[at++].activation_limit = NAN;
	wrong[at++].gate_up_codes = 0;
	wrong[at++].down_codes = 1u << (FITQ2_CODES + 1u);
	wrong[at++].scratch = (struct linear_range){ 0, HIDDEN };
	for (uint32_t which = 0; which < at; which++)
		expect(fitq2_moe_prepare(&wrong[which], &geometry, ARENA_BYTES,
					 &backend, &card, launches,
					 &count) == STATUS_INVALID_ARGUMENT,
		       "prepare refuses");
}

/* ---- which kernels a chunk takes: they all write the same bits, so no other test sees a wrong one ---- */

static const char *listed[FITQ2_MOE_LAUNCHES];
static uint32_t listed_count;
MUST_CHECK static result_status
kernel_listed(struct device_card *card, const char *module, const char *name,
	      uint32_t argument_bytes, uint32_t *kernel_out)
{
	(void)card;
	(void)module;
	(void)argument_bytes;
	if (listed_count == FITQ2_MOE_LAUNCHES)
		return STATUS_INVALID_ARGUMENT;
	listed[listed_count] = name;
	*kernel_out = listed_count++;
	return STATUS_OK;
}

static struct linear_range range_behind(uint64_t *end, uint64_t byte_count)
{
	const struct linear_range range = { *end, byte_count };
	*end += (byte_count + RANGE_ALIGNMENT - 1u) / RANGE_ALIGNMENT *
		RANGE_ALIGNMENT;
	return range;
}

struct chunk_choice {
	uint32_t rows, slice, arithmetic_class, codes;
	const char *gate_up, *down;
	uint32_t down_columns;
};
static const struct chunk_choice choices[] = {
	/* the short and the long tiles go together below 2,048 rows (of fq3 to fq4 below 1,024), and from the
	 * geometry's on, there in long runs */
	{ 2047u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_chunk_gate_up_fq2_fq3",
	  "fitq2_chunk_down_fq2_fq3", 40u },
	{ TALL_ROWS, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_chunk_gate_up_tall_fq2_fq3",
	  "fitq2_chunk_down_tall_fq2_fq3", 40u },
	{ TALL_ROWS, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ3P5),
	  "fitq2_chunk_gate_up_tall_fq3p5_fq4p5",
	  "fitq2_chunk_down_tall_fq3p5_fq4p5", 40u },
	{ 2047u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2),
	  "fitq2_chunk_gate_up_fq2_fq3", "fitq2_chunk_down_held_fq2_fq3", 5u },
	{ 2047u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ3P5), "fitq2_chunk_gate_up_fq3p5_fq4p5",
	  "fitq2_chunk_down_fq3p5_fq4p5", 40u },
	{ 1023u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ3), "fitq2_chunk_gate_up_fq3_fq4",
	  "fitq2_chunk_down_fq3_fq4", 40u },
	/* a wide code whose every tile goes in one run from 2,048 rows on */
	{ 2048u, SLICE, ARITHMETIC_CLASS_SM_80, 1u << FITQ2_FQ6,
	  "fitq2_chunk_gate_up_once_fq6", "fitq2_chunk_down_once_fq6", 40u },
	{ 2048u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80, 1u << FITQ2_FQ6,
	  "fitq2_chunk_gate_up_fq5_fq6", "fitq2_chunk_down_held_fq5_fq6", 5u },
	{ CHUNK_ROWS, NARROW_SLICE, ARITHMETIC_CLASS_SM_80, 1u << FITQ2_CODES,
	  "fitq2_chunk_gate_up_once_plain8", "fitq2_chunk_down_once_plain8",
	  40u },
	/* a narrow slice's down: a short run of rows held up to 256, a long one from there on */
	{ 256u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	  "fitq2_chunk_gate_up_fq2p5_fq3p5", "fitq2_chunk_down_few_fq2p5_fq3p5",
	  5u },
	{ 257u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	  "fitq2_chunk_gate_up_fq2p5_fq3p5",
	  "fitq2_chunk_down_held_fq2p5_fq3p5", 5u },
	/* a slice at a half's 512 rows, alone, has kernels of its own */
	{ 512u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	  "fitq2_slice_gate_up_fq2p5_fq3p5", "fitq2_slice_down_fq2p5_fq3p5",
	  5u },
	{ 512u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_slice_gate_up_fq2_fq3",
	  "fitq2_slice_down_fq2_fq3", 5u },
	{ 512u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ3),
	  "fitq2_slice_gate_up_fq3_fq4", "fitq2_slice_down_fq3_fq4", 5u },
	{ 512u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ3P5), "fitq2_slice_gate_up_fq3p5_fq4p5",
	  "fitq2_slice_down_fq3p5_fq4p5", 5u },
	{ 513u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	  "fitq2_chunk_gate_up_fq2p5_fq3p5",
	  "fitq2_chunk_down_held_fq2p5_fq3p5", 5u },
	{ 512u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ3), "fitq2_chunk_gate_up_fq3_fq4",
	  "fitq2_chunk_down_fq3_fq4", 40u },
	{ 512u, SLICE, ARITHMETIC_CLASS_SM_120, FITQ2_THREE_CODES(FITQ2_FQ3),
	  "fitq2_chunk_gate_up_fq3_fq4", "fitq2_chunk_down_held_fq3_fq4", 5u },
	{ 512u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ1P5),
	  "fitq2_slice_gate_up_fq1p5_fq2", "fitq2_slice_down_fq1p5_fq2", 5u },
	{ 512u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ1P25), "fitq2_slice_gate_up_fq1p25_fq1p75",
	  "fitq2_slice_down_fq1p25_fq1p75", 5u },
	{ 512u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ0P5),
	  "fitq2_slice_gate_up_fq0p5_fq1", "fitq2_slice_down_fq0p5_fq1", 5u },
	/* and so has a narrow code's down at a half's 1,024 */
	{ 1024u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ0P5),
	  "fitq2_chunk_gate_up_tall_fq0p5_fq1",
	  "fitq2_slice_down_tall_fq0p5_fq1", 5u },
	{ 1024u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ1P25),
	  "fitq2_chunk_gate_up_tall_fq1p25_fq1p75",
	  "fitq2_slice_down_tall_fq1p25_fq1p75", 5u },
	/* the same of narrow codes, in every slice: up to 512, and gate's and up's short runs with them */
	{ 511u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ1P5),
	  "fitq2_chunk_gate_up_few_fq1p5_fq2", "fitq2_chunk_down_few_fq1p5_fq2",
	  5u },
	{ 512u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ1P5), "fitq2_chunk_gate_up_few_fq1p5_fq2",
	  "fitq2_chunk_down_few_fq1p5_fq2", 5u },
	{ 513u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ1P5), "fitq2_chunk_gate_up_fq1p5_fq2",
	  "fitq2_chunk_down_held_fq1p5_fq2", 5u },
	/* gate's and up's long runs: from the geometry's rows on, of narrow codes from 1,024 on */
	{ 2047u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_chunk_gate_up_fq2_fq3",
	  "fitq2_chunk_down_held_fq2_fq3", 5u },
	{ TALL_ROWS, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_chunk_gate_up_tall_fq2_fq3",
	  "fitq2_chunk_down_held_tall_fq2_fq3", 5u },
	{ 1023u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ1P5), "fitq2_chunk_gate_up_fq1p5_fq2",
	  "fitq2_chunk_down_held_fq1p5_fq2", 5u },
	{ 1024u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ1P5), "fitq2_chunk_gate_up_tall_fq1p5_fq2",
	  "fitq2_slice_down_tall_fq1p5_fq2", 5u },
	{ 1024u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ1P5), "fitq2_chunk_gate_up_tall_fq1p5_fq2",
	  "fitq2_chunk_down_held_fq1p5_fq2", 5u },
	/* a whole slice's down of wider codes: the ring, however few the rows */
	{ 16u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2P5), "fitq2_chunk_gate_up_few_fq2p5_fq3p5",
	  "fitq2_chunk_down_fq2p5_fq3p5", 40u },
	/* gate's and up's short runs of the wider codes, up to each set's rows, on class 80 alone */
	{ 64u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	  "fitq2_chunk_gate_up_few_fq2p5_fq3p5",
	  "fitq2_chunk_down_few_fq2p5_fq3p5", 5u },
	{ 65u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	  "fitq2_chunk_gate_up_fq2p5_fq3p5", "fitq2_chunk_down_few_fq2p5_fq3p5",
	  5u },
	{ 128u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_chunk_gate_up_few_fq2_fq3",
	  "fitq2_chunk_down_few_fq2_fq3", 5u },
	{ 129u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_chunk_gate_up_fq2_fq3",
	  "fitq2_chunk_down_few_fq2_fq3", 5u },
	{ 128u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ3P5), "fitq2_chunk_gate_up_few_fq3p5_fq4p5",
	  "fitq2_chunk_down_few_fq3p5_fq4p5", 5u },
	{ 129u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ3P5), "fitq2_chunk_gate_up_fq3p5_fq4p5",
	  "fitq2_chunk_down_few_fq3p5_fq4p5", 5u },
	{ 32u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ5), "fitq2_chunk_gate_up_few_fq5_fq6",
	  "fitq2_chunk_down_few_fq5_fq6", 5u },
	{ 33u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ5), "fitq2_chunk_gate_up_fq5_fq6",
	  "fitq2_chunk_down_few_fq5_fq6", 5u },
	/* plain8's gates and ups have no short runs */
	{ 16u, SLICE, ARITHMETIC_CLASS_SM_80, 1u << FITQ2_CODES,
	  "fitq2_chunk_gate_up_plain8", "fitq2_chunk_down_few_plain8", 5u },
	{ 256u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ0P5),
	  "fitq2_chunk_gate_up_few_fq0p5_fq1", "fitq2_chunk_down_few_fq0p5_fq1",
	  5u },
	{ 257u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ1P25), "fitq2_chunk_gate_up_fq1p25_fq1p75",
	  "fitq2_chunk_down_few_fq1p25_fq1p75", 5u },
	{ 16u, SLICE, ARITHMETIC_CLASS_SM_120, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	  "fitq2_chunk_gate_up_fq2p5_fq3p5", "fitq2_chunk_down_few_fq2p5_fq3p5",
	  5u },
	/* the PRO's own from 1,024 rows on, over a whole slice alone */
	{ 1023u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_120,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_chunk_gate_up_fq2_fq3",
	  "fitq2_chunk_down_fq2_fq3", 40u },
	{ 1024u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_120,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_pro_gate_up_fq2_fq3",
	  "fitq2_pro_down_fq2_fq3", 40u },
	{ 1024u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_120,
	  FITQ2_THREE_CODES(FITQ2_FQ3), "fitq2_pro_gate_up_fq3_fq4",
	  "fitq2_pro_down_fq3_fq4", 40u },
	{ 2048u, SLICE, ARITHMETIC_CLASS_SM_120, FITQ2_THREE_CODES(FITQ2_FQ3),
	  "fitq2_chunk_gate_up_fq3_fq4", "fitq2_chunk_down_held_fq3_fq4", 5u },
	{ 1024u, SLICE, ARITHMETIC_CLASS_SM_120, FITQ2_THREE_CODES(FITQ2_FQ2),
	  "fitq2_chunk_gate_up_fq2_fq3", "fitq2_chunk_down_held_fq2_fq3", 5u },
};

/* With short tiles selected, only the measured class-80 sets and row counts change. */
static const struct chunk_choice prompt_choices[] = {
	{ 1024u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_slice_gate_up_fq2_fq3",
	  "fitq2_slice_down_fq2_fq3", 5u },
	{ 1024u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	  "fitq2_slice_gate_up_fq2p5_fq3p5", "fitq2_slice_down_fq2p5_fq3p5",
	  5u },
	{ 1024u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_slice_gate_up_fq2_fq3",
	  "fitq2_chunk_down_short_fq2_fq3", 40u },
	{ 1024u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ1P25),
	  "fitq2_chunk_gate_up_beside_fq1p25_fq1p75",
	  "fitq2_slice_down_tall_fq1p25_fq1p75", 5u },
	{ 2048u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ1P5),
	  "fitq2_chunk_gate_up_beside_fq1p5_fq2",
	  "fitq2_chunk_down_held_fq1p5_fq2", 5u },
	{ 1024u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_120,
	  FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_pro_gate_up_fq2_fq3",
	  "fitq2_pro_down_fq2_fq3", 40u },
	{ 1023u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2),
	  "fitq2_chunk_gate_up_fq2_fq3", "fitq2_chunk_down_held_fq2_fq3", 5u }
};

/* those whose long tiles go apart, on class 80, and the kernels these take */
struct long_choice {
	struct chunk_choice choice;
	const char *long_gate_up, *long_down;
};
static const struct long_choice long_choices[] = {
	{ { 2048u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_chunk_gate_up_fq2_fq3",
	    "fitq2_chunk_down_fq2_fq3", 40u },
	  "fitq2_chunk_gate_up_tall_fq2_fq3",
	  "fitq2_chunk_down_tall_fq2_fq3" },
	{ { TALL_ROWS - 1u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ2P5), "fitq2_chunk_gate_up_fq2p5_fq3p5",
	    "fitq2_chunk_down_fq2p5_fq3p5", 40u },
	  "fitq2_chunk_gate_up_tall_fq2p5_fq3p5",
	  "fitq2_chunk_down_tall_fq2p5_fq3p5" },
	{ { 2048u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2),
	    "fitq2_chunk_gate_up_fq2_fq3", "fitq2_chunk_down_held_fq2_fq3",
	    5u },
	  "fitq2_chunk_gate_up_tall_fq2_fq3",
	  "fitq2_chunk_down_held_tall_fq2_fq3" },
	{ { TALL_ROWS - 1u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ2P5), "fitq2_chunk_gate_up_fq2p5_fq3p5",
	    "fitq2_chunk_down_held_fq2p5_fq3p5", 5u },
	  "fitq2_chunk_gate_up_tall_fq2p5_fq3p5",
	  "fitq2_chunk_down_held_tall_fq2p5_fq3p5" },
	{ { 1024u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ3), "fitq2_chunk_gate_up_fq3_fq4",
	    "fitq2_chunk_down_held_fq3_fq4", 5u },
	  "fitq2_chunk_gate_up_tall_fq3_fq4",
	  "fitq2_chunk_down_held_tall_fq3_fq4" },
	{ { 1024u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ3), "fitq2_chunk_gate_up_fq3_fq4",
	    "fitq2_chunk_down_fq3_fq4", 40u },
	  "fitq2_chunk_gate_up_tall_fq3_fq4",
	  "fitq2_chunk_down_tall_fq3_fq4" },
	{ { 2048u, SLICE, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ3P5), "fitq2_chunk_gate_up_fq3p5_fq4p5",
	    "fitq2_chunk_down_held_fq3p5_fq4p5", 5u },
	  "fitq2_chunk_gate_up_tall_fq3p5_fq4p5",
	  "fitq2_chunk_down_held_tall_fq3p5_fq4p5" },
	{ { TALL_ROWS - 1u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ3P5), "fitq2_chunk_gate_up_fq3p5_fq4p5",
	    "fitq2_chunk_down_fq3p5_fq4p5", 40u },
	  "fitq2_chunk_gate_up_tall_fq3p5_fq4p5",
	  "fitq2_chunk_down_tall_fq3p5_fq4p5" }
};

/* a tensor split's calls with the step's scratch: which of them a wide step's products take */
struct step_choice {
	struct chunk_choice choice;
	bool has_wide_step, has_scratch;
};
static const struct step_choice step_choices[] = {
	{ { 9u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ2), "fitq2_wide_step_gate_up_fq2_fq3",
	    "fitq2_wide_step_down_fq2_fq3", 20u },
	  true,
	  true },
	{ { 24u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ3),
	    "fitq2_wide_step_gate_up_fq3_fq4", "fitq2_wide_step_down_fq3_fq4",
	    20u },
	  true,
	  true },
	{ { 64u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ1P5),
	    "fitq2_wide_step_gate_up_fq1p5_fq2",
	    "fitq2_wide_step_down_fq1p5_fq2", 20u },
	  true,
	  true },
	/* one code: the first set that has it */
	{ { 24u, SLICE, ARITHMETIC_CLASS_SM_80, 1u << FITQ2_FQ2P5,
	    "fitq2_wide_step_gate_up_fq1p75_fq2p5",
	    "fitq2_wide_step_down_fq1p75_fq2p5", 20u },
	  true,
	  true },
	/* fewer rows, more rows, a whole slice, codes of none of its sets, the PRO, no scratch, not asked for */
	{ { 8u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	    "fitq2_chunk_gate_up_few_fq2p5_fq3p5",
	    "fitq2_chunk_down_few_fq2p5_fq3p5", 5u },
	  true,
	  true },
	{ { 65u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	    "fitq2_chunk_gate_up_fq2p5_fq3p5",
	    "fitq2_chunk_down_few_fq2p5_fq3p5", 5u },
	  true,
	  true },
	{ { 16u, FITQ2_DOWN_INPUTS, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ2P5),
	    "fitq2_chunk_gate_up_few_fq2p5_fq3p5",
	    "fitq2_chunk_down_fq2p5_fq3p5", 40u },
	  true,
	  true },
	{ { 32u, NARROW_SLICE, ARITHMETIC_CLASS_SM_80,
	    FITQ2_THREE_CODES(FITQ2_FQ5), "fitq2_chunk_gate_up_few_fq5_fq6",
	    "fitq2_chunk_down_few_fq5_fq6", 5u },
	  true,
	  true },
	{ { 16u, SLICE, ARITHMETIC_CLASS_SM_120, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	    "fitq2_chunk_gate_up_fq2p5_fq3p5",
	    "fitq2_chunk_down_few_fq2p5_fq3p5", 5u },
	  true,
	  true },
	{ { 24u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	    "fitq2_chunk_gate_up_few_fq2p5_fq3p5",
	    "fitq2_chunk_down_few_fq2p5_fq3p5", 5u },
	  true,
	  false },
	{ { 24u, SLICE, ARITHMETIC_CLASS_SM_80, FITQ2_THREE_CODES(FITQ2_FQ2P5),
	    "fitq2_chunk_gate_up_few_fq2p5_fq3p5",
	    "fitq2_chunk_down_few_fq2p5_fq3p5", 5u },
	  false,
	  true }
};

/* Every tile of a code the call has goes to one launch of each pass, whatever its pairs, and an empty tile to none */
static void tiles_expect(const struct kernel_launch *launches, uint32_t count,
			 uint32_t codes)
{
	bool is_right = count > OUTER_LAUNCHES;
	for (uint32_t code = 0; code < CODES; code++)
		for (uint32_t pairs = 0; pairs <= WIDE_TILE_PAIRS; pairs++) {
			uint32_t taken[] = { 0, 0 }; /* by pass */
			for (uint32_t at = GATE_UP_LAUNCH;
			     at + 1u < count && is_right; at++) {
				struct fitq2_moe_record record;
				is_right = launches[at].argument_byte_count ==
					   sizeof(record);
				memcpy(&record, launches[at].argument,
				       sizeof(record));
				taken[record.pass == FITQ2_MOE_DOWN ? 1 : 0] +=
					fitq2_chunk_takes(record.codes, code,
							  pairs) ?
						1u :
						0u;
			}
			const uint32_t wanted =
				pairs != 0 && (codes >> code & 1u) != 0 ? 1u :
									  0u;
			is_right = is_right && taken[0] == wanted &&
				   taken[1] == wanted;
		}
	expect(is_right, "a tile goes to one launch of each pass");
}

/* The launches of a chunk of these rows, slice and codes; false: it does not prepare */
static bool choice_prepare(const struct chunk_choice *choice,
			   bool has_wide_step, bool has_scratch,
			   bool short_tiles,
			   struct kernel_launch launches[FITQ2_MOE_LAUNCHES],
			   uint32_t *count_out)
{
	static const struct fitq2_moe_geometry geometry = {
		.module = "a_model",
		.chunk_gate_up_module = "its_gates_and_ups",
		.chunk_down_module = "its_downs",
		.hidden = HIDDEN,
		.routes_per_row = ROUTES,
		.most_step_rows = 64u,
		.most_rows = CHUNK_ROWS,
		.tall_rows = TALL_ROWS,
		.slices = { NARROW_SLICE, SLICE, FITQ2_DOWN_INPUTS }
	};
	const struct backend_operations backend = { .kernel_prepare =
							    kernel_listed };
	struct device_card card = { 0 };
	const uint64_t rows = choice->rows;
	uint64_t end = RANGE_ALIGNMENT;
	const struct fitq2_moe_description chunk = {
		.tiles = range_behind(&end,
				      (uint64_t)ROUTER_WIDE_TILES(rows) *
					      sizeof(struct wide_expert_tile)),
		.pairs = range_behind(&end,
				      rows * ROUTES * sizeof(struct wide_pair)),
		.hidden = range_behind(&end, rows * HIDDEN * sizeof(uint16_t)),
		.input_signs = range_behind(&end, HIDDEN * sizeof(uint16_t)),
		.workspace = range_behind(&end, fitq2_moe_workspace_byte_count(
							&geometry, choice->rows,
							choice->slice)),
		.output = range_behind(&end, rows * HIDDEN * sizeof(float)),
		.scratch = range_behind(
			&end, has_scratch ? (uint64_t)FITQ2_MOE_SCRATCH_PLACES *
						    HIDDEN * sizeof(int64_t) :
					    0u),
		.has_wide_step = has_wide_step,
		.row_count = choice->rows,
		.slice_kernels = choice->slice != FITQ2_DOWN_INPUTS,
		.short_tiles = short_tiles,
		.intermediate = choice->slice,
		.gate_up_codes = choice->codes,
		.down_codes = choice->codes,
		.activation_limit = LIMIT,
		.step_floor = fitq2_step_floor(1.0f),
		.arithmetic_class = choice->arithmetic_class
	};
	listed_count = 0;
	return fitq2_moe_prepare(&chunk, &geometry, ARENA_BYTES, &backend,
				 &card, launches, count_out) == STATUS_OK;
}

/* A chunk's launches: the operands, a kernel or, with one for the long tiles, two for each pass, the sums */
static void choice_case(const struct chunk_choice *choice,
			const char *long_gate_up, const char *long_down,
			bool has_wide_step, bool has_scratch, bool short_tiles)
{
	struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
	uint32_t count = 0;
	/* the long tiles' launch before the short ones' */
	const bool is_long = long_down != NULL;
	const uint32_t gate_up = is_long ? GATE_UP_LAUNCH + 1u : GATE_UP_LAUNCH,
		       down = is_long ? LONG_DOWN_LAUNCH + 1u : DOWN_LAUNCH;
	const bool is_right =
		choice_prepare(choice, has_wide_step, has_scratch, short_tiles,
			       launches, &count) &&
		count == (is_long ? LONG_CHUNK_LAUNCHES : CHUNK_LAUNCHES) &&
		strcmp(listed[launches[gate_up].kernel], choice->gate_up) ==
			0 &&
		strcmp(listed[launches[down].kernel], choice->down) == 0 &&
		launches[down].grid[0] == choice->down_columns &&
		(!is_long || (strcmp(listed[launches[GATE_UP_LAUNCH].kernel],
				     long_gate_up) == 0 &&
			      strcmp(listed[launches[LONG_DOWN_LAUNCH].kernel],
				     long_down) == 0));
	if (!is_right)
		(void)fprintf(stderr, "%u rows, slice %u: %s, %s\n",
			      choice->rows, choice->slice, choice->gate_up,
			      choice->down);
	expect(is_right, "a chunk takes the kernels of its rows");
	tiles_expect(launches, count, choice->codes);
}

/* A wide step's call of every run of neighbouring codes, those of its sets and others: each tile has one launch of each
 * pass; codes of its sets alone take wide steps alone, codes of none none, all of them both kinds */
static void mixed_code_cases(void)
{
	for (uint32_t first = 0; first < CODES; first++)
		for (uint32_t end = first + 1u; end <= CODES; end++) {
			const struct chunk_choice choice = {
				.rows = FOUR_USERS_ROWS,
				.slice = SLICE,
				.arithmetic_class = ARITHMETIC_CLASS_SM_80,
				.codes = (1u << end) - (1u << first)
			};
			struct kernel_launch launches[FITQ2_MOE_LAUNCHES];
			uint32_t count = 0, wide = 0;
			expect(choice_prepare(&choice, true, true, false,
					      launches, &count),
			       "a call of mixed codes prepares");
			tiles_expect(launches, count, choice.codes);
			for (uint32_t at = GATE_UP_LAUNCH; at + 1u < count;
			     at++)
				wide += strstr(listed[launches[at].kernel],
					       "_wide_step_") != NULL ?
						1u :
						0u;
			const uint32_t products = count - OUTER_LAUNCHES;
			if (first >= FITQ2_FQ1P25 && end <= FITQ2_FQ4 + 1u)
				expect(wide == products,
				       "its sets' codes take wide steps");
			if (end <= FITQ2_FQ1P25 || first > FITQ2_FQ4)
				expect(wide == 0u,
				       "other codes take the chunk's launches");
			if (first == 0 && end == CODES)
				expect(wide != 0 && wide < products,
				       "every code: both kinds of launches");
		}
}

static void choice_cases(void)
{
	mixed_code_cases();
	for (uint32_t which = 0; which < sizeof(choices) / sizeof(choices[0]);
	     which++)
		choice_case(&choices[which], NULL, NULL, false, false, false);
	for (uint32_t which = 0;
	     which < sizeof(prompt_choices) / sizeof(prompt_choices[0]);
	     which++)
		choice_case(&prompt_choices[which], NULL, NULL, false, false,
			    true);
	for (uint32_t which = 0;
	     which < sizeof(long_choices) / sizeof(long_choices[0]); which++)
		choice_case(&long_choices[which].choice,
			    long_choices[which].long_gate_up,
			    long_choices[which].long_down, false, false, false);
	for (uint32_t which = 0;
	     which < sizeof(step_choices) / sizeof(step_choices[0]); which++)
		choice_case(&step_choices[which].choice, NULL, NULL,
			    step_choices[which].has_wide_step,
			    step_choices[which].has_scratch, false);
}

int main(void)
{
	transform_case();
	step_cases();
	quantum_cases();
	for (uint32_t code = 0; code < CODES; code++)
		worst_row_cases(code);
	activation_cases();
	floor_cases();
	prepare_cases();
	choice_cases();
	(void)printf("fitq2_math_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
