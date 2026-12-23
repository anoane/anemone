/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_head_screen_card_test: the screened target head (ds41f_head_screen.cu) on the real cards against the dense head
 * product and the sampler on the same rows.
 *
 *     ds41f_head_screen_card_test [--break]
 *
 * It needs the cards free (`make card_tests`): a card without room FAILS the test. A head of the model's size, of
 * numbers made up, one row all zeros and one row twice; rows of every plan (enum row_kind). On every card, in one
 * queue:
 *   - PACK: in every SAMPLED_TILES-th tile the codes and the step leave of each row and part of the inputs no more
 *     than its bound, and the bound is no more than BOUND_SLACK above that.
 *   - BOUND: the largest logit the product leaves is at least the dense product's, of every token of every screened
 *     row.
 *   - TOKENS: a step of the rows the screen takes, SHORT_ROWS of them, all rows, two of them bounded by top_p and
 *     top_k, and the first step again with a row whose whole logits are asked for: the result areas are the dense
 *     head's, byte for byte; a screened row's logits are the dense product's or minus infinity, and the flat row, the
 *     one with no number and every row of the last two steps have all of them.
 *   - ROUNDING, TIES, PAIR: a second head whose weights are its own codes times a step, so that a bound holds no more
 *     than what it allows for the rounding of the sums, and rows that round the most: the first part of the inputs
 *     makes a sum that stays, and the later products lie about the last place the class's tensor cores keep of it.
 *     Of TIES tokens far apart that lead such a row, each differs from the others in one code of a small input, so the
 *     rounding of the dense product alone puts one of them first. ROW_GREEDY is the PAIR's: the token that leads loses
 *     nearly every later product by codes, the one just behind it next to nothing, so by codes they stand the other
 *     way round by more than twice the allowance v0.0.17 had (0.0025 a part): that screen dropped the leading token.
 *     The dense product and the product by codes stay within ROUNDING_SHARE of their allowances of the logit worked
 *     out in double precision, on this card's class; the PAIR's row is outside v0.0.17's; the bounds hold on both
 *     sides, and the results are the dense head's, byte for byte. A card or a driver whose tensor cores round
 *     otherwise than ds41f_head_screen.cu derives fails here.
 * Shown failing (--break): the rows of the head that win are zeros while the codes are packed, so that their tokens are
 * not among the candidates and TOKENS must fail.
 */
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/bf16_linear/dense_linear.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/sampling/sampler.h"
#include "models/deepseek_v41_flash/head_screen/ds41f_head_screen.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"

#define TEST_TIME_LIMIT_SECONDS 1800
#define VOCABULARY DS41F_VOCABULARY_VALUE
#define ROWS DS41F_SCREEN_ROWS
#define SHORT_ROWS 3u
#define STEPS 4u
#define HEAD_LAUNCHES 2u /* the dense product and the sampler */
#define LANES 32u
#define LANE_GROUPS 8u
#define GROUP_LANES 4u
#define LANE_INPUTS 16u /* of a lane's load of codes */
#define WORDS_PER_LOAD 4u
#define PAIRS 2u /* inputs a half-word, pairs of lanes a group */
#define HALVES 2u
#define CODE_BITS 4u /* of a code in its load */
#define CODE_MASK 15u
#define CODE_CENTRE 15.5
#define CODE_LEVELS 32.0
#define PART_INPUTS (DS41F_HIDDEN / DS41F_SCREEN_PARTS)
#define BFLOAT16_SHIFT 16u
#define BFLOAT16_BITS 0xFFFFu
#define BFLOAT16_SIGN_AND_MANTISSA 0x80FFu
#define BFLOAT16_EXPONENT_SHIFT 7u
#define VALUES_PER_HASH 4u
#define SMALL_EXPONENT 121u /* bfloat16 magnitudes from 2^-6 */
#define PLAIN_EXPONENT 124u /* from 2^-3 */
#define HEAD_BYTES ((uint64_t)VOCABULARY * DS41F_HIDDEN_ROW_BYTES)
#define LOGITS_BYTES ((uint64_t)ROWS * DS41F_LOGITS_ROW_BYTES)
#define WEIGHTS_CAPACITY (HEAD_BYTES + (1u << 20u))
#define WORK_CAPACITY (520ull << 20u)
#define SAMPLED_TILES 97u
#define BOUND_SLACK 1.2
#define ZERO_ROW 1u
#define FIRST_PEAK \
	40007u /* the tokens a peaked row prefers, PEAK_STRIDE apart; the first is in the head twice */
#define PEAK_TWIN 90001u
#define PEAK_STRIDE 7919u
#define PEAKS 4u
#define PEAK_LOGIT 24.0
#define PEAK_FALL 0.5 /* between a row's preferred tokens */
#define SEQUENCE 7u
#define FIRST_POSITION 5000
#define SESSION_SEED 77u
#define HALF_TEMPERATURE 0.5f
#define PART_TOP_P 0.9f
#define SMALL_TOP_K 5u
#define STREAM_HEAD 0x48530001u
#define STREAM_HIDDEN 0x48530002u
#define GRID_FIRST \
	7u /* the second head's codes: GRID_LEVELS from here, whose spread makes the pack find the step */
#define GRID_LEVELS 18u
#define GRID_STEPS 8u /* its rows' steps: GRID_STEP times 8 to 15 */
#define GRID_STEP 0x1p-10
#define TIES 64u
#define TIE_STRIDE 997u
#define TIE_FIRST 101u
#define ROUNDING_SAMPLED_TOKENS 61u
#define ROUNDING_SHARE 0.5
#define BOUND_SIDES 2.0
#define NEAR_LEAST \
	2u /* tokens within two last places of a row's first, itself one */
/* ds41f_head_screen.cu's margins, and v0.0.17's */
#define CODES_ALLOWANCE 7.74e-4 /* a group of an instruction and a part left */
#define CLASS_80_GROUPS 2.0
#define CLASS_120_GROUPS 1.0
#define DENSE_ALLOWANCE 4.5e-6
#define EARLIER_ALLOWANCE 0.0025
#define ALLOWANCE_SLACK \
	1.05 /* of the norms' own margins and their bfloat16 above it */
/* The PAIR: its codes and its row. The leading token's later products are just below 1 and 2 units of the last place
 * kept beside a sum of 2^10, the other's just above 1. */
#define PAIR_LEADS 70001u
#define PAIR_FOLLOWS 100003u
#define PAIR_STEPS 12u /* of GRID_STEP */
#define PAIR_LARGEST_CODE 31u
#define PAIR_LEADS_CODE 15u
#define PAIR_FOLLOWS_CODE 16u
#define PAIR_LARGE (208.0 / 128.0) /* the first part's inputs */
#define PAIR_LARGER (209.0 / 128.0) /* so many of them: the sum passes 2^10 */
#define PAIR_LARGER_INPUTS 240u
#define PAIR_PLAIN (171.0 / 256.0) /* later inputs, in units */
#define PAIR_LEAD 0.05 /* of the leading token, in steps */
#define PLACES 16u /* of an instruction's products */
#define PLACES_A_LANE 2u /* and as many again behind the first half */
#define INPUTS_A_STEP 4u /* of a lane's 16, by an instruction */
#define STREAM_GRID 0x48530003u
#define STREAM_SMALL 0x48530004u
#define BREAK_ARGUMENTS 2 /* the program's name and --break */

enum test_status { TEST_PASSED = 0, TEST_FAILED = 1, TEST_WRONG_USAGE = 2 };
/* The rows of the step, in order: a row's index is its session's slot. */
enum row_kind {
	ROW_GREEDY, /* a tie of two equal rows of the head */
	ROW_DRAWN, /* at temperature 1 */
	ROW_SILENT, /* draws nothing */
	ROW_FLAT, /* prefers no token: more candidates than the list holds */
	ROW_COOL,
	ROW_NO_NUMBER, /* a not-a-number among its inputs */
	ROW_TOP_P, /* from here on: a step with one is whole */
	ROW_TOP_K,
	ROW_KINDS
};
_Static_assert((uint32_t)ROW_KINDS == ROWS, "a row a kind");

static float value_of(uint16_t bits)
{
	const uint32_t word = (uint32_t)bits << BFLOAT16_SHIFT;
	float value;
	memcpy(&value, &word, sizeof(value));
	return value;
}

static uint16_t truncated(double value)
{
	const float single = (float)value;
	uint32_t word;
	memcpy(&word, &single, sizeof(word));
	return (uint16_t)(word >> BFLOAT16_SHIFT);
}

/* Values of both signs, uniform mantissas and two binades from the exponent up. */
static void values_make(uint16_t *values, uint64_t count, uint64_t stream,
			uint32_t exponent)
{
	for (uint64_t index = 0; index < count; index += VALUES_PER_HASH) {
		uint64_t hash =
			test_linear_hash(stream, index / VALUES_PER_HASH);
		for (uint32_t value = 0; value < VALUES_PER_HASH; value++) {
			const uint32_t bits = (uint32_t)(hash & BFLOAT16_BITS);
			values[index + value] =
				(uint16_t)((bits & BFLOAT16_SIGN_AND_MANTISSA) +
					   (exponent
					    << BFLOAT16_EXPONENT_SHIFT));
			hash >>= BFLOAT16_SHIFT;
		}
	}
}

static const float *floats_of(const void *bytes)
{
	return bytes;
}

static const uint16_t *halves_read(const void *bytes)
{
	return bytes;
}

static uint16_t *halves_of(void *bytes)
{
	return bytes;
}

/* The weights of the peaks' rows: what a row that prefers them is made of, and what --break hides from the pack. */
static uint32_t peak_token(uint32_t peak)
{
	return FIRST_PEAK + peak * PEAK_STRIDE;
}

static void hidden_make(const uint16_t *head, uint16_t *hidden)
{
	static double values[DS41F_HIDDEN];
	for (uint32_t row = 0; row < ROWS; row++) {
		uint16_t *const own = hidden + (size_t)row * DS41F_HIDDEN;
		values_make(own, DS41F_HIDDEN, STREAM_HIDDEN + row,
			    PLAIN_EXPONENT);
		for (uint32_t input = 0; input < DS41F_HIDDEN; input++)
			values[input] = (double)value_of(own[input]);
		for (uint32_t peak = 0; row != ROW_FLAT && peak < PEAKS;
		     peak++) {
			const uint16_t *const weights =
				head + (size_t)peak_token(peak) * DS41F_HIDDEN;
			double square = 0.0;
			for (uint32_t input = 0; input < DS41F_HIDDEN; input++)
				square += (double)value_of(weights[input]) *
					  (double)value_of(weights[input]);
			for (uint32_t input = 0; input < DS41F_HIDDEN; input++)
				values[input] +=
					(PEAK_LOGIT - PEAK_FALL * peak) /
					square *
					(double)value_of(weights[input]);
		}
		for (uint32_t input = 0; input < DS41F_HIDDEN; input++)
			own[input] = truncated(values[input]);
	}
	hidden[(size_t)ROW_NO_NUMBER * DS41F_HIDDEN] = truncated(NAN);
}

/* ---- the pack ---- */

/* The code of a row and an input in the layouts of ds41f_draft_head_records.h and ds41f_head_screen_records.h. */
static uint32_t code_at(const unsigned char *codes, const unsigned char *plane,
			uint32_t row, uint32_t input)
{
	const uint32_t tile = row / DS41F_DRAFT_CODE_TILE,
		       output = row % DS41F_DRAFT_CODE_TILE,
		       half = output / LANE_GROUPS,
		       load = input / DS41F_DRAFT_CODE_LOAD_INPUTS,
		       place = input % LANE_INPUTS,
		       lane = GROUP_LANES * (output % LANE_GROUPS) +
			      input % DS41F_DRAFT_CODE_LOAD_INPUTS /
				      LANE_INPUTS,
		       word = place / WORDS_PER_LOAD,
		       nibble =
			       HALVES * (place % WORDS_PER_LOAD / PAIRS) + half,
		       upper_half = BFLOAT16_SHIFT * (place % PAIRS);
	const uint64_t loads = DS41F_HIDDEN / DS41F_DRAFT_CODE_LOAD_INPUTS;
	const uint64_t codes_word =
		((tile * loads + load) * LANES + lane) * WORDS_PER_LOAD + word;
	const uint64_t plane_word =
		((tile * (loads / DS41F_SCREEN_PLANE_LOADS) +
		  load / DS41F_SCREEN_PLANE_LOADS) *
			 LANES +
		 lane) * WORDS_PER_LOAD +
		load % DS41F_SCREEN_PLANE_LOADS;
	uint32_t upper, lowest;
	memcpy(&upper, codes + codes_word * sizeof(upper), sizeof(upper));
	memcpy(&lowest, plane + plane_word * sizeof(lowest), sizeof(lowest));
	return (upper >> (CODE_BITS * nibble + upper_half) & CODE_MASK) << 1u |
	       (lowest >> (CODE_BITS * word + nibble + upper_half) & 1u);
}

/* b_vp: as the instruction takes its weights, a lane place its two pairs of parts of each half of the tile. */
static double bound_at(const unsigned char *bounds, uint32_t row, uint32_t part)
{
	const uint32_t tile = row / DS41F_DRAFT_CODE_TILE,
		       output = row % DS41F_DRAFT_CODE_TILE,
		       lane = GROUP_LANES * (output % LANE_GROUPS) +
			      part / GROUP_LANES,
		       word = HALVES * (part % GROUP_LANES / PAIRS) +
			      output / LANE_GROUPS,
		       half = PAIRS * word + part % PAIRS;
	return (double)value_of(halves_read(
		bounds)[((uint64_t)tile * LANES + lane) * LANE_INPUTS / PAIRS +
			half]);
}

static void pack_expect(const uint16_t *head, const unsigned char *codes,
			const float *steps, const unsigned char *plane,
			const unsigned char *bounds)
{
	uint32_t above = 0, loose = 0;
	for (uint32_t row = 0; row < VOCABULARY;
	     row += row % DS41F_DRAFT_CODE_TILE == DS41F_DRAFT_CODE_TILE - 1u ?
			    (SAMPLED_TILES - 1u) * DS41F_DRAFT_CODE_TILE + 1u :
			    1u) {
		const uint16_t *const own = head + (size_t)row * DS41F_HIDDEN;
		const double step = (double)steps[row] / CODE_LEVELS;
		for (uint32_t part = 0; part < DS41F_SCREEN_PARTS; part++) {
			double square = 0.0;
			for (uint32_t input = part * PART_INPUTS;
			     input < (part + 1u) * PART_INPUTS; input++) {
				const double left =
					(double)value_of(own[input]) -
					step * ((double)code_at(codes, plane,
								row, input) -
						CODE_CENTRE);
				square += left * left;
			}
			const double bound = bound_at(bounds, row, part);
			above += bound >= sqrt(square) ? 0u : 1u;
			loose += bound <= BOUND_SLACK * sqrt(square) ? 0u : 1u;
		}
	}
	if (above != 0 || loose != 0)
		test_linear_fail(
			"PACK: %" PRIu32
			" sampled parts are past their bounds, %" PRIu32
			" bounds far above what is left",
			above, loose);
}

/* ---- the steps ---- */

struct head_parts {
	struct linear_range head, codes, screen, sessions, hidden;
};
struct screen_kernels {
	struct dense_linear_kernels dense;
	struct sampler_kernels_record sampler;
	struct ds41f_head_screen_kernels screen;
};
struct step_case {
	uint32_t rows;
	bool has_whole_row; /* ROW_COOL has STEP_ROW_WHOLE */
	struct linear_range step, logits, keys, result; /* the dense head's */
	struct linear_range screened, state, screen_result;
	struct linear_range bounds,
		bound_state; /* the screen's product alone */
	struct kernel_launch dense[HEAD_LAUNCHES],
		screen[DS41F_SCREEN_LAUNCHES + HEAD_LAUNCHES],
		bound[DS41F_SCREEN_LAUNCHES];
};

static bool head_and_sampler(const struct test_linear_card *card,
			     const struct head_parts *parts,
			     const struct screen_kernels *kernels,
			     const struct step_case *own,
			     struct linear_range gate,
			     struct linear_range logits,
			     struct linear_range result,
			     struct kernel_launch launches_out[HEAD_LAUNCHES])
{
	const struct dense_linear_description dense = {
		.weights = parts->head,
		.rows = parts->hidden,
		.output = logits,
		.step = gate,
		.output_size = VOCABULARY,
		.input_size = DS41F_HIDDEN,
		.row_count = own->rows,
		.weight_type = DENSE_BFLOAT16,
		.output_type = DENSE_FLOAT32,
		.flags = DENSE_STEP_ROWS,
		.output_scale = 1.0f
	};
	const struct sampler_description sampler = {
		.step = own->step,
		.sessions = parts->sessions,
		.logits = logits,
		.weights = own->keys,
		.result = result,
		.vocabulary_size = VOCABULARY,
		.session_capacity = ROWS,
		.row_count = own->rows,
		.top_k_single = 1
	};
	return test_linear_expect_status(
		       dense_linear_prepare(&dense, card->arena_byte_count,
					    &kernels->dense, &launches_out[0]),
		       STATUS_OK, "the dense head is prepared") &&
	       test_linear_expect_status(
		       sampler_prepare_entry(&sampler, card->arena_byte_count,
					     &kernels->sampler,
					     &launches_out[1]),
		       STATUS_OK, "the sampler is prepared");
}

static bool case_lay_out(struct test_linear_card *card,
			 const struct head_parts *parts,
			 const struct screen_kernels *kernels,
			 struct step_case *own)
{
	const uint64_t step_bytes =
		STEP_BLOCK_BYTES_VALUE + (uint64_t)ROWS * STEP_ROW_BYTES_VALUE;
	const uint64_t result_bytes =
		STEP_RESULT_BYTES + (uint64_t)ROWS * STEP_ROW_RESULT_BYTES;
	own->step = test_linear_card_work(card, step_bytes);
	own->logits = test_linear_card_work(card, LOGITS_BYTES);
	own->keys = test_linear_card_work(card, LOGITS_BYTES);
	own->result = test_linear_card_work(card, result_bytes);
	own->screened = test_linear_card_work(card, LOGITS_BYTES);
	own->state = test_linear_card_work(card, DS41F_SCREEN_STATE_BYTES);
	own->screen_result = test_linear_card_work(card, result_bytes);
	own->bounds = test_linear_card_work(card, LOGITS_BYTES);
	own->bound_state =
		test_linear_card_work(card, DS41F_SCREEN_STATE_BYTES);
	const struct step_block step = { SEQUENCE, own->rows, 0 };
	bool is_put =
		test_linear_card_has_room(card) &&
		test_linear_card_put(card, own->step, 0, &step, sizeof(step));
	for (uint32_t row = 0; is_put && row < own->rows; row++) {
		const struct step_row_record record = {
			FIRST_POSITION + (int32_t)row, 0, row,
			row == ROW_SILENT ? 0u :
			own->has_whole_row && row == ROW_COOL ?
					    STEP_ROW_LOGITS | STEP_ROW_WHOLE :
					    STEP_ROW_LOGITS
		};
		is_put = test_linear_card_put(
			card, own->step,
			STEP_BLOCK_BYTES_VALUE +
				(uint64_t)row * STEP_ROW_BYTES_VALUE,
			&record, sizeof(record));
	}
	struct ds41f_head_screen_description screen = {
		.codes = parts->codes,
		.screen = parts->screen,
		.head = parts->head,
		.hidden = parts->hidden,
		.step = own->step,
		.sessions = parts->sessions,
		.logits = own->bounds,
		.keys = own->keys,
		.state = own->bound_state,
		.rows = own->rows,
		.session_capacity = ROWS
	};
	is_put = is_put && test_linear_expect_status(
				   ds41f_head_screen_prepare(
					   &screen, card->arena_byte_count,
					   &kernels->screen, own->bound),
				   STATUS_OK, "the product alone is prepared");
	screen.logits = own->screened;
	screen.state = own->state;
	return is_put &&
	       test_linear_expect_status(
		       ds41f_head_screen_prepare(&screen,
						 card->arena_byte_count,
						 &kernels->screen, own->screen),
		       STATUS_OK, "the screen is prepared") &&
	       head_and_sampler(card, parts, kernels, own, own->step,
				own->logits, own->result, own->dense) &&
	       head_and_sampler(card, parts, kernels, own,
				ds41f_head_screen_gate(own->state),
				own->screened, own->screen_result,
				&own->screen[DS41F_SCREEN_LAUNCHES]);
}

static bool step_is_screened(const struct step_case *own)
{
	return own->rows <= ROW_TOP_P && !own->has_whole_row;
}

static bool row_is_screened(const struct step_case *own, uint32_t row)
{
	return step_is_screened(own) &&
	       (row == ROW_GREEDY || row == ROW_DRAWN || row == ROW_COOL);
}

static void case_expect(const struct test_linear_card *card,
			const struct step_case *own)
{
	const unsigned char *const received = card->received;
	const float *const exact = floats_of(received +
					     own->logits.byte_offset),
			   *const screened = floats_of(
				   received + own->screened.byte_offset),
			   *const bounds = floats_of(received +
						     own->bounds.byte_offset);
	test_linear_card_expect_same(card, own->result, 0, own->screen_result,
				     0, own->result.byte_count,
				     "TOKENS: the screened head's results");
	for (uint32_t row = 0; row < own->rows; row++) {
		uint32_t kept = 0, changed = 0, below = 0;
		for (uint32_t token = 0; token < VOCABULARY; token++) {
			const size_t at = (size_t)row * VOCABULARY + token;
			uint32_t screened_bits, exact_bits;
			memcpy(&screened_bits, screened + at,
			       sizeof(screened_bits));
			memcpy(&exact_bits, exact + at, sizeof(exact_bits));
			const bool same = screened_bits == exact_bits;
			kept += same ? 1u : 0u;
			changed += same || screened[at] == -INFINITY ? 0u : 1u;
			below += bounds[at] >= exact[at] ? 0u : 1u;
		}
		const bool is_screened = row_is_screened(own, row);
		if (changed != 0 ||
		    (is_screened ? kept == 0 || kept == VOCABULARY :
				   kept != VOCABULARY))
			test_linear_fail("TOKENS: row %" PRIu32 " of %" PRIu32
					 " keeps %" PRIu32
					 " logits and changes %" PRIu32,
					 row, own->rows, kept, changed);
		if ((is_screened ||
		     (step_is_screened(own) && row == ROW_FLAT)) &&
		    below != 0)
			test_linear_fail("BOUND: row %" PRIu32 " of %" PRIu32
					 " has %" PRIu32
					 " logits above their bounds",
					 row, own->rows, below);
		(void)printf("  row %" PRIu32 " of %" PRIu32 ": %" PRIu32
			     " logits worked out\n",
			     row, own->rows, kept);
	}
}

/* The peaks' rows of the head as the pack sees them with --break, and then their own again. */
static bool peaks_write(struct test_linear_card *card, struct linear_range head,
			const uint16_t *weights, bool is_hidden)
{
	uint16_t *const image =
		halves_of(test_linear_card_writable(card, head));
	bool is_put = image != NULL;
	for (uint32_t peak = 0; is_put && peak <= PEAKS; peak++) {
		const uint64_t at = (uint64_t)(peak < PEAKS ? peak_token(peak) :
							      PEAK_TWIN) *
				    DS41F_HIDDEN;
		for (uint32_t input = 0; input < DS41F_HIDDEN; input++)
			image[at + input] =
				is_hidden ?
					0u :
					weights[(size_t)peak * DS41F_HIDDEN +
						input];
		is_put = is_hidden ||
			 test_linear_card_upload(card, head,
						 at * sizeof(*image),
						 DS41F_HIDDEN_ROW_BYTES);
	}
	return is_put;
}

/* ---- the rounding ---- */

/* The exponents of a row's small inputs: their products lie at the last places kept of the sum and below; the PAIR's
 * row and the one that draws nothing have none. */
static const int small_exponents[ROW_TOP_P] = { 0, -16, 0, -17, -18, -19 };

/* TIE k leads the rows but the PAIR's; TIES: another token */
static uint32_t tie_of(uint32_t token)
{
	const uint32_t past = token - TIE_FIRST;
	return token >= TIE_FIRST && past % TIE_STRIDE == 0 &&
			       past / TIE_STRIDE < TIES ?
		       past / TIE_STRIDE :
		       TIES;
}

static bool is_pair(uint32_t token)
{
	return token == PAIR_LEADS || token == PAIR_FOLLOWS;
}

static double grid_step(uint32_t token)
{
	return GRID_STEP * (is_pair(token) ? PAIR_STEPS :
			    tie_of(token) < TIES ?
					     GRID_STEPS + GRID_STEPS - 1u :
					     GRID_STEPS + token % GRID_STEPS);
}

/* What differs by class in the PAIR: the unit; the places of the steep products among 16, 3 of a group's 16 or 1 of its
 * 8, so that its cut products add up to less than the sum's last place; their inputs in units and their codes. */
struct pair_plan {
	double unit, steep;
	uint32_t places, leads_code, follows_code;
};

static const struct pair_plan pair_120 = { 0x1p-15, 146.0 / 128.0, 0x0421, 24,
					   7 };
static const struct pair_plan pair_80 = { 0x1p-14, 143.0 / 128.0, 0x0101, 25,
					  6 };

/* The place of an input among its instruction's 16: each of the group's four lanes holds 16 inputs of a load of 64 and
 * gives an instruction four of them, at 2 t, 2 t + 1, 2 t + 8 and 2 t + 9 from lane t. */
static uint32_t input_place(uint32_t input)
{
	const uint32_t lane = input / LANE_INPUTS % GROUP_LANES,
		       given = input % INPUTS_A_STEP;
	return PLACES_A_LANE * lane + given % PLACES_A_LANE +
	       PLACES / HALVES * (given / PLACES_A_LANE);
}

static bool place_is_steep(const struct pair_plan *pair, uint32_t input)
{
	return (pair->places >> input_place(input) & 1u) != 0;
}

/* The last input of the first part tunes the lead: there the leading token is one code lower. */
static uint32_t pair_code(const struct pair_plan *pair, uint32_t input,
			  bool leads)
{
	if (input < PART_INPUTS)
		return PAIR_LARGEST_CODE -
		       (leads && input == PART_INPUTS - 1u ? 1u : 0u);
	if (place_is_steep(pair, input))
		return leads ? pair->leads_code : pair->follows_code;
	return leads ? PAIR_LEADS_CODE : PAIR_FOLLOWS_CODE;
}

/* A code of the draw's: the ties are one row, but for a code each and the first part's, their least. */
static uint32_t grid_code(uint32_t token, uint32_t input)
{
	const uint32_t tie = tie_of(token);
	const uint64_t row = tie < TIES ? VOCABULARY : token;
	const uint64_t hash = test_linear_hash(
		STREAM_GRID, (row * DS41F_HIDDEN + input) / VALUES_PER_HASH);
	const uint32_t drawn = (uint32_t)(hash >> (BFLOAT16_SHIFT *
						   (input % VALUES_PER_HASH)) &
					  BFLOAT16_BITS);
	const uint32_t level = drawn * GRID_LEVELS >> BFLOAT16_SHIFT;
	if (tie < TIES && input < PART_INPUTS)
		return GRID_FIRST;
	if (tie < TIES &&
	    input == PART_INPUTS * (1u + tie / (DS41F_SCREEN_PARTS - 1u)) + tie)
		return GRID_FIRST + (level == 0 ? 1u : level - 1u);
	return GRID_FIRST + level;
}

static void pair_row_make(const struct pair_plan *pair, uint16_t *row)
{
	double lead = 0.0; /* of the later inputs, in steps */
	for (uint32_t input = 0; input < DS41F_HIDDEN; input++) {
		row[input] = truncated(
			input < PAIR_LARGER_INPUTS  ? PAIR_LARGER :
			input < PART_INPUTS	    ? PAIR_LARGE :
			place_is_steep(pair, input) ? pair->steep * pair->unit :
						      PAIR_PLAIN * pair->unit);
		if (input >= PART_INPUTS)
			lead += ((double)pair_code(pair, input, true) -
				 (double)pair_code(pair, input, false)) *
				(double)value_of(row[input]);
	}
	row[PART_INPUTS - 1u] = truncated(lead - PAIR_LEAD);
}

static void grid_make(uint16_t *head, uint16_t *hidden,
		      const struct pair_plan *pair)
{
	for (uint32_t token = 0; token < VOCABULARY; token++)
		for (uint32_t input = 0; input < DS41F_HIDDEN; input++) {
			const uint32_t code =
				is_pair(token) ?
					pair_code(pair, input,
						  token == PAIR_LEADS) :
					grid_code(token, input);
			head[(size_t)token * DS41F_HIDDEN + input] =
				truncated(grid_step(token) *
					  ((double)code - CODE_CENTRE));
		}
	pair_row_make(pair, hidden + (size_t)ROW_GREEDY * DS41F_HIDDEN);
	for (uint32_t row = ROW_GREEDY + 1u; row < ROW_TOP_P; row++) {
		uint16_t *const own = hidden + (size_t)row * DS41F_HIDDEN;
		values_make(own, DS41F_HIDDEN, STREAM_SMALL + row,
			    PLAIN_EXPONENT);
		for (uint32_t input = 0; input < DS41F_HIDDEN; input++)
			own[input] = truncated(
				input < PART_INPUTS ?
					-1.0 :
					-ldexp(1.0 + fabs((double)value_of(
							     own[input])),
					       small_exponents[row]));
	}
}

/* The largest distances so far, as shares of what the bounds allow for them, and of what v0.0.17's allowed. */
struct rounding_shares {
	double codes, dense, earlier;
	uint32_t outside, loose;
};

/* A token's logit in a row: exact, by both products, and what the bounds allow. */
struct rounded_logit {
	double exact, by_codes, dense, allowed, allowed_dense, allowed_earlier;
};

static struct rounded_logit logit_rounding(const struct test_linear_card *card,
					   const struct head_parts *parts,
					   const struct step_case *own,
					   const uint16_t *head,
					   const uint16_t *hidden, uint32_t row,
					   uint32_t token, uint32_t *loose)
{
	const unsigned char *const bounds = card->received +
					    parts->screen.byte_offset +
					    DS41F_SCREEN_BOUNDS_OFFSET;
	const uint16_t *const weights = head + (size_t)token * DS41F_HIDDEN,
			      *const inputs =
				      hidden + (size_t)row * DS41F_HIDDEN;
	const double step = CODE_LEVELS * grid_step(token),
		     groups = card->arithmetic_class == ARITHMETIC_CLASS_SM_80 ?
				      CLASS_80_GROUPS :
				      CLASS_120_GROUPS;
	struct rounded_logit logit = { 0 };
	for (uint32_t part = 0; part < DS41F_SCREEN_PARTS; part++) {
		double weight = 0.0, norm = 0.0;
		for (uint32_t input = part * PART_INPUTS;
		     input < (part + 1u) * PART_INPUTS; input++) {
			const double left = (double)value_of(weights[input]),
				     right = (double)value_of(inputs[input]);
			logit.exact += left * right;
			weight += left * left;
			norm += right * right;
		}
		const double bound = bound_at(bounds, token, part),
			     dense = DENSE_ALLOWANCE * sqrt(weight),
			     codes = CODES_ALLOWANCE * groups *
				     (double)(DS41F_SCREEN_PARTS - part) * step;
		/* nothing but the two allowances: the codes are the weights */
		*loose += bound >= codes + dense &&
					  bound <= ALLOWANCE_SLACK *
							   (codes + dense) ?
				  0u :
				  1u;
		logit.allowed += bound * sqrt(norm);
		logit.allowed_dense += dense * sqrt(norm);
		logit.allowed_earlier +=
			(EARLIER_ALLOWANCE * step + dense) * sqrt(norm);
	}
	const size_t at = (size_t)row * VOCABULARY + token;
	logit.dense =
		(double)floats_of(card->received + own->logits.byte_offset)[at];
	/* the product by codes lies one bound below the largest logit it leaves */
	logit.by_codes = (double)floats_of(card->received +
					   own->bounds.byte_offset)[at] -
			 logit.allowed;
	return logit;
}

static void token_rounding(const struct test_linear_card *card,
			   const struct head_parts *parts,
			   const struct step_case *own, const uint16_t *head,
			   const uint16_t *hidden, uint32_t token,
			   struct rounding_shares *shares)
{
	for (uint32_t row = 0; row < own->rows; row++) {
		if (row == ROW_SILENT)
			continue;
		const struct rounded_logit logit =
			logit_rounding(card, parts, own, head, hidden, row,
				       token, &shares->loose);
		const double largest = logit.by_codes + logit.allowed,
			     distance = fabs(logit.by_codes - logit.exact);
		shares->outside +=
			largest >= logit.dense &&
					largest - BOUND_SIDES * logit.allowed *
								ALLOWANCE_SLACK <=
						logit.dense ?
				0u :
				1u;
		shares->codes = fmax(shares->codes, distance / logit.allowed);
		shares->earlier =
			fmax(shares->earlier, distance / logit.allowed_earlier);
		shares->dense =
			fmax(shares->dense, fabs(logit.dense - logit.exact) /
						    logit.allowed_dense);
	}
}

/* The dense product puts the PAIR's leading token first; by codes it stands behind the other by more than twice
 * v0.0.17's allowance, so a screen of that allowance has dropped it. */
static void pair_expect(const struct test_linear_card *card,
			const struct head_parts *parts,
			const struct step_case *own, const uint16_t *head,
			const uint16_t *hidden)
{
	const float *const logits =
		floats_of(card->received + own->logits.byte_offset) +
		(size_t)ROW_GREEDY * VOCABULARY;
	uint32_t first = 0, loose = 0;
	for (uint32_t token = 1; token < VOCABULARY; token++)
		first = logits[token] > logits[first] ? token : first;
	const struct rounded_logit leads = logit_rounding(card, parts, own,
							  head, hidden,
							  ROW_GREEDY,
							  PAIR_LEADS, &loose),
				   follows = logit_rounding(
					   card, parts, own, head, hidden,
					   ROW_GREEDY, PAIR_FOLLOWS, &loose);
	const double step = grid_step(PAIR_LEADS),
		     behind = (follows.by_codes - leads.by_codes) / step,
		     earlier =
			     (follows.allowed_earlier + leads.allowed_earlier) /
			     step;
	(void)printf(
		"  the pair: the leading token is %.3f steps ahead, by codes "
		"%.3f behind; v0.0.17 allowed the two %.3f, now %.3f\n",
		(leads.exact - follows.exact) / step, behind, earlier,
		(follows.allowed + leads.allowed) / step);
	if (first != PAIR_LEADS || !(behind > earlier))
		test_linear_fail("PAIR: token %" PRIu32 " leads, by codes "
				 "%.3f steps behind, v0.0.17's allowance %.3f",
				 first, behind, earlier);
}

/* own's step again with the second head and its rows in the ranges of the first. */
static void rounding_run(struct test_linear_card *card,
			 const struct head_parts *parts,
			 const struct kernel_launch *pack,
			 const struct step_case *own, uint16_t *head,
			 uint16_t *hidden)
{
	grid_make(head, hidden,
		  card->arithmetic_class == ARITHMETIC_CLASS_SM_80 ? &pair_80 :
								     &pair_120);
	const uint64_t hidden_bytes =
		(uint64_t)own->rows * DS41F_HIDDEN_ROW_BYTES;
	if (!test_linear_expect(
		    test_linear_card_put(card, parts->hidden, 0, hidden,
					 hidden_bytes) &&
			    test_linear_card_upload(card, parts->hidden, 0,
						    hidden_bytes) &&
			    test_linear_card_upload(card, parts->head, 0,
						    HEAD_BYTES) &&
			    test_linear_card_run(card, pack, 1u) &&
			    test_linear_card_run(card, own->dense,
						 HEAD_LAUNCHES) &&
			    test_linear_card_run(card, own->bound, 1u) &&
			    test_linear_card_run(card, own->screen,
						 DS41F_SCREEN_LAUNCHES +
							 HEAD_LAUNCHES) &&
			    test_linear_card_fetch(card),
		    "the second head's launches ran"))
		return;
	test_linear_card_expect_same(card, own->result, 0, own->screen_result,
				     0, own->result.byte_count,
				     "TIES, PAIR: the screened head's results");
	pair_expect(card, parts, own, head, hidden);
	const float *const exact =
		floats_of(card->received + own->logits.byte_offset);
	for (uint32_t row = ROW_GREEDY + 1u; row < own->rows; row++) {
		if (row == ROW_SILENT) /* it has no logits */
			continue;
		const float *const logits = exact + (size_t)row * VOCABULARY;
		uint32_t first = 0;
		for (uint32_t token = 1; token < VOCABULARY; token++)
			first = logits[token] > logits[first] ? token : first;
		uint32_t near = 0;
		for (uint32_t token = 0; token < VOCABULARY; token++)
			near += nextafterf(nextafterf(logits[token], INFINITY),
					   INFINITY) >= logits[first] ?
					1u :
					0u;
		if (tie_of(first) == TIES || near < NEAR_LEAST)
			test_linear_fail("TIES: row %" PRIu32
					 " is led by token %" PRIu32
					 ", %" PRIu32 " within two last places",
					 row, first, near);
	}
	struct rounding_shares shares = { 0 };
	for (uint32_t token = 0; token < VOCABULARY; token++)
		if (token % ROUNDING_SAMPLED_TOKENS == 0 ||
		    tie_of(token) < TIES || is_pair(token))
			token_rounding(card, parts, own, head, hidden, token,
				       &shares);
	(void)printf(
		"  rounding: the product by codes takes at most %.3f of its "
		"allowance, %.3f of v0.0.17's, the dense one %.3f\n",
		shares.codes, shares.earlier, shares.dense);
	if (shares.outside != 0 || shares.loose != 0 ||
	    !(shares.codes <= ROUNDING_SHARE &&
	      shares.dense <= ROUNDING_SHARE && shares.earlier > 1.0))
		test_linear_fail("ROUNDING: %" PRIu32 " logits outside their "
				 "bounds, %" PRIu32
				 " bounds of more than the rounding, shares "
				 "%.3f, %.3f of v0.0.17's, dense %.3f",
				 shares.outside, shares.loose, shares.codes,
				 shares.earlier, shares.dense);
}

static void card_run(uint32_t card_index, bool is_broken)
{
	static struct test_linear_card card;
	static struct step_case steps[STEPS] = { { .rows = ROW_TOP_P },
						 { .rows = SHORT_ROWS },
						 { .rows = ROWS },
						 { .rows = ROW_TOP_P,
						   .has_whole_row = true } };
	static uint16_t hidden[ROWS * DS41F_HIDDEN],
		peaks[(PEAKS + 1u) * DS41F_HIDDEN];
	struct screen_kernels kernels;
	struct kernel_launch pack;
	test_linear_context("card %" PRIu32, card_index);
	if (!test_linear_card_open(&card, card_index, WORK_CAPACITY,
				   WEIGHTS_CAPACITY) ||
	    !test_linear_expect_status(
		    ds41f_head_screen_kernels_prepare(
			    &backend_cuda_value, card.card, &kernels.screen),
		    STATUS_OK, "the kernels of the screen are prepared") ||
	    !test_linear_expect_status(
		    dense_linear_kernels_prepare(&backend_cuda_value, card.card,
						 DS41F_MODULE_DENSE_LINEAR,
						 &kernels.dense),
		    STATUS_OK, "the dense product's kernels are prepared") ||
	    !test_linear_expect_status(
		    sampler_kernels_prepare(&backend_cuda_value, card.card,
					    &kernels.sampler),
		    STATUS_OK, "the sampler's kernel is prepared")) {
		test_linear_card_close(&card);
		return;
	}
	test_linear_card_clear(&card);
	const struct head_parts parts = {
		.head = test_linear_card_weights(&card, HEAD_BYTES),
		.codes = test_linear_card_work(&card, DS41F_DRAFT_CODES_BYTES),
		.screen = test_linear_card_work(&card, DS41F_SCREEN_BYTES),
		.sessions = test_linear_card_work(
			&card, (uint64_t)ROWS * STEP_SESSION_BYTES),
		.hidden = test_linear_card_work(&card, sizeof(hidden))
	};
	struct step_session sessions[ROWS];
	for (uint32_t row = 0; row < ROWS; row++)
		sessions[row] = step_session_make(
			SESSION_SEED + row,
			row == ROW_GREEDY || row == ROW_FLAT ||
					row == ROW_NO_NUMBER ?
				0.0f :
			row == ROW_COOL ? HALF_TEMPERATURE :
					  1.0f,
			row == ROW_TOP_P ? PART_TOP_P : 1.0f,
			row == ROW_TOP_K ? SMALL_TOP_K : 0u);
	uint16_t *const head =
		halves_of(test_linear_card_writable(&card, parts.head));
	bool is_run = test_linear_card_has_room(&card) && head != NULL;
	if (is_run) {
		values_make(head, HEAD_BYTES / sizeof(*head), STREAM_HEAD,
			    SMALL_EXPONENT);
		memset(head + (size_t)ZERO_ROW * DS41F_HIDDEN, 0,
		       DS41F_HIDDEN_ROW_BYTES);
		memcpy(head + (size_t)PEAK_TWIN * DS41F_HIDDEN,
		       head + (size_t)FIRST_PEAK * DS41F_HIDDEN,
		       DS41F_HIDDEN_ROW_BYTES);
		for (uint32_t peak = 0; peak <= PEAKS; peak++)
			memcpy(peaks + (size_t)peak * DS41F_HIDDEN,
			       head + (size_t)(peak < PEAKS ? peak_token(peak) :
							      PEAK_TWIN) *
					       DS41F_HIDDEN,
			       DS41F_HIDDEN_ROW_BYTES);
		hidden_make(head, hidden);
		is_run = test_linear_card_put(&card, parts.sessions, 0,
					      sessions, sizeof(sessions)) &&
			 test_linear_card_put(&card, parts.hidden, 0, hidden,
					      sizeof(hidden)) &&
			 test_linear_expect_status(
				 ds41f_head_screen_pack_prepare(
					 parts.head, parts.codes, parts.screen,
					 card.arena_byte_count, &kernels.screen,
					 &pack),
				 STATUS_OK, "the pack is prepared");
	}
	for (uint32_t index = 0; is_run && index < STEPS; index++)
		is_run = case_lay_out(&card, &parts, &kernels, &steps[index]);
	if (is_run && is_broken)
		is_run = peaks_write(&card, parts.head, peaks, true);
	is_run = is_run && test_linear_card_load(&card) &&
		 test_linear_card_run(&card, &pack, 1) &&
		 (!is_broken || peaks_write(&card, parts.head, peaks, false));
	for (uint32_t index = 0; is_run && index < STEPS; index++) {
		const struct step_case *const own = &steps[index];
		is_run = test_linear_card_run(&card, own->dense,
					      HEAD_LAUNCHES) &&
			 test_linear_card_run(&card, own->bound, 1u) &&
			 test_linear_card_run(&card, own->screen,
					      DS41F_SCREEN_LAUNCHES +
						      HEAD_LAUNCHES);
	}
	is_run = is_run && test_linear_card_fetch(&card) &&
		 test_linear_card_expect_weights_untouched(&card);
	if (test_linear_expect(is_run, "the launches ran") && head != NULL) {
		const unsigned char *const codes = card.received +
						   parts.codes.byte_offset,
					   *const screen =
						   card.received +
						   parts.screen.byte_offset;
		if (!is_broken)
			pack_expect(head, codes + DS41F_DRAFT_HEAD_CODES_OFFSET,
				    floats_of(codes +
					      DS41F_DRAFT_HEAD_STEPS_OFFSET),
				    screen + DS41F_SCREEN_PLANE_OFFSET,
				    screen + DS41F_SCREEN_BOUNDS_OFFSET);
		for (uint32_t index = 0; index < STEPS; index++)
			case_expect(&card, &steps[index]);
		if (!is_broken)
			rounding_run(&card, &parts, &pack, &steps[0], head,
				     hidden);
		(void)printf("card %" PRIu32 " (class %" PRIu32
			     "): checked, %d failure lines so far\n",
			     card_index, card.arithmetic_class,
			     test_linear_failures());
	}
	test_linear_card_close(&card);
}

int main(int argument_count, char **arguments)
{
	const bool is_broken = argument_count == BREAK_ARGUMENTS &&
			       strcmp(arguments[1], "--break") == 0;
	uint32_t card_count = 0;
	if (argument_count != 1 && !is_broken) {
		(void)fprintf(stderr,
			      "usage: ds41f_head_screen_card_test [--break]\n");
		return TEST_WRONG_USAGE;
	}
	(void)alarm(TEST_TIME_LIMIT_SECONDS);
	if (test_linear_expect_status(backend_cuda_value.card_count(&card_count),
				      STATUS_OK, "the cards are counted") &&
	    test_linear_expect(card_count > 0 &&
				       card_count <= BACKEND_MAXIMUM_CARDS,
			       "the machine has cards for the test"))
		for (uint32_t card_index = 0; card_index < card_count;
		     card_index++)
			card_run(card_index, is_broken);
	const bool is_failed = (test_linear_failures() != 0) != is_broken;
	(void)printf("ds41f_head_screen_card_test %s on %" PRIu32 " cards%s\n",
		     is_failed ? "FAILED" : "passed", card_count,
		     is_broken ? ": the break" : "");
	return is_failed ? TEST_FAILED : TEST_PASSED;
}
