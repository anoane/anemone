/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_draft_head_card_test: the draft's 4-bit head (ds41f_draft_head.cu) on the real cards against a host reference
 * worked out here from the contract of ds41f_draft_head_records.h.
 *
 *     ds41f_draft_head_card_test [--break]
 *
 * It needs the cards free (`make card_tests`): a card without room FAILS the test. Heads of the model's size, of
 * numbers made up, one row all zeros. On every card, in one queue:
 *   - PACK: the codes and the steps of every SAMPLED_TILES-th tile of both heads, bit for bit the reference's.
 *   - PRODUCT: the logits of every SAMPLED_TOKENS-th token within LOGIT_TOLERANCE of the codes' products in double; the
 *     rows past the step's untouched.
 *   - POSITIONS: a greedy block of STEP_DRAFT_MOST positions, then one at temperature 1 (the race's weight
 *     DS41F_DRAFT_RACE_PERCENT) of SHORT_ROWS rows, a row that draws nothing and views without a row, on the same
 *     scratch: each token the reference's (the largest keys of the blocks from the 4-bit heads, the best of
 *     DS41F_DRAFT_CANDIDATES by the bfloat16 rows), its logit within the tolerance, the Markov rows W1's, the empty
 *     answers the sampler's.
 *   - SHARED: blocks of 8, 3, 5 and no rows, by two, three and four in one launch of draft_codes_pair over arrays of
 *     their own whose arrivals held rubbish, then their positions in turn: every byte of the logits, the answers and
 *     the Markov rows is the one of the block alone. Shown failing in every run: with the first draft's hidden rows in
 *     the last one's record the last one's logits part, and no other's.
 * Shown failing (--break): one weight of the head changed on the cards alone, so that PACK must fail.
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
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "models/deepseek_v41_flash/draft/ds41f_draft_head.h"

#define TEST_TIME_LIMIT_SECONDS 1800
#define VOCABULARY DS41F_VOCABULARY_VALUE
#define POSITIONS STEP_DRAFT_MOST
#define LANES 32u
#define BFLOAT16_SHIFT 16u /* a bfloat16's bits in the float32 of its value */
#define BFLOAT16_BITS 0xFFFFu
#define BFLOAT16_SIGN_AND_MANTISSA 0x80FFu
#define BFLOAT16_EXPONENT_SHIFT 7u
#define BFLOAT16_SIGN 0x8000u
#define CODE_MOST 15.0f /* ds41f_draft_head_records.h: code c stands for (c - CODE_MIDDLE) steps */
#define CODE_MIDDLE 7.5f
#define CODE_ROUNDING 8.0f /* what makes of a value over the step its nearest code, by floor */
#define CODE_LEVELS 16.0f
#define CODE_BITS 4u
#define CODE_MASK 15u
#define PAIRS 2u /* inputs a half-word, pairs of lanes a group */
/* the sampler's uniform (sampler_records.h), spelled here again */
#define MIX_FIRST 0xBB67AE8584CAA73Bull
#define MIX_SECOND 0xA54FF53A5F1D36F1ull
#define MIX_OUTER_SHIFT 32u
#define MIX_INNER_SHIFT 29u
#define RACE_STEP 0x9E3779B97F4A7C15ull
#define RACE_PERCENT \
	DS41F_DRAFT_RACE_PERCENT /* of a logit's weight, and that weight */
#define RACE_WEIGHT ((double)RACE_PERCENT / 100.0)
#define UNIFORM_SHIFT 41u
#define UNIFORM_HALF 0.5
#define UNIFORM_UNIT 0x1p-23
#define LANE_GROUPS 8u
#define LANE_INPUTS 16u /* of a lane's load of codes */
#define GROUP_LANES 4u
#define HALVES 2u
#define VALUES_PER_HASH 4u
#define HEAD_BYTES ((uint64_t)VOCABULARY * DS41F_HIDDEN_ROW_BYTES)
#define MARKOV_BYTES ((uint64_t)VOCABULARY * DS41F_DRAFT_MARKOV_ROW_BYTES)
#define WEIGHTS_CAPACITY (HEAD_BYTES + 2u * MARKOV_BYTES + (1u << 20u))
#define WORK_CAPACITY (512ull << 20u)
#define SAMPLED_TILES 97u
#define SAMPLED_TOKENS 61u
#define ZERO_ROW 1u /* of both heads: in the first sampled tile */
#define LOGIT_TOLERANCE 1e-6 /* of the sum of the terms' magnitudes */
#define SEQUENCE 7u
#define FIRST_POSITION 5000
#define ANCHOR_TOKEN 1234
#define SESSIONS 2u /* slot 0 greedy, slot 1 at temperature 1 */
#define SESSION_SEED 77u
#define SHORT_ROWS 3u
#define MIDDLE_ROWS 5u
#define RUBBISH_BYTE 0x5A /* what the arrivals held */
#define STREAM_HEAD 0x44480001u
#define STREAM_EMBEDDING 0x44480002u
#define STREAM_MARKOV_HEAD 0x44480003u
#define STREAM_HIDDEN 0x44480004u
#define SMALL_EXPONENT 121u /* bfloat16 magnitudes from 2^-6 */
#define PLAIN_EXPONENT 126u /* from 2^-1 */

#define BREAK_ARGUMENTS 2 /* the program's name and --break */

enum test_status { TEST_PASSED = 0, TEST_FAILED = 1, TEST_WRONG_USAGE = 2 };
enum draft_block { WHOLE, SHORT, EMPTY, MIDDLE, BLOCK_COUNT };
/* The drafts of one launch: unequal rows, one draft without a row, and the last one with rows. */
static const struct draft_group {
	uint32_t count;
	enum draft_block blocks[DS41F_DRAFT_GROUP];
} groups[] = {
	{ DS41F_DRAFT_PAIR, { WHOLE, SHORT } },
	{ DS41F_DRAFT_GROUP - 1u, { WHOLE, EMPTY, MIDDLE } },
	{ DS41F_DRAFT_GROUP, { SHORT, WHOLE, EMPTY, MIDDLE } },
};
#define GROUPS (sizeof(groups) / sizeof(groups[0]))
#define FORMS 2u /* right, and with the fault */

static float value_of(uint16_t bits)
{
	const uint32_t word = (uint32_t)bits << BFLOAT16_SHIFT;
	float value;
	memcpy(&value, &word, sizeof(value));
	return value;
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

/* A card's bytes as the values that lie in them */
static const float *floats_of(const void *bytes)
{
	return bytes;
}

static uint16_t *halves_of(void *bytes)
{
	return bytes;
}

static bool is_same_float(const float *left, const float *right)
{
	uint32_t words[PAIRS];
	memcpy(&words[0], left, sizeof(words[0]));
	memcpy(&words[1], right, sizeof(words[1]));
	return words[0] == words[1];
}

/* ---- the reference ---- */

struct packed_row {
	uint8_t codes[DS41F_HIDDEN];
	float step;
};

/* A lane's sums, then the two of each pair of lanes, then the pairs': the kernel's order. */
static float group_sum(const float lanes[GROUP_LANES])
{
	return (lanes[0] + lanes[1]) + (lanes[PAIRS] + lanes[PAIRS + 1u]);
}

static uint32_t lane_of(uint32_t input)
{
	return input % DS41F_DRAFT_CODE_LOAD_INPUTS / LANE_INPUTS;
}

static void row_pack(const uint16_t *row, uint32_t inputs,
		     struct packed_row *packed)
{
	float squares[GROUP_LANES] = { 0 }, products[GROUP_LANES] = { 0 },
	      norms[GROUP_LANES] = { 0 };
	for (uint32_t input = 0; input < inputs; input++) {
		const float value = value_of(row[input]);
		squares[lane_of(input)] =
			fmaf(value, value, squares[lane_of(input)]);
	}
	const float square = group_sum(squares);
	const float inverse = square > 0.0f ?
				      1.0f / (DS41F_DRAFT_CODE_STEP *
					      sqrtf(square / (float)inputs)) :
				      0.0f;
	for (uint32_t input = 0; input < inputs; input++) {
		const uint32_t lane = lane_of(input);
		const float value = value_of(row[input]);
		const float code = fminf(
			fmaxf(floorf(value * inverse) + CODE_ROUNDING, 0.0f),
			CODE_MOST);
		products[lane] = fmaf(value, code - CODE_MIDDLE, products[lane]);
		norms[lane] = fmaf(code - CODE_MIDDLE, code - CODE_MIDDLE, norms[lane]);
		packed->codes[input] = (uint8_t)code;
	}
	packed->step = CODE_LEVELS * (group_sum(products) / group_sum(norms));
}

/* The code of a row and an input in the layout of ds41f_draft_head_records.h. */
static uint8_t code_at(const unsigned char *codes, uint32_t inputs,
		       uint32_t row, uint32_t input)
{
	const uint32_t tile = row / DS41F_DRAFT_CODE_TILE,
		       output = row % DS41F_DRAFT_CODE_TILE,
		       group = output % LANE_GROUPS,
		       half = output / LANE_GROUPS,
		       load = input / DS41F_DRAFT_CODE_LOAD_INPUTS,
		       place = input % LANE_INPUTS;
	const uint64_t words =
		(((uint64_t)tile * (inputs / DS41F_DRAFT_CODE_LOAD_INPUTS) +
		  load) * LANES +
		 (uint64_t)GROUP_LANES * group + lane_of(input)) *
			GROUP_LANES +
		place / GROUP_LANES;
	uint32_t word;
	memcpy(&word, codes + words * sizeof(word), sizeof(word));
	const uint32_t shift =
		CODE_BITS * (HALVES * (place % GROUP_LANES / PAIRS) + half) +
		BFLOAT16_SHIFT * (place % PAIRS);
	return (uint8_t)(word >> shift & CODE_MASK);
}

static void pack_expect(const char *name, const uint16_t *weights,
			uint32_t inputs, const unsigned char *codes,
			const float *steps)
{
	static struct packed_row packed;
	uint32_t wrong = 0;
	for (uint32_t tile = 0; tile < VOCABULARY / DS41F_DRAFT_CODE_TILE;
	     tile += SAMPLED_TILES) {
		for (uint32_t output = 0; output < DS41F_DRAFT_CODE_TILE;
		     output++) {
			const uint32_t row =
				tile * DS41F_DRAFT_CODE_TILE + output;
			row_pack(weights + (uint64_t)row * inputs, inputs,
				 &packed);
			bool same = is_same_float(&packed.step, &steps[row]);
			for (uint32_t input = 0; input < inputs; input++)
				same = same && packed.codes[input] ==
						       code_at(codes, inputs,
							       row, input);
			wrong += same ? 0u : 1u;
		}
	}
	if (wrong != 0)
		test_linear_fail("%s: %" PRIu32
				 " sampled rows are not the reference's",
				 name, wrong);
}

/* The product of a row's codes with a vector, in double; magnitude_out: the sum of its terms' magnitudes. */
static double codes_product(const unsigned char *codes, const float *steps,
			    uint32_t inputs, uint32_t row,
			    const uint16_t *vector, double *magnitude_out)
{
	double sum = 0.0, magnitude = 0.0;
	for (uint32_t input = 0; input < inputs; input++) {
		const double value = (double)value_of(vector[input]);
		const double level =
			(double)code_at(codes, inputs, row, input) /
			(double)CODE_LEVELS;
		sum += (level - (double)(CODE_MIDDLE / CODE_LEVELS)) * value;
		magnitude += (1.0 + level) * fabs(value);
	}
	*magnitude_out = magnitude * fabs((double)steps[row]);
	return sum * (double)steps[row];
}

static double row_product(const uint16_t *row, const uint16_t *vector,
			  uint32_t inputs, double *magnitude)
{
	double sum = 0.0;
	for (uint32_t input = 0; input < inputs; input++) {
		const double term = (double)value_of(row[input]) *
				    (double)value_of(vector[input]);
		sum += term;
		*magnitude += fabs(term);
	}
	return sum;
}

static uint64_t mixed(uint64_t value)
{
	value = (value ^ (value >> MIX_OUTER_SHIFT)) * MIX_FIRST;
	value = (value ^ (value >> MIX_INNER_SHIFT)) * MIX_SECOND;
	return value ^ (value >> MIX_OUTER_SHIFT);
}

/* The key of the race at temperature 1: the weighted logit and the sampler's uniform of the seed, the position and the
 * token. */
static double race_key(double logit, bool is_greedy, uint32_t position,
		       uint32_t token)
{
	if (is_greedy)
		return logit;
	const uint64_t hash = mixed(
		mixed(SESSION_SEED) ^
		(((uint64_t)position << MIX_OUTER_SHIFT | token) * RACE_STEP));
	const double uniform = ((double)(hash >> UNIFORM_SHIFT) + UNIFORM_HALF) * UNIFORM_UNIT;
	return logit * RACE_WEIGHT - log(-log(uniform));
}

/* ---- a block of positions ---- */

struct head_parts {
	struct linear_range head, embedding, markov_head, codes, sessions,
		scratch;
	const uint16_t *head_rows, *embedding_rows, *markov_head_rows;
};
struct draft_case {
	bool is_greedy;
	uint32_t rows; /* of the step, which draw */
	uint32_t stream; /* of its hidden rows */
	uint16_t hidden[POSITIONS][DS41F_HIDDEN];
	struct linear_range hidden_at, draft_step, views, logits, results,
		markov;
	struct kernel_launch launches[1u + POSITIONS];
};

static bool case_lay_out(struct test_linear_card *card,
			 const struct head_parts *parts,
			 const struct ds41f_draft_head_kernels *kernels,
			 struct draft_case *block)
{
	unsigned char rubbish[POSITIONS * sizeof(uint32_t)];
	memset(rubbish, RUBBISH_BYTE, sizeof(rubbish));
	values_make(&block->hidden[0][0], (uint64_t)POSITIONS * DS41F_HIDDEN,
		    STREAM_HIDDEN + block->stream, PLAIN_EXPONENT);
	block->hidden_at = test_linear_card_work(card, sizeof(block->hidden));
	block->draft_step = test_linear_card_work(
		card, STEP_BLOCK_BYTES_VALUE + STEP_ROW_BYTES_VALUE);
	block->views = test_linear_card_work(
		card, (uint64_t)POSITIONS * STEP_DRAFT_VIEW_BYTES);
	block->logits = test_linear_card_work(
		card, (uint64_t)POSITIONS * DS41F_LOGITS_ROW_BYTES);
	block->results = test_linear_card_work(
		card, (uint64_t)POSITIONS * STEP_DRAFT_RESULT_BYTES);
	block->markov = test_linear_card_work(
		card, (uint64_t)POSITIONS * DS41F_DRAFT_MARKOV_ROW_BYTES);
	const struct step_block step = { SEQUENCE, block->rows, 0 };
	struct step_row_record row = { FIRST_POSITION, ANCHOR_TOKEN,
				       block->is_greedy ? 0u : 1u,
				       STEP_ROW_LOGITS };
	bool is_put =
		test_linear_card_has_room(card) &&
		test_linear_card_put(card, parts->scratch, 0, rubbish,
				     sizeof(rubbish)) &&
		test_linear_card_put(card, block->hidden_at, 0, block->hidden,
				     sizeof(block->hidden)) &&
		test_linear_card_put(card, block->draft_step, 0, &step,
				     sizeof(step)) &&
		test_linear_card_put(card, block->draft_step,
				     STEP_BLOCK_BYTES_VALUE, &row, sizeof(row));
	for (uint32_t position = 0; is_put && position < POSITIONS;
	     position++) {
		/* behind the rows that draw, one that does not, then views without a row */
		const struct step_block view = {
			SEQUENCE, position <= block->rows ? 1u : 0u, 0
		};
		row.position = FIRST_POSITION + (int32_t)position;
		row.flags = position < block->rows ? STEP_ROW_LOGITS : 0u;
		const uint64_t at = (uint64_t)position * STEP_DRAFT_VIEW_BYTES;
		is_put = test_linear_card_put(card, block->views, at, &view,
					      sizeof(view)) &&
			 test_linear_card_put(card, block->views,
					      at + STEP_BLOCK_BYTES_VALUE, &row,
					      sizeof(row));
	}
	const struct ds41f_draft_head_description description = {
		.codes = parts->codes,
		.head = parts->head,
		.embedding = parts->embedding,
		.markov_head = parts->markov_head,
		.hidden = block->hidden_at,
		.draft_step = block->draft_step,
		.views = block->views,
		.sessions = parts->sessions,
		.logits = block->logits,
		.results = block->results,
		.markov = block->markov,
		.scratch = parts->scratch,
		.draft_positions = POSITIONS,
		.session_capacity = SESSIONS,
		.race_percent = RACE_PERCENT
	};
	return is_put &&
	       test_linear_expect_status(
		       ds41f_draft_head_prepare(&description,
						card->arena_byte_count, kernels,
						block->launches),
		       STATUS_OK, "the 4-bit head is prepared");
}

static void product_expect(const struct test_linear_card *card,
			   const struct draft_case *block,
			   const unsigned char *codes, const float *steps)
{
	const float *const logits =
		floats_of(card->received + block->logits.byte_offset);
	uint32_t wrong = 0, touched = 0;
	for (uint32_t row = 0; row < POSITIONS; row++) {
		for (uint32_t token = 0; token < VOCABULARY;
		     token += SAMPLED_TOKENS) {
			const double logit = (double)
				logits[(uint64_t)row * VOCABULARY + token];
			if (row >= block->rows) {
				touched += logit != 0.0 ? 1u : 0u;
				continue;
			}
			double magnitude = 0.0;
			const double expected =
				codes_product(codes, steps, DS41F_HIDDEN, token,
					      block->hidden[row], &magnitude);
			wrong += fabs(logit - expected) <=
						 LOGIT_TOLERANCE * magnitude ?
					 0u :
					 1u;
		}
	}
	if (wrong != 0 || touched != 0)
		test_linear_fail("PRODUCT: %" PRIu32
				 " sampled logits off, %" PRIu32
				 " written past the step's rows",
				 wrong, touched);
}

/* A position's answer from the logits that came back: the best keys of the blocks, the best of those exactly. */
static uint32_t position_reference(const struct head_parts *parts,
				   const struct draft_case *block,
				   const unsigned char *markov_codes,
				   const float *markov_steps,
				   const float *logits, uint32_t position,
				   uint32_t previous, double *logit_out,
				   double *magnitude_out)
{
	static double keys[DS41F_DRAFT_POSITION_BLOCKS];
	static uint32_t tokens[DS41F_DRAFT_POSITION_BLOCKS];
	const uint16_t *const embedding =
		parts->embedding_rows + (uint64_t)previous * DS41F_MARKOV_RANK;
	const uint32_t at = FIRST_POSITION + position;
	for (uint32_t token = 0; token < VOCABULARY; token++) {
		const uint32_t of = token / DS41F_DRAFT_BLOCK_ROWS;
		double magnitude = 0.0;
		const double key = race_key(
			(double)logits[token] +
				codes_product(markov_codes, markov_steps,
					      DS41F_MARKOV_RANK, token,
					      embedding, &magnitude),
			block->is_greedy, at, token);
		if (token % DS41F_DRAFT_BLOCK_ROWS == 0 || key > keys[of]) {
			keys[of] = key;
			tokens[of] = token;
		}
	}
	uint32_t answer = 0;
	double answer_key = -INFINITY;
	for (uint32_t rank = 0; rank < DS41F_DRAFT_CANDIDATES; rank++) {
		uint32_t best = 0;
		for (uint32_t of = 1; of < DS41F_DRAFT_POSITION_BLOCKS; of++)
			best = keys[of] > keys[best] ? of : best;
		const uint64_t token = tokens[best];
		double magnitude = 0.0;
		const double logit =
			row_product(parts->head_rows + token * DS41F_HIDDEN,
				    block->hidden[position], DS41F_HIDDEN,
				    &magnitude) +
			row_product(parts->markov_head_rows +
					    token * DS41F_MARKOV_RANK,
				    embedding, DS41F_MARKOV_RANK, &magnitude);
		const double key =
			race_key(logit, block->is_greedy, at, (uint32_t)token);
		if (key > answer_key) {
			answer_key = key;
			answer = (uint32_t)token;
			*logit_out = logit;
			*magnitude_out = magnitude;
		}
		keys[best] = -INFINITY;
	}
	return answer;
}

static void positions_expect(const struct test_linear_card *card,
			     const struct head_parts *parts,
			     const struct draft_case *block,
			     const unsigned char *markov_codes,
			     const float *markov_steps)
{
	uint32_t previous = ANCHOR_TOKEN;
	for (uint32_t position = 0; position < POSITIONS; position++) {
		const uint64_t at =
			(uint64_t)position * STEP_DRAFT_RESULT_BYTES;
		const bool has_row = position <= block->rows;
		const struct step_result expected = { SEQUENCE,
						      has_row ? 1u : 0u, 0 };
		struct step_row_result answer = { 0 };
		bool is_right = test_linear_card_expect_bytes(
					card, block->results, at, &expected,
					sizeof(expected),
					"a position's result") &&
				test_linear_card_get(card, block->results,
						     at + STEP_RESULT_BYTES,
						     &answer, sizeof(answer));
		if (position >= block->rows) {
			is_right = is_right &&
				   answer.token_id ==
					   (has_row ? STEP_NO_TOKEN : 0) &&
				   answer.logit == 0.0f;
		} else {
			double logit = 0.0, magnitude = 0.0;
			const uint32_t token = position_reference(
				parts, block, markov_codes, markov_steps,
				floats_of(card->received +
					  block->logits.byte_offset) +
					(uint64_t)position * VOCABULARY,
				position, previous, &logit, &magnitude);
			is_right = is_right &&
				   answer.token_id == (int32_t)token &&
				   fabs((double)answer.logit - logit) <=
					   LOGIT_TOLERANCE * magnitude &&
				   test_linear_card_expect_bytes(
					   card, block->markov,
					   (uint64_t)position *
						   DS41F_DRAFT_MARKOV_ROW_BYTES,
					   parts->embedding_rows +
						   (uint64_t)previous *
							   DS41F_MARKOV_RANK,
					   DS41F_DRAFT_MARKOV_ROW_BYTES,
					   "a Markov row");
			previous = token;
		}
		if (!is_right)
			test_linear_fail(
				"POSITIONS: position %" PRIu32
				" of the %s block answers token %" PRId32
				", the reference %" PRIu32,
				position, block->is_greedy ? "greedy" : "drawn",
				answer.token_id, previous);
	}
}

/* A group's blocks by the launches of a step of several users: one product for all, then their positions in turn. In a
 * faulty group the last draft's record names the first one's hidden rows; its positions do not run. */
static bool group_run(struct test_linear_card *card,
		      const struct ds41f_draft_head_kernels *kernels,
		      const struct draft_case *drafts, uint32_t count,
		      bool is_faulty)
{
	const struct kernel_launch *products[DS41F_DRAFT_GROUP];
	struct ds41f_draft_codes_pair_arguments record;
	static struct kernel_launch product;
	for (uint32_t draft = 0; draft < count; draft++)
		products[draft] = &drafts[draft].launches[0];
	if (!test_linear_expect_status(
		    ds41f_draft_products_prepare(products, count, kernels,
						 &product),
		    STATUS_OK, "the drafts' product is prepared"))
		return false;
	if (is_faulty) {
		memcpy(&record, product.argument, sizeof(record));
		record.drafts[count - 1u].hidden_offset =
			record.drafts[0].hidden_offset;
		memcpy(product.argument, &record, sizeof(record));
	}
	bool is_run = test_linear_card_run(card, &product, 1u);
	for (uint32_t position = 1;
	     is_run && !is_faulty && position <= POSITIONS; position++)
		for (uint32_t draft = 0; is_run && draft < count; draft++)
			is_run = test_linear_card_run(
				card, &drafts[draft].launches[position], 1u);
	return is_run;
}

static bool is_same_range(const struct test_linear_card *card,
			  struct linear_range left, struct linear_range right)
{
	return memcmp(card->received + left.byte_offset,
		      card->received + right.byte_offset, left.byte_count) == 0;
}

/* Every byte that a draft leaves is the same beside others: rows its step does not hold stay untouched. */
static void group_expect(const struct test_linear_card *card,
			 const struct draft_case *alone,
			 const struct draft_case *right,
			 const struct draft_case *faulty,
			 const struct draft_group *group)
{
	for (uint32_t draft = 0; draft < group->count; draft++) {
		const struct draft_case *const own =
			&alone[group->blocks[draft]];
		if (!is_same_range(card, own->logits, right[draft].logits) ||
		    !is_same_range(card, own->results, right[draft].results) ||
		    !is_same_range(card, own->markov, right[draft].markov))
			test_linear_fail(
				"SHARED: of %" PRIu32 " drafts number %" PRIu32
				" has other logits, answers or Markov rows than by its own launches",
				group->count, draft);
		if (is_same_range(card, own->logits, faulty[draft].logits) !=
		    (draft + 1u < group->count))
			test_linear_fail(
				"SHARED: a fault in the last record of %" PRIu32
				" drafts is not seen in its logits alone (draft %" PRIu32
				")",
				group->count, draft);
	}
}

static void card_run(uint32_t card_index, bool is_broken)
{
	static struct test_linear_card card;
	/* of each group: its right launches, and those with the fault */
	static struct draft_case beside[GROUPS][FORMS][DS41F_DRAFT_GROUP];
	static struct draft_case blocks[BLOCK_COUNT] = {
		[WHOLE] = { .is_greedy = true, .rows = POSITIONS },
		[SHORT] = { .rows = SHORT_ROWS, .stream = SHORT },
		[EMPTY] = { .stream = EMPTY },
		[MIDDLE] = { .is_greedy = true,
			     .rows = MIDDLE_ROWS,
			     .stream = MIDDLE },
	};
	struct ds41f_draft_head_kernels kernels;
	struct kernel_launch packs[DS41F_DRAFT_PACK_LAUNCHES];
	test_linear_context("card %" PRIu32, card_index);
	if (!test_linear_card_open(&card, card_index, WORK_CAPACITY,
				   WEIGHTS_CAPACITY) ||
	    !test_linear_expect_status(
		    ds41f_draft_head_kernels_prepare(&backend_cuda_value,
						     card.card, &kernels),
		    STATUS_OK, "the kernels of the 4-bit head are prepared")) {
		test_linear_card_close(&card);
		return;
	}
	test_linear_card_clear(&card);
	struct head_parts parts = {
		.head = test_linear_card_weights(&card, HEAD_BYTES),
		.embedding = test_linear_card_weights(&card, MARKOV_BYTES),
		.markov_head = test_linear_card_weights(&card, MARKOV_BYTES),
		.codes = test_linear_card_work(&card, DS41F_DRAFT_CODES_BYTES),
		.sessions = test_linear_card_work(
			&card, (uint64_t)SESSIONS * STEP_SESSION_BYTES),
		.scratch =
			test_linear_card_work(&card, DS41F_DRAFT_SCRATCH_BYTES)
	};
	uint16_t *const head =
		halves_of(test_linear_card_writable(&card, parts.head));
	uint16_t *const embedding =
		halves_of(test_linear_card_writable(&card, parts.embedding));
	uint16_t *const markov_head =
		halves_of(test_linear_card_writable(&card, parts.markov_head));
	const struct step_session sessions[SESSIONS] = {
		step_session_make(SESSION_SEED, 0.0f, 1.0f, 0),
		step_session_make(SESSION_SEED, 1.0f, 1.0f, 0)
	};
	bool is_run = test_linear_card_has_room(&card) && head != NULL &&
		      embedding != NULL && markov_head != NULL &&
		      test_linear_card_put(&card, parts.sessions, 0, sessions,
					   sizeof(sessions));
	if (is_run) {
		parts.head_rows = head;
		parts.embedding_rows = embedding;
		parts.markov_head_rows = markov_head;
		values_make(head, HEAD_BYTES / sizeof(*head), STREAM_HEAD,
			    SMALL_EXPONENT);
		values_make(embedding, MARKOV_BYTES / sizeof(*embedding),
			    STREAM_EMBEDDING, PLAIN_EXPONENT);
		values_make(markov_head, MARKOV_BYTES / sizeof(*markov_head),
			    STREAM_MARKOV_HEAD, SMALL_EXPONENT);
		memset(head + (size_t)ZERO_ROW * DS41F_HIDDEN, 0,
		       DS41F_HIDDEN_ROW_BYTES);
		memset(markov_head + (size_t)ZERO_ROW * DS41F_MARKOV_RANK, 0,
		       DS41F_DRAFT_MARKOV_ROW_BYTES);
		is_run = test_linear_expect_status(
			ds41f_draft_codes_pack_prepare(
				parts.head, parts.markov_head, parts.codes,
				card.arena_byte_count, &kernels, packs),
			STATUS_OK, "the packing is prepared");
	}
	for (uint32_t index = 0; is_run && index < BLOCK_COUNT; index++)
		is_run = case_lay_out(&card, &parts, &kernels, &blocks[index]);
	for (uint32_t index = 0; is_run && index < GROUPS * FORMS; index++) {
		const struct draft_group *const group = &groups[index / FORMS];
		struct draft_case *const drafts =
			beside[index / FORMS][index % FORMS];
		for (uint32_t draft = 0; is_run && draft < group->count;
		     draft++) {
			const struct draft_case *const alone =
				&blocks[group->blocks[draft]];
			drafts[draft].is_greedy = alone->is_greedy;
			drafts[draft].rows = alone->rows;
			drafts[draft].stream = alone->stream;
			parts.scratch = test_linear_card_work(
				&card, DS41F_DRAFT_SCRATCH_BYTES);
			is_run = case_lay_out(&card, &parts, &kernels,
					      &drafts[draft]);
		}
	}
	if (is_run && is_broken)
		head[0] ^= BFLOAT16_SIGN;
	is_run = is_run && test_linear_card_load(&card);
	if (is_run && is_broken)
		head[0] ^= BFLOAT16_SIGN; /* the reference's own */
	is_run = is_run &&
		 test_linear_card_run(&card, packs, DS41F_DRAFT_PACK_LAUNCHES);
	for (uint32_t index = 0; is_run && index < BLOCK_COUNT; index++)
		is_run = test_linear_card_run(&card, blocks[index].launches,
					      1u + POSITIONS);
	for (uint32_t index = 0; is_run && index < GROUPS * FORMS; index++)
		is_run = group_run(&card, &kernels,
				   beside[index / FORMS][index % FORMS],
				   groups[index / FORMS].count,
				   index % FORMS != 0);
	is_run =
		is_run && test_linear_card_fetch(&card) &&
		(is_broken || test_linear_card_expect_weights_untouched(&card));
	if (test_linear_expect(is_run, "the launches ran") && head != NULL &&
	    markov_head != NULL) {
		const unsigned char *const codes =
			card.received + parts.codes.byte_offset;
		const unsigned char *const markov_codes =
			codes + DS41F_DRAFT_MARKOV_CODES_OFFSET;
		const float *const steps =
			floats_of(codes + DS41F_DRAFT_HEAD_STEPS_OFFSET);
		const float *const markov_steps =
			floats_of(codes + DS41F_DRAFT_MARKOV_STEPS_OFFSET);
		pack_expect("PACK, the head", head, DS41F_HIDDEN, codes, steps);
		pack_expect("PACK, the Markov head", markov_head,
			    DS41F_MARKOV_RANK, markov_codes, markov_steps);
		for (uint32_t index = 0; !is_broken && index < GROUPS; index++)
			group_expect(&card, blocks, beside[index][0],
				     beside[index][1], &groups[index]);
		for (uint32_t index = 0; !is_broken && index < BLOCK_COUNT;
		     index++) {
			product_expect(&card, &blocks[index], codes, steps);
			positions_expect(&card, &parts, &blocks[index],
					 markov_codes, markov_steps);
		}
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
			      "usage: ds41f_draft_head_card_test [--break]\n");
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
	(void)printf("ds41f_draft_head_card_test %s on %" PRIu32 " cards%s\n",
		     is_failed ? "FAILED" : "passed", card_count,
		     is_broken ? ": the break" : "");
	return is_failed ? TEST_FAILED : TEST_PASSED;
}
