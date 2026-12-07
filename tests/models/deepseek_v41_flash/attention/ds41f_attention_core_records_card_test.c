/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_core_records_card_test: on the real cards, the pool's FP4 records (--attention_pool_fp4,
 * ds41f_attention_state_records.h) as the reference order's core reads them (the records' kernels,
 * ds41f_attention_core_records.h); ds41f_attention_state_records_card_test writes them.
 *
 *     ds41f_attention_core_records_card_test
 *
 * It needs the cards free (`make card_tests`): a card without room FAILS the test, it is never skipped. On every card
 * (a card of class 120 in its own arithmetic, class 120 native: the records have no emulated form), 8 rows of 2
 * sessions over a pool of ratio 2 of random records (scales 2^-2 to 1.875), and the same pool in FP16 (each record
 * turned into FP16 here, exactly): the reference order's output of the records' kernels bit for bit that of the FP16
 * kernels, at 8 rows and at 1 row, every value a number.
 */
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "models/deepseek_v41_flash/attention/ds41f_attention_core.h"
#include "engine/backend/backend_seam.h"
#include "common/status.h"
#include "ds41f_attention_core_card.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"

#define TEST_TIME_LIMIT_SECONDS 1800
#define WORK_CAPACITY (192ull << 20u)
#define WEIGHTS_CAPACITY (1ull << 20u)
#define ROWS LINEAR_MAXIMUM_ROWS
#define SESSIONS 2u
#define DIMS DS41F_HEAD_DIMS
#define HEADS DS41F_HEADS_VALUE
#define ROW_VALUES DS41F_TEST_ATTENTION_ROW_VALUES
#define RECORD DS41F_POOL_FP4_ENTRY_BYTES
#define CODES DS41F_POOL_FP4_CODES_BYTES
#define GROUP DS41F_POOL_FP4_GROUP_DIMS
#define GROUPS (DIMS / GROUP)
#define PAIR DS41F_PAIR_VALUES
#define DECODE_CONTEXT 16384u
#define CODE_BITS 4u
#define CODE_MASK 0xFu
#define CODE_SIGN 0x8u
#define MAGNITUDES 8u
#define E4M3_BIAS 7
#define E4M3_MANTISSA_BITS 3
#define E4M3_SUBNORMAL_STEP 0x1p-9f
#define SCALE_CODE_FIRST 0x28u /* 2^-2 */
#define SCALE_CODE_SPREAD 0x18u /* to 0x3F: 1.875 */
#define HALF_SIGN 0x8000u
#define HALF_EXPONENT 0x7C00u
#define RECORD_STREAM 0xF4F4200000ull
#define QUERY_STREAM 0xF4F4300000ull
#define KEY_STREAM 0xF4F4400000ull
#define ROTATION_STREAM 0xF4F4500000ull
#define SELECTION_STREAM 0xF4F4600000ull
#define HASH_UNIT 0x1p-64
#define QUERY_SPREAD 0.5
#define KEY_SPREAD 2.0
#define SINK_SPREAD 4.0
#define ONE_ROW 1u
#define CENTRE 0.5 /* a unit value less it: -0.5 .. 0.5 */
#define FORMS 2u /* the pool in FP16 and as records */
#define TWICE 2.0

static const float e2m1_magnitudes[MAGNITUDES] = { 0.0f, 0.5f, 1.0f, 1.5f,
						   2.0f, 3.0f, 4.0f, 6.0f };
/* DECODE's rows: below a full selection, at it, and far above it */
static const int32_t decode_positions[ROWS] = {
	130, 1025, 5000, DECODE_CONTEXT - 1, 200, 777, 3001, 9999
};

struct test_card {
	struct test_linear_card card;
	struct ds41f_attention_core_kernels core;
	uint32_t records_class; /* the class the records run in: the card's, or 120 native on class 120 */
	bool is_open;
};

/* A value 0 .. 1 of a stream's place. */
static double unit_of(uint64_t stream, uint64_t place)
{
	return (double)test_linear_hash(stream, place) * HASH_UNIT;
}

/* E4M3's value of a code (no sign: the scales are positive). */
static float e4m3_value(uint32_t code)
{
	const int32_t exponent = (int32_t)(code >> E4M3_MANTISSA_BITS);
	const float mantissa =
		(float)(code & ((1u << E4M3_MANTISSA_BITS) - 1u));
	return exponent == 0 ?
		       mantissa * E4M3_SUBNORMAL_STEP :
		       ldexpf(1.0f + mantissa /
					      (float)(1u << E4M3_MANTISSA_BITS),
			      exponent - E4M3_BIAS);
}

/* A code's value at a scale, as FP16 bits: exact (a sign on a zero kept). */
static uint16_t code_half(uint32_t code, float scale)
{
	const uint16_t bits = ds41f_test_attention_half_bits(
		(double)e2m1_magnitudes[code & (CODE_SIGN - 1u)] *
		(double)scale);
	return (uint16_t)(bits | ((code & CODE_SIGN) != 0 ? HALF_SIGN : 0u));
}

/* ---- DECODE ---- */

/* The case: 8 rows of 2 sessions, their windows, every entry of both pools a random record and its FP16 values. */
static bool decode_case_make(struct ds41f_test_attention_case *data,
			     unsigned char **records_out)
{
	memset(data, 0, sizeof(*data));
	data->name = "records";
	data->session_count = SESSIONS;
	data->context_token_limit = DECODE_CONTEXT;
	data->pool_ratio = DS41F_POOLED_RATIO;
	data->rotation_use = 1;
	data->pool_entries = DECODE_CONTEXT / DS41F_POOLED_RATIO;
	unsigned char *const records =
		malloc(SESSIONS * data->pool_entries * RECORD);
	*records_out = records;
	if (records == NULL || !ds41f_test_attention_case_hold(data))
		return test_linear_expect(false,
					  "the decode case's arrays are held");
	for (uint64_t entry = 0; entry < SESSIONS * data->pool_entries;
	     entry++) {
		unsigned char *const record = records + entry * RECORD;
		for (uint32_t byte = 0; byte < RECORD; byte++)
			record[byte] = (unsigned char)test_linear_hash(
				RECORD_STREAM, entry * RECORD + byte);
		for (uint32_t group = 0; group < GROUPS; group++) {
			record[CODES + group] =
				(unsigned char)(SCALE_CODE_FIRST +
						record[CODES + group] %
							SCALE_CODE_SPREAD);
			const float scale = e4m3_value(record[CODES + group]);
			for (uint32_t dim = group * GROUP;
			     dim < (group + 1u) * GROUP; dim++)
				data->pool[entry * DIMS + dim] = code_half(
					(uint32_t)record[dim / PAIR] >>
							(dim % PAIR *
							 CODE_BITS) &
						CODE_MASK,
					scale);
		}
	}
	for (uint32_t head = 0; head < HEADS; head++)
		data->sinks[head] =
			(float)(SINK_SPREAD *
				(unit_of(QUERY_STREAM, head) - CENTRE));
	for (uint32_t row = 0; row < ROWS; row++) {
		const int32_t position = decode_positions[row];
		const uint32_t session = row % SESSIONS;
		const uint32_t visible =
			(uint32_t)(position + 1) / DS41F_POOLED_RATIO;
		data->step_rows[row] =
			(struct step_row_record){ position, 0, session,
						  STEP_ROW_LOGITS };
		for (uint32_t index = 0; index < ROW_VALUES; index++)
			data->queries[(size_t)row * ROW_VALUES + index] =
				ds41f_test_attention_half_bits(
					QUERY_SPREAD *
					(unit_of(QUERY_STREAM + 1u + row,
						 index) -
					 CENTRE));
		for (uint32_t index = 0;
		     index < DS41F_TEST_ATTENTION_ROTATION_FLOATS; index++)
			data->rotation
				[(size_t)row *
					 DS41F_TEST_ATTENTION_ROTATION_FLOATS +
				 index] =
				(float)(TWICE * unit_of(ROTATION_STREAM + row,
							index) -
					1.0);
		for (int32_t key = position - (int32_t)DS41F_WINDOW + 1;
		     key <= position; key++)
			for (uint32_t dim = 0; key >= 0 && dim < DIMS; dim++)
				data->ring[((uint64_t)session * DS41F_RING_SLOTS +
					    (uint32_t)key % DS41F_RING_SLOTS) *
						   DIMS +
					   dim] =
					ds41f_test_attention_half_bits(
						KEY_SPREAD *
						(unit_of(KEY_STREAM + session,
							 (uint64_t)key * DIMS +
								 dim) -
						 CENTRE));
		for (uint32_t place = 0;
		     place < DS41F_SELECTED && place < visible; place++)
			data->selection[(size_t)row * DS41F_SELECTED + place] =
				visible <= DS41F_SELECTED ?
					(int32_t)place :
					(int32_t)((uint64_t)place * visible /
							  DS41F_SELECTED +
						  test_linear_hash(
							  SELECTION_STREAM +
								  row,
							  place) %
							  (visible /
							   DS41F_SELECTED));
	}
	return true;
}

/* A plan's output in FP16 and through the records: bit for bit, every value a number. */
static void decode_plan_expect(struct test_card *card,
			       struct ds41f_test_attention_case *data,
			       unsigned char *records, uint32_t rows,
			       uint16_t *outputs[FORMS])
{
	struct ds41f_test_attention_plan plan;
	ds41f_test_attention_plan_of_rows(
		&plan, rows == ROWS ? "8 rows" : "a row", 0, rows);
	const uint32_t class_of_card = card->card.arithmetic_class;
	card->card.arithmetic_class = card->records_class;
	data->pool_records = NULL;
	const bool fp16_ran = ds41f_test_attention_plan_run(
		&card->card, &card->core, data, &plan, LINEAR_ORDER_REFERENCE,
		outputs[0]);
	data->pool_records = records;
	const bool records_ran = ds41f_test_attention_plan_run(
		&card->card, &card->core, data, &plan, LINEAR_ORDER_REFERENCE,
		outputs[1]);
	data->pool_records = NULL;
	card->card.arithmetic_class = class_of_card;
	if (!fp16_ran || !records_ran)
		return;
	const uint64_t count = (uint64_t)rows * ROW_VALUES;
	uint64_t differing = 0, not_numbers = 0;
	for (uint64_t index = 0; index < count; index++) {
		differing += outputs[0][index] != outputs[1][index];
		not_numbers += (outputs[1][index] & HALF_EXPONENT) ==
			       HALF_EXPONENT;
	}
	(void)printf("card %" PRIu32 ": DECODE %s, %" PRIu64 " values, %" PRIu64
		     " differ, %" PRIu64 " not numbers\n",
		     card->card.card_index, plan.name, count, differing,
		     not_numbers);
	(void)test_linear_expect(
		differing == 0,
		"DECODE: the records' output bit for bit the FP16 pool's");
	(void)test_linear_expect(not_numbers == 0,
				 "DECODE: every value a number");
}

static void decode_case(struct test_card *cards, uint32_t card_count)
{
	struct ds41f_test_attention_case data;
	unsigned char *records = NULL;
	uint16_t *outputs[FORMS] = {
		malloc((size_t)ROWS * ROW_VALUES * sizeof(uint16_t)),
		malloc((size_t)ROWS * ROW_VALUES * sizeof(uint16_t))
	};
	const bool held = outputs[0] != NULL && outputs[1] != NULL;
	(void)test_linear_expect(held, "the outputs are held");
	if (held && decode_case_make(&data, &records)) {
		for (uint32_t card_index = 0; card_index < card_count;
		     card_index++) {
			if (!cards[card_index].is_open)
				continue;
			decode_plan_expect(&cards[card_index], &data, records,
					   ROWS, outputs);
			decode_plan_expect(&cards[card_index], &data, records,
					   ONE_ROW, outputs);
		}
	}
	ds41f_test_attention_case_free(&data);
	free(records);
	free(outputs[0]);
	free(outputs[1]);
}

/* A card open with its core kernels, the records' among them, in the class the records run in. */
static bool card_open(struct test_card *card, uint32_t card_index)
{
	if (!test_linear_card_open(&card->card, card_index, WORK_CAPACITY,
				   WEIGHTS_CAPACITY))
		return false;
	card->records_class = card->card.arithmetic_class ==
					      ARITHMETIC_CLASS_SM_120 ?
				      ARITHMETIC_CLASS_SM_120_NATIVE :
				      card->card.arithmetic_class;
	return test_linear_expect_status(
		       ds41f_attention_core_kernels_prepare(
			       &backend_cuda_value, card->card.card,
			       card->records_class, &card->core),
		       STATUS_OK, "the core's kernels are prepared") &&
	       test_linear_expect_status(
		       ds41f_attention_core_records_prepare(
			       &backend_cuda_value, card->card.card,
			       card->records_class, &card->core),
		       STATUS_OK, "the records' core kernels are prepared");
}

int main(void)
{
	static struct test_card cards[BACKEND_MAXIMUM_CARDS];
	uint32_t card_count = 0;
	(void)alarm(TEST_TIME_LIMIT_SECONDS);
	(void)test_linear_expect_status(
		backend_cuda_value.card_count(&card_count), STATUS_OK,
		"the cards are counted");
	if (!test_linear_expect(card_count > 0 &&
					card_count <= BACKEND_MAXIMUM_CARDS,
				"the machine has cards for the test"))
		return EXIT_FAILURE;
	for (uint32_t card_index = 0; card_index < card_count; card_index++)
		cards[card_index].is_open =
			card_open(&cards[card_index], card_index);
	decode_case(cards, card_count);
	for (uint32_t card_index = 0; card_index < card_count; card_index++)
		test_linear_card_close(&cards[card_index].card);
	if (test_linear_failures() != 0) {
		(void)printf(
			"ds41f_attention_core_records_card_test FAILED: %d failures\n",
			test_linear_failures());
		return EXIT_FAILURE;
	}
	(void)printf("ds41f_attention_core_records_card_test passed on %" PRIu32
		     " cards\n",
		     card_count);
	return EXIT_SUCCESS;
}
