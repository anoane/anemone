/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_state_records_card_test: on the real cards, the pool's FP4 records (--attention_pool_fp4,
 * ds41f_attention_state_records.h) as the compressor writes them; ds41f_attention_core_records_card_test reads them.
 *
 *     ds41f_attention_state_records_card_test
 *
 * It needs the cards free (`make card_tests`): a card without room FAILS the test, it is never skipped. On every card,
 * a layer of ratio 1 (theta 1, an indexer) of 8 rows over 2 sessions, its rotation step and compressor run twice on
 * the same inputs, the pool as FP16 entries, then as FP4 records: the latents bit for bit; each record's groups of the
 * dims the rotation leaves (0 .. 447), whose input is the latent, byte for byte the reference's rounding of the latent
 * computed here (official_fp4_row's: an E4M3 scale per 16 dims, max(m, 6 * 2^-9) / 6 to nearest, E2M1 codes of
 * value / scale to nearest, a tie to even, at most 6); the rotated groups (448 .. 511) each value within one E2M1 step
 * at the record's scale of the FP16 entry; every entry no row writes as it went. The second run's keys are FP4 records
 * too (--index_keys_fp4), from the first's inputs: in each group of 32 dims the scale is the power of two that puts the
 * largest FP16 magnitude in (3, 6] steps of it, and every value within half an E2M1 step there of the FP16 key's.
 * Then the layer as each of four cards that hold the key tiles in turn (--tp_index_key_shares), in both forms: its keys
 * are the whole layer's tiles of that share, every byte, and a tile no row writes there stays as it went.
 */
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "models/deepseek_v41_flash/attention/ds41f_attention_state.h"
#include "engine/backend/backend_seam.h"
#include "common/status.h"
#include "ds41f_attention_state_card_fixture.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_share_records.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"

#define TEST_TIME_LIMIT_SECONDS 1800
#define WORK_CAPACITY (192ull << 20u)
#define WEIGHTS_CAPACITY (1ull << 20u)
#define ROWS LINEAR_MAXIMUM_ROWS
#define SESSIONS 2u
#define DIMS DS41F_HEAD_DIMS
#define RECORD DS41F_POOL_FP4_ENTRY_BYTES
#define CODES DS41F_POOL_FP4_CODES_BYTES
#define GROUP DS41F_POOL_FP4_GROUP_DIMS
#define GROUPS (DIMS / GROUP)
#define PAIR DS41F_PAIR_VALUES
#define UNROTATED_GROUPS (DS41F_FIRST_ROTATED_DIM / GROUP)
#define ENCODE_CONTEXT 4096u /* ratio 1: an entry a position */
#define SEQUENCE 1u
#define CENTRE 0.5 /* a unit value less it: -0.5 .. 0.5 */
#define FORMS 2u /* the pool in FP16 and as records */
#define SHOWN_MISMATCHES 4u
#define BFLOAT16_HALF_PLACE \
	0x7FFFu /* a tie to even: below half a place, the place's parity */
#define CODE_BITS 4u
#define CODE_MASK 0xFu
#define CODE_SIGN 0x8u
#define MAGNITUDES 8u
#define E2M1_LARGEST 6.0f
#define E2M1_LEAST_STEP 0.5f
#define E4M3_LEAST_FLOOR (6.0f * 0x1p-9f) /* E4M3's least step, times 6 */
#define E4M3_LARGEST 448.0f
#define E4M3_BIAS 7
#define E4M3_MANTISSA_BITS 3
#define E4M3_LEAST_NORMAL_EXPONENT (-6)
#define E4M3_SUBNORMAL_STEP 0x1p-9f
#define BFLOAT16_SHIFT 16u
#define FLOAT_EXPONENT_BITS 0x7F800000u
#define HALF_FRACTION_BITS 10
#define HALF_FRACTION_MASK 0x3FFu
#define HALF_EXPONENT_MASK 0x1Fu
#define HALF_SIGN_BIT 0x8000u
#define HALF_BIAS 15
#define HALF_IMPLICIT 1024.0
#define HALF_SUBNORMAL_EXPONENT (-24)
#define KEY_DIMS DS41F_INDEX_HEAD_DIMS
#define KEY_GROUP DS41F_KEY_FP4_GROUP_DIMS
#define KEY_GROUPS (KEY_DIMS / KEY_GROUP)
#define KEY_WORDS (KEY_DIMS / PAIR)
#define KEY_WORDS_A_LOAD 4u /* of one group: 8 dims */
#define KEY_STREAM 0xF4F4200000ull
#define HIGH_BYTE_SHIFT 8u
#define LARGEST_LEAST \
	3.0 /* a group's largest magnitude over its scale lies in (3, 6] */
#define HALF_STEP_LEAST \
	0.25 /* E2M1's steps are 0.5 below 2, 1 below 4, 2 above */
#define HALF_STEP_ONE 0.5
#define STEP_TWO_FROM 4.0
#define STEP_ONE_FROM 2.0
#define ROTATED_SLACK \
	0x1p-7 /* of the FP16 entry: the bfloat16 and FP16 roundings of the two layers */
#define VALUE_STREAM 0xF4F4000000ull
#define WEIGHT_STREAM 0xF4F4100000ull
#define HASH_UNIT 0x1p-64
#define WEIGHT_SPREAD 0.5 /* norm weights 0.75 .. 1.25 */
#define WEIGHT_LEAST 0.75
#define FREQUENCY_BASE 10000.0

static const float e2m1_magnitudes[MAGNITUDES] = { 0.0f, 0.5f, 1.0f, 1.5f,
						   2.0f, 3.0f, 4.0f, 6.0f };
/* ENCODE's rows: sessions and positions (ratio 1, every row writes entry p) */
static const struct ds41f_test_attention_row encode_rows[ROWS] = {
	{ 0, 0 },   { 1, 0 },	{ 2, 0 },   { 3, 0 },
	{ 100, 1 }, { 200, 1 }, { 300, 1 }, { ENCODE_CONTEXT - 1, 1 }
};
struct test_card {
	struct test_linear_card card;
	struct ds41f_attention_state_kernels state;
	bool is_open;
};

/* A value 0 .. 1 of a stream's place. */
static double unit_of(uint64_t stream, uint64_t place)
{
	return (double)test_linear_hash(stream, place) * HASH_UNIT;
}

static uint16_t bfloat16_bits_of(double value)
{
	const float single = (float)value;
	uint32_t bits;
	memcpy(&bits, &single, sizeof(bits));
	return (uint16_t)((bits + BFLOAT16_HALF_PLACE +
			   ((bits >> BFLOAT16_SHIFT) & 1u)) >>
			  BFLOAT16_SHIFT);
}

static float bfloat16_value(uint16_t bits)
{
	const uint32_t word = (uint32_t)bits << BFLOAT16_SHIFT;
	float value;
	memcpy(&value, &word, sizeof(value));
	return value;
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

/* The E4M3 code nearest a positive value (a tie to even), at most E4M3's largest. */
static uint32_t e4m3_code(float value)
{
	int binade = 0;
	(void)frexpf(value, &binade);
	const int exponent =
		binade - 1; /* value in [2^exponent, 2^(exponent + 1)) */
	const float step = exponent < E4M3_LEAST_NORMAL_EXPONENT ?
				   E4M3_SUBNORMAL_STEP :
				   ldexpf(1.0f, exponent - E4M3_MANTISSA_BITS);
	const float rounded = fminf(rintf(value / step) * step, E4M3_LARGEST);
	if (rounded < ldexpf(1.0f, E4M3_LEAST_NORMAL_EXPONENT))
		return (uint32_t)(rounded / E4M3_SUBNORMAL_STEP);
	(void)frexpf(rounded, &binade);
	const int rounded_exponent = binade - 1;
	const uint32_t mantissa =
		(uint32_t)((rounded / ldexpf(1.0f, rounded_exponent) - 1.0f) *
			   (float)(1u << E4M3_MANTISSA_BITS));
	return (uint32_t)(rounded_exponent + E4M3_BIAS) << E4M3_MANTISSA_BITS |
	       mantissa;
}

/* The E2M1 code of a value at a scale, as official_fp4_row rounds it: to nearest, a tie to even, at most 6. */
static uint32_t e2m1_code(float value, float scale)
{
	const float scaled = fabsf(value / scale);
	uint32_t bits;
	memcpy(&bits, &scaled, sizeof(bits));
	bits &= FLOAT_EXPONENT_BITS;
	float power;
	memcpy(&power, &bits, sizeof(power));
	const float step = fmaxf(E2M1_LEAST_STEP, power * E2M1_LEAST_STEP);
	const float magnitude =
		fminf(rintf(scaled / step) * step, E2M1_LARGEST);
	uint32_t index = 0;
	while (e2m1_magnitudes[index] != magnitude)
		index++;
	return index | (signbit(value) ? CODE_SIGN : 0u);
}

/* A code's value at a scale: exact in float. */
static float code_value(uint32_t code, float scale)
{
	const float magnitude =
		e2m1_magnitudes[code & (CODE_SIGN - 1u)] * scale;
	return (code & CODE_SIGN) != 0 ? -magnitude : magnitude;
}

/* An FP16 value (no infinity or not-a-number reaches the pool). */
static double half_value(uint16_t bits)
{
	const int32_t exponent =
		(int32_t)(bits >> HALF_FRACTION_BITS & HALF_EXPONENT_MASK);
	const double fraction = (double)(bits & HALF_FRACTION_MASK);
	const double magnitude =
		exponent == 0 ?
			ldexp(fraction, HALF_SUBNORMAL_EXPONENT) :
			ldexp(fraction + HALF_IMPLICIT,
			      exponent - HALF_BIAS - HALF_FRACTION_BITS);
	return (bits & HALF_SIGN_BIT) != 0 ? -magnitude : magnitude;
}

/* ---- ENCODE ---- */

/* The layer's inputs into the card: its rows, the frequencies, the norms' weights and wkv's product. */
static bool
encode_inputs_put(struct test_linear_card *card,
		  const struct ds41f_test_attention_layer *layer,
		  const struct linear_range norms[DS41F_TEST_ATTENTION_NORMS],
		  struct linear_range frequencies)
{
	static float words[DS41F_THETAS * DS41F_FREQUENCIES];
	static uint16_t weights[DS41F_QUERY_RANK], inputs[ROWS * DIMS];
	for (uint32_t word = 0; word < DS41F_THETAS * DS41F_FREQUENCIES; word++)
		words[word] = (float)pow(FREQUENCY_BASE,
					 -(double)(word % DS41F_FREQUENCIES) /
						 DS41F_FREQUENCIES);
	bool put = ds41f_test_attention_step_put(card, layer->layer.step,
						 encode_rows, ROWS, ROWS,
						 SEQUENCE) &&
		   test_linear_card_put(card, frequencies, 0, words,
					sizeof(words));
	for (uint32_t norm = 0; put && norm < DS41F_TEST_ATTENTION_NORMS;
	     norm++) {
		for (uint64_t index = 0;
		     index < norms[norm].byte_count / sizeof(uint16_t); index++)
			weights[index] = bfloat16_bits_of(
				WEIGHT_LEAST +
				WEIGHT_SPREAD *
					unit_of(WEIGHT_STREAM + norm, index));
		put = test_linear_card_put(card, norms[norm], 0, weights,
					   norms[norm].byte_count);
	}
	static uint16_t key_inputs[ROWS * KEY_DIMS];
	for (uint32_t index = 0; index < ROWS * KEY_DIMS; index++)
		key_inputs[index] = bfloat16_bits_of(
			ldexp(unit_of(KEY_STREAM, index) - CENTRE,
			      (int)(index / KEY_GROUP % KEY_GROUPS)));
	put = put && test_linear_card_put(card, layer->layer.key_input, 0,
					  key_inputs, sizeof(key_inputs));
	for (uint32_t index = 0; index < ROWS * DIMS; index++)
		inputs[index] = bfloat16_bits_of(
			ldexp(unit_of(VALUE_STREAM, index) - CENTRE,
			      (int)(index % GROUP) - (int)(GROUP / PAIR)));
	return put && test_linear_card_put(card, layer->layer.pool_input, 0,
					   inputs, sizeof(inputs));
}

/* The layer of a form laid out on the card (key_share: 0, or a share of its keys), its rotation step, compressor and
 * key run, the latent, the pool and the keys fetched. */
static bool encode_run(struct test_card *card, uint32_t records,
		       uint32_t key_share, uint16_t *latent_out,
		       unsigned char *pool_out, unsigned char *keys_out,
		       struct ds41f_test_attention_layer *layer_out)
{
	struct linear_range norms[DS41F_TEST_ATTENTION_NORMS];
	static const uint64_t norm_bytes[DS41F_TEST_ATTENTION_NORMS] = {
		sizeof(uint16_t) * DS41F_QUERY_RANK, sizeof(uint16_t) * DIMS,
		sizeof(uint16_t) * DIMS,
		sizeof(uint16_t) * DS41F_INDEX_HEAD_DIMS
	};
	test_linear_card_clear(&card->card);
	for (uint32_t norm = 0; norm < DS41F_TEST_ATTENTION_NORMS; norm++)
		norms[norm] =
			test_linear_card_weights(&card->card, norm_bytes[norm]);
	const struct linear_range frequencies = test_linear_card_work(
		&card->card, sizeof(float) * DS41F_THETAS * DS41F_FREQUENCIES);
	const struct ds41f_test_attention_kind kind = {
		1, 1, 1, 0, records, records, key_share
	};
	if (!ds41f_test_attention_layer_set_aside(
		    &card->card, &card->state, layer_out, kind, ROWS, SESSIONS,
		    ENCODE_CONTEXT, norms, frequencies) ||
	    !encode_inputs_put(&card->card, layer_out, norms, frequencies))
		return false;
	const struct kernel_launch launches[] = {
		layer_out->launches[0],
		layer_out->launches[1u + DS41F_ATTENTION_STATE_COMPRESSOR],
		layer_out->launches[1u + DS41F_ATTENTION_STATE_KEY]
	};
	return test_linear_card_load(&card->card) &&
	       test_linear_card_run(&card->card, launches,
				    sizeof(launches) / sizeof(launches[0])) &&
	       test_linear_card_fetch(&card->card) &&
	       test_linear_card_get(&card->card, layer_out->layer.latent, 0,
				    latent_out,
				    (uint64_t)ROWS * DIMS * sizeof(uint16_t)) &&
	       test_linear_card_get(&card->card, layer_out->layer.pool, 0,
				    pool_out,
				    layer_out->layer.pool.byte_count) &&
	       test_linear_card_get(&card->card, layer_out->layer.keys, 0,
				    keys_out, layer_out->layer.keys.byte_count);
}

/* A row's key record against its FP16 key: the words are the same pairs of dims. */
static void key_row_expect(uint32_t card_index, uint32_t row,
			   const unsigned char *record, const uint16_t *key,
			   uint64_t *mismatches)
{
	for (uint32_t group = 0; group < KEY_GROUPS; group++) {
		const double scale = half_value(
			(uint16_t)(record[DS41F_KEY_FP4_CODES_BYTES + group]
				   << HIGH_BYTE_SHIFT));
		double largest = 0.0;
		bool same = true;
		for (uint32_t half = 0; half < KEY_WORDS * PAIR; half++) {
			if (half / PAIR / KEY_WORDS_A_LOAD % KEY_GROUPS !=
			    group)
				continue;
			const uint32_t code =
				(uint32_t)record[half / PAIR] >>
					(half % PAIR * CODE_BITS) &
				CODE_MASK;
			const double held = half_value(key[half]),
				     scaled = fabs(held) / scale;
			const double half_step =
				scaled < STEP_ONE_FROM ? HALF_STEP_LEAST :
				scaled < STEP_TWO_FROM ? HALF_STEP_ONE :
							 1.0;
			largest = fmax(largest, scaled);
			same = same &&
			       fabs((double)code_value(code, (float)scale) -
				    held) <= scale * half_step +
						     fabs(held) * ROTATED_SLACK;
		}
		if ((!same || largest < LARGEST_LEAST * (1.0 - ROTATED_SLACK) ||
		     largest > (double)E2M1_LARGEST * (1.0 + ROTATED_SLACK)) &&
		    (*mismatches)++ < SHOWN_MISMATCHES)
			test_linear_fail(
				"card %" PRIu32 ", row %" PRIu32
				", key group %" PRIu32
				": the record is not the FP16 key's rounding (scale %g, largest %g)",
				card_index, row, group, scale, largest);
	}
}

/* A record of a row against the reference's rounding of its latent (unrotated groups) and its FP16 entry (rotated). */
static void encode_row_expect(uint32_t card_index, uint32_t row,
			      const uint16_t *latent,
			      const unsigned char *record,
			      const uint16_t *entry, uint64_t *mismatches)
{
	for (uint32_t group = 0; group < GROUPS; group++) {
		const uint32_t scale_code = record[CODES + group];
		const float scale = e4m3_value(scale_code);
		if (group < UNROTATED_GROUPS) {
			float largest = 0.0f;
			for (uint32_t dim = group * GROUP;
			     dim < (group + 1u) * GROUP; dim++)
				largest = fmaxf(largest, fabsf(bfloat16_value(
								 latent[dim])));
			const uint32_t expected_code =
				e4m3_code(fmaxf(largest, E4M3_LEAST_FLOOR) /
					  E2M1_LARGEST);
			const float expected_scale = e4m3_value(expected_code);
			bool same = scale_code == expected_code;
			for (uint32_t pair = group * GROUP / PAIR;
			     pair < (group + 1u) * GROUP / PAIR; pair++) {
				const uint16_t *const dims =
					latent + (size_t)pair * PAIR;
				same = same &&
				       record[pair] ==
					       (e2m1_code(
							bfloat16_value(dims[0]),
							expected_scale) |
						e2m1_code(
							bfloat16_value(dims[1]),
							expected_scale)
							<< CODE_BITS);
			}
			if (!same && (*mismatches)++ < SHOWN_MISMATCHES)
				test_linear_fail(
					"card %" PRIu32 ", row %" PRIu32
					", group %" PRIu32
					": the record is not the reference's rounding of the latent",
					card_index, row, group);
			continue;
		}
		for (uint32_t dim = group * GROUP; dim < (group + 1u) * GROUP;
		     dim++) {
			const uint32_t code = (uint32_t)record[dim / PAIR] >>
						      (dim % PAIR * CODE_BITS) &
					      CODE_MASK;
			const double decoded = (double)code_value(code, scale);
			const double held = half_value(entry[dim]);
			if (fabs(decoded - held) >
				    (double)scale +
					    fabs(held) * ROTATED_SLACK &&
			    (*mismatches)++ < SHOWN_MISMATCHES)
				test_linear_fail(
					"card %" PRIu32 ", row %" PRIu32
					", dim %" PRIu32
					": %g through the record, %g in FP16, scale %g",
					card_index, row, dim, decoded, held,
					(double)scale);
		}
	}
}

/* Each share's keys in both forms against the whole layer's fp16_keys and key_records; latent and pool: room for a
 * run's */
static void key_shares_case(struct test_card *card, uint16_t *latent,
			    unsigned char *pool, const unsigned char *fp16_keys,
			    const unsigned char *key_records)
{
	const uint32_t held = ds41f_key_entries_held(ENCODE_CONTEXT, 1u);
	unsigned char *const own = malloc((size_t)SESSIONS * held *
					  DS41F_KEY_BYTES),
			     *const expected = malloc((size_t)SESSIONS * held *
						      DS41F_KEY_BYTES);
	bool same = own != NULL && expected != NULL;
	uint32_t written = 0;
	for (uint32_t run = 0; run < FORMS * DS41F_KEY_SHARES && same; run++) {
		const uint32_t form = run / DS41F_KEY_SHARES,
			       share = run % DS41F_KEY_SHARES;
		const size_t bytes = DS41F_KEY_ENTRY_BYTES(form);
		const unsigned char *const whole = form == 0 ? fp16_keys :
							       key_records;
		struct ds41f_test_attention_layer layer;
		same = encode_run(card, form, share + 1u, latent, pool, own,
				  &layer);
		if (!same)
			break;
		memcpy(expected,
		       card->card.image + layer.layer.keys.byte_offset,
		       (size_t)SESSIONS * held * bytes);
		for (uint32_t row = 0; row < ROWS; row++) {
			const uint32_t entry =
				(uint32_t)encode_rows[row].position;
			const uint32_t place = ds41f_key_share_place(entry);
			if (ds41f_key_share_entry(place, share) != entry)
				continue;
			memcpy(expected + ((size_t)encode_rows[row].session *
						   held +
					   place) *
						  bytes,
			       whole + ((size_t)encode_rows[row].session *
						ENCODE_CONTEXT +
					entry) *
					       bytes,
			       bytes);
			written++;
		}
		same = memcmp(own, expected, (size_t)SESSIONS * held * bytes) ==
		       0;
	}
	(void)test_linear_expect(
		same && written == FORMS * ROWS,
		"ENCODE: every share's keys the whole layer's of its tiles");
	free(own);
	free(expected);
}

static void encode_case(struct test_card *card)
{
	const uint64_t entries = ENCODE_CONTEXT,
		       fp16_bytes = SESSIONS * entries * DS41F_STATE_ROW_BYTES;
	uint16_t *const latents[FORMS] = {
		malloc((size_t)ROWS * DIMS * sizeof(uint16_t)),
		malloc((size_t)ROWS * DIMS * sizeof(uint16_t))
	};
	uint16_t *const fp16_pool = malloc(fp16_bytes);
	unsigned char *const records = malloc(SESSIONS * entries * RECORD);
	unsigned char *const sent = malloc(SESSIONS * entries * RECORD);
	uint16_t *const fp16_keys =
		malloc(SESSIONS * entries * DS41F_KEY_BYTES);
	unsigned char *const key_records =
		malloc(SESSIONS * entries * DS41F_KEY_FP4_BYTES);
	struct ds41f_test_attention_layer layer;
	test_linear_context("card %" PRIu32 ", ENCODE", card->card.card_index);
	const bool held = latents[0] != NULL && latents[1] != NULL &&
			  fp16_pool != NULL && records != NULL &&
			  sent != NULL && fp16_keys != NULL &&
			  key_records != NULL;
	(void)test_linear_expect(held, "the encode case's arrays are held");
	if (!held ||
	    !encode_run(card, 0, 0, latents[0], (unsigned char *)fp16_pool,
			(unsigned char *)fp16_keys, &layer) ||
	    !encode_run(card, 1, 0, latents[1], records, key_records, &layer)) {
		free(fp16_keys);
		free(key_records);
		free(latents[0]);
		free(latents[1]);
		free(fp16_pool);
		free(records);
		free(sent);
		return;
	}
	/* what went up: the image the card was loaded with, the records layer's */
	memcpy(sent, card->card.image + layer.layer.pool.byte_offset,
	       layer.layer.pool.byte_count);
	(void)test_linear_expect(
		memcmp(latents[0], latents[1],
		       (size_t)ROWS * DIMS * sizeof(uint16_t)) == 0,
		"ENCODE: the latents of both forms bit for bit");
	uint64_t mismatches = 0;
	bool written[SESSIONS][ENCODE_CONTEXT] = { { false } };
	for (uint32_t row = 0; row < ROWS; row++) {
		const uint64_t entry =
			(uint64_t)encode_rows[row].session * entries +
			(uint32_t)encode_rows[row].position;
		written[encode_rows[row].session][encode_rows[row].position] =
			true;
		encode_row_expect(card->card.card_index, row,
				  latents[1] + (size_t)row * DIMS,
				  records + entry * RECORD,
				  fp16_pool + entry * DIMS, &mismatches);
		uint16_t key[KEY_DIMS];
		memcpy(key, fp16_keys + entry * KEY_DIMS, sizeof(key));
		key_row_expect(card->card.card_index, row,
			       key_records + entry * DS41F_KEY_FP4_BYTES, key,
			       &mismatches);
	}
	uint64_t moved = 0;
	for (uint32_t session = 0; session < SESSIONS; session++)
		for (uint64_t entry = 0; entry < entries; entry++)
			moved += !written[session][entry] &&
				 memcmp(records + (session * entries + entry) *
							  RECORD,
					sent + (session * entries + entry) *
							RECORD,
					RECORD) != 0;
	(void)test_linear_expect(
		mismatches == 0,
		"ENCODE: every record the reference's rounding, pool and key");
	(void)test_linear_expect(
		moved == 0, "ENCODE: every entry no row writes as it went");
	key_shares_case(card, latents[0], (unsigned char *)fp16_pool,
			(const unsigned char *)fp16_keys, key_records);
	(void)printf("card %" PRIu32 ": ENCODE %u records, %" PRIu64
		     " mismatches, %" PRIu64 " moved entries\n",
		     card->card.card_index, ROWS, mismatches, moved);
	free(fp16_keys);
	free(key_records);
	free(latents[0]);
	free(latents[1]);
	free(fp16_pool);
	free(records);
	free(sent);
}

/* A card open with its state kernels, the records' compressor among them. */
static bool card_open(struct test_card *card, uint32_t card_index)
{
	if (!test_linear_card_open(&card->card, card_index, WORK_CAPACITY,
				   WEIGHTS_CAPACITY))
		return false;
	return test_linear_expect_status(ds41f_attention_state_kernels_prepare(
						 &backend_cuda_value,
						 card->card.card, &card->state),
					 STATUS_OK,
					 "the state's kernels are prepared") &&
	       test_linear_expect_status(
		       ds41f_attention_state_records_prepare(
			       &backend_cuda_value, card->card.card,
			       &card->state),
		       STATUS_OK, "the records' compressor is prepared") &&
	       test_linear_expect_status(
		       ds41f_attention_state_key_records_prepare(
			       &backend_cuda_value, card->card.card,
			       &card->state),
		       STATUS_OK, "the keys' records are prepared");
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
	for (uint32_t card_index = 0; card_index < card_count; card_index++) {
		cards[card_index].is_open =
			card_open(&cards[card_index], card_index);
		if (cards[card_index].is_open)
			encode_case(&cards[card_index]);
	}
	for (uint32_t card_index = 0; card_index < card_count; card_index++)
		test_linear_card_close(&cards[card_index].card);
	if (test_linear_failures() != 0) {
		(void)printf(
			"ds41f_attention_state_records_card_test FAILED: %d failures\n",
			test_linear_failures());
		return EXIT_FAILURE;
	}
	(void)printf(
		"ds41f_attention_state_records_card_test passed on %" PRIu32
		" cards\n",
		card_count);
	return EXIT_SUCCESS;
}
