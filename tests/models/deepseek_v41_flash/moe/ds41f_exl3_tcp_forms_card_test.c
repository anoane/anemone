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
 * as A4NX states) at K2 and K2.5 (1,024 and 2,048 rows) and K3 (1,024), bit for bit across the forms, and timed.
 * The mul1 cases also run the INT8 form (exl3_tc_entries.form I8X2, --exl3_prefill_form=1): every row within FP32
 * rounding of the host's reference of that form (exl3_int8_reference.h: the operands' rounding, exact integer sums, the
 * scales, the clamp), its halves' call bit for bit its whole call's, its distance from the base call's rows printed and
 * within wide bounds, and timed against the default call. One row in four holds values the activation clamps. The
 * skewed cases give a few experts most rows, so that their route tiles hold every count of rows up to 64, at both
 * ranks' widths; two of them store down at K3 behind gate and up at K2. It needs the cards free (gpu_run).
 */
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/exl3/exl3_int8_reference.h"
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
/* the ranks' intermediates */
#define WIDE DS41F_EXL3_TC_MIXED_WIDTH
#define NARROW (DS41F_EXL3_TC_MIXED_WIDTH - 128u)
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
/* a case's calls: the base i640 call, the hybrid h640 call, the default call with the halves' route, the default call
 * with the two-blocks GEMMs, the INT8 call and the INT8 call with the halves' route */
enum call_form {
	BASE_FORM,
	HYBRID_FORM,
	HALVES_FORM,
	TWO_BLOCKS_FORM,
	INT8_FORM,
	INT8_HALVES_FORM,
	FORMS
};
/* one row in CLAMPED_ROW_STEP keeps the plain values: its gate and up lie far beyond ACTIVATION_LIMIT (rms 240); the
 * others are 2^-ROW_EXPONENT_DOWN of them, gate and up mostly inside it (rms 4) */
#define CLAMPED_ROW_STEP 4u
#define ROW_EXPONENT_DOWN 6u
#define BFLOAT16_FRACTION_BITS 7u
/* An INT8 row against the host's reference: the rms of the difference over the row's rms, and the largest difference
 * over the row's largest magnitude (the reference's own operations in FP32: 5.9e-5 and 6.2e-5 at most in 1,024 rows) */
#define REFERENCE_MOST_RMS 1.5e-4
#define REFERENCE_MOST_LARGEST 2.0e-4
#define REFERENCE_THREADS 16u
/* The INT8 rows against the base call's, the two kinds of rows apart: the largest difference over the largest
 * magnitude, the rms relative. A weight's code rounds by 0.76 % of the weights' rms; in doubles three matrices make
 * that 1.1 % of a row, and 4.3 to 4.8 % where the values are clamped (the rounding turns the sign of some of them) */
#define INT8_MOST_RELATIVE 0.05
#define INT8_MOST_RMS 0.03
#define INT8_CLAMPED_MOST_RELATIVE 0.12
#define INT8_CLAMPED_MOST_RMS 0.1
#define BFLOAT16_SHIFT 16u
#define HOT_EXPERTS \
	5u /* a skewed case: each row's first draws, a row's hot ones by its index */
#define HOT_DRAWS 3u
#define HOT_ROW_STEP \
	2u /* draw d leaves a row in every d + 2 to the drawn experts */
#define WARM_RUNS 3u
#define TIME_SAMPLES 9u
#define SIGN_SHIFT 16 /* the hash bit that signs a scale */
#define DOWN_MATRIX \
	2u /* an expert's down matrix, after gate and up: its place and its stream */
#define HALVES 2u
#define TIMED_PAIR 2u /* a timing pair's two forms */
#define FIRST_STREAM 41u

static const char *const form_names[FORMS] = { "base",	 "hybrid",
					       "halves", "two-blocks",
					       "INT8",	 "INT8 halves" };

struct test_case {
	uint32_t rows;
	uint32_t bits,
		down_bits; /* the stored widths of gate and up, and of down (exl3_records.h) */
	uint32_t codebook; /* enum exl3_codebook */
	uint32_t inner; /* the rank's intermediate */
	bool skewed;
};
static const struct test_case cases[] = {
	{ 512, EXL3_K3, EXL3_K3, EXL3_CODEBOOK_MUL1, WIDE, false },
	{ 1024, EXL3_K3, EXL3_K3, EXL3_CODEBOOK_MUL1, WIDE, false },
	{ 2048, EXL3_K3, EXL3_K3, EXL3_CODEBOOK_MUL1, WIDE, false },
	{ 1024, EXL3_K2, EXL3_K2, EXL3_CODEBOOK_MUL1, WIDE, false },
	{ 1024, EXL3_K2_5, EXL3_K2_5, EXL3_CODEBOOK_MUL1, WIDE, false },
	{ 2048, EXL3_K2_5, EXL3_K2_5, EXL3_CODEBOOK_MUL1, WIDE, false },
	{ 1024, EXL3_K2, EXL3_K2, EXL3_CODEBOOK_A4NX, WIDE, false },
	{ 2048, EXL3_K2, EXL3_K2, EXL3_CODEBOOK_A4NX, WIDE, false },
	{ 1024, EXL3_K2_5, EXL3_K2_5, EXL3_CODEBOOK_A4NX, WIDE, false },
	{ 2048, EXL3_K2_5, EXL3_K2_5, EXL3_CODEBOOK_A4NX, WIDE, false },
	{ 1024, EXL3_K3, EXL3_K3, EXL3_CODEBOOK_A4NX, WIDE, false },
	{ 65, EXL3_K3, EXL3_K3, EXL3_CODEBOOK_MUL1, WIDE, true },
	{ 700, EXL3_K2, EXL3_K2, EXL3_CODEBOOK_MUL1, NARROW, true },
	{ 1024, EXL3_K3, EXL3_K3, EXL3_CODEBOOK_MUL1, NARROW, true },
	{ 1024, EXL3_K3, EXL3_K3, EXL3_CODEBOOK_MUL1, WIDE, true },
	{ 1024, EXL3_K2, EXL3_K2, EXL3_CODEBOOK_MUL1, WIDE, true },
	{ 2048, EXL3_K3, EXL3_K3, EXL3_CODEBOOK_MUL1, NARROW, true },
	{ 2048, EXL3_K3, EXL3_K3, EXL3_CODEBOOK_MUL1, WIDE, true },
	{ 2048, EXL3_K2, EXL3_K2, EXL3_CODEBOOK_MUL1, NARROW, true },
	{ 2048, EXL3_K2, EXL3_K2, EXL3_CODEBOOK_MUL1, WIDE, true },
	{ 2048, EXL3_K2_5, EXL3_K2_5, EXL3_CODEBOOK_MUL1, NARROW, true },
	{ 1024, EXL3_K2, EXL3_K3, EXL3_CODEBOOK_MUL1, WIDE, true },
	{ 1024, EXL3_K2, EXL3_K3, EXL3_CODEBOOK_MUL1, NARROW, true }
};

/* the stored width of an expert's matrix */
static uint32_t matrix_bits(const struct test_case *test, uint32_t matrix)
{
	return matrix == DOWN_MATRIX ? test->down_bits : test->bits;
}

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
static void picks_fill(struct router_pick *picks, uint32_t rows, bool skewed,
		       uint64_t stream)
{
	for (uint32_t row = 0; row < rows; row++) {
		uint32_t count = 0;
		for (uint64_t draw = 0; count < PAIRS; draw++) {
			const uint32_t drawn =
				(uint32_t)(test_linear_hash(
						   stream,
						   (uint64_t)(row *
							      DRAW_STRIDE) +
							   draw) %
					   EXPERTS);
			const uint32_t expert =
				skewed && draw < HOT_DRAWS &&
						row % (draw + HOT_ROW_STEP) !=
							0 ?
					(uint32_t)((row + draw) % HOT_EXPERTS) :
					drawn;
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

static bool is_int8(uint32_t form)
{
	return form == INT8_FORM || form == INT8_HALVES_FORM;
}

/* the calls of a case: INT8 operands with mul1's entries alone */
static uint32_t case_forms(const struct test_case *test)
{
	return test->codebook == EXL3_CODEBOOK_MUL1 ? FORMS : INT8_FORM;
}

static bool row_is_clamped(uint32_t row)
{
	return row % CLAMPED_ROW_STEP == 0;
}

/* the INT8 call's clamped rows, or its others, within the bounds of the base call's */
static bool int8_rows_near(const float *base, const float *rows, uint32_t count,
			   bool clamped)
{
	double largest = 0.0, difference = 0.0, square = 0.0, error = 0.0;
	for (uint32_t row = 0; row < count; row++) {
		if (row_is_clamped(row) != clamped)
			continue;
		for (uint32_t column = 0; column < HIDDEN; column++) {
			const size_t value = (size_t)row * HIDDEN + column;
			const double exact = (double)base[value],
				     off = (double)rows[value] - exact;
			largest = fmax(largest, fabs(exact));
			difference = fmax(difference, fabs(off));
			square += exact * exact;
			error += off * off;
		}
	}
	const double relative = largest > 0.0 ? difference / largest :
						(double)INFINITY;
	const double rms = square > 0.0 ? sqrt(error / square) :
					  (double)INFINITY;
	(void)printf(
		"INT8 rows%s: largest relative difference %.3e, rms relative %.3e (largest %.4g)\n",
		clamped ? ", clamped" : "", relative, rms, largest);
	return test_linear_expect(
		relative <= (clamped ? INT8_CLAMPED_MOST_RELATIVE :
				       INT8_MOST_RELATIVE) &&
			rms <= (clamped ? INT8_CLAMPED_MOST_RMS :
					  INT8_MOST_RMS),
		"the INT8 rows are near the FP16 call's");
}

/* A case's INT8 rows beside the host's reference */
struct reference_case {
	const struct test_case *test;
	const unsigned char *stored[EXPERT_SETS]; /* the experts' sets */
	uint8_t *codes; /* [set]: gate, up, down */
	uint16_t (*scales)[DS41F_EXPERT_MATRICES][HIDDEN + WIDE];
	const uint16_t *rows;
	const struct router_pick *picks;
	const float *int8;
};
struct reference_worker {
	const struct reference_case *work;
	uint32_t index, rows_beyond;
	double worst_rms, worst_largest;
};

/* a matrix's codes, one byte a weight */
static uint8_t *matrix_codes(const struct reference_case *work, uint64_t set,
			     uint64_t matrix)
{
	const uint64_t bytes = (uint64_t)HIDDEN * work->test->inner;
	return work->codes + (set * DS41F_EXPERT_MATRICES + matrix) * bytes;
}

/* the worker's sets: their matrices' codes and scales */
static void *reference_codes(void *argument)
{
	const struct reference_worker *const self = argument;
	const struct reference_case *const work = self->work;
	const uint32_t inner = work->test->inner;
	for (uint32_t set = self->index; set < EXPERT_SETS;
	     set += REFERENCE_THREADS) {
		const unsigned char *stored = work->stored[set];
		for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES;
		     matrix++) {
			const uint32_t inputs = matrix == DOWN_MATRIX ? inner :
									HIDDEN;
			const uint32_t outputs = HIDDEN + inner - inputs;
			const uint32_t bits = matrix_bits(work->test, matrix);
			test_exl3_int8_codes(stored, inputs, outputs, bits,
					     matrix_codes(work, set, matrix));
			memcpy(work->scales[set][matrix],
			       stored + exl3_code_bytes(inputs, outputs,
							exl3_bits_x2(bits)),
			       (size_t)(HIDDEN + inner) * HALF_BYTES);
			stored += matrix_bytes(inputs, outputs, bits);
		}
	}
	return NULL;
}

/* a row's reference: its six experts' rows by their weights */
static void reference_row(const struct reference_case *work, uint32_t row,
			  double *output)
{
	const uint32_t inner = work->test->inner;
	double input[HIDDEN];
	for (uint32_t column = 0; column < HIDDEN; column++) {
		const uint32_t bits =
			(uint32_t)work->rows[(size_t)row * HIDDEN + column]
			<< BFLOAT16_SHIFT;
		float value;
		memcpy(&value, &bits, sizeof(value));
		input[column] = (double)value;
		output[column] = 0.0;
	}
	for (uint32_t slot = 0; slot < PAIRS; slot++) {
		const struct router_pick *const pick =
			&work->picks[row * PAIRS + slot];
		const uint32_t set = pick->expert % EXPERT_SETS;
		struct test_exl3_int8_matrix matrices[DS41F_EXPERT_MATRICES];
		for (uint32_t matrix = 0; matrix < DS41F_EXPERT_MATRICES;
		     matrix++) {
			const uint32_t inputs = matrix == DOWN_MATRIX ? inner :
									HIDDEN;
			matrices[matrix] = (struct test_exl3_int8_matrix){
				matrix_codes(work, set, matrix),
				work->scales[set][matrix],
				work->scales[set][matrix] + inputs, inputs,
				HIDDEN + inner - inputs
			};
		}
		test_exl3_int8_expert(matrices, input, (double)ACTIVATION_LIMIT,
				      (double)pick->route_weight, output);
	}
}

/* the worker's rows beside their reference */
static void *reference_rows(void *argument)
{
	struct reference_worker *const self = argument;
	const struct reference_case *const work = self->work;
	for (uint32_t row = self->index; row < work->test->rows;
	     row += REFERENCE_THREADS) {
		double output[HIDDEN];
		reference_row(work, row, output);
		double largest = 0.0, difference = 0.0, square = 0.0,
		       error = 0.0;
		for (uint32_t column = 0; column < HIDDEN; column++) {
			const double off =
				(double)work
					->int8[(size_t)row * HIDDEN + column] -
				output[column];
			largest = fmax(largest, fabs(output[column]));
			difference = fmax(difference, fabs(off));
			square += output[column] * output[column];
			error += off * off;
		}
		const double rms = sqrt(error / square),
			     relative = difference / largest;
		/* a row that is no number is beyond the bounds too */
		if (!(rms <= REFERENCE_MOST_RMS &&
		      relative <= REFERENCE_MOST_LARGEST))
			self->rows_beyond++;
		self->worst_rms = fmax(self->worst_rms, rms);
		self->worst_largest = fmax(self->worst_largest, relative);
	}
	return NULL;
}

static bool workers_run(struct reference_worker *workers, void *(*body)(void *))
{
	pthread_t threads[REFERENCE_THREADS];
	uint32_t begun = 0;
	while (begun < REFERENCE_THREADS &&
	       pthread_create(&threads[begun], NULL, body, &workers[begun]) ==
		       0)
		begun++;
	for (uint32_t index = 0; index < begun; index++)
		(void)pthread_join(threads[index], NULL);
	return begun == REFERENCE_THREADS;
}

static bool int8_rows_are_the_reference(struct reference_case *work)
{
	struct reference_worker workers[REFERENCE_THREADS] = { 0 };
	for (uint32_t index = 0; index < REFERENCE_THREADS; index++) {
		workers[index].work = work;
		workers[index].index = index;
	}
	work->codes = malloc((uint64_t)HIDDEN * work->test->inner *
			     DS41F_EXPERT_MATRICES * EXPERT_SETS);
	work->scales = malloc(EXPERT_SETS * sizeof(*work->scales));
	const bool ran = work->codes != NULL && work->scales != NULL &&
			 workers_run(workers, reference_codes) &&
			 workers_run(workers, reference_rows);
	free(work->codes);
	free(work->scales);
	if (!ran)
		return test_linear_expect(
			false, "host memory and threads for the reference");
	double rms = 0.0, largest = 0.0;
	uint32_t beyond = 0;
	for (uint32_t index = 0; index < REFERENCE_THREADS; index++) {
		rms = fmax(rms, workers[index].worst_rms);
		largest = fmax(largest, workers[index].worst_largest);
		beyond += workers[index].rows_beyond;
	}
	(void)printf(
		"INT8 rows, host reference: worst row's rms relative %.3e, largest %.3e, %u of %u rows beyond\n",
		rms, largest, beyond, work->test->rows);
	return test_linear_expect(
		beyond == 0,
		"every INT8 row is the host reference's within FP32 rounding");
}

static bool case_run(struct test_linear_card *card, const struct test_case *test, uint64_t stream)
{
	test_linear_context(
		"rows %u, stored widths %u and %u, codebook %u, columns %u",
		test->rows, test->bits, test->down_bits, test->codebook,
		test->inner);
	const uint32_t inner = test->inner, forms = case_forms(test);
	test_linear_card_clear(card);
	const uint64_t gate_up = matrix_bytes(HIDDEN, inner, test->bits);
	const uint64_t expert = DOWN_MATRIX * gate_up +
				matrix_bytes(inner, HIDDEN, test->down_bits);
	static uint64_t offsets[EXPERTS][DS41F_EXPERT_MATRICES];
	uint64_t sets[EXPERT_SETS];
	struct reference_case reference = { .test = test };
	for (uint32_t set = 0; set < EXPERT_SETS; set++) {
		const struct linear_range range =
			test_linear_card_weights(card, expert);
		unsigned char *const stored = test_linear_card_writable(card, range);
		if (stored == NULL)
			return test_linear_expect(false, "room for the experts");
		sets[set] = range.byte_offset;
		reference.stored[set] = stored;
		const uint64_t base =
			stream * STREAM_STRIDE + (uint64_t)(set * DS41F_EXPERT_MATRICES);
		matrix_fill(stored, HIDDEN, inner, test->bits, base);
		matrix_fill(stored + gate_up, HIDDEN, inner, test->bits,
			    base + 1u);
		matrix_fill(stored + DOWN_MATRIX * gate_up, inner, HIDDEN,
			    test->down_bits, base + DOWN_MATRIX);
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
	picks_fill(picks, test->rows, test->skewed, stream);
	for (uint32_t row = 0; row < test->rows; row++) {
		uint16_t *const values = rows + (size_t)row * HIDDEN;
		test_linear_values(values, HIDDEN,
				   stream * ROW_STREAM_STRIDE + row,
				   TEST_LINEAR_VALUES_PLAIN);
		for (uint32_t column = 0;
		     column < HIDDEN && !row_is_clamped(row); column++)
			values[column] =
				(uint16_t)(values[column] -
					   (ROW_EXPONENT_DOWN
					    << BFLOAT16_FRACTION_BITS));
	}
	const struct linear_range pick_range =
		test_linear_card_work(card, sizeof(*picks) * pairs);
	const struct linear_range offset_range =
		test_linear_card_work(card, sizeof(offsets));
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)test->rows * HIDDEN * HALF_BYTES);
	const struct linear_range workspace = test_linear_card_work(
		card, exl3_tcp_workspace_bytes(test->rows, inner, HIDDEN,
					       DS41F_EXL3_TC_PAIRS_PER_ROW,
					       DS41F_EXL3_TCP_ROUTE_EXPERTS));
	struct linear_range output_ranges[FORMS];
	for (uint32_t form = 0; form < forms; form++)
		output_ranges[form] = test_linear_card_work(card, (uint64_t)test->rows * HIDDEN * FLOAT_BYTES);
	passed = passed && test_linear_card_has_room(card) &&
		 test_linear_card_put(card, hidden, 0, rows, (uint64_t)test->rows * HIDDEN * HALF_BYTES) &&
		 test_linear_card_put(card, offset_range, 0, offsets, sizeof(offsets)) &&
		 test_linear_card_put(card, pick_range, 0, picks, sizeof(*picks) * pairs) &&
		 test_linear_card_load(card);
	struct kernel_launch launches[FORMS][EXL3_TCP_MOST_LAUNCHES];
	uint32_t counts[FORMS] = { 0 };
	for (uint32_t form = 0; form < forms && passed; form++) {
		const struct exl3_tcp_record tcp = {
			.picks_offset = pick_range.byte_offset,
			.expert_offsets_offset = offset_range.byte_offset,
			.hidden_offset = hidden.byte_offset,
			.workspace_offset = workspace.byte_offset,
			.output_offset = output_ranges[form].byte_offset,
			.row_count = test->rows,
			.intermediate = inner,
			.bits_x2 = exl3_bits_x2(test->bits),
			.activation_limit = ACTIVATION_LIMIT,
			.rotation = 0,
			.half_rows = form == HALVES_FORM ||
						     form == INT8_HALVES_FORM ?
					     test->rows / HALVES :
					     0u,
			.two_blocks = form == TWO_BLOCKS_FORM ? 1u : 0u
		};
		const struct exl3_tc_entries entries = {
			test->codebook,
			is_int8(form) ? EXL3_TC_FORM_I8X2 : EXL3_TC_FORM_F16,
			test->down_bits != test->bits ?
				exl3_bits_x2(test->down_bits) :
				0u,
			EXL3_TC_FRAGMENT_ORDER,
			0,
			0,
			0,
			0,
			0,
			0u
		};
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
	for (uint32_t form = 0; form < forms && passed; form++)
		passed = test_linear_card_get(card, output_ranges[form], 0,
					      outputs + (size_t)form * test->rows * HIDDEN,
					      (uint64_t)test->rows * HIDDEN * FLOAT_BYTES);
	const size_t call_values = (size_t)test->rows * HIDDEN;
	for (uint32_t form = 1; form < forms && passed; form++) {
		if (form == INT8_FORM) {
			const float *const int8 = outputs + form * call_values;
			reference.rows = rows;
			reference.picks = picks;
			reference.int8 = int8;
			passed = int8_rows_near(outputs, int8, test->rows,
						false);
			passed = int8_rows_near(outputs, int8, test->rows,
						true) &&
				 passed;
			passed = int8_rows_are_the_reference(&reference) &&
				 passed;
			continue;
		}
		const uint32_t like = form == INT8_HALVES_FORM ? INT8_FORM :
								 BASE_FORM;
		uint32_t differing_rows = 0, first_differing = UINT32_MAX;
		for (uint32_t row = 0; row < test->rows; row++) {
			const float *const base = outputs + like * call_values +
						  (size_t)row * HIDDEN;
			const float *const other = outputs +
						   form * call_values +
						   (size_t)row * HIDDEN;
			if (!bytes_identical(base, other, (size_t)(HIDDEN * FLOAT_BYTES))) {
				differing_rows++;
				first_differing = first_differing == UINT32_MAX ? row : first_differing;
			}
		}
		(void)printf(
			"rows %u width %u columns %u: %u rows of the %s call differ from the %s call (first %d)\n",
			test->rows, test->bits, inner, differing_rows,
			form_names[form], form_names[like],
			first_differing == UINT32_MAX ? -1 :
							(int)first_differing);
		passed = test_linear_expect(
			differing_rows == 0,
			"every row is the like call's, bit for bit");
	}
	uint32_t graphs[FORMS] = { 0 };
	for (uint32_t form = 0; form < forms && passed; form++)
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
	/* the INT8 call against the default call */
	const struct test_card_timing_form int8_timed[TIMED_PAIR] = {
		{ &graphs[test->rows <= EXL3_TCP_JOINT_ROWS ? HYBRID_FORM :
							      BASE_FORM],
		  1 },
		{ &graphs[INT8_FORM], 1 }
	};
	if (passed && forms > INT8_FORM &&
	    test_card_timing_pair(card->card, int8_timed, WARM_RUNS, 1,
				  TIME_SAMPLES, samples, savings)) {
		(void)printf("TIME rows=%u width=%u codebook=%u columns=%u",
			     test->rows, test->bits, test->codebook, inner);
		test_card_timing_print(samples, TIME_SAMPLES, 1.0, "default");
		test_card_timing_print(samples + TIME_SAMPLES, TIME_SAMPLES,
				       1.0, "int8");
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
