/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_tc_fitq_card_test.c: the FITQ codebook's tensor-core MoE (EXL3_CODEBOOK_FITQ, exl3_storage.h) on one
 * card against the host's FITQ decoder (fitq_codes.h) and a double-precision model of the experts. Each matrix is laid
 * out as fitq_sidecar.py writes a FITQ record's: random SyAv words in tiles of the EXL3 grid [inputs/16][outputs/16]
 * (a tile's value p at output p / 16, input p % 16), then in a card's order (EXL3_INPUT_SCALES_LAST) the FP32 row
 * scales, svh and suh, FP16 signs. EXPERT_SETS sets of
 * gate, up and down; expert e takes set e % EXPERT_SETS; each row six distinct experts of the 384 with weights.
 * The model: per matrix y = svh * H128(R (Q - centre) H128(suh * x)), R the row scales, Q the host decoder's values;
 * gate and up, the SwiGLU limit, SiLU(gate) * up, down, the route-weighted sum, all in double.
 *   - decode (exl3_tc_prepare): rows 8 and 64, intermediate 640 and 512, K2, K2.5 and K3, the short forms and from
 *     EXL3_TC_LONG_PAIRS pairs the default ones, in the FP16 form and the INT8 forms I8X2 (in the fragment k order,
 *     the natural one and lane tiles, the others' rows the fragment's bit for bit) and I8, each within its bounds of
 *     the model; the lane stream at one block, at two, at two with the pointer passes (exl3_tc_entries
 *     .pointer_passes) and with them and lean items (EXL3_TC_LEAN_ITEMS), then with the activations ahead too
 *     (exl3_tc_entries.activate_ahead), the fragment order's rows bit for bit (IDENTITY decode);
 *   - prefill (exl3_tcp_prepare): rows 512 and 1,024 (gate and up in one launch) and 2,048 (gate, then up), the base,
 *     hybrid (640) and default GEMM forms and the default with two blocks (FITQ's _rs_b2 with the residuals, its
 *     one-block forms without them: exl3_tcp_prepare), the first and last SAMPLED_ROWS rows within the FP16 form's
 *     bounds of the model, each form's whole output with the operand launches' row residuals
 *     (exl3_tcp_record.operand_residuals, the _rs forms) its output without them bit for bit; then the lane stream:
 *     the card's repacking of the sets' copies (exl3_tc_lane_stream_prepare) the host's byte for byte, and the default
 *     form over them without the residuals, with them and with them at two blocks, the natural default's rows bit for
 *     bit; TIME lines of the default form without and with the residuals, and with them at one and two blocks;
 *   - TIME lines: rows 1 to 64 (timed_row_counts) at 640, each width: mul1's FP16 call, then FITQ's in the FP16 form
 *     and I8X2 in the four k orders and A4NX's FP16 and I8X2 calls, the same TIMING_SETS sets of words (the lane
 *     stream their repacked copies), as graphs sampled in turn on the card's clock; then the natural order, lane tiles
 *     and the lane stream against the fragment order, the lane stream at one block against two and at two without
 *     the pointer passes against with them, with them against them with lean items, and I8X2 against I8 in the
 *     fragment order. Each row count first checks
 *     those orders' and forms' rows against the
 *     fragment order's, bit for bit;
 *   - the shared-suh variant of the timed words (every gate and up suh set 0's gate's, as FITQ's encoder writes a
 *     layer): at each timed row count lane tiles, the lane stream, two blocks, two with the pointer passes and with
 *     them and lean items with
 *     the shared operand rows (exl3_tc_entries.shared_gate_up_rows) against each per pair, the short and the default
 *     forms' rows bit for bit (IDENTITY shared_suh; and spread over CTAs, IDENTITY shared_suh_spread), then TIME
 *     shared_suh lines of the default forms. Each call's
 *     operand rows are the TP load's resolution of the words (exl3_tc_suh_rows_shared): before the suh are shared, at
 *     a width's first row count, the per-expert words resolve to the per-pair calls (IDENTITY per_expert_suh).
 *   - then, each width, the decode and prefill cases again at FITQ's rot_in 1024 (exl3_tc_entries.input_rotation
 *     EXL3_FITQ_WIDE_ROTATION, the wide modules' operands): the model's H1024 on the gate and up inputs, every gate and
 *     up of one suh, as a FITQ layer's; the prefill's every form also with the operands one a row
 *     (exl3_tcp_record.shared_gate_up_rows), the per-pair rows bit for bit, and its TIME line, then the lane stream's
 *     call with INT8 operands (exl3_tc_entries.form I8X2) within the model's bounds, whole and in halves, and its TIME
 *     line against the FP16 one; the decode's lane
 *     stream also with the spread shared rows and lean items (the fragment order's rows bit for bit), as TP4_FITQ
 *     serves it (EXL3_TC_LEAN_P2_TABLE2, within the model's bounds) and with the down's integer sums
 *     (EXL3_TC_LEAN_P2_TABLE2_INTEGER_DOWN, within the bounds), its combine in lane groups and, as a call of under 8
 *     rows takes it, a warp a route: the same bits.
 * It needs a CMP card free (gpu_run).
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
#include "engine/formats/fitq/fitq_codes.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_tc_choices.h"
#include "engine/library/exl3/exl3_records.h"
#include "engine/library/exl3/exl3_tc.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "support/byte_identity.h"
#include "support/card_timing.h"
#include "support/test_numerics.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"

/* the model's EXL3 tensor-core MoE modules (ds41f_exl3_tc_geometry.h) */
static const struct exl3_moe_geometry exl3_moe_geometry =
	DS41F_EXL3_MOE_GEOMETRY;

#define HIDDEN DS41F_EXL3_TC_HIDDEN
#define EXPERTS DS41F_EXL3_TCP_EXPERTS
#define PAIRS DS41F_EXL3_TC_PAIRS_PER_ROW
#define MATRICES DS41F_EXPERT_MATRICES
#define DOWN_MATRIX 2u
#define EXPERT_SETS 4u /* the model's: each set decoded once on the host */
#define TIMING_SETS \
	96u /* the timed calls': most of a call's weights from memory */
#define MOST_TC_ROWS 64u
#define MOST_TCP_ROWS 2048u
#define SAMPLED_ROWS \
	16u /* the prefill's first and last rows the model computes */
#define MOST_INNER 640u
#define TILE 16u
#define TRANSFORM 128u
#define BUTTERFLY 2u /* the transform's butterflies: pairs of values */
#define MATRIX_SIDES 2u /* a matrix's shape: inputs, outputs */
#define PREPARE_KINDS \
	2u /* the short forms, and from EXL3_TC_LONG_PAIRS pairs the default ones */
#define SAMPLED_ENDS 2u /* the first and the last SAMPLED_ROWS rows */
#define WHAT_BYTES 96u
#define ACTIVATION_LIMIT 10.0
#define WORK_CAPACITY (768ull << 20)
#define WEIGHTS_CAPACITY \
	(768ull          \
	 << 20) /* the timed sets' matrices and their lane stream copies */
#define HALF_BYTES 2u
#define FLOAT_BYTES 4u
#define WORD_BYTES 4u
#define BF16_SHIFT 16u
#define HALF_PLUS_ONE 0x3C00u
#define HALF_MINUS_ONE 0xBC00u
#define ROW_SCALE_STEPS 1024u /* a row scale: (1 + k / 1024) / 4096 */
#define ROW_SCALE_DIVISOR 4096.0f
#define SIGN_SALT 0x5u
#define ROW_SCALE_SALT 0x7u
#define WEIGHT_SALT 0x9u
#define WEIGHT_BASE 0.05f
#define WEIGHT_STEPS 1000u
#define WEIGHT_SCALE 2500.0f
#define STREAM_STRIDE 131u
#define ROW_STREAM_STRIDE 977u
#define DRAW_STRIDE 1000u
#define FIRST_STREAM 307u
#define WARM_RUNS 3u
#define TIME_SAMPLES 15u
#define LANE_STREAM_VARIANTS \
	5u /* the decode identity's lane stream: one block, two, two with the pointer passes, with lean items too, with
	      the activations ahead too */
#define LANE_STREAM_TWO_BLOCKS 1u
#define LANE_STREAM_POINTER_PASSES 2u
#define LANE_STREAM_LEAN_ITEMS 3u
#define LANE_STREAM_ACTIVATE_AHEAD 4u
/* the wide rotation's, every gate and up of one suh: the spread shared rows with lean items, and the served forms */
#define LANE_STREAM_SHARED 5u
#define LANE_STREAM_SERVED 6u
/* the served forms with the down's integer sums, the combine in lane groups (_x), then a warp a route (_x_w) */
#define LANE_STREAM_INTEGER_DOWN 7u
#define LANE_STREAM_INTEGER_DOWN_WARPS 8u
#define WIDE_STREAM_VARIANTS 9u
#define SHARED_SUH_STREAM 11u /* the one suh's signs */
#define TURN_NAME_BYTES 64u
#define TIMING_WIDTH_BASE 10 /* CARD_TEST_TIMING_WIDTH's digits */
/* bounds of a call's rows against the model: the largest difference over the largest magnitude, the rms relative;
 * FP16 and I8X2 as the A4NX forms' (ds41f_exl3_tc_cases.c), I8 one plane of 8 bits */
#define MOST_RELATIVE 2e-2
#define MOST_RMS 2e-3
#define MOST_RELATIVE_ONE_PLANE 0.15
#define MOST_RMS_ONE_PLANE 0.1

/* entries over matrices as the load places them: the lane stream's words for its own k order */
static struct exl3_tc_entries placed(struct exl3_tc_entries entries)
{
	entries.order = exl3_card_order_of(
		entries.codebook, entries.k_order == EXL3_TC_LANE_STREAM);
	return entries;
}

static const uint32_t widths[] = { EXL3_K2, EXL3_K2_5, EXL3_K3 };
/* the gate and up matrices' input rotation of the cases that run: 0 (H128) or EXL3_FITQ_WIDE_ROTATION */
static uint32_t gate_up_rotation;
/* the decode calls: FP16, I8X2 in the fragment k order, the natural one and lane tiles, I8, and lane tiles with the
 * combine a warp a route (--exl3_tc_group_combine=0, the _w entries: the fragment order's rows bit for bit) */
static const struct exl3_tc_entries tc_calls[] = {
	{ .codebook = EXL3_CODEBOOK_FITQ, .form = EXL3_TC_FORM_F16 },
	{ .codebook = EXL3_CODEBOOK_FITQ, .form = EXL3_TC_FORM_I8X2 },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_NATURAL_ORDER },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_TILES },
	{ .codebook = EXL3_CODEBOOK_FITQ, .form = EXL3_TC_FORM_I8 },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_TILES,
	  .warp_combine = 1u }
};
static const char *const order_names[EXL3_TC_K_ORDERS] = {
	"fragment", "natural", "lane_tiles", "lane_stream"
};
static const char *const form_names[EXL3_TC_FORMS] = { "f16", "i8x2", "i8",
						       "i8s" };
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

/* a set's matrices as the host decodes them: values [outputs][inputs], signs, row scales */
struct host_matrix {
	uint32_t inputs, outputs;
	uint8_t *values;
	double *in_signs, *out_signs, *row_scales;
};
struct host_set {
	struct host_matrix matrices[MATRICES];
};

static enum fitq_code_type code_of(uint32_t width)
{
	return width == EXL3_K2	  ? FITQ_T2 :
	       width == EXL3_K2_5 ? FITQ_T2P5 :
				    FITQ_T3;
}

static uint64_t code_bytes(uint64_t inputs, uint64_t outputs, uint32_t width)
{
	return exl3_code_bytes(inputs, outputs, exl3_bits_x2(width));
}

static uint64_t matrix_bytes(uint64_t inputs, uint64_t outputs, uint32_t width)
{
	return code_bytes(inputs, outputs, width) +
	       (inputs + outputs) * HALF_BYTES +
	       exl3_row_scale_bytes(EXL3_CODEBOOK_FITQ, outputs);
}

/* a card's order behind the trellis (EXL3_INPUT_SCALES_LAST): the row scales, svh, then the suh at */
static uint64_t suh_place(uint64_t outputs)
{
	return outputs * HALF_BYTES +
	       exl3_row_scale_bytes(EXL3_CODEBOOK_FITQ, outputs);
}

/* random SyAv words, suh and svh signs, row scales (1 + k / 1024) / 4096 */
static void matrix_fill(unsigned char *stored, uint64_t inputs,
			uint64_t outputs, uint32_t width, uint64_t stream)
{
	const uint64_t trellis = code_bytes(inputs, outputs, width);
	for (uint64_t word = 0; word < trellis / WORD_BYTES; word++) {
		const uint32_t bits = (uint32_t)test_linear_hash(stream, word);
		memcpy(stored + WORD_BYTES * word, &bits, WORD_BYTES);
	}
	const uint64_t svh = exl3_row_scale_bytes(EXL3_CODEBOOK_FITQ, outputs);
	for (uint64_t value = 0; value < inputs + outputs; value++) {
		const bool shared = gate_up_rotation != 0 && value < inputs &&
				    inputs == HIDDEN;
		const uint16_t sign =
			test_linear_hash((shared ? SHARED_SUH_STREAM : stream) ^
						 SIGN_SALT,
					 value) &
					1u ?
				HALF_MINUS_ONE :
				HALF_PLUS_ONE;
		memcpy(stored + trellis +
			       (value < inputs ?
					suh_place(outputs) +
						HALF_BYTES * value :
					svh + HALF_BYTES * (value - inputs)),
		       &sign, HALF_BYTES);
	}
	unsigned char *const scales = stored + trellis;
	for (uint64_t row = 0; row < outputs; row++) {
		const float scale =
			(1.0f + (float)(test_linear_hash(
						stream ^ ROW_SCALE_SALT, row) %
					ROW_SCALE_STEPS) /
					(float)ROW_SCALE_STEPS) /
			ROW_SCALE_DIVISOR;
		memcpy(scales + FLOAT_BYTES * row, &scale, FLOAT_BYTES);
	}
}

/* the lane stream's copy of a matrix (exl3_tc_lane_stream_word): its trellis words repacked, the rest as stored */
static void matrix_stream(unsigned char *copy, const unsigned char *stored,
			  uint64_t inputs, uint64_t outputs, uint32_t width)
{
	const uint64_t tiles_k = inputs / TILE, tiles_n = outputs / TILE,
		       trellis = code_bytes(inputs, outputs, width);
	const uint32_t tile_words =
		(uint32_t)(trellis / WORD_BYTES / (tiles_k * tiles_n));
	memcpy(copy, stored, matrix_bytes(inputs, outputs, width));
	for (uint64_t k = 0; k < tiles_k; k++)
		for (uint64_t n = 0; n < tiles_n; n++)
			for (uint32_t word = 0; word < tile_words; word++)
				memcpy(copy + WORD_BYTES *
						       exl3_tc_lane_stream_word(
							       k, n, word,
							       tiles_n,
							       tile_words),
				       stored + WORD_BYTES * ((k * tiles_n +
							       n) * tile_words +
							      word),
				       WORD_BYTES);
}

static double half_sign(const unsigned char *at)
{
	uint16_t bits;
	memcpy(&bits, at, HALF_BYTES);
	return bits == HALF_MINUS_ONE ? -1.0 : 1.0;
}

/* the host decoder's values of a stored matrix: tile (ti, to) of the EXL3 grid is FITQ's tile (to, ti) */
static bool matrix_decode(const unsigned char *stored, uint32_t inputs,
			  uint32_t outputs, uint32_t width,
			  struct host_matrix *out)
{
	const enum fitq_code_type code = code_of(width);
	const uint32_t words = fitq_ring_words(code, FITQ_TILE_VALUES);
	*out = (struct host_matrix){ inputs,
				     outputs,
				     malloc((size_t)inputs * outputs),
				     malloc(sizeof(double) * inputs),
				     malloc(sizeof(double) * outputs),
				     malloc(sizeof(double) * outputs) };
	if (out->values == NULL || out->in_signs == NULL ||
	    out->out_signs == NULL || out->row_scales == NULL)
		return false;
	uint32_t tile_words[FITQ_TILE_VALUES];
	uint8_t q[FITQ_TILE_VALUES];
	for (uint32_t ti = 0; ti < inputs / TILE; ti++)
		for (uint32_t to = 0; to < outputs / TILE; to++) {
			memcpy(tile_words,
			       stored + ((uint64_t)ti * (outputs / TILE) + to) *
						words * WORD_BYTES,
			       (size_t)words * WORD_BYTES);
			fitq_decode_ring(code, tile_words, FITQ_TILE_VALUES, q);
			for (uint32_t p = 0; p < FITQ_TILE_VALUES; p++)
				out->values[(size_t)(to * TILE + p / TILE) *
						    inputs +
					    (size_t)ti * TILE + p % TILE] =
					q[p];
		}
	const unsigned char *const signs =
		stored + code_bytes(inputs, outputs, width);
	for (uint32_t input = 0; input < inputs; input++)
		out->in_signs[input] = half_sign(signs + suh_place(outputs) +
						 (size_t)HALF_BYTES * input);
	for (uint32_t output = 0; output < outputs; output++) {
		float scale;
		out->out_signs[output] = half_sign(
			signs +
			exl3_row_scale_bytes(EXL3_CODEBOOK_FITQ, outputs) +
			(size_t)HALF_BYTES * output);
		memcpy(&scale, signs + (size_t)FLOAT_BYTES * output,
		       FLOAT_BYTES);
		out->row_scales[output] = (double)scale;
	}
	return true;
}

static void set_free(struct host_set *set)
{
	for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
		free(set->matrices[matrix].values);
		free(set->matrices[matrix].in_signs);
		free(set->matrices[matrix].out_signs);
		free(set->matrices[matrix].row_scales);
	}
	memset(set, 0, sizeof(*set));
}

/* the Hadamard transform of `transform` values (Sylvester order, 1 / sqrt(transform)) over each block of them */
static void hadamard_blocks(double *values, uint32_t count, uint32_t transform)
{
	const double norm = 1.0 / test_square_root((double)transform);
	for (uint32_t block = 0; block < count; block += transform) {
		double *const at = values + block;
		for (uint32_t span = 1; span < transform; span *= BUTTERFLY)
			for (uint32_t first = 0; first < transform;
			     first += BUTTERFLY * span)
				for (uint32_t index = first;
				     index < first + span; index++) {
					const double a = at[index],
						     b = at[index + span];
					at[index] = a + b;
					at[index + span] = a - b;
				}
		for (uint32_t index = 0; index < transform; index++)
			at[index] *= norm;
	}
}

/* y = svh * H128(R (Q - centre) H(suh * x)), H the matrix's input rotation: H128, or gate_up_rotation's for a gate or
 * up */
static void matrix_apply(const struct host_matrix *matrix, const double *x,
			 double *y)
{
	static double rotated[HIDDEN];
	const double centre = (double)EXL3_FITQ_CENTRE_NUMERATOR /
			      (double)EXL3_FITQ_CENTRE_DENOMINATOR;
	for (uint32_t input = 0; input < matrix->inputs; input++)
		rotated[input] = x[input] * matrix->in_signs[input];
	hadamard_blocks(rotated, matrix->inputs,
			matrix->inputs == HIDDEN && gate_up_rotation != 0 ?
				gate_up_rotation :
				TRANSFORM);
	for (uint32_t output = 0; output < matrix->outputs; output++) {
		const uint8_t *const row =
			matrix->values + (size_t)output * matrix->inputs;
		double sum = 0.0;
		for (uint32_t input = 0; input < matrix->inputs; input++)
			sum += ((double)row[input] - centre) * rotated[input];
		y[output] = sum * matrix->row_scales[output];
	}
	hadamard_blocks(y, matrix->outputs, TRANSFORM);
	for (uint32_t output = 0; output < matrix->outputs; output++)
		y[output] *= matrix->out_signs[output];
}

/* one pair: gate and up, the SwiGLU limit, SiLU(gate) * up, down; added to out times the route weight */
static void pair_add(const struct host_set *set, const double *x, double weight,
		     double *out)
{
	static double gate[MOST_INNER], up[MOST_INNER], down[HIDDEN];
	const uint32_t inner = set->matrices[0].outputs;
	matrix_apply(&set->matrices[0], x, gate);
	matrix_apply(&set->matrices[1], x, up);
	for (uint32_t index = 0; index < inner; index++) {
		const double gated = fmin(gate[index], ACTIVATION_LIMIT),
			     upped = fmin(fmax(up[index], -ACTIVATION_LIMIT),
					  ACTIVATION_LIMIT);
		gate[index] = gated / (1.0 + test_exponential(-gated)) * upped;
	}
	matrix_apply(&set->matrices[DOWN_MATRIX], gate, down);
	for (uint32_t output = 0; output < HIDDEN; output++)
		out[output] += weight * down[output];
}

/* each row's six distinct experts (ascending) and their weights */
static void picks_fill(struct router_pick *picks, uint32_t rows,
		       uint64_t stream)
{
	for (uint32_t row = 0; row < rows; row++) {
		struct router_pick *const at = picks + (size_t)row * PAIRS;
		uint32_t count = 0;
		for (uint64_t draw = 0; count < PAIRS; draw++) {
			const uint32_t expert =
				(uint32_t)(test_linear_hash(
						   stream,
						   (uint64_t)row * DRAW_STRIDE +
							   draw) %
					   EXPERTS);
			bool taken = false;
			for (uint32_t slot = 0; slot < count; slot++)
				taken = taken || at[slot].expert == expert;
			if (!taken)
				at[count++].expert = expert;
		}
		for (uint32_t first = 0; first < PAIRS; first++)
			for (uint32_t second = first + 1u; second < PAIRS;
			     second++)
				if (at[second].expert < at[first].expert) {
					const uint32_t swap = at[first].expert;
					at[first].expert = at[second].expert;
					at[second].expert = swap;
				}
		for (uint32_t slot = 0; slot < PAIRS; slot++)
			at[slot].route_weight =
				WEIGHT_BASE +
				(float)(test_linear_hash(stream ^ WEIGHT_SALT,
							 (uint64_t)row * PAIRS +
								 slot) %
					WEIGHT_STEPS) /
					WEIGHT_SCALE;
	}
}

/* the router's job table: the routed experts ascending, a run of an expert's pairs cut in jobs of at most 8 */
static void jobs_fill(struct expert_job_record *jobs, uint32_t capacity,
		      uint32_t rows, const struct router_pick *picks,
		      const uint64_t (*offsets)[MATRICES])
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

/* sets of experts on the card, expert e's matrices set e % set_count's; with hosts, each set decoded; with
 * stream_offsets, each matrix's lane stream copy too */
static bool experts_fill(struct test_linear_card *card, uint32_t inner,
			 uint32_t width, uint32_t set_count, uint64_t stream,
			 uint64_t (*offsets)[MATRICES], struct host_set *hosts,
			 uint64_t (*stream_offsets)[MATRICES])
{
	const uint64_t shapes[MATRICES][MATRIX_SIDES] = { { HIDDEN, inner },
							  { HIDDEN, inner },
							  { inner, HIDDEN } };
	uint64_t set_offsets[TIMING_SETS][MATRICES],
		set_stream_offsets[TIMING_SETS][MATRICES];
	for (uint32_t set = 0; set < set_count; set++)
		for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
			const struct linear_range range =
				test_linear_card_weights(
					card,
					matrix_bytes(shapes[matrix][0],
						     shapes[matrix][1], width));
			unsigned char *const stored =
				test_linear_card_writable(card, range);
			if (stored == NULL)
				return test_linear_expect(
					false, "room for the experts");
			set_offsets[set][matrix] = range.byte_offset;
			matrix_fill(stored, shapes[matrix][0],
				    shapes[matrix][1], width,
				    stream * STREAM_STRIDE +
					    (uint64_t)set * MATRICES + matrix);
			if (hosts != NULL &&
			    !matrix_decode(stored, (uint32_t)shapes[matrix][0],
					   (uint32_t)shapes[matrix][1], width,
					   &hosts[set].matrices[matrix]))
				return test_linear_expect(false, "host memory");
			if (stream_offsets == NULL)
				continue;
			const struct linear_range copy_range =
				test_linear_card_weights(
					card,
					matrix_bytes(shapes[matrix][0],
						     shapes[matrix][1], width));
			unsigned char *const copy =
				test_linear_card_writable(card, copy_range);
			if (copy == NULL)
				return test_linear_expect(
					false,
					"room for the lane stream copies");
			set_stream_offsets[set][matrix] =
				copy_range.byte_offset;
			matrix_stream(copy, stored, shapes[matrix][0],
				      shapes[matrix][1], width);
		}
	for (uint32_t expert = 0; expert < EXPERTS; expert++) {
		memcpy(offsets[expert], set_offsets[expert % set_count],
		       sizeof(offsets[expert]));
		if (stream_offsets != NULL)
			memcpy(stream_offsets[expert],
			       set_stream_offsets[expert % set_count],
			       sizeof(stream_offsets[expert]));
	}
	return true;
}

/* the model's rows [first, first + count) of a call: double */
static void model_rows(const struct host_set *hosts, const uint16_t *rows,
		       const struct router_pick *picks, uint32_t first,
		       uint32_t count, double *out)
{
	static double x[HIDDEN];
	memset(out, 0, sizeof(double) * count * HIDDEN);
	for (uint32_t row = 0; row < count; row++) {
		for (uint32_t input = 0; input < HIDDEN; input++) {
			const uint32_t bits =
				(uint32_t)rows[(size_t)(first + row) * HIDDEN +
					       input]
				<< BF16_SHIFT;
			float value;
			memcpy(&value, &bits, FLOAT_BYTES);
			x[input] = (double)value;
		}
		for (uint32_t slot = 0; slot < PAIRS; slot++) {
			const struct router_pick *const pick =
				&picks[(size_t)(first + row) * PAIRS + slot];
			pair_add(&hosts[pick->expert % EXPERT_SETS], x,
				 (double)pick->route_weight,
				 out + (size_t)row * HIDDEN);
		}
	}
}

/* a call's rows against the model's: the largest difference over the largest magnitude, the rms relative */
static bool rows_agree(const char *what, const float *candidate,
		       const double *reference, uint32_t rows, uint32_t form)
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
						difference,
		     rms = magnitudes > 0.0 ? sqrt(squares / magnitudes) :
					      sqrt(squares);
	const bool one_plane = form == EXL3_TC_FORM_I8;
	(void)printf(
		"%s form %s: largest relative difference %.3e, rms relative %.3e (largest %.4g)\n",
		what, form_names[form], relative, rms, largest);
	return test_linear_expect(
		relative <= (one_plane ? MOST_RELATIVE_ONE_PLANE :
					 MOST_RELATIVE) &&
			rms <= (one_plane ? MOST_RMS_ONE_PLANE : MOST_RMS) &&
			largest > 0.0,
		"a call's rows agree with the host decoder's model");
}

static void rows_fill(uint16_t *rows, uint32_t count, uint64_t stream)
{
	for (uint32_t row = 0; row < count; row++)
		test_linear_values(rows + (size_t)row * HIDDEN, HIDDEN,
				   stream * ROW_STREAM_STRIDE + row,
				   TEST_LINEAR_VALUES_PLAIN);
}

static uint16_t tc_rows[MOST_TC_ROWS * HIDDEN];
static struct router_pick tc_picks[MOST_TC_ROWS * PAIRS];
static struct expert_job_record tc_jobs[MOST_TC_ROWS * PAIRS];
static float tc_output[MOST_TC_ROWS * HIDDEN];
static float tc_fragment_output
	[MOST_TC_ROWS *
	 HIDDEN]; /* the I8X2 fragment order's, for the other k orders' */
/* the integer down sums' rows with the combine in lane groups, for the warp a route's */
static float tc_integer_output[MOST_TC_ROWS * HIDDEN];
static double tc_model[MOST_TC_ROWS * HIDDEN];
static uint64_t expert_offsets[EXPERTS][MATRICES];
/* the timed calls' lane stream copies of the experts, and their job table */
static uint64_t stream_offsets[EXPERTS][MATRICES];
static struct expert_job_record tc_stream_jobs[MOST_TC_ROWS * PAIRS];

/* the decode call (exl3_tc_prepare): every form against the model */
static bool tc_case(struct test_linear_card *card, uint32_t rows,
		    uint32_t inner, uint32_t width, uint64_t stream)
{
	test_linear_context("decode: rows %u, intermediate %u, width %u", rows,
			    inner, width);
	test_linear_card_clear(card);
	struct host_set hosts[EXPERT_SETS] = { 0 };
	bool passed = experts_fill(card, inner, width, EXPERT_SETS, stream,
				   expert_offsets, hosts, stream_offsets);
	picks_fill(tc_picks, rows, stream);
	rows_fill(tc_rows, rows, stream);
	const uint32_t capacity = rows * PAIRS;
	jobs_fill(tc_jobs, capacity, rows, tc_picks,
		  (const uint64_t (*)[MATRICES])expert_offsets);
	jobs_fill(tc_stream_jobs, capacity, rows, tc_picks,
		  (const uint64_t (*)[MATRICES])stream_offsets);
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)rows * HIDDEN * HALF_BYTES);
	const struct linear_range jobs =
		test_linear_card_work(card, sizeof(*tc_jobs) * capacity);
	const struct linear_range stream_jobs =
		test_linear_card_work(card, sizeof(*tc_jobs) * capacity);
	const struct linear_range workspace = test_linear_card_work(
		card, exl3_tc_workspace_bytes(capacity, inner, HIDDEN));
	const struct linear_range output = test_linear_card_work(
		card, (uint64_t)rows * HIDDEN * FLOAT_BYTES);
	passed = passed && test_linear_card_has_room(card) &&
		 test_linear_card_put(card, hidden, 0, tc_rows,
				      (uint64_t)rows * HIDDEN * HALF_BYTES) &&
		 test_linear_card_put(card, jobs, 0, tc_jobs,
				      sizeof(*tc_jobs) * capacity) &&
		 test_linear_card_put(card, stream_jobs, 0, tc_stream_jobs,
				      sizeof(*tc_jobs) * capacity) &&
		 test_linear_card_load(card);
	if (passed)
		model_rows(hosts, tc_rows, tc_picks, 0, rows, tc_model);
	const uint32_t prepares =
		capacity >= EXL3_TC_LONG_PAIRS ? PREPARE_KINDS : 1u;
	for (uint32_t prepare = 0; prepare < prepares && passed; prepare++) {
		for (uint32_t call = 0; call < COUNT_OF(tc_calls) && passed;
		     call++) {
			struct exl3_tc_entries entries = tc_calls[call];
			entries.input_rotation = gate_up_rotation;
			const struct exl3_tc_record record = {
				.jobs_offset = jobs.byte_offset,
				.hidden_offset = hidden.byte_offset,
				.workspace_offset = workspace.byte_offset,
				.output_offset = output.byte_offset,
				.row_count = rows,
				.job_capacity = capacity,
				.intermediate = inner,
				.bits_x2 = exl3_bits_x2(width),
				.activation_limit = (float)ACTIVATION_LIMIT
			};
			struct kernel_launch launches[EXL3_TC_LAUNCHES];
			char what[WHAT_BYTES];
			(void)snprintf(what, sizeof(what),
				       "decode rows %u inner %u width %u %s %s",
				       rows, inner, width,
				       prepare == 0 ? "short" : "default",
				       order_names[entries.k_order]);
			passed = test_linear_expect_status(
					 exl3_tc_prepare_entries(
						 &record, placed(entries),
						 prepare == 0 ?
							 EXL3_TC_SHORT_FORMS :
							 EXL3_TC_DEFAULT_FORMS,
						 &exl3_moe_geometry,
						 card->arena_byte_count,
						 &backend_cuda_value,
						 card->card, launches),
					 STATUS_OK, "a FITQ call prepares") &&
				 test_linear_card_run(card, launches,
						      EXL3_TC_LAUNCHES) &&
				 test_linear_card_fetch(card) &&
				 test_linear_card_get(card, output, 0,
						      tc_output,
						      (uint64_t)rows * HIDDEN *
							      FLOAT_BYTES) &&
				 rows_agree(what, tc_output, tc_model, rows,
					    entries.form);
			if (passed && entries.form == EXL3_TC_FORM_I8X2 &&
			    entries.k_order == EXL3_TC_FRAGMENT_ORDER)
				memcpy(tc_fragment_output, tc_output,
				       (size_t)rows * HIDDEN * FLOAT_BYTES);
			if (passed && entries.k_order != EXL3_TC_FRAGMENT_ORDER)
				passed = test_linear_expect(
					memcmp(tc_output, tc_fragment_output,
					       (size_t)rows * HIDDEN *
						       FLOAT_BYTES) == 0,
					"the other k order's rows are the fragment order's, bit for bit");
		}
		/* the lane stream's products at one block, at two, at two with the pointer passes, with lean items and
		 * with the activations ahead over the stream words, the fragment order's rows bit for bit */
		const uint32_t variants = gate_up_rotation != 0 ?
						  WIDE_STREAM_VARIANTS :
						  LANE_STREAM_VARIANTS;
		for (uint32_t variant = 0; variant < variants && passed;
		     variant++) {
			const bool served = variant == LANE_STREAM_SERVED,
				   warps = variant ==
					   LANE_STREAM_INTEGER_DOWN_WARPS,
				   integer_down =
					   warps ||
					   variant == LANE_STREAM_INTEGER_DOWN;
			const uint32_t
				two_blocks = variant >= LANE_STREAM_TWO_BLOCKS ?
						     1u :
						     0u,
				pointer_passes =
					integer_down ?
						EXL3_TC_LEAN_P2_TABLE2_INTEGER_DOWN :
					served ? EXL3_TC_LEAN_P2_TABLE2 :
					variant >= LANE_STREAM_LEAN_ITEMS ?
						 EXL3_TC_LEAN_ITEMS :
					variant >= LANE_STREAM_POINTER_PASSES ?
						 1u :
						 0u,
				activate_ahead =
					variant >= LANE_STREAM_ACTIVATE_AHEAD ?
						1u :
						0u;
			const struct exl3_tc_record record = {
				.jobs_offset = stream_jobs.byte_offset,
				.hidden_offset = hidden.byte_offset,
				.workspace_offset = workspace.byte_offset,
				.output_offset = output.byte_offset,
				.row_count = rows,
				.job_capacity = capacity,
				.intermediate = inner,
				.bits_x2 = exl3_bits_x2(width),
				.activation_limit = (float)ACTIVATION_LIMIT
			};
			const struct exl3_tc_entries entries = {
				.codebook = EXL3_CODEBOOK_FITQ,
				.form = EXL3_TC_FORM_I8X2,
				.k_order = EXL3_TC_LANE_STREAM,
				.two_blocks = two_blocks,
				.shared_gate_up_rows =
					variant >= LANE_STREAM_SHARED ?
						EXL3_TC_SHARED_ROWS_SPREAD :
						0u,
				.pointer_passes = pointer_passes,
				.activate_ahead = activate_ahead,
				.warp_combine = warps ? 1u : 0u,
				.input_rotation = gate_up_rotation
			};
			struct kernel_launch launches[EXL3_TC_LAUNCHES];
			passed = test_linear_expect_status(
					 exl3_tc_prepare_entries(
						 &record, placed(entries),
						 prepare == 0 ?
							 EXL3_TC_SHORT_FORMS :
							 EXL3_TC_DEFAULT_FORMS,
						 &exl3_moe_geometry,
						 card->arena_byte_count,
						 &backend_cuda_value,
						 card->card, launches),
					 STATUS_OK,
					 "the lane stream prepares") &&
				 test_linear_card_run(card, launches,
						      EXL3_TC_LAUNCHES) &&
				 test_linear_card_fetch(card) &&
				 test_linear_card_get(
					 card, output, 0, tc_output,
					 (uint64_t)rows * HIDDEN * FLOAT_BYTES);
			if (!passed)
				break;
			if (warps) {
				passed = test_linear_expect(
					memcmp(tc_output, tc_integer_output,
					       (size_t)rows * HIDDEN *
						       FLOAT_BYTES) == 0,
					"the integer down sums' combine, a warp a route: the lane groups' bits");
				continue;
			}
			if (integer_down) {
				memcpy(tc_integer_output, tc_output,
				       (size_t)rows * HIDDEN * FLOAT_BYTES);
				passed = rows_agree("decode wide integer down",
						    tc_output, tc_model, rows,
						    EXL3_TC_FORM_I8X2);
				continue;
			}
			if (served) {
				passed = rows_agree("decode wide served",
						    tc_output, tc_model, rows,
						    EXL3_TC_FORM_I8X2);
				continue;
			}
			const bool same = memcmp(tc_output, tc_fragment_output,
						 (size_t)rows * HIDDEN *
							 FLOAT_BYTES) == 0;
			(void)printf(
				"IDENTITY decode rows=%u inner=%u bits_x2=%u %s lane_stream "
				"two_blocks=%u pointer_passes=%u activate_ahead=%u %s\n",
				rows, inner, exl3_bits_x2(width),
				prepare == 0 ? "short" : "default", two_blocks,
				pointer_passes, activate_ahead,
				same ? "same" : "DIFFERENT");
			passed = test_linear_expect(
				same,
				"the lane stream's rows are the fragment order's, bit for bit");
		}
	}
	for (uint32_t set = 0; set < EXPERT_SETS; set++)
		set_free(&hosts[set]);
	return passed;
}

/* the natural default prefill form's sampled rows, for the lane stream's */
static float natural_rows[SAMPLED_ENDS * SAMPLED_ROWS * HIDDEN];
/* the lane stream's and the timed prefill calls: the default form summing each operand row in every column block,
 * reading the operand launches' row residuals (the _rs forms), reading them at two blocks a multiprocessor (_rs_b2),
 * and at two blocks with the gate/up operands one a row (exl3_tcp_record.shared_gate_up_rows) */
enum tcp_call {
	TCP_CALL_SUMS,
	TCP_CALL_RESIDUALS,
	TCP_CALL_TWO_BLOCKS,
	TCP_CALL_SHARED_ROWS,
	TCP_CALLS
};
/* a case's calls: the shared operand rows on words of one gate and up suh alone (matrix_fill at gate_up_rotation) */
static uint32_t tcp_call_count(void)
{
	return gate_up_rotation != 0 ? TCP_CALLS : TCP_CALL_SHARED_ROWS;
}

/* the lane stream's repacking (exl3_tc_lane_stream_prepare) of the sets' work-region copies, each against the host's
 * repacking (matrix_stream) byte for byte; then the default prefill form's calls (enum tcp_call) over them
 * (exl3_tcp_record.lane_stream), their sampled rows the natural default's bit for bit */
static bool tcp_stream_case(struct test_linear_card *card, uint32_t rows,
			    uint32_t inner, uint32_t width,
			    const struct linear_range (*copies)[MATRICES],
			    struct linear_range stream_range,
			    struct linear_range pick_range,
			    struct linear_range hidden,
			    struct linear_range workspace,
			    struct linear_range output, float *outputs)
{
	const uint64_t shapes[MATRICES][MATRIX_SIDES] = { { HIDDEN, inner },
							  { HIDDEN, inner },
							  { inner, HIDDEN } };
	static const uint32_t first_projections[] = { 0u, DOWN_MATRIX };
	struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
	bool passed = true;
	for (uint32_t launch = 0;
	     launch < COUNT_OF(first_projections) && passed; launch++) {
		const struct exl3_tc_stream_record repack = {
			.expert_offsets_offset = stream_range.byte_offset,
			.first_projection = first_projections[launch],
			.projections = first_projections[launch] ==
						       DOWN_MATRIX ?
					       1u :
					       DOWN_MATRIX,
			.intermediate = inner,
			.bits_x2 = exl3_bits_x2(width),
			.expert_count = EXPERT_SETS
		};
		passed = test_linear_expect_status(
			exl3_tc_lane_stream_prepare(
				&repack, &exl3_moe_geometry,
				card->arena_byte_count, &backend_cuda_value,
				card->card, &launches[launch]),
			STATUS_OK, "the lane stream's repacking prepares");
	}
	passed = passed &&
		 test_linear_card_run(card, launches,
				      COUNT_OF(first_projections)) &&
		 test_linear_card_fetch(card);
	for (uint32_t set = 0; set < EXPERT_SETS && passed; set++)
		for (uint32_t matrix = 0; matrix < MATRICES && passed;
		     matrix++) {
			const uint64_t bytes = matrix_bytes(
				shapes[matrix][0], shapes[matrix][1], width);
			unsigned char *const expected = malloc(bytes),
					     *const repacked = malloc(bytes);
			passed = test_linear_expect(expected != NULL &&
							    repacked != NULL,
						    "host memory") &&
				 test_linear_card_get(card, copies[set][matrix],
						      0, repacked, bytes);
			if (passed && expected != NULL)
				matrix_stream(expected,
					      test_linear_card_stored(
						      card,
						      copies[set][matrix]),
					      shapes[matrix][0],
					      shapes[matrix][1], width);
			passed =
				passed && expected != NULL &&
				repacked != NULL &&
				test_linear_expect(
					memcmp(expected, repacked, bytes) == 0,
					"the card's lane stream is the host's, byte for byte");
			free(expected);
			free(repacked);
		}
	for (uint32_t call = 0; call < tcp_call_count() && passed; call++) {
		const struct exl3_tcp_record record = {
			.picks_offset = pick_range.byte_offset,
			.expert_offsets_offset = stream_range.byte_offset,
			.hidden_offset = hidden.byte_offset,
			.workspace_offset = workspace.byte_offset,
			.output_offset = output.byte_offset,
			.row_count = rows,
			.intermediate = inner,
			.bits_x2 = exl3_bits_x2(width),
			.activation_limit = (float)ACTIVATION_LIMIT,
			.two_blocks = call >= TCP_CALL_TWO_BLOCKS ? 1u : 0u,
			.operand_residuals = call != TCP_CALL_SUMS ? 1u : 0u,
			.shared_gate_up_rows =
				call == TCP_CALL_SHARED_ROWS ? 1u : 0u
		};
		const struct exl3_tc_entries entries = {
			.codebook = EXL3_CODEBOOK_FITQ,
			.form = EXL3_TC_FORM_F16,
			.k_order = EXL3_TC_LANE_STREAM,
			.input_rotation = gate_up_rotation
		};
		uint32_t count = 0;
		passed = test_linear_expect_status(
				 exl3_tcp_prepare_entries(
					 &record, placed(entries),
					 EXL3_TCP_DEFAULT_FORM,
					 &exl3_moe_geometry,
					 card->arena_byte_count,
					 &backend_cuda_value, card->card,
					 launches, &count),
				 STATUS_OK,
				 "a FITQ lane stream prefill call prepares") &&
			 test_linear_card_run(card, launches, count) &&
			 test_linear_card_fetch(card) &&
			 test_linear_card_get(card, output, 0, outputs,
					      (uint64_t)rows * HIDDEN *
						      FLOAT_BYTES);
		if (passed)
			memmove(outputs + (size_t)SAMPLED_ROWS * HIDDEN,
				outputs +
					(size_t)(rows - SAMPLED_ROWS) * HIDDEN,
				sizeof(float) * SAMPLED_ROWS * HIDDEN);
		passed =
			passed &&
			test_linear_expect(
				bytes_identical(outputs, natural_rows,
						sizeof(float) * SAMPLED_ENDS *
							SAMPLED_ROWS * HIDDEN),
				"the lane stream prefill's rows are the natural default's, bit for bit");
	}
	return passed;
}

/* the prefill call's INT8 operands (exl3_tc_entries.form I8X2) over the lane stream's words of one gate and up suh:
 * its sampled rows within the model's bounds, the call in halves (exl3_tcp_record.half_rows) the whole call's rows bit
 * for bit, then its TIME line against the FP16 call of the same words as TP4_FITQ serves it (two blocks, a gate/up
 * operand a row) */
static bool tcp_int8_case(struct test_linear_card *card, uint32_t rows,
			  uint32_t inner, uint32_t width,
			  struct exl3_tcp_record record,
			  struct linear_range output, const double *model,
			  float *outputs, float *half_outputs)
{
	enum { INT8_WHOLE, INT8_HALVES, INT8_CALLS };
	const uint64_t bytes = (uint64_t)rows * HIDDEN * FLOAT_BYTES;
	struct exl3_tc_entries entries = { .codebook = EXL3_CODEBOOK_FITQ,
					   .form = EXL3_TC_FORM_I8X2,
					   .k_order = EXL3_TC_LANE_STREAM,
					   .input_rotation = gate_up_rotation };
	struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
	uint32_t count = 0;
	bool passed = true;
	for (uint32_t call = 0; call < INT8_CALLS && passed; call++) {
		record.half_rows =
			call == INT8_HALVES ? rows / INT8_CALLS - 1u : 0u;
		passed = test_linear_expect_status(
				 exl3_tcp_prepare_entries(
					 &record, placed(entries),
					 EXL3_TCP_DEFAULT_FORM,
					 &exl3_moe_geometry,
					 card->arena_byte_count,
					 &backend_cuda_value, card->card,
					 launches, &count),
				 STATUS_OK,
				 "a FITQ INT8 prefill call prepares") &&
			 test_linear_card_run(card, launches, count) &&
			 test_linear_card_fetch(card) &&
			 test_linear_card_get(
				 card, output, 0,
				 call == INT8_HALVES ? half_outputs : outputs,
				 bytes);
	}
	record.half_rows = 0;
	passed = passed &&
		 test_linear_expect(memcmp(outputs, half_outputs, bytes) == 0,
				    "the INT8 prefill call in halves gives the "
				    "whole call's rows, bit for bit");
	if (!passed)
		return false;
	(void)printf(
		"IDENTITY prefill rows=%u inner=%u bits_x2=%u i8x2 halves=same\n",
		rows, inner, exl3_bits_x2(width));
	memmove(outputs + (size_t)SAMPLED_ROWS * HIDDEN,
		outputs + (size_t)(rows - SAMPLED_ROWS) * HIDDEN,
		sizeof(float) * SAMPLED_ROWS * HIDDEN);
	char what[WHAT_BYTES];
	(void)snprintf(what, sizeof(what), "prefill rows %u inner %u width %u",
		       rows, inner, width);
	if (!rows_agree(what, outputs, model, SAMPLED_ENDS * SAMPLED_ROWS,
			EXL3_TC_FORM_I8X2))
		return false;
	static const enum exl3_tc_form forms[TEST_CARD_TIMING_FORMS] = {
		EXL3_TC_FORM_F16, EXL3_TC_FORM_I8X2
	};
	uint32_t graphs[TEST_CARD_TIMING_FORMS];
	for (uint32_t form = 0; form < TEST_CARD_TIMING_FORMS && passed;
	     form++) {
		entries.form = forms[form];
		passed = test_linear_expect_status(
				 exl3_tcp_prepare_entries(
					 &record, placed(entries),
					 EXL3_TCP_DEFAULT_FORM,
					 &exl3_moe_geometry,
					 card->arena_byte_count,
					 &backend_cuda_value, card->card,
					 launches, &count),
				 STATUS_OK,
				 "a timed FITQ prefill call prepares") &&
			 test_linear_expect_status(
				 backend_cuda_value.graph_capture(
					 card->card, launches, count,
					 &graphs[form]),
				 STATUS_OK,
				 "a prefill call is captured as a graph");
	}
	static double samples[TEST_CARD_TIMING_FORMS * TIME_SAMPLES],
		savings[TIME_SAMPLES];
	const struct test_card_timing_form timed[TEST_CARD_TIMING_FORMS] = {
		{ &graphs[0], 1 }, { &graphs[1], 1 }
	};
	if (!passed || !test_card_timing_pair(card->card, timed, WARM_RUNS, 1,
					      TIME_SAMPLES, samples, savings))
		return passed;
	(void)printf("TIME prefill lane stream rows=%u intermediate=%u "
		     "bits_x2=%u",
		     rows, inner, exl3_bits_x2(width));
	for (uint32_t form = 0; form < TEST_CARD_TIMING_FORMS; form++)
		test_card_timing_print(samples + (size_t)form * TIME_SAMPLES,
				       TIME_SAMPLES, 1.0,
				       form_names[forms[form]]);
	test_card_timing_print(savings, TIME_SAMPLES, 1.0, "saving");
	(void)printf("\n");
	return passed;
}

/* the prefill call (exl3_tcp_prepare): each GEMM form's first and last rows against the model */
static bool tcp_case(struct test_linear_card *card, uint32_t rows,
		     uint32_t inner, uint32_t width, uint64_t stream)
{
	test_linear_context("prefill: rows %u, intermediate %u, width %u", rows,
			    inner, width);
	test_linear_card_clear(card);
	struct host_set hosts[EXPERT_SETS] = { 0 };
	const uint32_t pairs = rows * PAIRS;
	struct router_pick *const picks = malloc(sizeof(*picks) * pairs);
	uint16_t *const hidden_rows =
		malloc((size_t)rows * HIDDEN * HALF_BYTES);
	float *const outputs = malloc((size_t)rows * HIDDEN * FLOAT_BYTES);
	/* a form's whole output with the operand launches' row residuals (the _rs forms) */
	float *const residual_outputs =
		malloc((size_t)rows * HIDDEN * FLOAT_BYTES);
	double *const model =
		malloc(sizeof(double) * SAMPLED_ENDS * SAMPLED_ROWS * HIDDEN);
	bool passed = test_linear_expect(picks != NULL && hidden_rows != NULL &&
						 outputs != NULL &&
						 residual_outputs != NULL &&
						 model != NULL,
					 "host memory") &&
		      experts_fill(card, inner, width, EXPERT_SETS, stream,
				   expert_offsets, hosts, NULL);
	if (passed) {
		picks_fill(picks, rows, stream);
		rows_fill(hidden_rows, rows, stream);
	}
	const struct linear_range pick_range =
		test_linear_card_work(card, sizeof(*picks) * pairs);
	const struct linear_range offset_range =
		test_linear_card_work(card, sizeof(expert_offsets));
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)rows * HIDDEN * HALF_BYTES);
	const struct linear_range workspace = test_linear_card_work(
		card, exl3_tcp_workspace_bytes(rows, inner, HIDDEN, PAIRS,
					       DS41F_EXL3_TCP_ROUTE_EXPERTS));
	const struct linear_range output = test_linear_card_work(
		card, (uint64_t)rows * HIDDEN * FLOAT_BYTES);
	/* the lane stream: the sets' matrices again in the work region (fetched after the card repacks them), expert e
	 * set e % EXPERT_SETS's copies */
	const uint64_t shapes[MATRICES][MATRIX_SIDES] = { { HIDDEN, inner },
							  { HIDDEN, inner },
							  { inner, HIDDEN } };
	struct linear_range copies[EXPERT_SETS][MATRICES];
	for (uint32_t set = 0; set < EXPERT_SETS && passed; set++)
		for (uint32_t matrix = 0; matrix < MATRICES; matrix++) {
			const uint64_t bytes = matrix_bytes(
				shapes[matrix][0], shapes[matrix][1], width);
			copies[set][matrix] =
				test_linear_card_work(card, bytes);
			passed = passed &&
				 test_linear_card_put(
					 card, copies[set][matrix], 0,
					 test_linear_card_stored(
						 card,
						 (struct linear_range){
							 expert_offsets[set]
								       [matrix],
							 bytes }),
					 bytes);
		}
	for (uint32_t expert = 0; expert < EXPERTS && passed; expert++)
		for (uint32_t matrix = 0; matrix < MATRICES; matrix++)
			stream_offsets[expert][matrix] =
				copies[expert % EXPERT_SETS][matrix].byte_offset;
	const struct linear_range stream_range =
		test_linear_card_work(card, sizeof(stream_offsets));
	passed = passed && test_linear_card_has_room(card) &&
		 test_linear_card_put(card, stream_range, 0, stream_offsets,
				      sizeof(stream_offsets)) &&
		 test_linear_card_put(card, hidden, 0, hidden_rows,
				      (uint64_t)rows * HIDDEN * HALF_BYTES) &&
		 test_linear_card_put(card, offset_range, 0, expert_offsets,
				      sizeof(expert_offsets)) &&
		 test_linear_card_put(card, pick_range, 0, picks,
				      sizeof(*picks) * pairs) &&
		 test_linear_card_load(card);
	if (passed) {
		model_rows(hosts, hidden_rows, picks, 0, SAMPLED_ROWS, model);
		model_rows(hosts, hidden_rows, picks, rows - SAMPLED_ROWS,
			   SAMPLED_ROWS, model + (size_t)SAMPLED_ROWS * HIDDEN);
	}
	/* the base, hybrid (640 only) and default forms, then the default with two blocks (FITQ's _rs_b2 with the
	 * residuals, its one-block forms without them) */
	static const enum exl3_tcp_call_form call_forms[] = {
		EXL3_TCP_BASE_FORM, EXL3_TCP_HYBRID_FORM, EXL3_TCP_DEFAULT_FORM,
		EXL3_TCP_DEFAULT_FORM
	};
	static const char *const call_names[] = { "base", "hybrid", "default",
						  "default two blocks" };
	for (uint32_t call = 0; call < COUNT_OF(call_forms) && passed; call++) {
		if (call_forms[call] == EXL3_TCP_HYBRID_FORM &&
		    inner != MOST_INNER)
			continue;
		const struct exl3_tc_entries entries = {
			.codebook = EXL3_CODEBOOK_FITQ,
			.form = EXL3_TC_FORM_F16,
			.input_rotation = gate_up_rotation
		};
		char what[WHAT_BYTES];
		(void)snprintf(what, sizeof(what),
			       "prefill rows %u inner %u width %u %s", rows,
			       inner, width, call_names[call]);
		/* with the operand launches' row residuals (into residual_outputs), then without them (outputs); on
		 * words of one gate and up suh both again with the operands one a row (into residual_outputs) */
		static const struct {
			uint32_t residuals, shared_rows;
			const char *name;
		} settings[] = { { 1u, 0u, "row_residuals" },
				 { 0u, 0u, "sums" },
				 { 1u, 1u, "shared_rows_residuals" },
				 { 0u, 1u, "shared_rows_sums" } };
		enum { SUMS_SETTING = 1, PAIR_SETTINGS = 2 };
		const uint32_t setting_count = gate_up_rotation != 0 ?
						       COUNT_OF(settings) :
						       PAIR_SETTINGS;
		for (uint32_t setting = 0; setting < setting_count && passed;
		     setting++) {
			const struct exl3_tcp_record record = {
				.picks_offset = pick_range.byte_offset,
				.expert_offsets_offset =
					offset_range.byte_offset,
				.hidden_offset = hidden.byte_offset,
				.workspace_offset = workspace.byte_offset,
				.output_offset = output.byte_offset,
				.row_count = rows,
				.intermediate = inner,
				.bits_x2 = exl3_bits_x2(width),
				.activation_limit = (float)ACTIVATION_LIMIT,
				.two_blocks =
					call + 1u == COUNT_OF(call_forms) ? 1u :
									    0u,
				.operand_residuals =
					settings[setting].residuals,
				.shared_gate_up_rows =
					settings[setting].shared_rows
			};
			struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
			uint32_t count = 0;
			passed = test_linear_expect_status(
					 exl3_tcp_prepare_entries(
						 &record, placed(entries),
						 call_forms[call],
						 &exl3_moe_geometry,
						 card->arena_byte_count,
						 &backend_cuda_value,
						 card->card, launches, &count),
					 STATUS_OK,
					 "a FITQ prefill call prepares") &&
				 test_linear_card_run(card, launches, count) &&
				 test_linear_card_fetch(card) &&
				 test_linear_card_get(card, output, 0,
						      setting == SUMS_SETTING ?
							      outputs :
							      residual_outputs,
						      (uint64_t)rows * HIDDEN *
							      FLOAT_BYTES);
			if (!passed || setting == 0)
				continue;
			const bool same = memcmp(outputs, residual_outputs,
						 (size_t)rows * HIDDEN *
							 FLOAT_BYTES) == 0;
			(void)printf(
				"IDENTITY prefill rows=%u inner=%u bits_x2=%u %s %s=%s\n",
				rows, inner, exl3_bits_x2(width),
				call_names[call],
				settings[setting == SUMS_SETTING ? 0 : setting]
					.name,
				same ? "same" : "DIFFERENT");
			passed = test_linear_expect(
				same,
				"the prefill's rows with the operand launches' residuals or its operands one a "
				"row are its sums', bit for bit");
		}
		/* the sampled rows side by side: the first, then the last */
		if (passed)
			memmove(outputs + (size_t)SAMPLED_ROWS * HIDDEN,
				outputs +
					(size_t)(rows - SAMPLED_ROWS) * HIDDEN,
				sizeof(float) * SAMPLED_ROWS * HIDDEN);
		passed = passed && rows_agree(what, outputs, model,
					      SAMPLED_ENDS * SAMPLED_ROWS,
					      EXL3_TC_FORM_F16);
		if (passed && call_forms[call] == EXL3_TCP_DEFAULT_FORM &&
		    call + 1u < COUNT_OF(call_forms))
			memcpy(natural_rows, outputs,
			       sizeof(float) * SAMPLED_ENDS * SAMPLED_ROWS *
				       HIDDEN);
	}
	/* TIME: the default form's calls (enum tcp_call), the sums against the residuals, then the residuals at one
	 * block against two */
	uint32_t graphs[TCP_CALLS];
	for (uint32_t call = 0; call < tcp_call_count() && passed; call++) {
		const struct exl3_tcp_record record = {
			.picks_offset = pick_range.byte_offset,
			.expert_offsets_offset = offset_range.byte_offset,
			.hidden_offset = hidden.byte_offset,
			.workspace_offset = workspace.byte_offset,
			.output_offset = output.byte_offset,
			.row_count = rows,
			.intermediate = inner,
			.bits_x2 = exl3_bits_x2(width),
			.activation_limit = (float)ACTIVATION_LIMIT,
			.two_blocks = call >= TCP_CALL_TWO_BLOCKS ? 1u : 0u,
			.operand_residuals = call != TCP_CALL_SUMS ? 1u : 0u,
			.shared_gate_up_rows =
				call == TCP_CALL_SHARED_ROWS ? 1u : 0u
		};
		const struct exl3_tc_entries entries = {
			.codebook = EXL3_CODEBOOK_FITQ,
			.form = EXL3_TC_FORM_F16,
			.input_rotation = gate_up_rotation
		};
		struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
		uint32_t count = 0;
		passed = test_linear_expect_status(
				 exl3_tcp_prepare_entries(
					 &record, placed(entries),
					 EXL3_TCP_DEFAULT_FORM,
					 &exl3_moe_geometry,
					 card->arena_byte_count,
					 &backend_cuda_value, card->card,
					 launches, &count),
				 STATUS_OK,
				 "a timed FITQ prefill call prepares") &&
			 test_linear_expect_status(
				 backend_cuda_value.graph_capture(
					 card->card, launches, count,
					 &graphs[call]),
				 STATUS_OK,
				 "a prefill call is captured as a graph");
	}
	static double tcp_samples[TEST_CARD_TIMING_FORMS * TIME_SAMPLES],
		tcp_savings[TIME_SAMPLES];
	static const enum tcp_call timed_pairs[][TEST_CARD_TIMING_FORMS] = {
		{ TCP_CALL_SUMS, TCP_CALL_RESIDUALS },
		{ TCP_CALL_RESIDUALS, TCP_CALL_TWO_BLOCKS },
		{ TCP_CALL_TWO_BLOCKS, TCP_CALL_SHARED_ROWS }
	};
	static const char *const timed_names[TCP_CALLS] = {
		"gemm_sums", "row_residuals", "two_blocks", "shared_rows"
	};
	for (uint32_t pair = 0; pair < COUNT_OF(timed_pairs) && passed;
	     pair++) {
		if ((uint32_t)timed_pairs[pair][1] >= tcp_call_count())
			continue;
		const struct test_card_timing_form
			timed[TEST_CARD_TIMING_FORMS] = {
				{ &graphs[timed_pairs[pair][0]], 1 },
				{ &graphs[timed_pairs[pair][1]], 1 }
			};
		if (!test_card_timing_pair(card->card, timed, WARM_RUNS, 1,
					   TIME_SAMPLES, tcp_samples,
					   tcp_savings))
			continue;
		(void)printf("TIME prefill rows=%u intermediate=%u bits_x2=%u",
			     rows, inner, exl3_bits_x2(width));
		test_card_timing_print(tcp_samples, TIME_SAMPLES, 1.0,
				       timed_names[timed_pairs[pair][0]]);
		test_card_timing_print(tcp_samples + TIME_SAMPLES, TIME_SAMPLES,
				       1.0, timed_names[timed_pairs[pair][1]]);
		test_card_timing_print(tcp_savings, TIME_SAMPLES, 1.0,
				       "saving");
		(void)printf("\n");
	}
	passed = passed &&
		 tcp_stream_case(card, rows, inner, width,
				 (const struct linear_range(*)[MATRICES])copies,
				 stream_range, pick_range, hidden, workspace,
				 output, outputs);
	if (passed && gate_up_rotation != 0)
		passed = tcp_int8_case(
			card, rows, inner, width,
			(struct exl3_tcp_record){
				.picks_offset = pick_range.byte_offset,
				.expert_offsets_offset =
					stream_range.byte_offset,
				.hidden_offset = hidden.byte_offset,
				.workspace_offset = workspace.byte_offset,
				.output_offset = output.byte_offset,
				.row_count = rows,
				.intermediate = inner,
				.bits_x2 = exl3_bits_x2(width),
				.activation_limit = (float)ACTIVATION_LIMIT,
				.two_blocks = 1u,
				.operand_residuals = 1u,
				.shared_gate_up_rows = 1u },
			output, model, outputs, residual_outputs);
	for (uint32_t set = 0; set < EXPERT_SETS; set++)
		set_free(&hosts[set]);
	free(picks);
	free(hidden_rows);
	free(outputs);
	free(residual_outputs);
	free(model);
	return passed;
}

/* TIME lines: mul1's FP16 call against FITQ's FP16 and I8X2 (three k orders) calls and A4NX's FP16 and I8X2 calls,
 * the same words, then the natural order and lane tiles against the fragment order; the words filled once a width */
static const struct exl3_tc_entries timed_calls[] = {
	{ .codebook = EXL3_CODEBOOK_MUL1, .form = EXL3_TC_FORM_F16 },
	{ .codebook = EXL3_CODEBOOK_FITQ, .form = EXL3_TC_FORM_F16 },
	{ .codebook = EXL3_CODEBOOK_FITQ, .form = EXL3_TC_FORM_I8X2 },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_NATURAL_ORDER },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_TILES },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM },
	{ .codebook = EXL3_CODEBOOK_A4NX, .form = EXL3_TC_FORM_F16 },
	{ .codebook = EXL3_CODEBOOK_A4NX, .form = EXL3_TC_FORM_I8X2 },
	/* the lane stream at two blocks a multiprocessor, timed against the lane stream at one */
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u },
	/* the lane stream at two blocks with the pointer passes, timed against it without them */
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u,
	  .pointer_passes = 1u },
	/* and with lean items, timed against the pointer passes alone */
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u,
	  .pointer_passes = EXL3_TC_LEAN_ITEMS },
	/* one INT8 plane in the fragment order, timed against the two planes in it: what the second plane costs */
	{ .codebook = EXL3_CODEBOOK_FITQ, .form = EXL3_TC_FORM_I8 }
};
static const char *const timed_names[] = {
	"mul1_f16",	 "fitq_f16",	   "fitq_i8x2",	      "fitq_i8x2n",
	"fitq_i8x2l",	 "fitq_i8x2r",	   "a4nx_f16",	      "a4nx_i8x2",
	"fitq_i8x2r_b2", "fitq_i8x2r_b2p", "fitq_i8x2r_b2pl", "fitq_i8"
};
#define TIMED_TWO_BLOCKS \
	8u /* timed_calls' lane stream at two blocks: its pair against the lane stream's */
#define TIMED_POINTER_PASSES \
	9u /* timed_calls' two blocks with the pointer passes: its pair against the two blocks' */
#define TIMED_LEAN_ITEMS \
	10u /* timed_calls' pointer passes with lean items: its pair against the pointer passes' */
#define TIMED_ONE_PLANE 11u /* timed_calls' I8: its pair against I8X2's */
#define TIMED_FRAGMENT \
	2u /* timed_calls' FITQ I8X2 in the fragment order, then the other three k orders */
#define TIMED_NATURAL 3u
#define TIMED_LANE_TILES 4u
#define TIMED_LANE_STREAM 5u /* its jobs the lane stream copies' */
/* the k orders timed against the fragment order, after each call against mul1's */
static const uint32_t timed_orders[] = { TIMED_NATURAL, TIMED_LANE_TILES,
					 TIMED_LANE_STREAM };

/* each form's p10, median and p90 by turn: after itself (first in its sample, behind its own run that closed the
 * sample before) and after the other form (second in its sample); form 0 goes first in the even samples
 * (card_timing.h), sample 0 left out */
static void turn_split_print(const double *samples, const char *first_name,
			     const char *second_name)
{
	static double turns[TEST_CARD_TIMING_FORMS][TEST_CARD_TIMING_FORMS]
			   [TIME_SAMPLES];
	uint32_t counts[TEST_CARD_TIMING_FORMS][TEST_CARD_TIMING_FORMS] = {
		{ 0u, 0u }, { 0u, 0u }
	};
	for (uint32_t form = 0; form < TEST_CARD_TIMING_FORMS; form++)
		for (uint32_t sample = 1; sample < TIME_SAMPLES; sample++) {
			const uint32_t after_other =
				(sample + form) % TEST_CARD_TIMING_FORMS;
			turns[form][after_other][counts[form][after_other]++] =
				samples[form * TIME_SAMPLES + sample];
		}
	char name[TURN_NAME_BYTES];
	for (uint32_t form = 0; form < TEST_CARD_TIMING_FORMS; form++)
		for (uint32_t after_other = 0;
		     after_other < TEST_CARD_TIMING_FORMS; after_other++) {
			(void)snprintf(name, sizeof(name), "%s_after_%s",
				       form == 0 ? first_name : second_name,
				       after_other != 0 ? "other" : "self");
			test_card_timing_print(turns[form][after_other],
					       counts[form][after_other], 1.0,
					       name);
		}
}

static bool timing_case(struct test_linear_card *card, uint32_t rows,
			uint32_t width, uint64_t stream, bool fill)
{
	test_linear_context("timing: rows %u, width %u", rows, width);
	bool passed = true;
	if (fill) {
		test_linear_card_clear(card);
		passed = experts_fill(card, MOST_INNER, width, TIMING_SETS,
				      stream, expert_offsets, NULL,
				      stream_offsets);
	} else { /* the width's words kept: the work region from its start (test_linear_card_clear's, less weights) */
		card->work_byte_count = 0;
		card->guard_count = 0;
		card->is_out_of_room = false;
	}
	picks_fill(tc_picks, rows, stream);
	rows_fill(tc_rows, rows, stream);
	const uint32_t capacity = rows * PAIRS;
	jobs_fill(tc_jobs, capacity, rows, tc_picks,
		  (const uint64_t (*)[MATRICES])expert_offsets);
	jobs_fill(tc_stream_jobs, capacity, rows, tc_picks,
		  (const uint64_t (*)[MATRICES])stream_offsets);
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)rows * HIDDEN * HALF_BYTES);
	const struct linear_range jobs =
		test_linear_card_work(card, sizeof(*tc_jobs) * capacity);
	const struct linear_range stream_jobs =
		test_linear_card_work(card, sizeof(*tc_jobs) * capacity);
	const struct linear_range workspace = test_linear_card_work(
		card, exl3_tc_workspace_bytes(capacity, MOST_INNER, HIDDEN));
	const struct linear_range output = test_linear_card_work(
		card, (uint64_t)rows * HIDDEN * FLOAT_BYTES);
	passed = passed && test_linear_card_has_room(card) &&
		 test_linear_card_put(card, hidden, 0, tc_rows,
				      (uint64_t)rows * HIDDEN * HALF_BYTES) &&
		 test_linear_card_put(card, jobs, 0, tc_jobs,
				      sizeof(*tc_jobs) * capacity) &&
		 test_linear_card_put(card, stream_jobs, 0, tc_stream_jobs,
				      sizeof(*tc_jobs) * capacity) &&
		 test_linear_card_load(card);
	uint32_t graphs[COUNT_OF(timed_calls)];
	for (uint32_t call = 0; call < COUNT_OF(timed_calls) && passed;
	     call++) {
		const struct exl3_tc_record record = {
			.jobs_offset = timed_calls[call].k_order ==
						       EXL3_TC_LANE_STREAM ?
					       stream_jobs.byte_offset :
					       jobs.byte_offset,
			.hidden_offset = hidden.byte_offset,
			.workspace_offset = workspace.byte_offset,
			.output_offset = output.byte_offset,
			.row_count = rows,
			.job_capacity = capacity,
			.intermediate = MOST_INNER,
			.bits_x2 = exl3_bits_x2(width),
			.activation_limit = (float)ACTIVATION_LIMIT
		};
		struct kernel_launch launches[EXL3_TC_LAUNCHES];
		passed = test_linear_expect_status(
			exl3_tc_prepare_entries(
				&record, placed(timed_calls[call]),
				EXL3_TC_DEFAULT_FORMS, &exl3_moe_geometry,
				card->arena_byte_count, &backend_cuda_value,
				card->card, launches),
			STATUS_OK, "a timed call prepares");
		/* the other k orders' rows against the fragment order's, bit for bit, on the timed words */
		const bool other_order = timed_calls[call].k_order !=
					 EXL3_TC_FRAGMENT_ORDER;
		if (passed && (call == TIMED_FRAGMENT || other_order))
			passed = test_linear_card_run(card, launches,
						      EXL3_TC_LAUNCHES) &&
				 test_linear_card_fetch(card) &&
				 test_linear_card_get(
					 card, output, 0,
					 call == TIMED_FRAGMENT ?
						 tc_fragment_output :
						 tc_output,
					 (uint64_t)rows * HIDDEN * FLOAT_BYTES);
		if (passed && other_order) {
			const bool same = memcmp(tc_output, tc_fragment_output,
						 (size_t)rows * HIDDEN *
							 FLOAT_BYTES) == 0;
			(void)printf(
				"IDENTITY rows=%u bits_x2=%u %s=%s\n", rows,
				exl3_bits_x2(width),
				call >= TIMED_TWO_BLOCKS ?
					timed_names[call] :
					order_names[timed_calls[call].k_order],
				same ? "same" : "DIFFERENT");
			passed = test_linear_expect(
				same,
				"the other k order's timed rows are the fragment order's, bit for bit");
		}
		passed = passed &&
			 test_linear_expect_status(
				 backend_cuda_value.graph_capture(
					 card->card, launches, EXL3_TC_LAUNCHES,
					 &graphs[call]),
				 STATUS_OK, "a call is captured as a graph");
	}
	static double samples[TEST_CARD_TIMING_FORMS * TIME_SAMPLES],
		savings[TIME_SAMPLES];
	/* each call before the two-block one against mul1's, the other k orders against the fragment order, then with
	 * each form's medians by turn (each reading its own words: a region switch at every turn of both): lane tiles
	 * against the lane stream, the lane stream at one block against two, two blocks without the pointer passes
	 * against with them, with them against them with lean items; and two INT8 planes against one */
	static const uint32_t turn_pairs[][TEST_CARD_TIMING_FORMS] = {
		{ TIMED_LANE_TILES, TIMED_LANE_STREAM },
		{ TIMED_LANE_STREAM, TIMED_TWO_BLOCKS },
		{ TIMED_TWO_BLOCKS, TIMED_POINTER_PASSES },
		{ TIMED_POINTER_PASSES, TIMED_LEAN_ITEMS },
		{ TIMED_FRAGMENT, TIMED_ONE_PLANE }
	};
	const uint32_t mul1_pairs = TIMED_TWO_BLOCKS - 1u,
		       order_pairs = mul1_pairs + COUNT_OF(timed_orders),
		       pairs = order_pairs + COUNT_OF(turn_pairs);
	for (uint32_t pair = 0; pair < pairs && passed; pair++) {
		const bool orders = pair >= mul1_pairs && pair < order_pairs,
			   turns = pair >= order_pairs;
		const uint32_t
			first = turns  ? turn_pairs[pair - order_pairs][0] :
				orders ? TIMED_FRAGMENT :
					 0u,
			second = turns	? turn_pairs[pair - order_pairs][1] :
				 orders ? timed_orders[pair - mul1_pairs] :
					  pair + 1u;
		const struct test_card_timing_form
			timed[TEST_CARD_TIMING_FORMS] = {
				{ &graphs[first], 1 }, { &graphs[second], 1 }
			};
		passed = test_card_timing_pair(card->card, timed, WARM_RUNS, 1,
					       TIME_SAMPLES, samples, savings);
		if (!passed)
			break;
		(void)printf("TIME rows=%u intermediate=%u bits_x2=%u call=%s",
			     rows, MOST_INNER, exl3_bits_x2(width),
			     timed_names[second]);
		if (turns) {
			(void)printf(" against=%s", timed_names[first]);
			turn_split_print(samples, timed_names[first],
					 timed_names[second]);
		}
		test_card_timing_print(samples, TIME_SAMPLES, 1.0,
				       timed_names[first]);
		test_card_timing_print(samples + TIME_SAMPLES, TIME_SAMPLES,
				       1.0, timed_names[second]);
		test_card_timing_print(savings, TIME_SAMPLES, 1.0, "saving");
		(void)printf("\n");
	}
	return passed;
}

/* The shared-suh variant of the timed words (exl3_tc_entries.shared_gate_up_rows): every timed set's gate and up suh,
 * and their lane stream copies', set 0's gate suh, as FITQ's encoder writes a layer (one gate/up sign_in a layer); the
 * trellis words, row scales and svh the per-expert variant's */
static bool suh_share(struct test_linear_card *card, uint32_t width)
{
	const uint64_t suh = code_bytes(HIDDEN, MOST_INNER, width) +
			     suh_place(MOST_INNER),
		       bytes = matrix_bytes(HIDDEN, MOST_INNER, width);
	const unsigned char *const first = test_linear_card_writable(
		card, (struct linear_range){ expert_offsets[0][0], bytes });
	for (uint32_t set = 0; set < TIMING_SETS && first != NULL; set++)
		for (uint32_t matrix = 0; matrix < DOWN_MATRIX; matrix++) {
			const uint64_t places[] = {
				expert_offsets[set][matrix],
				stream_offsets[set][matrix]
			};
			for (uint32_t place = 0; place < COUNT_OF(places);
			     place++) {
				unsigned char *const stored =
					test_linear_card_writable(
						card,
						(struct linear_range){
							places[place], bytes });
				if (stored == NULL)
					return test_linear_expect(
						false, "a timed gate or up");
				if (stored != first)
					memcpy(stored + suh, first + suh,
					       (size_t)HIDDEN * HALF_BYTES);
			}
		}
	return test_linear_expect(first != NULL, "the first timed gate");
}

/* The TP load's check (ds41f_tp_model.c's shared_suh_compare) on the timed words: every timed set's gate and up suh, in
 * the order the load reads a layer's ([expert][gate, up][hidden]), through exl3_tc_suh_rows_shared: 1 where all match
 * (the _s calls), 0 where an expert holds its own (the per-pair calls) */
static uint32_t suh_resolved(const struct test_linear_card *card,
			     uint32_t width)
{
	static uint16_t suh_rows[TIMING_SETS * DOWN_MATRIX * HIDDEN];
	const uint64_t suh = code_bytes(HIDDEN, MOST_INNER, width) +
			     suh_place(MOST_INNER),
		       bytes = matrix_bytes(HIDDEN, MOST_INNER, width);
	for (uint32_t set = 0; set < TIMING_SETS; set++)
		for (uint32_t matrix = 0; matrix < DOWN_MATRIX; matrix++) {
			const uint8_t *const stored = test_linear_card_stored(
				card,
				(struct linear_range){
					expert_offsets[set][matrix], bytes });
			if (stored == NULL) {
				(void)test_linear_expect(false,
							 "a timed gate or up");
				return 0;
			}
			memcpy(suh_rows + ((size_t)set * DOWN_MATRIX + matrix) *
						  HIDDEN,
			       stored + suh, (size_t)HIDDEN * HALF_BYTES);
		}
	return exl3_tc_suh_rows_shared(suh_rows, TIMING_SETS * DOWN_MATRIX,
				       HIDDEN) ?
		       1u :
		       0u;
}

/* the shared-suh variant's calls: lane tiles, the lane stream, the lane stream at two blocks, at two blocks with
 * the pointer passes and with them and lean items, each per pair then with the shared operand rows (the _s entries);
 * last lean items per pair, then shared with the activations ahead (the _i8x2l_a activations) */
static const struct exl3_tc_entries shared_calls[] = {
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_TILES },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_TILES,
	  .shared_gate_up_rows = 1u },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .shared_gate_up_rows = 1u },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u,
	  .shared_gate_up_rows = 1u },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u,
	  .pointer_passes = 1u },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u,
	  .shared_gate_up_rows = 1u,
	  .pointer_passes = 1u },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u,
	  .pointer_passes = EXL3_TC_LEAN_ITEMS },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u,
	  .shared_gate_up_rows = 1u,
	  .pointer_passes = EXL3_TC_LEAN_ITEMS },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u,
	  .pointer_passes = EXL3_TC_LEAN_ITEMS },
	{ .codebook = EXL3_CODEBOOK_FITQ,
	  .form = EXL3_TC_FORM_I8X2,
	  .k_order = EXL3_TC_LANE_STREAM,
	  .two_blocks = 1u,
	  .shared_gate_up_rows = 1u,
	  .pointer_passes = EXL3_TC_LEAN_ITEMS,
	  .activate_ahead = 1u }
};
static const char *const shared_names[] = {
	"fitq_i8x2l",	     "fitq_i8x2l_s",	 "fitq_i8x2r",
	"fitq_i8x2r_s",	     "fitq_i8x2r_b2",	 "fitq_i8x2r_b2_s",
	"fitq_i8x2r_b2p",    "fitq_i8x2r_b2p_s", "fitq_i8x2r_b2pl",
	"fitq_i8x2r_b2pl_s", "fitq_i8x2r_b2pl",	 "fitq_i8x2r_b2pl_s_a"
};
#define SHARED_PAIR 2u /* shared_calls: a per-pair call, then its _s */

/* the shared-suh variant at a row count: each shared call's rows (the short forms and the default ones) the per-pair
 * call's bit for bit (IDENTITY), then each pair timed as graphs in turn (TIME, the default forms); the words filled
 * once a width, from the stream of the per-expert variant's first timed case (the same trellis words). Each call's
 * shared_gate_up_rows is the load's resolution of the words (suh_resolved); at the width's first row count the words
 * are resolved and run before suh_share too: the per-expert suh resolve to the per-pair calls, which give the
 * per-pair rows (IDENTITY per_expert_suh), and only then are the suh shared. */
static bool shared_timing_case(struct test_linear_card *card, uint32_t rows,
			       uint32_t width, uint64_t stream, bool fill)
{
	test_linear_context("shared suh timing: rows %u, width %u", rows,
			    width);
	bool passed = true;
	if (fill) {
		test_linear_card_clear(card);
		passed = experts_fill(card, MOST_INNER, width, TIMING_SETS,
				      stream, expert_offsets, NULL,
				      stream_offsets);
	} else { /* the width's words kept: the work region from its start (test_linear_card_clear's, less weights) */
		card->work_byte_count = 0;
		card->guard_count = 0;
		card->is_out_of_room = false;
	}
	picks_fill(tc_picks, rows, stream);
	rows_fill(tc_rows, rows, stream);
	const uint32_t capacity = rows * PAIRS;
	jobs_fill(tc_jobs, capacity, rows, tc_picks,
		  (const uint64_t (*)[MATRICES])expert_offsets);
	jobs_fill(tc_stream_jobs, capacity, rows, tc_picks,
		  (const uint64_t (*)[MATRICES])stream_offsets);
	const struct linear_range hidden = test_linear_card_work(
		card, (uint64_t)rows * HIDDEN * HALF_BYTES);
	const struct linear_range jobs =
		test_linear_card_work(card, sizeof(*tc_jobs) * capacity);
	const struct linear_range stream_jobs =
		test_linear_card_work(card, sizeof(*tc_jobs) * capacity);
	const struct linear_range workspace = test_linear_card_work(
		card, exl3_tc_workspace_bytes(capacity, MOST_INNER, HIDDEN));
	const struct linear_range output = test_linear_card_work(
		card, (uint64_t)rows * HIDDEN * FLOAT_BYTES);
	passed = passed && test_linear_card_has_room(card) &&
		 test_linear_card_put(card, hidden, 0, tc_rows,
				      (uint64_t)rows * HIDDEN * HALF_BYTES) &&
		 test_linear_card_put(card, jobs, 0, tc_jobs,
				      sizeof(*tc_jobs) * capacity) &&
		 test_linear_card_put(card, stream_jobs, 0, tc_stream_jobs,
				      sizeof(*tc_jobs) * capacity);
	uint32_t graphs[COUNT_OF(shared_calls)];
	static const enum exl3_tc_call_forms forms[] = {
		EXL3_TC_SHORT_FORMS, EXL3_TC_DEFAULT_FORMS
	};
	for (uint32_t shared_words = fill ? 0u : 1u;
	     shared_words <= 1u && passed; shared_words++) {
		if (fill && shared_words != 0)
			passed = suh_share(card, width);
		const uint32_t resolved = suh_resolved(card, width);
		passed =
			passed &&
			test_linear_expect(
				resolved == shared_words,
				"the load's check: per-expert suh per pair, shared suh _s") &&
			test_linear_card_load(card);
		for (uint32_t form = 0; form < COUNT_OF(forms) && passed;
		     form++)
			for (uint32_t call = 0;
			     call < COUNT_OF(shared_calls) && passed; call++) {
				const struct exl3_tc_record record = {
					.jobs_offset =
						shared_calls[call].k_order ==
								EXL3_TC_LANE_STREAM ?
							stream_jobs.byte_offset :
							jobs.byte_offset,
					.hidden_offset = hidden.byte_offset,
					.workspace_offset =
						workspace.byte_offset,
					.output_offset = output.byte_offset,
					.row_count = rows,
					.job_capacity = capacity,
					.intermediate = MOST_INNER,
					.bits_x2 = exl3_bits_x2(width),
					.activation_limit =
						(float)ACTIVATION_LIMIT
				};
				/* a pair's second call: its entries as the load resolves the words */
				const bool second = call % SHARED_PAIR != 0;
				struct exl3_tc_entries entries =
					shared_calls[call];
				entries.shared_gate_up_rows =
					second ? resolved : 0u;
				struct kernel_launch launches[EXL3_TC_LAUNCHES];
				passed =
					test_linear_expect_status(
						exl3_tc_prepare_entries(
							&record,
							placed(entries),
							forms[form],
							&exl3_moe_geometry,
							card->arena_byte_count,
							&backend_cuda_value,
							card->card, launches),
						STATUS_OK,
						"a shared-suh call prepares") &&
					test_linear_card_run(
						card, launches,
						EXL3_TC_LAUNCHES) &&
					test_linear_card_fetch(card) &&
					test_linear_card_get(
						card, output, 0,
						second ? tc_output :
							 tc_fragment_output,
						(uint64_t)rows * HIDDEN *
							FLOAT_BYTES);
				if (passed && second) {
					const bool same =
						memcmp(tc_output,
						       tc_fragment_output,
						       (size_t)rows * HIDDEN *
							       FLOAT_BYTES) ==
						0;
					(void)printf(
						"IDENTITY %s rows=%u bits_x2=%u %s resolved %s=%s\n",
						shared_words != 0 ?
							"shared_suh" :
							"per_expert_suh",
						rows, exl3_bits_x2(width),
						forms[form] == EXL3_TC_SHORT_FORMS ?
							"short" :
							"default",
						shared_names[call - 1u +
							     resolved],
						same ? "same" : "DIFFERENT");
					passed = test_linear_expect(
						same,
						"the resolved call's rows are the per-pair call's, bit for bit");
				}
				if (passed && shared_words != 0 &&
				    forms[form] == EXL3_TC_DEFAULT_FORMS)
					passed = test_linear_expect_status(
						backend_cuda_value.graph_capture(
							card->card, launches,
							EXL3_TC_LAUNCHES,
							&graphs[call]),
						STATUS_OK,
						"a shared-suh call is captured as a graph");
				/* --fitq_shared_operand_rows=2 on the shared words: each operand row over
				 * EXL3_TC_SPREAD_PARTS CTAs (_o8, calls of at most EXL3_TC_SPREAD_MOST_ROWS rows; the
				 * shared rows above), the per-pair rows bit for bit */
				if (passed && second && resolved != 0u) {
					struct kernel_launch
						spread_launches[EXL3_TC_LAUNCHES];
					entries.shared_gate_up_rows =
						EXL3_TC_SHARED_ROWS_SPREAD;
					passed =
						test_linear_expect_status(
							exl3_tc_prepare_entries(
								&record,
								placed(entries),
								forms[form],
								&exl3_moe_geometry,
								card->arena_byte_count,
								&backend_cuda_value,
								card->card,
								spread_launches),
							STATUS_OK,
							"a spread shared-suh call prepares") &&
						test_linear_card_run(
							card, spread_launches,
							EXL3_TC_LAUNCHES) &&
						test_linear_card_fetch(card) &&
						test_linear_card_get(
							card, output, 0,
							tc_output,
							(uint64_t)rows *
								HIDDEN *
								FLOAT_BYTES);
					const bool same =
						passed &&
						memcmp(tc_output,
						       tc_fragment_output,
						       (size_t)rows * HIDDEN *
							       FLOAT_BYTES) ==
							0;
					if (passed)
						(void)printf(
							"IDENTITY shared_suh_spread rows=%u bits_x2=%u %s %s%s=%s\n",
							rows,
							exl3_bits_x2(width),
							forms[form] == EXL3_TC_SHORT_FORMS ?
								"short" :
								"default",
							shared_names[call],
							rows <= EXL3_TC_SPREAD_MOST_ROWS ?
								"_o8" :
								"",
							same ? "same" :
							       "DIFFERENT");
					passed =
						passed &&
						test_linear_expect(
							same,
							"the spread call's rows are the per-pair call's, bit for bit");
				}
			}
	}
	static double samples[TEST_CARD_TIMING_FORMS * TIME_SAMPLES],
		savings[TIME_SAMPLES];
	for (uint32_t pair = 0;
	     pair < COUNT_OF(shared_calls) / SHARED_PAIR && passed; pair++) {
		const uint32_t first = pair * SHARED_PAIR, second = first + 1u;
		const struct test_card_timing_form
			timed[TEST_CARD_TIMING_FORMS] = {
				{ &graphs[first], 1 }, { &graphs[second], 1 }
			};
		passed = test_card_timing_pair(card->card, timed, WARM_RUNS, 1,
					       TIME_SAMPLES, samples, savings);
		if (!passed)
			break;
		(void)printf(
			"TIME shared_suh rows=%u intermediate=%u bits_x2=%u call=%s against=%s",
			rows, MOST_INNER, exl3_bits_x2(width),
			shared_names[second], shared_names[first]);
		test_card_timing_print(samples, TIME_SAMPLES, 1.0,
				       shared_names[first]);
		test_card_timing_print(samples + TIME_SAMPLES, TIME_SAMPLES,
				       1.0, shared_names[second]);
		test_card_timing_print(savings, TIME_SAMPLES, 1.0, "saving");
		(void)printf("\n");
	}
	return passed;
}

int main(void)
{
	static const uint32_t tc_row_counts[] = { 8, MOST_TC_ROWS };
	static const uint32_t timed_row_counts[] = { 1,	 2,  4,		  8,
						     16, 32, MOST_TC_ROWS };
	static const uint32_t inners[] = { MOST_INNER, 512 };
	static const uint32_t tcp_row_counts[] = { 512, 1024, MOST_TCP_ROWS };
	uint64_t stream = FIRST_STREAM;
	/* CARD_TEST_TIMING_WIDTH=<index of widths>: that width's TIME lines alone (a profiler's run), each case on the
	 * stream it takes in a whole run (the same picks and words) */
	const char *const timing_width = getenv("CARD_TEST_TIMING_WIDTH");
	const uint64_t width_cases =
		(COUNT_OF(tc_row_counts) + COUNT_OF(tcp_row_counts)) *
			COUNT_OF(inners) +
		COUNT_OF(timed_row_counts);
	for (uint32_t width = 0; width < COUNT_OF(widths); width++) {
		if (timing_width != NULL &&
		    strtoul(timing_width, NULL, TIMING_WIDTH_BASE) != width) {
			stream += width_cases;
			continue;
		}
		struct test_linear_card
			card; /* a card a width: its graphs stay till it closes */
		if (!test_linear_card_open(&card, 0, WORK_CAPACITY,
					   WEIGHTS_CAPACITY))
			return EXIT_FAILURE;
		for (uint32_t rows = 0; rows < COUNT_OF(tc_row_counts); rows++)
			for (uint32_t inner = 0; inner < COUNT_OF(inners);
			     inner++, stream++)
				if (timing_width == NULL)
					(void)tc_case(&card,
						      tc_row_counts[rows],
						      inners[inner],
						      widths[width], stream);
		for (uint32_t rows = 0; rows < COUNT_OF(tcp_row_counts); rows++)
			for (uint32_t inner = 0; inner < COUNT_OF(inners);
			     inner++, stream++)
				if (timing_width == NULL)
					(void)tcp_case(&card,
						       tcp_row_counts[rows],
						       inners[inner],
						       widths[width], stream);
		const uint64_t timing_stream = stream;
		for (uint32_t rows = 0; rows < COUNT_OF(timed_row_counts);
		     rows++)
			(void)timing_case(&card, timed_row_counts[rows],
					  widths[width], stream++, rows == 0);
		/* the shared-suh variant on the per-expert variant's streams: the same words but the suh */
		for (uint32_t rows = 0; rows < COUNT_OF(timed_row_counts);
		     rows++)
			(void)shared_timing_case(&card, timed_row_counts[rows],
						 widths[width],
						 timing_stream + rows,
						 rows == 0);
		/* the cases at the wide input rotation, on the timed cases' streams */
		gate_up_rotation = EXL3_FITQ_WIDE_ROTATION;
		for (uint32_t rows = 0;
		     rows < COUNT_OF(tc_row_counts) && timing_width == NULL;
		     rows++)
			for (uint32_t inner = 0; inner < COUNT_OF(inners);
			     inner++)
				(void)tc_case(&card, tc_row_counts[rows],
					      inners[inner], widths[width],
					      timing_stream + rows);
		for (uint32_t rows = 0;
		     rows < COUNT_OF(tcp_row_counts) && timing_width == NULL;
		     rows++)
			for (uint32_t inner = 0; inner < COUNT_OF(inners);
			     inner++)
				(void)tcp_case(&card, tcp_row_counts[rows],
					       inners[inner], widths[width],
					       timing_stream + rows);
		gate_up_rotation = 0;
		test_linear_card_close(&card);
	}
	(void)printf("exl3_tc_fitq_card_test: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
