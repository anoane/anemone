/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_encode_reference.c: the normative EXL3 tile encoder, QTIP's tail-biting Viterbi over the 16-bit trellis (the
 * algorithm of exllamav3's quantize_tiles), in two numerics:
 * - EXL3_ENCODE_EXACT, the default and the cards' reference: fp32 targets; d = v - w rounded once in fp32, then
 *   cost = fma(d, d, prev) with one rounding (an explicit fused multiply-add; the first step's prev is 0); an out edge
 *   keeps its least-cost predecessor, the lowest top K bits on a tie; pass 1's end is the least final cost, the lowest
 *   edge on a tie. Every call checks that fmaf rounds once (hard cases an unfused or a double-rounded product and sum
 *   get wrong) and that the build fuses nothing implicitly, and refuses otherwise.
 * - EXL3_ENCODE_FP16, exllamav3's numerics, its states bit for bit: targets rounded to fp16; d = v - w and the
 *   first step's d d rounded to fp16, then d d + cost with one fp16 rounding (its hfma2); the same predecessor ties;
 *   pass 1's end the least (cost, rank), rank its reduction order (bit-reversed warp, bit-reversed lane, then the
 *   1,024-edge stripe). Every fp16 operation is computed exactly in double precision and rounded once.
 * Codebooks by exllamav3's numbers: 0 3INST, 1 MCG, 2 MUL1 (FORMAT.md's EXL3 codebooks).
 * The trellis: a position's 16-bit state s; its low 16 - K bits are its out edge, its high 16 - K bits its in edge,
 * the previous position's out edge (s = in edge << K | its low K bits). Pass 1 runs the ring from position L / 2,
 * free; its least path's in edge at position 0 is the ring's end. Pass 2 runs from position 0 with that edge in and
 * out.
 * exl3_encode_reference(bits K 1..8, codebook, numerics, tiles, targets [tiles][256], states [tiles][256], values
 * [tiles][256] or NULL, tile_cost [tiles] or NULL): 0, or -1 on bad arguments or no memory. Thread-safe.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "exl3_encode_reference.h"

#define TILE_LENGTH 256
#define STATE_BITS 16
#define STATES (1 << STATE_BITS)
#define LEAST_BITS 1
#define MOST_BITS 8
#define HALF_SIGN 0x8000u
#define HALF_EXPONENT_SHIFT 10
#define HALF_EXPONENT_MASK 31
#define HALF_MANTISSA_MASK 1023
#define HALF_IMPLICIT_ONE 1024
#define HALF_SUBNORMAL_SCALE 24 /* field 0: mantissa 2^-24 */
#define HALF_NORMAL_BIAS 25 /* otherwise (1024 + mantissa) 2^(field - 25) */
#define HALF_LEAST_EXPONENT (-14) /* the least normal binade */
#define HALF_INFINITY_BITS 0x7C00u
#define HALF_ROUNDS_TO_INFINITY \
	65520.0 /* the least magnitude whose nearest fp16 is infinity */
#define DOUBLE_EXPONENT_SHIFT 52
#define DOUBLE_EXPONENT_MASK 0x7FF
#define DOUBLE_BIAS 1023
#define DOUBLE_ROUNDING_BITS \
	52 /* x + 1.5 2^(u + 52) - that rounds x to a multiple of 2^u */
#define MCG_MULTIPLIER 0xCBAC1FEDu
#define MUL1_MULTIPLIER 0x83DCD12Du
#define INST3_MULTIPLIER 89226354u
#define INST3_ADDEND 64248484u
#define CODEBOOK_KEPT 0x8FFF8FFFu
#define CODEBOOK_FLIPPED 0x3B603B60u
#define MUL1_FIRST_BITS 0x6400u /* 1024 + the byte sum */
#define MUL1_STEP_BITS 0x1EEEu
#define MUL1_OFFSET_BITS 0xC931u
#define WORD_BYTES 4
#define BYTE_BITS 8
#define BYTE_MASK 0xFFu
#define HALF_WORD_BITS 16
#define HALF_WORD_MASK 0xFFFFu
/* exllamav3's argmin rank: an edge e's v = e mod 1,024 as bit-reversed (v / 32) << 10 | bit-reversed (v mod 32) << 5,
 * then e / 1,024 */
#define RANK_STRIPE_BITS 10
#define RANK_LANE_BITS 5
#define RANK_LANE_MASK 31
#define RANK_STRIPE_MASK 1023
#define NO_KEY UINT32_MAX
#define SHIFTER_SIGNIFICAND \
	1.5 /* the shifter 1.5 2^(u + 52): x's sum with it keeps x's bits from 2^u up */
#define COST_BUFFERS 2 /* a position's costs and the next one's */
#define PASS_ONE_FIRST (TILE_LENGTH / 2) /* pass 1 runs the ring from L / 2 */
#define PROBE_STEP \
	0x1p-12f /* (1 + 2^-12)^2 - (1 + 2^-11): 2^-24 fused, 0 rounded first */
#define PROBE_DOUBLE_STEP 0x1p-11f
enum {
	FUSED_A,
	FUSED_B,
	FUSED_C,
	FUSED_RESULT,
	FUSED_CASE_TERMS
}; /* a fused case's a, b, c and a b + c */

/* A double's binary exponent (the double is finite and nonzero) */
static inline int exponent_of(double value)
{
	uint64_t bits;
	memcpy(&bits, &value, sizeof bits);
	return (int)((bits >> DOUBLE_EXPONENT_SHIFT) & DOUBLE_EXPONENT_MASK) -
	       DOUBLE_BIAS;
}

static inline double power_of_two(int exponent)
{
	const uint64_t bits = (uint64_t)(exponent + DOUBLE_BIAS)
			      << DOUBLE_EXPONENT_SHIFT;
	double value;
	memcpy(&value, &bits, sizeof value);
	return value;
}

/* The fp16 nearest to an exact value (a tie to the even), as a double; infinity past the largest */
static inline double half_round(double value)
{
	const double magnitude = fabs(value);
	if (magnitude == 0.0 || isinf(magnitude))
		return value;
	if (magnitude >= HALF_ROUNDS_TO_INFINITY)
		return copysign(HUGE_VAL, value);
	int binade = exponent_of(magnitude);
	if (binade < HALF_LEAST_EXPONENT)
		binade = HALF_LEAST_EXPONENT;
	const double shifter = SHIFTER_SIGNIFICAND *
			       power_of_two(binade - HALF_EXPONENT_SHIFT +
					    DOUBLE_ROUNDING_BITS);
	volatile double shifted = magnitude + shifter; /* one rounding */
	const double rounded = shifted - shifter;
	return copysign(rounded, value);
}

static double half_value(uint32_t bits)
{
	const uint32_t field = (bits >> HALF_EXPONENT_SHIFT) &
			       HALF_EXPONENT_MASK,
		       mantissa = bits & HALF_MANTISSA_MASK;
	double magnitude;
	if (field == HALF_EXPONENT_MASK)
		magnitude = mantissa ? (double)NAN : HUGE_VAL;
	else
		magnitude = field == 0 ?
				    ldexp(mantissa, -HALF_SUBNORMAL_SCALE) :
				    ldexp(mantissa + HALF_IMPLICIT_ONE,
					  (int)field - HALF_NORMAL_BIAS);
	return bits & HALF_SIGN ? -magnitude : magnitude;
}

/* The bits of a nonnegative fp16 value (exllamav3's packed minima compare them) */
static uint32_t half_bits(double value)
{
	if (isinf(value))
		return HALF_INFINITY_BITS;
	if (value == 0.0)
		return 0;
	int binade = exponent_of(value);
	if (binade < HALF_LEAST_EXPONENT)
		return (uint32_t)ldexp(value, HALF_SUBNORMAL_SCALE);
	const uint32_t mantissa =
		(uint32_t)ldexp(value, HALF_EXPONENT_SHIFT - binade) -
		HALF_IMPLICIT_ONE;
	return (uint32_t)(binade + HALF_NORMAL_BIAS - HALF_EXPONENT_SHIFT)
		       << HALF_EXPONENT_SHIFT |
	       mantissa;
}

/* A codebook's fp16 value of a state */
static double codebook_value(int codebook, uint32_t state)
{
	if (codebook == EXL3_ENCODE_MUL1) {
		const uint32_t product = state * MUL1_MULTIPLIER;
		uint32_t sum = MUL1_FIRST_BITS;
		for (int byte = 0; byte < WORD_BYTES; byte++)
			sum += (product >> (byte * BYTE_BITS)) & BYTE_MASK;
		return half_round(half_value(sum) * half_value(MUL1_STEP_BITS) +
				  half_value(MUL1_OFFSET_BITS));
	}
	uint32_t mixed = codebook == EXL3_ENCODE_MCG ?
				 state * MCG_MULTIPLIER :
				 state * INST3_MULTIPLIER + INST3_ADDEND;
	mixed = (mixed & CODEBOOK_KEPT) ^ CODEBOOK_FLIPPED;
	return half_round(half_value(mixed & HALF_WORD_MASK) +
			  half_value(mixed >> HALF_WORD_BITS));
}

void exl3_encode_codebook(int codebook, float *values)
{
	for (uint32_t state = 0; state < EXL3_ENCODE_STATES; state++)
		values[state] = (float)codebook_value(codebook, state);
}

static uint32_t reverse_lane_bits(uint32_t value)
{
	uint32_t reversed = 0;
	for (int bit = 0; bit < RANK_LANE_BITS; bit++)
		reversed |= ((value >> bit) & 1u) << (RANK_LANE_BITS - 1 - bit);
	return reversed;
}

static uint32_t argmin_rank(uint32_t edge)
{
	const uint32_t stripe_place = edge & RANK_STRIPE_MASK;
	return reverse_lane_bits(stripe_place >> RANK_LANE_BITS)
		       << RANK_STRIPE_BITS |
	       reverse_lane_bits(stripe_place & RANK_LANE_MASK)
		       << RANK_LANE_BITS |
	       edge >> RANK_STRIPE_BITS;
}

struct workspace {
	int bits, codebook, numerics, edges;
	double value[STATES]; /* the codebook's values */
	double half_target[TILE_LENGTH];
	float target[TILE_LENGTH];
	double half_cost[COST_BUFFERS][STATES]; /* FP16: exact fp16 values */
	float cost[COST_BUFFERS][STATES]; /* EXACT */
	double half_difference[STATES];
	float difference[STATES];
	uint8_t *branch; /* [TILE_LENGTH][edges]: an out edge's predecessor's top K bits */
};

/* 1 when this build fuses a product into a sum implicitly (it must not: FP16's emulation rounds each step itself) */
static int contracting_build(void)
{
	volatile float factor = 1.0f + PROBE_STEP,
		       offset = -(1.0f + PROBE_DOUBLE_STEP);
	const float a = factor, b = offset;
	const float square = a * a;
	return square + b != 0.0f;
}

/* fmaf's hard cases {a, b, c, a b + c rounded once}: the first fails an unfused product and sum, the others a sum
 * rounded to double first (an exact fp32 midpoint, then the tie to even on either side) */
static const float fused_cases[][FUSED_CASE_TERMS] = {
	{ 0x1.001p+0f, 0x1.001p+0f, -0x1.002p+0f, 0x1p-24f },
	{ 0x1.8584p+0f, 0x1.508p-1f, 0x1p-60f, 0x1.000002p+0f },
	{ 0x1.834p+0f, 0x1.5278p-1f, -0x1p-60f, 0x1.000002p+0f },
};

/* 1 when fmaf rounds a b + c once on every hard case */
static int fused_multiply_add_correct(void)
{
	for (size_t index = 0;
	     index < sizeof fused_cases / sizeof fused_cases[0]; index++) {
		volatile float a = fused_cases[index][FUSED_A],
			       b = fused_cases[index][FUSED_B],
			       c = fused_cases[index][FUSED_C];
		if (fmaf(a, b, c) != fused_cases[index][FUSED_RESULT])
			return 0;
	}
	return 1;
}

/* One position's step: every out edge's least predecessor; costs into buffer `to`. in_edge >= 0: the only edge into
 * the pass's first position */
static void viterbi_step(struct workspace *space, int position, int first,
			 int in_edge, int to)
{
	const int bits = space->bits, edges = space->edges, choices = 1 << bits,
		  high_shift = STATE_BITS - bits;
	const int from = to ^ 1;
	const int exact = space->numerics == EXL3_ENCODE_EXACT;
	for (uint32_t state = 0; state < STATES; state++) {
		if (exact)
			space->difference[state] = (float)space->value[state] -
						   space->target[position];
		else
			space->half_difference[state] =
				half_round(space->value[state] -
					   space->half_target[position]);
	}
	uint8_t *branch = space->branch + (size_t)position * (size_t)edges;
	for (int out_edge = 0; out_edge < edges; out_edge++) {
		int best_choice = 0;
		float best = INFINITY;
		double half_best = HUGE_VAL;
		for (int choice = 0; choice < choices; choice++) {
			const uint32_t state = (uint32_t)choice << high_shift |
					       (uint32_t)out_edge;
			const int edge_in = (int)(state >> bits);
			if (exact) {
				const float difference =
					space->difference[state];
				float cost = fmaf(
					difference, difference,
					first ? 0.0f :
						space->cost[from][edge_in]);
				if (first && in_edge >= 0 && edge_in != in_edge)
					cost = INFINITY;
				if (choice == 0 || cost < best) {
					best = cost;
					best_choice = choice;
				}
			} else {
				const double difference =
					space->half_difference[state];
				double cost = half_round(
					difference * difference +
					(first ? 0.0 :
						 space->half_cost[from]
								 [edge_in]));
				if (first && in_edge >= 0 && edge_in != in_edge)
					cost = HUGE_VAL;
				if (choice == 0 || cost < half_best) {
					half_best = cost;
					best_choice = choice;
				}
			}
		}
		if (exact)
			space->cost[to][out_edge] = best;
		else
			space->half_cost[to][out_edge] = half_best;
		branch[out_edge] = (uint8_t)best_choice;
	}
}

/* One pass over the ring from position `roll`; returns the buffer of its final costs */
static int viterbi_pass(struct workspace *space, int roll, int in_edge)
{
	int to = 0;
	for (int step = 0; step < TILE_LENGTH; step++) {
		viterbi_step(space, (step + roll) % TILE_LENGTH, step == 0,
			     in_edge, to);
		to ^= 1;
	}
	return to ^ 1;
}

/* Pass 1's end: the least final cost (FP16: by (cost bits, rank); EXACT: the lowest edge on a tie) */
static int least_edge(const struct workspace *space, int buffer)
{
	int best_edge = 0;
	if (space->numerics == EXL3_ENCODE_EXACT) {
		for (int edge = 1; edge < space->edges; edge++)
			if (space->cost[buffer][edge] <
			    space->cost[buffer][best_edge])
				best_edge = edge;
		return best_edge;
	}
	uint64_t best = NO_KEY;
	for (int edge = 0; edge < space->edges; edge++) {
		const uint64_t key =
			(uint64_t)half_bits(space->half_cost[buffer][edge])
				<< HALF_WORD_BITS |
			argmin_rank((uint32_t)edge);
		if (key < best) {
			best = key;
			best_edge = edge;
		}
	}
	return best >> HALF_WORD_BITS >= HALF_INFINITY_BITS ? 0 : best_edge;
}

/* The path back from `edge` out of the pass's last position: the in edge at position 0, and with `states` the
 * states */
static int trace_back(const struct workspace *space, int roll, int edge,
		      uint16_t *states)
{
	const int bits = space->bits, high_shift = STATE_BITS - bits;
	for (int step = TILE_LENGTH - 1; step >= 0; step--) {
		const int position = (step + roll) % TILE_LENGTH;
		const uint32_t choice =
			space->branch[(size_t)position * (size_t)space->edges +
				      (size_t)edge];
		const uint32_t state = choice << high_shift | (uint32_t)edge;
		edge = (int)(state >> bits);
		if (states)
			states[position] = (uint16_t)state;
		else if (position == 0)
			break;
	}
	return edge;
}

int exl3_encode_reference(int bits, int codebook, int numerics, long tiles,
			  const float *targets, uint16_t *states, float *values,
			  float *tile_cost)
{
	if (contracting_build() || !fused_multiply_add_correct() ||
	    bits < LEAST_BITS || bits > MOST_BITS ||
	    codebook < EXL3_ENCODE_3INST || codebook > EXL3_ENCODE_MUL1 ||
	    (numerics != EXL3_ENCODE_EXACT && numerics != EXL3_ENCODE_FP16) ||
	    tiles < 0)
		return -1;
	struct workspace *space = malloc(sizeof *space);
	const int edges = STATES >> bits;
	uint8_t *branch = malloc((size_t)TILE_LENGTH * (size_t)edges);
	if (!space || !branch) {
		free(space);
		free(branch);
		return -1;
	}
	space->bits = bits;
	space->codebook = codebook;
	space->numerics = numerics;
	space->edges = edges;
	space->branch = branch;
	for (uint32_t state = 0; state < STATES; state++)
		space->value[state] = codebook_value(codebook, state);
	for (long tile = 0; tile < tiles; tile++) {
		const float *tile_targets = targets + tile * TILE_LENGTH;
		for (int position = 0; position < TILE_LENGTH; position++) {
			space->target[position] = tile_targets[position];
			space->half_target[position] =
				half_round((double)tile_targets[position]);
		}
		int buffer = viterbi_pass(space, PASS_ONE_FIRST, -1);
		const int end = trace_back(space, PASS_ONE_FIRST,
					   least_edge(space, buffer), NULL);
		buffer = viterbi_pass(space, 0, end);
		uint16_t *tile_states = states + tile * TILE_LENGTH;
		trace_back(space, 0, end, tile_states);
		if (values)
			for (int position = 0; position < TILE_LENGTH;
			     position++)
				values[tile * TILE_LENGTH + position] =
					(float)space
						->value[tile_states[position]];
		if (tile_cost)
			tile_cost[tile] =
				numerics == EXL3_ENCODE_EXACT ?
					space->cost[buffer][end] :
					(float)space->half_cost[buffer][end];
	}
	free(branch);
	free(space);
	return 0;
}
