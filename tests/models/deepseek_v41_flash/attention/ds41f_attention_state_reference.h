/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_state_reference.h: the host reference of the attention state (ds41f_attention_state_records.h): what
 * the model's reference code computes (model.py RMSNorm, apply_rotary_emb, precompute_freqs_cis, Compressor.forward),
 * in double precision, and where ds41f_geometry.h places a value. The oracle of the attention state's tests. Test
 * support: no part of the engine.
 *
 * Contract:
 *   - Written from the definitions, with no call into the engine and no formula of a kernel, on the tests' double
 *     precision and FP16 (support/test_numerics.h, which it includes for its tests).
 *   - ds41f_test_attention_norm is weight * x / sqrt(mean of the squares + 1e-20), the weights bfloat16 bits. A
 *     rotation is the complex product of the pair and (cosine, sine). ds41f_test_attention_pooled is the softmax of two
 *     scores applied to two values.
 *   - Placements are found by walking the stored order of ds41f_geometry.h, not by inverting it: the index queries'
 *     [tile][step][lane][register][half] and a key's [run][step][value]; ds41f_test_attention_layout_index_queries puts
 *     queries [32][128] in that order, ds41f_test_attention_layout_key a key [128].
 *   - The window part of a row as the records order its float32 operations (the prepare's y 1, the window;
 *     dspark_v1/DESIGN.md C2): ds41f_test_attention_window_operand is the norm's operand of wkv's bfloat16 output x
 *     [512], s (1 / 512) + 1e-20 of the sum of the squares in the records' order (a card's bits); given the factor f a
 *     card's rsqrtf made of it, ds41f_test_attention_window_row is the ring row: w (x f) of the weights w, the pairs
 *     from dim 448 on turned by angles [32][cos, sin] (fmaf(a, c, -(b s)), fmaf(b, c, a s)), to FP16. Of a card's
 *     rsqrtf only the factor is open: a card's bits for one factor near the reciprocal root of the operand.
 */
#ifndef DS41F_ATTENTION_STATE_REFERENCE_H
#define DS41F_ATTENTION_STATE_REFERENCE_H

#include <stdbool.h>
#include <stdint.h>

#include "support/test_numerics.h"

/* values [width] as doubles, weights [width] bfloat16 bits; normed_out [width]. */
void ds41f_test_attention_norm(const double *values, const uint16_t *weights, uint32_t width, double *normed_out);
void ds41f_test_attention_rotate(double *real, double *imaginary, double cosine,
				 double sine);
double ds41f_test_attention_pooled(double first_kv, double first_score,
				   double kv, double score);

/* halves [32 * 128] of one row, head-major, into placed_out [32 * 128] (8,192 bytes). */
void ds41f_test_attention_layout_index_queries(const uint16_t *halves,
					       uint16_t *placed_out);
/* halves [128] of one key into placed_out [128] (256 bytes). */
void ds41f_test_attention_layout_key(const uint16_t *halves,
				     uint16_t *placed_out);

float ds41f_test_attention_window_operand(const uint16_t *window_input);
void ds41f_test_attention_window_row(const uint16_t *window_input,
				     const uint16_t *weights, float factor,
				     const float *angles,
				     uint16_t *ring_row_out);

#endif
