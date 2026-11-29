/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_state_reference.c: the host reference of ds41f_attention_state_reference.h. Test support: no part of
 * the engine.
 *
 * Contract: ds41f_attention_state_reference.h.
 */
#include "ds41f_attention_state_reference.h"

#include <math.h>
#include <string.h>

#define NORM_EPSILON 1e-20
#define BFLOAT16_SHIFT 16u
#define INDEX_DIMS 128u
#define INDEX_HEAD_TILES 2u
#define HEADS_PER_TILE 16u
#define STEPS 8u                                /* of 16 dims */
#define STEP_DIMS 16u
#define LANE_GROUPS 8u
#define LANE_PLACES 4u
#define QUERY_REGISTERS 4u
#define REGISTER_HALVES 2u
#define VALUES_PER_STEP_RUN 4u                  /* of a key: dims 16 j + 2 t + {0, 1, 8, 9} */

static const uint32_t key_dim_of_value[VALUES_PER_STEP_RUN] = {0, 1, 8, 9};

/* The window part's numbers (ds41f_attention_state_records.h): a row of 512 dims as 256 pairs, 128 threads of 4
 * warps. */
#define WINDOW_DIMS 512u
#define WINDOW_PAIRS 256u
#define STATE_THREADS 128u
#define WARP_LANES 32u
#define STATE_WARPS (STATE_THREADS / WARP_LANES)
#define FIRST_ROTATED_PAIR 224u                 /* dim 448 */
#define PAIR_VALUES 2u

void ds41f_test_attention_norm(const double *values, const uint16_t *weights, uint32_t width, double *normed_out)
{
    double squares = 0.0;
    for (uint32_t index = 0; index < width; index++) {
        squares += values[index] * values[index];
    }
    const double factor = 1.0 / test_square_root(squares / (double)width + NORM_EPSILON);
    for (uint32_t index = 0; index < width; index++) {
        const uint32_t weight_bits = (uint32_t)weights[index] << BFLOAT16_SHIFT;
        float weight = 0.0f;
        memcpy(&weight, &weight_bits, sizeof(weight));
        normed_out[index] = (double)weight * values[index] * factor;
    }
}

void ds41f_test_attention_rotate(double *real, double *imaginary, double cosine,
				 double sine)
{
    const double turned_real = *real * cosine - *imaginary * sine;
    *imaginary = *real * sine + *imaginary * cosine;
    *real = turned_real;
}

double ds41f_test_attention_pooled(double first_kv, double first_score,
				   double kv, double score)
{
    const double largest = first_score > score ? first_score : score;
    const double first_weight = test_exponential(first_score - largest);
    const double weight = test_exponential(score - largest);
    return (first_kv * first_weight + kv * weight) / (first_weight + weight);
}

void ds41f_test_attention_layout_index_queries(const uint16_t *halves,
					       uint16_t *placed_out)
{
    uint32_t placed = 0;
    for (uint32_t tile = 0; tile < INDEX_HEAD_TILES; tile++) {
        for (uint32_t step = 0; step < STEPS; step++) {
            for (uint32_t lane_group = 0; lane_group < LANE_GROUPS; lane_group++) {
                for (uint32_t lane_place = 0; lane_place < LANE_PLACES; lane_place++) {
                    for (uint32_t operand_register = 0; operand_register < QUERY_REGISTERS; operand_register++) {
                        for (uint32_t half = 0; half < REGISTER_HALVES; half++, placed++) {
                            const uint32_t head = tile * HEADS_PER_TILE + lane_group +
                                                  LANE_GROUPS * (operand_register % REGISTER_HALVES);
                            const uint32_t dim = step * STEP_DIMS + REGISTER_HALVES * lane_place +
                                                 LANE_GROUPS * (operand_register / REGISTER_HALVES) + half;
                            placed_out[placed] = halves[head * INDEX_DIMS + dim];
                        }
                    }
                }
            }
        }
    }
}

static float float_of_bits(uint32_t bits)
{
    float value = 0.0f;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

float ds41f_test_attention_window_operand(const uint16_t *window_input)
{
    float warp_sums[STATE_WARPS];
    for (uint32_t warp = 0; warp < STATE_WARPS; warp++) {
        float lanes[WARP_LANES];
        for (uint32_t lane = 0; lane < WARP_LANES; lane++) {
            float partial = 0.0f;
            for (uint32_t pair = warp * WARP_LANES + lane; pair < WINDOW_PAIRS; pair += STATE_THREADS) {
                for (uint32_t half = 0; half < PAIR_VALUES; half++) {
                    const float value = float_of_bits((uint32_t)window_input[(size_t)pair * PAIR_VALUES + half]
                                                      << BFLOAT16_SHIFT);
                    partial = partial + value * value;
                }
            }
            lanes[lane] = partial;
        }
        for (uint32_t distance = WARP_LANES >> 1u; distance != 0; distance >>= 1u) {
            float next[WARP_LANES];
            for (uint32_t lane = 0; lane < WARP_LANES; lane++) {
                next[lane] = lanes[lane] + lanes[lane ^ distance];
            }
            memcpy(lanes, next, sizeof(next));
        }
        warp_sums[warp] = lanes[0];
    }
    float sum = 0.0f;
    for (uint32_t warp = 0; warp < STATE_WARPS; warp++) {
        sum = sum + warp_sums[warp];
    }
    return sum * (1.0f / (float)WINDOW_DIMS) + (float)NORM_EPSILON;
}

void ds41f_test_attention_window_row(const uint16_t *window_input,
				     const uint16_t *weights, float factor,
				     const float *angles,
				     uint16_t *ring_row_out)
{
    float row[WINDOW_DIMS];
    for (uint32_t dim = 0; dim < WINDOW_DIMS; dim++) {
        const float value = float_of_bits((uint32_t)window_input[dim] << BFLOAT16_SHIFT);
        const float weight = float_of_bits((uint32_t)weights[dim] << BFLOAT16_SHIFT);
        row[dim] = weight * (value * factor);
    }
    for (uint32_t pair = FIRST_ROTATED_PAIR; pair < WINDOW_PAIRS; pair++) {
        const size_t place = (size_t)pair * PAIR_VALUES, angle = (size_t)(pair - FIRST_ROTATED_PAIR) * PAIR_VALUES;
        const float first = row[place], second = row[place + 1u];
        const float cosine = angles[angle], sine = angles[angle + 1u];
        row[place] = fmaf(first, cosine, -(second * sine));
        row[place + 1u] = fmaf(second, cosine, first * sine);
    }
    for (uint32_t dim = 0; dim < WINDOW_DIMS; dim++) {
        ring_row_out[dim] = test_half_nearest((double)row[dim]);
    }
}

void ds41f_test_attention_layout_key(const uint16_t *halves,
				     uint16_t *placed_out)
{
    uint32_t placed = 0;
    for (uint32_t run = 0; run < LANE_PLACES; run++) {
        for (uint32_t step = 0; step < STEPS; step++) {
            for (uint32_t value = 0; value < VALUES_PER_STEP_RUN; value++, placed++) {
                placed_out[placed] = halves[step * STEP_DIMS + REGISTER_HALVES * run + key_dim_of_value[value]];
            }
        }
    }
}
