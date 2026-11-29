/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef TEST_ENGINE_MODEL_NUMBERS_H
#define TEST_ENGINE_MODEL_NUMBERS_H
/*
 * The model's numbers the tests give engine_create (front_end_seam.h's struct engine_model_numbers): the kept granule
 * and lag, cone and exact plan of the model the fixtures stand for, written here so that a runtime test reaches no
 * model; that model's own numbers test holds them equal to its descriptor's.
 */
#include "engine/runtime/scheduler/front_end_seam.h"

#define TEST_KEPT_GRANULE 2u
#define TEST_KEPT_LAG 3968u
#define TEST_CONE_LAYER_COUNT 20u
#define TEST_CONE_WINDOW_BEHIND 127u
#define TEST_CONE_ROWS 2414u
#define TEST_EXACT_TAIL_FROM 512u
#define TEST_EXACT_TAIL_ROWS 128u
#define TEST_EXACT_TAIL_LONG_ROWS 320u
#define TEST_EXACT_TAIL_MOST_ROWS 448u

static const struct engine_model_numbers test_engine_model_numbers = {
	.kept_granule = TEST_KEPT_GRANULE,
	.kept_lag = TEST_KEPT_LAG,
	.cone_layer_count = TEST_CONE_LAYER_COUNT,
	.cone_window_behind = TEST_CONE_WINDOW_BEHIND,
	.cone_rows = TEST_CONE_ROWS,
	.exact_tail_from = TEST_EXACT_TAIL_FROM,
	.exact_tail_rows = TEST_EXACT_TAIL_ROWS,
	.exact_tail_long_rows = TEST_EXACT_TAIL_LONG_ROWS,
	.exact_tail_most_rows = TEST_EXACT_TAIL_MOST_ROWS,
};

#endif
