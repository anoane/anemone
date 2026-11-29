/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef TEST_STEP_MODEL_NUMBERS_H
#define TEST_STEP_MODEL_NUMBERS_H
/*
 * The step driver's numbers the tests give step_driver_create (step.h): the kept granule, image token and limit words'
 * identity fold of the model the fixtures stand for, written here so that a runtime test reaches no model; that
 * model's own numbers test holds them equal to its entry's.
 */
#include <stdint.h>

#include "engine/program/program_records.h"

#define TEST_STEP_KEPT_GRANULE 2u
#define TEST_STEP_IMAGE_TOKEN 129264u
#define TEST_STEP_IDENTITY_OFFICIAL_HC 0x48435F4F464631ull /* HC_OFF1 */
/* the model's limit words (program_limits.model_words) */
#define TEST_STEP_WORD_HC_ROWS 0u
#define TEST_STEP_WORD_REFERENCE 1u

static inline uint64_t
test_step_limits_identity(const struct program_limits *limits, uint64_t hash)
{
	if (limits->model_words[TEST_STEP_WORD_HC_ROWS] != 0) {
		hash = (hash ^ TEST_STEP_IDENTITY_OFFICIAL_HC) *
		       PROGRAM_IDENTITY_PRIME;
		hash = (hash ^ limits->model_words[TEST_STEP_WORD_HC_ROWS]) *
		       PROGRAM_IDENTITY_PRIME;
	}
	if (limits->model_words[TEST_STEP_WORD_REFERENCE] != 0)
		hash = (hash ^ UINT32_MAX) * PROGRAM_IDENTITY_PRIME;
	return hash;
}

static const struct step_model_numbers test_step_model_numbers = {
	.kept_granule = TEST_STEP_KEPT_GRANULE,
	.image_token_id = TEST_STEP_IMAGE_TOKEN,
	.limits_identity = test_step_limits_identity,
};

#endif
