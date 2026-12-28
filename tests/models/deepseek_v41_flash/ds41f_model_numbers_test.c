/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_model_numbers_test: the numbers DeepSeek V4.1 Flash's entry gives the step driver (model_step_numbers) and the
 * engine (its descriptor, as the cli copies it) against what the driver and the engine held before the move (when
 * these numbers left the engine's constants for the model's entry), and the tests' copies of them
 * (tests/support/step_model_numbers.h, engine_model_numbers.h).
 *
 *   - The entry the model's name finds has numbers, a NULL entry none; its kept granule is the pooled ratio, its image
 *     token the image token, both its descriptor's and the tests' too.
 *   - The limits identity fold equals the one the driver folded before the move (written below as it was, on the
 *     fields' names; the model's and the tests' read the words of their union) and the tests' copy, for every
 *     official_hc_rows of 0, 1, 3, 4 and 8, every official_reference of 0 and 1 and every hash of a spread; with
 *     neither word set it leaves the hash as it was.
 *   - The kept granule is a power of two, and the driver's mask of it equals the remainder it replaced, for every
 *     token count up to MASKED_COUNTS and the counts a word's top bits make.
 *   - The engine's numbers from the descriptor are the tests' and the old constants' (the kept lag the ring's rows
 *     less a window, the cone, the exact plan's tails); engine_cone_layers_fill's table equals DS41F_CONE_LAYERS for
 *     every behind from 0 to the cone's rows + 1; by its flags (step_records.h STEP_ROW_CONE_SKIPS) no decoder layer
 *     leaves a row alone that a row of the next layer reads, itself or in its window, nor any the last row, so what
 *     the attention and the experts of a layer leave out is read by nothing; program_full_cone_behind with the
 *     model's cone margin equals the scheduler's bound before the move (written below as it was) over every option of
 *     a grid.
 *   - Value equivalence: every number the hot code now reads, for this model's entry, against
 *     the compile-time constant it replaced, each printed (VALUE lines: the constant's spelling at the
 *     base, its value there, the number now, and its source), each constant one _Static_assert too where both sides
 *     are constants.
 * A failure is one line on the standard output: the case, and what was expected of it.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "engine/input/image/image.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_processor.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/model_registry.h"
#include "support/engine_model_numbers.h"
#include "support/step_model_numbers.h"

#define BASE_IDENTITY_PRIME 0x100000001B3ull
#define BASE_IDENTITY_OFFICIAL_HC \
	0x48435F4F464631ull /* HC_OFF1: pinned HC reference shape */
#define HASH_SPREAD 64u
#define HASH_STEP 0x9E3779B97F4A7C15ull
#define MASKED_COUNTS 1048576u
#define TOP_BITS 8u
#define WORD_BITS 32u
#define WHAT_BYTES 96u
#define BASE_CONE_MARGIN                     \
	((DS41F_RING_SLOTS - DS41F_WINDOW) - \
	 1u) /* serving_cursor.h's SERVING_CONE_MARGIN before the move */
#define BASE_EXACT_PLAN_GRANULE 256u
/* the constants the model's numbers replaced, as the engine spelled and valued them before the move */
#define BASE_SERVING_KEPT_GRANULE 2u /* serving_cursor.h: DS41F_POOLED_RATIO */
#define BASE_SERVING_KEPT_LAG \
	3968u /* serving_cursor.h: (DS41F_RING_SLOTS - DS41F_WINDOW) */
#define BASE_SERVING_CONE_MARGIN \
	3967u /* serving_cursor.h: (SERVING_KEPT_LAG - 1u) */
#define BASE_EXACT_PLAN_TAIL_FROM 512u /* scheduler_flights.c */
#define BASE_EXACT_PLAN_TAIL_ROWS 128u /* scheduler_internal.h */
#define BASE_EXACT_PLAN_TAIL_LONG_ROWS 320u /* scheduler_flights.c */
#define BASE_EXACT_PLAN_TAIL_MOST_ROWS 448u /* scheduler_flights.c */
#define BASE_STEP_POOLED_RATIO \
	2u /* step_checkpoints.c, step_sessions.c: DS41F_POOLED_RATIO */
#define BASE_STEP_IMAGE_TOKEN 129264u /* step.c: DS41F_IMAGE_TOKEN */
#define BASE_CONE_ROWS \
	2414u /* scheduler_flights.c's DS41F_CONE_LAYERS: DS41F_CONE_ROWS */
#define PAST_CONE_ROWS 2u /* behind at the cone's rows and one more: 0 layers */
_Static_assert(DS41F_POOLED_RATIO == BASE_SERVING_KEPT_GRANULE &&
		       DS41F_POOLED_RATIO == BASE_STEP_POOLED_RATIO,
	       "the kept granule's constant");
_Static_assert(DS41F_KEPT_LAG == BASE_SERVING_KEPT_LAG &&
		       DS41F_KEPT_LAG - 1u == BASE_SERVING_CONE_MARGIN,
	       "the kept lag's and the cone margin's constants");
_Static_assert(DS41F_IMAGE_TOKEN == BASE_STEP_IMAGE_TOKEN,
	       "the image token's constant");
_Static_assert(DS41F_CONE_ROWS == BASE_CONE_ROWS, "the cone's rows");
#define BASE_PREFILL_CONE_TIGHT 2u
#define CHUNK_CHOICES 3u
#define CONE_SKIP_CHOICES 4u

static int failures = 0;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s\n", what);
		failures++;
	}
}

/* step_session_identity's fold of the limit words before the move (step_sessions.c then) */
static uint64_t base_limits_identity(const struct program_limits *limits,
				     uint64_t hash)
{
	if (limits->official_hc_rows != 0) {
		hash = (hash ^ BASE_IDENTITY_OFFICIAL_HC) * BASE_IDENTITY_PRIME;
		hash = (hash ^ limits->official_hc_rows) * BASE_IDENTITY_PRIME;
	}
	if (limits->official_reference != 0)
		hash = (hash ^ UINT32_MAX) * BASE_IDENTITY_PRIME;
	return hash;
}

/* engine_full_cone_behind before the move (scheduler_flights.c then) */
static uint32_t base_full_cone_behind(uint32_t front_steps,
				      uint32_t chunks_in_flight,
				      uint32_t prefill_fast_plan,
				      uint32_t prefill_margin,
				      uint32_t prefill_cone_skip)
{
	const bool margin_kept = chunks_in_flight == 1u &&
				 prefill_margin != 0 &&
				 prefill_margin < BASE_CONE_MARGIN;
	const uint32_t kept = prefill_cone_skip == BASE_PREFILL_CONE_TIGHT ?
				      0u :
			      margin_kept ? prefill_margin :
					    BASE_CONE_MARGIN;
	return front_steps == 0 || prefill_cone_skip == 0 ||
			       chunks_in_flight != 1u ||
			       prefill_fast_plan != 0 ||
			       kept >= BASE_EXACT_PLAN_GRANULE ?
		       0u :
		       BASE_EXACT_PLAN_GRANULE - kept;
}

/* the engine's numbers as the cli makes them from the descriptor for engine_create (cli_engine_start.c) */
static struct engine_model_numbers
engine_numbers_of(const struct model_descriptor *descriptor)
{
	return (struct engine_model_numbers){
		.kept_granule = descriptor->kept_granule,
		.kept_lag = descriptor->kept_lag,
		.cone_layer_count = descriptor->cone.layer_count,
		.cone_window_behind = descriptor->cone.window_behind,
		.cone_rows = descriptor->cone.rows,
		.exact_tail_from = descriptor->exact.tail_from,
		.exact_tail_rows = descriptor->exact.tail_rows,
		.exact_tail_long_rows = descriptor->exact.tail_long_rows,
		.exact_tail_most_rows = descriptor->exact.tail_most_rows
	};
}

/* Whether decoder_layer leaves a full step's row alone that lies behind rows before its cone's last one: by the flags
 * the scheduler gives it */
static bool is_left_alone(const struct engine_model_numbers *numbers,
			  const uint8_t *layers, uint32_t behind,
			  uint32_t decoder_layer)
{
	const uint32_t read = behind < numbers->cone_rows ? layers[behind] : 0u,
		       flags = STEP_ROW_CONE | read << STEP_ROW_CONE_SHIFT;
	return STEP_ROW_CONE_SKIPS(flags, decoder_layer);
}

static bool cone_is_closed(const struct engine_model_numbers *numbers,
			   const uint8_t *layers)
{
	bool is_closed = numbers->cone_rows < STEP_WIDE_MOST_ROWS;
	for (uint32_t layer = 0; layer < numbers->cone_layer_count; layer++)
		is_closed = is_closed &&
			    !is_left_alone(numbers, layers, 0, layer);
	for (uint32_t layer = 1; layer < numbers->cone_layer_count; layer++)
		for (uint32_t behind = 0;
		     behind <= numbers->cone_rows && is_closed; behind++)
			for (uint32_t before = 0;
			     before <= numbers->cone_window_behind &&
			     !is_left_alone(numbers, layers, behind, layer);
			     before++)
				is_closed = is_closed &&
					    !is_left_alone(numbers, layers,
							   behind + before,
							   layer - 1u);
	return is_closed;
}

static void engine_numbers_expected(const struct model_descriptor *descriptor)
{
	static uint8_t layers[STEP_WIDE_MOST_ROWS];
	static const uint32_t margins[] = { 0u,	   1u,	      127u,  128u,
					    255u,  256u,      3966u, 3967u,
					    3968u, UINT32_MAX };
	const struct engine_model_numbers numbers =
		engine_numbers_of(descriptor);
	expect(numbers.kept_granule == test_engine_model_numbers.kept_granule &&
		       numbers.kept_lag == test_engine_model_numbers.kept_lag &&
		       numbers.cone_layer_count ==
			       test_engine_model_numbers.cone_layer_count &&
		       numbers.cone_window_behind ==
			       test_engine_model_numbers.cone_window_behind &&
		       numbers.cone_rows ==
			       test_engine_model_numbers.cone_rows &&
		       numbers.exact_tail_from ==
			       test_engine_model_numbers.exact_tail_from &&
		       numbers.exact_tail_rows ==
			       test_engine_model_numbers.exact_tail_rows &&
		       numbers.exact_tail_long_rows ==
			       test_engine_model_numbers.exact_tail_long_rows &&
		       numbers.exact_tail_most_rows ==
			       test_engine_model_numbers.exact_tail_most_rows,
	       "the engine's numbers from the descriptor are the tests'");
	expect(numbers.kept_granule == DS41F_POOLED_RATIO &&
		       numbers.kept_lag == DS41F_RING_SLOTS - DS41F_WINDOW &&
		       numbers.kept_lag - 1u == BASE_CONE_MARGIN &&
		       numbers.cone_rows == DS41F_CONE_ROWS &&
		       numbers.cone_layer_count ==
			       DS41F_LAYERS - DS41F_DECODER_FIRST_LAYER &&
		       numbers.cone_window_behind == DS41F_WINDOW_BEHIND,
	       "the kept granule, lag and cone are the constants the engine read before the move");
	engine_cone_layers_fill(&numbers, layers);
	bool same_layers = numbers.cone_rows < STEP_WIDE_MOST_ROWS;
	for (uint32_t behind = 0;
	     behind <= numbers.cone_rows + 1u && same_layers; behind++)
		same_layers =
			(behind < numbers.cone_rows ? layers[behind] : 0u) ==
			DS41F_CONE_LAYERS(behind);
	expect(same_layers,
	       "the cone table equals DS41F_CONE_LAYERS for every behind to the cone's rows + 1");
	expect(cone_is_closed(&numbers, layers),
	       "a row that a decoder layer leaves alone is read by no row of the next one");
	bool same_bound = true;
	for (uint32_t front = 0; front <= 1u; front++)
		for (uint32_t chunks = 0; chunks < CHUNK_CHOICES; chunks++)
			for (uint32_t fast = 0; fast <= 1u; fast++)
				for (size_t margin = 0;
				     margin <
				     sizeof(margins) / sizeof(margins[0]);
				     margin++)
					for (uint32_t skip = 0;
					     skip < CONE_SKIP_CHOICES; skip++)
						same_bound =
							same_bound &&
							program_full_cone_behind(
								numbers.kept_lag -
									1u,
								front, chunks,
								fast,
								margins[margin],
								skip) ==
								base_full_cone_behind(
									front,
									chunks,
									fast,
									margins[margin],
									skip);
	expect(same_bound,
	       "program_full_cone_behind with the model's cone margin equals the bound before the move");
}

/* one VALUE line: a number the hot code reads now against the base constant it replaces */
static void value(const char *name, const char *base_spelling,
		  uint64_t base_value, uint64_t head_value,
		  const char *head_source)
{
	(void)printf("VALUE %s: BASE %s = %llu; HEAD %s = %llu; %s\n", name,
		     base_spelling, (unsigned long long)base_value, head_source,
		     (unsigned long long)head_value,
		     base_value == head_value ? "equal" : "DIFFERS");
	expect(base_value == head_value, name);
}

/* Value equivalence: every number the hot code now reads, for this model's entry, against the constant it
 * replaces */
static void value_equivalence(const struct model_entry *entry)
{
	static uint8_t layers[STEP_WIDE_MOST_ROWS];
	const struct engine_model_numbers engine =
		engine_numbers_of(entry->descriptor);
	const struct step_model_numbers *const step = model_step_numbers(entry);
	value("engine kept granule", "SERVING_KEPT_GRANULE",
	      BASE_SERVING_KEPT_GRANULE, engine.kept_granule,
	      "engine->model.kept_granule");
	value("engine kept mask", "SERVING_KEPT_GRANULE - 1 (a remainder by 2)",
	      BASE_SERVING_KEPT_GRANULE - 1u, engine.kept_granule - 1u,
	      "engine_kept_mask");
	value("engine kept lag", "SERVING_KEPT_LAG", BASE_SERVING_KEPT_LAG,
	      engine.kept_lag, "engine->model.kept_lag");
	value("engine cone margin", "SERVING_CONE_MARGIN",
	      BASE_SERVING_CONE_MARGIN, engine.kept_lag - 1u,
	      "engine_cone_margin");
	value("server kept granule", "SERVING_KEPT_GRANULE",
	      BASE_SERVING_KEPT_GRANULE, engine.kept_granule,
	      "server->model.kept_granule (engine_model_numbers_of)");
	value("server kept lag", "SERVING_KEPT_LAG", BASE_SERVING_KEPT_LAG,
	      engine.kept_lag,
	      "server->model.kept_lag (engine_model_numbers_of)");
	value("exact tail from", "EXACT_PLAN_TAIL_FROM",
	      BASE_EXACT_PLAN_TAIL_FROM, engine.exact_tail_from,
	      "engine->model.exact_tail_from");
	value("exact tail rows", "EXACT_PLAN_TAIL_ROWS",
	      BASE_EXACT_PLAN_TAIL_ROWS, engine.exact_tail_rows,
	      "engine->model.exact_tail_rows");
	value("exact tail long rows", "EXACT_PLAN_TAIL_LONG_ROWS",
	      BASE_EXACT_PLAN_TAIL_LONG_ROWS, engine.exact_tail_long_rows,
	      "engine->model.exact_tail_long_rows");
	value("exact tail most rows", "EXACT_PLAN_TAIL_MOST_ROWS",
	      BASE_EXACT_PLAN_TAIL_MOST_ROWS, engine.exact_tail_most_rows,
	      "engine->model.exact_tail_most_rows");
	value("cone rows", "DS41F_CONE_ROWS (DS41F_CONE_LAYERS' reach)",
	      BASE_CONE_ROWS, engine.cone_rows, "engine->model.cone_rows");
	engine_cone_layers_fill(&engine, layers);
	uint64_t equal_entries = 0;
	for (uint32_t behind = 0; behind <= engine.cone_rows + 1u &&
				  engine.cone_rows < STEP_WIDE_MOST_ROWS;
	     behind++)
		equal_entries +=
			(behind < engine.cone_rows ? layers[behind] : 0u) ==
			DS41F_CONE_LAYERS(behind);
	value("cone table entries equal for behind 0 to cone rows + 1",
	      "DS41F_CONE_LAYERS(behind)", BASE_CONE_ROWS + PAST_CONE_ROWS,
	      equal_entries,
	      "engine->cone_layers_of_behind[behind] (0 past the cone)");
	value("step kept granule",
	      "DS41F_POOLED_RATIO (step_checkpoints.c, step_sessions.c)",
	      BASE_STEP_POOLED_RATIO, step->kept_granule,
	      "driver->model.kept_granule");
	value("step kept mask", "DS41F_POOLED_RATIO - 1 (a remainder by 2)",
	      BASE_STEP_POOLED_RATIO - 1u, step->kept_granule - 1u,
	      "driver->model.kept_granule - 1");
	value("step image token", "DS41F_IMAGE_TOKEN (step.c)",
	      BASE_STEP_IMAGE_TOKEN, step->image_token_id,
	      "driver->model.image_token_id");
	value("step limits fold present",
	      "step_sessions.c's official fold (always folded)", 1u,
	      step->limits_identity != NULL,
	      "driver->model.limits_identity != NULL");
	value("full cone behind's cone margin",
	      "SERVING_CONE_MARGIN (engine_full_cone_behind)",
	      BASE_SERVING_CONE_MARGIN, DS41F_KEPT_LAG - 1u,
	      "DS41F_KEPT_LAG - 1u (ds41f_tp_plan.c's program_full_cone_behind)");
}

int main(void)
{
	static const uint32_t hc_rows[] = { 0u, 1u, 3u, 4u, 8u };
	const struct model_entry *const entry =
		model_registry_find(DS41F_MODEL_NAME);
	const struct step_model_numbers *const model =
		model_step_numbers(entry);
	expect(model_step_numbers(NULL) == NULL, "a NULL entry has no numbers");
	expect(model != NULL && model->limits_identity != NULL,
	       "the model's entry has numbers and a fold");
	if (model == NULL || model->limits_identity == NULL) {
		(void)printf("ds41f_model_numbers_test FAILED: %d failures\n",
			     failures);
		return EXIT_FAILURE;
	}
	expect(BASE_IDENTITY_PRIME == PROGRAM_IDENTITY_PRIME,
	       "the identity prime is the driver's");
	expect(model->kept_granule == DS41F_POOLED_RATIO &&
		       entry->descriptor->kept_granule == DS41F_POOLED_RATIO &&
		       TEST_STEP_KEPT_GRANULE == DS41F_POOLED_RATIO,
	       "the kept granule is the pooled ratio, the descriptor's and the tests' too");
	expect(model->image_token_id == DS41F_IMAGE_TOKEN &&
		       entry->descriptor->image_token_id == DS41F_IMAGE_TOKEN &&
		       TEST_STEP_IMAGE_TOKEN == DS41F_IMAGE_TOKEN,
	       "the image token is the model's, the descriptor's and the tests' too");
	for (size_t rows = 0; rows < sizeof(hc_rows) / sizeof(hc_rows[0]);
	     rows++) {
		for (uint32_t reference = 0; reference <= 1u; reference++) {
			struct program_limits limits = { 0 };
			limits.official_hc_rows = hc_rows[rows];
			limits.official_reference = reference;
			uint64_t hash = 0;
			bool equal = true, kept = true;
			for (uint32_t spread = 0; spread < HASH_SPREAD;
			     spread++, hash += HASH_STEP) {
				const uint64_t base =
					base_limits_identity(&limits, hash);
				equal = equal &&
					model->limits_identity(&limits, hash) ==
						base &&
					test_step_model_numbers.limits_identity(
						&limits, hash) == base;
				kept = kept && (hc_rows[rows] != 0 ||
						reference != 0 || base == hash);
			}
			char what[WHAT_BYTES];
			(void)snprintf(
				what, sizeof(what),
				"the fold of official_hc_rows %u, official_reference %u",
				hc_rows[rows], reference);
			expect(equal, what);
			expect(kept,
			       "neither word set leaves the hash as it was");
		}
	}
	const uint32_t granule = model->kept_granule;
	expect(granule != 0 && (granule & (granule - 1u)) == 0,
	       "the kept granule is a power of two");
	bool masked = true;
	for (uint32_t count = 0; count <= MASKED_COUNTS; count++)
		masked = masked && (count & (granule - 1u)) == count % granule;
	for (uint32_t top = 0; top < (1u << TOP_BITS); top++) {
		const uint32_t count = top << (WORD_BITS - TOP_BITS) | top;
		masked = masked && (count & (granule - 1u)) == count % granule;
	}
	expect(masked, "the mask of the kept granule equals the remainder");
	engine_numbers_expected(entry->descriptor);
	value_equivalence(entry);
	if (failures != 0) {
		(void)printf("ds41f_model_numbers_test FAILED: %d failures\n",
			     failures);
		return EXIT_FAILURE;
	}
	(void)printf("ds41f_model_numbers_test passed\n");
	return EXIT_SUCCESS;
}
