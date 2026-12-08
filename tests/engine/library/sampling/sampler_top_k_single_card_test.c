/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * sampler_top_k_single_card_test: the sampler's top_k bound in one pass (sampler_records.h's top_k_single) against
 * the bisection, on every card, on the model's vocabulary: every byte of the result area and of the weights the
 * same, over the 8 rows of sampler_logit_kinds.h (bands among them, where the pass falls back from k 33 on), top_k
 * 1 to the vocabulary (past SAMPLER_THREADS: the bisection either way), two
 * temperatures and two nuclei. Then the time a launch of each, random logits at top_k 20, 1 and 8 rows (printed,
 * no gate).
 */
#include "engine/library/sampling/sampler.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "support/test_geometry.h"
#include "sampler_logit_kinds.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define VOCABULARY TEST_MODEL_VOCABULARY_VALUE
#define ROWS LINEAR_MAXIMUM_ROWS
#define WORK_BYTES (24u << 20u)
#define DEADLINE_SECONDS 600u
#define SEED 0x0123456789ABCDEFull
#define POSITION_STRIDE 7
#define TIMED_TOP_K 20u
#define TIMED_LAUNCHES 64u
#define NANOSECONDS_PER_MICROSECOND 1000.0
#define NANOSECONDS_PER_SECOND 1000000000.0
#define FORMS 2u /* the bisection, the one pass */

struct single_case {
	struct linear_range step, sessions, logits;
	struct linear_range weights[FORMS], result[FORMS];
	struct kernel_launch launch[FORMS];
};

static bool lay_out(struct test_linear_card *card,
		    const struct sampler_kernels_record *kernels,
		    struct single_case *self, uint32_t rows)
{
	const uint64_t row_bytes = (uint64_t)rows * VOCABULARY * sizeof(float);
	const uint64_t result_bytes =
		STEP_RESULT_BYTES + (uint64_t)rows * STEP_ROW_RESULT_BYTES;
	test_linear_card_clear(card);
	self->step = test_linear_card_work(
		card, STEP_BLOCK_BYTES_VALUE + rows * STEP_ROW_BYTES_VALUE);
	self->sessions =
		test_linear_card_work(card, rows * sizeof(struct step_session));
	self->logits = test_linear_card_work(card, row_bytes);
	for (uint32_t form = 0; form < FORMS; form++) {
		self->weights[form] = test_linear_card_work(card, row_bytes);
		self->result[form] = test_linear_card_work(card, result_bytes);
	}
	bool ready = test_linear_card_has_room(card);
	for (uint32_t form = 0; ready && form < FORMS; form++) {
		const struct sampler_description description = {
			.step = self->step,
			.sessions = self->sessions,
			.logits = self->logits,
			.weights = self->weights[form],
			.result = self->result[form],
			.vocabulary_size = VOCABULARY,
			.session_capacity = rows,
			.row_count = rows,
			.top_k_single = form
		};
		ready = test_linear_expect_status(
			sampler_prepare_entry(&description,
					      card->arena_byte_count, kernels,
					      &self->launch[form]),
			STATUS_OK, "prepare a sampler form");
	}
	const struct step_block block = { .sequence = 1, .row_count = rows };
	ready = ready && test_linear_card_put(card, self->step, 0, &block,
					      sizeof(block));
	for (uint32_t row = 0; ready && row < rows; row++) {
		const struct step_row_record record = {
			.position = (int32_t)row * POSITION_STRIDE,
			.session_slot = row,
			.flags = STEP_ROW_LOGITS
		};
		ready = test_linear_card_put(
			card, self->step,
			sizeof(block) + (uint64_t)row * sizeof(record), &record,
			sizeof(record));
	}
	return ready;
}

static bool put_settings(struct test_linear_card *card,
			 const struct single_case *self, uint32_t rows,
			 float temperature, float top_p, uint32_t top_k)
{
	bool ready = true;
	for (uint32_t row = 0; ready && row < rows; row++) {
		const uint64_t seed = SEED + row;
		const struct step_session settings = {
			.seed = { (uint32_t)seed,
				  (uint32_t)(seed >> STEP_SESSION_SEED_BITS) },
			.temperature = temperature,
			.top_p = top_p,
			.top_k = top_k
		};
		ready = test_linear_card_put(card, self->sessions,
					     (uint64_t)row * sizeof(settings),
					     &settings, sizeof(settings));
	}
	return ready;
}

static void identity(struct test_linear_card *card,
		     const struct sampler_kernels_record *kernels)
{
	static const uint32_t top_ks[] = { 1,
					   2,
					   TIMED_TOP_K,
					   40,
					   64,
					   100,
					   256,
					   1000,
					   SAMPLER_THREADS,
					   SAMPLER_THREADS + 1u,
					   VOCABULARY - 1u,
					   VOCABULARY };
	static const float temperatures[] = { 1.0f, 0.6f };
	static const float nuclei[] = { 1.0f, 0.95f };
	struct single_case self;
	if (!lay_out(card, kernels, &self, ROWS))
		return;
	float *const row_logits = malloc(VOCABULARY * sizeof(float));
	(void)test_linear_expect(row_logits != NULL, "logits on the host");
	if (row_logits == NULL)
		return;
	bool ready = true;
	for (uint32_t row = 0; ready && row < ROWS; row++) {
		for (uint32_t token = 0; token < VOCABULARY; token++)
			row_logits[token] = test_sampler_logit(
				(enum test_sampler_logit_kind)row, token,
				VOCABULARY);
		ready = test_linear_card_put(
			card, self.logits,
			(uint64_t)row * VOCABULARY * sizeof(float), row_logits,
			VOCABULARY * sizeof(float));
	}
	free(row_logits);
	uint32_t cases = 0;
	for (size_t t = 0;
	     ready && t < sizeof(temperatures) / sizeof(*temperatures); t++)
		for (size_t n = 0;
		     ready && n < sizeof(nuclei) / sizeof(*nuclei); n++)
			for (size_t k = 0;
			     ready && k < sizeof(top_ks) / sizeof(*top_ks);
			     k++) {
				test_linear_context(
					"card %u: temperature %.2f, top_p %.2f, top_k %u",
					card->card_index,
					(double)temperatures[t],
					(double)nuclei[n], top_ks[k]);
				ready = put_settings(card, &self, ROWS,
						     temperatures[t], nuclei[n],
						     top_ks[k]) &&
					test_linear_card_load(card) &&
					test_linear_card_run(card, self.launch,
							     FORMS) &&
					test_linear_card_fetch(card);
				if (!ready)
					break;
				test_linear_card_expect_same(
					card, self.result[0], 0, self.result[1],
					0, self.result[0].byte_count,
					"the one pass answers every row as the bisection");
				test_linear_card_expect_same(
					card, self.weights[0], 0,
					self.weights[1], 0,
					self.weights[0].byte_count,
					"the one pass keeps every weight of the bisection");
				cases++;
			}
	(void)printf(
		"card %u: %u cases of %u rows, the one pass against the bisection\n",
		card->card_index, cases, ROWS);
}

static double seconds_now(void)
{
	struct timespec now;
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec +
	       (double)now.tv_nsec / NANOSECONDS_PER_SECOND;
}

static void timing(struct test_linear_card *card,
		   const struct sampler_kernels_record *kernels, uint32_t rows)
{
	struct single_case self;
	struct kernel_launch launches[TIMED_LAUNCHES];
	if (!lay_out(card, kernels, &self, rows))
		return;
	float *const row_logits = malloc(VOCABULARY * sizeof(float));
	(void)test_linear_expect(row_logits != NULL, "logits on the host");
	if (row_logits == NULL)
		return;
	for (uint32_t token = 0; token < VOCABULARY; token++)
		row_logits[token] = test_sampler_logit(TEST_LOGITS_RANDOM,
						       token, VOCABULARY);
	bool ready = true;
	for (uint32_t row = 0; ready && row < rows; row++)
		ready = test_linear_card_put(
			card, self.logits,
			(uint64_t)row * VOCABULARY * sizeof(float), row_logits,
			VOCABULARY * sizeof(float));
	free(row_logits);
	ready = ready &&
		put_settings(card, &self, rows, 1.0f, 1.0f, TIMED_TOP_K) &&
		test_linear_card_load(card);
	double microseconds[FORMS] = { 0 };
	for (uint32_t form = 0; ready && form < FORMS; form++) {
		for (uint32_t index = 0; index < TIMED_LAUNCHES; index++)
			launches[index] = self.launch[form];
		ready = test_linear_card_run(card, launches, 1); /* warm */
		const double start = seconds_now();
		ready = ready &&
			test_linear_card_run(card, launches, TIMED_LAUNCHES);
		microseconds[form] =
			(seconds_now() - start) * NANOSECONDS_PER_SECOND /
			NANOSECONDS_PER_MICROSECOND / TIMED_LAUNCHES;
	}
	if (ready)
		(void)printf(
			"card %u: %u rows, top_k %u, random logits: bisection %.1f us a launch, one pass %.1f us\n",
			card->card_index, rows, TIMED_TOP_K, microseconds[0],
			microseconds[1]);
}

int main(void)
{
	(void)alarm(DEADLINE_SECONDS);
	uint32_t cards = 0;
	if (!test_linear_expect_status(backend_cuda_value.card_count(&cards),
				       STATUS_OK, "GPU count"))
		return EXIT_FAILURE;
	for (uint32_t index = 0; index < cards; index++) {
		struct test_linear_card card = { 0 };
		struct sampler_kernels_record kernels = { 0 };
		if (test_linear_card_open(&card, index, WORK_BYTES, 0) &&
		    test_linear_expect_status(
			    sampler_kernels_prepare(&backend_cuda_value,
						    card.card, &kernels),
			    STATUS_OK, "sampler kernels")) {
			identity(&card, &kernels);
			timing(&card, &kernels, 1);
			timing(&card, &kernels, ROWS);
		}
		test_linear_card_close(&card);
	}
	(void)printf("top_k one-pass CUDA gate: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
