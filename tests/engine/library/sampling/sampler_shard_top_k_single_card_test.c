/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * sampler_shard_top_k_single_card_test: the vocabulary-sharded sampler's top_k bound in one pass
 * (sampler_shard_records.h's top_k_single: one list a card) against its bisection, on the four CMP cards attached
 * as TP4 serving attaches them (the backend's peer_connect), on the model's vocabulary: every byte of every card's
 * answers the same in both forms and the same as the ordinary sampler's on card 0, over the 8 rows of
 * sampler_logit_kinds.h (bands: card 0's list spills from k 33 on while the other cards' fit, so every card must
 * take the bisection), top_k 0 to the vocabulary (past SAMPLER_SHARD_TOP_K_MOST: the bisection either way), two
 * temperatures and two nuclei. Then the time a call of each form, top_k 20, 1 and 8 rows (printed, no gate).
 */
#include "engine/library/sampling/sampler.h"
#include "engine/library/sampling/sampler_shard_records.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "support/byte_identity.h"
#include "support/test_geometry.h"
#include "sampler_logit_kinds.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define VOCABULARY TEST_MODEL_VOCABULARY_VALUE
#define SHARD_SIZE (VOCABULARY / TP_GROUP_MOST_RANKS)
#define ROWS LINEAR_MAXIMUM_ROWS
#define WORK_BYTES (24u << 20u)
#define DEADLINE_SECONDS 600u
#define SEED 0x0123456789ABCDEFull
#define POSITION_STRIDE 7
#define FORMS 2u /* the bisection, the one pass: calls 0 and 1 of a step */
#define TIMED_TOP_K 20u
/* a step's calls of each form */
#define TIMED_CALLS ((uint32_t)(SAMPLER_SHARD_CALLS / FORMS))
#define NANOSECONDS_PER_MICROSECOND 1000.0
#define NANOSECONDS_PER_SECOND 1000000000.0
#define RESULT_BYTES (STEP_RESULT_BYTES + ROWS * STEP_ROW_RESULT_BYTES)
#define SETTINGS_COPY_BYTES \
	(SAMPLER_SETTINGS_SLOTS_OFFSET + ROWS * STEP_SESSION_BYTES)

_Static_assert(VOCABULARY % (TP_GROUP_MOST_RANKS *
			     SAMPLER_TOKENS_PER_LOAD_VALUE) ==
		       0,
	       "four shards of whole loads");

struct shard_case {
	struct test_linear_card card;
	struct linear_range step, sessions, copy, exchange, entry, peers,
		settings_peers, top_k, top_k_peers, logits, full_logits,
		weights, ordinary_result, result[FORMS];
	struct kernel_launch shard[FORMS], push, ordinary;
};

static bool prepare(struct shard_case *self, uint32_t rank)
{
	struct test_linear_card *const card = &self->card;
	self->step = test_linear_card_work(
		card, STEP_BLOCK_BYTES_VALUE + ROWS * STEP_ROW_BYTES_VALUE);
	self->sessions = test_linear_card_work(
		card, (uint64_t)ROWS * STEP_SESSION_BYTES);
	self->copy = test_linear_card_work(card, SETTINGS_COPY_BYTES);
	self->exchange = test_linear_card_work(
		card, (uint64_t)SAMPLER_SHARD_DEFAULT_EXCHANGE_BYTES);
	self->entry = test_linear_card_work(
		card, (uint64_t)SAMPLER_SHARD_ENTRY_BYTES);
	self->peers =
		test_linear_card_work(card, SAMPLER_SHARD_PEER_TABLE_BYTES);
	self->settings_peers = test_linear_card_work(
		card, TP_GROUP_MOST_RANKS * sizeof(uint64_t));
	self->top_k = test_linear_card_work(
		card, (uint64_t)SAMPLER_SHARD_TOP_K_BYTES);
	self->top_k_peers = test_linear_card_work(
		card, SAMPLER_SHARD_TOP_K_PEER_TABLE_BYTES);
	self->logits = test_linear_card_work(card, (uint64_t)ROWS * SHARD_SIZE *
							   sizeof(float));
	self->full_logits = test_linear_card_work(
		card, (uint64_t)ROWS * VOCABULARY * sizeof(float));
	self->weights = test_linear_card_work(
		card, (uint64_t)ROWS * VOCABULARY * sizeof(float));
	self->ordinary_result = test_linear_card_work(card, RESULT_BYTES);
	for (uint32_t form = 0; form < FORMS; form++)
		self->result[form] = test_linear_card_work(card, RESULT_BYTES);
	if (!test_linear_card_has_room(card))
		return false;
	struct kernel_launch shard = { .grid = { 1, ROWS, 1 },
				       .block = { SAMPLER_THREADS, 1, 1 },
				       .argument_byte_count =
					       SAMPLER_SHARD_ARGUMENT_BYTES };
	if (!test_linear_expect_status(
		    backend_cuda_value.kernel_prepare(
			    card->card, KERNEL_FILE_SAMPLER_SHARD,
			    KERNEL_SAMPLER_SHARD, SAMPLER_SHARD_ARGUMENT_BYTES,
			    &shard.kernel),
		    STATUS_OK, "prepare shard kernel"))
		return false;
	for (uint32_t form = 0; form < FORMS; form++) {
		const struct sampler_shard_arguments arguments = {
			.step_offset = self->step.byte_offset,
			.session_offset = self->copy.byte_offset,
			.logits_offset = self->logits.byte_offset,
			.result_offset = self->result[form].byte_offset,
			.exchange_offset = self->exchange.byte_offset,
			.peer_table_offset = self->peers.byte_offset,
			.deadline_cycles = SAMPLER_SHARD_DEADLINE_CYCLES,
			.first_token = rank * SHARD_SIZE,
			.shard_size = SHARD_SIZE,
			.vocabulary_size = VOCABULARY,
			.session_capacity = ROWS,
			.rank = rank,
			.call = form,
			.top_k_offset = self->top_k.byte_offset,
			.top_k_peers_offset = self->top_k_peers.byte_offset,
			.top_k_single = form
		};
		self->shard[form] = shard;
		memcpy(self->shard[form].argument, &arguments,
		       sizeof(arguments));
	}
	self->push = (struct kernel_launch){
		.grid = { 1, 1, 1 },
		.block = { SAMPLER_SETTINGS_PUSH_THREADS, 1, 1 },
		.argument_byte_count = SAMPLER_SETTINGS_PUSH_ARGUMENT_BYTES
	};
	const struct sampler_settings_push_arguments push = {
		.step_offset = self->step.byte_offset,
		.sessions_offset = self->sessions.byte_offset,
		.peer_table_offset = self->settings_peers.byte_offset,
		.session_capacity = ROWS
	};
	memcpy(self->push.argument, &push, sizeof(push));
	struct sampler_kernels_record kernels = { 0 };
	const struct sampler_description ordinary = {
		.step = self->step,
		.sessions = self->sessions,
		.logits = self->full_logits,
		.weights = self->weights,
		.result = self->ordinary_result,
		.vocabulary_size = VOCABULARY,
		.session_capacity = ROWS,
		.row_count = ROWS
	};
	bool ready = true;
	float *const row_logits = malloc(VOCABULARY * sizeof(float));
	(void)test_linear_expect(row_logits != NULL, "logits on the host");
	if (row_logits == NULL)
		return false;
	for (uint32_t row = 0; ready && row < ROWS; row++) {
		for (uint32_t token = 0; token < VOCABULARY; token++)
			row_logits[token] = test_sampler_logit(
				(enum test_sampler_logit_kind)row, token,
				VOCABULARY);
		ready = test_linear_card_put(
				card, self->logits,
				(uint64_t)row * SHARD_SIZE * sizeof(float),
				row_logits + (size_t)rank * SHARD_SIZE,
				SHARD_SIZE * sizeof(float)) &&
			test_linear_card_put(
				card, self->full_logits,
				(uint64_t)row * VOCABULARY * sizeof(float),
				row_logits, VOCABULARY * sizeof(float));
	}
	free(row_logits);
	return ready &&
	       test_linear_expect_status(
		       backend_cuda_value.kernel_prepare(
			       card->card, KERNEL_FILE_SAMPLER_SHARD,
			       KERNEL_SAMPLER_SETTINGS_PUSH,
			       SAMPLER_SETTINGS_PUSH_ARGUMENT_BYTES,
			       &self->push.kernel),
		       STATUS_OK, "prepare settings push") &&
	       test_linear_expect_status(
		       sampler_kernels_prepare(&backend_cuda_value, card->card,
					       &kernels),
		       STATUS_OK, "ordinary kernels") &&
	       test_linear_expect_status(
		       sampler_prepare_entry(&ordinary, card->arena_byte_count,
					     &kernels, &self->ordinary),
		       STATUS_OK, "prepare ordinary sampler") &&
	       test_linear_card_load(card);
}

/* (accessor, owner, the owner's range, the accessor's table, its word) of every pair: the four tables of TP4. */
static bool connect(struct shard_case *group)
{
	for (uint32_t accessor = 0; accessor < TP_GROUP_MOST_RANKS; accessor++)
		for (uint32_t owner = 0; owner < TP_GROUP_MOST_RANKS; owner++) {
			struct shard_case *const self = &group[accessor],
						 *const other = &group[owner];
			const struct {
				uint64_t area, word;
			} links[] = { { other->exchange.byte_offset,
					self->peers.byte_offset +
						owner * sizeof(uint64_t) },
				      { other->entry.byte_offset,
					self->peers.byte_offset +
						(TP_GROUP_MOST_RANKS + owner) *
							sizeof(uint64_t) },
				      { other->copy.byte_offset,
					self->settings_peers.byte_offset +
						owner * sizeof(uint64_t) },
				      { other->top_k.byte_offset,
					self->top_k_peers.byte_offset +
						owner * sizeof(uint64_t) } };
			for (size_t link = 0;
			     link < sizeof(links) / sizeof(*links); link++)
				if (!test_linear_expect_status(
					    backend_cuda_value.peer_connect(
						    self->card.card,
						    other->card.card,
						    links[link].area,
						    links[link].word),
					    STATUS_OK, "peer word"))
					return false;
		}
	for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++)
		if (!test_linear_expect_status(
			    backend_cuda_value.launch_wait(
				    group[rank].card.card,
				    TEST_LINEAR_WAIT_LIMIT_NANOSECONDS),
			    STATUS_OK, "peer words ready"))
			return false;
	return true;
}

/* A step of row_count rows at sequence, every session at these settings, with its settings pushed from card 0. */
static bool begin_step(struct shard_case *group, uint64_t sequence,
		       uint32_t row_count, uint32_t top_k, float temperature,
		       float top_p)
{
	const struct step_block block = { .sequence = sequence,
					  .row_count = row_count };
	for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++) {
		struct test_linear_card *const card = &group[rank].card;
		bool ready = test_linear_card_put(card, group[rank].step, 0,
						  &block, sizeof(block));
		for (uint32_t row = 0; ready && row < ROWS; row++) {
			const uint64_t seed = SEED + row;
			const struct step_row_record record = {
				.position = (int32_t)row * POSITION_STRIDE,
				.session_slot = row,
				.flags = STEP_ROW_LOGITS
			};
			const struct step_session settings = {
				.seed = { (uint32_t)seed,
					  (uint32_t)(seed >>
						     STEP_SESSION_SEED_BITS) },
				.temperature = temperature,
				.top_p = top_p,
				.top_k = top_k
			};
			ready = test_linear_card_put(
					card, group[rank].step,
					sizeof(block) +
						(uint64_t)row * sizeof(record),
					&record, sizeof(record)) &&
				test_linear_card_put(
					card, group[rank].sessions,
					(uint64_t)row * sizeof(settings),
					&settings, sizeof(settings));
		}
		if (!ready ||
		    !test_linear_card_upload(card, group[rank].step, 0,
					     group[rank].step.byte_count) ||
		    !test_linear_card_upload(card, group[rank].sessions, 0,
					     group[rank].sessions.byte_count))
			return false;
	}
	return test_linear_expect_status(
		backend_cuda_value.launch_run(group[0].card.card,
					      &group[0].push, 1),
		STATUS_OK, "push settings");
}

/* Every rank's calls queued before any wait: the ranks wait for each other. */
static bool queue_forms(struct shard_case *group, uint32_t calls)
{
	for (uint32_t form = 0; form < FORMS; form++)
		for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++) {
			struct kernel_launch launches[TIMED_CALLS];
			for (uint32_t call = 0; call < calls; call++) {
				struct sampler_shard_arguments arguments;
				launches[call] = group[rank].shard[form];
				memcpy(&arguments, launches[call].argument,
				       sizeof(arguments));
				arguments.call = form * calls + call;
				memcpy(launches[call].argument, &arguments,
				       sizeof(arguments));
			}
			if (!test_linear_expect_status(
				    backend_cuda_value.launch_run(
					    group[rank].card.card, launches,
					    calls),
				    STATUS_OK, "queue shard calls"))
				return false;
		}
	return true;
}

static bool identity_case(struct shard_case *group, uint64_t sequence,
			  uint32_t top_k, float temperature, float top_p)
{
	unsigned char expected[RESULT_BYTES], actual[RESULT_BYTES];
	if (!begin_step(group, sequence, ROWS, top_k, temperature, top_p) ||
	    !queue_forms(group, 1) ||
	    !test_linear_expect_status(
		    backend_cuda_value.launch_run(group[0].card.card,
						  &group[0].ordinary, 1),
		    STATUS_OK, "queue ordinary reference"))
		return false;
	for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++)
		if (!test_linear_card_fetch(&group[rank].card))
			return false;
	if (!test_linear_card_get(&group[0].card, group[0].ordinary_result, 0,
				  expected, sizeof(expected)))
		return false;
	for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++) {
		test_linear_card_expect_same(
			&group[rank].card, group[rank].result[0], 0,
			group[rank].result[1], 0, RESULT_BYTES,
			"the one pass answers every row as the bisection");
		if (!test_linear_card_get(&group[rank].card,
					  group[rank].result[0], 0, actual,
					  sizeof(actual)))
			return false;
		test_linear_expect(
			bytes_identical(actual, expected, sizeof(actual)),
			"the sharded bisection answers as the ordinary sampler");
	}
	return true;
}

static double seconds_now(void)
{
	struct timespec now;
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec +
	       (double)now.tv_nsec / NANOSECONDS_PER_SECOND;
}

/* TIMED_CALLS calls of each form on every rank, the second form queued behind the first: the time of each. */
static void timing(struct shard_case *group, uint64_t sequence,
		   uint32_t row_count)
{
	double microseconds[FORMS] = { 0 };
	for (uint32_t form = 0; form < FORMS; form++) {
		if (!begin_step(group, sequence + form, row_count, TIMED_TOP_K,
				1.0f, 1.0f))
			return;
		for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++)
			if (!test_linear_expect_status(
				    backend_cuda_value.launch_wait(
					    group[rank].card.card,
					    TEST_LINEAR_WAIT_LIMIT_NANOSECONDS),
				    STATUS_OK, "settings pushed"))
				return;
		const double start = seconds_now();
		for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++) {
			struct kernel_launch launches[TIMED_CALLS];
			for (uint32_t call = 0; call < TIMED_CALLS; call++) {
				struct sampler_shard_arguments arguments;
				launches[call] = group[rank].shard[form];
				memcpy(&arguments, launches[call].argument,
				       sizeof(arguments));
				arguments.call = call;
				memcpy(launches[call].argument, &arguments,
				       sizeof(arguments));
			}
			if (!test_linear_expect_status(
				    backend_cuda_value.launch_run(
					    group[rank].card.card, launches,
					    TIMED_CALLS),
				    STATUS_OK, "queue timed calls"))
				return;
		}
		for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++)
			if (!test_linear_expect_status(
				    backend_cuda_value.launch_wait(
					    group[rank].card.card,
					    TEST_LINEAR_WAIT_LIMIT_NANOSECONDS),
				    STATUS_OK, "timed calls"))
				return;
		microseconds[form] = (seconds_now() - start) *
				     NANOSECONDS_PER_SECOND /
				     NANOSECONDS_PER_MICROSECOND / TIMED_CALLS;
	}
	(void)printf(
		"%u rows, top_k %u: bisection %.1f us a call, one pass %.1f us (four cards, queue included)\n",
		row_count, TIMED_TOP_K, microseconds[0], microseconds[1]);
}

int main(void)
{
	(void)alarm(DEADLINE_SECONDS);
	static const uint32_t indices[TP_GROUP_MOST_RANKS] = { 0, 1, 3, 4 };
	static const uint32_t top_ks[] = { 0,
					   1,
					   2,
					   TIMED_TOP_K,
					   32,
					   33,
					   100,
					   SAMPLER_SHARD_TOP_K_MOST,
					   SAMPLER_SHARD_TOP_K_MOST + 1u,
					   VOCABULARY - 1u,
					   VOCABULARY };
	static const float temperatures[] = { 1.0f, 0.6f };
	static const float nuclei[] = { 1.0f, 0.95f };
	struct shard_case group[TP_GROUP_MOST_RANKS] = { 0 };
	bool ready = true;
	for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS && ready; rank++)
		ready = test_linear_card_open(&group[rank].card, indices[rank],
					      WORK_BYTES, 0) &&
			prepare(&group[rank], rank);
	if (ready)
		ready = connect(group);
	uint64_t sequence = 0;
	for (size_t t = 0;
	     ready && t < sizeof(temperatures) / sizeof(*temperatures); t++)
		for (size_t n = 0;
		     ready && n < sizeof(nuclei) / sizeof(*nuclei); n++)
			for (size_t k = 0;
			     ready && k < sizeof(top_ks) / sizeof(*top_ks);
			     k++) {
				test_linear_context(
					"temperature %.2f, top_p %.2f, top_k %u",
					(double)temperatures[t],
					(double)nuclei[n], top_ks[k]);
				ready = identity_case(group, ++sequence,
						      top_ks[k],
						      temperatures[t],
						      nuclei[n]);
			}
	(void)printf("%llu cases of %u rows on four cards\n",
		     (unsigned long long)sequence, ROWS);
	if (ready) {
		timing(group, sequence + 1u, 1);
		timing(group, sequence + 1u + FORMS, ROWS);
	}
	/* Drain the complete group before any peer allocation disappears. */
	for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++)
		if (group[rank].card.card != NULL)
			test_linear_expect_status(
				backend_cuda_value.launch_wait(
					group[rank].card.card,
					TEST_LINEAR_WAIT_LIMIT_NANOSECONDS),
				STATUS_OK, "group drained");
	for (uint32_t rank = 0; rank < TP_GROUP_MOST_RANKS; rank++)
		test_linear_card_close(&group[rank].card);
	(void)printf("sharded top_k one-pass CUDA gate: %d failures\n",
		     test_linear_failures());
	return ready && test_linear_failures() == 0 ? EXIT_SUCCESS :
						      EXIT_FAILURE;
}
