/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* cli_row_logits_test: where a step's rows of the head's logits are looked for (row_logits_parts_choose), on programs
 * of two cards that sample half a vocabulary each: the thin program of the most rows, but none of two slabs, whose
 * second leaves its logits in the first's place; BATCH programs, whose samplers read a view of the step each. Refused:
 * BATCH programs that keep the rows in two places, one whose second view's sampler reads at the first's place, or has
 * none; without a word: no program that draws, a BATCH program that names no area. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/cli/cli_row_logits.h"
#include "engine/library/prepare_checks.h"
#include "engine/library/sampling/sampler_records.h"
#include "engine/library/sampling/sampler_shard_records.h"
#include "engine/program/program_records.h"

#define CARDS 2u
#define SHARD 128u
#define VOCABULARY (CARDS * SHARD)
#define VIEW_ROWS STEP_BATCH_SLAB_ROWS
#define VIEWS 2u
#define STEP_AT 4096u
#define VIEW_BYTES 1024u
#define RESULT_AT 8192u
#define THIN_LOGITS 16384u
#define BATCH_LOGITS 65536u
#define THIN_ROWS 8u
#define DRAWING 2u /* the BATCH programs of the list, before the wide one */

struct made_program {
	struct execution_program program;
	struct program_card_record cards[CARDS];
	struct step_view views[VIEWS];
	struct kernel_launch launches[CARDS][VIEWS];
};

static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s\n", what);
		failures++;
	}
}

/* A program of row_count rows: one sampler shard a card, or a view of a BATCH program of more than one. */
static void program_made(struct made_program *made, enum program_kind kind,
			 uint32_t row_count, uint64_t logits)
{
	const uint32_t views = (row_count + VIEW_ROWS - 1u) / VIEW_ROWS;
	*made = (struct made_program){ .program = { .cards = made->cards,
						    .kind = kind,
						    .card_count = CARDS,
						    .row_count = row_count } };
	for (uint32_t view = 0; view < views; view++)
		made->views[view] =
			(struct step_view){ STEP_AT + (view + 1u) * VIEW_BYTES,
					    view * VIEW_ROWS, VIEW_ROWS };
	for (uint32_t card = 0; card < CARDS; card++) {
		for (uint32_t view = 0; view < views; view++) {
			const struct sampler_shard_arguments arguments = {
				.step_offset =
					views == 1u ?
						STEP_AT :
						made->views[view].block_offset,
				.logits_offset =
					logits + (uint64_t)view * VIEW_ROWS *
							 SHARD * sizeof(float),
				.result_offset = RESULT_AT,
				.first_token = card * SHARD,
				.shard_size = SHARD,
				.vocabulary_size = VOCABULARY,
				.rank = card
			};
			prepare_launch_fill(&made->launches[card][view], 0, 1,
					    VIEW_ROWS, SAMPLER_THREADS, 0,
					    &arguments, sizeof(arguments));
		}
		made->cards[card] = (struct program_card_record){
			.launches = made->launches[card],
			.launch_count = views,
			.step_offset = STEP_AT,
			.result_offset = RESULT_AT,
			.logits_offset = logits,
			.views = views == 1u ? NULL : made->views,
			.view_count = views == 1u ? 0u : views
		};
	}
}

static bool parts_are(const struct row_logits_parts *parts, uint64_t logits,
		      uint32_t row_count)
{
	bool are = parts->part_count == CARDS && parts->row_count == row_count;
	for (uint32_t card = 0; are && card < CARDS; card++)
		are = parts->parts[card].card == card &&
		      parts->parts[card].offset == logits &&
		      parts->parts[card].first_token == card * SHARD &&
		      parts->parts[card].token_count == SHARD;
	return are;
}

MUST_CHECK static result_status
chosen(const struct execution_program *const *programs, uint32_t count,
       struct row_logits_parts *parts)
{
	*parts = (struct row_logits_parts){ .part_count = 0 };
	return row_logits_parts_choose(programs, count, VOCABULARY, parts);
}

int main(void)
{
	static struct made_program one, thin, slabs, wide, small, batch;
	struct row_logits_parts parts;
	program_made(&one, PROGRAM_THIN, 1u, THIN_LOGITS);
	program_made(&thin, PROGRAM_THIN, THIN_ROWS, THIN_LOGITS);
	program_made(&slabs, PROGRAM_THIN, VIEWS * VIEW_ROWS, THIN_LOGITS);
	for (uint32_t card = 0; card < CARDS; card++) {
		struct sampler_shard_arguments second;
		memcpy(&second, slabs.launches[card][1].argument,
		       sizeof(second));
		second.logits_offset = THIN_LOGITS;
		memcpy(slabs.launches[card][1].argument, &second,
		       sizeof(second));
	}
	program_made(&wide, PROGRAM_WIDE, THIN_ROWS, THIN_LOGITS);
	program_made(&small, PROGRAM_BATCH, VIEW_ROWS, BATCH_LOGITS);
	program_made(&batch, PROGRAM_BATCH, VIEWS * VIEW_ROWS, BATCH_LOGITS);
	const struct execution_program *const thins[] = {
		&slabs.program, &one.program, &thin.program, &wide.program
	};
	const struct execution_program *const prompts[] = { &wide.program };
	const struct execution_program *const batches[] = { &small.program,
							    &batch.program,
							    &wide.program };
	expect(chosen(thins, sizeof(thins) / sizeof(*thins), &parts) ==
			       STATUS_OK &&
		       parts_are(&parts, THIN_LOGITS, THIN_ROWS),
	       "thin steps: the parts of the program of the most rows");
	expect(chosen(batches, sizeof(batches) / sizeof(*batches), &parts) ==
			       STATUS_OK &&
		       parts_are(&parts, BATCH_LOGITS, VIEWS * VIEW_ROWS),
	       "BATCH steps: the parts all their programs share");
	expect(chosen(prompts, 1, &parts) == STATUS_UNSUPPORTED &&
		       chosen(thins, 0, &parts) == STATUS_UNSUPPORTED &&
		       parts.part_count == 0,
	       "no program that draws: none");
	expect(chosen(thins, 1, &parts) == STATUS_UNSUPPORTED,
	       "a program of two slabs alone: none");
	program_made(&small, PROGRAM_BATCH, VIEW_ROWS, THIN_LOGITS);
	expect(chosen(batches, DRAWING, &parts) == STATUS_INVALID_ARGUMENT &&
		       parts.part_count == 0,
	       "two BATCH programs with the rows in two places are refused");
	program_made(&small, PROGRAM_BATCH, VIEW_ROWS, BATCH_LOGITS);
	small.cards[0].logits_offset = PROGRAM_NOWHERE;
	expect(chosen(batches, DRAWING, &parts) == STATUS_UNSUPPORTED,
	       "a BATCH program whose head keeps no rows: none");
	batch.program.row_count = 0;
	expect(chosen(&batches[1], 1, &parts) == STATUS_INVALID_ARGUMENT,
	       "a BATCH program without a row is refused");
	program_made(&batch, PROGRAM_BATCH, VIEWS * VIEW_ROWS, BATCH_LOGITS);
	batch.launches[1][1] = batch.launches[1][0];
	expect(chosen(&batches[1], 1, &parts) == STATUS_INVALID_ARGUMENT,
	       "a view without a sampler of its own is refused");
	program_made(&batch, PROGRAM_BATCH, VIEWS * VIEW_ROWS, BATCH_LOGITS);
	struct sampler_shard_arguments arguments;
	memcpy(&arguments, batch.launches[1][1].argument, sizeof(arguments));
	arguments.logits_offset = BATCH_LOGITS;
	memcpy(batch.launches[1][1].argument, &arguments, sizeof(arguments));
	expect(chosen(&batches[1], 1, &parts) == STATUS_INVALID_ARGUMENT,
	       "a second view's sampler at the first's rows is refused");
	(void)printf("cli_row_logits_test: %s\n",
		     failures == 0 ? "ok" : "FAILED");
	return failures == 0 ? 0 : 1;
}
