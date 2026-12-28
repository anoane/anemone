/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_draft_head.c: the launches of the draft's 4-bit head. Contract: ds41f_draft_head.h. */
#include "ds41f_draft_head.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/library/prepare_checks.h"

#define WHOLE_PERCENT 100.0f
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))
#define HEAD_BYTES ((uint64_t)DS41F_VOCABULARY_VALUE * DS41F_HIDDEN_ROW_BYTES)
#define MARKOV_BYTES \
	((uint64_t)DS41F_VOCABULARY_VALUE * DS41F_DRAFT_MARKOV_ROW_BYTES)

result_status
ds41f_draft_head_kernels_prepare(const struct backend_operations *backend,
				 struct device_card *card,
				 struct ds41f_draft_head_kernels *kernels_out)
{
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || kernels_out == NULL) {
		LOG_ERROR(
			"the kernels of the draft's 4-bit head: a missing argument");
		return STATUS_INVALID_ARGUMENT;
	}
	struct ds41f_draft_head_kernels kernels = { BACKEND_NO_KERNEL,
						    BACKEND_NO_KERNEL,
						    BACKEND_NO_KERNEL,
						    BACKEND_NO_KERNEL };
	const struct {
		const char *function_name;
		uint32_t argument_byte_count;
		uint32_t *handle;
	} rows[] = {
		{ DS41F_KERNEL_DRAFT_CODES_PACK,
		  DS41F_DRAFT_CODES_PACK_ARGUMENT_BYTES, &kernels.pack },
		{ DS41F_KERNEL_DRAFT_CODES_PRODUCT,
		  DS41F_DRAFT_CODES_PRODUCT_ARGUMENT_BYTES, &kernels.product },
		{ DS41F_KERNEL_DRAFT_CODES_PAIR,
		  sizeof(struct ds41f_draft_codes_pair_arguments),
		  &kernels.pair },
		{ DS41F_KERNEL_DRAFT_POSITION,
		  DS41F_DRAFT_POSITION_ARGUMENT_BYTES, &kernels.position },
	};
	for (uint32_t row = 0; row < COUNT_OF(rows); row++) {
		const result_status status = backend->kernel_prepare(
			card, DS41F_MODULE_DRAFT_HEAD, rows[row].function_name,
			rows[row].argument_byte_count, rows[row].handle);
		if (status != STATUS_OK) {
			LOG_ERROR(
				"the kernels of the draft's 4-bit head: %s is not prepared: %s",
				rows[row].function_name, status_text(status));
			return status;
		}
	}
	*kernels_out = kernels;
	return STATUS_OK;
}

result_status ds41f_draft_codes_pack_prepare(
	struct linear_range head, struct linear_range markov_head,
	struct linear_range codes, uint64_t arena_byte_count,
	const struct ds41f_draft_head_kernels *kernels,
	struct kernel_launch launches_out[DS41F_DRAFT_PACK_LAUNCHES])
{
	static const char what[] = "the draft's codes";
	const struct checked_range ranges[] = {
		{ "head.weight", &head, HEAD_BYTES, true },
		{ "markov_head.head.weight", &markov_head, MARKOV_BYTES, true },
		{ "the codes", &codes, DS41F_DRAFT_CODES_BYTES, false },
	};
	if (!prepare_arguments_are_given(what, &head, kernels, launches_out) ||
	    !prepare_kernel_is_prepared(what, kernels->pack,
					DS41F_KERNEL_DRAFT_CODES_PACK) ||
	    !prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct ds41f_draft_codes_pack_arguments
		records[DS41F_DRAFT_PACK_LAUNCHES] = {
			{ head.byte_offset,
			  codes.byte_offset + DS41F_DRAFT_HEAD_CODES_OFFSET,
			  codes.byte_offset + DS41F_DRAFT_HEAD_STEPS_OFFSET,
			  DS41F_VOCABULARY_VALUE, DS41F_HIDDEN },
			{ markov_head.byte_offset,
			  codes.byte_offset + DS41F_DRAFT_MARKOV_CODES_OFFSET,
			  codes.byte_offset + DS41F_DRAFT_MARKOV_STEPS_OFFSET,
			  DS41F_VOCABULARY_VALUE, DS41F_MARKOV_RANK },
		};
	for (uint32_t launch = 0; launch < DS41F_DRAFT_PACK_LAUNCHES; launch++)
		prepare_launch_fill(&launches_out[launch], kernels->pack,
				    DS41F_VOCABULARY_VALUE /
					    DS41F_DRAFT_PACK_BLOCK_ROWS,
				    1, DS41F_DRAFT_HEAD_THREADS, 0,
				    &records[launch], sizeof(records[launch]));
	return STATUS_OK;
}

result_status
ds41f_draft_head_prepare(const struct ds41f_draft_head_description *description,
			 uint64_t arena_byte_count,
			 const struct ds41f_draft_head_kernels *kernels,
			 struct kernel_launch *launches_out)
{
	static const char what[] = "the draft's 4-bit head";
	if (!prepare_arguments_are_given(what, description, kernels,
					 launches_out) ||
	    !prepare_kernel_is_prepared(what, kernels->product,
					DS41F_KERNEL_DRAFT_CODES_PRODUCT) ||
	    !prepare_kernel_is_prepared(what, kernels->position,
					DS41F_KERNEL_DRAFT_POSITION))
		return STATUS_INVALID_ARGUMENT;
	const uint64_t positions = description->draft_positions;
	if (positions == 0 || positions > STEP_DRAFT_MOST ||
	    description->session_capacity == 0 ||
	    description->race_percent < DS41F_DRAFT_RACE_LEAST_PERCENT ||
	    description->race_percent > DS41F_DRAFT_RACE_MOST_PERCENT) {
		LOG_ERROR(
			"%s: %" PRIu64 " positions, %" PRIu32
			" sessions, a race of %" PRIu32
			" percent: 1 to %u positions, a session or more, %u to %u percent",
			what, positions, description->session_capacity,
			description->race_percent, STEP_DRAFT_MOST,
			DS41F_DRAFT_RACE_LEAST_PERCENT,
			DS41F_DRAFT_RACE_MOST_PERCENT);
		return STATUS_INVALID_ARGUMENT;
	}
	const struct checked_range ranges[] = {
		{ "the codes", &description->codes, DS41F_DRAFT_CODES_BYTES,
		  false },
		{ "head.weight", &description->head, HEAD_BYTES, true },
		{ "markov_head.embed.weight", &description->embedding,
		  MARKOV_BYTES, true },
		{ "markov_head.head.weight", &description->markov_head,
		  MARKOV_BYTES, true },
		{ "the draft's rows", &description->hidden,
		  positions * DS41F_HIDDEN_ROW_BYTES, false },
		{ "the draft's step area", &description->draft_step,
		  STEP_BLOCK_BYTES_VALUE + STEP_ROW_BYTES_VALUE, false },
		{ "the draft's views", &description->views,
		  positions * STEP_DRAFT_VIEW_BYTES, false },
		{ "the session settings", &description->sessions,
		  (uint64_t)description->session_capacity * STEP_SESSION_BYTES,
		  false },
		{ "the draft's logits", &description->logits,
		  positions * DS41F_LOGITS_ROW_BYTES, false },
		{ "the draft's result areas", &description->results,
		  positions * STEP_DRAFT_RESULT_BYTES, false },
		{ "the Markov rows", &description->markov,
		  positions * DS41F_DRAFT_MARKOV_ROW_BYTES, false },
		{ "the positions' scratch", &description->scratch,
		  DS41F_DRAFT_SCRATCH_BYTES, false },
	};
	if (!prepare_ranges_are_valid(what, ranges, COUNT_OF(ranges),
				      arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const uint64_t codes = description->codes.byte_offset;
	const struct ds41f_draft_codes_product_arguments product = {
		.codes_offset = codes + DS41F_DRAFT_HEAD_CODES_OFFSET,
		.steps_offset = codes + DS41F_DRAFT_HEAD_STEPS_OFFSET,
		.hidden_offset = description->hidden.byte_offset,
		.draft_step_offset = description->draft_step.byte_offset,
		.logits_offset = description->logits.byte_offset,
		.scratch_offset = description->scratch.byte_offset,
		.vocabulary_size = DS41F_VOCABULARY_VALUE,
		.inputs = DS41F_HIDDEN,
		.row_count = description->draft_positions
	};
	prepare_launch_fill(&launches_out[0], kernels->product,
			    DS41F_VOCABULARY_VALUE / DS41F_DRAFT_BLOCK_ROWS, 1,
			    DS41F_DRAFT_HEAD_THREADS, 0, &product,
			    sizeof(product));
	for (uint32_t position = 0; position < description->draft_positions;
	     position++) {
		const struct ds41f_draft_position_arguments record = {
			.draft_step_offset =
				description->draft_step.byte_offset,
			.view_offset =
				description->views.byte_offset +
				(uint64_t)position * STEP_DRAFT_VIEW_BYTES,
			.session_offset = description->sessions.byte_offset,
			.results_offset = description->results.byte_offset,
			.logits_offset =
				description->logits.byte_offset +
				(uint64_t)position * DS41F_LOGITS_ROW_BYTES,
			.hidden_offset =
				description->hidden.byte_offset +
				(uint64_t)position * DS41F_HIDDEN_ROW_BYTES,
			.head_offset = description->head.byte_offset,
			.embedding_offset = description->embedding.byte_offset,
			.markov_head_offset =
				description->markov_head.byte_offset,
			.markov_codes_offset =
				codes + DS41F_DRAFT_MARKOV_CODES_OFFSET,
			.markov_steps_offset =
				codes + DS41F_DRAFT_MARKOV_STEPS_OFFSET,
			.markov_offset = description->markov.byte_offset +
					 (uint64_t)position *
						 DS41F_DRAFT_MARKOV_ROW_BYTES,
			.scratch_offset = description->scratch.byte_offset,
			.position = position,
			.vocabulary_size = DS41F_VOCABULARY_VALUE,
			.session_capacity = description->session_capacity,
			.race_weight =
				(float)description->race_percent / WHOLE_PERCENT
		};
		prepare_launch_fill(&launches_out[1u + position],
				    kernels->position,
				    DS41F_DRAFT_POSITION_BLOCKS, 1,
				    DS41F_DRAFT_HEAD_THREADS, 0, &record,
				    sizeof(record));
	}
	return STATUS_OK;
}

result_status
ds41f_draft_products_prepare(const struct kernel_launch *const *products,
			     uint32_t count,
			     const struct ds41f_draft_head_kernels *kernels,
			     struct kernel_launch *launch_out)
{
	static const char what[] = "drafts' products by codes";
	struct ds41f_draft_codes_pair_arguments pair = { .count = count };
	if (products == NULL || count < DS41F_DRAFT_PAIR ||
	    count > DS41F_DRAFT_GROUP ||
	    !prepare_arguments_are_given(what, products[0], kernels,
					 launch_out) ||
	    !prepare_kernel_is_prepared(what, kernels->pair,
					DS41F_KERNEL_DRAFT_CODES_PAIR))
		return STATUS_INVALID_ARGUMENT;
	for (uint32_t draft = 0; draft < count; draft++) {
		struct ds41f_draft_codes_product_arguments own;
		if (products[draft] == NULL ||
		    products[draft]->kernel != kernels->product ||
		    products[draft]->argument_byte_count != sizeof(own)) {
			LOG_ERROR("%s: launch %" PRIu32 " is no such product",
				  what, draft);
			return STATUS_INVALID_ARGUMENT;
		}
		memcpy(&own, products[draft]->argument, sizeof(own));
		if (draft == 0) {
			pair.codes_offset = own.codes_offset;
			pair.steps_offset = own.steps_offset;
			pair.vocabulary_size = own.vocabulary_size;
			pair.inputs = own.inputs;
		}
		bool is_apart = own.codes_offset == pair.codes_offset &&
				own.steps_offset == pair.steps_offset &&
				own.vocabulary_size == pair.vocabulary_size &&
				own.inputs == pair.inputs;
		for (uint32_t other = 0; other < draft; other++)
			is_apart =
				is_apart &&
				own.hidden_offset !=
					pair.drafts[other].hidden_offset &&
				own.draft_step_offset !=
					pair.drafts[other].draft_step_offset &&
				own.logits_offset !=
					pair.drafts[other].logits_offset &&
				own.scratch_offset !=
					pair.drafts[other].scratch_offset;
		if (!is_apart) {
			LOG_ERROR(
				"%s: two heads, or arrays of one draft for both",
				what);
			return STATUS_INVALID_ARGUMENT;
		}
		pair.drafts[draft].hidden_offset = own.hidden_offset;
		pair.drafts[draft].draft_step_offset = own.draft_step_offset;
		pair.drafts[draft].logits_offset = own.logits_offset;
		pair.drafts[draft].scratch_offset = own.scratch_offset;
		pair.drafts[draft].row_count = own.row_count;
	}
	prepare_launch_fill(launch_out, kernels->pair, products[0]->grid[0], 1,
			    DS41F_DRAFT_HEAD_THREADS, 0, &pair, sizeof(pair));
	return STATUS_OK;
}
