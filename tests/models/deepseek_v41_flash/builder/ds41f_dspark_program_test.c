/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_dspark_program_test: the target's taps and context and the fused draft's data flow, from table-only packs.
 * No card computes: offsets, weights, row counts, module choices and ordering are checked against independent
 * expectations on class 80, class 120 native and emulated class 120, in both target orders and thin/full programs.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "models/deepseek_v41_flash/attention/ds41f_attention_core_records.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_output_records.h"
#include "engine/library/moe/expert_producer_records.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_expert_join_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state_records.h"
#include "models/deepseek_v41_flash/draft/ds41f_dspark_records.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_hyper_connection_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/program/step_records.h"
#include "engine/cli/cli_row_logits.h"
#include "engine/library/product_records.h"
#include "engine/storage/load/loader.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_router_records.h"
#include "engine/library/sampling/sampler_records.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_validation.h"
#include "support/engram_pack.h"
#include "support/step_model_numbers.h"
#include "support/host_memory_backend.h"
#include "support/memory_storage.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/model_registry.h"

#define CARDS DS41F_TEST_MODEL_V41_CARDS
#define RESULT_CARD (CARDS - 1u)
#define HOST_BYTES 4096u
#define CONTEXT 16384u
#define SESSIONS 4u
#define CAPACITY 2048u
/* --rows=4 --wide_rows=0: a plan of the draft's block, too few rows to lend a second draft its working rows */
#define SMALL_CAPACITY DS41F_DRAFT_BLOCK
#define SMALL_ROWS 4u
#define FULL_ROWS 1100u
#define WIDE_ROWS 64u
#define PIECE_LAUNCHES 6u
#define DRAFT_SITES_PER_STAGE 2u
#define DRAFT_PREFIX_LAUNCHES 3u /* verify, rotation, embedding */
#define DRAFT_HEAD_LAUNCHES 2u
#define CONTEXT_TO_DRAFT_SEGMENTS 2u /* context, target head, draft */
#define DRAFT_SUFFIX_LAUNCHES \
	(DRAFT_HEAD_LAUNCHES + DS41F_DRAFT_BLOCK * 2u + 1u)
#define PAIR_SESSIONS 2u
#define PAIR_USERS_FROM 7u
#define LANE_PAIR_USERS_FROM 9u
#define LANE_PAIR_STEPS 3u
#define CARD_WAIT_NANOSECONDS 1000000000u
#define STEP_FLOOR 0x1p-7f /* of a FITQ 2.0 layer's rows */
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

static int failures;
static uint32_t maximum_prepared_kernels;

static void expect(bool holds, const char *what)
{
	if (!holds) {
		(void)printf("FAILED: draft program: %s\n", what);
		failures++;
	}
}

static const struct kernel_launch *
launch_at(const struct execution_program *program, uint32_t segment,
	  uint32_t index)
{
	const struct segment_record *const part = &program->segments[segment];
	return &program->cards[part->card].launches[part->first_launch + index];
}

static bool named(const struct kernel_launch *launch, const char *name)
{
	struct test_host_memory_backend_kernel kernel;
	return test_host_memory_backend_kernel_of(RESULT_CARD, launch->kernel,
						  &kernel) &&
	       strcmp(kernel.function_name, name) == 0;
}

static bool module_is(const struct kernel_launch *launch, const char *module)
{
	struct test_host_memory_backend_kernel kernel;
	return test_host_memory_backend_kernel_of(RESULT_CARD, launch->kernel,
						  &kernel) &&
	       strcmp(kernel.kernel_file_name, module) == 0;
}

static void check_taps(const struct ds41f_plan *plan,
		       const struct execution_program *program)
{
	const struct ds41f_card *const card = &plan->cards[RESULT_CARD];
	uint32_t found = 0;
	for (uint32_t segment = 0; segment < program->draft_segment_first;
	     segment++) {
		const struct segment_record *const part =
			&program->segments[segment];
		if (part->layer >= DS41F_DRAFT_FIRST_TAP_LAYER &&
		    part->layer < DS41F_LAYERS) {
			struct ds41f_hyper_draft_inputs_arguments tap;
			const struct kernel_launch *const launch =
				launch_at(program, segment, 0);
			memcpy(&tap, launch->argument, sizeof(tap));
			expect(part->card == RESULT_CARD &&
				       named(launch,
					     DS41F_KERNEL_HYPER_DRAFT_INPUTS),
			       "each tap precedes its whole target layer");
			expect(tap.input_offset ==
					       card->array_offset
						       [DS41F_ARRAY_STREAMS] &&
				       tap.output_offset ==
					       card->array_offset
						       [DS41F_ARRAY_DRAFT_TAPS] &&
				       tap.output_row_values ==
					       DS41F_DRAFT_FEATURES &&
				       tap.column_offset ==
					       (part->layer -
						DS41F_DRAFT_FIRST_TAP_LAYER) *
						       DS41F_HIDDEN &&
				       tap.mode == DS41F_HYPER_STREAM_MEAN &&
				       launch->grid[1] == program->row_count,
			       "tap uses the layer input, interleaved tap columns and all chunk rows");
			found++;
		}
	}
	expect(found == DS41F_DRAFT_TAPS, "three target layer inputs captured");
}

static void check_context_product(const struct kernel_launch *launch,
				  uint64_t codes, uint64_t exponents,
				  uint64_t operands, uint64_t first_weight,
				  uint64_t first_output, uint64_t second_weight,
				  uint64_t second_output, uint32_t width,
				  uint32_t rows)
{
	struct trunk_linear_quantized_arguments product;
	memcpy(&product, launch->argument, sizeof(product));
	/* CMP full programs take the ordered record, whose input is the explicit operand range. */
	if (module_is(launch, DS41F_MODULE_TRUNK_RELAXED)) {
		struct trunk_relaxed_quantized_arguments ordered;
		memcpy(&ordered, launch->argument, sizeof(ordered));
		expect(ordered.operands_offset == operands &&
			       ordered.weights_offset[0] == first_weight &&
			       ordered.weights_offset[1] == second_weight &&
			       ordered.output_offset[0] == first_output &&
			       ordered.output_offset[1] == second_output &&
			       ordered.input_size == width &&
			       ordered.row_count == rows,
		       "context ordered product reads its own operands and writes its own rows");
	} else {
		expect(product.codes_offset == codes &&
			       product.exponents_offset == exponents &&
			       product.operands_offset == operands &&
			       product.weights_offset[0] == first_weight &&
			       product.weights_offset[1] == second_weight &&
			       product.output_offset[0] == first_output &&
			       product.output_offset[1] == second_output &&
			       product.input_size == width &&
			       product.row_count == rows,
		       "context product reads its own codes/exponents/operands and weights");
	}
}

static void check_context(const struct ds41f_plan *plan,
			  const struct execution_program *program,
			  uint32_t context_segment)
{
	const struct ds41f_card *const card = &plan->cards[RESULT_CARD];
	const uint64_t *const arrays = card->array_offset;
	const struct segment_record *const segment =
		&program->segments[context_segment];
	const bool is_full = program->kind == PROGRAM_FULL;
	const uint32_t pieces =
		is_full ? (program->row_count + LINEAR_WIDE_MOST_ROWS - 1u) /
				  LINEAR_WIDE_MOST_ROWS :
			  1u;
	expect(segment->card == RESULT_CARD &&
		       segment->layer == SEGMENT_NO_LAYER &&
		       segment->launch_count ==
			       pieces * PIECE_LAUNCHES + DS41F_DRAFT_STAGES,
	       "context lies behind layer 39 and has six products a piece and three window launches");
	uint32_t at = 0;
	for (uint32_t piece = 0; piece < pieces; piece++) {
		const uint32_t first_row = piece * LINEAR_WIDE_MOST_ROWS;
		const uint32_t left = program->row_count - first_row;
		const uint32_t rows = left < LINEAR_WIDE_MOST_ROWS ?
					      left :
					      LINEAR_WIDE_MOST_ROWS;
		const uint64_t codes =
			arrays[DS41F_ARRAY_DRAFT_TAP_CODES] +
			(uint64_t)first_row * DS41F_DRAFT_FEATURES;
		const uint64_t exponents =
			arrays[DS41F_ARRAY_DRAFT_TAP_EXPONENTS] +
			(uint64_t)first_row * DS41F_DRAFT_FEATURES /
				LINEAR_VALUES_PER_BLOCK;
		const uint64_t operands =
			arrays[DS41F_ARRAY_DRAFT_TAP_OPERANDS] +
			(uint64_t)first_row * DS41F_DRAFT_TAP_ROW_BYTES;
		const uint64_t main =
			arrays[DS41F_ARRAY_DRAFT_MAIN] +
			(uint64_t)first_row * DS41F_HIDDEN_ROW_BYTES;
		const uint64_t main_x =
			arrays[DS41F_ARRAY_DRAFT_MAIN_X] +
			(uint64_t)first_row * DS41F_HIDDEN_ROW_BYTES;
		struct activation_quantize_arguments quantize;
		struct ds41f_hyper_draft_inputs_arguments norm;
		const struct kernel_launch *launch =
			launch_at(program, context_segment, at++);
		memcpy(&quantize, launch->argument, sizeof(quantize));
		expect(named(launch, KERNEL_ACTIVATION_QUANTIZE) &&
			       quantize.width == DS41F_DRAFT_FEATURES &&
			       quantize.values_offset ==
				       arrays[DS41F_ARRAY_DRAFT_TAPS] +
					       (uint64_t)first_row *
						       DS41F_DRAFT_TAP_ROW_BYTES &&
			       quantize.codes_offset == codes &&
			       quantize.exponents_offset == exponents &&
			       quantize.operands_offset == operands &&
			       launch->grid[1] == rows,
		       "tap quantization uses piece offsets and full 15,360 width");
		check_context_product(
			launch_at(program, context_segment, at++), codes,
			exponents, operands,
			plan->draft_globals[DS41F_TENSOR_DRAFT_MAIN_PROJECTION]
				.stored.byte_offset,
			main, 0, 0, DS41F_DRAFT_FEATURES, rows);
		launch = launch_at(program, context_segment, at++);
		memcpy(&norm, launch->argument, sizeof(norm));
		expect(named(launch, DS41F_KERNEL_HYPER_DRAFT_INPUTS) &&
			       norm.mode == DS41F_HYPER_ROW_NORM &&
			       norm.input_offset == main &&
			       norm.output_offset == main_x &&
			       norm.weight_offset ==
				       plan->draft_globals
					       [DS41F_TENSOR_DRAFT_MAIN_NORM]
						       .stored.byte_offset,
		       "main norm consumes the projection and its own norm weight");
		launch = launch_at(program, context_segment, at++);
		memcpy(&quantize, launch->argument, sizeof(quantize));
		expect(quantize.values_offset == main_x &&
			       quantize.width == DS41F_HIDDEN &&
			       quantize.codes_offset == codes &&
			       quantize.exponents_offset == exponents &&
			       quantize.operands_offset == operands,
		       "context norm quantizes into the draft arrays at hidden width");
		const uint64_t window_into =
			(uint64_t)first_row * DS41F_STATE_ROW_BYTES;
		check_context_product(
			launch_at(program, context_segment, at++), codes,
			exponents, operands,
			plan->layer_tensors[DS41F_DRAFT_FIRST_LAYER]
					   [DS41F_TENSOR_WINDOW]
						   .stored.byte_offset,
			arrays[DS41F_ARRAY_DRAFT_WINDOW_0] + window_into,
			plan->layer_tensors[DS41F_DRAFT_FIRST_LAYER + 1u]
					   [DS41F_TENSOR_WINDOW]
						   .stored.byte_offset,
			arrays[DS41F_ARRAY_DRAFT_WINDOW_1] + window_into,
			DS41F_HIDDEN, rows);
		check_context_product(
			launch_at(program, context_segment, at++), codes,
			exponents, operands,
			plan->layer_tensors[DS41F_WALK_LAYERS - 1u]
					   [DS41F_TENSOR_WINDOW]
						   .stored.byte_offset,
			arrays[DS41F_ARRAY_DRAFT_WINDOW_2] + window_into, 0, 0,
			DS41F_HIDDEN, rows);
	}
	for (uint32_t stage = 0; stage < DS41F_DRAFT_STAGES; stage++) {
		struct ds41f_attention_prepare_arguments window;
		const struct kernel_launch *const launch =
			launch_at(program, context_segment, at++);
		memcpy(&window, launch->argument, sizeof(window));
		expect(named(launch, DS41F_KERNEL_ATTENTION_WINDOW) &&
			       window.step_offset == arrays[DS41F_ARRAY_STEP] &&
			       window.window_input_offset ==
				       arrays[DS41F_ARRAY_DRAFT_WINDOW_0 +
					      stage] &&
			       window.ring_offset ==
				       card->ring_offset[DS41F_DRAFT_FIRST_LAYER +
							 stage] &&
			       launch->grid[0] == program->row_count,
		       "context windows use all step positions and the corresponding draft rings");
	}
}

static void check_draft(const struct ds41f_plan *plan,
			const struct execution_program *program,
			uint32_t arithmetic_class)
{
	const struct ds41f_card *const card = &plan->cards[RESULT_CARD];
	const uint64_t *const arrays = card->array_offset;
	const uint32_t first = program->draft_segment_first;
	expect(first + 1u == program->segment_count &&
		       program->segments[first].layer == SEGMENT_NO_LAYER &&
		       program->segments[first].card == RESULT_CARD &&
		       program->segments[first].pause == 0,
	       "draft is one tail segment on the result card without pause");
	for (uint32_t handoff = 0; handoff < program->hand_off_count;
	     handoff++) {
		expect(program->hand_offs[handoff].after_segment < first,
		       "no handoff follows any draft launch");
	}
	struct ds41f_verify_matches_arguments verify;
	struct ds41f_hyper_embed_arguments embed;
	memcpy(&verify, launch_at(program, first, 0)->argument, sizeof(verify));
	memcpy(&embed,
	       launch_at(program, first, DRAFT_PREFIX_LAUNCHES - 1u)->argument,
	       sizeof(embed));
	expect(named(launch_at(program, first, 0),
		     DS41F_KERNEL_VERIFY_MATCHES) &&
		       verify.step_offset == arrays[DS41F_ARRAY_STEP] &&
		       verify.result_offset == arrays[DS41F_ARRAY_RESULT] &&
		       verify.round_offset == arrays[DS41F_ARRAY_ROUND] &&
		       verify.draft_step_offset ==
			       arrays[DS41F_ARRAY_DRAFT_STEP] &&
		       verify.draft_views_offset ==
			       arrays[DS41F_ARRAY_DRAFT_VIEWS] &&
		       verify.row_count == program->row_count &&
		       verify.draft_positions == DS41F_DRAFT_BLOCK &&
		       verify.end_token_id == DS41F_END_TOKEN,
	       "verify connects target results to round and all draft step/view rows");
	expect(embed.step_offset == arrays[DS41F_ARRAY_DRAFT_STEP] &&
		       embed.embedding_offset ==
			       arrays[DS41F_ARRAY_DRAFT_EMBEDDING],
	       "draft embedding reads the card's local embedding copy and the verified anchor");
	uint32_t core_count = 0, router_count = 0, kept_count = 0;
	uint32_t site_count = 0, groups_count = 0, projection_count = 0,
		 join_count = 0;
	const struct segment_record *const segment = &program->segments[first];
	for (uint32_t index = DRAFT_PREFIX_LAUNCHES;
	     index < segment->launch_count - DRAFT_SUFFIX_LAUNCHES; index++) {
		const struct kernel_launch *const launch =
			launch_at(program, first, index);
		struct test_host_memory_backend_kernel kernel;
		const bool known = test_host_memory_backend_kernel_of(
			RESULT_CARD, launch->kernel, &kernel);
		expect(known, "draft launch has a prepared handle");
		if (!known) {
			continue;
		}
		const char *const name = kernel.function_name;
		if (strcmp(name, "site_front_8") == 0) {
			struct ds41f_site_front_arguments front;
			memcpy(&front, launch->argument, sizeof(front));
			const uint32_t stage =
				site_count / DRAFT_SITES_PER_STAGE;
			const bool is_ffn =
				site_count % DRAFT_SITES_PER_STAGE != 0;
			expect(stage < DS41F_DRAFT_STAGES,
			       "two fronts per draft stage");
			if (stage < DS41F_DRAFT_STAGES) {
				const struct ds41f_tensor *const weights =
					plan->layer_tensors
						[DS41F_DRAFT_FIRST_LAYER +
						 stage];
				expect(front.select.row_count ==
						       DS41F_DRAFT_BLOCK &&
					       front.scratch_offset ==
						       card->front_scratch_offset &&
					       front.streams_offset ==
						       arrays[DS41F_ARRAY_STREAMS] &&
					       front.mix_weights_offset ==
						       weights[is_ffn ?
								       DS41F_TENSOR_FFN_MIX :
								       DS41F_TENSOR_ATTENTION_MIX]
							       .stored
							       .byte_offset &&
					       front.codes_offset ==
						       arrays[DS41F_ARRAY_ROW_CODES] &&
					       front.select.jobs_offset == 0,
				       "draft site front uses stage weights and scratch with separate routing");
			}
			site_count++;
		}
		if (strncmp(name, DS41F_KERNEL_FFN_FRONT_STEM,
			    sizeof(DS41F_KERNEL_FFN_FRONT_STEM) - 1u) == 0 ||
		    strncmp(name, KERNEL_EXPERT_GATE_UP_QUANTIZE_STEM,
			    sizeof(KERNEL_EXPERT_GATE_UP_QUANTIZE_STEM) - 1u) ==
			    0) {
			expect(false,
			       "draft native arithmetic never takes target FFN front or emulated producer");
		}
		if (strncmp(name, DS41F_KERNEL_ATTENTION_GROUPS_STEM,
			    sizeof(DS41F_KERNEL_ATTENTION_GROUPS_STEM) - 1u) ==
		    0) {
			expect(arithmetic_class != ARITHMETIC_CLASS_SM_80 &&
				       module_is(
					       launch,
					       DS41F_MODULE_ATTENTION_OUTPUT_NATIVE),
			       "draft groups fusion uses native PRO arithmetic alone");
			groups_count++;
		}
		if (strncmp(name, DS41F_KERNEL_ATTENTION_PROJECTION_STEM,
			    sizeof(DS41F_KERNEL_ATTENTION_PROJECTION_STEM) -
				    1u) == 0) {
			struct ds41f_attention_projection_arguments projection;
			memcpy(&projection, launch->argument,
			       sizeof(projection));
			expect(projection.row_count == DS41F_DRAFT_BLOCK &&
				       projection.streams_offset ==
					       arrays[DS41F_ARRAY_STREAMS] &&
				       module_is(
					       launch,
					       arithmetic_class ==
							       ARITHMETIC_CLASS_SM_80 ?
						       DS41F_MODULE_ATTENTION_OUTPUT :
						       DS41F_MODULE_ATTENTION_OUTPUT_NATIVE),
			       "draft projection fusion posts its rows in native arithmetic");
			projection_count++;
		}
		if (strncmp(name, DS41F_KERNEL_EXPERT_SHARED_JOIN_STEM,
			    sizeof(DS41F_KERNEL_EXPERT_SHARED_JOIN_STEM) -
				    1u) == 0) {
			struct ds41f_expert_shared_join_arguments join;
			memcpy(&join, launch->argument, sizeof(join));
			expect(join.row_count == DS41F_DRAFT_BLOCK &&
				       join.pairs_per_row ==
					       DS41F_DRAFT_EXPERTS_PER_ROW &&
				       join.row_sums_offset ==
					       arrays[DS41F_ARRAY_ROW_SUMS] &&
				       module_is(
					       launch,
					       arithmetic_class ==
							       ARITHMETIC_CLASS_SM_80 ?
						       DS41F_MODULE_SHARED_JOIN :
						       DS41F_MODULE_SHARED_JOIN_NATIVE),
			       "draft shared join keeps three-slot sums available to capture and uses native down");
			join_count++;
		}
		if (named(launch, DS41F_KERNEL_ATTENTION_CORE_BLOCK)) {
			struct ds41f_attention_core_arguments_record core;
			memcpy(&core, launch->argument, sizeof(core));
			expect(core_count < DS41F_DRAFT_STAGES &&
				       core.step_offset ==
					       arrays[DS41F_ARRAY_DRAFT_STEP] &&
				       core.pool_ratio == 0 &&
				       core.ring_offset ==
					       card->ring_offset
						       [DS41F_DRAFT_FIRST_LAYER +
							core_count] &&
				       module_is(
					       launch,
					       arithmetic_class ==
							       ARITHMETIC_CLASS_SM_80 ?
						       DS41F_MODULE_ATTENTION_CORE :
						       DS41F_MODULE_ATTENTION_CORE_NATIVE),
			       "draft core uses whole block windows, its own ring and native module");
			core_count++;
		}
		if (named(launch, DS41F_KERNEL_ROUTER_SELECT_DRAFT)) {
			struct ds41f_router_select_arguments router;
			memcpy(&router, launch->argument, sizeof(router));
			expect(router_count < DS41F_DRAFT_STAGES &&
				       router.step_offset ==
					       arrays[DS41F_ARRAY_DRAFT_STEP] &&
				       router.expert_offsets_offset ==
					       card->expert_table_offset
						       [DS41F_DRAFT_FIRST_LAYER +
							router_count] &&
				       router.reference_order == 0 &&
				       router.row_count == DS41F_DRAFT_BLOCK,
			       "draft routes 128 experts and three picks in fixed order");
			router_count++;
		}
		if (module_is(launch, KERNEL_FILE_TRUNK_LINEAR) &&
		    arithmetic_class != ARITHMETIC_CLASS_SM_80) {
			expect(false,
			       "the draft must not use emulated trunk products");
		}
	}
	expect(site_count == DRAFT_SITES_PER_STAGE * DS41F_DRAFT_STAGES &&
		       groups_count ==
			       (arithmetic_class == ARITHMETIC_CLASS_SM_80 ?
					0u :
					DS41F_DRAFT_STAGES) &&
		       projection_count == DS41F_DRAFT_STAGES &&
		       join_count == DS41F_DRAFT_STAGES,
	       "every draft stage takes every applicable fusion");
	const uint32_t head = segment->launch_count - DRAFT_SUFFIX_LAUNCHES;
	struct ds41f_hyper_finish_arguments final;
	const struct kernel_launch *launch = launch_at(program, first, head);
	memcpy(&final, launch->argument, sizeof(final));
	kept_count += named(launch, DS41F_KERNEL_HYPER_FINAL_KEPT) ? 1u : 0;
	expect(final.comb_offset == arrays[DS41F_ARRAY_DRAFT_COLLAPSE] &&
		       final.weight_offset ==
			       plan->draft_globals[DS41F_TENSOR_DRAFT_NORM]
				       .stored.byte_offset,
	       "draft final keeps the pre-norm collapse and uses mtp.2.norm");
	expect(core_count == DS41F_DRAFT_STAGES &&
		       router_count == DS41F_DRAFT_STAGES && kept_count == 1u,
	       "each draft stage has block attention and 128/3 routing, with one kept final");
	uint32_t at = head + DRAFT_HEAD_LAUNCHES;
	for (uint32_t position = 0; position < DS41F_DRAFT_BLOCK; position++) {
		/* As for confidence below, keep GCC's 64-byte move off ASan's fake stack. */
		static struct ds41f_draft_markov_bias_arguments markov;
		struct sampler_arguments sampler;
		launch = launch_at(program, first, at++);
		memcpy(&markov, launch->argument, sizeof(markov));
		expect(named(launch, DS41F_KERNEL_DRAFT_MARKOV_BIAS) &&
			       markov.position == position &&
			       markov.draft_step_offset ==
				       arrays[DS41F_ARRAY_DRAFT_STEP] &&
			       markov.results_offset ==
				       arrays[DS41F_ARRAY_DRAFT_RESULTS] &&
			       markov.logits_offset ==
				       arrays[DS41F_ARRAY_DRAFT_LOGITS] +
					       (uint64_t)position *
						       DS41F_LOGITS_ROW_BYTES &&
			       markov.markov_offset ==
				       arrays[DS41F_ARRAY_DRAFT_MARKOV] +
					       (uint64_t)position *
						       DS41F_DRAFT_MARKOV_ROW_BYTES,
		       "Markov bias reads preceding result before each coupled sample");
		launch = launch_at(program, first, at++);
		memcpy(&sampler, launch->argument, sizeof(sampler));
		expect(named(launch, KERNEL_SAMPLER) &&
			       sampler.session_offset ==
				       arrays[DS41F_ARRAY_SESSIONS] &&
			       launch->grid[1] == 1u &&
			       sampler.step_offset ==
				       arrays[DS41F_ARRAY_DRAFT_VIEWS] +
					       (uint64_t)position *
						       STEP_DRAFT_VIEW_BYTES &&
			       sampler.result_offset ==
				       arrays[DS41F_ARRAY_DRAFT_RESULTS] +
					       (uint64_t)position *
						       STEP_DRAFT_RESULT_BYTES &&
			       sampler.logits_offset == markov.logits_offset,
		       "sampler reads its one-row view and biased logits and writes its own result");
	}
	/* static: GCC stores this 64-byte record with an aligned AVX-512 move, and ASan's fake stack
	 * (detect_stack_use_after_return) gives a local only 32-byte alignment */
	static struct ds41f_draft_confidence_arguments confidence;
	launch = launch_at(program, first, at);
	memcpy(&confidence, launch->argument, sizeof(confidence));
	expect(named(launch, DS41F_KERNEL_DRAFT_CONFIDENCE) &&
		       at + 1u == segment->launch_count &&
		       confidence.collapse_offset ==
			       arrays[DS41F_ARRAY_DRAFT_COLLAPSE] &&
		       confidence.markov_offset ==
			       arrays[DS41F_ARRAY_DRAFT_MARKOV] &&
		       confidence.results_offset ==
			       arrays[DS41F_ARRAY_DRAFT_RESULTS] &&
		       confidence.round_offset == arrays[DS41F_ARRAY_ROUND],
	       "confidence completes proposals and scores in the same downloaded round");
}

/* Whether two launches run the same kernel over the same grid with the same argument bytes */
static bool launches_match(const struct kernel_launch *own,
			   const struct kernel_launch *other)
{
	struct test_host_memory_backend_kernel kernels[PAIR_SESSIONS];
	return test_host_memory_backend_kernel_of(RESULT_CARD, own->kernel,
						  &kernels[0]) &&
	       test_host_memory_backend_kernel_of(RESULT_CARD, other->kernel,
						  &kernels[1]) &&
	       strcmp(kernels[0].function_name, kernels[1].function_name) ==
		       0 &&
	       memcmp(own->grid, other->grid, sizeof(own->grid)) == 0 &&
	       own->argument_byte_count == other->argument_byte_count &&
	       memcmp(own->argument, other->argument,
		      own->argument_byte_count) == 0;
}

/* Whether offset lies in one of those arrays of the result card, or in what a session's draft keeps by its slot or
 * finds loaded: what two drafts of one step may share. */
static bool drafts_share(const struct ds41f_plan *plan, uint64_t offset)
{
	static const uint32_t shared[] = {
		DS41F_ARRAY_FREQUENCIES,     DS41F_ARRAY_STEP,
		DS41F_ARRAY_RESULT,	     DS41F_ARRAY_ROUND,
		DS41F_ARRAY_SESSIONS,	     DS41F_ARRAY_DRAFT_CODES,
		DS41F_ARRAY_DRAFT_EMBEDDING,
	};
	const struct ds41f_card *const card = &plan->cards[RESULT_CARD];
	bool is_shared = offset == card->front_scratch_offset ||
			 offset == card->producer_arrivals_offset;
	for (uint32_t index = 0; index < COUNT_OF(shared); index++) {
		const uint64_t first = card->array_offset[shared[index]];
		uint64_t end = card->arena_byte_count;
		for (uint32_t array = 0; array < DS41F_ARRAY_COUNT; array++)
			if (card->array_offset[array] > first &&
			    card->array_offset[array] < end)
				end = card->array_offset[array];
		is_shared = is_shared || (first != PROGRAM_NOWHERE &&
					  offset >= first && offset < end);
	}
	for (uint32_t layer = DS41F_DRAFT_FIRST_LAYER;
	     layer < DS41F_WALK_LAYERS; layer++)
		is_shared = is_shared || offset == card->ring_offset[layer] ||
			    offset == card->expert_table_offset[layer];
	return is_shared;
}

/* Whether second is first's launch over the second draft's own arrays: the same kernel, grid and sizes, and every
 * place of the card's state either one both drafts may share or in the areas the plan keeps for the second. */
static bool launch_is_apart(const struct ds41f_plan *plan,
			    const struct kernel_launch *first,
			    const struct kernel_launch *second)
{
	const struct ds41f_card *const card = &plan->cards[RESULT_CARD];
	const uint64_t weights =
			       card->array_offset[DS41F_ARRAY_SAMPLER_WEIGHTS],
		       drafts = card->pair_draft_offset;
	bool is_apart =
		first->kernel == second->kernel &&
		memcmp(first->grid, second->grid, sizeof(first->grid)) == 0 &&
		first->argument_byte_count == second->argument_byte_count;
	for (uint32_t at = 0;
	     is_apart && at + sizeof(uint64_t) <= first->argument_byte_count;
	     at += (uint32_t)sizeof(uint64_t)) {
		uint64_t own = 0, other = 0;
		memcpy(&own, first->argument + at, sizeof(own));
		memcpy(&other, second->argument + at, sizeof(other));
		const bool is_place = own >= card->state_offset &&
				      own < card->arena_byte_count &&
				      own % sizeof(uint64_t) == 0;
		const bool is_seconds =
			(other >= weights + DS41F_ARRAY_ALIGNMENT_BYTES &&
			 other < weights + (uint64_t)LINEAR_MAXIMUM_ROWS *
						   DS41F_LOGITS_ROW_BYTES) ||
			(other >= drafts &&
			 other < drafts +
					 ds41f_pair_offset(plan->pair_max_users,
							   DS41F_DRAFT_BLOCK));
		is_apart = !is_place || drafts_share(plan, own) ? own == other :
								  is_seconds;
	}
	return is_apart;
}

/* The tail of a pair whose second draft has arrays of its own: the ordinary draft's launches, each twice, side by side
 * and apart, and one launch for the two products of the coded head. */
static void check_beside(const struct ds41f_plan *plan,
			 const struct execution_program *single,
			 const struct execution_program *pair)
{
	const uint32_t tail = single->draft_segment_first,
		       count = single->segments[tail].launch_count;
	uint32_t index = 0, products = 0, moved = 0;
	bool are_apart = pair->segments[tail].launch_count ==
			 pair->draft_sessions * (count - 1u) + 1u;
	for (uint32_t place = 0; place < count && are_apart; place++) {
		const struct kernel_launch *const first =
			launch_at(pair, tail, index);
		struct test_host_memory_backend_kernel kernel;
		are_apart = test_host_memory_backend_kernel_of(
			RESULT_CARD, first->kernel, &kernel);
		if (are_apart && strcmp(kernel.function_name,
					DS41F_KERNEL_DRAFT_CODES_PAIR) == 0) {
			struct ds41f_draft_codes_pair_arguments both;
			/* static, as in check_draft */
			static struct kernel_launch own[DS41F_DRAFT_GROUP];
			memcpy(&both, first->argument, sizeof(both));
			are_apart = both.count == pair->draft_sessions;
			for (uint32_t draft = 0; draft < pair->draft_sessions;
			     draft++) {
				own[draft] = *launch_at(single, tail, place);
				const struct ds41f_draft_codes_product_arguments
					p = { both.codes_offset,
					      both.steps_offset,
					      both.drafts[draft].hidden_offset,
					      both.drafts[draft]
						      .draft_step_offset,
					      both.drafts[draft].logits_offset,
					      both.drafts[draft].scratch_offset,
					      both.vocabulary_size,
					      both.inputs,
					      both.drafts[draft].row_count,
					      0 };
				memcpy(own[draft].argument, &p, sizeof(p));
			}
			are_apart =
				are_apart &&
				launches_match(&own[0],
					       launch_at(single, tail, place));
			for (uint32_t i = 1; i < pair->draft_sessions; i++)
				for (uint32_t j = 0; j < i; j++)
					are_apart =
						are_apart &&
						launch_is_apart(plan, &own[0],
								&own[i]) &&
						both.drafts[i].hidden_offset !=
							both.drafts[j]
								.hidden_offset &&
						both.drafts[i].draft_step_offset !=
							both.drafts[j]
								.draft_step_offset &&
						both.drafts[i].logits_offset !=
							both.drafts[j]
								.logits_offset &&
						both.drafts[i].scratch_offset !=
							both.drafts[j]
								.scratch_offset;
			products++;
			index++;
			continue;
		}
		/* static, as in check_draft; the verifiers' numbers apart, the second's launch is the first's */
		static struct kernel_launch second;
		for (uint32_t j = 1; j < pair->draft_sessions; j++) {
			second = first[j];
			if (place == 0) {
				static struct ds41f_verify_matches_arguments
					verify;
				memcpy(&verify, second.argument,
				       sizeof(verify));
				are_apart = are_apart && verify.verifier == j;
				verify.verifier = 0;
				memcpy(second.argument, &verify,
				       sizeof(verify));
			}
			/* the planted fault: the first draft's arrays for both */
			are_apart =
				are_apart &&
				launch_is_apart(plan, first, &second) &&
				launch_is_apart(plan, first, first) ==
					launches_match(first, &second) &&
				(place == 0 || place + 1u == count ||
				 launches_match(first, launch_at(single, tail,
								 place)));
			moved += launches_match(first, &second) ? 0u : 1u;
		}
		index += pair->draft_sessions;
		if (!are_apart)
			(void)printf("launch %" PRIu32 " of the draft, %s\n",
				     place, kernel.function_name);
	}
	expect(are_apart && products == 1u && moved != 0,
	       "two drafts side by side share nothing they write");
}

/* The program of two drafting sessions beside the ordinary one of its rows: the same launches up to the draft, the same
 * segments and hand-offs, and in the tail the ordinary draft twice, but that each writes its round into the table and
 * the second takes the step's second DRAFTS row. */
static void check_pair(const struct ds41f_plan *plan,
		       const struct execution_program *single,
		       const struct execution_program *pair)
{
	const uint32_t tail = single->draft_segment_first;
	const uint64_t *const arrays = plan->cards[RESULT_CARD].array_offset;
	expect(pair->kind == PROGRAM_THIN &&
		       pair->row_count == single->row_count &&
		       pair->draft_sessions >= PAIR_SESSIONS &&
		       single->draft_sessions == 1u &&
		       pair->segment_count == single->segment_count &&
		       pair->draft_segment_first == tail &&
		       pair->front_segment_count ==
			       single->front_segment_count &&
		       pair->hand_off_count == single->hand_off_count &&
		       memcmp(pair->hand_offs, single->hand_offs,
			      single->hand_off_count *
				      sizeof(*single->hand_offs)) == 0,
	       "a pair's program has the ordinary one's segments and hand-offs");
	expect(pair->cards[RESULT_CARD].round_offset ==
			       single->cards[RESULT_CARD].round_offset &&
		       plan->round_slots == pair->limits.session_capacity &&
		       arrays[DS41F_ARRAY_SESSIONS] -
				       arrays[DS41F_ARRAY_ROUND] >=
			       (uint64_t)pair->limits.session_capacity *
				       STEP_ROUND_BYTES,
	       "the result card keeps a round a session slot");
	bool same = pair->segment_count == single->segment_count;
	for (uint32_t segment = 0; same && segment < tail; segment++) {
		const struct segment_record
			*const own = &pair->segments[segment],
			       *const other = &single->segments[segment];
		same = own->card == other->card && own->layer == other->layer &&
		       own->first_launch == other->first_launch &&
		       own->launch_count == other->launch_count;
		for (uint32_t index = 0; same && index < own->launch_count;
		     index++)
			same = launches_match(launch_at(pair, segment, index),
					      launch_at(single, segment,
							index));
	}
	expect(same,
	       "a pair's step runs the ordinary launches up to its draft");
	const bool beside = plan->draft_codes != 0 &&
			    plan->limits.row_capacity >= LINEAR_MAXIMUM_ROWS;
	expect((plan->cards[RESULT_CARD].pair_draft_offset !=
		PROGRAM_NOWHERE) == beside,
	       "without the coded head or a whole step's rows one draft runs behind the other");
	if (beside) {
		check_beside(plan, single, pair);
		return;
	}
	const uint32_t count = single->segments[tail].launch_count;
	const bool twice = same && pair->segments[tail].launch_count ==
					   pair->draft_sessions * count;
	expect(twice, "a pair's tail is two drafts in one segment");
	for (uint32_t index = 0; twice && index < pair->draft_sessions * count;
	     index++) {
		/* static, as in check_draft: a 64-byte move to a local that ASan aligns to 32 */
		static struct kernel_launch own;
		own = *launch_at(pair, tail, index);
		const uint32_t place = index % count;
		if (place == 0) {
			static struct ds41f_verify_matches_arguments verify;
			memcpy(&verify, own.argument, sizeof(verify));
			expect(verify.verifier == index / count &&
				       verify.flags ==
					       DS41F_DRAFT_ROUND_TABLE &&
				       verify.round_capacity ==
					       pair->limits.session_capacity,
			       "each verify takes its own DRAFTS row and the table of rounds");
			verify.verifier = verify.flags = verify.round_capacity =
				0;
			memcpy(own.argument, &verify, sizeof(verify));
		} else if (place + 1u == count) {
			static struct ds41f_draft_confidence_arguments
				confidence;
			memcpy(&confidence, own.argument, sizeof(confidence));
			expect(confidence.flags == DS41F_DRAFT_ROUND_TABLE,
			       "each confidence writes into its session's round");
			confidence.flags = 0;
			memcpy(own.argument, &confidence, sizeof(confidence));
		}
		expect(launches_match(&own, launch_at(single, tail, place)),
		       "each draft of a pair runs the ordinary draft's launches");
	}
}

/* The launch of the pair's draft with one expert a row (pair_draft_top1) beside the one with three: another selector,
 * a third of the jobs, a third of the pairs a row joined, else the same shape. joins and selectors count theirs. */
static bool launch_of_one_expert(const struct kernel_launch *three,
				 const struct kernel_launch *one,
				 uint32_t *selectors, uint32_t *joins)
{
	struct test_host_memory_backend_kernel kernel;
	struct ds41f_expert_shared_join_arguments join;
	if (named(three, DS41F_KERNEL_ROUTER_SELECT_DRAFT)) {
		(*selectors)++;
		return named(one, DS41F_KERNEL_ROUTER_SELECT_DRAFT_ONE);
	}
	if (three->grid[1] == DS41F_DRAFT_BLOCK * DS41F_DRAFT_EXPERTS_PER_ROW)
		return one->grid[1] == DS41F_DRAFT_BLOCK;
	if (!test_host_memory_backend_kernel_of(RESULT_CARD, one->kernel,
						&kernel))
		return false;
	if (strncmp(kernel.function_name, DS41F_KERNEL_EXPERT_SHARED_JOIN_STEM,
		    sizeof(DS41F_KERNEL_EXPERT_SHARED_JOIN_STEM) - 1u) != 0)
		return true;
	(*joins)++;
	memcpy(&join, one->argument, sizeof(join));
	return join.pairs_per_row == 1u;
}

/* pair_draft_top1: the target's launches stay, the draft's take one expert a row, one selector an owner and layer */
static void check_one_expert(const struct model_program_operations *model,
			     const struct ds41f_plan *plan,
			     struct device_card *const *cards,
			     const struct card_description_record *descriptions,
			     uint32_t row_count,
			     const struct execution_program *pair,
			     uint32_t owners)
{
	struct ds41f_plan *const trial = malloc(sizeof(*trial));
	struct execution_program *one = NULL;
	/* static, as in check_draft */
	static struct pair_step_choice choice;
	uint32_t selectors = 0, joins = 0;
	if (trial == NULL) {
		expect(false, "room for the plan of one expert");
		return;
	}
	*trial = *plan;
	trial->pair_draft_top1 = 1u;
	choice = (struct pair_step_choice){ .sessions = owners };
	ds41f_pair_users_from = PAIR_USERS_FROM;
	const result_status status = model->pair_program_prepare(
		(const void *)trial, &test_host_memory_backend, cards,
		descriptions, row_count, &one, &choice);
	ds41f_pair_users_from = 0;
	bool same = status == STATUS_OK && one != NULL &&
		    one->segment_count == pair->segment_count &&
		    one->draft_segment_first == pair->draft_segment_first;
	for (uint32_t segment = 0; same && segment < pair->segment_count;
	     segment++) {
		const uint32_t count = pair->segments[segment].launch_count;
		same = count == one->segments[segment].launch_count;
		for (uint32_t at = 0; same && at < count; at++) {
			const struct kernel_launch *const
				three = launch_at(pair, segment, at),
				*const other = launch_at(one, segment, at);
			same = segment < pair->draft_segment_first ?
				       launches_match(three, other) :
				       launch_of_one_expert(three, other,
							    &selectors, &joins);
		}
	}
	expect(same && joins == selectors &&
		       selectors == owners * DS41F_DRAFT_STAGES,
	       "one expert a row changes the draft's launches alone, one selector an owner and layer");
	model->program_destroy(one);
	free(trial);
}

/* The programs of two slabs, for three and four sessions: each fits a driver beside the usual one's, has a view a slab,
 * and its verification reads both result areas; a constrained answer's logits are the usual one's. */
static void check_slabs(const struct model_program_operations *model,
			const struct ds41f_plan *plan,
			struct device_card *const *cards,
			const struct card_description_record *descriptions,
			const struct execution_program *single)
{
	struct execution_program *made[SHARED_STEP_MOST_USERS + 1u] = { NULL };
	const struct execution_program *list[SHARED_STEP_MOST_USERS] = {
		single
	};
	uint32_t count = 1;
	struct engram_record *engram = NULL;
	unsigned char *data = NULL;
	expect(test_engram_pack_open(&data, &engram) == STATUS_OK,
	       "test table metadata");
	for (uint32_t users = SHARED_SLABS_LEAST_USERS;
	     users <= SHARED_STEP_MOST_USERS; users++) {
		static struct pair_step_choice choice;
		choice = (struct pair_step_choice){ .sessions = users };
		expect(model->pair_program_prepare(
			       (const void *)plan, &test_host_memory_backend,
			       cards, descriptions, SHARED_SLABS_ROWS,
			       &made[users], &choice) == STATUS_OK &&
			       made[users] != NULL &&
			       choice.target_rows == ds41f_pair_target_rows,
		       "a program of two slabs");
		const struct execution_program *const program = made[users];
		if (program == NULL)
			continue;
		bool is_unsupported = false;
		const char *const problem = step_program_problem(
			program, single, cards, engram, &is_unsupported);
		expect(problem == NULL,
		       problem == NULL ? "it fits a driver" : problem);
		static struct ds41f_verify_matches_arguments verify;
		memcpy(&verify,
		       launch_at(program, program->draft_segment_first, 0)
			       ->argument,
		       sizeof(verify));
		expect(program->draft_sessions == users &&
			       program->cards[RESULT_CARD].view_count ==
				       SHARED_SLABS_ROWS /
					       LINEAR_MAXIMUM_ROWS &&
			       (verify.flags & DS41F_DRAFT_SLAB_RESULTS) != 0 &&
			       verify.row_count == SHARED_SLABS_ROWS,
		       "a view a slab, and the verification reads both areas");
		list[count++] = program;
	}
	struct row_logits_parts parts = { .part_count = 0 };
	expect(row_logits_parts_choose(list, count, DS41F_VOCABULARY_VALUE,
				       &parts) == STATUS_OK &&
		       parts.row_count == single->row_count,
	       "a row's logits are looked for where the usual step leaves them");
	struct step_driver *driver = NULL;
	expect(step_driver_create(&test_host_memory_backend, cards, list, count,
				  engram, &test_step_model_numbers,
				  CARD_WAIT_NANOSECONDS, &driver) == STATUS_OK,
	       "both on one driver");
	for (uint32_t users = 0; users <= SHARED_STEP_MOST_USERS; users++)
		expect(step_takes_slabs(driver, users) ==
			       (driver != NULL &&
				users >= SHARED_SLABS_LEAST_USERS),
		       "the driver names its users");
	step_driver_destroy(driver);
	for (uint32_t users = 0; users <= SHARED_STEP_MOST_USERS; users++)
		model->program_destroy(made[users]);
	engram_close(engram);
	free(data);
}

/* The program of two drafting sessions beside that thin one of the plan, or none without a round a slot */
static void check_pair_of(const struct model_program_operations *model,
			  const struct ds41f_plan *plan,
			  struct device_card *const *cards,
			  const struct card_description_record *descriptions,
			  const struct execution_program *single,
			  bool with_pair)
{
	struct execution_program *pair = NULL;
	for (uint32_t n = PAIR_SESSIONS; n <= DS41F_DRAFT_GROUP; n++) {
		if (PAIR_SESSIONS * n > single->row_count)
			continue;
		/* static, as in check_draft: a 64-byte move to a local that ASan aligns to 32 */
		static struct pair_step_choice choice;
		choice = (struct pair_step_choice){ .sessions = n };
		ds41f_pair_users_from = PAIR_USERS_FROM;
		ds41f_lane_pair_users_from = LANE_PAIR_USERS_FROM;
		ds41f_lane_pair_steps = LANE_PAIR_STEPS;
		const result_status status = model->pair_program_prepare(
			(const void *)plan, &test_host_memory_backend, cards,
			descriptions, single->row_count, &pair, &choice);
		ds41f_pair_users_from = ds41f_lane_pair_users_from =
			ds41f_lane_pair_steps = 0;
		expect(status == STATUS_OK && (pair != NULL) == with_pair &&
			       (!with_pair || pair->draft_sessions == n) &&
			       choice.users_from == PAIR_USERS_FROM &&
			       choice.lane_users_from == LANE_PAIR_USERS_FROM &&
			       choice.lane_steps == LANE_PAIR_STEPS,
		       "a plan with a round a slot alone has a pair's program");
		if (pair != NULL) {
			check_pair(plan, single, pair);
			check_one_expert(model, plan, cards, descriptions,
					 single->row_count, pair, n);
		}
		model->program_destroy(pair);
	}
	if (single->row_count == LINEAR_MAXIMUM_ROWS &&
	    plan->pair_target_rows > LINEAR_MAXIMUM_ROWS)
		check_slabs(model, plan, cards, descriptions, single);
}

/* The decode lane's: the same over areas of its own, behind the card's. */
static void check_lane_pair(const struct model_program_operations *model,
			    const struct ds41f_plan *plan,
			    struct device_card *const *cards,
			    const struct card_description_record *descriptions)
{
	struct ds41f_plan *lane = NULL;
	struct execution_program *single = NULL;
	const struct ds41f_card *const card = &plan->cards[RESULT_CARD];
	const bool is_made = ds41f_plan_lane_create(plan, &lane) == STATUS_OK &&
			     model->program_prepare((const void *)lane,
						    &test_host_memory_backend,
						    cards, descriptions,
						    PROGRAM_THIN,
						    LINEAR_MAXIMUM_ROWS,
						    &single) == STATUS_OK;
	expect(is_made, "the lane's plan and thin program");
	if (is_made) {
		const struct ds41f_card *const own = &lane->cards[RESULT_CARD];
		expect(own->array_offset[DS41F_ARRAY_ROUND] >=
				       card->lane_offset &&
			       (own->pair_draft_offset == PROGRAM_NOWHERE) ==
				       (plan->draft_codes == 0) &&
			       own->pair_draft_offset >= card->lane_offset,
		       "its rounds and second draft have places of the lane");
		check_pair_of(model, lane, cards, descriptions, single, true);
	}
	model->program_destroy(single);
	ds41f_plan_destroy(lane);
}

/* A plan too small to lend a second draft its working rows, said to have a place for it all the same, the lane's, which
 * nothing else of the plan uses: the working rows would lie in the draft's embedding, so no program is made. */
static void
check_pair_refused(const struct model_program_operations *model,
		   struct ds41f_plan *plan, struct device_card *const *cards,
		   const struct card_description_record *descriptions)
{
	struct ds41f_card *const card = &plan->cards[RESULT_CARD];
	const uint64_t kept = card->pair_draft_offset;
	struct ds41f_plan *lane = NULL;
	struct execution_program *pair = NULL;
	struct pair_step_choice choice = { 0 };
	const bool is_made = ds41f_plan_lane_create(plan, &lane) == STATUS_OK;
	expect(is_made && lane->cards[RESULT_CARD].pair_draft_offset !=
				  PROGRAM_NOWHERE,
	       "the small plan's lane has a place for a second draft");
	if (is_made) {
		card->pair_draft_offset =
			lane->cards[RESULT_CARD].pair_draft_offset;
		expect(model->pair_program_prepare(
			       (const void *)plan, &test_host_memory_backend,
			       cards, descriptions, SMALL_ROWS, &pair,
			       &choice) == STATUS_INVALID_ARGUMENT &&
			       pair == NULL,
		       "working rows past the sampler's weights are refused");
		card->pair_draft_offset = kept;
	}
	model->program_destroy(pair);
	ds41f_plan_destroy(lane);
}

static bool is_fitq2; /* run_case's pack: a FITQ 2.0 folder's experts */
static void run_case(const struct model_program_operations *model,
		     const struct pack_record *pack, uint32_t arithmetic_class,
		     enum linear_order_code order, uint32_t capacity,
		     bool with_pair, bool by_codes)
{
	static uint32_t placement[DS41F_TEST_MODEL_V41_DRAFT_UNIT_COUNT];
	struct load_layout *layout = NULL;
	struct ds41f_plan *plan = NULL;
	struct device_card *cards[CARDS] = { NULL };
	struct card_description_record descriptions[CARDS];
	struct program_limits limits = {
		CONTEXT,
		capacity,
		by_codes ? STEP_BATCH_MOST_SLOTS + SESSIONS : SESSIONS,
		STATE_WIDTH_16,
		LINEAR_PROFILE_PRECISION,
		order,
		CMP_ORDER_REFERENCE,
		DS41F_DRAFT_BLOCK,
		{ { 0, 0 } }
	};
	if (is_fitq2)
		DS41F_PP_EXL3_TC(limits) = 1u + EXL3_TC_FORM_F16;
	ds41f_test_model_v41_five_cards(placement, 0, 0);
	ds41f_test_model_v41_draft_place(placement, RESULT_CARD);
	result_status status = load_layout_create(
		pack, placement, COUNT_OF(placement), CARDS, &layout);
	/* a round a slot by either queue's knob */
	ds41f_pair_target_rows = with_pair && capacity == CAPACITY && by_codes ?
					 SHARED_SLABS_ROWS :
					 LINEAR_MAXIMUM_ROWS;
	ds41f_pair_max_users = DS41F_DRAFT_GROUP;
	ds41f_pair_users_from = with_pair && !by_codes ? PAIR_USERS_FROM : 0u;
	ds41f_lane_pair_users_from =
		with_pair && by_codes ? LANE_PAIR_USERS_FROM : 0u;
	ds41f_draft_quantized_head = by_codes ? 1u : 0u;
	ds41f_decode_lane = with_pair ? 1u : 0u;
	status = status == STATUS_OK ?
			 ds41f_plan_create(pack, layout, &limits, &plan) :
			 status;
	ds41f_draft_quantized_head = ds41f_pair_users_from =
		ds41f_lane_pair_users_from = ds41f_decode_lane = 0;
	expect(status == STATUS_OK, "draft plan admitted");
	for (uint32_t layer = 0;
	     is_fitq2 && plan != NULL && layer < DS41F_LAYERS; layer++)
		plan->fitq2_step_floor[layer] = STEP_FLOOR;
	test_host_memory_backend_reset(CARDS, HOST_BYTES);
	for (uint32_t card = 0; card < CARDS; card++) {
		test_host_memory_backend_set_arithmetic_class(
			card,
			card == RESULT_CARD ?
				arithmetic_class == ARITHMETIC_CLASS_SM_80 ?
				ARITHMETIC_CLASS_SM_80 :
				ARITHMETIC_CLASS_SM_120 :
				ARITHMETIC_CLASS_SM_80);
		expect(test_host_memory_backend.card_describe(
			       card, &descriptions[card]) == STATUS_OK &&
			       test_host_memory_backend.card_open(
				       card, HOST_BYTES, &cards[card]) ==
				       STATUS_OK,
		       "table-only card opened");
	}
	/* The backend's class names the physical architecture; the model description selects native arithmetic. */
	descriptions[RESULT_CARD].arithmetic_class = arithmetic_class;
	const struct {
		uint32_t kind, rows;
	} cases[] = { { PROGRAM_THIN, 1u },
		      { PROGRAM_THIN, capacity < LINEAR_MAXIMUM_ROWS ?
					      SMALL_ROWS :
					      LINEAR_MAXIMUM_ROWS },
		      { PROGRAM_FULL, WIDE_ROWS },
		      { PROGRAM_FULL, FULL_ROWS },
		      { PROGRAM_WIDE, WIDE_ROWS } };
	for (uint32_t index = 0; plan != NULL && index < COUNT_OF(cases);
	     index++) {
		struct execution_program *program = NULL;
		if (cases[index].rows > capacity)
			continue;
		status = model->program_prepare(
			(const void *)plan, &test_host_memory_backend, cards,
			descriptions, (enum program_kind)cases[index].kind,
			cases[index].rows, &program);
		expect(status == STATUS_OK && program != NULL,
		       "draft-enabled program prepared");
		if (program == NULL) {
			continue;
		}
		if (program->kind != PROGRAM_WIDE) {
			check_taps(plan, program);
			const uint32_t context_segment =
				program->kind == PROGRAM_FULL ?
					program->segment_count - 1u :
					program->draft_segment_first -
						CONTEXT_TO_DRAFT_SEGMENTS;
			check_context(plan, program, context_segment);
		}
		if (program->kind == PROGRAM_THIN) {
			if (!by_codes)
				check_draft(plan, program, arithmetic_class);
			expect(program->cards[RESULT_CARD].round_offset ==
				       plan->cards[RESULT_CARD]
					       .array_offset[DS41F_ARRAY_ROUND],
			       "thin round is on the result card");
			check_pair_of(model, plan, cards, descriptions, program,
				      with_pair);
		} else {
			expect(program->draft_segment_first ==
					       program->segment_count &&
				       program->cards[RESULT_CARD].round_offset ==
					       PROGRAM_NOWHERE,
			       "chunk programs have no conditional draft tail or round");
		}
		for (uint32_t card = 0; card < CARDS; card++) {
			struct test_host_memory_backend_kernel kernel;
			uint32_t count = 0;
			while (count < BACKEND_MAXIMUM_KERNELS &&
			       test_host_memory_backend_kernel_of(card, count,
								  &kernel)) {
				count++;
			}
			maximum_prepared_kernels =
				count > maximum_prepared_kernels ?
					count :
					maximum_prepared_kernels;
		}
		model->program_destroy(program);
	}
	if (plan != NULL && with_pair)
		check_lane_pair(model, plan, cards, descriptions);
	if (plan != NULL && with_pair && by_codes && capacity == SMALL_CAPACITY)
		check_pair_refused(model, plan, cards, descriptions);
	for (uint32_t card = 0; card < CARDS; card++) {
		test_host_memory_backend.card_close(cards[card], 0);
	}
	model->plan_destroy((void *)plan);
	load_layout_destroy(layout);
}

int main(void)
{
	struct pack_record *pack = NULL;
	test_memory_storage_reset();
	expect(ds41f_test_model_v41_draft_pack_open(
		       (struct ds41f_test_model_v41_change){
			       DS41F_TEST_MODEL_V41_CHANGE_NONE, NULL, 0 },
		       &pack) == STATUS_OK,
	       "draft table-only pack opens");
	const struct model_program_operations *const model =
		model_registry_program(DS41F_MODEL_NAME);
	expect(model != NULL, "model operations available");
	const uint32_t classes[] = { ARITHMETIC_CLASS_SM_80,
				     ARITHMETIC_CLASS_SM_120_NATIVE,
				     ARITHMETIC_CLASS_SM_120 };
	for (uint32_t index = 0;
	     pack != NULL && model != NULL && index < COUNT_OF(classes);
	     index++) {
		run_case(model, pack, classes[index], LINEAR_ORDER_FIXED,
			 CAPACITY, false, false);
		run_case(model, pack, classes[index], LINEAR_ORDER_REFERENCE,
			 CAPACITY, false, false);
		run_case(model, pack, classes[index], LINEAR_ORDER_FIXED,
			 CAPACITY, true, false);
		run_case(model, pack, classes[index], LINEAR_ORDER_FIXED,
			 CAPACITY, true, true);
		run_case(model, pack, classes[index], LINEAR_ORDER_FIXED,
			 SMALL_CAPACITY, true, true);
	}
	pack_close(pack);
	test_memory_storage_reset();
	is_fitq2 = true;
	pack = NULL;
	expect(ds41f_test_model_v41_draft_pack_open(
		       (struct ds41f_test_model_v41_change){
			       .kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
			       .value = DS41F_TEST_FITQ2_THREE_CODES },
		       &pack) == STATUS_OK,
	       "FITQ 2.0 with draft");
	if (pack != NULL && model != NULL)
		run_case(model, pack, ARITHMETIC_CLASS_SM_120,
			 LINEAR_ORDER_FIXED, CAPACITY, true, true);
	pack_close(pack);
	test_memory_storage_reset();
	(void)printf("draft fusion programs: maximum prepared kernels %" PRIu32
		     " of %d\n",
		     maximum_prepared_kernels, BACKEND_MAXIMUM_KERNELS);
	return failures != 0 ? 1 : 0;
}
