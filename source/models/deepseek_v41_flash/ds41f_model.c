/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_model.c: the operations table, the EXL3 descriptor model and the entry.
 *
 */
#include "common/checked_size.h"
#include "ds41f_geometry.h"
#include "models/deepseek_v41_flash/checkpoints/ds41f_checkpoint_1017.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/plan/ds41f_state_dump.h"
#include "models/deepseek_v41_flash/tensors/ds41f_snapshot.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_layer.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_program.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_sum_card.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_row_run.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_row_front.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_row_overlap.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_plan.h"
#include "models/model_tensor.h"
#include "models/deepseek_v41_flash/head_offload/ds41f_head.h"
#include "models/model_head_offload.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_step.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_processor.h"
#include "ds41f_model.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/options/ds41f_splits.h"
#include "models/deepseek_v41_flash/prompt/ds41f_chat_template.h"
#include "models/model_registry.h"
#include "engine/input/image/image.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "models/deepseek_v41_flash/attention/ds41f_attention_core.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_output.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state.h"
#include "engine/backend/fill_records.h"
#include "engine/library/bf16_linear/dense_linear.h"
#include "models/deepseek_v41_flash/official/ds41f_official_hc.h"
#include "models/deepseek_v41_flash/official/ds41f_official_reference.h"
#include "engine/library/bf16_linear/dense_stream_records.h"
#include "models/deepseek_v41_flash/draft/ds41f_draft_head_records.h"
#include "models/deepseek_v41_flash/draft/ds41f_dspark.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_draft_share_records.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_rows.h"
#include "engine/backend/copy_records.h"
#include "engine/program/program_records.h"
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "engine/library/exl3/exl3.h"
#include "engine/library/exl3/exl3_tc.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "engine/library/exl3/exl3_tp.h"
#include "engine/library/moe/expert_producer.h"
#include "common/hooks.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_hyper_connection.h"
#include "engine/library/tensor_parallel/peer_row_copy.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"
#include "models/deepseek_v41_flash/vision/ds41f_image_routing.h"
#include "models/deepseek_v41_flash/moe/ds41f_router.h"
#include "engine/library/block_scaled_linear/relaxed_linear.h"
#include "engine/library/sampling/sampler.h"
#include "engine/library/sampling/sampler_shard_records.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_site_front.h"
#include "engine/library/tensor_parallel/tp_join.h"
#include "engine/library/moe/ep_filter.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/library/wire_codecs/quantized_wire_records.h"
#include "engine/library/tensor_parallel/tp_exchange.h"
#include "engine/library/collectives/ordered_push_parallel.h"
#include "engine/library/prepare_checks.h"

#include "models/deepseek_v41_flash/builder/ds41f_builder.h"

/* The table's opaque plan is DeepSeek's (model_program.h): each entry converts it through void * to the model's own
 * function, which keeps its struct ds41f_plan signature. */
MUST_CHECK static result_status table_plan_create(
	const struct pack_record *pack, const struct load_layout *layout,
	const struct program_limits *limits, struct model_plan **plan_out)
{
	struct ds41f_plan *plan = NULL;
	const result_status status = ds41f_plan_create(
		pack, layout, limits, plan_out != NULL ? &plan : NULL);
	if (status == STATUS_OK && plan_out != NULL)
		*plan_out = (void *)plan;
	return status;
}

static void table_plan_destroy(struct model_plan *plan)
{
	ds41f_plan_destroy((void *)plan);
}

MUST_CHECK static result_status
table_plan_lane_create(const struct model_plan *plan,
		       struct model_plan **lane_out, uint32_t *most_beside_out)
{
	struct ds41f_plan *lane = NULL;
	const result_status status = ds41f_plan_lane_create(
		(const void *)plan, lane_out != NULL ? &lane : NULL);
	if (status == STATUS_OK && lane_out != NULL)
		*lane_out = (void *)lane;
	if (status == STATUS_OK && most_beside_out != NULL)
		*most_beside_out = ds41f_decode_lane;
	return status;
}

MUST_CHECK static result_status
table_arena_byte_count(const struct model_plan *plan, uint32_t card_index,
		       uint64_t *byte_count_out)
{
	return ds41f_arena_byte_count((const void *)plan, card_index,
				      byte_count_out);
}

MUST_CHECK static result_status table_arena_initialise(
	struct model_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds)
{
	return ds41f_arena_initialise((void *)plan, backend, cards,
				      wait_limit_nanoseconds);
}

MUST_CHECK static result_status
table_program_prepare(const struct model_plan *plan,
		      const struct backend_operations *backend,
		      struct device_card *const *cards,
		      const struct card_description_record *descriptions,
		      enum program_kind kind, uint32_t row_count,
		      struct execution_program **program_out)
{
	return ds41f_program_prepare((const void *)plan, backend, cards,
				     descriptions, kind, row_count,
				     program_out);
}

static uint32_t table_card_count(const struct model_plan *plan)
{
	const struct ds41f_plan *const view = (const void *)plan;
	return view != NULL ? view->card_count : 0u;
}

static uint32_t table_result_card(const struct model_plan *plan)
{
	const struct ds41f_plan *const view = (const void *)plan;
	return view != NULL ? view->result_card : 0u;
}

static uint64_t table_card_layers(const struct model_plan *plan, uint32_t card)
{
	const struct ds41f_plan *const view = (const void *)plan;
	return view != NULL && card < view->card_count ?
		       view->cards[card].layers :
		       0u;
}

static const struct program_limits *
table_limits_of(const struct model_plan *plan)
{
	const struct ds41f_plan *const view = (const void *)plan;
	return view != NULL ? &view->limits : NULL;
}

MUST_CHECK static result_status table_state_dump(
	const struct model_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds,
	enum model_state_dump what, const char *path, FILE *errors)
{
	return ds41f_state_dump((const void *)plan, backend, cards,
				wait_limit_nanoseconds, what, path, errors);
}

MUST_CHECK static result_status
table_image_program_prepare(const struct model_plan *plan,
			    const struct backend_operations *backend,
			    struct device_card *const *cards,
			    const struct card_description_record *descriptions,
			    enum program_kind kind, uint32_t row_count,
			    struct execution_program **program_out)
{
	return ds41f_image_program_prepare((const void *)plan, backend, cards,
					   descriptions, kind, row_count,
					   program_out);
}

MUST_CHECK static result_status table_beside_program_prepare(
	const struct model_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct card_description_record *descriptions,
	enum program_kind kind, uint32_t row_count, bool has_images,
	struct execution_program **program_out)
{
	return ds41f_beside_program_prepare((const void *)plan, backend, cards,
					    descriptions, kind, row_count,
					    has_images, program_out);
}

/* PP5_FITQ2's 3.25-bit map with its layers cut 9/16/22/29, 28 Dec 2026: the result card's visit in a step of eight rows
 * for two users as the server has it, for three and four by the same card's bench of them, in two slabs too; beside a
 * prompt a step of the lane comes round every 40 ms, whatever the users in it, one of two slabs by reckoning 11 ms
 * later */
static const struct shared_step_prices pair_prices = {
	.visit_us = { [DS41F_DRAFT_PAIR] = 8100.0, 9125.0, 9946.0 },
	.slabs_us = { [SHARED_SLABS_LEAST_USERS] = 14605.0, 15190.0 },
	.slabs_lane_wait_us = 37900.0,
	.row_us = 361.0,
	.wait_us = 190.0,
	.lane_wait_us = 31900.0
};
_Static_assert(DS41F_DRAFT_GROUP == SHARED_STEP_MOST_USERS,
	       "the drafts of a step are its users'");

MUST_CHECK static result_status table_pair_program_prepare(
	const struct model_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct card_description_record *descriptions, uint32_t row_count,
	struct execution_program **program_out,
	struct pair_step_choice *choice_out)
{
	if (choice_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	const uint32_t sessions = choice_out->sessions != 0 ?
					  choice_out->sessions :
					  DS41F_DRAFT_PAIR;
	*choice_out = (struct pair_step_choice){
		.prices = pair_prices,
		.sessions = sessions,
		.max_users = ds41f_pair_max_users,
		.target_rows = ds41f_pair_target_rows,
		.users_from = ds41f_pair_users_from,
		.lane_users_from = ds41f_lane_pair_users_from,
		.lane_steps = ds41f_lane_pair_steps,
		.lane_more_from = ds41f_lane_more_steps_from
	};
	return ds41f_pair_program_prepare((const void *)plan, backend, cards,
					  descriptions, row_count, sessions,
					  program_out);
}

static const struct model_program_operations ds41f_program_operations = {
	.describe = ds41f_describe,
	.state_byte_count = ds41f_state_byte_count,
	.plan_create = table_plan_create,
	.plan_destroy = table_plan_destroy,
	.plan_lane_create = table_plan_lane_create,
	.arena_byte_count = table_arena_byte_count,
	.arena_initialise = table_arena_initialise,
	.program_prepare = table_program_prepare,
	.program_destroy = ds41f_program_destroy,
	.card_count = table_card_count,
	.result_card = table_result_card,
	.card_layers = table_card_layers,
	.limits_of = table_limits_of,
	.state_dump = table_state_dump,
	.stats_head_names = { [MODEL_STATS_LANGUAGE_HEAD] = "head.weight",
			      [MODEL_STATS_DRAFT_HEAD] =
				      "mtp.2.markov_head.head.weight",
			      [MODEL_STATS_CONFIDENCE_HEAD] =
				      "mtp.2.confidence_head.proj.weight" },
	.stats_draft_first_layer = DS41F_DRAFT_FIRST_LAYER,
	.image_program_prepare = table_image_program_prepare,
	.beside_program_prepare = table_beside_program_prepare,
	.pair_program_prepare = table_pair_program_prepare,
};

/* The tensor table's tensor model is DeepSeek's TP model, its canonical plan the model's plan (through void *) */
MUST_CHECK static result_status
table_tensor_create(const struct model_tensor_request *request,
		    uint32_t *unit_homes, struct model_tensor **tensor_out,
		    struct model_plan **plan_out)
{
	struct ds41f_tp2_model *model = NULL;
	const result_status status =
		ds41f_tensor_create(request, unit_homes, &model);
	if (status == STATUS_OK) {
		*tensor_out = (void *)model;
		*plan_out = (void *)model->canonical;
	}
	return status;
}

static void table_tensor_destroy(struct model_tensor *tensor)
{
	ds41f_tp2_model_destroy((void *)tensor);
}

MUST_CHECK static result_status
table_tensor_load(struct model_tensor *tensor,
		  const struct model_tensor_load_request *request)
{
	return ds41f_tensor_load((void *)tensor, request);
}

/* The largest measured graph set took 652 MiB on a rank. The fit has
 * already deducted the backend reserve from every card. */
#define COLD_GRAPH_BYTES (656ull << 20u)

static void table_tensor_facts(const struct model_tensor *tensor,
			       struct model_tensor_facts *facts_out)
{
	const struct ds41f_tp2_model *const model = (const void *)tensor;
	*facts_out = (struct model_tensor_facts){
		.packed_upper = (model->canonical->prefill_fast_math &
				 DS41F_FAST_UPPER) != 0,
		.auxiliary_card = model->sum != NULL ? model->sum->card : NULL,
		.host_arena = model->host_arena,
		.host_offsets = model->host_offsets,
		.host_bytes = model->host_bytes,
		.recipe_identity = model->recipe_identity,
		.group_members =
			model->stages[0] != NULL ?
				model->stages[0]->description.rank_count :
				0u,
		.takes_images = model->description.images,
		.image_card = model->description.image_card,
		.image_card_free_bytes =
			model->fit_free_bytes[model->description.image_card]
	};
	facts_out->cold_program_room = !model->description.embedding_in_host &&
				       !model->description.index_key_shares;
	for (uint32_t card = 0; card < model->canonical->card_count; card++)
		if (model->fit_free_bytes[card] < COLD_GRAPH_BYTES)
			facts_out->cold_program_room = false;
	if (model->sum == NULL || model->stages[0] == NULL)
		return;
	_Static_assert(DS41F_SUM_WIDTHS <= MODEL_AUXILIARY_WIDTHS,
		       "all companion widths fit");
	facts_out->fitted_auxiliary =
		model->sum->rows == DS41F_TP_LARGE_ROWS &&
		(model->canonical->prefill_fast_math & DS41F_FAST_FITTED) ==
			DS41F_FAST_FITTED &&
		model->stages[0]->description.split_least_rows <=
			DS41F_SUM_GRANULE;
	for (uint32_t i = 0; i < DS41F_SUM_WIDTHS; i++) {
		const struct ds41f_sum_card *const sum =
			i == 0 ? model->sum : model->sum->smaller[i - 1u];
		if (sum != NULL)
			facts_out->auxiliary[i] =
				(struct model_auxiliary_programs){ sum->program,
								   sum->merged,
								   sum->graph };
	}
}

_Static_assert(sizeof(struct ds41f_tp2_program_description) <=
		       MODEL_TENSOR_PROGRAMS_MOST_BYTES,
	       "the engine's bytes hold the TP program description");

MUST_CHECK static result_status
table_tensor_describe(const struct model_tensor *tensor,
		      struct model_tensor_programs *programs_out)
{
	struct ds41f_tp2_program_description description = { 0 };
	const result_status status = ds41f_tp2_model_program_description(
		(const void *)tensor, &description);
	if (status == STATUS_OK)
		memcpy(programs_out->bytes, &description, sizeof(description));
	return status;
}

MUST_CHECK static result_status
table_tensor_describe_lane(const struct model_tensor *tensor,
			   struct model_tensor_programs *programs_out,
			   uint32_t *most_beside_out)
{
	const struct ds41f_tp2_model *const model = (const void *)tensor;
	const result_status status =
		model->lane == NULL ?
			STATUS_UNSUPPORTED :
			table_tensor_describe((const void *)model->lane,
					      programs_out);
	if (status == STATUS_OK)
		*most_beside_out = ds41f_decode_lane;
	return status;
}

MUST_CHECK static result_status table_tensor_program_prepare(
	const struct model_tensor_programs *programs,
	const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct card_description_record *descriptions,
	enum program_kind kind, uint32_t row_count, uint32_t verifiers,
	bool padded_full, bool solo_full, bool guarded_full,
	uint32_t pair_first, struct execution_program **program_out,
	struct step_companion_program *companions_out)
{
	struct ds41f_tp2_program_description description;
	memcpy(&description, programs->bytes, sizeof(description));
	description.batch_verifiers = verifiers;
	if (padded_full &&
	    (kind != PROGRAM_FULL || row_count % STEP_FULL_GRANULE_ROWS != 0))
		return STATUS_INVALID_ARGUMENT;
	if (solo_full && (kind != PROGRAM_FULL || padded_full))
		return STATUS_INVALID_ARGUMENT;
	description.guarded_full = guarded_full;
	if (pair_first != 0 &&
	    (kind != PROGRAM_FULL || padded_full || solo_full || guarded_full))
		return STATUS_INVALID_ARGUMENT;
	description.pair_first = pair_first;
	description.solo_full = solo_full;
	description.padded_full = padded_full;
	return kind == PROGRAM_THIN ?
		       ds41f_tp2_program_prepare(&description, backend, cards,
						 descriptions, row_count,
						 program_out, companions_out) :
		       ds41f_tp_program_prepare(&description, backend, cards,
						descriptions, kind, row_count,
						program_out, companions_out);
}

MUST_CHECK static result_status table_tensor_image_program_prepare(
	const struct model_tensor_programs *programs,
	const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct card_description_record *descriptions,
	enum program_kind kind, uint32_t row_count,
	struct execution_program **image_out)
{
	struct ds41f_tp2_program_description description;
	memcpy(&description, programs->bytes, sizeof(description));
	description.images = true;
	struct step_companion_program companions; /* the text program's */
	return kind == PROGRAM_BATCH ?
		       STATUS_UNSUPPORTED :
		       ds41f_tp_program_prepare(&description, backend, cards,
						descriptions, kind, row_count,
						image_out, &companions);
}

#define ROW_STAGES (DS41F_CANDIDATE_SOURCE / DS41F_ROW_STAGE_LAYERS)
_Static_assert(DS41F_ROW_MOVED_ROWS == STEP_FRONT_MOVED_ROWS,
	       "the scheduler's front from any position is the model's");
static MUST_CHECK result_status table_front_run(void *context,
						uint32_t first_position,
						uint32_t session_slot,
						uint32_t stage, bool refresh,
						uint32_t count)
{
	return ds41f_tp_row_stage(context, first_position, count, session_slot,
				  stage, refresh);
}

static void table_front_destroy(void *context)
{
	ds41f_tp_row_destroy(context);
}

static MUST_CHECK result_status table_front_prepare(
	const struct model_tensor *tensor,
	const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct card_description_record *descriptions,
	const struct execution_program *wide, uint64_t wait_limit_nanoseconds,
	struct step_front_program *program_out)
{
	const struct ds41f_tp2_model *const model = (const void *)tensor;
	if (!model || !model->ready || !model->row_attention ||
	    wide->row_count != DS41F_TP_SPLIT_MOST_ROWS ||
	    wide->card_count != DS41F_ROW_OWNERS ||
	    model->description.split_overlap != DS41F_SPLIT_PIPELINE ||
	    model->description.split_least_rows > wide->row_count ||
	    wide->limits.cmp_order != CMP_ORDER_REFERENCE)
		return STATUS_UNSUPPORTED;
	struct ds41f_tp_row_run *run = NULL;
	uint32_t stages = 0, tables = 0;
	const result_status status =
		ds41f_tp_row_prepare(model, backend, cards, descriptions, wide,
				     wait_limit_nanoseconds, &run, &stages);
	if (status != STATUS_OK)
		return status;
	if (!run || stages != ROW_STAGES) {
		ds41f_tp_row_destroy(run);
		return STATUS_UNSUPPORTED;
	}
	for (uint32_t layer = 0; layer < DS41F_CANDIDATE_SOURCE; layer++)
		if ((DS41F_ENGRAM_LAYERS & DS41F_BIT(layer)) != 0)
			tables |= 1u << (layer / DS41F_ROW_STAGE_LAYERS);
	*program_out =
		(struct step_front_program){ .wide = wide,
					     .context = run,
					     .stages = stages,
					     .table_stages = tables,
					     .short_front = true,
					     .moved_front = true,
					     .supply = ds41f_tp_row_supply(run),
					     .interleaved_halves = true,
					     .run = table_front_run,
					     .destroy = table_front_destroy };
	return STATUS_OK;
}

static const struct model_tensor_operations ds41f_tensor_operations = {
	.create = table_tensor_create,
	.destroy = table_tensor_destroy,
	.load = table_tensor_load,
	.facts = table_tensor_facts,
	.describe = table_tensor_describe,
	.describe_lane = table_tensor_describe_lane,
	.program_prepare = table_tensor_program_prepare,
	.front_prepare = table_front_prepare,
	.image_program_prepare = table_tensor_image_program_prepare,
};

/* The head-offload table over DeepSeek's original head (head_offload/ds41f_head.h): plan and banks through void * */
static uint32_t ds41f_head_offload_mode(void)
{
	return ds41f_original_head_offload;
}

static bool ds41f_head_offload_banked(void)
{
	return ds41f_original_head_offload == DS41F_HEAD_MODE_BANKED;
}

MUST_CHECK static result_status
head_offload_shards_plan(struct model_plan *plan,
			 const struct card_description_record *descriptions)
{
	return ds41f_original_head_plan((void *)plan, descriptions);
}

MUST_CHECK static result_status head_offload_banks_plan(struct model_plan *plan,
							uint32_t bank_count)
{
	return ds41f_original_head_banks_plan((void *)plan, bank_count);
}

MUST_CHECK static result_status
head_offload_initialise(struct model_plan *plan, const struct pack_record *pack,
			const struct storage_operations_record *storage,
			const struct storage_reader *reader,
			const struct backend_operations *backend,
			struct device_card *const *cards,
			uint64_t wait_limit_nanoseconds)
{
	return ds41f_original_head_initialise((void *)plan, pack, storage,
					      reader, backend, cards,
					      wait_limit_nanoseconds);
}

static void head_offload_started_line(const struct model_plan *model_plan,
				      FILE *errors)
{
	const struct ds41f_plan *const plan = (const void *)model_plan;
	if (ds41f_original_head_offload == DS41F_HEAD_MODE_LEASED)
		(void)fprintf(
			errors,
			"original target head offload: 4 x %u BF16 rows; CMP dense1/stream148; "
			"native PRO normalization/sampler/draft; shared planes under PRO visit lease\n",
			DS41F_HEAD_SHARD_ROWS);
	if (ds41f_original_head_offload == DS41F_HEAD_MODE_BANKED)
		(void)fprintf(
			errors,
			"original target head offload: %u immutable flight banks; CMP dense1/stream148; "
			"native PRO normalization/sampler/draft; owner-scoped PRO visit ordering\n",
			plan->original_head.bank_count);
}

MUST_CHECK static result_status head_offload_banks_create(
	const struct model_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct execution_program *const *programs,
	const struct execution_program *const *image_programs,
	uint32_t program_count, struct model_head_banks **banks_out)
{
	struct ds41f_head_program_banks *banks = NULL;
	const result_status status = ds41f_original_head_banks_create(
		(const void *)plan, backend, cards, programs, image_programs,
		program_count, &banks);
	if (status == STATUS_OK)
		*banks_out = (void *)banks;
	return status;
}

static struct model_head_bank_memory
head_offload_memory(const struct model_head_banks *banks)
{
	const struct ds41f_head_bank_memory memory =
		ds41f_original_head_banks_memory((const void *)banks);
	return (struct model_head_bank_memory){
		memory.heap_bytes,	   memory.source_launch_bytes,
		memory.source_lease_count, memory.program_metadata_bytes,
		memory.thin_programs,	   memory.program_count,
		memory.bank_count
	};
}

static const struct step_flight_programs *
head_offload_bank_tables(const struct model_head_banks *banks)
{
	return ds41f_original_head_bank_tables((const void *)banks);
}

static const struct visit_lease *
head_offload_owner_guard(const struct model_head_banks *banks)
{
	return ds41f_original_head_owner_guard((const void *)banks);
}

static void head_offload_banks_destroy(struct model_head_banks *banks)
{
	ds41f_original_head_banks_destroy((void *)banks);
}

static uint32_t head_offload_bank_count(const struct model_plan *plan)
{
	return ((const struct ds41f_plan *)plan)->original_head.bank_count;
}

static bool head_offload_connected(const struct model_plan *plan)
{
	return ((const struct ds41f_plan *)plan)->original_head.connected;
}

static const struct model_head_offload_operations
	ds41f_head_offload_operations = {
		.mode = ds41f_head_offload_mode,
		.banked = ds41f_head_offload_banked,
		.shards_plan = head_offload_shards_plan,
		.banks_plan = head_offload_banks_plan,
		.initialise = head_offload_initialise,
		.started_line = head_offload_started_line,
		.banks_create = head_offload_banks_create,
		.memory = head_offload_memory,
		.bank_tables = head_offload_bank_tables,
		.owner_guard = head_offload_owner_guard,
		.banks_destroy = head_offload_banks_destroy,
		.bank_count = head_offload_bank_count,
		.connected = head_offload_connected,
		.cards = DS41F_HEAD_CARDS,
	};

/* Its routed experts as EXL3 maps and the tensor-core MoE read them (exl3_descriptor.h), its established packs among
 * them and its instance of the tensor-core MoE's kernels (ds41f_exl3_tc_geometry.h): the registry's entry
 * (model_registry.h) */
static const struct exl3_moe_geometry v41_exl3_moe = DS41F_EXL3_MOE_GEOMETRY;
/* a routed matrix's name in its packs */
static int v41_expert_tensor_name(char *name, size_t bytes, uint32_t layer,
				  uint32_t expert, const char *kind)
{
	return snprintf(name, bytes,
			"layers.%" PRIu32 ".ffn.experts.%" PRIu32 ".%s.weight",
			layer, expert, kind);
}
static const struct exl3_descriptor_model v41_exl3 = {
	.model_type = DS41F_CONFIG_MODEL_TYPE,
	.layers = DS41F_LAYERS,
	.experts_per_layer = DS41F_EXPERTS,
	.hidden = DS41F_HIDDEN,
	.intermediate = DS41F_EXPERT_INNER,
	.matrices = { { "w1", DS41F_EXPERT_INNER, DS41F_HIDDEN },
		      { "w2", DS41F_HIDDEN, DS41F_EXPERT_INNER },
		      { "w3", DS41F_EXPERT_INNER, DS41F_HIDDEN } },
	.expert_tensor_name = v41_expert_tensor_name,
	.established = ds41f_1017_established_packs,
	.established_count = DS41F_1017_ESTABLISHED_PACK_COUNT,
	.moe = &v41_exl3_moe
};
/* The descriptor's numbers the model's headers do not hold: its draft's measured cost priors
 * (runtime/speculation/draft_policy.h; the fixed objective's, cli_options.c) and the reference's exact plan
 * (scheduler_internal.h, scheduler_flights.c). */
#define DS41F_FOLDER_NAME "deepseek_v41_flash"
#define DS41F_DRAFT_BASE_US 12700u
#define DS41F_DRAFT_TAIL_US 2200u
#define DS41F_DRAFT_ROW_US 2700u
#define DS41F_DRAFT_FIXED_BASE_US 14300u
#define DS41F_DRAFT_FIXED_ROW_US 690u
#define DS41F_EXACT_TAIL_FROM 512u
#define DS41F_CONE_LAYER_COUNT \
	((DS41F_CONE_ROWS - 1u) / DS41F_WINDOW_BEHIND + 1u)

/* --prefill_margin's most (the cli's: its kept lag less 1) is the engine's earlier fixed cone margin
 * (serving_cursor.h's SERVING_CONE_MARGIN), the bound the same */
#define DS41F_PREFILL_MARGIN_MOST_BEFORE 3967u
_Static_assert(
	DS41F_KEPT_LAG - 1u == DS41F_PREFILL_MARGIN_MOST_BEFORE,
	"--prefill_margin's most is the model's kept lag less 1, as the fixed margin was");

static const struct model_descriptor ds41f_descriptor = {
	.folder_name = DS41F_FOLDER_NAME,
	.pack_model_name = DS41F_MODEL_NAME,
	.config_model_type = DS41F_CONFIG_MODEL_TYPE,
	.context_granule = DS41F_CONTEXT_GRANULE,
	.context_most = DS41F_CONTEXT_MOST,
	.candidate_context = DS41F_CONTEXT_WITHOUT_CANDIDATES,
	.kept_granule = DS41F_POOLED_RATIO,
	.kept_lag = DS41F_KEPT_LAG,
	.image_token_id = DS41F_IMAGE_TOKEN,
	.cone = { .layer_count = DS41F_CONE_LAYER_COUNT,
		  .first_layer = DS41F_DECODER_FIRST_LAYER,
		  .window_behind = DS41F_WINDOW_BEHIND,
		  .rows = DS41F_CONE_ROWS },
	.draft = { .least_positions = DS41F_DRAFT_BLOCK,
		   .most_positions = STEP_DRAFT_MOST,
		   .block = DS41F_DRAFT_BLOCK,
		   .base_us = DS41F_DRAFT_BASE_US,
		   .tail_us = DS41F_DRAFT_TAIL_US,
		   .row_us = DS41F_DRAFT_ROW_US,
		   .fixed_base_us = DS41F_DRAFT_FIXED_BASE_US,
		   .fixed_row_us = DS41F_DRAFT_FIXED_ROW_US },
	.exact = { .tail_from = DS41F_EXACT_TAIL_FROM,
		   .tail_rows = DS41F_TAIL_PROGRAM_ROWS,
		   .tail_long_rows = DS41F_TAIL_LONG_ROWS,
		   .tail_most_rows = DS41F_TAIL_WIDEST_ROWS },
};
_Static_assert(1u + (DS41F_CONE_LAYER_COUNT - 1u) * DS41F_WINDOW_BEHIND ==
		       DS41F_CONE_ROWS,
	       "the cone's rows are those of its layers");

_Static_assert(
	(DS41F_POOLED_RATIO & (DS41F_POOLED_RATIO - 1u)) == 0,
	"the kept granule is a power of two: the driver tests it as a mask");

#define DS41F_IDENTITY_OFFICIAL_HC \
	0x48435F4F464631ull /* HC_OFF1: pinned HC reference shape */

/* The model's limit words in a session snapshot's identity, as the step driver folded them itself before: a pinned
 * HC reference shape (DS41F_OFFICIAL_HC_ROWS) and the original serial reference arithmetic (DS41F_OFFICIAL_REFERENCE)
 * each change the state, so snapshots of either never restore into another recipe's; their absence keeps every older
 * identity. */
static uint64_t ds41f_limits_identity(const struct program_limits *limits,
				      uint64_t hash)
{
	if (DS41F_OFFICIAL_HC_ROWS(*limits) != 0) {
		hash = (hash ^ DS41F_IDENTITY_OFFICIAL_HC) *
		       PROGRAM_IDENTITY_PRIME;
		hash = (hash ^ DS41F_OFFICIAL_HC_ROWS(*limits)) *
		       PROGRAM_IDENTITY_PRIME;
	}
	if (DS41F_OFFICIAL_REFERENCE(*limits) != 0)
		hash = (hash ^ UINT32_MAX) * PROGRAM_IDENTITY_PRIME;
	return hash;
}

static const struct step_model_numbers ds41f_step_numbers = {
	.kept_granule = DS41F_POOLED_RATIO,
	.image_token_id = DS41F_IMAGE_TOKEN,
	.limits_identity = ds41f_limits_identity,
};

/* The checkpoints the code serves, one prompt format and one stop set (the description's end token) for both, each with
 * its converted pack: one size, the shapes being the same. */
#define DS41F_ORIGINAL_PACK_BYTES UINT64_C(517258440704)
#define DS41F_1017_PACK_HEADER_DIGEST UINT64_C(9828755287288720892)
#define DS41F_1214_PACK_HEADER_DIGEST UINT64_C(17877862180246442600)
static const struct model_checkpoint_pack ds41f_1017_pack = {
	DS41F_1017_PACK_HEADER_DIGEST, DS41F_ORIGINAL_PACK_BYTES
};
static const struct model_checkpoint_pack ds41f_1214_pack = {
	DS41F_1214_PACK_HEADER_DIGEST, DS41F_ORIGINAL_PACK_BYTES
};
static const struct model_checkpoint ds41f_checkpoints[] = {
	{ .release = "1017",
	  .display_name = DS41F_MODEL_NAME "-1017",
	  .prompt_format = DS41F_PROMPT_FORMAT_V41_1017,
	  .established = ds41f_1017_established_packs,
	  .established_count = DS41F_1017_ESTABLISHED_PACK_COUNT,
	  .packs = &ds41f_1017_pack,
	  .pack_count = 1 },
	{ .release = "1214",
	  .display_name = DS41F_MODEL_NAME "-1214",
	  .prompt_format = DS41F_PROMPT_FORMAT_V41_1017,
	  .packs = &ds41f_1214_pack,
	  .pack_count = 1 }
};

const struct model_entry ds41f_model_entry = {
	.descriptor = &ds41f_descriptor,
	.checkpoints = ds41f_checkpoints,
	.checkpoint_count =
		sizeof(ds41f_checkpoints) / sizeof(ds41f_checkpoints[0]),
	.program = &ds41f_program_operations,
	.tensor = &ds41f_tensor_operations,
	.head_offload = &ds41f_head_offload_operations,
	.encoder = &ds41f_encoder_operations,
	.options = &ds41f_options_operations,
	.exl3 = &v41_exl3,
	.snapshot = &ds41f_snapshot,
	.step_numbers = &ds41f_step_numbers,
};
