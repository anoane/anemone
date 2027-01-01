/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tp_plan.c: the TP plan's preparation and its cards' load.
 */
#include "ds41f_tp_row_weights.h"
#include "models/deepseek_v41_flash/options/ds41f_splits.h"
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "common/hooks.h"
#include "engine/engram/engram_disk.h"
#include "engine/program/numerics.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/topology/gpu_splits.h"
#include "ds41f_tp_layer_scales.h"
#include "ds41f_tp_model.h"
#include "ds41f_tp_peer.h"
#include "models/deepseek_v41_flash/official/ds41f_official_reference.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "ds41f_tp_plan.h"
#include "ds41f_sum_card.h"
#include "models/model_tensor.h"
#include "engine/formats/exl3/exl3_format.h"
#include "ds41f_tp_program.h"
#include "ds41f_tp_layer.h"
#include "common/status.h"
#include "engine/formats/pack/pack.h"
#include "engine/storage/load/tp_load.h"
#include "engine/backend/backend_seam.h"
#include "engine/program/program_records.h"
#include "models/deepseek_v41_flash/builder/ds41f_builder.h"

#define BYTES_PER_GB 1e9
#define BYTES_PER_MIB \
	((uint64_t)1u << 20u) /* the elastic "TP card" line's free MiB */
#define TP_LOAD_NANOSECONDS_PER_SECOND 1e9 /* the load report's seconds */
#define ROUTER_MMA_WIDE 2u /* --tp_router_mma=2 */

/* The images' card: where the plan without them leaves the most free, of which the first card of an elastic pool keeps
 * the split's least more (model_tensor.h) */
static uint32_t
roomiest_card(const struct ds41f_tp2_model *model,
	      const struct ds41f_tp2_model_description *description)
{
	uint32_t best = 0;
	uint64_t most = 0;
	for (uint32_t card = 0; card < DS41F_TP4_RANKS; card++) {
		const uint64_t kept =
			description->elastic_sessions && card == 0 ?
				description->elastic_first_kept_bytes :
				0u;
		const uint64_t room =
			model->fit_free_bytes[card] > kept ?
				model->fit_free_bytes[card] - kept :
				0u;
		best = room > most ? card : best;
		most = room > most ? room : most;
	}
	return best;
}

/* --tp_index_key_shares applies: a map's split over the four cards of the BF16 wire whose steps are one queue's */
static bool key_shares_apply(const struct ds41f_tp2_model_description *split)
{
	return split->tensor_layout == DS41F_TP_LAYOUT_QUAD_ALL &&
	       !split->exact_output_shards && !split->decode_lane &&
	       split->limits.row_capacity >= LINEAR_MAXIMUM_ROWS &&
	       DS41F_OFFICIAL_REFERENCE(split->limits) == 0;
}

/* The split planned, and again where the cards have no room for it with what its knobs save at 2, the cheaper for a
 * step first: the embedding in host memory, then the pooled layers' keys a quarter a card too. Only in the second run
 * of a serve whose given count of sessions fitted in no form without them (session_savings), and not where the caller
 * answers a refusal with less (request's second_optional): they are to win a session alone, and one session more can
 * change the rows, the steps and with them every user's speed. */
MUST_CHECK static result_status
savings_planned(const struct model_tensor_request *request,
		struct ds41f_tp2_model_description *description,
		struct ds41f_tp2_model **model)
{
	const struct {
		bool *is_taken;
		bool is_fitted;
	} savings[] = { { &description->embedding_in_host,
			  ds41f_tp_embedding_in_host == DS41F_SAVING_FITTED &&
				  description->replicated_embedding },
			{ &description->index_key_shares,
			  ds41f_tp_index_key_shares == DS41F_SAVING_FITTED &&
				  key_shares_apply(description) } };
	const bool saves = request->values->session_savings &&
			   !request->second_optional;
	result_status status =
		ds41f_tp2_model_create(request->pack, description, model);
	for (uint32_t saving = 0;
	     saving < sizeof(savings) / sizeof(savings[0]) && saves &&
	     status == STATUS_OUT_OF_MEMORY;
	     saving++) {
		if (!savings[saving].is_fitted || *savings[saving].is_taken)
			continue;
		*savings[saving].is_taken = true;
		status = ds41f_tp2_model_create(request->pack, description,
						model);
	}
	return status;
}

/* --tp_images=1: the split planned without images (*model) planned again with them, their encoder on the card with the
 * most room, or only that card noted on it (request's without_images). *model is NULL on a refusal. */
MUST_CHECK static result_status
images_planned(const struct model_tensor_request *request,
	       struct ds41f_tp2_model_description *description,
	       struct ds41f_tp2_model **model)
{
	bool present = false;
	description->image_card = roomiest_card(*model, description);
	(*model)->description.image_card = description->image_card;
	if (request->without_images)
		return STATUS_OK;
	ds41f_tp2_model_destroy(*model);
	*model = NULL;
	const result_status status =
		ds41f_vision_tower_present(request->pack, &present);
	if (status == STATUS_OK && !present)
		LOG_ERROR(
			"--tp_images=1: this model's weights hold no image encoder");
	description->images = true;
	description->image_graphs = request->step_graphs;
	return status != STATUS_OK ? status :
	       !present ? STATUS_UNSUPPORTED :
			  savings_planned(request, description, model);
}

/* The most rows of --batch_rows' programs, and of their drafts: each verifier's positions
 * (ds41f_batch_draft_rows_walk) */
static uint32_t batch_most_rows(const struct engine_option_values *values,
				uint32_t positions)
{
	uint32_t most = 0;
	for (uint32_t index = 0; index < PROGRAM_BATCH_COSTS; index++) {
		const uint32_t rows = values->batch_rows[index],
			       given = values->batch_verifiers[index];
		/* The two draft groups reuse the same scratch and ring banks. */
		const uint32_t group = given > STEP_BATCH_MAXIMUM_SESSIONS ?
					       STEP_BATCH_MAXIMUM_SESSIONS :
					       given;
		const uint32_t drafts =
			(group != 0 ? group : rows / (positions + 1u)) *
			positions;
		most = rows > most ? rows : most;
		most = rows != 0 && drafts > most ? drafts : most;
	}
	return most < PROGRAM_BATCH_MOST_ROWS ? most : PROGRAM_BATCH_MOST_ROWS;
}

/* Cold TP bootstrap. The ordinary unit map records canonical homes for identity/statistics only: selected
 * tensor jobs, rather than this map, load every replica/shard. All GPU edges are tested on the actual arenas. */
MUST_CHECK result_status
ds41f_tensor_create(const struct model_tensor_request *request,
		    uint32_t *unit_homes, struct ds41f_tp2_model **model_out)
{
	const struct engine_option_values *const values = request->values;
	const bool exl3 = gpu_split_tp4_exl3_engine(values->split);
	if (request->card_count !=
		    (exl3 ? DS41F_TP4_RANKS : DS41F_TP2_PROGRAM_CARDS) ||
	    unit_homes == NULL)
		return STATUS_UNSUPPORTED;
	if (values->split == GPU_SPLIT_TP4_FITQ2 &&
	    ds41f_prefill_row_owners != 0 &&
	    ds41f_map_expert_millibits(request->pack) >=
		    DS41F_FITQ2_WIDE_MILLIBITS) {
		(void)fprintf(
			stderr,
			"--prefill_row_owners=1 takes the 2.60 map, this one's experts are wider: "
			"start it with --prefill_row_owners=0\n");
		return STATUS_UNSUPPORTED;
	}
	struct ds41f_tp2_model_description description = {
		.limits = *request->limits,
		.kept_free_bytes = request->kept_free_bytes,
		.elastic_sessions = request->elastic_sessions,
		.elastic_floor_tokens = request->elastic_floor_tokens,
		.elastic_first_kept_bytes = request->elastic_first_kept_bytes,
		.thin_graphs = request->step_graphs &&
			       (request->elastic_sessions ||
				gpu_splits[values->split].map_format ==
					WEIGHT_FORMAT_EXL3_FITQ ||
				gpu_splits[values->split].map_format ==
					WEIGHT_FORMAT_FITQ2),
		.second_thin = request->second_thin,
		.wire_format = ds41f_tp_wire_bf16,
		.exact_output_shards = exl3 ? ds41f_tp_wire_bf16 == 0 :
					      values->numerics ==
						       NUMERICS_EXACT,
		.exl3_product_order =
			ds41f_exl3_expert_parts ==
					DS41F_EXL3_EXPERT_OPTIONAL_PARTS ?
				EXL3_EIGHT_PART_ORDER :
				EXL3_REFERENCE_ORDER,
		.original_code_wire = ds41f_tp_code_wire != 0,
		.attention_owner = ds41f_tp_attention_owner != 0,
		.head_shards = ds41f_tp_head_shards != 0,
		.exact_dense = exl3 && ds41f_tp_wire_bf16 == 0 &&
			       ds41f_tp_exact_dense != 0,
		.draft_shards = ds41f_tp_draft_shards != 0,
		.draft_layers = exl3 && ds41f_tp_wire_bf16 != 0 &&
				ds41f_tp_draft_layers != 0,
		.head_stream = ds41f_tp_head_stream != 0,
		.exl3_fast_products = ds41f_exl3_fast_products != 0,
		.exl3_wide_entry = ds41f_exl3_wide_entry != 0,
		.exl3_tc_moe =
			ds41f_options_operations.tensor_core_moe_selected(
				values),
		.exl3_tc_product_blocks = ds41f_exl3_tc_product_blocks,
		.exl3_expert_rotation =
			ds41f_options_operations.tensor_core_moe_selected(
				values) ?
				ds41f_exl3_expert_rotation :
				0u,
		.head_mma = exl3 && ds41f_tp_wire_bf16 != 0 &&
			    ds41f_tp_head_mma != 0,
		.trunk_mma = exl3 && ds41f_tp_wire_bf16 != 0 &&
			     ds41f_tp_trunk_mma != 0,
		.trunk_mma_fused = ds41f_tp_trunk_mma_fused != 0,
		.trunk_mma_thin_splits = ds41f_tp_trunk_mma_thin_splits != 0,
		.router_mma = exl3 && ds41f_tp_wire_bf16 != 0 &&
			      ds41f_tp_router_mma != 0,
		.router_mma_wide = exl3 && ds41f_tp_wire_bf16 != 0 &&
				   ds41f_tp_router_mma == ROUTER_MMA_WIDE,
		.gather_balance = exl3 ? ds41f_tp_gather_balance : 0u,
		.pool_chunk = exl3 && ds41f_tp_pool_chunk != 0,
		.pool_gather = exl3 && ds41f_tp_pool_gather != 0,
		.router_first_whole = exl3 && ds41f_tp_router_first_whole != 0,
		.sum_card = ds41f_tp_sum_card != UINT32_MAX,
		.router_gather_rows = ds41f_tp_router_gather_rows,
		.tcp_two_blocks = exl3 && ds41f_exl3_tcp_two_blocks != 0,
		.tcp_row_sums = exl3 && ds41f_fitq_prefill_row_sums != 0,
		.tcp_form = exl3 ? ds41f_fitq_prefill_form : 0u,
		.exl3_tcp_form = exl3 ? ds41f_exl3_prefill_form : 0u,
		.tc_form = exl3 ? ds41f_exl3_tc_form : EXL3_TC_FORM_F16,
		.fitq_k_order = exl3 ? ds41f_fitq_k_order(values) :
				       EXL3_TC_FRAGMENT_ORDER,
		.fitq_two_blocks = exl3 && ds41f_fitq_decode_two_blocks != 0,
		.fitq_pointer_passes = exl3 &&
				       ds41f_fitq_decode_pointer_passes != 0,
		.fitq_lean_items = exl3 && ds41f_fitq_decode_lean_items != 0,
		.fitq_activate_ahead = exl3 &&
				       ds41f_fitq_decode_activate_ahead != 0,
		.fitq_integer_sums = exl3 ? ds41f_fitq_decode_integer_sums : 0u,
		.fitq_down_stash = exl3 && ds41f_fitq_decode_down_stash != 0,
		.fitq_half_activation = exl3 &&
					ds41f_fitq_decode_half_activation != 0,
		.exl3_group_combine = exl3 && ds41f_exl3_tc_group_combine != 0,
		.a4nx_pointer_steps = exl3 &&
				      ds41f_a4nx_decode_pointer_steps != 0,
		.fitq_shared_rows = exl3 ? ds41f_fitq_shared_operand_rows : 0u,
		.queries_piece = exl3 && ds41f_tp_queries_piece != 0,
		.index_span = exl3 && ds41f_tp_index_span != 0,
		.core_compact_halves = exl3 &&
				       ds41f_tp_core_compact_halves != 0,
		.dense_skinny_bf16 = exl3 ? ds41f_dense_skinny_bf16 : 0u,
		.dense_skinny_f32 = exl3 ? ds41f_dense_skinny_f32 : 0u,
		.dense_staged = exl3 ? ds41f_dense_staged :
				       ds41f_original_dense_staged,
		.original_wide_experts = ds41f_original_wide_experts != 0,
		.graph_parts = ds41f_tp_graph_parts,
		.ordered_wide = ds41f_tp_ordered_wide != 0,
		.graph_branches = ds41f_tp_graph_branches,
		.piece_rings = ds41f_tp_piece_rings != 0,
		.trunk_shape_slices = ds41f_tp_trunk_shape_slices != 0,
		.bf16_slab_rings = ds41f_tp_bf16_slab_rings != 0,
		.wide_exchange = ds41f_tp_wide_exchange,
		.split_overlap = ds41f_tp_split_overlap,
		.split_least_rows = ds41f_tp_split_least_rows,
		.launches_untrimmed = ds41f_tp_launch_trims == 0,
		.full_split_overlap = ds41f_tp_full_split_overlap,
		.tail_rows = values->prefill_tail_rows,
		.tail_overlay = ds41f_prefill_tail_overlay != 0,
		.compact_scratch = ds41f_tp_compact_scratch != 0,
		.exchange_priority = ds41f_tp_exchange_priority,
		.index_share = ds41f_tp_index_share,
		.engram_split = exl3 && ds41f_tp_wire_bf16 != 0 &&
				ds41f_tp_engram_split != 0,
		.tail_sets = ds41f_prefill_tail_sets != 0,
		.thin_tail = values->prefill_thin_tail != 0,
		.full_cone_behind =
			ds41f_prefill_dead_halves == 0 ||
					values->prefill_prefix_stable != 0 ?
				0u :
				program_full_cone_behind(
					DS41F_KEPT_LAG - 1u,
					values->prefill_cone,
					values->chunks_in_flight,
					values->prefill_fast_plan,
					values->prefill_margin,
					values->prefill_cone_skip),
		.dead_rows_trimmed = ds41f_prefill_dead_halves ==
				     DS41F_DEAD_ROWS_TRIMMED,
		.chunk_core = (exl3 || values->numerics != NUMERICS_EXACT) ?
				      ds41f_tp_chunk_core != 0 :
				      ds41f_original_chunk_core != 0,
		.replicated_embedding = exl3 &&
					ds41f_tp_replicated_embedding != 0,
		.embedding_in_host =
			exl3 && ds41f_tp_replicated_embedding != 0 &&
			ds41f_tp_embedding_in_host == DS41F_SAVING_ALWAYS,
		.decode_lane = ds41f_decode_lane != 0,
		.batch = values->batch_rows[0] != 0,
		.batch_most_rows = batch_most_rows(
			values, request->limits->draft_positions),
		.original_batch = ds41f_original_batch != 0,
		.batch_draft_rows = ds41f_batch_draft_rows != 0,
		.batch_wide_head = ds41f_batch_wide_head != 0,
		.batch_context_slabs = ds41f_batch_context_slabs != 0,
		.batch_thin_bits = ds41f_batch_thin_bits != 0,
		.batch_grouped_rows = ds41f_batch_grouped_rows,
		.batch_tc_paired = ds41f_batch_tc_paired,
		.batch_draft_slots_head = ds41f_batch_draft_slots_head != 0,
		.batch_row_sets = ds41f_batch_row_sets,
		.batch_core_once = ds41f_batch_core_once,
		.front_branch = ds41f_tp_front_branch,
		.core_heads = ds41f_tp_core_heads,
		.decode_round_once = ds41f_tp_decode_round_once != 0,
		.draft_bf16_rows = ds41f_draft_bf16_rows != 0,
		.batch_draft_wide = ds41f_batch_draft_wide,
		.draft_bf16_operands = ds41f_draft_bf16_operands != 0,
		.ring_column_owners = ds41f_tp_ring_column_owners != 0,
		.ring_live_rows = ds41f_tp_ring_live_rows != 0,
		.tensor_layout =
			exl3 ? DS41F_TP_LAYOUT_QUAD_ALL :
			values->split == GPU_SPLIT_TP4_PRO ?
			       DS41F_TP_LAYOUT_QUAD :
			values->split == GPU_SPLIT_TP2_SINGLE_SINGLE_PRO ?
			       DS41F_TP_LAYOUT_HYBRID :
			       DS41F_TP_LAYOUT_PAIRS
	};
	/* the lane stream repacks the FITQ layers' trellis words at load (ds41f_tp_model.c): every reader of them then
	 * the TC MoE's I8X2 lane-stream products or its prefill's stream calls (ds41f_fitq_k_order's conditions);
	 * --exl3_expert_rotation's FITQ layers a width group a call (the expert groups), repacked a group at a time */
	if (description.fitq_k_order == EXL3_TC_LANE_STREAM &&
	    (!description.exl3_tc_moe ||
	     description.tc_form != EXL3_TC_FORM_I8X2 ||
	     description.exact_output_shards)) {
		LOG_ERROR(
			"--fitq_decode_k_order=3 (the lane stream) needs --exl3_tc_moe=1 with --exl3_tc_form=1 "
			"(I8X2) and the BF16 ring: the other forms read the natural trellis");
		return STATUS_INVALID_ARGUMENT;
	}
	description.index_key_shares = ds41f_tp_index_key_shares ==
					       DS41F_SAVING_ALWAYS &&
				       key_shares_apply(&description);
	for (uint32_t card = 0; card < request->card_count; card++)
		description.cards[card] = request->descriptions[card];
	result_status status = STATUS_OK;
	if (ds41f_fitq_layer_input_scales != 0 && description.exl3_tc_moe &&
	    !description.exact_output_shards)
		status = ds41f_tp_layer_scales_of(request->pack,
						  request->storage,
						  request->reader,
						  &description.layer_scales);
	struct ds41f_tp2_model *model = NULL;
	/* Try B at the ordinary count and context. A failed trial must not feed its placement
	 * choices into the ordinary ladder or cost a session. */
	if (status == STATUS_OK && ds41f_prefill_row_owners != 0 &&
	    request->front_programs && request->step_graphs &&
	    values->is_serving &&
	    description.split_overlap == DS41F_SPLIT_PIPELINE &&
	    description.split_least_rows <= description.limits.row_capacity &&
	    values->split == GPU_SPLIT_TP4_FITQ2 && description.batch &&
	    description.limits.session_capacity == DS41F_ROW_OWNERS &&
	    description.limits.row_capacity == DS41F_TP_SPLIT_MOST_ROWS &&
	    description.limits.context_token_limit == DS41F_CONTEXT_MOST &&
	    !description.elastic_sessions && !description.sum_card &&
	    !ds41f_tp_images && description.replicated_embedding &&
	    description.engram_split && key_shares_apply(&description) &&
	    ds41f_tp_embedding_in_host != DS41F_SAVING_NEVER &&
	    ds41f_tp_index_key_shares != DS41F_SAVING_NEVER &&
	    !ds41f_prefill_fast_math && !ds41f_fitq2_dense &&
	    description.wide_exchange == DS41F_TP_EXCHANGE_CE_RINGS &&
	    values->chunks_in_flight == 1u) {
		struct ds41f_tp2_model_description trial = description;
		trial.embedding_in_host = true;
		trial.index_key_shares = true;
		trial.row_replicas = true;
		status = ds41f_tp2_model_create(request->pack, &trial, &model);
		if (status == STATUS_OUT_OF_MEMORY ||
		    status == STATUS_UNSUPPORTED)
			status = STATUS_OK;
	}
	if (status == STATUS_OK && model == NULL)
		status = savings_planned(request, &description, &model);
	if (status == STATUS_OK && exl3 && ds41f_tp_images != 0)
		status = images_planned(request, &description, &model);
	if (status != STATUS_OK)
		return status;
	const struct pack_unit_record_2 *const units =
		pack_units_of(request->pack);
	for (uint32_t unit = 0;
	     unit < pack_header_of(request->pack)->unit_count; unit++) {
		unit_homes[unit] = units[unit].unit_kind ==
						   PLACEMENT_UNIT_HOST_ONLY ?
					   PLACEMENT_IN_HOST_MEMORY :
					   0u;
	}
	for (uint32_t index = 0; index < model->gpu_load.description.job_count;
	     index++) {
		const struct tp_load_job *const job = &model->jobs[index];
		const uint32_t extent =
			pack_tensors_of(request->pack)[job->tensor_index]
				.extent_index;
		unit_homes[pack_extents_of(request->pack)[extent].unit_index] =
			job->card - model->stages[job->card]->description.rank;
	}
	*model_out = model;
	return status;
}

MUST_CHECK result_status
ds41f_tensor_load(struct ds41f_tp2_model *model,
		  const struct model_tensor_load_request *request)
{
	result_status status =
		request->elastic_sessions &&
				(request->backend->card_open_elastic == NULL ||
				 request->granule_bytes_out == NULL) ?
			STATUS_UNSUPPORTED :
			STATUS_OK;
	if (status == STATUS_OK && model->description.sum_card)
		status = ds41f_sum_plan(model, request, ds41f_tp_sum_card);
	/* the elastic pool's: each card's growing session ranges, every slot of them */
	struct session_range *const ranges =
		request->elastic_sessions && status == STATUS_OK ?
			calloc((size_t)DS41F_MOST_SESSION_RANGES,
			       sizeof(*ranges)) :
			NULL;
	uint64_t (*const growing)[BACKEND_EXTENT_WORDS] =
		ranges != NULL ? calloc((size_t)DS41F_MOST_SESSION_RANGES,
					sizeof(*growing)) :
				 NULL;
	status = request->elastic_sessions && growing == NULL &&
				 status == STATUS_OK ?
			 STATUS_OUT_OF_MEMORY :
			 status;
	const uint32_t range_count =
		growing != NULL ?
			ds41f_session_ranges_make(model->canonical, ranges) :
			0;
	TIMER_BEGIN(tp_card_open);
	for (uint32_t card = 0;
	     card < request->card_count && status == STATUS_OK; card++) {
		const uint64_t bytes =
			model->canonical->cards[card].arena_byte_count;
		const uint32_t growing_count =
			growing != NULL ?
				ds41f_tp2_growing_extents(model->canonical,
							  ranges, range_count,
							  card, growing) :
				0;
		if (request->elastic_sessions)
			(void)fprintf(request->out,
				      "TP card %" PRIu32 " backend=%" PRIu32
				      " arena=%" PRIu64
				      " bytes (elastic; the fit leaves %" PRIu64
				      " MiB free before the step graphs)\n",
				      card, request->card_order[card], bytes,
				      model->fit_free_bytes[card] /
					      BYTES_PER_MIB);
		else
			(void)fprintf(request->out,
				      "TP card %" PRIu32 " backend=%" PRIu32
				      " arena=%" PRIu64 " bytes\n",
				      card, request->card_order[card], bytes);
		status =
			request->elastic_sessions ?
				request->backend->card_open_elastic(
					request->card_order[card], bytes,
					(const uint64_t (*)[BACKEND_EXTENT_WORDS])
						growing,
					growing_count,
					&request->granule_bytes_out[card],
					&request->cards[card]) :
				request->backend->card_open(
					request->card_order[card], bytes,
					&request->cards[card]);
	}
	TIMER_END(tp_card_open);
	free(growing);
	free(ranges);
	struct ds41f_tp2_model_load_request load = {
		.external_host_extents = request->external_host_extents,
		.backend = request->backend,
		.cards = request->cards,
		.storage = request->storage,
		.reader = request->reader,
		.wait_limit_nanoseconds = request->wait_limit_nanoseconds,
		.load_threads = request->load_threads,
		.load_reads_per_copy = request->load_reads_per_copy,
		.load_host_reads_per_copy = request->load_host_reads_per_copy,
		.load_host_threads = request->load_host_threads,
		.load_copy_split = request->load_copy_split,
		.load_piece_bytes = request->load_piece_bytes
	};
	if (request->load_copy_weights != NULL)
		memcpy(load.load_copy_weights, request->load_copy_weights,
		       sizeof(load.load_copy_weights));
	TIMER_BEGIN(tp_peer_qualify);
	status = status != STATUS_OK ?
			 status :
			 ds41f_tp2_peer_qualify(model, request->backend,
						request->cards,
						request->wait_limit_nanoseconds,
						load.qualified_writer_masks);
	TIMER_END(tp_peer_qualify);
	status = status != STATUS_OK ? status :
				       ds41f_tp2_model_load(model, &load);
	if (status == STATUS_OK && model->description.sum_card)
		status = ds41f_sum_open(model, request, ds41f_tp_sum_card);
	if (status == STATUS_OK && ds41f_tp_sum_1024 != 0)
		status = ds41f_sum_smaller(
			model->sum, DS41F_PREFILL_SCHEDULING_DEFAULT_WIDE_ROWS);
	status = status != STATUS_OK ?
			 status :
			 ds41f_tp2_model_front_end_match(model, request->tables,
							 request->table_bytes);
	if (status == STATUS_OK)
		(void)fprintf(request->out,
			      "TP load: source=%" PRIu64 " uploaded=%" PRIu64
			      " host=%" PRIu64 " bytes; tensors=%" PRIu32
			      " verified_extents=%" PRIu32 "+%" PRIu32 "\n",
			      model->gpu_result.source_bytes_read,
			      model->gpu_result.uploaded_bytes,
			      model->host_bytes,
			      model->gpu_result.tensors_uploaded,
			      model->gpu_result.extents_verified,
			      model->host_result.extents_verified);
	if (status == STATUS_OK && model->description.embedding_in_host)
		(void)fprintf(
			request->out,
			"TP embedding: one copy of %" PRIu64
			" MiB in page-locked host memory, which every card reads over the bus\n",
			model->embedding_result.requested_bytes /
				BYTES_PER_MIB);
	if (status == STATUS_OK && ds41f_prefill_row_owners != 0)
		(void)fprintf(
			request->out, "TP prompt fronts: %s\n",
			model->row_attention != NULL ?
				"every card holds all attention weights of the lower layers" :
				"not in this start, which needs a serve of four 1M sessions with --wide_rows=2048, "
				"without images, and room on every card: ordinary prompt chunks");
	if (status == STATUS_OK && model->description.index_key_shares)
		(void)fprintf(
			request->out,
			"TP index keys: a quarter of the pooled layers' on every card, the cards' picks exchanged\n");
	/* --fitq_shared_operand_rows: the FITQ layers whose routed gate and up suh all match take the shared operand
	 * rows, the others the per-pair ones (ds41f_tp_model.c) */
	if (status == STATUS_OK && model->fitq_layers_compared != 0)
		(void)fprintf(
			request->out,
			"TP FITQ shared operand rows: %" PRIu32 " of %" PRIu32
			" FITQ layers (their routed gate and up suh all equal; the others per pair), %" PRIu32
			" with one suh a card\n",
			model->fitq_shared_suh_layers,
			model->fitq_layers_compared,
			model->fitq_one_suh_layers);
	/* --fitq_prefill_form=1: the layers whose prefill TC MoE takes INT8 operands (ds41f_program_experts.c) */
	if (status == STATUS_OK &&
	    model->description.tcp_form == EXL3_TC_FORM_I8X2)
		(void)fprintf(request->out,
			      "TP FITQ prefill operands: I8X2 on %" PRIu32
			      " layers, in calls of 65 to %u rows\n",
			      model->description.fitq_k_order ==
					      EXL3_TC_LANE_STREAM ?
				      model->fitq_shared_suh_layers :
				      0u,
			      EXL3_TCP_CHUNK_ROWS);
	/* --exl3_prefill_form=1: the mul1 layers, whose experts are one width a rank */
	if (status == STATUS_OK &&
	    model->description.exl3_tcp_form == EXL3_TC_FORM_I8X2 &&
	    model->description.exl3_tc_moe) {
		uint32_t mul1_layers = 0;
		for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
			mul1_layers +=
				ds41f_exl3_layer(model->views[0], layer) &&
						model->views[0]->exl3_codebook
								[layer] ==
							EXL3_CODEBOOK_MUL1 ?
					1u :
					0u;
		(void)fprintf(request->out,
			      "TP EXL3 prefill operands: I8X2 on %" PRIu32
			      " layers, in the chunk programs\n",
			      mul1_layers);
	}
	/* per card: the sum over its loaded ranges of their on-card digests at their offsets (tp_load.h) */
	for (uint32_t card = 0;
	     card < request->card_count && status == STATUS_OK; card++)
		(void)fprintf(request->out, "%s %016" PRIx64 "%s",
			      card == 0 ? "TP load receipts:" : "",
			      model->gpu_result.card_receipts[card],
			      card + 1 == request->card_count ? "\n" : "");
	for (uint32_t copy = 0;
	     copy < request->copy_count && status == STATUS_OK &&
	     request->load_threads != 0;
	     copy++) {
		const struct tp_load_copies *const copies = &model->copies;
		(void)fprintf(
			request->out,
			"TP load copy %" PRIu32
			": %.2f GB in %.2f s busy (%.2f GB/s), %" PRIu32
			" failed reads\n",
			copy,
			(double)copies->delivered_bytes[copy] / BYTES_PER_GB,
			(double)copies->busy_nanoseconds[copy] /
				TP_LOAD_NANOSECONDS_PER_SECOND,
			copies->busy_nanoseconds[copy] != 0 ?
				(double)copies->delivered_bytes[copy] /
					(double)copies->busy_nanoseconds[copy] :
				0.0,
			copies->failed_reads[copy]);
	}
	/* what each copy delivered to each role: under the default split a copy serves the other role once its own
	 * has claimed its last read (tp_load.h) */
	for (uint32_t copy = 0;
	     copy < request->copy_count && status == STATUS_OK &&
	     request->load_threads != 0;
	     copy++) {
		const struct tp_load_copies *const copies = &model->copies;
		(void)fprintf(
			request->out,
			"%scopy %" PRIu32 " host %.2f cards %.2f GB%s",
			copy == 0 ? "TP load roles: " : "", copy,
			(double)copies->role_delivered_bytes[TP_LOAD_ROLE_HOST]
							    [copy] /
				BYTES_PER_GB,
			(double)copies->role_delivered_bytes[TP_LOAD_ROLE_CARDS]
							    [copy] /
				BYTES_PER_GB,
			copy + 1u == request->copy_count ? "" : "; ");
		if (copy + 1u == request->copy_count)
			(void)fprintf(request->out, "; split %" PRIu32 "\n",
				      request->load_copy_split);
	}
	return status;
}
