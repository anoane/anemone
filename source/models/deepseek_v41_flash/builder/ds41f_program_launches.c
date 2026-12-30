/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_program_launches.c: segments, hand-offs, copies, slices, dense shards, quantise, trunk, groups
 * product, site
 * front.
 */
#include "common/checked_size.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_layer.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_program.h"
#include "models/model_registry.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "models/deepseek_v41_flash/attention/ds41f_attention_core.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_output.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state.h"
#include "models/deepseek_v41_flash/linear/ds41f_linear_records.h"
#include "engine/backend/fill_records.h"
#include "engine/library/bf16_linear/dense_linear.h"
#include "models/deepseek_v41_flash/official/ds41f_official_hc.h"
#include "models/deepseek_v41_flash/official/ds41f_official_reference.h"
#include "engine/library/bf16_linear/dense_stream_records.h"
#include "models/deepseek_v41_flash/draft/ds41f_dspark.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_draft_share_records.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_rows.h"
#include "engine/backend/copy_records.h"
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "engine/library/exl3/exl3.h"
#include "engine/library/exl3/exl3_tc.h"
#include "engine/library/exl3/exl3_tp.h"
#include "engine/library/fitq2/fitq2_dense.h"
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

#include "ds41f_builder.h"
#include "ds41f_program_internal.h"

/* a widened slice count above the most is halved until it fits */
#define SLICE_HALVING 2u
uint32_t ds41f_copied_row_bytes(const struct ds41f_plan *plan, uint32_t array)
{
	const uint32_t bytes[DS41F_COPIED_ARRAYS] = {
		DS41F_SELECTION_ROW_BYTES,
		DS41F_POOL_ENTRY_BYTES(plan->pool_records),
		DS41F_KEY_ENTRY_BYTES(plan->key_records),
		DS41F_CANDIDATES_ROW_BYTES
	};
	return bytes[array];
}
const struct linear_range ds41f_no_range = { 0, 0 };
#define EXL3_ATTENTION_SLICES 4u

/* The card's launches from first_launch on as a segment of layer; none, no segment. A full table takes none and marks
 * the program (ds41f_records_kept). */
void ds41f_segment_add(struct ds41f_builder *b, uint32_t layer,
		       uint32_t first_launch)
{
	struct execution_program *const program = &b->made->program;
	const uint32_t count =
		b->made->cards[b->card].launch_count - first_launch;
	if (count == 0)
		return;
	if (program->segment_count >= DS41F_MOST_SEGMENTS) {
		b->has_lost_record = true;
		return;
	}
	b->made->segments[program->segment_count++] =
		(struct segment_record){ b->card,      b->stage, layer,
					 first_launch, count,	 0 };
}

/* A hand-off from the builder's card to card to, behind the last segment (model_program.h). A full table, or no segment
 * to stand behind, takes none and marks the program (ds41f_records_kept). */
void ds41f_hand_off(struct ds41f_builder *b, uint32_t to,
		    uint64_t source_offset, uint64_t destination_offset,
		    uint32_t byte_count, uint32_t entry_ratio,
		    uint64_t session_stride)
{
	struct execution_program *const program = &b->made->program;
	if (program->hand_off_count >= DS41F_MOST_HAND_OFFS ||
	    program->segment_count == 0) {
		b->has_lost_record = true;
		return;
	}
	b->made->hand_offs[program->hand_off_count++] =
		(struct hand_off_record){ source_offset,
					  destination_offset,
					  session_stride,
					  byte_count,
					  entry_ratio,
					  b->card,
					  to,
					  program->segment_count - 1u,
					  0 };
}

/* A program without one of its segments or hand-offs would run, and a later card would read stale rows: refused. */
result_status ds41f_records_kept(const struct ds41f_builder *b)
{
	if (!b->has_lost_record)
		return DS41F_OK;
	LOG_ERROR(
		"program_prepare: a program of %u rows needs more than %u segments or %u hand-offs",
		b->program_rows, DS41F_MOST_SEGMENTS, DS41F_MOST_HAND_OFFS);
	return STATUS_INVALID_ARGUMENT;
}

/* Behind the last segment: of the copied arrays (a bit each, COPIED_ARRAYS' order) the selection of an index
 * layer,
 * the new pool entries and keys of a source, the candidates of the candidate source, to every other card that holds
 * a copy: 16 arrays of the model at most, each to at most every other card. */
void ds41f_copies_hand_off(struct ds41f_builder *b, uint32_t layer,
			   uint32_t copied)
{
	const struct ds41f_plan *const plan = b->plan;
	const struct ds41f_card *const from = &plan->cards[b->card];
	const uint32_t ratio = (DS41F_POOLED_LAYERS >> layer & 1u) != 0 ?
				       DS41F_POOLED_RATIO :
				       DS41F_DIRECT_RATIO;
	const bool is_source = (DS41F_SOURCE_LAYERS >> layer & 1u) != 0;
	const bool writes[DS41F_COPIED_ARRAYS] = {
		(DS41F_INDEX_LAYERS >> layer & 1u) != 0, is_source, is_source,
		layer == DS41F_CANDIDATE_SOURCE
	};
	const uint64_t sources[DS41F_COPIED_ARRAYS] = {
		from->selection_offset[layer], from->pool_offset[layer],
		from->key_tiles_offset[layer],
		from->array_offset[DS41F_ARRAY_CANDIDATES]
	};
	const uint64_t strides[DS41F_COPIED_ARRAYS] = {
		0, plan->pool_session_bytes[layer],
		plan->key_session_bytes[layer], 0
	};
	for (uint32_t to = 0; to < plan->card_count; to++) {
		const struct ds41f_card *const copy = &plan->cards[to];
		const uint64_t copies[DS41F_COPIED_ARRAYS] = {
			copy->selection_offset[layer], copy->pool_offset[layer],
			copy->key_tiles_offset[layer],
			copy->array_offset[DS41F_ARRAY_CANDIDATES]
		};
		for (uint32_t array = 0;
		     array < DS41F_COPIED_ARRAYS && to != b->card; array++) {
			if (writes[array] && (copied >> array & 1u) != 0 &&
			    copies[array] != PROGRAM_NOWHERE) {
				ds41f_hand_off(
					b, to, sources[array], copies[array],
					ds41f_copied_row_bytes(plan, array),
					strides[array] == 0 ? 0 : ratio,
					strides[array]);
			}
		}
	}
}

/* trunk_shape_slices: a thin step's trunk product on a CMP at the slice count measured fastest for its TP4 shard
 * shape
 * (trunk01, the GNmac port: cold weights, 1-8 rows); the exact profile's ordered chains give every output the reference
 * chain at any count, so only the time changes. Other shapes, wide steps and cards keep `fallback`. */
struct tp_shape_slice {
	uint32_t output_size, input_size, slice_count;
};
static const struct tp_shape_slice tp_shape_slices_measured[] = {
	/* trunk01, us at 6 rows: S=4 -> chosen */
	{ 1280, 5120, 8 }, /* wq_a 26.6 -> 21.5 */
	{ 512, 5120, 16 }, /* wkv 25.6 -> 15.4 */
	{ 8192, 1280, 4 }, /* wq_b shard 19.5 (fastest at 4) */
	{ 2048, 4096, 8 }, /* wo_a shard 16.4 -> 13.3 */
	{ 5120, 2048, 4 }, /* wo_b shard 20.5 (fastest at 4) */
	{ 4096, 1280, 4 }, /* indexer wq_b 14.3 (fastest at 4) */
};
static uint32_t tp_shape_slices(const struct ds41f_builder *b,
				const struct matrix_shape_record *shape,
				uint32_t fallback)
{
	if (b->tensor_layer == NULL || !b->tensor_layer->trunk_shape_slices ||
	    b->rows > LINEAR_MAXIMUM_ROWS ||
	    b->arithmetic_class != ARITHMETIC_CLASS_SM_80)
		return fallback;
	for (uint32_t row = 0;
	     row < sizeof(tp_shape_slices_measured) /
			   sizeof(tp_shape_slices_measured[0]);
	     row++)
		if (tp_shape_slices_measured[row].output_size ==
			    shape->output_size &&
		    tp_shape_slices_measured[row].input_size ==
			    shape->input_size)
			return tp_shape_slices_measured[row].slice_count;
	return fallback;
}

MUST_CHECK result_status ds41f_slices_of(
	const struct ds41f_builder *b, enum linear_family_code family,
	const struct matrix_shape_record *shape, uint32_t *slice_count_out)
{
	if (b->tensor_layer != NULL && !b->tensor_layer->exact_output_shards &&
	    ((shape->output_size == DS41F_HEADS_VALUE * DS41F_HEAD_DIMS /
					    b->tensor_layer->rank_count &&
	      shape->input_size == DS41F_QUERY_RANK) ||
	     (shape->output_size ==
		      DS41F_WIDEST_ROW / b->tensor_layer->rank_count &&
	      shape->input_size == DS41F_HEADS_VALUE * DS41F_HEAD_DIMS /
					   DS41F_OUTPUT_GROUPS) ||
	     (shape->output_size == DS41F_HIDDEN &&
	      shape->input_size ==
		      DS41F_WIDEST_ROW / b->tensor_layer->rank_count) ||
	     family == LINEAR_FAMILY_EXPERT_GATE_UP ||
	     family == LINEAR_FAMILY_EXPERT_DOWN)) {
		*slice_count_out =
			family == LINEAR_FAMILY_EXPERT_GATE_UP ||
					family == LINEAR_FAMILY_EXPERT_DOWN ?
				b->tensor_slices :
				tp_shape_slices(b, shape, b->tensor_slices);
		return DS41F_OK;
	}
	return linear_default_slice_count(b->plan->limits.linear_profile,
					  b->plan->limits.linear_order, family,
					  shape, b->arithmetic_class,
					  slice_count_out);
}

/* engram_split: a rank's rows of the n-gram kernels' matrix, its stream's key and the value (ds41f_plan.h). */
static bool is_engram_part(const struct ds41f_builder *b,
			   const struct ds41f_tensor *tensor)
{
	if (b->tensor_layer == NULL || !b->plan->engram_split)
		return false;
	const struct ds41f_tensor *const local =
		b->plan->layer_tensors[b->tensor_layer->layer_index];
	return tensor == &local[DS41F_TENSOR_ENGRAM] ||
	       tensor == &local[DS41F_TENSOR_ENGRAM_VALUE];
}

/* exact_dense (ds41f_tp_stage.h): wq_b, wo_a and wo_b are output-axis shards of a full matrix. */
static bool is_dense_shard(const struct ds41f_builder *b,
			   const struct ds41f_tensor *tensor)
{
	if (b->tensor_layer == NULL || !b->tensor_layer->exact_dense)
		return false;
	const struct ds41f_tensor *const local =
		b->plan->layer_tensors[b->tensor_layer->layer_index];
	return tensor == &local[DS41F_TENSOR_QUERY_UP] ||
	       tensor == &local[DS41F_TENSOR_OUTPUT_GROUPS] ||
	       tensor == &local[DS41F_TENSOR_OUTPUT];
}

/* A dense shard's slice count, or an n-gram part's: the full shape's measured count times the ranks, at most the
 * stamped maximum and the loads of a row (the class-80 exact profile's ordered slices give every output the reference
 * chain at any count, linear.c); the wide form is the full shape's. */
MUST_CHECK static result_status
dense_shard_matrix(const struct ds41f_builder *b,
		   enum linear_family_code family, bool is_engram,
		   struct linear_matrix *matrix_out)
{
	const struct program_limits *const limits = &b->plan->limits;
	struct matrix_shape_record full = matrix_out->shape;
	full.output_size =
		is_engram ? DS41F_ENGRAM_ROWS_PROJECTION :
			    full.output_size * b->tensor_layer->rank_count;
	if (b->rows > LINEAR_MAXIMUM_ROWS)
		return linear_default_wide_form(limits->linear_profile,
						limits->linear_order, family,
						&full, b->arithmetic_class,
						&matrix_out->slice_count,
						&matrix_out->wide_form);
	uint32_t slices = 0;
	const result_status status = linear_default_slice_count(
		limits->linear_profile, limits->linear_order, family, &full,
		b->arithmetic_class, &slices);
	if (status != DS41F_OK)
		return status;
	uint32_t widened = slices * b->tensor_layer->rank_count;
	const uint32_t loads =
		matrix_out->shape.input_size / LINEAR_VALUES_PER_LOAD;
	while (widened > LINEAR_MAXIMUM_SLICES || widened > loads)
		widened /= SLICE_HALVING;
	matrix_out->slice_count = widened > slices ? widened : slices;
	matrix_out->wide_form = LINEAR_WIDE_GROUP_BLOCKS;
	return DS41F_OK;
}

/* A matrix of the layer for the rows the next launches take: its default count, or above a slab's rows the count and
 * form of its wide launches (linear.h: the fastest measured, the same bits). */
MUST_CHECK result_status ds41f_matrix_of(const struct ds41f_builder *b,
					 const struct ds41f_tensor *tensor,
					 enum linear_family_code family,
					 struct linear_matrix *matrix_out)
{
	const struct program_limits *const limits = &b->plan->limits;
	*matrix_out = (struct linear_matrix){
		tensor->stored, tensor->shape, tensor->weight_format, 0, 0, 0
	};
	if (ds41f_fitq2_matrix(tensor)) {
		matrix_out->slice_count = 1; /* its sums are whole numbers */
		return DS41F_OK;
	}
	const bool is_engram = is_engram_part(b, tensor);
	if (is_engram || is_dense_shard(b, tensor))
		return dense_shard_matrix(b, family, is_engram, matrix_out);
	if (b->tensor_layer != NULL && !b->tensor_layer->exact_output_shards) {
		const struct ds41f_tensor *const local =
			b->plan->layer_tensors[b->tensor_layer->layer_index];
		if (tensor == &local[DS41F_TENSOR_SHARED_GATE] ||
		    tensor == &local[DS41F_TENSOR_SHARED_UP] ||
		    tensor == &local[DS41F_TENSOR_SHARED_DOWN]) {
			matrix_out->slice_count = b->tensor_slices;
			matrix_out->wide_form = LINEAR_WIDE_GROUP_BLOCKS;
			return DS41F_OK;
		}
	}
	if (b->rows > LINEAR_MAXIMUM_ROWS && b->tensor_layer != NULL) {
		matrix_out->wide_form = LINEAR_WIDE_GROUP_BLOCKS;
		return ds41f_slices_of(b, family, &tensor->shape,
				       &matrix_out->slice_count);
	}
	return b->rows <= LINEAR_MAXIMUM_ROWS ?
		       ds41f_slices_of(b, family, &tensor->shape,
				       &matrix_out->slice_count) :
		       linear_default_wide_form(limits->linear_profile,
						limits->linear_order, family,
						&tensor->shape,
						b->arithmetic_class,
						&matrix_out->slice_count,
						&matrix_out->wide_form);
}

/* A product of dense_linear.h; its weights are float32 where the tensor holds 4 bytes a weight, else bfloat16. */
/* The step rows of the selected rows for a cone (relaxed_linear.h, dense_linear.h), from its first row: the step
 * area's lie first_row rows in already (a chunk array), a half's view holds the half's rows from its first; false for
 * a slab's view or the draft's step. */
static bool cone_step_of(const struct ds41f_builder *b,
			 struct linear_range *step_out)
{
	if (b->reads_draft_step ||
	    (b->view != 0 &&
	     (b->view != b->chunk_view || b->first_row < b->chunk_first)))
		return false;
	const uint64_t into =
		b->view != 0 ? (uint64_t)(b->first_row - b->chunk_first) *
				       STEP_ROW_BYTES_VALUE :
			       0u;
	*step_out =
		(struct linear_range){ DS41F_ARRAY(STEP).byte_offset + into,
				       STEP_BLOCK_BYTES_VALUE +
					       (uint64_t)b->rows *
						       STEP_ROW_BYTES_VALUE };
	return true;
}

/* The rows of a router's product at which DS41F_KERNEL_DENSE_ROUTER was measured faster than 64 outputs a block: a
 * rank's share of a half of 512 or 1,024 rows, a pipeline's chunk. */
static bool router_rows_measured(uint32_t rows)
{
	static const uint32_t measured[] = { 128u, 256u, 1024u };
	const uint32_t count = sizeof(measured) / sizeof(measured[0]);
	uint32_t index = 0;
	while (index < count && measured[index] != rows)
		index++;
	return index < count;
}

/* Reuse the checked dense launch and append its reduction. Each rank computes all rows. */
MUST_CHECK static result_status prompt_router(struct ds41f_builder *b,
					      struct kernel_launch *launch,
					      uint64_t weights, uint64_t input,
					      uint64_t output)
{
	const struct linear_range scratch =
		b->plan->cards[b->card].math_workspace;
	if (scratch.byte_count < DS41F_ROUTE_SCRATCH(b->rows) ||
	    scratch.byte_offset > b->arena ||
	    scratch.byte_count > b->arena - scratch.byte_offset ||
	    ds41f_slots(b, 1) == NULL)
		return STATUS_INVALID_ARGUMENT;
	const bool tall = b->rows > DS41F_ROUTE_SMALL &&
			  b->rows % DS41F_ROUTE_TALL == 0;
	const uint32_t m = tall ? DS41F_ROUTE_TALL : DS41F_MATH_ROWS;
	const uint32_t parts = b->rows <= DS41F_ROUTE_SHORT ?
				       DS41F_ROUTE_SHORT_PARTS :
				       DS41F_ROUTE_PARTS;
	const struct ds41f_math_arguments a = { weights, input,
						output,	 scratch.byte_offset,
						b->rows, parts };
	prepare_launch_fill(launch, tall ? b->math_tall : b->math_small,
			    b->rows / m,
			    DS41F_EXPERTS / DS41F_ROUTE_OUTPUTS * parts,
			    DS41F_MATH_THREADS, 0, &a, sizeof(a));
	prepare_launch_fill(launch + 1, b->math_reduce,
			    b->rows * DS41F_EXPERTS / DS41F_ROUTE_THREADS, 1,
			    DS41F_ROUTE_THREADS, 0, &a, sizeof(a));
	return DS41F_OK;
}

/* Replace the checked site product. Scratch is private to the card. In split_layer only a peer
 * sum runs beside this half, never another site. The finish writes the ordinary mix array. */
MUST_CHECK static result_status prompt_mix(struct ds41f_builder *b,
					   struct kernel_launch *launch,
					   uint64_t weights, uint64_t input,
					   uint64_t output)
{
	const struct linear_range scratch =
		b->plan->cards[b->card].math_workspace;
	if (scratch.byte_count < DS41F_MIX_SCRATCH(b->rows) ||
	    scratch.byte_offset > b->arena ||
	    scratch.byte_count > b->arena - scratch.byte_offset ||
	    ds41f_slots(b, DS41F_MIX_EXTRA_LAUNCHES) == NULL)
		return STATUS_INVALID_ARGUMENT;
	const struct ds41f_math_arguments a = { weights, input,
						output,	 scratch.byte_offset,
						b->rows, 0 };
	prepare_launch_fill(launch, b->math_expand,
			    DS41F_MIX_WEIGHTS / DS41F_EXPAND_THREADS, 1,
			    DS41F_EXPAND_THREADS, 0, &a, sizeof(a));
	prepare_launch_fill(launch + 1, b->math_mix, b->rows / DS41F_MATH_ROWS,
			    DS41F_MIX_SLICES, DS41F_MATH_THREADS, 0, &a,
			    sizeof(a));
	prepare_launch_fill(launch + DS41F_MIX_EXTRA_LAUNCHES, b->math_finish,
			    b->rows / DS41F_MIX_FINISH_ROWS, 1,
			    DS41F_EXPAND_THREADS, 0, &a, sizeof(a));
	return DS41F_OK;
}

/* A dense product; with cone_layer (a full program's decoder layer) and a wide launch, DENSE_CONE_ROWS. */
MUST_CHECK result_status ds41f_dense_cone(struct ds41f_builder *b,
					  const struct ds41f_tensor *weights,
					  struct linear_range rows,
					  struct linear_range output,
					  uint32_t output_type, uint32_t flags,
					  float output_scale,
					  uint32_t cone_layer)
{
	const struct matrix_shape_record *const shape = &weights->shape;
	const bool is_float32 =
		weights->stored.byte_count ==
		linear_sums_byte_count(shape->output_size, shape->input_size);
	struct linear_range step = (flags & DENSE_STEP_ROWS) != 0 ?
					   DS41F_ARRAY(STEP) :
					   ds41f_no_range;
	const bool cone = cone_layer != 0 && b->rows > LINEAR_MAXIMUM_ROWS &&
			  (flags & DENSE_STEP_ROWS) == 0 &&
			  cone_step_of(b, &step);
	const struct dense_linear_description description = {
		weights->stored,
		rows,
		output,
		step,
		shape->output_size,
		shape->input_size,
		b->rows,
		is_float32 ? DS41F_ELEMENT_F32 : DS41F_ELEMENT_BF16,
		output_type,
		flags | (cone ? DENSE_CONE_ROWS : 0u),
		output_scale,
		(flags & DENSE_ROW_SCALE) != 0 ? DS41F_NORM_EPSILON : 0.0f,
		cone ? cone_layer : 0u,
		DS41F_CONE_FIRST_LAYER,
		DS41F_CONE_LAYER_COUNT
	};
	struct kernel_launch *const launch = ds41f_slots(b, 1);
	const result_status status =
		dense_linear_prepare(&description, b->arena, &b->dense, launch);
	if (status == DS41F_OK && b->math_small != BACKEND_NO_KERNEL &&
	    b->rows % DS41F_MATH_ROWS == 0 && !is_float32 && flags == 0 &&
	    shape->input_size == DS41F_HIDDEN &&
	    shape->output_size == DS41F_EXPERTS &&
	    output_type == DS41F_ELEMENT_F32 && output_scale == 1.0f)
		return prompt_router(b, launch, weights->stored.byte_offset,
				     rows.byte_offset, output.byte_offset);
	if (status == DS41F_OK && flags == DENSE_ROW_SCALE && is_float32 &&
	    output_type == DS41F_ELEMENT_F32 &&
	    shape->input_size == DS41F_HIDDEN * DS41F_STREAMS &&
	    shape->output_size == DS41F_MIXES) {
		if (b->math_mix != BACKEND_NO_KERNEL &&
		    b->rows % DS41F_MATH_ROWS == 0 && output_scale == 1.0f)
			return prompt_mix(b, launch,
					  weights->stored.byte_offset,
					  rows.byte_offset, output.byte_offset);
		if (b->mix_kernel != BACKEND_NO_KERNEL &&
		    b->rows == DS41F_PROMPT_ROWS) {
			launch->kernel = b->mix_kernel;
			launch->grid[0] = DS41F_MIXES / DS41F_MIX_BLOCK_OUTPUTS;
			launch->grid[1] = b->rows / DS41F_MIX_BLOCK_ROWS;
		}
	}
	if (status == DS41F_OK &&
	    b->staged_router_kernel != BACKEND_NO_KERNEL &&
	    launch->kernel ==
		    b->dense.staged_products[DENSE_STAGED_WIDTHS - 1u] &&
	    shape->input_size == DS41F_HIDDEN &&
	    shape->output_size == DS41F_EXPERTS &&
	    output_type == DS41F_ELEMENT_F32 && router_rows_measured(b->rows)) {
		launch->kernel = b->staged_router_kernel;
		launch->grid[0] = DS41F_EXPERTS / DS41F_DENSE_ROUTER_OUTPUTS;
	}
	if (status == DS41F_OK)
		ds41f_step_shell_dense(b, &description, launch);
	if (status == DS41F_OK &&
	    DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0 &&
	    shape->input_size == DS41F_HIDDEN &&
	    shape->output_size == DS41F_HEAD_DIMS && flags == 0) {
		launch->kernel = is_float32 ? b->official.projection_float32 :
					      b->official.projection_bfloat16;
		launch->grid[0] = shape->output_size /
				  DS41F_OFFICIAL_PROJECTION_OUTPUTS_VALUE;
		launch->grid[1] = launch->grid[LAUNCH_DIMENSIONS - 1u] = 1;
		launch->block[0] = DS41F_OFFICIAL_PROJECTION_OWNERS_VALUE;
		launch->block[1] = DS41F_OFFICIAL_PROJECTION_OUTPUTS_VALUE;
		launch->block[LAUNCH_DIMENSIONS - 1u] = 1;
		launch->dynamic_shared_byte_count = 0;
	}
	return status;
}

MUST_CHECK result_status ds41f_dense(struct ds41f_builder *b,
				     const struct ds41f_tensor *weights,
				     struct linear_range rows,
				     struct linear_range output,
				     uint32_t output_type, uint32_t flags,
				     float output_scale)
{
	return ds41f_dense_cone(b, weights, rows, output, output_type, flags,
				output_scale, 0);
}

MUST_CHECK result_status ds41f_quantize_into(struct ds41f_builder *b,
					     struct linear_range values,
					     uint32_t width,
					     struct linear_range codes,
					     struct linear_range exponents,
					     struct linear_range operands)
{
	const struct linear_quantize_description description = {
		values, codes, exponents, operands, width, b->rows
	};
	return linear_quantize_prepare(&description, b->arena, &b->linear,
				       ds41f_slots(b, 1));
}

MUST_CHECK result_status ds41f_quantize(struct ds41f_builder *b,
					struct linear_range values,
					uint32_t width)
{
	return ds41f_quantize_into(b, values, width, DS41F_ARRAY(ROW_CODES),
				   DS41F_ARRAY(ROW_EXPONENTS),
				   DS41F_ARRAY(ROW_OPERANDS));
}

/* trunk_cone_layer: a launch of the wide trunk form leaves the rows the engine's prefill cone marks past that
 * layer
 * (relaxed_linear.h; any other form computes every row), with the selection's step rows (cone_step_of); only on a
 * card of the relaxed module's class (card_select prepares b->relaxed there alone). */
MUST_CHECK result_status ds41f_trunk_cone_at(struct ds41f_builder *b,
					     struct kernel_launch *launch,
					     uint32_t cone_layer)
{
	struct linear_range step = ds41f_no_range;
	return cone_layer == 0 ||
			       b->arithmetic_class != ARITHMETIC_CLASS_SM_80 ||
			       !cone_step_of(b, &step) ?
		       DS41F_OK :
		       relaxed_trunk_cone_set(&b->relaxed, step, cone_layer,
					      DS41F_CONE_FIRST_LAYER,
					      DS41F_CONE_LAYER_COUNT, b->arena,
					      launch);
}

MUST_CHECK static result_status trunk_cone(struct ds41f_builder *b,
					   struct kernel_launch *launch)
{
	return ds41f_trunk_cone_at(b, launch, b->trunk_cone_layer);
}

/* y = W x of the quantized rows for one matrix, or for two in one launch (their slice counts must agree). */
MUST_CHECK result_status ds41f_trunk_of(
	struct ds41f_builder *b, struct linear_range codes,
	struct linear_range exponents, struct linear_range operands,
	const struct ds41f_tensor *first, struct linear_range first_output,
	const struct ds41f_tensor *second, struct linear_range second_output)
{
	struct linear_trunk_quantized_description description = {
		.codes = codes,
		.exponents = exponents,
		.operands = operands,
		.outputs = { first_output, second_output },
		.matrix_count = second == NULL ? 1u : LINEAR_MERGED_MATRICES,
		.row_count = b->rows
	};
	result_status status = ds41f_matrix_of(b, first, DS41F_TRUNK,
					       &description.matrices[0]);
	status = second == NULL ?
			 status :
			 DS41F_THEN(ds41f_matrix_of(b, second, DS41F_TRUNK,
						    &description.matrices[1]));
	const int32_t folds[LINEAR_MERGED_MATRICES] = {
		first->fold_reference,
		second == NULL ? 0 : second->fold_reference
	};
	struct kernel_launch *const launch = ds41f_slots(b, 1);
	if (DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0) {
		const bool native =
			b->arithmetic_class == ARITHMETIC_CLASS_SM_120_NATIVE &&
			second == NULL &&
			(first->shape.output_size ==
				 DS41F_HEADS_VALUE * DS41F_HEAD_DIMS ||
			 first->shape.input_size == DS41F_WIDEST_ROW);
		status = DS41F_THEN(ds41f_official_linear_quantized_prepare(
			&description, b->arena, &b->official.linear,
			native ? DS41F_OFFICIAL_LINEAR_NATIVE :
				 DS41F_OFFICIAL_LINEAR_PORTABLE,
			launch));
	} else {
		status = DS41F_THEN(linear_trunk_quantized_select_prepare(
			&description, b->arena, &b->linear, &b->relaxed,
			b->arithmetic_class, b->plan->limits.cmp_order, folds,
			launch));
		if (status == DS41F_OK)
			ds41f_step_shell_draft(b, launch);
	}
	status = DS41F_THEN(trunk_cone(b, launch));
	if (status == DS41F_OK &&
	    b->query_product_kernel != BACKEND_NO_KERNEL &&
	    launch->kernel ==
		    b->relaxed.ordered_wide_quantized[RELAXED_TILE_SMALL] &&
	    b->rows == DS41F_PROMPT_ROWS && second == NULL &&
	    first->shape.input_size == DS41F_QUERY_RANK &&
	    first->shape.output_size == DS41F_PROMPT_HEAD_VALUES)
		launch->kernel = b->query_product_kernel;
	return status;
}

MUST_CHECK result_status ds41f_trunk(struct ds41f_builder *b,
				     const struct ds41f_tensor *first,
				     struct linear_range first_output,
				     const struct ds41f_tensor *second,
				     struct linear_range second_output)
{
	return ds41f_trunk_of(b, DS41F_ARRAY(ROW_CODES),
			      DS41F_ARRAY(ROW_EXPONENTS),
			      DS41F_ARRAY(ROW_OPERANDS), first, first_output,
			      second, second_output);
}

static struct fitq2_dense_description
fitq2_description_of(const struct ds41f_builder *b,
		     const struct linear_trunk_bfloat16_description *product,
		     struct linear_range workspace, float step_floor)
{
	const struct matrix_shape_record *const shape = &product->matrix.shape;
	const struct fitq2_dense_description description = {
		.matrix = product->matrix.stored,
		.input_signs = { product->matrix.stored.byte_offset +
					 exl3_stored_suh_offset(
						 EXL3_CODEBOOK_FITQ2,
						 shape->input_size,
						 shape->output_size,
						 shape->bits_per_weight),
				 (uint64_t)shape->input_size *
					 EXL3_HALF_BYTES },
		.values = product->values,
		.workspace = workspace,
		.output = product->output,
		.inputs = shape->input_size,
		.outputs = shape->output_size,
		.segment_count = product->segment_count,
		.row_count = product->row_count,
		.code = shape->bits_per_weight - EXL3_FITQ2_FQ0P5,
		.step_floor = step_floor,
		.arithmetic_class = b->arithmetic_class,
		.is_plain = b->plan->fitq2_fast == 0
	};
	return description;
}

/* Every product of a FITQ 2.0 folder's matrix makes its own operands. In the quantized rows' array what else reads it
 * lies ahead of the layer's first one; the others are ds41f_site_workspace's and groups_workspace's
 * (ds41f_program_attention.c). */
MUST_CHECK result_status
ds41f_fitq2_product(struct ds41f_builder *b,
		    const struct linear_trunk_bfloat16_description *product,
		    struct linear_range workspace, float step_floor)
{
	const struct fitq2_dense_description description =
		fitq2_description_of(b, product, workspace, step_floor);
	struct kernel_launch launches[FITQ2_DENSE_LAUNCHES];
	uint32_t count = 0;
	result_status status =
		fitq2_dense_prepare(&description, b->arena, b->backend,
				    b->cards[b->card], launches, &count);
	for (uint32_t launch = 0; launch < count && status == DS41F_OK;
	     launch++)
		status = ds41f_put(b, &launches[launch]);
	return status;
}

MUST_CHECK result_status
ds41f_fitq2_gate_up(struct ds41f_builder *b,
		    const struct linear_trunk_bfloat16_description
			    products[DS41F_GATE_AND_UP],
		    struct linear_range workspace, float step_floor)
{
	const struct fitq2_dense_description up =
		fitq2_description_of(b, &products[1], workspace, step_floor);
	const struct fitq2_dense_pair pair = {
		.gate = fitq2_description_of(b, &products[0], workspace,
					     step_floor),
		.up_matrix = up.matrix,
		.up_input_signs = up.input_signs,
		.up_output = up.output,
		.counters = b->tensor_layer != NULL ?
				    b->tensor_layer->fitq2_counters :
				    b->plan->cards[b->card].fitq2_counters
	};
	struct kernel_launch launch;
	result_status status = DS41F_OK;
	if (up.code == pair.gate.code && fitq2_dense_pair_fits(&pair)) {
		status = fitq2_dense_pair_prepare(&pair, 0, b->arena,
						  b->backend, b->cards[b->card],
						  &launch);
		return DS41F_THEN(ds41f_put(b, &launch));
	}
	status = ds41f_fitq2_product(b, &products[0], workspace, step_floor);
	return DS41F_THEN(
		ds41f_fitq2_product(b, &products[1], workspace, step_floor));
}

/* Rule: a layer's products come ahead of its first span's queries or behind its last core, whose scratch lies over the
 * experts' workspace too (ds41f_plan.h, core_span_offset), and its experts behind both. */
struct linear_range ds41f_site_workspace(const struct ds41f_builder *b,
					 struct linear_range own)
{
	const struct linear_range experts =
		b->plan->cards[b->card].fitq2_workspace;
	return b->tensor_layer == NULL && b->rows > LINEAR_MAXIMUM_ROWS &&
			       experts.byte_count > own.byte_count ?
		       experts :
		       own;
}

/* Convert the rows in place at their last use. The old launch becomes the conversion, its copy the product. */
MUST_CHECK static result_status half_launches(struct ds41f_builder *b,
					      struct kernel_launch *launch,
					      uint32_t product, uint32_t width)
{
	/* Both launches keep the site's cone, branch and priority. The projection consumes the converted rows. */
	launch->kernel = product;
	const result_status placed = ds41f_put(b, launch);
	launch->kernel = b->groups_half_kernel;
	launch->grid[0] = DS41F_PROMPT_ROWS * width /
			  (DS41F_HALF_THREADS * DS41F_HALF_VALUES);
	launch->grid[1] = 1;
	launch->block[0] = DS41F_HALF_THREADS;
	launch->dynamic_shared_byte_count = 0;
	return placed;
}

/* Keep one expanded layer. The same compact matrix can serve both split halves and
 * the converted rows can be reused after each product. The graph only overlaps
 * the chain with a sum, never two products. */
MUST_CHECK static result_status
prompt_projection(struct ds41f_builder *b, struct kernel_launch *launch,
		  const struct linear_trunk_bfloat16_description *p)
{
	static const struct {
		uint32_t inputs, outputs, groups;
		uint64_t offset;
	} forms[DS41F_PROJECT_MATRICES] = {
		{ DS41F_QUERY_RANK, DS41F_RANK_HEAD_VALUES, 1, 0 },
		{ DS41F_GROUP_INPUTS, DS41F_RANK_GROUP_VALUES,
		  DS41F_PROJECT_GROUPS, DS41F_QB_BYTES },
		{ DS41F_RANK_GROUP_VALUES, DS41F_HIDDEN, 1,
		  DS41F_QB_BYTES + DS41F_OA_BYTES }
	};
	const uint32_t k = p->matrix.shape.input_size,
		       n = p->matrix.shape.output_size, g = p->segment_count;
	uint32_t i = 0;
	while (i < DS41F_PROJECT_MATRICES &&
	       (forms[i].inputs != k || forms[i].outputs != n ||
		forms[i].groups != g))
		i++;
	if (i == DS41F_PROJECT_MATRICES)
		return DS41F_OK;
	const struct ds41f_card *const card = &b->plan->cards[b->card];
	const struct linear_range w = card->math_weights,
				  x = card->math_workspace;
	if (w.byte_count < DS41F_PROJECT_BYTES || w.byte_offset > b->arena ||
	    w.byte_count > b->arena - w.byte_offset ||
	    x.byte_count < DS41F_PROJECT_VALUES(p->row_count) ||
	    x.byte_offset > b->arena || x.byte_count > b->arena - x.byte_offset)
		return STATUS_INVALID_ARGUMENT;
	const uint64_t from = p->matrix.stored.byte_offset;
	const bool expand = b->expanded_from[b->card][i] != from + 1u;
	const uint32_t pieces =
		(p->row_count + DS41F_PROJECT_LIMIT - 1u) / DS41F_PROJECT_LIMIT;
	if (ds41f_slots(b, pieces * DS41F_PROJECT_STEPS - (expand ? 0u : 1u)) ==
	    NULL)
		return STATUS_INVALID_ARGUMENT;
	struct ds41f_projection_arguments a = { from,
						p->values.byte_offset,
						p->output.byte_offset,
						w.byte_offset + forms[i].offset,
						x.byte_offset,
						0,
						k,
						n,
						g };
	if (expand) {
		prepare_launch_fill(launch++, b->math_weights,
				    n * k / DS41F_EXPAND_WEIGHTS, 1,
				    DS41F_EXPAND_THREADS, 0, &a, sizeof(a));
		b->expanded_from[b->card][i] = from + 1u;
	}
	for (uint32_t left = p->row_count; left != 0; left -= a.rows) {
		a.rows = left < DS41F_PROJECT_LIMIT ? left :
						      DS41F_PROJECT_LIMIT;
		prepare_launch_fill(launch++, b->math_values,
				    a.rows * g * k / DS41F_EXPAND_VALUES, 1,
				    DS41F_EXPAND_THREADS, 0, &a, sizeof(a));
		prepare_launch_fill(
			launch++, b->math_project,
			(a.rows + DS41F_PROJECT_ROWS - 1u) / DS41F_PROJECT_ROWS,
			n / DS41F_PROJECT_OUTPUTS, DS41F_MATH_THREADS,
			DS41F_PROJECT_SHARED, &a, sizeof(a));
		a.input += (uint64_t)a.rows * g * k * sizeof(uint16_t);
		a.output += (uint64_t)a.rows * n * sizeof(uint16_t);
	}
	return DS41F_OK;
}

static bool project_rows(const struct ds41f_builder *b,
			 const struct linear_trunk_bfloat16_description *p)
{
	return b->math_project != BACKEND_NO_KERNEL &&
	       b->tensor_layer != NULL && p->row_count % DS41F_MATH_ROWS == 0 &&
	       p->matrix.weight_format == WEIGHT_FORMAT_E4M3_SCALED;
}

/* Preserve the BF16 inputs of EXL3 attention, with the sibling's four ordered product slices. */
MUST_CHECK result_status ds41f_exl3_trunk_bfloat16(
	struct ds41f_builder *b, const struct ds41f_tensor *matrix,
	struct linear_range values, struct linear_range output, bool last_read)
{
	const struct linear_trunk_bfloat16_description description = {
		.matrix = { matrix->stored, matrix->shape,
			    matrix->weight_format,
			    tp_shape_slices(b, &matrix->shape,
					    EXL3_ATTENTION_SLICES),
			    0, LINEAR_WIDE_GROUP_BLOCKS },
		.values = values,
		.output = output,
		.row_count = b->rows,
		.segment_count = 1
	};
	if (ds41f_fitq2_matrix(matrix))
		return ds41f_fitq2_product(
			b, &description,
			ds41f_site_workspace(
				b, ds41f_scratch_range(
					   b, DS41F_ARRAY_ROW_OPERANDS)),
			0.0f);
	struct kernel_launch *const launch = ds41f_slots(b, 1);
	/* ordered_wide: more than 8 rows by the ordered wide form (the reference's bits at any row count, the tensor
     * cores) in place of the wide-four chains */
	const bool ordered =
		b->tensor_layer != NULL && b->tensor_layer->ordered_wide &&
		b->rows > LINEAR_MAXIMUM_ROWS && b->slab_count > 1u;
	const result_status status =
		ordered ? linear_trunk_bfloat16_select_prepare(
				  &description, b->arena, &b->linear,
				  &b->relaxed, b->arithmetic_class,
				  CMP_ORDER_REFERENCE, 0, launch) :
			  linear_trunk_bfloat16_prepare(&description, b->arena,
							&b->linear, launch);
	if (status == DS41F_OK)
		ds41f_trunk_mma_swap(b, launch, &matrix->shape);
	const result_status wide =
		status == DS41F_OK ?
			ds41f_trunk_mma_wide_rows(b, launch, &description) :
			status;
	const result_status prepared =
		wide == DS41F_OK ? trunk_cone(b, launch) : wide;
	if (prepared == DS41F_OK && project_rows(b, &description))
		return prompt_projection(b, launch, &description);
	if (prepared != DS41F_OK || !last_read ||
	    b->rank_query_kernel == BACKEND_NO_KERNEL ||
	    b->rows != DS41F_PROMPT_ROWS ||
	    launch->kernel !=
		    b->relaxed.ordered_wide_bfloat16[RELAXED_TILE_SMALL])
		return prepared;
	const uint32_t inputs = matrix->shape.input_size,
		       outputs = matrix->shape.output_size;
	if (inputs == DS41F_QUERY_RANK && outputs == DS41F_RANK_HEAD_VALUES)
		return half_launches(b, launch, b->rank_query_kernel, inputs);
	if (inputs == DS41F_RANK_GROUP_VALUES && outputs == DS41F_HIDDEN)
		return half_launches(b, launch, b->rank_output_kernel, inputs);
	return prepared;
}

/* The attention output's grouped product (wo_a, block-diagonal over the groups), trunk_mma where it applies. */
MUST_CHECK result_status
ds41f_groups_product(struct ds41f_builder *b,
		     const struct linear_trunk_bfloat16_description *groups,
		     struct linear_range workspace, int32_t fold_reference)
{
	if (groups->matrix.weight_format == WEIGHT_FORMAT_FITQ2)
		return ds41f_fitq2_product(b, groups, workspace, 0.0f);
	struct kernel_launch *const launch = ds41f_slots(b, 1);
	if (DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0)
		return ds41f_official_linear_woa_prepare(
			groups, b->arena, &b->official.linear, launch);
	const result_status status = linear_trunk_bfloat16_select_prepare(
		groups, b->arena, &b->linear, &b->relaxed, b->arithmetic_class,
		b->plan->limits.cmp_order, fold_reference, launch);
	if (status == DS41F_OK &&
	    b->plan->limits.cmp_order == CMP_ORDER_REFERENCE)
		ds41f_trunk_mma_swap(b, launch, &groups->matrix.shape);
	const result_status wide =
		status == DS41F_OK && b->plan->limits.cmp_order ==
					      CMP_ORDER_REFERENCE ?
			ds41f_trunk_mma_wide_rows(b, launch, groups) :
			status;
	if (wide != DS41F_OK)
		return wide;
	const result_status prepared = trunk_cone(b, launch);
	if (prepared == DS41F_OK && project_rows(b, groups))
		return prompt_projection(b, launch, groups);
	if (prepared != DS41F_OK ||
	    b->groups_product_kernel == BACKEND_NO_KERNEL ||
	    launch->kernel !=
		    b->relaxed.ordered_wide_bfloat16[RELAXED_TILE_SMALL] ||
	    b->rows != DS41F_PROMPT_ROWS ||
	    groups->segment_count != DS41F_OUTPUT_GROUPS ||
	    groups->matrix.shape.input_size != DS41F_GROUP_INPUTS ||
	    groups->matrix.shape.output_size != DS41F_WIDEST_ROW)
		return prepared;
	return half_launches(b, launch, b->groups_product_kernel,
			     DS41F_PROMPT_HEAD_VALUES);
}

/* A site's launches (ds41f_hyper_connection.h) for the rows the next launches take, into launches. */
MUST_CHECK result_status ds41f_site_prepare(struct ds41f_builder *b,
					    const struct ds41f_tensor *weights,
					    bool is_ffn,
					    struct kernel_launch *launches)
{
	const struct ds41f_hyper_site_description description = {
		DS41F_ARRAY(STREAMS),
		DS41F_ARRAY(CARRIED_PRE),
		DS41F_ARRAY(MIXES),
		is_ffn ? DS41F_WEIGHTS(FFN_MIX_SCALE)->stored :
			 DS41F_WEIGHTS(ATTENTION_MIX_SCALE)->stored,
		is_ffn ? DS41F_WEIGHTS(FFN_MIX_BASE)->stored :
			 DS41F_WEIGHTS(ATTENTION_MIX_BASE)->stored,
		is_ffn ? DS41F_WEIGHTS(FFN_NORM)->stored :
			 DS41F_WEIGHTS(ATTENTION_NORM)->stored,
		DS41F_ARRAY(POST),
		DS41F_ARRAY(COMB),
		DS41F_ARRAY(HIDDEN),
		is_ffn ? DS41F_ARRAY(SHARED_OUTPUT) :
			 DS41F_ARRAY(SUBLAYER_OUTPUT),
		is_ffn && b->tensor_layer == NULL ? DS41F_ARRAY(ROW_SUMS) :
						    ds41f_no_range,
		b->rows,
		0
	};
	const result_status status = ds41f_hyper_site_prepare(
		&description, b->arena, &b->hyper, launches);
	if (status == DS41F_OK &&
	    DS41F_OFFICIAL_REFERENCE(b->plan->limits) != 0) {
		launches[DS41F_HYPER_SITE_MIX_FINISH].kernel = b->official.site;
		launches[DS41F_HYPER_SITE_MIX_FINISH].block[0] =
			DS41F_OFFICIAL_SITE_THREADS_VALUE;
	}
	return status;
}

/* A site's mix project and mix finish (REF:982-984, 989-991); its post, for after the sublayer, in launches. */
MUST_CHECK result_status ds41f_site_begin(struct ds41f_builder *b,
					  const struct ds41f_tensor *weights,
					  bool is_ffn,
					  struct kernel_launch *launches)
{
	const struct ds41f_tensor *const mix =
		is_ffn ? DS41F_WEIGHTS(FFN_MIX) : DS41F_WEIGHTS(ATTENTION_MIX);
	/* a full program's decoder layer: the attention site's mix feeds the layer's window rows (the trunks' cone),
     * the FFN site's only the layer's output (the layer's own) */
	result_status status;
	if (DS41F_OFFICIAL_HC_ROWS(b->plan->limits) != 0) {
		const struct dense_linear_description description = {
			mix->stored,
			DS41F_ARRAY(STREAMS),
			DS41F_ARRAY(MIXES),
			ds41f_no_range,
			DS41F_MIXES,
			DS41F_OFFICIAL_HC_INPUTS,
			b->rows,
			DS41F_ELEMENT_F32,
			DS41F_ELEMENT_F32,
			DENSE_ROW_SCALE,
			1.0f,
			DS41F_NORM_EPSILON,
			0,
			0,
			0
		};
		status = ds41f_official_hc_shape_prepare(
			&description, DS41F_OFFICIAL_HC_ROWS(b->plan->limits),
			b->arena, &b->dense, &b->official_hc,
			ds41f_slots(b, 1));
	} else {
		status = ds41f_dense_cone(
			b, mix, DS41F_ARRAY(STREAMS), DS41F_ARRAY(MIXES),
			DS41F_ELEMENT_F32, DENSE_ROW_SCALE, 1.0f,
			is_ffn ? b->ffn_cone_layer : b->trunk_cone_layer);
	}
	status = DS41F_THEN(ds41f_site_prepare(b, weights, is_ffn, launches));
	return DS41F_THEN(ds41f_put(b, &launches[DS41F_HYPER_SITE_MIX_FINISH]));
}

/* The fused front retains the dense mix's order; the draft's smaller router remains a separate launch. kind: the
 * front's (the site front, or its input front or coefficient front: ds41f_site_front_records.h); the FFN front by
 * router. */
MUST_CHECK result_status
ds41f_site_front_of(struct ds41f_builder *b, const struct ds41f_tensor *weights,
		    bool is_ffn, const struct ds41f_router_description *router,
		    enum ds41f_site_front_kind kind)
{
	const struct ds41f_site_front_description front = {
		.streams = DS41F_ARRAY(STREAMS),
		.carried_pre = DS41F_ARRAY(CARRIED_PRE),
		.mix_weights = (is_ffn ? DS41F_WEIGHTS(FFN_MIX) :
					 DS41F_WEIGHTS(ATTENTION_MIX))
				       ->stored,
		.scale = (is_ffn ? DS41F_WEIGHTS(FFN_MIX_SCALE) :
				   DS41F_WEIGHTS(ATTENTION_MIX_SCALE))
				 ->stored,
		.base = (is_ffn ? DS41F_WEIGHTS(FFN_MIX_BASE) :
				  DS41F_WEIGHTS(ATTENTION_MIX_BASE))
				->stored,
		.norm_weight = (is_ffn ? DS41F_WEIGHTS(FFN_NORM) :
					 DS41F_WEIGHTS(ATTENTION_NORM))
				       ->stored,
		.post = DS41F_ARRAY(POST),
		.comb = DS41F_ARRAY(COMB),
		.hidden = DS41F_ARRAY(HIDDEN),
		.codes = DS41F_ARRAY(ROW_CODES),
		.exponents = DS41F_ARRAY(ROW_EXPONENTS),
		.operands = DS41F_ARRAY(ROW_OPERANDS),
		.scratch = { b->plan->cards[b->card].front_scratch_offset,
			     DS41F_SITE_FRONT_SCRATCH_BYTES },
		.router = router,
		.router_weights = router != NULL ?
					  DS41F_WEIGHTS(ROUTER)->stored :
					  ds41f_no_range,
		.kind = router != NULL ? DS41F_SITE_FRONT_KIND_FFN : kind,
		.row_count = b->rows
	};
	return ds41f_site_front_prepare(&front, b->arena,
					router != NULL ? &b->router : NULL,
					&b->fronts, ds41f_slots(b, 1));
}
MUST_CHECK result_status
ds41f_site_front(struct ds41f_builder *b, const struct ds41f_tensor *weights,
		 bool is_ffn, const struct ds41f_router_description *router)
{
	return ds41f_site_front_of(b, weights, is_ffn, router,
				   DS41F_SITE_FRONT_KIND_SITE);
}

/* front_branch: the launch at side (the coefficient front) a side run of one launch, the one behind it the resume,
 * the card's last (the site's post) the join; where any launch between holds a branch of its own, all stay a chain. */
void ds41f_front_branch_mark(struct ds41f_builder *b, uint32_t side)
{
	struct kernel_launch *const launches = b->launches[b->card];
	const uint32_t last = b->made->cards[b->card].launch_count - 1u;
	bool plain = side + 1u < last;
	for (uint32_t launch = side; launch <= last && plain; launch++)
		plain = launches[launch].branch == LAUNCH_CHAIN;
	if (!plain)
		return;
	launches[side].branch = LAUNCH_SIDE;
	launches[side + 1u].branch = LAUNCH_RESUME;
	launches[last].branch = LAUNCH_JOIN;
}

/* The fusion uses the same product order. Preserve an admitted CMP relaxed product instead. */
bool ds41f_trunk_is_relaxed(const struct ds41f_builder *b,
			    const struct ds41f_tensor *tensor)
{
	return b->arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
	       b->plan->limits.cmp_order == CMP_ORDER_RELAXED &&
	       tensor->fold_reference != 0;
}

MUST_CHECK result_status ds41f_tensor_row_copy(struct ds41f_builder *b,
					       struct linear_range source,
					       struct linear_range output,
					       uint32_t width,
					       uint32_t source_stride,
					       uint32_t output_stride)
{
	const struct tp2_join_description description = {
		.source = source,
		.output = output,
		.width = width,
		.row_count = b->rows,
		.source_row_stride = source_stride,
		.output_row_stride = output_stride,
		.operation = TP2_JOIN_BFLOAT16_COPY
	};
	return tp2_join_prepare(&description, b->arena, b->tensor_join_kernel,
				ds41f_slots(b, 1));
}

/* All original reduction chains are prepared from the full shapes. Only complete output tiles are removed.
 * The stage loader has extracted those tiles without decoding or changing their scales. */
MUST_CHECK result_status ds41f_exact_gather(struct ds41f_builder *b,
					    uint32_t site,
					    struct linear_range input,
					    struct linear_range output,
					    uint32_t bytes, uint32_t vectors)
{
	const struct ds41f_tp2_layer_plan *const tensor = b->tensor_layer;
	if (tensor == NULL || site >= DS41F_TP2_SITES)
		return STATUS_INVALID_ARGUMENT;
	return ds41f_exact_gather_bank(b, site, tensor->ring_offsets[site],
				       tensor->ring_bank_bytes[site],
				       tensor->ring_row_bytes[site], input,
				       output, bytes, vectors);
}
