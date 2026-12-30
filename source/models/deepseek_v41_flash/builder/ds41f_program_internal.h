/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_program_internal.h: the builder record every unit fills, shared helpers and prototypes.
 *
 */
#ifndef DS41F_PROGRAM_INTERNAL_H
#define DS41F_PROGRAM_INTERNAL_H

#include "common/checked_size.h"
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

#include "models/deepseek_v41_flash/linear/ds41f_prefill_math_records.h"
#include "ds41f_builder.h"

/* A split half or a piece is selected by its whole prompt, never by its local row count. */
static inline bool ds41f_prefill_math(const struct ds41f_builder *b,
				      uint32_t bit)
{
	return (b->plan->prefill_fast_math & bit) != 0 &&
	       b->program_rows >= DS41F_FAST_LEAST_ROWS &&
	       (b->made->program.kind == PROGRAM_WIDE ||
		b->made->program.kind == PROGRAM_FULL);
}

#define DS41F_ARRAY(name) \
	(b->arrays[DS41F_ARRAY_##name]) /* of the card, for the next launches' rows */
#define DS41F_WEIGHTS(name) \
	(&weights[DS41F_TENSOR_##name]) /* a tensor of the layer */
#define DS41F_ELEMENT_BF16 DENSE_BFLOAT16
#define DS41F_ELEMENT_F32 DENSE_FLOAT32
#define DS41F_TRUNK LINEAR_FAMILY_TRUNK_QUANTIZED

/* An array's bytes a row and besides, and its kind of rows (enum ds41f_rows): ds41f_program_views.c's table. */
struct ds41f_array_bytes {
	uint64_t row_bytes, fixed_bytes;
	uint32_t rows;
};
extern const struct ds41f_array_bytes ds41f_array_bytes[DS41F_ARRAY_COUNT];

/* Public handle arrays use the record header's slice-stamp order. */
#define LINEAR_SLICE_STAMP(count) DS41F_EXL3_ATTENTION_SLICE_INSTANCE_##count,
enum ds41f_exl3_attention_slice_instance {
	LINEAR_EVERY_SLICE_COUNT DS41F_EXL3_ATTENTION_SLICE_INSTANCE_COUNT
};
#undef LINEAR_SLICE_STAMP
_Static_assert(DS41F_EXL3_ATTENTION_SLICE_INSTANCE_COUNT ==
		       LINEAR_SLICE_INSTANCES,
	       "EXL3 attention uses the public linear-handle ordering");
extern const struct linear_range ds41f_no_range;
bool ds41f_card_has_exl3(const struct ds41f_plan *plan, uint32_t card);
void ds41f_checkpoints_make(const struct ds41f_plan *plan,
			    struct window_checkpoint *ranges);
bool ds41f_plan_is_valid(const struct ds41f_plan *plan);
struct linear_range ds41f_packed_rows(const struct ds41f_builder *b,
				      enum ds41f_array array,
				      uint64_t row_bytes);
bool ds41f_span_core_applies(const struct ds41f_builder *b);
bool ds41f_row_blocks_apply(const struct ds41f_builder *b, uint32_t rows);
uint32_t ds41f_span_rows_of(const struct ds41f_builder *b);
void ds41f_span_select(struct ds41f_builder *b, uint32_t span);
void ds41f_draft_slab_select(struct ds41f_builder *b, uint32_t slab);
void ds41f_piece_select(struct ds41f_builder *b, uint32_t piece);
void ds41f_draft_swap(struct ds41f_builder *b, bool begins);
struct kernel_launch *ds41f_slots(struct ds41f_builder *b, uint32_t count);
bool ds41f_trunk_mma_ready(struct ds41f_builder *b,
			   const struct matrix_shape_record *shape);
void ds41f_trunk_mma_swap(struct ds41f_builder *b, struct kernel_launch *launch,
			  const struct matrix_shape_record *shape);
bool ds41f_batch_thin_bits_of(const struct ds41f_builder *b);
bool ds41f_trunk_mma_wide_applies(
	const struct ds41f_builder *b,
	const struct linear_trunk_bfloat16_description *product);
void ds41f_trunk_mma_pair_merge(struct ds41f_builder *b);
MUST_CHECK result_status
ds41f_trunk_mma_wide(struct ds41f_builder *b, struct kernel_launch *launch,
		     const struct linear_trunk_bfloat16_description *product);
uint32_t ds41f_tc_most_rows(const struct ds41f_builder *b);
/* --step_shell_kernels (ds41f_program_step_shell.c): each puts its kernel in a prepared launch where the step, the
 * shape and the card take it, and leaves the launch as it is elsewhere */
void ds41f_step_shell_wide_product(struct ds41f_builder *b,
				   struct kernel_launch *product,
				   struct kernel_launch *reduce);
void ds41f_step_shell_thin_product(struct ds41f_builder *b,
				   struct kernel_launch *launch,
				   uint32_t splits);
void ds41f_step_shell_pair(struct ds41f_builder *b,
			   struct kernel_launch *launch);
void ds41f_step_shell_core(
	struct ds41f_builder *b,
	const struct ds41f_attention_core_description *description,
	struct kernel_launch *launches, uint32_t launch_count);
void ds41f_step_shell_dense(struct ds41f_builder *b,
			    const struct dense_linear_description *description,
			    struct kernel_launch *launch);
/* a quantized product of the draft's rows */
void ds41f_step_shell_draft(struct ds41f_builder *b,
			    struct kernel_launch *launch);
/* the products of a pipeline's decoder layer, whose launches on the card, from first on, are prepared */
void ds41f_step_shell_pipeline(struct ds41f_builder *b, uint32_t first);
/* a slab's index scan of the step whose grid is cut (STEP_SHELL_INDEX_SEGMENTS) */
bool ds41f_step_shell_scan(const struct ds41f_builder *b);
MUST_CHECK result_status ds41f_trunk_mma_wide_rows(
	struct ds41f_builder *b, struct kernel_launch *launch,
	const struct linear_trunk_bfloat16_description *product);
MUST_CHECK result_status ds41f_put(struct ds41f_builder *b,
				   const struct kernel_launch *launch);
MUST_CHECK result_status ds41f_official_norm(struct ds41f_builder *b,
					     struct linear_range input,
					     struct linear_range weight,
					     struct linear_range output,
					     uint32_t width);
MUST_CHECK result_status ds41f_official_roundtrip(struct ds41f_builder *b,
						  struct linear_range values,
						  uint32_t width);
void ds41f_copies_hand_off(struct ds41f_builder *b, uint32_t layer,
			   uint32_t copied);
MUST_CHECK result_status ds41f_slices_of(
	const struct ds41f_builder *b, enum linear_family_code family,
	const struct matrix_shape_record *shape, uint32_t *slice_count_out);
MUST_CHECK result_status ds41f_matrix_of(const struct ds41f_builder *b,
					 const struct ds41f_tensor *tensor,
					 enum linear_family_code family,
					 struct linear_matrix *matrix_out);
MUST_CHECK result_status ds41f_dense_cone(struct ds41f_builder *b,
					  const struct ds41f_tensor *weights,
					  struct linear_range rows,
					  struct linear_range output,
					  uint32_t output_type, uint32_t flags,
					  float output_scale,
					  uint32_t cone_layer);
MUST_CHECK result_status ds41f_quantize_into(struct ds41f_builder *b,
					     struct linear_range values,
					     uint32_t width,
					     struct linear_range codes,
					     struct linear_range exponents,
					     struct linear_range operands);
MUST_CHECK result_status ds41f_quantize(struct ds41f_builder *b,
					struct linear_range values,
					uint32_t width);
MUST_CHECK result_status ds41f_trunk_cone_at(struct ds41f_builder *b,
					     struct kernel_launch *launch,
					     uint32_t cone_layer);
MUST_CHECK result_status ds41f_trunk_of(
	struct ds41f_builder *b, struct linear_range codes,
	struct linear_range exponents, struct linear_range operands,
	const struct ds41f_tensor *first, struct linear_range first_output,
	const struct ds41f_tensor *second, struct linear_range second_output);
MUST_CHECK result_status ds41f_trunk(struct ds41f_builder *b,
				     const struct ds41f_tensor *first,
				     struct linear_range first_output,
				     const struct ds41f_tensor *second,
				     struct linear_range second_output);
MUST_CHECK result_status ds41f_exl3_trunk_bfloat16(
	struct ds41f_builder *b, const struct ds41f_tensor *matrix,
	struct linear_range values, struct linear_range output, bool last_read);
/* The array, one of DS41F_ROWS_CHUNK, as scratch of the next launches: with every row it has where they take all rows
 * of the program, so that no row of it is another launch's; else with theirs */
struct linear_range ds41f_scratch_range(const struct ds41f_builder *b,
					enum ds41f_array array);
/* Where a FITQ 2.0 folder's product outside the expert sites has its workspace: own; a chunk's on a pipeline card the
 * routed experts' if that is larger, so that a matrix's cells fit (fitq2_dense_records.h) */
struct linear_range ds41f_site_workspace(const struct ds41f_builder *b,
					 struct linear_range own);
/* A FITQ 2.0 dense matrix's launches (fitq2_dense.h) for a product of BF16 rows; step_floor: of the norm that made
 * them, or 0. */
MUST_CHECK result_status
ds41f_fitq2_product(struct ds41f_builder *b,
		    const struct linear_trunk_bfloat16_description *product,
		    struct linear_range workspace, float step_floor);
/* The same of a shared expert's gate and up, in one launch where fitq2_dense.h has it for them */
#define DS41F_GATE_AND_UP 2u
MUST_CHECK result_status
ds41f_fitq2_gate_up(struct ds41f_builder *b,
		    const struct linear_trunk_bfloat16_description
			    products[DS41F_GATE_AND_UP],
		    struct linear_range workspace, float step_floor);
MUST_CHECK result_status
ds41f_groups_product(struct ds41f_builder *b,
		     const struct linear_trunk_bfloat16_description *groups,
		     struct linear_range workspace, int32_t fold_reference);
MUST_CHECK result_status ds41f_site_prepare(struct ds41f_builder *b,
					    const struct ds41f_tensor *weights,
					    bool is_ffn,
					    struct kernel_launch *launches);
MUST_CHECK result_status ds41f_site_begin(struct ds41f_builder *b,
					  const struct ds41f_tensor *weights,
					  bool is_ffn,
					  struct kernel_launch *launches);
MUST_CHECK result_status
ds41f_site_front_of(struct ds41f_builder *b, const struct ds41f_tensor *weights,
		    bool is_ffn, const struct ds41f_router_description *router,
		    enum ds41f_site_front_kind kind);
MUST_CHECK result_status
ds41f_site_front(struct ds41f_builder *b, const struct ds41f_tensor *weights,
		 bool is_ffn, const struct ds41f_router_description *router);
void ds41f_front_branch_mark(struct ds41f_builder *b, uint32_t side);
bool ds41f_trunk_is_relaxed(const struct ds41f_builder *b,
			    const struct ds41f_tensor *tensor);
MUST_CHECK result_status ds41f_tensor_row_copy(struct ds41f_builder *b,
					       struct linear_range source,
					       struct linear_range output,
					       uint32_t width,
					       uint32_t source_stride,
					       uint32_t output_stride);
struct linear_range ds41f_dense_slot(const struct ds41f_builder *b,
				     uint32_t width);
MUST_CHECK result_status ds41f_dense_gather(struct ds41f_builder *b,
					    uint32_t site, uint32_t width,
					    struct linear_range output);
struct linear_range ds41f_dense_own(const struct ds41f_builder *b,
				    uint32_t width);
MUST_CHECK result_status ds41f_dense_gather_slabs(struct ds41f_builder *b,
						  uint32_t site, uint32_t width,
						  struct linear_range output);
bool ds41f_pool_gather_applies(const struct ds41f_builder *b);
MUST_CHECK result_status ds41f_pool_rows_gather(struct ds41f_builder *b,
						uint64_t kv_row_bytes,
						uint32_t first, uint32_t rows,
						bool scores);
MUST_CHECK result_status ds41f_tensor_complete_ce_rings(
	struct ds41f_builder *b, uint32_t site, struct linear_range values,
	struct linear_range routed);
MUST_CHECK result_status ds41f_tensor_complete(struct ds41f_builder *b,
					       uint32_t site,
					       struct linear_range values,
					       struct linear_range routed);
MUST_CHECK result_status ds41f_tensor_complete_owner_rings(
	struct ds41f_builder *b, uint32_t site, struct linear_range values,
	struct linear_range routed);
MUST_CHECK result_status ds41f_tensor_complete_slabs(
	struct ds41f_builder *b, uint32_t site, struct linear_range values,
	struct linear_range routed);
MUST_CHECK result_status ds41f_engram_launches(struct ds41f_builder *b,
					       uint32_t layer, uint32_t steps);
void ds41f_front_end(struct ds41f_builder *b, uint32_t layer,
		     uint32_t *first_launch);
MUST_CHECK result_status ds41f_exact_gather(struct ds41f_builder *b,
					    uint32_t site,
					    struct linear_range input,
					    struct linear_range output,
					    uint32_t bytes, uint32_t vectors);
MUST_CHECK result_status ds41f_key_picks_gather(struct ds41f_builder *b);
MUST_CHECK result_status ds41f_index_share_gather(struct ds41f_builder *b,
						  uint64_t bank,
						  uint64_t offset,
						  uint64_t row_bytes);
MUST_CHECK result_status ds41f_exact_gather_bank(
	struct ds41f_builder *b, uint32_t site, uint64_t ring_offset,
	uint64_t bank_bytes, uint64_t row_bytes, struct linear_range input,
	struct linear_range output, uint32_t bytes, uint32_t vectors);
MUST_CHECK result_status ds41f_ffn_post(struct ds41f_builder *b,
					uint32_t layer);
MUST_CHECK result_status ds41f_draft_wide_layer(struct ds41f_builder *b,
						uint32_t layer);
MUST_CHECK result_status ds41f_router_scores(struct ds41f_builder *b,
					     const struct ds41f_tensor *router);
MUST_CHECK result_status ds41f_batch_draft_scratch(struct ds41f_builder *b);
MUST_CHECK result_status ds41f_original_head_walk(struct ds41f_builder *b);
MUST_CHECK result_status ds41f_router_gather(struct ds41f_builder *b,
					     const struct ds41f_tensor *router);

#endif
