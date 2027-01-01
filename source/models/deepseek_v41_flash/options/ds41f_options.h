/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_options.h: DeepSeek-V4.1-Flash's option state: the values of its own knobs (map_options' model rows), which
 * the cli's scan sets and the model's units read.
 */
#ifndef DS41F_OPTIONS_H
#define DS41F_OPTIONS_H

#include <stdint.h>

#include "common/option_table.h"
#include "models/model_options.h"

#define DS41F_DEFAULT_BATCH_GROUPED_ROWS 16u /* --batch_grouped_rows */
#define DS41F_DEFAULT_OTHER_BATCH_CORE_ONCE \
	2u /* --batch_core_once off TP4_EXL3 */
#define DS41F_TP_EXPERT_TILE_ROWS 512u /* --expert_tile_rows on a TP split */
#define DS41F_DEFAULT_BATCH_CORE_ONCE \
	3u /* step-wide pools, then deferred compressor slot retention */
#define DS41F_DEFAULT_BATCH_DRAFT_WIDE \
	3u /* target-independent draft walk over complete verifier blocks */
#define DS41F_EXL3_EXPERT_REFERENCE_PARTS 4u
extern uint32_t ds41f_tp_code_wire;
extern uint32_t ds41f_tp_attention_owner;
extern uint32_t ds41f_tp_head_shards;
extern uint32_t ds41f_tp_draft_shards;
extern uint32_t ds41f_tp_draft_layers;
extern uint32_t ds41f_tp_head_stream;
extern uint32_t ds41f_original_dense_staged;
extern uint32_t ds41f_original_head_offload;
extern uint32_t ds41f_original_wide_experts;
extern uint32_t ds41f_original_chunk_core;
extern uint32_t ds41f_original_batch;
extern uint32_t ds41f_batch_core_once;
extern uint32_t ds41f_official_hc_rows;
extern uint32_t ds41f_official_reference;
extern uint32_t ds41f_tp_wire_bf16;
extern uint32_t ds41f_attention_pool_fp4;
extern uint32_t ds41f_index_keys_fp4;
extern uint32_t ds41f_decode_lane;
extern uint32_t ds41f_decode_lane_hold;
extern uint32_t ds41f_pair_max_users;
extern uint32_t ds41f_pair_target_rows;
extern uint32_t ds41f_pair_users_from;
extern uint32_t ds41f_pair_draft_top1;
extern uint32_t ds41f_lane_pair_users_from;
extern uint32_t ds41f_lane_pair_steps;
extern uint32_t ds41f_lane_more_steps_from;
extern uint32_t ds41f_draft_quantized_head;
extern uint32_t ds41f_draft_race_percent;
extern uint32_t ds41f_draft_quantized_embedding;
extern uint32_t ds41f_head_screen;
extern uint32_t ds41f_span_core;
#define DS41F_EXPERT_SCALE_NIBBLE_BITS 4u /* ds41f_expert_scale_bits */
#define DS41F_EXPERT_SCALE_BYTE_BITS 8u
extern uint32_t ds41f_expert_scale_bits;
extern uint32_t ds41f_core_softmax_once;
#define DS41F_CORE_ROW_BLOCKS_BY_LOAD \
	2u /* the row form while fewer sessions decode than read a prompt */
#define DS41F_CORE_ROW_BLOCKS_JOINED \
	3u /* the same, with fewer launches and whole words written */
#define DS41F_CORE_ROW_BLOCKS_BESIDE \
	4u /* as 3, and beside decoders a pooled layer's spans of 64 rows with fewer launches too */
extern uint32_t ds41f_core_row_blocks;
extern uint32_t ds41f_expert_tile_rows;
extern uint32_t ds41f_index_scan_segments;
extern uint32_t ds41f_index_span_kernels;
#define DS41F_INDEX_SCAN_SEGMENTS_CHUNK \
	256u /* the default: within 7 % of the fastest count at 16 to 64 rows and 54K to 1M tokens (bench) */
#define DS41F_INDEX_SCAN_SEGMENTS_MOST \
	8192u /* one per 16 key tiles of 1,048,576 entries: no limit any more */
#define DS41F_SAMPLER_NUCLEUS_LISTS \
	2u /* --sampler_top_k_single: a shard's nucleus from the lists too */
extern uint32_t ds41f_sampler_top_k_single;
extern uint32_t ds41f_tp_draft_top_p;
#define DS41F_DEAD_ROWS_TRIMMED \
	2u /* --prefill_dead_halves: the sums' copies of the rows the cone reads alone too */
extern uint32_t ds41f_tp_exact_dense;
extern uint32_t ds41f_exl3_fast_products;
extern uint32_t ds41f_exl3_wide_entry;
extern uint32_t ds41f_exl3_tc_moe;
extern uint32_t ds41f_exl3_tc_product_blocks;
extern uint32_t ds41f_exl3_expert_rotation;
extern uint32_t ds41f_fitq2_original_from;
extern uint32_t ds41f_fitq2_dense;
extern uint32_t ds41f_fitq2_tables;
extern uint32_t ds41f_fitq2_fast;
extern uint32_t ds41f_routed_first;
extern uint32_t ds41f_step_shell_kernels;
extern uint32_t ds41f_spread_prompt_layers;
extern uint32_t ds41f_tp_head_mma;
extern uint32_t ds41f_tp_trunk_mma;
extern uint32_t ds41f_tp_trunk_mma_fused;
extern uint32_t ds41f_tp_trunk_mma_thin_splits;
extern uint32_t ds41f_tp_router_mma;
extern uint32_t ds41f_tp_gather_balance;
extern uint32_t ds41f_tp_pool_chunk;
extern uint32_t ds41f_tp_pool_gather;
extern uint32_t ds41f_tp_router_first_whole;
extern uint32_t ds41f_tp_sum_card, ds41f_tp_sum_1024;
extern uint32_t ds41f_tp_router_gather_rows;
extern uint32_t ds41f_exl3_tcp_two_blocks;
extern uint32_t ds41f_exl3_tc_form;
extern uint32_t ds41f_fitq_decode_k_order;
extern uint32_t ds41f_fitq_decode_k_order_given;
extern uint32_t ds41f_fitq_decode_two_blocks;
extern uint32_t ds41f_fitq_decode_pointer_passes;
extern uint32_t ds41f_fitq_decode_lean_items;
extern uint32_t ds41f_fitq_decode_activate_ahead;
extern uint32_t ds41f_fitq_decode_integer_sums;
extern uint32_t ds41f_fitq_decode_down_stash;
extern uint32_t ds41f_fitq_decode_half_activation;
extern uint32_t ds41f_exl3_tc_group_combine;
extern uint32_t ds41f_a4nx_decode_pointer_steps;
extern uint32_t ds41f_fitq_prefill_row_sums;
extern uint32_t ds41f_fitq_prefill_form;
extern uint32_t ds41f_exl3_prefill_form;
extern uint32_t ds41f_fitq_shared_operand_rows;
extern uint32_t ds41f_fitq_layer_input_scales;
extern uint32_t ds41f_tp_queries_piece;
extern uint32_t ds41f_tp_index_span;
extern uint32_t ds41f_tp_core_compact_halves;
extern uint32_t ds41f_dense_skinny_bf16;
extern uint32_t ds41f_dense_skinny_f32;
extern uint32_t ds41f_prompt_products;
extern uint32_t ds41f_prefill_fast_math;
extern uint32_t ds41f_dense_staged;
extern uint32_t ds41f_tp_graph_parts;
extern uint32_t ds41f_tp_ordered_wide;
extern uint32_t ds41f_tp_graph_branches;
extern uint32_t ds41f_tp_piece_rings;
extern uint32_t ds41f_tp_trunk_shape_slices;
extern uint32_t ds41f_tp_bf16_slab_rings;
extern uint32_t ds41f_tp_wide_exchange;
extern uint32_t ds41f_tp_split_overlap;
extern uint32_t ds41f_tp_split_least_rows;
extern uint32_t ds41f_tp_launch_trims;
extern uint32_t ds41f_tp_full_split_overlap;
#define DS41F_TP_CHUNK_RANK 1u
#define DS41F_TP_CHUNK_SLICES 2u
#define DS41F_TP_CHUNK_PRODUCTS 4u
#define DS41F_TP_CHUNK_STATE 8u
#define DS41F_TP_CHUNK_VECTOR_DOWN 16u
#define DS41F_TP_CHUNK_ALL                                \
	(DS41F_TP_CHUNK_RANK | DS41F_TP_CHUNK_SLICES |    \
	 DS41F_TP_CHUNK_PRODUCTS | DS41F_TP_CHUNK_STATE | \
	 DS41F_TP_CHUNK_VECTOR_DOWN)
extern uint32_t ds41f_tp_chunk_kernels;
extern uint32_t ds41f_tp_chunk_core;
extern uint32_t ds41f_tp_replicated_embedding;
extern uint32_t ds41f_tp_images;
extern uint32_t ds41f_image_wide_blocks;
extern uint32_t ds41f_batch_draft_rows;
extern uint32_t ds41f_batch_wide_head;
extern uint32_t ds41f_batch_context_slabs;
extern uint32_t ds41f_batch_thin_bits;
extern uint32_t ds41f_batch_grouped_rows;
extern uint32_t ds41f_batch_tc_paired;
extern uint32_t ds41f_batch_draft_slots_head;
extern uint32_t ds41f_batch_row_sets;
extern uint32_t ds41f_tp_front_branch;
extern uint32_t ds41f_tp_core_heads;
extern uint32_t ds41f_tp_decode_round_once;
extern uint32_t ds41f_draft_bf16_rows;
extern uint32_t ds41f_batch_draft_wide;
extern uint32_t ds41f_draft_bf16_operands;
extern uint32_t ds41f_tp_ring_column_owners;
extern uint32_t ds41f_tp_ring_live_rows;
extern uint32_t ds41f_exl3_expert_parts;
extern uint32_t ds41f_prefill_dead_halves;
extern uint32_t ds41f_prefill_tail_overlay;
extern uint32_t ds41f_tp_exchange_priority;
extern uint32_t ds41f_tp_compact_scratch;
extern uint32_t ds41f_tp_index_share;
extern uint32_t ds41f_tp_engram_split;
/* What a knob saves of the cards' memory: never, always, or only where a serve's given --session_slots fits in no form
 * without it (savings_left) */
enum ds41f_session_saving {
	DS41F_SAVING_NEVER,
	DS41F_SAVING_ALWAYS,
	DS41F_SAVING_FITTED
};
/* A long prompt's fronts of up to 8,192 rows over the four cards (ds41f_tp_row_run.h). The other two act on its graphs
 * alone: how late a worker's rows leave, and whether two groups of heads share a launch. */
extern uint32_t ds41f_prefill_row_owners;
#define DS41F_ROW_WAITS_STRIPED 2u
extern uint32_t ds41f_prefill_row_waits;
extern uint32_t ds41f_prefill_row_heads;
extern uint32_t ds41f_tp_embedding_in_host;
extern uint32_t ds41f_tp_index_key_shares;
extern uint32_t ds41f_prefill_tail_sets;

#define DS41F_MOST_BATCH_GROUPED_ROWS 48u
#define DS41F_TC_PRODUCT_BLOCKS_MOST \
	592u /* eight product blocks per CMP multiprocessor */
#define DS41F_DENSE_SKINNY_MOST_OUTPUTS \
	8u /* --dense_skinny_bf16: the widest stamped wide form (dense_linear.h) */
#define DS41F_MOST_CORE_HEADS 64u
#define DS41F_MOST_BATCH_ROW_SETS 24u
#define DS41F_EXL3_EXPERT_OPTIONAL_PARTS 8u

#define DS41F_LEAST_MEASURED_BATCH_CORE_ONCE \
	2u /* measured menu: step-wide window and core, with optional pools */
#define DS41F_TAIL_LONG_WIDE_ROWS \
	2048u /* --prefill_tail_rows=320's default (ri03), 448's (gsk01: identical, the 2K cell
				     1,696 -> 1,722 tok/s, cold prefill 3,798 -> 3,818) with 2,048-row chunks */
#define DS41F_PREFILL_SCHEDULING_DEFAULT_WIDE_ROWS 1024u
/* and the BATCH rerun's wide rows where its fit holds them (2 Dec 2026: 4 x 1M on the A4NX map, identity 10/10) */
#define DS41F_PREFILL_SCHEDULING_WIDE_ROWS_MOST 2048u
#define DS41F_TAIL_LEAST_WIDE_ROWS \
	1024u /* the tail programs' least wide rows */
#define DS41F_NUMBER_OPTIONS 134u /* its rows of the cli's number options */
extern const struct number_option ds41f_number_options[DS41F_NUMBER_OPTIONS];
#define DS41F_CORE_HEADS_STEP \
	8u /* the attention core's tile of heads (ds41f_attention_core_records.h) */
/* --fitq_decode_k_order as the plans take it: the default lane stream (3) is lane tiles (2) off FITQ splits and where
 * a FITQ split's command misses one of its conditions (startup_status names it; an explicit 3 there refuses) */
uint32_t ds41f_fitq_k_order(const struct engine_option_values *values);
/* Its refusal groups (model_options.h's model_refusals), each evaluated by parse_arguments where its rows stood among
 * the engine's: its dense staging, its original TP4_PRO recipes, its BATCH row sets and core tile, its TP and EXL3
 * recipes, and capture's scope */
uint32_t ds41f_staging_refusals(const struct engine_option_values *values,
				struct parse_refusal *refusals_out,
				uint32_t capacity);
uint32_t ds41f_recipe_refusals(const struct engine_option_values *values,
			       struct parse_refusal *refusals_out,
			       uint32_t capacity);
uint32_t ds41f_tile_refusals(const struct engine_option_values *values,
			     struct parse_refusal *refusals_out,
			     uint32_t capacity);
uint32_t ds41f_tensor_refusals(const struct engine_option_values *values,
			       struct parse_refusal *refusals_out,
			       uint32_t capacity);
uint32_t ds41f_capture_refusals(const struct engine_option_values *values,
				struct parse_refusal *refusals_out,
				uint32_t capacity);
/* and --prefill_prefix_stable's recipe; its written groups (model_written_refusals): a BATCH serve's sessions, the
 * exact reference on TP4_EXL3, and the head offload's and the exact reference's recipes */
uint32_t ds41f_prefix_refusals(const struct engine_option_values *values,
			       struct parse_refusal *refusals_out,
			       uint32_t capacity);
uint32_t
ds41f_batch_sessions_refusals(const struct engine_option_values *values,
			      struct parse_refusal_written *refusals_out,
			      uint32_t capacity);
uint32_t
ds41f_exl3_reference_refusals(const struct engine_option_values *values,
			      struct parse_refusal_written *refusals_out,
			      uint32_t capacity);
uint32_t ds41f_reference_refusals(const struct engine_option_values *values,
				  struct parse_refusal_written *refusals_out,
				  uint32_t capacity);

/* Its entry's options part (models/model_options.h) */
extern const struct model_options_operations ds41f_options_operations;

#endif
