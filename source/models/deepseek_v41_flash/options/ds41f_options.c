/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_options.c: DeepSeek-V4.1-Flash's option state: the values of its own knobs, as the cli's scan sets them.
 */
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/library/bf16_linear/dense_linear_records.h"
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "engine/library/exl3/exl3_codebooks.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"
#include "ds41f_option_texts.h"
#include "ds41f_options.h"
#include "ds41f_profiles.h"
#include "ds41f_splits.h"
#include "engine/topology/gpu_splits.h"
#include "engine/topology/machine_topology.h"
#include "models/deepseek_v41_flash/draft/ds41f_draft_head.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/official/ds41f_official_reference.h"
#include "engine/library/collectives/ordered_push_records.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "engine/program/program_records.h"
#include "engine/program/step_records.h"
#include "models/model_options.h"
#include "models/deepseek_v41_flash/head_offload/ds41f_head.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/options/ds41f_knobs.inc"

uint32_t ds41f_tp_code_wire;
uint32_t ds41f_tp_attention_owner;
uint32_t ds41f_tp_head_shards;
uint32_t ds41f_tp_exact_dense =
	1; /* tp4_exl3 exact recipe: attention output shards (xdense01: same bits) */
uint32_t ds41f_tp_draft_shards;
uint32_t ds41f_tp_draft_layers; /* tp4_exl3 BF16 recipe, thin: the draft's layers tensor-parallel (GNmac's DSpark) */
uint32_t ds41f_tp_head_stream;
uint32_t ds41f_exl3_fast_products =
	1; /* kernel_exl3_wide's products (identical words); 0 the retained chain */
uint32_t ds41f_exl3_wide_entry =
	1; /* chunked steps run an EXL3 layer's experts once over the chunk (fast01/02) */
uint32_t ds41f_exl3_tc_moe; /* tp4_exl3 BF16 recipe: GNmac's tensor-core EXL3 MoE (exl3_tc.h; GNmac numerics) */
uint32_t ds41f_exl3_tc_product_blocks; /* decode product grid override; 0 keeps the measured 148-block grid */
uint32_t ds41f_exl3_expert_rotation; /* with exl3_tc_moe: chunk rotation per expert (1, 2) or by layer (3)
				      * (ds41f_exl3_tc_geometry.h); 3 on TP4_EXL3 (knob_defaults) */
/* on a split of a FITQ 2.0 folder: the first of the layers whose routed experts keep the original weights; PP5_FITQ2's
 * default follows the folder's bits a weight (fitq2_original_from) */
uint32_t ds41f_fitq2_original_from = DS41F_LAYERS;
static bool fitq2_original_from_follows, fitq2_original_from_given;
/* there too: the matrices beside the routed experts from the folder (enum fitq2_dense_source) */
uint32_t ds41f_fitq2_dense;
/* there too: the n-gram tables from the folder, their rows in its code */
uint32_t ds41f_fitq2_tables;
/* there too: the programs whose experts run their fast launches (ds41f_fitq2_fast.h) */
uint32_t ds41f_fitq2_fast = DS41F_FITQ2_FAST_DEFAULT;
/* The fixed shapes of a TP BATCH or pipeline step. Keep pipeline bit 32 opt-in. */
uint32_t ds41f_step_shell_kernels;
uint32_t ds41f_routed_first; /* where the shared expert runs beside the routed ones, these begin first (same bits) */
/* PP5_FITQ2: the cuts that give each card a share of the layers a prompt's chunks run (map_tail_layouts) */
uint32_t ds41f_spread_prompt_layers;
uint32_t ds41f_tp_head_mma; /* tp4_exl3 BF16 recipe: the head products on the tensor cores (kernel_head_mma) */
uint32_t ds41f_tp_trunk_mma; /* tp4_exl3 BF16 recipe: thin BF16-row trunk products on the tensor cores (GNmac) */
uint32_t ds41f_tp_trunk_mma_fused; /* trunk_mma's _64 form adds its own splits (same bits; relbench03: 1-5 us slower) */
uint32_t ds41f_tp_trunk_mma_thin_splits; /* trunk_mma's _64 form splits as the thin form: the thin steps' bits */
uint32_t ds41f_tp_router_mma; /* tp4_exl3 BF16 recipe: a BATCH step's router by split-K tensor-core MMAs (GNmac's) */
uint32_t ds41f_tp_gather_balance; /* tp4_exl3: a chunk's index scans and router rows on the narrower expert ranks */
uint32_t ds41f_tp_pool_chunk =
	1; /* tp4_exl3: a chunk's pool entries and keys ahead of its slabs' scans (same bits;
				       rc02ab 30K prompt 9.828 -> 9.430 s); 0: in the slabs' order */
uint32_t ds41f_tp_pool_gather =
	1; /* tp4_exl3: a pooled source layer's compressor products a quarter of a half's
				       rows a rank, gathered (the same bits; ri01); 0: every row on every rank */
uint32_t ds41f_tp_router_first_whole; /* tp4_exl3: the first half's router over its rows on every rank, no gather */
/* Visible ordinal of the fifth card for front sums. Omitted means four ranks alone. */
uint32_t ds41f_tp_sum_card = UINT32_MAX;
uint32_t ds41f_tp_sum_1024;
/* tp4 split pipeline: a half's router scores a quarter of its rows a rank, gathered, from halves of so many rows */
uint32_t ds41f_tp_router_gather_rows = DS41F_ROUTER_GATHER_ROWS_DEFAULT;
uint32_t ds41f_exl3_tcp_two_blocks =
	1; /* the prefill TC MoE's GEMMs at two blocks a multiprocessor (the same bits;
					    ri03: a 2,048-row call -15%, Fraser first token -17 ms); 0: one block */
/* the decode TC MoE's B operand on an A4NX map (exl3_tc_records.h enum exl3_tc_form): 0 FP16 (the default), 1 I8X2, 2
 * I8, 3 I8_SPLIT, the experimental INT8 forms (lossy: INT8 activations; not paired, no rotation) */
uint32_t ds41f_exl3_tc_form;
/* FITQ's I8X2 decode products' k order (exl3_tc_records.h enum exl3_tc_k_order): 3 the lane stream (the default),
 * lane tiles over the trellis repacked at load (ds41f_tp_model.c); 2 lane tiles, a lane's whole tile into m16n8k32
 * MMAs; 1 the natural order, no step decoded twice; 0 the fragment order; the same decode bits, but prompts are read
 * in INT8 with 3 alone (ds41f_fitq_prefill_form). _given: the user's count of it (knob_defaults; an explicit 3 that a
 * load cannot meet refuses to start, the default takes lane tiles there) */
uint32_t ds41f_fitq_decode_k_order = EXL3_TC_LANE_STREAM;
uint32_t ds41f_fitq_decode_k_order_given;
/* the lane stream's decode products (k order 3): 1 (the default) two blocks a multiprocessor
 * (exl3_tc_entries.two_blocks: the passes rolled, 128 registers), 0 one; the other k orders ignore it; the same bits */
uint32_t ds41f_fitq_decode_two_blocks = 1;
/* the lane stream's two-block decode products: 1 (the default) their passes at running pointers
 * (exl3_tc_entries.pointer_passes, _i8x2r_b2p), 0 the passes' addresses from the pass index (_i8x2r_b2); one block
 * and the other k orders ignore it; the same bits */
uint32_t ds41f_fitq_decode_pointer_passes = 1;
/* the pointer passes' lean items: 1 (the default) a hi lane and its lo partner each finishing half the outputs from
 * one 32-bit exchange a sum (exl3_tc_entries.pointer_passes EXL3_TC_LEAN_ITEMS, _i8x2r_b2pl), 0 the pointer
 * passes' own epilogue; without the pointer passes ignored; the same bits */
uint32_t ds41f_fitq_decode_lean_items = 1;
/* FITQ's lane-order decode activations: 1 (the default) a call of at most 74 pairs its short ones ahead, each warp its
 * own pair lookup and every slice's partials in flight at once (exl3_tc_entries.activate_ahead, the _i8x2l_a entries),
 * 0 the base activations; the fragment and natural orders ignore it; the same bits */
uint32_t ds41f_fitq_decode_activate_ahead = 1;
/* FITQ's lean decode items on shared operand rows: 1 the short forms' gate/up sums as exact integers (int64 reductions
 * of every slice's, finished once in FP64 by the activation; EXL3_TC_LEAN_INTEGER_SUMS, the _sx/_x/_ax entries),
 * 2 (research L5) also the down's int64 sums of the whole intermediate finished once in FP64 by the combine
 * (EXL3_TC_LEAN_INTEGER_DOWN, _dx and exl3_tc_combine_s*_x), 0 (the default) every slice's FP32 partial summed in FP64
 * (today's reference); not the same bits */
uint32_t ds41f_fitq_decode_integer_sums = 0;
/* FITQ's decode down on the row table's forms (--fitq_decode_integer_sums 3): 1 (the default) the short lean down's
 * partials staged and stored in whole 16-byte stores from 8 rows on (EXL3_TC_LEAN_P2_TABLE2, _ds), 0 each lane's own
 * stores (EXL3_TC_LEAN_P2_TABLE2_PLAIN_STORES); the same bits */
uint32_t ds41f_fitq_decode_down_stash = 1;
/* FITQ's decode activations on the row table's forms (--fitq_decode_integer_sums 3) with lane tiles or the lane
 * stream: 1 (the default) the short lane activations of plain and quad sums up to 4 rows two warps an H128 block
 * (EXL3_TC_LEAN_P2_TABLE2, the _h entries), 0 one warp a block (EXL3_TC_LEAN_P2_TABLE2_ONE_WARP); the same bits */
uint32_t ds41f_fitq_decode_half_activation = 1;
/* the decode TC MoE's combine: 1 (the default) in lane groups, EXL3_TC_COMBINE_TASKS (row, H128 block) tasks a block
 * (exl3_tc_entries.warp_combine 0) in calls of 8 rows or more (exl3_tc.c TC_GROUP_COMBINE_LEAST_ROWS; fewer: _w), 0 a
 * warp a route, a task a block (the _w entries) at every row; every codebook, TP4_EXL3's stages and PP5_A4NX's word
 * (DS41F_PP_EXL3_TC_WARP_COMBINE); the same bits */
uint32_t ds41f_exl3_tc_group_combine = 1;
/* A4NX's I8X2 decode products: 1 (the default) their ring steps two a turn at running pointers
 * (exl3_tc_entries.pointer_passes, _i8x2p), 0 the steps' addresses from the step index (_i8x2); A4NX's other forms and
 * the other codebooks ignore it; the same bits */
uint32_t ds41f_a4nx_decode_pointer_steps = 1;
/* FITQ's I8X2 decode TC MoE in the lane forms (k orders 2 and 3): 1 one gate/up operand row a row on a layer whose
 * routed gate and up matrices all hold the same suh (the TP load's check, ds41f_plan.exl3_shared_suh), one a (pair,
 * projection) on every other layer; EXL3_TC_SHARED_ROWS_SPREAD (2, the default) as 1 with each row over
 * EXL3_TC_SPREAD_PARTS blocks in calls of at most EXL3_TC_SPREAD_MOST_ROWS rows; 0 one a (pair, projection)
 * everywhere; the same bits, but with 0 prompts are read in FP16 (ds41f_fitq_prefill_form) */
uint32_t ds41f_fitq_shared_operand_rows = EXL3_TC_SHARED_ROWS_SPREAD;
/* TP4_FITQ: 1 (the default) a FITQ layer whose routed gate and up matrices all hold the same suh keeps it once on each
 * card (ds41f_tp_layer_scales.h), 0 in every matrix; the same bits */
uint32_t ds41f_fitq_layer_input_scales = 1;
/* FITQ's prefill TC MoE: 1 (the default) each operand row's sum once, in its operand launch (the GEMMs' _rs forms), 0
 * in every GEMM column block; the same bits */
uint32_t ds41f_fitq_prefill_row_sums = 1;
/* FITQ's prefill TC MoE operands (enum exl3_tc_form): EXL3_TC_FORM_F16 (0), or EXL3_TC_FORM_I8X2 (1, TP4_FITQ's
 * default where the command takes the lane stream and shared operand rows: knob_defaults; an explicit 1 without them
 * refuses to start) on the layers whose gate/up operand is one a row, two INT8 planes a value as the decode's; other
 * bits */
uint32_t ds41f_fitq_prefill_form = EXL3_TC_FORM_F16;
/* a mul1 map's prefill TC MoE operands (enum exl3_tc_form): EXL3_TC_FORM_F16 (0, the default), or EXL3_TC_FORM_I8X2
 * (1): two INT8 planes a value over the weights' codes rounded to a byte, on a call whose experts are one width a rank
 * (--exl3_expert_rotation 0 or 3); other bits */
uint32_t ds41f_exl3_prefill_form = EXL3_TC_FORM_F16;
/* the plans' DS41F_LIMIT_WORD_PP_EXL3_TC, set with the knobs' defaults (knob_defaults): PP5_A4NX's 1 + its form, with
 * DS41F_PP_EXL3_TC_WARP_COMBINE under --exl3_tc_group_combine=0 */
static uint32_t ds41f_pp_exl3_tc;
uint32_t ds41f_tp_queries_piece =
	1; /* tp4_exl3: a wide program's queries over each piece with wq_b (the same bits;
					 ri05 30K -77 ms); 0: a span at a time from the heads copied into the full
					 rows */
uint32_t ds41f_tp_index_span =
	1; /* tp4_exl3: a chunk's index scans and selections a span of rows a launch (same
				      bits; ri05 30K -51 ms); 0: a slab of 8 rows a launch */
uint32_t ds41f_tp_core_compact_halves =
	1; /* tp4_exl3: a split half's core into wo_a's compact rows (same bits;
					       ri06: -9 / -11 ms); 0: the full rows and a copy */
uint32_t ds41f_dense_skinny_bf16; /* tp4_exl3 class 80: BF16 skinny dense products' outputs a block above 48 rows */
uint32_t ds41f_dense_skinny_f32; /* tp4_exl3 class 80: float32-weight skinny products' outputs a block above 48 rows */
/* class 80, tp4_exl3 and PP5: the wide dense products of 64 rows or more staged, up to 64 outputs a block (the same
 * bits; one CMP, 1,024 rows: a router's 921 -> 543 us, a compressor's 1,231 -> 708) */
uint32_t ds41f_prompt_products;
uint32_t ds41f_prefill_fast_math;
uint32_t ds41f_dense_staged = DENSE_STAGED_MOST_OUTPUTS;
/* Original TP4 CMP prefill: opt in to the existing guarded BF16 staged dense form. */
uint32_t ds41f_original_dense_staged;
uint32_t ds41f_original_head_offload; /* experimental target-only four-CMP head; default keeps native PRO */
uint32_t ds41f_original_wide_experts; /* compatible TP4_PRO recipes default to one wide expert pass */
uint32_t ds41f_tp_graph_parts =
	1; /* TP: a card's step graph behind the prefill cone in this many parts */
uint32_t ds41f_tp_ordered_wide; /* TP EXL3: wide attention trunk products by the ordered wide form (same bits) */
uint32_t ds41f_tp_graph_branches =
	1; /* TP EXL3 TC MoE: the shared expert a graph branch beside the routed (same bits,
					  engab18 -0.34 ms a C1 round); 2: BATCH steps too; 0: one chain */
uint32_t ds41f_tp_piece_rings; /* TP BF16 recipe: wide steps' BF16 rings over 64-row pieces, not 8-row slabs */
uint32_t ds41f_tp_trunk_shape_slices =
	1; /* tp4_exl3: thin trunk products at the slice count measured for their
					       shard shape (trunk01; ordered chains: the same bits at any count); 0:
					       4 */
uint32_t ds41f_tp_bf16_slab_rings; /* 1: BF16 recipe chunked attention summed a slab at a time by the ring */
/* BF16 recipe chunked steps' sums: copy-engine owner sums and owner ring sums with the layer's halves overlapped (the
 * push's and the slab rings' bits; pf19: 30K-token prefill 19.08 -> 14.80 s) */
uint32_t ds41f_tp_wide_exchange = DS41F_TP_EXCHANGE_CE_RINGS;
uint32_t ds41f_tp_split_overlap =
	DS41F_SPLIT_JOINT_DOWN; /* ri01: identical (6: rb02 12.370 -> 12.057 s) */
uint32_t ds41f_tp_split_least_rows; /* split_overlap: chunks of fewer rows run whole (0: halves of more than 64 rows) */
uint32_t ds41f_tp_launch_trims =
	1; /* 0: the launches as before 3 Nov (ring input copies, wo_b's quantization) */
uint32_t ds41f_tp_full_split_overlap; /* the full programs' split_overlap mode (0: --tp_split_overlap's) */
uint32_t ds41f_tp_chunk_kernels;
uint32_t ds41f_tp_chunk_core =
	1; /* chunked steps' attention core over the chunk (same bits; pf16: 18.93 -> 17.80 s) */
uint32_t ds41f_original_chunk_core; /* default 0: exact original attention retains its eight-row cores */
uint32_t ds41f_tp_replicated_embedding =
	1; /* tp4_exl3: every rank embeds its rows (same bits); 0: card 0 hands off */
uint32_t ds41f_tp_images; /* 1: images on the TP4 splits of a map (tensor_parallel/ds41f_tp_vision.h) */
uint32_t ds41f_image_wide_blocks =
	1; /* the image encoder's products by 128 rows a block; 0: by 16 (same bits) */
uint32_t ds41f_batch_draft_rows, ds41f_batch_wide_head;
uint32_t ds41f_original_batch; /* default 0: original TP4_PRO keeps THIN; 1: fixed native-tail BATCH48 */
uint32_t ds41f_batch_context_slabs; /* BATCH: a step's draft context in slabs of 8 rows (the thin steps' forms) */
/* BATCH: a BATCH program's rows the thin steps' bits (trunk_mma's _64 form at the thin splits, the target head at
 * the thin split, the TC MoE's short forms at every row count): a session's tokens independent of the batch */
uint32_t ds41f_batch_thin_bits = 1;
/* BATCH, with batch_thin_bits: a step of 9 to this many rows (at most 48) runs its trunk products by the grouped forms
 * (the 1-8-row forms over its row groups of 8: the thin bits in one launch, no partials); 0: trunk_mma's _64 form */
uint32_t ds41f_batch_grouped_rows = DS41F_DEFAULT_BATCH_GROUPED_ROWS;
uint32_t ds41f_batch_tc_paired; /* with batch_thin_bits: the TC MoE's short forms paired from so many rows */
uint32_t ds41f_batch_draft_slots_head; /* with --batch_wide_head: one verifier's draft head over 8 slots a position */
uint32_t ds41f_batch_row_sets; /* with batch_thin_bits: trunk products in row sets above --batch_grouped_rows */
/* A BATCH program's core, window and pools once over its slabs; retain compressor slots after the pools read them.
 * Level 3 preserves both reference widths and mixed-user outputs; level 2 remains selectable. */
uint32_t ds41f_batch_core_once = DS41F_DEFAULT_BATCH_CORE_ONCE;
uint32_t ds41f_tp_front_branch; /* thin coefficient fronts as side branches: 1 attention, 2 both (same bits) */
uint32_t ds41f_tp_core_heads; /* the attention core's most heads a block, 0 the measured rule (same bits) */
uint32_t ds41f_tp_decode_round_once; /* BF16 decode partials summed in FP32 at their owners, rounded once */
uint32_t ds41f_draft_bf16_rows; /* the draft layers' attention products of BF16 rows (drafts only) */
uint32_t ds41f_batch_draft_wide =
	DS41F_DEFAULT_BATCH_DRAFT_WIDE; /* 1 sums; 2 products; 3 cores over whole blocks */
uint32_t ds41f_draft_bf16_operands; /* class 80: the draft's quantized products of its rows' BF16 values (drafts) */
/* the BF16 ring sums with column owners: a row's order of additions independent of its place in the step, so a
 * T=0 stream's bits do not depend on the batch or the schedule (default since 3 Nov, owner: new references 30K
 * 41eeb9c16e10, Fraser f49e8badff47); 0: row-quarter owners, the old reference order */
uint32_t ds41f_tp_ring_column_owners = 1;
/* a BATCH step's BF16 ring sums carry its live rows alone, not the program's: same bits, less on the wire */
uint32_t ds41f_tp_ring_live_rows;
uint32_t ds41f_exl3_expert_parts = DS41F_EXL3_EXPERT_REFERENCE_PARTS;
uint32_t ds41f_prefill_dead_halves =
	DS41F_DEAD_ROWS_TRIMMED; /* full programs leave the sums of a decoder layer's half
							     the cone never reads; 2: and every sum's copies the rows
							     before a half's first one it reads (ri01); 0: none */
uint32_t ds41f_prefill_tail_overlay =
	1; /* the tail programs' TC MoE workspace over the prefill form's (the same
					     launches and bits; 320-row tail: 244 MiB a card less) */
uint32_t ds41f_tp_exchange_priority; /* the sums' kernels ahead of a graph's other ready launches */
uint32_t ds41f_tp_compact_scratch; /* the chunks' expert workspaces over the attention core's arrays, the exchange
				    * regions one slot (the same launches and bits): 1 on TP4_FITQ (knob_defaults), the
				    * split it was run on cards with */
/* full index scans two rows a rank, gathered: 1 a thin step's; 2 a BATCH step's too; 3 of them those of 8 rows for four
 * sessions or more */
uint32_t ds41f_tp_index_share;
uint32_t ds41f_prefill_row_owners;
uint32_t ds41f_prefill_row_waits = DS41F_ROW_WAITS_STRIPED;
uint32_t ds41f_prefill_row_heads = 1;
/* embed.weight of a TP4 split of a map: a copy a card, or one in page-locked host memory (always, or where the cards
 * have no room for the sessions asked for with it) */
uint32_t ds41f_tp_embedding_in_host = DS41F_SAVING_FITTED;
uint32_t ds41f_tp_index_key_shares = DS41F_SAVING_FITTED;
uint32_t ds41f_tp_engram_split; /* the n-gram layers' key projection a stream a rank, their gates gathered */
/* a tail program's trunk products one launch over its 64-row groups (the same bits; rk03c: the 2K prompt -12 ms with
 * the 320-row tail, -15 ms with the 448-row one, identical) */
uint32_t ds41f_prefill_tail_sets = 1;
uint32_t ds41f_official_hc_rows; /* 0 retains existing arithmetic; else pinned HC reference call shape. */
uint32_t ds41f_official_reference; /* 0: existing forms; 1: original PP THIN serial M1 reference recipe. */
uint32_t ds41f_tp_wire_bf16; /* TP-only explicit wire cast; PP retains its original numerical contract. */
/* PP5: the attention pools' entries as the reference's 288-byte FP4 records (ds41f_attention_state_records.h), lossy
 * (exactness=fast); 0: FP16 entries */
uint32_t ds41f_attention_pool_fp4;
/* the index keys as the reference rounds them, 68 bytes a key (ds41f_attention_state_records.h), and the index queries
 * rounded alike: slightly other selections now and then; 0: FP16 keys, 256 bytes */
uint32_t ds41f_index_keys_fp4;
/* thin steps on areas and card queues of their own (ds41f_plan_lane_create, step.h) while a prompt is read, so that
 * they pass its chunks; the same bits. The most of them in flight while a prompt's step is: more decode
 * faster and read slower. 0: every step on the cards' one queue, in order */
#define DECODE_LANE_MOST 8u /* the deepest pipeline (step.h) */
uint32_t ds41f_decode_lane;
/* how long a prompt's chunk lets a decode step on its card go ahead before each of its long launches, at most, in
 * hundredths of the chunk's own time there since it last did (hold_records.h); the same bits. 0: it does not;
 * 100 on PP5 with --focus=decode */
#define DECODE_LANE_HOLD_MOST 100u
uint32_t ds41f_decode_lane_hold;
/* from so many users who write answers on, two of them share a step of the pipeline when more are ready than steps may
 * fly (scheduler_flights.c): the card with the head drafts for both behind one step's rows. The same bits a row. 0:
 * every step has one drafting user */
uint32_t ds41f_pair_max_users = DS41F_DRAFT_PAIR;
static bool lane_more_steps_from_given;
static bool pair_target_rows_given;
static bool tp_chunk_kernels_given;
static bool pair_max_users_given;
/* SHARED_SLABS_ROWS: a step of three users or more may have two slabs of rows, where so many of their proposals are
 * likely to stand. The same bits a row */
uint32_t ds41f_pair_target_rows = LINEAR_MAXIMUM_ROWS;
uint32_t ds41f_pair_users_from;
uint32_t ds41f_pair_draft_top1;
/* the same for the decode lane's steps while a prompt is read, and how many of them fly at most while they take two:
 * fewer leave the prompt more of the cards (0: --decode_lane's). The same bits a row */
uint32_t ds41f_lane_pair_users_from;
uint32_t ds41f_lane_pair_steps;
/* from so many of those users on, one step of the lane more in flight: they gain more by it than the prompt loses */
uint32_t ds41f_lane_more_steps_from;
/* PP5: the draft's own head and Markov head in 4 bits beside the target's bfloat16 ones (340 MB on the PRO, packed at
 * load), each draft position one launch (ds41f_draft_head_records.h): other proposals now and then, the same tokens.
 * 1 on PP5's and PP5_FITQ2's serve and generate unless given (knob_defaults); capture, which reads whole logits,
 * keeps 0 */
uint32_t ds41f_draft_quantized_head;
/* PP5's draft head by codes, at a temperature: the weight in percent of a proposed token's logit against the draw's own
 * noise, whose draws the target's sampler shares; other proposals now and then, the same tokens (100 up to v0.0.17) */
uint32_t ds41f_draft_race_percent = DS41F_DRAFT_RACE_PERCENT;
/* The pipelines: the draft's copy of embed.weight on the PRO in int8 a row with a float32 scale a row (631.7 MiB in
 * place of 1,262.5, quantized by the host at load): other proposals now and then, the same tokens. 1 on PP5 and
 * PP5_FITQ2 unless given (knob_defaults; 21 Dec 2026: the drafts' acceptance unchanged, and six sessions of 1M fit with
 * both heads) */
uint32_t ds41f_draft_quantized_embedding;
/* PP5 and PP5_FITQ2: a thin step's token from a 5-bit copy of the head, its error bounded a row, and the bfloat16 rows
 * of the tokens that can still win (ds41f_head_screen_records.h; 420 MB on the PRO, 84 MB beside the draft's copy,
 * packed at load): the same tokens and logits. 1 on their serve and generate beside the draft's two copies unless given
 * (knob_defaults) */
uint32_t ds41f_head_screen;
/* PP5: a chunk's attention cores and index scans over 64 rows a launch, its state writes over the chunk, in place of 8
 * rows a launch (scratch at 1M: 9 MiB a card more, 69 where an index is scanned): the same bits, fewer processors idle
 * at each launch's end */
uint32_t ds41f_span_core = 1;
/* PP5 and PP5_A4NX: the bits of a routed E2M1 expert's scale code on a card. 4: the codes of a matrix as differences
 * from its least one, packed by the cards behind the load (ds41f_packing.h), 202.5 MiB less a layer; a matrix whose
 * codes span more than 15 is refused by name. 8: as the pack has them. The same bits */
uint32_t ds41f_expert_scale_bits = DS41F_EXPERT_SCALE_BYTE_BITS;
/* a chunk's attention core on a CMP card: the softmax of a row and head once, in a launch of its own, then the values
 * from its weights, on PP5 the 64 heads a block, in place of the softmax again in each of the row's four blocks of
 * dims; the same bits (default since 22 Dec 2026) */
uint32_t ds41f_core_softmax_once = 1;
/* PP5: a prompt chunk's attention core on a CMP card, its scores and its values, with a block a row in place of ten and
 * four, over spans of up to 512 rows whose scratch lies in the routed experts' pair arrays; the same bits. 0: never;
 * 1: every chunk (v0.0.18's default); DS41F_CORE_ROW_BLOCKS_BY_LOAD: the chunks that begin while fewer sessions decode
 * than read a prompt, or none decodes; the others, at a tie too, in the ten and four blocks over spans of 64 rows,
 * which slow a decoder less (default). DS41F_CORE_ROW_BLOCKS_JOINED (PP5_FITQ2's default): as that, the row form's
 * softmax in its values' block, and in every such chunk the dense products' inputs packed and their results
 * written in whole words. DS41F_CORE_ROW_BLOCKS_BESIDE: as that, and the others' spans of 64 rows of a pooled layer in
 * two launches, the scores by two blocks a row and the joined values, in place of three.
 * On TP4_FITQ2 with bit 1 of --tp_chunk_kernels and values 1 to 3, a wide chunk or half from 512 rows takes
 * two launches per pooled layer for the heads of a rank. */
uint32_t ds41f_core_row_blocks = DS41F_CORE_ROW_BLOCKS_BY_LOAD;
/* the rows from which a prompt chunk's routed experts of the original format, on a CMP card in the reference order,
 * take the tiles of up to 64 rows an expert, not 8 rows at a time; the same bits (512 up to v0.0.17, and on a TP split
 * unless given) */
uint32_t ds41f_expert_tile_rows = EXPERT_ORDERED_MINIMUM_ROWS;
/* the most segments an index scan's launch of 16 rows and more, a prompt chunk's, cuts its rows' key tiles into on a
 * CMP card; 0: one per 16 tiles of the context limit, 4,096 or 8,192 at 1M, of which a prompt of 50K tokens fills a
 * block each with a tile or two and whose rest return at once. Fewer rows, a decode step's, keep that count: 8 rows at
 * a full 1M session are faster with it. The same bits (256 since 22 Dec 2026) */
uint32_t ds41f_index_scan_segments = DS41F_INDEX_SCAN_SEGMENTS_CHUNK;
/* the scans and selections of a prompt chunk's spans, 32 to 64 rows, on the pooled layers (2, 8, 14) of a CMP card by
 * the kernels made for them (ds41f_index_scan_records.h, the span forms): the same bits, sooner the more tokens a
 * session holds (1 on PP5 and the splits of a FITQ 2.0 folder: whole prompts are measured on them, but for PP4_FITQ2,
 * PP5_FITQ2's pipeline); 0: by the kernels of every other scan */
uint32_t ds41f_index_span_kernels;
/* the samplers' top_k bound, the k-th largest key, in one pass (sampler_records.h top_k_single): the keys at or above
 * the k-th largest of the threads' own largest keys, sorted, the four shards' lists once exchanged; the same key, so
 * the same bits on every split (7 Dec 2026: top_k=20 decodes at the top_k=0 rate); 2 (the default): on shards the
 * nucleus of a top_p below 1 from one exchange of lists too, not 33; 0: the 64-pass bisection (a 4-rank exchange each
 * on shards) */
uint32_t ds41f_sampler_top_k_single = DS41F_SAMPLER_NUCLEUS_LISTS;
/* a TP split's draft samplers find the nucleus of top_p below 1 too (an exchange a position more, 33 without
 * --sampler_top_k_single=2); 0: they take top_p as 1.
 * The target's sampler answers either way: the same bits */
uint32_t ds41f_tp_draft_top_p;

/* Its knobs' rows of the cli's option scan, scanned after the engine's: each its name with the "=", its variable
 * above, its range, how many values it takes and the commands that take it (common/option_table.h) */
const struct number_option ds41f_number_options[DS41F_NUMBER_OPTIONS] = {
	{ "--tp_code_wire=", &ds41f_tp_code_wire, 0, 1, 1, TAKEN_BY_ALL },
	{ "--exl3_expert_parts=", &ds41f_exl3_expert_parts,
	  DS41F_EXL3_EXPERT_REFERENCE_PARTS, DS41F_EXL3_EXPERT_OPTIONAL_PARTS,
	  1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_attention_owner=", &ds41f_tp_attention_owner, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_head_shards=", &ds41f_tp_head_shards, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_exact_dense=", &ds41f_tp_exact_dense, 0, 1, 1, TAKEN_BY_ALL },
	{ "--tp_draft_shards=", &ds41f_tp_draft_shards, 0, 1, 1, TAKEN_BY_ALL },
	{ "--tp_draft_layers=", &ds41f_tp_draft_layers, 0, 1, 1, TAKEN_BY_ALL },
	{ "--tp_head_stream=", &ds41f_tp_head_stream, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--exl3_fast_products=", &ds41f_exl3_fast_products, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--exl3_wide_entry=", &ds41f_exl3_wide_entry, 0, 1, 1, TAKEN_BY_ALL },
	{ "--exl3_tc_moe=", &ds41f_exl3_tc_moe, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--exl3_tc_product_blocks=", &ds41f_exl3_tc_product_blocks, 0,
	  DS41F_TC_PRODUCT_BLOCKS_MOST, 1, TAKEN_BY_ALL },
	{ "--exl3_expert_rotation=", &ds41f_exl3_expert_rotation, 0,
	  DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_head_mma=", &ds41f_tp_head_mma, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_trunk_mma=", &ds41f_tp_trunk_mma, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_trunk_mma_fused=", &ds41f_tp_trunk_mma_fused, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_trunk_mma_thin_splits=", &ds41f_tp_trunk_mma_thin_splits, 0, 1,
	  1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_router_mma=", &ds41f_tp_router_mma, 0, 2, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_gather_balance=", &ds41f_tp_gather_balance, 0,
	  DS41F_GATHER_BALANCE_WEIGHTED, 1, TAKEN_BY_ALL },
	{ "--tp_pool_chunk=", &ds41f_tp_pool_chunk, 0, 1, 1, TAKEN_BY_ALL },
	{ "--tp_pool_gather=", &ds41f_tp_pool_gather, 0, 1, 1, TAKEN_BY_ALL },
	{ "--tp_router_first_whole=", &ds41f_tp_router_first_whole, 0, 1, 1,
	  TAKEN_BY_ALL },
	/* the same bits alone, others with bits 4 and 8 of --prefill_fast_math, which then reach these chunks too */
	{ "--tp_sum_1024=", &ds41f_tp_sum_1024, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_sum_card=", &ds41f_tp_sum_card, 0, BACKEND_MAXIMUM_CARDS - 1u,
	  1, TAKEN_BY_ALL },
	{ "--tp_router_gather_rows=", &ds41f_tp_router_gather_rows, 32,
	  DS41F_TP_LARGE_ROWS, 1, TAKEN_BY_ALL },
	{ "--exl3_tcp_two_blocks=", &ds41f_exl3_tcp_two_blocks, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--exl3_tc_form=", &ds41f_exl3_tc_form, 0, EXL3_TC_FORMS - 1u, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--fitq_decode_k_order=", &ds41f_fitq_decode_k_order, 0,
	  EXL3_TC_K_ORDERS - 1u, 1, TAKEN_BY_ALL },
	{ "--fitq_decode_two_blocks=", &ds41f_fitq_decode_two_blocks, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--fitq_decode_pointer_passes=", &ds41f_fitq_decode_pointer_passes, 0,
	  1, 1, TAKEN_BY_ALL },
	{ "--fitq_decode_lean_items=", &ds41f_fitq_decode_lean_items, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--fitq_decode_activate_ahead=", &ds41f_fitq_decode_activate_ahead, 0,
	  1, 1, TAKEN_BY_ALL },
	{ "--fitq_decode_integer_sums=", &ds41f_fitq_decode_integer_sums, 0, 8,
	  1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--fitq_decode_down_stash=", &ds41f_fitq_decode_down_stash, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--fitq_decode_half_activation=", &ds41f_fitq_decode_half_activation,
	  0, 1, 1, TAKEN_BY_ALL },
	{ "--exl3_tc_group_combine=", &ds41f_exl3_tc_group_combine, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--a4nx_decode_pointer_steps=", &ds41f_a4nx_decode_pointer_steps, 0,
	  1, 1, TAKEN_BY_ALL },
	{ "--fitq_prefill_row_sums=", &ds41f_fitq_prefill_row_sums, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--fitq_prefill_form=", &ds41f_fitq_prefill_form, 0,
	  EXL3_TC_FORM_I8X2, 1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--exl3_prefill_form=", &ds41f_exl3_prefill_form, 0,
	  EXL3_TC_FORM_I8X2, 1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--fitq_shared_operand_rows=", &ds41f_fitq_shared_operand_rows, 0,
	  EXL3_TC_SHARED_ROWS_SPREAD, 1, TAKEN_BY_ALL },
	{ "--fitq_layer_input_scales=", &ds41f_fitq_layer_input_scales, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_queries_piece=", &ds41f_tp_queries_piece, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_index_span=", &ds41f_tp_index_span, 0, 1, 1, TAKEN_BY_ALL },
	{ "--tp_core_compact_halves=", &ds41f_tp_core_compact_halves, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--dense_skinny_bf16=", &ds41f_dense_skinny_bf16, 0,
	  DS41F_DENSE_SKINNY_MOST_OUTPUTS, 1, TAKEN_BY_ALL },
	{ "--dense_skinny_f32=", &ds41f_dense_skinny_f32, 0,
	  DS41F_DENSE_SKINNY_MOST_OUTPUTS, 1, TAKEN_BY_ALL },
	{ "--prompt_products=", &ds41f_prompt_products, 0, DS41F_PROMPT_ALL, 1,
	  TAKEN_BY_ALL },
	{ "--prefill_fast_math=", &ds41f_prefill_fast_math, 0, DS41F_FAST_ALL,
	  1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--dense_staged=", &ds41f_dense_staged, 0, DENSE_STAGED_MOST_OUTPUTS,
	  1, TAKEN_BY_ALL },
	{ "--original_dense_staged=", &ds41f_original_dense_staged, 0,
	  DENSE_STAGED_OUTPUTS, 1, TAKEN_BY_ALL },
	{ "--original_head_offload=", &ds41f_original_head_offload, 0,
	  DS41F_HEAD_MODE_BANKED, 1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--original_wide_experts=", &ds41f_original_wide_experts, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_graph_parts=", &ds41f_tp_graph_parts, 1,
	  DS41F_TP_MOST_GRAPH_PARTS, 1, TAKEN_BY_ALL },
	{ "--tp_ordered_wide=", &ds41f_tp_ordered_wide, 0, 1, 1, TAKEN_BY_ALL },
	{ "--tp_graph_branches=", &ds41f_tp_graph_branches, 0, 2, 1,
	  TAKEN_BY_ALL },
	{ "--tp_piece_rings=", &ds41f_tp_piece_rings, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_trunk_shape_slices=", &ds41f_tp_trunk_shape_slices, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_bf16_slab_rings=", &ds41f_tp_bf16_slab_rings, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_wide_exchange=", &ds41f_tp_wide_exchange, 0,
	  DS41F_TP_EXCHANGE_CE_RINGS, 1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_split_overlap=", &ds41f_tp_split_overlap, 0,
	  DS41F_SPLIT_JOINT_DOWN, 1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_split_least_rows=", &ds41f_tp_split_least_rows, 0,
	  DS41F_TP_SPLIT_MOST_ROWS, 1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_launch_trims=", &ds41f_tp_launch_trims, 0, 1, 1, TAKEN_BY_ALL },
	{ "--tp_full_split_overlap=", &ds41f_tp_full_split_overlap, 0,
	  DS41F_SPLIT_JOINT_DOWN, 1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_chunk_kernels=", &ds41f_tp_chunk_kernels, 0, DS41F_TP_CHUNK_ALL,
	  1, TAKEN_BY_ALL },
	{ "--tp_chunk_core=", &ds41f_tp_chunk_core, 0, 1, 1, TAKEN_BY_ALL },
	{ "--original_chunk_core=", &ds41f_original_chunk_core, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--original_batch=", &ds41f_original_batch, 0, 1, 1,
	  TAKEN_BY_SERVE | CHANGES_BITS },
	{ "--tp_replicated_embedding=", &ds41f_tp_replicated_embedding, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_images=", &ds41f_tp_images, 0, 1, 1, TAKEN_BY_ALL },
	{ "--image_wide_blocks=", &ds41f_image_wide_blocks, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--batch_draft_rows=", &ds41f_batch_draft_rows, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--batch_wide_head=", &ds41f_batch_wide_head, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE | CHANGES_BITS },
	{ "--batch_context_slabs=", &ds41f_batch_context_slabs, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--batch_thin_bits=", &ds41f_batch_thin_bits, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE | CHANGES_BITS },
	{ "--batch_tc_paired=", &ds41f_batch_tc_paired, 0,
	  PROGRAM_BATCH_MOST_ROWS, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--batch_draft_slots_head=", &ds41f_batch_draft_slots_head, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--batch_row_sets=", &ds41f_batch_row_sets, 0,
	  DS41F_MOST_BATCH_ROW_SETS, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--batch_core_once=", &ds41f_batch_core_once, 0, 3, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--tp_front_branch=", &ds41f_tp_front_branch, 0, 2, 1, TAKEN_BY_ALL },
	{ "--tp_core_heads=", &ds41f_tp_core_heads, 0, DS41F_MOST_CORE_HEADS, 1,
	  TAKEN_BY_ALL },
	{ "--tp_decode_round_once=", &ds41f_tp_decode_round_once, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--draft_bf16_rows=", &ds41f_draft_bf16_rows, 0, 1, 1, TAKEN_BY_ALL },
	{ "--batch_draft_wide=", &ds41f_batch_draft_wide, 0, 3, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--draft_bf16_operands=", &ds41f_draft_bf16_operands, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--batch_grouped_rows=", &ds41f_batch_grouped_rows, 0,
	  DS41F_MOST_BATCH_GROUPED_ROWS, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--tp_ring_column_owners=", &ds41f_tp_ring_column_owners, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--tp_ring_live_rows=", &ds41f_tp_ring_live_rows, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_wire_bf16=", &ds41f_tp_wire_bf16, ORDERED_PUSH_FP32,
	  ORDERED_PUSH_BF16, 1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--prefill_tail_overlay=", &ds41f_prefill_tail_overlay, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--tp_exchange_priority=", &ds41f_tp_exchange_priority, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_compact_scratch=", &ds41f_tp_compact_scratch, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_index_share=", &ds41f_tp_index_share, 0,
	  DS41F_INDEX_SHARE_VERIFIERS, 1, TAKEN_BY_ALL },
	{ "--tp_engram_split=", &ds41f_tp_engram_split, 0, 1, 1, TAKEN_BY_ALL },
	{ "--prefill_row_owners=", &ds41f_prefill_row_owners, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--prefill_row_waits=", &ds41f_prefill_row_waits, 0,
	  DS41F_ROW_WAITS_STRIPED, 1, TAKEN_BY_ALL },
	{ "--prefill_row_heads=", &ds41f_prefill_row_heads, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--tp_embedding_in_host=", &ds41f_tp_embedding_in_host, 0,
	  DS41F_SAVING_FITTED, 1, TAKEN_BY_ALL },
	{ "--tp_index_key_shares=", &ds41f_tp_index_key_shares, 0,
	  DS41F_SAVING_FITTED, 1, TAKEN_BY_ALL },
	{ "--prefill_tail_sets=", &ds41f_prefill_tail_sets, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--prefill_dead_halves=", &ds41f_prefill_dead_halves, 0,
	  DS41F_DEAD_ROWS_TRIMMED, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--official_hc_rows=", &ds41f_official_hc_rows, 0,
	  LINEAR_MAXIMUM_ROWS, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE | CHANGES_BITS },
	{ "--official_reference=", &ds41f_official_reference, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE | CHANGES_BITS },
	{ "--attention_pool_fp4=", &ds41f_attention_pool_fp4, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--index_keys_fp4=", &ds41f_index_keys_fp4, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--decode_lane=", &ds41f_decode_lane, 0, DECODE_LANE_MOST, 1,
	  TAKEN_BY_SERVE },
	{ "--decode_lane_hold=", &ds41f_decode_lane_hold, 0,
	  DECODE_LANE_HOLD_MOST, 1, TAKEN_BY_SERVE },
	{ "--pair_max_users=", &ds41f_pair_max_users, DS41F_DRAFT_PAIR,
	  DS41F_DRAFT_GROUP, 1, TAKEN_BY_SERVE },
	{ "--pair_target_rows=", &ds41f_pair_target_rows, LINEAR_MAXIMUM_ROWS,
	  SHARED_SLABS_ROWS, 1, TAKEN_BY_SERVE },
	{ "--pair_draft_top1=", &ds41f_pair_draft_top1, 0, 1, 1,
	  TAKEN_BY_SERVE },
	{ "--pair_users_from=", &ds41f_pair_users_from, 0,
	  STEP_BATCH_MOST_SLOTS, 1, TAKEN_BY_SERVE },
	{ "--lane_pair_users_from=", &ds41f_lane_pair_users_from, 0,
	  STEP_BATCH_MOST_SLOTS, 1, TAKEN_BY_SERVE },
	{ "--lane_pair_steps=", &ds41f_lane_pair_steps, 0, DECODE_LANE_MOST, 1,
	  TAKEN_BY_SERVE },
	{ "--lane_more_steps_from=", &ds41f_lane_more_steps_from, 0,
	  STEP_BATCH_MOST_SLOTS, 1, TAKEN_BY_SERVE },
	{ "--draft_quantized_head=", &ds41f_draft_quantized_head, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--draft_race_percent=", &ds41f_draft_race_percent,
	  DS41F_DRAFT_RACE_LEAST_PERCENT, DS41F_DRAFT_RACE_MOST_PERCENT, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--draft_quantized_embedding=", &ds41f_draft_quantized_embedding, 0,
	  1, 1, TAKEN_BY_ALL },
	{ "--head_screen=", &ds41f_head_screen, 0, 1, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--span_core=", &ds41f_span_core, 0, 1, 1, TAKEN_BY_ALL },
	{ "--expert_scale_bits=", &ds41f_expert_scale_bits,
	  DS41F_EXPERT_SCALE_NIBBLE_BITS, DS41F_EXPERT_SCALE_BYTE_BITS, 1,
	  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	{ "--core_softmax_once=", &ds41f_core_softmax_once, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--core_row_blocks=", &ds41f_core_row_blocks, 0,
	  DS41F_CORE_ROW_BLOCKS_BESIDE, 1, TAKEN_BY_ALL },
	{ "--expert_tile_rows=", &ds41f_expert_tile_rows,
	  EXPERT_ORDERED_LEAST_ROWS, EXPERT_ORDERED_MOST_ROWS, 1,
	  TAKEN_BY_ALL },
	{ "--index_scan_segments=", &ds41f_index_scan_segments, 0,
	  DS41F_INDEX_SCAN_SEGMENTS_MOST, 1, TAKEN_BY_ALL },
	{ "--index_span_kernels=", &ds41f_index_span_kernels, 0, 1, 1,
	  TAKEN_BY_ALL },
	{ "--sampler_top_k_single=", &ds41f_sampler_top_k_single, 0,
	  DS41F_SAMPLER_NUCLEUS_LISTS, 1, TAKEN_BY_ALL },
	{ "--tp_draft_top_p=", &ds41f_tp_draft_top_p, 0, 1, 1, TAKEN_BY_ALL },
	{ "--fitq2_original_from=", &ds41f_fitq2_original_from, 1, DS41F_LAYERS,
	  1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--fitq2_dense=", &ds41f_fitq2_dense, FITQ2_DENSE_ORIGINAL,
	  FITQ2_DENSE_NARROWER_UNSHARED, 1, TAKEN_BY_ALL | CHANGES_BITS },
	{ "--fitq2_tables=", &ds41f_fitq2_tables, 0, 1, 1,
	  TAKEN_BY_ALL | CHANGES_BITS },
	{ "--fitq2_fast=", &ds41f_fitq2_fast, 0, DS41F_FITQ2_FAST_ALL, 1,
	  TAKEN_BY_ALL },
	{ "--routed_first=", &ds41f_routed_first, 0, 1, 1, TAKEN_BY_ALL },
	{ "--step_shell_kernels=", &ds41f_step_shell_kernels, 0,
	  DS41F_STEP_SHELL_ALL, 1, TAKEN_BY_ALL },
	{ "--spread_prompt_layers=", &ds41f_spread_prompt_layers, 0, 1, 1,
	  TAKEN_BY_ALL }
};

/* A group's rows fit the cli's room, held at compile time (each group, before it is written out) */
#define GROUP_FITS(rows)                                                       \
	_Static_assert(                                                        \
		sizeof(rows) / sizeof((rows)[0]) <= MODEL_GROUP_MOST_REFUSALS, \
		"a refusal group has room in the cli (model_options.h)")

/* what the command's split serves (gpu_splits.h): the pipeline over the cards, the maps of that format, and both: a
 * pipeline of a map, whose CMPs' layers run on the tensor cores at the full intermediate */
static bool is_pipeline(const struct engine_option_values *values)
{
	return gpu_splits[values->split].shape == GPU_SPLIT_PIPELINE;
}
static bool serves_map(const struct engine_option_values *values,
		       enum weight_format_code format)
{
	return gpu_splits[values->split].map_format == format;
}
static bool serves_tp_fitq2(const struct engine_option_values *values)
{
	return serves_map(values, WEIGHT_FORMAT_FITQ2) &&
	       gpu_splits[values->split].shape != GPU_SPLIT_PIPELINE;
}
/* TP4_FITQ2's own defaults, the same bits as without them (2.60 bpw map, 1M, four sessions, 29 Dec 2026): a cold 60K
 * 10,277 -> 9,840 ms, one to four users each as fast or faster */
static void tp_fitq2_default_set(const uint32_t *number)
{
	if (number == &ds41f_prompt_products)
		ds41f_prompt_products = DS41F_PROMPT_TP4;
	else if (number == &ds41f_fitq2_fast)
		ds41f_fitq2_fast = DS41F_FITQ2_FAST_ALL;
	else if (number == &ds41f_tp_chunk_kernels)
		ds41f_tp_chunk_kernels = DS41F_TP_CHUNK_ALL;
	else if (number == &ds41f_tp_engram_split)
		ds41f_tp_engram_split = 1u;
}
/* the split's map holds a codebook whose kernels have the lane orders (exl3_codebooks.h) */
static bool map_has_lane_orders(const struct engine_option_values *values)
{
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(exl3_codebook_of_format(
			gpu_splits[values->split].map_format));
	return kernels != NULL && kernels->lane_orders;
}
static bool is_pipeline_of_map(const struct engine_option_values *values)
{
	return is_pipeline(values) && !serves_map(values, WEIGHT_FORMAT_NONE);
}
/* PP5_FITQ2 and PP4_FITQ2 */
static bool is_pipeline_of_fitq2(const struct engine_option_values *values)
{
	return is_pipeline(values) && serves_map(values, WEIGHT_FORMAT_FITQ2);
}

/* The pipelines whose last card draws a step's tokens and its drafts from copies by codes of the heads and the
 * embedding: the original weights' and a FITQ 2.0 map's */
static bool draws_by_codes(const struct engine_option_values *values)
{
	return values->split == GPU_SPLIT_PP5 || is_pipeline_of_fitq2(values);
}

/* The rows of a group written out: its count, or MODEL_GROUP_NO_ROOM when refusals_out has no room for them */
static uint32_t refusals_written(const struct parse_refusal *refusals,
				 size_t count,
				 struct parse_refusal *refusals_out,
				 uint32_t capacity)
{
	if (refusals_out == NULL || count > capacity)
		return MODEL_GROUP_NO_ROOM;
	(void)memcpy(refusals_out, refusals, count * sizeof(refusals[0]));
	return (uint32_t)count;
}

#define OVERLAP_LEAST_PIPELINE_STEPS \
	2u /* --tp_pipeline_overlap: a step beside the next */
#define PREFIX_STABLE_SMALL_ROWS \
	1024u /* --prefill_prefix_stable's --wide_rows */
#define PREFIX_STABLE_LARGE_ROWS 2048u

/* The rows of a written group written out: its count, or MODEL_GROUP_NO_ROOM when refusals_out has no room for them */
static uint32_t written_rows(const struct parse_refusal_written *refusals,
			     size_t count,
			     struct parse_refusal_written *refusals_out,
			     uint32_t capacity)
{
	if (refusals_out == NULL || count > capacity)
		return MODEL_GROUP_NO_ROOM;
	(void)memcpy(refusals_out, refusals, count * sizeof(refusals[0]));
	return (uint32_t)count;
}

static void text_written(const void *state)
{
	(void)fputs(state, stderr);
}

/* A BATCH serve's sessions, named; state: the values. Original BATCH runs exactly DS41F_ORIGINAL_BATCH_SESSIONS
 * (its programs'); TP4_EXL3 BATCH at most its split's (split_batch_sessions_most), --session_slots=max the fit's count
 * up to it. */
static void batch_sessions_written(const void *state)
{
	const struct engine_option_values *const values = state;
	const uint32_t most =
		split_batch_sessions_most(&ds41f_splits[values->split]);
	if (ds41f_original_batch != 0 && values->session_slots_max)
		(void)fprintf(
			stderr,
			"serve: original BATCH (--original_batch) runs exactly %u sessions, and --session_slots=max "
			"(the default) is the fit: give --session_slots=%u\n",
			DS41F_ORIGINAL_BATCH_SESSIONS,
			DS41F_ORIGINAL_BATCH_SESSIONS);
	else if (ds41f_original_batch != 0)
		(void)fprintf(
			stderr,
			"serve: original BATCH (--original_batch) runs exactly %u sessions, not "
			"--session_slots=%" PRIu32
			": give --session_slots=%u\n",
			DS41F_ORIGINAL_BATCH_SESSIONS, values->session_slots,
			DS41F_ORIGINAL_BATCH_SESSIONS);
	else
		(void)fprintf(
			stderr,
			"serve: BATCH (--batch_rows) runs at most %" PRIu32
			" sessions here, not --session_slots=%" PRIu32
			": give --session_slots=max (the fit's count up to %" PRIu32
			") or at most %" PRIu32
			", or serve without the BATCH knobs (thin steps) for %" PRIu32
			" sessions\n",
			most, values->session_slots, most, most,
			values->session_slots);
}

/* A BATCH serve's sessions: a written group of its own, evaluated where it stood (ds41f_options.h) */
uint32_t
ds41f_batch_sessions_refusals(const struct engine_option_values *values,
			      struct parse_refusal_written *refusals_out,
			      uint32_t capacity)
{
	if (values == NULL)
		return 0;
	const struct parse_refusal_written refusals[] = {
		{ values->is_serving &&
			  ((ds41f_original_batch != 0 &&
			    (values->session_slots_max ||
			     values->session_slots !=
				     DS41F_ORIGINAL_BATCH_SESSIONS)) ||
			   (ds41f_original_batch == 0 &&
			    values->batch_rows[0] != 0 &&
			    !values->session_slots_max &&
			    values->session_slots >
				    split_batch_sessions_most(
					    &ds41f_splits[values->split]))),
		  batch_sessions_written, values }
	};
	GROUP_FITS(refusals);
	return written_rows(refusals, sizeof(refusals) / sizeof(refusals[0]),
			    refusals_out, capacity);
}

/* The exact reference on TP4_EXL3: a written group of its own, evaluated where it stood (ds41f_options.h) */
uint32_t
ds41f_exl3_reference_refusals(const struct engine_option_values *values,
			      struct parse_refusal_written *refusals_out,
			      uint32_t capacity)
{
	if (values == NULL)
		return 0;
	const struct parse_refusal_written refusals[] = {
		{ ds41f_official_reference != 0 &&
			  gpu_split_tp4_exl3_engine(values->split),
		  text_written,
		  "reference arithmetic (EXL3: not official-exact)\n" }
	};
	GROUP_FITS(refusals);
	return written_rows(refusals, sizeof(refusals) / sizeof(refusals[0]),
			    refusals_out, capacity);
}

/* The head offload's recipe, then the exact reference's: a written group of its own, evaluated where they stood
 * (ds41f_options.h) */
uint32_t ds41f_reference_refusals(const struct engine_option_values *values,
				  struct parse_refusal_written *refusals_out,
				  uint32_t capacity)
{
	if (values == NULL)
		return 0;
	const struct parse_refusal_written refusals[] = {
		{ ds41f_original_head_offload != 0 &&
			  (!values->is_generating ||
			   values->split != GPU_SPLIT_PP5 ||
			   values->pro_emulation != 0 ||
			   ds41f_official_reference != 0 ||
			   ds41f_official_hc_rows != 0),
		  text_written,
		  "original_head_offload requires native original PP5 and the ordinary head recipe\n" },
		{ ds41f_official_reference != 0 &&
			  (values->split != GPU_SPLIT_PP5 ||
			   values->step_rows != 1u || values->wide_rows != 0 ||
			   values->full_steps != 0 ||
			   values->context_tokens >
				   DS41F_OFFICIAL_REFERENCE_CONTEXT_LIMIT ||
			   values->session_slots != 1u ||
			   values->speculative != SPECULATIVE_OFF ||
			   values->batch_rows[0] != 0 ||
			   ds41f_original_batch != 0 ||
			   values->pipeline_steps != 1u ||
			   values->chunks_in_flight != 1u ||
			   ds41f_official_hc_rows != 1u ||
			   values->pro_emulation != 0 ||
			   values->numerics != NUMERICS_EXACT ||
			   values->cmp_order != CMP_ORDER_REFERENCE ||
			   values->linear_profile != LINEAR_PROFILE_PRECISION ||
			   values->linear_order != LINEAR_ORDER_REFERENCE ||
			   values->tp_pipeline_overlap != 0 ||
			   ds41f_tp_wire_bf16 != 0 || ds41f_tp_code_wire != 0 ||
			   ds41f_tp_attention_owner != 0 ||
			   ds41f_original_chunk_core != 0 ||
			   ds41f_original_dense_staged != 0 ||
			   ds41f_original_wide_experts != 0 ||
			   (values->is_serving &&
			    (values->prefix_reuse != 0 ||
			     values->prefix_reuse_exact != 0 ||
			     values->session_fork != 0))),
		  text_written,
		  "official_reference requires original PP THIN serial M1, "
		  "reference numerics and no speculation; serve requires "
		  "prefix_reuse=0, prefix_reuse_exact=0 and session_fork=0\n" }
	};
	GROUP_FITS(refusals);
	return written_rows(refusals, sizeof(refusals) / sizeof(refusals[0]),
			    refusals_out, capacity);
}

/* --prefill_prefix_stable's recipe: a refusal group of its own, evaluated where it stood (ds41f_options.h) */
uint32_t ds41f_prefix_refusals(const struct engine_option_values *values,
			       struct parse_refusal *refusals_out,
			       uint32_t capacity)
{
	if (values == NULL)
		return 0;
	const struct parse_refusal refusals[] = {
		{ values->prefill_prefix_stable != 0 &&
			  (!gpu_split_tp4_exl3_engine(values->split) ||
			   ds41f_tp_wire_bf16 == 0 ||
			   ds41f_tp_ring_column_owners == 0 ||
			   ds41f_tp_wide_exchange !=
				   DS41F_TP_EXCHANGE_CE_RINGS ||
			   ds41f_tp_gather_balance != 0 ||
			   (ds41f_tp_full_split_overlap != 0 &&
			    ds41f_tp_full_split_overlap !=
				    ds41f_tp_split_overlap) ||
			   ds41f_batch_thin_bits == 0 ||
			   values->full_steps == 0 ||
			   values->prefill_cone == 0 ||
			   values->prefill_cone_skip != 1u ||
			   values->chunks_in_flight != 1u ||
			   values->prefill_fast_plan != 0 ||
			   values->prefill_chunk_rows != 0 ||
			   values->prefill_decode_rows != 0 ||
			   values->session_directory_given ||
			   values->prefill_margin <
				   values->prefix_stable_granule - 1u ||
			   (values->wide_rows != PREFIX_STABLE_SMALL_ROWS &&
			    values->wide_rows != PREFIX_STABLE_LARGE_ROWS) ||
			   (values->session_slots > 1u &&
			    values->prefill_first == 0 &&
			    values->prefill_order == 0)),
		  "--prefill_prefix_stable",
		  "the TP4_EXL3 BF16 column-owner THIN recipe alone: the CE-ring exchange, unweighted "
		  "gathers, thin bits, full steps, the cone at skip 1, one chunk in flight, the exact "
		  "plan, no prefill caps or session directory, a margin of a stable granule, --wide_rows "
		  "of 1024 or 2048, and reserved prefill for several slots" }
	};
	GROUP_FITS(refusals);
	return refusals_written(refusals,
				sizeof(refusals) / sizeof(refusals[0]),
				refusals_out, capacity);
}

/* Its dense staging: a refusal group of its own, evaluated where it stood (ds41f_options.h) */
uint32_t ds41f_staging_refusals(const struct engine_option_values *values,
				struct parse_refusal *refusals_out,
				uint32_t capacity)
{
	if (values == NULL)
		return 0;
	const struct parse_refusal refusals[] = {
		{ ds41f_dense_staged != 0 &&
			  (ds41f_dense_staged < DENSE_STAGED_LEAST_OUTPUTS ||
			   (ds41f_dense_staged & (ds41f_dense_staged - 1u)) !=
				   0),
		  "--dense_staged",
		  "0, or a power of two of at least the least staged outputs" },
		{ ds41f_original_dense_staged != 0 &&
			  (ds41f_original_dense_staged != DENSE_STAGED_OUTPUTS ||
			   values->split != GPU_SPLIT_TP4_PRO),
		  "--original_dense_staged",
		  "the staged outputs' count, on TP4_PRO alone" },
		{ ds41f_draft_quantized_head != 0 && !draws_by_codes(values),
		  "--draft_quantized_head",
		  "PP5's, PP5_FITQ2's and PP4_FITQ2's: the TP splits cut the draft's head over their cards" },
		{ ds41f_head_screen != 0 && !draws_by_codes(values),
		  "--head_screen",
		  "PP5's, PP5_FITQ2's and PP4_FITQ2's: the TP splits cut the target's head over their cards" },
		{ values->draft_sampled_block != 0 && !is_pipeline(values),
		  "--draft_sampled_block",
		  "the pipelines': the TP splits cut the draft's rows over their cards" },
		{ ds41f_decode_lane != 0 && values->batch_rows[0] != 0,
		  "--decode_lane",
		  "not with --batch_rows, whose steps take a prompt's rows beside the decoders'" },
		/* other weights than those the start would serve: never without a word */
		{ fitq2_original_from_given &&
			  !serves_map(values, WEIGHT_FORMAT_FITQ2),
		  "--fitq2_original_from",
		  "PP5_FITQ2's, PP4_FITQ2's and TP4_FITQ2's: no other split reads a FITQ 2.0 folder" },
		{ (ds41f_fitq2_dense != 0 || ds41f_fitq2_tables != 0) &&
			  !serves_map(values, WEIGHT_FORMAT_FITQ2),
		  ds41f_fitq2_dense != 0 ? "--fitq2_dense" : "--fitq2_tables",
		  "PP5_FITQ2's, PP4_FITQ2's and TP4_FITQ2's: no other split reads a FITQ 2.0 folder" },
		{ ds41f_tp_ring_live_rows != 0 && is_pipeline(values),
		  "--tp_ring_live_rows",
		  "the TP splits': a pipeline has no sums over its cards" },
		{ ds41f_spread_prompt_layers != 0 &&
			  values->split != GPU_SPLIT_PP5_FITQ2,
		  "--spread_prompt_layers", "PP5_FITQ2's cuts alone" },
		/* without a lane (--decode_lane=0) it has no effect: --focus=decode gives it whatever the lane is */
		{ ds41f_decode_lane_hold != 0 && !is_pipeline(values),
		  "--decode_lane_hold",
		  "PP5's and PP5_A4NX's: a TP split's prompt steps leave the lane its share of the cards by "
		  "--prefill_decode_share" },
		{ (ds41f_pair_max_users != DS41F_DRAFT_PAIR ||
		   ds41f_pair_draft_top1 != 0) &&
			  !is_pipeline(values),
		  ds41f_pair_draft_top1 != 0 ? "--pair_draft_top1" :
					       "--pair_max_users",
		  "the pipelines', whose steps of several users they shape" },
		{ ds41f_pair_users_from != 0 && !is_pipeline(values),
		  "--pair_users_from",
		  "the pipelines': a TP split's steps take several users already (--batch_rows)" },
		{ (ds41f_lane_pair_users_from != 0 ||
		   ds41f_lane_pair_steps != 0 || lane_more_steps_from_given) &&
			  !is_pipeline(values),
		  ds41f_lane_pair_users_from != 0 ? "--lane_pair_users_from" :
		  ds41f_lane_pair_steps != 0	  ? "--lane_pair_steps" :
						    "--lane_more_steps_from",
		  "the pipelines': a TP split's lane takes one user a step" },
		/* a TP split's lane zeroes the pool's new granules on its own queue, which the card's waits for,
		 * loads modules of its own (the FITQ operands' barrier, the glue's tickets) and shares one channel a
		 * site; run on cards on TP4_FITQ alone, not on TP4_FITQ2 */
		{ ds41f_decode_lane != 0 && !is_pipeline(values) &&
			  !serves_map(values, WEIGHT_FORMAT_EXL3_FITQ),
		  "--decode_lane",
		  "PP5's, PP5_A4NX's and TP4_FITQ's: the other TP splits take decode rounds between a prompt's chunks "
		  "instead (--prefill_decode_share)" },
		/* the pool's FP4 records: their kernels are the reference order's on the cards' own arithmetic */
		{ ds41f_attention_pool_fp4 != 0 &&
			  values->split != GPU_SPLIT_PP5 &&
			  !gpu_split_tp4_exl3_engine(values->split),
		  "--attention_pool_fp4",
		  "PP5 and the TP4 splits of a map (tp4_exl3, tp4_a4nx, tp4_fitq, tp4_fitq2): the others keep FP16 "
		  "pool entries" },
		{ ds41f_attention_pool_fp4 != 0 &&
			  values->linear_order != LINEAR_ORDER_REFERENCE,
		  "--attention_pool_fp4",
		  "needs the reference order (--linear_order=1): the fixed order's core reads FP16 pool entries" },
		{ ds41f_attention_pool_fp4 != 0 && values->pro_emulation != 0,
		  "--attention_pool_fp4",
		  "needs the PRO's own arithmetic: its emulation of class 80 (--pro_emulation=1) reads FP16 pool "
		  "entries" },
		{ ds41f_attention_pool_fp4 != 0 &&
			  ds41f_official_reference != 0,
		  "--attention_pool_fp4",
		  "not with --official_reference=1: the official reference keeps FP16 pool entries" },
		{ ds41f_index_keys_fp4 != 0 && values->split != GPU_SPLIT_PP5 &&
			  !gpu_split_tp4_exl3_engine(values->split),
		  "--index_keys_fp4",
		  "PP5 and the TP4 splits of a map (tp4_exl3, tp4_a4nx, tp4_fitq, tp4_fitq2): the others keep FP16 "
		  "index keys" },
		{ ds41f_expert_scale_bits != DS41F_EXPERT_SCALE_NIBBLE_BITS &&
			  ds41f_expert_scale_bits !=
				  DS41F_EXPERT_SCALE_BYTE_BITS,
		  "--expert_scale_bits", "4 or 8" },
		{ ds41f_index_keys_fp4 != 0 && ds41f_official_reference != 0,
		  "--index_keys_fp4",
		  "not with --official_reference=1: the official reference keeps FP16 index keys" },
		{ ds41f_tp_images != 0 &&
			  (!gpu_split_tp4_exl3_engine(values->split) ||
			   ds41f_tp_wire_bf16 == 0 ||
			   ds41f_tp_replicated_embedding == 0 ||
			   values->batch_rows[0] != 0 ||
			   ds41f_decode_lane != 0),
		  "--tp_images",
		  "the TP4 splits of a map (tp4_exl3, tp4_a4nx, tp4_fitq, tp4_fitq2) with --tp_wire_bf16=1 and "
		  "--tp_replicated_embedding=1, without --batch_rows or --decode_lane; pp5 takes images without it" }
	};
	GROUP_FITS(refusals);
	return refusals_written(refusals,
				sizeof(refusals) / sizeof(refusals[0]),
				refusals_out, capacity);
}

/* Its original TP4_PRO recipes: a refusal group of its own, evaluated where it stood (ds41f_options.h) */
uint32_t ds41f_recipe_refusals(const struct engine_option_values *values,
			       struct parse_refusal *refusals_out,
			       uint32_t capacity)
{
	if (values == NULL)
		return 0;
	const struct parse_refusal refusals[] = {
		{ ds41f_draft_quantized_embedding != 0 && !is_pipeline(values),
		  "--draft_quantized_embedding",
		  "the pipelines': the TP splits' stages copy embed.weight in bfloat16" },
		{ values->tp_pipeline_overlap != 0 &&
			  (values->split != GPU_SPLIT_TP4_PRO ||
			   values->pipeline_steps <
				   OVERLAP_LEAST_PIPELINE_STEPS ||
			   values->batch_rows[0] != 0 ||
			   values->numerics != NUMERICS_EXACT ||
			   values->pro_emulation != 0 ||
			   values->cmp_order != CMP_ORDER_REFERENCE ||
			   values->linear_order != LINEAR_ORDER_REFERENCE ||
			   values->linear_profile != LINEAR_PROFILE_PRECISION ||
			   ds41f_tp_wire_bf16 != 0 || ds41f_tp_code_wire != 0 ||
			   ds41f_tp_attention_owner != 0),
		  "--tp_pipeline_overlap",
		  "TP4_PRO's exact reference recipe at two pipeline steps or more, without BATCH or another wire" },
		{ ds41f_original_wide_experts != 0 &&
			  (values->split != GPU_SPLIT_TP4_PRO ||
			   values->numerics != NUMERICS_EXACT ||
			   values->pro_emulation != 0 ||
			   values->cmp_order != CMP_ORDER_REFERENCE ||
			   values->linear_order != LINEAR_ORDER_REFERENCE ||
			   values->linear_profile != LINEAR_PROFILE_PRECISION ||
			   values->wide_rows < STEP_WIDE_LEAST_ROWS ||
			   ds41f_tp_wire_bf16 != 0 || ds41f_tp_code_wire != 0 ||
			   ds41f_tp_attention_owner != 0 ||
			   values->batch_rows[0] != 0 ||
			   ds41f_exl3_wide_entry != 0 ||
			   ds41f_tp_split_overlap != 0 ||
			   ds41f_tp_full_split_overlap != 0),
		  "--original_wide_experts",
		  "TP4_PRO's exact reference recipe with wide rows, without BATCH, another wire or the split "
		  "overlaps" },
		{ ds41f_original_batch != 0 &&
			  (values->split != GPU_SPLIT_TP4_PRO ||
			   values->pipeline_steps != 1u ||
			   values->batch_rows[0] != DS41F_ORIGINAL_BATCH_ROWS ||
			   values->batch_rows[1] != 0 ||
			   values->batch_verifiers[0] !=
				   DS41F_ORIGINAL_BATCH_SESSIONS ||
			   values->batch_verifiers[1] != 0 ||
			   values->session_slots !=
				   DS41F_ORIGINAL_BATCH_SESSIONS ||
			   values->wide_rows < STEP_WIDE_LEAST_ROWS ||
			   values->speculative < SPECULATIVE_DEVICE ||
			   values->draft_block != DS41F_DRAFT_BLOCK ||
			   values->draft_positions != DS41F_DRAFT_BLOCK ||
			   values->numerics != NUMERICS_EXACT ||
			   values->pro_emulation != 0 ||
			   values->linear_profile != LINEAR_PROFILE_PRECISION ||
			   values->linear_order != LINEAR_ORDER_REFERENCE ||
			   values->cmp_order != CMP_ORDER_REFERENCE ||
			   ds41f_tp_wire_bf16 != 0 || ds41f_tp_code_wire != 0 ||
			   ds41f_tp_attention_owner != 0 ||
			   ds41f_tp_head_shards != 0 ||
			   ds41f_tp_draft_shards != 0 ||
			   ds41f_tp_draft_layers != 0 ||
			   ds41f_tp_head_stream != 0 ||
			   ds41f_tp_head_mma != 0 || ds41f_tp_trunk_mma != 0 ||
			   ds41f_tp_router_mma != 0 ||
			   ds41f_batch_wide_head != 0 ||
			   ds41f_batch_draft_rows != 0 ||
			   ds41f_batch_context_slabs != 1u ||
			   ds41f_batch_core_once != 0 ||
			   ds41f_batch_draft_wide != 0 ||
			   ds41f_draft_bf16_rows != 0 ||
			   ds41f_draft_bf16_operands != 0 ||
			   ds41f_original_wide_experts != 0 ||
			   ds41f_original_dense_staged != 0 ||
			   ds41f_exl3_wide_entry != 0 ||
			   ds41f_tp_split_overlap != 0 ||
			   ds41f_tp_full_split_overlap != 0 ||
			   values->tp_pipeline_overlap != 0),
		  "--original_batch",
		  "TP4_PRO's exact BATCH recipe alone: --pipeline_steps=1, one BATCH program of its rows and sessions, "
		  "the device draft at the draft block, and none of the TP, draft and BATCH form knobs" },
		{ ds41f_original_chunk_core != 0 &&
			  values->wide_rows % LINEAR_MAXIMUM_ROWS != 0,
		  "--original_chunk_core",
		  "needs --wide_rows a multiple of the linear's rows" },
		{ ds41f_original_chunk_core != 0 &&
			  (values->split != GPU_SPLIT_TP4_PRO ||
			   values->numerics != NUMERICS_EXACT ||
			   values->pro_emulation != 0 ||
			   values->linear_profile != LINEAR_PROFILE_PRECISION ||
			   values->linear_order != LINEAR_ORDER_REFERENCE ||
			   values->cmp_order != CMP_ORDER_REFERENCE ||
			   values->wide_rows < STEP_WIDE_LEAST_ROWS ||
			   values->wide_rows > LINEAR_WIDE_MOST_ROWS ||
			   ds41f_tp_wire_bf16 != 0 || ds41f_tp_code_wire != 0 ||
			   ds41f_tp_attention_owner != 0 ||
			   values->batch_rows[0] != 0 ||
			   ds41f_original_wide_experts != 0 ||
			   ds41f_original_batch != 0 ||
			   ds41f_tp_split_overlap != 0 ||
			   ds41f_tp_full_split_overlap != 0),
		  "--original_chunk_core",
		  "TP4_PRO's exact reference recipe with wide rows in the linear's range, without BATCH, another wire, "
		  "--original_wide_experts or the split overlaps" }
	};
	GROUP_FITS(refusals);
	return refusals_written(refusals,
				sizeof(refusals) / sizeof(refusals[0]),
				refusals_out, capacity);
}

/* Its BATCH row sets and core tile: a refusal group of its own, evaluated where it stood (ds41f_options.h) */
uint32_t ds41f_tile_refusals(const struct engine_option_values *values,
			     struct parse_refusal *refusals_out,
			     uint32_t capacity)
{
	if (values == NULL)
		return 0;
	bool extended = false;
	for (uint32_t index = 0; index < PROGRAM_BATCH_COSTS; index++)
		extended = extended || values->batch_verifiers[index] >
					       STEP_BATCH_MAXIMUM_SESSIONS;
	const struct parse_refusal refusals[] = {
		{ ds41f_prefill_fast_math != 0 &&
			  values->split != GPU_SPLIT_TP4_FITQ2 &&
			  values->split != GPU_SPLIT_PP5 &&
			  !is_pipeline_of_fitq2(values),
		  "--prefill_fast_math",
		  "only on TP4_FITQ2, PP4_FITQ2, PP5_FITQ2 and PP5" },
		{ (ds41f_prefill_fast_math &
		   (DS41F_FAST_EXPERTS | DS41F_FAST_SUMS)) != 0 &&
			  (values->split != GPU_SPLIT_TP4_FITQ2 ||
			   ds41f_tp_sum_card == UINT32_MAX),
		  "--prefill_fast_math",
		  "4 and 8 require TP4_FITQ2 with --tp_sum_card" },
		{ (ds41f_prefill_fast_math & DS41F_FAST_UPPER) != 0 &&
			  (values->split != GPU_SPLIT_TP4_FITQ2 ||
			   values->wide_rows != DS41F_TP_LARGE_ROWS),
		  "--prefill_fast_math",
		  "32 requires TP4_FITQ2 with --wide_rows=4096" },
		{ (ds41f_prefill_fast_math & DS41F_FAST_ATTENTION) != 0 &&
			  values->split == GPU_SPLIT_TP4_FITQ2 &&
			  ((ds41f_tp_chunk_kernels & DS41F_TP_CHUNK_RANK) == 0 ||
			   ds41f_core_softmax_once == 0 ||
			   ds41f_core_row_blocks == 0),
		  "--prefill_fast_math",
		  "16 needs bit 1 of --tp_chunk_kernels, --core_softmax_once=1 and --core_row_blocks above 0" },
		{ (ds41f_prefill_fast_math & ~DS41F_FAST_ENABLED) != 0,
		  "--prefill_fast_math",
		  "this build does not implement every requested bit" },
		{ ds41f_prompt_products != 0 &&
			  values->split != GPU_SPLIT_TP4_FITQ2 &&
			  values->split != GPU_SPLIT_PP5 &&
			  !is_pipeline_of_fitq2(values),
		  "--prompt_products",
		  "only on TP4_FITQ2, PP4_FITQ2, PP5_FITQ2 and PP5" },
		{ values->split == GPU_SPLIT_TP4_FITQ2 &&
			  values->wide_rows == DS41F_TP_LARGE_ROWS &&
			  (values->chunks_in_flight != 1u ||
			   values->prefill_fast_plan != 0 ||
			   ds41f_tp_split_overlap != DS41F_SPLIT_PIPELINE ||
			   ds41f_tp_wide_exchange !=
				   DS41F_TP_EXCHANGE_CE_RINGS ||
			   !ds41f_tp_compact_scratch ||
			   !ds41f_tp_queries_piece),
		  "--wide_rows",
		  "4096 needs split 5, compact scratch, piece queries, CE rings and one chunk in flight" },
		{ ds41f_tp_sum_1024 != 0 &&
			  (ds41f_tp_sum_card == UINT32_MAX ||
			   ds41f_tp_split_least_rows >
				   DS41F_PREFILL_SCHEDULING_DEFAULT_WIDE_ROWS),
		  "--tp_sum_1024",
		  "needs --tp_sum_card and split halves at 1024 rows" },
		{ ds41f_tp_sum_card != UINT32_MAX &&
			  (values->split != GPU_SPLIT_TP4_FITQ2 ||
			   ds41f_tp_engram_split == 0 ||
			   (values->wide_rows != DS41F_TP_SPLIT_MOST_ROWS &&
			    values->wide_rows != DS41F_TP_LARGE_ROWS) ||
			   values->chunks_in_flight != 1u ||
			   values->prefill_fast_plan != 0 ||
			   ds41f_tp_graph_parts != 1u ||
			   ds41f_tp_split_overlap != DS41F_SPLIT_PIPELINE ||
			   ds41f_tp_wide_exchange !=
				   DS41F_TP_EXCHANGE_CE_RINGS ||
			   ds41f_tp_split_least_rows > values->wide_rows ||
			   (values->is_serving &&
			    (values->session_slots_max ||
			     values->session_slots > 1u) &&
			    (!values->prefill_decode_rows ||
			     values->prefill_decode_rows >
				     LINEAR_WIDE_MOST_ROWS))),
		  "--tp_sum_card",
		  "needs TP4_FITQ2, --tp_engram_split=1, 2048 or 4096 rows, one chunk, split 5,"
		  " one graph, CE rings and at most 1024 rows beside decoders" },
		{ ds41f_tp_router_gather_rows >
				  DS41F_PREFILL_SCHEDULING_WIDE_ROWS_MOST &&
			  values->split != GPU_SPLIT_TP4_FITQ2,
		  "--tp_router_gather_rows", "above 2048 requires TP4_FITQ2" },
		{ extended && (values->split != GPU_SPLIT_TP4_FITQ2 ||
			       ds41f_batch_draft_rows == 0 ||
			       ds41f_tp_draft_layers == 0),
		  "--batch_verifiers",
		  "over eight needs TP4_FITQ2 with --batch_draft_rows=1 and --tp_draft_layers=1" },
		{ tp_chunk_kernels_given &&
			  values->split != GPU_SPLIT_TP4_FITQ2,
		  "--tp_chunk_kernels", "only on TP4_FITQ2" },
		{ ds41f_prefill_row_owners != 0 &&
			  values->split != GPU_SPLIT_TP4_FITQ2,
		  "--prefill_row_owners", "only on TP4_FITQ2" },
		{ ds41f_core_row_blocks == DS41F_CORE_ROW_BLOCKS_BESIDE &&
			  !is_pipeline(values),
		  "--core_row_blocks", "4 requires a pipeline" },
		{ pair_target_rows_given &&
			  (!is_pipeline_of_fitq2(values) ||
			   (ds41f_pair_target_rows != LINEAR_MAXIMUM_ROWS &&
			    (ds41f_pair_target_rows != SHARED_SLABS_ROWS ||
			     values->cmp_order != CMP_ORDER_REFERENCE ||
			     values->step_rows != LINEAR_MAXIMUM_ROWS ||
			     values->row_capacity < SHARED_SLABS_ROWS ||
			     ds41f_original_head_offload != 0 ||
			     ds41f_pair_max_users < SHARED_SLABS_LEAST_USERS ||
			     (ds41f_pair_users_from |
			      ds41f_lane_pair_users_from) == 0))),
		  "--pair_target_rows",
		  "PP5_FITQ2 and PP4_FITQ2 only: 8, or 16 with --cmp_order=reference, --rows=8, "
		  "--pair_max_users of 3 or 4 and --pair_users_from or --lane_pair_users_from, without "
		  "--original_head_offload" },
		{ values->batch_rows[0] != 0 &&
			  ((!ds41f_original_batch &&
			    !gpu_split_tp4_exl3_engine(values->split)) ||
			   values->pipeline_steps != 1u),
		  "--batch_rows",
		  "BATCH runs on TP4_EXL3 (or with --original_batch=1) at --pipeline_steps=1" },
		/* without the batched draft rows each verifier's walk is its own segments: the step driver runs one
		 * BATCH program beside the chunked ones, not several (ds41f_exl3_program_test) */
		{ values->batch_rows[1] != 0 &&
			  values->speculative >= SPECULATIVE_DEVICE &&
			  ds41f_batch_draft_rows == 0,
		  "--batch_rows",
		  "several BATCH programs with the device draft need --batch_draft_rows=1" },
		{ ds41f_batch_row_sets % LINEAR_MAXIMUM_ROWS != 0,
		  "--batch_row_sets", "a multiple of the linear's rows" },
		{ ds41f_tp_core_heads % DS41F_CORE_HEADS_STEP != 0,
		  "--tp_core_heads",
		  "a multiple of the attention core's tile of heads" },
		{ (ds41f_batch_draft_rows != 0 || ds41f_batch_wide_head != 0 ||
		   ds41f_batch_context_slabs != 0 ||
		   values->batch_step_us[0] != 0 ||
		   values->batch_verifiers[0] != 0) &&
			  values->batch_rows[0] == 0,
		  "--batch_draft_rows, --batch_wide_head, --batch_context_slabs, --batch_step_us and --batch_verifiers",
		  "BATCH's own: give --batch_rows" }
	};
	GROUP_FITS(refusals);
	return refusals_written(refusals,
				sizeof(refusals) / sizeof(refusals[0]),
				refusals_out, capacity);
}

/* Its TP and EXL3 recipes: a refusal group of its own, evaluated where it stood (ds41f_options.h) */
uint32_t ds41f_tensor_refusals(const struct engine_option_values *values,
			       struct parse_refusal *refusals_out,
			       uint32_t capacity)
{
	if (values == NULL)
		return 0;
	const struct parse_refusal refusals[] = {
		{ ds41f_exl3_expert_parts !=
				  DS41F_EXL3_EXPERT_REFERENCE_PARTS &&
			  ds41f_exl3_expert_parts !=
				  DS41F_EXL3_EXPERT_OPTIONAL_PARTS,
		  "--exl3_expert_parts", "4 (the reference partition) or 8" },
		{ ds41f_exl3_expert_parts == DS41F_EXL3_EXPERT_OPTIONAL_PARTS &&
			  (!gpu_split_tp4_exl3_engine(values->split) ||
			   values->numerics == NUMERICS_EXACT ||
			   values->cmp_order != CMP_ORDER_REFERENCE ||
			   ds41f_tp_wire_bf16 != 0),
		  "--exl3_expert_parts",
		  "8 parts need TP4_EXL3 with relaxed or fast numerics, the reference CMP order and the FP32 wire" },
		{ gpu_split_tp4_exl3_engine(values->split) &&
			  (ds41f_tp_code_wire != 0 ||
			   ds41f_tp_attention_owner != 0),
		  "--tp_code_wire and --tp_attention_owner",
		  "not on TP4_EXL3" },
		{ (ds41f_tp_head_shards != 0 || ds41f_tp_head_stream != 0) &&
			  !gpu_split_tp4_exl3_engine(values->split),
		  "--tp_head_shards and --tp_head_stream", "TP4_EXL3's alone" },
		{ ds41f_tp_draft_shards != 0 && (ds41f_tp_head_shards == 0 ||
						 (ds41f_batch_draft_rows != 0 &&
						  ds41f_batch_wide_head == 0)),
		  "--tp_draft_shards",
		  "needs --tp_head_shards=1 (with --batch_draft_rows=1: also --batch_wide_head=1)" },
		{ ds41f_tp_decode_round_once != 0 &&
			  (!gpu_split_tp4_exl3_engine(values->split) ||
			   ds41f_tp_wire_bf16 == 0 ||
			   ds41f_tp_wide_exchange <
				   DS41F_TP_EXCHANGE_OWNER_SUMS ||
			   values->wide_rows <= LINEAR_MAXIMUM_ROWS),
		  "--tp_decode_round_once",
		  "needs TP4_EXL3 with the BF16 wire, an owner-sum --tp_wide_exchange and wide rows above the "
		  "linear's" },
		{ ds41f_exl3_expert_rotation != 0 &&
			  (!gpu_split_tp4_exl3_engine(values->split) ||
			   ds41f_tp_wire_bf16 == 0 || ds41f_exl3_tc_moe == 0 ||
			   ds41f_exl3_expert_parts !=
				   DS41F_EXL3_EXPERT_REFERENCE_PARTS),
		  "--exl3_expert_rotation",
		  "needs TP4_EXL3 with the BF16 wire, --exl3_tc_moe=1 and the reference expert parts" },
		/* a FITQ 2.0 layer's experts have one set of launches (engine/library/fitq2): what those do not take is
		 * refused here, never at the program build after the load */
		{ serves_tp_fitq2(values) &&
			  (ds41f_tp_wire_bf16 == 0 || ds41f_exl3_tc_moe == 0),
		  "--placement",
		  "tp4_fitq2 needs --tp_wire_bf16=1 and --exl3_tc_moe=1: a FITQ 2.0 layer has no other experts" },
		{ (ds41f_fitq2_fast & ~(uint32_t)DS41F_FITQ2_FAST_ALL) != 0,
		  "--fitq2_fast", "a sum of 1, 2, 4, 8, 32, 64 and 128" },
		{ serves_tp_fitq2(values) && ds41f_exl3_expert_rotation != 0 &&
			  !ds41f_exl3_tc_is_by_layer(ds41f_exl3_expert_rotation),
		  "--exl3_expert_rotation",
		  "1 and 2 mix slices of 512 and 640 in one layer, which TP4_FITQ2's launches do not take: 0, 3 or 4" },
		{ ds41f_exl3_prefill_form != EXL3_TC_FORM_F16 &&
			  !serves_map(values, WEIGHT_FORMAT_EXL3),
		  "--exl3_prefill_form",
		  "1 (INT8 prompts) is TP4_EXL3's alone: its map's mul1 layers read it" },
		{ ds41f_exl3_prefill_form != EXL3_TC_FORM_F16 &&
			  (ds41f_tp_wire_bf16 == 0 || ds41f_exl3_tc_moe == 0),
		  "--exl3_prefill_form",
		  "1 (INT8 prompts) needs --tp_wire_bf16=1 and --exl3_tc_moe=1: its products are the tensor-core "
		  "MoE's" },
		/* a rotation by expert mixes both widths in a call: no INT8 product takes it */
		{ ds41f_exl3_prefill_form != EXL3_TC_FORM_F16 &&
			  ds41f_exl3_expert_rotation != 0 &&
			  !ds41f_exl3_tc_is_by_layer(ds41f_exl3_expert_rotation),
		  "--exl3_prefill_form",
		  "1 (INT8 prompts) needs --exl3_expert_rotation=0, 3 or 4: the rotations by expert mix two widths in "
		  "a call" },
		/* PP5_A4NX's routed experts run at the full intermediate, where the TC MoE takes FP16 or I8X2 alone
		 * (exl3_tc.c): refused here, never at the program build after the load */
		{ is_pipeline_of_map(values) &&
			  ds41f_exl3_tc_form != EXL3_TC_FORM_F16 &&
			  ds41f_exl3_tc_form != EXL3_TC_FORM_I8X2,
		  "--exl3_tc_form",
		  "PP5_A4NX takes 0 (FP16) or 1 (I8X2): its routed experts run at the full intermediate, where the TC "
		  "MoE has no I8 or I8_SPLIT form" },
		{ ds41f_tp_draft_layers != 0 &&
			  (ds41f_tp_draft_shards == 0 ||
			   ds41f_tp_wire_bf16 == 0 ||
			   !gpu_split_tp4_exl3_engine(values->split) ||
			   (values->batch_rows[0] != 0 &&
			    (ds41f_batch_draft_rows == 0 ||
			     ds41f_batch_wide_head == 0))),
		  "--tp_draft_layers",
		  "needs TP4_EXL3 with the BF16 wire and --tp_draft_shards=1 (BATCH: also --batch_draft_rows=1 and "
		  "--batch_wide_head=1)" },
		{ ds41f_tp_engram_split != 0 &&
			  (ds41f_tp_wire_bf16 == 0 ||
			   !gpu_split_tp4_exl3_engine(values->split)),
		  "--tp_engram_split",
		  "needs a TP4 split of a map (tp4_exl3, tp4_a4nx, tp4_fitq, tp4_fitq2) with the BF16 wire "
		  "(--tp_wire_bf16=1)" },
		{ ds41f_tp_embedding_in_host == DS41F_SAVING_ALWAYS &&
			  (ds41f_tp_replicated_embedding == 0 ||
			   !gpu_split_tp4_exl3_engine(values->split)),
		  "--tp_embedding_in_host",
		  "=1 needs a TP4 split of a map (tp4_exl3, tp4_a4nx, tp4_fitq, tp4_fitq2) with "
		  "--tp_replicated_embedding=1" },
		{ ds41f_tp_index_key_shares == DS41F_SAVING_ALWAYS &&
			  (ds41f_tp_wire_bf16 == 0 || ds41f_decode_lane != 0 ||
			   ds41f_official_reference != 0 ||
			   values->row_capacity < LINEAR_MAXIMUM_ROWS ||
			   !gpu_split_tp4_exl3_engine(values->split)),
		  "--tp_index_key_shares",
		  "=1 needs a TP4 split of a map (tp4_exl3, tp4_a4nx, tp4_fitq, tp4_fitq2) with the BF16 wire "
		  "(--tp_wire_bf16=1), capacity for at least 8 rows, no decode lane and "
		  "--official_reference=0" },
		/* the draft's layers on every card embed the draft's rows there (ds41f_tp_model.c) */
		{ ds41f_tp_draft_layers != 0 &&
			  ds41f_tp_replicated_embedding == 0,
		  "--tp_replicated_embedding",
		  "0 needs --tp_draft_layers=0 too: the draft's layers on every card (--tp_draft_layers=1, which "
		  "--focus=decode and --concurrency=multiple set) embed their rows there" }
	};
	GROUP_FITS(refusals);
	return refusals_written(refusals,
				sizeof(refusals) / sizeof(refusals[0]),
				refusals_out, capacity);
}

/* Capture's scope of its knobs: a refusal group of its own, evaluated where it stood (ds41f_options.h) */
uint32_t ds41f_capture_refusals(const struct engine_option_values *values,
				struct parse_refusal *refusals_out,
				uint32_t capacity)
{
	if (values == NULL)
		return 0;
	const struct parse_refusal refusals[] = {
		{ ds41f_original_head_offload != 0, "--original_head_offload",
		  "the offloaded head is out of capture's scope" },
		{ ds41f_head_screen != 0, "--head_screen",
		  "capture reads whole logits, which a screened step does not keep" }
	};
	GROUP_FITS(refusals);
	return refusals_written(refusals,
				sizeof(refusals) / sizeof(refusals[0]),
				refusals_out, capacity);
}

/* --exl3_tc_moe=1 takes effect: TP4_EXL3 with the BF16 wire (the exact recipe ignores it) */
static bool tensor_core_moe_selected(const struct engine_option_values *values)
{
	return gpu_split_tp4_exl3_engine(values->split) &&
	       ds41f_tp_wire_bf16 != 0 && ds41f_exl3_tc_moe != 0;
}

/* model_options.h: the savings a TP4 split of a map plans with at 2 (ds41f_tp_plan.c savings_planned) */
static const char *savings_left(const struct engine_option_values *values)
{
	const bool embedding = ds41f_tp_embedding_in_host ==
			       DS41F_SAVING_FITTED,
		   keys = ds41f_tp_index_key_shares == DS41F_SAVING_FITTED;
	return !gpu_split_tp4_exl3_engine(values->split) ?
		       NULL :
	       embedding && keys ?
		       "--tp_embedding_in_host and --tp_index_key_shares" :
	       embedding ? "--tp_embedding_in_host" :
	       keys	 ? "--tp_index_key_shares" :
			   NULL;
}

/* the lane stream's first condition this command misses, or NULL: it repacks the FITQ map's trellis at load, so its
 * every reader must be the TC MoE's I8X2 products or their prefill (ds41f_tp_model.c) */
static const char *lane_stream_unmet(const struct engine_option_values *values)
{
	return ds41f_tp_wire_bf16 == 0 ? "the BF16 ring (--tp_wire_bf16=1)" :
	       !tensor_core_moe_selected(values) ? "--exl3_tc_moe=1" :
	       ds41f_exl3_tc_form != EXL3_TC_FORM_I8X2 ?
						   "--exl3_tc_form=1 (I8X2)" :
						   NULL;
}

/* the first condition of the prefill's INT8 operands (--fitq_prefill_form=1) this command misses, or NULL: their
 * products read the lane stream's words and one gate/up operand a row (ds41f_program_experts.c); without them prompts
 * are read in FP16 */
static const char *
prefill_planes_unmet(const struct engine_option_values *values)
{
	return ds41f_fitq_shared_operand_rows == 0 ?
		       "--fitq_shared_operand_rows=1 or 2" :
	       ds41f_fitq_decode_k_order != EXL3_TC_LANE_STREAM ?
		       "--fitq_decode_k_order=3 (the lane stream)" :
		       lane_stream_unmet(values);
}

uint32_t ds41f_fitq_k_order(const struct engine_option_values *values)
{
	const bool stream = ds41f_fitq_decode_k_order == EXL3_TC_LANE_STREAM;
	if (stream &&
	    (!map_has_lane_orders(values) || lane_stream_unmet(values) != NULL))
		return EXL3_TC_LANE_TILES;
	return ds41f_fitq_decode_k_order;
}

/* Exact cold-boundary eligibility is an actual recipe capability, independent of the selected same-session policy:
 * several sessions need their prompts reserved (--prefill_first or --prefill_order). */
static bool cold_prefix_qualified(const struct engine_option_values *values)
{
	return gpu_split_tp4_exl3_engine(values->split) &&
	       ds41f_tp_ring_column_owners != 0 && ds41f_batch_thin_bits != 0 &&
	       values->chunks_in_flight == 1u &&
	       values->prefill_fast_plan == 0 &&
	       values->prefill_chunk_rows == 0 &&
	       values->prefill_decode_rows == 0 &&
	       (values->session_slots <= 1u || values->prefill_first != 0 ||
		values->prefill_order != 0);
}

static bool tensor_images_selected(const struct engine_option_values *values)
{
	return ds41f_tp_images != 0 && gpu_split_tp4_exl3_engine(values->split);
}

static bool batch_selected(const struct engine_option_values *values)
{
	(void)values;
	return ds41f_original_batch != 0;
}

/* --official_reference always serves one session */
static const char *one_session_knob(const struct engine_option_values *values)
{
	(void)values;
	return ds41f_official_reference != 0 ? "--official_reference" : NULL;
}

/* a serve without a decode lane: one session's pipeline, --batch_rows or --decode_lane=0 */
static void lane_idle(FILE *out)
{
	if (ds41f_decode_lane_hold != 0)
		(void)fprintf(out,
			      "decode lane hold: %" PRIu32
			      " without effect: no lane starts\n",
			      ds41f_decode_lane_hold);
	if (ds41f_lane_pair_users_from != 0)
		(void)fprintf(
			out,
			"steps of several users beside a prompt: from %" PRIu32
			" without effect: no lane starts\n",
			ds41f_lane_pair_users_from);
}

/* The engine calls this after fitting when neither queue can actually share a step. */
static void pair_idle(FILE *out)
{
	const char *const reason = "neither queue shares steps";
	if (pair_max_users_given)
		(void)fprintf(out,
			      "--pair_max_users=%" PRIu32
			      " without effect: %s\n",
			      ds41f_pair_max_users, reason);
	if (ds41f_pair_draft_top1 != 0)
		(void)fprintf(out,
			      "--pair_draft_top1=%" PRIu32
			      " without effect: %s\n",
			      ds41f_pair_draft_top1, reason);
}

/* The bits of --step_shell_kernels that find no step on this split */
static void idle_step_options(const struct engine_option_values *values,
			      FILE *out)
{
	const uint32_t shell = ds41f_step_shell_kernels;
	const bool has_batch = values->batch_rows[0] != 0;
	const uint32_t idle =
		is_pipeline(values) ?
			shell & ~(uint32_t)DS41F_STEP_SHELL_PIPELINE :
		has_batch ? shell & DS41F_STEP_SHELL_PIPELINE :
			    shell;
	if (idle != 0)
		(void)fprintf(out,
			      "--step_shell_kernels=%" PRIu32
			      " without effect%s: %s\n",
			      shell, idle == shell ? "" : " in part",
			      is_pipeline(values) ?
				      "a pipeline uses only bit 32" :
			      has_batch ? "bit 32 needs a pipeline" :
					  "a tensor split needs BATCH");
}

/* startup_placement_status's lines past the split's admission: its TP4_EXL3 line, its numerics lines to out, and
 * its attention-owner, BF16-wire and TP requirements to errors; false when one of them refuses */
static bool startup_status(const struct engine_option_values *values, FILE *out,
			   FILE *errors)
{
	idle_step_options(values, out);
	const struct gpu_split *const split = &gpu_splits[values->split];
	const bool is_tensor = split->shape == GPU_SPLIT_TENSOR &&
			       split->group_ranks != 0;
	if (gpu_split_tp4_exl3_engine(values->split)) {
		(void)fprintf(
			out, "TP4 EXL3: four CMP cards; expert parts %u; %s\n",
			ds41f_exl3_expert_parts,
			ds41f_tp_wire_bf16 != 0 ?
				"local-K partial products and BF16 ring; approximate" :
				"full-K products and lossless FP16/FP32 transport");
		/* the rotation's alternation (ds41f_exl3_tc_expert_chunk): the four-way rotation with the draft's
		 * layers on every rank */
		if (ds41f_exl3_expert_rotation != 0)
			(void)fprintf(
				out, "TP4 expert rotation %u: %s\n",
				ds41f_exl3_expert_rotation,
				ds41f_exl3_expert_rotation ==
						DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY ?
					"four ways by layer: every layer's experts at one chunk"
					" a rank, each rank narrow in half of the layers" :
				ds41f_exl3_expert_rotation ==
						DS41F_EXL3_TC_ROTATION_LAYERS ?
					"three ways by layer: every target layer's experts at one"
					" chunk a rank" :
				ds41f_exl3_expert_rotation !=
						DS41F_EXL3_TC_ROTATION_FOUR_WAY ?
					"no alternation under the three-way rotation: the"
					" original and draft layers keep each rank's own chunk" :
				ds41f_tp_draft_layers != 0 ?
					"the odd original and draft layers at the rank pair's"
					" other chunk (the alternation)" :
					"no alternation without --tp_draft_layers=1: the"
					" original and draft layers keep each rank's own chunk");
	} else if (values->numerics_was_given &&
		   values->numerics != NUMERICS_EXACT) {
		if (is_tensor) {
			(void)fprintf(
				out,
				"TP numerics: original packed weights and state; reference local CMP products;"
				" BF16 partial outputs; %s\n",
				ds41f_tp_wire_bf16 != 0 ?
					"thin BF16 ring hop sums, wide ordered BF16 wire" :
					"FP32 wire, fixed rank-order FP32 sums and BF16 completion");
		} else {
			(void)fprintf(
				out,
				"numerics %s: %s CMP trunk/expert order; original weight/cache/head formats;"
				" fast currently adds no further PP5 approximation\n",
				values->numerics == NUMERICS_FAST ? "fast" :
								    "relaxed",
				values->cmp_order == CMP_ORDER_RELAXED ?
					"relaxed" :
					"reference");
		}
	}
	if (ds41f_tp_attention_owner != 0 &&
	    (values->split != GPU_SPLIT_TP4_PRO ||
	     values->numerics != NUMERICS_EXACT || ds41f_tp_wire_bf16 != 0)) {
		(void)fprintf(
			errors,
			"attention ownership requires exact TP4 placement\n");
		return false;
	}
	if (ds41f_tp_wire_bf16 != 0 &&
	    (!is_tensor || values->numerics == NUMERICS_EXACT)) {
		(void)fprintf(
			errors,
			"BF16 wire requires an explicit relaxed TP placement\n");
		return false;
	}
	if (is_tensor &&
	    (!values->is_generating || values->pro_emulation != 0 ||
	     values->cmp_order != CMP_ORDER_REFERENCE ||
	     values->context_tokens < DS41F_CONTEXT_WITHOUT_CANDIDATES ||
	     values->step_rows > LINEAR_MAXIMUM_ROWS ||
	     values->speculative < SPECULATIVE_DEVICE)) {
		(void)fprintf(
			errors,
			gpu_split_tp4_exl3_engine(values->split) ?
				"TP4 EXL3 requires reference CMP products, context>=16384,"
				" decode rows<=8 and DSpark\n" :
				"TP requires native PRO, reference local CMP products, context>=16384,"
				" decode rows<=8 and DSpark\n");
		return false;
	}
	/* the lane stream where the map's codebook has it: an explicit 3 it cannot meet refuses, the default names what
	 * it misses */
	const bool stream_asked = map_has_lane_orders(values) &&
				  ds41f_fitq_decode_k_order ==
					  EXL3_TC_LANE_STREAM;
	const char *const stream_unmet =
		stream_asked ? lane_stream_unmet(values) : NULL;
	if (stream_unmet != NULL && ds41f_fitq_decode_k_order_given != 0) {
		(void)fprintf(
			errors,
			"--fitq_decode_k_order=3 (the lane stream) needs %s: the other forms read the natural"
			" trellis\n",
			stream_unmet);
		return false;
	}
	if (stream_unmet != NULL)
		(void)fprintf(
			out,
			"FITQ decode products: lane tiles (2), the lane stream (the default, 3) needs %s\n",
			stream_unmet);
	/* a form of 1 that misses a condition was given: the default is 0 there (knob_defaults) */
	const char *const planes_unmet =
		map_has_lane_orders(values) &&
				ds41f_fitq_prefill_form == EXL3_TC_FORM_I8X2 ?
			prefill_planes_unmet(values) :
			NULL;
	if (planes_unmet != NULL) {
		(void)fprintf(
			errors,
			"--fitq_prefill_form=1 (INT8 prompts) needs %s: without it prompts are read in FP16"
			" (--fitq_prefill_form=0)\n",
			planes_unmet);
		return false;
	}
	return true;
}

/* --prefill_tail_rows' default applies: TP4_EXL3's tail programs, with one chunk in flight, the exact plan, full
 * steps, wide rows of at least the tail's, the tensor-core MoE and the trunk MMA */
static bool tail_program_applies(const struct engine_option_values *values)
{
	return gpu_split_tp4_exl3_engine(values->split) &&
	       values->chunks_in_flight == 1u &&
	       values->prefill_fast_plan == 0 && values->full_steps != 0 &&
	       values->wide_rows >= DS41F_TAIL_LEAST_WIDE_ROWS &&
	       ds41f_exl3_tc_moe != 0 && ds41f_tp_trunk_mma != 0;
}

/* the bounded BATCH scheduling's recipe: the BF16 wire, the column owners and the thin bits */
static bool bounded_batch_recipe(const struct engine_option_values *values)
{
	(void)values;
	return ds41f_tp_wire_bf16 != 0 && ds41f_tp_ring_column_owners != 0 &&
	       ds41f_batch_thin_bits != 0;
}

/* A thin or BATCH step's rows have the same bits beside any others: that recipe on a FITQ map (20 Dec 2026: the layers
 * and the cache equal at 1, 2 and 6 rows a step and beside a long prompt) and on an EXL3 map whose experts rotate by
 * layer (23 Dec 2026: at 8 rows too, layers at K2 and at K3); the other forms are unproven, and sums rounded once
 * (--tp_decode_round_once=1) are not a prompt's, whose tail runs in full steps */
static bool thin_prefix_qualified(const struct engine_option_values *values)
{
	return (serves_map(values, WEIGHT_FORMAT_EXL3_FITQ) ||
		(serves_map(values, WEIGHT_FORMAT_EXL3) &&
		 ds41f_exl3_tc_is_by_layer(ds41f_exl3_expert_rotation))) &&
	       ds41f_tp_decode_round_once == 0 && bounded_batch_recipe(values);
}

/* the measured wide expert pass, where its admission allows it: TP4_PRO's exact reference recipe with wide rows */
static bool wide_experts_recipe(const struct engine_option_values *values)
{
	return values->split == GPU_SPLIT_TP4_PRO &&
	       values->numerics == NUMERICS_EXACT &&
	       values->pro_emulation == 0 &&
	       values->cmp_order == CMP_ORDER_REFERENCE &&
	       values->linear_order == LINEAR_ORDER_REFERENCE &&
	       values->linear_profile == LINEAR_PROFILE_PRECISION &&
	       values->wide_rows >= STEP_WIDE_LEAST_ROWS &&
	       values->wide_rows <= LINEAR_WIDE_MOST_ROWS &&
	       ds41f_exl3_tc_moe == 0 && ds41f_tp_wire_bf16 == 0 &&
	       ds41f_tp_code_wire == 0 && ds41f_tp_attention_owner == 0 &&
	       values->batch_rows[0] == 0 && ds41f_exl3_wide_entry == 0 &&
	       ds41f_tp_split_overlap == 0 &&
	       ds41f_tp_full_split_overlap == 0 &&
	       ds41f_original_chunk_core == 0;
}

/* the measured BATCH recipe, whose step costs the menus hold (ds41f_batch_menu) */
static bool measured_batch_recipe(const struct engine_option_values *values)
{
	return gpu_split_tp4_exl3_engine(values->split) &&
	       ds41f_tp_wire_bf16 == ORDERED_PUSH_BF16 &&
	       values->speculative == SPECULATIVE_DEVICE &&
	       values->draft_block == DS41F_DRAFT_BLOCK &&
	       values->draft_positions == DS41F_DRAFT_BLOCK &&
	       values->pipeline_steps == 1u && ds41f_exl3_tc_moe == 1u &&
	       ds41f_tp_trunk_mma == 1u && ds41f_tp_head_mma == 1u &&
	       ds41f_tp_head_shards == 1u && ds41f_tp_head_stream == 1u &&
	       ds41f_tp_draft_shards == 1u && ds41f_tp_draft_layers == 1u &&
	       ds41f_batch_wide_head == 1u && ds41f_batch_draft_rows == 1u &&
	       ds41f_batch_thin_bits == 1u &&
	       ds41f_batch_draft_wide == DS41F_DEFAULT_BATCH_DRAFT_WIDE &&
	       values->linear_order == LINEAR_ORDER_REFERENCE &&
	       values->cmp_order == CMP_ORDER_REFERENCE &&
	       ds41f_tp_decode_round_once == 0 &&
	       (ds41f_exl3_expert_rotation == 0 ||
		ds41f_exl3_tc_is_by_layer(ds41f_exl3_expert_rotation)) &&
	       ds41f_exl3_tc_product_blocks == 0 &&
	       ds41f_tp_trunk_mma_fused == 0 && ds41f_batch_tc_paired == 0 &&
	       ds41f_batch_row_sets == 0 &&
	       ds41f_batch_grouped_rows == DS41F_DEFAULT_BATCH_GROUPED_ROWS &&
	       ds41f_tp_graph_branches == 1u && ds41f_tp_launch_trims == 1u &&
	       ds41f_batch_core_once >= DS41F_LEAST_MEASURED_BATCH_CORE_ONCE;
}

/* --prefill_tail_rows' default where the tail program applies: the widest tail at long wide rows without BATCH, and on
 * TP4_FITQ2's BATCH, whose fit holds as many sessions with it (six contexts of 64K to 1M, 27 Dec 2026) */
static uint32_t tail_rows_default(const struct engine_option_values *values)
{
	const bool is_widest = values->batch_rows[0] == 0 ?
				       values->wide_rows >=
					       DS41F_TAIL_LONG_WIDE_ROWS :
				       serves_map(values, WEIGHT_FORMAT_FITQ2);
	return !tail_program_applies(values) ? 0u :
	       is_widest		     ? DS41F_TAIL_WIDEST_ROWS :
					       DS41F_TAIL_PROGRAM_ROWS;
}

/* --prefill_tail_rows (tail_rows_default), and the bounded BATCH scheduling's prefill_decode_* defaults, only on the
 * measured BATCH serve recipe: THIN, generate, explicit zero and incompatible plans keep their old values, and every
 * component stays selectable on its own */
static void scheduling_defaults(const struct engine_option_values *values,
				struct engine_scheduling *scheduling)
{
	scheduling->front_tables = ds41f_prefill_row_owners != 0;
	scheduling->tail_applies = tail_program_applies(values);
	if (scheduling->prefill_tail_rows == MODEL_DEFAULT_AUTO)
		scheduling->prefill_tail_rows = tail_rows_default(values);
	scheduling->bounded_batch =
		values->is_serving && values->batch_rows[0] != 0 &&
		scheduling->tail_applies && values->prefill_first != 0 &&
		(values->wide_rows ==
			 DS41F_PREFILL_SCHEDULING_DEFAULT_WIDE_ROWS ||
		 values->wide_rows == DS41F_PREFILL_SCHEDULING_WIDE_ROWS_MOST ||
		 (values->split == GPU_SPLIT_TP4_FITQ2 &&
		  values->wide_rows == DS41F_TP_LARGE_ROWS)) &&
		bounded_batch_recipe(values);
	/* These BATCH menus were replayed with the ordinary split at
	 * 448 rows. Check the actual session count and graph room after fit. */
	scheduling->cold_slots = 0;
	scheduling->cold_wide_map = false;
	if (scheduling->bounded_batch && values->split == GPU_SPLIT_TP4_FITQ2 &&
	    values->context_tokens == DS41F_CONTEXT_MOST &&
	    ds41f_tp_split_least_rows == DS41F_TAIL_WIDEST_ROWS &&
	    ds41f_tp_split_overlap == DS41F_SPLIT_PIPELINE &&
	    ds41f_tp_full_split_overlap == 0 && ds41f_prefill_tail_sets != 0 &&
	    ds41f_tp_wide_exchange == DS41F_TP_EXCHANGE_CE_RINGS &&
	    ds41f_prefill_dead_halves == DS41F_DEAD_ROWS_TRIMMED &&
	    !ds41f_tp_images &&
	    ds41f_tp_index_key_shares != DS41F_SAVING_ALWAYS &&
	    ds41f_tp_embedding_in_host != DS41F_SAVING_ALWAYS) {
		if (values->wide_rows == DS41F_TP_LARGE_ROWS &&
		    ds41f_tp_sum_card != UINT32_MAX &&
		    ds41f_prefill_fast_math == 0)
			scheduling->cold_slots = DS41F_TP4_RANKS;
		else if (values->wide_rows == DS41F_TP_SPLIT_MOST_ROWS &&
			 ds41f_tp_sum_card == UINT32_MAX) {
			/* The ordinary wide map qualifies at one fitted slot,
			 * including max. Fast was measured at one explicit slot. */
			if (ds41f_prefill_fast_math == 0) {
				scheduling->cold_slots = 1u;
				scheduling->cold_wide_map = true;
			} else if (!values->session_slots_max &&
				   values->session_slots == 1u &&
				   ds41f_prefill_fast_math ==
					   (DS41F_FAST_DENSE |
					    DS41F_FAST_ATTENTION))
				scheduling->cold_slots = 1u;
		}
	}
	if (scheduling->prefill_decode_rows == MODEL_DEFAULT_AUTO)
		scheduling->prefill_decode_rows =
			scheduling->bounded_batch ?
				PREFILL_DECODE_DEFAULT_ROWS :
				0u;
	const bool bounded_default = scheduling->bounded_batch &&
				     scheduling->prefill_decode_rows != 0;
	if (scheduling->prefill_decode_rounds == MODEL_DEFAULT_AUTO)
		scheduling->prefill_decode_rounds =
			bounded_default ? prefill_decode_default_rounds : 1u;
	if (scheduling->prefill_decode_waiters == MODEL_DEFAULT_AUTO)
		scheduling->prefill_decode_waiters =
			bounded_default ? prefill_decode_default_waiters : 0u;
	if (scheduling->prefill_decode_share == MODEL_DEFAULT_AUTO)
		scheduling->prefill_decode_share =
			!bounded_default ? 0u :
			serves_map(values, WEIGHT_FORMAT_FITQ2) ?
					   DS41F_FITQ2_DECODE_SHARE :
					   PREFILL_DECODE_DEFAULT_SHARE;
}

/* TP4_EXL3's rotation by layer, its default outside the exact profile where the command's wire, tensor-core MoE and
 * expert parts allow it (its refusal's conditions, above): it levels the ranks' weights, so more sessions fit (23 Dec
 * 2026, checkpoint 1214 at 2.9 bpw: 14 of 1M by thin steps on the elastic pool, 3 without it; KL to the original
 * weights on three prompt sets lower or within its 95 % interval) */
static bool rotation_by_layer_applies(const struct engine_option_values *values)
{
	return serves_map(values, WEIGHT_FORMAT_EXL3) &&
	       values->numerics != NUMERICS_EXACT &&
	       tensor_core_moe_selected(values) &&
	       ds41f_exl3_expert_parts == DS41F_EXL3_EXPERT_REFERENCE_PARTS;
}

/* The defaults a split's map format moves, for an option the command does not give: the number, the formats (bits
 * 1 << enum weight_format_code) and their value */
#define MAP_FORMAT(format) (1u << WEIGHT_FORMAT_##format)
static const struct map_format_default {
	uint32_t *number;
	uint32_t formats, value;
} map_format_defaults[] = {
	/* the decode TC MoE operand of codebooks whose values are integers: I8X2 (A4NX, 1 Dec 2026: release54 at R=6
	 * equal to FP16's, C1 +1.6..6.9 %, C8 +7..13 %) */
	{ &ds41f_exl3_tc_form, MAP_FORMAT(EXL3_A4NX) | MAP_FORMAT(EXL3_FITQ),
	  EXL3_TC_FORM_I8X2 },
	{ &ds41f_tp_compact_scratch, MAP_FORMAT(EXL3_FITQ) | MAP_FORMAT(FITQ2),
	  1u },
	{ &ds41f_tp_exchange_priority,
	  MAP_FORMAT(EXL3_FITQ) | MAP_FORMAT(EXL3) | MAP_FORMAT(FITQ2), 1u },
	{ &ds41f_tp_index_share, MAP_FORMAT(EXL3_FITQ) | MAP_FORMAT(FITQ2),
	  DS41F_INDEX_SHARE_THIN },
	/* an expert call a half: FITQ 2.0 has no form of the default's halves of the down product, and with one
	 * call a chunk the first half's sums wait for both halves */
	{ &ds41f_tp_split_overlap, MAP_FORMAT(FITQ2), DS41F_SPLIT_PIPELINE }
};
static void map_format_default_set(uint32_t *number,
				   enum weight_format_code format)
{
	for (size_t row = 0;
	     row < sizeof(map_format_defaults) / sizeof(map_format_defaults[0]);
	     row++)
		if (map_format_defaults[row].number == number &&
		    (map_format_defaults[row].formats >> format & 1u) != 0)
			*number = map_format_defaults[row].value;
}

/* a serve of PP5_FITQ2 or PP4_FITQ2 that can hold the users from whom its steps take several, with the draft on the
 * cards */
static bool shares_steps(const struct engine_option_values *values,
			 uint32_t users)
{
	return values->is_serving && is_pipeline_of_fitq2(values) &&
	       values->batch_rows[0] == 0 && values->pipeline_steps > 1u &&
	       values->speculative >= SPECULATIVE_DEVICE &&
	       (values->session_slots_max || values->session_slots >= users);
}

static bool shares_lane_steps(const struct engine_option_values *values)
{
	return ds41f_decode_lane != 0 &&
	       shares_steps(values, DS41F_PP5_FITQ2_LANE_USERS);
}

/* --original_wide_experts: the measured wide expert pass, by default only where its admission allows it; an
 * explicit zero keeps the slab path (generated axis recipes too) */
static void knob_defaults(const struct engine_option_values *values,
			  const uint32_t *given_counts)
{
	bool prefill_form_given = false;
	/* serve and generate, not capture */
	const bool is_drawing_by_codes = draws_by_codes(values) &&
					 values->is_generating &&
					 !values->is_capturing;
	const bool sum_card = values->split == GPU_SPLIT_TP4_FITQ2 &&
			      ds41f_tp_sum_card != UINT32_MAX;
	bool is_screen_given = false, is_rotation_given = false;
	for (uint32_t row = 0; row < DS41F_NUMBER_OPTIONS; row++) {
		if (ds41f_number_options[row].numbers ==
			    &ds41f_original_wide_experts &&
		    given_counts[row] == 0 && wide_experts_recipe(values))
			ds41f_original_wide_experts = 1;
		/* At 1,024 rows the gather waits behind the other half's three sends.
         * Local scoring keeps the scores and the copy order of split 5. */
		if (ds41f_number_options[row].numbers ==
			    &ds41f_tp_router_gather_rows &&
		    given_counts[row] == 0 &&
		    values->split == GPU_SPLIT_TP4_FITQ2)
			ds41f_tp_router_gather_rows =
				sum_card ? DS41F_TP_LARGE_ROWS :
					   DS41F_TP_SPLIT_MOST_ROWS;
		if (sum_card && given_counts[row] == 0 &&
		    ds41f_number_options[row].numbers == &ds41f_tp_sum_1024)
			ds41f_tp_sum_1024 = 1u;
		if (given_counts[row] == 0 && serves_tp_fitq2(values))
			tp_fitq2_default_set(ds41f_number_options[row].numbers);
		if (given_counts[row] == 0)
			map_format_default_set(
				ds41f_number_options[row].numbers,
				gpu_splits[values->split].map_format);
		if (ds41f_number_options[row].numbers ==
		    &ds41f_fitq_prefill_form)
			prefill_form_given = given_counts[row] != 0;
		if (ds41f_number_options[row].numbers ==
		    &ds41f_fitq_decode_k_order)
			ds41f_fitq_decode_k_order_given = given_counts[row];
		/* the layers a hybrid map keeps in the original format: PP5's lower limit is not measured there */
		if (ds41f_number_options[row].numbers ==
			    &ds41f_expert_tile_rows &&
		    given_counts[row] == 0 &&
		    gpu_splits[values->split].shape == GPU_SPLIT_TENSOR)
			ds41f_expert_tile_rows = DS41F_TP_EXPERT_TILE_ROWS;
		if (ds41f_number_options[row].numbers ==
			    &ds41f_draft_quantized_embedding &&
		    given_counts[row] == 0 && draws_by_codes(values))
			ds41f_draft_quantized_embedding = 1;
		/* the draft's heads in 4 bits unless given (T=0: +2.8 % one stream, +5.8 % six) */
		if (ds41f_number_options[row].numbers ==
			    &ds41f_draft_quantized_head &&
		    given_counts[row] == 0 && is_drawing_by_codes)
			ds41f_draft_quantized_head = 1;
		/* PP5_FITQ2 follows the folder, starting with the cut for the 2.60 map until the folder opens;
		 * PP4_FITQ2 has no PRO to keep original layers on: none, whatever the folder's width */
		if (ds41f_number_options[row].numbers ==
		    &ds41f_fitq2_original_from) {
			fitq2_original_from_given = given_counts[row] != 0;
			fitq2_original_from_follows =
				!fitq2_original_from_given &&
				values->split == GPU_SPLIT_PP5_FITQ2;
			if (fitq2_original_from_follows)
				ds41f_fitq2_original_from =
					DS41F_PP5_FITQ2_ORIGINAL_FROM;
		}
		/* its decoders pass a prompt's chunks by a lane; none beside --batch_rows, which refuses it */
		if (ds41f_number_options[row].numbers == &ds41f_decode_lane &&
		    given_counts[row] == 0 && values->is_serving &&
		    values->batch_rows[0] == 0 && is_pipeline_of_fitq2(values))
			ds41f_decode_lane = DS41F_PP5_FITQ2_DECODE_LANE;
		if (ds41f_number_options[row].numbers ==
		    &ds41f_lane_more_steps_from)
			lane_more_steps_from_given = given_counts[row] != 0;
		if (ds41f_number_options[row].numbers ==
		    &ds41f_pair_target_rows)
			pair_target_rows_given = given_counts[row] != 0;
		if (ds41f_number_options[row].numbers ==
		    &ds41f_tp_chunk_kernels) {
			tp_chunk_kernels_given = given_counts[row] != 0;
		}
		/* behind --decode_lane's row */
		if (ds41f_number_options[row].numbers ==
			    &ds41f_lane_pair_users_from &&
		    given_counts[row] == 0 && shares_lane_steps(values))
			ds41f_lane_pair_users_from = DS41F_PP5_FITQ2_LANE_USERS;
		if (ds41f_number_options[row].numbers ==
			    &ds41f_lane_pair_steps &&
		    given_counts[row] == 0 && shares_lane_steps(values))
			ds41f_lane_pair_steps = DS41F_PP5_FITQ2_LANE_STEPS;
		if (ds41f_number_options[row].numbers ==
			    &ds41f_pair_users_from &&
		    given_counts[row] == 0 &&
		    shares_steps(values, DS41F_PP5_FITQ2_PAIR_USERS))
			ds41f_pair_users_from = DS41F_PP5_FITQ2_PAIR_USERS;
		if (ds41f_number_options[row].numbers ==
		    &ds41f_pair_max_users) {
			pair_max_users_given = given_counts[row] != 0;
			if (!pair_max_users_given && values->is_serving &&
			    is_pipeline_of_fitq2(values))
				ds41f_pair_max_users =
					DS41F_PP5_FITQ2_STEP_USERS;
		}
		/* 500K tokens from empty: PP5_FITQ2 5,225 -> 5,395 tok/s (28 Dec 2026), PP5 5,732 -> 5,820 and
		 * TP4_FITQ2 5,125 -> 5,189 (29 Dec) */
		if (ds41f_number_options[row].numbers ==
			    &ds41f_index_span_kernels &&
		    given_counts[row] == 0 &&
		    (values->split == GPU_SPLIT_PP5 ||
		     serves_map(values, WEIGHT_FORMAT_FITQ2)))
			ds41f_index_span_kernels = 1;
		/* measured there: a cold 60K sooner, its users as fast (28 Dec 2026) */
		if (ds41f_number_options[row].numbers ==
			    &ds41f_core_row_blocks &&
		    given_counts[row] == 0 && is_pipeline_of_fitq2(values))
			ds41f_core_row_blocks = DS41F_CORE_ROW_BLOCKS_JOINED;
		/* TP4_FITQ2's BATCH: a shorter step for one user, four users' as long (27 Dec 2026); PP5_FITQ2: a
		 * shorter one for one user and for four (28 Dec 2026) */
		if (ds41f_number_options[row].numbers == &ds41f_routed_first &&
		    given_counts[row] == 0 &&
		    (is_pipeline_of_fitq2(values) ||
		     (serves_tp_fitq2(values) && values->batch_rows[0] != 0)))
			ds41f_routed_first = 1;
		if (ds41f_number_options[row].numbers ==
			    &ds41f_step_shell_kernels &&
		    given_counts[row] == 0 && serves_tp_fitq2(values) &&
		    values->batch_rows[0] != 0)
			ds41f_step_shell_kernels = DS41F_STEP_SHELL_EIGHT;
		/* one user's stories on PP5_FITQ2 106.3 -> 108.3 tok/s, 4 to 16 users level (3.25 bpw map, 29 Dec
		 * 2026) */
		if (ds41f_number_options[row].numbers ==
			    &ds41f_step_shell_kernels &&
		    given_counts[row] == 0 &&
		    (values->split == GPU_SPLIT_PP5 ||
		     is_pipeline_of_fitq2(values)))
			ds41f_step_shell_kernels = DS41F_STEP_SHELL_PIPELINE;
		if (ds41f_number_options[row].numbers ==
			    &ds41f_tp_ring_live_rows &&
		    given_counts[row] == 0 && serves_tp_fitq2(values) &&
		    values->batch_rows[0] != 0)
			ds41f_tp_ring_live_rows = 1;
		if (ds41f_number_options[row].numbers == &ds41f_head_screen)
			is_screen_given = given_counts[row] != 0;
		if (ds41f_number_options[row].numbers ==
		    &ds41f_exl3_expert_rotation)
			is_rotation_given = given_counts[row] != 0;
	}
	/* Capture takes no BATCH row to supply the fifth card's rotation. */
	if (!is_rotation_given && sum_card && values->is_capturing)
		ds41f_exl3_expert_rotation =
			DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY;
	if (!is_rotation_given && rotation_by_layer_applies(values))
		ds41f_exl3_expert_rotation = DS41F_EXL3_TC_ROTATION_LAYERS;
	/* TP4_FITQ's prefill operand: the same I8X2 where its products can run (every other knob's default is set by
	 * now), but FP16 for DIAG_MOE_STATS, whose sums read FP16 rows: a prompt's bits follow the value, and it names
	 * the saved sessions' folder (model_knobs_salt). This split's alone, as the variable's own default would move
	 * every split's folder */
	if (!prefill_form_given && map_has_lane_orders(values) &&
	    prefill_planes_unmet(values) == NULL &&
	    getenv("DIAG_MOE_STATS") == NULL)
		ds41f_fitq_prefill_form = EXL3_TC_FORM_I8X2;
	/* the screened head unless given, beside both copies of the draft: it shares the heads', and without the
	 * embedding's it takes a session of 1M */
	if (!is_screen_given && is_drawing_by_codes &&
	    values->speculative >= SPECULATIVE_DEVICE &&
	    ds41f_draft_quantized_head != 0 &&
	    ds41f_draft_quantized_embedding != 0)
		ds41f_head_screen = 1;
	/* PP5_A4NX: its A4NX layers' routed experts on the tensor cores at the full intermediate, with that operand */
	ds41f_pp_exl3_tc =
		is_pipeline_of_map(values) ?
			(1u + ds41f_exl3_tc_form) |
				(ds41f_exl3_tc_group_combine != 0 ?
					 0u :
					 DS41F_PP_EXL3_TC_WARP_COMBINE) :
			0u;
}

/* Off TP4_EXL3, where its defaults were measured: --batch_core_once's earlier default unless given */
static void unmeasured_split_defaults(const uint32_t *given_counts)
{
	for (uint32_t row = 0; row < DS41F_NUMBER_OPTIONS; row++)
		if (ds41f_number_options[row].numbers ==
			    &ds41f_batch_core_once &&
		    given_counts[row] == 0)
			ds41f_batch_core_once =
				DS41F_DEFAULT_OTHER_BATCH_CORE_ONCE;
}

/* serve's one-session text: the exact reference reserves no prefill */
static const char *one_session_unreserved(void)
{
	return ds41f_official_reference != 0 ?
		       "" :
		       " without --prefill_first or --prefill_order";
}

/* its words of the program limits: the exact reference's head rows and recipe */
static void limits_words(struct program_limits *limits)
{
	limits->official_hc_rows = ds41f_official_hc_rows;
	limits->official_reference = ds41f_official_reference;
	DS41F_PP_EXL3_TC(*limits) = ds41f_pp_exl3_tc;
}

static uint32_t expert_rotation(void)
{
	return ds41f_exl3_expert_rotation;
}

/* the screened head works out the candidates' logits alone, but in a step with a whole row */
static bool logits_on_flag(void)
{
	return ds41f_head_screen != 0;
}

/* The folder is open: a default that follows it is settled, before the pack is built and the saved sessions' folder is
 * named by the knobs. */
static uint32_t fitq2_original_from(uint32_t folder_millibits,
				    bool *is_by_folder)
{
	*is_by_folder = fitq2_original_from_follows;
	if (fitq2_original_from_follows)
		ds41f_fitq2_original_from =
			folder_millibits >= DS41F_FITQ2_WIDE_MILLIBITS ?
				DS41F_LAYERS :
				DS41F_PP5_FITQ2_ORIGINAL_FROM;
	return ds41f_fitq2_original_from;
}
static enum fitq2_dense_source fitq2_dense(void)
{
	return (enum fitq2_dense_source)ds41f_fitq2_dense;
}
static bool fitq2_tables(void)
{
	return ds41f_fitq2_tables != 0;
}

/* The head offload plans its four CMP shards over the L4 layout alone (head_offload/ds41f_head.c's
 * ds41f_original_head_plan: layers 0..7, 8..14, 15..21 and 22..28 on the CMPs, 29..39 and the head on the PRO), which
 * PP5's base no longer is since v0.0.9-beta (R5): with --original_head_offload the cli runs this layout in place of
 * the axis one (model_options.h). */
#define HEAD_OFFLOAD_LAYOUT                                                    \
	"vision: card 0; embedding: card 0; layers 0..7: card 0; "             \
	"layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; " \
	"layers 29..39: card 4; head: card 4; draft head: card 4"
static const char *layout_needed(const char **knob_out)
{
	if (ds41f_original_head_offload == 0 || knob_out == NULL)
		return NULL;
	*knob_out = "--original_head_offload";
	return HEAD_OFFLOAD_LAYOUT;
}

/* PP5_A4NX's measured layouts by its map's original tail (v011-a4nx-models, 5-6 Dec 2026, on the base's card order:
 * logical card 4 the PRO), the PRO holding the tail and the CMPs the A4NX layers. The axis table's layouts (R5, L4,
 * Z8) keep the PRO's layers from PP5_A4NX_AXIS_TAIL. Tail 30: D30 (CMPs 7/7/8/8; Fraser C4 444.4 tok/s in all,
 * 256K prefill 4,210) is the base, P30 (6/6/6/12; C4 367.1, 256K prefill 4,695) focus=prefill's; B31 (the 3.0 bpw
 * checkpoint's 14 sessions of 1M) and P32 (22 sessions) the bases of 31 and 32. PP5_FITQ2's rows are the cuts of the
 * most sessions of 1M by the serve's own fit (host, 27 and 28 Dec 2026): 18 with the card 4 layers original, 22 with
 * none, of a map below DS41F_FITQ2_WIDE_MILLIBITS; W40, 16 with none of one of 3.25 bits a weight. A prompt's chunks
 * run layers 0 to 19 until its end, 16 to 18 of them on cards 0 and 1 of these cuts and none on card 3. The S rows
 * (--spread_prompt_layers) spread them over cards 0, 1 and 2 and give card 0 the last layers before the PRO's too, so
 * a step visits it twice: 18, 23 and 16 sessions. PP4_FITQ2's C rows are the same search over four cards of 64 GB with
 * no layer original (28 Dec 2026): C40, 10 sessions of a map below DS41F_FITQ2_WIDE_MILLIBITS (its encoder on card 2,
 * where the room is), CW40, 2 of one of 3.25 bits a weight. */
#define PP5_A4NX_AXIS_TAIL 29u
#define MAP_LAYOUT(layers)                           \
	"vision: card 0; embedding: card 0; " layers \
	": card 4; head: card 4; draft head: card 4"
enum map_width { MAP_WIDTH_ANY, MAP_WIDTH_NARROW, MAP_WIDTH_WIDE };
/* what a tail's cuts are for: its base's come first; --focus=prefill's, --spread_prompt_layers' in their place;
 * PP4_FITQ2's, which no other cuts replace */
enum map_use {
	MAP_USE_BASE,
	MAP_USE_PREFILL,
	MAP_USE_SPREAD,
	MAP_USE_FOUR_CARDS
};
struct map_tail_layout {
	enum exl3_codebook codebook;
	uint32_t tail;
	enum map_width width;
	enum map_use use;
	const char *name, *text;
};
static const struct map_tail_layout map_tail_layouts[] = {
	{ EXL3_CODEBOOK_A4NX, 30u, MAP_WIDTH_ANY, MAP_USE_BASE, "D30",
	  MAP_LAYOUT(
		  "layers 0..6: card 0; layers 7..13: card 1; layers 14..21: card 2; layers 22..29: card 3; "
		  "layers 30..39") },
	{ EXL3_CODEBOOK_A4NX, 30u, MAP_WIDTH_ANY, MAP_USE_PREFILL, "P30",
	  MAP_LAYOUT(
		  "layers 0..5: card 0; layers 6..11: card 1; layers 12..17: card 2; layers 18..29: card 3; "
		  "layers 30..39") },
	{ EXL3_CODEBOOK_A4NX, 31u, MAP_WIDTH_ANY, MAP_USE_BASE, "B31",
	  MAP_LAYOUT(
		  "layers 0..7: card 0; layers 8..15: card 1; layers 16..23: card 2; layers 24..30: card 3; "
		  "layers 31..39") },
	{ EXL3_CODEBOOK_A4NX, 32u, MAP_WIDTH_ANY, MAP_USE_BASE, "P32",
	  MAP_LAYOUT(
		  "layers 0..7: card 0; layers 8..15: card 1; layers 16..21: card 2; layers 22..31: card 3; "
		  "layers 32..39") },
	{ EXL3_CODEBOOK_FITQ2, DS41F_PP5_FITQ2_ORIGINAL_FROM, MAP_WIDTH_ANY,
	  MAP_USE_BASE, "F32",
	  MAP_LAYOUT(
		  "layers 0..8: card 0; layers 9..17: card 1; layers 18..23: card 2; layers 24..31: card 3; "
		  "layers 32..39") },
	{ EXL3_CODEBOOK_FITQ2, DS41F_LAYERS, MAP_WIDTH_NARROW, MAP_USE_BASE,
	  "F40",
	  MAP_LAYOUT(
		  "layers 0..8: card 0; layers 9..16: card 1; layers 17..21: card 2; layers 22..27: card 3; "
		  "layers 28..39") },
	{ EXL3_CODEBOOK_FITQ2, DS41F_LAYERS, MAP_WIDTH_WIDE, MAP_USE_BASE,
	  "W40",
	  MAP_LAYOUT(
		  "layers 0..8: card 0; layers 9..15: card 1; layers 16..21: card 2; layers 22..28: card 3; "
		  "layers 29..39") },
	{ EXL3_CODEBOOK_FITQ2, DS41F_PP5_FITQ2_ORIGINAL_FROM, MAP_WIDTH_NARROW,
	  MAP_USE_SPREAD, "S32",
	  MAP_LAYOUT(
		  "layers 0..3: card 0; layers 4..11: card 1; layers 12..19: card 2; layers 20..27: card 3; "
		  "layers 28..30: card 0; layers 31..39") },
	{ EXL3_CODEBOOK_FITQ2, DS41F_LAYERS, MAP_WIDTH_NARROW, MAP_USE_SPREAD,
	  "S40",
	  MAP_LAYOUT(
		  "layers 0..5: card 0; layers 6..12: card 1; layers 13..19: card 2; layers 20..26: card 3; "
		  "layers 27: card 0; layers 28..39") },
	/* the image encoder on card 2: card 0 has no room for it beside the wider map's layers */
	{ EXL3_CODEBOOK_FITQ2, DS41F_LAYERS, MAP_WIDTH_WIDE, MAP_USE_SPREAD,
	  "SW40",
	  "vision: card 2; embedding: card 0; "
	  "layers 0..4: card 0; layers 5..12: card 1; layers 13..19: card 2; layers 20..26: card 3; "
	  "layers 27..28: card 0; layers 29..39: card 4; head: card 4; draft head: card 4" },
	{ EXL3_CODEBOOK_FITQ2, DS41F_LAYERS, MAP_WIDTH_NARROW,
	  MAP_USE_FOUR_CARDS, "C40",
	  "vision: card 2; embedding: card 0; "
	  "layers 0..12: card 0; layers 13..20: card 1; layers 21..30: card 2; layers 31..39: card 3; "
	  "head: card 3; draft head: card 3" },
	{ EXL3_CODEBOOK_FITQ2, DS41F_LAYERS, MAP_WIDTH_WIDE, MAP_USE_FOUR_CARDS,
	  "CW40",
	  "vision: card 0; embedding: card 0; "
	  "layers 0..11: card 0; layers 12..21: card 1; layers 22..31: card 2; layers 32..39: card 3; "
	  "head: card 3; draft head: card 3" },
};
static bool map_layout(const struct pack_record *pack,
		       const struct gpu_split *split, bool focus_prefill,
		       uint32_t *tail_out, const char **layout_out,
		       const char **name_out)
{
	const uint32_t codebook = ds41f_map_codebook(pack);
	const enum map_width width =
		ds41f_map_expert_millibits(pack) >= DS41F_FITQ2_WIDE_MILLIBITS ?
			MAP_WIDTH_WIDE :
			MAP_WIDTH_NARROW;
	const enum map_use use =
		split->card_count == MACHINE_CMP_CARDS ? MAP_USE_FOUR_CARDS :
		ds41f_spread_prompt_layers != 0	       ? MAP_USE_SPREAD :
		focus_prefill			       ? MAP_USE_PREFILL :
							 MAP_USE_BASE;
	*tail_out = ds41f_original_tail(pack);
	*layout_out = *name_out = NULL;
	for (size_t index = 0;
	     index < sizeof(map_tail_layouts) / sizeof(map_tail_layouts[0]);
	     index++) {
		const struct map_tail_layout *const entry =
			&map_tail_layouts[index];
		if (entry->codebook == codebook && entry->tail == *tail_out &&
		    (entry->width == MAP_WIDTH_ANY || entry->width == width) &&
		    (entry->use == use ||
		     (*layout_out == NULL && use != MAP_USE_FOUR_CARDS))) {
			*layout_out = entry->text;
			*name_out = entry->name;
		}
	}
	return *layout_out != NULL || (codebook == EXL3_CODEBOOK_A4NX &&
				       *tail_out == PP5_A4NX_AXIS_TAIL);
}

/* A menu's measured costs for the given BATCH programs, where they are programs of it in its order: the whole menu,
 * its first ones, or the ones a serve's fit leaves of it, which caps the drafting sessions at a step's most
 * (batch_menu_trim). Any other list, and a single program (generate's), leaves the costs as they are. */
static void menu_costs(const struct ds41f_batch_menu *menu,
		       const struct engine_option_values *values,
		       uint32_t batch_step_us[PROGRAM_BATCH_COSTS])
{
	uint32_t costs[PROGRAM_BATCH_COSTS] = { 0 }, most = 0, given = 0;
	for (uint32_t index = 0; index < PROGRAM_BATCH_COSTS; index++)
		most = values->batch_verifiers[index] > most ?
			       values->batch_verifiers[index] :
			       most;
	for (uint32_t index = 0;
	     most != 0 && index < PROGRAM_BATCH_COSTS && menu->rows[index] != 0;
	     index++) {
		const uint32_t verifiers = menu->verifiers[index] < most ?
						   menu->verifiers[index] :
						   most;
		if (values->batch_rows[given] == menu->rows[index] &&
		    values->batch_verifiers[given] == verifiers)
			costs[given++] = menu->step_us[index];
	}
	if (given > 1u &&
	    (given == PROGRAM_BATCH_COSTS || values->batch_rows[given] == 0))
		(void)memcpy(batch_step_us, costs, sizeof(costs));
}

/* BATCH's step costs: the measured ones, on the recipe they were measured on; the split's own menu goes last, over the
 * other one's */
static void batch_cost_defaults(const struct engine_option_values *values,
				uint32_t batch_step_us[PROGRAM_BATCH_COSTS])
{
	if (!measured_batch_recipe(values))
		return;
	for (uint32_t index = 0; index < DS41F_BATCH_MENUS; index++)
		if (index != DS41F_MENU_FITQ2 ||
		    serves_map(values, WEIGHT_FORMAT_FITQ2))
			menu_costs(&ds41f_batch_menus[index], values,
				   batch_step_us);
}

_Static_assert(DS41F_NUMBER_OPTIONS <= MODEL_NUMBER_OPTIONS_MOST,
	       "its rows fit the cli's scan");

const struct model_options_operations ds41f_options_operations = {
	.options = ds41f_number_options,
	.option_count = DS41F_NUMBER_OPTIONS,
	.splits = ds41f_splits,
	.tensor_core_moe_selected = tensor_core_moe_selected,
	.cold_prefix_qualified = cold_prefix_qualified,
	.thin_prefix_qualified = thin_prefix_qualified,
	.batch_selected = batch_selected,
	.tensor_images_selected = tensor_images_selected,
	.savings_left = savings_left,
	.one_session_knob = one_session_knob,
	.startup_status = startup_status,
	.lane_idle = lane_idle,
	.pair_idle = pair_idle,
	.tail_program_applies = tail_program_applies,
	.bounded_batch_recipe = bounded_batch_recipe,
	.wide_experts_recipe = wide_experts_recipe,
	.measured_batch_recipe = measured_batch_recipe,
	.scheduling_defaults = scheduling_defaults,
	.knob_defaults = knob_defaults,
	.batch_cost_defaults = batch_cost_defaults,
	.usage_pieces = ds41f_usage_lines,
	.knob_help_preface = ds41f_knob_help_preface,
	.knob_help = ds41f_knobs,
	.knob_help_count = sizeof(ds41f_knobs) / sizeof(ds41f_knobs[0]),
	.axis_profiles = &ds41f_axis_profiles,
	.device_draft_place_step =
		"place DSpark (layers 37-39, head and draft need one card: --layout / --card_order)",
	.refusal_groups = { [MODEL_REFUSALS_CAPTURE] = ds41f_capture_refusals,
			    [MODEL_REFUSALS_STAGING] = ds41f_staging_refusals,
			    [MODEL_REFUSALS_RECIPE] = ds41f_recipe_refusals,
			    [MODEL_REFUSALS_TILE] = ds41f_tile_refusals,
			    [MODEL_REFUSALS_TENSOR] = ds41f_tensor_refusals,
			    [MODEL_REFUSALS_PREFIX] = ds41f_prefix_refusals },
	.device_draft_plan_step =
		"plan DSpark (layers 37-39, head and draft need one card: --layout / --card_order)",
	.prefill_schedule = &ds41f_prefill_schedule,
	.tensor_core_moe_ranks = DS41F_TP4_RANKS,
	.unmeasured_split_defaults = unmeasured_split_defaults,
	.written_groups = { [MODEL_WRITTEN_BATCH_SESSIONS] =
				    ds41f_batch_sessions_refusals,
			    [MODEL_WRITTEN_EXL3_REFERENCE] =
				    ds41f_exl3_reference_refusals,
			    [MODEL_WRITTEN_REFERENCE] =
				    ds41f_reference_refusals },
	.one_session_unreserved = one_session_unreserved,
	.limits_words = limits_words,
	.expert_rotation = expert_rotation,
	.logits_on_flag = logits_on_flag,
	.layout_needed = layout_needed,
	.map_layout = map_layout,
	.fitq2_original_from = fitq2_original_from,
	.fitq2_dense = fitq2_dense,
	.fitq2_tables = fitq2_tables,
};
