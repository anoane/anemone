/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Cold text-only TP/PP stage inventory. No GPU, runtime or capacity admission is performed.
 *
 * One result owns one card's selected target tensors and all resident expert rectangles, optionally the target
 * embedding or the unsharded head/DSpark tail. TP2/TP4 shards the original query/output/shared/routed
 * matrices; router, mHC, KV/indexer and Engram GPU matrices remain replicated. Host Engram tables, vision weights
 * and vision state are excluded explicitly. Jobs are dynamically allocated, sorted by source extent and laid out
 * monotonically. The prepared load plan reports exact bounded host workspaces; no tensor payload is read here.
 *
 * KV/key source sizes use the same context formulas as PP for all four producers. One card_lay_out call accounts
 * shared scratch, owned rings/checkpoints and required owned/external pool/key/selection copies once per stage.
 * A head/draft stage must be unsharded, end at layer40 and include taps37..39 with a configured draft block.
 * Its existing DS41F_HOLDER_DRAFT layout reserves the draft embedding copy once. The global embed remains unresolved
 * when include_embedding is false; this module neither duplicates that weight nor calls arena_initialise.
 *
 * model is incomplete global metadata for a later merged plan, NOT an admitted seam plan. Unowned layer/global
 * cards use the out-of-range backend card sentinel. Never call arena_initialise/program_prepare on it standalone.
 * TP channels reserve two sites and two parities. Row capacities<=8 keep one channel per layer/site;
 * larger capacities reuse one region per distinct site, with layer phases supplied by tp_exchange.h. Full-sized
 * compact/scratch and channel rows are accounted at creation. Graphs, modules, backend and driver peaks remain
 * outside these arena totals. Ranks1/2/4 are supported; TP4 expert shards use aligned512/640/512/640 widths.
 * Exact quad instead replicates attention/shared tensors, uses balanced576 gate/up and1280 down output shards,
 * and reserves lossless hidden/FP32 owner gathers. Its default five1M replicated-state arenas exceed CMP capacity.
 * attention_owner is a separate default-off exact quad control: it keeps all tensors/scratch, but only the closed
 * attention group's persistent state on each CMP. The executable program distributes complete residuals before
 * FFN work. Native PRO source-20 mirrors remain resident. No capacity/runtime or numerical gate is implied.
 * CPU totals are necessary accounting, not a five-slot capacity pass or runtime qualification.
 *
 * exl3_all_targets is a separate cold-only full40 quad: four CMP stages output-shard full-K EXL3 target experts,
 * replicate original dense/shared weights, and rank0 owns embedding/head/full native draft. Its head exception
 * never shards draft weights or implies executable program admission. Original-code wire and attention_owner
 * are refused. Four-part is default; explicit eight-part metadata has a distinct model recipe identity.
 *
 * Creation validates the real pack, selected shapes and limits, allocates only at load, and leaves plan_out
 * untouched on any failure. The result and its immutable jobs/load description borrow pack until destruction.
 */
/* QUAD_ALL's default retains full-K EXL3 output shards and lossless gathers. An explicit
 * exact_output_shards=false + wire_format=BF16 instead selects512/640 inner shards, local FP32 expert sums,
 * sharded dense/shared work and BF16 partial sums. This changes arithmetic and is held for separate quality
 * gates. Its Stage1 expert products retain four parts. Rank0 owns the unsharded head and native draft.
 * Load and program description retain ordinary validation; main owns component and runtime gates. */
#ifndef DS41F_TP_STAGE_H
#define DS41F_TP_STAGE_H

#include "ds41f_tp_layer.h"
#include "models/deepseek_v41_flash/draft/ds41f_dspark_records.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_share_records.h"
#include "common/checked_size.h"
#include "engine/library/rings/exact_ring.h"
#include "engine/formats/exl3/exl3_format.h"
#include "models/deepseek_v41_flash/options/ds41f_splits.h"

#define DS41F_TP4_ATTENTION_SECOND_FIRST 8u
#define DS41F_TP_MOST_GRAPH_PARTS 8u /* --tp_graph_parts */
#define DS41F_TRUNK_MMA_PARTIAL_VALUES \
	16384u /* trunk_mma's _64 form: k_split_count times outputs, at most */
/* and at the thin steps' splits (batch_thin_bits, trunk_mma_thin_splits): the largest split times outputs of the trunk
 * shard shapes (split 4 x wq_b's 8,192, split 16 x wo_a's 2,048), so a 48- or 64-row step's rows keep the thin bits */
#define DS41F_TRUNK_MMA_THIN_PARTIAL_VALUES 32768u
#define DS41F_TRUNK_MMA_COUNTERS \
	256u /* its fused form's: a counter an output block (128 outputs), at the end */
#define DS41F_ROUTER_MMA_SPLITS \
	8u /* router_mma's splits of the 5,120 inputs (GNmac's router: 8) */
#define DS41F_TP_EXCHANGE_PUSH \
	1u /* wide_exchange: tp_exchange.h's wide form */
/* fitq_integer_sums' values (--fitq_decode_integer_sums 0..8: 0 off, 1 P2, 2 P2i, 3 and 4 those with the row table, 5
 * 3 with the TensorFold port's FP32 down sums at every row (in the down from 4 rows, in the combine under), 6 to 8 3
 * with one port node at every row) */
#define DS41F_FITQ_INTEGER_VALUES 9u
#define DS41F_SPLIT_OVERLAP 1u /* split_overlap: both sums beside work */
#define DS41F_SPLIT_SERIAL \
	2u /* the halves one behind the other, no branch */
#define DS41F_SPLIT_ATTENTION_ONLY \
	3u /* only the attention's sums beside work */
#define DS41F_SPLIT_FFN_ONLY 4u /* only the FFN's */
#define DS41F_TP_SPLIT_MOST_ROWS \
	(2u * LINEAR_WIDE_MOST_ROWS) /* split_overlap: two wide launches */
/* The 4,096-row TP4_FITQ2 front always runs as two 2,048-row halves. No collective,
 * attention core or expert call sees both. Smaller programs keep their ordinary ranges. */
#define DS41F_TP_LARGE_ROWS (2u * DS41F_TP_SPLIT_MOST_ROWS)
static inline uint32_t ds41f_tp_channel_rows(uint32_t capacity)
{
	return capacity == DS41F_TP_LARGE_ROWS ? DS41F_TP_SPLIT_MOST_ROWS :
						 capacity;
}
#define DS41F_SPLIT_PIPELINE \
	5u /* 1, the attention in halves too, the last sums beside the next layer's */
#define DS41F_SPLIT_JOINT \
	6u /* 5 with one routed-expert call over the chunk (each expert decoded once) */
#define DS41F_SPLIT_JOINT_DOWN \
	7u /* 6 with that call's down GEMM and combine a half each: A's FFN sums beside
                                          B's (exl3_tc_records.h half_rows) */
#define DS41F_GATHER_BALANCE_ALL \
	1u /* gather_balance: every chunked program's gathers */
#define DS41F_GATHER_BALANCE_WIDE \
	2u /* the wide programs' alone (rc04: a full step's on Fraser +3.1%) */
#define DS41F_GATHER_BALANCE_WEIGHTED \
	3u /* every program's: the wider ranks fewer units, the narrower more */
#define DS41F_GATHER_WIDE_SIXTEENTHS \
	3u /* GATHER_BALANCE_WEIGHTED: a wider rank's part (a quarter: 4) */
#define DS41F_GATHER_SIXTEENTHS 16u
/* router_gather_rows' default, compared with a half's rows: from 1,024 on a rank scores a quarter of them and gathers
 * the others' scores, below it scores them all. By measurement, not by oversight: on TP4_EXL3 (pf29) the gather made
 * the prompt 1.1 % faster at halves of 1,024 rows and 0.9 % slower at 512, where its sync ahead of the experts costs
 * more than three quarters of the product save. A split that gains by 512 says so in its own words (ds41f_splits.c). */
#define DS41F_ROUTER_GATHER_ROWS_DEFAULT 1024u
#define DS41F_TP_EXCHANGE_OWNER_SUMS \
	2u /* wide_exchange: its owner sums (half the bytes, the same bits) */
#define DS41F_TP_EXCHANGE_OWNER_RINGS \
	3u /* and the FFN site's slab rings as owner ring sums (the same bits) */
#define DS41F_TP_EXCHANGE_CE_OWNER_SUMS \
	4u /* owner sums whose bytes copy engines move (the same bits) */
#define DS41F_TP_EXCHANGE_CE_RINGS \
	5u /* and the FFN site's slab rings as copy-engine owner ring sums (same bits) */
#define DS41F_TP4_ATTENTION_THIRD_FIRST 14u
#define DS41F_TP4_ATTENTION_FOURTH_FIRST 20u
#define DS41F_TP4_ATTENTION_PREFIX_END 29u
#define DS41F_ORIGINAL_BATCH_SESSIONS STEP_BATCH_MAXIMUM_SESSIONS
#define DS41F_ORIGINAL_BATCH_ROWS \
	(DS41F_ORIGINAL_BATCH_SESSIONS * (DS41F_DRAFT_BLOCK + 1u))
/* A BATCH serve's step graphs on a card, which the fit keeps out of the arena's budget (ds41f_tp_model.c), derived from
 * the plan's row capacity (its --wide_rows: the prefill programs' graphs grow with it): the serve's "step graphs: card
 * free MiB" line measured 232-250 MiB a card at 1024 rows (TP4_EXL3 8 x 64K and 4 x 1M, both maps, 1-2 Dec 2026;
 * TP4_FITQ2 32 x 64K, 27 Dec 2026) and 482-484 MiB at 2048 (A4NX 4 x 1M, 2 Dec 2026), so 256 KiB a row, rounded up.
 * The tail programs of 320 and 448 rows (--prefill_tail_rows above DS41F_TAIL_PROGRAM_ROWS) take 60 MiB more (TP4_FITQ2
 * 4 x 1M at 2048 rows: 380-384 MiB without them, 440-444 with, 27 Dec 2026): 2048 rows' share holds them, 1024 rows'
 * does not, so up to those rows 64 MiB are kept for them */
#define DS41F_TP_BATCH_GRAPH_BYTES_PER_ROW (256ull << 10u)
#define DS41F_TP_BATCH_LONG_TAIL_MOST_ROWS 1024u
#define DS41F_TP_BATCH_LONG_TAIL_GRAPH_BYTES (64ull << 20u)
static inline uint64_t ds41f_tp_batch_graph_bytes(uint64_t row_capacity,
						  uint32_t tail_rows)
{
	/* The 4,096-row front adds only one WIDE graph above the 2,048 ladder.
	 * TP4_FITQ2 at 1M on 29 Dec took 432-434 MiB at 2,048 and 464-468
	 * at 4,096. Keep the 512 MiB allowance and check actual free memory
	 * after graph preparation in front_room. */
	const uint64_t graph_rows =
		row_capacity == (uint64_t)DS41F_TP_LARGE_ROWS ?
			(uint64_t)DS41F_TP_SPLIT_MOST_ROWS :
			row_capacity;
	return graph_rows * DS41F_TP_BATCH_GRAPH_BYTES_PER_ROW +
	       (tail_rows > DS41F_TAIL_PROGRAM_ROWS &&
				row_capacity <=
					DS41F_TP_BATCH_LONG_TAIL_MOST_ROWS ?
			DS41F_TP_BATCH_LONG_TAIL_GRAPH_BYTES :
			0u);
}
/* A thin fit's step graphs on a card (--step_graphs=1; ds41f_tp_model.c), elastic (--session_pool=elastic: the pool's
 * budget is what the graphs leave) or static (else the last graphs find no room and run eager), so the fit keeps them.
 * They grow with the rows, a little with the sessions, and grew with the context while a span's scores had 32 MiB of
 * their own, which held fewer rows and so took more scan launches (to v0.0.18; now ds41f_index_span_rows of the core's
 * scratch), not with the experts' rotation 3 (the same launches). The most a TP4_FITQ thin serve's "step graphs: card
 * free MiB" line took on a card (13-20 Dec 2026), and the bytes kept for it:
 *   512 rows: 130 MiB at 256K of context, 152 at 1M                               320 KiB a row, 160 MiB
 *   1,024 rows: 268 at 128K                                                       320 KiB a row, 320 MiB
 *   1,024 rows above 256K, at 1M: 314 (2 sessions, rotation 0), 310 (2,
 *     rotation 3), 340 (4 and 11, rotation 2)                                     360 KiB a row, 360 MiB
 *   2,048 rows: 804 at 256K (5 sessions)                                          404 KiB a row, 808 MiB
 *   2,048 rows above 256K: 940 at 1M (4 sessions); 824 to 828 at 512K (3
 *     sessions, K3, card 0 full at 560)                                           472 KiB a row, 944 MiB
 *     (--exl3_expert_rotation=2 up to 992, 22 Dec 2026: a static fit's floor holds the rest)
 *   --rows' second count, a THIN program more: 6 to 12 (32K to 1M, 1,024 and
 *     2,048 rows, both maps, 22 Dec 2026)                                         16 MiB
 * TP4_EXL3 thin takes the same: 1214's 2.9 bpw map at 1M (23 Dec 2026) 942 at 2,048 rows and 310 at 1,024 with a
 * span's scores apart, 798 at 2,048 rows with them in the core's scratch, 4 to 12 for --rows' second count */
#define DS41F_TP_THIN_GRAPH_FEW_ROWS 512u
#define DS41F_TP_THIN_GRAPH_SOME_ROWS 1024u
#define DS41F_TP_THIN_GRAPH_SHORT_CONTEXT 262144u
#define DS41F_TP_THIN_GRAPH_ROW_BYTES (320ull << 10u)
#define DS41F_TP_THIN_GRAPH_SOME_LONG_ROW_BYTES (360ull << 10u)
#define DS41F_TP_THIN_GRAPH_WIDE_ROW_BYTES (404ull << 10u)
#define DS41F_TP_THIN_GRAPH_WIDE_LONG_ROW_BYTES (472ull << 10u)
#define DS41F_TP_SECOND_THIN_GRAPH_BYTES (16ull << 20u)
static inline uint64_t ds41f_tp_thin_graph_bytes(uint64_t row_capacity,
						 uint64_t context_tokens,
						 bool second_thin)
{
	const bool is_long = context_tokens > DS41F_TP_THIN_GRAPH_SHORT_CONTEXT;
	return row_capacity *
		       (row_capacity > DS41F_TP_THIN_GRAPH_SOME_ROWS ?
				(is_long ?
					 DS41F_TP_THIN_GRAPH_WIDE_LONG_ROW_BYTES :
					 DS41F_TP_THIN_GRAPH_WIDE_ROW_BYTES) :
			is_long && row_capacity > DS41F_TP_THIN_GRAPH_FEW_ROWS ?
				DS41F_TP_THIN_GRAPH_SOME_LONG_ROW_BYTES :
				DS41F_TP_THIN_GRAPH_ROW_BYTES) +
	       (second_thin ? DS41F_TP_SECOND_THIN_GRAPH_BYTES : 0u);
}

/* A static thin fit's free memory beside its step graphs' room, within the backend's reserve (whose modules took 13
 * MiB of it before the graphs: 2 x 1M, hybrid 1214 map, 20 Dec 2026) */
#define DS41F_TP_STATIC_GRAPH_FLOOR_BYTES (64ull << 20u)
/* What a TP plan keeps of a card's free memory besides the kept-free memory (ds41f_tp_model.c): the backend's reserve
 * and BATCH's step graphs; an elastic fit's thin step graphs beside the reserve (the pool takes the rest); a static
 * fit's (TP4_FITQ's, or one with images) in the reserve with floor_bytes beside them: TP4_FITQ's
 * DS41F_TP_STATIC_GRAPH_FLOOR_BYTES, where the last graphs otherwise found no room and ran eager (3 x 512K on K3:
 * card 0 at 10 MiB, 20 Dec 2026); with images alone none */
static inline uint64_t ds41f_tp_reserved_bytes(uint64_t backend_bytes,
					       uint64_t batch_graph_bytes,
					       uint64_t thin_graph_bytes,
					       uint64_t floor_bytes,
					       bool elastic)
{
	const uint64_t beside = thin_graph_bytes + floor_bytes;
	return batch_graph_bytes != 0u ? backend_bytes + batch_graph_bytes :
	       elastic || thin_graph_bytes == 0u ?
					 backend_bytes + thin_graph_bytes :
	       beside > backend_bytes ? beside :
					backend_bytes;
}

/* Whole source/index groups stay together. The unsharded native tail owns later layers. */
static inline uint32_t ds41f_tp4_attention_owner(uint32_t layer)
{
	return layer < DS41F_TP4_ATTENTION_SECOND_FIRST ? 0u :
	       layer < DS41F_TP4_ATTENTION_THIRD_FIRST	? 1u :
	       layer < DS41F_TP4_ATTENTION_FOURTH_FIRST ? DS41F_TP2_RANKS :
	       layer < DS41F_TP4_ATTENTION_PREFIX_END	? DS41F_TP4_RANKS - 1u :
							  DS41F_TP4_RANKS;
}

struct ds41f_tp2_stage_description {
	struct program_limits limits;
	uint32_t card;
	uint32_t rank;
	uint32_t rank_count;
	uint32_t first_target_layer;
	uint32_t target_layer_count;
	enum exl3_product_order_code exl3_product_order;
	uint32_t batch_grouped_rows; /* with batch_thin_bits: a BATCH step of 9 to this many rows (at most 48) takes
					its trunk products by kernel_trunk_mma's grouped forms (the 1-8-row forms over
					its row groups of 8: the thin bits, one launch, no partials); 0: the _64 form */
	uint32_t batch_tc_paired; /* default 0, with batch_thin_bits: a BATCH step of at least so many rows runs the
				     TC MoE's short forms with their products two slices a warp item
				     (exl3_tc_prepare_paired: the same partials, half the items) */
	uint32_t batch_draft_wide; /* default 0, with batch_draft_rows and draft_layers: 1, a batched draft of several
				      slabs sums and posts each draft layer's two sites once over all its rows (one
				      BF16 ring of up to ring_rows rows: the same element sums, so the same bits) in
				      place of a ring and a post a slab; 2, also each draft layer's products over all
				      its rows as a BATCH program's target layers (the wide forms' thin bits), state
				      writes, cores and routed experts a slab at a time; 3, also its window writes
				      and block core once over all its rows (each verifier's block whole, as the
				      reference's: other drafts where the slab walk cut a block; drafts only). Without
				      draft_layers, 2 and 3 take the result card's own draft layers over all its
				      rows the same way with no TP sum (the shared expert over all rows, its routed
				      experts and thin join a slab at a time: other forms, drafts only); 1 has no
				      sum to share */
	uint32_t core_heads; /* default 0 (the measured rule): the attention core's reference-order blocks of at
				most so many heads (8, 16): more blocks of fewer heads, the same bits
				(ds41f_attention_core_records.h) */
	uint32_t front_branch; /* default 0: 1, a thin step's attention site front as its input front, then its
				  coefficient front as a graph side branch beside the products, core and sum, joined at
				  the site's post (ds41f_site_front_records.h: the same bits); 2, also the FFN site's
				  (input front, the separate router, the coefficient front a side run beside the shared
				  expert's) */
	uint32_t batch_core_once; /* default 0 (ds41f_options.c: 3): 1, a BATCH program of several slabs runs each
				     layer's attention core once over all its rows (the slabs' state writes, queries and
				     scans first): the same bits, a core launch (two in the reference order) a layer
				     instead of one a slab; 2, also its window writes (the prepare's window part) once
				     over the rows, qr the chunk's QUERY_NORM (the prepare's qr bits), the slabs' pool
				     writes alone; 3, pools over the step, slot retention in a separate
				     following launch */
	uint32_t batch_row_sets; /* default 0, with batch_thin_bits: a BATCH step of more than batch_grouped_rows rows
				    (to 64) takes its trunk products by the 1-8-row form (8) or the grouped forms of 2
				    or 3 row groups (16, 24) over sets of so many rows (gridDim.y): the thin bits, no
				    partials or reduce; 0: the _64 form at the thin split */
	uint32_t gather_balance; /* default 0, split_overlap's pipeline: a half's index scans and router scores
				    gathered from the ranks of the narrower expert slice alone (the 512-column ones,
				    which wait for the 640-column ones at every exchange), in equal parts; each row's by
				    the same launches: the same bits. V41_DATA_GATHER_BALANCE_*: every program's,
				    or the wide programs' alone; _WEIGHTED: every rank a part, a wider (640-column) rank
				    DS41F_GATHER_WIDE_SIXTEENTHS of the units (ri03k: its MoE ~18 ms a 2,048-row
				    step over a narrower one's), the narrower ranks the rest (whole 8-row groups) */
	uint32_t dense_skinny_bf16; /* default 0 (the wide form's 1), class 80: the BF16 skinny dense products (index
				       weights, keys: at most 1,024 outputs) above 48 rows at this many outputs a block
				       (dense_linear.h's skinny form; each (output, row)'s chain the same: the same
				       bits) */
	uint32_t dense_skinny_f32; /* default 0 (dense_linear.c's 4), class 80: the float32-weight skinny products (the
				      routers, a pooled source's compressor) above 48 rows at this many outputs a
				      block */
	uint32_t dense_staged; /* 0, or (--dense_staged) 8/16/32/64: the wide dense products of at most
				  5,120 inputs (no row scale) by the staged form, the group's rows read once
				  for up to that many outputs (dense_linear_records.h: each (output, row)'s
				  chain the same: the same bits) */
	uint32_t graph_parts; /* a card's step graph behind the cone in this many parts (1: one;
				 ds41f_tp_program_walk.c) */
	uint32_t graph_branches; /* exl3_tc_moe: 1 (ds41f_options.c's default) a thin layer's shared expert a branch of
				    the step graph beside its routed experts, the ring their join (backend_seam.h's
				    LAUNCH_*; same launches); 2 a BATCH step's too; 0 one chain */
	uint32_t exl3_tc_product_blocks; /* decode TC product grid: 0 keeps the measured geometry */
	uint32_t exl3_expert_rotation; /* default 0, with exl3_tc_moe: each target layer's rank holds an expert's chunk
					  by ds41f_exl3_tc_expert_chunk (1 four-way, 2 three-way, 3 three-way by
					  layer; the moe geometry) */
	uint32_t wide_exchange; /* the BF16 recipe's ordered push of a piece of more than 8 rows by tp_exchange.h's wide
				   form (DS41F_TP_EXCHANGE_PUSH: four launches, the payload and sums by many CTAs;
				   _OWNER_SUMS: each rank sums its shard, half the bytes; _OWNER_RINGS: also the FFN
				   site's slab rings in one exchange a piece; all the same bits); 0: one CTA */
	uint32_t split_overlap; /* default 0, the BF16 recipe's EXL3 tensor layers in chunked steps: from wo_a on, the
			       layer in two halves of the chunk's rows (each through a half view, model_program.h), each
			       half's attention and FFN sums a graph side run beside the other half's products (Morrow's
			       PREFILL_REDUCE_OVERLAP); every row's operations unchanged, the same bits */
	/* 0, or (--prefill_tail_rows) a full program of more than 64 rows and at most these takes each 64-row group of
	 * its rows in the 64-row chunk's forms: the decode TC MoE over its rows, trunk_mma's _64 form a group (each row
	 * the bits of the exact plan's 64-row tail chunks: every other launch is the same at any row count above 8) */
	uint32_t tail_rows;
	/* 0, or (--prefill_dead_halves, program_records.h's program_full_cone_behind) the least rows between a
	 * full program's last row and its prompt's cone end's last row where the program has
	 * STEP_FULL_GRANULE_ROWS rows or more: a split decoder layer leaves the sums and gathers of a half
	 * whose last row's cone count (ds41f_geometry.h's DS41F_CONE_LAYERS at that bound) reads none of the
	 * layer's outputs of its rows */
	uint32_t full_cone_behind;
	uint32_t full_split_overlap; /* with split_overlap: the full programs' mode (1 to 6), 0 split_overlap's;
				      the full steps' sums are the worse covered (rc04: a 2,048-row FULL step 27%
				      idle on them) and may take another mode than the wide ones: the same bits */
	uint32_t split_least_rows; /* with split_overlap: a chunk of fewer rows runs whole (0: every chunk of halves of
				      more than 64 rows splits); a half decodes every routed expert's weights again,
				      which costs a small chunk more than the overlap saves; the same bits either way */
	uint32_t wire_format; /* ordered_push_records.h: FP32 or BF16; local input/output and sums stay FP32 */
	bool include_embedding;
	bool embedding_in_host; /* include_embedding's rows are read in host memory, behind an address word of the
				   arena (ds41f_tp_model.h): no weight of it on the card */
	bool include_head_and_draft;
	bool exact_output_shards, original_code_wire;
	bool original_wide_experts; /* default off, original exact quad prefix: one expert call over the chunk;
				    * gathered pairs/sums span row_capacity, banks remain eight rows */
	bool original_batch; /* default off, exact original quad plus native PRO; legacy per-verifier draft walks */
	bool exl3_all_targets; /* cold full40 quad only; all target experts EXL3, draft remains native/unsharded */
	bool attention_owner; /* default off: exact quad's persistent state and attention execute on one owner */
	/* default off, exl3_all_targets only (tp4_v3_b): the target head cut by outputs, rank r's rows
	   [r V/4, (r+1) V/4) of the vocabulary V, each rank's own final norm, head cut and sampler_shard
	   (sampler_shard_records.h); ranks 1-3 then hold the norm, their rows of the head and the result arrays, every
	   rank the sampler's exchange area, peer table and settings word; rank 0 the whole head unless draft_shards. */
	bool head_shards;
	/* default off, exact exl3_all_targets only (tp4_v3_b's exact dense, attention part): wq_b by heads, wo_a
	   by groups, wo_b by output channels as output-axis shards of the full matrices (every output its full-K
	   chain); each rank runs its 16 heads' attention, its two groups of wo_a into its slot, a lossless gather of
	   the groups, its 1280 outputs of wo_b over the full groups into its slot, a lossless gather of the sublayer
	   output */
	bool exact_dense;
	/* default off, with head_shards: the draft's head, Markov bias and sampler cut the same way; rank 0 shares its
	   draft rows, step area and views (ds41f_draft_share_records.h); ranks 1-3 then hold the Markov tables too */
	bool draft_shards;
	/* default off, the BF16 recipe with draft_shards and replicated embedding: the draft's three layers
	   tensor-parallel as the target's (GNmac's DSpark: wq_b / wo_a by heads, wo_b by inputs, the shared and routed
	   experts by inner rows, their sums by the BF16 ring), each rank its draft context, its draft rows and its cut;
	   the draft tail then holds one segment a rank; BATCH (with batch_draft_rows and batch_wide_head): each rank
	   the batched draft of every verifier, its slabs' sums by the ring, its own round table and batched draft
	   area */
	bool draft_layers;
	/* default off, exl3_all_targets with replicated embedding, no batch: images (ds41f_tp_vision.h); the encoder's
	   rank holds the tower too */
	bool images;
	bool image_encoder;
	/* a decode lane's stage (ds41f_tp2_stage_lane_create): its sites share one channel as a wide stage's do */
	bool lane;
	bool batch; /* default off, exl3_all_targets or original_batch: BATCH programs and slab result areas */
	/* with batch: the most rows a BATCH program of this start runs, its verifiers' drafts together too: the ring
	 * banks' and the wide head's logits rows (0: PROGRAM_BATCH_MOST_ROWS) */
	uint32_t batch_most_rows;
	bool batch_draft_rows; /* default off, with batch (draft shards: and batch_wide_head): the verifiers'
				  drafts as one draft of their rows in slabs (one weight pass a slab), not a walk a
				  verifier; with draft_shards and no draft_layers the result card shares the rows
				  (ds41f_draft_share_records.h's batch_rows) and every rank verifies and cuts
				  them itself */
	bool batch_context_slabs; /* default off, with batch: a BATCH step's draft context (main_proj, main_norm, the
				     wkv products) a slab of 8 rows at a time, by the thin steps' forms, not one piece
				     of its rows */
	bool batch_thin_bits; /* with batch: a BATCH program's target rows the thin steps' bits: trunk_mma's _64
				 form at the 1-8-row form's splits, the head of 9-64 rows at the 8-row form's split
				 (head_mma_64_s4) and the TC MoE's short forms at every row count
				 (exl3_tc_prepare_short) */
	bool ring_column_owners; /* default off, the BF16 recipe: every BF16 ring sum with column owners
				    (EXACT_RING_BF16_SUM_COLUMNS: owner o the o-th quarter of each row, so a
				    row's order of additions is the same at any row index and row count); other bits
				    than the default's row-quarter owners */
	bool ring_live_rows; /* default off, with ring_column_owners: a BATCH program's BF16 sums over all its rows
				carry the step's live rows alone (exact_ring.h's live_step), where one user drafts
				(one verifier); same bits: the rows behind, which nothing reads, then differ between
				the ranks */
	bool batch_draft_slots_head; /* default off, with batch_wide_head: a BATCH program of one verifier runs its
					draft head over the 8 slots of each position (positions x 8 rows), as before;
					off: over its own rows (8-row form), each position's logits to its slot 0 */
	bool draft_bf16_rows; /* default off: the draft layers' wq_a, wkv, wq_b and wo_b take their BF16 rows (the
				 hidden, qr and wo_a's groups) by the target's form of BF16 rows and E4M3 weights
				 (exl3_trunk_bfloat16) in place of the rows quantized to E4M3: the drafts' numerics
				 alone (the target's tokens and logits are not the draft's) */
	bool draft_bf16_operands; /* default off, class 80: every quantization of the draft's (context, layers, experts)
				     writes its rows' own BF16 values as the carried operands (activation_carry:
				     exact), in place of their E4M3 values, the draft's thin site fronts' rows carried
				     again behind them: its quantized products read unrounded rows (GNmac's W8A16 /
				     W4A16 class); the drafts' numerics alone */
	bool batch_wide_head; /* default off, with batch: a BATCH step's head (or head cut) one launch of the wide
				 dense_stream form over all its rows (dense_stream_records.h), then the slab samplers */
	bool exl3_fast_products; /* EXL3 tensor layers: kernel_exl3_wide's w_* transforms and _t8_g1 (thin) / _t4_g4p
				    (wide) products, exl3_v3_b's, identical words; false: the retained chain */
	bool head_mma; /* default off, the BF16 recipe: the head products (target, draft, BATCH wide) by
			  kernel_head_mma */
	bool trunk_mma; /* default off, the BF16 recipe: BF16-row trunk products of 1-8 rows by kernel_trunk_mma */
	bool trunk_mma_fused; /* default off, with trunk_mma: the _64 form adds its own splits (the same bits,
				 slower) */
	bool trunk_mma_thin_splits; /* default off, with trunk_mma: the _64 form splits the input groups as the 1-8-row
				       form of its shape does (where its partials fit): each row the thin steps' bits */
	bool router_mma; /* default off, the BF16 recipe, batch: a BATCH step's router by split-K tensor-core MMAs
			    (dense_linear_records.h's router_mma_arguments): its partials area */
	bool router_mma_wide; /* default off, with router_mma: a wide (prefill) step's router of more than 64 rows too
				 (64-row blocks, kernel_head_mma.cu's router_mma_wide_entry; another order than the
				 dense product: GNmac's router class); the partials of a wide launch's rows */
	bool pool_chunk; /* default off, chunk_core: a chunk's (half's) pool entries and index keys (the compressor, wk,
			    the keys) in one launch a piece of at most 1,024 rows behind its window writes, ahead of its
			    slabs' scans, not a slab at a time: a row sees no entry of a later row (ds41f_geometry.h),
			    the compressor takes a row's partner from the row before it in the launch: the same bits */
	bool pool_gather; /* default off, split_overlap's pipeline: a pooled source layer's compressor products (wkv,
			     wgate) of a half's rows a quarter a rank (gather_balance's share), gathered by copy
			     engines (each row's by the product every rank runs: the same bits), not every row on every
			     rank */
	/* default off, exl3_tc_moe: the prefill TC MoE's GEMM launches take ds41f_exl3_tcp.cu's _b2 forms (two blocks
	 * a multiprocessor, 128 registers, the k16 steps not unrolled): every output's MMA and add order the same, the
	 * same bits */
	bool tcp_two_blocks;
	/* --fitq_prefill_row_sums (default on), exl3_tc_moe on a FITQ layer: its prefill calls' operand launches sum
	 * each operand row once and its GEMMs read the residual (exl3_tcp_record.operand_residuals: the _rs forms), not
	 * every column block summing the row; the same bits */
	bool tcp_row_sums;
	/* --fitq_prefill_form, exl3_tc_moe on a FITQ layer whose decode takes the lane stream with shared operand rows:
	 * its prefill calls' operands and products (exl3_tc_records.h enum exl3_tc_form; FP16 0, the default; I8X2 1,
	 * other bits) */
	uint32_t tcp_form;
	/* --exl3_prefill_form, exl3_tc_moe on a mul1 layer: the same for its prefill calls (FP16 0, the default;
	 * I8X2 1, other bits), the layer's experts one width a rank */
	uint32_t exl3_tcp_form;
	/* --exl3_tc_form, exl3_tc_moe on an A4NX or FITQ map: the decode TC MoE's B operand (exl3_tc_records.h enum
	 * exl3_tc_form; FP16 0, the default; an INT8 form is lossy, its products not paired) */
	uint32_t tc_form;
	/* --fitq_decode_k_order, tc_form I8X2 on a FITQ layer: its decode products' k order (exl3_tc_records.h enum
	 * exl3_tc_k_order; lane tiles 2, the default; the natural order 1 and the fragment order 0 the same bits) */
	uint32_t fitq_k_order;
	/* --fitq_decode_two_blocks (default on), fitq_k_order the lane stream: its decode products at two blocks a
	 * multiprocessor (exl3_tc_entries.two_blocks, _i8x2r_b2: the passes rolled, 128 registers); the same bits */
	bool fitq_two_blocks;
	/* --fitq_decode_pointer_passes (default on), fitq_two_blocks: the products' passes at running pointers
	 * (exl3_tc_entries.pointer_passes, _i8x2r_b2p); the same bits */
	bool fitq_pointer_passes;
	/* --fitq_decode_lean_items (default on), fitq_pointer_passes: the pointer passes' items with a hi lane and its
	 * lo partner each finishing half the outputs (EXL3_TC_LEAN_ITEMS, _i8x2r_b2pl); the same bits */
	bool fitq_lean_items;
	/* --fitq_decode_activate_ahead (default on), fitq_k_order lane tiles or the lane stream: a call of at most 74
	 * pairs its short decode activations ahead, each warp its own pair lookup and every slice's partials in flight
	 * at once (exl3_tc_entries.activate_ahead, _i8x2l_a); the same bits */
	bool fitq_activate_ahead;
	/* --fitq_decode_integer_sums (default off), fitq_lean_items on a layer of shared operand rows: the short forms'
	 * gate/up sums as exact integers, finished once in FP64 (1: EXL3_TC_LEAN_INTEGER_SUMS, _sx/_x/_ax); 2 also the
	 * down's (EXL3_TC_LEAN_INTEGER_DOWN); 3 and 4 those with the row table (EXL3_TC_LEAN_P2_TABLE2 and
	 * _TABLE2_INTEGER_DOWN: the bits of 1 and 2); 5 3 with the TensorFold port's down slice sum rounded once to
	 * FP32 at every row (EXL3_TC_LEAN_PORT_BANDS: 7's bits, not 3's; batch-invariant); 6 to 8 3 with one port node
	 * at every row (the quality bound of its row bands: EXL3_TC_LEAN_PORT_ACTIVATION, _PORT_DOWN_FLOAT,
	 * _PORT_DOWN_BF16); not the same bits as 0 */
	uint32_t fitq_integer_sums;
	/* --fitq_decode_down_stash (default on), fitq_integer_sums 3 (EXL3_TC_LEAN_P2_TABLE2): the short lean down's
	 * partials staged and stored in whole 16-byte stores from 8 rows on (_ds); off
	 * EXL3_TC_LEAN_P2_TABLE2_PLAIN_STORES, each lane's own stores; the same bits */
	bool fitq_down_stash;
	/* --fitq_decode_half_activation (default on), fitq_integer_sums 3 (EXL3_TC_LEAN_P2_TABLE2) with lane tiles or
	 * the lane stream: the short lane activations of plain and quad sums up to 4 rows two warps an H128 block
	 * (_xph / _xqh / _axph / _axqh); off EXL3_TC_LEAN_P2_TABLE2_ONE_WARP, one warp a block; the same bits */
	bool fitq_half_activation;
	/* --exl3_tc_group_combine (default on), exl3_tc_moe: the decode combine in lane groups, EXL3_TC_COMBINE_TASKS
	 * (row, H128 block) tasks a block (exl3_tc_entries.warp_combine 0) in calls of 8 rows or more (fewer: _w);
	 * off a warp a route, a task a block (the _w entries) at every row; the same bits */
	bool exl3_group_combine;
	/* --a4nx_decode_pointer_steps (default on), tc_form I8X2 on an A4NX layer: the decode products' ring steps two
	 * a turn at running pointers (exl3_tc_entries.pointer_passes, _i8x2p); the same bits */
	bool a4nx_pointer_steps;
	/* --fitq_shared_operand_rows (default EXL3_TC_SHARED_ROWS_SPREAD), tc_form I8X2 at a lane k order on a FITQ
	 * layer: the load compares the layer's routed gate and up suh (ds41f_plan.exl3_shared_suh) and, where all
	 * match, its decode calls take one gate/up operand row a row (exl3_tc_entries.shared_gate_up_rows, the value: 2
	 * each row over EXL3_TC_SPREAD_PARTS CTAs in calls of at most EXL3_TC_SPREAD_MOST_ROWS rows) and so do its
	 * prefill calls (exl3_tcp_record.shared_gate_up_rows, 1 or 2 alike), elsewhere one a (pair, projection); the
	 * same bits */
	uint32_t fitq_shared_rows;
	/* --fitq_layer_input_scales with exl3_tc_moe on the BF16 recipe: the FITQ layers of one suh, stored once a
	 * layer on each card (ds41f_tp_layer_scales.h); NULL: every matrix its own */
	const struct ds41f_tp_layer_scales *layer_scales;
	bool router_first_whole; /* default off, split_overlap's pipeline: the first half's router scores over its
				    rows on every rank (router_scores), not a quarter each gathered: its gather's copies
				    would share the copy engines with the second half's attention sums beside it; each
				    row's by the same product: the same bits */
	uint32_t router_gather_rows; /* --tp_router_gather_rows (0: DS41F_ROUTER_GATHER_ROWS_DEFAULT): a half of at
				       least so many rows scores its router a quarter of its rows a rank and gathers
				       them (router_gather); each row's by the same product: the same bits */
	bool index_span; /* default off, a wide program of pool_chunk: a chunk's (half's) index scans and selections
			    over up to DS41F_SPAN_ROWS rows a launch (a view's rows from a row on,
			    ds41f_index_scan.h), not a slab at a time, each row's selection by the kernels a slab's
			    takes (split_rows): the same bits; a span's scores in the attention core's scratch (none for
			    fewer than two slabs: off) */
	bool core_compact_halves; /* default off, split_overlap's halves: a half's core writes the rank's heads into
				     the compact rows wo_a reads (ds41f_attention_core.h output_compact), not the full
				     rows and a tp2_join copy; the halves' attention runs in order on the chain
				     (split_layer), the core's values the same bits */
	bool queries_piece; /* default off, a wide program: the queries (attention_queries_entry) over each piece
			       with wq_b, from its compact heads in place, not over each span of 8 slabs from the heads
			       copied into the full rows; each row's by the same elementwise launch: the same bits */
	bool ordered_wide; /* EXL3 attention trunk products of more than 8 rows by the ordered wide form (same bits) */
	bool piece_rings; /* steps of more than 8 rows: BF16 rings over pieces of 64 rows, not slabs (same bits) */
	bool trunk_shape_slices; /* thin trunk products at the slice count measured for their shard shape
				    (ds41f_program_launches.c tp_shape_slices; ordered chains: the same bits) */
	bool decode_round_once; /* target THIN/BATCH sums by BF16 owner exchange, FP32 adds and one BF16 rounding */
	bool exl3_tc_moe; /* default off, the BF16 recipe's EXL3 tensor layers: GNmac's tensor-core routed experts
			     (exl3_tc.h), their workspace exl3_tc_workspace */
	bool exl3_wide_entry; /* default off, EXL3 tensor layers in chunked steps: the fronts and router scores a piece,
				 ONE wide select and EXL3 expert call over the chunk (the grouped _t4_g4p products with
				 exl3_fast_products; the exact recipe's gathers a slab at a time), then each slab's
				 shared expert, ring sum (or gathered sums) and post as a thin step's */
	bool bf16_slab_rings; /* default off, the BF16 recipe's tensor layers in chunked steps: the attention's sum of a
				 piece of more than 8 rows a slab at a time by the BF16 ring (the thin steps' sums,
				 about a fifth of the bytes) instead of one FP32 ordered push over the piece (another
				 rounding) */
	/* default off (ds41f_options.c --tp_launch_trims=1), the BF16 recipe, every trim the same bits: a BF16 ring sum
	 * of at most ring_rows rows reads its values and writes the sum over them (the ring reads a pack's every owner
	 * before it writes it): the attention site's values as they are (a bfloat16 rounded again is itself), a TC-MoE
	 * FFN site's whose shared expert is a graph branch after the combine added the routed sums to the shared rows
	 * (exl3_tc_records.h shared_sum, tp2_join's arithmetic); and an EXL3 layer's wo_b, which reads the groups' BF16
	 * rows, has no quantization of them before it; on: those copies, joins and quantizations (before 3 November) */
	bool launches_untrimmed;
	/* with tail_rows (--prefill_tail_overlay, default on): a tail program's decode TC MoE call takes its workspace
	 * from the start of exl3_tc_workspace (then of 64 rows) over the prefill form's exl3_tcp_workspace behind it,
	 * grown where the call needs more: one card stream runs one program at a time, a tail program makes no prefill
	 * form call and a 64-row one no tail call (the same launches, the same bits); off: exl3_tc_workspace of
	 * tail_rows */
	bool tail_overlay;
	/* --tp_compact_scratch (default on TP4_FITQ), a stage of more than 8 rows: scratch no two launches need at once
	 * shares its bytes, the same launches and the same bits. The prefill form's workspace and a tail program's lie
	 * over the attention core's arrays (heads, queries, output and scores: a card's attention and its routed
	 * experts follow each other on its one chain; split_overlap's side runs are the sublayer sums, which read
	 * neither), and a shared channel's region has one slot for both parities and, for the BF16 wire, BF16 inboxes
	 * (ordered_push.h). Off: each its own, the regions two slots of FP32 inboxes */
	bool compact_scratch;
	/* --tp_exchange_priority: the copy-engine sums' and gathers' kernels (READY, SUM, DONE) ahead of the card's
	 * other ready launches (kernel_launch's priority): the sum on a side run else waits until the main run's
	 * kernel has handed out its last block, and the second copies with it. The same launches and bits */
	uint32_t exchange_priority;
	/* --tp_index_share, four ranks (default on TP4_FITQ): a thin step's scans of the layers that score every
	 * entry (2, 8, 14, 20) and their selections two rows a rank, the selections (and layer 20's candidates)
	 * gathered by the lossless ring: the same bits. DS41F_INDEX_SHARE_BATCH: each 8-row slab of a BATCH step
	 * the same way, one slab after the other through the same banks. DS41F_INDEX_SHARE_MANY: of the BATCH programs
	 * only those of 8 rows for four drafting sessions or more, whose rows are of several sessions and so read
	 * their key tiles apart. DS41F_INDEX_SHARE_VERIFIERS applies that verifier threshold to every BATCH
	 * width. 0: every rank scans every row */
	uint32_t index_share;
	/* --tp_engram_split, four ranks of the BF16 recipe: engram.wkv's 25,600 outputs are a key for each stream and
	 * the value; a rank holds and computes its own stream's key and the value (two fifths), forms that stream's
	 * gate, and takes the others' from a lossless ring (a float a row) before it adds: the same bits, two rings a
	 * step more, 90 MiB of weights a layer less */
	bool engram_split;
	/* --tp_index_key_shares, four ranks of the BF16 recipe: a rank holds every fourth key tile of the layers of
	 * DS41F_KEY_SHARE_LAYERS (ds41f_index_share_records.h), scans every row over them and takes the other ranks'
	 * picks, in a chunk's halves by the copy engines and elsewhere by a lossless ring eight rows at a time, to
	 * merge them into the selection: the same bits, 288 MiB less a session of 1M tokens and card */
	bool index_key_shares;
	/* with tail_rows (--prefill_tail_sets): a tail program's trunk products take one _64-form launch over all its
	 * 64-row groups (row sets: kernel_trunk_mma.cu; each group a one-group launch's bits) and one reduce over all
	 * its rows, their partials in trunk_mma_set_partials; off: a launch (and a reduce) a group */
	bool tail_sets;
	/* with tail_rows (--prefill_thin_tail): a full program of 9 to 63 rows (no ladder or tail program has such
	 * rows: cli_engine_start.c) takes the rows the exact plan's tail leaves short of a 64-row chunk but its row of
	 * logits, each row in a thin step's forms as a BATCH program's (batch_thin_bits: trunk_mma's thin splits or
	 * grouped forms, the TC MoE's short forms, the shared expert's _64 form from the BF16 rows): one step for what
	 * took one a 8 rows */
	bool thin_tail;
	/* with full_cone_behind: each sum of a split decoder layer's half copies only its rows from the first one whose
	 * output there the cone may read (the owner sums' quarters and the owner rings' slabs: the dead rows lead each
	 * segment); the sums of the rows before it, never read, keep stale rows */
	bool dead_rows_trimmed;
	bool chunk_core; /* default on (ds41f_options.c), chunked steps: every slab's state writes and index scan in
			    slab
			    order, then the attention core in one launch over the chunk's rows (8-row launches' blocks,
			    a row each) in place of a core a slab: the window (128) and the chunk (at most 1,024) fit
			    the ring (4,096), so no later slab overwrites what an earlier row reads; the same bits */
	bool head_stream; /* default off, exl3_all_targets only: the head products (whole, cut, draft) by dense_stream's
			     kernel (dense_stream_records.h; the dense product's bits) */
};

/* One conservative original BATCH recipe. Both stage creation and program validation use this cold
 * contract; mutating a prepared stage cannot admit an EXL3 draft, a different tail or wider gathers. */
static inline bool ds41f_original_batch_stage_is_valid(
	const struct ds41f_tp2_stage_description *description)
{
	const struct program_limits *const limits = &description->limits;
	const bool tail = description->card == DS41F_TP4_RANKS;
	return description->original_batch && description->batch &&
	       description->card <= DS41F_TP4_RANKS &&
	       description->exact_output_shards &&
	       !description->original_code_wire &&
	       description->wire_format == 0 &&
	       !description->original_wide_experts &&
	       !description->exl3_all_targets &&
	       !description->attention_owner && !description->head_shards &&
	       !description->draft_shards && !description->draft_layers &&
	       !description->exact_dense && !description->batch_wide_head &&
	       !description->batch_draft_rows &&
	       description->batch_context_slabs &&
	       description->batch_core_once == 0 &&
	       description->split_overlap == 0 &&
	       description->full_split_overlap == 0 &&
	       !description->exl3_wide_entry && !description->exl3_tc_moe &&
	       !description->head_mma && !description->trunk_mma &&
	       !description->router_mma && !description->head_stream &&
	       !description->draft_bf16_rows &&
	       !description->draft_bf16_operands &&
	       limits->state_width == STATE_WIDTH_16 &&
	       limits->session_capacity == DS41F_ORIGINAL_BATCH_SESSIONS &&
	       limits->row_capacity >= STEP_WIDE_LEAST_ROWS &&
	       limits->row_capacity <= LINEAR_WIDE_MOST_ROWS &&
	       limits->linear_profile == LINEAR_PROFILE_PRECISION &&
	       limits->linear_order == LINEAR_ORDER_REFERENCE &&
	       limits->cmp_order == CMP_ORDER_REFERENCE &&
	       (tail ? description->rank == 0 &&
				description->rank_count == 1u &&
				description->first_target_layer ==
					DS41F_TP4_ATTENTION_PREFIX_END &&
				description->target_layer_count ==
					DS41F_LAYERS -
						DS41F_TP4_ATTENTION_PREFIX_END &&
				description->include_head_and_draft &&
				!description->include_embedding &&
				limits->draft_positions == DS41F_DRAFT_BLOCK :
		       description->rank == description->card &&
				description->rank_count == DS41F_TP4_RANKS &&
				description->first_target_layer == 0 &&
				description->target_layer_count ==
					DS41F_TP4_ATTENTION_PREFIX_END &&
				!description->include_head_and_draft &&
				description->include_embedding ==
					(description->card == 0) &&
				limits->draft_positions == 0);
}

struct ds41f_tp2_stage_channel {
	struct ordered_push_description collective;
	uint32_t layer;
	uint32_t site;
	/* the ring banks, one a row count r (1 .. ring_rows): ring_bank_bytes + r ring_row_bytes each, back to back
	 * (ds41f_ring_bank_start; ring_row_bytes 0: every bank ring_bank_bytes) */
	uint64_t ring_offset, ring_bank_bytes, ring_row_bytes;
	uint64_t dense_ring_offset, dense_ring_bank_bytes; /* exact_dense: the site's own banks of the dense gathers */
};

/* Where a channel's ring bank of `rows` rows (1 .. ring_rows) starts past its ring_offset; rows = ring_rows + 1: the
 * banks' bytes. The banks before it hold 1 .. rows - 1 rows: (rows - 1) rows / DS41F_RING_BANK_HALVING in all. */
#define DS41F_RING_BANK_HALVING 2u
static inline uint64_t ds41f_ring_bank_start(uint64_t bank_bytes,
					   uint64_t row_bytes, uint32_t rows)
{
	return (uint64_t)(rows - 1u) * bank_bytes +
	       row_bytes * (rows - 1u) * rows / DS41F_RING_BANK_HALVING;
}

/* index_share: the lossless ring's bank of rows of row_bytes, DS41F_INDEX_SHARE_ROWS a rank */
static inline uint64_t ds41f_index_share_bank_bytes(uint64_t row_bytes)
{
	return size_round_up(
		exact_ring_bank_bytes(DS41F_INDEX_SHARE_ROWS * row_bytes /
					      EXACT_RING_PACK_BYTES,
				      EXACT_RING_GATHER),
		DS41F_ARRAY_ALIGNMENT_BYTES);
}

/* index_key_shares: a share's picks of rows, and the lossless ring's bank of the shares' of eight */
static inline uint64_t ds41f_key_picks_stride(uint32_t rows)
{
	return size_round_up((uint64_t)rows * DS41F_INDEX_PICKS_ROW_BYTES,
			     DS41F_ARRAY_ALIGNMENT_BYTES);
}
static inline uint64_t ds41f_key_picks_bank_bytes(void)
{
	return size_round_up(
		exact_ring_bank_bytes(
			ds41f_key_picks_stride(LINEAR_MAXIMUM_ROWS) /
				EXACT_RING_PACK_BYTES,
			EXACT_RING_GATHER),
		DS41F_ARRAY_ALIGNMENT_BYTES);
}

/* engram_split: the lossless ring's bank of a form's gates (ds41f_engram_gate_rows), the forms' banks back to back;
 * form DS41F_ENGRAM_GATE_FORMS: the banks' bytes */
static inline uint64_t ds41f_engram_bank_start(uint32_t row_capacity,
					       uint32_t form)
{
	uint64_t start = 0;
	for (uint32_t before = 0; before < form; before++)
		start += size_round_up(
			exact_ring_bank_bytes(
				ds41f_engram_gate_bytes(ds41f_engram_gate_rows(
					row_capacity, before)) /
					DS41F_TP4_RANKS / EXACT_RING_PACK_BYTES,
				EXACT_RING_GATHER),
			DS41F_ARRAY_ALIGNMENT_BYTES);
	return start;
}

struct ds41f_tp2_stage_plan {
	struct ds41f_tp2_stage_description description;
	struct ds41f_plan *model;
	struct tp_load_job *jobs;
	struct ds41f_tp2_stage_channel *channels;
	struct tp_load_plan load;
	struct linear_range compact, exact_hidden, exact_sums;
	struct linear_range
		dense_input; /* exact_dense: the gathers' owner-major slots, [ranks][rows][width] */
	/* index_span: in the attention core's scratch, the scores [index_rows][the card's most entries] and the split
	 * annex of index_rows rows (0: none) */
	struct linear_range index_scores;
	uint32_t index_rows;
	struct linear_range
		index_share_banks; /* index_share: the selections' ring bank, the candidates' (or none) */
	struct linear_range
		engram_banks; /* engram_split: the gates' ring banks (ds41f_engram_bank_start) */
	/* index_key_shares: the cards' picks of the step's rows, share after share ds41f_key_picks_stride apart, and
	 * their ring's bank (or none) */
	struct linear_range key_picks, key_picks_bank;
	/* head_shards: the sampler's exchange area, its peer table (the four ranks' areas), its settings copy
	   (sampler_shard_records.h); the result card the table of the four ranks' copies, for its settings push */
	struct linear_range sampler_exchange, sampler_peers, sampler_settings,
		sampler_settings_peers;
	/* draft_shards: ranks 1-3 a share area then the draft's logits [8][V/4], results [8] and Markov rows [8]; rank
	   0 the table of the ranks' share areas and its ticket counters */
	struct linear_range draft_area, draft_peers, draft_counters;
	struct linear_range
		batch_results; /* batch, on a card that samples: one result area a slab */
	struct linear_range
		batch_logits; /* batch_wide_head, on a card that samples: [64][its outputs] */
	/* batch, the result card: the round table (a round a session slot) and the draft areas of verifiers 1 ..
	   session capacity - 1 (verifier 0 takes the draft arrays), v41_batch_draft_* below */
	struct linear_range batch_rounds, batch_drafts;
	/* batch_draft_rows, the result card (draft_layers or draft_shards: every rank): one draft of every verifier's
	   rows (ds41f_dspark_records.h's BATCHED):
	   slab blocks, views, results, Markov, collapse and logits of DS41F_BATCH_DRAFT_ROWS rows, v41_batch_rows_* */
	struct linear_range batch_rows;
	struct linear_range
		exl3_tc_workspace; /* exl3_tc_moe: the tensor-core MoE workspace of row_capacity rows */
	struct linear_range
		exl3_tcp_workspace; /* exl3_tc_moe: the prefill form's, chunks of 65-2,048 rows */
	struct linear_range
		exl3_tail_workspace; /* tail_rows: a tail program's TC MoE calls' (tail_overlay) */
	/* exl3_tc_moe over a FITQ2 map, in place of those three: the workspace of a call of row_capacity rows
	 * (ds41f_fitq2_workspace_bytes), with compact_scratch over the attention core's arrays, a step's of at most
	 * EXL3_TC_MOST_ROWS rows, the step launch's scratch (ds41f_fitq2_scratch_take) and the shared expert's
	 * counters (ds41f_fitq2_counters_take); zero ranges elsewhere */
	struct linear_range fitq2_workspace, fitq2_step_workspace,
		fitq2_scratch, fitq2_counters;
	/* exl3_tc_moe, a stage of a mixed-width layer (ds41f_exl3_layer_mixed): each expert group's job table and
	 * router picks (moe_groups.h) and the second group's row sums, sized for the stage's largest TC call (the
	 * jobs) and TCP call (the picks and sums); none else */
	struct linear_range exl3_group_jobs[MOE_GROUPS],
		exl3_group_picks[MOE_GROUPS];
	struct linear_range exl3_group_sums;
	/* trunk_mma, steps of more than 8 rows: the _64 form's float32 partials [split][row][output], at most 64 rows
	   of DS41F_TRUNK_MMA_THIN_PARTIAL_VALUES (splits times outputs) */
	struct linear_range trunk_mma_partials;
	struct linear_range
		trunk_mma_set_partials; /* tail_sets: [split][tail_rows][output], at most
							       DS41F_TRUNK_MMA_PARTIAL_VALUES a row */
	struct linear_range
		router_partials; /* router_mma: [splits][64 rows, router_mma_wide 1,024][384] float32 */
	struct exl3_output_shard_plan exl3_shards[DS41F_LAYERS];
	uint64_t tensor_payload_byte_count;
	uint64_t aligned_weight_byte_count;
	uint64_t base_state_byte_count;
	uint64_t communication_byte_count;
	uint64_t draft_embedding_byte_count; /* already included in base_state_byte_count */
	uint64_t external_pool_sources;
	uint64_t external_key_sources;
	uint64_t external_selection_groups;
	uint32_t job_count;
	uint32_t channel_count;
	uint32_t channel_rows;
	uint32_t ring_rows; /* rows one ring gather carries: 8, or a BATCH step's most on the BF16 recipe (one ring a
			       sublayer over all its rows: the same element sums, so the same bits) */
	bool external_draft_embedding;
	bool vision_excluded;
	struct linear_range
		sampler_entry; /* 512-byte optional barrier, appended after every inherited stage area */
	/* head_shards with --sampler_top_k_single: the lists' area, DIAG_SAMPLER_NUCLEUS's counts behind it, and its
	 * peer table (the four ranks' areas), appended after the entry phase (sampler_shard_records.h); else empty */
	struct linear_range sampler_top_k, sampler_top_k_peers;
};

/* A BATCH verifier's draft area (model_program.h's BATCH; positions P): its draft step area, views, results, Markov
 * rows, collapse rows and logits, each from a multiple of 256 bytes. */
#define DS41F_BATCH_DRAFT_ALIGN 256u
static inline uint64_t ds41f_batch_aligned(uint64_t bytes)
{
	return (bytes + DS41F_BATCH_DRAFT_ALIGN - 1u) /
	       DS41F_BATCH_DRAFT_ALIGN * DS41F_BATCH_DRAFT_ALIGN;
}
enum ds41f_batch_draft_part {
	DS41F_BATCH_DRAFT_STEP,
	DS41F_BATCH_DRAFT_VIEWS,
	DS41F_BATCH_DRAFT_RESULTS,
	DS41F_BATCH_DRAFT_MARKOV,
	DS41F_BATCH_DRAFT_COLLAPSE,
	DS41F_BATCH_DRAFT_LOGITS,
	DS41F_BATCH_DRAFT_PARTS
};
static inline uint64_t ds41f_batch_draft_bytes(uint32_t part, uint32_t positions)
{
	static const uint64_t row_bytes[DS41F_BATCH_DRAFT_PARTS] = {
		STEP_ROW_BYTES_VALUE,	 STEP_DRAFT_VIEW_BYTES,
		STEP_DRAFT_RESULT_BYTES, RECORD_HALVES(DS41F_MARKOV_RANK),
		DS41F_HIDDEN_ROW_BYTES,	 DS41F_LOGITS_ROW_BYTES
	};
	return (part == DS41F_BATCH_DRAFT_STEP ? STEP_BLOCK_BYTES_VALUE :
						    0u) +
	       positions * row_bytes[part];
}
static inline uint64_t ds41f_batch_draft_offset(uint32_t part, uint32_t positions)
{
	uint64_t offset = 0;
	for (uint32_t before = 0; before < part; before++)
		offset += ds41f_batch_aligned(
			ds41f_batch_draft_bytes(before, positions));
	return offset;
}

/* The drafts of a pipeline's shared step behind the first, side by side: the second has an area of its own and its rows
 * in the target sampler's weights, every one behind it both of its own. Where verifier's area starts (1: the second);
 * at the number of the step's users, the end of them all. */
#define DS41F_PAIR_WORK_BYTES \
	((uint64_t)(LINEAR_MAXIMUM_ROWS - 1u) * DS41F_LOGITS_ROW_BYTES)
static inline uint64_t ds41f_pair_offset(uint32_t verifier, uint32_t positions)
{
	const uint32_t before = verifier - 1u,
		       with_rows = before != 0 ? before - 1u : 0u;
	return before * ds41f_batch_draft_offset(DS41F_BATCH_DRAFT_PARTS,
						 positions) +
	       with_rows * DS41F_PAIR_WORK_BYTES;
}

/* The most rows of a stage's BATCH programs and of their drafts */
static inline uint32_t
ds41f_tp2_batch_rows(const struct ds41f_tp2_stage_description *description)
{
	return description->batch_most_rows != 0 ?
		       description->batch_most_rows :
		       PROGRAM_BATCH_MOST_ROWS;
}

/* batch_draft_rows: the parts of the area of one draft of every verifier's rows (at most 8 verifiers x 7 positions),
 * then (DS41F_BATCH_ROWS_HIDDEN) the normed rows position-major, 8 slots a position (ds41f_dspark_records.h's
 * BATCHED; its views, result areas and Markov rows fit the parts sized for 56 rows). Logits: 56 rows of the whole
 * vocabulary, or on a rank that cuts it, of its cut, the slots' rows and behind them the verifiers' own. */
#define DS41F_BATCH_DRAFT_ROWS 56u
#define DS41F_BATCH_DRAFT_SLABS \
	(DS41F_BATCH_DRAFT_ROWS / LINEAR_MAXIMUM_ROWS)
#define DS41F_BATCH_ROWS_HIDDEN DS41F_BATCH_DRAFT_PARTS
#define DS41F_BATCH_ROWS_PARTS (DS41F_BATCH_DRAFT_PARTS + 1u)
static inline uint64_t
ds41f_batch_rows_bytes(const struct ds41f_tp2_stage_description *description,
		       uint32_t part)
{
	/* the slots' rows at the most positions: a rank without the draft's layers has none in its limits */
	const uint32_t own = ds41f_tp2_batch_rows(description);
	const uint64_t cut_rows =
		(uint64_t)DS41F_BATCH_DRAFT_ROWS +
		(own < DS41F_BATCH_DRAFT_ROWS ? own : DS41F_BATCH_DRAFT_ROWS);
	if (part == DS41F_BATCH_DRAFT_LOGITS && description->draft_shards)
		return cut_rows *
		       (DS41F_LOGITS_ROW_BYTES / description->rank_count);
	/* the slab blocks, then one block of all the rows (ds41f_dspark_records.h's WIDE_STEP) */
	const uint64_t slab_block = STEP_BLOCK_BYTES_VALUE +
				    LINEAR_MAXIMUM_ROWS * STEP_ROW_BYTES_VALUE;
	const uint64_t all_rows =
		STEP_BLOCK_BYTES_VALUE +
		(uint64_t)DS41F_BATCH_DRAFT_ROWS * STEP_ROW_BYTES_VALUE;
	return part == DS41F_BATCH_DRAFT_STEP ?
		       (uint64_t)DS41F_BATCH_DRAFT_SLABS * slab_block +
			       all_rows :
	       part == DS41F_BATCH_ROWS_HIDDEN ?
		       (uint64_t)DS41F_BATCH_DRAFT_ROWS *
			       DS41F_HIDDEN_ROW_BYTES :
		       ds41f_batch_draft_bytes(part, DS41F_BATCH_DRAFT_ROWS);
}
static inline uint64_t
ds41f_batch_rows_offset(const struct ds41f_tp2_stage_description *description,
			uint32_t part)
{
	uint64_t offset = 0;
	for (uint32_t before = 0; before < part; before++)
		offset += ds41f_batch_aligned(
			ds41f_batch_rows_bytes(description, before));
	return offset;
}

/* A test's check of the mixed-width path, never a knob: every EXL3 layer of one width pair served as two expert
 * groups at that pair, the odd experts the second (the grouped path against the ungrouped one on any map). Off; the
 * host tests set it; a test build of the program sets it with make TEST_DEFINES=-DDS41F_SAME_WIDTH_GROUPS=1. */
extern bool ds41f_tp_same_width_groups;

MUST_CHECK result_status
ds41f_tp2_stage_plan_create(const struct pack_record *pack,
			  const struct ds41f_tp2_stage_description *description,
			  struct ds41f_tp2_stage_plan **plan_out);
void ds41f_tp2_stage_plan_destroy(struct ds41f_tp2_stage_plan *plan);

/* The decode lane (ds41f_plan.h's ds41f_plan_lane_create, on a TP split): thin steps whose arrays, channels, ring
 * banks, sampler areas and workspaces lie apart from the stage's, so that its group exchanges meet while a chunk's do.
 * _room, once behind a stage's creation: the stage's arena grows by the lane's areas, its last. _create: the lane's
 * stage over them, with the stage's weights and session states and whatever the load found of its layers; no jobs. The
 * caller's, for ds41f_tp2_stage_plan_destroy. A BATCH or attention_owner stage has none: UNSUPPORTED. */
MUST_CHECK result_status
ds41f_tp2_stage_lane_room(struct ds41f_tp2_stage_plan *stage);
MUST_CHECK result_status
ds41f_tp2_stage_lane_create(const struct ds41f_tp2_stage_plan *stage,
			    struct ds41f_tp2_stage_plan **lane_out);

#endif
