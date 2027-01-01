/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_plan.h: the plan and card records and their calls.
 */
#ifndef DS41F_PLAN_H
#define DS41F_PLAN_H

#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/options/ds41f_fitq2_fast.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "models/deepseek_v41_flash/head_offload/ds41f_head.h"
#include "common/hooks.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/formats/exl3/exl3_layer_widths.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/backend/backend_seam.h"
#include "common/status.h"
#include "engine/program/program_records.h"
#include "engine/program/arena_cursor.h"
#include "engine/program/arena_range.h"
#include "engine/storage/load/card_state.h"
#include "models/model_program.h"
#include "models/deepseek_v41_flash/vision/ds41f_vision_tower.h"

/* The layer-20 input is prepared over all rows. Its output and later layers
 * use two equal spans covering the cone even with a granule less one pads. */
#define DS41F_UPPER_HALF_ROWS 1344u
#define DS41F_UPPER_ROWS (DS41F_HALF_VIEWS * DS41F_UPPER_HALF_ROWS)

/* Three quarter-width programs leave enough room for both tilings,
 * including the longer inactive suffix. Smaller programs reuse the first. */
static inline uint32_t ds41f_upper_rows(uint32_t rows)
{
	return rows <= STEP_HALF_MOST_ROWS ||
			       rows == PROGRAM_THREE_QUARTER_ROWS ?
		       rows :
		       DS41F_UPPER_ROWS;
}

struct ds41f_packing;

/*
 * DeepSeek-V4.1-Flash behind the model seam: the tensors its programs read, the plan of every card's
 * arena and the frequency words. Private to source/: ds41f_plan.c makes a plan, ds41f_program_walk.c the programs and
 * the model's table of model_program.h, which these functions fill as model_program.h says.
 *
 * Contract:
 *   - Numbers cite the reference as ds41f_geometry.h does; CKPT is the checkpoint's config.json. Each function answers
 *     STATUS_UNSUPPORTED for a pack that names another model.
 *   - Tensors: the table of ds41f_tensors.c, by layer, routed expert and outside the layers. Each must be in the pack
 *     with that element type, shape, weight format and bits, else STATUS_CORRUPT_PACK and one error line
 *     that names it. N-gram tables are read separately, and the draft head only when the limits ask for the draft.
 *     A vision tower is optional: if any tower tensor is present the entire official ViT/projector, all learned
 *     delimiter embeddings and every layer's image router bias must have the pinned types/shapes
 *     (ds41f_vision_tower.h). Tower/projector weights and the embedding lie on card 0, image routing biases on their
 *     layer's card. Its scratch/input/output/session ranges append behind ordinary state; ordinary programs retain all
 *     original records and state metadata. Image programs are prepared separately and selected only for image-bearing
 *     rows.
 *   - A layer runs on the card of its tensors, the embedding on that of embed.weight, the head and the sampler on
 *     that of norm.weight and head.weight (the result card). A routed expert lies whole on its layer's card or whole
 *     in host memory, there its three matrices together as in every other (from the first byte of one to the last
 *     of another, with less than WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES between them). Anything else is
 *     STATUS_UNSUPPORTED with one error line.
 *   - The draft (dspark_v1/DESIGN.md 5.2), with limits.draft_positions from DS41F_DRAFT_BLOCK to
 *     STEP_DRAFT_MOST; 0 plans none, and the
 *     plan is that of a pack without a draft head, byte for byte. Its stages 0 to 2 are walk layers 40 to 42
 *     (DS41F_WALK_LAYERS): a layer's tensors under mtp.<stage>. but those of the compressor, the indexer and the
 *     n-gram rows, its router for DS41F_DRAFT_EXPERTS experts, which each stage has; then the draft's globals.
 *     Every draft tensor, its routed experts included, and layers 37 to 39, whose inputs the draft taps, lie on the
 *     result card, else STATUS_UNSUPPORTED with one error line that names the first apart. That card holds
 *     the draft (holder DS41F_HOLDER_DRAFT): its arrays, a ring, a prompt-checkpoint window and an expert table of each
 *     stage; card->layers keeps the 40 layers, and ds41f_walk_layers adds the stages.
 *   - The state of a card begins behind its weights (loader.h), at state_offset, which like every array lies on a
 *     multiple of DS41F_ARRAY_ALIGNMENT_BYTES (weights that end off one: STATUS_INVALID_ARGUMENT); no
 *     two arrays share a byte. In order: where a layer of the card keeps routed experts in host memory, the slots
 *     of model_program.h's expert pauses (DS41F_EXPERTS_PER_ROW times a slab's rows, each slot_byte_count:
 *     such an expert's bytes, aligned), the expert table of each of its walk layers, the arrays of
 *     DS41F_ARRAYS it holds, with round_slots the draft arrays of a step's second drafting session
 *     (pair_draft_offset), then for each walk layer the selection of an index layer whose group has a layer
 *     on the card, the ring and prompt-checkpoint window of a walk layer on it, the compressor's slots of a 2-to-1
 *     source on it, and of a source the pool if a layer on the card reads it and the key tiles if an index layer on
 *     it scores them. A layer reads
 *     the pool of its source, the latest source at or before it (REF:745-748); the selection of its group, the
 *     latest index layer at or before it (REF:723-726); an index layer scores its source's keys (REF:548-554, no
 *     shared slot). Where a card holds none: PROGRAM_NOWHERE.
 *   - Thin fusions share one front scratch and producer arrivals per layer card. A capacity below the minimum
 *     chunk's appends their bytes after all state; larger capacities reuse the contiguous wide-only routing
 *     arrays from ROUTER_PICKS up to JOBS (exclusive), which thin programs never read. Each thin card visit
 *     clears that scratch before use, so a preceding wide program cannot leave live counters. The fronts and
 *     producers leave their counters zero. Draft stages reuse the same scratch after the target's joins.
 *     Ordinary arrays, session offsets and arena sizes of chunk-capable plans remain unchanged.
 *   - The image of a card, image_byte_count bytes behind its slots, is the expert tables, uint64 [384][gate, up, down]
 *     (arena offsets of w1, w3, w2; three times model_program.h's tag for an expert in host memory, numbered in
 *     ascending
 *     order among its layer's; zero from a draft stage's DS41F_DRAFT_EXPERTS on), then the frequency words;
 *     every byte behind the slots but the image begins zero. Where a layer keeps experts in host memory, its experts'
 *     range runs from its first on the card (or the slots) to the end of the slots, and state_byte_count of host memory
 *     counts the bytes of all such experts: the step driver's page-locked copies. Each card is opened with at least its
 *     arena_byte_count: the backend's digest of the plan's last word refuses a shorter arena before anything is
 *     written. The card writes its zeros (fill_words_entry), the image goes up through staging memory, and a card's
 *     digest of its state behind the slots that is not the host's (pack_digest.h) is STATUS_DEVICE_ERROR with
 *     one error line. Then, with the draft, embed.weight goes from the embedding card into DRAFT_EMBEDDING of the
 *     result card through staging, DS41F_EMBEDDING_COPY_PIECE_BYTES at a time (no second copy in the pack), and
 *     the cards' digests of both ranges must agree, else STATUS_DEVICE_ERROR with one error line. With
 *     embedding_codes the host turns each piece of whole rows into int8 codes a row before it goes up: a value over
 *     its row's scale to the nearest integer, ties to even; the scale the row's largest magnitude over
 *     DS41F_EMBEDDING_CODE_MOST, and a scale of 0 codes 0. The scales gather in the staging's last bytes and go up
 *     once, behind every row's codes; the card's digest of the source must equal the host's of what it read, the
 *     result card's of the copy the host's of what it sent. With draft_codes or head_screen the result card then
 *     packs DRAFT_CODES, and with head_screen HEAD_SCREEN, from its heads.
 *   - Limits: a context of 0, above DS41F_CONTEXT_MOST or no multiple of DS41F_CONTEXT_GRANULE, a row
 *     capacity of 0 or above STEP_WIDE_MOST_ROWS, a session capacity of 0, a width, profile or order outside
 *     its enumeration, draft positions other than 0 or the admitted 5..7 or above a slab's rows, and state
 *     beyond 64 bits are STATUS_INVALID_ARGUMENT, as is a thin program of more rows than a slab's; what
 *     model_program.h calls beyond this build, STATUS_UNSUPPORTED, as is a program of another kind than thin or
 *     wide, and a wide one whose layers 0 to 20 keep routed experts in host memory. A row capacity above a slab's gives
 *     the chunk arrays its rows, the span arrays up to a span's (enum ds41f_rows).
 */
/* Relaxed load admits routed folds per layer after checking every resident expert matrix. Host-expert layers
 * retain reference order. Reference load does no expert scale downloads; PRO selection does not read admission.
 * Failed downloads fail load and retain unfinished staging until card close. */
#define DS41F_MOE_ROWS_CAPACITY \
	65536u /* DIAG_MOE_ROWS: a card's row slots (without :slots), a 64K-token prompt's, shared by its layers */
/* --prefill_fast_math. The bits change the arithmetic of wide and full prompts. */
#define DS41F_FAST_DENSE 1u
#define DS41F_FAST_ACTIVATIONS 2u
#define DS41F_FAST_EXPERTS 4u
#define DS41F_FAST_SUMS 8u
#define DS41F_FAST_ATTENTION 16u
#define DS41F_FAST_UPPER 32u
#define DS41F_FAST_ALL                                                    \
	(DS41F_FAST_DENSE | DS41F_FAST_ACTIVATIONS | DS41F_FAST_EXPERTS | \
	 DS41F_FAST_SUMS | DS41F_FAST_ATTENTION | DS41F_FAST_UPPER)
#define DS41F_FAST_ENABLED (DS41F_FAST_FITTED | DS41F_FAST_UPPER)
#define DS41F_FAST_FITTED                                          \
	(DS41F_FAST_DENSE | DS41F_FAST_EXPERTS | DS41F_FAST_SUMS | \
	 DS41F_FAST_ATTENTION)
#define DS41F_FAST_LEAST_ROWS 512u
/* --prompt_products. Each bit selects one 1024-row CMP product in the reference order. */
#define DS41F_PROMPT_MIX 1u
#define DS41F_PROMPT_GROUPS 2u
#define DS41F_PROMPT_QUERY 4u
#define DS41F_PROMPT_PAIR 8u
#define DS41F_PROMPT_HALF 16u
#define DS41F_PROMPT_ALL                                               \
	(DS41F_PROMPT_MIX | DS41F_PROMPT_GROUPS | DS41F_PROMPT_QUERY | \
	 DS41F_PROMPT_PAIR | DS41F_PROMPT_HALF)
/* TP4_FITQ2's default: its three of them */
#define DS41F_PROMPT_TP4 \
	(DS41F_PROMPT_MIX | DS41F_PROMPT_PAIR | DS41F_PROMPT_HALF)
/* split_overlap's chunk: halves A (0) and B (1); a half of CHUNK_HALVES is the whole chunk, none selected */
#define DS41F_CHUNK_HALVES 2u
static inline bool ds41f_half_array(uint32_t array)
{
	return array == DS41F_ARRAY_QUERIES ||
	       array == DS41F_ARRAY_ATTENTION_OUTPUT ||
	       array == DS41F_ARRAY_ATTENTION_SCORES;
}

/* A card: per walk layer the offsets of what ds41f_plan.h's contract lists, the expert table first. */
struct ds41f_card {
	uint64_t array_offset[DS41F_ARRAY_COUNT];
	uint64_t expert_table_offset[DS41F_WALK_LAYERS];
	/* a FITQ layer's one gate and up suh, FP16 [hidden], where its matrices are stored without theirs
	 * (ds41f_tp_layer_scales.h); 0: each holds its own */
	uint64_t layer_scales_offset[DS41F_WALK_LAYERS];
	uint64_t selection_offset[DS41F_WALK_LAYERS]; /* int32 [row][512] */
	uint64_t ring_offset
		[DS41F_WALK_LAYERS]; /* DS41F_RING_SESSION_BYTES a session */
	uint64_t checkpoint_offset
		[DS41F_WALK_LAYERS]; /* DS41F_CHECKPOINT_SESSION_BYTES a session */
	uint64_t compressor_offset
		[DS41F_WALK_LAYERS]; /* DS41F_COMPRESSOR_SESSION_BYTES a session */
	uint64_t pool_offset[DS41F_WALK_LAYERS]; /* pool_session_bytes a session */
	uint64_t key_tiles_offset
		[DS41F_WALK_LAYERS]; /* key_session_bytes a session */
	uint64_t key_share; /* 0, or 1 + the share of DS41F_KEY_SHARE_LAYERS' key tiles the card holds
			     * (ds41f_index_share_records.h); as wide as its neighbours: compared by its bytes */
	uint64_t state_offset; /* the weights of the card; its slots, if any */
	uint64_t arena_byte_count; /* weights and state */
	uint64_t official_scratch_offset; /* exact recipe only; shared by serial layer passes */
	uint64_t pair_draft_offset; /* round_slots: the draft arrays of a thin step's second drafting session
				     * (ds41f_batch_draft_offset), so that the drafts run side by side; NOWHERE: one
				     * behind the other over the same arrays */
	uint64_t front_scratch_offset; /* serial thin fronts; zero counters at each thin visit */
	uint64_t exl3_scratch_offset; /* cold EXL3 routed passes; NOWHERE for native weights and where no layer takes
				       * them (the PP_EXL3_TC word, ds41f_plan.exl3_tc_only) */
	/* PP5_A4NX (DS41F_PP_EXL3_TC): the tensor-core MoE's workspaces at the full intermediate, a thin step's
	 * (exl3_tc.h) and a chunk's prefill form's; zero ranges elsewhere */
	struct linear_range exl3_tc_workspace, exl3_tcp_workspace;
	/* PP5_FITQ2, a card of FITQ2 layers: their routed experts' workspace for a call of the card's rows
	 * (fitq2_moe.h), over the pair arrays and some bytes behind them (PAIR_HIDDEN to PAIR_OUTPUT: a FITQ2 layer's
	 * experts use none of them, and its shared expert either runs behind them or keeps out of the arrays:
	 * shared_is_beside of ds41f_program_experts.c), a chunk's dense products of the folder too
	 * (ds41f_site_workspace), and the step launch's scratch (ds41f_fitq2_scratch_take); a card of ds41f_fitq2_ffn's
	 * layers: the counters of a shared expert's gate and up in one launch (ds41f_fitq2_counters_take); zero ranges
	 * elsewhere */
	struct linear_range fitq2_workspace, fitq2_scratch, fitq2_counters;
	struct linear_range
		math_workspace; /* --prefill_fast_math, shared by successive sites */
	struct linear_range math_weights; /* TP4 Qb, Oa, Ob for one layer */
	uint64_t producer_arrivals_offset; /* behind front scratch; zero after every producer */
	uint64_t sampler_counts_offset; /* DIAG_SAMPLER_NUCLEUS: uint32 [SAMPLER_SHARD_COUNTS]; 0: none */
	uint64_t lane_sampler_counts_offset; /* the same of a TP stage's decode lane */
	/* --core_row_blocks: a chunk's span of core_span_rows rows has its scores, behind them its queries, then its
	 * index queries here, over the routed experts' pair arrays (PAIR_HIDDEN to PAIR_OUTPUT): no launch between a
	 * layer's queries and its core reads or writes those, and every FFN writes them before it reads them. 0 rows:
	 * a chunk's lie in their own arrays (a decode lane's plan, a chunk too small for a span) */
	uint64_t core_span_offset;
	uint64_t core_span_rows; /* as wide as its neighbours: the struct is compared by its bytes */
	uint64_t moe_stats_offset; /* DIAG_MOE_STATS: per layer exl3_tcp_stats_words (exl3_tc_records.h); 0: none */
	uint64_t moe_rows_offset; /* DIAG_MOE_ROWS: its layers' rows in layer order, moe_rows_stride apart; 0: none */
	uint64_t moe_rows_layers; /* bit l: it records layer l's rows */
	uint64_t moe_rows_stride; /* a layer's region: the count header and moe_rows_slots rows */
	uint64_t slots_byte_count; /* 0 for none; the image lies behind them */
	uint64_t lane_offset; /* the decode lane's areas, behind the state (ds41f_plan_lane_create); 0: none */
	uint64_t hold_offset; /* behind them, with lane_hold: what a chunk's holds look at (hold_records.h) */
	uint64_t image_byte_count;
	uint64_t index_scores_byte_count; /* of INDEX_SCORES: the rows a scan launch may take (span_scan_rows) */
	unsigned char *image; /* the plan's; NULL for none */
	uint64_t layers; /* bit l: the card runs layer l */
	uint32_t holders; /* bit h: a holder h (enum ds41f_holder) */
	uint32_t engram_tables; /* bit t: it runs the n-gram layer of table t */
	uint32_t slot_count;
	uint32_t moe_rows_slots; /* a layer's: the rank's slots (DS41F_MOE_ROWS_CAPACITY or :slots) over its layers */
};

/* The walk layers whose state the card holds: its layers, and on the draft's card the draft's stages. */
static inline uint64_t ds41f_walk_layers(const struct ds41f_card *card)
{
	return card->layers | ((card->holders >> DS41F_HOLDER_DRAFT & 1u) != 0 ?
				       DS41F_DRAFT_LAYERS :
				       0);
}

/* The key_share of a layer's keys on the card (ds41f_index_scan.h): 0 where it holds every tile */
static inline uint32_t ds41f_key_share_of(const struct ds41f_card *card,
					  uint32_t layer)
{
	return (DS41F_KEY_SHARE_LAYERS >> layer & 1u) != 0 ?
		       (uint32_t)card->key_share :
		       0u;
}

/* DIAG_MOE_ROWS: where a card records a layer's rows (its count header first); 0: it does not */
static inline uint64_t ds41f_moe_rows_region(const struct ds41f_card *card,
					     uint32_t layer)
{
	const uint64_t below = (1ull << layer) - 1u;
	return card->moe_rows_offset != 0 &&
			       (card->moe_rows_layers >> layer & 1u) != 0 ?
		       card->moe_rows_offset +
			       (uint64_t)__builtin_popcountll(
				       card->moe_rows_layers & below) *
				       card->moe_rows_stride :
		       0;
}

/* --step_shell_kernels: the bits of a decode step's launches outside the routed experts that run by kernels of fixed
 * shapes (ds41f_program_step_shell.c), with the general ones' bits: a TP BATCH step's, and the pipeline's */
enum ds41f_step_shell_parts {
	DS41F_STEP_SHELL_EIGHT =
		1, /* a step of 8 rows: the attention's products and its core's values */
	DS41F_STEP_SHELL_TRUNK =
		2, /* of 12, 16 or 24: the trunk's products and their reduction */
	DS41F_STEP_SHELL_VALUES =
		4, /* of more than 8: the attention core's values */
	DS41F_STEP_SHELL_DENSE =
		8, /* of 12, 16 or 24: the router and the pooled layers' index projections */
	DS41F_STEP_SHELL_SCANS =
		16, /* of more than 8: the index scans, at most 256 segments */
	DS41F_STEP_SHELL_PIPELINE =
		32, /* a pipeline's step of 8 rows: a layer's products */
	DS41F_STEP_SHELL_DRAFT =
		64, /* a draft of more than 8 rows: its wq_a, wkv and wo_b */
	DS41F_STEP_SHELL_ALL = 127
};

/* Per walk layer: a draft stage's members are those of a layer that has no source, index or n-gram table. */
struct ds41f_plan {
	struct program_limits limits;
	struct ds41f_card cards[BACKEND_MAXIMUM_CARDS];
	struct ds41f_tensor layer_tensors[DS41F_WALK_LAYERS]
					 [DS41F_TENSOR_LAYER_COUNT];
	struct ds41f_tensor globals[DS41F_TENSOR_GLOBALS];
	struct ds41f_tensor draft_globals
		[DS41F_TENSOR_DRAFT_GLOBALS]; /* all zero without the draft */
	struct linear_range experts
		[DS41F_WALK_LAYERS]; /* holds every routed expert matrix of the layer */
	uint64_t expert_tables[DS41F_WALK_LAYERS][DS41F_EXPERTS]
			      [DS41F_EXPERT_MATRICES]; /* images' */
	uint64_t host_expert_offsets[DS41F_WALK_LAYERS]
				    [DS41F_EXPERTS]; /* in the host arena, by tag */
	uint64_t expert_matrix_offsets
		[DS41F_EXPERT_MATRICES]; /* inside a host expert's bytes */
	uint64_t expert_byte_count; /* of a host expert; 0 for none */
	uint64_t slot_byte_count;
	uint32_t host_expert_count[DS41F_WALK_LAYERS];
	struct exl3_layer_widths exl3_widths
		[DS41F_WALK_LAYERS]; /* a map's layer: its experts' (gate and up, down) width pairs, expert 0's the
					first; no pair: original-format routed weights */
	uint32_t exl3_codebook
		[DS41F_WALK_LAYERS]; /* of an EXL3 layer: enum exl3_codebook (mul1 0, A4NX 1, FITQ 2) */
	uint32_t exl3_input_rotation
		[DS41F_WALK_LAYERS]; /* of a FITQ layer: its gate and up matrices' input rotation where the map gives
					EXL3_FITQ_WIDE_ROTATION; 0 the H128 of every other matrix */
	struct exl3_card_order exl3_order
		[DS41F_WALK_LAYERS]; /* of an EXL3 layer of a TP split: its matrices' order on the cards, set where the
					stage plan places them; 0 the source's */
	/* a hybrid map's original-format layer on TP4_EXL3's BF16 recipe (exl3_all_targets): its trunk products read
	 * BF16 rows as an EXL3 layer's (ds41f_bf16_rows_layer), its routed experts the original ones, sharded as the
	 * shared expert's */
	bool original_bf16[DS41F_WALK_LAYERS];
	bool expert_folds_admitted
		[DS41F_WALK_LAYERS]; /* every resident expert scale passed at relaxed load */
	/* a FITQ layer whose routed gate and up matrices all hold the same suh bytes: the TP load's check under
	 * --fitq_shared_operand_rows (ds41f_tp_model.c), or the shards' where the layer keeps one suh a card
	 * (layer_scales_offset), false until it passes; the decode and prefill TC MoE's
	 * shared operand rows */
	bool exl3_shared_suh[DS41F_WALK_LAYERS];
	/* a layer of ds41f_fitq2_ffn: the least step of its experts' activations (fitq2_moe.h fitq2_moe_step_floor),
	 * from its ffn norm read back behind the load (ds41f_arena_initialise); 0 before it and for every other one */
	float fitq2_step_floor[DS41F_WALK_LAYERS];
	uint32_t fitq2_fast; /* --fitq2_fast's bits (ds41f_fitq2_fast.h) */
	uint32_t routed_first; /* 1: the routed experts' launches in front of a shared expert's beside them */
	uint32_t pair_draft_top1; /* one expert per draft row on paired visits only */
	uint32_t step_shell_kernels; /* enum ds41f_step_shell_parts (--step_shell_kernels) */
	/* what the rows of the n-gram tables are, as the pack states it: engram_description's row_code and a table's
	 * row_unit_bits */
	uint32_t engram_row_code, engram_row_unit_bits[ENGRAM_MAXIMUM_TABLES];
	uint64_t pool_session_bytes[DS41F_WALK_LAYERS]; /* of a source; else 0 */
	uint64_t key_session_bytes[DS41F_WALK_LAYERS];
	uint32_t layer_card
		[DS41F_WALK_LAYERS]; /* a draft stage's: the result card */
	uint32_t embedding_card;
	uint32_t result_card;
	uint32_t card_count;
	uint32_t pool_records; /* 1: each pool entry the reference's FP4 record (--attention_pool_fp4), of
                                                   DS41F_POOL_ENTRY_BYTES; 0: its FP16 row */
	uint32_t key_records; /* 1: each index key its FP4 record (--index_keys_fp4), of DS41F_KEY_ENTRY_BYTES, the
			       * index queries rounded alike; 0: FP16 values */
	uint32_t sampler_top_k_single; /* nonzero: the samplers' top_k bound in one pass (--sampler_top_k_single); a TP
					* stage's: SAMPLER_SHARD_LISTS_ bits (sampler_shard_records.h) */
	uint32_t draft_top_p; /* 1: a vocabulary shard's draft samplers find top_p's nucleus too (--tp_draft_top_p) */
	uint32_t draft_codes; /* 1: the draft's heads in 4 bits, packed behind the load (--draft_quantized_head) */
	uint32_t draft_race_percent; /* with draft_codes: a logit's weight in the draft's race (--draft_race_percent) */
	uint32_t embedding_codes; /* 1: DRAFT_EMBEDDING in int8 a row and a scale a row (--draft_quantized_embedding) */
	uint32_t head_screen; /* 1: a thin step's tokens by the screened head, packed likewise (--head_screen) */
	uint32_t lane_rows; /* the decode lane's most rows a step (--decode_lane); 0: no lane */
	uint32_t lane_hold; /* a chunk's holds for the lane, in percent of its own time (--decode_lane_hold) */
	uint32_t pair_max_users; /* the prepared thin drafts, at most four */
	uint32_t pair_target_rows; /* the most rows of a step that several users share (--pair_target_rows) */
	uint32_t round_slots; /* the draft rounds the result card keeps, one a session slot, where two sessions may
			       * draft in one step (--pair_users_from, --lane_pair_users_from); 0: one round */
	bool borrows_images; /* a lane's plan: its cards' images and packing are the plan's it was made from */
	struct ds41f_packing *
		packing; /* the experts' scale codes packed behind the load (ds41f_packing.h), or NULL */
	struct ds41f_model_vision vision;
	struct ds41f_original_head original_head;
	/* every TP plan's (its stages', so its canonical's and views'): the arrays ds41f_array_rows narrows hold a
	 * chunk's rows, as TP's chunk_core and queries_piece read them; false in a PP plan, where a card's queries and
	 * core scratch are one span's and one slab's, reused in program order: work that runs two parts of one PP
	 * chunk at once (as TP's split_overlap halves) must give each part its own, as rows_select checks only the
	 * bounds */
	bool chunk_attention_arrays;
	bool span_core; /* a PP plan's chunks run the attention core and the index scans a span at a time
			 * (--span_core), not a slab */
	bool core_softmax_once; /* a chunk's attention core runs a row's softmax once (--core_softmax_once) */
	bool core_row_blocks; /* with both: a chunk's spans of up to DS41F_CORE_SPAN_ROWS rows in the pair arrays, a CMP
			       * card's core in the row form (--core_row_blocks) */
	bool core_row_joined; /* with it: that form's softmax in its values' block, and a chunk's dense products'
			       * inputs and results in whole words on a CMP card (--core_row_blocks=3) */
	bool core_by_load; /* with it: the chunks beside enough decoders keep the core's other form
			    * (ds41f_beside_program_prepare), over the same arrays */
	bool core_joined_beside; /* with both: there a pooled layer's spans take two launches as well, the scores by two
				  * blocks a row (--core_row_blocks=4) */
	bool chunk_products; /* paired projections, staged router and atomic masks */
	bool slice_kernels; /* TP4_FITQ2 halves only */
	bool vector_down; /* aligned output stores on selected prompt slices */
	bool chunk_state; /* TP4_FITQ2 wide fronts on class 80, one rotation and one set of layer 20 writes */
	bool core_rank_joined; /* a TP stage's: a wide chunk's pooled halves of a FITQ 2.0 map take a rank's row form
				* (any --core_row_blocks but 0) */
	bool exl3_tc_only; /* a TP stage whose EXL3 layers take the tensor-core MoE in every program (exl3_tc_moe on
			    * the BF16 recipe, chunks of at most EXL3_TCP_CHUNK_ROWS): no cold passes' scratch */
	bool pairs_narrow; /* exl3_tc_only with every layer EXL3: no routed expert of a chunk takes the pair arrays,
			    * which hold the rows of a draft's site (DS41F_ROWS_SITE); a rank's part of the shared
			    * expert has its hidden vectors behind its gate's product (shared_launches). Never on a PP
			    * plan, whose chunks' shared expert takes the pair arrays whole */
	bool math_overlay; /* a compact TP4 core leaves the full output to dense prompt products */
	bool half_scratch; /* TP4_FITQ2 at 4,096 rows uses the same attention core scratch for both halves */
	bool heads_narrow; /* pairs_narrow on a stage whose chunks take their queries from wq_b's compact rows
			    * (queries_piece): the heads' array holds the rows of a draft's site, a BATCH step or a
			    * thin tail (DS41F_ROWS_SITE), whose queries may lie apart from wq_b */
	bool engram_split; /* a TP stage of four ranks (--tp_engram_split): the rank holds the key rows of its own
			    * stream and the value rows of engram.wkv, and the ranks exchange their streams' gates;
			    * the projection's array is ds41f_engram_part's */
	uint32_t index_scan_segments; /* a CMP card's index scans of 16 rows and more: the most segments a launch
				       * cuts its rows into, or 0 (--index_scan_segments) */
	uint32_t index_span_kernels; /* a CMP card's pooled index scans of a chunk's spans by the span forms
				      * (--index_span_kernels) */
	uint32_t expert_tile_rows; /* the rows from which a chunk's original routed experts on a CMP card take the
				    * ordered tiles (--expert_tile_rows) */
	uint32_t prefill_fast_math; /* wide and full prompt chunks */
	uint32_t prompt_products; /* --prompt_products on a CMP card's full prompt chunk */
	uint32_t dense_staged; /* a PP plan's CMP cards: 0, or the staged wide dense form's outputs a block
				  (--dense_staged; a TP stage's: ds41f_tp_stage.h) */
};

/* engram_split: DS41F_ARRAY_ENGRAM_PROJECTION of a chunk of row_capacity rows holds the key of the rank's stream and
 * the value, bfloat16 [row][hidden] each, then the four streams' gates (ds41f_engram_rows_records.h), whose rows a
 * stream are one of three counts: a thin step's, a slab's, the chunk's */
#define DS41F_ENGRAM_PARTS \
	(DS41F_STREAMS + 1u) /* engram.wkv's: a key a stream, and the value */
enum ds41f_engram_area {
	DS41F_ENGRAM_AREA_KEY,
	DS41F_ENGRAM_AREA_VALUE,
	DS41F_ENGRAM_AREA_GATES,
	DS41F_ENGRAM_AREAS
};
enum { DS41F_ENGRAM_GATE_FORMS = 3 };
static inline uint32_t ds41f_engram_gate_rows(uint32_t row_capacity,
					      uint32_t form)
{
	return form == 0 ? LINEAR_MAXIMUM_ROWS :
	       form == 1u || row_capacity < STEP_WIDE_LEAST_ROWS ?
			   STEP_WIDE_LEAST_ROWS :
			   (uint32_t)size_round_up(row_capacity,
						   STEP_WIDE_LEAST_ROWS);
}
static inline uint64_t ds41f_engram_gate_bytes(uint32_t gate_rows)
{
	return (uint64_t)DS41F_STREAMS * gate_rows * sizeof(float);
}
/* Where an area starts in the array; DS41F_ENGRAM_AREAS: the array's bytes */
static inline uint64_t ds41f_engram_area_offset(uint32_t row_capacity,
						uint32_t area)
{
	const uint32_t rows =
		area < DS41F_ENGRAM_AREA_GATES ? area : DS41F_ENGRAM_AREA_GATES;
	return (uint64_t)rows * row_capacity * DS41F_HIDDEN_ROW_BYTES +
	       (area == DS41F_ENGRAM_AREAS ?
			ds41f_engram_gate_bytes(ds41f_engram_gate_rows(
				row_capacity, DS41F_ENGRAM_GATE_FORMS - 1u)) :
			0u);
}

_Static_assert(DS41F_EXPERTS <= EXL3_LAYER_MOST_EXPERTS,
	       "a layer's width list has a place for every expert");

/* A layer whose routed experts are an EXL3 map's */
static inline bool ds41f_exl3_layer(const struct ds41f_plan *plan,
				    uint32_t layer)
{
	return plan->exl3_widths[layer].pair_count != 0;
}

static inline bool ds41f_fitq2_layer(const struct ds41f_plan *plan,
				     uint32_t layer)
{
	return ds41f_exl3_layer(plan, layer) &&
	       plan->exl3_codebook[layer] == EXL3_CODEBOOK_FITQ2;
}

/* A dense matrix of a FITQ 2.0 folder: its product reads BF16 rows (ds41f_fitq2_product) */
static inline bool ds41f_fitq2_matrix(const struct ds41f_tensor *tensor)
{
	return tensor->weight_format == WEIGHT_FORMAT_FITQ2;
}

/* Whether any dense matrix of the layer is one: such a product takes a launch more than the original's */
static inline bool ds41f_fitq2_dense_layer(const struct ds41f_tensor *tensors)
{
	return ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_SHARED_GATE]) ||
	       ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_QUERY_DOWN]) ||
	       ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_WINDOW]) ||
	       ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_QUERY_UP]) ||
	       ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_INDEX_QUERY_UP]) ||
	       ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_OUTPUT_GROUPS]) ||
	       ds41f_fitq2_matrix(&tensors[DS41F_TENSOR_OUTPUT]);
}

/* A layer whose routed experts or whose shared one are a FITQ 2.0 map's: it has a least step (fitq2_step_floor) */
static inline bool ds41f_fitq2_ffn(const struct ds41f_plan *plan,
				   uint32_t layer)
{
	return ds41f_fitq2_layer(plan, layer) ||
	       ds41f_fitq2_matrix(
		       &plan->layer_tensors[layer][DS41F_TENSOR_SHARED_GATE]);
}

/* The layer's trunk products read BF16 rows (the BF16 recipe of an EXL3 tensor layer): an EXL3 layer, or a hybrid map's
 * original layer on TP4_EXL3 (original_bf16) */
static inline bool ds41f_bf16_rows_layer(const struct ds41f_plan *plan,
					 uint32_t layer)
{
	return ds41f_exl3_layer(plan, layer) || plan->original_bf16[layer];
}

/* The stored width of a width pair's matrices (DS41F_TENSOR_GATE, _UP or _DOWN); 0 where the layer has no such pair */
static inline uint32_t ds41f_exl3_pair_bits(const struct ds41f_plan *plan,
					    uint32_t layer, uint32_t pair,
					    uint32_t matrix)
{
	const struct exl3_width_pair *const widths =
		&plan->exl3_widths[layer].pairs[pair];
	return matrix == DS41F_TENSOR_DOWN ? widths->down : widths->gate_up;
}

/* The stored width of an EXL3 expert matrix (DS41F_TENSOR_GATE, _UP or _DOWN): its expert's pair's */
static inline uint32_t ds41f_exl3_matrix_bits(const struct ds41f_plan *plan,
					      uint32_t layer, uint32_t expert,
					      uint32_t matrix)
{
	return ds41f_exl3_pair_bits(
		plan, layer, plan->exl3_widths[layer].pair_of[expert], matrix);
}

/* The layer's expert table as its card's router and products read it, DS41F_EXPERT_OFFSETS_BYTES at table_out: the
 * plan's offsets, a FITQ2 matrix's with its code in the low bits (expert_scale_form.h EXPERT_SCALE_CODED) */
void ds41f_expert_table_write(const struct ds41f_plan *plan, uint32_t layer,
			      void *table_out);

/* A mixed-width layer: its experts hold more than one width pair, a call each */
static inline bool ds41f_exl3_layer_mixed(const struct ds41f_plan *plan,
					  uint32_t layer)
{
	return layer < DS41F_WALK_LAYERS &&
	       !plan->exl3_widths[layer].is_width_a_job &&
	       plan->exl3_widths[layer].pair_count > 1u;
}

MUST_CHECK result_status
ds41f_describe(const struct pack_record *pack,
	       struct model_description_record *description_out);
MUST_CHECK result_status
ds41f_state_byte_count(const struct pack_record *pack,
		       const struct placement_record *placement,
		       const struct program_limits *limits, uint32_t card_index,
		       uint64_t *byte_count_out);
MUST_CHECK result_status ds41f_plan_create(const struct pack_record *pack,
					   const struct load_layout *layout,
					   const struct program_limits *limits,
					   struct ds41f_plan **plan_out);
void ds41f_plan_destroy(struct ds41f_plan *plan);

/* The plan of the decode lane: thin programs of at most lane_rows rows whose per-step areas (the selections, the front
 * scratch and every array of ds41f_tensors.h but its constants) lie apart from the plan's, so that they run while a
 * chunk of other sessions is on the card; the weights, the tables and every session's state are the plan's own.
 * After ds41f_arena_initialise, whose findings it copies; UNSUPPORTED for a plan without a lane. The caller's, for
 * ds41f_plan_destroy before the plan's, whose images it reads. */
MUST_CHECK result_status ds41f_plan_lane_create(const struct ds41f_plan *plan,
						struct ds41f_plan **lane_out);
MUST_CHECK result_status ds41f_arena_byte_count(const struct ds41f_plan *plan,
						uint32_t card_index,
						uint64_t *byte_count_out);
/* Whether ds41f_arena_initialise can set the plan's arenas and read back what it checks of the weights, by the plan
 * alone, and the staging memory it takes, but for the draft's copy of embed.weight. ds41f_plan_create refuses a plan
 * that is not, before a byte is loaded. */
bool ds41f_arena_is_planned(const struct ds41f_plan *plan,
			    uint64_t *staging_bytes_out);
MUST_CHECK result_status ds41f_arena_initialise(
	struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds);
/* ds41f_arena_initialise, where holes (one entry a card of the plan; NULL: none) leaves each hole untouched: the zeros,
 * the proof of the arena's last word and the digests take only the bytes between the holes, a stretch at a time. */
MUST_CHECK result_status ds41f_arena_initialise_holes(
	struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds,
	const struct arena_holes *holes);

/* Image-capable counterpart to the ordinary program, prepared only after all text programs. It retains
 * their state metadata, while image-row embedding/routing/gating uses the optional tower's appended state. */
MUST_CHECK result_status ds41f_image_program_prepare(
	const struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct card_description_record *descriptions,
	enum program_kind kind, uint32_t row_count,
	struct execution_program **program_out);

/* With core_by_load: the second form of a chunk's program, beside decoders (model_program.h's
 * beside_program_prepare): the ordinary one, or with has_images the image one, but that its attention cores on the CMP
 * cards take spans of DS41F_SPAN_ROWS rows and the launches without the row form (with core_joined_beside a pooled
 * layer's whole spans DS41F_ATTENTION_CORE_ROWS_SPAN); the same plan, so the same arrays and bits. *program_out NULL:
 * no card's core of such a program has the row form. */
MUST_CHECK result_status ds41f_beside_program_prepare(
	const struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct card_description_record *descriptions,
	enum program_kind kind, uint32_t row_count, bool has_images,
	struct execution_program **program_out);

/* With round_slots: the thin program of row_count rows that drafts for two sessions in one step (model_program.h's
 * pair_program_prepare). Up to its draft it is the ordinary one, launch for launch; its draft tail then drafts for the
 * step's first DRAFTS row and, by the same launches again, for its second. */
MUST_CHECK result_status ds41f_pair_program_prepare(
	const struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct card_description_record *descriptions, uint32_t row_count,
	uint32_t sessions, struct execution_program **program_out);

/* The words of both thetas (ds41f_geometry.h), bit for bit those REF:376-387 forms on the card: the reference's own,
 * a table in ds41f_rope_frequencies.c. */
void ds41f_frequency_words(float words_out[DS41F_THETAS][DS41F_FREQUENCIES]);

#define DS41F_NAME_CAPACITY \
	64 /* "layers.<l>.ffn.experts.<e>.w1.weight" and the longest, with NUL */
#define DS41F_LAYER_PREFIX_CAPACITY \
	20 /* "layers.<l>." of any 32-bit l, with NUL */
#define DS41F_BIT(index) (1ull << (index))
_Static_assert(
	DS41F_WALK_LAYERS == DS41F_DRAFT_FIRST_LAYER + DS41F_DRAFT_STAGES &&
		DS41F_DRAFT_LAYERS ==
			DS41F_BIT(DS41F_WALK_LAYERS) -
				DS41F_BIT(DS41F_DRAFT_FIRST_LAYER) &&
		DS41F_DRAFT_TAP_LAYERS ==
			DS41F_BIT(DS41F_LAYERS) -
				DS41F_BIT(DS41F_DRAFT_FIRST_TAP_LAYER) &&
		DS41F_EMBEDDING_COPY_PIECE_BYTES % PACK_DIGEST_WORD_BYTES == 0,
	"the draft's stages follow the 40 layers, its taps are their last; the copy moves whole digest words");
uint32_t ds41f_latest_of(uint64_t mask, uint32_t layer);
MUST_CHECK result_status ds41f_model_check(const struct pack_record *pack);
MUST_CHECK result_status ds41f_limits_check(const struct program_limits *limits);
uint64_t ds41f_image_offset_of(const struct ds41f_card *card);
/* arena_take at the arrays' alignment */
static inline uint64_t ds41f_take(uint64_t *next, uint64_t byte_count)
{
	return arena_take(next, byte_count, DS41F_ARRAY_ALIGNMENT_BYTES);
}
/* The routed experts of FITQ2 layers (engine/library/fitq2/fitq2_moe_records.h): the workspace of a call of rows at the
 * card's slice inner of the experts' width, and the step launch's scratch, a place of its own that nothing else writes:
 * the arena's fill at load clears it and every step leaves it zero. */
uint64_t ds41f_fitq2_workspace_bytes(uint64_t rows, uint64_t inner);
struct linear_range ds41f_fitq2_scratch_take(uint64_t *next);
/* The counters of fitq2_dense.h's gate and up, zero at load and behind every launch as the scratch is */
struct linear_range ds41f_fitq2_counters_take(uint64_t *next);
bool ds41f_card_lay_out_attention(struct ds41f_plan *plan,
				  struct ds41f_card *card,
				  uint64_t attention_layers);
bool ds41f_card_lay_out(struct ds41f_plan *plan, struct ds41f_card *card);
/* The card of a decode lane's plan: from card's lane_offset on, a thin plan's layout of the plan's lane_rows rows and
 * no session slot (the per-step areas and no state), then the session settings; what outlives a step is card's. Its
 * arena_byte_count is the lane's end. false when it does not fit 64 bits. */
bool ds41f_lane_card_lay_out(struct ds41f_plan *plan,
			     const struct ds41f_card *card,
			     struct ds41f_card *lane_out);
void ds41f_layer_prefix_of(uint32_t layer,
			   char prefix[DS41F_LAYER_PREFIX_CAPACITY]);
/* A map's original tail: the first of the layers up to the last whose routed experts keep the original format
 * (expert 0's w1 no EXL3 trellis: a hybrid map's original_layers, PP5_A4NX's PRO), DS41F_LAYERS where the last's
 * are EXL3 */
uint32_t ds41f_original_tail(const struct pack_record *pack);
/* The plan's engram_row_code and _unit_bits: what the tables' tensors state (engram.h), 0 where they state nothing or
 * the pack has none. */
void ds41f_engram_rows_take(const struct pack_record *pack,
			    struct ds41f_plan *plan);
/* The codebook of a map's first layer (enum exl3_codebook), a hybrid map's too; EXL3_CODEBOOKS: the original weights */
uint32_t ds41f_map_codebook(const struct pack_record *pack);
/* What the routed experts in front of a map's original tail hold, in thousandths of a bit a weight, their scales
 * among it; 0: all are the original format's */
uint32_t ds41f_map_expert_millibits(const struct pack_record *pack);

/* The model's limit words (program_limits.model_words), image_rows aside: the pinned reference HC rows (0: the existing
 * HC; 1, 3, 4 or 8), the original serial M1 reference arithmetic (0 or 1), and a pipeline plan's EXL3 routed
 * experts on the tensor cores at the full intermediate (0: off; else 1 + the decode form's B operand, enum
 * exl3_tc_form, with DS41F_PP_EXL3_TC_WARP_COMBINE under --exl3_tc_group_combine=0: GPU split PP5_A4NX); read and
 * written through these. */
#define DS41F_LIMIT_WORD_HC_ROWS 0u
#define DS41F_LIMIT_WORD_REFERENCE 1u
#define DS41F_LIMIT_WORD_PP_EXL3_TC 3u /* 2: image_rows */
#define DS41F_PP_EXL3_TC(limits) \
	((limits).model_words[DS41F_LIMIT_WORD_PP_EXL3_TC])
/* the PP_EXL3_TC word's flag above the forms: the decode combine a warp a route (exl3_tc_entries.warp_combine) */
#define DS41F_PP_EXL3_TC_WARP_COMBINE 0x100u
#define DS41F_PP_EXL3_TC_FORM(limits) \
	((DS41F_PP_EXL3_TC(limits) & ~DS41F_PP_EXL3_TC_WARP_COMBINE) - 1u)
#define DS41F_OFFICIAL_HC_ROWS(limits) \
	((limits).model_words[DS41F_LIMIT_WORD_HC_ROWS])
#define DS41F_OFFICIAL_REFERENCE(limits) \
	((limits).model_words[DS41F_LIMIT_WORD_REFERENCE])

#endif
