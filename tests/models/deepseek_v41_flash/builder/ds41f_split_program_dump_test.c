/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_split_program_dump_test: the programs each GPU split prepares, through the cli's own parse, card choice,
 * TP plan, PP5 plan growth, program list and per-program dispatch, as canonical digests, so that two source epochs can
 * be shown to prepare the same programs.
 * It extends ds41f_program_dump_test (the PP thin, wide and full programs of a fixed placement) to every split, TP
 * layout, BATCH program, image program and head bank.
 *
 *     ds41f_split_program_dump_test [--dump] [--raw] [--counts] [--case=NAME]
 *
 * - The cases: one for each distinct setting of the axis rows (cli_axes.inc: a row's GPU split, inserted settings
 *   and slot rule; a held row inserts none and is counted), named by its first row and run at --session_slots=8 where
 *   the row applies only there; then the knob cases below, which no axis row reaches (among them the prefill caps
 *   between a ladder's rungs, so the list's cap insertion is dumped), TP4_FITQ's on FITQ maps whose layers hold one
 *   suh each (suh_cases): on every one the TC MoE's launches of a card must name that card's own suh; and TP4_FITQ2's,
 *   PP5_FITQ2's and PP4_FITQ2's on FITQ 2.0 maps (fitq2_maps). Every row that is not held must parse, or the run
 *   fails. A case whose programs equal an earlier case's byte for byte is dumped as that case's.
 * - A case runs in a child of its own (pristine cli state): its serve's options axis-expanded and parsed as
 *   the cli does, on the model's tables (ds41f_test_pack.h, with the draft; an EXL3 row's in their EXL3 form, a
 *   PP5_A4NX row's in the hybrid form of R5: layers 29 to 39, the PRO's, original). Its
 *   cards are the workstation's as serve_cards_describe takes them from a stand-in backend (four CMP 170HX at
 *   ordinals 0, 1, 3 and 4, the PRO 6000 at 2) with serve_cards_arithmetic's classes, described with roomy memory so
 *   that no plan is refused for memory; host-memory cards hold the programs.
 * - Its plan: on PP5 run_program's placement steps made here (the layout text or the fill, on roomy budgets, the
 *   layout, plan_create), the tower behind card 0's text arena (as ds41f_vision_program_test registers it; the pack
 *   holds one, so every PP5 case but pp5_text), then cli_fit.c's plan_grown (the head offload's shards and banks, as
 *   the open grows the plan); with relaxed CMP order the folds as load refuses them all, or in an *_admitted case as
 *   load admits them (synthetic: ds41f_program_dump_test's trunk folds on the E4M3-scaled tensors, and every
 *   layer's routed experts the eligibility of expert_folds_prepare). On the TP splits tensor_plan_prepare and the
 *   TP program description. Of the serve's --session_slots, or DUMP_SESSIONS for max (which the cards' fit resolves;
 *   a max that resolves to one session, which takes one session's defaults, is not a case).
 * - Its programs: serve_programs_choose's list, in its order, each of which must prepare; on a grid case also THIN of
 *   1 to 8 rows and WIDE and FULL of each of chunk_rows, up to the plan's row capacity, that the list does not hold (a
 *   refused one is a line with its status, so a refusal is compared too; THIN within the capacity and the chunks of 64
 *   and 1,024 rows must prepare); the image programs over them where model_images_are_enabled; with
 *   --original_head_offload=2 the head's flight banks over them. Each is made by the serve start's own calls
 *   (serve_program_prepare, serve_image_program_prepare, serve_head_banks_create) on the stand-in cards.
 * - --dump prints, per case: its expanded options, the cards' order and classes, each plan field by field (every
 *   scalar, offset, tensor, expert table, vision and head range, each card's image bytes) as a section's byte count and
 *   SHA-256 (with --raw its bytes): PP5's plan, or a TP split's canonical, views and stage plans (with their jobs and
 *   channels) and its load jobs; the serve's program list; per program its scalars, limits, leases, checkpoints,
 *   segments, hand-offs, expert pauses, host experts, session ranges, each card's offsets, views and launches and the
 *   TP companions; and each card's prepared kernels in handle order (module, function, record bytes): a launch names
 *   its kernel by handle, so a renamed module is compared through that table. --case runs one case. Without --dump
 *   each case prepares its serve's list, images and banks and prints nothing but the verdict. No CUDA context, no model
 *   extent and no kernel run.
 * - Without --dump the first program of each kind of a case is prepared twice more, in memory whose segment table, then
 *   whose hand-off table counts as full (full_table): both must be refused with nothing made, in a release build too.
 * - On a TP split every program made, text and image, must give each group's cards the same exchanges in the same order
 *   (support/exchange_sequence.h): a card that is one exchange out of step waits for its peers until the deadline.
 *   Each card's attention must read what its own layer wrote (support/ds41f_attention_flow.h).
 * - On every split the serve's programs must name every area of each card's state (support/ds41f_arena_names.h): an
 *   area that none names takes memory from the sessions.
 * - Not dumped: the tower as plan_create places it from a pack (registered here), the image encoder's per-image
 *   launches (ds41f_vision_prepare), the step graphs' grouping, the driver's attachments (BATCH verifiers, TP groups
 *   and launchers, flight programs and image programs), a TP stage's description (its input; its plan is dumped),
 *   run_program's own placement steps (made here as it makes them; its two head growths are plan_grown's own), and
 *   the steps around each prepare in engine_failed_to_start (its loops, checks and messages; the list's order is
 *   serve_programs_choose's).
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "engine/storage/load/loader.h"
#include "engine/runtime/placement/placement.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "support/exchange_sequence.h"
#include "support/host_memory_backend.h"
#include "support/memory_storage.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/builder/ds41f_builder.h"
#include "models/deepseek_v41_flash/head_offload/ds41f_head.h"
#include "models/deepseek_v41_flash/support/ds41f_arena_names.h"
#include "models/deepseek_v41_flash/support/ds41f_attention_flow.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"
#include "common/sha256.h"
#include "engine/cli/cli_state.h"
#include "engine/topology/gpu_splits.h"
#include "engine/topology/machine_topology.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "engine/cli/cli.h"

#define DUMP_SESSIONS \
	2u /* more than one, so that every per-session stride is in the records */
#define DUMP_HOST_CARD_BYTES 4096u
#define DUMP_ROOMY_BYTES (1ull << 42u) /* a card that holds any plan */
#define DUMP_WAIT_NANOSECONDS 1000000000ull
#define DUMP_SMOKE_CHUNK_ROWS 1024u
#define DUMP_CASE_MOST_WORDS 12u /* a case's options */
#define DUMP_FITQ2_FIXED_WORDS 2u /* a FITQ 2.0 case's split and folder */
#define DUMP_FITQ2_MOST_WORDS (DUMP_CASE_MOST_WORDS - DUMP_FITQ2_FIXED_WORDS)
#define DUMP_WORD_BYTES 192u /* a layout's word fits */
/* PP5's base layout, given by the user */
#define DUMP_R5_LAYOUT_WORD                                                        \
	"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; "        \
	"layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; " \
	"layers 29..39: card 4; head: card 4; draft head: card 4"
#define DUMP_PP5_A4NX_ORIGINAL_FIRST \
	29u /* R5's first PRO layer: PP5_A4NX's hybrid map original from it */
#define DUMP_PP5_FITQ2_ORIGINAL_FIRST \
	32u /* PP5_FITQ2's first original layer unless it is given */
#define DUMP_TP4_FITQ2_ORIGINAL_FIRST \
	36u /* TP4_FITQ2's last four layers original: their slices move with the layer */
#define DUMP_TP4_FITQ2_ORIGINAL_WORD "--fitq2_original_from=36"
#define DUMP_STEP_FLOOR \
	0x1p-7f /* a FITQ 2.0 layer's least activation step, a power of two */
#define DUMP_MOST_PROGRAMS 96u
#define DUMP_MOST_CASES 208u /* the axis cases and the knob cases, with room */
#define DUMP_NO_CARD UINT32_MAX
#define DUMP_CASE_OPTION "--case="
#define DUMP_BATCH_SLOTS \
	"--session_slots=8" /* the slot count a BATCH axis row applies at */
#define DUMP_READ_BYTES 65536u
#define DUMP_GROWTH 2u /* a buffer grows to twice what it must hold */
#define DUMP_NAME_BYTES 128u
#define DUMP_PIPE_ENDS 2 /* read, write */
#define DUMP_STORAGE_BLOCK_BYTES 4096u
/* the prefill TC MoE's entries (struct exl3_tcp_record) and the decode's (struct exl3_tc_record), exl3_tc.c */
#define DUMP_TCP_ENTRIES "exl3_tcp_"
#define DUMP_TC_ENTRIES "exl3_tc_"
#define DUMP_RANGE_WORDS 2u /* struct linear_range's 64-bit words */
#define DUMP_SHAPE_FIELDS 4u /* struct matrix_shape_record's 32-bit fields */
#define DUMP_MACHINE_CARDS 5u
#define DUMP_MACHINE_PRO 2u /* the workstation's CUDA ordinal of the PRO */
#define DUMP_HEAD_CARD_RANGES 29u /* struct ds41f_original_head_card's ranges */
#define DUMP_VISION_WEIGHT_RANGES \
	(10u +                    \
	 8u * DS41F_VISION_MAXIMUM_LAYERS) /* struct ds41f_vision_weights' ranges */
#define DUMP_PUSH_WORDS 9u /* struct ordered_push_arguments' 64-bit words */
#define DUMP_PUSH_FIELDS 6u /* and its 32-bit ones */
#define DUMP_LIMIT_FIELDS 12u /* struct program_limits' 32-bit fields */
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

/* The records hashed whole have no padding (each of their fields 64 or 32 bits wide, as counted here). */
_Static_assert(sizeof(struct linear_range) ==
		       DUMP_RANGE_WORDS * sizeof(uint64_t),
	       "a range has no padding");
_Static_assert(sizeof(struct matrix_shape_record) ==
		       DUMP_SHAPE_FIELDS * sizeof(uint32_t),
	       "a shape has no padding");
_Static_assert(sizeof(struct program_limits) ==
		       DUMP_LIMIT_FIELDS * sizeof(uint32_t),
	       "the limits have no padding");
_Static_assert(sizeof(struct ds41f_original_head_card) ==
		       DUMP_HEAD_CARD_RANGES * sizeof(struct linear_range),
	       "a head card is ranges");
_Static_assert(sizeof(struct ds41f_vision_weights) ==
		       DUMP_VISION_WEIGHT_RANGES * sizeof(struct linear_range),
	       "the tower's weights are ranges");
_Static_assert(sizeof(struct ordered_push_arguments) ==
		       DUMP_PUSH_WORDS * sizeof(uint64_t) +
			       DUMP_PUSH_FIELDS * sizeof(uint32_t),
	       "a push's arguments have no padding");

static const char cmp_name[] = "NVIDIA CMP 170HX";
static const char pro_name[] =
	"NVIDIA RTX PRO 6000 Blackwell Workstation Edition";
/* An axis row's words, in cli_axes.h's order (cli_axes.inc's domains) */
static const char *const axis_prefixes[AXIS_COUNT] = {
	"--category=", "--exactness=", "--concurrency=", "--focus="
};
/* A pipeline's layout text places the tower first; the model's tables hold none, so the statement is left out. */
static const char vision_statement[] = "vision: card ";

/* The two TP2 splits have no axis base: tp4_pro's machine and draft lines, in its words */
#define TP2_OPTIONS                                               \
	"--card_order=0,1,3,4,2", "--rows=8", "--wide_rows=1024", \
		"--prefill_cone=1", "--speculative=2", "--draft_positions=5"

enum dump_folds {
	DUMP_FOLDS_REFUSED,
	DUMP_FOLDS_ADMITTED
}; /* relaxed CMP order: load's fold checks */

/* A serve's words around a case's options: the program and command before them, the tables and pack after */
enum dump_fixed_word {
	DUMP_PROGRAM_WORD,
	DUMP_COMMAND_WORD,
	DUMP_TABLES_WORD,
	DUMP_PACK_WORD,
	DUMP_FIXED_WORDS
};

struct dump_case {
	char name[DUMP_NAME_BYTES];
	const char *options[DUMP_CASE_MOST_WORDS];
	enum ds41f_test_model_v41_change_kind pack_kind;
	enum dump_folds folds;
	bool text_only; /* PP5: a pack without the tower */
	bool grid; /* the grid's programs beside the serve's */
	bool is_refused; /* the case's parse is refused, which is what it holds */
	bool one_suh; /* a storage of one suh a FITQ layer, whose layers must keep it once a card */
	uint32_t pack_value; /* DS41F_TEST_MODEL_V41_CHANGE_MIXED's map, or _FITQ2's */
};

/* The cases no axis row reaches: each split's grid, the head offloads, the relaxed CMP order's two fold outcomes, a
 * smaller context, the emulated PRO, a pack without the tower, the prefill caps between the ladder's rungs (one
 * session's decode cap, which inserts none, a decode cap at several sessions and a global cap), the TP knobs and the
 * TP2 splits */
static const struct dump_case knob_cases[] = {
	{ "pp5",
	  { "--placement=pp5" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  true,
	  false,
	  false,
	  0 },
	{ "pp5_taper",
	  { "--placement=pp5", "--prefill_taper=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_text",
	  { "--placement=pp5" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  true,
	  false,
	  false,
	  false,
	  0 },
	/* the head offloads plan on the L4 layout alone (ds41f_head.c): it takes the place of the base's R5
	 * (v0.0.9-beta), and a layout the user gives that is another is refused */
	{ "pp5_head_leased",
	  { "--placement=pp5", "--original_head_offload=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_head_banks",
	  { "--placement=pp5", "--original_head_offload=2" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_head_given_layout_refused",
	  { "--placement=pp5", DUMP_R5_LAYOUT_WORD,
	    "--original_head_offload=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  true,
	  false,
	  0 },
	{ "pp5_head_banks_multiple",
	  { "--placement=pp5", "--concurrency=multiple",
	    "--original_head_offload=2" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_relaxed",
	  { "--placement=pp5", "--numerics=relaxed", "--cmp_order=relaxed" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_relaxed_admitted",
	  { "--placement=pp5", "--numerics=relaxed", "--cmp_order=relaxed" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_ADMITTED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	/* an A4NX layer has no scales for the relaxed order to read, only the PRO's original layers have */
	{ "pp5_a4nx_relaxed",
	  { "--placement=pp5_a4nx", "--numerics=relaxed",
	    "--cmp_order=relaxed" },
	  DS41F_TEST_MODEL_V41_CHANGE_HYBRID,
	  DUMP_FOLDS_ADMITTED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_index_keys_fp4",
	  { "--placement=pp5", "--index_keys_fp4=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_context_131072",
	  { "--placement=pp5", "--context_tokens=131072" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_pro_emulation",
	  { "--placement=pp5", "--pro_emulation=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_one_session_decode_512",
	  { "--placement=pp5", "--session_slots=1",
	    "--prefill_decode_rows=512" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_decode_768",
	  { "--placement=pp5", "--prefill_decode_rows=768" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_ladder_halves",
	  { "--placement=pp5", "--prefill_ladder_halves=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "pp5_chunk_512",
	  { "--placement=pp5", "--prefill_chunk_rows=512" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "tp4_pro",
	  { "--placement=tp4_pro" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  true,
	  false,
	  false,
	  0 },
	{ "tp4_pro_attention_owner",
	  { "--placement=tp4_pro", "--tp_attention_owner=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "tp4_pro_bf16",
	  { "--placement=tp4_pro", "--numerics=relaxed", "--tp_wire_bf16=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "tp4_pro_original_batch",
	  { "--placement=tp4_pro", "--original_batch=1", "--pipeline_steps=1",
	    "--batch_rows=48", "--batch_verifiers=8", "--session_slots=8",
	    "--batch_context_slabs=1", "--batch_core_once=0",
	    "--exl3_wide_entry=0", "--tp_split_overlap=0",
	    "--batch_draft_wide=0" },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "tp2_pp2_pro",
	  { "--placement=tp2_pp2_pro", "--numerics=relaxed", TP2_OPTIONS },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  true,
	  false,
	  false,
	  0 },
	{ "tp2_single_single_pro",
	  { "--placement=tp2_single_single_pro", "--numerics=relaxed",
	    TP2_OPTIONS },
	  DS41F_TEST_MODEL_V41_CHANGE_NONE,
	  DUMP_FOLDS_REFUSED,
	  false,
	  true,
	  false,
	  false,
	  0 },
	/* images on a TP split: the encoder and the ranks' rows behind the text arenas, an image variant a program */
	{ "tp4_fitq_images",
	  { "--placement=tp4_fitq", "--tp_images=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "tp4_exl3",
	  { "--placement=tp4_exl3" },
	  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	  DUMP_FOLDS_REFUSED,
	  false,
	  true,
	  false,
	  false,
	  0 },
	/* the n-gram kernels' matrix a stream a rank, thin and BATCH */
	{ "tp4_exl3_engram_split",
	  { "--placement=tp4_exl3", "--tp_engram_split=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	  DUMP_FOLDS_REFUSED,
	  false,
	  true,
	  false,
	  false,
	  0 },
	{ "tp4_exl3_multiple_engram_split",
	  { "--placement=tp4_exl3", "--concurrency=multiple", DUMP_BATCH_SLOTS,
	    "--tp_engram_split=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "tp4_fitq_images_engram_split",
	  { "--placement=tp4_fitq", "--tp_images=1", "--tp_engram_split=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	/* the token embedding in host memory, BATCH */
	{ "tp4_exl3_multiple_embedding_in_host",
	  { "--placement=tp4_exl3", "--concurrency=multiple", DUMP_BATCH_SLOTS,
	    "--tp_embedding_in_host=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	/* the pooled layers' keys shared by the cards, at the 1M context's form and BATCH */
	{ "tp4_exl3_key_shares",
	  { "--placement=tp4_exl3", "--context_tokens=1048576",
	    "--tp_index_key_shares=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	{ "tp4_exl3_multiple_key_shares",
	  { "--placement=tp4_exl3", "--concurrency=multiple", DUMP_BATCH_SLOTS,
	    "--tp_index_key_shares=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
	/* the prompts' INT8 products on a mul1 map */
	{ "tp4_exl3_int8_prompts",
	  { "--placement=tp4_exl3", "--exl3_prefill_form=1" },
	  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	  DUMP_FOLDS_REFUSED,
	  false,
	  false,
	  false,
	  false,
	  0 },
};

/* TP4_FITQ's cases of one suh a layer (--fitq_layer_input_scales=1, the default): the published maps' forms (K3
 * throughout; the hybrid with original layers) and a layer of two width pairs, at each expert rotation, chunk width and
 * context a serve of them takes */
static const struct suh_map {
	const char *name;
	enum ds41f_test_mixed_defect map;
} suh_maps[] = { { "k3", DS41F_TEST_MIXED_ONE_PAIR },
		 { "hybrid", DS41F_TEST_MIXED_HYBRID },
		 { "two_pairs", DS41F_TEST_MIXED_TWO_PAIRS } };
static const char *const suh_rotations[] = { "--exl3_expert_rotation=2",
					     "--exl3_expert_rotation=3" };
static const char *const suh_rows[] = { "--wide_rows=1024",
					"--wide_rows=2048" };
static const char *const suh_contexts[] = { "--context_tokens=32768",
					    "--context_tokens=1048576" };
#define DUMP_SUH_MOST_CASES                                                  \
	(COUNT_OF(suh_maps) * COUNT_OF(suh_rotations) * COUNT_OF(suh_rows) * \
	 COUNT_OF(suh_contexts))

/* FITQ 2.0's cases: each of its splits as it starts, at the 1M context's form, with one call of the experts a chunk
 * (2,048 rows: the long tiles' launches), with the map's dense matrices and with a part of them, on the plain launches,
 * for several users; TP4's with its last four layers original, at the rotation four ways by layer (several users' set)
 * and three ways; PP5's with the map's routed experts below its first original layer and in every layer, and in the
 * relaxed CMP order, whose folds are the original layers' and tensors' alone; PP4_FITQ2's on its own cuts, by the
 * map's bits a weight */
static const struct fitq2_map {
	const char *name, *placement;
	const char *options[DUMP_FITQ2_MOST_WORDS];
	uint32_t map;
	bool grid;
	enum dump_folds folds;
} fitq2_maps[] = {
	{ "tp4_fitq2",
	  "--placement=tp4_fitq2",
	  { NULL },
	  0u,
	  true,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_1m",
	  "--placement=tp4_fitq2",
	  { "--context_tokens=1048576", "--exl3_expert_rotation=3",
	    "--wide_rows=1024", "--tp_router_gather_rows=512" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_one_call",
	  "--placement=tp4_fitq2",
	  { "--tp_split_overlap=6", "--wide_rows=2048" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_dense",
	  "--placement=tp4_fitq2",
	  { "--fitq2_dense=1" },
	  DS41F_TEST_FITQ2_DENSE,
	  true,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_narrower",
	  "--placement=tp4_fitq2",
	  { "--fitq2_dense=2" },
	  DS41F_TEST_FITQ2_DENSE | DS41F_TEST_FITQ2_NARROWER,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_plain",
	  "--placement=tp4_fitq2",
	  { "--fitq2_fast=0" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_multiple",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_split_tail",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--context_tokens=1048576",
	    "--wide_rows=2048", "--tp_split_least_rows=448" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_large_guarded",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--context_tokens=1048576",
	    "--wide_rows=4096", "--session_slots=4", "--prefill_thin_tail=2",
	    "--prefill_ladder_1536=2", "--prefill_pairs=1" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_guarded",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--context_tokens=1048576",
	    "--wide_rows=2048", "--session_slots=4", "--prefill_thin_tail=2",
	    "--prefill_ladder_1536=2", "--prefill_pairs=1" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_pairs",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--context_tokens=1048576",
	    "--wide_rows=2048", "--session_slots=4", "--prefill_pairs=1" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_one_tail",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--context_tokens=1048576",
	    "--wide_rows=2048", "--session_slots=1", "--prefill_thin_tail=2",
	    "--exactness=fast", "--prefill_fast_math=17",
	    "--prefill_join_tail=0", "--prefill_pairs=1",
	    "--prefill_ladder_1536=2" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_batch_tail",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--context_tokens=1048576",
	    "--wide_rows=2048", "--session_slots=4", "--prefill_thin_tail=2" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_chunk_steps",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--fitq2_fast=3" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_large_split",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--tp_engram_split=1", "--wide_rows=4096",
	    "--tp_router_gather_rows=4096", "--exl3_expert_rotation=4",
	    "--prompt_products=25", "--fitq2_fast=239",
	    "--tp_split_overlap=5" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_engram_split",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--tp_engram_split=1" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_embedding_in_host",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--tp_embedding_in_host=1" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_join",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--wide_rows=2048",
	    "--prefill_join_tail=1" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_padded",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--wide_rows=2048",
	    "--prefill_join_tail=2" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_upper",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--wide_rows=4096",
	    "--tp_router_gather_rows=4096", "--tp_engram_split=1",
	    "--prompt_products=25", "--tp_chunk_kernels=15",
	    "--tp_split_overlap=5", "--exl3_expert_rotation=4",
	    "--fitq2_fast=239", "--prefill_join_tail=3" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_upper_images",
	  "--placement=tp4_fitq2",
	  { "--concurrency=single", "--wide_rows=4096", "--prefill_join_tail=3",
	    "--tp_images=1", "--tp_full_split_overlap=5" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_upper_single",
	  "--placement=tp4_fitq2",
	  { "--wide_rows=4096", "--tp_router_gather_rows=4096",
	    "--tp_engram_split=1", "--prompt_products=25",
	    "--tp_chunk_kernels=15", "--tp_split_overlap=5",
	    "--exl3_expert_rotation=4", "--fitq2_fast=239",
	    "--prefill_join_tail=3" },
	  DS41F_TEST_FITQ2_EVERY_PAIR,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_key_shares",
	  "--placement=tp4_fitq2",
	  { "--concurrency=multiple", "--tp_index_key_shares=1" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_dense_engram_split",
	  "--placement=tp4_fitq2",
	  { "--fitq2_dense=1", "--tp_engram_split=1" },
	  DS41F_TEST_FITQ2_DENSE,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_original",
	  "--placement=tp4_fitq2",
	  { DUMP_TP4_FITQ2_ORIGINAL_WORD, "--concurrency=multiple" },
	  DS41F_TEST_FITQ2_ORIGINAL_FROM(DUMP_TP4_FITQ2_ORIGINAL_FIRST),
	  true,
	  DUMP_FOLDS_REFUSED },
	{ "tp4_fitq2_original_three_ways",
	  "--placement=tp4_fitq2",
	  { DUMP_TP4_FITQ2_ORIGINAL_WORD, "--exl3_expert_rotation=3" },
	  DS41F_TEST_FITQ2_ORIGINAL_FROM(DUMP_TP4_FITQ2_ORIGINAL_FIRST),
	  true,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2",
	  "--placement=pp5_fitq2",
	  { NULL },
	  DS41F_TEST_FITQ2_ORIGINAL_FROM(DUMP_PP5_FITQ2_ORIGINAL_FIRST),
	  true,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2_taper",
	  "--placement=pp5_fitq2",
	  { "--prefill_taper=1" },
	  DS41F_TEST_FITQ2_ORIGINAL_FROM(DUMP_PP5_FITQ2_ORIGINAL_FIRST),
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2_every_layer",
	  "--placement=pp5_fitq2",
	  { "--fitq2_original_from=40" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2_dense",
	  "--placement=pp5_fitq2",
	  { "--fitq2_original_from=40", "--fitq2_dense=1" },
	  DS41F_TEST_FITQ2_DENSE,
	  true,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2_narrower",
	  "--placement=pp5_fitq2",
	  { "--fitq2_original_from=40", "--fitq2_dense=2" },
	  DS41F_TEST_FITQ2_DENSE | DS41F_TEST_FITQ2_NARROWER,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2_plain",
	  "--placement=pp5_fitq2",
	  { "--fitq2_original_from=40", "--fitq2_fast=0" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2_multiple",
	  "--placement=pp5_fitq2",
	  { "--fitq2_original_from=40", "--concurrency=multiple" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2_ladder_halves",
	  "--placement=pp5_fitq2",
	  { "--prefill_ladder_halves=1" },
	  DS41F_TEST_FITQ2_ORIGINAL_FROM(DUMP_PP5_FITQ2_ORIGINAL_FIRST),
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2_relaxed",
	  "--placement=pp5_fitq2",
	  { "--numerics=relaxed" },
	  DS41F_TEST_FITQ2_ORIGINAL_FROM(DUMP_PP5_FITQ2_ORIGINAL_FIRST),
	  false,
	  DUMP_FOLDS_ADMITTED },
	{ "pp5_fitq2_relaxed_refused",
	  "--placement=pp5_fitq2",
	  { "--numerics=relaxed" },
	  DS41F_TEST_FITQ2_ORIGINAL_FROM(DUMP_PP5_FITQ2_ORIGINAL_FIRST),
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "pp5_fitq2_relaxed_every_layer",
	  "--placement=pp5_fitq2",
	  { "--fitq2_original_from=40", "--numerics=relaxed" },
	  0u,
	  false,
	  DUMP_FOLDS_ADMITTED },
	{ "pp5_fitq2_relaxed_dense",
	  "--placement=pp5_fitq2",
	  { "--fitq2_original_from=40", "--fitq2_dense=1",
	    "--numerics=relaxed" },
	  DS41F_TEST_FITQ2_DENSE,
	  false,
	  DUMP_FOLDS_ADMITTED },
	{ "pp5_fitq2_fast_numerics",
	  "--placement=pp5_fitq2",
	  { "--numerics=fast" },
	  DS41F_TEST_FITQ2_ORIGINAL_FROM(DUMP_PP5_FITQ2_ORIGINAL_FIRST),
	  false,
	  DUMP_FOLDS_ADMITTED },
	{ "pp4_fitq2",
	  "--placement=pp4_fitq2",
	  { NULL },
	  0u,
	  true,
	  DUMP_FOLDS_REFUSED },
	{ "pp4_fitq2_wide",
	  "--placement=pp4_fitq2",
	  { NULL },
	  EXL3_FITQ2_FQ4,
	  false,
	  DUMP_FOLDS_REFUSED },
	{ "pp4_fitq2_single",
	  "--placement=pp4_fitq2",
	  { "--concurrency=single", "--wide_rows=2048" },
	  0u,
	  false,
	  DUMP_FOLDS_REFUSED },
};

/* The grid's WIDE and FULL rows: the engine start's ladder, its tails and thin tails, and the wide rows it takes */
static const uint32_t chunk_rows[] = { 16,   24,   32,	 40,   48,  56,	 64,
				       128,  256,  320,	 448,  512, 768, 1024,
				       1280, 1536, 1792, 2048, 4096 };

static int failures;
static bool is_dumped, is_raw, counts;
static struct backend_operations
	machine; /* the workstation's cards as the CUDA backend numbers them */

static void failed(const char *what, result_status status)
{
	(void)fprintf(stderr, "FAILED: %s: %s\n", what, status_text(status));
	failures++;
}

/* One canonical section: its name, card (or DUMP_NO_CARD), byte count and SHA-256, or with --raw its bytes. */
static void section(const char *name, uint32_t card, const void *bytes,
		    size_t count)
{
	if (!is_dumped)
		return;
	if (card != DUMP_NO_CARD)
		(void)printf("  %s %" PRIu32 " %zu ", name, card, count);
	else
		(void)printf("  %s %zu ", name, count);
	unsigned char digest[SHA256_DIGEST_BYTES];
	const result_status status =
		sha256_of(count == 0 ? "" : bytes, count, digest);
	if (is_raw && count != 0 && fwrite(bytes, 1, count, stdout) != count)
		failed("a section could not be written",
		       STATUS_INVALID_ARGUMENT);
	for (uint32_t index = 0;
	     !is_raw && status == STATUS_OK && index < SHA256_DIGEST_BYTES;
	     index++)
		(void)printf("%02x", (unsigned int)digest[index]);
	if (status != STATUS_OK)
		failed("a section's digest", status);
	(void)putchar('\n');
}

/* A record's fields one after another, each its own bytes: never a padded struct whole */
struct canonical {
	unsigned char *bytes;
	size_t count, capacity;
};

static void put(struct canonical *own, const void *bytes, size_t count)
{
	if (own->count + count > own->capacity) {
		const size_t capacity = (own->count + count) * DUMP_GROWTH;
		unsigned char *const grown = realloc(own->bytes, capacity);
		if (grown == NULL) {
			failed("a section's bytes", STATUS_OUT_OF_MEMORY);
			return;
		}
		own->bytes = grown;
		own->capacity = capacity;
	}
	(void)memcpy(own->bytes + own->count, bytes, count);
	own->count += count;
}
#define PUT(own, field) put((own), &(field), sizeof(field))

/* The section of what own holds, which then starts empty */
static void canonical_section(struct canonical *own, const char *name,
			      uint32_t card)
{
	section(name, card, own->bytes, own->count);
	own->count = 0;
}

static void tensor_put(struct canonical *own, const struct ds41f_tensor *tensor)
{
	PUT(own, tensor->stored);
	PUT(own, tensor->shape);
	const uint32_t format = (uint32_t)tensor->weight_format;
	PUT(own, format);
	PUT(own, tensor->card);
	PUT(own, tensor->fold_reference);
}

static void card_put(struct canonical *own, const struct ds41f_card *card)
{
	PUT(own, card->array_offset);
	PUT(own, card->expert_table_offset);
	PUT(own, card->selection_offset);
	PUT(own, card->ring_offset);
	PUT(own, card->checkpoint_offset);
	PUT(own, card->compressor_offset);
	PUT(own, card->pool_offset);
	PUT(own, card->key_tiles_offset);
	PUT(own, card->state_offset);
	PUT(own, card->arena_byte_count);
	PUT(own, card->official_scratch_offset);
	PUT(own, card->front_scratch_offset);
	PUT(own, card->exl3_scratch_offset);
	PUT(own, card->exl3_tc_workspace);
	PUT(own, card->exl3_tcp_workspace);
	PUT(own, card->producer_arrivals_offset);
	PUT(own, card->slots_byte_count);
	PUT(own, card->image_byte_count);
	const uint32_t has_image = card->image != NULL ? 1u : 0u;
	PUT(own, has_image);
	PUT(own, card->layers);
	PUT(own, card->holders);
	PUT(own, card->engram_tables);
	PUT(own, card->slot_count);
	/* the zero word that ended a card before moe_rows_slots took its place: the card section's bytes as before, so
	 * a dump stays comparable with the earlier epochs' */
	const uint32_t former_reserved_zero = 0;
	PUT(own, former_reserved_zero);
	/* only where a layer keeps its suh once: the other cards' bytes as before */
	bool keeps_suh = false;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++)
		keeps_suh = keeps_suh || card->layer_scales_offset[layer] != 0;
	if (keeps_suh)
		PUT(own, card->layer_scales_offset);
}

/* A plan field by field: its scalars, tensors, per-layer tables, tower, head and cards, and each card's image bytes */
static void plan_dump(const char *label, uint32_t index,
		      const struct ds41f_plan *own_plan, struct canonical *own)
{
	if (is_dumped)
		(void)printf("plan %s %" PRIu32 " cards %" PRIu32 "\n", label,
			     index, own_plan->card_count);
	PUT(own, own_plan->limits);
	PUT(own, own_plan->expert_matrix_offsets);
	PUT(own, own_plan->expert_byte_count);
	PUT(own, own_plan->slot_byte_count);
	PUT(own, own_plan->embedding_card);
	PUT(own, own_plan->result_card);
	PUT(own, own_plan->card_count);
	PUT(own, own_plan->pool_records);
	if (own_plan->key_records !=
	    0) /* a plan of FP16 keys keeps the digest of an epoch without the knob */
		PUT(own, own_plan->key_records);
	PUT(own, own_plan->chunk_attention_arrays);
	canonical_section(own, "plan_scalars", DUMP_NO_CARD);
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++)
		for (uint32_t tensor = 0; tensor < DS41F_TENSOR_LAYER_COUNT;
		     tensor++)
			tensor_put(own,
				   &own_plan->layer_tensors[layer][tensor]);
	for (uint32_t tensor = 0; tensor < DS41F_TENSOR_GLOBALS; tensor++)
		tensor_put(own, &own_plan->globals[tensor]);
	for (uint32_t tensor = 0; tensor < DS41F_TENSOR_DRAFT_GLOBALS; tensor++)
		tensor_put(own, &own_plan->draft_globals[tensor]);
	canonical_section(own, "tensors", DUMP_NO_CARD);
	PUT(own, own_plan->experts);
	PUT(own, own_plan->expert_tables);
	PUT(own, own_plan->host_expert_offsets);
	PUT(own, own_plan->host_expert_count);
	uint32_t gate_bits
		[DS41F_WALK_LAYERS]; /* the canonical text's: a layer's first pair, 0 for no map's */
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++)
		gate_bits[layer] = ds41f_exl3_pair_bits(own_plan, layer, 0,
							DS41F_TENSOR_GATE);
	PUT(own, gate_bits);
	PUT(own, own_plan->expert_folds_admitted);
	PUT(own, own_plan->pool_session_bytes);
	PUT(own, own_plan->key_session_bytes);
	PUT(own, own_plan->layer_card);
	canonical_section(own, "layers", DUMP_NO_CARD);
	const struct ds41f_model_vision *const vision = &own_plan->vision;
	PUT(own, vision->weights);
	PUT(own, vision->router_bias);
	PUT(own, vision->patches);
	PUT(own, vision->scratch);
	PUT(own, vision->encoded);
	PUT(own, vision->session_embeddings);
	PUT(own, vision->session_metadata);
	PUT(own, vision->session_embedding_stride);
	PUT(own, vision->text_arena_bytes);
	PUT(own, vision->enabled);
	canonical_section(own, "vision", DUMP_NO_CARD);
	const struct ds41f_original_head *const head = &own_plan->original_head;
	PUT(own, head->cards);
	PUT(own, head->enabled);
	PUT(own, head->connected);
	PUT(own, head->initialised);
	PUT(own, head->bank_count);
	canonical_section(own, "head", DUMP_NO_CARD);
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
		card_put(own, &own_plan->cards[card]);
	canonical_section(own, "cards", DUMP_NO_CARD);
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
		if (own_plan->cards[card].image != NULL)
			section("image", card, own_plan->cards[card].image,
				(size_t)own_plan->cards[card].image_byte_count);
}

static void jobs_put(struct canonical *own, const struct tp_load_job *jobs,
		     uint32_t count)
{
	for (uint32_t index = 0; jobs != NULL && index < count; index++) {
		const struct tp_load_job *const job = &jobs[index];
		PUT(own, job->tensor_index);
		PUT(own, job->card);
		PUT(own, job->destination_offset);
		const uint32_t mode = (uint32_t)job->mode,
			       format = (uint32_t)job->shard.description.format;
		PUT(own, mode);
		PUT(own, job->reserved_zero);
		PUT(own, format);
		PUT(own, job->shard.description.source_shape);
		PUT(own, job->shard.description.first_output);
		PUT(own, job->shard.description.output_count);
		PUT(own, job->shard.description.first_input);
		PUT(own, job->shard.description.input_count);
		PUT(own, job->shard.shard_shape);
		PUT(own, job->shard.source_byte_count);
		PUT(own, job->shard.shard_byte_count);
	}
}

/* A TP stage: its plan, then its own ranges, counts, load plan, jobs and channels field by field */
static void stage_dump(uint32_t card, const struct ds41f_tp2_stage_plan *stage,
		       struct canonical *own)
{
	plan_dump("stage", card, stage->model, own);
	PUT(own, stage->compact);
	PUT(own, stage->exact_hidden);
	PUT(own, stage->exact_sums);
	PUT(own, stage->dense_input);
	PUT(own, stage->index_scores);
	PUT(own, stage->index_rows);
	PUT(own, stage->sampler_exchange);
	PUT(own, stage->sampler_peers);
	PUT(own, stage->sampler_settings);
	PUT(own, stage->sampler_settings_peers);
	PUT(own, stage->draft_area);
	PUT(own, stage->draft_peers);
	PUT(own, stage->draft_counters);
	PUT(own, stage->batch_results);
	PUT(own, stage->batch_logits);
	PUT(own, stage->batch_rounds);
	PUT(own, stage->batch_drafts);
	PUT(own, stage->batch_rows);
	PUT(own, stage->exl3_tc_workspace);
	PUT(own, stage->exl3_tcp_workspace);
	PUT(own, stage->exl3_tail_workspace);
	PUT(own, stage->trunk_mma_partials);
	PUT(own, stage->trunk_mma_set_partials);
	PUT(own, stage->router_partials);
	PUT(own, stage->exl3_shards);
	PUT(own, stage->tensor_payload_byte_count);
	PUT(own, stage->aligned_weight_byte_count);
	PUT(own, stage->base_state_byte_count);
	PUT(own, stage->communication_byte_count);
	PUT(own, stage->draft_embedding_byte_count);
	PUT(own, stage->external_pool_sources);
	PUT(own, stage->external_key_sources);
	PUT(own, stage->external_selection_groups);
	PUT(own, stage->job_count);
	PUT(own, stage->channel_count);
	PUT(own, stage->channel_rows);
	PUT(own, stage->ring_rows);
	PUT(own, stage->external_draft_embedding);
	PUT(own, stage->vision_excluded);
	PUT(own, stage->sampler_entry);
	PUT(own, stage->load.description.job_count);
	PUT(own, stage->load.description.card_count);
	PUT(own, stage->load.description.card_arena_byte_count);
	PUT(own, stage->load.description.maximum_extent_byte_count);
	PUT(own, stage->load.source_workspace_byte_count);
	PUT(own, stage->load.output_workspace_byte_count);
	canonical_section(own, "stage", card);
	jobs_put(own, stage->jobs, stage->job_count);
	canonical_section(own, "stage_jobs", card);
	for (uint32_t index = 0;
	     stage->channels != NULL && index < stage->channel_count; index++) {
		const struct ds41f_tp2_stage_channel *const channel =
			&stage->channels[index];
		PUT(own, channel->collective.arguments);
		PUT(own, channel->collective.arena_byte_count);
		PUT(own, channel->layer);
		PUT(own, channel->site);
		PUT(own, channel->ring_offset);
		PUT(own, channel->ring_bank_bytes);
		PUT(own, channel->ring_row_bytes);
		PUT(own, channel->dense_ring_offset);
		PUT(own, channel->dense_ring_bank_bytes);
	}
	canonical_section(own, "stage_channels", card);
}

/* detail: a text program's BATCH verifiers, a bank program's bank */
static void program_dump(const char *label, enum program_kind kind,
			 uint32_t rows, uint32_t detail, result_status status,
			 const struct execution_program *program,
			 const struct step_companion_program *companions)
{
	if (is_dumped)
		(void)printf("program %s kind %u rows %" PRIu32
			     " detail %" PRIu32 ": %s\n",
			     label, (unsigned int)kind, rows, detail,
			     status_text(status));
	if (status != STATUS_OK || program == NULL)
		return;
	const uint32_t scalars[] = {
		program->card_count,	      program->segment_count,
		program->hand_off_count,      program->row_count,
		program->result_card,	      program->expert_pause_count,
		program->host_expert_count,   (uint32_t)program->kind,
		program->lease_count,	      program->session_range_count,
		program->front_segment_count, program->cone_rows,
		program->checkpoint_count,    program->draft_segment_first
	};
	section("scalars", DUMP_NO_CARD, scalars, sizeof(scalars));
	section("limits", DUMP_NO_CARD, &program->limits,
		sizeof(program->limits));
	section("leases", DUMP_NO_CARD, program->leases,
		(size_t)program->lease_count * sizeof(*program->leases));
	section("checkpoints", DUMP_NO_CARD, program->checkpoints,
		(size_t)program->checkpoint_count *
			sizeof(*program->checkpoints));
	section("segments", DUMP_NO_CARD, program->segments,
		(size_t)program->segment_count * sizeof(*program->segments));
	section("hand_offs", DUMP_NO_CARD, program->hand_offs,
		(size_t)program->hand_off_count * sizeof(*program->hand_offs));
	section("expert_pauses", DUMP_NO_CARD, program->expert_pauses,
		(size_t)program->expert_pause_count *
			sizeof(*program->expert_pauses));
	section("host_experts", DUMP_NO_CARD, program->host_expert_offsets,
		(size_t)program->host_expert_count *
			sizeof(*program->host_expert_offsets));
	section("session_ranges", DUMP_NO_CARD, program->session_ranges,
		(size_t)program->session_range_count *
			sizeof(*program->session_ranges));
	for (uint32_t card = 0; card < program->card_count; card++) {
		const struct program_card_record *const own =
			&program->cards[card];
		const uint64_t offsets[] = {
			own->arena_byte_count,	 own->step_offset,
			own->session_offset,	 own->result_offset,
			own->logits_offset,	 own->streams_offset,
			own->carried_pre_offset, own->engram_rows_offset,
			own->engram_tables,	 own->launch_count,
			own->view_count,	 own->round_offset
		};
		section("card", card, offsets, sizeof(offsets));
		section("views", card, own->views,
			(size_t)own->view_count * sizeof(*own->views));
		section("launches", card, own->launches,
			(size_t)own->launch_count * sizeof(*own->launches));
	}
	if (companions == NULL)
		return;
	const uint64_t companion_scalars[] = {
		companions->pair_count, companions->reserved_zero,
		companions->arithmetic_identity,
		companions->program == program ? 1u : 0u
	};
	section("companions", DUMP_NO_CARD, companion_scalars,
		sizeof(companion_scalars));
	section("pairs", DUMP_NO_CARD, companions->pairs,
		(size_t)companions->pair_count * sizeof(*companions->pairs));
}

/* The loader may already have registered kernels before any of these
 * programs. Check the cumulative occupancy, even without --dump. */
#define DUMP_KERNEL_RESERVE 32u
static void kernels_dump(const char *name,
			 struct device_card *const *stand_in_cards)
{
	if (counts)
		(void)fprintf(stderr, "kernels %s", name);
	for (uint32_t card = 0; card < card_count; card++) {
		struct test_host_memory_backend_kernel kernel;
		uint32_t handle = 0;
		while (stand_in_cards[card] != NULL &&
		       test_host_memory_backend_kernel_of(card, handle,
							  &kernel)) {
			if (is_dumped)
				(void)printf("kernel %" PRIu32 " %" PRIu32
					     " %s %s %" PRIu32 "\n",
					     card, handle,
					     kernel.kernel_file_name,
					     kernel.function_name,
					     kernel.argument_byte_count);
			handle++;
		}
		if (counts)
			(void)fprintf(stderr, " %" PRIu32, handle);
		if (handle > BACKEND_MAXIMUM_KERNELS - DUMP_KERNEL_RESERVE)
			failed("kernel table reserve", STATUS_UNSUPPORTED);
	}
	if (counts)
		(void)fputc('\n', stderr);
}

/* The workstation as the CUDA backend sees it: five cards, the PRO at DUMP_MACHINE_PRO, roomy memory */
MUST_CHECK static result_status machine_card_count(uint32_t *card_count_out)
{
	*card_count_out = DUMP_MACHINE_CARDS;
	return STATUS_OK;
}

MUST_CHECK static result_status
machine_card_describe(uint32_t ordinal,
		      struct card_description_record *description_out)
{
	if (ordinal >= DUMP_MACHINE_CARDS)
		return STATUS_INVALID_ARGUMENT;
	const bool pro = ordinal == DUMP_MACHINE_PRO;
	*description_out = (struct card_description_record){
		.arithmetic_class = pro ? ARITHMETIC_CLASS_SM_120 :
					  ARITHMETIC_CLASS_SM_80,
		.memory_total_bytes = DUMP_ROOMY_BYTES,
		.memory_free_bytes = DUMP_ROOMY_BYTES,
		.memory_reserved_bytes = BACKEND_CUDA_MEMORY_RESERVED_BYTES
	};
	(void)memcpy(description_out->name, pro ? pro_name : cmp_name,
		     pro ? sizeof(pro_name) : sizeof(cmp_name));
	return STATUS_OK;
}

/* The cli's plan (PP5's, or a TP split's canonical) as DeepSeek's, whose fields the dump reads and sets */
static struct ds41f_plan *cli_plan(void)
{
	return (void *)plan;
}

/* The tower registered on the plan as ds41f_vision_program_test registers it, behind the text arena of card 0; its
 * router biases are dummy ranges of another F32 tensor (no model extent is read). */
MUST_CHECK static result_status vision_register(void)
{
	struct ds41f_plan *const made_plan = cli_plan();
	const uint64_t text_arena = made_plan->cards[0].arena_byte_count;
	uint64_t arena_end = 0;
	made_plan->vision.enabled = true;
	const result_status status = ds41f_model_vision_arena(
		&made_plan->vision, 0, &made_plan->limits, text_arena,
		&arena_end);
	made_plan->cards[0].arena_byte_count = arena_end;
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
		const uint64_t offset =
			made_plan
				->layer_tensors[layer]
					       [DS41F_TENSOR_ATTENTION_MIX]
				.stored.byte_offset;
		made_plan->vision.router_bias[layer] = (struct linear_range){
			(offset + DS41F_VISION_ALIGNMENT - 1u) /
				DS41F_VISION_ALIGNMENT * DS41F_VISION_ALIGNMENT,
			DS41F_ROUTER_ROW_BYTES
		};
	}
	return status;
}

/* Relaxed CMP order's folds as load admits them (no scale is read): every E4M3-scaled trunk tensor at the reference
 * fold (ds41f_program_dump_test's), every layer's routed experts where expert_folds_prepare checks them */
static void folds_admit(void)
{
	struct ds41f_plan *const made_plan = cli_plan();
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
		for (uint32_t index = 0; index < DS41F_TENSOR_LAYER_COUNT;
		     index++)
			if (made_plan->layer_tensors[layer][index]
				    .weight_format == WEIGHT_FORMAT_E4M3_SCALED)
				made_plan->layer_tensors[layer][index]
					.fold_reference =
					RELAXED_FOLD_REFERENCE;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++)
		made_plan->expert_folds_admitted[layer] =
			!ds41f_exl3_layer(made_plan, layer) &&
			made_plan->experts[layer].byte_count != 0 &&
			made_plan->host_expert_count[layer] == 0;
}

/* PP5's plan as run_program makes it: the layout text (or the fill), the plan (with the tower behind card 0's text
 * arena where the pack has one, where plan_create puts it), grown by plan_grown (the head offload). */
MUST_CHECK static result_status
pipeline_plan(const struct model_program_operations *model,
	      const struct program_limits *limits, bool tower)
{
	const uint32_t unit_count = pack_header_of(pack)->unit_count;
	uint64_t budgets[BACKEND_MAXIMUM_CARDS] = { 0 };
	for (uint32_t card = 0; card < card_count; card++)
		budgets[card] = DUMP_ROOMY_BYTES;
	uint32_t *const card_of_unit =
		calloc(unit_count, sizeof(*card_of_unit));
	uint32_t on_demand_units = 0;
	struct load_layout *plan_layout = NULL;
	/* four cards: the axis rows' layout is of five, and the start takes the split's own for the map */
	const result_status laid = gpu_splits[execution_placement].card_count ==
						   MACHINE_CMP_CARDS ?
					   map_layout_as_needed(pack, NULL) :
					   STATUS_OK;
	const char *const tower_end =
		layout_text != NULL &&
				strncmp(layout_text, vision_statement,
					sizeof(vision_statement) - 1u) == 0 ?
			strstr(layout_text, "; ") :
			NULL;
	const char *const text = tower_end != NULL ? tower_end + strlen("; ") :
						     layout_text;
	result_status status =
		laid != STATUS_OK ?
			laid :
		card_of_unit == NULL ?
			STATUS_OUT_OF_MEMORY :
		text != NULL ?
			placement_from_layout_text(pack, text, budgets,
						   card_count, unit_count,
						   card_of_unit) :
			placement_fill_in_order(pack, budgets, card_count,
						unit_count, card_of_unit,
						&on_demand_units);
	if (status == STATUS_OK)
		status = load_layout_create(pack, card_of_unit, unit_count,
					    card_count, &plan_layout);
	struct model_plan *made = NULL;
	if (status == STATUS_OK)
		status = model->plan_create(pack, plan_layout, limits, &made);
	if (status == STATUS_OK)
		plan = made;
	if (status == STATUS_OK && tower)
		status = vision_register();
	if (status == STATUS_OK)
		status = plan_grown(plan);
	load_layout_destroy(plan_layout);
	free(card_of_unit);
	return status;
}

struct prepared {
	struct execution_program *programs[DUMP_MOST_PROGRAMS];
	struct execution_program *images[DUMP_MOST_PROGRAMS];
	struct step_companion_program companions[DUMP_MOST_PROGRAMS];
	uint32_t count;
};

/* A table of the next program's memory that counts as full from the start, so that the walk's first record of it finds
 * no room; TABLES_AS_THEY_ARE outside full_tables_refused. */
enum { TABLES_AS_THEY_ARE, FULL_SEGMENTS, FULL_HAND_OFFS, FULL_TABLES_END };
static uint32_t full_table;

/* The library's calloc for this program, and where full_table comes in: a prepare takes a program's memory from it. */
void *calloc(size_t count, size_t bytes)
{
	size_t total = 0;
	unsigned char *const block =
		__builtin_mul_overflow(count, bytes, &total) ? NULL :
							       malloc(total);
	if (block == NULL)
		return NULL;
	/* the compiler makes a calloc of a malloc and a memset it sees together */
	__asm__ volatile("" : : "r"(block) : "memory");
	memset(block, 0, total);
	if (full_table != TABLES_AS_THEY_ARE &&
	    total >= sizeof(struct ds41f_made_program)) {
		struct ds41f_made_program *const made = (void *)block;
		if (full_table == FULL_SEGMENTS)
			made->program.segment_count = DS41F_MOST_SEGMENTS;
		else
			made->program.hand_off_count = DS41F_MOST_HAND_OFFS;
		full_table = TABLES_AS_THEY_ARE;
	}
	return block;
}

/* A program that prepares, prepared again with each table full: refused, for a record of it would be lost. */
static void full_tables_refused(const struct serve_program_target *target,
				const struct serve_program *own,
				const struct execution_program *program)
{
	for (uint32_t table = FULL_SEGMENTS; table < FULL_TABLES_END; table++) {
		if (table == FULL_HAND_OFFS && program->hand_off_count == 0)
			continue;
		struct execution_program *again = NULL;
		struct step_companion_program companions = { 0 };
		full_table = table;
		const result_status status =
			serve_program_prepare(target, own, &again, &companions);
		if (full_table != TABLES_AS_THEY_ARE)
			failed("a program's memory comes from calloc",
			       STATUS_INVALID_ARGUMENT);
		full_table = TABLES_AS_THEY_ARE;
		if (status != STATUS_INVALID_ARGUMENT || again != NULL)
			failed(table == FULL_SEGMENTS ?
				       "refuse a program that lost a segment" :
				       "refuse a program that lost a hand-off",
			       status);
	}
}

/* Whether the case's last program is its first of that kind */
static bool is_first_of_kind(const struct prepared *made)
{
	const uint32_t last = made->count - 1u;
	for (uint32_t index = 0; index < last; index++)
		if (made->programs[index]->kind == made->programs[last]->kind)
			return false;
	return true;
}

/* One text program as the serve's start prepares it (serve_program_prepare); a must program that is refused fails
 * the case */
static void program_add(struct prepared *made,
			const struct serve_program_target *target,
			const struct serve_program *own, bool must)
{
	if (made->count == DUMP_MOST_PROGRAMS) {
		failed("more programs than the dump holds",
		       STATUS_OUT_OF_MEMORY);
		return;
	}
	struct execution_program **const program = &made->programs[made->count];
	struct step_companion_program *const companions =
		&made->companions[made->count];
	const result_status status =
		serve_program_prepare(target, own, program, companions);
	program_dump(own->rule == SERVE_PROGRAM_RULES ? "grid" : "text",
		     own->kind, own->rows, own->verifiers, status, *program,
		     target->tensor_programs != NULL ? companions : NULL);
	made->count += status == STATUS_OK ? 1u : 0u;
	if (status != STATUS_OK && must)
		failed("a program every serve of its split prepares", status);
	if (status == STATUS_OK && !is_dumped && is_first_of_kind(made))
		full_tables_refused(target, own, *program);
}

/* Whether the serve's list holds a program of kind and rows */
static bool listed(const struct serve_programs *chosen, enum program_kind kind,
		   uint32_t rows)
{
	for (uint32_t index = 0; index < chosen->count; index++)
		if (chosen->programs[index].kind == kind &&
		    chosen->programs[index].rows == rows)
			return true;
	return false;
}

/* The grid's programs the list does not hold: THIN of 1 to 8 rows, WIDE and FULL of chunk_rows, to the capacity */
static void grid_add(struct prepared *made,
		     const struct serve_program_target *target,
		     const struct serve_programs *chosen, uint32_t capacity)
{
	for (uint32_t rows = 1; rows <= LINEAR_MAXIMUM_ROWS && rows <= capacity;
	     rows++)
		if (!listed(chosen, PROGRAM_THIN, rows))
			program_add(made, target,
				    &(const struct serve_program){
					    PROGRAM_THIN, rows, 0,
					    SERVE_PROGRAM_RULES, 0 },
				    true);
	for (uint32_t kind = PROGRAM_WIDE; kind <= PROGRAM_FULL; kind++)
		for (uint32_t index = 0;
		     kind != PROGRAM_CONE && index < COUNT_OF(chunk_rows) &&
		     chunk_rows[index] <= capacity;
		     index++)
			if (!listed(chosen, (enum program_kind)kind,
				    chunk_rows[index]))
				program_add(
					made, target,
					&(const struct serve_program){
						(enum program_kind)kind,
						chunk_rows[index], 0,
						SERVE_PROGRAM_RULES, 0 },
					chunk_rows[index] ==
							STEP_WIDE_LEAST_ROWS ||
						chunk_rows[index] ==
							DUMP_SMOKE_CHUNK_ROWS);
}

/* A storage every byte of which is the same, so that all of a layer's suh are; not zero, which no suh is */
#define DUMP_STORAGE_BYTE 0x3c
MUST_CHECK static result_status
one_byte_describe(const struct storage_reader *opened,
		  struct storage_description *description_out)
{
	(void)opened;
	*description_out = (struct storage_description){
		.byte_count = pack_header_of(pack)->file_byte_count,
		.copy_count = 1,
		.block_alignment_bytes = DUMP_STORAGE_BLOCK_BYTES
	};
	return STATUS_OK;
}

MUST_CHECK static result_status
one_byte_read(const struct storage_reader *opened, uint32_t copy_index,
	      uint64_t byte_offset, void *destination, uint64_t byte_count)
{
	(void)opened;
	const uint64_t pack_bytes = pack_header_of(pack)->file_byte_count;
	if (copy_index != 0 || byte_offset > pack_bytes ||
	    byte_count > pack_bytes - byte_offset)
		return STATUS_INVALID_ARGUMENT;
	memset(destination, DUMP_STORAGE_BYTE, (size_t)byte_count);
	return STATUS_OK;
}

static const struct storage_operations_record one_byte_storage = {
	.name = "one byte",
	.reader_describe = one_byte_describe,
	.reader_read = one_byte_read
};

/* Whether a plan has a layer's order on the cards: a FITQ layer's suh last and its trellis repacked (the lane stream,
 * the split's default); every other layer's as the source */
static bool order_is(const struct ds41f_plan *own, uint32_t layer,
		     bool quantized)
{
	return own->exl3_order[layer].suh_last == (quantized ? 1u : 0u) &&
	       own->exl3_order[layer].lane_stream == (quantized ? 1u : 0u);
}

/* The plan of a one_suh case: every EXL3 layer keeps its suh once a card, at its own place on a card (not all cards
 * the same), and has its order on the cards on every plan; the layers marked as the load marks those whose suh all
 * match */
static void suh_plan_check(void)
{
	struct ds41f_tp2_model *const model = (void *)tensor_model;
	struct ds41f_plan *const canonical = model->canonical;
	uint32_t kept = 0, apart = 0;
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
		const bool quantized = ds41f_exl3_layer(canonical, layer);
		const uint64_t first =
			canonical->cards[0].layer_scales_offset[layer];
		for (uint32_t card = 0; card < card_count; card++) {
			const uint64_t place =
				canonical->cards[card]
					.layer_scales_offset[layer];
			if ((place != 0) != quantized)
				failed("a FITQ layer keeps one suh on every card, no other layer does",
				       STATUS_INVALID_ARGUMENT);
			if (!order_is(canonical, layer, quantized) ||
			    !order_is(model->views[card], layer, quantized) ||
			    !order_is(model->stages[card]->model, layer,
				      quantized))
				failed("a FITQ layer's order on the cards, every plan's",
				       STATUS_INVALID_ARGUMENT);
			kept += place != 0 ? 1u : 0u;
			apart += place != first ? 1u : 0u;
			model->views[card]->exl3_shared_suh[layer] = quantized;
			model->stages[card]->model->exl3_shared_suh[layer] =
				quantized;
		}
		canonical->exl3_shared_suh[layer] = quantized;
	}
	if (kept == 0 || apart == 0)
		failed("the cards keep their suh at places of their own",
		       STATUS_INVALID_ARGUMENT);
}

/* What a load finds in the norm in front of a FITQ 2.0 map's experts: here one step for each such layer */
static void step_floors_give(struct ds41f_plan *own)
{
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++)
		own->fitq2_step_floor[layer] =
			ds41f_fitq2_ffn(own, layer) ? DUMP_STEP_FLOOR : 0.0f;
}

/* step_floors_give for every plan of the split, as the load gives them */
static void split_floors_give(bool tensor)
{
	step_floors_give(cli_plan());
	const struct ds41f_tp2_model *const model =
		tensor ? (const void *)tensor_model : NULL;
	for (uint32_t card = 0; tensor && card < card_count; card++) {
		step_floors_give(model->views[card]);
		step_floors_give(model->stages[card]->model);
	}
}

/* Each TC MoE launch of a card's program names that card's suh of a layer, and the program names every FITQ layer's in
 * its walk (a wide one: the layers below the decoder's first) */
static void suh_launches_check(const struct execution_program *program)
{
	const struct ds41f_plan *const canonical = cli_plan();
	for (uint32_t card = 0; card < program->card_count; card++) {
		const uint64_t *const places =
			canonical->cards[card].layer_scales_offset;
		bool named[DS41F_LAYERS] = { false };
		bool all_known = true;
		for (uint32_t index = 0;
		     index < program->cards[card].launch_count; index++) {
			const struct kernel_launch *const launch =
				&program->cards[card].launches[index];
			struct test_host_memory_backend_kernel kernel;
			if (!test_host_memory_backend_kernel_of(
				    card, launch->kernel, &kernel))
				continue;
			uint64_t place = 0;
			if (strncmp(kernel.function_name, DUMP_TCP_ENTRIES,
				    strlen(DUMP_TCP_ENTRIES)) == 0)
				memcpy(&place,
				       launch->argument +
					       offsetof(struct exl3_tcp_record,
							gate_up_suh_offset),
				       sizeof(place));
			else if (strncmp(kernel.function_name, DUMP_TC_ENTRIES,
					 strlen(DUMP_TC_ENTRIES)) == 0)
				memcpy(&place,
				       launch->argument +
					       offsetof(struct exl3_tc_record,
							gate_up_suh_offset),
				       sizeof(place));
			else
				continue;
			uint32_t layer = 0;
			while (layer < DS41F_LAYERS &&
			       (places[layer] == 0 || places[layer] != place))
				layer++;
			all_known = all_known && layer < DS41F_LAYERS;
			if (layer < DS41F_LAYERS)
				named[layer] = true;
		}
		const uint32_t walked = program->kind == PROGRAM_WIDE ?
						DS41F_DECODER_FIRST_LAYER :
						DS41F_LAYERS;
		for (uint32_t layer = 0; layer < walked; layer++)
			all_known = all_known &&
				    named[layer] == (places[layer] != 0);
		if (!all_known)
			failed("a card's TC MoE launches name its own suh of each FITQ layer",
			       STATUS_INVALID_ARGUMENT);
	}
}

/* Every program's exchanges are the same on the cards of each tensor-parallel group of the split, in the same order: a
 * group is a stage's cards from its rank 0 on, and a card alone exchanges with none */
static void exchanges_check(const struct prepared *made)
{
	const struct ds41f_tp2_model *const split_model =
		(const void *)tensor_model;
	const uint32_t card_total = split_model->canonical->card_count;
	uint32_t compared = 0, most = 0;
	for (uint32_t first = 0; first < card_total; first++) {
		const struct ds41f_tp2_stage_plan *const stage =
			split_model->stages[first];
		const uint32_t ranks = stage->description.rank_count;
		uint32_t group[DS41F_TP4_RANKS];
		if (stage->description.rank != 0 || ranks < DS41F_TP2_RANKS)
			continue;
		for (uint32_t rank = 0; rank < ranks && rank < DS41F_TP4_RANKS;
		     rank++)
			group[rank] = first + rank;
		for (uint32_t index = 0; index < made->count + made->count;
		     index++) {
			const struct execution_program *const program =
				index < made->count ?
					made->programs[index] :
					made->images[index - made->count];
			char title[DUMP_NAME_BYTES];
			uint32_t exchanges = 0;
			if (program == NULL)
				continue;
			(void)snprintf(title, sizeof(title),
				       "program %" PRIu32 " (kind %u, %" PRIu32
				       " rows)",
				       index, (unsigned int)program->kind,
				       program->row_count);
			if (exchange_sequence_failures(program, group, ranks,
						       title, &exchanges) != 0)
				failed("the cards of a group run the same exchanges in the same order",
				       STATUS_INVALID_ARGUMENT);
			compared++;
			most = exchanges > most ? exchanges : most;
		}
	}
	if (compared == 0 || most == 0)
		failed("a tensor-parallel split's programs exchange",
		       STATUS_INVALID_ARGUMENT);
}

/* Every program's attention reads on every card of the split what its own layer wrote */
static void flow_check(const struct prepared *made)
{
	const struct ds41f_tp2_model *const split_model =
		(const void *)tensor_model;
	const struct ds41f_plan *views[DS41F_TP2_PROGRAM_CARDS] = { NULL };
	const struct ds41f_tp2_stage_plan *stages[DS41F_TP2_PROGRAM_CARDS] = {
		NULL
	};
	struct ds41f_attention_flow_totals totals = { 0 };
	for (uint32_t card = 0; card < split_model->canonical->card_count;
	     card++) {
		views[card] = split_model->views[card];
		stages[card] = split_model->stages[card];
	}
	for (uint32_t index = 0; index < made->count + made->count; index++) {
		const struct execution_program *const program =
			index < made->count ? made->programs[index] :
					      made->images[index - made->count];
		char title[DUMP_NAME_BYTES];
		if (program == NULL)
			continue;
		(void)snprintf(title, sizeof(title),
			       "program %" PRIu32 " (kind %u, %" PRIu32
			       " rows)",
			       index, (unsigned int)program->kind,
			       program->row_count);
		if (ds41f_attention_flow_failures(program, views, stages, title,
						  &totals) != 0)
			failed("a card's attention reads what its own layer wrote",
			       STATUS_INVALID_ARGUMENT);
	}
}

/* Every area of a card's state is named by a program of the serve */
static void areas_check(const struct prepared *made, bool tensor,
			const char *case_name)
{
	const struct ds41f_tp2_model *const split_model =
		tensor ? (const void *)tensor_model : NULL;
	const struct execution_program
		*all[DUMP_MOST_PROGRAMS + DUMP_MOST_PROGRAMS];
	uint32_t count = 0;
	for (uint32_t index = 0; index < made->count; index++) {
		all[count++] = made->programs[index];
		all[count++] = made->images[index];
	}
	for (uint32_t card = 0; card < card_count; card++) {
		const struct ds41f_card *const planned =
			tensor ? &split_model->views[card]->cards[card] :
				 &cli_plan()->cards[card];
		/* a pipeline's image encoder lies behind the first card's text areas */
		const uint64_t state_end =
			planned->lane_offset != 0 ?
				planned->lane_offset :
			!tensor && cli_plan()->vision.enabled && card == 0 ?
				cli_plan()->vision.text_arena_bytes :
				planned->arena_byte_count;
		if (ds41f_arena_names_missing(
			    planned, state_end,
			    tensor ? split_model->stages[card] : NULL, card,
			    all, count, case_name) != 0)
			failed("every area of a card's state is named by a program",
			       STATUS_INVALID_ARGUMENT);
	}
}

static void banks_dump(const struct prepared *made,
		       const struct serve_program_target *target, bool images)
{
	if (plan == NULL)
		return;
	struct model_head_banks *made_banks = NULL;
	const result_status status = serve_head_banks_create(
		target, (const struct execution_program *const *)made->programs,
		images ? (const struct execution_program *const *)made->images :
			 NULL,
		made->count, &made_banks);
	struct ds41f_head_program_banks *const banks = (void *)made_banks;
	if (is_dumped)
		(void)printf("banks %" PRIu32 " programs %" PRIu32 ": %s\n",
			     cli_plan()->original_head.bank_count, made->count,
			     status_text(status));
	if (status != STATUS_OK) {
		failed("the head's flight banks", status);
		return;
	}
	const struct step_flight_programs *const tables =
		ds41f_original_head_bank_tables(banks);
	const struct visit_lease *const guard =
		ds41f_original_head_owner_guard(banks);
	section("owner_guard", DUMP_NO_CARD, guard,
		guard != NULL ? sizeof(*guard) : 0u);
	for (uint32_t bank = 0; bank < cli_plan()->original_head.bank_count;
	     bank++) {
		for (uint32_t index = 0; index < made->count; index++) {
			const struct execution_program *const own =
				tables[bank].programs[index];
			const uint32_t borrowed =
				own == made->programs[index] ? 1u : 0u;
			section("borrowed", bank, &borrowed, sizeof(borrowed));
			program_dump("bank", own->kind, own->row_count, bank,
				     STATUS_OK, own, NULL);
			const struct execution_program *const image =
				tables[bank].image_programs != NULL ?
					tables[bank].image_programs[index] :
					NULL;
			if (image != NULL)
				program_dump("bank_image", image->kind,
					     image->row_count, bank, STATUS_OK,
					     image, NULL);
		}
	}
	ds41f_original_head_banks_destroy(banks);
}

/* The cards the serve takes (serve_cards_describe on the stand-in machine, serve_cards_arithmetic's classes), opened
 * in host memory of their classes */
MUST_CHECK static result_status cards_open(struct device_card **opened)
{
	result_status status = serve_cards_describe(&machine);
	if (status != STATUS_OK)
		return status;
	serve_cards_arithmetic();
	uint32_t classes[BACKEND_MAXIMUM_CARDS] = { 0 };
	for (uint32_t card = 0; card < card_count; card++)
		classes[card] = descriptions[card].arithmetic_class;
	section("card_order", DUMP_NO_CARD, card_order,
		(size_t)card_count * sizeof(card_order[0]));
	section("card_classes", DUMP_NO_CARD, classes,
		(size_t)card_count * sizeof(classes[0]));
	test_host_memory_backend_reset(card_count, DUMP_HOST_CARD_BYTES);
	for (uint32_t card = 0; status == STATUS_OK && card < card_count;
	     card++) {
		test_host_memory_backend_set_arithmetic_class(
			card, classes[card] == ARITHMETIC_CLASS_SM_80 ?
				      ARITHMETIC_CLASS_SM_80 :
				      ARITHMETIC_CLASS_SM_120);
		status = test_host_memory_backend.card_open(
			card, DUMP_HOST_CARD_BYTES, &opened[card]);
	}
	return status;
}

/* The TP plans: the canonical, each card's view and stage (the stage's own plan, ranges, jobs and channels) and the
 * load jobs, in the canonical's card order */
static void tensor_dump(struct canonical *own)
{
	const struct ds41f_tp2_model *const split_model =
		(const void *)tensor_model;
	plan_dump("canonical", 0, split_model->canonical, own);
	const uint32_t card_total = split_model->canonical->card_count;
	for (uint32_t card = 0; card < card_total; card++)
		plan_dump("view", card, split_model->views[card], own);
	for (uint32_t card = 0; card < card_total; card++)
		stage_dump(card, split_model->stages[card], own);
	uint32_t jobs = 0;
	for (uint32_t card = 0; card < card_total; card++)
		jobs += split_model->stages[card]->job_count;
	jobs_put(own, split_model->jobs, jobs);
	canonical_section(own, "load_jobs", DUMP_NO_CARD);
}

/* The serve's program list, a line each */
static void serve_dump(const struct serve_programs *chosen, bool images)
{
	if (!is_dumped)
		return;
	(void)printf(
		"serve %" PRIu32 " programs, %" PRIu32
		" first, most rows %" PRIu32
		", batch %d, repeated rows %d, verifiers given %d, images %d, banks %d\n",
		chosen->count, chosen->first_count, chosen->most_rows,
		chosen->batch ? 1 : 0, chosen->rows_repeat ? 1 : 0,
		chosen->verifiers_given ? 1 : 0, images ? 1 : 0,
		ds41f_original_head_offload == DS41F_HEAD_MODE_BANKED ? 1 : 0);
	for (uint32_t index = 0; index < chosen->count; index++)
		(void)printf("  serve kind %u rows %" PRIu32
			     " verifiers %" PRIu32 " rule %u\n",
			     (unsigned int)chosen->programs[index].kind,
			     chosen->programs[index].rows,
			     chosen->programs[index].verifiers,
			     (unsigned int)chosen->programs[index].rule);
}

/* Whether image's segments are text's, card by card and part by part: its steps then run in text's TP groups */
static bool segments_equal(const struct execution_program *image,
			   const struct execution_program *text)
{
	bool equal = image->segment_count == text->segment_count &&
		     image->front_segment_count == text->front_segment_count;
	for (uint32_t index = 0; equal && index < text->segment_count; index++)
		equal = image->segments[index].card ==
				text->segments[index].card &&
			image->segments[index].stage ==
				text->segments[index].stage &&
			image->segments[index].layer ==
				text->segments[index].layer;
	return equal;
}

/* One case, in the child: parse, cards, plan, the serve's programs (and the grid's), images and banks; true when every
 * step it takes succeeds. */
static bool case_run(const struct dump_case *own_case)
{
	static char words[DUMP_FIXED_WORDS + DUMP_CASE_MOST_WORDS]
			 [DUMP_WORD_BYTES];
	char *arguments[DUMP_FIXED_WORDS + DUMP_CASE_MOST_WORDS] = { NULL };
	const char *given[DUMP_FIXED_WORDS + DUMP_CASE_MOST_WORDS] = {
		[DUMP_PROGRAM_WORD] = "anemone", [DUMP_COMMAND_WORD] = "serve"
	};
	int count = DUMP_TABLES_WORD;
	for (uint32_t word = 0;
	     word < DUMP_CASE_MOST_WORDS && own_case->options[word] != NULL;
	     word++)
		given[count++] = own_case->options[word];
	given[count++] = "tables";
	given[count++] = "weights";
	for (int word = 0; word < count; word++) {
		(void)snprintf(words[word], sizeof(words[word]), "%s",
			       given[word]);
		arguments[word] = words[word];
	}
	struct axis_arguments_record expanded = { 0 };
	/* the A4NX hybrid form is PP5_A4NX's alone here: R5's, original from its first PRO layer */
	const struct ds41f_test_model_v41_change change = {
		.kind = own_case->pack_kind,
		.value = own_case->pack_kind ==
					 DS41F_TEST_MODEL_V41_CHANGE_HYBRID ?
				 DUMP_PP5_A4NX_ORIGINAL_FIRST :
				 own_case->pack_value
	};
	parse_given_words(count,
			  arguments); /* the case's words are the user's */
	const bool parsed = axis_expand(count, arguments, &expanded) &&
			    parse_arguments(expanded.count, expanded.values);
	if (own_case->is_refused || !parsed) {
		if (parsed || !own_case->is_refused)
			failed(parsed ? "refuse the case's serve" :
					"parse the case's serve",
			       STATUS_INVALID_ARGUMENT);
		axis_arguments_free(&expanded);
		return !parsed && own_case->is_refused;
	}
	if (is_dumped) {
		(void)printf("case %s:", own_case->name);
		for (int word = 0; word < expanded.count; word++)
			(void)printf(" %s", expanded.values[word]);
		(void)putchar('\n');
	}
	if (session_slots_max)
		session_slots = DUMP_SESSIONS;
	if (prefill_thin_tail == PREFILL_BATCH_TAIL)
		batch_menu_trim(session_slots);
	result_status status =
		ds41f_tp_images != 0 ?
			ds41f_test_model_v41_tower_pack_open(change, &pack) :
			ds41f_test_model_v41_draft_pack_open(change, &pack);
	if (status != STATUS_OK)
		failed("open the model's tables", status);
	struct device_card *stand_in_cards[BACKEND_MAXIMUM_CARDS] = { NULL };
	if (status == STATUS_OK) {
		status = cards_open(stand_in_cards);
		if (status != STATUS_OK)
			failed("describe and open the cards", status);
	}
	static uint32_t one_byte_reader; /* read by none */
	if (own_case->one_suh) {
		storage_operations = &one_byte_storage;
		reader = (void *)&one_byte_reader;
	}
	const bool tensor = gpu_splits[execution_placement].shape ==
			    GPU_SPLIT_TENSOR;
	const struct model_program_operations *const model =
		model_registry_program(DS41F_MODEL_NAME);
	struct program_limits limits = options_limits();
	limits.session_capacity = session_slots;
	uint32_t *const unit_homes =
		status == STATUS_OK ? calloc(pack_header_of(pack)->unit_count,
					     sizeof(*unit_homes)) :
				      NULL;
	struct model_tensor_programs build = { 0 };
	if (status == STATUS_OK) {
		status = model == NULL || unit_homes == NULL ?
				 STATUS_OUT_OF_MEMORY :
			 tensor ? tensor_plan_prepare(
					  &limits,
					  (uint64_t)card_memory_kept_free_mib *
						  BYTES_PER_MIB,
					  unit_homes) :
				  pipeline_plan(model, &limits,
						!own_case->text_only);
		if (status != STATUS_OK)
			failed("plan the split", status);
	}
	if (status == STATUS_OK && !tensor &&
	    own_case->folds == DUMP_FOLDS_ADMITTED &&
	    cli_plan()->limits.cmp_order == CMP_ORDER_RELAXED)
		folds_admit();
	if (status == STATUS_OK && own_case->one_suh)
		suh_plan_check();
	if (status == STATUS_OK)
		split_floors_give(tensor);
	if (status == STATUS_OK && tensor) {
		status = model_tensor()->describe(tensor_model, &build);
		if (status != STATUS_OK)
			failed("describe the TP programs", status);
	}
	const struct serve_program_target target = {
		.model = model,
		.plan = plan,
		.backend = &test_host_memory_backend,
		.cards = stand_in_cards,
		.descriptions = descriptions,
		.tensor_programs = tensor ? &build : NULL
	};
	struct canonical canon = { 0 };
	if (status == STATUS_OK && tensor)
		tensor_dump(&canon);
	else if (status == STATUS_OK)
		plan_dump("pipeline", 0, cli_plan(), &canon);
	free(canon.bytes);
	static struct prepared made;
	struct serve_programs chosen = { 0 };
	const bool images = status == STATUS_OK &&
			    model_images_are_enabled(model, plan);
	if (status == STATUS_OK && tensor && images != (ds41f_tp_images != 0))
		failed("a TP split's images follow --tp_images",
		       STATUS_INVALID_ARGUMENT);
	if (status == STATUS_OK) {
		serve_programs_choose(tensor, &chosen);
		serve_dump(&chosen, images);
	}
	for (uint32_t index = 0; status == STATUS_OK && index < chosen.count;
	     index++)
		program_add(&made, &target, &chosen.programs[index], true);
	for (uint32_t index = 0; own_case->one_suh && index < made.count;
	     index++)
		suh_launches_check(made.programs[index]);
	if (status == STATUS_OK && is_dumped && own_case->grid)
		grid_add(&made, &target, &chosen, limits.row_capacity);
	for (uint32_t index = 0; images && index < made.count; index++) {
		const struct execution_program *const text =
			made.programs[index];
		const result_status registered = serve_image_program_prepare(
			&target, text, &made.images[index]);
		program_dump("image", text->kind, text->row_count, 0,
			     registered, made.images[index], NULL);
		if (registered != STATUS_OK)
			failed("an image program", registered);
		else if (text->padded_full || text->guarded.layers != 0 ||
					 text->pair_first != 0 ?
				 made.images[index] != NULL :
				 tensor && (made.images[index] == NULL ||
					    !segments_equal(made.images[index],
							    text)))
			failed("a TP image program's segments are its text program's",
			       STATUS_INVALID_ARGUMENT);
	}
	if (status == STATUS_OK && !tensor &&
	    ds41f_original_head_offload == DS41F_HEAD_MODE_BANKED)
		banks_dump(&made, &target, images);
	if (status == STATUS_OK && tensor) {
		exchanges_check(&made);
		flow_check(&made);
	}
	if (status == STATUS_OK)
		areas_check(&made, tensor, own_case->name);
	kernels_dump(own_case->name, stand_in_cards);
	for (uint32_t index = 0; index < made.count; index++) {
		if (model != NULL) {
			model->program_destroy(made.images[index]);
			model->program_destroy(made.programs[index]);
		}
	}
	if (tensor) {
		model_tensor()->destroy(tensor_model);
		tensor_model = NULL;
		plan = NULL;
	} else if (model != NULL) {
		model->plan_destroy(plan);
		plan = NULL;
	}
	for (uint32_t card = 0; card < card_count; card++)
		if (stand_in_cards[card] != NULL)
			test_host_memory_backend.card_close(
				stand_in_cards[card], DUMP_WAIT_NANOSECONDS);
	free(unit_homes);
	pack_close(pack);
	pack = NULL;
	test_memory_storage_reset();
	axis_arguments_free(&expanded);
	return status == STATUS_OK && failures == 0;
}

/* The axis rows' cases: one a distinct (split, settings, serve settings, slot rule), named by its first row, in row
 * order; held: the rows that insert no settings */
static uint32_t axis_cases(struct dump_case *cases, uint32_t capacity,
			   uint32_t *rows_out, uint32_t *held_out)
{
	size_t rows = 0;
	const struct axis_choice *const choices = axis_choices_entry(&rows);
	uint32_t count = 0, held = 0;
	static char words[DUMP_MOST_CASES][AXIS_COUNT + 1u][DUMP_WORD_BYTES];
	for (size_t row = 0; row < rows; row++) {
		const struct axis_choice *const own = &choices[row];
		if (own->settings[0] == '\0') {
			held++;
			continue;
		}
		bool seen = false;
		for (size_t before = 0; before < row && !seen; before++) {
			const struct axis_choice *const other =
				&choices[before];
			seen = strcmp(other->gpu_split, own->gpu_split) == 0 &&
			       strcmp(other->settings, own->settings) == 0 &&
			       strcmp(other->serve_settings,
				      own->serve_settings) == 0 &&
			       other->serve_slots_most == own->serve_slots_most;
		}
		if (seen)
			continue;
		if (count == capacity) {
			failed("more axis cases than the dump holds",
			       STATUS_OUT_OF_MEMORY);
			break;
		}
		struct dump_case *const made = &cases[count];
		/* PP5_A4NX's rows on its hybrid map (the CMPs' layers A4NX, the PRO's original) */
		const bool hybrid = strcmp(own->gpu_split, "pp5_a4nx") == 0;
		*made = (struct dump_case){
			.pack_kind =
				hybrid ? DS41F_TEST_MODEL_V41_CHANGE_HYBRID :
				strcmp(own->weight_family, "exl3") == 0 ?
					 DS41F_TEST_MODEL_V41_CHANGE_EXL3 :
					 DS41F_TEST_MODEL_V41_CHANGE_NONE,
			.folds = DUMP_FOLDS_REFUSED
		};
		(void)snprintf(made->name, sizeof(made->name),
			       "axis_%s_%s_%s_%s_%s", own->gpu_split,
			       own->value[AXIS_CATEGORY_VALUE],
			       own->value[AXIS_EXACTNESS_VALUE],
			       own->value[AXIS_CONCURRENCY_VALUE],
			       own->value[AXIS_FOCUS_VALUE]);
		(void)snprintf(words[count][0], DUMP_WORD_BYTES,
			       "--placement=%s", own->gpu_split);
		made->options[0] = words[count][0];
		for (uint32_t axis = 0; axis < AXIS_COUNT; axis++) {
			(void)snprintf(words[count][axis + 1u], DUMP_WORD_BYTES,
				       "%s%s", axis_prefixes[axis],
				       own->value[axis]);
			made->options[axis + 1u] = words[count][axis + 1u];
		}
		if (own->serve_slots_most != 0)
			made->options[AXIS_COUNT + 1u] = DUMP_BATCH_SLOTS;
		count++;
	}
	*rows_out = (uint32_t)rows;
	*held_out = held;
	return count;
}

/* suh_maps' cases into cases, which hold DUMP_SUH_MOST_CASES: their count (the alternation, rotation 2, takes no layer
 * of two width pairs) */
static uint32_t suh_cases(struct dump_case *cases)
{
	uint32_t count = 0;
	for (uint32_t index = 0; index < DUMP_SUH_MOST_CASES; index++) {
		const uint32_t rotation = index % COUNT_OF(suh_rotations),
			       above = index / COUNT_OF(suh_rotations),
			       rows = above % COUNT_OF(suh_rows),
			       next = above / COUNT_OF(suh_rows),
			       context = next % COUNT_OF(suh_contexts);
		const struct suh_map *const map =
			&suh_maps[next / COUNT_OF(suh_contexts)];
		if (rotation == 0 && map->map == DS41F_TEST_MIXED_TWO_PAIRS)
			continue;
		struct dump_case *const made = &cases[count++];
		*made = (struct dump_case){
			.options = { "--placement=tp4_fitq",
				     suh_rotations[rotation], suh_rows[rows],
				     suh_contexts[context] },
			.pack_kind = DS41F_TEST_MODEL_V41_CHANGE_MIXED,
			.pack_value = (uint32_t)map->map,
			.one_suh = true
		};
		(void)snprintf(made->name, sizeof(made->name),
			       "tp4_fitq_one_suh_%s_%s_%s_%s", map->name,
			       strrchr(suh_rotations[rotation], '=') + 1,
			       strrchr(suh_rows[rows], '=') + 1,
			       strrchr(suh_contexts[context], '=') + 1);
	}
	return count;
}

/* fitq2_maps' cases into cases, which hold as many: their count. The map is the pack's; no folder is read. */
static uint32_t fitq2_cases(struct dump_case *cases)
{
	for (uint32_t index = 0; index < COUNT_OF(fitq2_maps); index++) {
		const struct fitq2_map *const map = &fitq2_maps[index];
		struct dump_case *const made = &cases[index];
		*made = (struct dump_case){
			.options = { map->placement, "--fitq2_dir=folder" },
			.pack_kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
			.pack_value = map->map,
			.grid = map->grid,
			.folds = map->folds
		};
		for (uint32_t word = 0; word < DUMP_FITQ2_MOST_WORDS; word++)
			made->options[DUMP_FITQ2_FIXED_WORDS + word] =
				map->options[word];
		(void)snprintf(made->name, sizeof(made->name), "%s", map->name);
	}
	return COUNT_OF(fitq2_maps);
}

/* The child's whole output, read from its pipe */
struct output {
	unsigned char *bytes;
	size_t count, capacity;
};

static bool output_read(int descriptor, struct output *own)
{
	for (;;) {
		if (own->capacity - own->count < DUMP_READ_BYTES) {
			const size_t capacity =
				own->capacity * DUMP_GROWTH + DUMP_READ_BYTES;
			unsigned char *const grown =
				realloc(own->bytes, capacity);
			if (grown == NULL)
				return false;
			own->bytes = grown;
			own->capacity = capacity;
		}
		const ssize_t got = read(descriptor, own->bytes + own->count,
					 own->capacity - own->count);
		if (got == 0)
			return true;
		if (got < 0)
			return false;
		own->count += (size_t)got;
	}
}

/* A case in a child whose stdout is a pipe; the parent prints its output, or for programs an earlier case printed
 * the case's line and that case's name. */
static bool case_spawn(const struct dump_case *own_case,
		       unsigned char (*bodies)[SHA256_DIGEST_BYTES],
		       const char **names, uint32_t index)
{
	int ends[DUMP_PIPE_ENDS];
	(void)fflush(stdout);
	if (pipe(ends) != 0)
		return false;
	const pid_t child = fork();
	if (child == 0) {
		(void)close(ends[0]);
		if (dup2(ends[1], STDOUT_FILENO) < 0)
			_exit(EXIT_FAILURE);
		failures = 0;
		const bool passed = case_run(own_case);
		(void)fflush(stdout);
		_exit(passed ? EXIT_SUCCESS : EXIT_FAILURE);
	}
	(void)close(ends[1]);
	struct output output = { 0 };
	const bool read_all = child > 0 && output_read(ends[0], &output);
	(void)close(ends[0]);
	int status = 0;
	const bool exited = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) &&
			    WEXITSTATUS(status) == EXIT_SUCCESS && read_all;
	const unsigned char *const line_end =
		output.count != 0 ? memchr(output.bytes, '\n', output.count) :
				    NULL;
	const size_t line = line_end != NULL ?
				    (size_t)(line_end - output.bytes) + 1u :
				    output.count;
	const void *const body = output.count == line ?
					 (const void *)"" :
					 (const void *)(output.bytes + line);
	const bool digested = sha256_of(body, output.count - line,
					bodies[index]) == STATUS_OK;
	const bool passed = exited && digested;
	names[index] = own_case->name;
	uint32_t same = index;
	for (uint32_t before = 0;
	     passed && is_dumped && before < index && same == index; before++)
		if (memcmp(bodies[before], bodies[index],
			   SHA256_DIGEST_BYTES) == 0)
			same = before;
	const size_t printed = !is_dumped    ? 0u :
			       same != index ? line :
					       output.count;
	if (printed != 0 && fwrite(output.bytes, 1, printed, stdout) != printed)
		failures++;
	if (same != index)
		(void)printf("  programs as case %s\n", names[same]);
	free(output.bytes);
	return passed;
}

/* The rows of serve_programs_choose's THIN programs for --rows' counts: 1 row, 2 with several sessions, the second
 * count and the first, each once; beside BATCH programs none */
static void thin_rows_check(void)
{
	static const struct {
		const char *option;
		bool several, batch;
		const char *thin;
	} cases[] = {
		{ "--rows=1", false, false, " 1" },
		{ "--rows=1", true, false, " 1" },
		{ "--rows=2", true, false, " 1 2" },
		{ "--rows=8", false, false, " 1 8" },
		{ "--rows=8", true, false, " 1 2 8" },
		{ "--rows=8,6", false, false, " 1 6 8" },
		{ "--rows=8,6", true, false, " 1 2 6 8" },
		{ "--rows=8,2", true, false, " 1 2 8" },
		{ "--rows=8,1", false, false, " 1 8" },
		{ "--rows=8,6", true, true, "" },
	};
	for (uint32_t index = 0; index < COUNT_OF(cases); index++) {
		uint32_t given = 0;
		(void)memset(step_rows, 0, sizeof(step_rows));
		(void)memset(batch_rows, 0, sizeof(batch_rows));
		bool same = take_option(cases[index].option, "--rows=", 1,
					LINEAR_MAXIMUM_ROWS, STEP_ROW_PROGRAMS,
					false, step_rows, &given);
		session_slots = cases[index].several ? SERVING_PAIR_ROWS : 1u;
		batch_rows[0] = cases[index].batch ? LINEAR_MAXIMUM_ROWS : 0u;
		struct serve_programs chosen;
		serve_programs_choose(true, &chosen);
		char thin[MOST_THIN_PROGRAMS * sizeof(" 8") + 1u] = "";
		for (uint32_t entry = 0; entry < chosen.count; entry++) {
			const size_t used = strlen(thin);
			if (chosen.programs[entry].kind == PROGRAM_THIN)
				(void)snprintf(thin + used, sizeof(thin) - used,
					       " %" PRIu32,
					       chosen.programs[entry].rows);
		}
		same = same && strcmp(thin, cases[index].thin) == 0;
		if (!same) {
			(void)fprintf(stderr,
				      "FAILED: %s%s%s: thin programs of%s\n",
				      cases[index].option,
				      cases[index].several ? ", sessions" : "",
				      cases[index].batch ? ", BATCH" : "",
				      thin);
			failures++;
		}
	}
}

int main(int argument_count, char **arguments)
{
	const char *selected = NULL;
	bool arguments_valid = true;
	for (int argument = 1; argument < argument_count; argument++) {
		if (strcmp(arguments[argument], "--dump") == 0)
			is_dumped = true;
		else if (strcmp(arguments[argument], "--counts") == 0)
			counts = true;
		else if (strcmp(arguments[argument], "--raw") == 0)
			is_raw = true;
		else if (strncmp(arguments[argument], DUMP_CASE_OPTION,
				 strlen(DUMP_CASE_OPTION)) == 0)
			selected =
				arguments[argument] + strlen(DUMP_CASE_OPTION);
		else
			arguments_valid = false;
	}
	machine = test_host_memory_backend;
	machine.card_count = machine_card_count;
	machine.card_describe = machine_card_describe;
	static struct dump_case cases[DUMP_MOST_CASES];
	uint32_t rows = 0, held = 0;
	const uint32_t axis_count =
		axis_cases(cases,
			   DUMP_MOST_CASES - COUNT_OF(knob_cases) -
				   DUMP_SUH_MOST_CASES - COUNT_OF(fitq2_maps),
			   &rows, &held);
	uint32_t case_count = axis_count;
	for (uint32_t index = 0; index < COUNT_OF(knob_cases); index++)
		cases[case_count++] = knob_cases[index];
	const uint32_t suh_count = suh_cases(&cases[case_count]);
	case_count += suh_count;
	case_count += fitq2_cases(&cases[case_count]);
	static unsigned char bodies[DUMP_MOST_CASES][SHA256_DIGEST_BYTES];
	static const char *names[DUMP_MOST_CASES];
	uint32_t run = 0, distinct = 0;
	for (uint32_t index = 0; arguments_valid && index < case_count;
	     index++) {
		if (selected != NULL &&
		    strcmp(selected, cases[index].name) != 0)
			continue;
		if (!case_spawn(&cases[index], bodies, names, run)) {
			(void)fprintf(stderr, "FAILED: case %s\n",
				      cases[index].name);
			failures++;
		}
		bool repeated = false;
		for (uint32_t before = 0; before < run && !repeated; before++)
			repeated = memcmp(bodies[before], bodies[run],
					  SHA256_DIGEST_BYTES) == 0;
		distinct += repeated ? 0u : 1u;
		run++;
	}
	if (selected == NULL)
		thin_rows_check();
	if (!arguments_valid || run == 0) {
		(void)fprintf(
			stderr,
			"usage: model_v41_split_program_dump_test [--dump] [--raw] [--counts] [--case=NAME]\n");
		return EXIT_FAILURE;
	}
	if (is_dumped)
		(void)printf("axis rows %" PRIu32 ": %" PRIu32
			     " held, the others in %" PRIu32
			     " axis cases; %u knob cases, %" PRIu32
			     " of one suh a layer, %u of FITQ 2.0; %" PRIu32
			     " cases run, %" PRIu32 " distinct\n",
			     rows, held, axis_count, COUNT_OF(knob_cases),
			     suh_count, COUNT_OF(fitq2_maps), run, distinct);
	else
		(void)printf("model_v41_split_program_dump_test %s: %" PRIu32
			     " cases (%" PRIu32 " of the axis rows)\n",
			     failures == 0 ? "passed" : "FAILED", run,
			     axis_count);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
