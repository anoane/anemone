/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_splits.c: the GPU splits DeepSeek-V4.1-Flash runs, its policy on each and its measured schedules.
 */
#include "ds41f_splits.h"
#include "ds41f_options.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"

/* TP4_FITQ's fit ladder: one session of 512K or 1M fits not the default 2,048-row wide steps (V-S0, 12 Dec 2026: at
 * 1M ranks 1 and 3 821 MiB short even with the embedding not replicated). Half the rows hold 512K, a quarter 1M (E0,
 * 13 Dec 2026: 1M first token 371.7 s, decode 109.2 tok/s); then half the rows with the embedding not replicated
 * (2.5 % slower one-stream decode than a quarter of the rows with it, which it out-fits by 294 MiB on ranks 1 and 3),
 * then a quarter without it. Each keeps the outputs of a prompt within one chunk (MIA texts at T=0 equal across the
 * rungs, thin and BATCH); a longer prompt's chunks round at their own rows (V-S1, 13 Dec 2026: probe50k differs at 512,
 * 1,024 and 2,048 rows, not with the embedding not replicated), so the exact recipe takes no width rung. Last,
 * each without the draft's layers tensor-parallel: without the rotation focus=decode's --tp_draft_layers=1 leaves
 * ranks 1 and 3 4,531 MiB short at 1M and 2,048 rows, beyond every rung above (13 Dec 2026), and the draft only
 * drafts, so a 1M context is served at the default's draft rather than refused; in focus=prefill's order, the
 * embedding not replicated before the narrower rows (E0: decode after the 1M fill 118.3 tok/s at 1,024 rows without
 * it, 109.2 at 512 with it). With --tp_compact_scratch (TP4_FITQ's default) the first rung of 1,024 rows holds 1M (19
 * Dec 2026: 50K first token 14.95 s; 17.3 s at 512) and the default's rows 512K. */
#define TP4_FITQ_DRAFT_LAYERS_DROPPED                                                 \
	"--wide_rows=1024\n--tp_draft_layers=0",                                      \
		"--wide_rows=1024\n--tp_replicated_embedding=0\n--tp_draft_layers=0", \
		"--wide_rows=512\n--tp_draft_layers=0",                               \
		"--wide_rows=512\n--tp_replicated_embedding=0\n--tp_draft_layers=0"
/* The 1,024-row rung gathers the router from 512-row halves (--tp_router_gather_rows=512: a 1,024-row wide step's
 * halves gathered, the same bits): 512K's 50K first token 14.59 / 14.56 s against 14.74 / 14.74 (t5p, 13 Dec 2026,
 * ABBA, probe50k EQUAL; 256K at 1,024 rows 14.70 against 14.81, t3a). The plain rung after it holds the same sessions
 * for a command that gives the gather's rows (its word then stands). */
/* Both ladders open with the rotation by layer (TP4_FITQ_BY_LAYER), another TP sum order (TP4_FITQ_ORDER_NOTE), never
 * under exact: the ranks' weights level, 1M holds the default's 2,048 rows, or at 1,024 two sessions where a command
 * asks for them (K3 map of 1214, 20 Dec 2026, one lease: 50K first token 13.50 s against 14.98 at 1,024 rows without
 * it; one stream 402.2 / 343.2 / 210.4 tok/s structured / code / prose against 398.0 / 339.7 / 209.5). focus=decode's
 * draft layers fit with it too, one session of 1M at 2,048 rows (planned). */
#define TP4_FITQ_BY_LAYER           \
	"--exl3_expert_rotation=3", \
		"--exl3_expert_rotation=3\n--wide_rows=1024\n--tp_router_gather_rows=512"
static const char *const tp4_fitq_fit_rungs[] = {
	TP4_FITQ_BY_LAYER,
	"--wide_rows=1024\n--tp_router_gather_rows=512",
	"--wide_rows=1024",
	"--wide_rows=512",
	"--wide_rows=1024\n--tp_replicated_embedding=0",
	"--wide_rows=512\n--tp_replicated_embedding=0",
	TP4_FITQ_DRAFT_LAYERS_DROPPED,
	NULL
};
/* focus=prefill's: the rotation by layer first too. It replaced the four-way rotation with the draft's layers
 * tensor-parallel, which held 2,048 rows at the same prefill (raD, 13 Dec 2026, one session of 1M: 50K 13.49 / 13.55
 * s) for 5 to 7 % slower one-stream decode (two width groups a layer). Then the embedding not replicated before the
 * narrower rows (1M: first token 337.6 s against 371.7 at 512 rows, 50K 15.98 s against 17.73, for 2.5 % slower
 * one-stream decode; E0, 13 Dec 2026). Its 1,024-row rung gathers the router from 512-row halves as the fit ladder's
 * does (the same bits), the plain rung after it for a command that gives the gather's rows */
static const char *const tp4_fitq_prefill_fit_rungs[] = {
	TP4_FITQ_BY_LAYER,
	"--wide_rows=1024\n--tp_router_gather_rows=512",
	"--wide_rows=1024",
	"--wide_rows=1024\n--tp_replicated_embedding=0",
	"--wide_rows=512",
	"--wide_rows=512\n--tp_replicated_embedding=0",
	TP4_FITQ_DRAFT_LAYERS_DROPPED,
	NULL
};
/* BATCH's (concurrency=multiple, its 1,024 rows), for a command that gives --exl3_expert_rotation=0: without the
 * rotation its set (the draft's layers tensor-parallel) holds no 512K session, without the draft's layers
 * tensor-parallel one, and with the embedding not replicated too two (M512e0, 13 Dec 2026: four streams 496.6 / 365.7
 * / 295.2 tok/s structured / code / prose, one 371.4 / 300.2 / 195.2, MIA texts at T=0 equal to thin steps'); at 1M
 * that rung holds one (V-S0). With the set's rotation by layer the 1214 maps hold 2 and 1. Both rungs keep the outputs
 * (the draft only drafts). */
static const char *const tp4_fitq_batch_fit_rungs[] = {
	"--tp_draft_layers=0",
	"--tp_draft_layers=0\n--tp_replicated_embedding=0", NULL
};

/* their rerun line's price: every program's step takes longer than with the draft on every card (K3 at 1M, elastic, 8
 * streams: 392 to 396 tok/s in all against 423 to 426, 23 Dec 2026) */
#define TP4_FITQ_BATCH_NOTE \
	"; the draft layers then run on one card, which costs 8 users about 7 % of their tok/s"

/* an axis set's decode lane (its queue and areas, 72 to 100 MiB a card; the same outputs) costs no session, no count
 * and no context: the hybrid map of 1214 holds two sessions of 1M on the rotation rung, and with the lane none (21 Dec
 * 2026); one session has nothing to run beside it */
#define TP4_FITQ_SPARE_WORD "--decode_lane=0"
/* Shared chunks on PP5 keep one chunk a turn. PP5_FITQ2 also gives shorter prompts longer turns. */
#define PP5_MIXED_CHUNKS 1u
#define PP5_FITQ2_MIXED_CHUNKS 2u

/* the screened head's 84 MiB on the PRO (knob_defaults sets it): no default costs a session */
#define PP5_SPARE_WORD "--head_screen=0"

/* --session_slots=max from 512K on: the most sessions, the settings', the ladder's or BATCH's. On the elastic pool the
 * ladder's is the rung of the most (cli_fit.c fit_rungs_enough), so that a card with more free memory serves no fewer:
 * at 1M with concurrency=single 17 (K3 map of 1214) and 16 (hybrid) at 1,024 rows. concurrency=balanced takes the
 * first rung (2,048 rows) only where BATCH fills no step, or where it holds 12 sessions or more and more than BATCH
 * (cli_fit.c batch_oracle_over_rung), so never on these maps by default: 17 against BATCH's 19 at 512K and 11 against
 * 12 at 1M on K3, 15 against 17 and 9 against 10 on the hybrid, BATCH's at 2,048 rows with its fallback knob (host
 * fit, 23 Dec 2026). On the static pool thin steps keep the first rung that holds one (its 2,048 rows over one session
 * more) and may so serve one fewer on a card with more memory: 512K with concurrency=single, 2 sessions at 1,024 rows
 * below the first rung's 1 (host fit over free memory, both maps, 22 Dec 2026); a BATCH serve takes its rung where it
 * holds more. At 256K and below the settings hold sessions and their route stays: BATCH's, which step eight together,
 * over the rung's 13 to 18, and with concurrency=single the settings' few at full speed over the rung's more (one
 * stream on the hybrid map: code 371.6 tok/s, 329.1 on the rung). */
#define TP4_FITQ_RUNG_OVER_CONTEXT 524288u

/* The draft's layers tensor-parallel (--focus=decode's word, or the command's own) fill ranks 1 and 3: such settings
 * hold 1 to 4 sessions of 64K where the rotation rung, which levels the ranks, holds 9 and more, so there the rung is
 * weighed at every context. */
#define TP4_FITQ_RUNG_OVER_WORD "--tp_draft_layers=1"

/* from 32K on a default start on the static pool takes a BATCH that fills its step of 8 whatever thin steps hold: from
 * two users on it gives more tok/s, at 8 about twice (TP4_EXL3, 1M, elastic, 2.9 bpw map of 1214: code / prose /
 * structured 326.0 / 482.5 / 798.7 against 167.8 / 158.8 / 301.5; 23 Dec 2026). TP4_FITQ's holds no fewer sessions
 * than its thin steps there; TP4_EXL3's, whose experts rotate by layer, no fewer than v0.0.18's thin steps did without
 * that: so a host fit of two and three maps of 1214 says at the reference machine's free memory and below it (23 Dec
 * 2026), the rule asks for the full step alone. Below it the most sessions win. */
#define TP4_BATCH_KEPT_CONTEXT 32768u
/* but where the command sets the plan's memory itself */
static const char *const tp4_fitq_memory_keys[] = {
	"--exl3_expert_rotation=",
	"--tp_router_gather_rows=",
	"--tp_draft_layers=",
	"--tp_replicated_embedding=",
	"--kernel_stack_release=",
	"--fitq_layer_input_scales=",
	NULL
};

/* the rotation rungs' rerun line (golden 435 of 1214, K3 map, 20 Dec 2026, paired over its 31 prompt families: KL to
 * the golden 0.020474 with the rotation by layer, 0.020575 without it, difference -0.000289 to +0.000042 at 95 %;
 * NLL and top-1 level) */
#define TP4_FITQ_ORDER_NOTE                                                                     \
	"the TP sum order changes: outputs differ from the no-rotation route at the same rows;" \
	" golden 435 level"

/* TP4_EXL3's: steps of 1,024 rows where the default's 2,048 hold not the sessions (a 3.0 bpw map: one of 1M, or eight
 * of 512K on the elastic pool, that were refused: host fit, 23 Dec 2026). No rung_over_context: a start whose settings
 * hold sessions, on the elastic pool 4 (cli_fit.c rung_weighed_over), keeps them and its rows. */
static const char *const tp4_exl3_fit_rungs[] = { "--wide_rows=1024", NULL };

/* but where the command sets the rotation itself, or what may rule it out (ds41f_options.c
 * rotation_by_layer_applies) */
static const char *const tp4_exl3_memory_keys[] = {
	"--exl3_expert_rotation=", "--exl3_expert_parts=", "--exl3_tc_moe=",
	"--tp_wire_bf16=", NULL
};

/* On the wide map at 1M both the first rung and the wide BATCH set hold one session. The latter keeps
 * the four-way rotation and the draft on every card (story, 104.4 to 140.5 tokens/s). */
static bool wide_map(const struct pack_record *pack)
{
	return ds41f_map_expert_millibits(pack) >= DS41F_FITQ2_WIDE_MILLIBITS;
}

/* TP4_FITQ's row, and TP4_FITQ2's on the same engine but for what stands beside it there */
#define TP4_FITQ_SUPPORT                                               \
	.admitted_at_reference = true, .relaxed_default = true,        \
	.cmp_order_default = CMP_ORDER_REFERENCE,                      \
	.pipeline_steps_several = DS41F_TP_MULTI_PIPELINE_STEPS,       \
	.draft_rate_when_several = true, .batch_most_sessions = true,  \
	.batch_sessions_most = STEP_BATCH_MOST_SLOTS,                  \
	.engram_step_io_default = true, .parallel_launch_front = true, \
	.image_prefixes = true, .fit_rungs = tp4_fitq_fit_rungs,       \
	.rung_over_context = TP4_FITQ_RUNG_OVER_CONTEXT,               \
	.rung_over_word = TP4_FITQ_RUNG_OVER_WORD,                     \
	.batch_kept_context = TP4_BATCH_KEPT_CONTEXT,                  \
	.fit_memory_keys = tp4_fitq_memory_keys,                       \
	.prefill_fit_rungs = tp4_fitq_prefill_fit_rungs,               \
	.batch_fit_rungs = tp4_fitq_batch_fit_rungs,                   \
	.batch_fit_rung_note = TP4_FITQ_BATCH_NOTE,                    \
	.fit_rung_order_key = "--exl3_expert_rotation=",               \
	.fit_rung_order_note = TP4_FITQ_ORDER_NOTE,                    \
	.fit_spare_word = TP4_FITQ_SPARE_WORD

/* --prefill_focus_share=1 on TP4_FITQ2: the decoders' share of the time beside a prompt by --focus; any other focus has
 * DS41F_FITQ2_FOCUS_SHARE */
static const struct axis_split_word tp4_fitq2_shares[] = {
	{ NULL, "decode", NULL, "--prefill_decode_share=60" },
	{ NULL, "prefill", NULL, "--prefill_decode_share=22" },
	{ NULL, NULL, NULL, NULL }
};

/* TP4_FITQ2's BATCH without it: the prompt's part of the time as v0.0.22-beta had it, where --focus asks for the prompt
 * (DS41F_FITQ2_DECODE_SHARE) */
static const struct axis_split_word tp4_fitq2_batch_words[] = {
	{ NULL, "prefill", NULL, "--prefill_decode_share=22" },
	{ NULL, "ttft", NULL, "--prefill_decode_share=22" },
	{ NULL, NULL, NULL, NULL }
};

/* TP4_FITQ2's BATCH: the rotation four ways by layer in place of the set's three ways, beside its draft layers on every
 * card. The ranks' weights are level, so at 1M the four sessions keep chunks of 2,048 rows (167 MiB over the budget at
 * least; the three-way set holds 3 there, and 4 at 1,024 rows with the draft on card 0; host fit, 27 Dec 2026): 60K
 * prompts 5,108 tok/s against 4,742. A card with less room falls to 1,024 rows before a session is lost.
 * Its programs: one of 8 rows for four drafting sessions, each session's own token and first draft, in place of the one
 * of 12 rows for two, whose steps no two sessions missed (DS41F_MENU_FITQ2).
 * category=prose and structured name their menu's prices themselves (generate: its one program's), so those are
 * DS41F_MENU_FITQ2's too.
 * A prompt's step of 448 rows in two pieces, each one's sums under the other's work (31 Dec 2026, 2.60 bpw map, 150 W a
 * card, every logit bit as in one piece at 16 prompt lengths): first token of 500 tokens after 258 ms in place of 348,
 * of 2,000 after 625 in place of 717. */
static const struct axis_split_word tp4_fitq2_words[] = {
	{ "--exl3_expert_rotation=3", NULL, NULL, "--exl3_expert_rotation=4" },
	{ "--tp_split_least_rows=512", NULL, NULL,
	  "--tp_split_least_rows=448" },
	{ "--batch_rows=8,8,12,12,16,24,32,48", NULL, NULL,
	  "--batch_rows=8,8,8,12,16,24,32,48" },
	{ "--batch_verifiers=1,2,2,4,4,4,8,8", NULL, NULL,
	  "--batch_verifiers=1,2,4,4,4,4,8,8" },
	{ "--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000",
	  NULL, NULL,
	  "--batch_step_us=14300,18800,19700,26300,30500,37400,44000,55500" },
	{ "--batch_step_us=19500", NULL, NULL, "--batch_step_us=14300" },
	{ NULL, NULL, NULL, NULL }
};

/* PP5_FITQ2's words of its own (3.25 bpw map, 28 Dec 2026), PP4_FITQ2's too: the figures are PP5_FITQ2's.
 * Its decode lane by --focus, beside its defaults (DS41F_PP5_FITQ2_DECODE_LANE): prefill and ttft have two steps in
 * flight: a cold 60K's first token after 14.4 to 15.7 s, 3 | 5 | 8 | 12 | 15 users beside it at 129 | 219 | 299 | 249 |
 * 259 tok/s.
 * --concurrency=single drafts as plain PP5 does, by the rate objective with cut rounds: one user writes 122.8 tok/s in
 * place of 105.9 (stories) and 240.3 in place of 227.8 (code). 16 users would lose 2.3 % and 1.1 %, so the other
 * values keep the split's own draft.
 * --concurrency=multiple keeps the default's five steps in flight: the rows' eight are of a split whose steps take one
 * user each, and a step takes several here only while more sessions are ready than steps can still leave
 * (DS41F_PP5_FITQ2_PAIR_USERS).
 * --draft_probe_rounds where the cost objective may choose the depth: a round it gives no draft computes none for the
 * next, which then has none either, until the probe. At 8 one weak draft costs a user seven rounds.
 * --concurrency=single, whose rate objective has a draft computed every round, keeps 8. */
static const struct axis_split_word pp5_fitq2_words[] = {
	{ NULL, "prefill", NULL, "--decode_lane=2" },
	{ NULL, "ttft", NULL, "--decode_lane=2" },
	{ NULL, NULL, "single", "--rows=8" },
	{ NULL, NULL, "single", "--draft_block=7" },
	{ NULL, NULL, "single", "--draft_positions=7" },
	{ NULL, NULL, "single", "--draft_sampled_block=5" },
	{ NULL, NULL, "single", "--draft_policy=2" },
	{ NULL, NULL, "single", "--draft_base_us=14430" },
	{ NULL, NULL, "single", "--draft_tail_us=1600" },
	{ NULL, NULL, "single", "--draft_row_us=1450" },
	{ NULL, NULL, "single", "--draft_round_steps=2" },
	{ NULL, NULL, "single", "--draft_session_acceptance=0" },
	{ NULL, NULL, "balanced", "--draft_probe_rounds=3" },
	{ NULL, NULL, "multiple", "--draft_probe_rounds=3" },
	{ NULL, NULL, "multiple", "--pipeline_steps=5" },
	{ NULL, NULL, NULL, NULL }
};

/* What a FITQ 2.0 split says of itself on the axis rows it takes from another split (gpu_splits.c axes_of): own and
 * rows, both splits' names as a start prints them */
#define FITQ2_AXIS_TEXTS(own, rows)                                                              \
	.axis_class =                                                                            \
		"GPU split " own                                                                 \
		": lossy against the original weights (R&D) by the matrices it takes from the "  \
		"FITQ 2.0 folder; the settings below come from the axis rows of GPU split " rows \
		", measured on another map",                                                     \
	.axis_exact_refusal =                                                                    \
		"GPU split " own                                                                 \
		" has no reference recipe: the matrices it takes from the FITQ 2.0 folder are "  \
		"lossy (R&D); the exact reference runs on GPU split PP5."

/* startup_policy_prepare and startup_policy_admit: PP5 is admitted at either CMP order, the TP splits at the
 * reference order (TP5 is not admitted); exact numerics are served on PP5, PP5_A4NX, PP5_FITQ2, PP4_FITQ2, TP4_PRO and
 * TP4_EXL3;
 * without --cmp_order exact numerics and the TP splits take the reference order, the pipelines' and TP5's relaxed or
 * fast ones the relaxed order; TP4_A4NX, TP4_FITQ and TP4_FITQ2 take relaxed numerics without --numerics; a serve of
 * several sessions with the device draft runs PP5's flights or the TP depth, TP4_EXL3 takes the rate objective there,
 * and PP5, PP5_A4NX, TP4_PRO, TP4_FITQ and TP4_EXL3 take Engram step I/O (measured on PP5 and the TP4 splits, 9 Nov,
 * 21 and 23 Dec 2026). */
const struct model_split_support ds41f_splits[GPU_SPLITS] = {
	[GPU_SPLIT_PP5] = { .admitted = true,
			    .admits_exact = true,
			    .cmp_order_default = CMP_ORDER_RELAXED,
			    .pipeline_steps_several =
				    DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS,
			    .engram_step_io_default = true,
			    .mixed_chunks_default = PP5_MIXED_CHUNKS,
			    .fit_spare_word = PP5_SPARE_WORD },
	[GPU_SPLIT_TP5] = { .cmp_order_default = CMP_ORDER_RELAXED },
	[GPU_SPLIT_TP4_PRO] = { .admitted_at_reference = true,
				.admits_exact = true,
				.cmp_order_default = CMP_ORDER_REFERENCE,
				.pipeline_steps_several =
					DS41F_TP_MULTI_PIPELINE_STEPS,
				.engram_step_io_default = true,
				.served_tokens_most =
					DS41F_TP4_PRO_SERVED_TOKENS,
				.served_sessions_most =
					DS41F_TP4_PRO_SERVED_SESSIONS,
				.card_free_mib_least =
					DS41F_TP4_PRO_CARD_FREE_MIB_LEAST },
	[GPU_SPLIT_TP2_PP2_PRO] = { .admitted_at_reference = true,
				    .cmp_order_default = CMP_ORDER_REFERENCE,
				    .pipeline_steps_several =
					    DS41F_TP_MULTI_PIPELINE_STEPS },
	[GPU_SPLIT_TP2_SINGLE_SINGLE_PRO] = { .admitted_at_reference = true,
					      .cmp_order_default =
						      CMP_ORDER_REFERENCE,
					      .pipeline_steps_several =
						      DS41F_TP_MULTI_PIPELINE_STEPS },
	[GPU_SPLIT_TP4_EXL3] = { .admitted_at_reference = true,
				 .admits_exact = true,
				 .cmp_order_default = CMP_ORDER_REFERENCE,
				 .pipeline_steps_several =
					 DS41F_TP_MULTI_PIPELINE_STEPS,
				 .draft_rate_when_several = true,
				 .batch_most_sessions = true,
				 .batch_sessions_most = STEP_BATCH_MOST_SLOTS,
				 .engram_step_io_default = true,
				 .batch_kept_context = TP4_BATCH_KEPT_CONTEXT,
				 .fit_memory_keys = tp4_exl3_memory_keys,
				 .parallel_launch_front = true,
				 .fit_rungs = tp4_exl3_fit_rungs },
	/* TP4_EXL3's engine on an A4NX map: a fast, lossy split with no exact reference, relaxed without --numerics;
	 * its BATCH is measured with one step's sessions open, no more */
	[GPU_SPLIT_TP4_A4NX] = { .admitted_at_reference = true,
				 .relaxed_default = true,
				 .cmp_order_default = CMP_ORDER_REFERENCE,
				 .pipeline_steps_several =
					 DS41F_TP_MULTI_PIPELINE_STEPS,
				 .draft_rate_when_several = true },
	/* the same on a FITQ map (R&D): lossy, relaxed without --numerics */
	[GPU_SPLIT_TP4_FITQ] = { TP4_FITQ_SUPPORT },
	[GPU_SPLIT_TP4_FITQ2] = { TP4_FITQ_SUPPORT, .batch_every_session = true,
				  .wide_map = wide_map,
				  .front_rows = STEP_WIDE_MOST_ROWS,
				  .front_sessions = 4u, .front_free_mib = 256u,
				  .front_card_key = "--tp_sum_card=",
				  .front_math_key = "--prefill_fast_math=",
				  .front_fast = 49u, .front_card_fast = 61u,
				  .front_upper = DS41F_FAST_UPPER,
				  .axis_words = tp4_fitq2_words,
				  .focus_shares = tp4_fitq2_shares,
				  .batch_words = tp4_fitq2_batch_words,
				  .batch_shared_chunks = true,
				  .decode_share_several =
					  DS41F_FITQ2_FOCUS_SHARE,
				  FITQ2_AXIS_TEXTS("TP4_FITQ2", "TP4_FITQ") },
	/* PP5's pipeline over a hybrid map (the CMPs' routed experts A4NX, the PRO's original): PP5's policy, its
	 * attention and shared experts PP5's arithmetic */
	[GPU_SPLIT_PP5_A4NX] = { .admitted = true,
				 .admits_exact = true,
				 .cmp_order_default = CMP_ORDER_RELAXED,
				 .pipeline_steps_several =
					 DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS,
				 .engram_step_io_default = true },
	/* the same over a FITQ 2.0 folder */
	[GPU_SPLIT_PP5_FITQ2] = { .admitted = true,
				  .admits_exact = true,
				  .cmp_order_default = CMP_ORDER_RELAXED,
				  .pipeline_steps_several =
					  DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS,
				  .engram_step_io_default = true,
				  .mixed_chunks_default =
					  PP5_FITQ2_MIXED_CHUNKS,
				  .fit_spare_word = PP5_SPARE_WORD,
				  .axis_words = pp5_fitq2_words,
				  FITQ2_AXIS_TEXTS("PP5_FITQ2", "PP5_A4NX") },
	/* PP5_FITQ2 without the PRO: its policy and its words over four cards */
	[GPU_SPLIT_PP4_FITQ2] = { .admitted = true,
				  .admits_exact = true,
				  .cmp_order_default = CMP_ORDER_RELAXED,
				  .pipeline_steps_several =
					  DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS,
				  .engram_step_io_default = true,
				  .mixed_chunks_default =
					  PP5_FITQ2_MIXED_CHUNKS,
				  .fit_spare_word = PP5_SPARE_WORD,
				  .axis_words = pp5_fitq2_words,
				  FITQ2_AXIS_TEXTS("PP4_FITQ2", "PP5_A4NX") },
};

_Static_assert(DS41F_LADDER_FINE_COUNT <= MODEL_LADDER_FINE_MOST,
	       "the engine's ladder holds the fine programs");

/* --prefill_ladder_fine's programs, in the ladder's order */
static const uint32_t ladder_fine_rows[DS41F_LADDER_FINE_COUNT] = { 1792u,
								    1280u,
								    768u };

const struct model_prefill_schedule ds41f_prefill_schedule = {
	.ladder_top = DS41F_CHUNK_LADDER_TOP,
	.ladder_1536_rows = DS41F_LADDER_1536_ROWS,
	.ladder_fine_rows = ladder_fine_rows,
	.ladder_fine_count = DS41F_LADDER_FINE_COUNT,
	.fine_wide_rows = DS41F_TAIL_LONG_WIDE_ROWS
};

/* DS41F_MENU_FITQ2: 28 Dec 2026, the 2.60 map at 1M with four sessions, chunks of 2,048 rows; the last two programs,
 * which four sessions never take, by the other menu's proportion to the one of 24 rows. tp4_fitq2_words names the
 * same programs and costs. */
const struct ds41f_batch_menu ds41f_batch_menus[DS41F_BATCH_MENUS] = {
	[DS41F_MENU_MAPS] = { .rows = { 8, 8, 12, 12, 16, 24, 32, 48 },
			      .verifiers = { 1, 2, 2, 4, 4, 4, 8, 8 },
			      .step_us = { 19500, 21500, 28600, 30000, 32000,
					   39000, 46000, 58000 } },
	[DS41F_MENU_FITQ2] = { .rows = { 8, 8, 8, 12, 16, 24, 32, 48 },
			       .verifiers = { 1, 2, 4, 4, 4, 4, 8, 8 },
			       .step_us = { 14300, 18800, 19700, 26300, 30500,
					    37400, 44000, 55500 } }
};
