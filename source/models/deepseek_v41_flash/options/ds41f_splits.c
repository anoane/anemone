/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_splits.c: the GPU splits DeepSeek-V4.1-Flash runs, its policy on each and its measured schedules.
 */
#include "ds41f_splits.h"
#include "ds41f_options.h"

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

/* their rerun line's price: every program's step takes a few per cent longer than with the draft on every card */
#define TP4_FITQ_BATCH_NOTE \
	"; the draft layers then run on one card, so a step takes a little longer"

/* an axis set's decode lane (its queue and areas, 72 to 100 MiB a card; the same outputs) costs no session, no count
 * and no context: the hybrid map of 1214 holds two sessions of 1M on the rotation rung, and with the lane none (21 Dec
 * 2026); one session has nothing to run beside it */
#define TP4_FITQ_SPARE_WORD "--decode_lane=0"
/* the screened head's 84 MiB on the PRO (knob_defaults sets it): no default costs a session */
#define PP5_SPARE_WORD "--head_screen=0"

/* --session_slots=max from 512K on: the most sessions, the settings', the ladder's or BATCH's. On the elastic pool the
 * ladder's is the rung of the most (cli_fit.c fit_rungs_enough), so that a card with more free memory serves no
 * fewer: at 1M with concurrency=single 17 (K3 map of 1214) and 16 (hybrid) at 1,024 rows. concurrency=balanced takes
 * the first rung (2,048 rows) where it holds half as many again as BATCH's 8, which step together (cli_fit.c
 * rung_least_over_batch): its 17 and 15 at 512K, not its 11 and 9 at 1M (host fit, 23 Dec 2026).
 * On the static pool thin steps keep the first rung that holds one (its 2,048 rows over one session more) and may so
 * serve one fewer on a card with more memory: 512K with concurrency=single, 2 sessions at 1,024 rows below the first
 * rung's 1 (host fit over free memory, both maps, 22 Dec 2026); a BATCH serve takes its rung where it holds more. At
 * 256K and below the settings hold sessions and their route stays: BATCH's eight together over the rung's 13 to 18,
 * and with concurrency=single the settings' few at full speed over the rung's more (one stream on the hybrid map: code
 * 371.6 tok/s, 329.1 on the rung). */
#define TP4_FITQ_RUNG_OVER_CONTEXT 524288u

/* The draft's layers tensor-parallel (--focus=decode's word, or the command's own) fill ranks 1 and 3: such settings
 * hold 1 to 4 sessions of 64K where the rotation rung, which levels the ranks, holds 9 and more, so there the rung is
 * weighed at every context. */
#define TP4_FITQ_RUNG_OVER_WORD "--tp_draft_layers=1"

/* from 32K on a default start keeps BATCH's 8 until thin steps hold 12: from two users on BATCH gives more tok/s, and
 * thin steps never held more than its 8 there before their plan lost its cold experts' scratch (9 to 12 at 32K to 48K
 * since: host fit, both maps, 23 Dec 2026). Below it they held 9 and more already, and the most sessions win. */
#define TP4_FITQ_BATCH_KEPT_CONTEXT 32768u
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

/* startup_policy_prepare and startup_policy_admit: PP5 is admitted at either CMP order, the TP splits at the
 * reference order (TP5 is not admitted); exact numerics are served on PP5, PP5_A4NX, TP4_PRO and TP4_EXL3; without
 * --cmp_order the TP splits take the reference order, PP5 and TP5 the relaxed one; TP4_A4NX takes relaxed numerics
 * without --numerics; a serve of several sessions
 * with the device draft runs PP5's flights or the TP depth, TP4_EXL3 takes the rate objective there, and PP5,
 * TP4_PRO and TP4_FITQ take Engram step I/O (measured, 9 Nov and 21 Dec 2026). */
const struct model_split_support ds41f_splits[GPU_SPLITS] = {
	[GPU_SPLIT_PP5] = { .admitted = true,
			    .admits_exact = true,
			    .cmp_order_default = CMP_ORDER_RELAXED,
			    .pipeline_steps_several =
				    DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS,
			    .engram_step_io_default = true,
			    .shares_chunks = true,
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
				 .draft_rate_when_several = true },
	/* TP4_EXL3's engine on an A4NX map: a fast, lossy split with no exact reference, relaxed without --numerics */
	[GPU_SPLIT_TP4_A4NX] = { .admitted_at_reference = true,
				 .relaxed_default = true,
				 .cmp_order_default = CMP_ORDER_REFERENCE,
				 .pipeline_steps_several =
					 DS41F_TP_MULTI_PIPELINE_STEPS,
				 .draft_rate_when_several = true },
	/* the same on a FITQ map (R&D): lossy, relaxed without --numerics */
	[GPU_SPLIT_TP4_FITQ] = { .admitted_at_reference = true,
				 .relaxed_default = true,
				 .cmp_order_default = CMP_ORDER_REFERENCE,
				 .pipeline_steps_several =
					 DS41F_TP_MULTI_PIPELINE_STEPS,
				 .draft_rate_when_several = true,
				 .batch_most_sessions = true,
				 .engram_step_io_default = true,
				 .parallel_launch_front = true,
				 .fit_rungs = tp4_fitq_fit_rungs,
				 .rung_over_context =
					 TP4_FITQ_RUNG_OVER_CONTEXT,
				 .rung_over_word = TP4_FITQ_RUNG_OVER_WORD,
				 .batch_kept_context =
					 TP4_FITQ_BATCH_KEPT_CONTEXT,
				 .fit_memory_keys = tp4_fitq_memory_keys,
				 .prefill_fit_rungs =
					 tp4_fitq_prefill_fit_rungs,
				 .batch_fit_rungs = tp4_fitq_batch_fit_rungs,
				 .batch_fit_rung_note = TP4_FITQ_BATCH_NOTE,
				 .fit_rung_order_key =
					 "--exl3_expert_rotation=",
				 .fit_rung_order_note = TP4_FITQ_ORDER_NOTE,
				 .fit_spare_word = TP4_FITQ_SPARE_WORD },
	/* PP5's pipeline over a hybrid map (the CMPs' routed experts A4NX, the PRO's original): PP5's policy, its
	 * attention and shared experts PP5's arithmetic */
	[GPU_SPLIT_PP5_A4NX] = { .admitted = true,
				 .admits_exact = true,
				 .cmp_order_default = CMP_ORDER_RELAXED,
				 .pipeline_steps_several =
					 DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS,
				 .engram_step_io_default = true },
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

/* Measured TP4 BF16 programs, sorted by rows then verifiers. Other layouts need explicit prices. */
const uint32_t ds41f_default_batch_rows[PROGRAM_BATCH_COSTS] = {
	8, 8, 12, 12, 16, 24, 32, 48
};
const uint32_t ds41f_default_batch_verifiers[PROGRAM_BATCH_COSTS] = { 1, 2, 2,
								      4, 4, 4,
								      8, 8 };
const uint32_t ds41f_default_batch_step_us[PROGRAM_BATCH_COSTS] = {
	19500, 21500, 28600, 30000, 32000, 39000, 46000, 58000
};
