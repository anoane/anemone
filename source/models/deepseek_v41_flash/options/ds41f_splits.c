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
 * each without the draft's layers tensor-parallel: focus=decode's --tp_draft_layers=1 leaves ranks 1 and 3 4,531 MiB
 * short at 1M and 2,048 rows, beyond every rung above (13 Dec 2026), and the draft only drafts, so a 1M context is
 * served at the default's draft rather than refused; in focus=prefill's order, the embedding not replicated before
 * the narrower rows (E0: decode after the 1M fill 118.3 tok/s at 1,024 rows without it, 109.2 at 512 with it). */
#define TP4_FITQ_DRAFT_LAYERS_DROPPED                                                 \
	"--wide_rows=1024\n--tp_draft_layers=0",                                      \
		"--wide_rows=1024\n--tp_replicated_embedding=0\n--tp_draft_layers=0", \
		"--wide_rows=512\n--tp_draft_layers=0",                               \
		"--wide_rows=512\n--tp_replicated_embedding=0\n--tp_draft_layers=0"
/* The first rung's router gather from 512-row halves (--tp_router_gather_rows=512: a 1,024-row wide step's halves
 * gathered, the same bits): 512K's 50K first token 14.59 / 14.56 s against 14.74 / 14.74 (t5p, 13 Dec 2026, ABBA,
 * probe50k EQUAL; 256K at 1,024 rows 14.70 against 14.81, t3a). The plain rung after it holds the same sessions for
 * a command that gives the gather's rows (its word then stands). */
static const char *const tp4_fitq_fit_rungs[] = {
	"--wide_rows=1024\n--tp_router_gather_rows=512",
	"--wide_rows=1024",
	"--wide_rows=512",
	"--wide_rows=1024\n--tp_replicated_embedding=0",
	"--wide_rows=512\n--tp_replicated_embedding=0",
	TP4_FITQ_DRAFT_LAYERS_DROPPED,
	NULL
};
/* focus=prefill's: first the four-way rotation with the draft's layers tensor-parallel (its alternation), at the
 * command's rows, which holds 2,048 rows where the base's settings do not (raD, 13 Dec 2026, one session of 1M: a 50K
 * first token 13.49 / 13.55 s against 15.98 / 15.95 at this ladder's 1,024 rows without the embedding replicated, a
 * 1,046,554-token one 291.4 s against 337.6, decode after it 104.9 tok/s; at 2,048 rows 512K holds 2 sessions, 256K
 * 4). Another TP sum order (TP4_FITQ_ORDER_NOTE); at the same rows it buys no prefill (raC, 256K at 512 rows: 50K
 * +0.4 %; raA, three-way at 1,024 rows: +1.5 %) and costs one-stream decode 5 to 7 % (MIA C1 structured, prose), so
 * it is a rung, taken only where the base's settings hold not the sessions (256K: one session fits 2,048 rows
 * without it, A2048 13.23 s), and no later rung takes it (without the draft's layers the rotation alone leaves rank
 * 0 3,221 MiB short at 1M). Then the embedding not replicated before the narrower rows (1M: first token 337.6 s
 * against 371.7 at 512 rows, 50K 15.98 s against 17.73, for 2.5 % slower one-stream decode; E0, 13 Dec 2026). Its
 * 1,024-row rung gathers the router from 512-row halves as the fit ladder's first does (the same bits), the plain
 * rung after it for a command that gives the gather's rows */
static const char *const tp4_fitq_prefill_fit_rungs[] = {
	"--exl3_expert_rotation=1\n--tp_draft_layers=1",
	"--wide_rows=1024\n--tp_router_gather_rows=512",
	"--wide_rows=1024",
	"--wide_rows=1024\n--tp_replicated_embedding=0",
	"--wide_rows=512",
	"--wide_rows=512\n--tp_replicated_embedding=0",
	TP4_FITQ_DRAFT_LAYERS_DROPPED,
	NULL
};
/* BATCH's (concurrency=multiple, its 1,024 rows): its set (the draft's layers tensor-parallel) holds no 512K session,
 * without the draft's layers tensor-parallel one, and with the embedding not replicated too two (M512e0, 13 Dec 2026:
 * four streams 496.6 / 365.7 / 295.2 tok/s structured / code / prose, one 371.4 / 300.2 / 195.2, MIA texts at T=0
 * equal to thin steps'); at 1M that rung holds one (V-S0). Both keep the outputs (the draft only drafts). */
static const char *const tp4_fitq_batch_fit_rungs[] = {
	"--tp_draft_layers=0",
	"--tp_draft_layers=0\n--tp_replicated_embedding=0", NULL
};

/* the rotation rung's rerun line (LONGPROBE, 13 Dec 2026: 12 cases at 1M, KL to the PP5 reference 0.00878 against
 * the 512-row route's 0.00954, equal within the interval, NLL 0.0602 against 0.0641, top-1 0.9935 both) */
#define TP4_FITQ_ORDER_NOTE                                                                     \
	"the TP sum order changes: outputs differ from the no-rotation route at the same rows;" \
	" LONGPROBE EQUAL"

/* startup_policy_prepare and startup_policy_admit: PP5 is admitted at either CMP order, the TP splits at the
 * reference order (TP5 is not admitted); exact numerics are served on PP5, PP5_A4NX, TP4_PRO and TP4_EXL3; without
 * --cmp_order the TP splits take the reference order, PP5 and TP5 the relaxed one; TP4_A4NX takes relaxed numerics
 * without --numerics; a serve of several sessions
 * with the device draft runs PP5's flights or the TP depth, TP4_EXL3 takes the rate objective there, and PP5
 * and TP4_PRO take Engram step I/O (measured, 9 Nov 2026). */
const struct model_split_support ds41f_splits[GPU_SPLITS] = {
	[GPU_SPLIT_PP5] = { .admitted = true,
			    .admits_exact = true,
			    .cmp_order_default = CMP_ORDER_RELAXED,
			    .pipeline_steps_several =
				    DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS,
			    .engram_step_io_default = true },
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
				 .parallel_launch_front = true,
				 .fit_rungs = tp4_fitq_fit_rungs,
				 .prefill_fit_rungs =
					 tp4_fitq_prefill_fit_rungs,
				 .batch_fit_rungs = tp4_fitq_batch_fit_rungs,
				 .fit_rung_order_key =
					 "--exl3_expert_rotation=",
				 .fit_rung_order_note = TP4_FITQ_ORDER_NOTE },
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
