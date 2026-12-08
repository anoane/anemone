/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_splits.c: the GPU splits DeepSeek-V4.1-Flash runs, its policy on each and its measured schedules.
 */
#include "ds41f_splits.h"
#include "ds41f_options.h"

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
				 .draft_rate_when_several = true },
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
