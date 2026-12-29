/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_splits.h: the GPU splits DeepSeek-V4.1-Flash runs, its policy on each and its measured schedules
 * (model_options.h's struct model_split_support): the cli reads them.
 */
#ifndef DS41F_SPLITS_H
#define DS41F_SPLITS_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/program/numerics.h"
#include "engine/topology/gpu_splits.h"
#include "models/model_options.h"
#include "engine/program/program_records.h"

/* The engine-start ladder's and the tail programs' measured rows (the options' bounds and the cli's array sizes) */
#define DS41F_CHUNK_LADDER_TOP \
	1024u /* above it, wide_rows then 512, 256 and 64 rows (scheduler.c's exact plan: whole multiples of 256) */
/* --prefill_tail_rows: a full program of two of the exact plan's 64-row tail chunks, beside the ladder's (BATCH
 * programs take the thin ones' place, so MOST_PROGRAMS holds it), with a ladder of no 128-row program of its own */
#define DS41F_TAIL_PROGRAM_ROWS 128u
#define DS41F_TAIL_LONG_ROWS \
	320u /* --prefill_tail_rows=320: a full program of five tail chunks beside the 128-row one */
#define DS41F_TAIL_WIDEST_ROWS \
	448u /* --prefill_tail_rows=448: and one of seven beside the 320-row one */
/* --prefill_decode_share on TP4_FITQ2's BATCH: the least share of 22, 30, 40 and 60 that lets three users beside a cold
 * 60K prompt write 85 tok/s together, the prompt's first token within 22 s: 65 | 91 | 123 | 189 tok/s, after 15.7 |
 * 17.5 | 20.5 | 30.9 s (2.60 bpw map, 29 Dec 2026). 22 with --focus=prefill and ttft (tp4_fitq2_batch_words) */
#define DS41F_FITQ2_DECODE_SHARE 30u
#define DS41F_FITQ2_FOCUS_SHARE \
	40u /* the same with --prefill_focus_share=1 where no focus names its own */
#define DS41F_LADDER_1536_ROWS \
	1536u /* --prefill_ladder_1536: six whole granules of the exact plan (scheduler.c) */
#define DS41F_LADDER_FINE_COUNT \
	3u /* --prefill_ladder_fine: 1,792, 1,280 and 768 rows (7, 5 and 3 whole granules) */

/* A serve's depth with several sessions and the device draft, without BATCH (model_split_support's
 * pipeline_steps_several): PP5's flights, and the TP bases' 2 (one flight is refused there without BATCH) */
#define DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS 5u
/* PP5_FITQ2: the first layer whose routed experts keep the original weights, the PRO's (host fit, 27 Dec 2026) */
#define DS41F_PP5_FITQ2_ORIGINAL_FROM 32u
/* or none of them, where the folder's matrices hold this many thousandths of a bit a weight or more: it is close enough
 * to the original weights without them, and all its layers hold more sessions */
#define DS41F_FITQ2_WIDE_MILLIBITS 3000u
/* and its serve's --decode_lane (the axis rows it shares with PP5_A4NX give none), with --lane_pair_users_from and
 * --lane_pair_steps where so many sessions fit, and its --pair_max_users: beside a cold 60K 3 | 5 | 8 | 12 | 15 users
 * run at 179 | 258 | 356 | 387 | 394 tok/s together, the prompt's first token after 16.9 | 18.1 | 19.7 | 19.4 | 18.6 s;
 * with two steps in flight, one user each, at 129 | 133 | 138 | 131 | 132, after 14.4 | 14.9 | 15.9 | 15.2 |
 * 15.2 s (3.25 bpw map, 28 Dec 2026) */
#define DS41F_PP5_FITQ2_DECODE_LANE 5u
#define DS41F_PP5_FITQ2_LANE_USERS 5u
#define DS41F_PP5_FITQ2_LANE_STEPS 3u
#define DS41F_PP5_FITQ2_STEP_USERS 4u
/* and its --pair_users_from, two more than the steps in flight: without a prompt 8 | 12 | 16 users who write stories
 * run at 527 | 667 | 689 tok/s together, with a step for each user at 410 | 417 | 411 (2.60 bpw map, 28 Dec 2026) */
#define DS41F_PP5_FITQ2_PAIR_USERS \
	(DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS + 2u)
#define DS41F_TP_MULTI_PIPELINE_STEPS 2u
/* TP4_PRO's measured serving (30 Nov 2026, v0.0.9-beta's release check, --session_slots=max), with card 0's free MiB
 * after the arenas and before the step graphs: 1 x 1M (3723), 3 x 512K (1891) and 6 x 256K (1535) served, every slot
 * busy at once; 2 x 1M (403), 7 x 256K (615) and 12 x 128K (819) faulted on card 0 on the first request
 * (CUDA_ERROR_LAUNCH_FAILED; under compute-sanitizer the exact ring's status trap), the cause not yet known, a debt for
 * the next release. Its fit holds the session tokens and the sessions that served, and a start whose card 0 keeps
 * less than the floor between the two groups is refused, so no serve starts below the line its requests faulted at. */
#define DS41F_TP4_PRO_SERVED_TOKENS (3ull * 524288ull)
#define DS41F_TP4_PRO_SERVED_SESSIONS 6u
#define DS41F_TP4_PRO_CARD_FREE_MIB_LEAST 1280u

extern const struct model_split_support
	ds41f_splits[GPU_SPLITS]; /* its options part's splits */
/* the serve's measured prefill programs: the ladder's and --prefill_ladder_fine's (in the ladder's order) */
extern const struct model_prefill_schedule ds41f_prefill_schedule;

/* A menu of BATCH programs, sorted by rows then verifiers, and a step's measured microseconds on each. A list
 * with a program that is not in it needs explicit prices. */
struct ds41f_batch_menu {
	uint32_t rows[PROGRAM_BATCH_COSTS], verifiers[PROGRAM_BATCH_COSTS],
		step_us[PROGRAM_BATCH_COSTS];
};
enum ds41f_batch_menu_index {
	DS41F_MENU_MAPS, /* the TP4 splits of a map, with the BF16 wire */
	DS41F_MENU_FITQ2, /* TP4_FITQ2's own */
	DS41F_BATCH_MENUS
};
extern const struct ds41f_batch_menu ds41f_batch_menus[DS41F_BATCH_MENUS];

#endif
