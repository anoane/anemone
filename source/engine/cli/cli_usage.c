/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_usage.c: the usage text a refused command line prints (run_program's usage branch, cut by its anchors): the
 * engine's pieces, and the model's at their places among them through its options part.
 */
#include <stdio.h>

#include "cli_state.h"
#include "cli_policy.h"
#include "engine/program/step_records.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "engine/runtime/speculation/draft_lookup.h"
#include "engine/runtime/step/step.h"
#include "engine/server/server.h"
#include "engine/storage/load/loader.h"
#include "engine/storage/load/tp_load.h"
#include "models/model_entry.h"
#include "models/model_prompt.h"
#include "models/model_options.h"

/* the model's usage piece at place, when it has one */
static void model_usage_piece(enum model_usage_place place)
{
	const char *const piece = model_options()->usage_pieces[place];
	if (piece != NULL)
		(void)fputs(piece, stderr);
}

void wrong_usage(void)
{
	/* A build with no model (make no_models), or a model without options, has no model's options or limits to
	 * describe: what it can say. */
	if (!model_options_present()) {
		(void)fputs(
			"usage: anemone load|generate|serve|capture [options] ...: this build carries no model whose"
			" options it can read; a build with the model folders of source/models (make) runs them\n",
			stderr);
		return;
	}
	if (is_capturing)
		(void)fputs(
			"usage: anemone capture [generate's options and axis flags] --capture_golden=ROOT"
			" --capture_cases=KEYS --capture_out=OUT [--capture_rows=1..8 (default"
			" speculative_depth + 1)] [--capture_positions=N (default all)] [--capture_free=0|1]"
			" [--capture_store=logits|topk64|scores] [--capture_reference=REF (with scores)]"
			" TABLES PACK | --model_dir=FOLDER\n",
			stderr);
	/* Separate usage strings stay within ISO C99's 4095-byte literal limit. */
	(void)fputs(
		"usage: anemone load|generate|serve [--model=FOLDER (default the build's first model)]"
		" [--card_order=1,0,2]"
		" [--numerics=exact|relaxed|fast (default exact, tp4_a4nx, tp4_fitq and tp4_fitq2 relaxed;"
		" relaxed/fast enable fixed alternate CMP sums)]"
		" [--placement=pp5|tp4_pro|tp4_exl3|tp4_a4nx|tp4_fitq|pp5_a4nx|tp4_fitq2|pp5_fitq2|"
		"pp4_fitq2|tp2_pp2_pro|tp2_single_single_pro"
		" (default pp5; TP experimental; tp4_a4nx: tp4_exl3's engine on an A4NX map, fast and lossy:"
		" golden 435 at R=6 top-1 93.89 %, PPL 1.0996x of exact; tp4_fitq: the same engine on a FITQ map,"
		" R&D; pp5_a4nx: PP5 over a hybrid map, the CMPs' layers A4NX, the PRO's original; tp4_fitq2 and"
		" pp5_fitq2: tp4_exl3's engine and PP5 over a FITQ 2.0 folder, --fitq2_dir; pp4_fitq2: pp5_fitq2 and"
		" its defaults over the four CMP cards alone, no PRO; anemone help axes)]"
		" [--fitq2_dir=FOLDER[,FOLDER..] (default --model_dir's fitq2; the routed experts from a FITQ 2.0"
		" folder, everything else from the original pack; a further folder holds copies of some shards)]",
		stderr);
	model_usage_piece(MODEL_USAGE_AFTER_PLACEMENT);
	model_usage_piece(MODEL_USAGE_AFTER_PLACEMENT_SECOND);
	(void)fputs(
		" [--weights=original|exl3 (default: what --placement and the pack imply; alone, exl3 selects"
		" tp4_exl3; a conflicting --placement or pack refuses)]"
		" [--model_dir=FOLDER (tokenizer.bin and original.anemone or NAME.exl3map (--exl3_map; tp4_a4nx's"
		" default a4nx.exl3map, tp4_fitq's fitq.exl3map, pp5_a4nx's pp5_a4nx.exl3map)"
		" from FOLDER, in place of the tables and pack arguments; links are followed to regular files)]"
		" [--exl3_map=NAME (with --model_dir and the EXL3 map: NAME.exl3map in FOLDER, default model;"
		" one folder holds several maps of one model)]"
		" [--safetensors_dir=FOLDER (a published safetensors folder, unmodified, in place of original.anemone;"
		" the tables from --model_dir or TABLES, and no PACK, or one EXL3 map)]"
		" [--exl3_unrated_map=0|1 (default 0; 1: an EXL3 map whose descriptor records no quality"
		" (quality none), or with no descriptor and a pack the model does not list as established, is"
		" served with no quality claim; refused otherwise)]",
		stderr);
	model_usage_piece(MODEL_USAGE_AFTER_UNRATED_MAP);
	model_usage_piece(MODEL_USAGE_AFTER_UNRATED_MAP_SECOND);
	(void)fputs(
		" [--tp_parallel_launch=0|1|2 (default 0, tp4_fitq, tp4_fitq2 and tp4_exl3 2; TP: the cards' graphs of"
		" a step's group launched from a thread a card, not in turn; 2: a front (prefill) step's only;"
		" the same launches a card, the same bits; on whenever TP segments run eager: --step_graphs=0 or"
		" a card whose graphs filled)]"
		" [--tp_pipeline_timer_slack=0|1 (default 1; TP at --pipeline_steps 2 or more: the group and"
		" overlap workers sleep with the card workers' 1 us timer slack, so a step's end is seen on time;"
		" 0 keeps the process's 50 us; the same bits)]",
		stderr);
	(void)fputs(
		" [--session_pool=static|elastic (default static; TP, generate and serve: elastic backs each"
		" session's pool and key tiles as it grows, in granules of a fixed address range, and admits a"
		" request only where its prompt and max_new_tokens fit the cards' free granules beside the other"
		" sessions' reserves; the same layout and bits)]"
		" [--session_pool_ahead=N (default 8192; elastic: tokens backed past a session's furthest step,"
		" rounded to multiples of N; 0 backs the live prefix alone, the over-read audit)]"
		" [--session_pool_growth=N (default 0, off; elastic, 64 or more: a request reserves its prompt and N"
		" tokens, and N more as it decodes, instead of its whole limit; where the pool runs out, the youngest"
		" running session is paused in host memory and goes on when there is room, with the same tokens)]"
		" [--session_host_copy=0|1|2 (default 0; elastic, R&D: a page-locked host copy of every slot's pool"
		" and key tiles, downloaded behind the steps every 1024 tokens of a session."
		" 2 also backs each slot's first reach at open on TP4_FITQ2)]"
		" [--session_pool_tokens=N (test only; default 0, none; elastic: each card's pool backs at most what"
		" one session of N tokens holds there, below its free memory; startup refuses a cap short of every"
		" slot's first step)]",
		stderr);
	model_usage_piece(MODEL_USAGE_AFTER_PARALLEL_LAUNCH);
	(void)fputs(
		" [--batch_rows=R[,R..] (1..64 each; the TP4 splits of a map with"
		" --pipeline_steps=1: BATCH programs of those"
		" rows in place of the thin ones, several sessions' rounds a step; 8 rows or fewer walk as thin"
		" programs)]",
		stderr);
	model_usage_piece(MODEL_USAGE_AFTER_BATCH_ROWS);
	(void)fputs(
		" [--batch_verifiers=V[,V..] --batch_step_us=0|US[,US..] (1..8 verifiers, up to 16 with a"
		" TP4 FITQ2 batched draft on all ranks. A sole 16/16 runs anchors only. Cost 0 turns planning off."
		" Qualified BF16/device-draft-5 menu"
		" defaults for rows 8,8,12,12,16,24,32,48 / verifiers 1,2,2,4,4,4,8,8, on tp4_fitq2 also"
		" 8,8,8,12,16,24,32,48 / 1,2,4,4,4,4,8,8, or the programs of these a serve keeps for its sessions,"
		" when policy is omitted)]"
		" [--batch_plan_ties=0|1 (default 0; 1: the plan verifies drafts of equal reach all or none;"
		" drafts only)]",
		stderr);
	model_usage_piece(MODEL_USAGE_AFTER_PLAN_TIES);
	(void)fputs(
		" [--prefill_ladder_1536=0|1|2 (1 adds 1536 rows below larger widths,"
		" 2 adds a guarded cold FULL. Default 2 on automatic pair menus except four slots at 2048, else 1)]"
		" [--prefill_ladder_fine=0|1 (default 1 with --wide_rows=2048 and no BATCH; 1792, 1280 and 768"
		" rows alike)]",
		stderr);
	/* the load's options: a literal of their own (each at most 4095 bytes, ISO C99) */
	(void)fprintf(
		stderr,
		" [--tp_load_threads=0..%u (default %u; TP placements: the cards' load on N workers beside the"
		" host arena's, the same bytes; 0: the serial loads)]"
		" [--tp_load_reads_per_copy=0..%u (default %u; reads in flight a copy at most, 0: no limit)]"
		" [--tp_load_host_threads=0..%u (default %u; the host arena's threads; 0: as many as"
		" --tp_load_threads)] [--tp_load_copy_split=0..2 (default 2: prefer host first, cards last"
		" or balance across FITQ drives. A role that has claimed its last read leaves"
		" its copy to the other; 1: each role only its preferred copy; 0: each read from the copy"
		" soonest to finish it)]"
		" [--storage_profile=PATH|off (default auto reload; never auto tune)]"
		" [--replica_external=0|1 (default 0; networks never qualify)]"
		" [--replica_floor_percent=0..99 (default 20)]"
		" [--engram_ram_percent=auto|0..100 (default auto: 100 when the tables fit MemAvailable,"
		" else the largest whole share that fits, else 0; immutable tables only)]"
		" [--engram_fit_only=0|1 (generate: print the Engram fit and stop before any card)]"
		" [--engram_sources=PACK[,PACK...] (optional independent table sources)]"
		" [--engram_io=0|1 (default 0; 1: prepared io_uring batches)]"
		" [--engram_cache_mib=0..32768 (default 0; bounded disk block cache)]"
		" [--turbo-nvme-engrams=0|1 (default 0; interleave admitted table sources)]"
		" [--engram_step_io=0|1 (default 1 serving any split but tp4_a4nx and the TP2 ones from disk"
		" tables, else 0; 1: a step's blocks read at once on I/O threads per copy)]"
		" [--engram_io_threads=1..4 (4 with TP4_FITQ2 row owners, else 2)]"
		" [--engram_spin_us=0..100000 (default 200)]"
		" [--engram_io_method=0|1|2 (auto, io_uring, Linux AIO)]"
		" [--engram_io_pin=0|1 (default 1)]"
		" [--engram_scan_threads=0..4 (default 2: the startup digest scan reads every copy at once"
		" with two readers a copy; 0: one reader, copy by copy)]"
		" [--engram_hot_set=FILE --engram_hot_sha256=HEX (a static hot set of table blocks, from"
		" `engram_io_bench hot_build`, held in RAM and served like the RAM prefix; default none)]"
		" [--engram_hot_mib=1..65536 (default 512: the most RAM the hot set may hold)]"
		" [--turbo_load=0|1 (default 1: the source's receipted whole or part copies"
		" on drives that hold none of the given copies are read beside them; 0: exactly the given"
		" copies)]"
		" [--load_tuned_weights=0|1 (default 0: with a storage profile the readers steal pieces;"
		" 1: its weights pick each piece's copy)]"
		" [--map_reads=0..4 (default 4: 3 with replicas, else 1; 3: an EXL3 map's aligned pieces"
		" O_DIRECT, the rest buffered then dropped from the page cache; 0: all buffered and kept; 1:"
		" all buffered then dropped; 2: aligned O_DIRECT, rest kept)]",
		TP_LOAD_MAXIMUM_WORKERS, DEFAULT_TP_LOAD_THREADS,
		TP_LOAD_MAXIMUM_WORKERS, DEFAULT_TP_LOAD_READS_PER_COPY,
		TP_LOAD_MAXIMUM_WORKERS, DEFAULT_TP_LOAD_HOST_THREADS);
	(void)fprintf(
		stderr,
		" [--reader_threads_per_copy=1..%d (default %d, %d from a safetensors folder:"
		" the PP loader's readers a copy)]"
		" [--card_memory_kept_free_mib=N]"
		" [--kernel_stack_release=0|1 (default 1: the driver's memory for kernels' local memory, which none"
		" here uses, back to the cards before the fit: 148 MiB a CMP, 282 the PRO; the same bits)]"
		" [--load_piece_mib=0..64 (default 0: 16 MiB; both loaders' read: the PP piece and slot, the TP"
		" host chunk; the knob wins over a profile, a profile over the default)]"
		" [--pro_emulation=0|1 (default 0: the PRO's own arithmetic, bits depend on the placement)]"
		" [generate and serve: --rows=R[,R] (1..%u; a second, lower count: a narrower program for the steps it"
		" holds; the same bits; unused with --batch_rows, which a TP split's serve sets from two sessions on)"
		" --context_tokens=1..%u (default %u: 1M a session, a multiple of 16)"
		" --generated_tokens=N --seed=N --temperature=X --top_p=X"
		" --reasoning_effort=0..%u --linear_profile=0|1 --linear_order=0|1",
		LOADER_MAXIMUM_READER_THREADS_PER_COPY,
		LOADER_DEFAULT_READER_THREADS_PER_COPY,
		LOADER_FOLDER_READER_THREADS_PER_COPY, LINEAR_MAXIMUM_ROWS,
		model_descriptor()->context_most,
		model_descriptor()->context_most, MODEL_PROMPT_MOST_EFFORT);
	model_usage_piece(MODEL_USAGE_AFTER_LINEAR_ORDER);
	(void)fprintf(
		stderr,
		" [--cmp_order=reference|relaxed (default reference;"
		" relaxed changes CMP trunk/expert sums and state bits)]"
		" --step_graphs=0|1|2 (default 0/eager; 2: also the prompt chunks' second form beside decoders)"
		" --pipeline_steps=1..%u"
		" (multi-session THIN serve with device or hybrid draft: 5 on PP5, PP5_A4NX and PP5_FITQ2, 2 on TP,"
		" else 1 before axes; TP4 THIN base 2 even with one slot; with --concurrency=multiple on serve,"
		" 8 on PP5 and PP5_A4NX, 5 on PP5_FITQ2)"
		" [--pipeline_arrival=queued|front|returns|all (default queued; front in the axis base of pp5, pp5_a4nx"
		" and pp5_fitq2, all with their --focus=prefill)]"
		" [--tp_pipeline_overlap=0|1 (default 0; 1: original TP4_PRO prefix and native tail on"
		" disjoint workers, depth>=2; per-flight downloads retire before prefix scratch reuse)]"
		" --prefill_cone=0|1"
		" --wide_rows=0|64..%u (default 0 before axes. TP4_FITQ2 takes 4096 with --tp_sum_card or"
		" --exactness=fast. Requires --prefill_cone=1) --full_steps=0|1 (default 1)"
		" [--prefill_margin=1..3967 (default 127; 3967 the reference's; with --chunks_in_flight=1,"
		" the exact plan"
		" (64-row chunks only where 1,024-row chunks, two in flight, take them): full rows beyond"
		" a prompt's cone; fewer: more front rows, the same bits, a kept prefix there runs a cone"
		" again)] [--prefill_fast_plan=0|1 (default 0; 1 with --chunks_in_flight=1: the largest"
		" chunk that fits, the reference tail's rows in larger chunks too: other bits)]",
		STEP_PIPELINE_MOST, STEP_WIDE_MOST_ROWS);
	/* Separate literals for prompt order and drafts, each at most 4095 bytes (ISO C99). */
	(void)fputs(
		" [--prefill_order=0|1|2|3|4 (mapped TP4 BATCH serve axes 3, raw qualified tuple 2, else 0;"
		" 3: shortest with"
		" concurrent short tails;"
		" 2: the prompt with the fewest rows left first, prompts with about as many left sharing chunks"
		" round-robin; 4: 3 with equal prompts one after another; 1: in their commands' order, each"
		" first token behind its own prompt; 0: the turns, a chunk each; the same chunks)]"
		" [--prefill_prompt_chunks=0|1 (serve: 1 on TP THIN and in the PP5, PP5_A4NX and PP5_FITQ2"
		" bases except exact, else 0; 1 keeps prompt chunks out of other sessions' decode steps)]"
		" [--prefill_order_wait=0..1024"
		" (default 16; with 2: after N"
		" steps of shorter prompts in a row, a step of the oldest; 0: none)]"
		" [--prefill_join_tail=0|1|2|3 (TP4_FITQ2, default 3 with --exactness=fast at 4096 rows,"
		" else 0. One cold prompt, other bits:"
		" 1 joins its tail in a 1920 or 640 row step; 2 also pads one full step through 2048 tokens,"
		" 3 with --wide_rows=4096 merges the last step at 2562-2817 and from 3842 tokens, with bit 32 of"
		" --prefill_fast_math and a fifth card at nearly every length from 281)]"
		" [--prefill_taper=0|1 (PP5 and PP5_FITQ2 serves with shared chunks, default 1: a lone cold"
		" prompt takes 320, 256 and 192 row steps)]"
		" [--prefill_chat_turns=0|1 (default 0; 1, with --prefill_ladder_halves=1: of several chats that go"
		" on by up to 2,048 new tokens each the one with the fewest left first; the same bits)]"
		" [--prefill_lead_chunks=1..4 (default 1: every prompt a chunk a turn; n: of two or more"
		" prompts with chunks the one with the fewest rows left n chunks a turn, every other one, so"
		" its last steps run beside the others' chunks; the same bits)]"
		" [--prefill_shared_chunks=0|1 (default 1 on eligible pp5 and pp5_fitq2 serves in reference order,"
		" else 0; 1: a chunk holds rows of several prompts."
		" TP4_FITQ2 BATCH serve: experimental, shortest first, only rows of the same form)]"
		" [--prefill_ladder_halves=0|1 (default 0; 1, with shared chunks: chunks of 512 and 128 rows"
		" too, so that a prompt's end takes fewer of them; same bits)]"
		" [--prefill_mixed_chunks=0|1|2 (with shared chunks default 1 on PP5, 2 on PP5_FITQ2, else 0;"
		" PP5 takes 0 with prefill focus; 1: a short prompt's chunk"
		" beside a long one takes the long one's next rows too; 2: and a prompt of three chunks or more"
		" takes up to eight a turn beside one with over four times its rows left; same bits)]",
		stderr);
	(void)fprintf(
		stderr,
		" [--prefill_cone_skip=0..3 (default 1: a full step's rows past the cone skip the decoder"
		" layers' attention cores, the wide trunks of CMP cards and the routed experts (not"
		" tp4_pro's and tp2's), the same bits; a later prompt keeping"
		" --prefill_margin tokens fewer or more runs no cone again; 2: the last row's cone, one fewer;"
		" 3: 1 with every trunk; 0: none skip)]"
		" --chunks_in_flight=1..%u (default 1, the exact plan; 2 the reference plan)"
		" [--prefill_first=0|1] [--draft_learned_acceptance=0|1 (default 1 for tp4_exl3, 0 elsewhere)]"
		" [--draft_session_acceptance=0..11 (pp5_a4nx and pp5_fitq2 default 6, or 0 with"
		" --concurrency=multiple unless --focus=decode; pp5_fitq2 serve with single 0;"
		" tp4_pro with --focus=decode 6; elsewhere 0)]"
		" [--draft_start_economic=0|1 (default 1; 1: a"
		" command's first device-draft round at the policy's depth, not a probe of one draft)]"
		" [--draft_lone_fixed=0|1 (default 1; 1: while one session is live, the rate objective several"
		" sessions chose drafts at the fixed depth, as one session does)]"
		" [--draft_lone_rounds=0|1 (default 0, 1 also cuts lone rounds with --draft_policy=1 on pipelines)]"
		" [--draft_round_steps=1..4 (default 1; 2 in PP5's axis base and on a pp5_fitq2 serve with"
		" --concurrency=single; with --draft_policy=2 or policy 1 plus --draft_lone_rounds=1 and"
		" --pipeline_steps=2 or more: while one session is live, its round in up to so many steps that follow"
		" each other down the pipeline)]"
		" --speculative=0|1|2|3 (default 0; with --rows=2 or more) --draft=lookup|dspark|hybrid"
		" --draft_block=5..7 (default 5)"
		" [--draft_sampled_block=0|5..7 (default 0: --draft_block; 5 where --draft_round_steps is 2 by default;"
		" the block of a request with a temperature"
		" above 0, at most --draft_block; the pipelines)]"
		" --draft_positions=1..%u (default %u, at most --rows less 1)"
		" --speculative_depth=N (alias; device draft at most --draft_block;"
		" multi-session needs pipeline)"
		" --draft_policy=0..3 (fixed|cost|rate|adaptive; the TP4 splits of a map: default 0 single-slot THIN"
		" and with --category=code, else 2; PP5 2, pp5_fitq2 serve with --concurrency=single 2; tp4_pro, and"
		" pp5_a4nx and pp5_fitq2 with multiple, 0, or 1 with --focus=decode; elsewhere 1)"
		" --draft_threshold=0..1000 (default 100)"
		" --draft_base_us=1..1000000000 (without an axis row: tp4_exl3 default 14300, elsewhere 12700)"
		" --draft_tail_us=0..1000000000 (tp4_exl3 default 0, elsewhere 2200)"
		" --draft_row_us=1..1000000000 (tp4_exl3 default 690, elsewhere 2700)"
		" --draft_probe_rounds=1..1048576 (default 8; 3 on a serve of pp5_fitq2 and pp4_fitq2 but with"
		" --concurrency=single)"
		" --hybrid_lookup_prior=0..1000 (default 500, weight two reached outcomes)"
		" --draft_calibration=FILE (112 probabilities per thousand: mode/position/bin)"
		" --hybrid_lookup_min=1..16 (default 3; suffix match, at most --lookup_ngram_max)"
		" --lookup_ngram_max=1..%u (default %u) --lookup_ngram_min=1..max (default %u)]"
		" [--layout=<placement text (placement.h), in place of the fill>]",
		STEP_PIPELINE_MOST, SERVING_DRAFT_MOST, SERVING_DRAFT_MOST,
		DRAFT_LOOKUP_MOST_NGRAM, DEFAULT_LOOKUP_NGRAM_MOST,
		DEFAULT_LOOKUP_NGRAM_LEAST);
	(void)fprintf(
		stderr,
		" [serve: --session_slots=1..%u|max (default max: as many sessions as fit at the"
		" context, up to the split's served bound)"
		" --queue_depth=1..%u (default %u)"
		" --user_queue_depth=1..queue_depth (default half queue_depth, at least 1;"
		" without --key_file all of it)"
		" --queue_pass_loads=0|1 (default 0, allow another named session past a load)"
		" --queue_overtakes=0..%u (default 0: a user's requests start in their order)"
		" --draft_usage=none|compact|full (default compact)"
		" --dsml_parsing=tolerant|reference (default tolerant)"
		" --bind_address=%s --port=1..%u --key_file=<file> --model_alias=<name>[,<name>...]"
		" --session_directory=<snapshots of sessions>"
		" --prefix_reuse=0|1 (default 1; 0 disables GPU prefix reuse and refuses session_directory)"
		" --prefix_reuse_tokens=N (default %u on the TP splits, 0 on the pipelines' serve;"
		" a kept prefix under N is read again, except a short prompt's on TP4_FITQ and TP4_EXL3; 0: any)"
		" --prefix_reuse_exact=0|1|2 (default 0; 1 final-row repeat; 2 cold boundaries;"
		" fixed exact plan; prefill_chunk_rows=prefill_decode_rows=0;"
		" multiple slots require prefill_first=1 or prefill_order; no snapshots)"
		" --metrics=0|1 --live_stats=0|100..60000 --live_stats_format=text|json|table"
		" --stats_users=<names>] [generate: <messages file>]"
		" [generate and serve: <front-end tables file>] <pack copy> [... up to %d copies]\n",
		SERVING_SLOTS_MOST, SERVER_MOST_WAITING,
		SERVER_DEFAULT_QUEUE_DEPTH, SERVER_MOST_WAITING,
		SERVER_DEFAULT_ADDRESS, SERVER_MOST_PORT, STEP_WIDE_LEAST_ROWS,
		STORAGE_MAXIMUM_COPIES);
	(void)fputs(
		"       anemone stats [--host=127.0.0.1] --port=N [--key_file=F]"
		" [--interval_ms=1000] [--format=text|json|table] [--once]\n"
		"       anemone keygen --user=<username>\n",
		stderr);
	/* the tail programs' options: a literal of their own (each at most 4095 bytes, ISO C99) */
	(void)fputs(
		"       serve caches: [--cache_scope=0|1|2 (default 0: API user plus session/cache signals;"
		" 1: API user; 2: global)] [--session_grace_seconds=0..3600"
		" (default 30; 0 disables affinity grace)]"
		" [--image_allow_private=0|1 (default 0)]"
		" [--image_download=0|1 (default 1)]"
		" [--image_tokens=64..1024 (default 1024: one image's most prompt tokens)]"
		" [--image_prefix=0|1 (default 1; tp4_pro, tp4_exl3, tp4_a4nx 0: keep what is before a new image)]"
		" [--image_encoder_by_fit=0|1 (default 1; pp5: the image encoder's card holds the most sessions)]"
		" [--image_session_rows=0..8192 (default 0: by the fit; a session's window of its images' rows)]"
		" [--image_queue=0|1 (default 1; pp5: images are encoded beside the steps, not between them)]"
		" [--anthropic_messages=0|1 (default 0; bounded Messages API)]"
		" [--chat_render=0|1 (default 0; a prompt's token ids for a router)]"
		" [--session_fork=0|1 (default 0; exact same-owner independent slot clone, cache_scope=0)]"
		" [--session_save_tokens=N (default 1024)] [--session_load_tokens=N (default 256)]"
		" [--shared_prefix_tokens=N (default 0: off)]"
		" [--session_idle_save_seconds=1..86400 (default 120)]"
		" [--session_file_limit_seconds=1..3600 (default 10: a session file whose disk moves nothing)]"
		" [--driver_call_limit_seconds=0..3600 (default 120: a driver call that does not return ends"
		" the process, during a start it is only named; 0: off)]"
		" [--session_directory_mib=N (default 262144: the snapshots' most MiB, the least needed go)]\n",
		stderr);
	(void)fputs(
		"       serve: [--prefill_pairs=0|1 (pair small FULL steps of a lone cold prompt. Default 1 for"
		" TP4_FITQ2 BATCH at 1M with 448 split and graph room, four slots at 4096 rows with a sum card"
		" or at 2048 without it, four fitted slots on a narrow map, one on a wide map,"
		" or one explicit slot with fast math 17. Default 0 elsewhere)]\n"
		"       generate and serve, the exact plan's tail: [--prefill_tail_rows=0|128|320|448"
		" (default 128, 448 with --wide_rows=2048 and no BATCH and on tp4_fitq2's BATCH, where it"
		" applies: tp4_exl3, --chunks_in_flight=1, --wide_rows of 1024 or more, --exl3_tc_moe=1,"
		" --tp_trunk_mma=1: the exact plan's 64-row tail chunks two (320: five, 448: seven or five,"
		" else two) a step, each in the 64-row chunk's forms; 0 one a step)]"
		" [--prefill_ladder_1024=0|1 (default 1; 1 with --wide_rows above 1024: programs of 1024 rows"
		" in the ladder too, the exact plan's same bits in fewer steps)]"
		" [--prefill_front_tail=0|1|2 (default 1 where the tail program applies, 2 with the 448-row"
		" tail: a wide one for the front region's tail too, its bits; 2: its 320- and 448-row ones and"
		" the thin-tail ones too)]",
		stderr);
	model_usage_piece(MODEL_USAGE_AFTER_FRONT_TAIL);
	(void)fputs(
		" [--prefill_thin_tail=0|1|2 (default 1 with the tail program and no BATCH: full programs of 16"
		" to 56 rows take the tail's"
		" rows short of a 64-row chunk in one step, each row in a thin step's forms. 2 keeps the"
		" larger BATCH programs for one cold prompt with one or four explicit slots."
		" Default 2 on TP4_FITQ2 BATCH with four fitted"
		" slots or the one-slot menus of --prefill_pairs, with device drafts, separate chunks"
		" and the ordinary plan when space permits. 0 keeps"
		" the decode menu)]",
		stderr);
	model_usage_piece(MODEL_USAGE_AFTER_THIN_TAIL);
	(void)fputs(
		" [serve, with --prefill_order=1|2|3: --prefill_decode_every=0..64 (default 0; N: after N chunk"
		" steps of the head prompt in a row, a step of the decoding sessions first; 0: the turns"
		" alone)]\n",
		stderr);
	(void)fprintf(
		stderr,
		"       TP n-gram gathers: [--engram_shared=0|1 (default 0;"
		" identical table masks share host rows)]"
		" [serve, --pipeline_steps=1: --engram_ahead=0|1 (default 1:"
		" the next chunk's rows gathered while a chunk runs)]\n"
		"       exact prefill plan: [--prefill_chunk_rows=0|%u..%u (whole granules up to --wide_rows;"
		" default 0; cap chunks before the original tail)] [serve: --prefill_decode_rows=0|%u..%u"
		" (qualified BATCH default 1024, the wide rows for eligible multi-session TP4 map THIN,"
		" other recipes 0; cap while a decoder is ready;"
		" --prefill_decode_every=N overrides the interval)]"
		" [--prefill_decode_rounds=1..64 (ordinary decode rounds per interval;"
		" see --help-scheduling for defaults)]"
		" [--prefill_focus_share=0|1 (default 0, tp4_fitq2 only, 1 uses the shares by focus)]"
		" [--prefill_decode_share=0..100 (with a nonzero cap, qualified BATCH or multi-session TP4 map THIN 20,"
		" 30 on tp4_fitq2 BATCH, 22 there with focus=prefill or ttft, else 0; more"
		" rounds, up to so many percent of the time beside a prompt; 0: --prefill_decode_rounds alone)]"
		" [--prefill_decode_waiters=0|1 (BATCH default 0, others 0; 1: original chunks and one decode"
		" round while"
		" multiple prompts remain)]\n",
		STEP_FULL_GRANULE_ROWS, STEP_WIDE_MOST_ROWS,
		STEP_FULL_GRANULE_ROWS, STEP_WIDE_MOST_ROWS);
	(void)fputs(
		"       scheduling examples and measured tradeoffs: anemone serve --help-scheduling\n",
		stderr);
	(void)fputs("       prefix-stable prefill: "
		    "[--prefill_prefix_stable=0|1 (default 0; "
		    "experimental TP4 BF16"
		    " fixed-capacity plan at wide_rows 1024/2048; new "
		    "cold references; one chunk, caps 0,"
		    " reserved prefill; no images or snapshots)]\n",
		    stderr);
	(void)fputs(
		"       generate explicit tokens: anemone generate [OPTIONS] --prompt_token_ids=IDS_JSON"
		" TABLES WEIGHTS (one pack; replaces MESSAGES; JSON uint32 array, no chat formatting).\n"
		"       generate/serve: --ignore_eos=0|1 (default 0; non-speculative THIN only;"
		" 1 continues after end-token draws to the token/context limit).\n",
		stderr);
	(void)fputs(
		"       anemone replicas list [MODEL ...] [--json=0|1]\n"
		"       anemone replicas create MODEL [MODEL ...] [--copies=N] [--plan=0|1] "
		"[--copy_workers=24] [--seconds=1650]\n"
		"           [--replica_external=0|1] [--replica_floor_percent=20] [--rate_mib=0]\n"
		"       anemone replicas verify [MODEL ...]\n"
		"       anemone replicas delete MODEL | --all_models=1 [--stale=0|1] [--yes=0|1]\n"
		"           all four take [--parts=all|weights|engrams] [--drives=auto|MOUNT[,MOUNT...]]\n"
		"       anemone replicate [--rate_mib=N] [--floor_gib=N] [--prune=0|1] SOURCE [DIRECTORY ...]"
		" (turbo load's replicas: replicas.h)\n",
		stderr);
	(void)fputs("       anemone --version\n", stderr);
}
