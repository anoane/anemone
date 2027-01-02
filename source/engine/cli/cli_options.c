/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_options.c: the generic option state, the option takers and parse_arguments with its tables.
 *
 */
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "models/model_prompt.h"
#include "common/hooks.h"
#include "engine/storage/load/loader.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/runtime/placement/placement.h"
#include "engine/storage/replicas/replicas.h"
#include "engine/engram/engram_disk.h"
#include "engine/engram/engram_fit.h"
#include "engine/storage/io/local_device.h"
#include "engine/storage/profile/storage_profile.h"
#include "engine/storage/autotune/storage_autotune.h"
#include "engine/server/server.h"
#include "engine/server/api/model_names.h"
#include "engine/runtime/placement/session_fit.h"
#include "cli_stats_client.h"
#include "cli_policy.h"
#include "engine/program/numerics.h"
#include "engine/program/step_records.h"
#include "engine/topology/gpu_splits.h"
#include "engine/topology/machine_topology.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "cli_model_folder.h"
#include "models/model_encoder.h"
#include "models/model_registry.h"
#include "models/model_head_offload.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "cli_axes.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_images.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "engine/input/image/image.h"
#include "engine/runtime/speculation/draft_lookup.h"
#include "engine/formats/pack/tokenizer_tables_pack.h"
#include "common/json.h"
#include "engine/engram/engram_step.h"
#include "engine/engram/engram_hot.h"
#include "engine/storage/load/tp_load.h"
#include "cli.h"
#include "cli_golden_capture.h"

#include "cli_state.h"
#include "engine/library/bf16_linear/dense_linear_records.h"
#include "common/option_table.h"

#define MOST_CARD_MEMORY_KEPT_FREE_MIB \
	1048576 /* a TiB: above any card, and its bytes fit in 64 bits */
#define FRACTION_OPTIONS 2 /* --temperature and --top_p */
#define TEXT_OPTIONS \
	14 /* the model, serving text, the hot set, storage profile/sources, generate's ring dump and layout */
#define MODEL_TEXT 0u /* --model: every command takes it */
#define LAYOUT_TEXT (TEXT_OPTIONS - 1u) /* the one text every command takes */
#define ENGRAM_HOT_SET_TEXT \
	(TEXT_OPTIONS - 6u) /* then its SHA-256, then the sources */
#define ENGRAM_SOURCES_TEXT (TEXT_OPTIONS - 4u)
#define STORAGE_PROFILE_TEXT (TEXT_OPTIONS - 3u)
#define DUMP_TEXT \
	(TEXT_OPTIONS - 2u) /* generate's diagnostic dump of the draft rings */
#define DEFAULT_GENERATED 64u /* tokens */
#define DRAFT_SESSION_ACCEPTANCE_MOST \
	11u /* --draft_session_acceptance's modes (scheduler_flights.c) */
#define PREFILL_CONE_SKIP_MOST \
	3u /* --prefill_cone_skip's modes (front_end_seam.h) */
#define THIN_TAIL_AUTO \
	UINT32_MAX /* THIN here, optional larger BATCH programs after fitting the sessions */
#define LADDER_FINE_AUTO \
	UINT32_MAX /* --prefill_ladder_fine not given: 1 with TAIL_LONG_WIDE_ROWS or more, no BATCH */
#define TAIL_ROWS_AUTO \
	UINT32_MAX /* --prefill_tail_rows not given: the model's tail rows where the tail program applies, its widest
				    tail rows (and so its long tail rows too) where also --wide_rows is
				    TAIL_LONG_WIDE_ROWS or more and no BATCH, its long tail rows with BATCH (gsk03:
				    with the tail overlay the 640-column cards keep 341 MiB free, cold prefill +2.3%) */
#define FRONT_TAIL_AUTO \
	UINT32_MAX /* --prefill_front_tail not given: 1 where the tail program applies, FRONT_TAIL_ALL
				      with the 448-row tail (THIN; rk04k: identical, the 30K prompt 8.214 -> 8.190 s) */
#define DEFAULT_CHUNKS_IN_FLIGHT \
	1u /* 1: scheduler.c's exact plan (the 1,024-row two-in-flight reference's bits in the largest chunks;
	      rc02ab 30K prompt 11.859 -> 9.430 s, Fraser 2.431 -> 1.857 s, identical); else so many chunks at least */
#define DEFAULT_PREFILL_MARGIN \
	127u /* the exact plan's full rows beyond a prompt's cone (scheduler.c; rc02ab: the same bits, -1.0 s at 30K) */
#define DRAFT_LOOKUP_OPTION "--draft=lookup"
#define DRAFT_DEVICE_OPTION "--draft=dspark"
#define DRAFT_HYBRID_OPTION "--draft=hybrid"
#define DEFAULT_CODE_DRAFT_BASE_US 14300u
#define DEFAULT_CODE_DRAFT_ROW_US 690u
#define DRAFT_CALIBRATION_WORD_BYTES 8u
#define DRAFT_CALIBRATION_FILE_BYTES 4096u
#define DRAFT_CALIBRATION_SPACES " \t\r\n\v\f"

const char *const *copy_paths; /* the copies of the pack, as typed */
const char *
	pack_argument; /* the first pack argument as typed (its descriptor's place), or NULL */
const char *front_end_paths
	[FRONT_END_FILES]; /* by enum front_end_file, as typed; NULL: none */
uint32_t copy_count;
/* --weights: unset keeps the family that --placement and the pack imply; --model_dir: the folder whose fixed names
 * (cli_model_folder.h) give the tables and the pack, each with its real path and its device and inode */
enum weights_family weights_family;
const char *model_dir;
const char *safetensors_dir;
const char *
	exl3_map_name; /* --exl3_map=NAME: the folder's EXL3 map is NAME.exl3map; NULL: model.exl3map */
struct model_file_record model_files[CLI_MODEL_FILES];
const struct model_file_record *model_pack; /* the folder's pack, or NULL */
const char *placement_text; /* as typed */
bool is_generating; /* generate or serve */
bool is_serving; /* serve */
bool is_capturing; /* capture: generate's path, cli_golden_capture.h's front end */
uint32_t card_order
	[BACKEND_MAXIMUM_CARDS]; /* backend cards, in the order the stages fill them */
uint32_t card_count; /* 0 until the cards are counted: all, as enumerated */
uint32_t reader_threads_per_copy; /* 0: by the source, load_readers_per_copy */
/* the TP placements' load: 0 the serial loads (the reference), N the host arena beside the cards, each on N threads */
uint32_t tp_load_threads = DEFAULT_TP_LOAD_THREADS;
/* with tp_load_threads: reads in flight a copy at most (0: no limit) */
uint32_t tp_load_reads_per_copy = DEFAULT_TP_LOAD_READS_PER_COPY;
/* with tp_load_threads: the host arena's own reads a copy at most, from an applied load section (0: no limit) */
uint32_t tp_load_host_reads_per_copy = DEFAULT_TP_LOAD_READS_PER_COPY;
/* with tp_load_threads: the host arena's threads (0: as many as the cards' load) */
uint32_t tp_load_host_threads = DEFAULT_TP_LOAD_HOST_THREADS;
/* with tp_load_threads and copies (tp_load.h, enum tp_load_split): 2 (default) host-arena chunks prefer copy 0 and
 * card extents the last copy, and a role that has claimed its last read leaves its copy to the other; 1: each role
 * only its preferred copy (the default since 9 Nov 2026); 0: each read from the copy soonest to finish it */
uint32_t tp_load_copy_split = TP_LOAD_SPLIT_STEAL;
/* the load's read size in MiB, both loaders' (the PP loader's piece and staging slot, the TP host arena's chunk); 0
 * (default): LOADER_CHUNK_BYTES and TP_HOST_LOAD_CHUNK_BYTES, 16 MiB. The knob wins over a profile, a profile over
 * the default. */
uint32_t load_piece_mib;
/* The TP host arena's read (load_section_apply): a knob given wins, then the storage profile's enabled load section
 * when it names this pack and exactly these copies, then the default; tp_load_reads_per_copy holds the readers. */
uint64_t tp_load_piece_bytes;
char storage_profile_resolved[REPLICA_PATH_CAPACITY]; /* empty: none, or off */
/* 1 (default): a single source gains its receipted replicas on other drives as copies (replicas.h); 0: it alone */
uint32_t turbo_load = 1;
/* 1: a storage profile's per-copy load weights pick each piece's copy (a static split, for comparison); 0: the
 * readers of every copy steal the next piece, so a faster drive reads more */
uint32_t load_tuned_weights;
/* the tables' RAM share: given (the knob, or a storage profile's), else auto, which the fit (engram_fit.h) decides
 * before the load; it reads ENGRAM_RAM_PERCENT until then */
uint32_t engram_ram_percent = ENGRAM_RAM_PERCENT;
enum engram_ram_source engram_ram_source = ENGRAM_RAM_AUTO;
/* 1: generate prints the Engram fit's lines and stops before the first card is touched (a diagnostic) */
uint32_t engram_fit_only;
uint32_t replica_external,
	replica_floor_percent = LOCAL_DEVICE_DEFAULT_FLOOR_PERCENT;
uint32_t engram_cache_mib;
uint32_t engram_io;
uint32_t turbo_nvme_engrams;
/* step I/O (engram_step.h), the default serving a split whose policy says so (engram_step_io_default) from disk
 * tables: one deduplicated read of a step's blocks at submit, on I/O threads per copy that verify and scatter rows;
 * the flight method, threads per copy, their busy-poll window and pinning to the drive's completion CPUs.
 */
uint32_t engram_step_io;
/* engram_step_io not given: it is its default (1 serving those splits from the disk store, else 0) */
bool engram_step_io_default, engram_front_tables;
uint32_t engram_io_threads = ENGRAM_STEP_IO_THREADS_DEFAULT;
uint32_t engram_spin_us = ENGRAM_STEP_SPIN_US_DEFAULT;
uint32_t engram_io_pin = 1, engram_io_method;
bool explicit_engram_method;
/* Step I/O's parameters given as knobs (each wins over the profile's engram section), and the disk store's admitted
 * copies in their order (engram_sources_prepare), which the section must name by their device keys. */
bool explicit_engram_threads, explicit_engram_spin, explicit_engram_pin;
uint32_t engram_scan_threads = ENGRAM_DISK_SCAN_THREADS_DEFAULT;
struct engram_steps *engram_steps;
struct engram_disk *engram_disk;
const char *engram_sources_text;
const char *storage_profile_path;
/* a static hot set of table blocks (engram_hot.h): its file, its recorded SHA-256 and its budget */
const char *engram_hot_set_path, *engram_hot_sha256;
uint32_t engram_hot_mib = ENGRAM_HOT_BUDGET_DEFAULT_MIB;
struct engram_hot *engram_hot;
struct storage_profile tuned_storage;
char storage_replica_info[STORAGE_PROFILE_METRICS_BYTES];
size_t storage_replica_info_bytes;
bool tuned_load_active;
bool tuned_engram_active, storage_profile_is_valid;
/* Profile loading turned off explicitly (--storage_profile=off or the environment): no autotune hint. */
bool storage_profile_is_off;
uint32_t tuned_load_weights[STORAGE_MAXIMUM_COPIES];
struct storage_reader *engram_source_reader;
/* an EXL3 map's reads (enum exl3_read_mode, storage_exl3.h): 0 buffered, 1 buffered then dropped from the
 * page cache, 2 direct where aligned (rh01, 3 Nov: TP4 loads 36.7-38.4 / 29.8-31.5 / 32.3 s), 3 direct where
 * aligned and dropped for the rest; MAP_READS_AUTO (default): 3 when replicas were found (rh06 / rh08, 4 Nov, with
 * the copy split: 29.7 s against 31.0), else 1 (one copy: rh08t 62.5 s with 3 against 45.9 with 1) */
uint32_t map_reads = MAP_READS_AUTO;
uint32_t card_memory_kept_free_mib;
uint32_t kernel_stack_release =
	1; /* --kernel_stack_release: the driver's stack memory back (backend_seam.h) */
/* pipeline_steps took its TP default, the model's split table's (pipeline_steps_several) */
bool pipeline_steps_defaulted;
/* --pipeline_steps, --draft_policy, --prefill_prompt_chunks, --tp_parallel_launch, --prefill_decode_rows and
 * --prefill_decode_share were given: session_defaults keeps them */
static bool pipeline_steps_was_given, draft_policy_was_given,
	prompt_chunks_was_given, parallel_launch_was_given,
	decode_rows_was_given, decode_share_was_given;
uint32_t session_slots = 1, step_graphs, pipeline_steps = 1, prefill_cone;
/* --session_slots=max was given: resolved at the placement step, as cli_state.h says at SESSION_SLOTS_MAX_* */
bool session_slots_max;
bool session_savings; /* cli_state.h */
/* 0: serial companion flights; 1: disjoint CMP-prefix and native-PRO-tail workers. */
uint32_t tp_pipeline_overlap;
/* The pipeline's schedule (step.h's step_pipeline_schedule): each the enumerator of its word (take_word); 0, the
 * driver's own schedule, unless given. */
uint32_t pipeline_order, pipeline_arrival, pipeline_retire, side_copies;
/* 0 (the default): a PRO computes with its own tensor cores (class 120 native, backend_seam.h), its outputs then
 * depend on the layers it holds; 1: it emulates class 80's sums, the same bits on every card, at 2-4 times its time */
uint32_t pro_emulation;
enum cmp_order_code cmp_order = CMP_ORDER_REFERENCE;
enum numerics_code numerics = NUMERICS_EXACT;
uint32_t exl3_unrated_map; /* 1: an EXL3 pack with no quality record is served: its descriptor's none, or no descriptor
			   * and a pack the model does not list (exl3_descriptor.h) */
/* TP: each card's graphs of a step's group launched from a thread of its own (1), only a front step's
 * (TP_PARALLEL_LAUNCH_FRONT_STEPS), or in turn (0); unset, the split's (session_defaults) */
uint32_t tp_parallel_launch;
uint32_t session_pool; /* TP: 0 static arenas, 1 the elastic session pool (step.h) */
uint32_t session_pool_tokens; /* elastic: the most tokens of sessions the pool backs a card (0: its free memory) */
uint32_t session_pool_ahead =
	STEP_POOL_AHEAD_TOKENS; /* the pool's reach past a session's furthest step */
uint32_t session_pool_growth; /* elastic: the tokens a command's reserve moves on by (0: it holds its whole limit) */
uint32_t session_host_copy; /* elastic: 1 keeps a host copy of the sessions' growing ranges (step_pool_host_attach) */
uint64_t pool_granule_bytes[BACKEND_MAXIMUM_CARDS];
uint32_t tp_pipeline_timer_slack =
	1; /* TP: the group and overlap workers sleep with the card workers' 1 us slack (step.h's group slack) */
/* BATCH (tp4_v3's host half, tp4_v3_b's programs): --batch_rows=R[,R...] (9 to 64 each) prepares BATCH programs of
 * those rows in place of the thin ones; with the queue's depth 1 (step_pipeline_start(driver, 1)); a row count
 * may repeat with --batch_verifiers (another count of draft walks: e.g. BATCH-8 of one for C1 and of two for C2) */
uint32_t batch_rows[PROGRAM_BATCH_COSTS];
/* BATCH: a step's microseconds on each BATCH program, fewest rows first: each step verifies the drafts that buy the
 * most expected tokens a microsecond (scheduler.c's step plan); none: the draft policy's depths */
uint32_t batch_step_us[SERVING_BATCH_COSTS];
bool batch_costs_were_given; /* --batch_step_us, also its 0 */
/* BATCH: each --batch_rows program's drafting sessions (its draft walks), apart from its rows: a step then takes the
 * fewest-row program holding its rows and its drafting sessions (--batch_step_us can then trim rows); none: rows / 6 */
uint32_t batch_verifiers[PROGRAM_BATCH_COSTS];
enum gpu_split_code execution_placement = GPU_SPLIT_PP5;
bool numerics_was_given;
uint32_t prefix_reuse_exact;
uint32_t prefix_reuse =
	1u; /* serve: ordinary prefix reuse unless explicitly disabled */
uint32_t prefix_reuse_tokens =
	STEP_WIDE_LEAST_ROWS; /* serve: a shorter kept prefix is read again with the prompt (queue3, 21 Dec 2026) */
uint32_t cache_scope = SERVER_CACHE_SESSION;
uint32_t image_allow_private;
uint32_t image_download =
	1u; /* serve: fetch HTTP(S) image URLs unless explicitly disabled */
uint32_t image_tokens =
	IMAGE_MOST_TOKENS; /* serve: one image's most prompt tokens */
uint32_t image_prefix =
	IMAGE_PREFIX_AUTO; /* serve: a prompt keeps what stands before its first new image */
uint32_t image_encoder_by_fit =
	1; /* serve: a layer split's image encoder on the card with which the most sessions fit */
uint32_t image_session_rows; /* serve: a session's window of its images' rows; 0: by the fit */
uint32_t image_queue =
	1; /* serve: a layer split's images on queues of their own, beside the steps */
uint32_t anthropic_messages;
uint32_t chat_render; /* serve: POST /v1/chat/completions/render */
uint32_t session_fork; /* experimental independent same-owner clones; qualification required */
#define DEFAULT_SESSION_GRACE_SECONDS 30u
uint32_t session_grace_seconds = DEFAULT_SESSION_GRACE_SECONDS;
uint32_t session_save_tokens = SERVER_DEFAULT_SAVE_TOKENS;
uint32_t session_load_tokens = SERVER_DEFAULT_LOAD_TOKENS;
uint32_t shared_prefix_tokens; /* 0: no beginning is computed for several prompts */
uint32_t session_idle_save_seconds = SERVER_DEFAULT_IDLE_SAVE_SECONDS;
#define DEFAULT_SESSION_FILE_SECONDS 10u
#define MOST_SESSION_FILE_SECONDS 3600u
_Static_assert(DEFAULT_SESSION_FILE_SECONDS * CLI_MILLISECONDS_PER_SECOND ==
		       SESSION_FILE_LIMIT_MS,
	       "the engine's default");
uint32_t session_file_limit_seconds = DEFAULT_SESSION_FILE_SECONDS;
#define MOST_DRIVER_CALL_SECONDS 3600u
uint32_t driver_call_limit_seconds =
	DRIVER_CALL_SECONDS; /* serve: a driver call open for longer ends the process; 0: none does */
uint32_t session_directory_mib = SERVER_SESSION_DIRECTORY_MIB;
uint32_t full_steps =
	1; /* with wide rows: the rows behind the front in full chunks (model_program.h's FULL) */
uint32_t chunks_in_flight = DEFAULT_CHUNKS_IN_FLIGHT;
uint32_t prefill_margin =
	DEFAULT_PREFILL_MARGIN; /* full rows beyond a prompt's cone (scheduler.c) */
uint32_t prefill_fast_plan; /* chunks_in_flight 1: the largest program that fits (other bits than exact) */
#define JOIN_GRANULES 8u /* the 2,048-row ladder */
uint32_t prefill_join_tail;
uint32_t prefill_taper = PREFILL_TAPER_AUTO; /* prefill_taper_applied */
uint32_t prefill_prefix_stable; /* fixed-capacity prefill; default off */
/* The measured bounded BATCH recipe selects shortest first; other recipes retain turns. */
#define PREFILL_ORDER_AUTO UINT32_MAX
uint32_t prefill_order =
	PREFILL_ORDER_AUTO; /* serve: prompts one at a time (scheduler.c prompt_head) */
#define PREFILL_ORDER_DEFAULT_WAIT \
	16u /* --prefill_order_wait: with --prefill_order=2, the steps before the oldest's */
#define PREFILL_ORDER_MOST_WAIT 1024u
uint32_t prefill_order_wait = PREFILL_ORDER_DEFAULT_WAIT;
uint32_t prefill_chat_turns; /* --prefill_chat_turns: the short turns of several chats first (front_end_seam.h) */
uint32_t prefill_lead_chunks =
	1u; /* --prefill_lead_chunks: the lead prompt's chunks a turn (front_end_seam.h) */
uint32_t prefill_shared_chunks =
	PREFILL_SHARED_CHUNKS_AUTO; /* a chunk holds several prompts' rows, sized by the rows left (the same) */
uint32_t prefill_mixed_chunks =
	PREFILL_MIXED_CHUNKS_AUTO; /* and a full chunk front rows of the others (the same) */
#define PREFILL_DECODE_MOST_EVERY \
	64u /* --prefill_decode_every: the most chunk steps between decoding steps */
uint32_t prefill_decode_every; /* with prefill_order: a decoding step after so many head chunks (scheduler.c) */
#define PREFILL_SCHEDULING_AUTO UINT32_MAX
_Static_assert(PREFILL_SCHEDULING_AUTO == MODEL_DEFAULT_AUTO &&
		       TAIL_ROWS_AUTO == MODEL_DEFAULT_AUTO,
	       "a default the run left unset is the model's AUTO");
/* An exact whole-granule cap even without another stream decoding. */
uint32_t prefill_chunk_rows;
uint32_t prefill_decode_rows = PREFILL_SCHEDULING_AUTO;
uint32_t prefill_decode_rounds = PREFILL_SCHEDULING_AUTO;
uint32_t prefill_decode_waiters = PREFILL_SCHEDULING_AUTO;
uint32_t prefill_focus_share;
uint32_t prefill_decode_share = PREFILL_SCHEDULING_AUTO;
uint32_t engram_shared; /* TP host gathers: identical table masks share one immutable staging block */
uint32_t engram_ahead =
	1; /* TP host gathers of the next prompt chunk while the one before it runs */
uint32_t prefill_cone_skip =
	1; /* full steps' rows past their cone: no core or routed experts (scheduler.c) */
uint32_t prefill_pairs = MODEL_DEFAULT_AUTO;
uint32_t prefill_tail_rows =
	TAIL_ROWS_AUTO; /* the 64-row tail chunks two a step, their forms (scheduler.c) */
static bool tail_rows_given; /* the command gives --prefill_tail_rows */
uint32_t prefill_ladder_1024 =
	1; /* a ladder above the model's ladder top takes a program of that many rows too
					    (ri01: with front_tail identical, 30K -82 ms) */
uint32_t prefill_ladder_fine =
	LADDER_FINE_AUTO; /* the ladder's every whole-granule count to wide_rows (with
							   1,024 and 1,536; ri07 / gsi10: identical, cold prefill
							   +0.8%, ~200 MiB a card of programs) */
uint32_t prefill_ladder_1536 =
	MODEL_DEFAULT_AUTO; /* a ladder above the model's 1,536-row rung takes a program of that many rows too
					    (ri06: identical, a 1,905-token prompt -84 ms) */
uint32_t prefill_ladder_halves; /* half of every size whose next one is a quarter of it: shared chunks take a prompt's
				 * end in fewer of them (scheduler_flights.c) */
uint32_t prefill_front_tail =
	FRONT_TAIL_AUTO; /* with the tail program: a wide one for the front region's tail
							   too (by default where the tail program applies) */
bool batch_tail_optional;
uint32_t prefill_thin_tail =
	THIN_TAIL_AUTO; /* the tail's rows short of a 64-row chunk in one full step,
							thin steps' forms (by default with the tail program, THIN) */
uint32_t prefill_first; /* serve: any session's wide or full chunk before other steps (scheduler.c) */
uint32_t prefill_prompt_chunks; /* session_defaults: by default a TP split's THIN serve */
uint32_t draft_learned_acceptance =
	1; /* the policy's acceptance table follows outcomes (scheduler.c) */
uint32_t draft_session_acceptance; /* a session's acceptances scaled by its own outcomes (scheduler.c) */
/* a command's first device-draft round at the policy's depth (scheduler.c), not a probe of one draft: other steps, so
 * other bits while the BF16 ring's owners follow a row's place in the step (with --tp_ring_column_owners=1, the
 * default: the same); 0: the probe round */
uint32_t draft_start_economic = 1;
/* while one session is live, the rate objective several sessions chose drafts at the fixed depth, as a one-session
 * serve does (scheduler_flights.c; draft_lone_fixed_applied); 0: the rate objective whatever the live sessions */
uint32_t draft_lone_fixed = 1;
/* a lone session's round in up to so many steps that follow each other down the pipeline, two sessions' in up to two
 * each (draft_policy.h) */
uint32_t draft_round_steps = 1;
uint32_t draft_lone_rounds; /* 1: a lone session's also under the cost objective (draft_policy_lone) */
uint32_t batch_plan_ties; /* the BATCH step plan cuts only between drafts of unequal reach (drafts only) */
uint32_t wide_rows; /* 0: no wide steps; else a wide program of so many rows (model_program.h) */
/* --rows: the most rows of an ordinary step, and (0: none) those of a narrower program beside it, which a step takes
 * where it holds the step's rows: a round of --draft_positions drafts is that and 1 */
uint32_t step_rows[STEP_ROW_PROGRAMS] = { 1 };
bool second_rows_given;
uint32_t second_rows_left_out;
bool second_rows_kept;
uint32_t generated_token_limit; /* 0 until given: the command's default */
/* speculative decoding (front_end_seam.h): off by default; a round verifies at most draft_positions proposals, and at
 * most --rows less 1, of the lookup drafter's n-grams of lookup_ngram_max down to lookup_ngram_min tokens */
uint32_t draft_block; /* 0 until a parse: the run's model's (its descriptor's draft.block) */
uint32_t draft_sampled_block; /* a request's that samples, where shorter; 0: draft_block (front_end_seam.h) */
uint32_t speculative, draft_positions = SERVING_DRAFT_MOST;
uint32_t lookup_ngram_max = DEFAULT_LOOKUP_NGRAM_MOST,
	 lookup_ngram_min = DEFAULT_LOOKUP_NGRAM_LEAST;
bool is_draft_given;
uint32_t hybrid_lookup_min = DRAFT_DEFAULT_LOOKUP_MIN;
uint32_t draft_trace; /* diagnostics: each device round's anchor and proposals to stderr */
struct draft_policy_record draft_policy;
static const char *draft_calibration_path;
const char *prompt_token_ids_path;
uint32_t ignore_eos;
/* 0 until a parse: the run's model's context_most, the default (owner, 9 Nov): 1M tokens a session, generate's and
 * every served one's */
uint32_t context_tokens;
uint32_t seed,
	linear_profile = LINEAR_PROFILE_PRECISION,
	linear_order =
		LINEAR_ORDER_REFERENCE; /* the exact profile: the reference's orders (core, router) */
uint32_t reasoning_effort;
bool is_seed_given; /* serve: else a request without a seed draws one */
float temperature = 0.0f, top_p = 1.0f;
/* --model: a model folder of this build (NULL: the build's default), and the entry the run serves */
const char *model_folder;
const struct model_entry *model_chosen;
const char *bind_address = SERVER_DEFAULT_ADDRESS, *key_file, *model_alias,
	   *session_directory;
const char *
	layout_text; /* placement.h's layout text in place of the fill; NULL: the fill */
uint32_t port = SERVER_DEFAULT_PORT;
uint32_t queue_depth = SERVER_DEFAULT_QUEUE_DEPTH;
uint32_t queue_pass_loads;
uint32_t queue_overtakes; /* 0: a user's requests start in their order */
uint32_t user_queue_depth; /* zero: half the global queue, at least one; all of it without a key file */
const char *draft_usage = "compact";
const char *calls_parsing =
	"tolerant"; /* tool calls: tolerant, or v0.0.5-alpha's reference rule */
const char *
	dump_draft_ring; /* generate diagnostics: the draft rings' first rows to this file at the end */
uint32_t live_stats_interval_ms;
uint32_t metrics;
const char *live_stats_format = "text";
const char *stats_users;
char stats_card_order[LIVE_STATS_CARD_ORDER_BYTES];
char stats_placement[LIVE_STATS_PLACEMENT_BYTES];
/* What a run opens, closed by run_program on every path. */
struct storage_reader *reader;
const struct storage_operations_record *storage_operations = &storage_direct;
struct pack_record *pack;
struct load_layout *layout;
struct device_card *cards[BACKEND_MAXIMUM_CARDS];
struct card_description_record descriptions[BACKEND_MAXIMUM_CARDS];
struct load_result result;
struct model_instance
	instance; /* the run's model (model_registry.h): bound when its pack opens */
struct model_plan *plan;
struct model_tensor *tensor_model;
struct execution_program *programs[MOST_PROGRAMS];
struct execution_program *image_programs[MOST_PROGRAMS];
struct execution_program *beside_programs[MOST_PROGRAMS];
struct execution_program *beside_image_programs[MOST_PROGRAMS];
struct model_head_banks *head_program_banks;
uint32_t program_count;
struct engram_record *engram;
struct step_driver *driver;
struct model_plan *lane_plan;
struct device_card *lane_cards[BACKEND_MAXIMUM_CARDS];
struct execution_program *lane_programs[MOST_PROGRAMS];
uint32_t lane_program_count;
struct step_driver *lane_driver;
struct inference_engine *engine;
struct http_server *server;

/* True when the argument is the option of this name, was not given before (*number_count_out is 0) and its value
 * is a number or a list like "1,0,2": digits only, each from least to most and none twice (unless repeats: a list of
 * counts, one a program), at most most_numbers. */
bool take_option(const char *argument, const char *name, uint32_t least,
		 uint32_t most, uint32_t most_numbers, bool repeats,
		 uint32_t *numbers_out, uint32_t *number_count_out)
{
	const size_t name_length = strlen(name);
	const char *text = argument;
	uint32_t number_count = 0;
	char *end = NULL;
	if (strncmp(argument, name, name_length) != 0 ||
	    *number_count_out != 0) {
		return false;
	}
	errno = 0;
	/* a digit must come first: strtoull alone would take blanks and a sign */
	for (text += name_length;
	     number_count < most_numbers && *text >= '0' && *text <= '9';
	     text = end + 1) {
		unsigned long long number = strtoull(text, &end, DECIMAL_BASE);
		for (uint32_t earlier_index = 0;
		     earlier_index < number_count && !repeats;
		     earlier_index++) {
			number = numbers_out[earlier_index] == number ?
					 UINT64_MAX :
					 number; /* twice: refused below */
		}
		if (errno != 0 || number < least || number > most) {
			return false;
		}
		numbers_out[number_count] = (uint32_t)number;
		number_count++;
		if (*end != ',') {
			*number_count_out = *end == '\0' ? number_count :
							   0; /* 0: as it was */
			return *end == '\0';
		}
	}
	return false;
}

/* The same for a number with a fraction, from least to most: digits first, then what strtof reads, all of it. */
bool take_fraction(const char *argument, const char *name, float least,
		   float most, float *value_out, uint32_t *given_count)
{
	const size_t name_length = strlen(name);
	char *end = NULL;
	if (strncmp(argument, name, name_length) != 0 || *given_count != 0 ||
	    argument[name_length] < '0' || argument[name_length] > '9') {
		return false;
	}
	errno = 0;
	const float value = strtof(argument + name_length, &end);
	*given_count = errno == 0 && *end == '\0' && value >= least &&
				       value <= most ?
			       1u :
			       0u;
	*value_out = *given_count != 0 ? value : *value_out;
	return *given_count != 0;
}

/* The same for a text: what follows the name, not empty. */
static bool take_text(const char *argument, const char *name,
		      const char **value_out, uint32_t *given_count)
{
	const size_t name_length = strlen(name);
	if (strncmp(argument, name, name_length) != 0 || *given_count != 0 ||
	    argument[name_length] == '\0') {
		return false;
	}
	*value_out = argument + name_length;
	*given_count = 1;
	return true;
}

/* A refused command line: one line naming the refused option and why (run_program prints the usage after it). */
static bool parse_refused(const char *option, const char *why)
{
	(void)fprintf(stderr, "refused: %s: %s\n", option, why);
	return false;
}

static int given_word_count;
static char *const *given_words;

void parse_given_words(int count, char *const *values)
{
	given_word_count = values != NULL && count > 0 ? count : 0;
	given_words = values;
}

/* cli_state.h */
bool word_given(const char *key)
{
	bool is_given = false;
	for (int index = 0; index < given_word_count; index++)
		is_given = is_given ||
			   strncmp(given_words[index], key, strlen(key)) == 0;
	return is_given;
}

/* The layout the model's chosen knobs plan on alone (model_options_operations' layout_needed): it takes the place of an
 * axis layout or of none, with a line; a layout the user gave (parse_given_words) that is another is refused. True
 * when nothing refuses. */
static bool layout_as_needed(void)
{
	const char *knob = NULL;
	const char *const needed =
		model_options()->layout_needed != NULL ?
			model_options()->layout_needed(&knob) :
			NULL;
	if (needed == NULL || execution_placement != GPU_SPLIT_PP5 ||
	    (layout_text != NULL && strcmp(layout_text, needed) == 0))
		return true;
	if (word_given("--layout=")) {
		(void)fprintf(
			stderr,
			"refused: --layout: %s plans on this layout alone: %s\n",
			knob, needed);
		return false;
	}
	layout_text = needed;
	(void)fprintf(stderr,
		      "layout: %s for %s (in place of the axis layout)\n",
		      needed, knob);
	return true;
}

result_status map_layout_as_needed(const struct pack_record *map_pack,
				   const char *focus)
{
	uint32_t tail = 0;
	const char *tail_layout = NULL, *name = NULL;
	if (gpu_splits[execution_placement].original_layers !=
		    ORIGINAL_LAYERS_NEEDED ||
	    model_options()->map_layout == NULL || word_given("--layout="))
		return STATUS_OK;
	if (!model_options()->map_layout(
		    map_pack, &gpu_splits[execution_placement],
		    focus != NULL && strcmp(focus, "prefill") == 0, &tail,
		    &tail_layout, &name)) {
		(void)fprintf(
			stderr,
			"refused: --layout: no layout of %s is measured for a map whose original tail starts at "
			"layer %" PRIu32 ": give --layout%s\n",
			gpu_splits[execution_placement].name, tail,
			gpu_splits[execution_placement].card_count ==
					MACHINE_CMP_CARDS ?
				"" :
				", the PRO holding only the map's original layers");
		return STATUS_UNSUPPORTED;
	}
	if (tail_layout != NULL) {
		layout_text = tail_layout;
		(void)fprintf(
			stderr,
			"layout: %s for the map's original layers from %" PRIu32
			" (%s, in place of the axis layout)\n",
			tail_layout, tail, name);
	}
	return STATUS_OK;
}

/* --image_session_rows outside the windows the model's encoder plans at the widest step */
static bool image_rows_out_of_range(void)
{
	if (model_encoder() == NULL)
		return true;
	const struct model_image_rows range =
		model_encoder()->session_rows(effective_row_capacity());
	return image_session_rows < range.least ||
	       image_session_rows > range.most;
}

/* True when no refusal holds; else false, the first that holds named (each condition is evaluated: none has a side
 * effect). */
static bool none_refused(const struct parse_refusal *refusals, size_t count)
{
	for (size_t index = 0; index < count; index++)
		if (refusals[index].refused)
			return parse_refused(refusals[index].option,
					     refusals[index].why);
	return true;
}

/* True when no refusal holds; else false, the first that holds written (each condition is evaluated: none has a
 * side effect but the writerless one's message). */
static bool none_written(const struct parse_refusal_written *refusals,
			 size_t count)
{
	for (size_t index = 0; index < count; index++)
		if (refusals[index].refused) {
			if (refusals[index].write != NULL)
				refusals[index].write(refusals[index].state);
			return false;
		}
	return true;
}

/* The engine's parsed values a model's refusals read, as they stand where a group is evaluated (model_options.h) */
struct engine_option_values engine_values(void)
{
	struct engine_option_values values = {
		.split = execution_placement,
		.numerics = numerics,
		.pro_emulation = pro_emulation,
		.cmp_order = cmp_order,
		.linear_order = linear_order,
		.linear_profile = linear_profile,
		.wide_rows = wide_rows,
		.pipeline_steps = pipeline_steps,
		.session_slots = session_slots,
		.speculative = speculative,
		.draft_block = draft_block,
		.draft_positions = draft_positions,
		.draft_sampled_block = draft_sampled_block,
		.tp_pipeline_overlap = tp_pipeline_overlap,
		.chunks_in_flight = chunks_in_flight,
		.prefill_fast_plan = prefill_fast_plan,
		.prefill_chunk_rows = prefill_chunk_rows,
		.prefill_decode_rows = prefill_decode_rows,
		.prefill_first = prefill_first,
		.prefill_order = prefill_order,
		.numerics_was_given = numerics_was_given,
		.is_generating = is_generating,
		.context_tokens = context_tokens,
		.step_rows = step_rows[0],
		.row_capacity = effective_row_capacity(),
		.full_steps = full_steps,
		.is_serving = is_serving,
		.is_capturing = is_capturing,
		.prefill_cone = prefill_cone,
		.prefill_margin = prefill_margin,
		.prefill_cone_skip = prefill_cone_skip,
		.prefill_prefix_stable = prefill_prefix_stable,
		.prefill_tail_rows = prefill_tail_rows,
		.prefill_thin_tail = prefill_thin_tail == 1u,
		.session_slots_max = session_slots_max,
		.session_savings = session_savings,
		.session_directory_given = session_directory != NULL,
		.prefix_reuse = prefix_reuse,
		.prefix_reuse_exact = prefix_reuse_exact,
		.session_fork = session_fork,
		.prefix_stable_granule = SERVING_STABLE_GRANULE
	};
	(void)memcpy(values.batch_rows, batch_rows, sizeof(values.batch_rows));
	(void)memcpy(values.batch_verifiers, batch_verifiers,
		     sizeof(values.batch_verifiers));
	(void)memcpy(values.batch_step_us, batch_step_us,
		     sizeof(values.batch_step_us));
	return values;
}

/* cli_state.h */
uint32_t tail_rows_resolved(void)
{
	if (tail_rows_given)
		return prefill_tail_rows;
	const struct engine_option_values values = engine_values();
	struct engine_scheduling scheduling = { .prefill_tail_rows =
							MODEL_DEFAULT_AUTO };
	model_options()->scheduling_defaults(&values, &scheduling);
	return scheduling.prefill_tail_rows;
}

/* Resolve after knob_defaults sets split overlap, and again if the fit
 * ladder changes the width. The parse-time recipe can still change. */
uint32_t cold_batch_slots(bool *pairs_only)
{
	if (pairs_only != NULL)
		*pairs_only = false;
	if (card_memory_kept_free_mib != 0 || prefill_shared_chunks == 1u ||
	    prefill_chunk_rows != 0 ||
	    prefill_tail_rows != model_descriptor()->exact.tail_most_rows ||
	    prefill_cone_skip == 0 || prefill_cone == 0 || step_graphs != 1u)
		return 0;
	const struct engine_option_values values = engine_values();
	struct engine_scheduling scheduling = { .prefill_tail_rows =
							prefill_tail_rows };
	model_options()->scheduling_defaults(&values, &scheduling);
	if (scheduling.cold_wide_map) {
		const struct model_split_support *const split =
			&model_options()->splits[execution_placement];
		if (pack == NULL || split->wide_map == NULL)
			return 0;
		if (!split->wide_map(pack)) {
			/* The ordinary four-slot start passed with the pairs
			 * alone. The 1,536 guard keeps its explicit switch. */
			if (prefill_join_tail != 0)
				return 0;
			if (pairs_only != NULL)
				*pairs_only = true;
			return BATCH_TAIL_SLOTS;
		}
	}
	return scheduling.cold_slots;
}

void model_chosen_resolve(int count, char **values)
{
	const char *folder = NULL;
	for (int index = ARGUMENTS_BEFORE_THE_OPTIONS;
	     folder == NULL && index < count &&
	     strncmp(values[index], "--", strlen("--")) == 0;
	     index++)
		if (strncmp(values[index], "--model=", strlen("--model=")) ==
			    0 &&
		    values[index][strlen("--model=")] != '\0')
			folder = values[index] + strlen("--model=");
	model_chosen = folder != NULL ? model_registry_named(folder) :
					model_registry_default();
}

#define NO_MODEL_REFUSAL "refused: --model: this build carries no model\n"

/* A build that carries no model (make no_models) refuses where a model is first read, as any refused command line:
 * the line, the usage, the wrong-usage status */
_Noreturn static void no_model_exit(void)
{
	(void)fputs(NO_MODEL_REFUSAL, stderr);
	wrong_usage();
	exit(PROGRAM_WRONG_USAGE);
}

/* The run's model: the model --model chose, or before the choice and for a folder this build does not carry (refused)
 * the build's default; a build with no model refuses (no_model_exit) */
static const struct model_entry *model_run(void)
{
	const struct model_entry *const run =
		model_chosen != NULL ? model_chosen : model_registry_default();
	if (run == NULL)
		no_model_exit();
	return run;
}

/* A model without an options table (a library's or a test's model) runs no command line: refused, as a model-less
 * build is, never read through NULL */
bool model_options_present(void)
{
	return model_registry_default() != NULL && model_run()->options != NULL;
}

/* The run's model's prompt format reads tool calls (server_open's need) */
static bool format_reads_calls(void)
{
	const struct model_prompt_format *const format =
		model_registry_format(model_run());
	return format != NULL && format->calls != NULL;
}

const struct model_options_operations *model_options(void)
{
	const struct model_entry *const run = model_run();
	if (run->options == NULL) {
		(void)fprintf(stderr,
			      "refused: --model: %s carries no option tables\n",
			      run->descriptor->folder_name);
		wrong_usage();
		exit(PROGRAM_WRONG_USAGE);
	}
	return run->options;
}

const struct model_descriptor *model_descriptor(void)
{
	return model_run()->descriptor;
}

const struct model_tensor_operations *model_tensor(void)
{
	return model_run()->tensor;
}

const struct model_head_offload_operations *model_head_offload(void)
{
	return model_run()->head_offload;
}

const struct model_encoder_operations *model_encoder(void)
{
	return model_run()->encoder;
}

uint32_t head_offload_mode(void)
{
	const struct model_head_offload_operations *const head_offload =
		model_head_offload();
	return head_offload != NULL ? head_offload->mode() : 0u;
}

bool head_offload_banked(void)
{
	const struct model_head_offload_operations *const head_offload =
		model_head_offload();
	return head_offload != NULL && head_offload->banked();
}

/* A group that wrote none of its rows (MODEL_GROUP_NO_ROOM) refuses the command line: it is never read as none. */
static bool group_has_room(uint32_t count)
{
	return count != MODEL_GROUP_NO_ROOM ||
	       parse_refused(
		       "the model's options",
		       "a refusal group has more rows than the cli holds (MODEL_GROUP_MOST_REFUSALS)");
}

/* The model's group of refusals at place, evaluated where it stands: true when none holds (or it has none there);
 * else false, the first that holds named (none_refused) */
static bool model_refusals_none(enum model_refusal_place place)
{
	const model_refusals group = model_options()->refusal_groups[place];
	if (group == NULL)
		return true;
	const struct engine_option_values values = engine_values();
	struct parse_refusal refusals[MODEL_GROUP_MOST_REFUSALS] = { 0 };
	const uint32_t count =
		group(&values, refusals, MODEL_GROUP_MOST_REFUSALS);
	return group_has_room(count) && none_refused(refusals, count);
}

/* The same, of a written group */
static bool model_written_none(enum model_written_place place)
{
	const model_written_refusals group =
		model_options()->written_groups[place];
	if (group == NULL)
		return true;
	const struct engine_option_values values = engine_values();
	struct parse_refusal_written refusals[MODEL_GROUP_MOST_REFUSALS] = { 0 };
	const uint32_t count =
		group(&values, refusals, MODEL_GROUP_MOST_REFUSALS);
	return group_has_room(count) && none_written(refusals, count);
}

/* The writers of parse_arguments' own refusals, each the message it printed in place */
static void context_granule_written(const void *state)
{
	(void)state;
	const uint32_t granule = model_descriptor()->context_granule;
	const uint32_t below = context_tokens - context_tokens % granule;
	(void)fprintf(
		stderr,
		"--context_tokens=%" PRIu32
		" is not a multiple of the context's granule, %u tokens: give %" PRIu32
		"\n",
		context_tokens, granule, below != 0u ? below : granule);
}

static void text_written(const void *state)
{
	(void)fputs(state, stderr);
}

static void model_dir_copies_written(const void *state)
{
	(void)state;
	(void)fprintf(
		stderr,
		"--model_dir replaces the tables and pack arguments: %s is one too many\n",
		copy_paths[0]);
}

static void safetensors_dir_written(const void *state)
{
	(void)state;
	(void)fprintf(
		stderr,
		"--safetensors_dir=%s takes the place of the original pack: give the tables (load: with --model_dir) "
		"and no pack, or one EXL3 map\n",
		safetensors_dir);
}

static void exl3_map_written(const void *state)
{
	(void)state;
	(void)fprintf(
		stderr,
		"--exl3_map=%s names the EXL3 map in --model_dir's folder: give it with --model_dir and "
		"--weights=exl3 or --placement=tp4_exl3\n",
		exl3_map_name);
}

static void weights_pack_written(const void *state)
{
	(void)state;
	(void)fprintf(stderr, "--weights=%s needs %s; %s is %s\n",
		      weights_family == WEIGHTS_EXL3 ? "exl3" : "original",
		      weights_family == WEIGHTS_EXL3 ?
			      "an .exl3map pack" :
			      "an original pack, not an .exl3map",
		      copy_paths[0],
		      weights_family == WEIGHTS_EXL3 ? "an original pack" :
						       "an EXL3 map");
}

/* What the one-session refusals name: the knob that serves one session and the words of what it serves without */
struct one_session_knob {
	const char *knob, *unreserved;
};

static void one_session_max_written(const void *state)
{
	const struct one_session_knob *given = state;
	(void)fprintf(
		stderr,
		"serve: %s serves one session%s: give --session_slots=1, not max\n",
		given->knob, given->unreserved);
}

static void one_session_slots_written(const void *state)
{
	const struct one_session_knob *given = state;
	(void)fprintf(
		stderr,
		"serve: %s serves one session%s: give --session_slots=1, not %" PRIu32
		"\n",
		given->knob, given->unreserved, session_slots);
}

/* Whether the option's list may repeat a value: BATCH's two lists of counts, one a program. */
static bool numbers_repeat(const struct number_option *option)
{
	return option->numbers == batch_verifiers ||
	       option->numbers == batch_rows;
}

/* Why the option scan took no argument: a numeric option (option, given times before) the command does not take,
 * given twice or not one of its values (a list: how many, each in its range, distinct unless it repeats); else
 * (NULL) whether the catalogue knows the name (a value, a command or a repeat its parser refuses) or not. */
static bool option_refused(const char *argument,
			   const struct number_option *option, uint32_t command,
			   uint32_t given)
{
	if (option == NULL)
		return parse_refused(
			argument,
			knob_catalogued(argument) ?
				"a value, a command or a repeat this option refuses (anemone help knobs NAME)" :
				"no such option (anemone help knobs lists them)");
	if ((option->commands & command) == 0)
		return parse_refused(argument, "not an option of this command");
	if (given != 0)
		return parse_refused(argument, "given twice");
	if (option->most_numbers > 1u)
		(void)fprintf(
			stderr,
			"refused: %s: takes a list of %snumbers, at most %" PRIu32
			" values, each %" PRIu32 " to %" PRIu32 "\n",
			argument, numbers_repeat(option) ? "" : "distinct ",
			option->most_numbers, option->least, option->most);
	else
		(void)fprintf(stderr,
			      "refused: %s: takes a number %" PRIu32
			      " to %" PRIu32 "\n",
			      argument, option->least, option->most);
	return false;
}

static bool take_session_slots_max(const char *argument)
{
	if (session_slots_max ||
	    strcmp(argument, SESSION_SLOTS_MAX_OPTION) != 0)
		return false;
	session_slots_max = true;
	session_slots = SESSION_SLOTS_MAX_PARSED;
	return true;
}

/* One pinned order for the CMP trunk; the PRO, router and attention orders keep their own options. */
static bool take_cmp_order(const char *argument, bool *was_given)
{
	const bool reference = strcmp(argument, "--cmp_order=reference") == 0;
	const bool relaxed = strcmp(argument, "--cmp_order=relaxed") == 0;
	if (*was_given || (!reference && !relaxed)) {
		return false;
	}
	cmp_order = relaxed ? CMP_ORDER_RELAXED : CMP_ORDER_REFERENCE;
	*was_given = true;
	return true;
}

/* The knobs that take one word (generate and serve): the word's index in words is the enumerator the option holds. A
 * word the knob does not take, or a repeat, is refused as any untaken option (option_refused). */
static const char *const pipeline_order_words[] = { "oldest", "diagonal" };
static const char *const pipeline_arrival_words[] = { "queued", "front",
						      "returns", "all" };
static const char *const pipeline_retire_words[] = { "drain", "mark" };
static const char *const side_copies_words[] = { "off", "large", "all" };
static const char *const session_pool_words[] = { "static", "elastic" };
_Static_assert(sizeof(pipeline_order_words) / sizeof(pipeline_order_words[0]) ==
			       STEP_PIPELINE_ORDER_DIAGONAL + 1u &&
		       sizeof(pipeline_arrival_words) /
				       sizeof(pipeline_arrival_words[0]) ==
			       STEP_PIPELINE_ARRIVAL_ALL + 1u &&
		       sizeof(pipeline_retire_words) /
				       sizeof(pipeline_retire_words[0]) ==
			       STEP_PIPELINE_RETIRE_MARK + 1u &&
		       sizeof(side_copies_words) /
				       sizeof(side_copies_words[0]) ==
			       STEP_SIDE_COPIES_ALL + 1u,
	       "a word an enumerator of the schedule (step.h)");
static const struct word_option {
	const char *name;
	const char *const *words;
	uint32_t word_count;
	uint32_t *value;
} word_options[] = {
	{ "--pipeline_order=", pipeline_order_words,
	  sizeof(pipeline_order_words) / sizeof(pipeline_order_words[0]),
	  &pipeline_order },
	{ "--pipeline_arrival=", pipeline_arrival_words,
	  sizeof(pipeline_arrival_words) / sizeof(pipeline_arrival_words[0]),
	  &pipeline_arrival },
	{ "--pipeline_retire=", pipeline_retire_words,
	  sizeof(pipeline_retire_words) / sizeof(pipeline_retire_words[0]),
	  &pipeline_retire },
	{ "--side_copies=", side_copies_words,
	  sizeof(side_copies_words) / sizeof(side_copies_words[0]),
	  &side_copies },
	{ "--session_pool=", session_pool_words,
	  sizeof(session_pool_words) / sizeof(session_pool_words[0]),
	  &session_pool },
};
#define WORD_OPTIONS (sizeof(word_options) / sizeof(word_options[0]))
#define PIPELINE_WORD_OPTIONS 4u /* the schedule's words, word_options' first */

static bool take_word(const char *argument, bool *given)
{
	for (size_t option = 0; option < WORD_OPTIONS; option++) {
		const struct word_option *const knob = &word_options[option];
		const size_t name_length = strlen(knob->name);
		if (given[option] ||
		    strncmp(argument, knob->name, name_length) != 0)
			continue;
		for (uint32_t word = 0; word < knob->word_count; word++)
			if (strcmp(argument + name_length, knob->words[word]) ==
			    0) {
				*knob->value = word;
				given[option] = true;
				return true;
			}
	}
	return false;
}

/* An ordinary pipeline's schedule at startup, the words as given or defaulted (a TP pipeline has its queue's line). */
void pipeline_schedule_report(void)
{
	if (tensor_placement_selected() || pipeline_steps <= 1u)
		return;
	(void)printf("pipeline: depth %" PRIu32, pipeline_steps);
	for (size_t option = 0; option < PIPELINE_WORD_OPTIONS; option++)
		(void)printf(
			" %s%s", word_options[option].name + strlen("--"),
			word_options[option].words[*word_options[option].value]);
	(void)putchar('\n');
}

/* As every startup option: one --name=value token, exact case, no empty value and no repeated option. */
static bool take_execution_policy(const char *argument,
				  bool *placement_was_given)
{
	const char numerics_option[] = "--numerics=",
		   placement_option[] = "--placement=";
	if (strncmp(argument, numerics_option, sizeof(numerics_option) - 1u) ==
		    0 &&
	    !numerics_was_given) {
		numerics_was_given =
			numerics_from_text(argument + sizeof(numerics_option) -
						   1u,
					   &numerics) == STATUS_OK;
		return numerics_was_given;
	}
	if (strncmp(argument, placement_option,
		    sizeof(placement_option) - 1u) == 0 &&
	    !*placement_was_given) {
		placement_text = argument + sizeof(placement_option) - 1u;
		*placement_was_given =
			execution_placement_from_text(placement_text,
						      &execution_placement) ==
			STATUS_OK;
		return *placement_was_given;
	}
	return false;
}

/* Calibration files contain exactly 2 * 7 * 8 decimal probabilities per thousand, mode/position/bin order.
 * This is load-time input, never parsed on the token path. */
static bool draft_calibration_read(void)
{
	if (draft_calibration_path == NULL) {
		return true;
	}
	FILE *file = fopen(draft_calibration_path, "r");
	if (file == NULL) {
		return false;
	}
	char text[DRAFT_CALIBRATION_FILE_BYTES];
	const size_t byte_count = fread(text, 1, sizeof(text), file);
	const bool was_read = byte_count < sizeof(text) && feof(file) != 0 &&
			      ferror(file) == 0;
	const bool was_closed = fclose(file) == 0;
	if (!was_read || !was_closed) {
		return false;
	}
	text[byte_count] = '\0';
	const char *cursor = text;
	bool valid = true;
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES && valid; mode++) {
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS && valid;
		     position++) {
			for (uint32_t bin = 0;
			     bin < DRAFT_CONFIDENCE_BINS && valid; bin++) {
				cursor += strspn(cursor,
						 DRAFT_CALIBRATION_SPACES);
				const size_t length = strcspn(
					cursor, DRAFT_CALIBRATION_SPACES);
				char number[DRAFT_CALIBRATION_WORD_BYTES] = {
					0
				};
				uint32_t value = 0, count = 0;
				valid = length != 0 && length < sizeof(number);
				if (valid) {
					memcpy(number, cursor, length);
					valid = take_option(
						number, "", 0,
						DRAFT_PROBABILITY_SCALE, 1,
						false, &value, &count);
				}
				if (valid) {
					draft_policy.acceptance[mode][position]
							       [bin] = value;
					cursor += length;
				}
			}
		}
	}
	cursor += strspn(cursor, DRAFT_CALIBRATION_SPACES);
	return valid && (size_t)(cursor - text) == byte_count;
}

/* The model's exact cold-boundary plan for the run's values (models/model_options.h) */
bool prefix_cold_plan_is_qualified(void)
{
	const struct engine_option_values values = engine_values();
	return model_options()->cold_prefix_qualified(&values);
}

/* The model's thin rows have the same bits beside any others under the run's values (models/model_options.h) */
bool prefix_thin_is_qualified(void)
{
	const struct engine_option_values values = engine_values();
	return model_options()->thin_prefix_qualified(&values);
}

/* The knob given that serves one session (--official_reference always; the stable prefix,
 * exact prefix reuse and session forks unless the prompts are reserved by --prefill_first or --prefill_order), or
 * NULL. A serve without --session_slots then takes one session, named; a given count above one, or max, is refused,
 * named. */
static const char *one_session_knob(void)
{
	const bool reserved = prefill_first != 0 || prefill_order != 0;
	const struct engine_option_values values = engine_values();
	const char *const model_knob =
		model_options()->one_session_knob(&values);
	return model_knob != NULL	  ? model_knob :
	       reserved			  ? NULL :
	       prefill_prefix_stable != 0 ? "--prefill_prefix_stable" :
	       session_fork != 0	  ? "--session_fork" :
	       prefix_reuse_exact != 0	  ? "--prefix_reuse_exact" :
					    NULL;
}

/* A TP split's THIN serve of several sessions on the exact plan takes decode rounds between a prompt's chunks, as many
 * as --prefill_decode_share lets: every card works on every step there, so decoders run between the chunks or not at
 * all. --prefill_decode_rows is the wide rows themselves, a limit no chunk reaches: the prompt keeps its chunks. */
static bool thin_rounds_apply(bool several)
{
	return several && gpu_split_tp4_exl3_engine(execution_placement) &&
	       chunks_in_flight == 1u && prefill_fast_plan == 0 &&
	       full_steps != 0 && wide_rows != 0 &&
	       wide_rows % STEP_FULL_GRANULE_ROWS == 0 &&
	       prefill_prefix_stable == 0 && prefix_reuse_exact == 0 &&
	       session_fork == 0;
}

/* Every parse-time default that reads the session count, for sessions of them (the same count
 * runs the same configuration, however it was reached); an explicit --pipeline_steps, --draft_policy or
 * --prefill_prompt_chunks is kept:
 * - a serve's pipeline depth with a device draft (the device or hybrid draft) and without BATCH: the model's
 *   split table's pipeline_steps_several (on PP5 and on the TP splits; one flight is refused
 *   there) for several sessions, else 1;
 * - TP4_EXL3's draft depth policy: the rate objective for BATCH or several sessions, else fixed;
 * - --prefill_prompt_chunks: 1 for a THIN serve on a TP split, of one session or several, else 0 (PP5's axis base
 *   gives 1);
 * - --prefill_decode_rows and --prefill_decode_share: thin_rounds_apply's;
 * - --tp_parallel_launch: TP_PARALLEL_LAUNCH_FRONT_STEPS on a split whose table says so (TP4_FITQ and
 *   TP4_EXL3), else 0.
 * parse_arguments takes them for the parsed count (SESSION_SLOTS_MAX_PARSED for max), and the fit again for one
 * session when max resolves to one (single_session_defaults). */
void session_defaults(uint32_t sessions)
{
	const struct model_split_support *const support =
		&model_options()->splits[execution_placement];
	const bool several = is_serving && sessions > 1u && batch_rows[0] == 0;
	const bool several_drafted = several &&
				     speculative >= SPECULATIVE_DEVICE;
	pipeline_steps_defaulted = several_drafted &&
				   tensor_placement_selected() &&
				   !pipeline_steps_was_given;
	if (!pipeline_steps_was_given)
		pipeline_steps =
			several_drafted &&
					support->pipeline_steps_several != 0 ?
				support->pipeline_steps_several :
				1u;
	if (support->draft_rate_when_several && !draft_policy_was_given)
		draft_policy.depth_policy =
			batch_rows[0] != 0 || sessions > 1u ? DRAFT_DEPTH_RATE :
							      DRAFT_DEPTH_FIXED;
	/* a TP split's THIN serve keeps a prompt's chunk rows out of the others' decode steps
	 * (--prefill_prompt_chunks=1): there they ran in the thin program's forms, not the chunk's, and a prompt
	 * admitted beside decoders parted from its solo text (6 of 6 on TP4_A4NX's cards; prefill_interleave_test).
	 * One session too: no other session's rows reach its steps, and the value is in the snapshot identity, so one
	 * slot and several keep one session folder (folder2, 21 Dec 2026) */
	if (!prompt_chunks_was_given)
		prefill_prompt_chunks =
			is_serving && batch_rows[0] == 0 &&
					tensor_placement_selected() ?
				1u :
				0u;
	const bool thin_rounds = thin_rounds_apply(several);
	if (!decode_rows_was_given && batch_rows[0] == 0)
		prefill_decode_rows = thin_rounds ? wide_rows : 0u;
	if (!decode_share_was_given && batch_rows[0] == 0)
		prefill_decode_share = thin_rounds && prefill_decode_rows != 0 ?
					       PREFILL_DECODE_DEFAULT_SHARE :
					       0u;
	/* The axis words supply the split's exceptions. Keep an explicit share, including zero, through a fit rerun. */
	if (!decode_share_was_given && prefill_focus_share != 0 &&
	    support->decode_share_several != 0 && prefill_decode_rows != 0 &&
	    (thin_rounds || (batch_rows[0] != 0 && prefill_decode_share != 0)))
		prefill_decode_share = support->decode_share_several;
	/* TP4_FITQ (t3a, t5p, 13 Dec 2026): a 50K first token 0.4 to 1.0 % sooner from a launcher a card; t5n's trace
	 * put the decode cost (-0.25 to -0.4 % one-stream) on the decode steps' launches, which front steps leave.
	 * TP4_EXL3 (23 Dec 2026): a 53,865-token first token 13.304 s against 13.368, a 16,000-token
	 * prompt's beside a decoder 6.925 s against 6.993, decode the same */
	if (!parallel_launch_was_given)
		tp_parallel_launch = support->parallel_launch_front ?
					     TP_PARALLEL_LAUNCH_FRONT_STEPS :
					     0u;
}

uint32_t draft_lone_fixed_applied(void)
{
	return draft_lone_fixed != 0 && !draft_policy_was_given &&
			       batch_rows[0] == 0 &&
			       draft_policy.depth_policy == DRAFT_DEPTH_RATE &&
			       model_options()
				       ->splits[execution_placement]
				       .draft_rate_when_several ?
		       1u :
		       0u;
}

/* False for a command line the usage does not describe. */
bool parse_arguments(int argument_count, char **arguments)
{
	return parse_arguments_table(argument_count, arguments, NULL);
}

bool parse_arguments_table(int argument_count, char **arguments, FILE *table)
{
	/* make no_models: no model to read the options of */
	if (model_registry_default() == NULL)
		return parse_refused("--model", "this build carries no model");
	draft_policy_default(&draft_policy);
	/* The local fixed objective is resolved after parsing the configured concurrency. */
	draft_policy.depth_policy = DRAFT_DEPTH_FIXED;
	draft_policy.base_us = DEFAULT_CODE_DRAFT_BASE_US;
	draft_policy.tail_us = 0;
	draft_policy.row_us = DEFAULT_CODE_DRAFT_ROW_US;
	/* automatic and never written: six rows' bounds are the run's model's (its descriptor) */
	const struct model_descriptor *const descriptor = model_descriptor();
	/* the two model defaults, set by the first parse (0 is never taken): a value an earlier parse took stays */
	draft_block = draft_block != 0u ? draft_block : descriptor->draft.block;
	context_tokens = context_tokens != 0u ? context_tokens :
						descriptor->context_most;
	const struct number_option options[] = {
		{ "--card_order=", card_order, 0, BACKEND_MAXIMUM_CARDS - 1,
		  BACKEND_MAXIMUM_CARDS, TAKEN_BY_ALL },
		{ "--metrics=", &metrics, 0, 1, 1, TAKEN_BY_SERVE },
		{ "--live_stats=", &live_stats_interval_ms, 0,
		  LIVE_STATS_MOST_INTERVAL_MS, 1, TAKEN_BY_SERVE },
		{ "--reader_threads_per_copy=", &reader_threads_per_copy, 1,
		  LOADER_MAXIMUM_READER_THREADS_PER_COPY, 1, TAKEN_BY_ALL },
		{ "--tp_load_threads=", &tp_load_threads, 0,
		  TP_LOAD_MAXIMUM_WORKERS, 1, TAKEN_BY_ALL },
		{ "--load_piece_mib=", &load_piece_mib, 0,
		  LOADER_PIECE_BYTES_MOST / BYTES_PER_MIB, 1, TAKEN_BY_ALL },
		{ "--turbo_load=", &turbo_load, 0, 1, 1, TAKEN_BY_ALL },
		{ "--load_tuned_weights=", &load_tuned_weights, 0, 1, 1,
		  TAKEN_BY_ALL },
		{ "--engram_io=", &engram_io, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--replica_external=", &replica_external, 0, 1, 1,
		  TAKEN_BY_ALL },
		{ "--replica_floor_percent=", &replica_floor_percent, 0,
		  LOCAL_DEVICE_PERCENT - 1u, 1, TAKEN_BY_ALL },
		{ "--engram_ram_percent=", &engram_ram_percent, 0,
		  ENGRAM_RAM_PERCENT, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_fit_only=", &engram_fit_only, 0, 1, 1,
		  TAKEN_BY_GENERATE },
		{ "--engram_cache_mib=", &engram_cache_mib, 0,
		  ENGRAM_CACHE_MAXIMUM_BYTES / BYTES_PER_MIB, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--turbo-nvme-engrams=", &turbo_nvme_engrams, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_step_io=", &engram_step_io, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_io_threads=", &engram_io_threads, 1,
		  STORAGE_FLIGHT_THREADS_PER_COPY_MOST, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_spin_us=", &engram_spin_us, 0,
		  ENGRAM_STEP_SPIN_US_MOST, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_io_method=", &engram_io_method, 0,
		  STORAGE_FLIGHT_METHODS, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_io_pin=", &engram_io_pin, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_scan_threads=", &engram_scan_threads, 0,
		  ENGRAM_DISK_SCAN_THREADS_MOST, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_hot_mib=", &engram_hot_mib, 1,
		  ENGRAM_HOT_BUDGET_MOST_MIB, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--map_reads=", &map_reads, 0, MAP_READS_AUTO, 1,
		  TAKEN_BY_ALL },
		{ "--tp_load_host_threads=", &tp_load_host_threads, 0,
		  TP_LOAD_MAXIMUM_WORKERS, 1, TAKEN_BY_ALL },
		{ "--tp_load_copy_split=", &tp_load_copy_split, 0,
		  TP_LOAD_SPLITS - 1u, 1, TAKEN_BY_ALL },
		{ "--tp_load_reads_per_copy=", &tp_load_reads_per_copy, 0,
		  TP_LOAD_MAXIMUM_WORKERS, 1, TAKEN_BY_ALL },
		{ "--card_memory_kept_free_mib=", &card_memory_kept_free_mib, 0,
		  MOST_CARD_MEMORY_KEPT_FREE_MIB, 1, TAKEN_BY_ALL },
		{ "--kernel_stack_release=", &kernel_stack_release, 0, 1, 1,
		  TAKEN_BY_ALL },
		{ "--pro_emulation=", &pro_emulation, 0, 1, 1, TAKEN_BY_ALL },
		{ "--exl3_unrated_map=", &exl3_unrated_map, 0, 1, 1,
		  TAKEN_BY_ALL },
		{ "--tp_parallel_launch=", &tp_parallel_launch, 0,
		  TP_PARALLEL_LAUNCH_FRONT_STEPS, 1, TAKEN_BY_ALL },
		{ "--session_pool_ahead=", &session_pool_ahead, 0,
		  descriptor->context_most, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--session_pool_growth=", &session_pool_growth, 0,
		  descriptor->context_most, 1, TAKEN_BY_SERVE },
		{ "--session_host_copy=", &session_host_copy, 0,
		  SESSION_HOST_PRIMED, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--session_pool_tokens=", &session_pool_tokens, 0, UINT32_MAX,
		  1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--tp_pipeline_timer_slack=", &tp_pipeline_timer_slack, 0, 1,
		  1, TAKEN_BY_ALL },
		{ "--batch_rows=", batch_rows, 1, PROGRAM_BATCH_MOST_ROWS,
		  PROGRAM_BATCH_COSTS, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--batch_step_us=", batch_step_us, 0, DRAFT_MOST_COST_US,
		  SERVING_BATCH_COSTS, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--batch_verifiers=", batch_verifiers, 1,
		  STEP_BATCH_EXTENDED_SESSIONS, PROGRAM_BATCH_COSTS,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--full_steps=", &full_steps, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_first=", &prefill_first, 0, 1, 1, TAKEN_BY_SERVE },
		{ "--prefill_prompt_chunks=", &prefill_prompt_chunks, 0, 1, 1,
		  TAKEN_BY_SERVE },
		{ "--draft_learned_acceptance=", &draft_learned_acceptance, 0,
		  1, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_session_acceptance=", &draft_session_acceptance, 0,
		  DRAFT_SESSION_ACCEPTANCE_MOST, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--batch_plan_ties=", &batch_plan_ties, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_start_economic=", &draft_start_economic, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_lone_fixed=", &draft_lone_fixed, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_lone_rounds=", &draft_lone_rounds, 0,
		  DRAFT_LONE_ROUNDS, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_round_steps=", &draft_round_steps, 1,
		  DRAFT_ROUND_STEPS, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--chunks_in_flight=", &chunks_in_flight, 1,
		  STEP_PIPELINE_MOST, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_margin=", &prefill_margin, 1,
		  descriptor->kept_lag - 1u, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_fast_plan=", &prefill_fast_plan, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_join_tail=", &prefill_join_tail, 0,
		  PREFILL_JOIN_UPPER, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_taper=", &prefill_taper, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_prefix_stable=", &prefill_prefix_stable, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_order=", &prefill_order, 0,
		  PREFILL_ORDER_SERIAL_TIES, 1, TAKEN_BY_SERVE },
		{ "--prefill_order_wait=", &prefill_order_wait, 0,
		  PREFILL_ORDER_MOST_WAIT, 1, TAKEN_BY_SERVE },
		{ "--prefill_chat_turns=", &prefill_chat_turns, 0, 1, 1,
		  TAKEN_BY_SERVE },
		{ "--prefill_lead_chunks=", &prefill_lead_chunks, 1,
		  PREFILL_LEAD_MOST_CHUNKS, 1, TAKEN_BY_SERVE },
		{ "--prefill_shared_chunks=", &prefill_shared_chunks, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_mixed_chunks=", &prefill_mixed_chunks, 0,
		  PREFILL_MIXED_TURNS, 1, TAKEN_BY_SERVE },
		{ "--prefill_decode_every=", &prefill_decode_every, 0,
		  PREFILL_DECODE_MOST_EVERY, 1, TAKEN_BY_SERVE },
		{ "--prefill_decode_waiters=", &prefill_decode_waiters, 0, 1, 1,
		  TAKEN_BY_SERVE },
		{ "--prefill_decode_rounds=", &prefill_decode_rounds, 1,
		  PREFILL_DECODE_MOST_ROUNDS, 1, TAKEN_BY_SERVE },
		{ "--prefill_focus_share=", &prefill_focus_share, 0,
		  PREFILL_FOCUS_SHARE, 1, TAKEN_BY_SERVE },
		{ "--prefill_decode_share=", &prefill_decode_share, 0,
		  PREFILL_DECODE_MOST_SHARE, 1, TAKEN_BY_SERVE },
		{ "--prefill_chunk_rows=", &prefill_chunk_rows, 0,
		  STEP_WIDE_MOST_ROWS, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_decode_rows=", &prefill_decode_rows, 0,
		  STEP_WIDE_MOST_ROWS, 1, TAKEN_BY_SERVE },
		{ "--prefill_cone_skip=", &prefill_cone_skip, 0,
		  PREFILL_CONE_SKIP_MOST, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_pairs=", &prefill_pairs, 0, 1, 1, TAKEN_BY_SERVE },
		{ "--prefill_tail_rows=", &prefill_tail_rows, 0,
		  descriptor->exact.tail_most_rows, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_ladder_1024=", &prefill_ladder_1024, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_ladder_1536=", &prefill_ladder_1536, 0,
		  PREFILL_LADDER_GUARDED, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_ladder_fine=", &prefill_ladder_fine, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_ladder_halves=", &prefill_ladder_halves, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_front_tail=", &prefill_front_tail, 0,
		  FRONT_TAIL_ALL, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_thin_tail=", &prefill_thin_tail, 0,
		  PREFILL_BATCH_TAIL, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefix_reuse=", &prefix_reuse, 0, 1, 1, TAKEN_BY_SERVE },
		{ "--prefix_reuse_tokens=", &prefix_reuse_tokens, 0,
		  descriptor->context_most, 1, TAKEN_BY_SERVE },
		{ "--prefix_reuse_exact=", &prefix_reuse_exact, 0,
		  SERVER_PREFIX_COLD_PLAN, 1, TAKEN_BY_SERVE },
		{ "--cache_scope=", &cache_scope, SERVER_CACHE_SESSION,
		  SERVER_CACHE_GLOBAL, 1, TAKEN_BY_SERVE },
		{ "--image_allow_private=", &image_allow_private, 0, 1, 1,
		  TAKEN_BY_SERVE },
		{ "--image_download=", &image_download, 0, 1, 1,
		  TAKEN_BY_SERVE },
		{ "--image_tokens=", &image_tokens, IMAGE_LEAST_TOKENS,
		  IMAGE_MOST_TOKENS, 1, TAKEN_BY_SERVE },
		{ "--image_prefix=", &image_prefix, 0, 1, 1, TAKEN_BY_SERVE },
		{ "--image_encoder_by_fit=", &image_encoder_by_fit, 0, 1, 1,
		  TAKEN_BY_SERVE },
		{ "--image_session_rows=", &image_session_rows, 0,
		  MODEL_IMAGE_SESSION_MOST_ROWS, 1, TAKEN_BY_SERVE },
		{ "--image_queue=", &image_queue, 0, 1, 1, TAKEN_BY_SERVE },
		{ "--anthropic_messages=", &anthropic_messages, 0, 1, 1,
		  TAKEN_BY_SERVE },
		{ "--chat_render=", &chat_render, 0, 1, 1, TAKEN_BY_SERVE },
		{ "--session_fork=", &session_fork, 0, 1, 1, TAKEN_BY_SERVE },
		{ "--session_grace_seconds=", &session_grace_seconds, 0,
		  SERVER_MOST_GRACE_SECONDS, 1, TAKEN_BY_SERVE },
		{ "--session_save_tokens=", &session_save_tokens, 1,
		  descriptor->context_most, 1, TAKEN_BY_SERVE },
		{ "--session_load_tokens=", &session_load_tokens, 1,
		  descriptor->context_most, 1, TAKEN_BY_SERVE },
		{ "--shared_prefix_tokens=", &shared_prefix_tokens, 0,
		  descriptor->context_most, 1, TAKEN_BY_SERVE },
		{ "--session_idle_save_seconds=", &session_idle_save_seconds, 1,
		  SERVER_MOST_IDLE_SAVE_SECONDS, 1, TAKEN_BY_SERVE },
		{ "--session_file_limit_seconds=", &session_file_limit_seconds,
		  1, MOST_SESSION_FILE_SECONDS, 1, TAKEN_BY_SERVE },
		{ "--driver_call_limit_seconds=", &driver_call_limit_seconds, 0,
		  MOST_DRIVER_CALL_SECONDS, 1, TAKEN_BY_SERVE },
		{ "--session_directory_mib=", &session_directory_mib, 1,
		  UINT32_MAX, 1, TAKEN_BY_SERVE },
		{ "--session_slots=", &session_slots, 1, SERVING_SLOTS_MOST, 1,
		  TAKEN_BY_SERVE },
		{ "--queue_depth=", &queue_depth, 1, SERVER_MOST_WAITING, 1,
		  TAKEN_BY_SERVE },
		{ "--queue_pass_loads=", &queue_pass_loads, 0,
		  SERVER_PASS_LOADS, 1, TAKEN_BY_SERVE },
		{ "--queue_overtakes=", &queue_overtakes, 0,
		  SERVER_MOST_WAITING, 1, TAKEN_BY_SERVE },
		{ "--user_queue_depth=", &user_queue_depth, 1,
		  SERVER_MOST_WAITING, 1, TAKEN_BY_SERVE },
		{ "--step_graphs=", &step_graphs, 0, STEP_GRAPHS_BESIDE, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_shared=", &engram_shared, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--engram_ahead=", &engram_ahead, 0, 1, 1, TAKEN_BY_SERVE },
		{ "--pipeline_steps=", &pipeline_steps, 1, STEP_PIPELINE_MOST,
		  1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--tp_pipeline_overlap=", &tp_pipeline_overlap, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--prefill_cone=", &prefill_cone, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--wide_rows=", &wide_rows, 0, STEP_WIDE_MOST_ROWS, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--rows=", step_rows, 1, LINEAR_MAXIMUM_ROWS,
		  STEP_ROW_PROGRAMS, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--context_tokens=", &context_tokens, 1,
		  descriptor->context_most, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--generated_tokens=", &generated_token_limit, 1, UINT32_MAX,
		  1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--seed=", &seed, 0, UINT32_MAX, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--reasoning_effort=", &reasoning_effort, 0,
		  MODEL_PROMPT_MOST_EFFORT, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--linear_profile=", &linear_profile, 0, LINEAR_PROFILE_SPEED,
		  1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--linear_order=", &linear_order, 0, LINEAR_ORDER_REFERENCE,
		  1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--ignore_eos=", &ignore_eos, 0, 1, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--port=", &port, 1, SERVER_MOST_PORT, 1, TAKEN_BY_SERVE },
		{ "--speculative=", &speculative, SPECULATIVE_OFF,
		  SPECULATIVE_HYBRID, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_policy=", &draft_policy.depth_policy,
		  DRAFT_DEPTH_FIXED, DRAFT_DEPTH_ADAPTIVE, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_threshold=", &draft_policy.threshold, 0,
		  DRAFT_PROBABILITY_SCALE, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_base_us=", &draft_policy.base_us, 1,
		  DRAFT_MOST_COST_US, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_tail_us=", &draft_policy.tail_us, 0,
		  DRAFT_MOST_COST_US, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_row_us=", &draft_policy.row_us, 1,
		  DRAFT_MOST_COST_US, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_probe_rounds=", &draft_policy.probe_rounds, 1,
		  DRAFT_MOST_PROBE_ROUNDS, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--hybrid_lookup_prior=", &draft_policy.lookup_prior, 0,
		  DRAFT_PROBABILITY_SCALE, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--hybrid_lookup_min=", &hybrid_lookup_min, 1,
		  DRAFT_LOOKUP_MOST_NGRAM, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_trace=", &draft_trace, 0, TIMING_HOOKS_ENABLED, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_block=", &draft_block, descriptor->draft.block,
		  STEP_DRAFT_MOST, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_sampled_block=", &draft_sampled_block, 0,
		  STEP_DRAFT_MOST, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--draft_positions=", &draft_positions, 1, SERVING_DRAFT_MOST,
		  1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--speculative_depth=", &draft_positions, 1,
		  SERVING_DRAFT_MOST, 1, TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--lookup_ngram_max=", &lookup_ngram_max, 1,
		  DRAFT_LOOKUP_MOST_NGRAM, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
		{ "--lookup_ngram_min=", &lookup_ngram_min, 1,
		  DRAFT_LOOKUP_MOST_NGRAM, 1,
		  TAKEN_BY_GENERATE | TAKEN_BY_SERVE },
	};
	static const struct text_option {
		const char *name;
		const char **text;
	} texts[TEXT_OPTIONS] = {
		{ "--model=", &model_folder },
		{ "--bind_address=", &bind_address },
		{ "--key_file=", &key_file },
		{ "--stats_users=", &stats_users },
		{ "--model_alias=", &model_alias },
		{ "--session_directory=", &session_directory },
		{ "--draft_usage=", &draft_usage },
		{ "--dsml_parsing=", &calls_parsing },
		{ "--engram_hot_set=", &engram_hot_set_path },
		{ "--engram_hot_sha256=", &engram_hot_sha256 },
		{ "--engram_sources=", &engram_sources_text },
		{ "--storage_profile=", &storage_profile_path },
		{ "--dump_draft_ring=", &dump_draft_ring },
		{ "--layout=", &layout_text }
	};
	/* the scan's rows: the engine's above, then the run's model's (its options part's) */
	const struct model_options_operations *const model_rows =
		model_options();
	const struct number_option *scanned[sizeof(options) / sizeof(options[0]) +
					    MODEL_NUMBER_OPTIONS_MOST];
	const uint32_t option_count =
		(uint32_t)(sizeof(options) / sizeof(options[0])) +
		model_rows->option_count;
	for (uint32_t index = 0; index < option_count; index++)
		scanned[index] =
			index < sizeof(options) / sizeof(options[0]) ?
				&options[index] :
				&model_rows->options[index -
						     sizeof(options) /
							     sizeof(options[0])];
	uint32_t given[sizeof(scanned) / sizeof(scanned[0]) + FRACTION_OPTIONS +
		       TEXT_OPTIONS] = { 0 }; /* then the rest */
	uint32_t *const given_fractions = &given[option_count];
	uint32_t *const given_texts = &given[option_count + FRACTION_OPTIONS];
	int argument_index = ARGUMENTS_BEFORE_THE_OPTIONS;
	bool cmp_order_was_given = false;
	bool words_given[WORD_OPTIONS] = { false };
	for (size_t option = 0; option < WORD_OPTIONS; option++)
		*word_options[option].value = 0;
	bool draft_lone_rounds_given = false;
	bool prefill_chat_turns_given = false;
	bool prefill_focus_share_given = false;
	bool placement_was_given = false;
	bool speculative_was_given = false;
	bool depth_was_given = false;
	pipeline_steps_was_given = false;
	prompt_chunks_was_given = false;
	decode_rows_was_given = false;
	decode_share_was_given = false;
	parallel_launch_was_given = false;
	second_rows_given = false;
	second_rows_left_out = 0;
	second_rows_kept = false;
	bool engram_step_io_was_given = false;
	bool engram_ram_auto_was_given = false;
	draft_policy_was_given = false;
	batch_costs_were_given = false;
	bool draft_learning_was_given = false, draft_base_was_given = false;
	bool draft_tail_was_given = false, draft_row_was_given = false;
	uint32_t draft_kind = SPECULATIVE_OFF;
	uint32_t calibration_given = 0, stats_format_given = 0;
	uint32_t prompt_token_ids_given = 0;
	is_serving = argument_count > 1 && strcmp(arguments[1], "serve") == 0;
	is_capturing = argument_count > 1 &&
		       strcmp(arguments[1], "capture") == 0;
	is_generating =
		is_serving || is_capturing ||
		(argument_count > 1 && strcmp(arguments[1], "generate") == 0);
	if (argument_count < ARGUMENTS_BEFORE_THE_OPTIONS)
		return parse_refused("the command", "none given");
	if (!is_generating && strcmp(arguments[1], "load") != 0)
		return parse_refused(arguments[1], "not a command");
	const uint32_t command = is_serving    ? TAKEN_BY_SERVE :
				 is_generating ? TAKEN_BY_GENERATE :
						 TAKEN_BY_LOAD;
	for (; argument_index < argument_count &&
	       strncmp(arguments[argument_index], "--", strlen("--")) == 0;
	     argument_index++) {
		const char *argument = arguments[argument_index];
		bool capture_valid = true;
		if (is_capturing &&
		    golden_capture_option_taken(argument, &capture_valid)) {
			if (!capture_valid)
				return parse_refused(
					argument,
					"a value out of its range, or given twice");
			continue;
		}
		bool is_taken =
			is_serving &&
			take_text(argument,
				  "--live_stats_format=", &live_stats_format,
				  &stats_format_given);
		is_taken =
			is_taken ||
			(!is_serving && is_generating &&
			 take_text(argument, "--prompt_token_ids=",
				   &prompt_token_ids_path,
				   &prompt_token_ids_given)) ||
			take_execution_policy(argument, &placement_was_given) ||
			take_model_source(argument) ||
			take_fitq2_dir(argument) ||
			(is_serving && take_session_slots_max(argument)) ||
			(is_generating &&
			 take_engram_ram_auto(argument,
					      &engram_ram_auto_was_given)) ||
			(is_generating &&
			 (take_cmp_order(argument, &cmp_order_was_given) ||
			  take_word(argument, words_given) ||
			  take_text(argument, "--draft_calibration=",
				    &draft_calibration_path,
				    &calibration_given) ||
			  take_fraction(argument, "--temperature=", 0.0f,
					FLT_MAX, &temperature,
					&given_fractions[0]) ||
			  take_fraction(argument, "--top_p=", FLT_TRUE_MIN,
					1.0f, &top_p, &given_fractions[1]) ||
			  (!is_draft_given &&
			   (strcmp(argument, DRAFT_LOOKUP_OPTION) == 0 ||
			    strcmp(argument, DRAFT_DEVICE_OPTION) == 0 ||
			    strcmp(argument, DRAFT_HYBRID_OPTION) == 0))));
		if (is_taken && (strcmp(argument, DRAFT_LOOKUP_OPTION) == 0 ||
				 strcmp(argument, DRAFT_DEVICE_OPTION) == 0 ||
				 strcmp(argument, DRAFT_HYBRID_OPTION) == 0)) {
			draft_kind =
				strcmp(argument, DRAFT_HYBRID_OPTION) == 0 ?
					SPECULATIVE_HYBRID :
				strcmp(argument, DRAFT_DEVICE_OPTION) == 0 ?
					SPECULATIVE_DEVICE :
					SPECULATIVE_LOOKUP;
		}
		is_draft_given = is_draft_given ||
				 (is_taken && draft_kind != SPECULATIVE_OFF);
		for (uint32_t index = 0; index < TEXT_OPTIONS && !is_taken;
		     index++) {
			if (!is_serving && index != LAYOUT_TEXT &&
			    index != MODEL_TEXT && index != DUMP_TEXT &&
			    index != STORAGE_PROFILE_TEXT &&
			    !(is_generating && index >= ENGRAM_HOT_SET_TEXT &&
			      index <= ENGRAM_SOURCES_TEXT)) {
				continue;
			}
			is_taken = take_text(argument, texts[index].name,
					     texts[index].text,
					     &given_texts[index]);
		}
		for (uint32_t index = 0; index < option_count && !is_taken;
		     index++) {
			is_taken = (scanned[index]->commands & command) != 0 &&
				   take_option(argument, scanned[index]->name,
					       scanned[index]->least,
					       scanned[index]->most,
					       scanned[index]->most_numbers,
					       numbers_repeat(scanned[index]),
					       scanned[index]->numbers,
					       &given[index]);
			is_seed_given =
				is_seed_given ||
				(is_taken && scanned[index]->numbers == &seed);
			speculative_was_given =
				speculative_was_given ||
				(is_taken &&
				 scanned[index]->numbers == &speculative);
			/* a depth an axis inserted yields to the final --draft_block (below) */
			depth_was_given =
				depth_was_given ||
				(is_taken &&
				 scanned[index]->numbers == &draft_positions &&
				 !axis_word_inserted(argument));
			if (is_taken && scanned[index]->numbers == step_rows)
				second_rows_given =
					step_rows[1] != 0 &&
					!axis_word_inserted(argument);
			engram_step_io_was_given =
				engram_step_io_was_given ||
				(is_taken &&
				 scanned[index]->numbers == &engram_step_io);
			pipeline_steps_was_given =
				pipeline_steps_was_given ||
				(is_taken &&
				 scanned[index]->numbers == &pipeline_steps);
			prompt_chunks_was_given =
				prompt_chunks_was_given ||
				(is_taken && scanned[index]->numbers ==
						     &prefill_prompt_chunks);
			decode_rows_was_given =
				decode_rows_was_given ||
				(is_taken && scanned[index]->numbers ==
						     &prefill_decode_rows);
			decode_share_was_given =
				decode_share_was_given ||
				(is_taken && scanned[index]->numbers ==
						     &prefill_decode_share);
			if (is_taken &&
			    scanned[index]->numbers == &draft_lone_rounds)
				draft_lone_rounds_given = true;
			if (is_taken &&
			    scanned[index]->numbers == &prefill_chat_turns)
				prefill_chat_turns_given = true;
			if (is_taken &&
			    scanned[index]->numbers == &prefill_focus_share)
				prefill_focus_share_given = true;
			parallel_launch_was_given =
				parallel_launch_was_given ||
				(is_taken && scanned[index]->numbers ==
						     &tp_parallel_launch);
			draft_policy_was_given =
				draft_policy_was_given ||
				(is_taken &&
				 scanned[index]->numbers ==
					 &draft_policy.depth_policy);
			draft_learning_was_given =
				draft_learning_was_given ||
				(is_taken && scanned[index]->numbers ==
						     &draft_learned_acceptance);
			draft_base_was_given =
				draft_base_was_given ||
				(is_taken && scanned[index]->numbers ==
						     &draft_policy.base_us);
			draft_tail_was_given =
				draft_tail_was_given ||
				(is_taken && scanned[index]->numbers ==
						     &draft_policy.tail_us);
			draft_row_was_given =
				draft_row_was_given ||
				(is_taken && scanned[index]->numbers ==
						     &draft_policy.row_us);
			if (is_taken &&
			    scanned[index]->numbers == batch_step_us) {
				batch_costs_were_given = true;
				for (uint32_t price = 0; price < given[index];
				     price++)
					if (batch_step_us[price] == 0 &&
					    given[index] != 1u)
						return parse_refused(
							argument,
							"a single 0 turns the planning off; a list holds prices only");
			}
		}
		if (!is_taken) {
			uint32_t index = 0;
			while (index < option_count &&
			       strncmp(argument, scanned[index]->name,
				       strlen(scanned[index]->name)) != 0)
				index++;
			/* a second max or auto is given twice, as a second number is */
			const bool word_again =
				(session_slots_max &&
				 strcmp(argument, SESSION_SLOTS_MAX_OPTION) ==
					 0) ||
				(engram_ram_auto_was_given &&
				 strcmp(argument, ENGRAM_RAM_AUTO_OPTION) == 0);
			return option_refused(
				argument,
				index < option_count ? scanned[index] : NULL,
				command,
				index < option_count ?
					given[index] + (word_again ? 1u : 0u) :
					0);
		}
	}
	const struct parse_refusal_written placement_refusal[] = {
		{ !weights_placement_matches(placement_was_given), NULL,
		  NULL } /* it prints its own message */
	};
	if (!none_written(placement_refusal, 1))
		return false;
	if (is_draft_given) {
		if (speculative_was_given && speculative != draft_kind)
			return parse_refused(
				"--speculative",
				"conflicts with the --draft given");
		speculative = draft_kind;
	}
	if (speculative >= SPECULATIVE_DEVICE &&
	    draft_positions > draft_block) {
		if (depth_was_given)
			return parse_refused("--draft_positions",
					     "above --draft_block");
		draft_positions = draft_block;
	}
	card_count = given[0];
	bool engram_ram_percent_was_given = false;
	for (uint32_t index = 0; index < option_count; index++)
		engram_ram_percent_was_given =
			engram_ram_percent_was_given ||
			(scanned[index]->numbers == &engram_ram_percent &&
			 given[index] != 0);
	if (engram_ram_percent_was_given && engram_ram_auto_was_given)
		return parse_refused("--engram_ram_percent",
				     "auto or a percent, not both");
	engram_ram_source = engram_ram_percent_was_given ? ENGRAM_RAM_KNOB :
							   ENGRAM_RAM_AUTO;
	bool slots_given = false;
	for (uint32_t index = 0; index < option_count; index++)
		slots_given = slots_given ||
			      (scanned[index]->numbers == &session_slots &&
			       given[index] != 0);
	if (session_slots_max && slots_given)
		return parse_refused("--session_slots",
				     "max or a count, not both");
	const bool slots_defaulted = is_serving && !slots_given &&
				     !session_slots_max;
	if (slots_defaulted) {
		session_slots_max = true; /* serve's default: as many as fit */
		session_slots = SESSION_SLOTS_MAX_PARSED;
	}
	/* A BATCH serve's session count (at most split_batch_sessions_most; original BATCH exactly its own),
	 * named: the model's */
	if (!model_written_none(MODEL_WRITTEN_BATCH_SESSIONS))
		return false;
	/* A context the model refuses at any count is refused here, by name, not as a fit */
	const struct parse_refusal_written granule_refusal[] = {
		{ context_tokens % descriptor->context_granule != 0u,
		  context_granule_written, NULL }
	};
	if (!none_written(granule_refusal, 1))
		return false;
	if (!model_written_none(MODEL_WRITTEN_EXL3_REFERENCE))
		return false;
	/* capture: the cases decide what generate's command line gives */
	const struct parse_refusal capture_refusals[] = {
		{ (golden_capture_options.given & CAPTURE_REQUIRED) !=
			  CAPTURE_REQUIRED,
		  "capture",
		  "needs --capture_golden, --capture_cases and --capture_out" },
		{ given_fractions[0] && temperature != 0.0f, "--temperature",
		  "a capture draws greedily: the witnesses are T=0 draws" },
		{ given_fractions[1] && top_p != 1.0f, "--top_p",
		  "a capture draws greedily: the witnesses are T=0 draws" },
		{ generated_token_limit != 0, "--generated_tokens",
		  "each case's continuation decides" },
		{ ignore_eos != 0, "--ignore_eos",
		  "a forced continuation ends at its limit alone" },
		{ prompt_token_ids_path != NULL, "--prompt_token_ids",
		  "each case's prompt_ids.json decides" },
		{ reasoning_effort != 0, "--reasoning_effort",
		  "each case's prompt decides" },
		{ batch_rows[0] != 0, "--batch_rows",
		  "BATCH heads are out of capture's scope" }
	};
	if (is_capturing && !none_refused(capture_refusals,
					  sizeof(capture_refusals) /
						  sizeof(capture_refusals[0])))
		return false;
	if (is_capturing && !model_refusals_none(MODEL_REFUSALS_CAPTURE))
		return false;
	const struct parse_refusal capture_file_refusals[] = {
		{ dump_draft_ring != NULL, "--dump_draft_ring",
		  "a diagnostic, out of capture's scope" }
	};
	if (is_capturing &&
	    !none_refused(capture_file_refusals,
			  sizeof(capture_file_refusals) /
				  sizeof(capture_file_refusals[0])))
		return false;
	generated_token_limit = generated_token_limit != 0 ?
					generated_token_limit :
				is_serving ? UINT32_MAX :
					     DEFAULT_GENERATED;
	const uint32_t file_count =
		is_serving || is_capturing || prompt_token_ids_path != NULL ?
			1 :
		is_generating ? FRONT_END_FILES :
				0; /* serve's: the tables */
	/* with --model_dir the folder gives the tables and the pack; only generate's messages stay positional */
	const uint32_t typed_count = model_dir == NULL ? file_count :
				     file_count == FRONT_END_FILES ? 1u :
								     0u;
	for (uint32_t file = 0;
	     file < typed_count && argument_index < argument_count; file++) {
		front_end_paths[FRONT_END_FILES - file_count + file] =
			arguments[argument_index++];
	}
	copy_paths = (const char *const *)&arguments[argument_index];
	copy_count = argument_index < argument_count ?
			     (uint32_t)(argument_count - argument_index) :
			     0;
	pack_argument = copy_count != 0 ? copy_paths[0] : NULL;
	const struct parse_refusal_written copies_refusal[] = {
		{ model_dir != NULL && copy_count != 0,
		  model_dir_copies_written, NULL }
	};
	if (!none_written(copies_refusal, 1))
		return false;
	const struct parse_refusal_written exl3_map_refusal[] = {
		{ exl3_map_name != NULL &&
			  (model_dir == NULL ||
			   folder_pack_file() != CLI_MODEL_FILE_EXL3),
		  exl3_map_written, NULL }
	};
	if (!none_written(exl3_map_refusal, 1))
		return false;
	/* the folder is the original weights' source: alone, or behind the native extents of an EXL3 map */
	const bool is_map = model_dir != NULL ?
				    folder_pack_file() == CLI_MODEL_FILE_EXL3 :
				    copy_count != 0 &&
					    storage_for_path(copy_paths[0]) ==
						    &storage_exl3;
	const struct parse_refusal_written safetensors_refusal[] = {
		{ safetensors_dir != NULL &&
			  ((copy_count != 0 && (!is_map || copy_count > 1u)) ||
			   (!is_generating && model_dir == NULL)),
		  safetensors_dir_written, NULL }
	};
	if (!none_written(safetensors_refusal, 1))
		return false;
	const struct parse_refusal fitq2_refusals[] = {
		{ fitq2_dir_is_given() && !fitq2_split_selected(),
		  "--fitq2_dir",
		  "a FITQ 2.0 folder runs on --placement=tp4_fitq2 or pp5_fitq2" },
		{ is_generating && fitq2_split_selected() &&
			  !fitq2_dir_is_given() && model_dir == NULL,
		  "--placement",
		  "tp4_fitq2 and pp5_fitq2 take the routed experts from a FITQ 2.0 folder: give --fitq2_dir, or a "
		  "--model_dir that holds it as fitq2/" },
		{ fitq2_split_selected() && is_map, "--placement",
		  "tp4_fitq2 and pp5_fitq2 stand beside the original weights, not an EXL3 map" }
	};
	if (!none_refused(fitq2_refusals,
			  sizeof(fitq2_refusals) / sizeof(fitq2_refusals[0])))
		return false;
	if (safetensors_dir != NULL && model_dir == NULL && !is_map) {
		copy_paths = &safetensors_dir;
		copy_count = 1;
	}
	const struct parse_refusal_written weights_refusal[] = {
		{ weights_family != WEIGHTS_UNSET && copy_count != 0 &&
			  (storage_for_path(copy_paths[0]) == &storage_exl3) !=
				  (weights_family == WEIGHTS_EXL3),
		  weights_pack_written, NULL }
	};
	if (!none_written(weights_refusal, 1))
		return false;
	if (prompt_token_ids_path != NULL)
		front_end_paths[MESSAGES_FILE] = prompt_token_ids_path;
	if (ignore_eos != 0 &&
	    (speculative != SPECULATIVE_OFF || batch_rows[0] != 0))
		return parse_refused(
			"--ignore_eos",
			"non-speculative THIN only (no --speculative, no --batch_rows)");
	/* --prefill_tail_rows: by default where the tail program applies; 0 the old path */
	/* the tail programs' and the bounded BATCH scheduling's defaults: the model's measured recipes
	 * (scheduling_defaults), each written where the run left it unset */
	const struct engine_option_values recipe_values = engine_values();
	struct engine_scheduling scheduling = {
		.prefill_tail_rows = prefill_tail_rows,
		.prefill_decode_rows = prefill_decode_rows,
		.prefill_decode_rounds = prefill_decode_rounds,
		.prefill_decode_waiters = prefill_decode_waiters,
		.prefill_decode_share = prefill_decode_share
	};
	model_options()->scheduling_defaults(&recipe_values, &scheduling);
	engram_front_tables = scheduling.front_tables;
	if (engram_front_tables && !word_given("--engram_io_threads="))
		engram_io_threads = ENGRAM_FRONT_IO_THREADS;
	tail_rows_given = prefill_tail_rows != TAIL_ROWS_AUTO;
	prefill_tail_rows = scheduling.prefill_tail_rows;
	prefill_decode_rows = scheduling.prefill_decode_rows;
	prefill_decode_rounds = scheduling.prefill_decode_rounds;
	prefill_decode_waiters = scheduling.prefill_decode_waiters;
	prefill_decode_share = scheduling.prefill_decode_share;
	const bool tail_applies = scheduling.tail_applies,
		   bounded_batch = scheduling.bounded_batch;
	const bool bounded_default = bounded_batch && prefill_decode_rows != 0;
	const bool selected_combination =
		bounded_default &&
		prefill_decode_rows == PREFILL_DECODE_DEFAULT_ROWS &&
		prefill_decode_rounds == prefill_decode_default_rounds &&
		prefill_decode_waiters == prefill_decode_default_waiters;
	/* Concurrent prompt rows require the measured row-independent EXL3 BATCH forms. */
	if (prefill_order >= PREFILL_ORDER_SHORT_ROWS &&
	    prefill_order != PREFILL_ORDER_AUTO &&
	    (!bounded_batch || prefix_reuse_exact != 0 || session_fork != 0 ||
	     prefill_prefix_stable != 0))
		return parse_refused(
			"--prefill_order",
			"concurrent prompt rows need the measured TP4_EXL3 BATCH serve recipe, without "
			"--prefix_reuse_exact, --session_fork or --prefill_prefix_stable");
	if (prefill_order == PREFILL_ORDER_AUTO)
		prefill_order = selected_combination ? PREFILL_ORDER_SHORTEST :
						       0u;
	const bool batch_tail =
		execution_placement == GPU_SPLIT_TP4_FITQ2 && bounded_batch &&
		speculative == SPECULATIVE_DEVICE && prefill_join_tail == 0 &&
		prefill_prefix_stable == 0;
	batch_tail_optional = prefill_thin_tail == THIN_TAIL_AUTO &&
			      batch_tail && prefill_tail_rows != 0 &&
			      prefill_shared_chunks != 1u;
	if (prefill_thin_tail == THIN_TAIL_AUTO)
		prefill_thin_tail =
			prefill_tail_rows != 0 && batch_rows[0] == 0 ? 1u : 0u;
	if (prefill_front_tail == FRONT_TAIL_AUTO)
		prefill_front_tail =
			prefill_tail_rows == 0 ? 0u :
			prefill_tail_rows == descriptor->exact.tail_most_rows ?
						 FRONT_TAIL_ALL :
						 1u;
	/* --prefill_ladder_fine: by default where the 448-row tail is (THIN, --wide_rows of 2,048 or more); BATCH keeps
	 * 0 for a 1M slot's memory (rk10: BATCH at 1M boots, 53 MiB free on the 640-column cards, only without it) */
	if (prefill_ladder_fine == LADDER_FINE_AUTO)
		prefill_ladder_fine =
			wide_rows >= model_options()->prefill_schedule
							->fine_wide_rows &&
					batch_rows[0] == 0 ?
				1u :
				0u;
	const char *const single_knob = is_serving ? one_session_knob() : NULL;
	const char *const unreserved =
		model_options()->one_session_unreserved();
	if (single_knob != NULL && slots_defaulted) {
		(void)fprintf(
			stderr,
			"serve: %s serves one session%s: --session_slots defaults to 1\n",
			single_knob, unreserved);
		session_slots_max = false;
		session_slots = 1u;
	} else {
		const struct one_session_knob one_session = { single_knob,
							      unreserved };
		const struct parse_refusal_written max_refusal[] = {
			{ single_knob != NULL && session_slots_max,
			  one_session_max_written, &one_session }
		};
		if (!none_written(max_refusal, 1))
			return false;
		const struct parse_refusal_written slots_refusal[] = {
			{ single_knob != NULL && session_slots > 1u,
			  one_session_slots_written, &one_session }
		};
		if (!none_written(slots_refusal, 1))
			return false;
	}
	/* The original multi-session serving gate qualifies five PP flights. A default never turns a working serve
	 * into a refusal: serve's slots default to max (several) since U5a, and a TP serve of several slots with the
	 * device draft needs two flights unless it runs BATCH (refused below). Explicit depths (an explicit
	 * --pipeline_steps=1 keeps that refusal) and BATCH retain their own admission and selected values. */
	session_defaults(session_slots);
	/* Use the measured wide expert pass only where its existing admission allows it.
	 * Explicit zero retains the slab path, including in generated axis recipes. */
	/* the model's own knobs' defaults, from its rows' given counts (knob_defaults) */
	const struct engine_option_values knob_values =
		engine_values(); /* as they stand here */
	model_options()->knob_defaults(
		&knob_values, &given[sizeof(options) / sizeof(options[0])]);
	/* step I/O's default and the hot set's guard wait for the storage profile (engram_settings_resolve) */
	engram_step_io_default = !engram_step_io_was_given;
	const struct parse_refusal_written engram_refusal[] = {
		{ engram_ram_percent == ENGRAM_RAM_PERCENT &&
			  (engram_cache_mib != 0 || turbo_nvme_engrams != 0 ||
			   engram_io != 0 || engram_sources_text != NULL),
		  text_written,
		  "engram: --engram_cache_mib, --turbo-nvme-engrams, --engram_io and --engram_sources need"
		  " disk tables: give --engram_ram_percent=0..99 with them (auto keeps every table in RAM"
		  " when they fit)\n" }
	};
	if (!none_written(engram_refusal, 1))
		return false;
	if ((engram_hot_set_path == NULL) != (engram_hot_sha256 == NULL))
		return parse_refused(
			"--engram_hot_set",
			"taken only with its recorded --engram_hot_sha256, and that only with it");
	const char *const aliases_fault = model_aliases_fault(model_alias);
	const struct parse_refusal refusals[] = {
		{ user_queue_depth > queue_depth, "--user_queue_depth",
		  "above --queue_depth" },
		{ aliases_fault != NULL, "--model_alias", aliases_fault },
		{ strcmp(draft_usage, "compact") != 0 &&
			  strcmp(draft_usage, "none") != 0 &&
			  strcmp(draft_usage, "full") != 0,
		  "--draft_usage", "takes none, compact or full" },
		{ model_folder != NULL &&
			  model_registry_named(model_folder) == NULL,
		  "--model", "names no model folder of this build" },
		/* server_open needs the format's tool-call grammar: a model without one generates, never serves */
		{ is_serving && !format_reads_calls(), "--model",
		  "its prompt format reads no tool calls, which serve needs" },
		{ strcmp(calls_parsing, "tolerant") != 0 &&
			  strcmp(calls_parsing, "reference") != 0,
		  "--dsml_parsing", "takes tolerant or reference" },
		{ live_stats_interval_ms != 0 &&
			  live_stats_interval_ms < LIVE_STATS_LEAST_INTERVAL_MS,
		  "--live_stats", "0, or at least the least interval" },
		{ strcmp(live_stats_format, "text") != 0 &&
			  strcmp(live_stats_format, "json") != 0 &&
			  strcmp(live_stats_format, "table") != 0,
		  "--live_stats_format", "takes text, json or table" },
		{ session_slots != 1 && !is_serving, "--session_slots",
		  "serve's alone" },
		{ session_host_copy == SESSION_HOST_PRIMED &&
			  (execution_placement != GPU_SPLIT_TP4_FITQ2 ||
			   session_pool == 0 || session_pool_ahead == 0 ||
			   session_pool_tokens != 0),
		  "--session_host_copy",
		  "2 needs TP4_FITQ2, an elastic pool with reach ahead and no --session_pool_tokens cap" },
		/* the digests read every session's whole ranges, most of which an elastic pool leaves unbacked */
		{ is_generating && session_pool != 0 &&
			  getenv(STATE_DIGESTS_ENVIRONMENT) != NULL,
		  STATE_DIGESTS_ENVIRONMENT,
		  "not with --session_pool=elastic, whose sessions hold memory for the tokens they have alone" },
		{ wide_rows != 0 &&
			  wide_rows == model_options()
					       ->splits[execution_placement]
					       .front_rows &&
			  is_serving && batch_rows[0] != 0 &&
			  (prefill_decode_rows == 0 ||
			   prefill_decode_rows > PREFILL_DECODE_DEFAULT_ROWS),
		  "--prefill_decode_rows",
		  "the largest front keeps the decoder cap of 1024 rows or fewer" },
		{ wide_rows != 0 && (wide_rows < STEP_WIDE_LEAST_ROWS ||
				     prefill_cone == 0),
		  "--wide_rows",
		  "0, or at least the least wide rows with --prefill_cone=1" },
		{ (prefill_chunk_rows != 0 || prefill_decode_rows != 0) &&
			  (chunks_in_flight != 1u || prefill_fast_plan != 0 ||
			   prefill_chunk_rows % STEP_FULL_GRANULE_ROWS != 0 ||
			   prefill_decode_rows % STEP_FULL_GRANULE_ROWS != 0 ||
			   prefill_chunk_rows > wide_rows ||
			   prefill_decode_rows > wide_rows),
		  "--prefill_chunk_rows and --prefill_decode_rows",
		  "whole full-cone granules up to --wide_rows, with --chunks_in_flight=1 and --prefill_fast_plan=0" },
		{ prefill_pairs == 1u &&
			  (!batch_tail || prefill_shared_chunks == 1u ||
			   prefill_chunk_rows != 0 ||
			   prefill_tail_rows !=
				   descriptor->exact.tail_most_rows),
		  "--prefill_pairs",
		  "needs TP4_FITQ2 BATCH, separate uncapped chunks and the 448-row tail" },
		{ prefill_tail_rows != 0 &&
			  ((prefill_tail_rows != descriptor->exact.tail_rows &&
			    prefill_tail_rows !=
				    descriptor->exact.tail_long_rows &&
			    prefill_tail_rows !=
				    descriptor->exact.tail_most_rows) ||
			   !tail_applies),
		  "--prefill_tail_rows",
		  "0, 128, 320 or 448, on the TP4_EXL3 tail recipe alone (one chunk in flight, the exact plan, full "
		  "steps, --wide_rows of 1024 or more, --exl3_tc_moe=1 and --tp_trunk_mma=1)" },
		{ prefill_front_tail != 0 && prefill_tail_rows == 0,
		  "--prefill_front_tail", "needs --prefill_tail_rows" },
		{ prefill_ladder_1536 == PREFILL_LADDER_GUARDED &&
			  (!batch_tail ||
			   (wide_rows != AXIS_BATCH_WIDE_ROWS &&
			    !large_front()) ||
			   prefill_tail_rows !=
				   descriptor->exact.tail_most_rows ||
			   prefill_shared_chunks == 1u ||
			   prefill_cone_skip == 0 || prefill_cone == 0),
		  "--prefill_ladder_1536=2",
		  "needs TP4_FITQ2 BATCH, 2048 or 4096 wide rows, 448 tail rows and the exact cone" },
		{ prefill_thin_tail == PREFILL_BATCH_TAIL &&
			  (!batch_tail || session_slots_max ||
			   (session_slots != 1u &&
			    session_slots != BATCH_TAIL_SLOTS)),
		  "--prefill_thin_tail=2",
		  "needs TP4_FITQ2 BATCH, one or four explicit slots, device drafts and the exact plan" },
		{ prefill_thin_tail != 0 && prefill_tail_rows == 0,
		  "--prefill_thin_tail", "needs --prefill_tail_rows" }
	};
	if (!none_refused(refusals, sizeof(refusals) / sizeof(refusals[0])))
		return false;
	if (!model_refusals_none(MODEL_REFUSALS_STAGING))
		return false;
	/* --tp_pipeline_overlap's rule first */
	if (!model_refusals_none(MODEL_REFUSALS_RECIPE))
		return false;
	const struct parse_refusal step_refusals[] = {
		{ lookup_ngram_min > lookup_ngram_max, "--lookup_ngram_min",
		  "above --lookup_ngram_max" },
		{ step_rows[1] >= step_rows[0], "--rows",
		  "the second count is the narrower program's: below the first" },
		{ speculative != SPECULATIVE_OFF && step_rows[0] == 1, "--rows",
		  "speculation needs more than one row" },
		{ speculative >= SPECULATIVE_DEVICE && session_slots > 1u &&
			  pipeline_steps == 1u && batch_rows[0] == 0,
		  "--pipeline_steps",
		  "several sessions with the device draft need two pipeline steps or more, or BATCH" }
	};
	if (!none_refused(step_refusals,
			  sizeof(step_refusals) / sizeof(step_refusals[0])))
		return false;
	/* the --batch_rows rules first, the BATCH forms' last */
	if (!model_refusals_none(MODEL_REFUSALS_TILE))
		return false;
	model_chosen = model_folder != NULL ?
			       model_registry_named(model_folder) :
			       model_registry_default();
	const struct startup_policy_request policy_request = {
		.numerics = numerics,
		.placement = execution_placement,
		.cmp_order = cmp_order,
		.numerics_was_given = numerics_was_given,
		.cmp_order_was_given = cmp_order_was_given
	};
	struct startup_policy policy;
	if (startup_policy_prepare(&policy_request, &policy) != STATUS_OK)
		return parse_refused(
			"--numerics",
			"exact needs the reference CMP order and runs on PP5, PP5_A4NX, PP5_FITQ2, PP4_FITQ2, TP4_PRO "
			"and TP4_EXL3 alone (the TP2 and TP5 splits, TP4_A4NX, TP4_FITQ and TP4_FITQ2 take relaxed or "
			"fast)");
	if (prefill_focus_share_given &&
	    model_options()->splits[execution_placement].focus_shares == NULL)
		return parse_refused("--prefill_focus_share",
				     "this split has no shares by focus");
	if (draft_lone_rounds_given &&
	    gpu_splits[execution_placement].shape != GPU_SPLIT_PIPELINE)
		return parse_refused("--draft_lone_rounds",
				     "only on a pipeline");
	if (gpu_splits[execution_placement].shape != GPU_SPLIT_PIPELINE &&
	    layout_text != NULL)
		return parse_refused(
			"--layout",
			"the pipeline splits' (PP5, PP5_A4NX, PP5_FITQ2, PP4_FITQ2) alone");
	if (!layout_as_needed())
		return false;
	numerics = policy.numerics;
	cmp_order = policy.cmp_order;
	if (prefill_join_tail >= PREFILL_JOIN_PADDED &&
	    (prefill_cone_skip == 0 || prefill_cone == 0))
		return parse_refused("--prefill_join_tail",
				     "a padded step requires the prefill cone");
	if (prefill_join_tail != 0 &&
	    (execution_placement != GPU_SPLIT_TP4_FITQ2 ||
	     wide_rows != (prefill_join_tail == PREFILL_JOIN_UPPER ?
				   PREFILL_UPPER_LONG_ROWS :
				   STEP_FULL_GRANULE_ROWS * JOIN_GRANULES) ||
	     chunks_in_flight != 1u || full_steps == 0 ||
	     prefill_chunk_rows != 0 || prefill_fast_plan != 0 ||
	     prefill_prefix_stable != 0))
		return parse_refused(
			"--prefill_join_tail",
			"TP4_FITQ2 with --wide_rows=2048 (4096 for mode 3), full steps and the uncapped exact plan");
	if (prefill_taper == 1u &&
	    ((execution_placement != GPU_SPLIT_PP5 &&
	      execution_placement != GPU_SPLIT_PP5_FITQ2) ||
	     prefill_shared_chunks_applied() == 0 || full_steps == 0 ||
	     wide_rows != model_options()->prefill_schedule->ladder_top))
		return parse_refused(
			"--prefill_taper",
			"PP5 or PP5_FITQ2 with shared chunks, full steps and --wide_rows=1024");
	if (prefill_chat_turns_given &&
	    model_options()->splits[execution_placement].mixed_chunks_default ==
		    0)
		return parse_refused("--prefill_chat_turns",
				     "only on splits with mixed chunks");
	/* Balanced serve first plans THIN, then parses the command again for BATCH. A request to
	 * share on a BATCH split applies only to the latter, including when THIN wins the fit. */
	const bool batch_sharing =
		is_serving &&
		model_options()->splits[execution_placement].batch_shared_chunks;
	if (prefill_shared_chunks == 1u && batch_sharing) {
		if (batch_rows[0] == 0)
			prefill_shared_chunks = 0;
		else if (!bounded_batch || cmp_order != CMP_ORDER_REFERENCE ||
			 prefill_order < PREFILL_ORDER_SHORTEST ||
			 prefill_prefix_stable != 0 || prefill_thin_tail != 0 ||
			 prefill_ladder_halves != 0 ||
			 prefill_mixed_chunks_applied() != 0)
			return parse_refused(
				"--prefill_shared_chunks",
				"on BATCH only with TP4_FITQ2's shortest-first serve recipe, reference CMP order, "
				"exact plan, separate front and full rows and the BATCH ladder");
	} else if (prefill_shared_chunks == 1u && !shared_chunks_are_possible())
		return parse_refused(
			"--prefill_shared_chunks",
			"TP4_FITQ2 BATCH serve or PP5, PP5_FITQ2 and PP4_FITQ2 with reference CMP order, "
			"in turns (--prefill_order=0, --prefill_prompt_chunks=1), with the exact plan and no cap");
	if (prefill_join_tail >= PREFILL_JOIN_PADDED &&
	    prefill_shared_chunks_applied() != 0)
		return parse_refused(
			"--prefill_join_tail",
			"modes 2 and 3 cannot use --prefill_shared_chunks=1");
	if (prefill_mixed_chunks_applied() != 0 &&
	    prefill_shared_chunks_applied() == 0)
		return parse_refused(
			"--prefill_mixed_chunks",
			"with chunks that hold several prompts' rows alone (--prefill_shared_chunks=1)");
	if (prefill_chat_turns != 0 &&
	    (prefill_mixed_chunks_applied() == 0 ||
	     prefill_ladder_halves == 0 || prefill_lead_chunks != 1u))
		return parse_refused(
			"--prefill_chat_turns",
			"with --prefill_mixed_chunks=1 or 2, --prefill_ladder_halves=1 and --prefill_lead_chunks=1");
	if (prefill_chat_turns != 0 && !serve_half_chunk_is_made())
		return parse_refused(
			"--prefill_chat_turns",
			"with full steps of half --wide_rows: --wide_rows of 128 or more, and --prefill_ladder_1024=1 "
			"above 1536");
	if (prefill_ladder_halves == 1u && prefill_shared_chunks_applied() == 0)
		return parse_refused(
			"--prefill_ladder_halves",
			"with chunks by a part of the prompts' rows alone (--prefill_shared_chunks=1)");
	/* the head offload's recipe, then the exact reference's */
	if (!model_written_none(MODEL_WRITTEN_REFERENCE))
		return false;
	if (!model_refusals_none(MODEL_REFUSALS_TENSOR))
		return false;
	if (queue_pass_loads != 0 && cache_scope != SERVER_CACHE_SESSION)
		return parse_refused("--queue_pass_loads",
				     "requires --cache_scope=0");
	if (session_fork != 0 && cache_scope != SERVER_CACHE_SESSION)
		return parse_refused("--session_fork", "needs --cache_scope=0");
	if (!model_refusals_none(MODEL_REFUSALS_PREFIX))
		return false;
	if ((prefix_reuse_exact != 0 || session_fork != 0) &&
	    !prefix_cold_plan_is_qualified())
		return parse_refused(
			session_fork != 0 ? "--session_fork" :
					    "--prefix_reuse_exact",
			"needs TP4_EXL3 column owners, the invariant THIN forms, --chunks_in_flight=1, the exact plan, "
			"prefill caps 0 and, for several slots, reserved prefill (--prefill_first or --prefill_order)");
	/* The measured CLI defaults belong to the EXL3 family. Other placements retain each omitted
	 * field's previous default; explicit choices remain independent. */
	if (!gpu_split_tp4_exl3_engine(execution_placement)) {
		struct draft_policy_record previous;
		draft_policy_default(&previous);
		if (!draft_policy_was_given)
			draft_policy.depth_policy = previous.depth_policy;
		if (!draft_learning_was_given)
			draft_learned_acceptance = 0;
		if (!draft_base_was_given)
			draft_policy.base_us = previous.base_us;
		if (!draft_tail_was_given)
			draft_policy.tail_us = previous.tail_us;
		if (!draft_row_was_given)
			draft_policy.row_us = previous.row_us;
		model_options()->unmeasured_split_defaults(
			&given[sizeof(options) / sizeof(options[0])]);
	} else if (!draft_policy_was_given) {
		/* Explicit policies keep their no-menu behavior. Unpriced EXL3 shapes keep the rate
		 * objective (session_defaults) without inventing timings; supplied prices are always retained. */
		const struct engine_option_values batch_values =
			engine_values();
		if (!batch_costs_were_given) /* the model's measured costs, where its recipe was measured */
			model_options()->batch_cost_defaults(&batch_values,
							     batch_step_us);
	}
	/* generate's messages stay positional under --model_dir (or --prompt_token_ids replaces them) */
	if (model_dir != NULL && is_generating && !is_serving &&
	    front_end_paths[MESSAGES_FILE] == NULL &&
	    prompt_token_ids_path == NULL)
		return parse_refused(
			"--model_dir",
			"generate still takes MESSAGES, or --prompt_token_ids");
	/* --model_dir gives one copy once the folder is resolved; the calibration file is read last, as before */
	const struct parse_refusal file_refusals[] = {
		{ copy_count == 0 && model_dir == NULL, "the pack",
		  "none given (or --model_dir)" },
		{ prompt_token_ids_path != NULL && copy_count != 1u &&
			  model_dir == NULL,
		  "--prompt_token_ids", "takes one pack" },
		{ copy_count > STORAGE_MAXIMUM_COPIES, "the packs",
		  "more copies than a load reads" },
		{ draft_sampled_block != 0 &&
			  (draft_sampled_block < descriptor->draft.block ||
			   draft_sampled_block > draft_block),
		  "--draft_sampled_block",
		  "0, or from the model's trained block to --draft_block" },
		{ speculative == SPECULATIVE_HYBRID &&
			  hybrid_lookup_min > lookup_ngram_max,
		  "--hybrid_lookup_min", "above --lookup_ngram_max" },
		{ image_session_rows != 0 && image_rows_out_of_range(),
		  "--image_session_rows",
		  "0, or from the rows a step's images can reach (3,072 beside --wide_rows) to the model's most" }
	};
	if (!none_refused(file_refusals,
			  sizeof(file_refusals) / sizeof(file_refusals[0])))
		return false;
	draft_policy_priors(&draft_policy);
	if (!draft_calibration_read())
		return parse_refused(
			"--draft_calibration",
			"the file does not read as the calibration's probabilities");
	if (!draft_policy_valid(&draft_policy))
		return parse_refused("--draft_policy",
				     "outside the draft policy's ranges");
	if (table == NULL)
		return true;
	/* Use the scan's own tables, including the model rows and every element of list options. */
	for (uint32_t index = 0; index < option_count; index++) {
		const struct number_option *const row = scanned[index];
		(void)fputs(row->name, table);
		for (uint32_t at = 0; at < row->most_numbers; at++)
			(void)fprintf(table, "%u%c", row->numbers[at],
				      at + 1u == row->most_numbers ? '\n' :
								     ',');
	}
	for (size_t index = 0; index < WORD_OPTIONS; index++)
		(void)fprintf(table, "%s%u\n", word_options[index].name,
			      *word_options[index].value);
	for (size_t index = 0; index < TEXT_OPTIONS; index++)
		(void)fprintf(table, "%s%s\n", texts[index].name,
			      *texts[index].text != NULL ? *texts[index].text :
							   "");
	(void)fprintf(table, "policy %u %u %u %u max %u sampling %a %a\n",
		      (unsigned)execution_placement, (unsigned)weights_family,
		      (unsigned)numerics, (unsigned)cmp_order,
		      (unsigned)session_slots_max, (double)temperature,
		      (double)top_p);
	const struct golden_capture_options *const capture =
		&golden_capture_options;
	const char *const paths[] = {
		live_stats_format,	prompt_token_ids_path,
		draft_calibration_path, model_dir,
		safetensors_dir,	exl3_map_name,
		capture->golden,	capture->cases,
		capture->out,		capture->reference
	};
	for (size_t at = 0; at < sizeof(paths) / sizeof(paths[0]); at++)
		(void)fprintf(table, "%s\n",
			      paths[at] != NULL ? paths[at] : "");
	for (int at = ARGUMENTS_BEFORE_THE_OPTIONS; at < argument_count; at++)
		if (strncmp(arguments[at],
			    "--fitq2_dir=", strlen("--fitq2_dir=")) == 0)
			(void)fprintf(table, "%s\n", arguments[at]);
	(void)fprintf(table, "draft %u capture %u %u %u %u\n",
		      (unsigned)draft_kind, capture->rows, capture->positions,
		      capture->free_run, capture->store);
	return !ferror(table);
}
