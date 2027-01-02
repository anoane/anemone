/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_state.h: the cli's state and what its units share.
 */
#ifndef CLI_STATE_H
#define CLI_STATE_H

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
#include "models/model_options.h"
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
#include "engine/runtime/placement/session_fit.h"
#include "cli_stats_client.h"
#include "cli_policy.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "cli_model_folder.h"
#include "models/model_registry.h"
#include "models/model_tensor.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "cli_axes.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_images.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "engine/runtime/speculation/draft_lookup.h"
#include "engine/formats/pack/tokenizer_tables_pack.h"
#include "common/json.h"
#include "engine/engram/engram_step.h"
#include "engine/engram/engram_hot.h"
#include "cli.h"
#include "cli_golden_capture.h"
#include "engine/program/program_records.h"

#define BYTES_PER_MIB 1048576ull
#define BYTES_PER_KIB 1024ull
#define ARGUMENTS_BEFORE_THE_OPTIONS 2 /* the program's name and the command */
#define FRONT_END_FILES \
	2 /* of generate: the messages, the tokenizer's tables */
/* serve's --session_slots=max (owner, 8 Nov), serve's default since 9 Nov ("as many as 1M context can fit"): the most
 * sessions of the context that fit the cards' memory, no cap, resolved at the placement step; parsing, its defaults and
 * admission meanwhile see SESSION_SLOTS_MAX_PARSED sessions (several), and a max that resolves to one session takes
 * the defaults of one (session_defaults) */
#define SESSION_SLOTS_MAX_OPTION "--session_slots=max"
#define SESSION_SLOTS_MAX_PARSED 8u
enum front_end_file { MESSAGES_FILE, TABLES_FILE };
/* What a session count's fit is tried on: the pipeline's cards (session_fit), or the TP plan's budgets. */
struct slot_fit {
	const struct session_fit_cards *cards;
	uint64_t kept_free_bytes;
	uint32_t *unit_homes;
	bool without_images; /* model_tensor.h's: a TP trial's */
};
extern const char *front_end_paths[FRONT_END_FILES];
extern enum weights_family weights_family;
extern const char *model_dir;
extern const char *
	safetensors_dir; /* --safetensors_dir=FOLDER; NULL: the original weights come from their pack */
extern struct model_file_record model_files[CLI_MODEL_FILES];
extern const struct model_file_record *model_pack;
extern bool is_generating;
extern uint32_t card_order[BACKEND_MAXIMUM_CARDS];
extern uint32_t card_count;
extern uint32_t reader_threads_per_copy;
extern uint32_t engram_ram_percent;
extern uint32_t engram_cache_mib;
extern uint32_t engram_io;
extern uint32_t turbo_nvme_engrams;
extern uint32_t engram_step_io;
extern bool engram_step_io_default, engram_front_tables;
extern uint32_t engram_io_threads;
extern uint32_t engram_io_pin, engram_io_method;
extern bool explicit_engram_method;
extern const char *engram_sources_text;
extern uint32_t card_memory_kept_free_mib;
extern uint32_t kernel_stack_release;
extern bool pipeline_steps_defaulted;
/* --step_graphs: the graphs of the second forms beside decoders too */
#define STEP_GRAPHS_BESIDE 2u
extern uint32_t session_slots, step_graphs, pipeline_steps, prefill_cone;
extern bool session_slots_max;
/* The run is a serve's second one, for a given count of sessions that fitted in no form of the command: savings_open */
extern bool session_savings;
extern uint32_t tp_pipeline_overlap;
extern uint32_t pipeline_order, pipeline_arrival, pipeline_retire, side_copies;
extern uint32_t pro_emulation;
extern enum cmp_order_code cmp_order;
extern enum numerics_code numerics;
extern uint32_t batch_rows[PROGRAM_BATCH_COSTS];
extern uint32_t batch_step_us[SERVING_BATCH_COSTS];
extern bool batch_costs_were_given;
extern uint32_t batch_verifiers[PROGRAM_BATCH_COSTS];
extern enum gpu_split_code execution_placement;
extern uint32_t prefix_reuse;
extern uint32_t prefix_reuse_tokens;
extern uint32_t full_steps;
extern uint32_t chunks_in_flight;
extern uint32_t prefill_join_tail;
#define PREFILL_TAPER_AUTO UINT32_MAX /* prefill_taper_applied */
extern uint32_t prefill_taper;
extern uint32_t prefill_prefix_stable;
extern uint32_t prefill_order;
extern uint32_t prefill_decode_rows;
extern uint32_t prefill_decode_rounds;
extern uint32_t prefill_decode_waiters;
extern uint32_t prefill_focus_share;
extern uint32_t prefill_decode_share;
extern uint32_t prefill_first;
extern uint32_t prefill_prompt_chunks;
extern uint32_t draft_learned_acceptance;
extern uint32_t draft_session_acceptance;
extern uint32_t draft_lone_fixed;
extern uint32_t draft_lone_rounds;
extern uint32_t draft_round_steps;
extern uint32_t batch_plan_ties;
extern uint32_t wide_rows;
#define STEP_ROW_PROGRAMS 2u /* --rows' counts at most */
extern uint32_t step_rows[STEP_ROW_PROGRAMS];
extern bool second_rows_given; /* the user's own --rows has a second count */
extern uint32_t
	second_rows_left_out; /* the default second count tensor_plan_prepare left out; 0 none */
extern bool
	second_rows_kept; /* second_rows_keep's: a default second count is as a given one */
extern uint32_t draft_block;
extern uint32_t draft_sampled_block;
extern uint32_t speculative, draft_positions;
extern bool is_draft_given;
extern struct draft_policy_record draft_policy;
extern const char *prompt_token_ids_path;
extern uint32_t ignore_eos;
extern uint32_t context_tokens;
extern bool is_seed_given;
extern float temperature, top_p;
extern const char *layout_text;
extern uint32_t metrics;
extern const struct storage_operations_record *storage_operations;
extern struct card_description_record descriptions[BACKEND_MAXIMUM_CARDS];
extern struct model_plan *plan;
extern struct model_tensor *tensor_model;

/* The steps the tests drive, then the command main.c runs. */
/* Same parse, optionally recording the settled tables for host comparisons. */
bool parse_arguments_table(int argument_count, char **arguments, FILE *table);
bool take_option(const char *argument, const char *name, uint32_t least,
		 uint32_t most, uint32_t most_numbers, bool repeats,
		 uint32_t *numbers_out, uint32_t *number_count_out);
bool take_fraction(const char *argument, const char *name, float least,
		   float most, float *value_out, uint32_t *given_count);
MUST_CHECK result_status model_folder_files(bool reads_tables);
MUST_CHECK result_status snapshot_source_open(const void *tables,
					      uint64_t table_byte_count);
MUST_CHECK result_status snapshot_source_learn(
	const struct storage_operations_record *storage,
	struct storage_reader *opened_reader, struct pack_record *opened_pack);
void snapshot_source_loaded(struct pack_record *opened_pack);
void snapshot_source_close(void);
bool snapshot_source_is_open(void);

/* cli_fitq2.c: a FITQ 2.0 folder beside the original weights (GPU splits TP4_FITQ2, PP5_FITQ2 and PP4_FITQ2). */
bool take_fitq2_dir(const char *argument); /* --fitq2_dir=FOLDER[,FOLDER...] */
bool fitq2_dir_is_given(void);
bool fitq2_split_selected(void);
/* On these splits, once the arguments are parsed: opens the original pack and the folder's manifest, describes the
 * pack of both, which storage_snapshot serves from then on, and says which tensors come from which. The command's
 * copies are then that pack's (copy_paths); the original's stay known (fitq2_original_paths). for_fit_only: a process
 * that loads nothing (the BATCH fit's children) leaves the shards' digests to its parent, which prints for both. */
MUST_CHECK result_status fitq2_source_open(bool for_fit_only);
void fitq2_source_close(void);
bool fitq2_source_is_open(void);
uint32_t fitq2_original_paths(const char *const **paths_out);
const struct pack_header *table_source_header(void);
uint32_t load_readers_per_copy(uint32_t given, bool from_folder);
bool prefix_cold_plan_is_qualified(void);
bool prefix_thin_is_qualified(void);
MUST_CHECK result_status
model_pack_opened(const struct storage_operations_record *storage,
		  const struct storage_reader *opened_reader,
		  const struct pack_header *header);
const struct storage_operations_record *pack_storage(void);
char *file_read(const char *path, const struct model_file_record *expected,
		uint64_t *byte_count_out);
MUST_CHECK result_status prompt_token_ids_parse(const char *text,
						size_t byte_count,
						uint32_t vocabulary_size,
						uint32_t *token_ids_out,
						uint32_t token_capacity,
						uint32_t *token_count_out);
uint32_t effective_row_capacity(void);
/* The TP split's tensor model and canonical plan through the model's tensor table (tensor_model and plan). Where the
 * cards hold limits' sessions only without the step graphs of --rows' second program and the user did not give it, that
 * program is left out (step_rows, second_rows_left_out); second_rows_report says so. */
MUST_CHECK result_status tensor_plan_prepare(const struct program_limits *limits,
					     uint64_t kept_free_bytes,
					     uint32_t *unit_homes);
void second_rows_report(uint32_t sessions);
/* concurrency=balanced at a given count of two sessions or more: --rows' default second program is kept (second_rows_
 * kept) while thin steps, BATCH and the fit ladder are asked for the count, as a rung that holds it only without that
 * program may be one BATCH, whose sessions step together, does not hold it at. Where none holds it the caller clears
 * second_rows_kept and asks again. */
void second_rows_keep(const struct axis_arguments_record *arguments);
/* What the engine reads of the TP split's tensor model now (zeros and NULLs without one) */
struct model_tensor_facts tensor_facts(void);
struct program_limits options_limits(void);
bool batch_serving(void);
/* The BATCH fit oracles of a concurrency=balanced serve's first run (cli_run.c), in the order its rerun takes them: the
 * set at AXIS_BATCH_WIDE_SETTING's rows, at its own, then with the row's fallback knobs at the same two */
enum oracle_kind {
	ORACLE_WIDE,
	ORACLE_SET,
	ORACLE_FALLBACK_WIDE,
	ORACLE_FALLBACK,
	ORACLES
};
/* The oracle a rerun for sessions takes (held: each oracle's most sessions, -1 without an answer): the first that holds
 * them, else the set's where its oracle gave no answer (the rerun's own fit then decides); ORACLES: none */
uint32_t batch_oracle_taken(const int64_t held[ORACLES], uint32_t sessions);
/* The most sessions a route holds: thin steps' (thin_most) or an oracle's; *kind_out that oracle, ORACLES for thin
 * steps (the first among equals, thin steps before the oracles) */
int64_t batch_oracle_best(const int64_t held[ORACLES], uint32_t thin_most,
			  uint32_t *kind_out);
/* The sessions of batch's full step: one that holds as many serves the rest in turns */
uint32_t batch_full_step(const struct axis_choice *batch);
/* The sessions at which the search for batch's route ends, batch_oracle_most's full on the run's split: a full step's,
 * or none (batch_every_session); 0: the first route that holds the floor (without batch_most_sessions) */
uint32_t batch_search_end(const struct axis_choice *batch);
/* The oracle a rerun of at least floor takes (batch_oracle_taken's rules): of those that fill a step (full), the first
 * in their order, so the wide rows, then the set before its fallback knobs, which cost each full step a few per cent
 * (widens: the wide rows with those knobs before the set's own rows); where none does, the one of the most sessions,
 * among equals at the wide rows. ORACLES: none holds floor */
uint32_t batch_oracle_most(const int64_t held[ORACLES], uint32_t floor,
			   uint32_t full, bool widens);
/* The oracle at the set's own rows that holds more sessions than taken, one at the wide rows, which comes first in
 * their order; ORACLES: none */
uint32_t batch_oracle_narrower(const int64_t held[ORACLES], uint32_t taken);
/* The start's line of the rows a prompt's chunks take, none where the command gives them, the set has no narrower
 * ones or taken's oracle gave no answer: the wide rows where they hold as many sessions as the set's own; the set's
 * own where only they hold the sessions; or the wide rows though the set's own hold more: how many, and the word that
 * serves them, where one does (batch_set_serves_held; --wide_rows=1024 may take the ladder's thin steps) */
void wide_rows_report(FILE *stream,
		      const struct axis_arguments_record *arguments,
		      const int64_t held[ORACLES], uint32_t taken,
		      uint32_t context_most);
/* The sessions a BATCH rerun must hold (struct axis_arguments_record batch_floor, batch_back) */
struct batch_floors {
	uint32_t floor, back;
};
/* The rerun of taken, for at least `least` sessions. At the wide rows, where the set has narrower ones and the command
 * gives none: the sessions taken was chosen for, what its oracle held there up to the search's end (batch_search_end),
 * with the way back to the set's own rows and least. So a card that has less room at the rerun than at the first run
 * narrows a prompt's chunks before it costs a session. */
struct batch_floors
batch_floors_of(const struct axis_arguments_record *arguments,
		const int64_t held[ORACLES], uint32_t taken, uint32_t least);
/* The word of a concurrency=balanced serve's rerun (cli_axes.h AXIS_BATCH_AUTO_ENVIRONMENT), bound to this process's
 * PID: kind (AXIS_BATCH_AUTO_BATCH and the like) with floors, over_rung: the least taken over the first run's fit
 * ladder rung; or AXIS_BATCH_AUTO_THIN, which has none */
#define BATCH_AUTO_WORD_BYTES 64u
void batch_rerun_word(char word[BATCH_AUTO_WORD_BYTES], const char *kind,
		      struct batch_floors floors, bool over_rung);
/* What a BATCH rerun does with its own fit (planned, of sessions) */
enum batch_next {
	BATCH_NEXT_SERVES,
	BATCH_NEXT_SET_ROWS, /* again at the set's own rows, for batch_back */
	BATCH_NEXT_THIN
};
enum batch_next batch_next_of(const struct axis_arguments_record *arguments,
			      result_status planned, uint32_t sessions);
/* TP4_EXL3 BATCH's programs at a resolved session count: the menu through the first that holds every session's step */
void batch_menu_trim(uint32_t sessions);
uint32_t slots_most(const struct slot_fit *fit,
		    const struct program_limits *limits,
		    result_status *refusal_out);
/* The longest context, in the run's model's context granules up to limits' (TP: from its candidate context), at which
 * limits' sessions fit, by bisection (a trial context's refusal is taken as not fitting): 0 when none does, with
 * *refusal_out as slots_most's. */
uint32_t slots_context_most(const struct slot_fit *fit,
			    const struct program_limits *limits,
			    result_status *refusal_out);
MUST_CHECK result_status tensor_plan_fit(struct program_limits *limits,
					 uint64_t kept_free_bytes,
					 uint32_t *unit_homes, uint32_t served);
/* The sessions of limits' context the TP split serves (model_split_support's served_tokens_most at the context, at most
 * its served_sessions_most), UINT32_MAX with no bound: what serve's fit passes tensor_plan_fit */
uint32_t tensor_served_sessions(const struct program_limits *limits);
MUST_CHECK result_status replicas_found_add(
	const char (*found_paths)[REPLICA_PATH_CAPACITY], uint32_t found);
/* Whether turbo load's search runs beside the copies serve was given (one or more since 17 Nov 2026): unless
 * --turbo_load=0, a storage profile's tuned load chose the copies, or they are already the most a load reads. */
bool turbo_load_searches(void);
/* A storage profile's tuned load chose the copies (storage_profile_apply). */
extern bool tuned_load_active;
/* Turbo load's search: replicas_find_policy (replicas.h), or a test's stand-in. */
extern uint32_t (*turbo_load_search)(const char *const *copies,
				     uint32_t copy_count,
				     const struct pack_header *header,
				     char (*paths)[REPLICA_PATH_CAPACITY],
				     uint32_t capacity, bool external);
/* Serve's copies before its load: turbo load's search beside the given copies when turbo_load_searches() (with its
 * "find the replicas" step line), then, for a load given more than one copy, the one `turbo load: the load reads N
 * copies:` line naming each copy and whether it was given or found by the search (none for a tuned load: the profile's
 * copies, which its storage load: line names). False when the search's step failed (its line names the failure). */
MUST_CHECK bool turbo_load_copies(const struct pack_header *header);
/* A stage profile, with a live check for storage-report only. False leaves the legacy reader its turn. */
bool stage_profile_open(const char *path, int *report_exit);
MUST_CHECK bool engram_settings_resolve(void);
MUST_CHECK result_status engram_steps_start(void);
MUST_CHECK result_status engram_steps_start_or_fall_back(void);
int startup_placement_status(void);
const char *single_session_defaults(const struct slot_fit *fit,
				    const struct program_limits *limits);
void sessions_fit_report(uint32_t most, uint32_t served,
			 const struct program_limits *limits,
			 const struct axis_arguments_record *arguments);
/* What a layer split's images give up for sessions (serve; session_fit_images), with a line where they do: layout_text
 * gets "vision" on the card with which the most of the run's sessions fit, one of the arithmetic class of the card it
 * names (--image_encoder_by_fit; not where the user gave --layout), and limits' image_rows are below the most only
 * where that wins a session (--image_session_rows=0). A TP split's own plan chooses its encoder's card. Trial plans
 * alone, each released. */
void images_placed(const struct session_fit_cards *fit_cards,
		   struct program_limits *limits);
/* What a TP split's images cost (serve, where the model's options ask for them): the most sessions of the context
 * without them, and the card their encoder takes, or on a refusal would take, with what stays free there before the
 * step graphs */
struct images_fit {
	bool selected;
	uint32_t sessions_without;
	uint32_t card;
	uint64_t free_bytes;
};
/* Trial plans alone (each released): called before the run's TP plan is made */
struct images_fit images_fit_tried(const struct slot_fit *fit,
				   const struct program_limits *limits);
/* with: the most sessions of the context with the images, or 0 for the line of a refusal (to stderr) */
void images_fit_report(const struct images_fit *images,
		       const struct program_limits *limits, uint32_t with);
bool sessions_refused(const struct slot_fit *fit,
		      const struct program_limits *limits,
		      const uint64_t *budget_bytes_of_card, bool best_named);

/* The programs a serve's start prepares, in that order (the step driver's), each with the rule that chose it;
 * serve_programs_choose reads the parsed options alone (tensor: a TP split), so a test lists what a serve prepares. The
 * image programs mirror the list where model_images_are_enabled, and --original_head_offload=2's flight banks hold
 * it. */
#define MOST_THIN_PROGRAMS \
	4 /* 1 row, 2 with several sessions, --rows' second count and its first */
#define MOST_CHUNK_PROGRAMS \
	4 /* of each kind: 1,024, 256 and 64 rows; 2,048, 512, 128 and 64 */
#define EXTRA_CHUNK_PROGRAMS \
	40u /* two cold programs and eight padded ones, --prefill_ladder_1024's two, --prefill_ladder_1536's two,
	       --prefill_ladder_fine's six, --prefill_ladder_halves' four, --prefill_front_tail's three, the two long
	       tails' and --prefill_thin_tail's six and twelve past the slack */
#define MOST_PROGRAMS                                                         \
	(MOST_THIN_PROGRAMS + PROGRAM_BATCH_COSTS + 2 * MOST_CHUNK_PROGRAMS + \
	 EXTRA_CHUNK_PROGRAMS + SHARED_STEP_MOST_USERS - 1u +                 \
	 SHARED_STEP_MOST_USERS - SHARED_SLABS_LEAST_USERS +                  \
	 1u) /* and wide and full ones, the knobs', and those of two to four drafting sessions, in two slabs too */
enum serve_program_rule {
	SERVE_BATCH_ROWS, /* --batch_rows on a TP split, in place of the thin ones */
	SERVE_THIN_ROWS, /* 1, 2, --rows' second count and the most rows a step */
	SERVE_CHUNK_LADDER, /* wide_rows down to the least wide rows and the ladder knobs' sizes: WIDE, FULL too
			       with --full_steps */
	SERVE_TAIL, /* a TP split's --prefill_tail_rows and --prefill_front_tail */
	SERVE_THIN_TAIL, /* a TP split's --prefill_thin_tail */
	SERVE_PADDED_FULL, /* fitted steps ending at the draw */
	SERVE_GUARDED_FULL,
	SERVE_PAIRED_FULL, /* two adjacent FULL steps of one cold prompt */
	SERVE_PROGRAM_RULES
};
struct serve_program {
	enum program_kind kind;
	uint32_t rows;
	uint32_t verifiers; /* a BATCH program's, else 0 */
	enum serve_program_rule rule;
	uint32_t pair_first; /* first step of SERVE_PAIRED_FULL, otherwise zero */
};
struct serve_programs {
	struct serve_program programs[MOST_PROGRAMS];
	uint32_t count;
	uint32_t first_count; /* the BATCH or THIN ones, first */
	uint32_t most_rows; /* the engine's most rows a step: the THIN ones' or the BATCH ones' */
	bool batch;
	bool rows_repeat; /* a BATCH row count given twice: it needs --batch_verifiers */
	bool verifiers_given; /* --batch_verifiers, each BATCH program's not 0 */
};
void serve_programs_choose(bool tensor, struct serve_programs *chosen);
/* Whether a pipeline's serve has a FULL program of half --wide_rows, which --prefill_chat_turns takes. */
bool serve_half_chunk_is_made(void);
/* Final fitted queues. users and lane_users are the prepared drafting widths. */
void serve_pair_notices(FILE *out,
			const struct engine_description_record *description,
			uint32_t rows, uint32_t users, uint32_t lane_users,
			uint32_t beside);
bool model_images_are_enabled(const struct model_program_operations *model,
			      const struct model_plan *model_plan);
/* The cards a serve takes, numbered and described by backend, and their arithmetic (run_program's card step) */
MUST_CHECK result_status
serve_cards_describe(const struct backend_operations *backend);
void serve_cards_arithmetic(void);
/* What the serve start prepares programs on: the model and its plan (a TP split's canonical), a backend's cards and
 * their descriptions, and a TP split's program description (the tensor table's; NULL for PP5).
 * engine_failed_to_start's is the run's; the model's split program dump test's its stand-in cards, so the dump takes
 * the serve's own dispatch. */
struct step_companion_program;
struct model_head_banks;
struct serve_program_target {
	const struct model_program_operations *model;
	const struct model_plan *plan;
	const struct backend_operations *backend;
	struct device_card *const *cards;
	const struct card_description_record *descriptions;
	const struct model_tensor_programs *tensor_programs;
};
/* A program of the serve's list (or of the kind and rows own names), as the serve's start prepares it: on a TP split
 * THIN by the TP2 composition and the others by the TP form, with own's verifiers and the companions; else the
 * model's */
MUST_CHECK result_status serve_program_prepare(
	const struct serve_program_target *target,
	const struct serve_program *own, struct execution_program **program_out,
	struct step_companion_program *companions_out);
MUST_CHECK result_status
serve_image_program_prepare(const struct serve_program_target *target,
			    const struct execution_program *text,
			    struct execution_program **image_out);
MUST_CHECK result_status
serve_head_banks_create(const struct serve_program_target *target,
			const struct execution_program *const *texts,
			const struct execution_program *const *images,
			uint32_t count, struct model_head_banks **banks_out);
MUST_CHECK result_status plan_made(const struct pack_record *made_pack,
				   const struct load_layout *made_layout,
				   const struct program_limits *made_limits);
MUST_CHECK result_status head_shards_grown(struct model_plan *grown);
MUST_CHECK result_status head_banks_grown(struct model_plan *grown);
MUST_CHECK result_status plan_grown(struct model_plan *grown_plan);

/* REUSE-IgnoreStart: the tag below is the printed notice's, not this file's */
#define PROGRAM_ATTRIBUTION_NOTICE                                                               \
	"Anemone v0.0.28.1-beta\nCopyright (C) 2026 Fabiano Anemone <fabiano.anemone@gmail.com>\n" \
	"SPDX-License-Identifier: AGPL-3.0-or-later\n" /* REUSE-IgnoreEnd */
#define NANOSECONDS_PER_SECOND 1e9
#define DECIMAL_BASE 10
#define DEFAULT_TP_LOAD_THREADS \
	32u /* the TP load's workers for the cards (rh04, 4 Nov: 31.1 s against 33.9 at 16) */
#define DEFAULT_TP_LOAD_HOST_THREADS \
	TP_LOAD_HOST_THREADS_DEFAULT /* and the host arena's threads beside them */
#define DEFAULT_TP_LOAD_READS_PER_COPY TP_LOAD_READS_PER_COPY_DEFAULT
#define MAP_READS_AUTO \
	EXL3_READ_MODES /* --map_reads beyond the storage's modes: chosen by the copies found */
#define BATCH_TAIL_SLOTS \
	4u /* the measured BATCH menu with the two larger programs */
#define PREFILL_LADDER_GUARDED \
	2u /* an additional FULL program for a cold, long tail */
#define PREFILL_BATCH_TAIL \
	2u /* --prefill_thin_tail: keep larger BATCH programs for one cold prompt */
#define FRONT_TAIL_ALL \
	2u /* --prefill_front_tail=2: the front region's tail takes the full region's tail programs */
#define DEFAULT_LOOKUP_NGRAM_MOST \
	4u /* the lookup drafter's longest suffix, in tokens */
#define DEFAULT_LOOKUP_NGRAM_LEAST 2u
#define ENGRAM_RAM_AUTO_OPTION "--engram_ram_percent=auto"
extern const char *pack_argument;
extern const char *exl3_map_name;
extern const char *placement_text;
extern bool is_serving;
extern bool is_capturing;
extern uint32_t tp_load_threads;
extern uint32_t tp_load_reads_per_copy;
extern uint32_t tp_load_host_reads_per_copy;
extern uint32_t tp_load_host_threads;
extern uint32_t tp_load_copy_split;
extern uint32_t load_piece_mib;
extern uint64_t tp_load_piece_bytes;
extern char storage_profile_resolved[REPLICA_PATH_CAPACITY];
extern uint32_t turbo_load;
extern uint32_t load_tuned_weights;
extern enum engram_ram_source engram_ram_source;
extern uint32_t engram_fit_only;
extern uint32_t replica_external;
extern uint32_t replica_floor_percent;
extern uint32_t engram_spin_us;
extern bool explicit_engram_threads;
extern bool explicit_engram_spin;
extern bool explicit_engram_pin;
extern uint32_t engram_scan_threads;
extern const char *storage_profile_path;
extern const char *engram_hot_set_path;
extern const char *engram_hot_sha256;
extern uint32_t engram_hot_mib;
extern struct engram_hot *engram_hot;
extern struct storage_profile tuned_storage;
extern char storage_replica_info[STORAGE_PROFILE_METRICS_BYTES];
extern size_t storage_replica_info_bytes;
extern bool tuned_engram_active;
extern bool storage_profile_is_valid;
extern bool storage_profile_is_off;
extern uint32_t tuned_load_weights[STORAGE_MAXIMUM_COPIES];
extern struct storage_reader *engram_source_reader;
extern uint32_t map_reads;
extern uint32_t exl3_unrated_map;
extern uint32_t tp_parallel_launch;
#define TP_PARALLEL_LAUNCH_FRONT_STEPS \
	2u /* --tp_parallel_launch: a front step's groups from a launcher a card, other graph steps in turn */
/* in the environment: at the end of generate or serve the digests of every session's state */
#define STATE_DIGESTS_ENVIRONMENT "DIAG_STATE_DIGESTS"
#define SESSION_HOST_PRIMED 2u
extern uint32_t session_pool, session_pool_ahead, session_pool_growth,
	session_pool_tokens, session_host_copy;
extern uint64_t pool_granule_bytes
	[BACKEND_MAXIMUM_CARDS]; /* each card's, opened elastic */
extern uint32_t tp_pipeline_timer_slack;
extern bool numerics_was_given;
extern uint32_t prefix_reuse_exact;
extern uint32_t cache_scope;
extern uint32_t image_allow_private;
extern uint32_t image_download;
#define IMAGE_PREFIX_AUTO UINT32_MAX /* by split: image_prefix_is_off */
extern uint32_t image_tokens, image_prefix, image_encoder_by_fit;
extern uint32_t image_session_rows, image_queue;
extern uint32_t anthropic_messages;
extern uint32_t chat_render;
extern uint32_t session_fork;
extern uint32_t session_grace_seconds;
extern uint32_t session_save_tokens;
extern uint32_t session_load_tokens;
extern uint32_t shared_prefix_tokens;
extern uint32_t session_idle_save_seconds;
extern uint32_t session_file_limit_seconds;
#define DRIVER_CALL_SECONDS \
	120u /* a driver call may hold the process so long: while it serves (the knob's default), at a failed end */
extern uint32_t driver_call_limit_seconds;
#define CLI_MILLISECONDS_PER_SECOND 1000u
extern uint32_t session_directory_mib;
extern uint32_t prefill_margin;
extern uint32_t prefill_fast_plan;
extern uint32_t prefill_order_wait;
extern uint32_t prefill_chat_turns;
extern uint32_t prefill_lead_chunks;
#define PREFILL_SHARED_CHUNKS_AUTO \
	UINT32_MAX /* prefill_shared_chunks_applied */
extern uint32_t prefill_shared_chunks;
#define PREFILL_MIXED_CHUNKS_AUTO UINT32_MAX /* prefill_mixed_chunks_applied */
extern uint32_t prefill_mixed_chunks;
extern uint32_t prefill_decode_every;
extern uint32_t prefill_chunk_rows;
extern uint32_t engram_shared;
extern uint32_t engram_ahead;
extern uint32_t prefill_cone_skip;
extern uint32_t prefill_pairs;
extern uint32_t prefill_tail_rows;
extern uint32_t prefill_ladder_1024;
extern uint32_t prefill_ladder_fine;
extern uint32_t prefill_ladder_1536;
extern uint32_t prefill_ladder_halves;
extern uint32_t prefill_front_tail;
extern uint32_t prefill_thin_tail;
extern bool batch_tail_optional;
extern uint32_t draft_start_economic;
extern uint32_t generated_token_limit;
extern uint32_t lookup_ngram_max;
extern uint32_t lookup_ngram_min;
extern uint32_t hybrid_lookup_min;
extern uint32_t draft_trace;
extern uint32_t reasoning_effort;
extern const char *bind_address;
extern const char *key_file;
extern const char *model_alias;
extern const char *model_folder;
extern const struct model_entry *model_chosen;
extern const char *session_directory;
extern uint32_t port;
extern uint32_t queue_depth;
extern uint32_t user_queue_depth;
extern uint32_t queue_pass_loads;
extern uint32_t queue_overtakes;
extern const char *draft_usage;
extern const char *calls_parsing;
extern const char *dump_draft_ring;
extern uint32_t live_stats_interval_ms;
extern const char *live_stats_format;
extern const char *stats_users;
extern char stats_card_order[LIVE_STATS_CARD_ORDER_BYTES];
extern char stats_placement[LIVE_STATS_PLACEMENT_BYTES];
extern struct load_layout *layout;
extern struct device_card *cards[BACKEND_MAXIMUM_CARDS];
extern struct load_result result;
extern struct model_instance instance;
extern struct execution_program *programs[MOST_PROGRAMS];
extern struct execution_program *image_programs[MOST_PROGRAMS];
/* the second forms of either, for the steps beside decoders; NULL: none (model_program.h) */
extern struct execution_program *beside_programs[MOST_PROGRAMS];
extern struct execution_program *beside_image_programs[MOST_PROGRAMS];
extern struct model_head_banks *head_program_banks;
extern uint32_t program_count;
extern struct step_driver *driver;
/* The decode lane (step.h's step_lane_attach): its plan, each card's second queue, its programs and its driver until
 * the driver owns it */
extern struct model_plan *lane_plan;
extern struct device_card *lane_cards[];
extern struct execution_program *lane_programs[];
extern uint32_t lane_program_count;
extern struct step_driver *lane_driver;
extern struct inference_engine *engine;
extern struct http_server *server;
MUST_CHECK result_status stats_metadata_bound(const uint32_t *card_of_unit);
double monotonic_seconds(void);
bool step_failed(const char *step_name, result_status status);
bool take_engram_ram_auto(const char *argument, bool *given);
bool take_model_source(const char *argument);
enum model_file folder_pack_file(void);
bool weights_placement_matches(bool placement_was_given);
void session_defaults(uint32_t sessions);
/* --draft_lone_fixed where it applies (1): the rate objective several sessions chose (session_defaults: no
 * --draft_policy, no BATCH, a split whose several sessions take it); else 0 */
uint32_t draft_lone_fixed_applied(void);
/* cli_run.c: a session snapshot's salt from the knobs, folded into salt: the model's knobs that change its bits; the
 * knobs that choose a prompt's chunks and a step's rows (on a TP split and with --cmp_order=relaxed); the layers the
 * native PRO computes, and with --cmp_order=relaxed those of the CMPs and the experts in host memory. No unit without a
 * layer counts, so an image encoder on another card leaves a session's folder as it is. */
uint64_t model_knobs_salt(uint64_t salt);
uint64_t step_forms_salt(uint64_t salt);
uint64_t placed_layers_salt(const struct pack_record *of_pack,
			    const uint32_t *card_of_unit, uint64_t salt);
bool pack_holds_exl3(const struct pack_record *opened_pack);
MUST_CHECK result_status
pack_family_status(const struct pack_record *opened_pack);
bool tc_moe_selected(void);
MUST_CHECK result_status map_descriptor_check(const char *tables,
					      uint64_t table_byte_count);
/* PP5_A4NX: the layout its hybrid map's original tail plans on (model_options_operations' map_layout; focus: the
 * selected focus value, NULL balanced), in place of an axis layout or of none, with a line; a layout the user gave
 * is kept; a tail with no measured layout is refused, naming --layout */
MUST_CHECK result_status
map_layout_as_needed(const struct pack_record *map_pack, const char *focus);
/* A word that starts with key ("--layout=") is among the user's own (parse_given_words) */
bool word_given(const char *key);
bool tensor_placement_selected(void);
bool image_prefix_is_off(void);
/* whether the run's split, CMP order and prefill values let chunks hold several prompts' rows; and
 * --prefill_shared_chunks as the engine takes it: the given value, else 1 for such a serve; and --prefill_mixed_chunks:
 * the given value, else the split's mixed_chunks_default with shared chunks, else 0 */
bool shared_chunks_are_possible(void);
uint32_t prefill_shared_chunks_applied(void);
uint32_t prefill_mixed_chunks_applied(void);
/* --prefill_taper as the engine takes it: the given value, else 1 for a serve on PP5 or PP5_FITQ2 whose chunks are
 * shared and whose widest is the ladder's top (a cold 2K prompt 699 -> 669 and 632 -> 609 ms, 29 Dec 2026) */
uint32_t prefill_taper_applied(void);
/* the engine's values a model's options read, as they stand; the run's model's options */
struct engine_option_values engine_values(void);
/* --prefill_tail_rows as a parse of the values as they stand resolves it: the command's own, else the model's default
 * at --wide_rows. A fit's trial of other wide rows plans its tail with it, the plan its rerun makes. */
uint32_t tail_rows_resolved(void);
/* Return the eligible slot count. If asked, report whether to omit the guarded program. */
uint32_t cold_batch_slots(bool *pairs_only);
uint32_t tensor_cards_drain(void);
void load_section_apply(void);
void storage_profile_apply(int argument_count, char **arguments);
MUST_CHECK result_status storage_metrics_prepare(void);
MUST_CHECK result_status engram_hot_start(void);
MUST_CHECK result_status engram_ram_fit(void);
void engram_steps_report(void);
MUST_CHECK result_status engram_sources_prepare(void);
MUST_CHECK bool
engine_failed_to_start(struct engine_description_record *description);
MUST_CHECK bool prompt_failed_to_generate(const uint32_t *token_ids,
					  uint32_t token_count);
MUST_CHECK bool capture_failed(int argument_count, char **arguments);
MUST_CHECK bool requests_failed(const struct text_tokenizer *tokenizer);
MUST_CHECK result_status moe_stats_written(const char *path);
void scheduling_usage(FILE *output);
/* The usage a refused command line prints to stderr (cli_usage.c): capture's line while capturing, then every
 * command's, the model's pieces at their places */
void wrong_usage(void);
bool model_options_present(
	void); /* the run's model has options: the cli can read them */
void tp_queue_depth_report(void);
void batch_costs_report(void);
void pipeline_schedule_report(void);
void sessions_max_report(const struct program_limits *limits,
			 const uint64_t *budget_bytes_of_card,
			 const char *kept);
/* Only an automatic fast front on a wide map may give up the upper pass. Price its smaller form before
 * trimming the BATCH menu. Report the final width and words after all reruns. */
bool front_may_narrow(const struct axis_arguments_record *arguments);
uint32_t front_sessions(const struct slot_fit *fit,
			const struct program_limits *limits);
/* What the large front has to hold: the split's least, or an explicit count above it. */
uint32_t front_sessions_needed(void);
void front_report(const struct axis_arguments_record *arguments);
bool large_front(void);
void narrower_front_hint(FILE *stream);
bool front_sessions_refused(void);
bool sessions_max_refused(const struct slot_fit *fit,
			  const struct program_limits *limits);
/* Whether the ladder's rung gives the split's fit_rung_order_key (another TP sum order): the exact recipe takes no
 * such rung (fit_rung_held) and its rerun line says the split's fit_rung_order_note. */
bool fit_rung_order_changing(const struct model_split_support *split,
			     const char *rung);
/* Whether fit_rung_held skips the rung: under the exact recipe (numerics=exact), one of another TP sum order. */
bool fit_rung_exact_skipped(const struct model_split_support *split,
			    const char *rung);
/* The split's fit ladder (model_split_support.fit_rungs; prefill_fit_rungs where focus, the selected focus value or
 * NULL, is prefill; batch_fit_rungs on a BATCH serve): the first rung none of whose keys the command (count words of
 * values) gives, whose rows every word it gives stands beside (a prefill cap, a tail: the rerun's parse would refuse
 * it), at which a trial plan of limits at sessions sessions holds them, its words (static, until the next call); NULL
 * when none does. most_out non-NULL: the trial is the most sessions the rung holds (slots_most), held at
 * sessions or more, and *most_out that count; with enough above 1 the rungs are weighed: the one of the most
 * sessions, a tie the earlier's, after one that holds enough only one of no narrower rows that holds more (so that a
 * card with more free memory, on which an earlier rung comes to hold enough, serves no fewer). Under the exact recipe
 * (numerics=exact) a rung's --wide_rows word is left out: the width its outputs were recorded at stays, and a rung of
 * no other word is none; a rung of another TP sum order (fit_rung_order_changing) is not taken. Where the split's
 * fit_spare_word applies (the command does not give its key, the run's value is another), it alone is tried first,
 * then each rung beside it, the rung's words alone where they hold as many (sessions, or at max the most). At max a
 * rung that holds its most only without --rows' default second program comes behind one that holds as many with it. */
const char *fit_rung_held(const struct program_limits *limits,
			  uint64_t kept_free_bytes, uint32_t *unit_homes,
			  int count, char *const *values, const char *focus,
			  uint32_t sessions, uint32_t enough,
			  uint32_t *most_out);
/* The sessions at which the ladder's rungs are weighed no further (fit_rung_held's enough). On the elastic pool at
 * --session_slots=max the most the split serves: a session costs a few hundred MiB a card there, so the first rung
 * alone would give 1 session to a card that holds 9 on the next. 1, the first rung that holds one: on the static pool,
 * where a session costs a context and the wider chunks stay; and where concurrency=balanced may take BATCH and an
 * oracle (batch_held) holds a full step's sessions, which run together. With an axis focus, whose settings the later
 * rungs drop, 4, and with the split's rung_over_word one more than the most BATCH holds, a full step's at most (a rung
 * of more has narrower rows, over which BATCH's sessions beyond a step are weighed): the first rung of so many, or a
 * later one of no narrower rows and more sessions, else the most. */
uint32_t fit_rungs_enough(const struct axis_arguments_record *arguments,
			  const struct program_limits *limits,
			  const int64_t batch_held[ORACLES]);
/* Where the TP plan's fit (planned; fitted, its sessions) falls short: thin steps (and a BATCH serve at a count given)
 * that hold not limits' sessions (one, for --session_slots=max); a BATCH serve the user chose (concurrency=multiple,
 * not a concurrency=balanced rerun) with no count that holds fewer than 2 (AXIS_BATCH_AUTO_LEAST_SESSIONS), then one
 * where it holds none: the rung fit_rung_held gives, and the sessions it holds (at --session_slots=max the most, as
 * its rerun's max resolves them); NULL (sessions 0) for none. Thin steps that hold them, where the split's
 * fit_spare_word applies: that word where at --session_slots=max it holds more (the most), or where they are one
 * session (nothing runs beside it), *spared_from_out then the sessions the command's settings hold (else 0). */
const char *fit_rung_for(result_status planned, uint32_t fitted,
			 const struct program_limits *limits,
			 uint64_t kept_free_bytes, uint32_t *unit_homes,
			 const struct axis_arguments_record *axis_arguments,
			 uint32_t enough, uint32_t *sessions_out,
			 uint32_t *spared_from_out);
/* A pipeline split's fit_spare_word where it applies (as fit_rung_held says) and, without its setting, fit's cards hold
 * more than fitted sessions at --session_slots=max, else limits' count, which the caller found them not to hold: that
 * word (static) and the sessions; NULL (0): the command's settings stay. */
const char *fit_spare_for(const struct slot_fit *fit, uint32_t fitted,
			  const struct program_limits *limits,
			  const struct axis_arguments_record *axis_arguments,
			  uint32_t *sessions_out);
/* The split's spare setting dropped where the command does not give it: a refused count's numbers (sessions_refused)
 * are then those of --session_slots=max, which drops it for a session more. */
void fit_spare_dropped(const struct axis_arguments_record *axis_arguments);
/* concurrency=balanced on the elastic pool at --session_slots=max: a BATCH that fills its step of 8 weighs more than a
 * rung of fewer than 12 sessions, half as many again; a rung of more keeps them. A slot there holds its session's
 * tokens, not a context, and BATCH's sessions step together where a rung's step one at a time (TP4_FITQ, K3 map, 1M: a
 * rung of 10 against BATCH's 8, four streams 186.4 tok/s against 268.9). False, the most sessions decide: on the
 * static pool, where a slot holds a context, and with the split's rung_over_word, which asks for thin steps with the
 * draft on every card. */
bool batch_weighs_more(void);
/* A concurrency=balanced serve (arguments' batch_auto) whose thin steps hold thin sessions: the least BATCH must hold
 * to be taken in their place. As many, and 2; at --session_slots=max, where they are more than a full BATCH step's:
 * that step's, on the elastic pool, whose slots hold their sessions' tokens, and on the static one from the split's
 * batch_kept_context (model_options.h) on, unless the command sets the plan's memory itself (fit_word_given).
 * rung_rerun, the run is a rung's rerun: on the elastic pool only until thin holds half as many again as that step, so
 * a rung that a first run takes over a full BATCH (batch_oracle_over_rung) keeps its sessions. */
uint32_t batch_least_over_thin(const struct axis_arguments_record *arguments,
			       uint32_t context_most, bool rung_rerun,
			       uint32_t thin);
/* Whether --session_slots=max weighs the ladder's rung also where the settings hold sessions, thin steps' or a BATCH
 * serve's: from the split's rung_over_context on, and at every context where they have its rung_over_word
 * (model_options.h) without the first rung's words. */
bool rung_weighed(uint32_t context_most);
/* rung_weighed, or on the elastic pool at --session_slots=max thin steps that hold fewer than 4 sessions, or a BATCH
 * serve the user chose that holds fewer than its step seats (8): a rung may hold a full step's there, and card memory
 * just above what one session needs would serve fewer than memory just below it (host fits, 23 Dec 2026: TP4_EXL3, a
 * 3.0 bpw map, 256K, 4 GiB less free a card: 1 at 2,048 rows, 8 at 1,024; TP4_FITQ, hybrid map, 32K, BATCH at
 * --wide_rows=2048, 3 GiB less: 2, and 8 with the draft layers on one card). */
bool rung_weighed_over(uint32_t context_most, uint32_t sessions);
/* Whether the command with --concurrency=multiple serves as many sessions as the BATCH fit oracle of the set holds, so
 * that a line may name that word beside the count: at --session_slots=max, and where the set's own ladder is not
 * weighed against it, which may hold more: rung_weighed, or the command gives the split's fit_rung_order_key (beside a
 * balanced run's BATCH as 0), without which the set has its rung_over_word at every context. */
bool batch_set_serves_held(const struct axis_arguments_record *arguments,
			   uint32_t context_most);
/* The rung the ladder gives a command that holds no session (fit_rung_held at one session and enough) and the most
 * it holds, where it is weighed (rung_weighed_over) and that is more than route_sessions, the thin steps' or a BATCH
 * serve's (not a concurrency=balanced rerun's; whether concurrency=balanced takes BATCH over the rung,
 * batch_oracle_over_rung says): the memory at which its settings hold 2 themselves then loses no session to the rung
 * that held more below it. Where the fit left --rows' default second program out, the rung is weighed as over the
 * sessions the settings hold beside that program (0: always), and a rung that holds as many as route_sessions beside
 * it wins too. Weighed rungs (enough above 1: fit_rungs_enough) let a card with more free memory serve no fewer
 * sessions. The first rung that holds one does not: on the static pool a card that just holds the wider chunks may
 * serve one session fewer than a card with less memory on a narrower rung, and concurrency=balanced on the elastic
 * pool takes BATCH's where the narrower rung held more. NULL (sessions 0): it holds no more, or the run's settings
 * are the first rung already and hold enough. The trial releases the plan the fit made (slots_fit); the caller makes
 * it again. */
const char *fit_rung_over(uint32_t route_sessions,
			  const struct program_limits *limits,
			  uint64_t kept_free_bytes, uint32_t *unit_homes,
			  const struct axis_arguments_record *axis_arguments,
			  uint32_t enough, uint32_t *sessions_out);
/* Whether BATCH takes a tie over the rung of these words (NULL: no rung), the ladder's last: they make the prompt steps
 * narrower, to the rows of BATCH's set or below them, or hold their sessions only without --rows' default second
 * program */
bool fit_rung_yields_tie(const char *rung);
/* Whether concurrency=balanced weighs BATCH before the start is refused or the ladder's rung (NULL: none holds a
 * session) runs again: at --session_slots=max where thin steps hold no session (planned), but not over the split's
 * spare word (spared_from: fit_rung_for's) */
bool batch_weighed_unheld(result_status planned, const char *rung,
			  uint32_t spared_from);
/* The knobs of the run's model, by name, whose savings of the cards' memory a serve has not tried yet for the count its
 * command gives, which is refused (planned) without them; NULL: none (model_options.h savings_left). At
 * --session_slots=max none ever is. */
const char *savings_open(result_status planned);
/* Whether a concurrency=multiple serve of more sessions than a BATCH step's (axis_arguments_record.thin_if_refused)
 * runs again with thin steps, which may hold the count: its BATCH set does not (planned) and no rung of the ladder does
 * (rung NULL). Not where the command gives --batch_rows itself: that BATCH is refused. */
bool batch_unheld_thin(const struct axis_arguments_record *arguments,
		       result_status planned, const char *rung);
/* The line of the fit ladder's rerun: the sessions of context_most the command's settings hold (spared_from; 0: none,
 * or not the count asked for; as many as the rung's: only without --rows' default second program), those the rung
 * (fit_rung_for's or fit_rung_over's words) holds, and what it changes */
void fit_rung_report(FILE *stream, const char *rung, uint32_t sessions,
		     uint32_t spared_from, uint32_t context_most);
/* A tie at one session at the wide rows (also a fast front held by BATCH alone), on a map measured for it,
 * with concurrency left to the fit. */
bool batch_one_wide(const struct axis_arguments_record *arguments,
		    uint32_t sessions, const int64_t held[ORACLES]);
/* concurrency=balanced at --session_slots=max where the fit ladder's rung holds rung_sessions, more than thin steps
 * (0: no rung; the owner's rule: the route of the most sessions; a tie the rung's, whose prompt steps are wider, but
 * BATCH's over a rung of fit_rung_yields_tie and, but at a search_end of 0, at the wide rows; with
 * weighs_more, batch_weighs_more's, a BATCH that fills its step, full, over a rung of less than half as many again as
 * that step): the BATCH fit oracle whose rerun serves at least 2 (one for batch_one_wide) and wins (held as
 * batch_oracle_taken's, but one without an answer is not taken),
 * batch_oracle_most's up to search_end (batch_search_end's) with the wide rows first, at 0 the first that holds them;
 * ORACLES: the rung, or nothing where there is none */
uint32_t batch_oracle_over_rung(const struct axis_arguments_record *arguments,
				const int64_t held[ORACLES],
				uint32_t rung_sessions, bool rung_yields_tie,
				uint32_t full, bool weighs_more,
				uint32_t search_end);

#endif
