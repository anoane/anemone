/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_options.h: what the engine and a model share about the model's knobs: the engine's parsed values that a
 * model's refusals read, as one read-only record the cli fills after its scan (the engine knobs a model's rows
 * read), and the model's option table.
 */
#ifndef MODEL_OPTIONS_H
#define MODEL_OPTIONS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "common/option_table.h"
#include "engine/program/numerics.h"
#include "engine/program/program_records.h"
#include "engine/topology/gpu_splits.h"

struct pack_record;

/* --speculative: no draft, the lookup drafter, the device draft or both */
enum speculative_mode {
	SPECULATIVE_OFF,
	SPECULATIVE_LOOKUP,
	SPECULATIVE_DEVICE,
	SPECULATIVE_HYBRID
};

/* On a split of a FITQ 2.0 folder, which matrices beside the routed experts are the folder's: none, every one it has,
 * those it has in fewer bits than the original, or all of these but the shared experts */
enum fitq2_dense_source {
	FITQ2_DENSE_ORIGINAL,
	FITQ2_DENSE_WHOLE,
	FITQ2_DENSE_NARROWER,
	FITQ2_DENSE_NARROWER_UNSHARED
};

struct engine_option_values {
	enum gpu_split_code split; /* --placement */
	enum numerics_code numerics;
	uint32_t pro_emulation;
	enum cmp_order_code cmp_order;
	enum linear_order_code linear_order;
	enum linear_profile_code linear_profile;
	uint32_t wide_rows, pipeline_steps, session_slots, speculative,
		draft_block, draft_positions, draft_sampled_block;
	uint32_t tp_pipeline_overlap;
	bool numerics_was_given, is_generating;
	uint32_t context_tokens, step_rows, full_steps;
	uint32_t row_capacity; /* the most rows of any program it prepares: a step's, a chunk's, the draft's block */
	bool is_serving;
	bool is_capturing; /* capture: generate's path, which reads whole logits */
	uint32_t chunks_in_flight, prefill_fast_plan, prefill_chunk_rows,
		prefill_decode_rows, prefill_first, prefill_order;
	/* --batch_rows and --batch_verifiers: 0 past the given programs */
	uint32_t batch_rows[PROGRAM_BATCH_COSTS],
		batch_verifiers[PROGRAM_BATCH_COSTS];
	/* the prefill plan's values a TP split's plan reads (the cone, its margin and skip, the stable prefix, the
	 * exact plan's tail rows and thin tail) */
	uint32_t prefill_cone, prefill_margin, prefill_cone_skip,
		prefill_prefix_stable, prefill_tail_rows, prefill_thin_tail;
	/* what the serve's cross-owner rules read: --session_slots=max, a --session_directory, the prefix
	 * reuses and the session fork, and --batch_step_us (0 past the given programs) */
	bool session_slots_max, session_directory_given;
	bool session_savings; /* the plan may take its savings of the cards' memory (savings_left) */
	uint32_t prefix_reuse, prefix_reuse_exact, session_fork;
	uint32_t batch_step_us[PROGRAM_BATCH_COSTS];
	/* the engine's number a model's rule compares with: the scheduler's prefix-stable slab phase
	 * (SERVING_STABLE_GRANULE) */
	uint32_t prefix_stable_granule;
};

/* A group of a model's refusals of its own knobs: written to refusals_out (room for capacity rows) from its option
 * state and values, in their order, their count returned (MODEL_GROUP_NO_ROOM for a missing argument, or too little
 * room, which the cli refuses, so that no group's rows are ever dropped); the cli evaluates each group where its rows
 * stood among the engine's, so every refusal is printed as before */
#define MODEL_GROUP_MOST_REFUSALS 24u /* the most rows of one group */
#define MODEL_GROUP_NO_ROOM \
	UINT32_MAX /* a group's count: none written, the command line refused */
typedef uint32_t (*model_refusals)(const struct engine_option_values *values,
				   struct parse_refusal *refusals_out,
				   uint32_t capacity);
/* And a group whose rows write their own messages (struct parse_refusal_written), the same way */
typedef uint32_t (*model_written_refusals)(
	const struct engine_option_values *values,
	struct parse_refusal_written *refusals_out, uint32_t capacity);

/* The axis rows: the cli's axis machinery reads a model's */
enum {
	AXIS_CATEGORY_VALUE,
	AXIS_EXACTNESS_VALUE,
	AXIS_CONCURRENCY_VALUE,
	AXIS_FOCUS_VALUE,
	AXIS_COUNT
};

struct axis_tier {
	const char *name, *error_class, *hold;
};

/* One row of a GPU split's table (gpu_split is the --placement text). */
struct axis_choice {
	const char *value[AXIS_COUNT];
	const char *weight_family, *gpu_split;
	/* Trusted generated argv: one complete --key=value token per newline.
	 * Tokens contain no NUL/newline; spaces in values are preserved. */
	const char *settings, *serve_settings, *generate_settings;
	const char *buckets, *error_class, *evidence, *hold;
	/* Per command, one line per inserting axis value (or the split's
	 * baseline): "axis=value: --key --key", optionally followed by
	 * the inactive-draft note (no device draft on the route). */
	const char *sources, *generate_sources;
	/* Per command, one line per knob a declared cross-axis bound changed
	 * at composition: "new old bounding source verb" (verb: bounded by a
	 * cap, required by a floor). Startup evaluates every bound again on the
	 * final values, explicit ones included (old is the set value). */
	const char *clamps, *generate_clamps;
	/* On serve the row applies where the final --session_slots is at most this count, or max (the fit's count up
	 * to it: BATCH's 32); above it its concurrency=balanced row runs (thin steps for as many sessions as fit). 0:
	 * at any count. */
	unsigned serve_slots_most;
	/* With serve_slots_most: knobs (one --key=value a line) a concurrency=balanced serve's fit of this set takes as
	 * the user's own where the set holds fewer sessions than its floor (cli_run.c batch_auto_after_fit); "": none,
	 * as on a row where another axis value gives one of their keys. */
	const char *batch_fallback;
};

/* One declared cross-axis bound (axes.json cross_axis_bounds). A cap holds
 * each bounded knob at most the bounding knob's value less offset, and never
 * below least, the knob's parser least (one entry per bounded knob); a floor
 * raises each to at least least where the bounding knob holds value and the
 * under knob is not 0. bounded: the keys, space separated. */
struct axis_bound {
	bool floor;
	const char *bound, *value, *under, *bounded;
	unsigned offset, least;
};

/* A GPU split's base (stage 3): its route's knobs over the raw engine defaults, one --key=value per line, and the
 * route's pins equal to a raw default, omitted (the host test pins each and expects no parsed change). */
struct axis_base {
	const char *gpu_split, *route, *settings, *raw_defaults;
};

/* Proposals have no executable settings and cannot participate in resolution. */
struct axis_retained_route {
	const char *name, *weight_family, *proposed_axes;
	const char *knob, *fallback, *constraints, *hold;
};

/* A model's axis profiles (generated/models/<m>/options/<prefix>_axes.inc, from tools/cli/axes.json): its GPU
 * splits' tables and their bases, the cross-axis bounds, the exactness tiers, the retained route proposals, the
 * quality budget text, its default split and its EXL3 weights' split, and the splits with a table */
struct model_axis_profiles {
	const struct axis_choice *choices;
	size_t choice_count;
	const struct axis_base *bases;
	size_t base_count;
	const struct axis_bound *bounds;
	size_t bound_count;
	const struct axis_tier *tiers;
	size_t tier_count;
	const struct axis_retained_route *retained_routes;
	size_t retained_route_count;
	const char *quality_budget_text;
	const char *default_split, *exl3_split, *split_names;
};

/* One row of `help knobs`: a knob's name and its catalogue lines (generated from tools/cli/KNOBS.md) */
struct knob_help {
	const char *name, *detail;
};

/* The places in the engine's usage text where a model's usage pieces stand, each after the engine piece it names,
 * in the text's order: the usage is printed as before (as the refusal groups) */
enum model_usage_place {
	MODEL_USAGE_AFTER_PLACEMENT, /* after --placement */
	MODEL_USAGE_AFTER_PLACEMENT_SECOND, /* right after it: a string literal holds at most 4,095 characters */
	MODEL_USAGE_AFTER_UNRATED_MAP, /* after --exl3_unrated_map */
	MODEL_USAGE_AFTER_UNRATED_MAP_SECOND, /* right after it, for the same reason */
	MODEL_USAGE_AFTER_PARALLEL_LAUNCH, /* after --tp_parallel_launch */
	MODEL_USAGE_AFTER_BATCH_ROWS, /* after --batch_rows */
	MODEL_USAGE_AFTER_PLAN_TIES, /* after --batch_plan_ties */
	MODEL_USAGE_AFTER_LINEAR_ORDER, /* after --linear_order */
	MODEL_USAGE_AFTER_FRONT_TAIL, /* after --prefill_front_tail */
	MODEL_USAGE_AFTER_THIN_TAIL, /* after --prefill_thin_tail */
	MODEL_USAGE_PLACES
};

/* The places of parse_arguments where a model's refusal groups stand among the engine's rows, in parse order
 * (each evaluated there, so every refusal is printed as before) */
enum model_refusal_place {
	MODEL_REFUSALS_CAPTURE,
	MODEL_REFUSALS_STAGING,
	MODEL_REFUSALS_RECIPE,
	MODEL_REFUSALS_TILE,
	MODEL_REFUSALS_TENSOR,
	MODEL_REFUSALS_PREFIX, /* --prefill_prefix_stable's recipe */
	MODEL_REFUSAL_PLACES
};
/* The places of its written groups: a BATCH serve's sessions, the EXL3 reference, and the head offload's and the exact
 * reference's recipes */
enum model_written_place {
	MODEL_WRITTEN_BATCH_SESSIONS,
	MODEL_WRITTEN_EXL3_REFERENCE,
	MODEL_WRITTEN_REFERENCE,
	MODEL_WRITTEN_PLACES
};
#define MODEL_NUMBER_OPTIONS_MOST 160u /* a model's rows of the scan at most */

/* The bounded BATCH scheduling's values, where a model's recipe takes it (scheduling_defaults) */
#define PREFILL_DECODE_DEFAULT_ROWS 1024u
#define PREFILL_DECODE_DEFAULT_SHARE 20u
/* the bounded defaults, names rather than macros: each equals its unbounded fallback, which the conditional keeps */
static const unsigned int prefill_decode_default_rounds = 1u;
static const unsigned int prefill_decode_default_waiters = 0u;
#define MODEL_DEFAULT_AUTO UINT32_MAX /* a default the run left unset */

/* The defaults a model's measured recipes set on the engine's scheduling: in, the run's values (MODEL_DEFAULT_AUTO
 * where unset); out, each unset one written, and whether the tail programs and the bounded BATCH scheduling apply */
struct engine_scheduling {
	uint32_t prefill_tail_rows, prefill_decode_rows, prefill_decode_rounds,
		prefill_decode_waiters, prefill_decode_share;
	bool tail_applies, bounded_batch, front_tables;
	bool cold_wide_map; /* this default also requires the split's wide map */
	uint32_t cold_slots; /* fitted sessions required for the cold prompt defaults, or zero */
};

/* An option word of a split's own beside the axis rows it takes from another split (model_split_support.axis_words) */
struct axis_split_word {
	/* the rows' word it stands in for; NULL: a serve takes it, in place of any word of the rows with its key */
	const char *word;
	const char *focus,
		*concurrency; /* the axis values it goes with; NULL: every one */
	const char *here; /* the split's word; NULL: the table's end */
};

/* A GPU split as a model runs it: its policy there (startup_policy_prepare and _admit) and the defaults the engine
 * takes on it */
struct model_split_support {
	bool admitted; /* admitted at either CMP order (PP5) */
	bool admitted_at_reference; /* admitted at the reference CMP order (the TP splits) */
	bool admits_exact; /* NUMERICS_EXACT is served here */
	bool relaxed_default; /* NUMERICS_RELAXED without --numerics (a split with no exact recipe) */
	enum cmp_order_code
		cmp_order_default; /* without --cmp_order, unless the numerics are exact (then reference) */
	/* a serve's depth with several sessions and the device draft, without BATCH, --pipeline_steps unset; 0: one */
	uint32_t pipeline_steps_several;
	bool draft_rate_when_several; /* the rate objective for BATCH or several sessions, --draft_policy unset */
	/* a concurrency=balanced serve at --session_slots=max takes the first BATCH route that fills a step, or the one
	 * that holds the most sessions, among equals the wide rows' (cli_fit.c batch_oracle_most); false: the first
	 * that holds the thin fit's */
	bool batch_most_sessions;
	/* with it: every session counts, also those above a full step, before the wide rows do */
	bool batch_every_session;
	/* Wide maps take a one-session tie at the wide BATCH rows and fit the automatic fast front. */
	bool (*wide_map)(const struct pack_record *pack);
	/* on another split's axis rows (gpu_splits.h axes_of): this split's own words, up to the one without here;
	 * NULL: none */
	const struct axis_split_word *axis_words;
	/* its words with --prefill_focus_share=1, NULL: it has none (decode_share_several, below) */
	const struct axis_split_word *focus_shares;
	/* and without that, on a serve that runs BATCH; NULL: none */
	const struct axis_split_word *batch_words;
	/* on another split's axis rows too: the class a start prints and the refusal of exactness=exact in this split's
	 * own words, for the rows name the other split and its map's figures; NULL on a split with rows of its own */
	const char *axis_class, *axis_exact_refusal;
	bool engram_step_io_default; /* Engram step I/O by default (measured there), --engram_step_io unset */
	/* --tp_parallel_launch unset: TP_PARALLEL_LAUNCH_FRONT_STEPS (a front step's groups from a launcher a card);
	 * false: 0 */
	bool parallel_launch_front;
	/* a tensor split whose kept prefixes with images are measured: --image_prefix is 1 there unless given */
	bool image_prefixes;
	bool batch_shared_chunks; /* BATCH may combine runs of the same form on the exact plan */
	/* under the reference CMP order a row's bits follow neither its launch's row count nor the rows beside it:
	 * chunks may hold several prompts' rows (--prefill_shared_chunks, 1 there unless given) */
	uint32_t mixed_chunks_default; /* --prefill_mixed_chunks on those pipelines */
	uint32_t decode_share_several; /* with focus_shares: the decode share where none of them applies */
	/* the least context (tokens) at which --session_slots=max weighs the rung its ladder gives (fit_rungs, below)
	 * also where the run's settings hold sessions, and takes it where it holds more than they do and than the
	 * BATCH concurrency=balanced takes next (cli_fit.c rung_weighed, fit_rung_over,
	 * batch_oracle_over_rung); below it, and
	 * with 0 at every context, their route stays, but for settings with rung_over_word (an option and its value, by
	 * an axis or by the command) and without the first rung's words: it takes so much memory that they hold few
	 * sessions where the ladder's rung holds many (NULL: no such word) */
	uint32_t rung_over_context;
	const char *rung_over_word;
	/* the least context (tokens) at which a concurrency=balanced serve at --session_slots=max on the static pool
	 * takes a BATCH that fills its step whatever thin steps hold (cli_fit.c batch_least_over_thin); below it, and
	 * with 0 at every context, the most sessions win */
	uint32_t batch_kept_context;
	/* the most sessions a BATCH serve keeps open here, --batch_rows' or its set's; 0: one step's
	 * (split_batch_sessions_most) */
	uint32_t batch_sessions_most;
	/* the options (name and =, NULL-ended) with which a command sets the plan's memory itself: beside one of them,
	 * or --wide_rows, the most sessions win at every context (cli_fit.c fit_word_given); NULL: --wide_rows alone */
	const char *const *fit_memory_keys;
	/* the most session tokens (sessions x context) this split was measured to serve on its cards; 0: no bound. A
	 * fit at --session_slots=max holds no more, and a count given above it is refused at startup. */
	uint64_t served_tokens_most;
	/* the most sessions it was measured to serve at once, whatever their context; 0: no bound but the tokens' */
	uint32_t served_sessions_most;
	/* the free memory (MiB) the first card in the split's order keeps after the arenas, before the step graphs:
	 * below it a start is refused (0: no floor), the line under which the split's first request was measured to
	 * fault */
	uint32_t card_free_mib_least;
	/* An optional WIDE-only rung above twice the model ladder top. At that width,
     * retain the old FULL ladder and check every card after preparing graphs. */
	uint32_t front_rows, front_sessions, front_free_mib;
	/* On borrowed rows: the fast math option's two values, without and with a separate card; front_upper is the bit
	 * that needs the full width. Then the option for that card and the fast math option; NULL: no such defaults. */
	uint32_t front_fast, front_card_fast, front_upper;
	const char *front_card_key, *front_math_key;
	/* the fit ladder: settings measured to keep the split's outputs (same bits; a rung of fit_rung_order_key's
	 * another TP sum order), in their order, each its words one per line, NULL-ended. Where the run's settings hold
	 * not even one session of the context (or fewer than --session_slots asks for), the first rung whose keys the
	 * command does not give and whose trial plan holds them runs the command again with its words (cli_fit.c
	 * fit_rung_held); NULL: none. */
	const char *const *fit_rungs;
	/* focus=prefill's ladder, its rungs in their order for the first token before decode; NULL: fit_rungs */
	const char *const *prefill_fit_rungs;
	/* a key whose rungs change the TP sum order (TP4_FITQ: "--exl3_expert_rotation="): the exact recipe takes no
	 * such rung, the rerun says fit_rung_order_note, and a command that gives the key a nonzero value keeps thin
	 * steps (no concurrency=balanced BATCH rerun: BATCH is unmeasured with it); NULL: every rung keeps the order */
	const char *fit_rung_order_key;
	/* what such a rung changes and its measured identity, for the rerun line */
	const char *fit_rung_order_note;
	/* a BATCH serve's ladder (concurrency=multiple chosen by the user, its own wide rows): where its settings hold
	 * fewer than 2 sessions with no count given (BATCH steps sessions together), or not the count given, as
	 * fit_rungs (cli_fit.c fit_rung_for); NULL: none */
	const char *const *batch_fit_rungs;
	/* what those rungs cost, for their rerun line; NULL: not measured */
	const char *batch_fit_rung_note;
	/* a word whose setting costs the fit memory and no bits (TP4_FITQ: "--decode_lane=0", the decode lane's queue
	 * and areas; PP5: "--head_screen=0") where the command's words do not give its key and the run's value is
	 * another (an axis set's, a default's). A pipeline split runs again with it where the cards then hold the count
	 * given, or more at --session_slots=max (cli_fit.c fit_spare_for). On a tensor split the ladder takes it alone
	 * first (the command's own settings without that one), then beside each rung, the rung alone where it holds as
	 * many sessions; at --session_slots=max a fit it would raise, and a serve of one session (nothing runs beside
	 * it), run again with it (cli_fit.c fit_rung_for); NULL: none */
	const char *fit_spare_word;
};

/* The most sessions a BATCH serve keeps open on split: its fit's at --session_slots=max, and a given count's bound */
static inline uint32_t
split_batch_sessions_most(const struct model_split_support *split)
{
	return split->batch_sessions_most != 0u ? split->batch_sessions_most :
						  STEP_BATCH_MAXIMUM_SESSIONS;
}

#define FIT_RUNG_WORDS_MOST 4u /* a fit rung's words at most */
#define FIT_RUNG_BYTES \
	256u /* a fit rung's words, newline-separated, and its end */

#define MODEL_LADDER_FINE_MOST \
	3u /* --prefill_ladder_fine's sizes a model gives at most */

/* A model's measured prefill programs, which a serve's start adds to its chunk ladder of wide_rows, a quarter of it,
 * ...: above ladder_top the ladder halves (wide_rows, then ladder_top / 2 and its halves); --prefill_ladder_1024 adds
 * ladder_top's own programs and --prefill_ladder_1536 those of ladder_1536_rows behind wide_rows', and
 * --prefill_ladder_fine those of ladder_fine_rows, in the ladder's order (the tail programs' rows are its
 * descriptor's exact plan) */
struct model_prefill_schedule {
	uint32_t ladder_top, ladder_1536_rows;
	const uint32_t *ladder_fine_rows;
	uint32_t ladder_fine_count; /* at most MODEL_LADDER_FINE_MOST */
	uint32_t fine_wide_rows; /* --prefill_ladder_fine by default from these --wide_rows, without BATCH */
};

/* A model's knobs as the engine reads them (its entry's options part): its rows of the option scan, after the
 * engine's, and what the engine asks of its knobs' values (from its option state and the engine's values) */
struct model_options_operations {
	const struct number_option *options;
	uint32_t option_count;
	const struct model_split_support *
		splits; /* a row per split code (GPU_SPLITS), in the codes' order */
	/* whether its tensor-core MoE takes effect, in the plan and in the descriptor's check alike */
	bool (*tensor_core_moe_selected)(
		const struct engine_option_values *values);
	/* whether the exact cold-boundary plan is its recipe's capability (several sessions: their prompts reserved) */
	bool (*cold_prefix_qualified)(const struct engine_option_values *values);
	/* whether a row of a thin or BATCH step has the same bits beside any others (engine_thin_prefix) */
	bool (*thin_prefix_qualified)(const struct engine_option_values *values);
	/* whether its BATCH recipe is selected, which runs BATCH's sessions as --batch_rows does */
	bool (*batch_selected)(const struct engine_option_values *values);
	/* whether its options ask for images on a tensor-parallel split, whose plan then holds their encoder */
	bool (*tensor_images_selected)(
		const struct engine_option_values *values);
	/* its knob given that serves one session, ahead of the engine's (--prompts reserved or not), or NULL */
	const char *(*one_session_knob)(
		const struct engine_option_values *values);
	/* its startup lines on an admitted split (out) and its refusals there (errors): false when one refuses */
	bool (*startup_status)(const struct engine_option_values *values,
			       FILE *out, FILE *errors);
	/* its line for a serve that starts no decode lane: which of its knobs are without effect there (NULL: none) */
	void (*lane_idle)(FILE *out);
	/* An explicit sharing choice left idle on both fitted queues. */
	void (*pair_idle)(FILE *out);
	/* its measured recipes, which parse_arguments' defaults take where it writes them: the tail programs, the
	 * bounded BATCH scheduling, the wide expert pass, and the BATCH recipe its default costs were measured on */
	bool (*tail_program_applies)(const struct engine_option_values *values);
	bool (*bounded_batch_recipe)(const struct engine_option_values *values);
	bool (*wide_experts_recipe)(const struct engine_option_values *values);
	bool (*measured_batch_recipe)(const struct engine_option_values *values);
	/* its defaults, each written where the cli wrote it: the scheduling's, its own knobs' (from its rows' given
	 * counts, in its table's order) and the BATCH step costs it measured (when the costs were not given) */
	void (*scheduling_defaults)(const struct engine_option_values *values,
				    struct engine_scheduling *scheduling);
	void (*knob_defaults)(const struct engine_option_values *values,
			      const uint32_t *given_counts);
	void (*batch_cost_defaults)(const struct engine_option_values *values,
				    uint32_t batch_step_us[PROGRAM_BATCH_COSTS]);
	/* its pieces of the usage text, one a place (MODEL_USAGE_PLACES; NULL: none there) */
	const char *const *usage_pieces;
	/* its `help knobs` texts: the preface after the engine's lines, and its rows after the engine's */
	const char *knob_help_preface;
	const struct knob_help *knob_help;
	uint32_t knob_help_count;
	/* its axis profiles: the tables the axis flags select from */
	const struct model_axis_profiles *axis_profiles;
	/* run_program's place and plan steps with its device draft (--speculative=2 or 3), named as it states them */
	const char *device_draft_place_step, *device_draft_plan_step;
	/* its refusal groups, one a place (NULL: none there) */
	model_refusals refusal_groups[MODEL_REFUSAL_PLACES];
	/* its measured prefill programs, which a serve's start adds to the chunk ladder */
	const struct model_prefill_schedule *prefill_schedule;
	/* the ranks its tensor-core MoE spans (the map check's kernels), where tensor_core_moe_selected */
	uint32_t tensor_core_moe_ranks;
	/* its knobs' defaults on a split its defaults were not measured on (the engine's then: not TP4_EXL3), from its
	 * rows' given counts */
	void (*unmeasured_split_defaults)(const uint32_t *given_counts);
	/* its written refusal groups, one a place (NULL: none there) */
	model_written_refusals written_groups[MODEL_WRITTEN_PLACES];
	/* the one-session text's tail on serve (" without --prefill_first or --prefill_order", or none), its words of
	 * the program limits, and the expert rotation its map check holds its kernels to */
	const char *(*one_session_unreserved)(void);
	void (*limits_words)(struct program_limits *limits);
	uint32_t (*expert_rotation)(void);
	/* optional (NULL: not so): whether, with the knobs chosen, a thin step leaves the whole logits of its rows that
	 * draw only where one of them has STEP_ROW_WHOLE (front_end_seam.h's row_logits_on_flag) */
	bool (*logits_on_flag)(void);
	/* optional (NULL: none): the PP5 layout its chosen knobs plan on alone, with the knob (*knob_out), or NULL; the
	 * cli runs it in place of an axis layout or none, and refuses another layout the user gave */
	const char *(*layout_needed)(const char **knob_out);
	/* optional (NULL: none): split's layout (a pipeline of a map, over its card_count cards) for the hybrid map in
	 * pack, by its original tail (its first layer in *tail_out): *layout_out that tail's measured layout
	 * (focus_prefill: focus=prefill's where one is measured), its name in *name_out, or NULL on the tail the axis
	 * table's layouts keep on the PRO; false where no layout is measured for the tail. The cli runs it in place of
	 * an axis layout or none, never of the user's. */
	bool (*map_layout)(const struct pack_record *pack,
			   const struct gpu_split *split, bool focus_prefill,
			   uint32_t *tail_out, const char **layout_out,
			   const char **name_out);
	/* optional (NULL: none has): the knobs, by name, that save memory of the cards only for a count of sessions
	 * that a serve's command gives and that fits in no form without them; NULL where the values leave none. The
	 * serve then runs again with session_savings. */
	const char *(*savings_left)(const struct engine_option_values *values);
	/* optional (NULL: none does): on a split of a FITQ 2.0 folder, the first of the layers whose routed experts
	 * keep the original weights, to the last one; the count of layers where none does. The folder's matrices hold
	 * folder_millibits thousandths of a bit a weight: a default may follow them (*is_by_folder). */
	uint32_t (*fitq2_original_from)(uint32_t folder_millibits,
					bool *is_by_folder);
	/* optional (NULL: none are): there too, which matrices beside the routed experts come from the folder */
	enum fitq2_dense_source (*fitq2_dense)(void);
	/* optional (NULL: the original's): there too, whether the n-gram tables are the folder's own */
	bool (*fitq2_tables)(void);
};

#endif
