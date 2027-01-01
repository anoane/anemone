/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tp_session_fit_test: serve's --session_slots=max on the TP splits (TP4_PRO, TP4_EXL3, TP4_A4NX, TP4_FITQ),
 * through the cli's own parse, pack open and tensor_plan_prepare / tensor_plan_fit, host only: no card is opened
 * (CUDA_VISIBLE_DEVICES may be empty).
 * Each card's arena is split into what grows with the sessions and what does not, at N = 1..8 sessions of the
 * no-axis serve's context (1,048,576 tokens), on cards of a stated free memory.
 *
 *     ds41f_tp_session_fit_test --placement=tp4_pro|tp4_exl3|tp4_a4nx|tp4_fitq --card_free_mib=N,N,... <tables>
 *         <pack or map> [--knob=value ...]
 *
 *   - The command is the split's no-axis serve (its all-balanced row: the base, 1M context, --session_slots=max),
 *     with the given knobs (at most FIT_MOST_KNOBS) beside it, for example --tp_attention_owner=1.
 *   - Per card: its free memory and budget (less the backend's reserve and the kept-free memory); the weights and slots
 *     (the arena before its first array); the row arrays; the per-session attention state (rings, checkpoints,
 *     compressors, pools, key tiles: one session's bytes); the row-sized selections; the stage's named areas and its
 *     communication; then the arena at each N and what is left. A line "MAX" gives what tensor_plan_fit resolves;
 *     where not even one session fits (a BATCH serve with no count: fewer than 2), a line "LADDER" the split's fit
 *     ladder's rung serve's rerun takes (or none).
 *   - "MOST": the most sessions with no serving cap (unbounded sessions, U0), from the parts: the arena is linear in
 *     the sessions (checked), so a card holds (budget - fixed) / growth, a BATCH serve at most its split's
 *     (split_batch_sessions_most; its budget also less its step graphs, ds41f_tp_batch_graph_bytes of its rows;
 *     TP4_FITQ's thin ones by ds41f_tp_reserved_bytes). tensor_plan_fit from one more, on the
 *     cards' budgets, must resolve to it. A knob --context_tokens=N gives the fit at that context;
 *     --concurrency=multiple the split's BATCH set's.
 *   - Without arguments, as `make check` runs it: the same on the model's tables (ds41f_test_pack.h) at production's
 *     free memory, where each arena must be its fixed part plus N times its per-session growth, and that growth must
 *     be the ranges that a snapshot takes (ds41f_session_ranges_make) and those left out by name (kept_ranges_of),
 *     which share no byte (session_ranges.h), each pool in --attention_pool_fp4's format; TP4_PRO
 *     also with --tp_attention_owner=1, where each CMP keeps only its attention group's state, TP4_EXL3 also with
 *     --attention_pool_fp4=1 and with --index_keys_fp4=1, TP4_FITQ with --tp_images=1 (the line "images:" serve's
 *     start prints: the sessions that fit with and without them, the encoder's card and what stays free there); a fit
 *     ladder's rung is taken on cards that just hold its rerun, whose most is then its two (rung_case), beside it an
 *     axis set's decode lane dropped where those cards hold the rung without the lane's areas and kept where they
 *     hold them; concurrency=balanced's route at --session_slots=max where only the ladder holds a session, the
 *     rung's or BATCH's (route_cases); and TP4_FITQ's sessions over the cards' free memory, on the elastic and the
 *     static pool, which fall as it grows only where BATCH then fills its step at the wide rows (sweep_cases); a start
 *     that runs again with its rung (TP4_EXL3's and TP4_FITQ's), followed through that rerun: its line, its sessions
 *     and its session folder (rerun_cases); TP4_FITQ2's rerun with BATCH on cards with less room than its first run
 *     found, which narrows a prompt's chunks before a session goes (floor_starts), and its fast and plain
 *     one-session ties on both sides of the map threshold (tie_cases); a count tried after the run's plan
 *     is made, which releases that plan
 *     (plan_released_case); and --rows' second program, which costs no session where the command does not give it
 *     (second_cases); and the sessions with the token embedding in host memory or the pooled layers' keys shared
 *     where a given count does not fit otherwise (saving_case), and which a start without a count never takes
 *     (plain_cases; every other case has neither). PP5 drops its screened head's default, and only the default, where
 *     the cards then hold the sessions (spare_case).
 */
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>

#include "models/deepseek_v41_flash/builder/ds41f_builder.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_share_records.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/library/sampling/sampler_shard_records.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "support/session_ranges.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "engine/cli/cli_state.h"
#include "engine/cli/cli.h"

#define FIT_MOST_SESSIONS 8u /* the arena table's counts */
/* TP4_PRO's served sessions at the contexts its release check measured (RELEASE_NOTES.md's Limits) */
#define FIT_CONTEXT_1M 1048576u
#define FIT_CONTEXT_512K 524288u
#define FIT_CONTEXT_256K 262144u
#define FIT_CONTEXT_128K 131072u
#define FIT_SERVED_1M 1u
#define FIT_SERVED_512K 3u
#define FIT_SERVED_256K 6u
#define FIT_SERVED_128K 6u
/* the uncapped count's bound: above any fit (the rings alone, 4 MiB a layer a session, keep every split below it) */
#define FIT_UNCAPPED_MOST SERVING_SLOTS_MOST
#define TEST_DECODE_LANE 2u /* an axis set's --decode_lane (PP5's default) */
#define FIT_ROOMY_BYTES \
	(1ull << 42u) /* a card that holds every count, to read each arena */
#define FIT_CMP_FREE_MIB \
	64512u /* production's free memory (ds41f_placement_test.c) */
#define FIT_PRO_FREE_MIB 96608u
#define FIT_PP5_CARDS 5u
#define FIT_SPARE_SESSIONS 6u /* PP5's default start */
#define FIT_TRIAL_PARTS 2u
#define FIT_OPTION_BYTES 128u
#define FIT_LINE_BYTES 512u /* a start's printed line */
#define RERUN_RUNS 2u /* a start and its rerun */
#define RERUN_WORDS 3u /* knobs a start gives beside its pool and context */
#define FIT_MOST_KNOBS 16u /* knobs a real-pack run takes beside the serve */
#define FIT_BATCH_ROUNDED_AREAS \
	2u /* a BATCH plan's areas of a session count times a small record: rounds, sampler settings */
#define FIT_FIXED_WORDS \
	5u /* program, command, placement, tables, pack: around the knobs */
#define FIT_REAL_ARGUMENTS \
	5 /* the test, placement, free memory, tables, pack */
#define FIT_WRONG_USAGE 2
#define FIT_DECIMAL_BASE 10
/* the words of a serve around its knobs: program, command, placement (the fixed head), then tables and pack */
enum fit_word { FIT_PROGRAM, FIT_COMMAND, FIT_PLACEMENT, FIT_TABLES };
#define FIT_HEAD_WORDS FIT_TABLES
/* a real-pack run's arguments: the test, placement, free memory, tables, pack, then knobs */
enum fit_argument {
	FIT_ARGUMENT_PLACEMENT = 1,
	FIT_ARGUMENT_FREE,
	FIT_ARGUMENT_TABLES,
	FIT_ARGUMENT_PACK
};
/* the arena of one and of two sessions: their difference is a session's growth */
enum fit_sessions { FIT_ONE_SESSION = 1, FIT_TWO_SESSIONS };
/* a card's: every kind of a walk layer's, its checkpoint, and the six areas of kept_ranges_of */
#define FIT_MOST_RANGES ((DS41F_SESSION_KINDS + 1u) * DS41F_WALK_LAYERS + 6u)
#define FIT_MIB(bytes) ((double)(bytes) / (double)BYTES_PER_MIB)

static uint64_t free_bytes_of_card[BACKEND_MAXIMUM_CARDS];
static const struct axis_arguments_record *
	served_arguments; /* the serve's words: its fit ladder skips a rung whose keys they give */

/* What the TP plan keeps out of a card's free memory besides the kept-free memory (ds41f_tp_reserved_bytes): the
 * backend's reserve, a TP4_EXL3 BATCH serve's step graphs, TP4_FITQ's thin ones (images on TP4_FITQ: the same), with
 * --rows' second program's where the command gives it */
static uint64_t fit_reserved_bytes(void)
{
	const bool batch = batch_rows[0] != 0;
	return ds41f_tp_reserved_bytes(
		BACKEND_CUDA_MEMORY_RESERVED_BYTES,
		batch && ds41f_original_batch == 0 ?
			ds41f_tp_batch_graph_bytes(effective_row_capacity(),
						   prefill_tail_rows) :
			0u,
		!batch && step_graphs != 0 &&
				(session_pool != 0 ||
				 gpu_splits[execution_placement].map_format ==
					 WEIGHT_FORMAT_EXL3_FITQ) ?
			ds41f_tp_thin_graph_bytes(
				effective_row_capacity(),
				options_limits().context_token_limit,
				second_rows_given) :
			0u,
		DS41F_TP_STATIC_GRAPH_FLOOR_BYTES, session_pool != 0);
}
static bool pro_last;

static void cards_describe(const uint64_t *free_bytes)
{
	for (uint32_t card = 0; card < card_count; card++)
		descriptions[card] = (struct card_description_record){
			.arithmetic_class =
				pro_last && card + 1u == card_count ?
					ARITHMETIC_CLASS_SM_120_NATIVE :
					ARITHMETIC_CLASS_SM_80,
			.memory_total_bytes = FIT_ROOMY_BYTES,
			.memory_free_bytes = free_bytes[card],
			.memory_reserved_bytes =
				BACKEND_CUDA_MEMORY_RESERVED_BYTES
		};
}

static void plan_release(void)
{
	model_tensor()->destroy(tensor_model);
	tensor_model = NULL;
	plan = NULL;
}

/* One card's arena by kind at the plan's session count (one session's attention state). */
struct card_parts {
	uint64_t arena, weights_and_slots, arrays, session_state, selections,
		named, communication, largest_named;
	const char *largest_name;
	bool pools_match; /* each source's pool in --attention_pool_fp4's format, an entry a key */
};

static struct card_parts card_parts_of(uint32_t card)
{
	const struct ds41f_tp2_model *const split_model =
		(const void *)tensor_model;
	const struct ds41f_card *const planned =
		&split_model->views[card]->cards[card];
	const struct ds41f_tp2_stage_plan *const stage =
		split_model->stages[card];
	const struct ds41f_plan *const view = split_model->views[card];
	struct card_parts parts = { .arena = planned->arena_byte_count,
				    .weights_and_slots = UINT64_MAX,
				    .pools_match = true,
				    .communication =
					    stage->communication_byte_count };
	for (uint32_t array = 0; array < DS41F_ARRAY_COUNT; array++)
		if (planned->array_offset[array] != PROGRAM_NOWHERE &&
		    planned->array_offset[array] < parts.weights_and_slots)
			parts.weights_and_slots = planned->array_offset[array];
	uint64_t state_first = UINT64_MAX;
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
		const uint64_t offsets[] = { planned->selection_offset[layer],
					     planned->ring_offset[layer],
					     planned->checkpoint_offset[layer],
					     planned->compressor_offset[layer],
					     planned->pool_offset[layer],
					     planned->key_tiles_offset[layer] };
		for (size_t kind = 0;
		     kind < sizeof(offsets) / sizeof(offsets[0]); kind++)
			state_first = offsets[kind] < state_first ?
					      offsets[kind] :
					      state_first;
		parts.selections +=
			planned->selection_offset[layer] != PROGRAM_NOWHERE ?
				(uint64_t)view->limits.row_capacity *
					DS41F_SELECTION_ROW_BYTES :
				0u;
		parts.pools_match =
			parts.pools_match &&
			view->key_session_bytes[layer] ==
				(uint64_t)ds41f_key_entries_held(
					(uint32_t)(view->pool_session_bytes
							   [layer] /
						   DS41F_POOL_ENTRY_BYTES(
							   ds41f_attention_pool_fp4)),
					ds41f_key_share_of(planned, layer)) *
					DS41F_KEY_ENTRY_BYTES(
						ds41f_index_keys_fp4);
		parts.session_state +=
			(planned->ring_offset[layer] != PROGRAM_NOWHERE ?
				 DS41F_RING_SESSION_BYTES :
				 0u) +
			(planned->checkpoint_offset[layer] != PROGRAM_NOWHERE ?
				 DS41F_CHECKPOINT_SESSION_BYTES :
				 0u) +
			(planned->compressor_offset[layer] != PROGRAM_NOWHERE ?
				 DS41F_COMPRESSOR_SESSION_BYTES :
				 0u) +
			(planned->pool_offset[layer] != PROGRAM_NOWHERE ?
				 view->pool_session_bytes[layer] :
				 0u) +
			(planned->key_tiles_offset[layer] != PROGRAM_NOWHERE ?
				 view->key_session_bytes[layer] :
				 0u);
	}
	if (parts.weights_and_slots == UINT64_MAX)
		parts.weights_and_slots = 0;
	parts.arrays = state_first != UINT64_MAX &&
				       state_first > parts.weights_and_slots ?
			       state_first - parts.weights_and_slots :
			       0u;
	const struct {
		const char *name;
		struct linear_range range;
	} named[] = {
		{ "compact", stage->compact },
		{ "exact_hidden", stage->exact_hidden },
		{ "exact_sums", stage->exact_sums },
		{ "dense_input", stage->dense_input },
		{ "exl3_tc_workspace", stage->exl3_tc_workspace },
		{ "exl3_tcp_workspace", stage->exl3_tcp_workspace },
		{ "fitq2_workspace", stage->fitq2_workspace },
		{ "fitq2_scratch", stage->fitq2_scratch },
		{ "trunk_mma_partials", stage->trunk_mma_partials },
		{ "router_partials", stage->router_partials },
		{ "batch_results", stage->batch_results },
		{ "batch_logits", stage->batch_logits },
		{ "batch_rounds", stage->batch_rounds },
		{ "batch_drafts", stage->batch_drafts },
		{ "batch_rows", stage->batch_rows },
		{ "draft_area", stage->draft_area },
		{ "sampler_exchange", stage->sampler_exchange },
	};
	parts.largest_name = "-";
	for (size_t index = 0; index < sizeof(named) / sizeof(named[0]);
	     index++) {
		parts.named += named[index].range.byte_count;
		if (named[index].range.byte_count > parts.largest_named) {
			parts.largest_named = named[index].range.byte_count;
			parts.largest_name = named[index].name;
		}
	}
	return parts;
}

/* What a card holds a session at the plan's session count: the ranges that a snapshot takes, then those it leaves
 * out: the checkpoints' windows (a prefix kept in the slot), the slot's step words and the sampler's settings (written
 * anew by each step), a request's image rows and their record (every request sends its own images again,
 * step_images.h; a save takes a slot with no command in it, engine_session), a BATCH plan's round table and the draft
 * areas of its verifiers (within a step). The last one, where has_drafts, has a slot for every session but one. */
struct kept_ranges {
	struct session_range ranges[FIT_MOST_RANGES];
	uint32_t count;
	bool has_drafts;
};
static struct kept_ranges kept_of_card[BACKEND_MAXIMUM_CARDS];

static void kept_range_add(struct kept_ranges *kept, uint32_t card,
			   uint64_t offset, uint64_t session_bytes)
{
	if (offset != PROGRAM_NOWHERE && session_bytes != 0)
		kept->ranges[kept->count++] =
			(struct session_range){ .offset = offset,
						.session_stride = session_bytes,
						.unit_count = session_bytes,
						.unit_bytes = 1u,
						.card = card,
						.identity = UINT32_MAX };
}

static void kept_ranges_of(uint32_t card, struct kept_ranges *kept)
{
	const struct ds41f_tp2_model *const split_model =
		(const void *)tensor_model;
	const struct ds41f_plan *const view = split_model->views[card];
	const struct ds41f_card *const planned = &view->cards[card];
	const struct ds41f_tp2_stage_plan *const stage =
		split_model->stages[card];
	const uint32_t sessions = view->limits.session_capacity;
	static struct session_range saved[DS41F_MOST_SESSION_RANGES];
	const uint32_t saved_count = ds41f_session_ranges_make(view, saved);
	*kept = (struct kept_ranges){ .count = 0 };
	for (uint32_t index = 0; index < saved_count; index++)
		if (saved[index].card == card)
			kept->ranges[kept->count++] = saved[index];
	for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++)
		kept_range_add(kept, card, planned->checkpoint_offset[layer],
			       DS41F_CHECKPOINT_SESSION_BYTES);
	kept_range_add(kept, card, planned->array_offset[DS41F_ARRAY_SESSIONS],
		       STEP_SESSION_BYTES);
	if (stage->sampler_settings.byte_count != 0)
		kept_range_add(kept, card,
			       stage->sampler_settings.byte_offset +
				       SAMPLER_SETTINGS_SLOTS_OFFSET,
			       SAMPLER_SETTINGS_SLOT_BYTES);
	const struct ds41f_model_vision *const vision = &stage->model->vision;
	if (vision->enabled) {
		kept_range_add(kept, card,
			       vision->session_embeddings.byte_offset,
			       vision->session_embedding_stride);
		kept_range_add(kept, card, vision->session_metadata.byte_offset,
			       vision->session_metadata.byte_count / sessions);
	}
	kept_range_add(kept, card, stage->batch_rounds.byte_offset,
		       stage->batch_rounds.byte_count / sessions);
	kept->has_drafts = stage->batch_drafts.byte_count != 0;
	if (kept->has_drafts)
		kept_range_add(kept, card, stage->batch_drafts.byte_offset,
			       stage->batch_drafts.byte_count /
				       (sessions - 1u));
}

/* A card's arena at one session and at the most, against its ranges at the most (kept_of_card, left by parts_at). */
static bool kept_ranges_hold(const char *label, uint32_t card,
			     uint64_t one_arena, uint64_t most_arena)
{
	const struct kept_ranges *const kept = &kept_of_card[card];
	const struct test_session_arenas arenas = {
		{ FIT_ONE_SESSION, FIT_MOST_SESSIONS },
		{ one_arena, most_arena },
		DS41F_ARRAY_ALIGNMENT_BYTES
	};
	char title[FIT_LINE_BYTES];
	(void)snprintf(title, sizeof(title), "%s, card %" PRIu32, label, card);
	const bool listed = test_session_growth_is_listed(title, kept->ranges,
							  kept->count, &arenas);
	/* the check's own: without the first, a layer's window ring, the growth is not listed */
	const bool misses =
		kept->count == 0 ||
		kept->ranges[0].session_stride < DS41F_ARRAY_ALIGNMENT_BYTES ||
		!test_session_growth_is_listed(NULL, kept->ranges + 1,
					       kept->count - 1u, &arenas);
	if (!misses)
		(void)printf("%s: a range left out is not missed\n", title);
	return test_session_ranges_are_apart(
		       title, kept->ranges,
		       kept->count - (kept->has_drafts ? 1u : 0u), &arenas) &&
	       listed && misses;
}

/* The plan at a session count on roomy cards; each card's parts, or false where the plan is not made. */
static bool parts_at(uint32_t sessions, uint32_t *card_of_unit,
		     struct card_parts *parts)
{
	uint64_t roomy[BACKEND_MAXIMUM_CARDS];
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
		roomy[card] = FIT_ROOMY_BYTES;
	cards_describe(roomy);
	struct program_limits limits = options_limits();
	limits.session_capacity = sessions;
	const bool made =
		tensor_plan_prepare(&limits,
				    (uint64_t)card_memory_kept_free_mib *
					    BYTES_PER_MIB,
				    card_of_unit) == STATUS_OK;
	for (uint32_t card = 0; made && card < card_count; card++) {
		parts[card] = card_parts_of(card);
		kept_ranges_of(card, &kept_of_card[card]);
	}
	plan_release();
	return made;
}

/* The split's no-axis serve, parsed and opened as the cli does; its pack and its reader are the cli's: a plan reads
 * a FITQ map's scales to know which layers keep one row of them a card (--fitq_layer_input_scales). */
static bool serve_open(const char *placement, const char *tables,
		       const char *pack_path, uint32_t knob_count,
		       char *const *knobs)
{
	static char words[FIT_TABLES + 1][FIT_OPTION_BYTES];
	(void)snprintf(words[FIT_PROGRAM], sizeof(words[FIT_PROGRAM]),
		       "anemone");
	(void)snprintf(words[FIT_COMMAND], sizeof(words[FIT_COMMAND]), "serve");
	(void)snprintf(words[FIT_PLACEMENT], sizeof(words[FIT_PLACEMENT]), "%s",
		       placement);
	(void)snprintf(words[FIT_TABLES], sizeof(words[FIT_TABLES]), "%s",
		       tables);
	static char pack_word[PATH_MAX];
	(void)snprintf(pack_word, sizeof(pack_word), "%s", pack_path);
	if (knob_count > FIT_MOST_KNOBS)
		return false;
	/* static: the expansion's explicit words (the fit ladder's) point into it after the return */
	static char *arguments[FIT_FIXED_WORDS + FIT_MOST_KNOBS];
	for (uint32_t word = FIT_PROGRAM; word < FIT_HEAD_WORDS; word++)
		arguments[word] = words[word];
	uint32_t count = FIT_HEAD_WORDS;
	for (uint32_t knob = 0; knob < knob_count; knob++)
		arguments[count++] = knobs[knob];
	arguments[count++] = words[FIT_TABLES];
	arguments[count++] = pack_word;
	static struct axis_arguments_record expanded;
	served_arguments = &expanded;
	if (!axis_expand((int)count, arguments, &expanded) ||
	    !parse_arguments(expanded.count, expanded.values))
		return false;
	storage_exl3_read_mode(EXL3_READS_DROPPED);
	storage_operations = pack_storage();
	return storage_operations->reader_open(copy_paths, copy_count,
					       &reader) == STATUS_OK &&
	       pack_open_entry(storage_operations, reader, &pack) == STATUS_OK;
}

static bool fit_report(const char *label, uint32_t split_cards)
{
	card_count = split_cards;
	const uint32_t unit_count = pack_header_of(pack)->unit_count;
	uint32_t *const card_of_unit =
		calloc(unit_count, sizeof(*card_of_unit));
	struct card_parts parts[FIT_MOST_SESSIONS + 1u][BACKEND_MAXIMUM_CARDS];
	bool passed = card_of_unit != NULL;
	for (uint32_t sessions = 1; passed && sessions <= FIT_MOST_SESSIONS;
	     sessions++)
		passed = parts_at(sessions, card_of_unit, parts[sessions]);
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	(void)printf("%s: context %" PRIu32 " tokens, rows %" PRIu32
		     ", draft %" PRIu32 ", pipeline %" PRIu32
		     ", kept free %" PRIu32 " MiB\n",
		     label, context_tokens, effective_row_capacity(),
		     options_limits().draft_positions, pipeline_steps,
		     card_memory_kept_free_mib);
	/* every card's lines once every session count's parts are known (each card's, even where one is not linear) */
	const bool parts_known = passed;
	for (uint32_t card = 0; parts_known && card < card_count; card++) {
		const struct card_parts *const one =
			&parts[FIT_ONE_SESSION][card];
		const uint64_t growth =
			parts[FIT_TWO_SESSIONS][card].arena - one->arena;
		const uint64_t budget =
			free_bytes_of_card[card] > fit_reserved_bytes() + kept ?
				free_bytes_of_card[card] -
					fit_reserved_bytes() - kept :
				0u;
		(void)printf(
			"CARD %" PRIu32
			" free %.0f budget %.0f MiB | weights+slots %.0f arrays %.0f selections %.0f named %.0f"
			" (largest %s %.0f) communication %.0f | per session: grows %.0f, attention state %.0f |"
			" fixed %.0f\n",
			card, FIT_MIB(free_bytes_of_card[card]),
			FIT_MIB(budget), FIT_MIB(one->weights_and_slots),
			FIT_MIB(one->arrays), FIT_MIB(one->selections),
			FIT_MIB(one->named), one->largest_name,
			FIT_MIB(one->largest_named),
			FIT_MIB(one->communication), FIT_MIB(growth),
			FIT_MIB(one->session_state),
			FIT_MIB(one->arena - growth));
		(void)printf("CARD %" PRIu32 " arena MiB by sessions:", card);
		for (uint32_t sessions = 1; sessions <= FIT_MOST_SESSIONS;
		     sessions++) {
			const uint64_t arena = parts[sessions][card].arena;
			(void)printf(" %" PRIu32 ":%.0f(%s%.0f)", sessions,
				     FIT_MIB(arena),
				     arena <= budget ? "+" : "-",
				     FIT_MIB(arena <= budget ? budget - arena :
							       arena - budget));
			/* linear in the sessions, and growing at least by the state the plan names; a BATCH
			 * plan's round table (STEP_ROUND_BYTES a session) and the sampler's settings (a slot a
			 * session) are aligned areas whose size is a session count times a small record, so
			 * within their rounding: at most FIT_BATCH_ROUNDED_AREAS alignments a session */
			const uint64_t linear = one->arena - growth +
						(uint64_t)sessions * growth;
			const uint64_t slack =
				batch_rows[0] != 0 ?
					(uint64_t)sessions *
						FIT_BATCH_ROUNDED_AREAS *
						DS41F_ARRAY_ALIGNMENT_BYTES :
					0u;
			const bool linear_enough = arena + slack >= linear &&
						   arena <= linear + slack &&
						   growth >=
							   one->session_state &&
						   one->pools_match;
			if (!linear_enough)
				(void)printf("CARD %" PRIu32 " at %" PRIu32
					     " sessions: arena %" PRIu64
					     " bytes, linear %" PRIu64
					     ", growth %" PRIu64
					     ", state %" PRIu64
					     ": not linear\n",
					     card, sessions, arena, linear,
					     growth, one->session_state);
			passed = passed && linear_enough;
		}
		(void)putchar('\n');
		passed = kept_ranges_hold(
				 label, card, one->arena,
				 parts[FIT_MOST_SESSIONS][card].arena) &&
			 passed;
	}
	cards_describe(free_bytes_of_card);
	struct program_limits limits = options_limits();
	limits.session_capacity = FIT_MOST_SESSIONS;
	session_slots_max = true;
	/* --tp_images=1: the sessions without them, tried before the plan as serve's start does */
	const struct slot_fit fit = { NULL, kept, card_of_unit, false };
	const struct images_fit images =
		card_of_unit != NULL ? images_fit_tried(&fit, &limits) :
				       (struct images_fit){ 0 };
	/* the plan's own fit, whatever the parts said (its line then says what serve resolves) */
	const result_status fitted = card_of_unit != NULL ?
					     tensor_plan_fit(&limits, kept,
							     card_of_unit,
							     UINT32_MAX) :
					     STATUS_INVALID_ARGUMENT;
	const uint32_t fitted_sessions =
		fitted == STATUS_OK ? limits.session_capacity : 0u;
	images_fit_report(&images, &limits, fitted_sessions);
	if (images.selected != (ds41f_tp_images != 0) ||
	    (images.selected && (images.sessions_without < fitted_sessions ||
				 images.sessions_without == 0u ||
				 images.card >= DS41F_TP4_RANKS))) {
		(void)printf("IMAGES %s: %" PRIu32 " with, %" PRIu32
			     " without, card %" PRIu32 "\n",
			     label, fitted_sessions, images.sessions_without,
			     images.card);
		passed = false;
	}
	plan_release();
	(void)printf("MAX %s: %s, max -> %" PRIu32 "\n", label,
		     status_text(fitted),
		     fitted == STATUS_OK ? limits.session_capacity : 0u);
	/* not even one session (a BATCH serve: fewer than 2): the rung of the split's fit ladder serve's rerun takes
	 * (cli_fit.c fit_rung_for) */
	uint32_t rung_sessions = 0, spared_from = 0;
	static const int64_t no_oracles[ORACLES] = { -1, -1, -1, -1 };
	const char *const rung = fit_rung_for(
		fitted, fitted == STATUS_OK ? limits.session_capacity : 0u,
		&limits, kept, card_of_unit, served_arguments,
		fit_rungs_enough(served_arguments, &limits, no_oracles),
		&rung_sessions, &spared_from);
	if (fitted == STATUS_OUT_OF_MEMORY || rung != NULL) {
		(void)printf("LADDER %s:", label);
		for (const char *word = rung != NULL ? rung : "none";
		     *word != '\0'; word++)
			(void)putchar(*word == '\n' ? ' ' : *word);
		(void)putchar('\n');
	}
	uint64_t most = FIT_UNCAPPED_MOST;
	for (uint32_t card = 0; passed && card < card_count; card++) {
		const struct card_parts *const one =
			&parts[FIT_ONE_SESSION][card];
		const uint64_t growth =
			parts[FIT_TWO_SESSIONS][card].arena - one->arena;
		const uint64_t fixed = one->arena - growth;
		const uint64_t budget =
			free_bytes_of_card[card] > fit_reserved_bytes() + kept ?
				free_bytes_of_card[card] -
					fit_reserved_bytes() - kept :
				0u;
		const uint64_t holds = budget <= fixed ? 0u :
				       growth == 0 ? FIT_UNCAPPED_MOST :
						     (budget - fixed) / growth;
		most = holds < most ? holds : most;
	}
	/* a BATCH serve holds at most its split's sessions (slots_most) */
	const uint32_t batch_most = split_batch_sessions_most(
		&model_options()->splits[execution_placement]);
	if (batch_serving() && most > batch_most)
		most = batch_most;
	limits = options_limits();
	limits.session_capacity = (uint32_t)most + 1u;
	const result_status uncapped =
		passed && most != 0 && most < FIT_UNCAPPED_MOST ?
			tensor_plan_fit(&limits, kept, card_of_unit,
					UINT32_MAX) :
			STATUS_INVALID_ARGUMENT;
	plan_release();
	(void)printf(
		"MOST %s: %" PRIu64 " sessions of %" PRIu32
		" tokens with no serving cap (the parts); the plan from %" PRIu64
		": %s, -> %" PRIu32 "\n",
		label, most, context_tokens, most + 1u, status_text(uncapped),
		uncapped == STATUS_OK ? limits.session_capacity : 0u);
	passed = passed && uncapped == STATUS_OK &&
		 limits.session_capacity == most;
	/* what serve's fit holds besides: the sessions of the context the split serves (UINT32_MAX: no bound) */
	const uint32_t served = tensor_served_sessions(&limits);
	(void)printf("SERVED %s: %" PRIu32 " sessions of %" PRIu32
		     " tokens; serve's max -> %" PRIu64 "\n",
		     label, served, context_tokens,
		     most < served ? most : (uint64_t)served);
	/* TP4_PRO's bound at the contexts the release measured: the token bound, at most its sessions */
	static const struct {
		uint32_t context, sessions;
	} measured[] = { { FIT_CONTEXT_1M, FIT_SERVED_1M },
			 { FIT_CONTEXT_512K, FIT_SERVED_512K },
			 { FIT_CONTEXT_256K, FIT_SERVED_256K },
			 { FIT_CONTEXT_128K, FIT_SERVED_128K } };
	for (size_t index = 0;
	     pro_last && index < sizeof(measured) / sizeof(measured[0]);
	     index++) {
		struct program_limits at = limits;
		at.context_token_limit = measured[index].context;
		const uint32_t sessions = tensor_served_sessions(&at);
		(void)printf("SERVED %s at %" PRIu32 " tokens: %" PRIu32
			     " sessions (measured: %" PRIu32 ")\n",
			     label, measured[index].context, sessions,
			     measured[index].sessions);
		passed = passed && sessions == measured[index].sessions;
	}
	free(card_of_unit);
	(void)fflush(stdout);
	return passed;
}

static bool free_memory_parse(const char *text)
{
	uint32_t count = 0;
	for (const char *cursor = text; count < BACKEND_MAXIMUM_CARDS;) {
		char *end = NULL;
		const unsigned long mib =
			strtoul(cursor, &end, FIT_DECIMAL_BASE);
		if (end == cursor || mib == 0)
			return false;
		free_bytes_of_card[count++] = (uint64_t)mib * BYTES_PER_MIB;
		if (*end == '\0')
			return count == card_count;
		if (*end != ',')
			return false;
		cursor = end + 1;
	}
	return false;
}

/* A split's serve on the model's tables at production's free memory, parsed and opened as the cli does; knobs (NULL
 * ends them) beside the serve. One call a process: the cli's state is the process's. */
static bool tables_open_change(const char *placement, const char *const *knobs,
			       uint32_t split_cards, bool pro,
			       struct ds41f_test_model_v41_change change)
{
	static char words[FIT_FIXED_WORDS + FIT_MOST_KNOBS][FIT_OPTION_BYTES];
	static char *arguments[FIT_FIXED_WORDS + FIT_MOST_KNOBS];
	static struct axis_arguments_record expanded;
	const char *const head[] = { "anemone", "serve", placement },
			  *const tail[] = { "tables", "weights" };
	int count = 0;
	for (uint32_t word = 0; word < FIT_HEAD_WORDS; word++)
		(void)snprintf(words[count++], FIT_OPTION_BYTES, "%s",
			       head[word]);
	for (; *knobs != NULL && count < (int)(FIT_HEAD_WORDS + FIT_MOST_KNOBS);
	     knobs++)
		(void)snprintf(words[count++], FIT_OPTION_BYTES, "%s", *knobs);
	for (uint32_t word = 0; word < sizeof(tail) / sizeof(tail[0]); word++)
		(void)snprintf(words[count++], FIT_OPTION_BYTES, "%s",
			       tail[word]);
	for (int word = 0; word < count; word++)
		arguments[word] = words[word];
	served_arguments = &expanded;
	pro_last = pro;
	for (uint32_t card = 0; card < split_cards; card++)
		free_bytes_of_card[card] =
			(uint64_t)(pro && card + 1u == split_cards ?
					   FIT_PRO_FREE_MIB :
					   FIT_CMP_FREE_MIB) *
			BYTES_PER_MIB;
	const bool opened =
		axis_expand(count, arguments, &expanded) &&
		parse_arguments(expanded.count, expanded.values) &&
		(ds41f_tp_images != 0 ?
			 ds41f_test_model_v41_tower_pack_open(change, &pack) :
			 ds41f_test_model_v41_draft_pack_open(change, &pack)) ==
			STATUS_OK;
	card_count = split_cards; /* after the parse, which clears it */
	return opened;
}

static bool tables_open(const char *placement, const char *const *knobs,
			uint32_t split_cards, bool pro,
			enum ds41f_test_model_v41_change_kind kind)
{
	return tables_open_change(
		placement, knobs, split_cards, pro,
		(struct ds41f_test_model_v41_change){ .kind = kind });
}

static bool child_passed(pid_t child)
{
	int status = 0;
	return child > 0 && waitpid(child, &status, 0) == child &&
	       WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/* The tables' report, in a child per split (pristine cli state); knob, when not NULL, beside the serve. */
static bool tables_case(const char *placement, const char *knob,
			uint32_t split_cards, bool pro,
			enum ds41f_test_model_v41_change_kind kind)
{
	const char *const knobs[] = { knob, NULL };
	const pid_t child = fork();
	if (child == 0)
		_exit(tables_open(placement, knobs, split_cards, pro, kind) &&
				      fit_report(placement, split_cards) ?
			      0 :
			      1);
	return child_passed(child);
}

/* A rung's trial is the plan its rerun makes: cards that hold two sessions of the serve with the arena's words given,
 * and not a byte more (its arena and its own reserve: the thin step graphs' room follows its rows, below the plain
 * serve's at 2,048), are cards on which the plain serve's fit ladder takes the rung of rung_knobs' words for two
 * (its --wide_rows also narrows the defaults that follow the width, as --prefill_tail_rows). lane nonzero: the plain
 * serve's decode lane as an axis set's (not its words), which the ladder drops beside the rung (fit_spare_word) where
 * the cards hold the rung without the lane's areas, and keeps where they hold it with them. */
static bool rung_case(const char *placement, const char *const *arena_knobs,
		      const char *const *rung_knobs, uint32_t lane,
		      uint32_t split_cards,
		      enum ds41f_test_model_v41_change_kind kind)
{
	uint64_t *const arenas =
		mmap(NULL, BACKEND_MAXIMUM_CARDS * sizeof(*arenas),
		     PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (arenas == MAP_FAILED)
		return false;
	const char *const plain[] = { NULL };
	pid_t child = fork();
	if (child == 0) {
		struct card_parts parts[BACKEND_MAXIMUM_CARDS] = { 0 };
		bool made = tables_open(placement, arena_knobs, split_cards,
					false, kind);
		uint32_t *const homes =
			made ? calloc(pack_header_of(pack)->unit_count,
				      sizeof(*homes)) :
			       NULL;
		made = homes != NULL &&
		       parts_at(FIT_TWO_SESSIONS, homes, parts);
		for (uint32_t card = 0; made && card < card_count; card++)
			arenas[card] = parts[card].arena + fit_reserved_bytes();
		_exit(made ? 0 : 1);
	}
	bool passed = child_passed(child);
	child = fork();
	if (child == 0) {
		bool held =
			tables_open(placement, plain, split_cards, false, kind);
		ds41f_decode_lane = lane;
		const uint64_t kept =
			(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
		for (uint32_t card = 0; card < split_cards; card++)
			free_bytes_of_card[card] = arenas[card] + kept;
		cards_describe(free_bytes_of_card);
		uint32_t *const homes =
			held ? calloc(pack_header_of(pack)->unit_count,
				      sizeof(*homes)) :
			       NULL;
		const struct program_limits limits = options_limits();
		/* at max the trial is the rung's most (cli_fit.c fit_rung_for), here its two */
		uint32_t most = 0;
		const char *const most_rung =
			homes != NULL ?
				fit_rung_held(&limits, kept, homes,
					      served_arguments->explicit_count,
					      served_arguments->explicit_values,
					      NULL, FIT_TWO_SESSIONS, 1u,
					      &most) :
				NULL;
		const bool most_held = most_rung != NULL &&
				       most == FIT_TWO_SESSIONS;
		const char *rung =
			homes != NULL ?
				fit_rung_held(&limits, kept, homes,
					      served_arguments->explicit_count,
					      served_arguments->explicit_values,
					      NULL, FIT_TWO_SESSIONS, 1u,
					      NULL) :
				NULL;
		held = rung != NULL && most_held;
		if (!most_held)
			(void)printf("RUNG %s: most %" PRIu32 ", not %u\n",
				     placement, most,
				     (unsigned)FIT_TWO_SESSIONS);
		(void)printf("RUNG %s: ", placement);
		for (const char *word = held ? rung : "none"; *word != '\0';
		     word++)
			(void)putchar(*word == '\n' ? ' ' : *word);
		(void)putchar('\n');
		(void)fflush(stdout);
		for (; held && *rung_knobs != NULL; rung_knobs++) {
			const size_t bytes = strlen(*rung_knobs);
			held = strncmp(rung, *rung_knobs, bytes) == 0 &&
			       (rung[bytes] == '\n' || rung[bytes] == '\0');
			rung += held && rung[bytes] == '\n' ? bytes + 1u :
							      bytes;
		}
		_exit(held && *rung == '\0' ? 0 : 1);
	}
	passed = child_passed(child) && passed;
	(void)munmap(arenas, BACKEND_MAXIMUM_CARDS * sizeof(*arenas));
	return passed;
}

/* The least budget of the last card with which cards hold limits' sessions, the others roomy, to a MiB. */
static uint64_t pro_budget_least(const struct session_fit_cards *trial,
				 const struct program_limits *limits,
				 uint64_t *budget)
{
	uint64_t refused = 0, fits = FIT_ROOMY_BYTES;
	while (fits - refused > BYTES_PER_MIB) {
		*budget = refused + (fits - refused) / FIT_TRIAL_PARTS;
		if (session_fit(trial, limits) == STATUS_OK)
			fits = *budget;
		else
			refused = *budget;
	}
	return fits;
}

/* PP5's serve has the screened head by default, and no count of sessions falls for it: on cards that hold the count
 * only without its copy, an explicit count, and --session_slots=max for one session more, take the spare word
 * (cli_fit.c fit_spare_for); where they hold it with the copy, and where the command gives the option, the settings
 * stay. */
static bool spare_case(const char *given)
{
	const pid_t child = fork();
	if (child != 0)
		return child_passed(child);
	const char *const knobs[] = { given, NULL };
	bool held = tables_open("--placement=pp5", knobs, FIT_PP5_CARDS, true,
				DS41F_TEST_MODEL_V41_CHANGE_NONE) &&
		    ds41f_head_screen == 1u;
	uint32_t *const homes = held ? calloc(pack_header_of(pack)->unit_count,
					      sizeof(*homes)) :
				       NULL;
	/* the axis layout behind its encoder's card: this pack has no encoder */
	const char *const card_layout =
		homes != NULL ? strstr(layout_text, "embedding:") : NULL;
	if (card_layout == NULL) {
		(void)printf("SPARE: no PP5 serve with the screened head\n");
		_exit(1);
	}
	uint64_t budgets[BACKEND_MAXIMUM_CARDS] = { 0 };
	for (uint32_t card = 0; card < card_count; card++)
		budgets[card] = FIT_ROOMY_BYTES;
	cards_describe(budgets);
	uint64_t *const pro_budget = &budgets[card_count - 1u];
	const struct session_fit_cards trial = {
		.model = model_registry_program(
			pack_header_of(pack)->model_name),
		.pack = pack,
		.layout_text = card_layout,
		.budget_bytes_of_card = budgets,
		.card_count = card_count,
		.unit_count = pack_header_of(pack)->unit_count,
		.card_of_unit = homes,
		.plan_grown = plan_grown
	};
	const struct slot_fit fit = { &trial, 0, homes, false };
	struct program_limits limits = options_limits();
	limits.session_capacity = FIT_SPARE_SESSIONS;
	const uint64_t screened = pro_budget_least(&trial, &limits, pro_budget);
	ds41f_head_screen = 0;
	const uint64_t spared = pro_budget_least(&trial, &limits, pro_budget);
	ds41f_head_screen = 1u;
	(void)printf(
		"SPARE: %u sessions need %.1f MiB of the PRO with the screened head, %.1f without\n",
		FIT_SPARE_SESSIONS, FIT_MIB(screened), FIT_MIB(spared));
	static const char *const word = "--head_screen=0";
	const char *const expected = given == NULL ? word : NULL;
	const uint32_t expected_sessions = given == NULL ? FIT_SPARE_SESSIONS :
							   0u;
	uint32_t sessions = 0;
	result_status refusal = STATUS_OK;
	held = spared + BYTES_PER_MIB < screened;
	const bool asks_max[] = { false, true };
	for (size_t ask = 0; ask < sizeof(asks_max) / sizeof(asks_max[0]);
	     ask++) {
		session_slots_max = asks_max[ask];
		*pro_budget = spared;
		const uint32_t fitted = slots_most(&fit, &limits, &refusal);
		const char *const taken = fit_spare_for(
			&fit, fitted, &limits, served_arguments, &sessions);
		held = held && fitted == FIT_SPARE_SESSIONS - 1u &&
		       (taken == NULL) == (expected == NULL) &&
		       (taken == NULL || strcmp(taken, word) == 0) &&
		       sessions == expected_sessions && ds41f_head_screen == 1u;
	}
	/* max with the copy's room: as many sessions either way */
	*pro_budget = screened;
	held = held &&
	       slots_most(&fit, &limits, &refusal) == FIT_SPARE_SESSIONS &&
	       fit_spare_for(&fit, FIT_SPARE_SESSIONS, &limits,
			     served_arguments, &sessions) == NULL &&
	       sessions == 0u;
	free(homes);
	(void)fflush(stdout);
	_exit(held ? 0 : 1);
}

/* concurrency=balanced at --session_slots=max where thin steps hold no session (cli_fit.c batch_oracle_over_rung):
 * the fit ladder's rung against the BATCH fit oracles (answers in enum oracle_kind's order: wide rows, the set's,
 * the fallback knobs at wide rows, at the set's; -1: none), a full step's 8; the route of the most sessions, a tie the
 * rung's (its wider prompt steps: hybrid 512K at --session_slots=2 each, a 50K first token 13.2 s against BATCH's
 * 15.1) but for BATCH at the wide rows, BATCH at least 2. First the cells of 1214's maps whose thin steps hold no
 * session, with the rungs and oracles v0.0.16's route printed (fit matrix of rnd/v016 b0d49231, 21 Dec 2026), then the
 * rule's own cases. */
struct route_case {
	const char *name;
	int64_t held[ORACLES];
	uint32_t rung_sessions;
	bool most_sessions;
	uint32_t taken;
	bool weighs_more; /* cli_fit.c batch_weighs_more: the elastic pool */
	bool is_narrower; /* fit_rung_yields_tie: the rung's rows are BATCH's own */
};
/* the least sessions of a rung taken over BATCH's 8 on the elastic pool (cli_fit.c full_step_outweighs) */
#define ELASTIC_RUNG_LEAST 12u
#define THIN_SHORT_CONTEXT 16384u /* below TP4_FITQ's batch_kept_context */

static bool route_cases(void)
{
	static const struct route_case cases[] = {
		/* static pool, 512K, both maps: the rotation rung 2; BATCH 1 at 2,048 rows, 2 at its own, with its
		 * fallback knobs 2 and 3: the fallback's 3 */
		{ "static 512K",
		  { 1, 2, 2, 3 },
		  2u,
		  true,
		  ORACLE_FALLBACK,
		  false,
		  false },
		/* K3, elastic pool, 1M: the rung 5; BATCH 0 and 5, with its fallback knobs 6 and 8: the fallback's 8 */
		{ "K3 elastic 1M",
		  { 0, 5, 6, 8 },
		  5u,
		  true,
		  ORACLE_FALLBACK,
		  true,
		  false },
		/* hybrid, elastic pool, 1M: the rung 4; BATCH 0 and 4, with its fallback knobs 5 and 8 */
		{ "hybrid elastic 1M",
		  { 0, 4, 5, 8 },
		  4u,
		  true,
		  ORACLE_FALLBACK,
		  true,
		  false },
		/* K3, elastic pool, 512K (the hybrid's set at 2,048 rows: 3): the rung 11, above BATCH's 8 */
		{ "elastic 512K",
		  { 4, 8, 8, 8 },
		  ELASTIC_RUNG_LEAST,
		  true,
		  ORACLES,
		  true,
		  false },
		/* v0.0.18's fit of the elastic pool at 1M (23 Dec 2026): the rung 11 (K3) and 9 (hybrid) one at a time;
		 * BATCH's 8 step together and stay, at the wide rows, the rung's too */
		{ "K3 elastic 1M, the rung 11",
		  { 3, 8, 8, 8 },
		  11u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  true,
		  false },
		{ "hybrid elastic 1M, the rung 9",
		  { 1, 7, 8, 8 },
		  9u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  true,
		  false },
		{ "a tie with a full BATCH, elastic",
		  { 1, 7, 7, 8 },
		  8u,
		  true,
		  ORACLE_FALLBACK,
		  true,
		  false },
		{ "BATCH short of its most, elastic",
		  { 1, 7, 7, 7 },
		  9u,
		  true,
		  ORACLES,
		  true,
		  false },
		/* the same starts with up to 32 sessions open (23 Dec 2026): a BATCH that fills its step over a rung
		 * of less than half as many again as that step, over one of more with more sessions, or as many at the
		 * wide rows */
		{ "K3 elastic 1M, 32 open",
		  { 4, 8, 12, 17 },
		  11u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  true,
		  false },
		{ "hybrid elastic 1M, 32 open",
		  { 2, 7, 10, 16 },
		  9u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  true,
		  false },
		{ "K3 elastic 512K, the rung 17",
		  { 10, 15, 18, 23 },
		  17u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  true,
		  false },
		{ "hybrid elastic 512K, the rung 15",
		  { 8, 13, 17, 22 },
		  15u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  true,
		  false },
		{ "elastic, more than 15",
		  { 11, 15, 18, 23 },
		  15u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  true,
		  false },
		{ "K3 elastic 512K at 1,024 rows, the rung 24",
		  { 15, 15, 23, 23 },
		  24u,
		  true,
		  ORACLES,
		  true,
		  false },
		{ "elastic, a tie at 23",
		  { 15, 15, 23, 23 },
		  23u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  true,
		  false },
		{ "elastic, a tie at the set's rows alone",
		  { 11, 17, 16, 17 },
		  17u,
		  true,
		  ORACLES,
		  true,
		  false },
		{ "elastic, half as many again",
		  { 10, 10, 10, 10 },
		  15u,
		  true,
		  ORACLES,
		  true,
		  false },
		{ "elastic, a split without batch_most_sessions",
		  { 7, 12, -1, -1 },
		  9u,
		  false,
		  ORACLE_SET,
		  true,
		  false },
		/* static, more than 8 open: the most sessions decide */
		{ "static, 13 over 12",
		  { 11, 13, 17, 20 },
		  12u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  false,
		  false },
		{ "static, 20 are a tie",
		  { 11, 13, 17, 20 },
		  20u,
		  true,
		  ORACLES,
		  false,
		  false },
		/* the static pool: a slot holds a context, the most sessions decide */
		{ "static, the rung 9",
		  { 1, 7, 8, 8 },
		  9u,
		  true,
		  ORACLES,
		  false,
		  false },
		/* static pool, 1M, both maps: the rung 1, BATCH 1 at most */
		{ "static 1M", { 0, 1, 1, 1 }, 1u, true, ORACLES, false, false },
		/* no rung holds a session (TP4_EXL3, 512K elastic, --focus=decode, 23 Dec 2026): BATCH from 2 on, else
		 * the refusal */
		{ "no rung",
		  { 0, 8, -1, -1 },
		  0u,
		  false,
		  ORACLE_SET,
		  true,
		  false },
		{ "no rung, BATCH 1",
		  { 0, 1, -1, -1 },
		  0u,
		  false,
		  ORACLES,
		  false,
		  false },
		{ "no rung, no answers",
		  { -1, -1, -1, -1 },
		  0u,
		  false,
		  ORACLES,
		  false,
		  false },
		/* the rule: a tie, the rung's, or BATCH's at the wide rows with the draft as it is (v0.0.18's hybrid
		 * map at 512K with --focus=decode); fewer, the rung's; the earlier of equals; BATCH 2 over a rung
		 * of 1 */
		{ "a tie", { 1, 2, 2, 2 }, 2u, true, ORACLES, false, false },
		{ "a tie at the wide rows",
		  { 2, 2, -1, -1 },
		  2u,
		  true,
		  ORACLE_WIDE,
		  false,
		  false },
		{ "a tie at the wide rows, BATCH short of its most",
		  { 7, 7, 7, 7 },
		  9u,
		  true,
		  ORACLES,
		  true,
		  false },
		{ "a tie, a split without batch_most_sessions",
		  { 2, 2, 2, 2 },
		  2u,
		  false,
		  ORACLES,
		  false,
		  false },
		{ "fewer", { 3, 3, 3, 3 }, 4u, true, ORACLES, false, false },
		{ "the earlier of equals",
		  { 4, 5, 6, 6 },
		  5u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  false,
		  false },
		{ "BATCH 2 over 1",
		  { 0, 0, 2, 2 },
		  1u,
		  true,
		  ORACLE_FALLBACK_WIDE,
		  false,
		  false },
		/* TP4_EXL3, static, whose rung is --wide_rows=1024 (review R8, 23 Dec 2026): a tie BATCH's, at the wide
		 * rows where they hold as many; fewer, the rung's; the elastic pool's 12 is the rung's own count */
		{ "a narrower rung, a tie at both rows",
		  { 2, 2, -1, -1 },
		  2u,
		  true,
		  ORACLE_WIDE,
		  false,
		  true },
		{ "a narrower rung, a tie at its rows",
		  { 1, 2, -1, -1 },
		  2u,
		  true,
		  ORACLE_SET,
		  false,
		  true },
		{ "a narrower rung of more",
		  { 1, 2, -1, -1 },
		  3u,
		  true,
		  ORACLES,
		  false,
		  true },
		{ "a narrower rung of 12, elastic",
		  { 8, 11, -1, -1 },
		  12u,
		  true,
		  ORACLES,
		  true,
		  true },
		/* the set's own oracle gave no answer (its child died), the fallback knobs' did: theirs, never the
		 * set's, whose floor nothing states */
		{ "the set without an answer",
		  { 0, -1, 1, 2 },
		  1u,
		  true,
		  ORACLE_FALLBACK,
		  false,
		  false },
		{ "the set without an answer, no rung",
		  { 0, -1, 1, 2 },
		  0u,
		  true,
		  ORACLE_FALLBACK,
		  true,
		  false },
		{ "the set without an answer, the first",
		  { 1, -1, 3, 4 },
		  2u,
		  false,
		  ORACLE_FALLBACK_WIDE,
		  false,
		  false },
		/* no oracle answered: the rung's */
		{ "no answers",
		  { -1, -1, -1, -1 },
		  2u,
		  true,
		  ORACLES,
		  false,
		  false },
		/* a split without batch_most_sessions: the first that holds more than the rung */
		{ "first holds",
		  { 3, 3, 4, 4 },
		  2u,
		  false,
		  ORACLE_WIDE,
		  false,
		  false },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const uint32_t taken = batch_oracle_over_rung(
			NULL, cases[index].held, cases[index].rung_sessions,
			cases[index].is_narrower, FIT_MOST_SESSIONS,
			cases[index].weighs_more,
			cases[index].most_sessions ? FIT_MOST_SESSIONS : 0u);
		if (taken != cases[index].taken) {
			(void)printf("ROUTE %s: oracle %" PRIu32
				     ", not %" PRIu32 "\n",
				     cases[index].name, taken,
				     cases[index].taken);
			passed = false;
		}
	}
	return passed;
}

/* The oracle of a BATCH rerun over thin steps that hold sessions (cli_fit.c batch_oracle_most): the first that fills a
 * step of 8, the set before its fallback knobs; else the most sessions, among equals the wide rows'. The cells are
 * 1214's by the host fit (23 Dec 2026). */
struct most_case {
	const char *name;
	int64_t held[ORACLES];
	uint32_t floor, taken;
};

static bool most_taken(const struct most_case *cases, size_t count,
		       uint32_t search_end)
{
	bool passed = true;
	for (size_t index = 0; index < count; index++) {
		const uint32_t taken = batch_oracle_most(cases[index].held,
							 cases[index].floor,
							 search_end, false);
		if (taken != cases[index].taken) {
			(void)printf("MOST %s: oracle %" PRIu32 ", not %" PRIu32
				     "\n",
				     cases[index].name, taken,
				     cases[index].taken);
			passed = false;
		}
	}
	return passed;
}

static bool most_cases(void)
{
	static const struct most_case cases[] = {
		/* both maps, 768K: BATCH 2 at 2,048 rows with the fallback knobs, as v0.0.17 had it */
		{ "768K, a tie", { 1, 2, 2, 2 }, 2u, ORACLE_FALLBACK_WIDE },
		/* both maps, 128K: BATCH's 8 with the draft on every card, as v0.0.17 had it */
		{ "128K, a full tie", { 5, 8, 8, 8 }, 4u, ORACLE_SET },
		{ "256K, the most", { 3, 5, 5, 7 }, 2u, ORACLE_FALLBACK },
		{ "the wide rows", { 2, 2, 2, 2 }, 2u, ORACLE_WIDE },
		{ "none", { 0, 1, 1, 1 }, 2u, ORACLES },
		/* K3, up to 32 open: 256K elastic, 128K and 64K static */
		{ "256K elastic, 32 open", { 13, 18, 22, 27 }, 8u, ORACLE_WIDE },
		{ "128K, 32 open", { 7, 9, 11, 13 }, 4u, ORACLE_SET },
		{ "64K, 12 thin sessions", { 11, 14, 17, 20 }, 12u, ORACLE_SET },
		{ "64K, 15 thin sessions",
		  { 11, 14, 17, 20 },
		  15u,
		  ORACLE_FALLBACK_WIDE },
		{ "64K, more than any", { 11, 14, 17, 20 }, 21u, ORACLES },
		{ "no answers", { -1, -1, -1, -1 }, 2u, ORACLE_SET },
	};
	/* batch_every_session (TP4_FITQ2, rotation 4, 27 Dec 2026): the most sessions at every context, among equals
	 * the wide rows'; a card with 200 MiB less keeps 1M's four at the set's rows */
	static const struct most_case every_cases[] = {
		{ "FITQ2 64K", { 32, 32, 21, 25 }, 3u, ORACLE_WIDE },
		{ "FITQ2 128K", { 23, 25, 14, 16 }, 3u, ORACLE_SET },
		{ "FITQ2 256K", { 14, 15, 8, 9 }, 3u, ORACLE_SET },
		{ "FITQ2 512K", { 7, 8, 4, 5 }, 3u, ORACLE_SET },
		{ "FITQ2 768K", { 5, 5, 3, 3 }, 3u, ORACLE_WIDE },
		{ "FITQ2 1M", { 4, 4, 2, 2 }, 3u, ORACLE_WIDE },
		{ "FITQ2 1M, less room", { 3, 4, 2, 2 }, 3u, ORACLE_SET },
	};
	const bool passed = most_taken(cases, sizeof(cases) / sizeof(cases[0]),
				       FIT_MOST_SESSIONS);
	return most_taken(every_cases,
			  sizeof(every_cases) / sizeof(every_cases[0]),
			  UINT32_MAX) &&
	       passed;
}

/* What a concurrency=balanced BATCH must hold to be taken over thin steps that hold sessions (cli_fit.c
 * batch_least_over_thin), with a set of up to 32 sessions, and whether it weighs more than single ones. */
struct thin_case {
	const char *name;
	uint32_t thin, context;
	bool is_elastic, rung_rerun;
	uint32_t least;
};

/* 12 thin sessions on the static pool, the command's own word beside them */
struct thin_word_case {
	const char *word;
	enum gpu_split_code split;
	uint32_t least;
};

static bool thin_words_held(const struct axis_choice *batch)
{
	static const struct thin_word_case cases[] = {
		{ "--engram_step_io=1", GPU_SPLIT_TP4_EXL3, FIT_MOST_SESSIONS },
		{ "--wide_rows=1024", GPU_SPLIT_TP4_EXL3, ELASTIC_RUNG_LEAST },
		{ "--exl3_expert_rotation=0", GPU_SPLIT_TP4_EXL3,
		  ELASTIC_RUNG_LEAST },
		{ "--exl3_tc_moe=1", GPU_SPLIT_TP4_EXL3, ELASTIC_RUNG_LEAST },
		{ "--tp_draft_layers=1", GPU_SPLIT_TP4_EXL3,
		  FIT_MOST_SESSIONS },
		{ "--exl3_expert_rotation=3", GPU_SPLIT_TP4_FITQ,
		  ELASTIC_RUNG_LEAST },
		{ "--exl3_tc_moe=1", GPU_SPLIT_TP4_FITQ, FIT_MOST_SESSIONS },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		char program[] = "anemone", serve[] = "serve",
		     word[FIT_OPTION_BYTES];
		(void)snprintf(word, sizeof(word), "%s", cases[index].word);
		char *values[] = { program, serve, word };
		const struct axis_arguments_record given = {
			.batch_auto = batch,
			.explicit_count =
				(int)(sizeof(values) / sizeof(values[0])),
			.explicit_values = values
		};
		execution_placement = cases[index].split;
		const uint32_t least = batch_least_over_thin(
			&given, DS41F_CONTEXT_MOST, false, ELASTIC_RUNG_LEAST);
		if (least != cases[index].least) {
			(void)printf("THIN beside %s: %" PRIu32 ", not %" PRIu32
				     "\n",
				     word, least, cases[index].least);
			passed = false;
		}
	}
	return passed;
}

static bool thin_cases(void)
{
	static const struct thin_case cases[] = {
		{ "one session", 1u, DS41F_CONTEXT_MOST, false, false,
		  AXIS_BATCH_AUTO_LEAST_SESSIONS },
		{ "a step's", FIT_MOST_SESSIONS, DS41F_CONTEXT_MOST, false,
		  false, FIT_MOST_SESSIONS },
		/* static, from batch_kept_context on: a full step's, whatever thin steps hold */
		{ "static, 12", ELASTIC_RUNG_LEAST, DS41F_CONTEXT_MOST, false,
		  false, FIT_MOST_SESSIONS },
		{ "static, 40", 40u, DS41F_CONTEXT_MOST, false, false,
		  FIT_MOST_SESSIONS },
		/* below it the most sessions */
		{ "static, short, 12", ELASTIC_RUNG_LEAST, THIN_SHORT_CONTEXT,
		  false, false, ELASTIC_RUNG_LEAST },
		/* elastic: a full step's, whatever thin steps hold, but a rung's rerun keeps what a first run took */
		{ "elastic, 30", 30u, THIN_SHORT_CONTEXT, true, false,
		  FIT_MOST_SESSIONS },
		{ "elastic, 5", 5u, THIN_SHORT_CONTEXT, true, false, 5u },
		{ "a rung's rerun, 11", ELASTIC_RUNG_LEAST - 1u,
		  DS41F_CONTEXT_MOST, true, true, FIT_MOST_SESSIONS },
		{ "a rung's rerun, 17", 17u, DS41F_CONTEXT_MOST, true, true,
		  17u },
	};
	static const struct axis_choice
		batch = { .serve_slots_most = STEP_BATCH_MOST_SLOTS },
		eight = { .serve_slots_most = FIT_MOST_SESSIONS },
		few = { .serve_slots_most = AXIS_BATCH_AUTO_LEAST_SESSIONS };
	const struct axis_arguments_record balanced = { .batch_auto = &batch };
	const uint32_t pool = session_pool, placement = execution_placement,
		       draft_layers = ds41f_tp_draft_layers,
		       graphs = step_graphs;
	const bool most = session_slots_max;
	bool passed = batch_full_step(&batch) == FIT_MOST_SESSIONS &&
		      batch_full_step(&eight) == FIT_MOST_SESSIONS &&
		      batch_full_step(&few) == few.serve_slots_most;
	execution_placement = GPU_SPLIT_TP4_FITQ;
	session_slots_max = true;
	step_graphs = 1u;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		session_pool = cases[index].is_elastic ? 1u : 0u;
		const uint32_t least = batch_least_over_thin(
			&balanced, cases[index].context,
			cases[index].rung_rerun, cases[index].thin);
		if (least != cases[index].least) {
			(void)printf("THIN %s: %" PRIu32 ", not %" PRIu32 "\n",
				     cases[index].name, least,
				     cases[index].least);
			passed = false;
		}
	}
	/* on both splits, but beside a word of the split's own that sets the plan's memory */
	session_pool = 0u;
	passed = thin_words_held(&batch) && passed;
	execution_placement = GPU_SPLIT_TP4_FITQ;
	/* a command that keeps no step graphs sets its plan's memory itself: the most sessions */
	step_graphs = 0u;
	passed = passed && batch_least_over_thin(&balanced, DS41F_CONTEXT_MOST,
						 false, ELASTIC_RUNG_LEAST) ==
				   ELASTIC_RUNG_LEAST;
	step_graphs = graphs;
	/* BATCH weighs more on the elastic pool at --session_slots=max, but not with the draft's layers on every card;
	 * a count given is held as it is */
	session_pool = 1u;
	passed = passed && batch_weighs_more();
	ds41f_tp_draft_layers = 1u;
	passed = passed && !batch_weighs_more();
	ds41f_tp_draft_layers = draft_layers;
	session_slots_max = false;
	passed = passed && !batch_weighs_more() &&
		 batch_least_over_thin(&balanced, DS41F_CONTEXT_MOST, false,
				       ELASTIC_RUNG_LEAST) ==
			 ELASTIC_RUNG_LEAST;
	session_slots_max = true;
	session_pool = 0u;
	passed = passed && !batch_weighs_more();
	execution_placement = placement;
	session_pool = pool;
	session_slots_max = most;
	return passed;
}

#define FOCUSED_ENOUGH \
	4u /* cli_fit.c FOCUSED_RUNG_ENOUGH: a focus's first rung, elastic pool */

/* Where the ladder's rung is weighed against thin steps' sessions (cli_fit.c rung_weighed): from 512K on, and at every
 * context where they run the draft's layers tensor-parallel, whose settings hold 1 session of 64K, whether
 * --focus=decode or the command gives the word. */
struct weighed_case {
	uint32_t placement, draft_layers, rotation, context;
	bool is_weighed;
};

static bool weighed_cases(void)
{
	static const struct weighed_case cases[] = {
		{ GPU_SPLIT_TP4_FITQ, 0u, 0u, DS41F_TP_THIN_GRAPH_SHORT_CONTEXT,
		  false },
		{ GPU_SPLIT_TP4_FITQ, 0u, 0u, DS41F_CONTEXT_MOST, true },
		{ GPU_SPLIT_TP4_FITQ, 1u, 0u, DS41F_CONTEXT_WITHOUT_CANDIDATES,
		  true },
		{ GPU_SPLIT_TP4_FITQ, 1u, 0u, DS41F_CONTEXT_MOST, true },
		/* the rung's rotation given: its settings already */
		{ GPU_SPLIT_TP4_FITQ, 1u, DS41F_EXL3_TC_ROTATION_LAYERS,
		  DS41F_CONTEXT_WITHOUT_CANDIDATES, false },
		{ GPU_SPLIT_TP4_EXL3, 1u, 0u, DS41F_CONTEXT_WITHOUT_CANDIDATES,
		  false },
	};
	const uint32_t pool = session_pool, placement = execution_placement,
		       draft_layers = ds41f_tp_draft_layers,
		       rotation = ds41f_exl3_expert_rotation;
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		execution_placement = cases[index].placement;
		ds41f_tp_draft_layers = cases[index].draft_layers;
		ds41f_exl3_expert_rotation = cases[index].rotation;
		if (rung_weighed(cases[index].context) !=
		    cases[index].is_weighed) {
			(void)printf("WEIGHED case %zu\n", index);
			passed = false;
		}
	}
	/* the elastic pool: a focus keeps its first rung from 4 sessions on (--focus=decode's first held 1 of 1M on the
	 * K3 map where the next holds 8), a full BATCH its first rung of one, and beside the draft layers' word the
	 * first rung that holds more than a full step is taken, also where BATCH holds more sessions than that */
	static const struct axis_choice batch = {
		.serve_slots_most = STEP_BATCH_MOST_SLOTS
	};
	ds41f_exl3_expert_rotation = rotation;
	execution_placement = GPU_SPLIT_TP4_FITQ;
	ds41f_tp_draft_layers = 0u;
	const bool most = session_slots_max;
	const struct program_limits limits = { .session_capacity = 1u };
	const int64_t unheld[ORACLES] = { 0 },
		      full[ORACLES] = { [ORACLE_SET] = FIT_MOST_SESSIONS },
		      over_full[ORACLES] = { [ORACLE_SET] =
						     STEP_BATCH_MOST_SLOTS };
	struct axis_arguments_record focused = { 0 };
	session_pool = 1u;
	session_slots_max = true;
	focused.selected[AXIS_FOCUS_VALUE] = "prefill";
	passed = passed &&
		 fit_rungs_enough(&focused, &limits, unheld) == FOCUSED_ENOUGH;
	focused.batch_auto = &batch;
	passed = passed && fit_rungs_enough(&focused, &limits, full) == 1u;
	ds41f_tp_draft_layers = 1u;
	passed = passed &&
		 fit_rungs_enough(&focused, &limits, full) ==
			 FIT_MOST_SESSIONS + 1u &&
		 fit_rungs_enough(&focused, &limits, over_full) ==
			 FIT_MOST_SESSIONS + 1u;
	ds41f_tp_draft_layers = draft_layers;
	session_slots_max = most;
	session_pool = pool;
	execution_placement = placement;
	return passed;
}

/* A count tried after the run's plan is made, as the fit ladder's are: that plan is released first, none is left. The
 * child ends with exit, not _exit: the debug build's leak check then fails it where a plan is lost. */
static bool plan_released_case(void)
{
	const char *const plain[] = { NULL };
	(void)fflush(stdout);
	const pid_t child = fork();
	if (child == 0) {
		bool passed = tables_open("--placement=tp4_fitq", plain,
					  DS41F_TP4_RANKS, false,
					  DS41F_TEST_MODEL_V41_CHANGE_EXL3);
		uint32_t *const homes =
			passed ? calloc(pack_header_of(pack)->unit_count,
					sizeof(*homes)) :
				 NULL;
		struct program_limits limits = options_limits();
		limits.session_capacity = 1u;
		for (uint32_t card = 0; card < card_count; card++)
			free_bytes_of_card[card] = FIT_ROOMY_BYTES;
		cards_describe(free_bytes_of_card);
		const struct slot_fit fit = { NULL, 0, homes, false };
		result_status refusal = STATUS_OK;
		passed = homes != NULL &&
			 tensor_plan_prepare(&limits, 0, homes) == STATUS_OK &&
			 slots_most(&fit, &limits, &refusal) != 0u &&
			 tensor_model == NULL;
		free(homes);
		exit(passed ? EXIT_SUCCESS : EXIT_FAILURE);
	}
	return child_passed(child);
}

/* One count of sessions on the cards described, planned as a start plans it: whether it ends as expected, and where it
 * is held, with the savings of memory it should have taken */
static bool saving_count_passed(uint32_t *homes, uint32_t sessions,
				result_status expected, bool in_host,
				bool key_shares)
{
	struct program_limits limits = options_limits();
	limits.session_capacity = sessions;
	const result_status status =
		tensor_plan_fit(&limits, 0, homes, UINT32_MAX);
	const struct ds41f_tp2_model *const split = (const void *)tensor_model;
	const bool passed =
		status == expected &&
		(status != STATUS_OK ||
		 (split->description.embedding_in_host == in_host &&
		  split->description.index_key_shares == key_shares));
	(void)printf(
		"SAVINGS %s %" PRIu32 " sessions: %s%s%s%s\n",
		session_slots_max ? "max, at most" : "given,", sessions,
		status == STATUS_OK ? "held" : "refused",
		status == STATUS_OK && split->description.embedding_in_host ?
			", embedding in host memory" :
			"",
		status == STATUS_OK && split->description.index_key_shares ?
			", keys shared" :
			"",
		passed ? "" : ", WRONG");
	plan_release();
	return passed;
}

/* --tp_embedding_in_host=2 and --tp_index_key_shares=2 on TP4_EXL3 with the pool's records, on the cards of
 * tables_case: the cards alone hold SAVING_SESSIONS, at --session_slots=max as with a count given. A serve whose given
 * count they refuse has the savings of the knobs that are on left (savings_open), and its second run holds one session
 * more with each, taking none that a count does not need. */
#define SAVING_SESSIONS 5u
static bool saving_case(uint32_t in_host, uint32_t key_shares)
{
	const char *const knobs[] = { "--attention_pool_fp4=1", NULL };
	(void)fflush(stdout);
	const pid_t child = fork();
	if (child == 0) {
		ds41f_tp_embedding_in_host = in_host;
		ds41f_tp_index_key_shares = key_shares;
		bool passed = tables_open("--placement=tp4_exl3", knobs,
					  DS41F_TP4_RANKS, false,
					  DS41F_TEST_MODEL_V41_CHANGE_EXL3);
		uint32_t *const homes =
			passed ? calloc(pack_header_of(pack)->unit_count,
					sizeof(*homes)) :
				 NULL;
		const uint32_t held = SAVING_SESSIONS +
				      (in_host != 0 ? 1u : 0u) +
				      (key_shares != 0 ? 1u : 0u);
		cards_describe(free_bytes_of_card);
		session_slots_max = true;
		passed = homes != NULL &&
			 saving_count_passed(homes, FIT_MOST_SESSIONS,
					     STATUS_OK, false, false);
		struct program_limits limits = options_limits();
		limits.session_capacity = FIT_MOST_SESSIONS;
		passed = passed &&
			 tensor_plan_fit(&limits, 0, homes, UINT32_MAX) ==
				 STATUS_OK &&
			 limits.session_capacity == SAVING_SESSIONS;
		plan_release();
		passed = passed && savings_open(STATUS_OUT_OF_MEMORY) == NULL;
		session_slots_max = false;
		passed = passed &&
			 saving_count_passed(homes, SAVING_SESSIONS, STATUS_OK,
					     false, false) &&
			 saving_count_passed(homes, SAVING_SESSIONS + 1u,
					     STATUS_OUT_OF_MEMORY, false,
					     false) &&
			 savings_open(STATUS_OK) == NULL &&
			 (savings_open(STATUS_OUT_OF_MEMORY) != NULL) ==
				 (held != SAVING_SESSIONS);
		is_serving = false;
		passed = passed && savings_open(STATUS_OUT_OF_MEMORY) == NULL;
		is_serving = session_savings = true;
		passed = passed && savings_open(STATUS_OUT_OF_MEMORY) == NULL &&
			 saving_count_passed(homes, SAVING_SESSIONS, STATUS_OK,
					     false, false) &&
			 saving_count_passed(homes, held, STATUS_OK,
					     in_host != 0, key_shares != 0) &&
			 saving_count_passed(homes, held + 1u,
					     STATUS_OUT_OF_MEMORY, false,
					     false);
		free(homes);
		exit(passed ? EXIT_SUCCESS : EXIT_FAILURE);
	}
	return child_passed(child);
}

/* The sessions of a TP4_FITQ serve at --session_slots=max on a pool over the cards' free memory, every card's
 * the same: in steps of 64 MiB around the two edges where another route opens, and in wider ones between them. Thin
 * steps': the least that holds one session on the ladder's first rung, and the least at the command's own settings. A
 * BATCH serve's, whose ladder is its own: the least that holds one at its settings, and the least for two. */
#define SWEEP_STEP_MIB 64u
#define SWEEP_LEAST_MIB (40u * 1024u) /* below any fit */
#define SWEEP_STEPS ((96u * 1024u - SWEEP_LEAST_MIB) / SWEEP_STEP_MIB)
#define SWEEP_MARGIN 2u /* steps on both sides of an edge */
#define SWEEP_HALVES 2u /* a bisection's */
#define SWEEP_STRIDE 8u /* steps between two points apart from the edges */
enum sweep_part {
	SWEEP_EDGE_FIRST,
	SWEEP_EDGE_LAST,
	SWEEP_ORACLES /* balanced's: enum oracle_kind's from here on */
};
#define SWEEP_SERVE (SWEEP_ORACLES + (uint32_t)ORACLES)
#define SWEEP_PARTS (SWEEP_SERVE + 1u)
struct sweep_case {
	const char *pool;
	const char *context;
	const char *concurrency;
	enum ds41f_test_model_v41_change_kind map;
	const char *focus; /* NULL: none */
};
struct sweep_record {
	uint32_t edges[SWEEP_ORACLES]; /* steps */
	int64_t batch[SWEEP_STEPS][ORACLES]; /* BATCH's most sessions */
};

static void sweep_cards(uint32_t step)
{
	for (uint32_t card = 0; card < card_count; card++)
		free_bytes_of_card[card] =
			(uint64_t)(SWEEP_LEAST_MIB + step * SWEEP_STEP_MIB) *
			BYTES_PER_MIB;
	cards_describe(free_bytes_of_card);
}

static uint32_t sweep_next(uint32_t step, const uint32_t edges[SWEEP_ORACLES])
{
	const uint32_t around = edges[SWEEP_EDGE_LAST] - SWEEP_MARGIN;
	if (step < edges[SWEEP_EDGE_FIRST] + SWEEP_MARGIN || step >= around)
		return step + 1u;
	return step + SWEEP_STRIDE < around ? step + SWEEP_STRIDE : around;
}

/* The least step whose cards hold sessions at the process's settings, by bisection */
static uint32_t sweep_edge(uint32_t *homes, uint64_t kept, uint32_t sessions)
{
	uint32_t refused = SWEEP_MARGIN,
		 holds = SWEEP_STEPS - SWEEP_MARGIN - 1u;
	while (holds - refused > 1u) {
		const uint32_t step =
			refused + (holds - refused) / SWEEP_HALVES;
		struct program_limits limits = options_limits();
		limits.session_capacity = sessions;
		sweep_cards(step);
		if (tensor_plan_prepare(&limits, kept, homes) == STATUS_OK) {
			holds = step;
			plan_release();
		} else {
			refused = step;
		}
	}
	return holds;
}

/* A TP4_FITQ serve's start at --session_slots=max and concurrency=balanced, on cards whose free memory just holds one
 * thin session more than BATCH's 8: the route its sessions take, by run_program's steps (cli_run.c), BATCH taken to
 * hold its 8. On the static pool thin steps go to BATCH from 32K on, but not where the command sets the plan's memory
 * itself; below it they stay. Where thin steps run the draft's layers tensor-parallel, the rung holds more, on either
 * pool, but not over settings that are the rung already. */
enum start_route { START_THIN, START_BATCH, START_RUNG };
struct start_case {
	const char *name, *pool, *context, *focus, *word; /* NULL: none */
	enum start_route route;
};

static bool start_case_passed(const struct start_case *start)
{
	const char *knobs[FIT_MOST_KNOBS + 1u] = {
		start->pool, start->context, "--concurrency=balanced",
		start->focus != NULL ? start->focus : "--focus=balanced",
		start->word
	};
	uint32_t *const homes = tables_open("--placement=tp4_fitq", knobs,
					    DS41F_TP4_RANKS, false,
					    DS41F_TEST_MODEL_V41_CHANGE_EXL3) ?
					calloc(pack_header_of(pack)->unit_count,
					       sizeof(*homes)) :
					NULL;
	if (homes == NULL)
		return false;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	const uint32_t step =
		sweep_edge(homes, kept, STEP_BATCH_MAXIMUM_SESSIONS + 1u);
	sweep_cards(step);
	struct program_limits limits = options_limits();
	if (tensor_plan_fit(&limits, kept, homes,
			    tensor_served_sessions(&limits)) != STATUS_OK) {
		free(homes);
		return false;
	}
	const uint32_t thin = limits.session_capacity;
	const struct axis_choice *const batch = served_arguments->batch_auto;
	const int64_t batch_held[ORACLES] = {
		[ORACLE_WIDE] = batch != NULL ? STEP_BATCH_MAXIMUM_SESSIONS : 0
	};
	uint32_t rung_sessions = 0;
	const char *rung = fit_rung_over(
		thin, &limits, kept, homes, served_arguments,
		fit_rungs_enough(served_arguments, &limits, batch_held),
		&rung_sessions);
	if (rung != NULL && batch != NULL &&
	    batch_oracle_over_rung(served_arguments, batch_held, rung_sessions,
				   fit_rung_yields_tie(rung),
				   batch_full_step(batch), batch_weighs_more(),
				   batch_full_step(batch)) != ORACLES)
		rung = NULL;
	const bool batch_next =
		batch != NULL &&
		batch_least_over_thin(served_arguments,
				      limits.context_token_limit, false,
				      thin) <= STEP_BATCH_MAXIMUM_SESSIONS;
	const enum start_route route = rung != NULL ? START_RUNG :
				       batch_next   ? START_BATCH :
						      START_THIN;
	(void)printf("START %s: %" PRIu32 " MiB, thin steps %" PRIu32
		     ", the rung %" PRIu32 ", route %d\n",
		     start->name, SWEEP_LEAST_MIB + step * SWEEP_STEP_MIB, thin,
		     rung_sessions, (int)route);
	plan_release();
	free(homes);
	/* thin steps that hold no more than BATCH's most would go to BATCH by either rule */
	return route == start->route && thin > STEP_BATCH_MAXIMUM_SESSIONS;
}

static bool start_cases(void)
{
	static const char fixed[] = "--session_pool=static",
			  elastic[] = "--session_pool=elastic";
	static const struct start_case cases[] = {
		{ "default 32K", fixed, "--context_tokens=32768", NULL, NULL,
		  START_BATCH },
		{ "default 28K", fixed, "--context_tokens=28672", NULL, NULL,
		  START_THIN },
		{ "1,024 rows given, 32K", fixed, "--context_tokens=32768",
		  NULL, "--wide_rows=1024", START_THIN },
		{ "a kernel form given, 32K", fixed, "--context_tokens=32768",
		  NULL, "--fitq_prefill_form=0", START_BATCH },
		{ "decode 32K", fixed, "--context_tokens=32768",
		  "--focus=decode", NULL, START_RUNG },
		{ "decode 64K", fixed, "--context_tokens=65536",
		  "--focus=decode", NULL, START_RUNG },
		{ "draft layers given, 32K", fixed, "--context_tokens=32768",
		  NULL, "--tp_draft_layers=1", START_RUNG },
		{ "draft layers given, 64K", fixed, "--context_tokens=65536",
		  NULL, "--tp_draft_layers=1", START_RUNG },
		{ "draft layers given, 64K, elastic", elastic,
		  "--context_tokens=65536", NULL, "--tp_draft_layers=1",
		  START_RUNG },
		{ "decode 16K, elastic", elastic, "--context_tokens=16384",
		  "--focus=decode", NULL, START_RUNG },
		{ "decode 128K, elastic", elastic, "--context_tokens=131072",
		  "--focus=decode", NULL, START_RUNG },
		{ "decode, the rotation given, 64K, elastic", elastic,
		  "--context_tokens=65536", "--focus=decode",
		  "--exl3_expert_rotation=3", START_THIN }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		(void)fflush(stdout);
		const pid_t child = fork();
		if (child == 0) {
			const bool taken = start_case_passed(&cases[index]);
			(void)fflush(stdout);
			_exit(taken ? 0 : 1);
		}
		if (!child_passed(child)) {
			(void)printf("START %s FAILED\n", cases[index].name);
			passed = false;
		}
	}
	return passed;
}

/* What a serve's start resolves to: its sessions (0: refused), the BATCH oracle whose rerun serves them (ORACLES: thin
 * steps), the sessions its own settings hold and the rung it runs again with (NULL: none) */
struct start_end {
	uint32_t sessions, kind, at_settings;
	const char *rung;
};

/* The end of a start on the cards described, by run_program's steps (cli_run.c): its plan's fit, the ladder where it
 * holds none, the ladder over it where it holds some, balanced's BATCH rerun (batch: its oracles'). rung_rerun: the
 * run is a rung's rerun already, whose ladder is not asked again. */
static struct start_end start_end_of(uint32_t *homes, uint64_t kept,
				     const int64_t batch[ORACLES],
				     bool rung_rerun)
{
	const struct axis_arguments_record *const given = served_arguments;
	const bool balanced = given->batch_auto != NULL;
	const uint32_t search_end =
		balanced ? batch_search_end(given->batch_auto) : 0u;
	/* a start of its own: the one before may have left --rows' default second program out */
	if (second_rows_left_out != 0)
		step_rows[1] = second_rows_left_out;
	second_rows_left_out = 0;
	struct program_limits limits = options_limits();
	const result_status planned = tensor_plan_fit(
		&limits, kept, homes, tensor_served_sessions(&limits));
	const uint32_t fitted = limits.session_capacity,
		       enough = fit_rungs_enough(given, &limits, batch);
	uint32_t rung_sessions = 0, spared_from = 0, kind = ORACLES;
	const char *rung = fit_rung_for(planned, fitted, &limits, kept, homes,
					given, enough, &rung_sessions,
					&spared_from);
	const uint32_t full = balanced ? batch_full_step(given->batch_auto) :
					 0u;
	if (balanced && batch_weighed_unheld(planned, rung, spared_from)) {
		kind = batch_oracle_over_rung(given, batch, rung_sessions,
					      fit_rung_yields_tie(rung), full,
					      batch_weighs_more(), search_end);
	} else if (rung == NULL && planned == STATUS_OK) {
		const uint32_t context = limits.context_token_limit;
		rung = rung_rerun ?
			       NULL :
			       fit_rung_over(fitted, &limits, kept, homes,
					     given, enough, &rung_sessions);
		if (rung != NULL && balanced)
			kind = batch_oracle_over_rung(given, batch,
						      rung_sessions,
						      fit_rung_yields_tie(rung),
						      full, batch_weighs_more(),
						      search_end);
		const uint32_t floor =
			balanced && batch_one_wide(given, fitted, batch) ? 1u :
			balanced ? batch_least_over_thin(given, context,
							 rung_rerun, fitted) :
				   0u;
		if (rung == NULL && balanced &&
		    floor <= given->batch_auto->serve_slots_most)
			kind = search_end != 0u ?
				       batch_oracle_most(batch, floor,
							 search_end, false) :
				       batch_oracle_taken(batch, floor);
	}
	plan_release();
	return (struct start_end){ .sessions = kind != ORACLES ?
						       (uint32_t)batch[kind] :
					       rung != NULL ? rung_sessions :
					       planned == STATUS_OK ? fitted :
								      0u,
				   .kind = kind,
				   .at_settings =
					   planned == STATUS_OK ? fitted : 0u,
				   .rung = kind == ORACLES ? rung : NULL };
}

/* A start whose settings hold no session, or one, on cards of the free memory between the two, followed through its
 * rerun: the rung's words before the command's, as fit_rung_rerun puts them. The first run's line and what it
 * announces; the rerun serves so many with thin steps, or BATCH's most where the rung's words leave BATCH room for it
 * and the rung holds fewer than are taken over it, and saves its sessions in the folder of a command that gives the
 * rung's words itself, another than the default rows'. A start no rung holds: BATCH's route, or the refusal. */
struct rerun_case {
	const char *name, *placement, *pool, *context,
		*words[RERUN_WORDS]; /* NULL for none */
	int64_t batch[RERUN_RUNS]
		     [ORACLES]; /* the first run's oracles', the rerun's */
	const char *rung,
		*line; /* the line's sessions: "%" PRIu32; NULL: none runs again */
	uint32_t below; /* the memory's steps under the least that holds a session (sweep_cards) */
	uint32_t least, most; /* the first run's sessions */
	uint32_t kinds[RERUN_RUNS]; /* the first run's route, the rerun's */
};
enum rerun_part { RERUN_FIRST, RERUN_AGAIN, RERUN_BY_HAND, RERUN_PARTS };
struct rerun_record {
	uint32_t step, sessions;
	char rung[FIT_RUNG_BYTES];
	uint64_t folder
		[RERUN_PARTS]; /* the salt of the session folder's name (cli_run.c) */
};

static bool rerun_line_passed(const struct rerun_case *given,
			      const struct start_end *end)
{
	char *line = NULL, expected[FIT_LINE_BYTES], rung[FIT_RUNG_BYTES];
	size_t bytes = 0;
	FILE *const stream = open_memstream(&line, &bytes);
	if (stream == NULL)
		return false;
	fit_rung_report(stream, end->rung, end->sessions, end->at_settings,
			options_limits().context_token_limit);
	const bool closed = fclose(stream) == 0;
	(void)snprintf(rung, sizeof(rung), "%s", given->rung);
	for (char *end_of_word = strchr(rung, '\n'); end_of_word != NULL;
	     end_of_word = strchr(end_of_word, '\n'))
		*end_of_word = ' ';
	(void)snprintf(
		expected, sizeof(expected), "%s%" PRIu32 " with %s%s",
		given->line, end->sessions, rung,
		" (the same outputs of prompts within one chunk; a longer prompt rounds at these rows): the "
		"command runs again with it\n");
	const bool passed = closed && strcmp(line, expected) == 0;
	(void)printf("RERUN %s: %s", given->name, line);
	free(line);
	return passed;
}

/* The rung's words (a line each, split where they stand) after the count words of knobs; the words then */
static size_t rung_words_split(char *rung, const char **knobs, size_t count)
{
	char *save = NULL;
	for (char *word = strtok_r(rung, "\n", &save);
	     word != NULL && count < FIT_MOST_KNOBS;
	     word = strtok_r(NULL, "\n", &save))
		knobs[count++] = word;
	return count;
}

static bool rerun_part_passed(const struct rerun_case *given,
			      enum rerun_part part, struct rerun_record *record)
{
	const char *knobs[FIT_MOST_KNOBS + 1u] = { NULL };
	/* the record's rung stays whole for the parts after this one */
	char rung[FIT_RUNG_BYTES] = "";
	if (part != RERUN_FIRST)
		(void)snprintf(rung, sizeof(rung), "%s", record->rung);
	size_t count =
		part == RERUN_BY_HAND ? 0u : rung_words_split(rung, knobs, 0u);
	knobs[count++] = given->pool;
	knobs[count++] = given->context;
	for (size_t index = 0; index < RERUN_WORDS; index++)
		if (given->words[index] != NULL && count < FIT_MOST_KNOBS)
			knobs[count++] = given->words[index];
	if (part == RERUN_BY_HAND)
		(void)rung_words_split(rung, knobs, count);
	uint32_t *const homes = tables_open(given->placement, knobs,
					    DS41F_TP4_RANKS, false,
					    DS41F_TEST_MODEL_V41_CHANGE_EXL3) ?
					calloc(pack_header_of(pack)->unit_count,
					       sizeof(*homes)) :
					NULL;
	if (homes == NULL)
		return false;
	record->folder[part] = step_forms_salt(model_knobs_salt(0));
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	if (part == RERUN_FIRST)
		record->step = sweep_edge(homes, kept, 1u) - given->below;
	sweep_cards(record->step);
	const bool again = part != RERUN_FIRST;
	const struct start_end end = start_end_of(
		homes, kept, given->batch[again], part == RERUN_AGAIN);
	(void)printf("RERUN %s, part %d: %" PRIu32 " MiB, %" PRIu32
		     " sessions, route %" PRIu32 ", rung %s\n",
		     given->name, (int)part,
		     SWEEP_LEAST_MIB + record->step * SWEEP_STEP_MIB,
		     end.sessions, end.kind,
		     end.rung != NULL ? "taken" : "none");
	bool passed = part == RERUN_BY_HAND || end.kind == given->kinds[again];
	if (part == RERUN_FIRST) {
		passed = passed && end.sessions >= given->least &&
			 end.sessions <= given->most &&
			 (end.rung == NULL) == (given->rung == NULL) &&
			 (end.rung == NULL || rerun_line_passed(given, &end));
		(void)snprintf(record->rung, sizeof(record->rung), "%s",
			       end.rung != NULL ? end.rung : "");
		record->sessions = end.sessions;
	} else if (part == RERUN_AGAIN) {
		passed = passed && end.rung == NULL &&
			 end.sessions == (end.kind == ORACLES ?
						  record->sessions :
						  FIT_MOST_SESSIONS);
	}
	free(homes);
	return passed;
}

static bool rerun_case_passed(const struct rerun_case *given)
{
	struct rerun_record *const record =
		mmap(NULL, sizeof(*record), PROT_READ | PROT_WRITE,
		     MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (record == MAP_FAILED)
		return false;
	bool passed = true;
	for (int part = RERUN_FIRST;
	     passed && part < (given->rung != NULL ? RERUN_PARTS : RERUN_AGAIN);
	     part++) {
		(void)fflush(stdout);
		const pid_t child = fork();
		if (child == 0) {
			const bool taken = rerun_part_passed(
				given, (enum rerun_part)part, record);
			(void)fflush(stdout);
			_exit(taken ? 0 : 1);
		}
		passed = child_passed(child);
	}
	passed = passed &&
		 (given->rung == NULL ||
		  (record->folder[RERUN_AGAIN] ==
			   record->folder[RERUN_BY_HAND] &&
		   record->folder[RERUN_AGAIN] != record->folder[RERUN_FIRST]));
	if (!passed)
		(void)printf("RERUN %s FAILED\n", given->name);
	(void)munmap(record, sizeof(*record));
	return passed;
}

/* A TP4_FITQ serve that asks BATCH at 2,048 rows, on cards that hold just the sessions a BATCH serve needs at least: on
 * the elastic pool the ladder's rung that holds a full step's, on the static pool its own settings. */
static bool few_case_passed(const char *pool, bool is_over)
{
	const char *const knobs[] = { pool, "--context_tokens=32768",
				      "--concurrency=multiple",
				      "--wide_rows=2048", NULL };
	uint32_t *const homes = tables_open("--placement=tp4_fitq", knobs,
					    DS41F_TP4_RANKS, false,
					    DS41F_TEST_MODEL_V41_CHANGE_EXL3) ?
					calloc(pack_header_of(pack)->unit_count,
					       sizeof(*homes)) :
					NULL;
	if (homes == NULL)
		return false;
	static const int64_t no_oracle[ORACLES];
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	const uint32_t step =
		sweep_edge(homes, kept, AXIS_BATCH_AUTO_LEAST_SESSIONS);
	sweep_cards(step);
	const struct start_end end =
		start_end_of(homes, kept, no_oracle, false);
	(void)printf("FEW %s: %" PRIu32 " MiB, %" PRIu32
		     " sessions at the settings, %" PRIu32 " taken, rung %s\n",
		     pool, SWEEP_LEAST_MIB + step * SWEEP_STEP_MIB,
		     end.at_settings, end.sessions,
		     end.rung != NULL ? end.rung : "none");
	free(homes);
	return end.at_settings >= AXIS_BATCH_AUTO_LEAST_SESSIONS &&
	       end.at_settings < STEP_BATCH_MAXIMUM_SESSIONS &&
	       (is_over ? end.rung != NULL &&
				  end.sessions >= STEP_BATCH_MAXIMUM_SESSIONS :
			  end.rung == NULL && end.sessions == end.at_settings);
}

static bool few_cases(void)
{
	static const char *const pools[] = { "--session_pool=static",
					     "--session_pool=elastic" };
	bool passed = true;
	for (uint32_t is_elastic = 0; is_elastic <= 1u; is_elastic++) {
		(void)fflush(stdout);
		const pid_t child = fork();
		if (child == 0) {
			const bool taken = few_case_passed(pools[is_elastic],
							   is_elastic != 0);
			(void)fflush(stdout);
			_exit(taken ? 0 : 1);
		}
		if (!child_passed(child)) {
			(void)printf("FEW %s FAILED\n", pools[is_elastic]);
			passed = false;
		}
	}
	return passed;
}

static bool rerun_cases(void)
{
	static const char fixed
		[] = "--session_pool=static",
	   elastic[] = "--session_pool=elastic",
	   exl3[] = "--placement=tp4_exl3", fitq[] = "--placement=tp4_fitq",
	   rows[] = "--wide_rows=1024",
	   fixed_chunks[] = "--exl3_expert_rotation=0",
	   at_1m[] =
		   "session slots: max: not one session of 1048576 tokens fits the cards at this command's "
		   "settings; the split's fit ladder holds ",
	   at_768k[] =
		   "session slots: max: not one session of 786432 tokens fits the cards at this command's "
		   "settings; the split's fit ladder holds ",
	   at_512k[] =
		   "session slots: max: not one session of 524288 tokens fits the cards at this command's "
		   "settings; the split's fit ladder holds ";
	static const char one_256k[] =
		"session slots: max: 1 session(s) of 262144 tokens at this command's settings; ";
	static const struct rerun_case cases[] = {
		{ "TP4_EXL3, 1M",
		  exl3,
		  fixed,
		  "--context_tokens=1048576",
		  { NULL, NULL },
		  { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } },
		  rows,
		  at_1m,
		  1u,
		  1u,
		  1u,
		  { ORACLES, ORACLES } },
		{ "TP4_EXL3, 512K, elastic",
		  exl3,
		  elastic,
		  "--context_tokens=524288",
		  { NULL, NULL },
		  { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } },
		  rows,
		  at_512k,
		  1u,
		  2u,
		  8u,
		  { ORACLES, ORACLES } },
		/* the rung's rows given: no rung is left, BATCH holds 8, or 1: refused */
		{ "TP4_EXL3, 512K, elastic, no rung",
		  exl3,
		  elastic,
		  "--context_tokens=524288",
		  { rows, NULL },
		  { { 0, 8, -1, -1 }, { 0, 0, 0, 0 } },
		  NULL,
		  NULL,
		  1u,
		  8u,
		  8u,
		  { ORACLE_SET, ORACLES } },
		{ "TP4_EXL3, 1M, no rung",
		  exl3,
		  fixed,
		  "--context_tokens=1048576",
		  { rows, NULL },
		  { { 0, 1, -1, -1 }, { 0, 0, 0, 0 } },
		  NULL,
		  NULL,
		  1u,
		  0u,
		  0u,
		  { ORACLES, ORACLES } },
		/* a rung of one session, BATCH of 3 at the wide rows and 5 at its own: the most, by the split's
		 * batch_most_sessions */
		{ "TP4_EXL3, 1M, BATCH of more at its rows",
		  exl3,
		  fixed,
		  "--context_tokens=1048576",
		  { NULL, NULL },
		  { { 3, 5, -1, -1 }, { 0, 0, 0, 0 } },
		  NULL,
		  NULL,
		  1u,
		  5u,
		  5u,
		  { ORACLE_SET, ORACLES } },
		/* BATCH holds 7, and with the rung's words its 8 (K3 map at 768K, 23 Dec 2026). 12 sessions are the
		 * fewest a first run takes over a full BATCH (batch_oracle_over_rung): the rerun keeps 12, and gives
		 * fewer up for the 8 that step together, here on 256 MiB less a card. The rotation is given as 0
		 * because a rerun with the rotation's own rungs asks no BATCH (cli_axes.c order_key_given). */
		{ "TP4_FITQ, 768K, elastic, 12",
		  fitq,
		  elastic,
		  "--context_tokens=786432",
		  { fixed_chunks, "--focus=prefill" },
		  { { 0, 7, 7, 7 }, { 0, 8, 8, 8 } },
		  "--wide_rows=1024\n--tp_replicated_embedding=0",
		  at_768k,
		  1u,
		  12u,
		  16u,
		  { ORACLES, ORACLES } },
		/* the first 1,024-row rung holds enough (4, a focus's), a later one of its rows the most: that one */
		{ "TP4_FITQ, 768K, elastic, more at a rung's rows",
		  fitq,
		  elastic,
		  "--context_tokens=786432",
		  { fixed_chunks, "--focus=prefill" },
		  { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } },
		  "--wide_rows=1024\n--tp_replicated_embedding=0",
		  at_768k,
		  9u,
		  8u,
		  16u,
		  { ORACLES, ORACLES } },
		/* --focus=decode: past a rung of 512 rows that holds 4, on to the most at 1,024 rows (12 with the
		 * embedding replicated, 18 without) */
		{ "TP4_FITQ, 512K, elastic, a narrow rung of enough",
		  fitq,
		  elastic,
		  "--context_tokens=524288",
		  { fixed_chunks, "--focus=decode" },
		  { { 0, 1, -1, -1 }, { 0, 0, 0, 0 } },
		  "--wide_rows=1024\n--tp_replicated_embedding=0\n--tp_draft_layers=0",
		  at_512k,
		  17u,
		  13u,
		  24u,
		  { ORACLES, ORACLES } },
		{ "TP4_FITQ, 768K, elastic, under 12",
		  fitq,
		  elastic,
		  "--context_tokens=786432",
		  { fixed_chunks, "--focus=prefill" },
		  { { 0, 7, 7, 7 }, { 0, 8, 8, 8 } },
		  "--wide_rows=1024\n--tp_replicated_embedding=0",
		  at_768k,
		  5u,
		  9u,
		  11u,
		  { ORACLES, ORACLE_SET } },
		/* memory just above what a session needs: one at the settings' 2,048 rows, a full step's at 1,024; on
		 * the static pool the settings' one stays */
		{ "TP4_EXL3, 256K, elastic, one at the settings",
		  exl3,
		  elastic,
		  "--context_tokens=262144",
		  { NULL, NULL },
		  { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } },
		  rows,
		  one_256k,
		  0u,
		  4u,
		  16u,
		  { ORACLES, ORACLES } },
		{ "TP4_EXL3, 256K, one at the settings",
		  exl3,
		  fixed,
		  "--context_tokens=262144",
		  { NULL, NULL },
		  { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } },
		  NULL,
		  NULL,
		  0u,
		  1u,
		  1u,
		  { ORACLES, ORACLES } },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		passed = rerun_case_passed(&cases[index]) && passed;
	return passed;
}

/* The oracle at the set's own rows a start line names beside a BATCH at the wide rows (cli_fit.c
 * batch_oracle_narrower) */
struct narrower_case {
	int64_t held[ORACLES];
	uint32_t taken, narrower;
};

static bool narrower_cases(void)
{
	static const struct narrower_case cases[] = {
		{ { 9, 12, 16, 22 }, ORACLE_WIDE, ORACLE_SET },
		{ { 12, 12, 16, 22 }, ORACLE_WIDE, ORACLES },
		{ { 9, -1, -1, -1 }, ORACLE_WIDE, ORACLES },
		{ { 9, 12, 16, 22 }, ORACLE_SET, ORACLES },
		{ { 5, 11, 9, 14 }, ORACLE_FALLBACK_WIDE, ORACLE_SET },
		{ { 2, 5, 9, 14 }, ORACLE_FALLBACK_WIDE, ORACLE_FALLBACK },
		{ { 2, 5, 9, 9 }, ORACLE_FALLBACK_WIDE, ORACLES },
		{ { 2, 5, 9, 14 }, ORACLES, ORACLES },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const uint32_t narrower = batch_oracle_narrower(
			cases[index].held, cases[index].taken);
		if (narrower != cases[index].narrower)
			(void)printf("NARROWER case %zu: oracle %" PRIu32
				     ", not %" PRIu32 "\n",
				     index, narrower, cases[index].narrower);
		passed = passed && narrower == cases[index].narrower;
	}
	return passed;
}

/* The serve's sessions over the memory: none fewer than at a step below, but where BATCH fills its step at the wide
 * rows from there on, which it takes before the set's rows, whose sessions, at least the step below's, its start line
 * names (batch_oracle_narrower). A --focus case begins at the step whose cards hold the ladder's first rung beside
 * --rows' second program: the static pool takes the first rung that holds one session so, and a card just below it
 * serves the narrower rung's several (USAGE.md --session_slots). */
static bool sweep_serve(const struct sweep_case *swept, uint32_t *homes,
			uint64_t kept, const struct sweep_record *record)
{
	struct start_end before = { .kind = ORACLES };
	bool passed = true;
	const uint32_t below = swept->focus != NULL ? 0u : SWEEP_MARGIN;
	for (uint32_t step = record->edges[SWEEP_EDGE_FIRST] - below;
	     step <= record->edges[SWEEP_EDGE_LAST] + SWEEP_MARGIN;
	     step = sweep_next(step, record->edges)) {
		sweep_cards(step);
		const struct start_end now =
			start_end_of(homes, kept, record->batch[step], false);
		const int64_t *const held = record->batch[step];
		const uint32_t narrower = batch_oracle_narrower(held, now.kind);
		const bool widens = narrower != ORACLES &&
				    (before.kind == ORACLE_SET ||
				     before.kind == ORACLE_FALLBACK) &&
				    held[narrower] >=
					    (int64_t)before.sessions &&
				    now.sessions >= STEP_BATCH_MAXIMUM_SESSIONS;
		passed = passed && (now.sessions >= before.sessions || widens);
		if (now.sessions != before.sessions || now.kind != before.kind)
			(void)printf("SWEEP %s %s: %" PRIu32 " MiB, %" PRIu32
				     " sessions, route %" PRIu32 "%s\n",
				     swept->context, swept->concurrency,
				     SWEEP_LEAST_MIB + step * SWEEP_STEP_MIB,
				     now.sessions, now.kind,
				     now.sessions >= before.sessions ? "" :
				     widens ? ", fewer at wider rows" :
					      ", fewer");
		before = now;
	}
	return passed && before.sessions != 0u;
}

/* One part of a case, in a process of its own (pristine cli state) */
static bool sweep_part(const struct sweep_case *swept, uint32_t part,
		       struct sweep_record *record)
{
	const bool batch =
		strcmp(swept->concurrency, "--concurrency=multiple") == 0;
	const uint32_t oracle = part - SWEEP_ORACLES; /* an oracle's part */
	const char *const knobs[] = { swept->pool,
				      swept->context,
				      swept->concurrency,
				      swept->focus != NULL ? swept->focus :
							     "--focus=balanced",
				      part == SWEEP_EDGE_FIRST && !batch ?
					      "--exl3_expert_rotation=3" :
					      NULL,
				      NULL };
	if (part >= SWEEP_ORACLES && part < SWEEP_SERVE)
		axis_batch_oracle(oracle == ORACLE_WIDE ||
					  oracle == ORACLE_FALLBACK_WIDE,
				  oracle == ORACLE_FALLBACK ||
					  oracle == ORACLE_FALLBACK_WIDE);
	uint32_t *const homes = tables_open("--placement=tp4_fitq", knobs,
					    DS41F_TP4_RANKS, false,
					    swept->map) ?
					calloc(pack_header_of(pack)->unit_count,
					       sizeof(*homes)) :
					NULL;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	bool passed = homes != NULL;
	second_rows_kept = part == SWEEP_EDGE_FIRST && swept->focus != NULL;
	if (passed && part < SWEEP_ORACLES)
		record->edges[part] =
			sweep_edge(homes, kept,
				   batch && part == SWEEP_EDGE_LAST ?
					   AXIS_BATCH_AUTO_LEAST_SESSIONS :
					   1u);
	else if (passed && part == SWEEP_SERVE)
		passed = sweep_serve(swept, homes, kept, record);
	for (uint32_t step = record->edges[SWEEP_EDGE_FIRST] - SWEEP_MARGIN;
	     passed && part >= SWEEP_ORACLES && part < SWEEP_SERVE &&
	     step <= record->edges[SWEEP_EDGE_LAST] + SWEEP_MARGIN;
	     step = sweep_next(step, record->edges)) {
		struct program_limits limits = options_limits();
		sweep_cards(step);
		record->batch[step][oracle] =
			tensor_plan_fit(&limits, kept, homes, UINT32_MAX) ==
					STATUS_OK ?
				(int64_t)limits.session_capacity :
				0;
		plan_release();
	}
	free(homes);
	return passed;
}

static bool sweep_case_passed(const struct sweep_case *swept)
{
	struct sweep_record *const record =
		mmap(NULL, sizeof(*record), PROT_READ | PROT_WRITE,
		     MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (record == MAP_FAILED)
		return false;
	bool passed = true;
	for (uint32_t part = 0; passed && part < SWEEP_PARTS; part++) {
		if (part >= SWEEP_ORACLES && part < SWEEP_SERVE &&
		    strcmp(swept->concurrency, "--concurrency=balanced") != 0)
			continue; /* balanced's alone ask BATCH */
		(void)fflush(stdout);
		const pid_t child = fork();
		if (child == 0)
			_exit(sweep_part(swept, part, record) ? 0 : 1);
		passed = child_passed(child);
	}
	(void)munmap(record, sizeof(*record));
	if (!passed)
		(void)printf("SWEEP %s %s FAILED\n", swept->context,
			     swept->concurrency);
	(void)fflush(stdout);
	return passed;
}

/* Both maps' fixtures, each at one of the contexts whose ladder is asked over thin steps' sessions (ds41f_splits.c
 * TP4_FITQ_RUNG_OVER_CONTEXT); the cases run side by side */
static bool sweep_cases(void)
{
	static const char elastic[] = "--session_pool=elastic";
	static const struct sweep_case cases[] = {
		{ elastic, "--context_tokens=1048576", "--concurrency=single",
		  DS41F_TEST_MODEL_V41_CHANGE_EXL3, NULL },
		{ elastic, "--context_tokens=1048576", "--concurrency=multiple",
		  DS41F_TEST_MODEL_V41_CHANGE_EXL3, NULL },
		{ elastic, "--context_tokens=1048576", "--concurrency=balanced",
		  DS41F_TEST_MODEL_V41_CHANGE_EXL3, NULL },
		{ elastic, "--context_tokens=524288", "--concurrency=single",
		  DS41F_TEST_MODEL_V41_CHANGE_HYBRID, NULL },
		{ elastic, "--context_tokens=524288", "--concurrency=balanced",
		  DS41F_TEST_MODEL_V41_CHANGE_HYBRID, NULL },
		/* a session costs a context: BATCH's rung holds more than its settings, below and above their two */
		{ "--session_pool=static", "--context_tokens=524288",
		  "--concurrency=multiple", DS41F_TEST_MODEL_V41_CHANGE_EXL3,
		  NULL },
		/* --focus=decode's own settings hold few sessions where its rung holds 9: below 512K too */
		{ "--session_pool=static", "--context_tokens=65536",
		  "--concurrency=single", DS41F_TEST_MODEL_V41_CHANGE_EXL3,
		  "--focus=decode" }
	};
	pid_t children[sizeof(cases) / sizeof(cases[0])];
	(void)fflush(stdout);
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		children[index] = fork();
		if (children[index] == 0)
			_exit(sweep_case_passed(&cases[index]) ? 0 : 1);
	}
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		passed = child_passed(children[index]) && passed;
	return passed;
}

/* The sessions of a static pool's start at --session_slots=max on this test's tables, every card's free memory
 * KEPT_CARD_MIB, beside v0.0.18's for the same command (its own functions run over these cases): none may fall. */
#define KEPT_CARD_MIB 64704u
#define KEPT_STEP ((KEPT_CARD_MIB - SWEEP_LEAST_MIB) / SWEEP_STEP_MIB)
struct kept_case {
	const char *placement, *context, *concurrency;
	uint32_t oracles; /* balanced's: TP4_EXL3's row has no fallback knobs */
	uint32_t before; /* v0.0.18's */
};

static bool kept_part_passed(const struct kept_case *given, uint32_t part,
			     int64_t held[ORACLES])
{
	const char *const knobs[] = { "--session_pool=static", given->context,
				      given->concurrency, NULL };
	if (part < (uint32_t)ORACLES)
		axis_batch_oracle(part == ORACLE_WIDE ||
					  part == ORACLE_FALLBACK_WIDE,
				  part == ORACLE_FALLBACK ||
					  part == ORACLE_FALLBACK_WIDE);
	uint32_t *const homes = tables_open(given->placement, knobs,
					    DS41F_TP4_RANKS, false,
					    DS41F_TEST_MODEL_V41_CHANGE_EXL3) ?
					calloc(pack_header_of(pack)->unit_count,
					       sizeof(*homes)) :
					NULL;
	if (homes == NULL)
		return false;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	bool passed = true;
	sweep_cards(KEPT_STEP);
	if (part < (uint32_t)ORACLES) {
		struct program_limits limits = options_limits();
		held[part] = tensor_plan_fit(&limits, kept, homes,
					     UINT32_MAX) == STATUS_OK ?
				     (int64_t)limits.session_capacity :
				     0;
		plan_release();
	} else {
		const uint32_t sessions =
			start_end_of(homes, kept, held, false).sessions;
		(void)printf("KEPT %s %s %s: %" PRIu32
			     " sessions, before %" PRIu32 "\n",
			     given->placement, given->context,
			     given->concurrency, sessions, given->before);
		passed = sessions >= given->before;
	}
	free(homes);
	return passed;
}

static bool kept_cases(void)
{
	static const char exl3[] = "--placement=tp4_exl3",
			  fitq[] = "--placement=tp4_fitq",
			  balanced[] = "--concurrency=balanced",
			  multiple[] = "--concurrency=multiple";
	static const struct kept_case cases[] = {
		{ exl3, "--context_tokens=524288", balanced,
		  ORACLE_FALLBACK_WIDE, 2 },
		{ exl3, "--context_tokens=262144", balanced,
		  ORACLE_FALLBACK_WIDE, 5 },
		{ exl3, "--context_tokens=131072", balanced,
		  ORACLE_FALLBACK_WIDE, 9 },
		{ exl3, "--context_tokens=65536", balanced,
		  ORACLE_FALLBACK_WIDE, 14 },
		{ exl3, "--context_tokens=65536", multiple, 0, 8 },
		{ fitq, "--context_tokens=524288", balanced, ORACLES, 5 },
		{ fitq, "--context_tokens=262144", balanced, ORACLES, 8 },
		{ fitq, "--context_tokens=131072", balanced, ORACLES, 8 },
		{ fitq, "--context_tokens=65536", balanced, ORACLES, 15 },
		{ fitq, "--context_tokens=65536", multiple, 0, 8 }
	};
	int64_t *const held = mmap(NULL, ORACLES * sizeof(*held),
				   PROT_READ | PROT_WRITE,
				   MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (held == MAP_FAILED)
		return false;
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		for (uint32_t part = 0; part <= (uint32_t)ORACLES; part++) {
			if (part < (uint32_t)ORACLES &&
			    part >= cases[index].oracles)
				continue;
			(void)fflush(stdout);
			const pid_t child = fork();
			if (child == 0) {
				const bool taken = kept_part_passed(
					&cases[index], part, held);
				(void)fflush(stdout);
				_exit(taken ? 0 : 1);
			}
			passed = child_passed(child) && passed;
		}
	(void)munmap(held, ORACLES * sizeof(*held));
	return passed;
}

/* A start without a count or an axis, from 64K to 1M of context: with the savings of memory at their default it ends as
 * with both off, on every tensor split of a map, in its sessions, its route, its rung and what BATCH holds beside it.
 * One session more for less speed is the user's to ask for (--session_slots=N). */
enum plain_form { PLAIN_WITHOUT, PLAIN_DEFAULT, PLAIN_FORMS };
struct plain_split {
	const char *placement, *word; /* NULL: none */
	enum ds41f_test_model_v41_change_kind map;
	uint32_t oracles;
};
struct plain_end {
	int64_t held[ORACLES];
	uint32_t sessions, kind, at_settings;
	char rung[FIT_RUNG_BYTES];
};

static bool plain_part(const struct plain_split *split, const char *context,
		       bool is_default, uint32_t part, struct plain_end *end)
{
	const char *const knobs[] = { context, split->word, NULL };
	ds41f_tp_embedding_in_host = ds41f_tp_index_key_shares =
		is_default ? DS41F_SAVING_FITTED : DS41F_SAVING_NEVER;
	if (part < (uint32_t)ORACLES)
		axis_batch_oracle(part == ORACLE_WIDE ||
					  part == ORACLE_FALLBACK_WIDE,
				  part == ORACLE_FALLBACK ||
					  part == ORACLE_FALLBACK_WIDE);
	uint32_t *const homes = tables_open(split->placement, knobs,
					    DS41F_TP4_RANKS, false,
					    split->map) ?
					calloc(pack_header_of(pack)->unit_count,
					       sizeof(*homes)) :
					NULL;
	if (homes == NULL)
		return false;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	sweep_cards(KEPT_STEP);
	if (part < (uint32_t)ORACLES) {
		struct program_limits limits = options_limits();
		end->held[part] = tensor_plan_fit(&limits, kept, homes,
						  UINT32_MAX) == STATUS_OK ?
					  (int64_t)limits.session_capacity :
					  0;
		plan_release();
	} else {
		const struct start_end start =
			start_end_of(homes, kept, end->held, false);
		end->sessions = start.sessions;
		end->kind = start.kind;
		end->at_settings = start.at_settings;
		(void)snprintf(end->rung, sizeof(end->rung), "%s",
			       start.rung != NULL ? start.rung : "");
	}
	free(homes);
	return true;
}

static bool plain_case_passed(const struct plain_split *split,
			      const char *context)
{
	struct plain_end *const ends = mmap(NULL, PLAIN_FORMS * sizeof(*ends),
					    PROT_READ | PROT_WRITE,
					    MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (ends == MAP_FAILED)
		return false;
	bool passed = true;
	for (uint32_t form = 0; form < PLAIN_FORMS; form++)
		for (uint32_t part = 0; part <= (uint32_t)ORACLES; part++) {
			if (part < (uint32_t)ORACLES && part >= split->oracles)
				continue;
			(void)fflush(stdout);
			const pid_t child = fork();
			if (child == 0) {
				const bool taken = plain_part(
					split, context, form == PLAIN_DEFAULT,
					part, &ends[form]);
				(void)fflush(stdout);
				_exit(taken ? 0 : 1);
			}
			passed = child_passed(child) && passed;
		}
	const struct plain_end *const without = &ends[PLAIN_WITHOUT],
				      *const by_default = &ends[PLAIN_DEFAULT];
	for (uint32_t oracle = 0; oracle < (uint32_t)ORACLES; oracle++)
		passed = passed &&
			 by_default->held[oracle] == without->held[oracle];
	passed = passed && without->sessions != 0u &&
		 by_default->sessions == without->sessions &&
		 by_default->kind == without->kind &&
		 by_default->at_settings == without->at_settings &&
		 strcmp(by_default->rung, without->rung) == 0;
	(void)printf("PLAIN %s %s: %" PRIu32 " sessions, route %" PRIu32
		     "; without the savings %" PRIu32 ", route %" PRIu32 "%s\n",
		     split->placement, context, by_default->sessions,
		     by_default->kind, without->sessions, without->kind,
		     passed ? "" : " FAILED");
	(void)fflush(stdout);
	(void)munmap(ends, PLAIN_FORMS * sizeof(*ends));
	return passed;
}

/* The cases run side by side */
static bool plain_cases(void)
{
	static const struct plain_split splits[] = {
		{ "--placement=tp4_exl3", NULL,
		  DS41F_TEST_MODEL_V41_CHANGE_EXL3, ORACLE_FALLBACK_WIDE },
		{ "--placement=tp4_fitq", NULL,
		  DS41F_TEST_MODEL_V41_CHANGE_EXL3, ORACLES },
		{ "--placement=tp4_fitq2", "--fitq2_dir=folder",
		  DS41F_TEST_MODEL_V41_CHANGE_FITQ2, ORACLES }
	};
	static const char *const contexts[] = { "--context_tokens=65536",
						"--context_tokens=131072",
						"--context_tokens=262144",
						"--context_tokens=524288",
						"--context_tokens=1048576" };
	enum {
		SPLITS = sizeof(splits) / sizeof(splits[0]),
		CONTEXTS = sizeof(contexts) / sizeof(contexts[0])
	};
	pid_t children[SPLITS][CONTEXTS];
	(void)fflush(stdout);
	for (uint32_t split = 0; split < SPLITS; split++)
		for (uint32_t context = 0; context < CONTEXTS; context++) {
			children[split][context] = fork();
			if (children[split][context] == 0)
				_exit(plain_case_passed(&splits[split],
							contexts[context]) ?
					      0 :
					      1);
		}
	bool passed = true;
	for (uint32_t split = 0; split < SPLITS; split++)
		for (uint32_t context = 0; context < CONTEXTS; context++)
			passed = child_passed(children[split][context]) &&
				 passed;
	return passed;
}

/* A concurrency=multiple serve of TP4_EXL3 at 128K, KEPT_CARD_MIB free a card, whose count BATCH's memory may not hold:
 * a count above a BATCH step's sessions then runs again with thin steps (batch_unheld_thin), and that run holds it, as
 * v0.0.18 served it; not with --batch_rows of the command's own, nor a count of one step's, nor one BATCH holds. */
struct unheld_case {
	const char *slots, *word, *rows; /* the words: NULL for none */
	bool is_unheld, runs_thin;
};

static bool unheld_part_passed(const struct unheld_case *given, bool is_rerun)
{
	char made[FIT_OPTION_BYTES];
	(void)snprintf(made, sizeof(made), "%s%ld", AXIS_BATCH_AUTO_THIN,
		       (long)getpid());
	if (is_rerun && setenv(AXIS_BATCH_AUTO_ENVIRONMENT, made, 1) != 0)
		return false;
	const char *const knobs[] = { "--concurrency=multiple",
				      "--context_tokens=131072",
				      given->slots,
				      given->word,
				      given->rows,
				      NULL };
	uint32_t *const homes = tables_open("--placement=tp4_exl3", knobs,
					    DS41F_TP4_RANKS, false,
					    DS41F_TEST_MODEL_V41_CHANGE_EXL3) ?
					calloc(pack_header_of(pack)->unit_count,
					       sizeof(*homes)) :
					NULL;
	if (homes == NULL)
		return false;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	sweep_cards(KEPT_STEP);
	struct program_limits limits = options_limits();
	const result_status planned = tensor_plan_fit(
		&limits, kept, homes, tensor_served_sessions(&limits));
	const uint32_t asked = limits.session_capacity;
	uint32_t rung_sessions = 0, spared_from = 0;
	const char *const rung = fit_rung_for(planned, asked, &limits, kept,
					      homes, served_arguments, 1u,
					      &rung_sessions, &spared_from);
	const bool runs_thin =
		batch_unheld_thin(served_arguments, planned, rung);
	const bool held = planned == STATUS_OK;
	(void)printf("UNHELD %s %s %s%s: %s of %" PRIu32
		     " sessions planned %s, thin steps next: %d\n",
		     given->slots, given->word != NULL ? given->word : "-",
		     given->rows != NULL ? given->rows : "-",
		     is_rerun ? ", the rerun" : "",
		     batch_serving() ? "BATCH" : "thin steps", asked,
		     held ? "OK" : "out of memory", (int)runs_thin);
	plan_release();
	free(homes);
	return is_rerun ? held && !batch_serving() && !runs_thin &&
				  served_arguments->batch_refused :
			  batch_serving() && held != given->is_unheld &&
				  runs_thin == given->runs_thin;
}

static bool unheld_cases(void)
{
	static const char natural[] = "--exl3_expert_rotation=0";
	static const struct unheld_case cases[] = {
		{ "--session_slots=9", natural, NULL, true, true },
		{ "--session_slots=9", NULL, NULL, false, false },
		{ "--session_slots=8", natural, NULL, true, false },
		{ "--session_slots=9", natural,
		  "--batch_rows=8,8,12,12,16,24,32,48", true, false }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		for (uint32_t run = 0;
		     run < (cases[index].runs_thin ? RERUN_RUNS : 1u); run++) {
			(void)fflush(stdout);
			const pid_t child = fork();
			if (child == 0) {
				const bool taken = unheld_part_passed(
					&cases[index], run != 0u);
				(void)fflush(stdout);
				_exit(taken ? 0 : 1);
			}
			if (!child_passed(child)) {
				(void)printf("UNHELD %s FAILED\n",
					     cases[index].slots);
				passed = false;
			}
		}
	return passed;
}

/* TP4_FITQ2's start at 1M on cards that just hold its FLOOR_SESSIONS sessions with BATCH at the wide rows, whose rerun
 * finds FLOOR_LESS_MIB less on each (cli_fit.c batch_floors_of, batch_next_of): it goes on to the set's own rows, where
 * all of them stay, at --session_slots=max as at that count given. The floor before 27 Dec 2026, thin steps' sessions
 * and no way back, serves fewer at the wide rows, or leaves BATCH where the count is given. Each run in a process of
 * its own, the first run's oracles before it. */
#define FLOOR_SESSIONS 4u
#define FLOOR_LESS_MIB 200u
enum floor_run {
	FLOOR_RUN_FIRST = ORACLES,
	FLOOR_RUN_WIDE,
	FLOOR_RUN_BEFORE,
	FLOOR_RUN_SET_ROWS,
	FLOOR_RUNS
};
struct floor_record {
	uint32_t step; /* the first run's memory */
	int64_t held[ORACLES];
	struct batch_floors floors; /* its rerun's */
};

/* The run's word in its environment; none for an oracle and the first run */
static bool floor_word_set(uint32_t run, const struct floor_record *record)
{
	const bool is_set_rows = run == FLOOR_RUN_SET_ROWS;
	const struct batch_floors floors = {
		run == FLOOR_RUN_WIDE ? record->floors.floor :
					record->floors.back,
		run == FLOOR_RUN_WIDE ? record->floors.back : 0u
	};
	char word[BATCH_AUTO_WORD_BYTES];
	batch_rerun_word(word,
			 is_set_rows ? AXIS_BATCH_AUTO_BATCH :
				       AXIS_BATCH_AUTO_BATCH_WIDE,
			 floors, false);
	return run <= FLOOR_RUN_FIRST ||
	       setenv(AXIS_BATCH_AUTO_ENVIRONMENT, word, 1) == 0;
}

/* The first run, whose thin steps hold sessions: its rerun's oracle is the wide rows', with the floors kept */
static bool floor_first_passed(uint32_t thin, struct floor_record *record)
{
	const struct axis_choice *const batch = served_arguments->batch_auto;
	if (batch == NULL)
		return false;
	const uint32_t
		least = session_slots_max ?
				batch_least_over_thin(
					served_arguments,
					options_limits().context_token_limit,
					false, thin) :
				FLOOR_SESSIONS,
		taken = batch_oracle_most(record->held, least,
					  batch_search_end(batch), false);
	record->floors =
		batch_floors_of(served_arguments, record->held, taken, least);
	(void)printf("FLOOR held %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64
		     ", thin %" PRIu32 ": oracle %" PRIu32 ", floor %" PRIu32
		     ", back %" PRIu32 "\n",
		     record->held[ORACLE_WIDE], record->held[ORACLE_SET],
		     record->held[ORACLE_FALLBACK_WIDE],
		     record->held[ORACLE_FALLBACK], thin, taken,
		     record->floors.floor, record->floors.back);
	return taken == ORACLE_WIDE && record->floors.floor == FLOOR_SESSIONS &&
	       record->floors.back == least;
}

static bool floor_run_passed(const char *slots, uint32_t run,
			     struct floor_record *record)
{
	const char *const knobs[] = { slots, "--fitq2_dir=folder", NULL };
	const bool is_oracle = run < (uint32_t)ORACLES;
	if (is_oracle)
		axis_batch_oracle(
			run == ORACLE_WIDE || run == ORACLE_FALLBACK_WIDE,
			run == ORACLE_FALLBACK || run == ORACLE_FALLBACK_WIDE);
	uint32_t *const homes =
		floor_word_set(run, record) &&
				tables_open("--placement=tp4_fitq2", knobs,
					    DS41F_TP4_RANKS, false,
					    DS41F_TEST_MODEL_V41_CHANGE_FITQ2) ?
			calloc(pack_header_of(pack)->unit_count,
			       sizeof(*homes)) :
			NULL;
	if (homes == NULL)
		return false;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	if (run == ORACLE_WIDE)
		record->step = sweep_edge(homes, kept, FLOOR_SESSIONS);
	sweep_cards(record->step);
	for (uint32_t card = 0; run > FLOOR_RUN_FIRST && card < card_count;
	     card++)
		free_bytes_of_card[card] -=
			(uint64_t)FLOOR_LESS_MIB * BYTES_PER_MIB;
	cards_describe(free_bytes_of_card);
	struct program_limits limits = options_limits();
	const result_status planned = tensor_plan_fit(
		&limits, kept, homes, tensor_served_sessions(&limits));
	/* a count given that they do not hold: the most they do */
	const struct slot_fit fit = { NULL, kept, homes, false };
	result_status refusal = STATUS_OK;
	const uint32_t sessions = planned == STATUS_OK ?
					  limits.session_capacity :
					  slots_most(&fit, &limits, &refusal);
	plan_release();
	free(homes);
	if (is_oracle) {
		record->held[run] = (int64_t)sessions;
		return true;
	}
	if (run == FLOOR_RUN_FIRST)
		return floor_first_passed(sessions, record);
	const enum batch_next next =
		batch_next_of(served_arguments, planned, sessions);
	(void)printf("FLOOR %s, run %" PRIu32 ": %" PRIu32
		     " sessions at %" PRIu32 " rows, floor %u, next %d\n",
		     slots, run, sessions, wide_rows,
		     served_arguments->batch_floor, (int)next);
	switch (run) {
	case FLOOR_RUN_WIDE:
		return sessions < FLOOR_SESSIONS && next == BATCH_NEXT_SET_ROWS;
	case FLOOR_RUN_BEFORE:
		return sessions < FLOOR_SESSIONS &&
		       next == (session_slots_max ? BATCH_NEXT_SERVES :
						    BATCH_NEXT_THIN);
	default:
		return sessions == FLOOR_SESSIONS && next == BATCH_NEXT_SERVES;
	}
}

/* On the fixture's four-session memory edge the fifth-card start holds all four at 1M.
 * One step below it, a fixed count fails and max cannot pass the front's serving floor. */
static bool front_start(const char *slots, bool full, bool tight,
			uint32_t *edge)
{
	const char *const brief[] = { slots, "--fitq2_dir=folder",
				      "--tp_sum_card=2", "--exactness=fast",
				      NULL };
	const char *const all[] = { slots,
				    "--fitq2_dir=folder",
				    "--tp_sum_card=2",
				    "--concurrency=multiple",
				    "--context_tokens=1048576",
				    "--prompt_products=25",
				    "--fitq2_fast=239",
				    "--tp_chunk_kernels=15",
				    "--tp_engram_split=1",
				    "--wide_rows=4096",
				    "--tp_router_gather_rows=4096",
				    "--exl3_expert_rotation=4",
				    "--tp_split_overlap=5",
				    "--tp_sum_1024=1",
				    "--prefill_join_tail=3",
				    "--prefill_fast_math=61",
				    NULL };
	if (!tables_open("--placement=tp4_fitq2", full ? all : brief,
			 DS41F_TP4_RANKS, false,
			 DS41F_TEST_MODEL_V41_CHANGE_FITQ2) ||
	    !large_front() || !batch_serving())
		return false;
	uint32_t *const homes =
		calloc(pack_header_of(pack)->unit_count, sizeof(*homes));
	if (homes == NULL)
		return false;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	if (full) {
		/* Price the same four-session menu as tensor_plan_fit. */
		batch_menu_trim(FLOOR_SESSIONS);
		*edge = sweep_edge(homes, kept, FLOOR_SESSIONS);
	}
	sweep_cards(tight ? *edge - 1u : *edge);
	struct program_limits limits = options_limits();
	const result_status planned = tensor_plan_fit(
		&limits, kept, homes, tensor_served_sessions(&limits));
	if (planned == STATUS_OK)
		plan_release();
	free(homes);
	if (limits.context_token_limit != FIT_CONTEXT_1M || !large_front())
		return false;
	char hint[FIT_LINE_BYTES];
	FILE *const stream = fmemopen(hint, sizeof(hint), "w");
	if (stream == NULL)
		return false;
	narrower_front_hint(stream);
	if (fclose(stream) != 0 || strstr(hint, "--wide_rows=2048") == NULL ||
	    strstr(hint, "--prefill_join_tail=0") == NULL ||
	    strstr(hint, "--prefill_fast_math=29") == NULL)
		return false;
	if (tight && !session_slots_max)
		return planned == STATUS_OUT_OF_MEMORY &&
		       session_slots == FLOOR_SESSIONS;
	session_slots = limits.session_capacity;
	return planned == STATUS_OK &&
	       (tight ? session_slots < FLOOR_SESSIONS :
			session_slots == FLOOR_SESSIONS) &&
	       front_sessions_refused() == tight;
}

/* The extra prompt programs are optional at the four-session memory edge.
 * Price the full menu, then take one byte away on each card. */
#define TAIL_MENU_ROWS 48u
#define DECODE_MENU_ROWS 24u
static bool batch_tail_start(const char *slots, bool tight, bool off,
			     bool single)
{
	const char *const knobs[] = { slots,
				      "--fitq2_dir=folder",
				      "--concurrency=multiple",
				      "--wide_rows=2048",
				      off    ? "--prefill_thin_tail=0" :
				      single ? "--prefill_thin_tail=2" :
					       NULL,
				      NULL };
	if (!tables_open("--placement=tp4_fitq2", knobs, DS41F_TP4_RANKS, false,
			 DS41F_TEST_MODEL_V41_CHANGE_FITQ2))
		return false;
	uint32_t *const homes =
		calloc(pack_header_of(pack)->unit_count, sizeof(*homes));
	if (homes == NULL)
		return false;
	struct card_parts parts[BACKEND_MAXIMUM_CARDS];
	struct program_limits limits = options_limits();
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	const bool extra = !tight && !off;
	const uint32_t count = single ? 1u : FLOOR_SESSIONS;
	bool passed = parts_at(count, homes, parts);
	if (passed) {
		for (uint32_t card = 0; card < card_count; card++)
			free_bytes_of_card[card] = parts[card].arena +
						   fit_reserved_bytes() + kept -
						   (tight ? 1u : 0u);
		cards_describe(free_bytes_of_card);
		passed = tensor_plan_fit(&limits, kept, homes, UINT32_MAX) ==
				 STATUS_OK &&
			 limits.session_capacity == count &&
			 prefill_thin_tail == (extra ? PREFILL_BATCH_TAIL : 0u);
		uint32_t last = 0;
		for (uint32_t i = 0;
		     i < PROGRAM_BATCH_COSTS && batch_rows[i] != 0; i++) {
			if (single)
				passed = passed && batch_verifiers[i] == 1u &&
					 batch_rows[i] > last;
			last = batch_rows[i];
		}
		passed = passed && last == (extra  ? TAIL_MENU_ROWS :
					    single ? LINEAR_MAXIMUM_ROWS :
						     DECODE_MENU_ROWS);
		plan_release();
	}
	free(homes);
	return passed;
}

static bool floor_starts(void)
{
	static const char *const slots[] = { "--session_slots=max",
					     "--session_slots=4" };
	struct floor_record *const record =
		mmap(NULL, sizeof(*record), PROT_READ | PROT_WRITE,
		     MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (record == MAP_FAILED)
		return false;
	bool passed = true;
	for (size_t index = 0; index < sizeof(slots) / sizeof(slots[0]);
	     index++) {
		enum { ROOM, EDGE, OFF };
		for (unsigned run = ROOM; run <= OFF; run++) {
			const pid_t child = fork();
			if (child == 0)
				_exit(batch_tail_start(slots[index],
						       run == EDGE, run == OFF,
						       false) ?
					      0 :
					      1);
			if (!child_passed(child)) {
				(void)fprintf(stderr,
					      "failed BATCH tail %s case %u\n",
					      slots[index], run);
				passed = false;
			}
		}
		const pid_t one = fork();
		if (one == 0)
			_exit(batch_tail_start("--session_slots=1", false,
					       index == 0, true) ?
				      0 :
				      1);
		if (!child_passed(one))
			passed = false;
		enum { LONG, SHORT, TIGHT };
		for (unsigned start = LONG; start <= TIGHT; start++) {
			const pid_t child = fork();
			if (child == 0)
				_exit(front_start(slots[index], start == LONG,
						  start == TIGHT,
						  &record->step) ?
					      0 :
					      1);
			if (!child_passed(child)) {
				(void)fprintf(
					stderr,
					"failed 4096 rows %s start %u at step %u\n",
					slots[index], start, record->step);
				passed = false;
			}
		}
		for (uint32_t run = 0; run < FLOOR_RUNS; run++) {
			(void)fflush(stdout);
			const pid_t child = fork();
			if (child == 0) {
				const bool taken = floor_run_passed(
					slots[index], run, record);
				(void)fflush(stdout);
				_exit(taken ? 0 : 1);
			}
			if (!child_passed(child)) {
				(void)printf("FLOOR %s, run %" PRIu32
					     " FAILED\n",
					     slots[index], run);
				passed = false;
			}
		}
	}
	(void)munmap(record, sizeof(*record));
	return passed;
}

/* The floors of a BATCH rerun from the oracles' answers alone (cli_fit.c batch_floors_of) */
struct floor_case {
	const char *name;
	enum gpu_split_code split;
	const char *settings,
		*word; /* the set's, and the command's: NULL for none */
	int64_t held[ORACLES];
	uint32_t taken, least;
	struct batch_floors floors;
};

/* taken's line of the rows (cli_fit.c wide_rows_report), empty where the oracle gave no answer */
static bool floor_line_passed(const struct axis_arguments_record *given,
			      const struct floor_case *tried)
{
	char *line = NULL;
	size_t bytes = 0;
	FILE *const stream = open_memstream(&line, &bytes);
	if (stream == NULL)
		return false;
	wide_rows_report(stream, given, tried->held, tried->taken,
			 FIT_CONTEXT_1M);
	const bool closed = fclose(stream) == 0,
		   is_told = tried->held[tried->taken] >= 0 &&
			     tried->floors.back != 0u;
	const bool passed = closed && strstr(line, "-1") == NULL &&
			    (!is_told || bytes != 0u) &&
			    (tried->held[tried->taken] >= 0 || bytes == 0u);
	if (!passed)
		(void)printf("FLOOR %s, its line: %s\n", tried->name, line);
	free(line);
	return passed;
}

static bool floor_cases(void)
{
	static const char narrow[] = "--batch_rows=8\n--wide_rows=1024",
			  wide[] = "--batch_rows=8\n--wide_rows=2048";
	static const struct floor_case cases[] = {
		{ "FITQ2 1M",
		  GPU_SPLIT_TP4_FITQ2,
		  narrow,
		  NULL,
		  { 4, 4, 2, 2 },
		  ORACLE_WIDE,
		  3u,
		  { 4u, 3u } },
		{ "FITQ2 64K, 40 held",
		  GPU_SPLIT_TP4_FITQ2,
		  narrow,
		  NULL,
		  { 40, 40, 21, 25 },
		  ORACLE_WIDE,
		  3u,
		  { STEP_BATCH_MOST_SLOTS, 3u } },
		{ "FITQ2, the set's rows",
		  GPU_SPLIT_TP4_FITQ2,
		  narrow,
		  NULL,
		  { 3, 4, 2, 2 },
		  ORACLE_SET,
		  3u,
		  { 3u, 0u } },
		{ "FITQ2, the rows given",
		  GPU_SPLIT_TP4_FITQ2,
		  narrow,
		  "--wide_rows=2048",
		  { 4, 4, 2, 2 },
		  ORACLE_WIDE,
		  3u,
		  { 3u, 0u } },
		{ "a set of wide rows",
		  GPU_SPLIT_TP4_FITQ2,
		  wide,
		  NULL,
		  { 4, 4, 2, 2 },
		  ORACLE_WIDE,
		  3u,
		  { 3u, 0u } },
		/* the search ends at a full step: the wide rows were taken for that many */
		{ "FITQ 128K",
		  GPU_SPLIT_TP4_FITQ,
		  narrow,
		  NULL,
		  { 11, 14, 9, 12 },
		  ORACLE_WIDE,
		  5u,
		  { FIT_MOST_SESSIONS, 5u } },
		{ "FITQ 128K, 9 thin",
		  GPU_SPLIT_TP4_FITQ,
		  narrow,
		  NULL,
		  { 11, 14, 9, 12 },
		  ORACLE_WIDE,
		  9u,
		  { 9u, 9u } },
		{ "FITQ 768K, its fallback knobs",
		  GPU_SPLIT_TP4_FITQ,
		  narrow,
		  NULL,
		  { 1, 2, 3, 3 },
		  ORACLE_FALLBACK_WIDE,
		  2u,
		  { 3u, 2u } },
		{ "no answer but the first",
		  GPU_SPLIT_TP4_FITQ2,
		  narrow,
		  NULL,
		  { 2, -1, -1, -1 },
		  ORACLE_SET,
		  3u,
		  { 3u, 0u } },
	};
	const uint32_t placement = execution_placement;
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const struct floor_case *const tried = &cases[index];
		char program[] = "anemone", serve[] = "serve",
		     word[FIT_OPTION_BYTES] = "";
		if (tried->word != NULL)
			(void)snprintf(word, sizeof(word), "%s", tried->word);
		char *values[] = { program, serve, word };
		const struct axis_choice batch = {
			.settings = tried->settings,
			.serve_slots_most = STEP_BATCH_MOST_SLOTS
		};
		const struct axis_arguments_record given = {
			.batch_auto = &batch,
			.explicit_count =
				(int)(sizeof(values) / sizeof(values[0])) -
				(tried->word == NULL ? 1 : 0),
			.explicit_values = values
		};
		execution_placement = tried->split;
		const struct batch_floors floors = batch_floors_of(
			&given, tried->held, tried->taken, tried->least);
		const bool held = floors.floor == tried->floors.floor &&
				  floors.back == tried->floors.back;
		if (!held)
			(void)printf("FLOOR %s: %" PRIu32 ", back %" PRIu32
				     "\n",
				     tried->name, floors.floor, floors.back);
		passed = held && floor_line_passed(&given, tried) && passed;
	}
	execution_placement = placement;
	return passed;
}

/* --rows' second program never costs a session where it is a default (TP4_EXL3, thin steps, the elastic pool, whose fit
 * keeps its step graphs' room): on the least memory that holds SECOND_SESSIONS with --rows=8 the default start holds as
 * many and leaves the program out, and it keeps it where its room is there too; a start that gives --rows=8,6 counts
 * it. Every start in a process of its own: a plan writes --rows' second count. */
#define SECOND_SESSIONS 4u
#define SECOND_ROWS 6u
#define SECOND_ROOM_MIB (DS41F_TP_SECOND_THIN_GRAPH_BYTES / BYTES_PER_MIB)
struct second_start {
	const char *rows; /* NULL: not given */
	uint32_t more_mib; /* above the edge */
	uint32_t sessions, second_rows;
};

static void second_cards(uint32_t mib)
{
	for (uint32_t card = 0; card < card_count; card++)
		free_bytes_of_card[card] = (uint64_t)mib * BYTES_PER_MIB;
	cards_describe(free_bytes_of_card);
}

/* The two sides of the fit at 1M. Price the wide BATCH step on the fixture's own weights, then run the
 * thin fit and the rerun separately, each with a fresh parser. */
#define TIE_FAST_MATH 17u /* four cards at 2,048 rows */
enum tie_run { TIE_PRICE, TIE_LARGE, TIE_FIRST, TIE_RERUN };
struct tie_case {
	uint32_t width, sessions;
	const char *word;
	bool takes_batch;
};

static bool tie_run_passed(const struct tie_case *test, enum tie_run run,
			   uint32_t *edge)
{
	const bool fast = test->word != NULL &&
			  strcmp(test->word, "--exactness=fast") == 0;
	const char *const knobs[] = {
		"--fitq2_dir=folder", test->word,
		fast && run != TIE_LARGE ? AXIS_BATCH_WIDE_SETTING : NULL, NULL
	};
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2, .value = test->width
	};
	if (run == TIE_PRICE || run == TIE_LARGE)
		axis_batch_oracle(true, false);
	if (run == TIE_RERUN) {
		char word[BATCH_AUTO_WORD_BYTES];
		batch_rerun_word(word, AXIS_BATCH_AUTO_BATCH_WIDE,
				 (struct batch_floors){ test->sessions, 0 },
				 true);
		if (setenv(AXIS_BATCH_AUTO_ENVIRONMENT, word, 1) != 0)
			return false;
	}
	if (!tables_open_change("--placement=tp4_fitq2", knobs, DS41F_TP4_RANKS,
				false, change))
		return false;
	uint32_t *const homes =
		calloc(pack_header_of(pack)->unit_count, sizeof(*homes));
	if (homes == NULL)
		return false;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	if (run == TIE_PRICE)
		*edge = sweep_edge(homes, kept, test->sessions) + 1u;
	sweep_cards(*edge);
	struct program_limits limits = options_limits();
	bool passed = limits.context_token_limit == FIT_CONTEXT_1M;
	if (fast && run != TIE_LARGE)
		passed = passed && prefill_join_tail == 0 &&
			 ds41f_prefill_fast_math == TIE_FAST_MATH;
	if (run == TIE_LARGE) {
		const struct slot_fit fit = { NULL, kept, homes, false };
		const uint32_t math = ds41f_prefill_fast_math;
		const uint32_t least = front_sessions_needed(),
			       slots = session_slots;
		const bool most = session_slots_max;
		/* a count the user gave above the split's least is what the large front has to hold */
		session_slots_max = false;
		session_slots = least + 1u;
		passed = passed && front_sessions_needed() == least + 1u;
		session_slots = 1u;
		passed = passed && front_sessions_needed() == least;
		session_slots = slots;
		session_slots_max = most;
		passed = passed && front_may_narrow(served_arguments) &&
			 front_sessions(&fit, &limits) == test->sessions &&
			 large_front() && prefill_join_tail != 0 &&
			 math != TIE_FAST_MATH &&
			 ds41f_prefill_fast_math == math &&
			 tensor_plan_fit(&limits, kept, homes, UINT32_MAX) ==
				 STATUS_OUT_OF_MEMORY;
		plan_release();
	} else if (run == TIE_FIRST) {
		const int64_t held[ORACLES] = { test->sessions, test->sessions,
						0, 0 };
		const struct start_end end =
			start_end_of(homes, kept, held, false);
		(void)printf(
			"TIE width %u sessions %u thin %u oracle %u rung %s\n",
			test->width, end.sessions, end.at_settings, end.kind,
			end.rung != NULL ? end.rung : "-");
		passed = passed && end.sessions == test->sessions &&
			 end.kind ==
				 (test->takes_batch ? ORACLE_WIDE : ORACLES);
	} else {
		const result_status status =
			tensor_plan_fit(&limits, kept, homes, UINT32_MAX);
		passed = passed && status == STATUS_OK &&
			 limits.session_capacity == test->sessions &&
			 batch_serving() && wide_rows == AXIS_BATCH_WIDE_ROWS &&
			 ds41f_exl3_expert_rotation == DS41F_TP4_RANKS &&
			 (run == TIE_PRICE ||
			  served_arguments->batch_floor == test->sessions);
		plan_release();
	}
	free(homes);
	return passed;
}

#define COLD_ROOM (656ull * BYTES_PER_MIB)
#define COLD_PAIRS 4u /* 128+64, 128+128, 256+128 and 320+64 */

/* Exercise the measured menus and a narrow-map control through the ordinary flag parser and fit.
 * A tight rank must keep the original graph set even if its peers have room. */
enum cold_menu {
	COLD_PRO,
	COLD_FAST,
	COLD_WIDE,
	COLD_MAX,
	COLD_NARROW,
	COLD_FOUR,
	COLD_FOUR_MAX,
	COLD_COUNT
};
static bool cold_start(enum cold_menu menu, bool off)
{
	const bool pro = menu == COLD_PRO;
	const bool fast = menu == COLD_FAST;
	const bool wide = menu == COLD_WIDE || menu == COLD_MAX;
	const uint32_t served = menu == COLD_MAX ? 1u : FLOOR_SESSIONS;
	const bool active = !off && menu != COLD_NARROW;
	const bool four = menu == COLD_FOUR || menu == COLD_FOUR_MAX;
	const char *const knobs[] = {
		"--fitq2_dir=folder",
		"--concurrency=multiple",
		"--context_tokens=1048576",
		"--tp_split_least_rows=448",
		"--prefix_reuse=1",
		pro ? "--wide_rows=4096" : "--wide_rows=2048",
		pro || menu == COLD_MAX || menu == COLD_FOUR_MAX ?
			"--session_slots=max" :
		four ? "--session_slots=4" :
		       "--session_slots=1",
		pro  ? "--tp_sum_card=2" :
		fast ? "--exactness=fast" :
		       "--step_graphs=1",
		fast ? "--prefill_fast_math=17" : "--prefill_fast_math=0",
		"--prefill_join_tail=0",
		off ? "--prefill_pairs=0" : NULL,
		four ? NULL : "--prefill_ladder_1536=1",
		pro || four ? NULL : "--prefill_thin_tail=0",
		NULL
	};
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
		.value = wide ? EXL3_FITQ2_FQ3P5 : EXL3_FITQ2_FQ2P5
	};
	if (!tables_open_change("--placement=tp4_fitq2", knobs, DS41F_TP4_RANKS,
				false, change))
		return false;
	for (uint32_t card = 0; card < card_count; card++)
		free_bytes_of_card[card] = FIT_ROOMY_BYTES;
	cards_describe(free_bytes_of_card);
	uint32_t *const homes =
		calloc(pack_header_of(pack)->unit_count, sizeof(*homes));
	if (homes == NULL)
		return false;
	struct program_limits limits = options_limits();
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	bool passed = tensor_plan_fit(&limits, kept, homes, served) ==
		      STATUS_OK;
	if (passed) {
		session_slots = limits.session_capacity;
		passed = session_slots == (pro || four ? FLOOR_SESSIONS : 1u) &&
			 prefill_thin_tail == ((pro || four || active) ?
						       PREFILL_BATCH_TAIL :
						       0u);
		struct ds41f_tp2_model *const model = (void *)tensor_model;
		for (uint32_t tight = 0; tight <= 1u; tight++) {
			/* Only the last rank straddles the graph threshold. */
			model->fit_free_bytes[card_count - 1u] =
				COLD_ROOM - tight;
			struct serve_programs chosen;
			serve_programs_choose(true, &chosen);
			uint32_t pairs = 0, guarded = 0;
			for (uint32_t i = 0; i < chosen.count; i++) {
				pairs += chosen.programs[i].rule ==
					 SERVE_PAIRED_FULL;
				guarded += chosen.programs[i].rule ==
					   SERVE_GUARDED_FULL;
			}
			const bool extra = active && tight == 0;
			passed = passed && pairs == (extra ? COLD_PAIRS : 0u) &&
				 guarded == (extra && !four ? 1u : 0u);
			if (!passed)
				(void)fprintf(
					stderr,
					"cold start menu=%u off=%d tight=%u slots=%u tail=%u pairs=%u guarded=%u\n",
					(unsigned int)menu, off, tight,
					session_slots, prefill_thin_tail, pairs,
					guarded);
		}
		/* Enough space for the ordinary graph reserve, but not the
		 * additional graphs. Planning again must drop the larger
		 * automatic tail too, without losing the session. */
		const uint32_t last = card_count - 1u;
		free_bytes_of_card[last] =
			model->stages[last]->model->cards[last].arena_byte_count +
			fit_reserved_bytes() + kept;
		plan_release();
		if (passed && !pro && !four && active) {
			cards_describe(free_bytes_of_card);
			passed = tensor_plan_fit(&limits, kept, homes,
						 served) == STATUS_OK &&
				 prefill_thin_tail == 0 &&
				 limits.session_capacity == 1u;
			if (!passed)
				(void)fprintf(
					stderr,
					"tight cold start retained tail %u\n",
					prefill_thin_tail);
			plan_release();
		}
	}
	free(homes);
	return passed;
}

static bool cold_starts(void)
{
	bool passed = true;
	for (enum cold_menu menu = COLD_PRO; menu < COLD_COUNT; menu++)
		for (uint32_t off = 0; off <= 1u; off++) {
			const pid_t child = fork();
			if (child == 0)
				_exit(cold_start(menu, off != 0) ? 0 : 1);
			passed = child_passed(child) && passed;
		}
	return passed;
}

static bool tie_cases(void)
{
	static const struct tie_case cases[] = {
		{ EXL3_FITQ2_FQ3P5, 1u, NULL, true },
		{ EXL3_FITQ2_FQ3P5, 1u, "--exactness=fast", true },
		{ EXL3_FITQ2_FQ3P5, 1u, "--concurrency=balanced", false },
		{ EXL3_FITQ2_FQ2P5, 1u, NULL, false },
		{ EXL3_FITQ2_FQ2P5, FLOOR_SESSIONS, NULL, true }
	};
	uint32_t *const edge = mmap(NULL, sizeof(*edge), PROT_READ | PROT_WRITE,
				    MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (edge == MAP_FAILED)
		return false;
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		for (enum tie_run run = TIE_PRICE; run <= TIE_RERUN; run++) {
			if (run == TIE_LARGE &&
			    (cases[index].word == NULL ||
			     strcmp(cases[index].word, "--exactness=fast") !=
				     0))
				continue;
			if (run == TIE_RERUN && !cases[index].takes_batch)
				continue;
			const pid_t child = fork();
			if (child == 0)
				_exit(tie_run_passed(&cases[index], run, edge) ?
					      0 :
					      1);
			if (!child_passed(child)) {
				(void)fprintf(
					stderr,
					"failed tie case %zu run %d at step %u\n",
					index, (int)run, *edge);
				passed = false;
			}
		}
	(void)munmap(edge, sizeof(*edge));
	return passed;
}

/* start: NULL finds the edge with --rows=8, by bisection; else the start's fit on edge's cards */
static bool second_start_passed(const struct second_start *start,
				uint32_t *edge_mib)
{
	const char *const knobs[] = { "--session_pool=elastic",
				      "--context_tokens=1048576",
				      "--concurrency=single",
				      "--session_slots=max",
				      start != NULL ? start->rows : "--rows=8",
				      NULL };
	uint32_t *const homes = tables_open("--placement=tp4_exl3", knobs,
					    DS41F_TP4_RANKS, false,
					    DS41F_TEST_MODEL_V41_CHANGE_EXL3) ?
					calloc(pack_header_of(pack)->unit_count,
					       sizeof(*homes)) :
					NULL;
	if (homes == NULL)
		return false;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	uint32_t refused = SWEEP_LEAST_MIB,
		 holds = SWEEP_LEAST_MIB + SWEEP_STEPS * SWEEP_STEP_MIB;
	while (start == NULL && holds - refused > 1u) {
		const uint32_t mib = refused + (holds - refused) / SWEEP_HALVES;
		struct program_limits limits = options_limits();
		limits.session_capacity = SECOND_SESSIONS;
		second_cards(mib);
		if (tensor_plan_prepare(&limits, kept, homes) == STATUS_OK) {
			holds = mib;
			plan_release();
		} else {
			refused = mib;
		}
	}
	bool passed = true;
	if (start == NULL) {
		*edge_mib = holds;
	} else {
		struct program_limits limits = options_limits();
		second_cards(*edge_mib + start->more_mib);
		passed = tensor_plan_fit(&limits, kept, homes, UINT32_MAX) ==
				 STATUS_OK &&
			 limits.session_capacity == start->sessions &&
			 step_rows[1] == start->second_rows &&
			 second_rows_left_out ==
				 (start->second_rows == 0 ? SECOND_ROWS : 0u);
		(void)printf("SECOND %s: %" PRIu32 " + %" PRIu32
			     " MiB, %" PRIu32 " sessions, second rows %" PRIu32
			     "%s\n",
			     start->rows != NULL ? start->rows : "default",
			     *edge_mib, start->more_mib,
			     limits.session_capacity, step_rows[1],
			     passed ? "" : ": FAILED");
		plan_release();
	}
	free(homes);
	(void)fflush(stdout);
	return passed;
}

static bool second_cases(void)
{
	static const struct second_start starts[] = {
		{ NULL, 0u, SECOND_SESSIONS, 0u },
		{ NULL, SECOND_ROOM_MIB - 1u, SECOND_SESSIONS, 0u },
		{ NULL, SECOND_ROOM_MIB, SECOND_SESSIONS, SECOND_ROWS },
		{ "--rows=8,6", SECOND_ROOM_MIB - 1u, SECOND_SESSIONS - 1u,
		  SECOND_ROWS },
		{ "--rows=8,6", SECOND_ROOM_MIB, SECOND_SESSIONS, SECOND_ROWS }
	};
	uint32_t *const edge_mib = mmap(NULL, sizeof(*edge_mib),
					PROT_READ | PROT_WRITE,
					MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (edge_mib == MAP_FAILED)
		return false;
	bool passed = true;
	for (size_t part = 0;
	     passed && part <= sizeof(starts) / sizeof(starts[0]); part++) {
		(void)fflush(stdout);
		const pid_t child = fork();
		if (child == 0)
			_exit(second_start_passed(
				      part != 0u ? &starts[part - 1u] : NULL,
				      edge_mib) ?
				      0 :
				      1);
		passed = child_passed(child);
	}
	(void)munmap(edge_mib, sizeof(*edge_mib));
	return passed;
}

/* --rows' default second program costs no BATCH its place (TP4_FITQ, 256K, the static pool), on the least memory at
 * which the ladder gives the rung of the experts' rotation without that program. A count of six under
 * concurrency=balanced (focus=decode): a later rung is given, which holds it beside the program and leaves BATCH as
 * much; with the command's own --wide_rows no other rung may stand, and none is given while the program is kept. With
 * the program's memory more it is the rotation's again. At max that rung, whose prompt steps are as wide, yields its
 * tie to BATCH where it holds its sessions only without the program. */
#define TOGETHER_WORD "--exl3_expert_rotation=3"
struct together_start {
	const char *slots, *focus;
	const char *word; /* the command's own; NULL: none */
	bool is_beside; /* a later rung holds the count beside the program */
};
struct together_try {
	uint64_t kept;
	uint32_t *homes;
	uint32_t *most_out; /* NULL: the count given */
};

static const char *together_rung(const struct together_try *run, uint32_t mib)
{
	struct program_limits limits = options_limits();
	second_cards(mib);
	return fit_rung_held(&limits, run->kept, run->homes,
			     served_arguments->explicit_count,
			     served_arguments->explicit_values,
			     served_arguments->selected[AXIS_FOCUS_VALUE],
			     run->most_out != NULL ? 1u :
						     limits.session_capacity,
			     1u, run->most_out);
}

static bool together_rotates(const char *rung)
{
	return rung != NULL && strstr(rung, TOGETHER_WORD) != NULL;
}

static bool together_passed(const struct together_start *start)
{
	const char *const knobs[] = { "--context_tokens=262144", start->slots,
				      start->focus, start->word, NULL };
	uint32_t most = 0;
	struct together_try run = { 0 };
	const bool opened = tables_open("--placement=tp4_fitq", knobs,
					DS41F_TP4_RANKS, false,
					DS41F_TEST_MODEL_V41_CHANGE_EXL3);
	run.homes = opened ? calloc(pack_header_of(pack)->unit_count,
				    sizeof(*run.homes)) :
			     NULL;
	if (run.homes == NULL)
		return false;
	run.kept = (uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	run.most_out = session_slots_max ? &most : NULL;
	uint32_t refused = SWEEP_LEAST_MIB,
		 edge = SWEEP_LEAST_MIB + SWEEP_STEPS * SWEEP_STEP_MIB;
	while (edge - refused > 1u) {
		const uint32_t mib = refused + (edge - refused) / SWEEP_HALVES;
		if (together_rotates(together_rung(&run, mib)))
			edge = mib;
		else
			refused = mib;
	}
	second_rows_keep(served_arguments);
	bool passed = second_rows_kept == !session_slots_max;
	const char *rung = together_rung(&run, edge);
	passed = passed && (session_slots_max ?
				    fit_rung_yields_tie(rung) :
				    !together_rotates(rung) &&
					    (rung != NULL) == start->is_beside);
	rung = together_rung(&run, edge + SECOND_ROOM_MIB);
	passed = passed && together_rotates(rung) &&
		 !(session_slots_max && fit_rung_yields_tie(rung));
	(void)printf("TOGETHER %s %s: the rotation's rung from %" PRIu32
		     " MiB%s\n",
		     start->slots, start->word != NULL ? start->word : "-",
		     edge, passed ? "" : ": FAILED");
	free(run.homes);
	(void)fflush(stdout);
	return passed;
}

static bool together_cases(void)
{
	static const struct together_start starts[] = {
		{ "--session_slots=6", "--focus=decode", NULL, true },
		{ "--session_slots=6", "--focus=decode", "--wide_rows=1024",
		  false },
		{ "--session_slots=max", "--focus=balanced", "--wide_rows=2048",
		  false }
	};
	bool passed = true;
	for (size_t start = 0; start < sizeof(starts) / sizeof(starts[0]);
	     start++) {
		(void)fflush(stdout);
		const pid_t child = fork();
		if (child == 0)
			_exit(together_passed(&starts[start]) ? 0 : 1);
		passed = child_passed(child) && passed;
	}
	return passed;
}

/* --rows' default second program costs no session at --session_slots=max: around the least memory at which a start's
 * own settings hold sessions, or at which it keeps their prompt rows (no --wide_rows in its rung), the default start
 * serves as many as one that counts the program (--rows=8,6 given), whose rung may be a later one. */
#define COST_STEP_MIB 8u
enum cost_edge { COST_SETTINGS, COST_WIDE };
struct cost_start {
	const char *placement, *pool, *focus;
	enum cost_edge edge;
};

static struct start_end cost_end(uint32_t *homes, uint32_t mib, bool is_given)
{
	static const int64_t none[ORACLES] = { 0 };
	second_cards(mib);
	step_rows[1] = SECOND_ROWS;
	second_rows_left_out = 0;
	second_rows_given = is_given;
	const struct start_end end = start_end_of(
		homes, (uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB,
		none, false);
	second_rows_given = false;
	return end;
}

/* A rung taken at as many sessions as the settings hold without the program: the line gives that count, and says so */
static bool cost_line_passed(void)
{
	static const char expected[] =
		"session slots: max: 1 session(s) of 262144 tokens at this command's settings (only without --rows' "
		"second program); 1 with --wide_rows=1024 ";
	char *line = NULL;
	size_t bytes = 0;
	FILE *const stream = open_memstream(&line, &bytes);
	if (stream == NULL)
		return false;
	fit_rung_report(stream, "--wide_rows=1024", 1u, 1u,
			options_limits().context_token_limit);
	const bool passed = fclose(stream) == 0 &&
			    strncmp(line, expected, sizeof(expected) - 1u) == 0;
	(void)printf("COST LINE %s: %s", passed ? "passed" : "FAILED", line);
	free(line);
	return passed;
}

static bool cost_passed(const struct cost_start *start)
{
	const char *const knobs[] = { start->pool, "--context_tokens=262144",
				      start->focus, "--session_slots=max",
				      NULL };
	uint32_t *const homes = tables_open(start->placement, knobs,
					    DS41F_TP4_RANKS, false,
					    DS41F_TEST_MODEL_V41_CHANGE_EXL3) ?
					calloc(pack_header_of(pack)->unit_count,
					       sizeof(*homes)) :
					NULL;
	if (homes == NULL)
		return false;
	uint32_t refused = SWEEP_LEAST_MIB,
		 edge = SWEEP_LEAST_MIB + SWEEP_STEPS * SWEEP_STEP_MIB;
	while (edge - refused > 1u) {
		const uint32_t mib = refused + (edge - refused) / SWEEP_HALVES;
		const struct start_end end = cost_end(homes, mib, false);
		const bool holds =
			start->edge == COST_SETTINGS ?
				end.at_settings != 0u :
				end.sessions != 0u &&
					(end.rung == NULL ||
					 strstr(end.rung, "--wide_rows=") ==
						 NULL);
		if (holds)
			edge = mib;
		else
			refused = mib;
	}
	const uint32_t room = (uint32_t)SECOND_ROOM_MIB;
	bool passed = cost_line_passed();
	for (uint32_t mib = edge - room; mib <= edge + room;
	     mib += COST_STEP_MIB) {
		const uint32_t given = cost_end(homes, mib, true).sessions,
			       served = cost_end(homes, mib, false).sessions;
		const bool costs = served < given;
		(void)printf("COST %s %s %s: %" PRIu32 " MiB, edge %" PRIu32
			     ": %" PRIu32 " sessions, %" PRIu32
			     " beside the program%s\n",
			     start->placement, start->pool, start->focus, mib,
			     edge, served, given, costs ? ": FAILED" : "");
		passed = passed && !costs;
	}
	free(homes);
	(void)fflush(stdout);
	return passed;
}

/* The starts side by side, each in a process of its own */
static bool cost_cases(void)
{
	static const char fitq[] = "--placement=tp4_fitq",
			  exl3[] = "--placement=tp4_exl3",
			  elastic[] = "--session_pool=elastic",
			  fixed[] = "--session_pool=static",
			  decode[] = "--focus=decode",
			  even[] = "--focus=balanced";
	static const struct cost_start starts[] = {
		{ fitq, elastic, decode, COST_WIDE },
		{ fitq, fixed, even, COST_WIDE },
		{ fitq, fixed, even, COST_SETTINGS },
		{ exl3, elastic, decode, COST_WIDE }
	};
	pid_t children[sizeof(starts) / sizeof(starts[0])];
	bool passed = true;
	(void)fflush(stdout);
	for (size_t start = 0; start < sizeof(starts) / sizeof(starts[0]);
	     start++) {
		children[start] = fork();
		if (children[start] == 0)
			_exit(cost_passed(&starts[start]) ? 0 : 1);
	}
	for (size_t start = 0; start < sizeof(starts) / sizeof(starts[0]);
	     start++)
		passed = child_passed(children[start]) && passed;
	return passed;
}

/* The rung the elastic pool's ladder gives at 1M beside a word the command gives, the rungs weighed for the most
 * sessions (no BATCH oracle holds any): one whose rows the word stands beside, so that the rerun, the command's words
 * with the rung's, is not refused by its parse. A case without the word shows the rung the word forbids. */
enum given_knob { GIVEN_POOL, GIVEN_CONTEXT, GIVEN_CONCURRENCY, GIVEN_FIXED };
struct given_case {
	const char *concurrency;
	const char *
		rotation; /* 0: the ladder's narrower rungs alone; NULL: not given */
	const char *word; /* NULL: none */
	const char *rung;
};

static bool given_open(const struct given_case *given, char *rung_words)
{
	const char *knobs[FIT_MOST_KNOBS + 1u] = {
		[GIVEN_POOL] = "--session_pool=elastic",
		[GIVEN_CONTEXT] = "--context_tokens=1048576",
		[GIVEN_CONCURRENCY] = given->concurrency
	};
	size_t count = GIVEN_FIXED;
	if (given->rotation != NULL)
		knobs[count++] = given->rotation;
	if (given->word != NULL)
		knobs[count++] = given->word;
	for (char *word = rung_words;
	     count < FIT_MOST_KNOBS && word != NULL && *word != '\0';) {
		char *const end = strchr(word, '\n');
		knobs[count++] = word;
		if (end != NULL)
			*end = '\0';
		word = end != NULL ? end + 1 : NULL;
	}
	return tables_open("--placement=tp4_fitq", knobs, DS41F_TP4_RANKS,
			   false, DS41F_TEST_MODEL_V41_CHANGE_EXL3);
}

static bool given_case_passed(const struct given_case *given)
{
	char *const rung = mmap(NULL, FIT_RUNG_BYTES, PROT_READ | PROT_WRITE,
				MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (rung == MAP_FAILED)
		return false;
	(void)fflush(stdout);
	pid_t child = fork();
	if (child == 0) {
		uint32_t *const homes =
			given_open(given, NULL) ?
				calloc(pack_header_of(pack)->unit_count,
				       sizeof(*homes)) :
				NULL;
		const int64_t unheld[ORACLES] = { 0 };
		cards_describe(free_bytes_of_card);
		const struct program_limits limits = options_limits();
		uint32_t most = 0;
		const char *const words =
			homes == NULL ?
				NULL :
				fit_rung_held(
					&limits,
					(uint64_t)card_memory_kept_free_mib *
						BYTES_PER_MIB,
					homes, served_arguments->explicit_count,
					served_arguments->explicit_values, NULL,
					1u,
					fit_rungs_enough(served_arguments,
							 &limits, unheld),
					&most);
		(void)snprintf(rung, FIT_RUNG_BYTES, "%s",
			       words != NULL ? words : "");
		_exit(words != NULL && most > 1u ? 0 : 1);
	}
	bool passed = child_passed(child) && strcmp(rung, given->rung) == 0;
	if (!passed)
		(void)printf("GIVEN %s %s: rung %s, not %s\n",
			     given->concurrency,
			     given->word != NULL ? given->word : "alone", rung,
			     given->rung);
	(void)fflush(stdout);
	child = fork();
	if (child == 0)
		_exit(given_open(given, rung) ? 0 : 1);
	if (!child_passed(child)) {
		(void)printf("GIVEN %s %s: its rung's rerun is refused\n",
			     given->concurrency,
			     given->word != NULL ? given->word : "alone");
		passed = false;
	}
	(void)munmap(rung, FIT_RUNG_BYTES);
	return passed;
}

static bool given_cases(void)
{
	static const char by_layer[] = "--exl3_expert_rotation=3",
			  narrow[] = "--exl3_expert_rotation=3\n"
				     "--wide_rows=1024\n"
				     "--tp_router_gather_rows=512",
			  wide_tail[] = "--wide_rows=1024\n"
					"--tp_replicated_embedding=0",
			  narrowest[] = "--wide_rows=512\n"
					"--tp_replicated_embedding=0",
			  single[] = "--concurrency=single",
			  balanced[] = "--concurrency=balanced",
			  unrotated[] = "--exl3_expert_rotation=0";
	static const struct given_case cases[] = {
		{ single, NULL, NULL, narrow },
		{ single, NULL, "--prefill_decode_rows=2048", by_layer },
		{ single, NULL, "--prefill_chunk_rows=2048", by_layer },
		{ single, NULL, "--prefill_decode_rows=1024", narrow },
		{ single, unrotated, NULL, narrowest },
		{ single, unrotated, "--prefill_tail_rows=128", wide_tail },
		{ single, unrotated, "--prefill_front_tail=1", wide_tail },
		{ single, unrotated, "--prefill_tail_rows=0", narrowest },
		{ balanced, NULL, NULL, narrow },
		{ balanced, NULL, "--prefill_decode_rows=2048", by_layer },
		{ balanced, NULL, "--prefill_chunk_rows=2048", by_layer },
		{ balanced, unrotated, NULL, narrowest },
		{ balanced, unrotated, "--prefill_tail_rows=128", wide_tail }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		passed = given_case_passed(&cases[index]) && passed;
	return passed;
}

int main(int argument_count, char **arguments)
{
	(void)setvbuf(stdout, NULL, _IOLBF, 0);
	if (argument_count == 1) {
		/* TP4_FITQ's first narrower rung (ds41f_splits.c), beside it the lane dropped, its arenas with one */
		const char *const narrower_rung[] = {
			"--exl3_expert_rotation=3", "--wide_rows=1024",
			"--tp_router_gather_rows=512", NULL
		};
		const char *const narrower_spared[] = {
			"--exl3_expert_rotation=3", "--wide_rows=1024",
			"--tp_router_gather_rows=512", "--decode_lane=0", NULL
		};
		const char *const narrower_lane[] = {
			"--exl3_expert_rotation=3", "--wide_rows=1024",
			"--tp_router_gather_rows=512", "--decode_lane=2", NULL
		};
		/* the token embedding and every key on the cards, but for saving_case and plain_cases: the parts are a
		 * card's own */
		ds41f_tp_embedding_in_host = DS41F_SAVING_NEVER;
		ds41f_tp_index_key_shares = DS41F_SAVING_NEVER;
		const bool passed =
			cold_starts() && tie_cases() &&
			saving_case(DS41F_SAVING_NEVER, DS41F_SAVING_NEVER) &&
			saving_case(DS41F_SAVING_FITTED, DS41F_SAVING_NEVER) &&
			saving_case(DS41F_SAVING_NEVER, DS41F_SAVING_FITTED) &&
			saving_case(DS41F_SAVING_FITTED, DS41F_SAVING_FITTED) &&
			plain_cases() &&
			tables_case("--placement=tp4_pro", NULL,
				    DS41F_TP2_PROGRAM_CARDS, true,
				    DS41F_TEST_MODEL_V41_CHANGE_NONE) &&
			tables_case("--placement=tp4_pro",
				    "--tp_attention_owner=1",
				    DS41F_TP2_PROGRAM_CARDS, true,
				    DS41F_TEST_MODEL_V41_CHANGE_NONE) &&
			tables_case("--placement=tp4_exl3", NULL,
				    DS41F_TP4_RANKS, false,
				    DS41F_TEST_MODEL_V41_CHANGE_EXL3) &&
			tables_case("--placement=tp4_exl3",
				    "--attention_pool_fp4=1", DS41F_TP4_RANKS,
				    false, DS41F_TEST_MODEL_V41_CHANGE_EXL3) &&
			tables_case("--placement=tp4_exl3",
				    "--index_keys_fp4=1", DS41F_TP4_RANKS,
				    false, DS41F_TEST_MODEL_V41_CHANGE_EXL3) &&
			tables_case("--placement=tp4_exl3",
				    "--tp_index_key_shares=1", DS41F_TP4_RANKS,
				    false, DS41F_TEST_MODEL_V41_CHANGE_EXL3) &&
			tables_case("--placement=tp4_fitq", "--tp_images=1",
				    DS41F_TP4_RANKS, false,
				    DS41F_TEST_MODEL_V41_CHANGE_EXL3) &&
			tables_case("--placement=tp4_fitq", "--rows=8,6",
				    DS41F_TP4_RANKS, false,
				    DS41F_TEST_MODEL_V41_CHANGE_EXL3) &&
			rung_case("--placement=tp4_fitq", narrower_rung,
				  narrower_rung, 0u, DS41F_TP4_RANKS,
				  DS41F_TEST_MODEL_V41_CHANGE_EXL3) &&
			rung_case("--placement=tp4_fitq", narrower_rung,
				  narrower_spared, TEST_DECODE_LANE,
				  DS41F_TP4_RANKS,
				  DS41F_TEST_MODEL_V41_CHANGE_EXL3) &&
			rung_case("--placement=tp4_fitq", narrower_lane,
				  narrower_rung, TEST_DECODE_LANE,
				  DS41F_TP4_RANKS,
				  DS41F_TEST_MODEL_V41_CHANGE_EXL3) &&
			plan_released_case() && spare_case(NULL) &&
			spare_case("--head_screen=1") && route_cases() &&
			second_cases() && together_cases() && cost_cases() &&
			most_cases() && narrower_cases() && thin_cases() &&
			weighed_cases() && start_cases() && given_cases() &&
			rerun_cases() && few_cases() && kept_cases() &&
			unheld_cases() && floor_cases() && floor_starts() &&
			sweep_cases();
		(void)printf("ds41f_tp_session_fit_test %s\n",
			     passed ? "passed" : "FAILED");
		return passed ? EXIT_SUCCESS : EXIT_FAILURE;
	}
	const char *const prefix = "--card_free_mib=";
	if (argument_count < FIT_REAL_ARGUMENTS ||
	    argument_count > FIT_REAL_ARGUMENTS + (int)FIT_MOST_KNOBS ||
	    (strcmp(arguments[FIT_ARGUMENT_PLACEMENT], "--placement=tp4_pro") !=
		     0 &&
	     strcmp(arguments[FIT_ARGUMENT_PLACEMENT],
		    "--placement=tp4_exl3") != 0 &&
	     strcmp(arguments[FIT_ARGUMENT_PLACEMENT],
		    "--placement=tp4_a4nx") != 0 &&
	     strcmp(arguments[FIT_ARGUMENT_PLACEMENT],
		    "--placement=tp4_fitq") != 0) ||
	    strncmp(arguments[FIT_ARGUMENT_FREE], prefix, strlen(prefix)) !=
		    0) {
		(void)fprintf(
			stderr,
			"usage: ds41f_tp_session_fit_test --placement=tp4_pro|tp4_exl3|tp4_a4nx|tp4_fitq "
			"--card_free_mib=N,N,... <tables> <pack> [--knob=value ...]\n");
		return FIT_WRONG_USAGE;
	}
	pro_last = strcmp(arguments[FIT_ARGUMENT_PLACEMENT],
			  "--placement=tp4_pro") == 0;
	const uint32_t split_cards = pro_last ? DS41F_TP2_PROGRAM_CARDS :
						DS41F_TP4_RANKS;
	card_count = split_cards;
	if (!free_memory_parse(arguments[FIT_ARGUMENT_FREE] + strlen(prefix)) ||
	    !serve_open(arguments[FIT_ARGUMENT_PLACEMENT],
			arguments[FIT_ARGUMENT_TABLES],
			arguments[FIT_ARGUMENT_PACK],
			(uint32_t)(argument_count - FIT_REAL_ARGUMENTS),
			arguments + FIT_REAL_ARGUMENTS)) {
		(void)fprintf(
			stderr,
			"ds41f_tp_session_fit_test: the serve or its pack does not open\n");
		return EXIT_FAILURE;
	}
	return fit_report(arguments[FIT_ARGUMENT_PLACEMENT], split_cards) ?
		       EXIT_SUCCESS :
		       EXIT_FAILURE;
}
