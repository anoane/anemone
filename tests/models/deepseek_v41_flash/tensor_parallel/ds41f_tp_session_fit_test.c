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
 *     the sessions (checked), so a card holds (budget - fixed) / growth, a BATCH serve at most its 8 (its budget
 *     also less its step graphs, DS41F_TP_BATCH_GRAPH_BYTES of its rows; TP4_FITQ's thin ones by
 *     ds41f_tp_reserved_bytes). tensor_plan_fit from one more, on the
 *     cards' budgets, must resolve to it. A knob --context_tokens=N gives the fit at that context;
 *     --concurrency=multiple the split's BATCH set's.
 *   - Without arguments, as `make check` runs it: the same on the model's tables (ds41f_test_pack.h) at production's
 *     free memory, where each arena must be its fixed part plus N times its per-session growth, and that growth must
 *     be at least the per-session attention state the plan names, each pool in --attention_pool_fp4's format; TP4_PRO
 *     also with --tp_attention_owner=1, where each CMP keeps only its attention group's state, TP4_EXL3 also with
 *     --attention_pool_fp4=1 and with --index_keys_fp4=1, TP4_FITQ with --tp_images=1 (the line "images:" serve's
 *     start prints: the sessions that fit with and without them, the encoder's card and what stays free there); a fit
 *     ladder's rung is taken on cards that just hold its rerun, whose most is then its two (rung_case), beside it an
 *     axis set's decode lane dropped where those cards hold the rung without the lane's areas and kept where they
 *     hold them; concurrency=balanced's route at --session_slots=max where only the ladder holds a session, the
 *     rung's or BATCH's (route_cases); and TP4_FITQ's sessions on the elastic pool over the cards' free memory, which
 *     never fall as it grows but once, to BATCH's eight by concurrency=balanced (sweep_cases); and a count tried
 *     after the run's plan is made, which releases that plan (plan_released_case).
 */
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>

#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/runtime/scheduler/serving_cursor.h"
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
#define FIT_OPTION_BYTES 128u
#define FIT_MOST_KNOBS 8u /* knobs a real-pack run takes beside the serve */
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
#define FIT_MIB(bytes) ((double)(bytes) / (double)BYTES_PER_MIB)

static uint64_t free_bytes_of_card[BACKEND_MAXIMUM_CARDS];
static const struct axis_arguments_record *
	served_arguments; /* the serve's words: its fit ladder skips a rung whose keys they give */

/* What the TP plan keeps out of a card's free memory besides the kept-free memory (ds41f_tp_reserved_bytes): the
 * backend's reserve, a TP4_EXL3 BATCH serve's step graphs, TP4_FITQ's thin ones (images on TP4_FITQ: the same) */
static uint64_t fit_reserved_bytes(void)
{
	const bool batch = batch_rows[0] != 0;
	return ds41f_tp_reserved_bytes(
		BACKEND_CUDA_MEMORY_RESERVED_BYTES,
		batch && ds41f_original_batch == 0 ?
			DS41F_TP_BATCH_GRAPH_BYTES(effective_row_capacity()) :
			0u,
		!batch && step_graphs != 0 &&
				(session_pool != 0 ||
				 gpu_splits[execution_placement].fitq_map) ?
			ds41f_tp_thin_graph_bytes(
				effective_row_capacity(),
				options_limits().context_token_limit) :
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
			view->pool_session_bytes[layer] ==
				view->key_session_bytes[layer] /
					DS41F_KEY_ENTRY_BYTES(
						ds41f_index_keys_fp4) *
					DS41F_POOL_ENTRY_BYTES(
						ds41f_attention_pool_fp4);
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
	for (uint32_t card = 0; made && card < card_count; card++)
		parts[card] = card_parts_of(card);
	plan_release();
	return made;
}

/* The split's no-axis serve, parsed and opened as the cli does; its pack is the cli's pack. */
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
	struct storage_reader *opened = NULL;
	served_arguments = &expanded;
	if (!axis_expand((int)count, arguments, &expanded) ||
	    !parse_arguments(expanded.count, expanded.values))
		return false;
	storage_exl3_read_mode(EXL3_READS_DROPPED);
	const struct storage_operations_record *const storage = pack_storage();
	return storage->reader_open(copy_paths, copy_count, &opened) ==
		       STATUS_OK &&
	       pack_open_entry(storage, opened, &pack) == STATUS_OK;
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
	/* a BATCH serve holds at most its round table's sessions (slots_most) */
	if (batch_serving() && most > STEP_BATCH_MAXIMUM_SESSIONS)
		most = STEP_BATCH_MAXIMUM_SESSIONS;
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
static bool tables_open(const char *placement, const char *const *knobs,
			uint32_t split_cards, bool pro,
			enum ds41f_test_model_v41_change_kind kind)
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
	const struct ds41f_test_model_v41_change change = { .kind = kind };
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

/* concurrency=balanced at --session_slots=max where thin steps hold no session (cli_fit.c batch_oracle_over_rung):
 * the fit ladder's rung against the BATCH fit oracles (answers in enum oracle_kind's order: wide rows, the set's,
 * the fallback knobs at wide rows, at the set's; -1: none), BATCH's most 8; the route of the most sessions, a tie the
 * rung's (its wider prompt steps: hybrid 512K at --session_slots=2 each, a 50K first token 13.2 s against BATCH's
 * 15.1), BATCH at least 2. First the cells of 1214's maps whose thin steps hold no session, with the rungs and oracles
 * v0.0.16's route printed (fit matrix of rnd/v016 b0d49231, 21 Dec 2026), then the rule's own cases. */
struct route_case {
	const char *name;
	int64_t held[ORACLES];
	uint32_t rung_sessions;
	bool most_sessions;
	uint32_t taken;
};

static bool route_cases(void)
{
	static const struct route_case cases[] = {
		/* static pool, 512K, both maps: the rotation rung 2; BATCH 1 at 2,048 rows, 2 at its own, with its
		 * fallback knobs 2 and 3: the fallback's 3 */
		{ "static 512K", { 1, 2, 2, 3 }, 2u, true, ORACLE_FALLBACK },
		/* K3, elastic pool, 1M: the rung 5; BATCH 0 and 5, with its fallback knobs 6 and 8: the fallback's 8 */
		{ "K3 elastic 1M", { 0, 5, 6, 8 }, 5u, true, ORACLE_FALLBACK },
		/* hybrid, elastic pool, 1M: the rung 4; BATCH 0 and 4, with its fallback knobs 5 and 8 */
		{ "hybrid elastic 1M",
		  { 0, 4, 5, 8 },
		  4u,
		  true,
		  ORACLE_FALLBACK },
		/* K3, elastic pool, 512K (the hybrid's set at 2,048 rows: 3): the rung 11, above BATCH's 8 */
		{ "elastic 512K", { 4, 8, 8, 8 }, 11u, true, ORACLES },
		/* static pool, 1M, both maps: the rung 1, BATCH 1 at most */
		{ "static 1M", { 0, 1, 1, 1 }, 1u, true, ORACLES },
		/* the rule: a tie, the rung's; fewer, the rung's; the earlier of equals; BATCH 2 over a rung of 1 */
		{ "a tie", { 2, 2, 2, 2 }, 2u, true, ORACLES },
		{ "fewer", { 3, 3, 3, 3 }, 4u, true, ORACLES },
		{ "the earlier of equals",
		  { 4, 5, 6, 6 },
		  5u,
		  true,
		  ORACLE_FALLBACK_WIDE },
		{ "BATCH 2 over 1",
		  { 0, 0, 2, 2 },
		  1u,
		  true,
		  ORACLE_FALLBACK_WIDE },
		/* no oracle answered: the rung's */
		{ "no answers", { -1, -1, -1, -1 }, 2u, true, ORACLES },
		/* a split without batch_most_sessions: the first that holds more than the rung */
		{ "first holds", { 3, 3, 4, 4 }, 2u, false, ORACLE_WIDE },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const uint32_t taken = batch_oracle_over_rung(
			cases[index].held, cases[index].rung_sessions,
			FIT_MOST_SESSIONS, cases[index].most_sessions);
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

/* --session_slots=max whose thin steps hold sessions (cli_fit.c rung_to_beat): what the fit ladder's rung must hold
 * more than, UINT32_MAX for no rung. The cells are 1214's by the engine's own fit with more free memory a card (22
 * Dec 2026): before the rule a start whose own settings held one session kept it, or took BATCH's, where the same start
 * with less memory held none and served the rung's. */
struct thin_case {
	const char *name;
	uint32_t thin;
	bool batch_next;
	int64_t batch_sessions;
	bool is_weighed;
	uint32_t to_beat;
};

static bool thin_cases(void)
{
	static const struct thin_case cases[] = {
		/* K3, 512K, concurrency=single, 100 MiB more: thin steps 1, the rung 2 */
		{ "single 512K", 1u, false, 0, true, 1u },
		/* no BATCH next, whatever thin steps hold: more than theirs */
		{ "no BATCH", 5u, false, 0, true, 5u },
		/* K3, 256K, concurrency=single: thin steps 1, the rung 5: below the split's context one session at
		 * full speed stays */
		{ "single 256K", 1u, false, 0, false, UINT32_MAX },
		/* K3, elastic pool, 512K, 550 MiB more: thin steps 1, BATCH 8, the rung 14 */
		{ "elastic 512K", 1u, true, 8, true, 8u },
		{ "elastic 512K, two", 2u, true, 8, true, 8u },
		/* static pool, 512K: thin steps 1, BATCH 3, the rung 2 (BATCH's three stay) */
		{ "static 512K", 1u, true, 3, true, 3u },
		/* hybrid, elastic pool, 256K: thin steps 1, BATCH 8 steps them together, the rung's 15 run one at a
		 * time: BATCH stays */
		{ "elastic 256K", 1u, true, 8, false, UINT32_MAX },
		/* BATCH's oracle gave no answer: more than thin steps' */
		{ "no answer", 1u, true, -1, true, 1u },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const uint32_t to_beat = rung_to_beat(
			cases[index].thin, cases[index].batch_next,
			cases[index].batch_sessions, cases[index].is_weighed);
		if (to_beat != cases[index].to_beat) {
			(void)printf("THIN %s: %" PRIu32 ", not %" PRIu32 "\n",
				     cases[index].name, to_beat,
				     cases[index].to_beat);
			passed = false;
		}
	}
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

/* The sessions of a TP4_FITQ serve at --session_slots=max on the elastic pool over the cards' free memory, every card's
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
	const char *context;
	const char *concurrency;
	enum ds41f_test_model_v41_change_kind map;
	uint32_t falls; /* balanced's one: nine sessions one at a time become BATCH's eight together */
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

/* The sessions a serve resolves to on the cards described, by run_program's steps (cli_run.c): its plan's fit, the
 * ladder where it holds none, the ladder over it where it holds some, balanced's BATCH rerun (batch: its oracles') */
static uint32_t sweep_sessions(uint32_t *homes, uint64_t kept,
			       const int64_t batch[ORACLES])
{
	const struct axis_arguments_record *const given = served_arguments;
	const bool balanced = given->batch_auto != NULL;
	struct program_limits limits = options_limits();
	const result_status planned = tensor_plan_fit(
		&limits, kept, homes, tensor_served_sessions(&limits));
	const uint32_t fitted = limits.session_capacity,
		       enough = fit_rungs_enough(given, &limits, batch);
	uint32_t rung_sessions = 0, spared_from = 0, kind = ORACLES;
	const char *rung = fit_rung_for(planned, fitted, &limits, kept, homes,
					given, enough, &rung_sessions,
					&spared_from);
	if (rung != NULL && balanced) {
		kind = batch_oracle_over_rung(batch, rung_sessions,
					      STEP_BATCH_MAXIMUM_SESSIONS,
					      true);
	} else if (rung == NULL && planned == STATUS_OK) {
		const uint32_t together = fitted < STEP_BATCH_MAXIMUM_SESSIONS ?
						  fitted :
						  STEP_BATCH_MAXIMUM_SESSIONS;
		if (balanced)
			(void)batch_oracle_best(
				batch,
				together > AXIS_BATCH_AUTO_LEAST_SESSIONS ?
					together - 1u :
					AXIS_BATCH_AUTO_LEAST_SESSIONS - 1u,
				&kind);
		rung = fit_rung_over(
			rung_to_beat(fitted, kind != ORACLES,
				     kind != ORACLES ? batch[kind] : 0, true),
			&limits, kept, homes, given, enough, &rung_sessions);
		kind = rung != NULL ? ORACLES : kind;
	}
	plan_release();
	return kind != ORACLES	    ? (uint32_t)batch[kind] :
	       rung != NULL	    ? rung_sessions :
	       planned == STATUS_OK ? fitted :
				      0u;
}

/* The serve's sessions over the memory: none fewer than at a step below but the case's fall */
static bool sweep_serve(const struct sweep_case *swept, uint32_t *homes,
			uint64_t kept, const struct sweep_record *record)
{
	uint32_t before = 0, falls = 0;
	bool passed = true;
	for (uint32_t step = record->edges[SWEEP_EDGE_FIRST] - SWEEP_MARGIN;
	     step <= record->edges[SWEEP_EDGE_LAST] + SWEEP_MARGIN;
	     step = sweep_next(step, record->edges)) {
		sweep_cards(step);
		const uint32_t sessions =
			sweep_sessions(homes, kept, record->batch[step]);
		if (sessions < before) {
			falls++;
			passed = passed &&
				 before == STEP_BATCH_MAXIMUM_SESSIONS + 1u &&
				 sessions == STEP_BATCH_MAXIMUM_SESSIONS;
		}
		if (sessions != before)
			(void)printf("SWEEP %s %s: %" PRIu32 " MiB, %" PRIu32
				     " sessions%s\n",
				     swept->context, swept->concurrency,
				     SWEEP_LEAST_MIB + step * SWEEP_STEP_MIB,
				     sessions,
				     sessions < before ? ", fewer" : "");
		before = sessions;
	}
	return passed && before != 0u && falls == swept->falls;
}

/* One part of a case, in a process of its own (pristine cli state) */
static bool sweep_part(const struct sweep_case *swept, uint32_t part,
		       struct sweep_record *record)
{
	const bool batch =
		strcmp(swept->concurrency, "--concurrency=multiple") == 0;
	const uint32_t oracle = part - SWEEP_ORACLES; /* an oracle's part */
	const char *const knobs[] = { "--session_pool=elastic", swept->context,
				      swept->concurrency,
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
		    swept->falls == 0u)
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
	static const struct sweep_case cases[] = {
		{ "--context_tokens=1048576", "--concurrency=single",
		  DS41F_TEST_MODEL_V41_CHANGE_EXL3, 0u },
		{ "--context_tokens=1048576", "--concurrency=multiple",
		  DS41F_TEST_MODEL_V41_CHANGE_EXL3, 0u },
		{ "--context_tokens=1048576", "--concurrency=balanced",
		  DS41F_TEST_MODEL_V41_CHANGE_EXL3, 1u },
		{ "--context_tokens=524288", "--concurrency=single",
		  DS41F_TEST_MODEL_V41_CHANGE_HYBRID, 0u },
		{ "--context_tokens=524288", "--concurrency=balanced",
		  DS41F_TEST_MODEL_V41_CHANGE_HYBRID, 1u }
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
		const bool passed =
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
			tables_case("--placement=tp4_fitq", "--tp_images=1",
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
			plan_released_case() && route_cases() && thin_cases() &&
			given_cases() && sweep_cases();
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
