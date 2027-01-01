/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_fit.c: the fits: prompt token ids, row capacity, limits, slots, sessions and context, the TP plan's fit.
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
#include "engine/runtime/placement/session_fit.h"
#include "cli_stats_client.h"
#include "cli_policy.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "cli_model_folder.h"
#include "models/model_registry.h"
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

#include "cli_state.h"
#include "models/model_tensor.h"
#include "models/model_encoder.h"
#include "models/model_head_offload.h"

/* Explicit token input is a complete JSON uint32 array, with one context slot
 * left for generation. Tokenization and chat rendering are not applied. */
MUST_CHECK result_status prompt_token_ids_parse(const char *text,
						size_t byte_count,
						uint32_t vocabulary_size,
						uint32_t *token_ids_out,
						uint32_t token_capacity,
						uint32_t *token_count_out)
{
	struct json_value document = { 0 }, value = { 0 };
	if (text == NULL || vocabulary_size == 0 || token_ids_out == NULL ||
	    token_count_out == NULL || token_capacity <= 1u ||
	    json_read_document(text, byte_count, &document) !=
		    JSON_DOCUMENT_VALID ||
	    document.text[document.begin] != '[')
		return STATUS_INVALID_ARGUMENT;
	size_t cursor = document.begin;
	uint32_t count = 0;
	while (json_next(document, &cursor, NULL, &value)) {
		uint32_t token_id = 0;
		for (size_t offset = value.begin; offset < value.end;
		     offset++) {
			const char digit = value.text[offset];
			if (digit < '0' || digit > '9')
				return STATUS_INVALID_ARGUMENT;
			const uint32_t part = (uint32_t)(digit - '0');
			if (token_id > (UINT32_MAX - part) / DECIMAL_BASE)
				return STATUS_INVALID_ARGUMENT;
			token_id = token_id * DECIMAL_BASE + part;
		}
		if (token_id >= vocabulary_size)
			return STATUS_INVALID_ARGUMENT;
		if (count >= token_capacity - 1u)
			return STATUS_UNSUPPORTED;
		token_ids_out[count++] = token_id;
	}
	if (count == 0)
		return STATUS_INVALID_ARGUMENT;
	*token_count_out = count;
	return STATUS_OK;
}

/* The device runs its fixed block even when the host verifies fewer rows. Admission and its program check share
 * this capacity; ordinary plans retain their original capacity. */
uint32_t effective_row_capacity(void)
{
	uint32_t rows = wide_rows > step_rows[0] ? wide_rows : step_rows[0];
	for (uint32_t index = 0; index < PROGRAM_BATCH_COSTS; index++)
		rows = batch_rows[index] > rows ? batch_rows[index] : rows;
	return speculative >= SPECULATIVE_DEVICE && draft_block > rows ?
		       draft_block :
		       rows;
}

/* The model's limits of the parsed options (run_program's, and the host tests'). */
struct program_limits options_limits(void)
{
	struct program_limits limits = {
		.context_token_limit = context_tokens,
		.row_capacity = effective_row_capacity(),
		.session_capacity = session_slots,
		.state_width = STATE_WIDTH_16,
		.linear_profile = (enum linear_profile_code)linear_profile,
		.linear_order = (enum linear_order_code)linear_order,
		.cmp_order = cmp_order,
		.draft_positions =
			speculative >= SPECULATIVE_DEVICE ? draft_block : 0,
		.image_rows = image_session_rows
	};
	model_options()->limits_words(&limits); /* its words */
	return limits;
}

/* What the open adds to the plan's arenas after plan_create (session_fit's plan_grown, so the fit sees the arenas
 * that are opened, and the program dumps'): the original head offload's shards on every card, and with banked heads a
 * bank for each pipeline step. Nothing else grows an arena between the plan and the open (run_program calls the
 * same two growths, each a named step). Each growth is a no-op when the run's --original_head_offload does not ask
 * for it. */
MUST_CHECK result_status head_shards_grown(struct model_plan *grown)
{
	return head_offload_mode() != 0 ?
		       model_head_offload()->shards_plan(grown, descriptions) :
		       STATUS_OK;
}

MUST_CHECK result_status head_banks_grown(struct model_plan *grown)
{
	return head_offload_banked() ?
		       model_head_offload()->banks_plan(grown, pipeline_steps) :
		       STATUS_OK;
}

MUST_CHECK result_status plan_grown(struct model_plan *grown_plan)
{
	const result_status status = head_shards_grown(grown_plan);
	return status == STATUS_OK ? head_banks_grown(grown_plan) : status;
}

/* The table's plan_create, the run's plan (plan): plan is set only when the plan is made. */
MUST_CHECK result_status plan_made(const struct pack_record *made_pack,
				   const struct load_layout *made_layout,
				   const struct program_limits *made_limits)
{
	struct model_plan *made = NULL;
	const result_status status = instance.operations->plan_create(
		made_pack, made_layout, made_limits, &made);
	if (status == STATUS_OK)
		plan = made;
	return status;
}

MUST_CHECK static result_status
tensor_plan_tried(const struct program_limits *limits, uint64_t kept_free_bytes,
		  uint32_t *unit_homes, bool without_images, bool second_thin,
		  bool second_optional,
		  const struct engine_option_values values)
{
	/* the elastic pool's budget (cli_engine_start.c's pool_attached): every slot's first step, STEP_POOL_SAFETY_MIB
	 * more kept free on each card and the split's least on the first */
	const bool elastic = session_pool != 0;
	const struct model_tensor_operations *const tensor = model_tensor();
	const struct model_tensor_request request = {
		.pack = pack,
		.descriptions = descriptions,
		.card_count = card_count,
		.limits = limits,
		.kept_free_bytes = kept_free_bytes +
				   (elastic ? (uint64_t)STEP_POOL_SAFETY_MIB *
						      BYTES_PER_MIB :
					      0),
		.values = &values,
		.storage = storage_operations,
		.reader = reader,
		.elastic_sessions = elastic,
		.without_images = without_images,
		.step_graphs = step_graphs != 0,
		.front_programs = tensor != NULL &&
				  tensor->front_prepare != NULL,
		.second_thin = second_thin,
		.second_optional = second_optional,
		.elastic_floor_tokens =
			elastic ? step_pool_first_reach(
					  session_pool_ahead,
					  limits->context_token_limit) :
				  0,
		.elastic_first_kept_bytes =
			elastic ? (uint64_t)model_options()
						  ->splits[execution_placement]
						  .card_free_mib_least *
					  BYTES_PER_MIB :
				  0
	};
	struct model_tensor *made = NULL;
	struct model_plan *canonical = NULL;
	const result_status status =
		tensor == NULL ?
			STATUS_UNSUPPORTED :
			tensor->create(&request, unit_homes, &made, &canonical);
	if (status == STATUS_OK) {
		tensor_model = made;
		plan = canonical;
	}
	return status;
}

MUST_CHECK result_status tensor_plan_prepare(const struct program_limits *limits,
					     uint64_t kept_free_bytes,
					     uint32_t *unit_homes)
{
	const bool second = step_rows[1] != 0;
	const bool optional = second && !second_rows_given && !second_rows_kept;
	result_status status = tensor_plan_tried(limits, kept_free_bytes,
						 unit_homes, false, second,
						 optional, engine_values());
	if (status == STATUS_OUT_OF_MEMORY && optional) {
		status = tensor_plan_tried(limits, kept_free_bytes, unit_homes,
					   false, false, false,
					   engine_values());
		if (status == STATUS_OK) {
			second_rows_left_out = step_rows[1];
			step_rows[1] = 0;
		}
	}
	return status;
}

/* A line where tensor_plan_prepare left --rows' second program out; the caller has the run that stays: a fit rung's or
 * BATCH's rerun plans anew */
void second_rows_report(uint32_t sessions)
{
	if (second_rows_left_out != 0)
		(void)printf("step rows: %" PRIu32
			     " alone, without the program of %" PRIu32
			     " rows: the cards hold %" PRIu32
			     " session(s) only without its step graphs\n",
			     step_rows[0], second_rows_left_out, sessions);
}

/* cli_state.h */
void second_rows_keep(const struct axis_arguments_record *arguments)
{
	second_rows_kept = arguments != NULL && arguments->batch_auto != NULL &&
			   !batch_serving() && !session_slots_max &&
			   session_slots >= AXIS_BATCH_AUTO_LEAST_SESSIONS &&
			   step_rows[1] != 0 && !second_rows_given;
}

struct model_tensor_facts tensor_facts(void)
{
	struct model_tensor_facts facts = { 0 };
	if (tensor_model != NULL)
		model_tensor()->facts(tensor_model, &facts);
	return facts;
}

#define FIT_BISECTION_PARTS 2u /* each trial halves what is left */

static uint32_t batch_menu_kept(uint32_t sessions,
				uint32_t rows[PROGRAM_BATCH_COSTS],
				uint32_t walks[PROGRAM_BATCH_COSTS],
				uint32_t prices[PROGRAM_BATCH_COSTS]);

/* The options a serve of so many sessions plans with: its BATCH menu as batch_menu_trim leaves it */
static struct engine_option_values trial_values(uint32_t sessions)
{
	struct engine_option_values values = engine_values();
	(void)batch_menu_kept(sessions, values.batch_rows,
			      values.batch_verifiers, values.batch_step_us);
	return values;
}

/* The TP model and its plan, where one is made: destroyed, none left */
static void tensor_plan_drop(void)
{
	if (tensor_model == NULL)
		return;
	model_tensor()->destroy(tensor_model);
	tensor_model = NULL;
	plan = NULL;
}

/* Whether limits' sessions fit, as session_fit says (STATUS_OUT_OF_MEMORY: they do not; any other refusal is the
 * placement's, the limits' or the plan's own); the TP plan is made, then released. --rows' second program counts only
 * where the user gave it or it is kept (second_rows_kept): a default one never costs a session (tensor_plan_prepare).
 * No plan is left, also none the run made before (the fit ladder's trials come after it): the caller makes that one
 * again. */
MUST_CHECK static result_status slots_fit(const struct slot_fit *fit,
					  const struct program_limits *limits)
{
	if (!tensor_placement_selected())
		return session_fit(fit->cards, limits);
	tensor_plan_drop();
	const result_status status = tensor_plan_tried(
		limits, fit->kept_free_bytes, fit->unit_homes,
		fit->without_images, second_rows_given || second_rows_kept,
		false, trial_values(limits->session_capacity));
	tensor_plan_drop();
	return status;
}

/* A BATCH serve: TP4_EXL3 BATCH (--batch_rows) at most split_batch_sessions_most, the model's own BATCH
 * (batch_selected: original BATCH) exactly its count (parse_arguments). */
bool batch_serving(void)
{
	const struct engine_option_values values = engine_values();
	return is_serving &&
	       (model_options()->batch_selected(&values) || batch_rows[0] != 0);
}

/* cli_state.h */
uint32_t batch_oracle_taken(const int64_t held[ORACLES], uint32_t sessions)
{
	uint32_t taken = 0;
	while (taken < ORACLES && held[taken] < (int64_t)sessions &&
	       !(taken == ORACLE_SET && held[ORACLE_SET] < 0))
		taken++;
	return taken;
}

/* cli_state.h */
int64_t batch_oracle_best(const int64_t held[ORACLES], uint32_t thin_most,
			  uint32_t *kind_out)
{
	int64_t best = thin_most;
	*kind_out = ORACLES;
	for (uint32_t kind = 0; kind < ORACLES; kind++)
		if (held[kind] > best) {
			best = held[kind];
			*kind_out = kind;
		}
	return best;
}

/* kind, an oracle of sessions sessions, or the fallback knobs' at the wide rows where that is the set's at its own rows
 * and the fallback's holds as many: a prompt's steps are then as wide as thin steps' */
static uint32_t oracle_widened(const int64_t held[ORACLES], uint32_t kind,
			       int64_t sessions)
{
	return kind == ORACLE_SET && held[ORACLE_FALLBACK_WIDE] >= sessions ?
		       ORACLE_FALLBACK_WIDE :
		       kind;
}

/* cli_state.h */
uint32_t batch_full_step(const struct axis_choice *batch)
{
	return batch->serve_slots_most < STEP_BATCH_MAXIMUM_SESSIONS ?
		       batch->serve_slots_most :
		       STEP_BATCH_MAXIMUM_SESSIONS;
}

/* cli_state.h */
uint32_t batch_search_end(const struct axis_choice *batch)
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	return !split->batch_most_sessions ? 0u :
	       split->batch_every_session  ? UINT32_MAX :
					     batch_full_step(batch);
}

/* cli_state.h */
uint32_t batch_oracle_most(const int64_t held[ORACLES], uint32_t floor,
			   uint32_t full, bool widens)
{
	uint32_t kind = ORACLES;
	const int64_t most = batch_oracle_best(held, floor, &kind);
	const bool fills = most >= (int64_t)full;
	const uint32_t sessions = !fills       ? (uint32_t)most :
				  floor > full ? floor :
						 full;
	const uint32_t taken = batch_oracle_taken(held, sessions);
	return widens || !fills ? oracle_widened(held, taken, sessions) : taken;
}

/* cli_state.h */
uint32_t batch_oracle_narrower(const int64_t held[ORACLES], uint32_t taken)
{
	if (taken != ORACLE_WIDE && taken != ORACLE_FALLBACK_WIDE)
		return ORACLES;
	if (held[ORACLE_SET] > held[taken])
		return ORACLE_SET;
	return taken == ORACLE_FALLBACK_WIDE &&
			       held[ORACLE_FALLBACK] > held[taken] ?
		       ORACLE_FALLBACK :
		       ORACLES;
}

/* The rows of a prompt's chunks in the BATCH set of a first run, where it names fewer than the wide ones and the
 * command names none; else 0 */
static uint32_t narrower_set_rows(const struct axis_arguments_record *arguments)
{
	static const char key[] = "--wide_rows=";
	const char *const word = strstr(arguments->batch_auto->settings, key);
	const unsigned long rows =
		word != NULL && arguments->front_count == 0 &&
				!explicit_key(key, arguments->explicit_count,
					      arguments->explicit_values) ?
			strtoul(word + strlen(key), NULL, DECIMAL_BASE) :
			0u;
	return rows < AXIS_BATCH_WIDE_ROWS ? (uint32_t)rows : 0u;
}

/* cli_state.h */
void wide_rows_report(FILE *stream,
		      const struct axis_arguments_record *arguments,
		      const int64_t held[ORACLES], uint32_t taken,
		      uint32_t context_most)
{
	const uint32_t narrower = batch_oracle_narrower(held, taken),
		       rows = narrower_set_rows(arguments);
	const bool is_wide = taken == ORACLE_WIDE ||
			     taken == ORACLE_FALLBACK_WIDE;
	/* the same knobs at the other rows */
	const int64_t other = held[taken == ORACLE_WIDE ? ORACLE_SET :
				   taken == ORACLE_SET	? ORACLE_WIDE :
				   is_wide		? ORACLE_FALLBACK :
							  ORACLE_FALLBACK_WIDE];
	if (rows == 0u || held[taken] < 0 || (other < 0 && narrower == ORACLES))
		return;
	if (narrower == ORACLES) {
		(void)fprintf(stream,
			      "concurrency=balanced: a prompt's chunks have "
			      "%" PRIu32 " rows: BATCH holds %" PRId64
			      " sessions so, %" PRId64 " at %" PRIu32 " rows\n",
			      is_wide ? AXIS_BATCH_WIDE_ROWS : rows,
			      held[taken], other,
			      is_wide ? rows : AXIS_BATCH_WIDE_ROWS);
		return;
	}
	(void)fprintf(stream,
		      "concurrency=balanced: BATCH serves %" PRId64
		      " sessions at --wide_rows=2048; at %" PRIu32
		      " rows it holds %" PRId64 "%s\n",
		      held[taken], rows, held[narrower],
		      narrower == ORACLE_SET &&
				      batch_set_serves_held(arguments,
							    context_most) ?
			      " (--concurrency=multiple)" :
			      "");
}

/* cli_state.h */
struct batch_floors
batch_floors_of(const struct axis_arguments_record *arguments,
		const int64_t held[ORACLES], uint32_t taken, uint32_t least)
{
	const struct axis_choice *const batch = arguments->batch_auto;
	const bool is_wide = taken == ORACLE_WIDE ||
			     taken == ORACLE_FALLBACK_WIDE;
	if (least == 1u || !is_wide || narrower_set_rows(arguments) == 0u)
		return (struct batch_floors){ least, 0u };
	const uint32_t end = batch_search_end(batch),
		       wanted = end < batch->serve_slots_most ?
					end :
					batch->serve_slots_most;
	const int64_t kept = held[taken] < (int64_t)wanted ? held[taken] :
							     (int64_t)wanted;
	return (struct batch_floors){ kept > (int64_t)least ? (uint32_t)kept :
							      least,
				      least };
}

#define BATCH_AUTO_BACK_BYTES 16u /* its way back, "-L" */
/* cli_state.h */
void batch_rerun_word(char word[BATCH_AUTO_WORD_BYTES], const char *kind,
		      struct batch_floors floors, bool over_rung)
{
	const char over[] = { AXIS_BATCH_AUTO_OVER_RUNG, '\0' };
	char back[BATCH_AUTO_BACK_BYTES] = "";
	if (floors.back != 0u)
		(void)snprintf(back, sizeof(back), "%c%" PRIu32,
			       AXIS_BATCH_AUTO_BACK, floors.back);
	if (strcmp(kind, AXIS_BATCH_AUTO_THIN) == 0)
		(void)snprintf(word, BATCH_AUTO_WORD_BYTES, "%s%ld", kind,
			       (long)getpid());
	else
		(void)snprintf(word, BATCH_AUTO_WORD_BYTES,
			       "%s%" PRIu32 "%s%s%c%ld", kind, floors.floor,
			       back, over_rung ? over : "",
			       AXIS_BATCH_AUTO_SEPARATOR, (long)getpid());
}

/* cli_state.h */
enum batch_next batch_next_of(const struct axis_arguments_record *arguments,
			      result_status planned, uint32_t sessions)
{
	return planned == STATUS_OK && sessions >= arguments->batch_floor ?
		       BATCH_NEXT_SERVES :
	       arguments->batch_back != 0u ? BATCH_NEXT_SET_ROWS :
					     BATCH_NEXT_THIN;
}

/* The model's own BATCH, which runs exactly STEP_BATCH_MAXIMUM_SESSIONS sessions (its programs'). */
static bool batch_count_fixed(void)
{
	const struct engine_option_values values = engine_values();
	return is_serving && model_options()->batch_selected(&values);
}

/* The most sessions a fit asks for */
static uint32_t slots_asked_most(void)
{
	return batch_serving() ?
		       split_batch_sessions_most(
			       &model_options()->splits[execution_placement]) :
		       SERVING_SLOTS_MOST;
}

/* What a layer split's serve may choose for its images, by the options and limits' step rows (images_placed). False
 * where it chooses nothing: another command, a model without an encoder, a TP split, whose own plan chooses. */
static bool image_choices_made(const struct session_fit_cards *fit_cards,
			       const struct program_limits *limits,
			       struct image_choices *choices_out)
{
	const struct model_encoder_operations *const encoder = model_encoder();
	uint32_t stated = 0;
	if (!is_serving || encoder == NULL || tensor_placement_selected())
		return false;
	const struct model_image_rows range =
		encoder->session_rows(limits->row_capacity);
	const bool is_fixed = image_session_rows != 0;
	*choices_out = (struct image_choices){
		.rows_least = is_fixed ? image_session_rows : range.least,
		.rows_most = is_fixed ? image_session_rows : range.most,
		.rows_granule = range.granule
	};
	if (image_encoder_by_fit != 0 && !word_given("--layout=") &&
	    fit_cards->layout_text != NULL &&
	    placement_vision_card(fit_cards->layout_text, &stated) &&
	    stated < fit_cards->card_count)
		for (uint32_t card = 0; card < fit_cards->card_count; card++)
			choices_out->card_mask |=
				descriptions[card].arithmetic_class ==
						descriptions[stated]
							.arithmetic_class ?
					1u << card :
					0u;
	return true;
}

/* slots_fit, and where the cards hold too few with a layer split's images as they are placed, with the images at
 * their least: the smallest windows, the encoder on each card it may go to */
MUST_CHECK static result_status
slots_fit_with_images(const struct slot_fit *fit,
		      const struct program_limits *limits)
{
	static char text[PLACEMENT_MOST_TEXT_BYTES + 1u];
	struct image_choices choices;
	const result_status status = slots_fit(fit, limits);
	if (status != STATUS_OUT_OF_MEMORY ||
	    !image_choices_made(fit->cards, limits, &choices))
		return status;
	struct program_limits trial = *limits;
	struct session_fit_cards moved = *fit->cards;
	trial.image_rows = choices.rows_least;
	if (session_fit(&moved, &trial) == STATUS_OK)
		return STATUS_OK;
	moved.layout_text = text;
	for (uint32_t card = 0; card < moved.card_count; card++)
		if ((choices.card_mask >> card & 1u) != 0 &&
		    placement_vision_moved(fit->cards->layout_text, card, text,
					   sizeof(text)) &&
		    session_fit(&moved, &trial) == STATUS_OK)
			return STATUS_OK;
	return status;
}

/* The most sessions of limits' context that fit, 1 to SERVING_SLOTS_MOST by bisection (the arena grows with the count;
 * a trial count's refusal is taken as not fitting); a BATCH serve 1 to split_batch_sessions_most, the model's own BATCH
 * only its STEP_BATCH_MAXIMUM_SESSIONS. 0 when none does: then *refusal_out is the refusal of the last count tried (one
 * session; the fixed BATCH's eight) other than STATUS_OUT_OF_MEMORY, which no count changes, else STATUS_OK. */
uint32_t slots_most(const struct slot_fit *fit,
		    const struct program_limits *limits,
		    result_status *refusal_out)
{
	struct program_limits trial = *limits;
	result_status status = STATUS_OK;
	if (batch_count_fixed()) {
		trial.session_capacity = STEP_BATCH_MAXIMUM_SESSIONS;
		status = slots_fit(fit, &trial);
		*refusal_out = status == STATUS_OUT_OF_MEMORY ? STATUS_OK :
								status;
		return status == STATUS_OK ? STEP_BATCH_MAXIMUM_SESSIONS : 0u;
	}
	/* a layer split's images go where --session_slots=max puts them; where not one session fits so, below */
	static char text[PLACEMENT_MOST_TEXT_BYTES + 1u];
	struct image_choices choices;
	const uint32_t with_images =
		image_choices_made(fit->cards, limits, &choices) ?
			session_fit_images(fit->cards, limits,
					   slots_asked_most(), &choices, text,
					   sizeof(text))
				.sessions :
			0u;
	if (with_images != 0) {
		*refusal_out = STATUS_OK;
		return with_images;
	}
	/* one session first: a refusal other than memory there is the placement's own, which no count changes */
	uint32_t fits = 0, refused = slots_asked_most() + 1u;
	trial.session_capacity = 1u;
	status = slots_fit(fit, &trial);
	if (status == STATUS_OK)
		fits = 1u;
	else
		refused = 1u;
	while (refused - fits > 1u) {
		trial.session_capacity =
			fits + (refused - fits) / FIT_BISECTION_PARTS;
		if (slots_fit(fit, &trial) == STATUS_OK)
			fits = trial.session_capacity;
		else
			refused = trial.session_capacity;
	}
	*refusal_out = fits == 0u && status != STATUS_OUT_OF_MEMORY ? status :
								      STATUS_OK;
	return fits;
}

/* cli_state.h */
uint32_t slots_context_most(const struct slot_fit *fit,
			    const struct program_limits *limits,
			    result_status *refusal_out)
{
	struct program_limits trial = *limits;
	const struct model_descriptor *const descriptor = model_descriptor();
	const uint32_t granule = descriptor->context_granule;
	const uint32_t least = tensor_placement_selected() ?
				       descriptor->candidate_context / granule :
				       1u;
	uint32_t fits = least - 1u,
		 refused = limits->context_token_limit / granule +
			   1u; /* in granules */
	result_status status = STATUS_OK;
	while (refused - fits > 1u) {
		const uint32_t middle =
			fits + (refused - fits) / FIT_BISECTION_PARTS;
		trial.context_token_limit = middle * granule;
		status = slots_fit_with_images(fit, &trial);
		if (status == STATUS_OK)
			fits = middle;
		else
			refused = middle;
	}
	*refusal_out = fits < least && status != STATUS_OUT_OF_MEMORY ?
			       status :
			       STATUS_OK;
	return fits >= least ? fits * granule : 0u;
}

/* cli_state.h */
uint32_t tensor_served_sessions(const struct program_limits *limits)
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	const uint64_t context = limits->context_token_limit;
	uint64_t served = split->served_tokens_most == 0 || context == 0 ?
				  UINT32_MAX :
				  split->served_tokens_most / context;
	if (split->served_sessions_most != 0 &&
	    split->served_sessions_most < served)
		served = split->served_sessions_most;
	return served < UINT32_MAX ? (uint32_t)served : UINT32_MAX;
}

/* A TP4_EXL3 BATCH serve at its sessions (once the fit resolved them): each program's draft walks at most the
 * sessions of a step (the driver refuses more walks than sessions at
 * step_batch_verifiers_attach), a program equal to an earlier one dropped, and the menu through the first that holds a
 * whole step of them (draft_positions + 1 rows and a walk each), the larger ones dropped with their step prices: a
 * step takes the fewest-row program holding its rows and its drafting sessions, so no step of that many sessions takes
 * them. A menu where none holds such a step keeps every program; without the device draft a session's step is one row;
 * without --batch_verifiers a program's walks are its rows / (draft positions + 1) (the driver's rule). The count of
 * the programs kept, 0 where the menu stays as it is. */
static uint32_t batch_menu_kept(uint32_t sessions,
				uint32_t rows[PROGRAM_BATCH_COSTS],
				uint32_t walks[PROGRAM_BATCH_COSTS],
				uint32_t prices[PROGRAM_BATCH_COSTS])
{
	if (!is_serving || rows[0] == 0 || batch_count_fixed() || sessions == 0)
		return 0;
	uint32_t seats = STEP_BATCH_MAXIMUM_SESSIONS;
	for (uint32_t index = 0; index < PROGRAM_BATCH_COSTS; index++)
		seats = walks[index] > seats ? walks[index] : seats;
	if (sessions > seats)
		sessions = seats;
	const uint32_t session_rows =
		speculative >= SPECULATIVE_DEVICE ? draft_positions + 1u : 1u;
	uint32_t kept = 0;
	bool holds = false;
	for (uint32_t index = 0; index < PROGRAM_BATCH_COSTS; index++) {
		const uint32_t own_rows = rows[index], given = walks[index],
			       price = prices[index];
		const uint32_t own =
			given != 0 ? (given < sessions ? given : sessions) : 0u;
		/* A lone prompt can still fill the programs above the decode limit. */
		bool dropped =
			(holds && prefill_thin_tail != PREFILL_BATCH_TAIL) ||
			own_rows == 0;
		for (uint32_t other = 0; other < kept; other++)
			dropped = dropped || (rows[other] == own_rows &&
					      walks[other] == own);
		rows[index] = walks[index] = prices[index] = 0;
		if (dropped)
			continue;
		rows[kept] = own_rows;
		walks[kept] = own;
		prices[kept++] = price;
		holds = own_rows >= sessions * session_rows &&
			(own != 0 ? own : own_rows / session_rows) >= sessions;
	}
	return kept;
}

/* cli_state.h */
void batch_menu_trim(uint32_t sessions)
{
	uint32_t prices[PROGRAM_BATCH_COSTS] = { 0 };
	(void)memcpy(prices, batch_step_us, sizeof(batch_step_us));
	if (batch_menu_kept(sessions, batch_rows, batch_verifiers, prices) !=
		    0 &&
	    batch_step_us[0] != 0 && batch_step_us[1] != 0)
		(void)memcpy(batch_step_us, prices, sizeof(batch_step_us));
}

/* cli_state.h */
void images_placed(const struct session_fit_cards *fit_cards,
		   struct program_limits *limits)
{
	static char text[PLACEMENT_MOST_TEXT_BYTES + 1u];
	struct image_choices choices;
	if (!image_choices_made(fit_cards, limits, &choices))
		return;
	const struct image_fit fit =
		session_fit_images(fit_cards, limits,
				   session_slots_max ? SERVING_SLOTS_MOST :
						       limits->session_capacity,
				   &choices, text, sizeof(text));
	if (fit.sessions == fit.stated_sessions)
		return;
	layout_text = fit.card != fit.stated_card ? text : layout_text;
	limits->image_rows = fit.rows;
	(void)printf("images: %" PRIu32 " session(s) of %" PRIu32
		     " tokens fit with the encoder on card %" PRIu32
		     " and %" PRIu32 " image rows a session; %" PRIu32
		     " with it on card %" PRIu32 " and %" PRIu32
		     " rows (--image_encoder_by_fit=0 "
		     "--image_session_rows=%" PRIu32 ")\n",
		     fit.sessions, limits->context_token_limit, fit.card,
		     fit.rows, fit.stated_sessions, fit.stated_card,
		     choices.rows_most, choices.rows_most);
}

/* cli_state.h */
struct images_fit images_fit_tried(const struct slot_fit *fit,
				   const struct program_limits *limits)
{
	const struct engine_option_values values = engine_values();
	struct images_fit images = {
		.selected = is_serving && tensor_placement_selected() &&
			    model_options()->tensor_images_selected(&values)
	};
	if (!images.selected)
		return images;
	struct slot_fit text = *fit;
	text.without_images = true;
	struct program_limits trial = *limits;
	result_status refusal = STATUS_OK;
	images.sessions_without = slots_most(&text, limits, &refusal);
	/* the card of the run's count, or of the most that fit without images where that is fewer */
	trial.session_capacity =
		session_slots_max || limits->session_capacity >
					     images.sessions_without ?
			images.sessions_without :
			limits->session_capacity;
	if (images.sessions_without != 0 &&
	    tensor_plan_tried(&trial, fit->kept_free_bytes, fit->unit_homes,
			      true, second_rows_given, false,
			      trial_values(trial.session_capacity)) ==
		    STATUS_OK) {
		const struct model_tensor_facts facts = tensor_facts();
		images.card = facts.image_card;
		images.free_bytes = facts.image_card_free_bytes;
		tensor_plan_drop();
	}
	return images;
}

/* cli_state.h */
void images_fit_report(const struct images_fit *images,
		       const struct program_limits *limits, uint32_t with)
{
	if (!images->selected)
		return;
	if (with == 0) {
		(void)fprintf(
			stderr,
			"images: refused with them; without them %" PRIu32
			" session(s) of %" PRIu32
			" tokens fit, and card %" PRIu32
			", the one with the most room for their encoder, then keeps %" PRIu64
			" MiB free before its step graphs; nothing is shrunk\n",
			images->sessions_without, limits->context_token_limit,
			images->card,
			(uint64_t)(images->free_bytes / BYTES_PER_MIB));
		return;
	}
	const struct model_tensor_facts facts = tensor_facts();
	(void)printf("images: %" PRIu32 " session(s) of %" PRIu32
		     " tokens fit with them, %" PRIu32
		     " without; their encoder is on card %" PRIu32
		     ", which keeps %" PRIu64
		     " MiB free before its step graphs\n",
		     with, limits->context_token_limit,
		     images->sessions_without, facts.image_card,
		     (uint64_t)(facts.image_card_free_bytes / BYTES_PER_MIB));
}

/* A trial at narrower rows, never a change to the requested geometry. */
static uint32_t narrower_sessions(const struct slot_fit *fit,
				  const struct program_limits *limits,
				  uint32_t rows)
{
	const uint32_t run_wide = wide_rows, run_tail = prefill_tail_rows;
	wide_rows = rows;
	prefill_tail_rows = tail_rows_resolved();
	struct program_limits trial = *limits;
	trial.row_capacity = effective_row_capacity();
	result_status refusal = STATUS_OK;
	const uint32_t most = slots_most(fit, &trial, &refusal);
	wide_rows = run_wide;
	prefill_tail_rows = run_tail;
	return refusal == STATUS_OK ? most : 0u;
}

/* Fit the session count with the decode menu first. The two extra programs
 * for a lone prompt cost up to 90 MiB a card at four slots. A default must
 * never cost a session. Trimming again only drops the larger programs. */
MUST_CHECK static result_status
tensor_plan_menu(const struct program_limits *limits, uint64_t kept_free_bytes,
		 uint32_t *unit_homes)
{
	const uint32_t sessions = limits->session_capacity;
	const bool extra = batch_tail_optional &&
			   (sessions == BATCH_TAIL_SLOTS ||
			    (sessions == 1u && cold_batch_slots(NULL) == 1u));
	if (extra)
		prefill_thin_tail = PREFILL_BATCH_TAIL;
	batch_menu_trim(sessions);
	result_status status =
		tensor_plan_prepare(limits, kept_free_bytes, unit_homes);
	/* A larger one-slot batch has its own graphs. If only the normal
	 * reserve fits, throw away the trial arena before the second plan. */
	if (extra && sessions == 1u && status == STATUS_OK &&
	    !tensor_facts().cold_program_room) {
		tensor_plan_drop();
		status = STATUS_OUT_OF_MEMORY;
	}
	if (extra && status == STATUS_OUT_OF_MEMORY) {
		prefill_thin_tail = 0;
		batch_menu_trim(sessions);
		status = tensor_plan_prepare(limits, kept_free_bytes,
					     unit_homes);
	}
	return status;
}

/* The TP plan of limits' sessions. For --session_slots=max the most sessions its cards hold (slots_most), at most
 * served (tensor_served_sessions; UINT32_MAX: the memory alone), then their plan; limits' session_capacity is that
 * count, or 1 with STATUS_OUT_OF_MEMORY when not even one fits (or one session's own refusal). A count given above
 * served is refused with a line (STATUS_UNSUPPORTED). A refused count makes nothing (the model's TP create destroys
 * its partial model). */
MUST_CHECK result_status tensor_plan_fit(struct program_limits *limits,
					 uint64_t kept_free_bytes,
					 uint32_t *unit_homes, uint32_t served)
{
	if (!session_slots_max && limits->session_capacity > served) {
		(void)fprintf(
			stderr,
			"refused: --session_slots: %" PRIu32
			" sessions of %" PRIu32
			" tokens are more than this GPU split serves (%" PRIu32
			"; above it a kernel faults, RELEASE_NOTES.md's Limits)\n",
			limits->session_capacity, limits->context_token_limit,
			served);
		return STATUS_UNSUPPORTED;
	}
	if (!session_slots_max)
		return tensor_plan_menu(limits, kept_free_bytes, unit_homes);
	const struct slot_fit fit = { NULL, kept_free_bytes, unit_homes,
				      false };
	result_status refusal = STATUS_OK;
	uint32_t most = slots_most(&fit, limits, &refusal);
	if (most > served) {
		(void)printf("session slots: max: %" PRIu32 " of %" PRIu32
			     " tokens fit, this GPU split serves %" PRIu32
			     " (above it a kernel faults)\n",
			     most, limits->context_token_limit, served);
		most = served;
	}
	limits->session_capacity = most != 0 ? most : 1u;
	return refusal != STATUS_OK ?
		       refusal :
	       most == 0 ?
		       STATUS_OUT_OF_MEMORY :
		       tensor_plan_menu(limits, kept_free_bytes, unit_homes);
}

/* A TP pipeline's queue depth, once the session count is known (single_session_defaults may set it). */
void tp_queue_depth_report(void)
{
	if (tensor_placement_selected() && pipeline_steps > 1u)
		(void)printf(
			tp_pipeline_overlap != 0 ?
				"TP queue depth %u%s: separate CMP-prefix and native-PRO-tail workers\n" :
				"TP queue depth %u%s: one coordinator executes complete flights serially;"
				" no GPU overlap\n",
			pipeline_steps,
			pipeline_steps_defaulted ?
				" (the default for several serving slots with the device draft)" :
				"");
}

/* Several BATCH programs without a step's cost each: nobody measured this list, and the user did not turn the step
 * plan off (--batch_step_us=0). */
void batch_costs_report(void)
{
	if (tensor_placement_selected() && batch_rows[0] != 0 &&
	    batch_rows[1] != 0 && batch_step_us[0] == 0 &&
	    !batch_costs_were_given && speculative >= SPECULATIVE_DEVICE)
		(void)printf(
			"BATCH programs: no step costs are known for this --batch_rows and --batch_verifiers "
			"(--batch_step_us gives them): a step takes the smallest program that holds its rows\n");
}

/* --session_slots=max resolved to one session: the defaults of --session_slots=1
 * (session_defaults), so one session runs what an explicit count of one runs, where one session still fits under them
 * (the PP fit again; the TP plan reads neither the depth nor the draft policy) and they admit the given knobs. NULL
 * then; else the multi-session defaults stay, and the reason. */
const char *single_session_defaults(const struct slot_fit *fit,
				    const struct program_limits *limits)
{
	const uint32_t depth = pipeline_steps,
		       policy = draft_policy.depth_policy;
	const bool defaulted = pipeline_steps_defaulted;
	session_defaults(1u);
	const char *const kept =
		tp_pipeline_overlap != 0 && pipeline_steps == 1u ?
			"--tp_pipeline_overlap needs two flights" :
		fit != NULL && !tensor_placement_selected() &&
				slots_fit(fit, limits) != STATUS_OK ?
			"one session does not fit under them" :
			NULL;
	if (kept != NULL) {
		pipeline_steps = depth;
		draft_policy.depth_policy = policy;
		pipeline_steps_defaulted = defaulted;
	}
	return kept;
}

/* The count --session_slots=max resolved to, with each card's free memory and budget (MiB); at one session, why the
 * multi-session defaults stay (kept: single_session_defaults' reason), if they do. */
void sessions_max_report(const struct program_limits *limits,
			 const uint64_t *budget_bytes_of_card, const char *kept)
{
	(void)printf("session slots: max -> %" PRIu32 " of %" PRIu32
		     " tokens each%s%s%s; cards (free/budget MiB):",
		     limits->session_capacity, limits->context_token_limit,
		     kept != NULL ? " (multi-session defaults kept: " : "",
		     kept != NULL ? kept : "", kept != NULL ? ")" : "");
	for (uint32_t card = 0; card < card_count; card++)
		(void)printf(
			" %" PRIu64 "/%" PRIu64,
			(uint64_t)(descriptions[card].memory_free_bytes /
				   BYTES_PER_MIB),
			(uint64_t)(budget_bytes_of_card[card] / BYTES_PER_MIB));
	(void)putchar('\n');
}

/* Every serve start: the most sessions of the context the cards hold, so the fitted count is always
 * visible. Where the split's served bound holds that count (served: tensor_served_sessions; UINT32_MAX: none), the
 * line names the bound in place of the advice of a shorter context. Where the selected row's set holds fewer sessions
 * than asked for (TP4_EXL3 BATCH's 32) or was refused beside the user's words, and the serve runs its
 * concurrency=balanced row instead, the line says so. The line ends with each card's free memory as the fit read it
 * (describe the cards), so a fit that counted another process's memory shows there. */
void sessions_fit_report(uint32_t most, uint32_t served,
			 const struct program_limits *limits,
			 const struct axis_arguments_record *arguments)
{
	const struct axis_choice *const slots_unmet =
		arguments != NULL ? arguments->slots_unmet : NULL;
	if (slots_unmet != NULL)
		(void)printf("concurrency=%s: ",
			     slots_unmet->value[AXIS_CONCURRENCY_VALUE]);
	(void)printf("%" PRIu32 " session(s) fit at %" PRIu32
		     " tokens of context on this split",
		     most, limits->context_token_limit);
	if (!session_slots_max)
		(void)printf("; serving %" PRIu32 " (--session_slots)",
			     limits->session_capacity);
	if (most >= served)
		(void)printf("; this GPU split serves at most %" PRIu32
			     " at this context (its served bound)",
			     served);
	else
		(void)fputs("; a shorter --context_tokens gives more", stdout);
	if (slots_unmet != NULL && arguments->batch_refused)
		(void)fputs(
			"; thin steps: BATCH was refused beside this command's words or holds fewer",
			stdout);
	else if (slots_unmet != NULL)
		(void)printf("; BATCH serves at most %u",
			     slots_unmet->serve_slots_most);
	(void)fputs("; card free MiB at the fit", stdout);
	for (uint32_t card = 0; card < card_count; card++)
		(void)printf(" %" PRIu32 ": %" PRIu64, card,
			     (uint64_t)(descriptions[card].memory_free_bytes /
					BYTES_PER_MIB));
	(void)putchar('\n');
}

/* A fit rung's word's number: the engine's --wide_rows or the run's model's option of that key; NULL for any other. */
static uint32_t *fit_rung_numbers(const char *word, size_t key_bytes)
{
	static const char wide_key[] = "--wide_rows=";
	if (key_bytes == sizeof(wide_key) - 1u &&
	    strncmp(word, wide_key, key_bytes) == 0)
		return &wide_rows;
	const struct model_options_operations *const model = model_options();
	for (uint32_t index = 0; index < model->option_count; index++)
		if (model->options[index].most_numbers == 1u &&
		    strlen(model->options[index].name) == key_bytes &&
		    strncmp(model->options[index].name, word, key_bytes) == 0)
			return model->options[index].numbers;
	return NULL;
}

/* cli_state.h */
bool fit_rung_order_changing(const struct model_split_support *split,
			     const char *rung)
{
	const char *const key = split->fit_rung_order_key;
	for (const char *word = rung; key != NULL && *word != '\0';) {
		const size_t bytes = strcspn(word, "\n");
		if (bytes >= strlen(key) &&
		    strncmp(word, key, strlen(key)) == 0)
			return true;
		word += bytes + (word[bytes] == '\n' ? 1u : 0u);
	}
	return false;
}

/* cli_state.h */
bool fit_rung_exact_skipped(const struct model_split_support *split,
			    const char *rung)
{
	return numerics == NUMERICS_EXACT &&
	       fit_rung_order_changing(split, rung);
}

/* Whether word is not the option of key (its name and =), or gives it a number of at most most */
static bool given_at_most(const char *word, const char *key, uint32_t most)
{
	const size_t bytes = strlen(key);
	return strncmp(word, key, bytes) != 0 ||
	       strtoul(word + bytes, NULL, DECIMAL_BASE) <= most;
}

/* Whether every word the command gives (count words of values) stands beside the rung's rows, set now, as the parse of
 * the rung's rerun asks: no prefill cap above --wide_rows, no tail (nor a form of it) where the tail program does not
 * apply. The given words alone: a default follows the rows. */
static bool given_words_stand(int count, char *const *values)
{
	static const char *const caps[] = { "--prefill_chunk_rows=",
					    "--prefill_decode_rows=" };
	static const char *const tails[] = { "--prefill_tail_rows=",
					     "--prefill_front_tail=",
					     "--prefill_thin_tail=" };
	const struct engine_option_values run = engine_values();
	const uint32_t tail_most =
		model_options()->tail_program_applies(&run) ? UINT32_MAX : 0u;
	bool stands = true;
	for (int index = ARGUMENTS_BEFORE_THE_OPTIONS; stands && index < count;
	     index++) {
		for (size_t cap = 0; cap < sizeof(caps) / sizeof(caps[0]);
		     cap++)
			stands = stands && given_at_most(values[index],
							 caps[cap], wide_rows);
		for (size_t tail = 0; tail < sizeof(tails) / sizeof(tails[0]);
		     tail++)
			stands = stands &&
				 given_at_most(values[index], tails[tail],
					       tail_most);
	}
	return stands;
}

/* One trial of the ladder (fit_rung_held): candidate's words (one per line) set where the command (count words of
 * values) does not give their keys and its words stand beside them, a trial plan of limits at sessions made, the values
 * restored; true where it holds them, a layer split's images where they then go and as small as they may be (most_out
 * non-NULL: its most, at least sessions, in *most_out). kept: the words set, the exact recipe's --wide_rows left out
 * (the width its outputs were recorded at stays); a candidate of no other word holds none. */
static bool fit_rung_trial(const char *candidate, const struct slot_fit *fit,
			   const struct program_limits *limits, int count,
			   char *const *values, uint32_t sessions,
			   uint32_t *most_out, char kept[FIT_RUNG_BYTES])
{
	static const char wide_key[] = "--wide_rows=";
	const bool exact = numerics == NUMERICS_EXACT;
	uint32_t *numbers[FIT_RUNG_WORDS_MOST], saved[FIT_RUNG_WORDS_MOST];
	uint32_t words = 0;
	size_t written = 0;
	bool usable = true;
	kept[0] = '\0';
	for (const char *word = candidate; usable && *word != '\0';) {
		const size_t bytes = strcspn(word, "\n");
		const char *const equals = memchr(word, '=', bytes);
		const size_t key_bytes =
			equals != NULL ? (size_t)(equals - word) + 1u : 0u;
		const bool skipped = exact &&
				     key_bytes == sizeof(wide_key) - 1u &&
				     strncmp(word, wide_key, key_bytes) == 0;
		uint32_t *const target =
			key_bytes != 0u ? fit_rung_numbers(word, key_bytes) :
					  NULL;
		/* A smaller rung would invalidate the upper pass or the separate card. */
		if (target == &wide_rows && large_front())
			usable = false;
		/* a key the command gives: the user's word stands (so the rerun's words end the ladder) */
		for (int index = ARGUMENTS_BEFORE_THE_OPTIONS;
		     usable && !skipped && index < count; index++)
			usable = strncmp(values[index], word, key_bytes) != 0;
		usable = usable &&
			 (skipped ||
			  (target != NULL && words < FIT_RUNG_WORDS_MOST &&
			   written + bytes + 1u < FIT_RUNG_BYTES));
		if (usable && !skipped) {
			numbers[words] = target;
			saved[words++] = *target;
			*target = (uint32_t)strtoul(equals + 1, NULL,
						    DECIMAL_BASE);
			if (written != 0u)
				kept[written++] = '\n';
			memcpy(kept + written, word, bytes);
			written += bytes;
			kept[written] = '\0';
		}
		word += bytes + (word[bytes] == '\n' ? 1u : 0u);
	}
	usable = usable && given_words_stand(count, values);
	struct program_limits trial = *limits;
	trial.row_capacity = effective_row_capacity();
	trial.session_capacity = sessions;
	const uint32_t run_tail_rows = prefill_tail_rows;
	prefill_tail_rows = tail_rows_resolved();
	result_status refusal = STATUS_OK;
	const uint32_t most = usable && words != 0u && most_out != NULL ?
				      slots_most(fit, &trial, &refusal) :
				      0u;
	const bool held =
		usable && words != 0u &&
		(most_out != NULL ?
			 most >= sessions :
			 slots_fit_with_images(fit, &trial) == STATUS_OK);
	prefill_tail_rows = run_tail_rows;
	while (words != 0u) {
		words--;
		*numbers[words] = saved[words];
	}
	if (most_out != NULL)
		*most_out = most;
	return held;
}

/* The split's fit_spare_word where it applies: the command does not give its key and the run's value is another. */
static const char *fit_spare_open(const struct model_split_support *split,
				  int count, char *const *values)
{
	const char *const word = split->fit_spare_word;
	const char *const equals = word != NULL ? strchr(word, '=') : NULL;
	if (equals == NULL)
		return NULL;
	const size_t key_bytes = (size_t)(equals - word) + 1u;
	for (int index = ARGUMENTS_BEFORE_THE_OPTIONS; index < count; index++)
		if (strncmp(values[index], word, key_bytes) == 0)
			return NULL;
	const uint32_t *const target = fit_rung_numbers(word, key_bytes);
	return target != NULL && *target != (uint32_t)strtoul(equals + 1, NULL,
							      DECIMAL_BASE) ?
		       word :
		       NULL;
}

/* The run's ladder: a BATCH serve's own, focus=prefill's, else the split's */
static const char *const *fit_rungs_of(const struct model_split_support *split,
				       const char *focus)
{
	return batch_serving() ? split->batch_fit_rungs :
	       focus != NULL && strcmp(focus, "prefill") == 0 &&
			       split->prefill_fit_rungs != NULL ?
				 split->prefill_fit_rungs :
				 split->fit_rungs;
}

/* Whether the run's settings are the rung's already: each of its words the value the run has */
static bool fit_rung_running(const char *rung)
{
	for (const char *word = rung; *word != '\0';) {
		const size_t bytes = strcspn(word, "\n");
		const char *const equals = memchr(word, '=', bytes);
		const uint32_t *const value =
			equals != NULL ?
				fit_rung_numbers(word,
						 (size_t)(equals - word) + 1u) :
				NULL;
		if (value == NULL ||
		    *value != (uint32_t)strtoul(equals + 1, NULL, DECIMAL_BASE))
			return false;
		word += bytes + (word[bytes] == '\n' ? 1u : 0u);
	}
	return true;
}

/* What every place of a run's ladder is tried with; spare: fit_spare_open's word, NULL for none */
struct fit_ladder {
	const struct slot_fit *fit;
	const struct program_limits *limits;
	int count;
	char *const *values;
	const char *spare;
};

/* One place of the ladder at sessions sessions: words, a rung's, beside the spare word (the route without that
 * setting), alone where they hold as many alone; words NULL: the spare word alone (the run's own settings without its
 * setting). True where it holds them: held its words, *most_out (when not NULL) the most it holds. */
static bool fit_rung_at(const struct fit_ladder *ladder, const char *words,
			uint32_t sessions, uint32_t *most_out,
			char held[FIT_RUNG_BYTES])
{
	char candidate[FIT_RUNG_BYTES], alone[FIT_RUNG_BYTES];
	uint32_t most = 0, spared_most = 0;
	if (ladder->spare != NULL &&
	    ((size_t)snprintf(candidate, sizeof(candidate), "%s%s%s",
			      words != NULL ? words : "",
			      words != NULL ? "\n" : "",
			      ladder->spare) >= sizeof(candidate) ||
	     !fit_rung_trial(candidate, ladder->fit, ladder->limits,
			     ladder->count, ladder->values, sessions,
			     most_out != NULL ? &spared_most : NULL, held)))
		return false;
	const bool stands_alone =
		words != NULL &&
		fit_rung_trial(words, ladder->fit, ladder->limits,
			       ladder->count, ladder->values, sessions,
			       most_out != NULL ? &most : NULL, alone) &&
		most >= spared_most;
	if (stands_alone)
		memcpy(held, alone, sizeof(alone));
	if (most_out != NULL)
		*most_out = stands_alone ? most : spared_most;
	return stands_alone || ladder->spare != NULL;
}

/* The prompt step's rows with a rung's words: its own, else the run's */
static uint32_t fit_rung_rows(const char *rung)
{
	static const char key[] = "--wide_rows=";
	const char *const word = strstr(rung, key);
	return word != NULL ? (uint32_t)strtoul(word + sizeof(key) - 1u, NULL,
						DECIMAL_BASE) :
			      effective_row_capacity();
}

/* fit_rung_held's walk of the ladder: the sessions the rung taken holds (0: none), its words in held_words */
static uint32_t fit_rungs_walked(const struct fit_ladder *ladder,
				 const char *focus, uint32_t sessions,
				 uint32_t enough, bool takes_most,
				 char held_words[FIT_RUNG_BYTES])
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	const char *const *const rung = fit_rungs_of(split, focus);
	char tried_words[FIT_RUNG_BYTES];
	uint32_t best = 0;
	for (int position = ladder->spare != NULL ? -1 : 0;
	     rung != NULL && (position < 0 || rung[position] != NULL);
	     position++) {
		const char *const words = position < 0 ? NULL : rung[position];
		uint32_t most = sessions;
		/* a later rung first at one session more than the best: one plan, not a bisection's */
		if ((best >= enough &&
		     (!takes_most || words == NULL ||
		      fit_rung_rows(words) < fit_rung_rows(held_words))) ||
		    (words != NULL && fit_rung_exact_skipped(split, words)) ||
		    (best != 0u && !fit_rung_at(ladder, words, best + 1u, NULL,
						tried_words)) ||
		    !fit_rung_at(ladder, words, sessions,
				 takes_most ? &most : NULL, tried_words))
			continue;
		best = most;
		memcpy(held_words, tried_words, sizeof(tried_words));
	}
	return best;
}

/* fit_rung_held's last rung at max holds its sessions only without --rows' default second program */
static bool rung_spends_second;

/* cli_state.h */
const char *fit_rung_held(const struct program_limits *limits,
			  uint64_t kept_free_bytes, uint32_t *unit_homes,
			  int count, char *const *values, const char *focus,
			  uint32_t sessions, uint32_t enough,
			  uint32_t *most_out)
{
	static char held_words[FIT_RUNG_BYTES];
	char beside_words[FIT_RUNG_BYTES];
	const struct slot_fit fit = { NULL, kept_free_bytes, unit_homes,
				      false };
	const struct fit_ladder ladder = {
		&fit, limits, count, values,
		fit_spare_open(&model_options()->splits[execution_placement],
			       count, values)
	};
	uint32_t best = fit_rungs_walked(&ladder, focus, sessions, enough,
					 most_out != NULL, held_words);
	rung_spends_second = false;
	if (best == 0u)
		return NULL;
	if (most_out == NULL)
		return held_words;
	if (step_rows[1] != 0 && !second_rows_given && !batch_serving()) {
		const uint32_t served = tensor_served_sessions(limits),
			       most = best < served ? best : served;
		second_rows_kept = true;
		rung_spends_second = !fit_rung_trial(held_words, &fit, limits,
						     count, values, most, NULL,
						     beside_words);
		/* one that holds as many beside that program goes first, whatever its place */
		const uint32_t beside =
			rung_spends_second ?
				fit_rungs_walked(&ladder, focus, sessions,
						 enough, true, beside_words) :
				0u;
		second_rows_kept = false;
		if (beside >= most) {
			best = beside;
			memcpy(held_words, beside_words, sizeof(held_words));
			rung_spends_second = false;
		}
	}
	*most_out = best;
	return held_words;
}

/* Whether the run's settings have the split's rung_over_word (model_options.h), whoever set it, and are not the first
 * rung's, which mends what the word costs */
static bool rung_over_running(void)
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	return split->rung_over_word != NULL &&
	       fit_rung_running(split->rung_over_word) &&
	       !fit_rung_running(split->fit_rungs[0]);
}

#define FOCUSED_RUNG_ENOUGH \
	4u /* fit_rungs_enough: with a focus the first rung keeps its wider chunks from these sessions on */
#define WIDE_ROWS_ENOUGH \
	4u /* rung_weighed_over: the elastic pool's thin steps keep the command's rows from these sessions on */

/* cli_state.h */
uint32_t fit_rungs_enough(const struct axis_arguments_record *arguments,
			  const struct program_limits *limits,
			  const int64_t batch_held[ORACLES])
{
	const uint32_t served = tensor_served_sessions(limits),
		       asked = slots_asked_most();
	if (arguments == NULL || session_pool == 0 || !session_slots_max)
		return 1u;
	const char *const focus = arguments->selected[AXIS_FOCUS_VALUE];
	const struct axis_choice *const batch = arguments->batch_auto;
	uint32_t kind = ORACLES;
	const int64_t together =
		batch == NULL ?
			FOCUSED_RUNG_ENOUGH - 1u :
			batch_oracle_best(batch_held, FOCUSED_RUNG_ENOUGH - 1u,
					  &kind);
	const bool focused = focus != NULL && strcmp(focus, "balanced") != 0,
		   batch_full = batch != NULL &&
				together >= (int64_t)batch_full_step(batch);
	if (batch_full)
		return rung_over_running() ? batch_full_step(batch) + 1u : 1u;
	return focused	      ? (uint32_t)together + 1u :
	       served < asked ? served :
				asked;
}

/* cli_state.h */
const char *fit_rung_for(result_status planned, uint32_t fitted,
			 const struct program_limits *limits,
			 uint64_t kept_free_bytes, uint32_t *unit_homes,
			 const struct axis_arguments_record *axis_arguments,
			 uint32_t enough, uint32_t *sessions_out,
			 uint32_t *spared_from_out)
{
	const bool batch = batch_serving();
	/* thin steps and BATCH below a count given: that count (one for max); a BATCH serve the user chose, with no
	 * count, also under BATCH's least, then one where not even that fits */
	const bool short_of_count = planned == STATUS_OUT_OF_MEMORY;
	const bool short_of_least = batch && session_slots_max &&
				    planned == STATUS_OK &&
				    fitted < AXIS_BATCH_AUTO_LEAST_SESSIONS;
	*sessions_out = 0;
	*spared_from_out = 0;
	if (axis_arguments == NULL ||
	    (batch && axis_arguments->batch_floor != 0u))
		return NULL;
	const uint32_t served = tensor_served_sessions(limits);
	/* thin steps that hold the sessions: the spare word's rerun where at max it holds more, and at one session */
	if (!short_of_count && !short_of_least) {
		const char *const spare = fit_spare_open(
			&model_options()->splits[execution_placement],
			axis_arguments->explicit_count,
			axis_arguments->explicit_values);
		static char spared_words[FIT_RUNG_BYTES];
		uint32_t most = 0;
		const bool one = limits->session_capacity == 1u;
		if (spare == NULL || batch || (!session_slots_max && !one) ||
		    !fit_rung_trial(
			    spare,
			    &(const struct slot_fit){ NULL, kept_free_bytes,
						      unit_homes, false },
			    limits, axis_arguments->explicit_count,
			    axis_arguments->explicit_values, 1u,
			    session_slots_max ? &most : NULL, spared_words))
			return NULL;
		const uint32_t held = fitted < served ? fitted : served;
		most = most < served ? most : served;
		if (!one && most <= held)
			return NULL;
		*sessions_out = session_slots_max ? most : 1u;
		*spared_from_out = held;
		return spared_words;
	}
	const uint32_t wanted[] = {
		batch && session_slots_max ? AXIS_BATCH_AUTO_LEAST_SESSIONS :
					     limits->session_capacity,
		batch && session_slots_max && short_of_count ? 1u : 0u
	};
	/* at max the most the rung holds (its rerun's max, at most the split's served sessions), which
	 * concurrency=balanced weighs against BATCH's (batch_oracle_over_rung) */
	const bool takes_most = session_slots_max;
	uint32_t most = 0;
	for (size_t index = 0;
	     index < sizeof(wanted) / sizeof(wanted[0]) && wanted[index] != 0u;
	     index++) {
		const char *const rung = fit_rung_held(
			limits, kept_free_bytes, unit_homes,
			axis_arguments->explicit_count,
			axis_arguments->explicit_values,
			axis_arguments->selected[AXIS_FOCUS_VALUE],
			wanted[index], enough, takes_most ? &most : NULL);
		if (rung != NULL) {
			*sessions_out = !takes_most   ? wanted[index] :
					most < served ? most :
							served;
			return rung;
		}
	}
	return NULL;
}

#define SINGLE_PARTS \
	3u /* full_step_outweighs: 3 sessions that step one at a time to 2 of a full BATCH step's */
#define TOGETHER_PARTS 2u

/* Whether a full BATCH step's sessions, which step together, weigh more than single ones, which step one at a time:
 * those are not half as many again */
static bool full_step_outweighs(uint32_t full, uint32_t single)
{
	return single * TOGETHER_PARTS < full * SINGLE_PARTS;
}

/* cli_state.h */
const char *fit_spare_for(const struct slot_fit *fit, uint32_t fitted,
			  const struct program_limits *limits,
			  const struct axis_arguments_record *axis_arguments,
			  uint32_t *sessions_out)
{
	static char spared_words[FIT_RUNG_BYTES];
	const char *const spare =
		axis_arguments == NULL ?
			NULL :
			fit_spare_open(
				&model_options()->splits[execution_placement],
				axis_arguments->explicit_count,
				axis_arguments->explicit_values);
	const uint32_t wanted = session_slots_max ? fitted + 1u :
						    limits->session_capacity;
	uint32_t most = 0;
	const bool held =
		spare != NULL &&
		fit_rung_trial(spare, fit, limits,
			       axis_arguments->explicit_count,
			       axis_arguments->explicit_values, wanted,
			       session_slots_max ? &most : NULL, spared_words);
	*sessions_out = !held ? 0u : session_slots_max ? most : wanted;
	return held ? spared_words : NULL;
}

/* cli_state.h */
void fit_spare_dropped(const struct axis_arguments_record *axis_arguments)
{
	const char *const spare =
		axis_arguments == NULL ?
			NULL :
			fit_spare_open(
				&model_options()->splits[execution_placement],
				axis_arguments->explicit_count,
				axis_arguments->explicit_values);
	if (spare == NULL)
		return;
	const char *const value = strchr(spare, '=') + 1;
	*fit_rung_numbers(spare, (size_t)(value - spare)) =
		(uint32_t)strtoul(value, NULL, DECIMAL_BASE);
}

/* cli_state.h */
bool batch_weighs_more(void)
{
	return session_pool != 0 && session_slots_max && !rung_over_running();
}

/* Whether the command itself gives --wide_rows or one of the split's fit_memory_keys, or keeps no step graphs: its
 * plan's memory is then its own */
static bool fit_word_given(const struct axis_arguments_record *arguments)
{
	static const char *const none[] = { NULL };
	const char *const *const keys =
		model_options()->splits[execution_placement].fit_memory_keys;
	const int count = arguments->explicit_count;
	char *const *const values = arguments->explicit_values;
	bool given = step_graphs == 0u || arguments->front_count != 0 ||
		     explicit_key("--wide_rows=", count, values);
	for (const char *const *key = keys != NULL ? keys : none;
	     !given && *key != NULL; key++)
		given = explicit_key(*key, count, values);
	return given;
}

/* cli_state.h */
const char *savings_open(result_status planned)
{
	const struct model_options_operations *const model = model_options();
	const struct engine_option_values values = engine_values();
	return is_serving && !session_slots_max && !session_savings &&
			       planned == STATUS_OUT_OF_MEMORY &&
			       model->savings_left != NULL ?
		       model->savings_left(&values) :
		       NULL;
}

/* cli_state.h */
bool batch_unheld_thin(const struct axis_arguments_record *arguments,
		       result_status planned, const char *rung)
{
	return arguments != NULL && arguments->thin_if_refused &&
	       planned == STATUS_OUT_OF_MEMORY && rung == NULL &&
	       !explicit_key("--batch_rows=", arguments->explicit_count,
			     arguments->explicit_values);
}

/* cli_state.h */
uint32_t batch_least_over_thin(const struct axis_arguments_record *arguments,
			       uint32_t context_most, bool rung_rerun,
			       uint32_t thin)
{
	const uint32_t full = batch_full_step(arguments->batch_auto),
		       kept_from = model_options()
					   ->splits[execution_placement]
					   .batch_kept_context;
	const bool outweighs =
		session_pool != 0 ?
			!rung_rerun || full_step_outweighs(full, thin) :
			kept_from != 0u && context_most >= kept_from &&
				!fit_word_given(arguments);
	if (session_slots_max && thin > full && outweighs)
		return full;
	return thin > AXIS_BATCH_AUTO_LEAST_SESSIONS ?
		       thin :
		       AXIS_BATCH_AUTO_LEAST_SESSIONS;
}

/* cli_state.h */
bool rung_weighed(uint32_t context_most)
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	return rung_over_running() ||
	       (split->rung_over_context != 0u &&
		context_most >= split->rung_over_context);
}

/* cli_state.h */
bool rung_weighed_over(uint32_t context_most, uint32_t sessions)
{
	const uint32_t kept_from = batch_serving() ?
					   STEP_BATCH_MAXIMUM_SESSIONS :
					   WIDE_ROWS_ENOUGH;
	return rung_weighed(context_most) ||
	       (session_pool != 0 && session_slots_max && sessions < kept_from);
}

/* cli_state.h */
bool batch_set_serves_held(const struct axis_arguments_record *arguments,
			   uint32_t context_most)
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	const bool order_given = split->fit_rung_order_key != NULL &&
				 explicit_key(split->fit_rung_order_key,
					      arguments->explicit_count,
					      arguments->explicit_values);
	return session_slots_max &&
	       (split->batch_fit_rungs == NULL ||
		(!order_given && !rung_weighed(context_most)));
}

/* The most of the run's sessions its settings hold beside --rows' default second program, where the fit left it out for
 * them (tensor_plan_prepare); the program is then a default again and no plan is left. sessions where it did not. */
static uint32_t sessions_beside_second(const struct slot_fit *fit,
				       const struct program_limits *limits,
				       uint32_t sessions)
{
	result_status refusal = STATUS_OK;
	if (second_rows_left_out == 0)
		return sessions;
	step_rows[1] = second_rows_left_out;
	second_rows_left_out = 0;
	second_rows_kept = true;
	const uint32_t beside = slots_most(fit, limits, &refusal);
	second_rows_kept = false;
	return beside < sessions ? beside : sessions;
}

/* cli_state.h */
const char *fit_rung_over(uint32_t route_sessions,
			  const struct program_limits *limits,
			  uint64_t kept_free_bytes, uint32_t *unit_homes,
			  const struct axis_arguments_record *axis_arguments,
			  uint32_t enough, uint32_t *sessions_out)
{
	const char *const focus =
		axis_arguments != NULL ?
			axis_arguments->selected[AXIS_FOCUS_VALUE] :
			NULL;
	const char *const *const rungs = fit_rungs_of(
		&model_options()->splits[execution_placement], focus);
	*sessions_out = 0;
	if (axis_arguments == NULL || rungs == NULL || rungs[0] == NULL ||
	    axis_arguments->batch_floor != 0u)
		return NULL;
	const struct slot_fit fit = { NULL, kept_free_bytes, unit_homes,
				      false };
	const uint32_t beside =
		sessions_beside_second(&fit, limits, route_sessions);
	if ((beside != 0u &&
	     !rung_weighed_over(limits->context_token_limit, beside)) ||
	    /* the first rung that holds enough is the ladder's: the run's settings are it already */
	    (beside >= enough && fit_rung_running(rungs[0])))
		return NULL;
	uint32_t most = 0;
	const char *const rung = fit_rung_held(limits, kept_free_bytes,
					       unit_homes,
					       axis_arguments->explicit_count,
					       axis_arguments->explicit_values,
					       focus, 1u, enough, &most);
	const uint32_t served = tensor_served_sessions(limits);
	most = most < served ? most : served;
	/* at as many, a rung beside that program goes before settings that hold them only without it */
	if (rung == NULL || most < route_sessions ||
	    (most == route_sessions &&
	     (beside == route_sessions || rung_spends_second)))
		return NULL;
	*sessions_out = most;
	return rung;
}

/* cli_state.h */
bool fit_rung_yields_tie(const char *rung)
{
	return rung != NULL &&
	       (rung_spends_second || strstr(rung, "--wide_rows=") != NULL);
}

/* cli_state.h */
bool batch_weighed_unheld(result_status planned, const char *rung,
			  uint32_t spared_from)
{
	return session_slots_max && spared_from == 0u &&
	       (rung != NULL || planned == STATUS_OUT_OF_MEMORY);
}

/* cli_state.h */
void fit_rung_report(FILE *stream, const char *rung, uint32_t sessions,
		     uint32_t spared_from, uint32_t context_most)
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	const bool spare = split->fit_spare_word != NULL &&
			   strcmp(rung, split->fit_spare_word) == 0;
	/* thin steps at max: not one session, and the most the rung holds (fit_rung_for, fit_rung_over) */
	if (spared_from != 0u)
		(void)fprintf(stream,
			      "session slots: %s%" PRIu32
			      " session(s) of %" PRIu32
			      " tokens at this command's settings%s; %" PRIu32
			      " with",
			      session_slots_max ? "max: " : "", spared_from,
			      context_most,
			      spare && spared_from == 1u && sessions == 1u ?
				      " (one: nothing runs beside it)" :
			      spared_from >= sessions ?
				      " (only without --rows' second program)" :
				      "",
			      sessions);
	else if (session_slots_max && !batch_serving())
		(void)fprintf(
			stream,
			"session slots: max: not one session of %" PRIu32
			" tokens fits the cards at this command's settings;"
			" the split's fit ladder holds %" PRIu32 " with",
			context_most, sessions);
	else
		(void)fprintf(
			stream,
			"session slots: %" PRIu32 " session(s) of %" PRIu32
			" tokens do not fit the cards at this command's settings;"
			" the split's fit ladder holds them with",
			sessions, context_most);
	(void)fputc(' ', stream);
	/* a BATCH at max whose settings hold several sessions: the count that keeps them */
	char settings_kept[FIT_RUNG_BYTES] = "";
	if (batch_serving() && session_slots_max &&
	    spared_from >= AXIS_BATCH_AUTO_LEAST_SESSIONS)
		(void)snprintf(settings_kept, sizeof(settings_kept),
			       "; --session_slots=%" PRIu32
			       " keeps this command's own settings",
			       spared_from);
	for (const char *letter = rung; *letter != '\0'; letter++)
		(void)fputc(*letter == '\n' ? ' ' : *letter, stream);
	/* other rows round a prompt longer than a chunk at their own chunks (V-S1, 13 Dec 2026); a rung of another TP
	 * sum order says what it changes */
	if (fit_rung_order_changing(split, rung))
		(void)fprintf(stream, " (%s): the command runs again with it\n",
			      split->fit_rung_order_note != NULL ?
				      split->fit_rung_order_note :
				      "another TP sum order");
	else
		(void)fprintf(
			stream,
			" (the same outputs%s%s%s): the command runs again with it\n",
			strstr(rung, "--wide_rows=") != NULL ?
				" of prompts within one chunk; a longer prompt rounds at these rows" :
				"",
			batch_serving() && split->batch_fit_rung_note != NULL ?
				split->batch_fit_rung_note :
				"",
			settings_kept);
}

static bool fast_front(const struct axis_arguments_record *arguments)
{
	return arguments != NULL && arguments->choice != NULL &&
	       strcmp(arguments->choice->value[AXIS_EXACTNESS_VALUE], "fast") ==
		       0 &&
	       model_options()->splits[execution_placement].front_math_key !=
		       NULL;
}

/* cli_state.h */
bool batch_one_wide(const struct axis_arguments_record *arguments,
		    uint32_t sessions, const int64_t held[ORACLES])
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	return (sessions == 1u || (sessions == 0u && fast_front(arguments))) &&
	       held[ORACLE_WIDE] == 1 && held[ORACLE_SET] <= 1 &&
	       held[ORACLE_FALLBACK] <= 1 && held[ORACLE_FALLBACK_WIDE] <= 1 &&
	       session_slots_max && arguments != NULL &&
	       arguments->selected[AXIS_CONCURRENCY_VALUE] == NULL &&
	       wide_rows == AXIS_BATCH_WIDE_ROWS && split->wide_map != NULL &&
	       split->wide_map(pack);
}

/* cli_state.h */
uint32_t batch_oracle_over_rung(const struct axis_arguments_record *arguments,
				const int64_t held[ORACLES],
				uint32_t rung_sessions, bool rung_yields_tie,
				uint32_t full, bool weighs_more,
				uint32_t search_end)
{
	/* more sessions than the rung's: at as many, its thin steps' wider prompt steps stay (hybrid 1214, 512K, 2
	 * sessions each: BATCH's 2 streams +24.6 %, a 50K prompt's first token 13.2 -> 15.1 s; 21 Dec 2026), but not
	 * over a BATCH that holds as many at the wide rows, one of more than a full step also with its fallback knobs
	 */
	const bool takes_tie =
		rung_yields_tie ||
		(search_end != 0u &&
		 (held[ORACLE_WIDE] == (int64_t)rung_sessions ||
		  (weighs_more && rung_sessions > full &&
		   held[ORACLE_FALLBACK_WIDE] == (int64_t)rung_sessions)));
	const uint32_t floor =
		batch_one_wide(arguments, rung_sessions, held) ?
			1u :
		rung_sessions < AXIS_BATCH_AUTO_LEAST_SESSIONS ?
			AXIS_BATCH_AUTO_LEAST_SESSIONS :
		weighs_more && rung_sessions >= full &&
				full_step_outweighs(full, rung_sessions) ?
			full :
		takes_tie ? rung_sessions :
			    rung_sessions + 1u;
	/* an oracle without an answer takes no rung's place (a rerun over thin steps has them to go back to) */
	int64_t answered[ORACLES];
	for (uint32_t kind = 0; kind < ORACLES; kind++)
		answered[kind] = held[kind] < 0 ? 0 : held[kind];
	uint32_t best_kind = ORACLES;
	(void)batch_oracle_best(answered, floor - 1u, &best_kind);
	if (best_kind == ORACLES)
		return ORACLES;
	return search_end != 0u ?
		       batch_oracle_most(answered, floor, search_end, true) :
		       batch_oracle_taken(answered, floor);
}

/* The split's prompt arithmetic word, also when the user gave it. */
static uint32_t *front_math(const struct model_split_support *split)
{
	const char *const key = split->front_math_key;
	return key != NULL ? fit_rung_numbers(key, strlen(key)) : NULL;
}

/* cli_state.h */
bool front_may_narrow(const struct axis_arguments_record *arguments)
{
	if (!large_front() || !fast_front(arguments) ||
	    arguments->batch_floor != 0)
		return false;
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	const int count = arguments->explicit_count;
	char *const *const words = arguments->explicit_values;
	const uint32_t *const math = front_math(split);
	if (math == NULL || split->wide_map == NULL || !split->wide_map(pack) ||
	    explicit_key("--wide_rows=", count, words) ||
	    (prefill_join_tail != 0 &&
	     explicit_key("--prefill_join_tail=", count, words)) ||
	    ((*math & split->front_upper) != 0 &&
	     explicit_key(split->front_math_key, count, words)))
		return false;
	const uint32_t rows = wide_rows;
	wide_rows = AXIS_BATCH_WIDE_ROWS;
	const bool allowed = given_words_stand(count, words);
	wide_rows = rows;
	return allowed;
}

/* cli_state.h */
uint32_t front_sessions(const struct slot_fit *fit,
			const struct program_limits *limits)
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	uint32_t *const math = front_math(split);
	if (math == NULL)
		return 0;
	const uint32_t saved = *math, join = prefill_join_tail;
	*math &= ~split->front_upper;
	prefill_join_tail = 0;
	const uint32_t most =
		narrower_sessions(fit, limits, AXIS_BATCH_WIDE_ROWS);
	prefill_join_tail = join;
	*math = saved;
	const uint32_t served = tensor_served_sessions(limits);
	return most < served ? most : served;
}

/* cli_state.h */
uint32_t front_sessions_needed(void)
{
	const uint32_t least =
		model_options()->splits[execution_placement].front_sessions;
	return !session_slots_max && session_slots > least ? session_slots :
							     least;
}

/* cli_state.h */
void front_report(const struct axis_arguments_record *arguments)
{
	if (!fast_front(arguments))
		return;
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	const uint32_t *const math = front_math(split);
	if (math == NULL)
		return;
	(void)printf(
		"exactness=fast: --wide_rows=%u --prefill_join_tail=%u %s%u\n",
		wide_rows, prefill_join_tail, split->front_math_key, *math);
}

/* cli_state.h */
void narrower_front_hint(FILE *stream)
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	const char *const key = split->front_math_key;
	const uint32_t *const math = front_math(split);
	(void)fprintf(stream, "try --wide_rows=%u", AXIS_BATCH_WIDE_ROWS);
	if (prefill_join_tail != 0)
		(void)fputs(" --prefill_join_tail=0", stream);
	if (math != NULL && (*math & split->front_upper) != 0)
		(void)fprintf(stream, " %s%u", key,
			      *math & ~split->front_upper);
	(void)fputs(" (narrower prefill steps)\n", stream);
}

/* cli_state.h */
bool front_sessions_refused(void)
{
	const uint32_t least =
		model_options()->splits[execution_placement].front_sessions;
	if (session_slots >= least)
		return false;
	(void)fprintf(
		stderr,
		"refused: --wide_rows=%u requires %u sessions, only %u selected\n",
		wide_rows, least, session_slots);
	narrower_front_hint(stderr);
	return true;
}

#define WIDE_ROWS_NARROWER \
	1024u /* the refusal's trial: wide steps of half the default rows, whose step arrays and graphs are smaller */

/* Not even one session of the context fits: refused, the context never shrunk. When the run's wide steps are wider
 * than WIDE_ROWS_NARROWER, the same fit is tried there (the trial's plans alone see that --wide_rows) and the refusal
 * names the sessions it holds. True (failed). */
bool sessions_max_refused(const struct slot_fit *fit,
			  const struct program_limits *limits)
{
	const uint32_t rows = large_front() ? AXIS_BATCH_WIDE_ROWS :
					      WIDE_ROWS_NARROWER;
	const uint32_t narrower =
		wide_rows > rows ? narrower_sessions(fit, limits, rows) : 0;
	if (narrower != 0)
		(void)fprintf(
			stderr,
			"session slots: max: not even one session of %" PRIu32
			" tokens fits the cards at --wide_rows=%" PRIu32
			"; --wide_rows=%u fits %" PRIu32
			" (narrower prefill steps); the context is never shrunk\n",
			limits->context_token_limit, wide_rows, rows, narrower);
	else
		(void)fprintf(
			stderr,
			"session slots: max: not even one session of %" PRIu32
			" tokens fits the cards; the context is never shrunk "
			"(give a smaller --context_tokens or --session_slots)\n",
			limits->context_token_limit);
	if (large_front())
		narrower_front_hint(stderr);
	return true;
}

/* An explicit --session_slots=N that the cards do not hold at the context: refused before any load, with the fit's
 * numbers (the most that fit at this context, the longest context of N, each card's free memory and budget); the
 * count and the context are never shrunk. best_named: a line before it named BATCH's sessions too (cli_run.c
 * batch_auto_explicit, or batch_unheld_thin's: BATCH may hold more than thin steps, and --session_slots=max then takes
 * BATCH), so the most at this context is thin steps' alone, not what max takes. True (failed). */
bool sessions_refused(const struct slot_fit *fit,
		      const struct program_limits *limits,
		      const uint64_t *budget_bytes_of_card, bool best_named)
{
	result_status most_refusal = STATUS_OK, context_refusal = STATUS_OK;
	const bool batch =
		batch_count_fixed(); /* original BATCH runs its count only */
	const uint32_t most = batch ? 0u :
				      slots_most(fit, limits, &most_refusal);
	const uint32_t context =
		slots_context_most(fit, limits, &context_refusal);
	(void)fprintf(stderr,
		      "session slots: %" PRIu32 " sessions of %" PRIu32
		      " tokens do not fit the cards",
		      limits->session_capacity, limits->context_token_limit);
	if (!batch)
		(void)fprintf(stderr, "; at this context %" PRIu32 " fit%s",
			      most, best_named ? " with thin steps" : "");
	/* the count itself: max may hold fewer, as it plans without what a model saves for a given count alone */
	if (!batch && !best_named && most != 0u)
		(void)fprintf(stderr,
			      " (--session_slots=%" PRIu32 " takes them)",
			      most);
	if (context != 0)
		(void)fprintf(stderr,
			      "; %" PRIu32
			      " sessions fit up to --context_tokens=%" PRIu32,
			      limits->session_capacity, context);
	(void)fprintf(stderr, "%s; nothing is shrunk; cards (free/budget MiB):",
		      most_refusal != STATUS_OK ||
				      context_refusal != STATUS_OK ?
			      " (a trial plan was refused)" :
			      "");
	for (uint32_t card = 0; card < card_count; card++)
		(void)fprintf(
			stderr, " %" PRIu64 "/%" PRIu64,
			(uint64_t)(descriptions[card].memory_free_bytes /
				   BYTES_PER_MIB),
			(uint64_t)(budget_bytes_of_card[card] / BYTES_PER_MIB));
	(void)fputc('\n', stderr);
	if (large_front()) {
		const uint32_t other =
			narrower_sessions(fit, limits, AXIS_BATCH_WIDE_ROWS);
		(void)fprintf(
			stderr,
			"session slots: %u fit at --wide_rows=%u, %u at %u rows\n",
			most, wide_rows, other, AXIS_BATCH_WIDE_ROWS);
		narrower_front_hint(stderr);
	}
	return true;
}
