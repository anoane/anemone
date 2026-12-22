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
	uint32_t rows = wide_rows > step_rows ? wide_rows : step_rows;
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
			speculative >= SPECULATIVE_DEVICE ? draft_block : 0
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
		  uint32_t *unit_homes, bool without_images)
{
	const struct engine_option_values values = engine_values();
	/* the elastic pool's budget (cli_engine_start.c's pool_attached): every slot's first step, STEP_POOL_SAFETY_MIB
	 * more kept free on each card and the split's least on the first */
	const bool elastic = session_pool != 0;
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
		.elastic_sessions = elastic,
		.without_images = without_images,
		.step_graphs = step_graphs != 0,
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
	const struct model_tensor_operations *const tensor = model_tensor();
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
	return tensor_plan_tried(limits, kept_free_bytes, unit_homes, false);
}

struct model_tensor_facts tensor_facts(void)
{
	struct model_tensor_facts facts = { 0 };
	if (tensor_model != NULL)
		model_tensor()->facts(tensor_model, &facts);
	return facts;
}

#define FIT_BISECTION_PARTS 2u /* each trial halves what is left */

/* Whether limits' sessions fit, as session_fit says (STATUS_OUT_OF_MEMORY: they do not; any other refusal is the
 * placement's, the limits' or the plan's own); the TP plan is made, then released (no plan is left). */
MUST_CHECK static result_status slots_fit(const struct slot_fit *fit,
					  const struct program_limits *limits)
{
	if (!tensor_placement_selected())
		return session_fit(fit->cards, limits);
	const result_status status =
		tensor_plan_tried(limits, fit->kept_free_bytes, fit->unit_homes,
				  fit->without_images);
	if (status == STATUS_OK) {
		model_tensor()->destroy(tensor_model);
		tensor_model = NULL;
		plan = NULL;
	}
	return status;
}

/* A BATCH serve: TP4_EXL3 BATCH (--batch_rows) at most STEP_BATCH_MAXIMUM_SESSIONS, the model's own BATCH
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

/* The model's own BATCH, which runs exactly STEP_BATCH_MAXIMUM_SESSIONS sessions (its programs'). */
static bool batch_count_fixed(void)
{
	const struct engine_option_values values = engine_values();
	return is_serving && model_options()->batch_selected(&values);
}

/* The most sessions of limits' context that fit, 1 to SERVING_SLOTS_MOST by bisection (the arena grows with the count;
 * a trial count's refusal is taken as not fitting); a BATCH serve 1 to STEP_BATCH_MAXIMUM_SESSIONS (its round table's
 * sessions), the model's own BATCH only its STEP_BATCH_MAXIMUM_SESSIONS. 0 when none does: then *refusal_out is the
 * refusal of the last count tried (one session; the fixed BATCH's eight) other than STATUS_OUT_OF_MEMORY, which no
 * count changes, else STATUS_OK. */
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
	/* one session first: a refusal other than memory there is the placement's own, which no count changes */
	uint32_t fits = 0,
		 refused = (batch_serving() ? STEP_BATCH_MAXIMUM_SESSIONS :
					      SERVING_SLOTS_MOST) +
			   1u;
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

/* The longest context, in the run's model's context granules up to limits' (TP: from its candidate context), at which
 * limits' sessions fit, by bisection (a trial context's refusal is taken as not fitting): 0 when none does, with
 * *refusal_out as slots_most's. */
static uint32_t context_most(const struct slot_fit *fit,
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
		status = slots_fit(fit, &trial);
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
 * sessions (the driver refuses more: step_batch_verifiers_attach), a program equal to an earlier one dropped, and the
 * menu through
 * the first that holds a whole step of every session (draft_positions + 1 rows and a walk each), the larger ones
 * dropped with their step prices: a step takes the fewest-row program holding its rows and its drafting sessions, so
 * no step of that many sessions takes them. A menu where none holds such a step keeps every program; without the
 * device draft a session's step is one row; without --batch_verifiers a program's walks are its rows / (draft
 * positions + 1) (the driver's rule). */
void batch_menu_trim(uint32_t sessions)
{
	if (!is_serving || batch_rows[0] == 0 || batch_count_fixed() ||
	    sessions == 0)
		return;
	const uint32_t session_rows =
		speculative >= SPECULATIVE_DEVICE ? draft_positions + 1u : 1u;
	uint32_t rows[PROGRAM_BATCH_COSTS] = { 0 },
		 walks[PROGRAM_BATCH_COSTS] = { 0 },
		 prices[SERVING_BATCH_COSTS] = { 0 };
	uint32_t kept = 0;
	for (uint32_t index = 0;
	     index < PROGRAM_BATCH_COSTS && batch_rows[index] != 0; index++) {
		const uint32_t given = batch_verifiers[index];
		const uint32_t own =
			given != 0 ? (given < sessions ? given : sessions) : 0u;
		bool repeated = false;
		for (uint32_t other = 0; other < kept; other++)
			repeated = repeated ||
				   (rows[other] == batch_rows[index] &&
				    walks[other] == own);
		if (repeated)
			continue;
		rows[kept] = batch_rows[index];
		walks[kept] = own;
		prices[kept] =
			index < SERVING_BATCH_COSTS ? batch_step_us[index] : 0u;
		kept++;
		const uint32_t steps_walks =
			own != 0 ? own : batch_rows[index] / session_rows;
		if (batch_rows[index] >= sessions * session_rows &&
		    steps_walks >= sessions)
			break;
	}
	(void)memcpy(batch_rows, rows, sizeof(rows));
	(void)memcpy(batch_verifiers, walks, sizeof(walks));
	if (batch_step_us[0] != 0 && batch_step_us[1] != 0)
		(void)memcpy(batch_step_us, prices, sizeof(prices));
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
			      true) == STATUS_OK) {
		const struct model_tensor_facts facts = tensor_facts();
		images.card = facts.image_card;
		images.free_bytes = facts.image_card_free_bytes;
		model_tensor()->destroy(tensor_model);
		tensor_model = NULL;
		plan = NULL;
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
	if (!session_slots_max) {
		batch_menu_trim(limits->session_capacity);
		return tensor_plan_prepare(limits, kept_free_bytes, unit_homes);
	}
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
	if (most != 0)
		batch_menu_trim(most);
	return refusal != STATUS_OK ?
		       refusal :
	       most == 0 ?
		       STATUS_OUT_OF_MEMORY :
		       tensor_plan_prepare(limits, kept_free_bytes, unit_homes);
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
 * line names the bound in place of the advice of a shorter context. Where the selected row's set needs one session
 * count (TP4_EXL3 BATCH's 8) and the serve runs its concurrency=balanced row instead, the line says so. The line ends
 * with each card's free memory as the fit read it (describe the cards), so a fit that counted another process's
 * memory shows there. */
void sessions_fit_report(uint32_t most, uint32_t served,
			 const struct program_limits *limits,
			 const struct axis_choice *slots_unmet)
{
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
	if (slots_unmet != NULL)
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

/* cli_state.h */
const char *fit_rung_held(const struct program_limits *limits,
			  uint64_t kept_free_bytes, uint32_t *unit_homes,
			  int count, char *const *values, const char *focus,
			  uint32_t sessions, uint32_t *most_out)
{
	static const char wide_key[] = "--wide_rows=";
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	const char *const *rung =
		batch_serving() ? split->batch_fit_rungs :
		focus != NULL && strcmp(focus, "prefill") == 0 &&
				split->prefill_fit_rungs != NULL ?
				  split->prefill_fit_rungs :
				  split->fit_rungs;
	/* the exact recipe's outputs are recorded at one width and one TP sum order: its ladder keeps the command's
	 * width (each rung's other words) and takes no rung of another order */
	const bool exact = numerics == NUMERICS_EXACT;
	static char held_words[FIT_RUNG_BYTES];
	const struct slot_fit fit = { NULL, kept_free_bytes, unit_homes,
				      false };
	for (; rung != NULL && *rung != NULL; rung++) {
		if (fit_rung_exact_skipped(split, *rung))
			continue;
		uint32_t *numbers[FIT_RUNG_WORDS_MOST],
			kept[FIT_RUNG_WORDS_MOST];
		uint32_t words = 0;
		size_t written = 0;
		bool usable = true;
		for (const char *word = *rung; usable && *word != '\0';) {
			const size_t bytes = strcspn(word, "\n");
			const char *const equals = memchr(word, '=', bytes);
			const size_t key_bytes =
				equals != NULL ? (size_t)(equals - word) + 1u :
						 0u;
			const bool skipped =
				exact && key_bytes == sizeof(wide_key) - 1u &&
				strncmp(word, wide_key, key_bytes) == 0;
			uint32_t *const target =
				key_bytes != 0u ?
					fit_rung_numbers(word, key_bytes) :
					NULL;
			/* a key the command gives: the user's word stands (so the rerun's words end the ladder) */
			for (int index = ARGUMENTS_BEFORE_THE_OPTIONS;
			     usable && !skipped && index < count; index++)
				usable = strncmp(values[index], word,
						 key_bytes) != 0;
			usable = usable &&
				 (skipped ||
				  (target != NULL &&
				   words < FIT_RUNG_WORDS_MOST &&
				   written + bytes + 1u < sizeof(held_words)));
			if (usable && !skipped) {
				numbers[words] = target;
				kept[words++] = *target;
				*target = (uint32_t)strtoul(equals + 1, NULL,
							    DECIMAL_BASE);
				if (written != 0u)
					held_words[written++] = '\n';
				memcpy(held_words + written, word, bytes);
				written += bytes;
				held_words[written] = '\0';
			}
			word += bytes + (word[bytes] == '\n' ? 1u : 0u);
		}
		struct program_limits trial = *limits;
		trial.row_capacity = effective_row_capacity();
		trial.session_capacity = sessions;
		const uint32_t run_tail_rows = prefill_tail_rows;
		prefill_tail_rows = tail_rows_resolved();
		result_status refusal = STATUS_OK;
		const uint32_t most =
			usable && words != 0u && most_out != NULL ?
				slots_most(&fit, &trial, &refusal) :
				0u;
		const bool held = usable && words != 0u &&
				  (most_out != NULL ? most >= sessions :
						      slots_fit(&fit, &trial) ==
							      STATUS_OK);
		prefill_tail_rows = run_tail_rows;
		while (words != 0u) {
			words--;
			*numbers[words] = kept[words];
		}
		if (held) {
			if (most_out != NULL)
				*most_out = most;
			return held_words;
		}
	}
	return NULL;
}

/* cli_state.h */
const char *fit_rung_for(result_status planned, uint32_t fitted,
			 const struct program_limits *limits,
			 uint64_t kept_free_bytes, uint32_t *unit_homes,
			 const struct axis_arguments_record *axis_arguments,
			 uint32_t *sessions_out)
{
	const bool batch = batch_serving();
	/* thin steps and BATCH below a count given: that count (one for max); a BATCH serve the user chose, with no
	 * count, also under BATCH's least, then one where not even that fits */
	const bool short_of_count = planned == STATUS_OUT_OF_MEMORY;
	const bool short_of_least = batch && session_slots_max &&
				    planned == STATUS_OK &&
				    fitted < AXIS_BATCH_AUTO_LEAST_SESSIONS;
	*sessions_out = 0;
	if (axis_arguments == NULL || (!short_of_count && !short_of_least) ||
	    (batch && axis_arguments->batch_floor != 0u))
		return NULL;
	const uint32_t wanted[] = {
		batch && session_slots_max ? AXIS_BATCH_AUTO_LEAST_SESSIONS :
					     limits->session_capacity,
		batch && session_slots_max && short_of_count ? 1u : 0u
	};
	/* thin steps at max: the most the rung holds (its rerun's max, at most the split's served sessions), which
	 * concurrency=balanced weighs against BATCH's (batch_oracle_over_rung) */
	const uint32_t served = tensor_served_sessions(limits);
	uint32_t most = 0;
	for (size_t index = 0;
	     index < sizeof(wanted) / sizeof(wanted[0]) && wanted[index] != 0u;
	     index++) {
		const char *const rung = fit_rung_held(
			limits, kept_free_bytes, unit_homes,
			axis_arguments->explicit_count,
			axis_arguments->explicit_values,
			axis_arguments->selected[AXIS_FOCUS_VALUE],
			wanted[index],
			session_slots_max && !batch ? &most : NULL);
		if (rung != NULL) {
			*sessions_out =
				session_slots_max && !batch ?
					(most < served ? most : served) :
					wanted[index];
			return rung;
		}
	}
	return NULL;
}

/* cli_state.h */
uint32_t batch_oracle_over_rung(const int64_t held[ORACLES],
				uint32_t rung_sessions, uint32_t batch_most,
				bool most_sessions)
{
	/* more sessions than the rung's: at as many, its thin steps' wider prompt steps stay (hybrid 1214, 512K, 2
	 * sessions each: BATCH's 2 streams +24.6 %, a 50K prompt's first token 13.2 -> 15.1 s; 21 Dec 2026) */
	const uint32_t floor = rung_sessions >= AXIS_BATCH_AUTO_LEAST_SESSIONS ?
				       rung_sessions + 1u :
				       AXIS_BATCH_AUTO_LEAST_SESSIONS;
	uint32_t best_kind = ORACLES;
	(void)batch_oracle_best(held, floor - 1u, &best_kind);
	if (floor > batch_most || best_kind == ORACLES)
		return ORACLES;
	return most_sessions ? best_kind : batch_oracle_taken(held, floor);
}

#define WIDE_ROWS_NARROWER \
	1024u /* the refusal's trial: wide steps of half the default rows, whose step arrays and graphs are smaller */

/* Not even one session of the context fits: refused, the context never shrunk. When the run's wide steps are wider
 * than WIDE_ROWS_NARROWER, the same fit is tried there (the trial's plans alone see that --wide_rows) and the refusal
 * names the sessions it holds. True (failed). */
bool sessions_max_refused(const struct slot_fit *fit,
			  const struct program_limits *limits)
{
	uint32_t narrower = 0;
	if (wide_rows > WIDE_ROWS_NARROWER) {
		const uint32_t run_wide_rows = wide_rows;
		const uint32_t run_tail_rows = prefill_tail_rows;
		wide_rows = WIDE_ROWS_NARROWER;
		prefill_tail_rows = tail_rows_resolved();
		struct program_limits trial = *limits;
		trial.row_capacity = effective_row_capacity();
		result_status refusal = STATUS_OK;
		narrower = slots_most(fit, &trial, &refusal);
		narrower = refusal == STATUS_OK ? narrower : 0u;
		wide_rows = run_wide_rows;
		prefill_tail_rows = run_tail_rows;
	}
	if (narrower != 0)
		(void)fprintf(
			stderr,
			"session slots: max: not even one session of %" PRIu32
			" tokens fits the cards at --wide_rows=%" PRIu32
			"; --wide_rows=%u fits %" PRIu32
			" (narrower prefill steps); the context is never shrunk\n",
			limits->context_token_limit, wide_rows,
			WIDE_ROWS_NARROWER, narrower);
	else
		(void)fprintf(
			stderr,
			"session slots: max: not even one session of %" PRIu32
			" tokens fits the cards; the context is never shrunk "
			"(give a smaller --context_tokens or --session_slots)\n",
			limits->context_token_limit);
	return true;
}

/* An explicit --session_slots=N that the cards do not hold at the context: refused before any load, with the fit's
 * numbers (the most that fit at this context, the longest context of N, each card's free memory and budget); the
 * count and the context are never shrunk. best_named: a line before it named the best fit (cli_run.c
 * batch_auto_explicit: BATCH may hold more than thin steps, and --session_slots=max then takes BATCH), so the most
 * at this context is thin steps' alone, not what max takes. True (failed). */
bool sessions_refused(const struct slot_fit *fit,
		      const struct program_limits *limits,
		      const uint64_t *budget_bytes_of_card, bool best_named)
{
	result_status most_refusal = STATUS_OK, context_refusal = STATUS_OK;
	const bool batch =
		batch_count_fixed(); /* original BATCH runs its count only */
	const uint32_t most = batch ? 0u :
				      slots_most(fit, limits, &most_refusal);
	const uint32_t context = context_most(fit, limits, &context_refusal);
	(void)fprintf(stderr,
		      "session slots: %" PRIu32 " sessions of %" PRIu32
		      " tokens do not fit the cards",
		      limits->session_capacity, limits->context_token_limit);
	if (!batch)
		(void)fprintf(
			stderr, "; at this context %" PRIu32 " fit%s", most,
			best_named ?
				" with thin steps" :
				" (--session_slots=max, the default, takes them)");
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
	return true;
}
