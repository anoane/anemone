/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_engine_start.c: the serve start: the program list, the cards, each program's preparation and the engine.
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
#include "cli_row_logits.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "cli_model_folder.h"
#include "models/model_registry.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "cli_axes.h"
#include "engine/runtime/step/step.h"
#include "engine/program/program_attach.h"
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
#include "models/model_head_offload.h"
#include "models/model_encoder.h"

#define CHUNK_ROWS_DIVISOR \
	4u /* wide and full programs of wide_rows, a quarter of it, ..., down to the least wide rows */
#define THIN_TAIL_KINDS \
	2u /* --prefill_thin_tail with FRONT_TAIL_ALL: full and wide thin-tail programs */
#define THIN_TAIL_LEAST_ROWS \
	16u /* --prefill_thin_tail: full programs of 16 to 56 rows, 8 apart (thin steps' forms) */
#define PREFILL_CHUNK_CAPS \
	2u /* global and decoder-only caps may each need another prepared chunk size */
#define LADDER_INSERTED_SIZES \
	2u /* --prefill_ladder_1024's and --prefill_ladder_1536's sizes, inserted behind wide_rows */
#define LADDER_SECOND 1u /* chunk_rows' place behind wide_rows */
#define LADDER_HALVING \
	2u /* above the model's ladder top: wide_rows, then its half and that half's halves */
#define LADDER_HALVES \
	2u /* --prefill_ladder_halves: 512 and 128 of a ladder of 1,024, 256 and 64 rows */
#define PROGRAM_FORMS 2u /* text programs, image programs */
static struct step_companion_program tensor_companions[MOST_PROGRAMS];

/* Whether model_plan's programs take images: the run's model has an encoder, enabled on the plan, and the plan's recipe
 * is not the exact reference, which admits text even when the pack also contains a vision tower. */
bool model_images_are_enabled(const struct model_program_operations *model,
			      const struct model_plan *model_plan)
{
	return model_plan != NULL && model_encoder() != NULL &&
	       model_encoder()->describe(model_plan).enabled &&
	       model->limits_of(model_plan)->official_reference == 0;
}

bool large_front(void)
{
	return wide_rows != 0 &&
	       wide_rows ==
		       model_options()->splits[execution_placement].front_rows;
}

/* The programs a serve prepares, in engine_failed_to_start's order (the step driver's), of the parsed options alone: on
 * a TP split with --batch_rows its BATCH programs, else THIN ones (serve_program_rule); then the chunk ladder's
 * WIDE ones and with --full_steps its FULL ones; on a TP split the tails and thin tails. */
void serve_programs_choose(bool tensor, struct serve_programs *chosen)
{
	*chosen = (struct serve_programs){ 0 };
	uint32_t most_rows = step_rows[0] < LINEAR_MAXIMUM_ROWS ?
				     step_rows[0] :
				     LINEAR_MAXIMUM_ROWS;
	/* the THIN programs' rows, each above the one before it and at most most_rows; 0: no such program */
	const uint32_t thin_rows[MOST_THIN_PROGRAMS] = {
		1, session_slots > 1 ? SERVING_PAIR_ROWS : 0, step_rows[1],
		most_rows
	};
	/* --batch_rows: BATCH programs of those rows in place of the thin ones (the engine's decode steps, any
	 * sessions) */
	chosen->batch = batch_rows[0] != 0 && tensor;
	chosen->verifiers_given = batch_verifiers[0] != 0;
	for (uint32_t index = 0;
	     index < PROGRAM_BATCH_COSTS && batch_rows[index] != 0; index++)
		for (uint32_t other = 0; other < index; other++)
			chosen->rows_repeat = chosen->rows_repeat ||
					      batch_rows[other] ==
						      batch_rows[index];
	for (uint32_t index = 0; chosen->batch && index < PROGRAM_BATCH_COSTS &&
				 batch_rows[index] != 0;
	     index++) {
		chosen->programs[chosen->count++] = (struct serve_program){
			PROGRAM_BATCH, batch_rows[index],
			batch_verifiers[index], SERVE_BATCH_ROWS, 0
		};
		chosen->verifiers_given = chosen->verifiers_given &&
					  batch_verifiers[index] != 0;
		most_rows = batch_rows[index] > most_rows ? batch_rows[index] :
							    most_rows;
	}
	uint32_t before = 0;
	for (uint32_t thin = 0; !chosen->batch && thin < MOST_THIN_PROGRAMS;
	     thin++) {
		if (thin_rows[thin] <= before || thin_rows[thin] > most_rows)
			continue;
		before = thin_rows[thin];
		chosen->programs[chosen->count++] =
			(struct serve_program){ PROGRAM_THIN, before, 0,
						SERVE_THIN_ROWS, 0 };
	}
	chosen->first_count = chosen->count;
	chosen->most_rows = most_rows;
	/* behind the thin programs, chunks of wide_rows, a quarter of it, ..., at least the least wide rows, which ends
	 * the ladder (a prompt's rows below it go in thin steps): wide ones for the front rows, full ones for the rows
	 * behind the front (the engine picks a size: scheduler.c). Above the model's ladder top (its prefill schedule:
	 * the first model's: 1,024): wide_rows, 512, 256, 64 (the exact plan's whole multiples of 256 and its tail's
	 * 64; the fast plan's 2,048 + 512 + 64 of a 2.7K prompt). */
	const struct model_prefill_schedule *const schedule =
		model_options()->prefill_schedule;
	const struct model_exact_plan *const exact = &model_descriptor()->exact;
	uint32_t chunk_rows[MOST_CHUNK_PROGRAMS + LADDER_INSERTED_SIZES +
			    MODEL_LADDER_FINE_MOST + PREFILL_CHUNK_CAPS +
			    LADDER_HALVES],
		chunk_count = 0;
	/* Only front rows use the wider program. Keep the existing cuts and
     * arithmetic of both kinds for all shorter regions. */
	const bool large = large_front();
	if (large)
		chosen->programs[chosen->count++] =
			(struct serve_program){ PROGRAM_WIDE, wide_rows, 0,
						SERVE_CHUNK_LADDER, 0 };
	for (uint32_t rows = large ? wide_rows / LADDER_HALVING : wide_rows;
	     rows >= STEP_WIDE_LEAST_ROWS &&
			     chunk_count<MOST_CHUNK_PROGRAMS; rows = rows>
				     schedule->ladder_top ?
		     schedule->ladder_top / LADDER_HALVING :
	     rows == schedule->ladder_top / LADDER_HALVING &&
			     wide_rows > schedule->ladder_top ?
		     rows / LADDER_HALVING :
		     rows / CHUNK_ROWS_DIVISOR)
		chunk_rows[chunk_count++] = rows;
	if (chunk_count != 0 && chunk_count < MOST_CHUNK_PROGRAMS &&
	    chunk_rows[chunk_count - 1u] != STEP_WIDE_LEAST_ROWS)
		chunk_rows[chunk_count++] = STEP_WIDE_LEAST_ROWS;
	/* --prefill_ladder_1024: the ladder top's own programs behind wide_rows' (the exact plan's whole
	 * multiples of 256: a region of 1,024 to 2,047 whole rows in one step fewer; BATCH programs take the thin ones'
	 * place, so MOST_PROGRAMS holds them) */
	if (prefill_ladder_1024 != 0 && chunk_count > 1u &&
	    chunk_rows[0] > schedule->ladder_top) {
		memmove(&chunk_rows[LADDER_SECOND + 1u],
			&chunk_rows[LADDER_SECOND],
			(chunk_count - 1u) * sizeof(chunk_rows[0]));
		chunk_rows[LADDER_SECOND] = schedule->ladder_top;
		chunk_count++;
	}
	/* --prefill_ladder_1536: the schedule's 1,536-row programs too (a region of 1,536 to 2,047 whole rows, e.g.
	 * Curtis's 2K cell's 1,024 + 512, in one step; each split half 768 rows) */
	if (prefill_ladder_1536 != 0 && chunk_count > 1u &&
	    chunk_rows[0] > schedule->ladder_1536_rows) {
		memmove(&chunk_rows[LADDER_SECOND + 1u],
			&chunk_rows[LADDER_SECOND],
			(chunk_count - 1u) * sizeof(chunk_rows[0]));
		chunk_rows[LADDER_SECOND] = schedule->ladder_1536_rows;
		chunk_count++;
	}
	/* Fine ladder and explicit caps, in the ladder's order. A single slot cannot decode beside another prompt, so
	 * its decoder-only cap prepares no extra programs. The global cap is also used to qualify its numerics. */
	uint32_t extra_rows[MODEL_LADDER_FINE_MOST + PREFILL_CHUNK_CAPS] = { 0 };
	for (uint32_t fine = 0;
	     prefill_ladder_fine != 0 && fine < schedule->ladder_fine_count;
	     fine++)
		extra_rows[fine] = schedule->ladder_fine_rows[fine];
	extra_rows[MODEL_LADDER_FINE_MOST] = prefill_chunk_rows;
	extra_rows[MODEL_LADDER_FINE_MOST + 1u] =
		session_slots > 1u ? prefill_decode_rows : 0u;
	for (uint32_t extra = 0;
	     chunk_count > 1u &&
	     extra < MODEL_LADDER_FINE_MOST + PREFILL_CHUNK_CAPS;
	     extra++) {
		if (extra_rows[extra] == 0)
			continue;
		uint32_t at = 0;
		while (at < chunk_count && chunk_rows[at] > extra_rows[extra])
			at++;
		if (at == 0 || at == chunk_count ||
		    chunk_rows[at] == extra_rows[extra])
			continue;
		memmove(&chunk_rows[at + 1u], &chunk_rows[at],
			(chunk_count - at) * sizeof(chunk_rows[0]));
		chunk_rows[at] = extra_rows[extra];
		chunk_count++;
	}
	/* --prefill_ladder_halves: behind a size its half, where the next one is smaller */
	for (uint32_t at = 0, halves = prefill_ladder_halves * LADDER_HALVES;
	     halves != 0 && at + 1u < chunk_count; at++) {
		const uint32_t half = chunk_rows[at] / LADDER_HALVING;
		if (half <= chunk_rows[at + 1u])
			continue;
		uint32_t *const next = &chunk_rows[at + 1u];
		memmove(next + 1u, next,
			(chunk_count - at - 1u) * sizeof(*next));
		*next = half;
		chunk_count++;
		halves--;
	}
	const enum program_kind chunk_kinds[] = {
		PROGRAM_WIDE, full_steps != 0 ? PROGRAM_FULL : PROGRAM_WIDE
	};
	for (uint32_t kind = 0;
	     kind < sizeof(chunk_kinds) / sizeof(chunk_kinds[0]) &&
	     (kind == 0 || chunk_kinds[kind] != chunk_kinds[0]);
	     kind++)
		for (uint32_t step = 0;
		     step < chunk_count && chosen->count < MOST_PROGRAMS;
		     step++)
			chosen->programs[chosen->count++] =
				(struct serve_program){ chunk_kinds[kind],
							chunk_rows[step], 0,
							SERVE_CHUNK_LADDER, 0 };
	/* Only the full kind can join a tail or taper. Keep the wide ladder unchanged. */
	if ((prefill_join_tail != 0 &&
	     prefill_join_tail < PREFILL_JOIN_UPPER) ||
	    prefill_taper_applied() != 0) {
		const uint32_t cold[] = { prefill_join_tail != 0 ?
						  PREFILL_JOIN_ROWS :
						  PREFILL_TAPER_ROWS,
					  prefill_join_tail != 0 ?
						  PREFILL_JOIN_LAST :
						  PREFILL_TAPER_LAST };
		for (uint32_t index = 0;
		     index < sizeof(cold) / sizeof(cold[0]) &&
		     chosen->count < MOST_PROGRAMS;
		     index++)
			chosen->programs[chosen->count++] =
				(struct serve_program){ PROGRAM_FULL,
							cold[index], 0,
							SERVE_CHUNK_LADDER, 0 };
	}
	/* --prefill_tail_rows: a full program of the exact plan's tail, two 64-row chunks a step in their forms (and
	 * with 320 one of five, with 448 one of five and one of seven); --prefill_front_tail: a wide one of two for the
	 * front region's tail too; a tail of 0 rows (a model whose exact plan has no tail program) is none */
	const struct {
		enum program_kind kind;
		uint32_t rows;
		bool wanted;
	} tails[] = { { PROGRAM_FULL, exact->tail_rows,
			prefill_tail_rows != 0 },
		      { PROGRAM_FULL, exact->tail_long_rows,
			prefill_tail_rows >= exact->tail_long_rows },
		      { PROGRAM_FULL, exact->tail_most_rows,
			prefill_tail_rows == exact->tail_most_rows },
		      { PROGRAM_WIDE, exact->tail_rows,
			prefill_tail_rows != 0 && prefill_front_tail != 0 },
		      { PROGRAM_WIDE, exact->tail_long_rows,
			prefill_tail_rows >= exact->tail_long_rows &&
				prefill_front_tail == FRONT_TAIL_ALL },
		      { PROGRAM_WIDE, exact->tail_most_rows,
			prefill_tail_rows == exact->tail_most_rows &&
				prefill_front_tail == FRONT_TAIL_ALL } };
	for (uint32_t tail = 0; tail < sizeof(tails) / sizeof(tails[0]) &&
				tensor && chosen->count < MOST_PROGRAMS;
	     tail++)
		if (tails[tail].wanted && tails[tail].rows != 0)
			chosen->programs[chosen->count++] =
				(struct serve_program){ tails[tail].kind,
							tails[tail].rows, 0,
							SERVE_TAIL, 0 };
	/* --prefill_thin_tail: full programs of 16 to 56 rows, 8 apart: the tail's rows short of a 64-row chunk but its
	 * row of logits in one step, each row in a thin step's forms; with --prefill_front_tail=2 wide ones too */
	for (uint32_t kind = 0;
	     kind <
	     (prefill_front_tail == FRONT_TAIL_ALL ? THIN_TAIL_KINDS : 1u);
	     kind++)
		for (uint32_t rows = THIN_TAIL_LEAST_ROWS;
		     prefill_thin_tail == 1u && rows < STEP_WIDE_LEAST_ROWS &&
		     tensor && chosen->count < MOST_PROGRAMS;
		     rows += LINEAR_MAXIMUM_ROWS)
			chosen->programs[chosen->count++] =
				(struct serve_program){
					kind == 0 ? PROGRAM_FULL : PROGRAM_WIDE,
					rows, 0, SERVE_THIN_TAIL, 0
				};
	/* The same total can represent a different cut. Keep both views explicit. */
	bool pairs_only = false;
	const bool automatic = tensor && chosen->batch &&
			       prefill_thin_tail == PREFILL_BATCH_TAIL &&
			       session_slots != 0 &&
			       session_slots == cold_batch_slots(&pairs_only) &&
			       tensor_facts().cold_program_room;
	if (chosen->batch &&
	    (prefill_pairs == 1u ||
	     (prefill_pairs == MODEL_DEFAULT_AUTO && automatic))) {
		const uint32_t pairs[][LADDER_HALVING] = {
			{ exact->tail_rows, exact->tail_rows },
			{ exact->tail_rows, STEP_WIDE_LEAST_ROWS },
			{ STEP_FULL_GRANULE_ROWS, exact->tail_rows },
			{ exact->tail_long_rows, STEP_WIDE_LEAST_ROWS }
		};
		for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]) &&
				   chosen->count < MOST_PROGRAMS;
		     i++)
			chosen->programs[chosen->count++] =
				(struct serve_program){
					PROGRAM_FULL, pairs[i][0] + pairs[i][1],
					0, SERVE_PAIRED_FULL, pairs[i][0]
				};
	}
	/* Append after ordinary programs so graph capture keeps their priority. */
	if (tensor && prefill_join_tail == PREFILL_JOIN_UPPER) {
		const uint32_t ordinary[] = { PREFILL_UPPER_SHORT_ROWS,
					      PREFILL_UPPER_LONG_ROWS };
		const uint32_t fitted[] = { PROGRAM_QUARTER_ROWS,
					    STEP_HALF_MOST_ROWS,
					    PROGRAM_THREE_QUARTER_ROWS,
					    PREFILL_UPPER_LONG_ROWS };
		const struct model_tensor_facts facts = tensor_facts();
		const bool extra = facts.fitted_auxiliary;
		/* The 512-row program always runs on the main cards. */
		if (facts.packed_upper && chosen->count < MOST_PROGRAMS)
			chosen->programs[chosen->count++] =
				(struct serve_program){ PROGRAM_FULL,
							PROGRAM_EIGHTH_ROWS, 0,
							SERVE_PADDED_FULL, 0 };
		const uint32_t *const sizes = extra ? fitted : ordinary;
		const size_t count =
			extra ? sizeof(fitted) / sizeof(fitted[0]) :
				sizeof(ordinary) / sizeof(ordinary[0]);
		for (size_t i = 0; i < count && chosen->count < MOST_PROGRAMS;
		     i++)
			chosen->programs[chosen->count++] =
				(struct serve_program){ PROGRAM_FULL, sizes[i],
							0, SERVE_PADDED_FULL,
							0 };
	}
	if (tensor && prefill_join_tail == PREFILL_JOIN_PADDED)
		for (uint32_t rows = STEP_FULL_GRANULE_ROWS;
		     rows <= wide_rows && chosen->count < MOST_PROGRAMS;
		     rows += STEP_FULL_GRANULE_ROWS)
			chosen->programs[chosen->count++] =
				(struct serve_program){ PROGRAM_FULL, rows, 0,
							SERVE_PADDED_FULL, 0 };
	if ((prefill_ladder_1536 == PREFILL_LADDER_GUARDED ||
	     (prefill_ladder_1536 == MODEL_DEFAULT_AUTO && automatic &&
	      !pairs_only)) &&
	    chosen->batch && full_steps != 0 && chunk_count > 1u &&
	    chunk_rows[0] > schedule->ladder_1536_rows &&
	    chosen->count < MOST_PROGRAMS)
		chosen->programs[chosen->count++] =
			(struct serve_program){ PROGRAM_FULL,
						schedule->ladder_1536_rows, 0,
						SERVE_GUARDED_FULL, 0 };
}

bool serve_half_chunk_is_made(void)
{
	struct serve_programs chosen;
	bool made = false;
	serve_programs_choose(false, &chosen);
	for (uint32_t index = 0; index < chosen.count; index++)
		made = made || (chosen.programs[index].kind == PROGRAM_FULL &&
				chosen.programs[index].rows ==
					wide_rows / LADDER_HALVING);
	return made;
}

/* The step line of a program of the serve's list */
static const char *serve_program_step(const struct serve_program *own)
{
	static const char *const steps[SERVE_PROGRAM_RULES] = {
		"prepare a BATCH program",
		"prepare a program",
		"prepare a wide program",
		"prepare a tail program",
		"prepare a thin-tail program",
		"prepare a padded full program",
		"prepare a guarded full program",
		"prepare a paired full program"
	};
	return own->rule == SERVE_CHUNK_LADDER && own->kind == PROGRAM_FULL ?
		       "prepare a full program" :
		       steps[own->rule];
}

/* A program of the serve's list on target, a TP split's with its companions */
MUST_CHECK result_status serve_program_prepare(
	const struct serve_program_target *target,
	const struct serve_program *own, struct execution_program **program_out,
	struct step_companion_program *companions_out)
{
	if (target->tensor_programs == NULL)
		return target->model->program_prepare(
			target->plan, target->backend, target->cards,
			target->descriptions, own->kind, own->rows,
			program_out);
	/* Keep the ordinary forms beside writers. With no waiter override
	 * the decoder cap excludes larger widths on this split. */
	const bool solo_full =
		prefill_join_tail == PREFILL_JOIN_UPPER &&
		own->kind == PROGRAM_FULL && own->rule == SERVE_CHUNK_LADDER &&
		(session_slots == 1u ||
		 (prefill_decode_rows != 0 && own->rows > prefill_decode_rows &&
		  prefill_decode_waiters == 0)) &&
		tensor_facts().fitted_auxiliary;
	return model_tensor()->program_prepare(
		target->tensor_programs, target->backend, target->cards,
		target->descriptions, own->kind, own->rows, own->verifiers,
		own->rule == SERVE_PADDED_FULL, solo_full,
		own->rule == SERVE_GUARDED_FULL, own->pair_first, program_out,
		companions_out);
}

/* The image program of a text program on target: of its kind and rows */
MUST_CHECK result_status
serve_image_program_prepare(const struct serve_program_target *target,
			    const struct execution_program *text,
			    struct execution_program **image_out)
{
	if (text->padded_full || text->guarded.layers != 0 ||
	    text->pair_first != 0) {
		*image_out = NULL;
		return STATUS_OK;
	}
	if (target->tensor_programs != NULL)
		return model_tensor()->image_program_prepare(
			target->tensor_programs, target->backend, target->cards,
			target->descriptions, text->kind, text->row_count,
			image_out);
	return target->model->image_program_prepare == NULL ?
		       STATUS_UNSUPPORTED :
		       target->model->image_program_prepare(
			       target->plan, target->backend, target->cards,
			       target->descriptions, text->kind,
			       text->row_count, image_out);
}

/* --original_head_offload=2's flight banks on target, over count text programs and their image programs (or NULL) */
MUST_CHECK result_status
serve_head_banks_create(const struct serve_program_target *target,
			const struct execution_program *const *texts,
			const struct execution_program *const *images,
			uint32_t count, struct model_head_banks **banks_out)
{
	return model_head_offload()->banks_create(target->plan, target->backend,
						  target->cards, texts, images,
						  count, banks_out);
}

/* The second forms of the programs, and with_images of their image programs, for the steps beside decoders, where the
 * model has any; a line with what they are. A TP split and flight banks take none (step_images.h). */
MUST_CHECK static result_status
beside_programs_prepared(const struct serve_program_target *target,
			 bool with_images)
{
	if (target->model->beside_program_prepare == NULL ||
	    target->tensor_programs != NULL || head_offload_banked())
		return STATUS_OK;
	result_status status = STATUS_OK;
	uint32_t prepared = 0;
	uint64_t launches = 0;
	for (uint32_t form = 0; form < (with_images ? PROGRAM_FORMS : 1u);
	     form++) {
		struct execution_program **const made =
			form == 0 ? beside_programs : beside_image_programs;
		for (uint32_t index = 0;
		     index < program_count && status == STATUS_OK; index++) {
			status = target->model->beside_program_prepare(
				target->plan, target->backend, target->cards,
				target->descriptions, programs[index]->kind,
				programs[index]->row_count, form != 0,
				&made[index]);
			prepared += made[index] != NULL ? 1u : 0u;
			for (uint32_t card = 0; made[index] != NULL &&
						card < made[index]->card_count;
			     card++)
				launches +=
					made[index]->cards[card].launch_count;
		}
	}
	const uint64_t host_kib =
		launches * sizeof(struct kernel_launch) / BYTES_PER_KIB;
	if (prepared != 0 && status == STATUS_OK)
		(void)fprintf(stderr,
			      "programs beside decoders: %" PRIu32
			      " second forms, %" PRIu64 " launches, %" PRIu64
			      " KiB of host memory\n",
			      prepared, launches, host_kib);
	return status;
}

static bool has_beside_programs(void)
{
	bool has = false;
	for (uint32_t index = 0; index < program_count; index++)
		has = has || beside_programs[index] != NULL ||
		      beside_image_programs[index] != NULL;
	return has;
}

/* The users of a step of row_count rows at most: max_users, or as many as have a round's least rows in it. */
static uint32_t shared_step_most(uint32_t max_users, uint32_t row_count)
{
	const uint32_t held = row_count / SHARED_ROUND_LEAST_ROWS;
	return max_users < held ? max_users : held;
}

/* The programs for more sessions than choice's, up to its most, behind the one for that many in list: of row_count
 * rows, and where choice asks for them and the usual steps have a slab of rows, in two slabs too */
MUST_CHECK static bool
wider_programs_failed(const struct serve_program_target *target,
		      uint32_t row_count, struct pair_step_choice choice,
		      struct execution_program **list, uint32_t *count)
{
	const uint32_t most = shared_step_most(choice.max_users, row_count),
		       least = choice.sessions + 1u, /* three: two slabs' */
		most_rows = row_count == LINEAR_MAXIMUM_ROWS &&
					    choice.target_rows > row_count ?
				    choice.target_rows :
				    row_count;
	bool failed = false;
	for (uint32_t rows = row_count; rows <= most_rows && !failed;
	     rows += LINEAR_MAXIMUM_ROWS)
		for (uint32_t sessions = least; sessions <= most && !failed;
		     sessions++) {
			choice.sessions = sessions;
			failed = step_failed(
				"prepare a program of several drafting sessions",
				target->model->pair_program_prepare(
					target->plan, target->backend,
					target->cards, target->descriptions,
					rows, &list[*count], &choice));
			*count += !failed && list[*count] != NULL ? 1u : 0u;
		}
	if (!failed && most_rows > row_count &&
	    most >= SHARED_SLABS_LEAST_USERS)
		(void)printf(
			"steps of %u users or more: up to %" PRIu32
			" rows where their proposals are likely to stand\n",
			SHARED_SLABS_LEAST_USERS, most_rows);
	return failed;
}

/* The program in which two sessions draft (model_program.h's pair_program_prepare), behind every other one of the
 * driver's, and from how many writing sessions on the engine takes it; a line with either, or why it has no effect. No
 * session waits for a step (scheduler_flights.c, users_due) while as many as write may be in flight, so the line
 * names that number where it is the larger one. */
MUST_CHECK static bool
pair_program_failed(const struct serve_program_target *target,
		    uint32_t row_count,
		    struct engine_description_record *description)
{
	if (target->tensor_programs != NULL ||
	    target->model->pair_program_prepare == NULL)
		return false;
	struct execution_program *made = NULL;
	struct pair_step_choice choice = { 0 };
	if (step_failed("prepare the program of two drafting sessions",
			target->model->pair_program_prepare(
				target->plan, target->backend, target->cards,
				target->descriptions, row_count, &made,
				&choice)))
		return true;
	const char *const idle =
		pipeline_steps <= 1u ?
			"one step at a time" :
		description->draft_policy != NULL &&
				description->draft_policy->depth_policy ==
					DRAFT_DEPTH_ADAPTIVE ?
			"--draft_policy sets each round's depth by the last one" :
		row_count < SERVING_PAIR_LEAST_ROWS ?
			"it needs --rows=4 or more, for each user the last token and a draft behind it" :
		made == NULL ?
			"it needs the draft on the cards, at least 2 session slots and the head on its card" :
			NULL;
	if ((choice.users_from | choice.lane_users_from) != 0 && idle != NULL)
		(void)printf("steps of several users: %" PRIu32
			     " and beside a prompt %" PRIu32
			     " without effect: %s\n",
			     choice.users_from, choice.lane_users_from, idle);
	if (idle != NULL)
		choice = (struct pair_step_choice){ 0 };
	if (choice.users_from != 0 &&
	    description->session_slot_count <= pipeline_steps) {
		(void)printf(
			"steps of several users: %" PRIu32
			" without effect: every session slot has a step of its own in flight\n",
			choice.users_from);
		choice.users_from = 0;
	}
	description->pair_users_from = choice.users_from;
	description->lane_pair_users_from = choice.lane_users_from;
	description->lane_pair_steps = choice.lane_steps;
	description->lane_more_steps_from = choice.lane_more_from;
	description->pair_prices = choice.prices;
	if (choice.users_from != 0) {
		programs[program_count++] = made;
		return wider_programs_failed(target, row_count, choice,
					     programs, &program_count);
	}
	target->model->program_destroy(made);
	return false;
}

/* Report only after pool_attached has applied the final slot count. A shared step needs a writer beyond
 * the queue's depth. Beside a prompt one slot belongs to the reader, and at most `beside` steps of the lane fly, of a
 * pipeline as deep as the driver's. These checks do not change the programs. */
void serve_pair_notices(FILE *out,
			const struct engine_description_record *description,
			uint32_t rows, uint32_t users, uint32_t lane_users,
			uint32_t beside)
{
	beside = beside < pipeline_steps ? beside : pipeline_steps;
	const uint32_t slots = description->session_slot_count;
	const uint32_t from = description->pair_users_from;
	const uint32_t first = from > pipeline_steps ? from :
						       pipeline_steps + 1u;
	const bool main_active =
		from != 0 && users >= SHARED_STEP_LEAST_USERS && first <= slots;
	if (main_active)
		(void)fprintf(out,
			      "steps of up to %" PRIu32 " users: from %" PRIu32
			      " users who write answers on, %" PRIu32
			      " rows at most, %" PRIu32 " steps in flight\n",
			      shared_step_most(users, rows), first, rows,
			      pipeline_steps);
	else if (from != 0)
		(void)fprintf(out,
			      "--pair_users_from=%" PRIu32
			      " without effect: no shared step fits %" PRIu32
			      " slots\n",
			      from, slots);
	const uint32_t lane = description->lane_pair_users_from;
	const uint32_t cap = description->lane_pair_steps;
	uint32_t steps = cap != 0 && cap < beside ? cap : beside;
	const uint32_t more = description->lane_more_steps_from;
	if (steps < beside && more != 0 &&
	    more <= (lane > steps ? lane : steps + 1u))
		steps++;
	const uint32_t lane_first = lane > steps ? lane : steps + 1u;
	const bool lane_active = lane != 0 && beside != 0 &&
				 lane_users >= SHARED_STEP_LEAST_USERS &&
				 lane_first < slots;
	if (lane_active) {
		(void)fprintf(out,
			      "decode lane: steps of up to %" PRIu32
			      " users from %" PRIu32
			      " users who write answers on, %" PRIu32
			      " in flight at most then\n",
			      shared_step_most(lane_users, rows), lane_first,
			      steps);
		if (more > lane_first && more < slots && steps < beside)
			(void)fprintf(out,
				      "decode lane: %" PRIu32
				      " in flight from %" PRIu32
				      " users who write answers on\n",
				      steps + 1u, more);
	} else if (lane != 0)
		(void)fprintf(
			out,
			"--lane_pair_users_from=%" PRIu32
			" without effect: no shared step fits beside a prompt in %" PRIu32
			" slots\n",
			lane, slots);
	if (!main_active && !lane_active && model_options()->pair_idle != NULL)
		model_options()->pair_idle(out);
}

static bool
pair_steps_reported(const struct engine_description_record *description,
		    uint32_t rows)
{
	if (is_serving)
		serve_pair_notices(stdout, description, rows,
				   step_drafting_users(driver, rows),
				   step_drafting_users(step_lane_of(driver),
						       rows),
				   step_lane_beside(driver));
	return true;
}

/* The split's card headroom (model_split_support's card_free_mib_least): after the arenas and before the step graphs,
 * the first card in the split's order (the startup line's card 0) keeps at least that free memory, else the start is
 * refused with a line, before any request: below it the split's first request was measured to fault there. */
MUST_CHECK static result_status headroom_held(void)
{
	const uint32_t least_mib =
		model_options()->splits[execution_placement].card_free_mib_least;
	struct card_description_record now;
	if (least_mib == 0u || card_count == 0u ||
	    backend_cuda_value.card_describe(card_order[0], &now) != STATUS_OK)
		return STATUS_OK;
	const uint64_t free_mib = now.memory_free_bytes / BYTES_PER_MIB;
	if (free_mib >= least_mib)
		return STATUS_OK;
	(void)fprintf(
		stderr,
		"refused: card 0 keeps %" PRIu64
		" MiB free after the arenas, below the %" PRIu32
		" MiB this GPU split needs there (below it its first request faulted on card 0, "
		"RELEASE_NOTES.md's Limits): give fewer --session_slots or a shorter --context_tokens\n",
		free_mib, least_mib);
	return STATUS_UNSUPPORTED;
}

/* --session_pool=elastic: each card's pool budget, its free memory once everything else is on it (arenas' static
 * parts, graphs, launchers) less --card_memory_kept_free_mib, the split's least free on card 0 and
 * STEP_POOL_SAFETY_MIB, then the pool attached to the driver ("elastic session pool: card N budget MiB, granule KiB"
 * a card), refused unless each card backs one session's whole context and every other slot's first step at once.
 * --session_slots=max serves as many as the budgets back so (step_pool_sessions_backed) where the fit planned more:
 * the description's count, said on a line. */
#define POOL_BYTES_PER_KIB 1024u
#define LANE_LEAST_PIPELINE 2u /* a lane runs beside a pipeline only */
MUST_CHECK static result_status
pool_attached(struct engine_description_record *description)
{
	if (tensor_model == NULL) {
		(void)fprintf(
			stderr,
			"refused: --session_pool=elastic serves the TP splits\n");
		return STATUS_UNSUPPORTED;
	}
	if (session_pool_growth != 0 &&
	    session_pool_growth < POOL_GROWTH_LEAST) {
		(void)fprintf(
			stderr,
			"refused: --session_pool_growth takes 0 (off) or %u tokens and more\n",
			POOL_GROWTH_LEAST);
		return STATUS_UNSUPPORTED;
	}
	uint64_t budgets[BACKEND_MAXIMUM_CARDS] = { 0 };
	const uint64_t kept =
		((uint64_t)card_memory_kept_free_mib + STEP_POOL_SAFETY_MIB) *
		BYTES_PER_MIB;
	const uint64_t least = (uint64_t)model_options()
				       ->splits[execution_placement]
				       .card_free_mib_least *
			       BYTES_PER_MIB;
	result_status status = STATUS_OK;
	for (uint32_t card = 0; card < card_count && status == STATUS_OK;
	     card++) {
		struct card_description_record now;
		status = backend_cuda_value.card_describe(card_order[card],
							  &now);
		const uint64_t held = kept + (card == 0 ? least : 0);
		budgets[card] = status == STATUS_OK &&
						now.memory_free_bytes > held ?
					now.memory_free_bytes - held :
					0;
		if (status == STATUS_OK)
			(void)printf(
				"elastic session pool: card %" PRIu32
				" budget %" PRIu64 " MiB, granule %" PRIu64
				" KiB, reach ahead %" PRIu32 " tokens\n",
				card, (uint64_t)(budgets[card] / BYTES_PER_MIB),
				pool_granule_bytes[card] / POOL_BYTES_PER_KIB,
				session_pool_ahead);
	}
	status = status != STATUS_OK ?
			 status :
			 step_pool_attach(driver, pool_granule_bytes, budgets,
					  session_pool_ahead);
	status = status != STATUS_OK || session_pool_tokens == 0 ?
			 status :
			 step_pool_cap(driver, session_pool_tokens);
	status = status != STATUS_OK || session_host_copy == 0 ?
			 status :
			 step_pool_host_attach(driver,
					       STEP_POOL_HOST_FLUSH_TOKENS);
	if (status == STATUS_OK && session_host_copy != 0)
		(void)printf(
			"elastic session pool: host copy of every slot's growing ranges, a download every %u tokens of "
			"a session\n",
			STEP_POOL_HOST_FLUSH_TOKENS);
	/* the fit's floor (cli_fit.c), by the cards' own granules, held at once: one session's whole context and every
	 * other slot's first step, a step of one token (its reach step_pool_first_reach, the fit's
	 * elastic_floor_tokens); first steps alone under --session_pool_tokens, which is there to run the pool short */
	uint64_t need[BACKEND_MAXIMUM_CARDS] = { 0 },
		 whole_need[BACKEND_MAXIMUM_CARDS] = { 0 },
		 granules[BACKEND_MAXIMUM_CARDS] = { 0 };
	const uint32_t first = step_pool_first_reach(
		session_pool_ahead, description->context_token_limit);
	const uint32_t whole = session_pool_tokens != 0 ?
				       1u :
				       description->context_token_limit;
	const uint32_t longest = whole > first ? whole : first;
	const uint32_t planned = description->session_slot_count;
	const uint32_t backed =
		status == STATUS_OK ? step_pool_sessions_backed(driver, whole) :
				      0;
	if (session_slots_max && backed != 0 && backed < planned) {
		(void)printf(
			"elastic session pool: --session_slots=max serves %" PRIu32
			" of the %" PRIu32
			" sessions the fit planned, as many as every card backs beside one of %" PRIu32
			" tokens, each at its first %" PRIu32 " tokens\n",
			backed, planned, longest, first);
		description->session_slot_count = backed;
		session_slots = backed;
		if (large_front() && front_sessions_refused())
			return STATUS_OUT_OF_MEMORY;
	}
	const uint32_t others = description->session_slot_count - 1u;
	for (uint32_t card = 0;
	     status == STATUS_OK && card < card_count &&
	     step_pool_need(driver, 1, need, granules) &&
	     step_pool_need(driver, whole, whole_need, granules);
	     card++) {
		const uint64_t held = whole_need[card] + need[card] * others;
		if (held <= granules[card])
			continue;
		(void)fprintf(
			stderr,
			"refused: the elastic session pool's card %" PRIu32
			" backs %" PRIu64 " MiB, short of the %" PRIu64
			" MiB one session of %" PRIu32
			" tokens and the first %" PRIu32 " tokens of %" PRIu32
			" more hold at once: give fewer --session_slots, a shorter --context_tokens"
			" or more --session_pool_tokens\n",
			card,
			(uint64_t)(granules[card] * pool_granule_bytes[card] /
				   BYTES_PER_MIB),
			(uint64_t)(held * pool_granule_bytes[card] /
				   BYTES_PER_MIB),
			longest, first, others);
		status = STATUS_UNSUPPORTED;
	}
	if (status == STATUS_OK && session_host_copy == SESSION_HOST_PRIMED)
		status = step_pool_prime(driver,
					 description->session_slot_count);
	return status;
}

/* Each card's free memory, MiB (0: not read). */
static void card_free_read(uint64_t free_mib[BACKEND_MAXIMUM_CARDS])
{
	struct card_description_record now;
	for (uint32_t card = 0; card < card_count; card++)
		free_mib[card] = backend_cuda_value.card_describe(
					 card_order[card], &now) == STATUS_OK ?
					 (uint64_t)(now.memory_free_bytes /
						    BYTES_PER_MIB) :
					 0;
}

/* Refuse the large front if it would spend the serving reserve. */
MUST_CHECK static result_status front_room(void)
{
	const struct model_split_support *const split =
		&model_options()->splits[execution_placement];
	uint64_t free_mib[BACKEND_MAXIMUM_CARDS] = { 0 };
	card_free_read(free_mib);
	for (uint32_t card = 0; card < card_count; card++) {
		if (free_mib[card] >= split->front_free_mib)
			continue;
		(void)fprintf(stderr,
			      "refused: --wide_rows=%" PRIu32 " leaves %" PRIu64
			      " MiB on card %" PRIu32
			      " after graphs, requires %" PRIu32 " MiB\n",
			      wide_rows, free_mib[card], card,
			      split->front_free_mib);
		narrower_front_hint(stderr);
		return STATUS_UNSUPPORTED;
	}
	return STATUS_OK;
}

/* The step graphs (--step_graphs=1; 2: those of the second forms beside decoders too), with what they took of each
 * card's memory, read before and after (the free memory the fit counted from, card_describe): "step graphs: card free
 * MiB 0: A -> B" a card, with 2 "A -> B -> C", B before the second forms'. The fit counts the sessions, not the
 * graphs: a card whose graphs find no more memory (or fill its graph table) runs its later segments eager (the same
 * bits, slower; step.h), and a second line names such cards. */
MUST_CHECK static result_status graphs_prepared(void)
{
	const bool has_beside = step_graphs == STEP_GRAPHS_BESIDE;
	uint64_t before[BACKEND_MAXIMUM_CARDS] = { 0 },
		 own[BACKEND_MAXIMUM_CARDS] = { 0 },
		 after[BACKEND_MAXIMUM_CARDS] = { 0 };
	card_free_read(before);
	/* a TP split's second THIN program that the command did not give costs no other its graphs */
	if (tensor_model != NULL && step_rows[1] != 0 && !second_rows_given)
		step_spare_rows(driver, step_rows[1]);
	result_status status = step_graphs_prepare(driver);
	const struct model_tensor_facts model = tensor_facts();
	for (uint32_t i = 0; i < MODEL_AUXILIARY_WIDTHS && status == STATUS_OK;
	     i++) {
		const struct model_auxiliary_programs *const pair =
			&model.auxiliary[i];
		if (pair->front != NULL)
			status = step_auxiliary_attach(driver, pair->front,
						       model.auxiliary_card,
						       pair->graph);
		if (status == STATUS_OK && pair->merged != NULL)
			status = step_auxiliary_attach(driver, pair->merged,
						       model.auxiliary_card,
						       pair->graph);
	}
	card_free_read(own);
	if (status == STATUS_OK && has_beside)
		status = step_beside_graphs_prepare(driver);
	card_free_read(after);
	(void)printf("step graphs: card free MiB");
	for (uint32_t card = 0; card < card_count; card++) {
		(void)printf(" %" PRIu32 ": %" PRIu64 " -> %" PRIu64, card,
			     before[card], own[card]);
		if (has_beside)
			(void)printf(" -> %" PRIu64, after[card]);
	}
	(void)putchar('\n');
	const uint32_t full_cards = step_graph_full_cards(driver);
	if (status == STATUS_OK && full_cards != 0) {
		(void)printf("step graphs: full on card");
		for (uint32_t card = 0; card < card_count; card++)
			if ((full_cards >> card & 1u) != 0)
				(void)printf(" %" PRIu32, card);
		(void)printf(
			": its later segments run eager (fewer --session_slots or more "
			"--card_memory_kept_free_mib keep every graph)\n");
	}
	if (step_spare_left_out(driver))
		(void)printf("step rows: %" PRIu32
			     " alone, without the program of %" PRIu32
			     " rows: a card has no room for its step graphs\n",
			     step_rows[0], step_rows[1]);
	return status;
}

static struct row_logits_places row_logits_places = { .driver = &driver };

/* No decode lane starts: the model names its knobs that are without effect. False: nothing failed. */
static bool decode_lane_idle(struct engine_description_record *description)
{
	const struct model_options_operations *const options = model_options();
	description->lane_pair_users_from = 0;
	if (options->lane_idle != NULL)
		options->lane_idle(stdout);
	return false; /* nothing failed */
}

/* The decode lane (step.h's step_lane_attach), where the plan or the TP split's tensor model was made with one: its
 * plan, a second queue a card, the thin programs of the serve on them (a TP split's with their groups and launchers, as
 * the driver's) and their driver with a pipeline of the same depth and schedule, joined to the driver before any step;
 * and its logits' places where the driver's steps have theirs. True when a step of it failed; a plan without a lane
 * and a pipeline without depth start none (decode_lane_idle). */
MUST_CHECK static bool
decode_lane_failed(const struct serve_program_target *target,
		   const struct serve_programs *chosen,
		   struct engine_description_record *description)
{
	static struct step_companion_program companions[MOST_PROGRAMS];
	struct model_tensor_programs tensor_programs = { 0 };
	const bool tensor = target->tensor_programs != NULL;
	if (pipeline_steps < LANE_LEAST_PIPELINE || batch_rows[0] != 0)
		return decode_lane_idle(description);
	uint32_t most_beside = 0;
	const result_status status =
		tensor ? model_tensor()->describe_lane(
				 tensor_model, &tensor_programs, &most_beside) :
		target->model->plan_lane_create == NULL ?
			 STATUS_UNSUPPORTED :
			 target->model->plan_lane_create(
				 target->plan, &lane_plan, &most_beside);
	if (status == STATUS_UNSUPPORTED)
		return decode_lane_idle(description);
	bool failed = step_failed("plan the decode lane", status);
	for (uint32_t card = 0; card < card_count && !failed; card++)
		failed = step_failed(
			"open a card's second queue",
			target->backend->queue_open == NULL ?
				STATUS_UNSUPPORTED :
				target->backend->queue_open(target->cards[card],
							    BACKEND_QUEUE_LANE,
							    &lane_cards[card]));
	struct serve_program_target lane = *target;
	lane.plan = tensor ? target->plan : lane_plan;
	lane.cards = lane_cards;
	lane.tensor_programs = tensor ? &tensor_programs : NULL;
	for (uint32_t entry = 0; entry < chosen->count && !failed; entry++) {
		if (chosen->programs[entry].kind != PROGRAM_THIN)
			continue;
		failed = step_failed("prepare a program of the decode lane",
				     serve_program_prepare(
					     &lane, &chosen->programs[entry],
					     &lane_programs[lane_program_count],
					     &companions[lane_program_count]));
		lane_program_count += failed ? 0u : 1u;
	}
	struct pair_step_choice choice = { 0 };
	if (!failed && description->lane_pair_users_from != 0) {
		failed = step_failed(
			"prepare the decode lane's program of two drafting sessions",
			target->model->pair_program_prepare(
				lane.plan, target->backend, lane_cards,
				target->descriptions, chosen->most_rows,
				&lane_programs[lane_program_count], &choice));
		lane_program_count +=
			lane_programs[lane_program_count] != NULL ? 1u : 0u;
		failed = failed ||
			 wider_programs_failed(&lane, chosen->most_rows, choice,
					       lane_programs,
					       &lane_program_count);
	}
	failed =
		failed ||
		step_failed("create the decode lane's driver",
			    step_driver_create(
				    target->backend, lane_cards,
				    (const struct execution_program *const *)
					    lane_programs,
				    lane_program_count, engram,
				    model_step_numbers(instance.model),
				    CARD_WAIT_LIMIT_NANOSECONDS,
				    &lane_driver)) ||
		(tensor &&
		 step_failed(
			 "attach the decode lane's TP groups",
			 step_groups_attach(lane_driver, companions,
					    lane_program_count,
					    tensor_facts().group_members))) ||
		(engram_shared != 0 &&
		 step_failed("share the decode lane's TP n-gram gathers",
			     step_engram_share(lane_driver))) ||
		(step_graphs != 0 &&
		 step_failed("prepare the decode lane's step graphs",
			     step_graphs_prepare(lane_driver))) ||
		(tensor &&
		 (tp_parallel_launch != 0 || step_graphs == 0 ||
		  step_graph_full_cards(lane_driver) != 0) &&
		 step_failed("start the decode lane's TP launchers",
			     step_launchers_start(
				     lane_driver,
				     tp_parallel_launch ==
					     TP_PARALLEL_LAUNCH_FRONT_STEPS))) ||
		step_failed(
			"choose the decode lane's schedule",
			step_pipeline_schedule_choose(
				lane_driver,
				&(const struct step_pipeline_schedule){
					.order = (enum step_pipeline_order)
						pipeline_order,
					/* front and all are the main queues' */
					.arrival =
						pipeline_arrival ==
								STEP_PIPELINE_ARRIVAL_RETURNS ?
							STEP_PIPELINE_ARRIVAL_RETURNS :
							STEP_PIPELINE_ARRIVAL_QUEUED,
					.retire = STEP_PIPELINE_RETIRE_DRAIN,
					.side_copies = STEP_SIDE_COPIES_OFF,
					.group_slack =
						STEP_GROUP_SLACK_PROCESS })) ||
		step_failed("start the decode lane's pipeline",
			    tp_pipeline_overlap != 0 ?
				    step_pipeline_overlap_start(
					    lane_driver, pipeline_steps) :
				    step_pipeline_start(lane_driver,
							pipeline_steps)) ||
		(row_logits_places.steps.part_count != 0 &&
		 step_failed("find the decode lane's logits",
			     row_logits_parts_choose(
				     (const struct execution_program *const *)
					     lane_programs,
				     lane_program_count,
				     description->vocabulary_size,
				     &row_logits_places.lane))) ||
		step_failed("join the decode lane",
			    step_lane_attach(driver, lane_driver, most_beside));
	if (!failed) {
		(void)printf(
			"decode lane: thin steps on each card's second queue, %" PRIu32
			" in flight at most, %" PRIu32
			" while a prompt's step is\n",
			step_pipeline_depth(lane_driver),
			most_beside < pipeline_steps ? most_beside :
						       pipeline_steps);
		lane_driver = NULL; /* the driver's */
	}
	return failed;
}

/* Bind only after the ordinary graph ladder is complete. An unsupported front must
 * leave every ordinary program available. No fall back once a stage has started. */
static MUST_CHECK result_status
fronts_attached(const struct serve_program_target *target)
{
	if (!tensor_model || !model_tensor()->front_prepare || !batch_rows[0] ||
	    !step_graphs || step_graph_full_cards(driver))
		return STATUS_OK;
	for (uint32_t index = 0; index < program_count; index++) {
		const struct execution_program *const wide = programs[index];
		if (wide->kind != PROGRAM_WIDE ||
		    wide->row_count != step_wide_rows(driver))
			continue;
		struct step_front_program front = { 0 };
		result_status status = model_tensor()->front_prepare(
			tensor_model, target->backend, target->cards,
			target->descriptions, wide, CARD_WAIT_LIMIT_NANOSECONDS,
			&front);
		if (status == STATUS_OK) {
			status = step_front_attach(driver, &front);
			if (status != STATUS_OK)
				front.destroy(front.context);
			else
				(void)fprintf(stderr,
					      "TP prompt fronts ready, %" PRIu32
					      " rows in %" PRIu32 " stages\n",
					      wide->row_count *
						      wide->card_count,
					      front.stages);
		}
		return status == STATUS_UNSUPPORTED ? STATUS_OK : status;
	}
	return STATUS_OK;
}

/* The plan's image encoder, if it has one, on the cards' own queues, or with --image_queue on queues of its own: a
 * layer split's, whose encoder shares a card with one stage of the pipeline. A TP split's steps take every card at
 * once, so there its images keep their turns between them. */
MUST_CHECK static result_status images_attached(void)
{
	const struct model_encoder_operations *const encoder = model_encoder();
	const uint32_t card =
		encoder == NULL ? 0u : encoder->describe(plan).encoder_card;
	const uint32_t arithmetic_class = descriptions[card].arithmetic_class;
	return image_queue != 0 && tensor_model == NULL ?
		       step_images_attach_queued(driver, encoder, plan,
						 arithmetic_class) :
		       step_images_attach(driver, encoder, plan,
					  arithmetic_class);
}

/* An ordinary pipeline's side copies (--side_copies, step.h) as they opened: the cards whose large hand-off copies
 * take the copy streams, a card that refused its mailbox keeping them on its own stream. True: nothing fails here. */
static bool side_copies_reported(void)
{
	if (side_copies != 0 && pipeline_steps > 1u && batch_rows[0] == 0 &&
	    tp_pipeline_overlap == 0 && !tensor_placement_selected()) {
		const uint32_t open_cards = step_side_copy_cards(driver);
		(void)printf("side copies: cards");
		for (uint32_t card = 0; card < card_count; card++)
			if ((open_cards >> card & 1u) != 0)
				(void)printf(" %" PRIu32, card);
		(void)fputs(
			open_cards == 0 ?
				" none (every copy on its card's stream)\n" :
				" side-open\n",
			stdout);
	}
	return true;
}

/* --prefill_lead_chunks above 1 where the plain turns between prompts, all it changes, do not choose the prompt
 * (scheduler_flights.c, chunk_turn_after): one line says so. True: nothing fails here. */
static bool
lead_chunks_reported(const struct engine_description_record *description)
{
	const char *const idle =
		description->prefill_lead_chunks <= 1u ?
			NULL :
		description->session_slot_count <= 1u ?
			"one session slot reads one prompt at a time" :
		description->prefill_order != 0 ?
			"--prefill_order chooses the prompt" :
		description->prefill_decode_rows != 0 &&
				step_lane_of(driver) == NULL ?
			"while a session decodes, as --prefill_decode_rows cuts the chunks then" :
			NULL;
	if (idle != NULL)
		(void)printf("prefill lead chunks: %" PRIu32
			     " without effect: %s\n",
			     description->prefill_lead_chunks, idle);
	return true;
}

/* A BATCH menu whose largest program has fewer draft walks than sessions are open: the sessions
 * take turns, which the start says, for a larger menu serves them all in each step. True: it stops nothing. */
MUST_CHECK static bool
batch_turns_reported(const struct engine_description_record *description)
{
	const uint32_t slots = description->session_slot_count;
	const uint32_t held =
		batch_rows[0] != 0 && description->speculative_depth != 0 &&
				step_draft_positions(driver) != 0 ?
			step_batch_sessions(driver) :
			slots;
	if (held < slots)
		(void)printf(
			"batch steps: at most %" PRIu32
			" sessions in one, the draft walks of the largest program "
			"(--batch_rows, --batch_verifiers): the %" PRIu32
			" session slots take turns\n",
			held, description->session_slot_count);
	return true;
}

/* Once the pack is loaded: the n-gram tables, the state, the programs, the driver and the engine over them. Every
 * step ends as step_failed says; true when one failed. The elastic pool's attach may lower the description's session
 * count (--session_slots=max: pool_attached), which the engine then serves. */
MUST_CHECK bool
engine_failed_to_start(struct engine_description_record *description)
{
	/* the model's numbers for engine_create, from the bound instance's descriptor (engine_create takes them as one
	 * record, front_end_seam.h) */
	const struct model_descriptor *const descriptor =
		instance.model->descriptor;
	const struct engine_model_numbers model_numbers = {
		.kept_granule = descriptor->kept_granule,
		.kept_lag = descriptor->kept_lag,
		.cone_layer_count = descriptor->cone.layer_count,
		.cone_window_behind = descriptor->cone.window_behind,
		.cone_rows = descriptor->cone.rows,
		.exact_tail_from = descriptor->exact.tail_from,
		.exact_tail_rows = descriptor->exact.tail_rows,
		.exact_tail_long_rows = descriptor->exact.tail_long_rows,
		.exact_tail_most_rows = descriptor->exact.tail_most_rows
	};
	const bool image_programs_enabled =
		model_images_are_enabled(instance.operations, plan);
	struct serve_programs chosen;
	serve_programs_choose(tensor_model != NULL, &chosen);
	if (prefill_thin_tail == PREFILL_BATCH_TAIL) {
		/* Retain the usual bound everywhere except while filling a lone prompt. */
		const uint32_t decode =
			session_slots == 1u ?
				batch_rows[0] :
				session_slots * (draft_positions + 1u);
		if (chosen.most_rows > decode) {
			description->cold_batch_rows = chosen.most_rows;
			chosen.most_rows = decode;
		}
	}
	result_status status =
		engram != NULL ?
			STATUS_OK :
			engram_open(storage_operations, reader, pack, &engram);
	status = status == STATUS_UNSUPPORTED ?
			 STATUS_OK :
			 status; /* a model without n-grams */
	const struct engram_description *const tables =
		engram != NULL ? engram_description_of(engram) : NULL;
	const struct model_tensor_facts facts = tensor_facts();
	const void *const host_arena = tensor_model != NULL ? facts.host_arena :
							      result.host_arena;
	const uint64_t *const host_offsets =
		tensor_model != NULL ? facts.host_offsets :
				       layout->byte_offset_of_extent;
	for (uint32_t table = 0;
	     engram_disk == NULL && tables != NULL &&
	     table < tables->table_count && status == STATUS_OK;
	     table++) {
		const uint32_t extent =
			pack_units_of(pack)[tables->table_unit_index[table]]
				.first_extent_index;
		status = host_arena == NULL ?
				 STATUS_INVALID_ARGUMENT :
				 engram_attach_entry(
					 engram, table,
					 (const unsigned char *)host_arena +
						 host_offsets[extent]);
	}
	bool failed = step_failed("open the n-gram tables", status) ||
		      (tensor_model == NULL &&
		       step_failed("initialise the state",
				   instance.operations->arena_initialise(
					   plan, &backend_cuda_value, cards,
					   CARD_WAIT_LIMIT_NANOSECONDS)));
	failed = failed ||
		 (head_offload_mode() != 0 &&
		  step_failed("load and qualify original target head offload",
			      model_head_offload()->initialise(
				      plan, pack, storage_operations, reader,
				      &backend_cuda_value, cards,
				      CARD_WAIT_LIMIT_NANOSECONDS)));
	if (!failed && head_offload_mode() != 0)
		model_head_offload()->started_line(plan, stderr);
	struct model_tensor_programs tensor_programs = { 0 };
	failed = failed ||
		 (tensor_model != NULL &&
		  step_failed("describe TP programs",
			      model_tensor()->describe(tensor_model,
						       &tensor_programs)));
	const struct serve_program_target target = {
		.model = instance.operations,
		.plan = plan,
		.backend = &backend_cuda_value,
		.cards = cards,
		.descriptions = descriptions,
		.tensor_programs = tensor_model != NULL ? &tensor_programs :
							  NULL
	};
	const uint32_t row_capacity = effective_row_capacity();
	program_count = 0;
	uint32_t verifiers[MOST_PROGRAMS] = {
		0
	}; /* --batch_verifiers: each BATCH program's, the others 0 */
	failed = failed ||
		 (chosen.batch && chosen.rows_repeat &&
		  batch_verifiers[0] == 0 &&
		  step_failed(
			  "a repeated BATCH row count needs --batch_verifiers",
			  STATUS_INVALID_ARGUMENT));
	/* the BATCH or THIN programs first, each THIN one admitted for the serve's rows and sessions with its experts
	 * resident; a failed THIN one counts, so the stop destroys what it made */
	uint32_t entry = 0;
	for (; entry < chosen.first_count && !failed; entry++) {
		const struct serve_program *const own = &chosen.programs[entry];
		verifiers[program_count] = own->verifiers;
		failed = step_failed(
			serve_program_step(own),
			serve_program_prepare(
				&target, own, &programs[program_count],
				&tensor_companions[program_count]));
		if (own->rule == SERVE_BATCH_ROWS) {
			program_count += failed ? 0u : 1u;
			continue;
		}
		if (!failed &&
		    !serving_program_matches(
			    programs[program_count], own->rows, row_capacity,
			    session_slots, description->context_token_limit)) {
			failed = step_failed(
				"require admitted row/session programs",
				STATUS_UNSUPPORTED);
		}
		if (!failed &&
		    (programs[program_count]->host_expert_count != 0 ||
		     programs[program_count]->expert_pause_count != 0)) {
			failed = step_failed("require resident experts",
					     STATUS_UNSUPPORTED);
		}
		program_count++;
	}
	failed = failed ||
		 (batch_verifiers[0] != 0 && !chosen.verifiers_given &&
		  step_failed("one verifier count a BATCH program",
			      STATUS_INVALID_ARGUMENT));
	for (; entry < chosen.count && !failed; entry++) {
		failed =
			step_failed(serve_program_step(&chosen.programs[entry]),
				    serve_program_prepare(
					    &target, &chosen.programs[entry],
					    &programs[program_count],
					    &tensor_companions[program_count]));
		program_count += failed ? 0u : 1u;
	}
	for (uint32_t index = 0;
	     !failed && image_programs_enabled && index < program_count;
	     index++) {
		failed = step_failed(
			"prepare an image program",
			serve_image_program_prepare(&target, programs[index],
						    &image_programs[index]));
	}
	failed = failed ||
		 step_failed("prepare the second forms beside decoders",
			     beside_programs_prepared(&target,
						      image_programs_enabled));
	failed = failed ||
		 pair_program_failed(&target, chosen.most_rows, description);
	if (!failed && head_offload_banked())
		failed = step_failed(
			"prepare immutable original head program banks",
			serve_head_banks_create(
				&target,
				(const struct execution_program *const *)
					programs,
				image_programs_enabled ?
					(const struct execution_program *const *)
						image_programs :
					NULL,
				program_count, &head_program_banks));
	if (head_program_banks != NULL) {
		const struct model_head_bank_memory memory =
			model_head_offload()->memory(head_program_banks);
		(void)fprintf(
			stderr,
			"original head program banks: host_heap_bytes=%zu source_launch_bytes=%zu "
			"source_leases=%zu thin_programs=%u programs=%u banks=%u program_metadata_bytes=%zu\n",
			memory.heap_bytes, memory.source_launch_bytes,
			memory.source_lease_count, memory.thin_programs,
			memory.program_count, memory.bank_count,
			memory.program_metadata_bytes);
	}
	const struct step_flight_programs *const head_banks =
		head_program_banks != NULL ?
			model_head_offload()->bank_tables(head_program_banks) :
			NULL;
	/* a flight bank's head writes its own logits: no constrained answers there */
	if (!failed && head_banks == NULL &&
	    row_logits_parts_choose(
		    (const struct execution_program *const *)programs,
		    program_count, description->vocabulary_size,
		    &row_logits_places.steps) == STATUS_OK) {
		description->row_logits = row_logits_read;
		description->row_logits_context = &row_logits_places;
		description->row_logits_on_flag =
			model_options()->logits_on_flag != NULL &&
			model_options()->logits_on_flag();
	}
	return failed ||
	       step_failed(
		       "create the driver",
		       step_driver_create(
			       &backend_cuda_value, cards,
			       head_banks != NULL ?
				       head_banks[0].programs :
				       (const struct execution_program *const *)
					       programs,
			       program_count, engram,
			       model_step_numbers(instance.model),
			       CARD_WAIT_LIMIT_NANOSECONDS, &driver)) ||
	       (chosen.verifiers_given &&
		step_failed("attach BATCH verifiers",
			    step_batch_verifiers_attach(driver, verifiers,
							program_count))) ||
	       (tensor_model != NULL &&
		step_failed("attach TP groups",
			    step_groups_attach(driver, tensor_companions,
					       program_count,
					       facts.group_members))) ||
	       (engram_shared != 0 && step_failed("share TP n-gram gathers",
						  step_engram_share(driver))) ||
	       (engram_ahead != 0 && tensor_model != NULL && engram != NULL &&
		step_failed("gather TP n-gram rows ahead",
			    step_engram_ahead(driver))) ||
	       (tensor_model != NULL && tp_parallel_launch != 0 &&
		step_failed("start the TP launchers",
			    step_launchers_start(
				    driver,
				    tp_parallel_launch ==
					    TP_PARALLEL_LAUNCH_FRONT_STEPS))) ||
	       (instance.operations->limits_of(plan)->official_reference == 0 &&
		step_failed("attach image encoder", images_attached())) ||
	       (image_programs_enabled &&
		step_failed(
			"attach image programs",
			step_image_programs_attach(
				driver,
				head_banks != NULL ?
					head_banks[0].image_programs :
					(const struct execution_program *const *)
						image_programs,
				program_count))) ||
	       (has_beside_programs() &&
		step_failed(
			"attach the second forms beside decoders",
			step_beside_programs_attach(
				driver,
				(const struct execution_program *const *)
					beside_programs,
				image_programs_enabled ?
					(const struct execution_program *const *)
						beside_image_programs :
					NULL,
				program_count))) ||
	       (head_banks != NULL &&
		step_failed("attach immutable original head flight banks",
			    step_flight_programs_attach(
				    driver, head_banks,
				    model_head_offload()->bank_count(plan),
				    program_count,
				    model_head_offload()->owner_guard(
					    head_program_banks)))) ||
	       step_failed("page-lock host experts",
			   step_host_experts_attach(
				   driver, host_arena,
				   tensor_model != NULL ?
					   facts.host_bytes :
					   layout->host_byte_count)) ||
	       step_failed("keep the split's card headroom", headroom_held()) ||
	       (step_graphs == 0 && facts.auxiliary_card != NULL &&
		step_failed("auxiliary card needs step graphs",
			    STATUS_INVALID_ARGUMENT)) ||
	       (step_graphs != 0 &&
		step_failed("prepare step graphs", graphs_prepared())) ||
	       (!image_programs_enabled &&
		step_failed("prepare prompt fronts",
			    fronts_attached(&target))) ||
	       (large_front() &&
		step_failed("keep the large front's reserve", front_room())) ||
	       /* eager TP segments need a launcher a card: one thread enqueueing card after card blocks on a full
		* launch queue whose first collective waits for a card not yet enqueued (the exchange's deadline
		* trap) */
	       (tensor_model != NULL && tp_parallel_launch == 0 &&
		(step_graphs == 0 || step_graph_full_cards(driver) != 0 ||
		 image_programs_enabled) &&
		step_failed("start the TP launchers for eager segments",
			    step_launchers_start(driver, false))) ||
	       ((pipeline_steps > 1 || batch_rows[0] != 0) &&
		step_failed(
			"choose the pipeline schedule",
			step_pipeline_schedule_choose(
				driver,
				&(const struct step_pipeline_schedule){
					.order = (enum step_pipeline_order)
						pipeline_order,
					.arrival = (enum step_pipeline_arrival)
						pipeline_arrival,
					.retire = (enum step_pipeline_retire)
						pipeline_retire,
					.side_copies = (enum step_side_copies)
						side_copies,
					.group_slack =
						tp_pipeline_timer_slack != 0 ?
							STEP_GROUP_SLACK_FINE :
							STEP_GROUP_SLACK_PROCESS }))) ||
	       ((pipeline_steps > 1 || batch_rows[0] != 0) &&
		step_failed(
			"start the step pipeline",
			tp_pipeline_overlap != 0 ?
				step_pipeline_overlap_start(driver,
							    pipeline_steps) :
				step_pipeline_start(driver, pipeline_steps))) ||
	       !side_copies_reported() ||
	       decode_lane_failed(&target, &chosen, description) ||
	       (session_pool != 0 &&
		step_failed("attach the elastic session pool",
			    pool_attached(description))) ||
	       !pair_steps_reported(description, chosen.most_rows) ||
	       step_failed("start the engine",
			   engine_create(driver, description, &model_numbers,
					 chosen.most_rows, &engine)) ||
	       !batch_turns_reported(description) ||
	       !lead_chunks_reported(description);
}
