/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The variants of the programs (image rows', and the second forms beside decoders) share the base driver's state and
 * staging, with immutable per-step selection. */
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "step_driver.h"
#include "step_runs.h"
#include "step_images.h"
#include "step_validation.h"

#define PROGRAM_FORMS \
	2u /* of beside_programs: a text step's, an image step's */
#define THEN(call) (status != STATUS_OK ? status : (call))

static bool program_views_match(const struct execution_program *image,
				const struct execution_program *text)
{
	if (image->lease_count != text->lease_count ||
	    (text->lease_count != 0 &&
	     memcmp(image->leases, text->leases,
		    (size_t)text->lease_count * sizeof(*text->leases)) != 0)) {
		return false;
	}
	for (uint32_t card = 0; card < text->card_count; card++) {
		const struct program_card_record *const base =
			&text->cards[card];
		const struct program_card_record *const alternative =
			&image->cards[card];
		if (alternative->view_count != base->view_count ||
		    (base->view_count != 0 &&
		     memcmp(alternative->views, base->views,
			    (size_t)base->view_count * sizeof(*base->views)) !=
			     0)) {
			return false;
		}
	}
	return true;
}

/* The same segments on the same cards, in the same parts: the groups of a TP split are the text program's */
static bool program_segments_match(const struct execution_program *image,
				   const struct execution_program *text)
{
	bool match = image->segment_count == text->segment_count &&
		     image->front_segment_count == text->front_segment_count &&
		     image->draft_segment_first == text->draft_segment_first;
	for (uint32_t segment = 0; match && segment < text->segment_count;
	     segment++)
		match = image->segments[segment].card ==
				text->segments[segment].card &&
			image->segments[segment].stage ==
				text->segments[segment].stage &&
			image->segments[segment].layer ==
				text->segments[segment].layer;
	return match;
}

/* Whether variant may stand in for text, a base program: only its launches differ (step_images.h). */
MUST_CHECK static result_status
variant_checked(const struct step_driver *driver,
		const struct execution_program *variant,
		const struct execution_program *text)
{
	bool unsupported = false;
	if (step_program_problem(variant, driver->programs[0], driver->cards,
				 driver->engram, &unsupported) == NULL &&
	    variant->row_count == text->row_count &&
	    variant->kind == text->kind &&
	    variant->draft_sessions == text->draft_sessions &&
	    variant->cone_rows == text->cone_rows &&
	    program_views_match(variant, text) &&
	    (driver->companion_segments == NULL ||
	     program_segments_match(variant, text)))
		return STATUS_OK;
	LOG_ERROR(
		"step program variants: one differs from its base program in more than its launches");
	return unsupported ? STATUS_UNSUPPORTED : STATUS_INVALID_ARGUMENT;
}

/* A step driver before its first step, pipeline and flight bank: variants may be attached. */
static bool takes_variants(const struct step_driver *driver,
			   uint32_t program_count)
{
	return driver != NULL && program_count != 0 &&
	       program_count == driver->program_count &&
	       driver->sequence == 0 && driver->pipeline == NULL &&
	       driver->flight_bank_count == 0;
}

MUST_CHECK static const struct execution_program **
variant_table(uint32_t entries)
{
	return FAULT_POINT(step_driver_memory) ?
		       NULL :
		       (const struct execution_program **)calloc(
			       entries,
			       sizeof(const struct execution_program *));
}

result_status
step_image_programs_attach(struct step_driver *driver,
			   const struct execution_program *const *programs,
			   uint32_t program_count)
{
	if (!takes_variants(driver, program_count) || programs == NULL ||
	    driver->image_programs != NULL || driver->beside_programs != NULL)
		return STATUS_INVALID_ARGUMENT;
	result_status status = driver->failure;
	/* Neither multi-session drafting nor a padded FULL admits image rows. */
	for (uint32_t index = 0; index < program_count; index++) {
		const struct execution_program *const text =
			driver->programs[index];
		if (programs[index] == NULL &&
		    (text->draft_sessions > 1u || text->padded_full ||
		     text->guarded.layers != 0 || text->pair_first != 0))
			continue;
		status = THEN(variant_checked(driver, programs[index], text));
	}
	if (status != STATUS_OK)
		return status;
	const struct execution_program **const prepared =
		variant_table(program_count);
	if (prepared == NULL)
		return STATUS_OUT_OF_MEMORY;
	memcpy((void *)prepared, (const void *)programs,
	       (size_t)program_count * sizeof(*prepared));
	driver->image_programs = prepared;
	return STATUS_OK;
}

result_status step_beside_programs_attach(
	struct step_driver *driver,
	const struct execution_program *const *programs,
	const struct execution_program *const *image_programs,
	uint32_t program_count)
{
	if (!takes_variants(driver, program_count) || programs == NULL ||
	    driver->beside_programs != NULL ||
	    (image_programs != NULL && driver->image_programs == NULL))
		return STATUS_INVALID_ARGUMENT;
	if (driver->companion_segments != NULL)
		return STATUS_UNSUPPORTED;
	const struct execution_program *const *const forms[PROGRAM_FORMS] = {
		programs, image_programs
	};
	result_status status = driver->failure;
	for (uint32_t form = 0; form < PROGRAM_FORMS; form++)
		for (uint32_t index = 0;
		     forms[form] != NULL && index < program_count; index++)
			status = forms[form][index] == NULL ?
					 status :
					 THEN(variant_checked(
						 driver, forms[form][index],
						 driver->programs[index]));
	if (status != STATUS_OK)
		return status;
	const struct execution_program **const prepared =
		variant_table(PROGRAM_FORMS * program_count);
	if (prepared == NULL)
		return STATUS_OUT_OF_MEMORY;
	for (uint32_t form = 0; form < PROGRAM_FORMS; form++)
		if (forms[form] != NULL)
			memcpy((void *)(prepared +
					(size_t)form * program_count),
			       (const void *)forms[form],
			       (size_t)program_count * sizeof(*prepared));
	driver->beside_programs = prepared;
	return STATUS_OK;
}

void step_cold_full_take(struct step_driver *driver, bool takes)
{
	driver->takes_cold_full = driver->has_guarded_full && takes;
}

void step_beside_programs_take(struct step_driver *driver, bool takes)
{
	driver->takes_beside = takes;
}

/* The program a step of base runs: base itself, its image variant where a row is an image's (NULL: it has none), or
 * with takes_beside the second form of either, where there is one. */
static const struct execution_program *
variant_of(const struct step_driver *driver,
	   const struct execution_program *base, bool has_images)
{
	uint32_t index = 0;
	while (index < driver->program_count && driver->programs[index] != base)
		index++;
	if (index == driver->program_count)
		return NULL;
	const struct execution_program *const own =
		!has_images		       ? base :
		driver->image_programs != NULL ? driver->image_programs[index] :
						 NULL;
	const struct execution_program *const beside =
		driver->beside_programs != NULL && driver->takes_beside ?
			driver->beside_programs[(has_images ?
							 driver->program_count :
							 0u) +
						index] :
			NULL;
	return beside != NULL ? beside : own;
}

/* The thin program of the fewest rows that holds row_count and drafts for so many sessions in one step, and its graphs
 * (NULL: eager); NULL if none. */
static const struct execution_program *
drafting_program_of(const struct step_driver *driver, uint32_t row_count,
		    uint32_t drafts, const uint32_t **run_graphs_out)
{
	const struct execution_program *program = NULL;
	size_t graph_base = 0;
	*run_graphs_out = NULL;
	for (uint32_t index = 0; index < driver->program_count; index++) {
		const struct execution_program *const candidate =
			driver->programs[index];
		if (candidate->kind == PROGRAM_THIN &&
		    candidate->draft_sessions == drafts &&
		    candidate->row_count >= row_count &&
		    (program == NULL ||
		     candidate->row_count < program->row_count)) {
			program = candidate;
			*run_graphs_out =
				driver->run_graphs != NULL ?
					driver->run_graphs + graph_base :
					NULL;
		}
		graph_base += candidate->segment_count;
	}
	return program;
}

/* These FULL programs may omit transfers that an ordinary chunk at the same capacity needs.
 * Missing rungs must fail startup: rounding up further would invalidate the builder's bound. */
static const struct execution_program *
padded_program(const struct step_driver *driver, uint32_t rows,
	       const uint32_t **graphs)
{
	size_t base = 0;
	*graphs = NULL;
	for (uint32_t i = 0; i < driver->program_count; i++) {
		const struct execution_program *const p = driver->programs[i];
		if (p->padded_full && p->kind == PROGRAM_FULL &&
		    i + 1u != driver->left_out_program &&
		    p->row_count >= rows &&
		    p->row_count - rows <=
			    program_full_padding(p->row_count,
						 p->fitted_padding)) {
			if (driver->run_graphs != NULL)
				*graphs = driver->run_graphs + base;
			return p;
		}
		base += p->segment_count;
	}
	return NULL;
}

bool step_padded_full_fits(const struct step_driver *driver, uint32_t rows)
{
	const uint32_t *graphs;
	return padded_program(driver, rows, &graphs) != NULL;
}

bool step_padded_full_ready(const struct step_driver *driver, uint32_t capacity)
{
	while (capacity >= STEP_FULL_GRANULE_ROWS) {
		if (!step_padded_full_fits(driver, capacity))
			return false;
		capacity -= STEP_FULL_GRANULE_ROWS;
	}
	return capacity == 0;
}

/* The last live decoder layer has the tightest bound. Any other row flag, missing
 * cone, second session or non-contiguous position sends the whole call to ordinary FULL. */
static bool guarded_rows(const struct step_row_record *rows, uint32_t count,
			 struct program_cone cone)
{
	const uint32_t allowed = STEP_ROW_CONE | STEP_ROW_CONE_TRUNKS |
				 (STEP_ROW_CONE_MASK << STEP_ROW_CONE_SHIFT);
	for (uint32_t row = 0; row < count; row++) {
		const uint32_t flags = rows[row].flags;
		const uint32_t layers = STEP_ROW_CONE_LAYERS(flags);
		if (rows[row].session_slot != rows[0].session_slot ||
		    rows[row].position != (int32_t)row ||
		    (flags & ~allowed) != 0 || (flags & STEP_ROW_CONE) == 0 ||
		    layers > cone.layers ||
		    (layers != 0 &&
		     row < program_cone_first(cone, layers - 1u)))
			return false;
	}
	return true;
}

const struct execution_program *
step_program_for_rows(const struct step_driver *driver,
		      const struct step_row_record *rows, uint32_t row_count,
		      const uint32_t **run_graphs_out)
{
	if (driver == NULL || rows == NULL || row_count == 0 ||
	    row_count > driver->largest_row_count || run_graphs_out == NULL) {
		return NULL;
	}
	const bool front = step_is_front(rows, row_count);
	const bool padded = (rows[0].flags & STEP_ROW_PADDED) != 0;
	if (padded && driver->fit_padded_full) {
		if (!front)
			return padded_program(driver, row_count,
					      run_graphs_out);
		/* A short first front uses its own rounded WIDE, never a BATCH
		 * bucket or the largest fixed-capacity prefix program. */
		const uint32_t rounded =
			((row_count - 1u) / STEP_FULL_GRANULE_ROWS + 1u) *
			STEP_FULL_GRANULE_ROWS;
		return step_program_of(driver, rounded, true, run_graphs_out);
	}
	const uint32_t capacity =
		padded ? step_chunk_rows(driver,
					 front ? PROGRAM_WIDE : PROGRAM_FULL,
					 UINT32_MAX) :
			 row_count;
	if (capacity == 0 || row_count > capacity) {
		*run_graphs_out = NULL;
		return NULL;
	}
	const struct execution_program *base =
		step_program_of(driver, capacity, front, run_graphs_out);
	/* A FULL program omits the head and cannot verify a BATCH owner. Keep legacy selection unchanged. */
	bool draws = false;
	uint32_t drafts = 0;
	for (uint32_t row = 0; row < row_count; row++) {
		draws = draws || (rows[row].flags & STEP_ROW_LOGITS) != 0;
		drafts += (rows[row].flags & STEP_ROW_DRAFTS) != 0 ? 1u : 0u;
	}
	if (draws && step_rounds_is_batch(driver)) {
		base = NULL;
		*run_graphs_out = NULL;
		const uint32_t verifier_rows =
			drafts *
			(driver->programs[0]->limits.draft_positions + 1u);
		/* attached verifiers: the rows alone, the program's verifiers the drafting sessions */
		const uint32_t needed_rows =
			verifier_rows > row_count && driver->batch_verifiers == NULL ? verifier_rows : row_count;
		size_t graph_base = 0;
		uint32_t base_verifiers = 0; /* of programs of equal rows, the fewest verifiers holding the drafts */
		for (uint32_t index = 0; index < driver->program_count;
		     index++) {
			const struct execution_program *const candidate =
				driver->programs[index];
			const uint32_t verifiers = driver->batch_verifiers != NULL ? driver->batch_verifiers[index] : 0;
			if (candidate->kind == PROGRAM_BATCH &&
			    candidate->row_count >= needed_rows &&
			    (driver->batch_verifiers == NULL ||
			     verifiers >= drafts) &&
			    (base == NULL ||
			     candidate->row_count < base->row_count ||
			     (candidate->row_count == base->row_count &&
			      verifiers < base_verifiers))) {
				base = candidate;
				base_verifiers = verifiers;
				*run_graphs_out = driver->run_graphs != NULL ?
							  driver->run_graphs +
								  graph_base :
							  NULL;
			}
			graph_base += candidate->segment_count;
		}
	} else if (drafts > 1u) {
		base = drafting_program_of(driver, row_count, drafts,
					   run_graphs_out);
	}
	/* Never substitute an ordinary FULL for a paired submission of the
	 * same size. In particular its cone may omit live tail rows. */
	if (driver->pair_first != 0) {
		*run_graphs_out = NULL;
		if (driver->takes_beside || front || padded || draws ||
		    !step_rounds_is_batch(driver))
			return NULL;
		const uint32_t allowed =
			STEP_ROW_CONE | STEP_ROW_CONE_TRUNKS |
			(STEP_ROW_CONE_MASK << STEP_ROW_CONE_SHIFT);
		for (uint32_t i = 0; i < row_count; i++)
			if ((rows[i].flags & ~allowed) != 0 ||
			    rows[i].session_slot != rows[0].session_slot ||
			    (int64_t)rows[i].position !=
				    (int64_t)rows[0].position + i)
				return NULL;
		base = NULL;
	}
	/* A headless exact-size FULL chunk avoids preparing unused BATCH heads. */
	if (!draws && !front && step_rounds_is_batch(driver)) {
		size_t graph_base = 0;
		for (uint32_t index = 0; index < driver->program_count;
		     index++) {
			const struct execution_program *const candidate =
				driver->programs[index];
			const bool guarded = candidate->guarded.layers != 0;
			if (candidate->kind == PROGRAM_FULL &&
			    candidate->pair_first == driver->pair_first &&
			    !candidate->padded_full &&
			    candidate->row_count == row_count &&
			    (!guarded || (driver->takes_cold_full &&
					  !driver->takes_beside &&
					  guarded_rows(rows, row_count,
						       candidate->guarded)))) {
				base = candidate;
				*run_graphs_out = driver->run_graphs != NULL ?
							  driver->run_graphs +
								  graph_base :
							  NULL;
				if (guarded || !driver->takes_cold_full ||
				    driver->takes_beside)
					break;
			}
			graph_base += candidate->segment_count;
		}
	}
	bool has_images = false;
	for (uint32_t row = 0; row < row_count; row++) {
		has_images = has_images ||
			     (rows[row].flags & STEP_ROW_IMAGE) != 0;
	}
	const struct execution_program *const taken =
		base != NULL ? variant_of(driver, base, has_images) : NULL;
	/* run_graphs are the base programs' alone. A text step's second form may have its own; the other variants use
	 * their checked eager launch lists. */
	if (base != NULL && taken != base)
		*run_graphs_out = step_beside_graphs_of(driver, taken);
	return taken;
}

result_status step_batch_verifiers_attach(struct step_driver *driver,
					  const uint32_t *verifiers,
					  uint32_t program_count)
{
	if (driver == NULL || verifiers == NULL || program_count == 0 ||
	    driver->batch_verifiers != NULL ||
	    program_count != driver->program_count || driver->sequence != 0 ||
	    !step_rounds_is_batch(driver))
		return STATUS_INVALID_ARGUMENT;
	for (uint32_t index = 0; index < program_count; index++) {
		const struct execution_program *const program =
			driver->programs[index];
		if ((program->kind == PROGRAM_BATCH) !=
			    (verifiers[index] != 0) ||
		    verifiers[index] > STEP_BATCH_EXTENDED_SESSIONS ||
		    verifiers[index] > program->limits.session_capacity)
			return STATUS_INVALID_ARGUMENT;
		/* BATCH programs of one row count: other verifiers */
		for (uint32_t other = 0; other < index; other++) {
			const struct execution_program *const earlier =
				driver->programs[other];
			if (program->kind == PROGRAM_BATCH &&
			    earlier->kind == PROGRAM_BATCH &&
			    earlier->row_count == program->row_count &&
			    verifiers[other] == verifiers[index])
				return STATUS_INVALID_ARGUMENT;
		}
	}
	uint32_t *const copy = calloc(program_count, sizeof(*copy));
	if (copy == NULL)
		return STATUS_OUT_OF_MEMORY;
	memcpy(copy, verifiers, program_count * sizeof(*copy));
	driver->batch_verifiers = copy;
	return STATUS_OK;
}

/* A BATCH program's drafting sessions: the attached count, else the rule's (rows / 6). */
static uint32_t verifiers_of(const struct step_driver *driver, uint32_t index)
{
	const struct execution_program *const program = driver->programs[index];
	return driver->batch_verifiers != NULL ? driver->batch_verifiers[index] :
						 program->row_count / (program->limits.draft_positions + 1u);
}

uint32_t step_batch_verifiers(const struct step_driver *driver, uint32_t rows)
{
	uint32_t fewest = 0;
	for (uint32_t index = 0; driver != NULL && index < driver->program_count; index++) {
		const struct execution_program *const program =
			driver->programs[index];
		if (program->kind == PROGRAM_BATCH &&
		    program->row_count == rows &&
		    (fewest == 0 || verifiers_of(driver, index) < fewest))
			fewest = verifiers_of(driver, index);
	}
	return fewest;
}

uint32_t step_batch_layout(const struct step_driver *driver, uint32_t *rows_out,
			   uint32_t *verifiers_out, uint32_t most)
{
	uint32_t count = 0;
	for (uint32_t index = 0; driver != NULL && rows_out != NULL && verifiers_out != NULL &&
				 index < driver->program_count;
	     index++) {
		const struct execution_program *const program =
			driver->programs[index];
		if (program->kind != PROGRAM_BATCH)
			continue;
		if (count == most)
			return 0;
		const uint32_t rows = program->row_count, verifiers = verifiers_of(driver, index);
		uint32_t at = count++; /* insertion: fewest rows, then fewest verifiers, first */
		for (; at > 0 && (rows_out[at - 1u] > rows ||
				  (rows_out[at - 1u] == rows && verifiers_out[at - 1u] > verifiers));
		     at--) {
			rows_out[at] = rows_out[at - 1u];
			verifiers_out[at] = verifiers_out[at - 1u];
		}
		rows_out[at] = rows;
		verifiers_out[at] = verifiers;
	}
	return count;
}

uint32_t step_batch_sessions(const struct step_driver *driver)
{
	uint32_t most_rows = 0, sessions = 0;
	for (uint32_t index = 0;
	     driver != NULL && index < driver->program_count; index++) {
		const struct execution_program *const program =
			driver->programs[index];
		if (program->kind != PROGRAM_BATCH ||
		    program->row_count < most_rows)
			continue;
		const uint32_t count = verifiers_of(driver, index);
		const uint32_t own =
			driver->batch_verifiers == NULL &&
					count > STEP_BATCH_MAXIMUM_SESSIONS ?
				STEP_BATCH_MAXIMUM_SESSIONS :
				count;
		sessions = program->row_count > most_rows || own > sessions ?
				   own :
				   sessions;
		most_rows = program->row_count;
	}
	return sessions;
}
