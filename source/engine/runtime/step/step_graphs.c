/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/hooks.h"
#include "step_driver.h"
#include "step_images.h"
#include "step_runs.h"
#define OK STATUS_OK

/* The program captured in a bank's turn: the driver's order, the spare one last */
static uint32_t program_of_turn(const struct step_driver *driver, uint32_t turn)
{
	const uint32_t spare = driver->spare_program != 0 ?
				       driver->spare_program - 1u :
				       driver->program_count;
	return turn < spare			 ? turn :
	       turn + 1u < driver->program_count ? turn + 1u :
						   spare;
}

/* A preparation's runs: how many are graphs and how many stay eager, and the cards whose graphs filled. */
struct run_captures {
	uint32_t full_cards; /* one bit a card: its later runs are eager */
	uint32_t captured;
	uint32_t eager;
};

/* The thin program of program's rows that drafts for one session, where program drafts for several: up to the draft
 * their launches are the same ones. Of two slabs, which no program of one session has, one that drafts for fewer. Its
 * index; the driver's program count: none. */
static uint32_t single_program_of(const struct step_driver *driver,
				  const struct execution_program *program)
{
	uint32_t index = program->draft_sessions > 1u ? 0u :
							driver->program_count;
	while (index < driver->program_count &&
	       (driver->programs[index]->kind != PROGRAM_THIN ||
		(step_slab_results(program) ?
			 driver->programs[index]->draft_sessions >=
				 program->draft_sessions :
			 driver->programs[index]->draft_sessions > 1u) ||
		driver->programs[index]->row_count != program->row_count ||
		driver->programs[index]->segment_count !=
			program->segment_count))
		index++;
	return index;
}

/* The graph of the run of single (NULL: none; its graphs: single_graphs) from segment to last, where program's run of
 * these segments launches the very same: handle + 1, or 0. */
static uint32_t graph_shared(const struct execution_program *program,
			     const struct execution_program *single,
			     const uint32_t *single_graphs, uint32_t segment,
			     uint32_t last)
{
	const uint32_t card = program->segments[segment].card,
		       count = step_run_launch_count(program, segment, last);
	const bool same =
		single != NULL && single->segments[segment].card == card &&
		step_run_launch_count(single, segment, last) == count &&
		memcmp(&single->cards[card].launches[single->segments[segment]
							     .first_launch],
		       &program->cards[card].launches[program->segments[segment]
							      .first_launch],
		       count * sizeof(struct kernel_launch)) == 0;
	return same ? single_graphs[segment] : 0u;
}

/* Every run of program a graph of its card, into graphs ([segment]: graph handle + 1, or 0 for an eager run); a run
 * that single has a graph of already takes that one. */
MUST_CHECK static result_status program_captured(
	struct step_driver *driver, const struct execution_program *program,
	const struct execution_program *single, const uint32_t *single_graphs,
	uint32_t *graphs, struct run_captures *captures)
{
	result_status status = OK;
	uint32_t hand_off = 0;
	for (uint32_t segment = 0, last = 0;
	     segment < program->segment_count && status == OK;
	     segment = ++last) {
		const struct segment_record *const first =
			&program->segments[segment];
		last = step_run_last_companions(program, segment, hand_off,
						driver->companion_segments);
		graphs[segment] = graph_shared(program, single, single_graphs,
					       segment, last);
		if (graphs[segment] == 0 &&
		    (captures->full_cards >> first->card & 1u) == 0) {
			uint32_t graph = UINT32_MAX;
			/* Capture uploads on the card's stream. An error may leave work queued. */
			driver->uncovered_work[first->card] = true;
			status = driver->backend->graph_capture(
				driver->cards[first->card],
				&program->cards[first->card]
					 .launches[first->first_launch],
				step_run_launch_count(program, segment, last),
				&graph);
			if (status == OK && graph >= BACKEND_MAXIMUM_GRAPHS)
				status = STATUS_DEVICE_ERROR;
			/* a card whose graphs are full (its table, or its memory) runs its later segments eager */
			if (status == STATUS_BUSY_VALUE) {
				captures->full_cards |= 1u << first->card;
				status = OK;
			} else if (status == OK) {
				graphs[segment] = graph + 1u;
				captures->captured++;
			}
		}
		captures->eager += graphs[segment] == 0 ? 1u : 0u;
		while (hand_off < program->hand_off_count &&
		       program->hand_offs[hand_off].after_segment == last)
			hand_off++;
	}
	return status;
}

/* The captures' uploads retired on every card. Do not short-circuit: a failure on one card does not prove another
 * card's upload retired. */
MUST_CHECK static result_status captures_waited(struct step_driver *driver)
{
	result_status completion = OK;
	for (uint32_t card = 0; card < driver->programs[0]->card_count;
	     card++) {
		const result_status waited = card_wait(driver, card);
		completion = completion != OK ? completion : waited;
	}
	return completion;
}

/* Explicit startup work only. The unpublished table never controls a step; card resources are never driver-owned.
 * A first BUSY stops attempts on that card, including later programs, with deterministic eager fallback. */
result_status step_graphs_prepare(struct step_driver *driver)
{
	size_t segment_total = 0;
	uint32_t full_cards = 0, captured_count = 0, reused_count = 0;
	uint32_t others_full = 0; /* full_cards before the spare program */
	if (driver != NULL && driver->failure != OK) {
		return driver->failure;
	}
	if (driver == NULL || driver->graphs_attempted ||
	    driver->sequence != 0 || driver->pipeline != NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	driver->graphs_attempted = true;
	if (driver->backend->graph_capture == NULL ||
	    driver->backend->graph_run == NULL) {
		return STATUS_UNSUPPORTED;
	}
	for (uint32_t index = 0; index < driver->program_count; index++) {
		const size_t count = driver->programs[index]->segment_count;
		if (count >
		    SIZE_MAX / sizeof(*driver->run_graphs) - segment_total) {
			return STATUS_OUT_OF_MEMORY;
		}
		segment_total += count;
	}
	/* A table must contain at least one run before storage is requested. */
	if (segment_total == 0) {
		return STATUS_INVALID_ARGUMENT;
	}
	const size_t bank_stride = segment_total;
	const uint32_t banks =
		driver->flight_bank_count != 0 ? driver->flight_bank_count : 1u;
	if (segment_total > SIZE_MAX / sizeof(*driver->run_graphs) / banks)
		return STATUS_OUT_OF_MEMORY;
	segment_total *= banks;
	uint32_t *const graphs = FAULT_POINT(step_graph_memory) ?
					 NULL :
					 calloc(segment_total, sizeof(*graphs));
	if (graphs == NULL) {
		return STATUS_OUT_OF_MEMORY;
	}
	const uint64_t began =
		driver->flight_bank_count != 0 ? step_clock_ns() : 0;
	result_status status = OK, completion = OK;
	for (uint32_t bank = 0; bank < banks && status == OK; bank++) {
		uint32_t bank_captured = 0, bank_eager = 0;
		for (uint32_t turn = 0;
		     turn < driver->program_count && status == OK; turn++) {
			const uint32_t index = program_of_turn(driver, turn);
			uint32_t *program_graphs = graphs + bank * bank_stride;
			for (uint32_t before = 0; before < index; before++)
				program_graphs +=
					driver->programs[before]->segment_count;
			if (index + 1u == driver->spare_program) {
				others_full = full_cards;
				if (full_cards != 0)
					continue; /* left out */
			}
			const struct execution_program *const program =
				driver->flight_bank_count != 0 ?
					driver->flight_programs
						[(size_t)bank *
							 driver->program_count +
						 index] :
					driver->programs[index];
			if (bank != 0 && program == driver->programs[index]) {
				const uint32_t *const shared =
					program_graphs -
					(size_t)bank * bank_stride;
				memcpy(program_graphs, shared,
				       (size_t)program->segment_count *
					       sizeof(*program_graphs));
				uint32_t next_hand_off = 0;
				for (uint32_t segment = 0;
				     segment < program->segment_count;) {
					const uint32_t last =
						step_run_last_companions(
							program, segment,
							next_hand_off,
							driver->companion_segments);
					if (shared[segment] == 0)
						bank_eager++;
					else
						reused_count++;
					while (next_hand_off <
						       program->hand_off_count &&
					       program->hand_offs[next_hand_off]
							       .after_segment ==
						       last)
						next_hand_off++;
					segment = last + 1u;
				}
				continue;
			}
			struct run_captures taken = { .full_cards =
							      full_cards };
			const uint32_t single =
				single_program_of(driver, program);
			const uint32_t *single_graphs =
				graphs + bank * bank_stride;
			for (uint32_t before = 0; before < single; before++)
				single_graphs +=
					driver->programs[before]->segment_count;
			status = program_captured(
				driver, program,
				single < driver->program_count ?
					driver->programs[single] :
					NULL,
				single_graphs, program_graphs, &taken);
			full_cards = taken.full_cards;
			captured_count += taken.captured;
			bank_captured += taken.captured;
			bank_eager += taken.eager;
		}
		if (driver->flight_bank_count != 0)
			(void)fprintf(
				stderr,
				"flight program graphs: bank=%u captured=%u eager=%u status=%u; images=eager\n",
				bank, bank_captured, bank_eager,
				(unsigned)status);
	}
	completion = captures_waited(driver);
	status = completion != OK ? completion : status;
	if (status == OK) {
		driver->left_out_program =
			full_cards != 0 ? driver->spare_program : 0;
		driver->graph_full_cards =
			driver->spare_program != 0 ? others_full : full_cards;
	}
	if (status == OK && captured_count != 0) {
		driver->run_graphs = graphs;
		driver->flight_graph_stride = bank_stride;
	} else {
		free(graphs);
	}
	if (driver->flight_bank_count != 0) {
		const uint64_t ended = step_clock_ns();
		(void)fprintf(
			stderr,
			"flight graph preparation: captured=%u reused=%u table_bytes=%zu elapsed_ns=%" PRIu64
			"\n",
			captured_count, reused_count,
			segment_total * sizeof(*graphs),
			began != 0 && ended >= began ? ended - began : 0);
	}
	/* Any lost completion proof or device error is failclosed. Other refusals can keep the eager driver usable. */
	driver->failure =
		completion != OK || status == STATUS_DEVICE_ERROR ? status : OK;
	COUNTER_ADD(step_graphs_prepared, status == OK ? captured_count : 0u);
	return status;
}

void step_spare_rows(struct step_driver *driver, uint32_t rows)
{
	uint32_t spare = 0, larger = 0;
	if (driver == NULL || driver->graphs_attempted ||
	    driver->flight_bank_count != 0)
		return;
	for (uint32_t index = 0; index < driver->program_count; index++) {
		const struct execution_program *const program =
			driver->programs[index];
		if (program->kind != PROGRAM_THIN)
			continue;
		spare = program->row_count == rows ? index + 1u : spare;
		larger += program->row_count > rows ? 1u : 0u;
	}
	driver->spare_program = larger != 0 ? spare : 0;
}

bool step_spare_left_out(const struct step_driver *driver)
{
	return driver != NULL && driver->left_out_program != 0;
}

result_status step_beside_graphs_prepare(struct step_driver *driver)
{
	if (driver == NULL)
		return STATUS_INVALID_ARGUMENT;
	if (driver->failure != OK)
		return driver->failure;
	if (!driver->graphs_attempted || driver->beside_graphs != NULL ||
	    driver->sequence != 0 || driver->pipeline != NULL)
		return STATUS_INVALID_ARGUMENT;
	if (driver->beside_programs == NULL || driver->run_graphs == NULL)
		return OK;
	size_t segments = 0;
	for (uint32_t index = 0; index < driver->program_count; index++)
		segments +=
			driver->beside_programs[index] != NULL ?
				driver->beside_programs[index]->segment_count :
				0u;
	if (segments == 0)
		return OK;
	uint32_t *const graphs = FAULT_POINT(step_graph_memory) ?
					 NULL :
					 calloc(segments, sizeof(*graphs));
	if (graphs == NULL)
		return STATUS_OUT_OF_MEMORY;
	struct run_captures taken = { .full_cards = driver->graph_full_cards };
	result_status status = OK;
	uint32_t *program_graphs = graphs;
	for (uint32_t index = 0; index < driver->program_count && status == OK;
	     index++) {
		const struct execution_program *const program =
			driver->beside_programs[index];
		if (program == NULL)
			continue;
		status = program_captured(driver, program, NULL, NULL,
					  program_graphs, &taken);
		program_graphs += program->segment_count;
	}
	const result_status completion = captures_waited(driver);
	status = completion != OK ? completion : status;
	if (status == OK) {
		driver->beside_graphs = graphs;
		driver->graph_full_cards = taken.full_cards;
	} else {
		free(graphs);
	}
	driver->failure =
		completion != OK || status == STATUS_DEVICE_ERROR ? status : OK;
	COUNTER_ADD(step_graphs_prepared, status == OK ? taken.captured : 0u);
	return status;
}

const uint32_t *step_beside_graphs_of(const struct step_driver *driver,
				      const struct execution_program *program)
{
	size_t before = 0;
	for (uint32_t index = 0;
	     driver->beside_graphs != NULL && index < driver->program_count;
	     index++) {
		const struct execution_program *const form =
			driver->beside_programs[index];
		if (form == program)
			return driver->beside_graphs + before;
		before += form != NULL ? form->segment_count : 0u;
	}
	return NULL;
}

uint32_t step_graph_full_cards(const struct step_driver *driver)
{
	return driver != NULL ? driver->graph_full_cards : 0u;
}
