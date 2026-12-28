/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * step_ahead.c: the n-gram rows of the chunk expected next, gathered while the step before it runs (step.h's
 * step_engram_ahead). A chunk's gathers take milliseconds of the host; made between two chunks they leave every card
 * of the group idle for that long. No second staging: the running step's own rows are on the cards a few milliseconds
 * after its launches were queued, and its block is free from then on.
 *
 * staged_ids says which row of the tables each place of the staging holds. A step gathers what differs from its own
 * ids and nothing else (step.c's card_tables), so an expectation that turns out wrong, in part or whole, costs its
 * gathers and never a wrong byte.
 */
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/engram/engram.h"
#include "step_driver.h"
#include "step_validation.h"

#define OK STATUS_OK
#define THEN(call) (status != OK ? status : (call))
#define NO_STAGED_ROW 0xff /* every byte of an id no table has */
#define AHEAD_PARTS 2u /* a step's rows and the expected ones behind them */

static size_t row_id_bytes(const struct step_driver *driver)
{
	return (size_t)driver->table_count * driver->rows_per_token *
	       sizeof(uint64_t);
}

result_status step_engram_ahead(struct step_driver *driver)
{
	if (driver != NULL && driver->failure != OK)
		return driver->failure;
	if (driver == NULL || driver->companion_segments == NULL ||
	    driver->engram == NULL || driver->staged_ids != NULL ||
	    driver->sequence != 0 || driver->pipeline != NULL ||
	    driver->graphs_attempted)
		return STATUS_INVALID_ARGUMENT;
	if (driver->engram_step != NULL)
		return OK;
	const size_t id_bytes =
		driver->largest_row_count * row_id_bytes(driver);
	uint64_t *const ids =
		FAULT_POINT(step_driver_memory) ? NULL : malloc(id_bytes);
	struct step_row_record *const rows = calloc(
		(size_t)driver->largest_row_count * AHEAD_PARTS, sizeof(*rows));
	if (ids == NULL || rows == NULL) {
		free(ids);
		free(rows);
		return STATUS_OUT_OF_MEMORY;
	}
	memset(ids, NO_STAGED_ROW, id_bytes);
	driver->staged_ids = ids;
	driver->ahead_rows = rows;
	return OK;
}

#if CHECKING_HOOKS_ENABLED
void (*step_expected_seam)(const struct step_row_record *rows,
			   uint32_t row_count);
#endif
void step_chunk_expected(struct step_driver *driver,
			 const struct step_row_record *rows, uint32_t row_count)
{
#if CHECKING_HOOKS_ENABLED
	if (step_expected_seam != NULL)
		step_expected_seam(rows, row_count);
#endif
	if (driver == NULL || driver->ahead_rows == NULL)
		return;
	const struct program_limits *const limits =
		&driver->programs[0]->limits;
	bool is_sound = rows != NULL && row_count <= driver->largest_row_count;
	for (uint32_t row = 0; row < row_count && is_sound; row++)
		is_sound = rows[row].session_slot < limits->session_capacity &&
			   rows[row].position >= 0 &&
			   (uint32_t)rows[row].position <
				   limits->context_token_limit;
	driver->expected_count = is_sound ? row_count : 0u;
	if (driver->expected_count != 0)
		memcpy(driver->ahead_rows + driver->largest_row_count, rows,
		       row_count * sizeof(*rows));
}

void step_rows_staged(struct step_driver *driver, const uint64_t *row_ids,
		      uint32_t row_count)
{
	if (driver->staged_ids != NULL)
		memcpy(driver->staged_ids, row_ids,
		       row_count * row_id_bytes(driver));
}

result_status step_ahead_gather(struct step_driver *driver,
				const struct step_row_record *rows,
				uint32_t row_count)
{
	const uint32_t count = driver->expected_count;
	const struct execution_program *const first = driver->programs[0];
	driver->expected_count = 0;
	if (count == 0)
		return OK;
	result_status status = OK;
	for (uint32_t card = 0; card < first->card_count; card++)
		status = first->cards[card].engram_tables == 0 ?
				 status :
				 THEN(driver->backend->upload_wait(
					 driver->cards[card],
					 driver->engram_ticket[card],
					 driver->wait_limit_nanoseconds));
	if (status != OK)
		return status;
	/* the running step's rows are no history yet: they stand in front of the expected ones */
	struct step_row_record *const both =
		driver->ahead_rows + driver->largest_row_count - row_count;
	memcpy(both, rows, row_count * sizeof(*rows));
	/* an expectation no table has rows for is no fault of the step */
	if (step_row_ids(driver, both, row_count, count, driver->row_ids) != OK)
		return OK;
	for (uint32_t card = 0; card < first->card_count; card++)
		status = THEN(step_card_gather(driver, NULL, driver->staging,
					       driver->row_ids, count, card));
	if (status == OK)
		step_rows_staged(driver, driver->row_ids, count);
	COUNTER_ADD(step_rows_ahead, status == OK ? count : 0u);
	return status;
}
