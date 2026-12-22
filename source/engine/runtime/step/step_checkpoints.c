/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Prompt-end windows: same-card copies of the rows preceding an even kept boundary, with no step in flight or behind
 * the last task of the step that ends the prompt. No host staging or replay. */
#include <string.h>

#include "engine/backend/copy_records.h"
#include "step_driver.h"

#define OK STATUS_OK
#define WRAPPED_PIECES 2u

bool step_checkpoint_supported(const struct step_driver *driver)
{
	return driver != NULL && driver->programs[0]->checkpoint_count != 0;
}

static bool checkpoint_is_valid(const struct step_driver *driver,
				struct step_checkpoint saved)
{
	return step_checkpoint_supported(driver) &&
	       saved.session_slot <
		       driver->programs[0]->limits.session_capacity &&
	       saved.boundary <=
		       driver->programs[0]->limits.context_token_limit &&
	       (saved.boundary & (driver->model.kept_granule - 1u)) == 0;
}

result_status step_checkpoint_launch(struct step_driver *driver, uint32_t card,
				     struct step_checkpoint saved,
				     bool is_restore)
{
	const struct execution_program *const program = driver->programs[0];
	result_status status = OK;
	for (uint32_t index = 0;
	     index < program->checkpoint_count && status == OK; index++) {
		const struct window_checkpoint *const range =
			&program->checkpoints[index];
		if (range->card != card)
			continue;
		const uint32_t rows = saved.boundary < range->window_rows ?
					      saved.boundary :
					      range->window_rows;
		const uint32_t first =
			(saved.boundary - rows) % range->ring_rows;
		const uint32_t until_wrap = range->ring_rows - first;
		const uint32_t first_rows = rows < until_wrap ? rows :
								until_wrap;
		struct kernel_launch launches[WRAPPED_PIECES] = { 0 };
		uint32_t count = 0;
		for (uint32_t done = 0;
		     done < rows && count < WRAPPED_PIECES;) {
			const uint32_t piece = done == 0 ? first_rows :
							   rows - done;
			const uint64_t ring =
				range->ring_offset +
				(uint64_t)saved.session_slot *
					range->ring_session_stride +
				(uint64_t)(done == 0 ? first : 0u) *
					range->row_bytes;
			const uint64_t window = range->checkpoint_offset +
						((uint64_t)saved.session_slot *
							 range->window_rows +
						 done) * range->row_bytes;
			const struct exchange_copy_arguments copy = {
				{ EXCHANGE_OWN_ARENA,
				  is_restore ? window : ring },
				{ EXCHANGE_OWN_ARENA,
				  is_restore ? ring : window },
				(uint64_t)piece * range->row_bytes
			};
			struct kernel_launch *const launch = &launches[count++];
			launch->kernel = BACKEND_COPY;
			launch->argument_byte_count = sizeof(copy);
			memcpy(launch->argument, &copy, sizeof(copy));
			done += piece;
		}
		if (count != 0) {
			driver->uncovered_work[card] = true;
			status = driver->backend->launch_run(
				driver->cards[card], launches, count);
		}
	}
	return status;
}

MUST_CHECK static result_status checkpoint_move(struct step_driver *driver,
						uint32_t slot,
						uint32_t boundary,
						bool is_restore)
{
	if (driver != NULL && driver->failure != OK) {
		return driver->failure;
	}
	const struct step_checkpoint saved = { slot, boundary };
	/* Finish retires every card's last task, including upload-only closing visits, after its bounded wait.
	 * Global idle therefore gives the submitter all cards and their copy bookkeeping until it submits again. */
	if (!checkpoint_is_valid(driver, saved) ||
	    boundary > driver->token_counts[slot] ||
	    !step_pipeline_is_idle(driver)) {
		return STATUS_INVALID_ARGUMENT;
	}
	const uint32_t card_count = driver->programs[0]->card_count;
	result_status status = OK;
	for (uint32_t card = 0; card < card_count && status == OK; card++)
		status =
			step_checkpoint_launch(driver, card, saved, is_restore);
	/* Wait every card even after one fails: every successful copy must have retired before returning. */
	for (uint32_t card = 0; card < card_count; card++) {
		const result_status waited = card_wait(driver, card);
		status = status == OK ? waited : status;
	}
	driver->failure = status == STATUS_DEVICE_ERROR ||
					  status == STATUS_TIMED_OUT ?
				  status :
				  driver->failure;
	return status;
}

bool step_checkpoint_rides(const struct step_driver *driver)
{
	return step_checkpoint_supported(driver) &&
	       step_pipeline_has_card_workers(driver);
}

result_status step_checkpoint_ride(struct step_driver *driver,
				   uint32_t session_slot, uint32_t boundary)
{
	const struct step_checkpoint saved = { session_slot, boundary };
	if (!step_checkpoint_rides(driver) ||
	    !checkpoint_is_valid(driver, saved) ||
	    driver->riding_count == STEP_CHECKPOINTS_RIDING)
		return STATUS_INVALID_ARGUMENT;
	driver->riding[driver->riding_count++] = saved;
	return OK;
}

result_status step_checkpoint_save(struct step_driver *driver,
				   uint32_t session_slot, uint32_t boundary)
{
	return checkpoint_move(driver, session_slot, boundary, false);
}

result_status step_checkpoint_restore(struct step_driver *driver,
				      uint32_t session_slot, uint32_t boundary)
{
	return checkpoint_move(driver, session_slot, boundary, true);
}
