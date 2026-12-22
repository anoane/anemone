/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A session's save, load and pages in one call each (step.h's moves run to their end), for the driver's tests. */
#ifndef TEST_STEP_SESSION_MOVES_H
#define TEST_STEP_SESSION_MOVES_H

#include <stddef.h>

#include "engine/runtime/step/step.h"

#define TEST_MOVE_LIMIT_NS 60000000000ull /* no test's move waits for a disk */

MUST_CHECK static inline result_status
test_session_move(struct step_driver *driver,
		  const struct step_move_request *request)
{
	struct step_move *move = NULL;
	result_status status = step_session_move_begin(driver, request, &move);
	if (status != STATUS_OK)
		return status;
	do
		status = step_session_move_advance(driver, move,
						   request->limit_ns);
	while (status == STATUS_BUSY_VALUE);
	step_session_move_end(driver, move);
	return status;
}

MUST_CHECK static inline result_status
step_session_save(struct step_driver *driver, uint32_t session_slot,
		  uint32_t token_count, step_bytes_function write,
		  void *context)
{
	return test_session_move(
		driver, &(struct step_move_request){
				.move = write,
				.context = context,
				.limit_ns = TEST_MOVE_LIMIT_NS,
				.session_slot = session_slot,
				.token_count = token_count });
}

MUST_CHECK static inline result_status
step_session_load(struct step_driver *driver, uint32_t session_slot,
		  const uint32_t *token_ids, uint32_t token_count,
		  step_bytes_function read, void *context)
{
	return test_session_move(
		driver, &(struct step_move_request){
				.move = read,
				.context = context,
				.token_ids = token_ids,
				.limit_ns = TEST_MOVE_LIMIT_NS,
				.session_slot = session_slot,
				.token_count = token_count,
				.is_load = true });
}
#endif
