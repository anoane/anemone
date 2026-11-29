/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_state_dump.h: the state dumps the cli calls.
 */
#ifndef DS41F_STATE_DUMP_H
#define DS41F_STATE_DUMP_H

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "common/hooks.h"
#include "common/status.h"
#include "models/model_program.h"

struct ds41f_plan;

/* The table's state_dump (model_program.h) on DeepSeek-V4.1-Flash's plan: the draft rings (--dump_draft_ring) or the
 * state digests (DIAG_STATE_DIGESTS) */
MUST_CHECK result_status ds41f_state_dump(
	const struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds,
	enum model_state_dump what, const char *path, FILE *errors);

#endif
