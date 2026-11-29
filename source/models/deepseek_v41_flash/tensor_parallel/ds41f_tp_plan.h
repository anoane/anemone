/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tp_plan.h: the TP plan the cli calls.
 */
#ifndef DS41F_TP_PLAN_H
#define DS41F_TP_PLAN_H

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

#include "models/model_tensor.h"

struct ds41f_tp2_model;

/* The table's tensor->create (model_tensor.h) on DeepSeek-V4.1-Flash: the TP model of request's split, its canonical
 * plan the model's, each unit's canonical home in unit_homes */
MUST_CHECK result_status
ds41f_tensor_create(const struct model_tensor_request *request,
		    uint32_t *unit_homes, struct ds41f_tp2_model **model_out);
/* The table's tensor->load on DeepSeek-V4.1-Flash's TP model */
MUST_CHECK result_status
ds41f_tensor_load(struct ds41f_tp2_model *model,
		  const struct model_tensor_load_request *request);

#endif
