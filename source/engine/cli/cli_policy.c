/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <stddef.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "cli_policy.h"
#include "engine/topology/machine_topology.h"
#include "engine/program/numerics.h"
#include "engine/topology/gpu_splits.h"
#include "models/model_options.h"

static bool numerics_valid(enum numerics_code numerics)
{
	return numerics == NUMERICS_EXACT || numerics == NUMERICS_RELAXED ||
	       numerics == NUMERICS_FAST;
}

static bool placement_valid(enum gpu_split_code placement)
{
	return (uint32_t)placement < GPU_SPLITS;
}

static bool policy_valid(const struct startup_policy *policy)
{
	return policy != NULL && numerics_valid(policy->numerics) &&
	       placement_valid(policy->placement) &&
	       (policy->cmp_order == CMP_ORDER_REFERENCE ||
		policy->cmp_order == CMP_ORDER_RELAXED) &&
	       (policy->numerics != NUMERICS_EXACT ||
		policy->cmp_order == CMP_ORDER_REFERENCE);
}

result_status numerics_from_text(const char *text,
				 enum numerics_code *numerics_out)
{
	if (text == NULL || numerics_out == NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	enum numerics_code numerics;
	if (strcmp(text, "exact") == 0) {
		numerics = NUMERICS_EXACT;
	} else if (strcmp(text, "relaxed") == 0) {
		numerics = NUMERICS_RELAXED;
	} else if (strcmp(text, "fast") == 0) {
		numerics = NUMERICS_FAST;
	} else {
		return STATUS_INVALID_ARGUMENT;
	}
	*numerics_out = numerics;
	return STATUS_OK;
}

result_status execution_placement_from_text(const char *text,
					    enum gpu_split_code *placement_out)
{
	const struct gpu_split *const split = gpu_split_named(text);
	if (split == NULL || placement_out == NULL) {
		return STATUS_INVALID_ARGUMENT;
	}
	*placement_out = (enum gpu_split_code)(split - gpu_splits);
	return STATUS_OK;
}

result_status
startup_policy_prepare(const struct startup_policy_request *request,
		       struct startup_policy *policy_out)
{
	if (request == NULL || policy_out == NULL ||
	    !numerics_valid(request->numerics) ||
	    !placement_valid(request->placement) ||
	    (request->cmp_order != CMP_ORDER_REFERENCE &&
	     request->cmp_order != CMP_ORDER_RELAXED)) {
		return STATUS_INVALID_ARGUMENT;
	}
	const struct model_split_support *support =
		&model_options()->splits[request->placement];
	struct startup_policy policy = {
		.numerics = request->numerics,
		.placement = request->placement,
		.cmp_order = request->cmp_order_was_given ?
				     request->cmp_order :
			     request->numerics == NUMERICS_EXACT ?
				     CMP_ORDER_REFERENCE :
				     support->cmp_order_default
	};
	if (!request->numerics_was_given &&
	    (policy.cmp_order == CMP_ORDER_RELAXED ||
	     support->relaxed_default)) {
		policy.numerics = NUMERICS_RELAXED;
	}
	if (!policy_valid(&policy)) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (policy.numerics == NUMERICS_EXACT && !support->admits_exact) {
		return STATUS_UNSUPPORTED;
	}
	*policy_out = policy;
	return STATUS_OK;
}

result_status startup_policy_admit(const struct startup_policy *policy)
{
	if (!policy_valid(policy)) {
		return STATUS_INVALID_ARGUMENT;
	}
	/* Experimental placements; main separately enforces native PRO, text, state and scheduling limits. */
	const struct model_split_support *support =
		&model_options()->splits[policy->placement];
	const bool tensor_pair =
		support->admitted_at_reference &&
		(policy->numerics != NUMERICS_EXACT || support->admits_exact) &&
		policy->cmp_order == CMP_ORDER_REFERENCE;
	return support->admitted || tensor_pair ? STATUS_OK :
						  STATUS_UNSUPPORTED;
}
