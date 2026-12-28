/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_dense_plans.h: how a dense FITQ 2.0 matrix's fast products cut a call: the rows of a run and the activation
 * blocks of a part. Each shape measured on a class of card has its fastest cut there for every range of rows;
 * another shape takes a rule. The cut changes no bit of the products.
 */
#ifndef FITQ2_DENSE_PLANS_H
#define FITQ2_DENSE_PLANS_H

#include <stdbool.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/fitq2/fitq2_dense.h"

static inline bool
fitq2_dense_is_pro(const struct fitq2_dense_description *description)
{
	return description->arithmetic_class == ARITHMETIC_CLASS_SM_120 ||
	       description->arithmetic_class == ARITHMETIC_CLASS_SM_120_NATIVE;
}

/* The cut of a call of fast products, whether or not its workspace has room for the parts' sums */
struct fitq2_dense_plan
fitq2_dense_measured_plan(const struct fitq2_dense_description *description);

/* The blocks of a part of gate and up in one launch (fitq2_dense_pair_prepare), gate's description given */
uint32_t fitq2_dense_pair_part(const struct fitq2_dense_description *gate);

#endif
