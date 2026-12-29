/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "draft_policy.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#define LOOKUP_PRIOR_WEIGHT 2.0
/* The share of a thin step's time a step behind it lands after it at the soonest: the RTX PRO's, which runs the heads
 * and the draft of each step (7.3 of 24.6 ms a lone round on PP5, profile of 20 Dec 2026) */
#define ROUND_STAGE_SHARE 0.30
/* A lone stream's thin step on PP5 by its rows, microseconds (lease p1: 1214, 1M context, 19 Dec 2026). It is
 * concave where the rate policy's line is not (4 rows 22.2 ms, 8 rows 27.7: the line charges 20.4 and 26.2), so a
 * round cut prices its steps by it, scaled by base_us to its one-row step. */
static const double round_step_us[DRAFT_STAT_POSITIONS + 1u] = {
	14400.0, 18100.0, 20800.0, 22200.0, 23800.0, 25400.0, 26600.0, 27700.0
};

/* Per thousand, by sampling mode, position and confidence bin: the acceptance a checkpoint's own draft had at every
 * position of 96 prompts in six genres (T=0 and T=1, 19 Dec 2026), a thin cell leaning on its bin's pool. The
 * sampled rows' first five positions are counted on rounds with a block of five (20 Dec 2026). The draft was trained
 * on five positions: the two behind them accept less at the same confidence. */
static const uint32_t
	priors[DRAFT_SAMPLING_MODES][DRAFT_CALIBRATION_POSITIONS]
	      [DRAFT_CONFIDENCE_BINS] = {
		      {
			      { 80, 80, 216, 370, 582, 793, 953, 991 },
			      { 83, 83, 243, 377, 598, 827, 950, 989 },
			      { 165, 165, 232, 407, 627, 833, 947, 990 },
			      { 139, 139, 248, 427, 649, 842, 953, 989 },
			      { 105, 105, 282, 436, 686, 861, 955, 988 },
			      { 58, 58, 223, 387, 580, 734, 863, 908 },
			      { 61, 61, 223, 357, 518, 674, 778, 844 },
		      },
		      {
			      { 42, 42, 168, 366, 586, 770, 928, 989 },
			      { 112, 112, 172, 357, 590, 787, 924, 990 },
			      { 67, 67, 178, 378, 601, 792, 925, 990 },
			      { 26, 26, 215, 390, 621, 803, 931, 992 },
			      { 35, 35, 207, 408, 630, 825, 934, 993 },
			      { 58, 58, 223, 387, 580, 734, 863, 908 },
			      { 61, 61, 223, 357, 518, 674, 778, 844 },
		      },
	      };

/* The cost policy's, at every mode and position. On the rounds the table above was measured on, the cost policy with
 * the table keeps 0.7 to 1.8 % fewer tokens a second than with these (replay at its own costs, 20 Dec 2026). */
static const uint32_t cost_priors[DRAFT_CONFIDENCE_BINS] = {
	10, 50, 180, 140, 520, 650, 920, 993
};

void draft_policy_priors(struct draft_policy_record *policy)
{
	if (policy == NULL)
		return;
	memcpy(policy->acceptance, priors, sizeof(priors));
	if (policy->depth_policy != DRAFT_DEPTH_COST)
		return;
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++)
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS; position++)
			memcpy(policy->acceptance[mode][position], cost_priors,
			       sizeof(cost_priors));
}

void draft_policy_default(struct draft_policy_record *policy)
{
	if (policy == NULL) {
		return;
	}
	policy->depth_policy = DRAFT_DEPTH_COST;
	policy->threshold = DRAFT_DEFAULT_THRESHOLD;
	policy->base_us = DRAFT_DEFAULT_BASE_US;
	policy->tail_us = DRAFT_DEFAULT_TAIL_US;
	policy->row_us = DRAFT_DEFAULT_ROW_US;
	policy->probe_rounds = DRAFT_DEFAULT_PROBE_ROUNDS;
	policy->lookup_prior = DRAFT_DEFAULT_LOOKUP_PRIOR;
	draft_policy_priors(policy);
}

void draft_policy_lone(struct draft_policy_record *policy)
{
	if (policy == NULL)
		return;
	struct draft_policy_record cost;
	draft_policy_default(&cost);
	policy->depth_policy = DRAFT_DEPTH_RATE;
	if (memcmp(policy->acceptance, cost.acceptance,
		   sizeof(cost.acceptance)) == 0)
		draft_policy_priors(policy);
}

bool draft_policy_valid(const struct draft_policy_record *policy)
{
	if (policy == NULL || policy->depth_policy > DRAFT_DEPTH_ADAPTIVE ||
	    policy->threshold > DRAFT_PROBABILITY_SCALE ||
	    policy->base_us == 0 || policy->base_us > DRAFT_MOST_COST_US ||
	    policy->tail_us > DRAFT_MOST_COST_US || policy->row_us == 0 ||
	    policy->row_us > DRAFT_MOST_COST_US || policy->probe_rounds == 0 ||
	    policy->probe_rounds > DRAFT_MOST_PROBE_ROUNDS ||
	    policy->lookup_prior > DRAFT_PROBABILITY_SCALE) {
		return false;
	}
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++) {
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS; position++) {
			for (uint32_t bin = 0; bin < DRAFT_CONFIDENCE_BINS;
			     bin++) {
				if (policy->acceptance[mode][position][bin] >
				    DRAFT_PROBABILITY_SCALE) {
					return false;
				}
			}
		}
	}
	return true;
}

uint32_t draft_confidence_bin(float score)
{
	static const float edges[] = { -4.0f, -2.0f, -1.0f, 0.0f,
				       1.0f,  2.0f,  4.0f };
	uint32_t bin = 0;
	while (isfinite(score) && bin + 1u < DRAFT_CONFIDENCE_BINS &&
	       score >= edges[bin]) {
		bin++;
	}
	return bin;
}

/* All arithmetic is double after conversion; even maximum configured costs cannot overflow an integer product. */
static double gain_at(const struct draft_policy_record *policy,
		      double extra_tokens, uint32_t depth)
{
	if (policy->depth_policy == DRAFT_DEPTH_RATE) {
		const double extra_us = depth == 0 ? 0.0 : (double)policy->tail_us +
			(double)depth * (double)policy->row_us;
		return (1.0 + extra_tokens) / ((double)policy->base_us + extra_us);
	}
	return depth == 0 ? 0.0 :
			    extra_tokens * (double)policy->base_us -
				    (double)policy->tail_us -
				    (double)depth * (double)policy->row_us;
}

static double device_draft_tokens(const struct draft_policy_record *policy,
			    const float *confidence, uint32_t depth,
			    bool sampled)
{
	double survival = 1.0, extra_tokens = 0.0;
	for (uint32_t index = 0; index < depth; index++) {
		survival *=
			(double)policy->acceptance[sampled ? 1u : 0u][index]
						  [draft_confidence_bin(
							  confidence[index])] /
			DRAFT_PROBABILITY_SCALE;
		extra_tokens += survival;
	}
	return extra_tokens;
}

uint32_t draft_depth(const struct draft_policy_record *policy,
		     const float *confidence, uint32_t most, bool sampled)
{
	if (policy == NULL || confidence == NULL || most == 0 ||
	    most > DRAFT_CALIBRATION_POSITIONS) {
		return 0;
	}
	if (policy->depth_policy == DRAFT_DEPTH_FIXED) {
		return most;
	}
	if (policy->depth_policy == DRAFT_DEPTH_ADAPTIVE) {
		uint32_t depth = 1;
		while (depth < most && confidence[0] >= 0.0f && confidence[depth] >= 0.0f) {
			depth++;
		}
		return depth;
	}
	double survival = 1.0, extra_tokens = 0.0;
	double best_gain = gain_at(policy, 0.0, 0);
	uint32_t best = 0;
	for (uint32_t index = 0; index < most; index++) {
		const uint32_t probability =
			policy->acceptance[sampled ? 1u : 0u][index]
					  [draft_confidence_bin(
						  confidence[index])];
		if (probability < policy->threshold) {
			break;
		}
		survival *= (double)probability / DRAFT_PROBABILITY_SCALE;
		extra_tokens += survival;
		const double gain = gain_at(policy, extra_tokens, index + 1u);
		if (gain > best_gain) {
			best_gain = gain;
			best = index + 1u;
		}
	}
	return best;
}

/* A round's rows in the steps that cuts names (bit r: a step ends with row r), and what is known of them so far. */
struct round_plan {
	double start, end,
		expected; /* of the last step, of the round: microseconds from its start */
	uint32_t steps;
};

static void round_step_added(const struct draft_policy_record *policy,
			     struct round_plan *plan, uint32_t step_rows,
			     double reached)
{
	const double time = round_step_us[step_rows - 1u] *
			    (double)policy->base_us / round_step_us[0];
	const double alone = plan->start + time,
		     behind = plan->steps == 0 ?
				      0.0 :
				      plan->end + ROUND_STAGE_SHARE * time;
	const double end = alone > behind ? alone : behind;
	plan->expected += reached * (end - plan->end);
	plan->end = end;
	plan->start += ROUND_STAGE_SHARE * time;
	plan->steps++;
}

uint32_t draft_round_cut(const struct draft_policy_record *policy,
			 const float *confidence, uint32_t most, bool sampled,
			 uint32_t most_steps,
			 uint32_t rows_out[DRAFT_ROUND_STEPS])
{
	if (policy == NULL || confidence == NULL || rows_out == NULL)
		return 0;
	memset(rows_out, 0, DRAFT_ROUND_STEPS * sizeof(*rows_out));
	/* reached[d]: the first d drafts accepted */
	double reached[DRAFT_CALIBRATION_POSITIONS + 1u] = { 1.0 };
	uint32_t drafts = 0;
	while (drafts < most && drafts < DRAFT_CALIBRATION_POSITIONS) {
		const uint32_t probability =
			policy->acceptance[sampled ? 1u : 0u][drafts]
					  [draft_confidence_bin(
						  confidence[drafts])];
		if (probability < policy->threshold)
			break;
		reached[drafts + 1u] = reached[drafts] * (double)probability /
				       DRAFT_PROBABILITY_SCALE;
		drafts++;
	}
	most_steps = most_steps < DRAFT_ROUND_STEPS ? most_steps :
						      DRAFT_ROUND_STEPS;
	double tokens = 0.0, best_rate = 0.0;
	uint32_t best_depth = 0, best_cuts = 0;
	for (uint32_t depth = 0; depth <= drafts; depth++) {
		tokens += reached[depth];
		for (uint32_t cuts = 0; cuts < 1u << depth; cuts++) {
			struct round_plan plan = { 0 };
			uint32_t first = 0;
			for (uint32_t row = 0;
			     row <= depth && plan.steps <= most_steps; row++) {
				if (row != depth && (cuts >> row & 1u) == 0)
					continue;
				round_step_added(policy, &plan,
						 row + 1u - first,
						 reached[first]);
				first = row + 1u;
			}
			if (plan.steps <= most_steps &&
			    tokens / plan.expected > best_rate) {
				best_rate = tokens / plan.expected;
				best_depth = depth;
				best_cuts = cuts;
			}
		}
	}
	for (uint32_t row = 0, step = 0;
	     row <= best_depth && step < DRAFT_ROUND_STEPS; row++) {
		rows_out[step]++;
		step += best_cuts >> row & 1u;
	}
	return best_depth;
}

bool draft_probe_due(const struct draft_policy_record *policy,
		     uint32_t rounds_since_device_draft)
{
	return policy != NULL && policy->probe_rounds != 0 &&
	       rounds_since_device_draft >= policy->probe_rounds - 1u;
}

uint32_t draft_hybrid_depth(const struct draft_policy_record *policy,
			    const float *confidence, uint32_t most,
			    bool sampled, uint32_t device_draft_depth, bool probe_due,
			    const struct draft_source_statistics *lookup)
{
	if (policy == NULL || confidence == NULL || lookup == NULL ||
	    probe_due || most > DRAFT_CALIBRATION_POSITIONS ||
	    device_draft_depth > most) {
		return 0;
	}
	double best_gain = gain_at(policy,
				   device_draft_tokens(policy, confidence,
						 device_draft_depth, sampled),
				   device_draft_depth);
	/* A fixed device-draft prefix can lose money; lookup must still beat ordinary decode. */
	const double ordinary_gain = gain_at(policy, 0.0, 0);
	best_gain = best_gain > ordinary_gain ? best_gain : ordinary_gain;
	double survival = 1.0, extra_tokens = 0.0;
	uint32_t best = 0;
	for (uint32_t index = 0; index < most; index++) {
		const double probability =
			((double)lookup->accepted[index] +
			 LOOKUP_PRIOR_WEIGHT * (double)policy->lookup_prior /
				 DRAFT_PROBABILITY_SCALE) /
			((double)lookup->reached[index] + LOOKUP_PRIOR_WEIGHT);
		if (probability * DRAFT_PROBABILITY_SCALE <
		    (double)policy->threshold) {
			break;
		}
		survival *= probability;
		extra_tokens += survival;
		const double gain = gain_at(policy, extra_tokens, index + 1u);
		if (gain > best_gain) {
			best_gain = gain;
			best = index + 1u;
		}
	}
	return best;
}

void draft_statistics_add(struct draft_statistics *total,
			  const struct draft_statistics *command)
{
	if (total == NULL || command == NULL) {
		return;
	}
	total->drawing_rounds += command->drawing_rounds;
	for (uint32_t depth = 0; depth < DRAFT_DEPTH_COUNTS; depth++) {
		total->depth_rounds[depth] += command->depth_rounds[depth];
	}
	for (uint32_t source = 0; source < DRAFT_SOURCES; source++) {
		total->source[source].rounds += command->source[source].rounds;
		for (uint32_t position = 0; position < DRAFT_STAT_POSITIONS;
		     position++) {
			total->source[source].proposed[position] +=
				command->source[source].proposed[position];
			total->source[source].reached[position] +=
				command->source[source].reached[position];
			total->source[source].accepted[position] +=
				command->source[source].accepted[position];
		}
	}
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++) {
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS; position++) {
			for (uint32_t bin = 0; bin < DRAFT_CONFIDENCE_BINS;
			     bin++) {
				struct draft_outcomes *const sum =
					&total->confidence[mode][position][bin];
				const struct draft_outcomes *const value =
					&command->confidence[mode][position]
							    [bin];
				sum->produced += value->produced;
				sum->verified += value->verified;
				sum->reached += value->reached;
				sum->matched += value->matched;
			}
		}
	}
}
