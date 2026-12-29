/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "engine/runtime/speculation/draft_policy.h"

#define FIRST_NEGATIVE_EDGE (-4.0f)
#define BELOW_LOWEST_EDGE (-5.0f)
#define HIGHEST_EDGE 4.0f
#define NEGATIVE_ZERO_BIN 4u
#define LAST_POSITION (DRAFT_CALIBRATION_POSITIONS - 1u)
#define CHAT_ACCEPTANCE 680u
#define SAMPLED_ACCEPTANCE 480u
#define STRUCTURED_ACCEPTANCE 950u
#define CHAT_BEST_DEPTH 4u
#define CHAT_RATE_DEPTH 3u
#define SAMPLED_BEST_DEPTH 2u
#define MANY_OUTCOMES 100u
#define HIGH_COST_US 1000000u
#define AMORTIZED_TAIL_US 15000u
#define TIE_BASE_US 10000u
#define TIE_TAIL_US 4000u
#define TIE_ROW_US 1000u
#define HALF_PROBABILITY 500u
/* a thin step of a five-card pipeline, in microseconds (bench of 20 Dec 2026) */
#define PIPELINE_BASE_US 14430u
#define PIPELINE_TAIL_US 1600u
#define PIPELINE_ROW_US 1450u
#define CUT_DRAFTS 5u

static int failures;

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)printf("FAILED: %s\n", message);
		failures++;
	}
}

static void fill_table(struct draft_policy_record *policy, uint32_t greedy,
		       uint32_t sampled)
{
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++) {
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS; position++) {
			for (uint32_t bin = 0; bin < DRAFT_CONFIDENCE_BINS;
			     bin++) {
				policy->acceptance[mode][position][bin] =
					mode == 0 ? greedy : sampled;
			}
		}
	}
}

static void test_depth(void)
{
	struct draft_policy_record policy;
	const float confidence[DRAFT_CALIBRATION_POSITIONS] = {
		HIGHEST_EDGE, HIGHEST_EDGE, HIGHEST_EDGE, HIGHEST_EDGE,
		HIGHEST_EDGE, HIGHEST_EDGE, HIGHEST_EDGE
	};
	draft_policy_default(&policy);
	expect(draft_confidence_bin(BELOW_LOWEST_EDGE) == 0 &&
		       draft_confidence_bin(FIRST_NEGATIVE_EDGE) == 1 &&
		       draft_confidence_bin(-0.0f) == NEGATIVE_ZERO_BIN &&
		       draft_confidence_bin(HIGHEST_EDGE) ==
			       DRAFT_CONFIDENCE_BINS - 1u &&
		       draft_confidence_bin(NAN) == 0,
	       "bin boundaries include equality on the right");
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == DRAFT_CALIBRATION_POSITIONS,
	       "high confidence pays for five rows");
	fill_table(&policy, CHAT_ACCEPTANCE, SAMPLED_ACCEPTANCE);
	expect(draft_depth(&policy, confidence, 1, false) == 1,
	       "68 percent chat acceptance buys depth one: gain 3736 microseconds");
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == CHAT_BEST_DEPTH &&
		       draft_depth(&policy, confidence,
				   DRAFT_CALIBRATION_POSITIONS,
				   true) == SAMPLED_BEST_DEPTH,
	       "conditional products select four greedy rows and two sampled rows at measured costs");
	policy.acceptance[0][1][DRAFT_CONFIDENCE_BINS - 1u] = 0;
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == 1,
	       "position-specific conditional zero removes all later benefit");
	fill_table(&policy, STRUCTURED_ACCEPTANCE, STRUCTURED_ACCEPTANCE);
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == DRAFT_CALIBRATION_POSITIONS,
	       "structured acceptance pays for five rows");
	policy.tail_us = AMORTIZED_TAIL_US;
	expect(draft_depth(&policy, confidence, 1, false) == 0 &&
		       draft_depth(&policy, confidence,
				   DRAFT_CALIBRATION_POSITIONS,
				   false) == DRAFT_CALIBRATION_POSITIONS,
	       "a losing first prefix can still amortize the tail at larger depth");
	policy.tail_us = HIGH_COST_US;
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == 0,
	       "tail cost can make every depth lose money");
	draft_policy_default(&policy);
	policy.row_us = HIGH_COST_US;
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == 0,
	       "row cost can make every depth lose money");
	policy.row_us = TIE_ROW_US;
	policy.tail_us = TIE_TAIL_US;
	policy.base_us = TIE_BASE_US;
	fill_table(&policy, HALF_PROBABILITY, HALF_PROBABILITY);
	expect(draft_depth(&policy, confidence, 1, false) == 0,
	       "zero-gain tie chooses ordinary decode without charging its tail");
	policy.threshold = DRAFT_PROBABILITY_SCALE;
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == 0,
	       "conditional floor excludes candidates");
	policy.depth_policy = DRAFT_DEPTH_FIXED;
	expect(draft_depth(&policy, confidence, LAST_POSITION, false) ==
		       LAST_POSITION,
	       "fixed policy respects available rows and overrides floor and costs");
	expect(draft_depth(NULL, confidence, 1, false) == 0 &&
		       draft_depth(&policy, NULL, 1, false) == 0 &&
		       draft_depth(&policy, confidence, 0, false) == 0 &&
		       draft_depth(&policy, confidence,
				   DRAFT_CALIBRATION_POSITIONS + 1u,
				   false) == 0,
	       "invalid pointers and row bounds do not read confidence");
}

static void test_rate_and_adaptive(void)
{
	struct draft_policy_record policy;
	float confidence[DRAFT_CALIBRATION_POSITIONS] = { 0 };
	draft_policy_default(&policy);
	fill_table(&policy, CHAT_ACCEPTANCE, SAMPLED_ACCEPTANCE);
	policy.depth_policy = DRAFT_DEPTH_RATE;
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == CHAT_RATE_DEPTH,
	       "rate chooses three where saved-time gain chooses four");
	policy.depth_policy = DRAFT_DEPTH_ADAPTIVE;
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == DRAFT_CALIBRATION_POSITIONS,
	       "zero confidence is included by the sign gate");
	confidence[0] = -1.0f;
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == 1,
	       "adaptive retains the first recovery proposal after negative confidence");
	confidence[0] = 0.0f;
	confidence[1] = -1.0f;
	expect(draft_depth(&policy, confidence, DRAFT_CALIBRATION_POSITIONS,
			   false) == 1,
	       "the second proposal requires its own nonnegative confidence, not only the first score");
}

static void test_probe_and_hybrid(void)
{
	struct draft_policy_record policy;
	struct draft_source_statistics lookup = { 0 };
	const float confidence[DRAFT_CALIBRATION_POSITIONS] = { 0 };
	draft_policy_default(&policy);
	expect(!draft_probe_due(&policy, 0) &&
		       !draft_probe_due(&policy,
					policy.probe_rounds - 1u - 1u) &&
		       draft_probe_due(&policy, policy.probe_rounds - 1u) &&
		       draft_probe_due(&policy, UINT32_MAX),
	       "probe age has a finite inclusive bound");
	policy.probe_rounds = 1;
	expect(draft_probe_due(&policy, 0) && !draft_probe_due(NULL, 0),
	       "interval one reserves every opportunity for the device draft");
	fill_table(&policy, STRUCTURED_ACCEPTANCE, STRUCTURED_ACCEPTANCE);
	expect(draft_hybrid_depth(
		       &policy, confidence, DRAFT_CALIBRATION_POSITIONS, false,
		       DRAFT_CALIBRATION_POSITIONS, false, &lookup) == 0,
	       "a suffix hit cannot displace a high-confidence device draft");
	fill_table(&policy, 0, 0);
	expect(draft_hybrid_depth(&policy, confidence,
				  DRAFT_CALIBRATION_POSITIONS, false, 0, false,
				  &lookup) != 0,
	       "lookup may beat an unprofitable device draft");
	expect(draft_hybrid_depth(&policy, confidence,
				  DRAFT_CALIBRATION_POSITIONS, false, 1, true,
				  &lookup) == 0,
	       "lookup can never suppress a due device-draft probe");
	lookup.proposed[0] = MANY_OUTCOMES;
	expect(draft_hybrid_depth(&policy, confidence, 1, false, 0, false,
				  &lookup) == 1,
	       "censored lookup rows do not lower the conditional estimate");
	lookup.reached[0] = MANY_OUTCOMES;
	expect(draft_hybrid_depth(&policy, confidence,
				  DRAFT_CALIBRATION_POSITIONS, false, 0, false,
				  &lookup) == 0,
	       "observed lookup failures make lookup yield");
	lookup.accepted[0] = MANY_OUTCOMES;
	fill_table(&policy, HALF_PROBABILITY, HALF_PROBABILITY);
	expect(draft_hybrid_depth(&policy, confidence, 1, false, 1, false,
				  &lookup) == 1,
	       "strong recent lookup evidence can beat a profitable device-draft prefix");
	memset(&lookup, 0, sizeof(lookup));
	expect(draft_hybrid_depth(&policy, confidence, 1, false, 1, false,
				  &lookup) == 0,
	       "equal source gains defer to the device draft");
}

/* The cost policy's default table is one row of bins; every other policy takes the measured one, by mode and
 * position. */
static void test_priors(void)
{
	struct draft_policy_record cost, rate, fixed;
	draft_policy_default(&cost);
	rate = fixed = cost;
	rate.depth_policy = DRAFT_DEPTH_RATE;
	fixed.depth_policy = DRAFT_DEPTH_FIXED;
	draft_policy_priors(&rate);
	draft_policy_priors(&fixed);
	bool is_flat = cost.depth_policy == DRAFT_DEPTH_COST;
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++)
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS; position++)
			is_flat = is_flat &&
				  memcmp(cost.acceptance[mode][position],
					 cost.acceptance[0][0],
					 sizeof(cost.acceptance[0][0])) == 0;
	expect(is_flat, "the cost policy's table is flat");
	expect(draft_policy_valid(&rate) &&
		       memcmp(rate.acceptance[0][0],
			      rate.acceptance[0][LAST_POSITION],
			      sizeof(rate.acceptance[0][0])) != 0 &&
		       memcmp(rate.acceptance[0], rate.acceptance[1],
			      sizeof(rate.acceptance[0])) != 0 &&
		       memcmp(rate.acceptance, fixed.acceptance,
			      sizeof(rate.acceptance)) == 0,
	       "the measured table is by mode and position");
	draft_policy_priors(NULL);
	rate.depth_policy = DRAFT_DEPTH_COST;
	draft_policy_priors(&rate);
	expect(memcmp(rate.acceptance, cost.acceptance,
		      sizeof(rate.acceptance)) == 0,
	       "a policy chosen later takes its own table");
	draft_policy_lone(&rate);
	fixed.depth_policy = DRAFT_DEPTH_RATE;
	expect(memcmp(&rate, &fixed, sizeof(rate)) == 0,
	       "a lone session's rounds take the rate objective and its table");
	draft_policy_default(&rate);
	rate.acceptance[0][0][0]++;
	fixed = rate;
	fixed.depth_policy = DRAFT_DEPTH_RATE;
	draft_policy_lone(&rate);
	draft_policy_lone(NULL);
	expect(memcmp(&rate, &fixed, sizeof(rate)) == 0, "a given table stays");
}

/* Acceptances by position, per thousand, and the rows of each step of the best round, by the most steps less 1: worked
 * out apart from this code. */
struct cut_case {
	uint32_t acceptance[CUT_DRAFTS];
	uint32_t rows[DRAFT_ROUND_STEPS][DRAFT_ROUND_STEPS];
};

static const struct cut_case cut_cases[] = {
	{ { 1000, 1000, 1000, 1000, 1000 }, { { 6 }, { 6 }, { 6 }, { 6 } } },
	{ { 500, 500, 500, 500, 500 },
	  { { 4 }, { 2, 2 }, { 1, 2, 2 }, { 1, 1, 2, 2 } } },
	{ { 950, 900, 900, 800, 800 }, { { 6 }, { 6 }, { 6 }, { 6 } } },
	{ { 300, 300, 300, 300, 300 },
	  { { 2 }, { 1, 1 }, { 1, 1, 1 }, { 1, 1, 1, 1 } } },
	{ { 990, 970, 600, 300, 200 },
	  { { 4 }, { 4, 2 }, { 4, 1, 1 }, { 4, 1, 1 } } },
	{ { 20, 20, 20, 20, 20 }, { { 1 }, { 1 }, { 1 }, { 1 } } }
};

/* Those cuts; and for any: the steps hold the anchor and the drafts. A step is priced by the measured curve, not by
 * the rate policy's line, so one step may verify more drafts than draft_depth (3 against 2 at 500 each). */
static void test_round_cut(void)
{
	const float confidence[DRAFT_CALIBRATION_POSITIONS] = { 0 };
	struct draft_policy_record policy;
	uint32_t rows[DRAFT_ROUND_STEPS];
	draft_policy_default(&policy);
	policy.depth_policy = DRAFT_DEPTH_RATE;
	policy.base_us = PIPELINE_BASE_US;
	policy.tail_us = PIPELINE_TAIL_US;
	policy.row_us = PIPELINE_ROW_US;
	for (uint32_t index = 0;
	     index < sizeof(cut_cases) / sizeof(cut_cases[0]); index++) {
		fill_table(&policy, 0, 0);
		for (uint32_t position = 0; position < CUT_DRAFTS; position++)
			for (uint32_t bin = 0; bin < DRAFT_CONFIDENCE_BINS;
			     bin++)
				policy.acceptance[1][position][bin] =
					cut_cases[index].acceptance[position];
		for (uint32_t steps = 1; steps <= DRAFT_ROUND_STEPS; steps++) {
			const uint32_t depth =
				draft_round_cut(&policy, confidence, CUT_DRAFTS,
						true, steps, rows);
			uint32_t held = 0;
			for (uint32_t step = 0; step < DRAFT_ROUND_STEPS;
			     step++)
				held += rows[step];
			expect(memcmp(rows, cut_cases[index].rows[steps - 1u],
				      sizeof(rows)) == 0,
			       "the cut with the most tokens a microsecond");
			expect(held == depth + 1u,
			       "the steps hold the anchor and the drafts");
		}
	}
	expect(draft_round_cut(NULL, confidence, CUT_DRAFTS, true, 1, rows) ==
			       0 &&
		       draft_round_cut(&policy, confidence, 0, true,
				       DRAFT_ROUND_STEPS, rows) == 0 &&
		       rows[0] == 1u && rows[1] == 0,
	       "no drafts: the anchor alone");
}

static void test_validation(void)
{
	struct draft_policy_record policy;
	draft_policy_default(&policy);
	expect(draft_policy_valid(&policy) && !draft_policy_valid(NULL),
	       "default and missing policies");
	uint32_t *const fields[] = {
		&policy.base_us,      &policy.tail_us,
		&policy.row_us,	      &policy.probe_rounds,
		&policy.lookup_prior, &policy.threshold,
		&policy.depth_policy, &policy.acceptance[0][LAST_POSITION][0]
	};
	static const uint32_t maximums[] = {
		DRAFT_MOST_COST_US,	 DRAFT_MOST_COST_US,
		DRAFT_MOST_COST_US,	 DRAFT_MOST_PROBE_ROUNDS,
		DRAFT_PROBABILITY_SCALE, DRAFT_PROBABILITY_SCALE,
		DRAFT_DEPTH_ADAPTIVE,	 DRAFT_PROBABILITY_SCALE
	};
	for (uint32_t index = 0; index < sizeof(fields) / sizeof(fields[0]);
	     index++) {
		const uint32_t saved = *fields[index];
		*fields[index] = maximums[index];
		expect(draft_policy_valid(&policy), "upper bound admitted");
		*fields[index] = maximums[index] + 1u;
		expect(!draft_policy_valid(&policy),
		       "above upper bound refused");
		*fields[index] = saved;
	}
	policy.base_us = 0;
	expect(!draft_policy_valid(&policy), "zero base cost refused");
	draft_policy_default(&policy);
	policy.row_us = 0;
	expect(!draft_policy_valid(&policy), "zero row cost refused");
	draft_policy_default(&policy);
	policy.probe_rounds = 0;
	expect(!draft_policy_valid(&policy), "unbounded probing refused");
	draft_policy_default(&policy);
	policy.tail_us = 0;
	expect(draft_policy_valid(&policy), "zero tail cost admitted");
}

int main(void)
{
	test_depth();
	test_rate_and_adaptive();
	test_probe_and_hybrid();
	test_priors();
	test_round_cut();
	test_validation();
	(void)printf("draft_policy_test: %d failures\n", failures);
	return failures == 0 ? 0 : 1;
}
