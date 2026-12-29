/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Numerical contract admission and strict values; the cards a split takes on stand-in machines. No card is opened. */
#include <stdio.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/cli/cli_policy.h"
#include "engine/cli/cli_state.h"
#include "engine/topology/machine_topology.h"
#include "engine/program/numerics.h"
#include "engine/topology/gpu_splits.h"
#include "support/test_no_model.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define INVALID_ENUMERATOR 99
#define ORDINAL_2 2u /* the workstation's PRO, by the backend's number */
#define ORDINAL_3 3u
#define ORDINAL_4 4u
#define NO_PRO MACHINE_MOST_CARDS

static int failures;
_Static_assert(
	GPU_SPLIT_TP4_EXL3 == GPU_SPLIT_TP2_SINGLE_SINGLE_PRO + 1 &&
		GPU_SPLIT_TP4_A4NX == GPU_SPLIT_TP4_EXL3 + 1 &&
		GPU_SPLIT_TP4_FITQ == GPU_SPLIT_TP4_A4NX + 1 &&
		GPU_SPLIT_PP5_A4NX == GPU_SPLIT_TP4_FITQ + 1,
	"EXL3, A4NX and FITQ placements are appended without renumbering existing placements");

_Static_assert(sizeof(enum numerics_code) == sizeof(uint32_t),
	       "the malformed numerical word fits");
_Static_assert(sizeof(enum gpu_split_code) == sizeof(uint32_t),
	       "the malformed placement word fits");
_Static_assert(sizeof(enum cmp_order_code) == sizeof(uint32_t),
	       "the malformed CMP order word fits");

static bool policies_equal(const struct startup_policy *first,
			   const struct startup_policy *second)
{
	return first->numerics == second->numerics &&
	       first->placement == second->placement &&
	       first->cmp_order == second->cmp_order;
}

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

static void test_text(void)
{
	static const struct {
		const char *text;
		enum numerics_code numerics;
	} numerical_values[] = { { "exact", NUMERICS_EXACT },
				 { "relaxed", NUMERICS_RELAXED },
				 { "fast", NUMERICS_FAST } };
	static const struct {
		const char *text;
		enum gpu_split_code placement;
	} placement_values[] = { { "pp5", GPU_SPLIT_PP5 },
				 { "tp5", GPU_SPLIT_TP5 },
				 { "tp4_pro", GPU_SPLIT_TP4_PRO },
				 { "tp4_exl3", GPU_SPLIT_TP4_EXL3 },
				 { "tp4_a4nx", GPU_SPLIT_TP4_A4NX },
				 { "tp4_fitq", GPU_SPLIT_TP4_FITQ },
				 { "pp5_a4nx", GPU_SPLIT_PP5_A4NX },
				 { "tp4_fitq2", GPU_SPLIT_TP4_FITQ2 },
				 { "pp5_fitq2", GPU_SPLIT_PP5_FITQ2 },
				 { "pp4_fitq2", GPU_SPLIT_PP4_FITQ2 },
				 { "tp2_pp2_pro", GPU_SPLIT_TP2_PP2_PRO },
				 { "tp2_single_single_pro",
				   GPU_SPLIT_TP2_SINGLE_SINGLE_PRO } };
	static const char *const invalid_values[] = {
		"",	     " ",	    " exact",	   "exact ",
		"EXACT",     "relax",	    "fast=1",	   "pp",
		"tp4",	     "TP5",	    "tp5 ",	   "tp4_pro\n",
		"tp2",	     "tp2xpp2_pro", "TP2_PP2_PRO", "tp2_pp2_pro ",
		"TP4_EXL3",  "tp4_exl3 ",   "TP4_A4NX",	   "tp4_a4nx ",
		"TP4_FITQ",  "tp4_fitq ",   "PP5_A4NX",	   "pp5_a4nx ",
		"PP5_FITQ2", "pp5_fitq",    "tp4_fitq3",   "fitq2",
		"PP4_FITQ2", "pp4",	    "pp4_a4nx"
	};
	for (uint32_t index = 0; index < COUNT_OF(numerical_values); index++) {
		enum numerics_code numerical = NUMERICS_FAST;
		expect(numerics_from_text(numerical_values[index].text,
					  &numerical) == STATUS_OK &&
			       numerical == numerical_values[index].numerics,
		       "exact numerical values parse");
	}
	for (uint32_t index = 0; index < COUNT_OF(placement_values); index++) {
		enum gpu_split_code placement = GPU_SPLIT_TP5;
		expect(execution_placement_from_text(
			       placement_values[index].text, &placement) ==
				       STATUS_OK &&
			       placement == placement_values[index].placement,
		       "exact placement values parse");
	}
	for (uint32_t index = 0; index < COUNT_OF(invalid_values); index++) {
		enum numerics_code numerical = NUMERICS_FAST;
		enum gpu_split_code placement = GPU_SPLIT_TP5;
		expect(numerics_from_text(invalid_values[index], &numerical) ==
				       STATUS_INVALID_ARGUMENT &&
			       numerical == NUMERICS_FAST,
		       "invalid numerical values leave output untouched");
		expect(execution_placement_from_text(invalid_values[index],
						     &placement) ==
				       STATUS_INVALID_ARGUMENT &&
			       placement == GPU_SPLIT_TP5,
		       "invalid placement values leave output untouched");
	}
	enum numerics_code numerical = NUMERICS_FAST;
	enum gpu_split_code placement = GPU_SPLIT_TP5;
	expect(numerics_from_text(NULL, &numerical) ==
			       STATUS_INVALID_ARGUMENT &&
		       numerical == NUMERICS_FAST &&
		       numerics_from_text("exact", NULL) ==
			       STATUS_INVALID_ARGUMENT &&
		       execution_placement_from_text(NULL, &placement) ==
			       STATUS_INVALID_ARGUMENT &&
		       placement == GPU_SPLIT_TP5 &&
		       execution_placement_from_text("pp5", NULL) ==
			       STATUS_INVALID_ARGUMENT,
	       "NULL text arguments refuse");
}

static void test_policy(void)
{
	static const struct {
		struct startup_policy_request request;
		result_status status;
		enum numerics_code numerical;
		enum cmp_order_code cmp;
	} cases[] = {
		{ { 0 }, STATUS_OK, NUMERICS_EXACT, CMP_ORDER_REFERENCE },
		{ { .numerics = NUMERICS_EXACT, .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_EXACT,
		  CMP_ORDER_REFERENCE },
		{ { .cmp_order = CMP_ORDER_RELAXED,
		    .cmp_order_was_given = true },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_RELAXED },
		{ { .numerics = NUMERICS_RELAXED, .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_RELAXED },
		{ { .numerics = NUMERICS_FAST, .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_FAST,
		  CMP_ORDER_RELAXED },
		{ { .numerics = NUMERICS_FAST,
		    .numerics_was_given = true,
		    .cmp_order_was_given = true },
		  STATUS_OK,
		  NUMERICS_FAST,
		  CMP_ORDER_REFERENCE },
		{ { .numerics = NUMERICS_EXACT,
		    .numerics_was_given = true,
		    .cmp_order = CMP_ORDER_RELAXED,
		    .cmp_order_was_given = true },
		  STATUS_INVALID_ARGUMENT,
		  0,
		  0 },
		{ { .placement = GPU_SPLIT_TP5 }, STATUS_UNSUPPORTED, 0, 0 },
		{ { .placement = GPU_SPLIT_TP4_PRO },
		  STATUS_OK,
		  NUMERICS_EXACT,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP5,
		    .numerics = NUMERICS_RELAXED,
		    .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_RELAXED },
		{ { .placement = GPU_SPLIT_TP4_PRO,
		    .numerics = NUMERICS_FAST,
		    .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_FAST,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP2_SINGLE_SINGLE_PRO },
		  STATUS_UNSUPPORTED,
		  0,
		  0 },
		{ { .placement = GPU_SPLIT_TP2_SINGLE_SINGLE_PRO,
		    .numerics = NUMERICS_RELAXED,
		    .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP4_PRO,
		    .numerics = NUMERICS_RELAXED,
		    .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP2_PP2_PRO },
		  STATUS_UNSUPPORTED,
		  0,
		  0 },
		{ { .placement = GPU_SPLIT_TP2_PP2_PRO,
		    .numerics = NUMERICS_RELAXED,
		    .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP2_PP2_PRO,
		    .numerics = NUMERICS_FAST,
		    .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_FAST,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP2_PP2_PRO,
		    .cmp_order = CMP_ORDER_RELAXED,
		    .cmp_order_was_given = true },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_RELAXED },
		{ { .placement = GPU_SPLIT_TP2_PP2_PRO,
		    .numerics = NUMERICS_FAST,
		    .numerics_was_given = true,
		    .cmp_order_was_given = true },
		  STATUS_OK,
		  NUMERICS_FAST,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP2_PP2_PRO,
		    .numerics = NUMERICS_EXACT,
		    .numerics_was_given = true,
		    .cmp_order = CMP_ORDER_RELAXED,
		    .cmp_order_was_given = true },
		  STATUS_INVALID_ARGUMENT,
		  0,
		  0 },
		{ { .placement = GPU_SPLIT_TP4_EXL3 },
		  STATUS_OK,
		  NUMERICS_EXACT,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP4_EXL3,
		    .numerics = NUMERICS_RELAXED,
		    .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP4_EXL3,
		    .numerics = NUMERICS_FAST,
		    .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_FAST,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP4_EXL3,
		    .numerics = NUMERICS_EXACT,
		    .numerics_was_given = true,
		    .cmp_order = CMP_ORDER_RELAXED,
		    .cmp_order_was_given = true },
		  STATUS_INVALID_ARGUMENT,
		  0,
		  0 },
		{ { .placement = GPU_SPLIT_TP4_EXL3,
		    .numerics = NUMERICS_RELAXED,
		    .numerics_was_given = true,
		    .cmp_order = CMP_ORDER_RELAXED,
		    .cmp_order_was_given = true },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_RELAXED },
		/* TP4_A4NX: relaxed without --numerics, no exact */
		{ { .placement = GPU_SPLIT_TP4_A4NX },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP4_A4NX,
		    .numerics = NUMERICS_FAST,
		    .numerics_was_given = true },
		  STATUS_OK,
		  NUMERICS_FAST,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP4_A4NX,
		    .numerics = NUMERICS_EXACT,
		    .numerics_was_given = true },
		  STATUS_UNSUPPORTED,
		  0,
		  0 },
		/* TP4_FITQ (R&D): the same contract on a FITQ map */
		{ { .placement = GPU_SPLIT_TP4_FITQ },
		  STATUS_OK,
		  NUMERICS_RELAXED,
		  CMP_ORDER_REFERENCE },
		{ { .placement = GPU_SPLIT_TP4_FITQ,
		    .numerics = NUMERICS_EXACT,
		    .numerics_was_given = true },
		  STATUS_UNSUPPORTED,
		  0,
		  0 },
	};
	for (uint32_t index = 0; index < COUNT_OF(cases); index++) {
		struct startup_policy policy = { .numerics = NUMERICS_FAST,
						 .placement = GPU_SPLIT_TP5,
						 .cmp_order =
							 CMP_ORDER_RELAXED };
		const struct startup_policy before = policy;
		const result_status status =
			startup_policy_prepare(&cases[index].request, &policy);
		expect(status == cases[index].status,
		       "policy admission follows the numerical contract");
		if (status == STATUS_OK) {
			expect(policy.numerics == cases[index].numerical &&
				       policy.cmp_order == cases[index].cmp &&
				       policy.placement ==
					       cases[index].request.placement,
			       "policy retains selected arithmetic and placement");
			const bool tensor_pair =
				(policy.placement == GPU_SPLIT_TP2_PP2_PRO ||
				 policy.placement == GPU_SPLIT_TP4_PRO ||
				 policy.placement == GPU_SPLIT_TP4_EXL3 ||
				 policy.placement == GPU_SPLIT_TP4_A4NX ||
				 policy.placement == GPU_SPLIT_TP4_FITQ ||
				 policy.placement ==
					 GPU_SPLIT_TP2_SINGLE_SINGLE_PRO) &&
				(policy.numerics != NUMERICS_EXACT ||
				 policy.placement == GPU_SPLIT_TP4_PRO ||
				 policy.placement == GPU_SPLIT_TP4_EXL3) &&
				policy.cmp_order == CMP_ORDER_REFERENCE;
			expect(startup_policy_admit(&policy) ==
				       (policy.placement == GPU_SPLIT_PP5 ||
							tensor_pair ?
						STATUS_OK :
						STATUS_UNSUPPORTED),
			       "only implemented execution is admitted");
		} else {
			expect(policies_equal(&policy, &before),
			       "refused policy is untouched");
		}
	}
	struct startup_policy_request request = { 0 };
	struct startup_policy policy = { 0 }, before = policy;
	expect(startup_policy_prepare(NULL, &policy) ==
			       STATUS_INVALID_ARGUMENT &&
		       policies_equal(&policy, &before) &&
		       startup_policy_prepare(&request, NULL) ==
			       STATUS_INVALID_ARGUMENT &&
		       startup_policy_admit(NULL) == STATUS_INVALID_ARGUMENT,
	       "NULL policy arguments refuse");
	policy.cmp_order = CMP_ORDER_RELAXED;
	expect(startup_policy_admit(&policy) == STATUS_INVALID_ARGUMENT,
	       "runtime admission rechecks manually constructed contradictory contracts");
	const uint32_t invalid_word = INVALID_ENUMERATOR;
	memcpy(&policy.numerics, &invalid_word, sizeof(policy.numerics));
	expect(startup_policy_admit(&policy) == STATUS_INVALID_ARGUMENT,
	       "runtime admission rechecks enumerators");
	static const uint32_t malformed_words[] = { INVALID_ENUMERATOR,
						    UINT32_MAX };
	for (uint32_t index = 0; index < COUNT_OF(malformed_words); index++) {
		request = (struct startup_policy_request){ 0 };
		policy = (struct startup_policy){ 0 };
		before = policy;
		/* Exercise malformed C11 representations without an out-of-range enumeration conversion. */
		memcpy(&request.numerics, &malformed_words[index],
		       sizeof(request.numerics));
		expect(startup_policy_prepare(&request, &policy) ==
				       STATUS_INVALID_ARGUMENT &&
			       policies_equal(&policy, &before),
		       "malformed numerical word refuses without mutation");
		request = (struct startup_policy_request){ 0 };
		memcpy(&request.placement, &malformed_words[index],
		       sizeof(request.placement));
		expect(startup_policy_prepare(&request, &policy) ==
				       STATUS_INVALID_ARGUMENT &&
			       policies_equal(&policy, &before),
		       "malformed placement word refuses without mutation");
		request = (struct startup_policy_request){ 0 };
		memcpy(&request.cmp_order, &malformed_words[index],
		       sizeof(request.cmp_order));
		expect(startup_policy_prepare(&request, &policy) ==
				       STATUS_INVALID_ARGUMENT &&
			       policies_equal(&policy, &before),
		       "malformed CMP word refuses without mutation");
	}
}

static uint32_t
	machine_pro; /* the stand-in machine's class-120 card, or NO_PRO; the others are class 80 */

MUST_CHECK static result_status machine_card_count(uint32_t *card_count_out)
{
	*card_count_out = MACHINE_MOST_CARDS;
	return STATUS_OK;
}

MUST_CHECK static result_status
machine_card_describe(uint32_t ordinal,
		      struct card_description_record *description_out)
{
	*description_out = (struct card_description_record){
		.arithmetic_class = ordinal == machine_pro ?
					    ARITHMETIC_CLASS_SM_120 :
					    ARITHMETIC_CLASS_SM_80
	};
	return ordinal < MACHINE_MOST_CARDS ? STATUS_OK :
					      STATUS_INVALID_ARGUMENT;
}

#define FOUR_CARDS MACHINE_CMP_CARDS
#define FIVE_CARDS MACHINE_MOST_CARDS
#define WORKSTATION { 0, 1, ORDINAL_3, ORDINAL_4, ORDINAL_2 }
#define BY_NUMBER { 0, 1, ORDINAL_2, ORDINAL_3, ORDINAL_4 }

/* serve_cards_describe on five cards, with the axis rows' order (rows: a serve with axes), without one (load,
 * --axes=off) and with the user's: a five-card pipeline without --card_order takes the class-120 card last wherever it
 * lies, a given order, a tensor split and five class-80 cards stay as they are; the splits of four class-80 cards
 * refuse another class by either way of naming it */
static void test_split_cards(void)
{
	static char order_word[] = "--card_order=";
	static char *const user_words[] = { order_word };
	static const struct {
		enum gpu_split_code split;
		bool user; /* the order is the user's word */
		uint32_t pro, count; /* 0: no order before the look */
		uint32_t before[MACHINE_MOST_CARDS];
		uint32_t cards; /* 0: refused */
		uint32_t order[MACHINE_MOST_CARDS];
	} cases[] = {
		{ GPU_SPLIT_PP5,
		  false,
		  0,
		  FIVE_CARDS,
		  WORKSTATION,
		  FIVE_CARDS,
		  { 1, ORDINAL_2, ORDINAL_3, ORDINAL_4, 0 } },
		{ GPU_SPLIT_PP5, false, ORDINAL_2, FIVE_CARDS, WORKSTATION,
		  FIVE_CARDS, WORKSTATION },
		{ GPU_SPLIT_PP5_FITQ2, false, ORDINAL_4, FIVE_CARDS,
		  WORKSTATION, FIVE_CARDS, BY_NUMBER },
		{ GPU_SPLIT_PP5_FITQ2, true, ORDINAL_4, FIVE_CARDS, WORKSTATION,
		  FIVE_CARDS, WORKSTATION },
		{ GPU_SPLIT_TP5, false, ORDINAL_4, FIVE_CARDS, WORKSTATION,
		  FIVE_CARDS, WORKSTATION },
		{ GPU_SPLIT_PP5, false, NO_PRO, FIVE_CARDS, WORKSTATION,
		  FIVE_CARDS, WORKSTATION },
		{ GPU_SPLIT_PP5,
		  false,
		  ORDINAL_2,
		  0,
		  { 0 },
		  FIVE_CARDS,
		  WORKSTATION },
		{ GPU_SPLIT_PP5_FITQ2,
		  false,
		  0,
		  0,
		  { 0 },
		  FIVE_CARDS,
		  { 1, ORDINAL_2, ORDINAL_3, ORDINAL_4, 0 } },
		{ GPU_SPLIT_PP5, false, NO_PRO, 0, { 0 }, FIVE_CARDS, BY_NUMBER },
		{ GPU_SPLIT_TP5,
		  false,
		  ORDINAL_2,
		  0,
		  { 0 },
		  FIVE_CARDS,
		  BY_NUMBER },
		{ GPU_SPLIT_PP5, true, ORDINAL_2, FIVE_CARDS, BY_NUMBER,
		  FIVE_CARDS, BY_NUMBER },
		{ GPU_SPLIT_PP4_FITQ2,
		  false,
		  ORDINAL_2,
		  0,
		  { 0 },
		  FOUR_CARDS,
		  { 0, 1, ORDINAL_3, ORDINAL_4 } },
		{ GPU_SPLIT_PP4_FITQ2,
		  true,
		  ORDINAL_2,
		  FOUR_CARDS,
		  { ORDINAL_4, ORDINAL_3, 1, 0 },
		  FOUR_CARDS,
		  { ORDINAL_4, ORDINAL_3, 1, 0 } },
		{ GPU_SPLIT_PP4_FITQ2,
		  true,
		  ORDINAL_2,
		  FOUR_CARDS,
		  { 0, 1, ORDINAL_3, ORDINAL_2 },
		  0,
		  { 0 } },
		{ GPU_SPLIT_TP4_FITQ2,
		  true,
		  ORDINAL_2,
		  FOUR_CARDS,
		  { 0, 1, ORDINAL_3, ORDINAL_2 },
		  0,
		  { 0 } },
		{ GPU_SPLIT_PP5_FITQ2,
		  true,
		  ORDINAL_2,
		  FOUR_CARDS,
		  { 0, 1, ORDINAL_3, ORDINAL_2 },
		  FOUR_CARDS,
		  { 0, 1, ORDINAL_3, ORDINAL_2 } },
	};
	struct backend_operations backend = { 0 };
	backend.card_count = machine_card_count;
	backend.card_describe = machine_card_describe;
	for (size_t index = 0; index < COUNT_OF(cases); index++) {
		execution_placement = cases[index].split;
		machine_pro = cases[index].pro;
		card_count = cases[index].count;
		(void)memcpy(card_order, cases[index].before,
			     sizeof(cases[index].before));
		parse_given_words(cases[index].user ? 1 : 0, user_words);
		const result_status status = serve_cards_describe(&backend);
		expect(cases[index].cards == 0 ?
			       status == STATUS_UNSUPPORTED :
			       status == STATUS_OK &&
				       card_count == cases[index].cards &&
				       memcmp(card_order, cases[index].order,
					      card_count *
						      sizeof(card_order[0])) ==
					       0,
		       "a split's cards");
	}
	parse_given_words(0, NULL);
}

int main(void)
{
	if (test_no_model()) /* make no_models: its one refusal */
		return test_no_model_refused() ? 0 : 1;
	test_text();
	test_policy();
	test_split_cards();
	(void)printf("startup numerical/placement policy: %s\n",
		     failures == 0 ? "PASS" : "FAIL");
	return failures == 0 ? 0 : 1;
}
