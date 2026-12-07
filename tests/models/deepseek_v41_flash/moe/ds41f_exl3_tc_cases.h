/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_tc_cases.h: the cases of ds41f_exl3_tc_card_test (the tensor-core EXL3 MoE against the engine's EXL3
 * routed experts on one card), for that test and the quality case exl3_allocation. Test support: no part of the
 * engine.
 *
 * Contract:
 *   - ds41f_test_exl3_tc_case_run runs one case on card from stream's hash streams, as ds41f_exl3_tc_card_test.c's
 *     comment states, and says whether it ran; a failed condition is the fixture's (test_linear_failures). Its two
 *     host allocations before any work reaches the card each pass the fault point exl3_tc_case_host (common/hooks.h):
 *     where it fires, the allocation is refused, and the case returns false with nothing submitted.
 */
#ifndef DS41F_EXL3_TC_CASES_H
#define DS41F_EXL3_TC_CASES_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/library/block_scaled_linear/linear_card_fixture.h"

struct ds41f_test_exl3_tc_case {
	uint32_t rows, live, inner,
		width; /* width: the stored width (exl3_records.h) */
	uint32_t codebook; /* enum exl3_codebook: the matrices' codebook, the same random words for both */
	uint32_t form; /* enum exl3_tc_form: the tensor-core MoE's B operand (an INT8 form: A4NX's) */
};

bool ds41f_test_exl3_tc_case_run(struct test_linear_card *card,
				 const struct ds41f_test_exl3_tc_case *test,
				 uint64_t stream);

#endif
