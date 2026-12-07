/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_tc_card_test.c: the tensor-core EXL3 MoE (exl3_tc.h, --exl3_tc_moe) against the engine's EXL3 routed
 * experts (exl3_experts_fast_prepare and the row sum) on one card, from the same job table (ds41f_router_records.h: the
 * routed experts ascending, a run of an expert's pairs cut in jobs of at most 8, then empty jobs), the same synthetic
 * EXL3 matrices (random mul1 trellis words, suh and svh of both signs) and the same bfloat16 rows. The two orders of
 * arithmetic differ (GNmac's FP16 hi/lo split against the engine's), so the FP32 row sums are compared with a
 * tolerance: the largest difference relative to the largest magnitude of a case at most MOST_RELATIVE, and the
 * root-mean-square relative difference at most MOST_RMS. Cases: rows 8 with 6 live (a thin K5 verify), 48 and 64,
 * intermediate 512 and 640, at each width this build decodes (K2, K2.5, K3, K4; the tensor-core MoE refuses K4,
 * unsupported, and a K4 case checks the engine's products and the reconstruction), then the A4NX codebook's cases
 * (K2, K2.5, K3: the same random words read as A4NX states, both forms' A4NX entries), then the experimental INT8 forms
 * of A4NX (exl3_tc_records.h enum exl3_tc_form: I8X2 within the same bounds, I8 and I8_SPLIT within their own). Per
 * case, the reconstruction kernel's FP16 weights of expert 0's gate matrix (its first RECONSTRUCT_ROWS inputs, every
 * output) equal the host oracle's (exl3_reference.h; A4NX's integers) bit for bit. It needs the cards free (gpu_run).
 */
#include <stdio.h>
#include <stdlib.h>

#include "engine/formats/exl3/exl3_format.h"
#include "engine/library/exl3/exl3_records.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_cases.h"

#define WORK_CAPACITY (512ull << 20)
#define WEIGHTS_CAPACITY (768ull << 20)
#define FIRST_STREAM 11u

#define MUL1 EXL3_CODEBOOK_MUL1
#define A4NX EXL3_CODEBOOK_A4NX
#define F16 EXL3_TC_FORM_F16
#define I8X2 EXL3_TC_FORM_I8X2
#define I8 EXL3_TC_FORM_I8
#define I8S EXL3_TC_FORM_I8_SPLIT
static const struct ds41f_test_exl3_tc_case cases[] = {
	{ 8, 6, 512, EXL3_K3, MUL1, F16 },
	{ 48, 48, 512, EXL3_K3, MUL1, F16 },
	{ 64, 64, 640, EXL3_K3, MUL1, F16 },
	{ 8, 6, 640, EXL3_K3, MUL1, F16 },
	{ 8, 6, 640, EXL3_K2, MUL1, F16 },
	{ 64, 64, 512, EXL3_K2, MUL1, F16 },
	{ 8, 6, 512, EXL3_K2_5, MUL1, F16 },
	{ 48, 48, 512, EXL3_K2_5, MUL1, F16 },
	{ 64, 64, 640, EXL3_K2_5, MUL1, F16 },
	{ 8, 6, 640, EXL3_K4, MUL1, F16 },
	{ 64, 64, 512, EXL3_K4, MUL1, F16 },
	{ 8, 6, 640, EXL3_K2, A4NX, F16 },
	{ 48, 48, 512, EXL3_K2, A4NX, F16 },
	{ 8, 6, 512, EXL3_K2_5, A4NX, F16 },
	{ 64, 64, 640, EXL3_K2_5, A4NX, F16 },
	{ 8, 6, 640, EXL3_K3, A4NX, F16 },
	{ 64, 64, 512, EXL3_K3, A4NX, F16 },
	{ 8, 6, 640, EXL3_K2, A4NX, I8X2 },
	{ 48, 48, 512, EXL3_K2_5, A4NX, I8X2 },
	{ 64, 64, 640, EXL3_K3, A4NX, I8X2 },
	{ 8, 6, 512, EXL3_K2, A4NX, I8 },
	{ 64, 64, 640, EXL3_K2_5, A4NX, I8 },
	{ 48, 48, 640, EXL3_K3, A4NX, I8 },
	{ 8, 6, 640, EXL3_K2, A4NX, I8S },
	{ 64, 64, 512, EXL3_K2_5, A4NX, I8S }
};

int main(void)
{
	struct test_linear_card card;
	if (!test_linear_card_open(&card, 0, WORK_CAPACITY, WEIGHTS_CAPACITY))
		return EXIT_FAILURE;
	for (uint32_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		(void)ds41f_test_exl3_tc_case_run(&card, &cases[index],
						  FIRST_STREAM + index);
	test_linear_card_close(&card);
	(void)printf("exl3_tc_card_test: %d failures\n",
		     test_linear_failures());
	return test_linear_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
