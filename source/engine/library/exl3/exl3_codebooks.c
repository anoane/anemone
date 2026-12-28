/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <stddef.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_codebooks.h"
#include "engine/library/exl3/exl3_tc_records.h"

#define FORM(form) (1u << EXL3_TC_FORM_##form)

static const struct exl3_codebook_kernels codebooks[EXL3_CODEBOOKS] = {
	[EXL3_CODEBOOK_MUL1] = { .part = "",
				 .step_forms = FORM(F16),
				 .prompt_planes = EXL3_PROMPT_STORED_PLANES,
				 .slices_in_a_call = true },
	[EXL3_CODEBOOK_A4NX] = { .part = "a4nx_",
				 .step_forms = FORM(F16) | FORM(I8X2) |
					       FORM(I8) | FORM(I8_SPLIT),
				 .whole_forms = FORM(F16) | FORM(I8X2),
				 .ring_pointers = true,
				 .slices_in_a_call = true },
	/* I8_SPLIT would be I8: its values are bytes as they are */
	[EXL3_CODEBOOK_FITQ] = { .part = "fitq_",
				 .step_forms = FORM(F16) | FORM(I8X2) |
					       FORM(I8),
				 .prompt_planes = EXL3_PROMPT_STREAM_PLANES,
				 .lane_orders = true,
				 .wide_rotation = true,
				 .half_one_block = true,
				 .row_residuals = true,
				 .suh_last = true,
				 .mixed_layers = true,
				 .tensor_cores_only = true },
	/* no kernels yet: its rows of forms are empty */
	[EXL3_CODEBOOK_FITQ2] = { .part = "fitq2_",
				  .suh_last = true,
				  .width_a_job = true,
				  .tensor_cores_only = true }
};

const struct exl3_codebook_kernels *exl3_codebook_kernels_of(uint32_t codebook)
{
	return codebook < EXL3_CODEBOOKS ? &codebooks[codebook] : NULL;
}

bool exl3_codebook_takes(uint32_t forms, uint32_t form)
{
	return form < EXL3_TC_FORMS && (forms >> form & 1u) != 0;
}

const char *exl3_codebook_part(uint32_t codebook)
{
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(codebook);
	return kernels != NULL ? kernels->part : NULL;
}
