/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * expert_scales.h: the launches that write routed experts' E2M1 matrices with packed scale codes, and the codes of a
 * packed matrix on the host. Contract: expert_scales_records.h; the forms: expert_scale_form.h.
 *
 *   - expert_scales_prepare fills the three launches of a record, measure, pack and check, to run in that order on the
 *     card of the kernels. A record that breaks a rule of expert_scales_records.h or leaves the arena is
 *     STATUS_INVALID_ARGUMENT behind one error line, with nothing written.
 *   - expert_scales_unpack gives the scale codes of a matrix as a pack holds them, scale_words words, from those of
 *     its packed form, entry the matrix's of an expert table.
 */
#ifndef EXPERT_SCALES_H
#define EXPERT_SCALES_H

#include <stdint.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/expert_scales_records.h"

enum expert_scales_launch {
	EXPERT_SCALES_MEASURE,
	EXPERT_SCALES_PACK,
	EXPERT_SCALES_CHECK,
	EXPERT_SCALES_LAUNCHES
};

/* The kernels' handles on a card, by enum expert_scales_launch. */
struct expert_scales_kernels {
	uint32_t of[EXPERT_SCALES_LAUNCHES];
};

MUST_CHECK result_status expert_scales_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	struct expert_scales_kernels *kernels_out);
MUST_CHECK result_status expert_scales_prepare(
	const struct expert_scales_record *record, uint64_t arena_byte_count,
	const struct expert_scales_kernels *kernels,
	struct kernel_launch *launches_out);
void expert_scales_unpack(const unsigned char *packed, uint32_t scale_words,
			  uint64_t entry, unsigned char *codes_out);

#endif
