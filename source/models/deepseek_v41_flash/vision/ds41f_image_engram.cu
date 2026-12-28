/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Image tokens neither contribute Engram values nor update the hidden state through its gate. */
#include "ds41f_image_routing_records.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_gate.cuh"

/* Whether row takes no value: an image's, or none of the step's */
__device__ static __forceinline__ bool
row_is_kept(uint64_t step_offset, uint32_t row, const unsigned char *arena)
{
	const struct step_block *const step =
		(const struct step_block *)(arena + step_offset);
	const struct step_row_record *const rows =
		(const struct step_row_record *)(step + 1);
	return row >= step->row_count ||
	       (rows[row].flags & STEP_ROW_IMAGE) != 0;
}

extern "C" __global__ void __launch_bounds__(DS41F_ENGRAM_ROWS_GATE_THREADS, 1)
	image_engram_gate(struct ds41f_image_engram_arguments arguments,
			  unsigned char *arena)
{
	if (!row_is_kept(arguments.step_offset, blockIdx.y, arena))
		engram_gate(arguments.base, arena);
}

extern "C" __global__ void __launch_bounds__(DS41F_ENGRAM_ROWS_GATE_THREADS, 1)
	image_engram_own_gate(struct ds41f_image_engram_own_arguments arguments,
			      unsigned char *arena)
{
	engram_own_gate(arguments.base,
			row_is_kept(arguments.step_offset, blockIdx.y, arena),
			arena);
}
