/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_row_fold: an owner's rows from the four workers' partials, a plane a worker. The ring's sum of a slab's pair of
 * rows begins behind the pair's own rank. The same order here gives the same bits, whichever card owns the row. */
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "ds41f_tp_row_fold.h"

#define ROW_ONES 0x3f803f80u

extern "C" __global__ void ds41f_row_fold(struct ds41f_row_fold_arguments args,
					  unsigned char *arena)
{
	const uint32_t row = blockIdx.y;
	const uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t index = row * (DS41F_HIDDEN / DS41F_ROW_PAIR) + pair;
	const uint32_t first =
		row % DS41F_ROW_SLAB / (DS41F_ROW_SLAB / DS41F_ROW_OWNERS) + 1u;
	uint32_t parts[DS41F_ROW_OWNERS];
#pragma unroll
	for (uint32_t i = 0; i < DS41F_ROW_OWNERS; i++) {
		const uint64_t rank = (first + i) % DS41F_ROW_OWNERS;
		parts[i] = __ldcg((const uint32_t *)(arena + args.parts +
						     rank * args.stride) +
				  index);
	}
	uint32_t sum = parts[0];
#pragma unroll
	for (uint32_t i = 1; i < DS41F_ROW_OWNERS; i++)
		asm("fma.rn.bf16x2 %0, %1, %2, %3;"
		    : "=r"(sum)
		    : "r"(sum), "r"(ROW_ONES), "r"(parts[i]));
	((uint32_t *)(arena + args.output))[index] = sum;
}

/* A block moves one physical eight-key tile with no conversion. */
static_assert(DS41F_ROW_TILE_THREADS * sizeof(uint4) == DS41F_TILE_BYTES,
	      "one tile");

extern "C" __global__ void
ds41f_row_tiles(struct ds41f_row_tiles_arguments args, unsigned char *arena)
{
	const uint32_t owner = args.refresh ? blockIdx.x % DS41F_ROW_OWNERS :
					      args.rank;
	const uint32_t tile =
		args.first_tile +
		(args.refresh ? blockIdx.x / DS41F_ROW_OWNERS : blockIdx.x);
	unsigned char *base = arena;
	if (owner != args.rank) {
		const uint64_t *const peers =
			(const uint64_t *)(arena + args.peers);
		base = (unsigned char *)peers[owner];
	}
	/* Unroll the selection so a dynamic subscript cannot put the
	 * argument array in per-thread local memory. */
	uint64_t share = args.share[0];
#pragma unroll
	for (uint32_t r = 1; r < DS41F_ROW_OWNERS; r++)
		if (owner == r)
			share = args.share[r];
	uint4 *const shared = (uint4 *)(base + share + tile * DS41F_TILE_BYTES);
	uint4 *const dense =
		(uint4 *)(arena + args.dense +
			  (tile * DS41F_ROW_OWNERS + owner) * DS41F_TILE_BYTES);
	if (args.refresh)
		dense[threadIdx.x] = shared[threadIdx.x];
	else
		shared[threadIdx.x] = dense[threadIdx.x];
}
