/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A lane's ring of one EXL3 tile for the m16n8k16 A fragment: mul1's lane l decodes ring positions 8 l .. 8 l + 7,
 * whose windows end at S(8 l) + offset(symbol) (exl3_records.h). Two cyclic words from the first window's start hold
 * all eight windows at every width this build decodes (checked here per width), so a lane loads them once a tile.
 * A4NX's lane window (exl3_a4nx_lane_begin) is 32 bits, so the same two cyclic words hold it (exl3_a4nx_fragment). */
#ifndef KERNEL_EXL3_RING_CUH
#define KERNEL_EXL3_RING_CUH

#include <cuda_fp16.h>
#include "exl3_records.h"
#include "engine/formats/weights/exl3_storage.h"

#define EXL3_LANE_SYMBOLS 8u
#define EXL3_LANE_LOAD_BITS 64u /* the two words a lane loads */

template <uint32_t bits_x2> struct exl3_lane_ring {
	static constexpr uint32_t ring_bits =
		EXL3_TILE_VALUES * bits_x2 / EXL3_HALF_BITS_PER_BIT;
	static constexpr uint32_t ring_words = ring_bits / EXL3_WORD_BITS;
	/* ring bit where the window of the lane's first symbol starts */
	__host__ __device__ static constexpr uint32_t begin(uint32_t lane)
	{
		return (exl3_window_end(lane * EXL3_LANE_SYMBOLS, bits_x2) +
			ring_bits - EXL3_STATE_BITS) %
		       ring_bits;
	}
	/* bits from the end of the lane's first window to the end of window symbol's */
	__host__ __device__ static constexpr uint32_t offset(uint32_t symbol)
	{
		return exl3_window_end(symbol, bits_x2) -
		       exl3_window_end(0u, bits_x2);
	}
	__host__ __device__ static constexpr bool two_words()
	{
		for (uint32_t lane = 0; lane < EXL3_WARP; lane++)
			if (begin(lane) % EXL3_WORD_BITS + EXL3_STATE_BITS +
				    offset(EXL3_LANE_SYMBOLS - 1u) >
			    EXL3_LANE_LOAD_BITS)
				return false;
		return true;
	}
	static_assert(((EXL3_SUPPORTED_BITS_X2 >> bits_x2) & 1u) != 0 &&
			      ring_bits % EXL3_WORD_BITS == 0 && two_words(),
		      "a supported width whose lane windows fit two words");
};

/* A4NX's A fragment (exl3_storage.h, exl3_records.h): a lane's four registers from its window (exl3_a4nx_lane_window
 * applied), the m16n8k16 order of kernel_exl3_mma.cuh: register j the values 0 and 1, register 2 + j the values 2 and
 * 3 of state 2 lane + j (low half the first). A value plus 15 becomes the FP16 1024 + it by bit placement (0x64 above
 * its byte), then one FP16 addition of -1039 leaves it, exact. */
#define EXL3_A4NX_FRAGMENT_WORDS 4u
__device__ static __forceinline__ void
exl3_a4nx_fragment(uint32_t window, uint32_t bits_x2,
		   uint32_t (&fragment)[EXL3_A4NX_FRAGMENT_WORDS])
{
	const uint32_t offset = EXL3_A4NX_OFFSET_PAIR;
	for (uint32_t second = 0; second < EXL3_A4NX_LANE_STATES; second++) {
		const uint32_t sums = exl3_a4nx_nibble_sums(
			exl3_a4nx_state(window, second != 0, bits_x2));
		const uint32_t low = __byte_perm(sums, EXL3_A4NX_HIGH_BYTES,
						 EXL3_A4NX_LOW_VALUES);
		const uint32_t high = __byte_perm(sums, EXL3_A4NX_HIGH_BYTES,
						  EXL3_A4NX_HIGH_VALUES);
		const __half2 low_values = __hadd2(*(const __half2 *)&low,
						   *(const __half2 *)&offset);
		const __half2 high_values = __hadd2(*(const __half2 *)&high,
						    *(const __half2 *)&offset);
		fragment[second] = *(const uint32_t *)&low_values;
		fragment[EXL3_A4NX_LANE_STATES + second] =
			*(const uint32_t *)&high_values;
	}
}

#endif
