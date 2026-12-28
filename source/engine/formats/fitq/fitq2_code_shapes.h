/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_code_shapes.h: the numbers of FITQ version 2's fifteen codes (fitq2_codes.h), one table for the host's decoder
 * (fitq2_codes.c) and the cards' kernels (engine/library/fitq2/). C11 and CUDA; a unit that includes it holds its own
 * copy.
 */
#ifndef FITQ2_CODE_SHAPES_H
#define FITQ2_CODE_SHAPES_H

#include "fitq2_codes.h"

#ifdef __CUDACC__
#define FITQ2_TABLE constexpr
#else
#define FITQ2_TABLE
#endif

#define FITQ2_PHASES 4u /* step t's two hash constants are those of t % 4 */

FITQ2_TABLE static const uint32_t fitq2_first_constants[FITQ2_PHASES] = {
	0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
FITQ2_TABLE static const uint32_t fitq2_second_constants[FITQ2_PHASES] = {
	0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

/* in the order of enum fitq2_code: name, values, step_values, state_bits, step_bits, fine_bits, coarse_scale,
 * fine_scale, tile_words, centre_x2, most */
FITQ2_TABLE static const struct fitq2_code_shape
	fitq2_code_shapes[FITQ2_CODES] = {
		{ "fq0p5", FITQ2_PAIRS, 16, 32, 8, 0, 1, 0, 4, 3, 3 },
		{ "fq0p75", FITQ2_TERNARY, 16, 32, 12, 0, 1, 0, 6, 2, 2 },
		{ "fq1", FITQ2_NIBBLES, 8, 32, 8, 0, 1, 0, 8, 15, 15 },
		{ "fq1p25", FITQ2_Q2, 8, 32, 10, 0, 1, 0, 10, 30, 30 },
		{ "fq1p5", FITQ2_Q2, 8, 32, 12, 0, 1, 0, 12, 30, 30 },
		{ "fq1p75", FITQ2_Q2, 4, 32, 7, 0, 1, 0, 14, 30, 30 },
		{ "fq2", FITQ2_Q3, 4, 32, 8, 0, 1, 0, 16, 45, 45 },
		{ "fq2p5", FITQ2_Q3, 4, 32, 10, 0, 1, 0, 20, 45, 45 },
		{ "fq3", FITQ2_Q2, 4, 32, 8, 1, 1, 8, 24, 38, 38 },
		{ "fq3p5", FITQ2_Q2, 4, 24, 6, 2, 1, 4, 28, 42, 42 },
		{ "fq4", FITQ2_Q3, 4, 32, 8, 2, 1, 4, 32, 57, 57 },
		{ "fq4p5", FITQ2_Q3, 4, 32, 10, 2, 1, 4, 36, 57, 57 },
		{ "fq5", FITQ2_Q3, 4, 32, 8, 3, 4, 7, 40, 229, 229 },
		{ "fq5p5", FITQ2_Q3, 4, 24, 6, 4, 3, 4, 44, 195, 195 },
		{ "fq6", FITQ2_Q4, 4, 32, 8, 4, 3, 4, 48, 240, 240 },
	};

#endif
