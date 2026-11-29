/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * linear_slice_table.c: the measured slice table's rows.
 */
#include "linear_slice_table.h"

#include "engine/backend/backend_seam.h"
#include "linear.h"

#define SM_80 \
	ARITHMETIC_CLASS_SM_80 /* short names for the table, undefined behind it */
#define SM_120 ARITHMETIC_CLASS_SM_120
#define SM_120_NATIVE ARITHMETIC_CLASS_SM_120_NATIVE
#define EXPERT_GATE_UP LINEAR_FAMILY_EXPERT_GATE_UP
#define EXPERT_DOWN LINEAR_FAMILY_EXPERT_DOWN
#define TRUNK LINEAR_FAMILY_TRUNK_QUANTIZED
#define TRUNK_BFLOAT16 LINEAR_FAMILY_TRUNK_BFLOAT16
#define GROUPS LINEAR_WIDE_GROUP_BLOCKS
#define TILES LINEAR_WIDE_TILE_BLOCKS
#define INTERLEAVED_CHUNKS LINEAR_INTERLEAVED_CHUNK_BLOCKS
#define INTERLEAVED_TILES LINEAR_INTERLEAVED_TILE_BLOCKS
const struct linear_slice_default linear_slice_defaults[] = {
	{ EXPERT_GATE_UP, 2304, 5120, SM_80, { 1, 1 }, 0, GROUPS },
	{ EXPERT_GATE_UP, 2304, 5120, SM_120, { 2, 2 }, 0, GROUPS },
	{ EXPERT_DOWN, 5120, 2304, SM_80, { 1, 1 }, 0, GROUPS },
	{ EXPERT_DOWN, 5120, 2304, SM_120, { 4, 4 }, 0, GROUPS },
	{ TRUNK,
	  1280,
	  5120,
	  SM_80,
	  { 16, 16 },
	  1,
	  INTERLEAVED_CHUNKS }, /* 1,280 x 5,120 */
	{ TRUNK,
	  512,
	  5120,
	  SM_80,
	  { 16, 16 },
	  1,
	  INTERLEAVED_CHUNKS }, /* 512 x 5,120 */
	{ TRUNK,
	  32768,
	  1280,
	  SM_80,
	  { 1, 1 },
	  0,
	  INTERLEAVED_TILES }, /* 32,768 x 1,280 */
	{ TRUNK, 4096, 1280, SM_80, { 8, 8 }, 0, GROUPS }, /* 4,096 x 1,280 */
	{ TRUNK, 5120, 8192, SM_80, { 4, 4 }, 0, GROUPS }, /* 5,120 x 8,192 */
	{ TRUNK,
	  25600,
	  6144,
	  SM_80,
	  { 1, 1 },
	  0,
	  INTERLEAVED_CHUNKS }, /* 25,600 x 6,144 */
	{ TRUNK, 2304, 5120, SM_80, { 8, 8 }, 0, GROUPS }, /* 2,304 x 5,120 */
	{ TRUNK, 5120, 2304, SM_80, { 4, 4 }, 0, GROUPS }, /* 5,120 x 2,304 */
	{ TRUNK,
	  5120,
	  15360,
	  SM_80,
	  { 4, 4 },
	  1,
	  INTERLEAVED_CHUNKS }, /* 5,120 x 15,360 */
	{ TRUNK_BFLOAT16, 8192, 4096, SM_80, { 4, 4 }, 1, GROUPS }, /* 8,192 x 4,096 */
	{ TRUNK, 1280, 5120, SM_120, { 16, 16 }, 4, GROUPS },
	{ TRUNK, 512, 5120, SM_120, { 16, 16 }, 4, GROUPS },
	{ TRUNK, 32768, 1280, SM_120, { 4, 4 }, 0, GROUPS },
	{ TRUNK, 4096, 1280, SM_120, { 4, 4 }, 0, GROUPS },
	{ TRUNK, 5120, 8192, SM_120, { 16, 16 }, 0, GROUPS },
	{ TRUNK, 25600, 6144, SM_120, { 4, 4 }, 0, GROUPS },
	{ TRUNK, 2304, 5120, SM_120, { 16, 16 }, 0, GROUPS },
	{ TRUNK, 5120, 2304, SM_120, { 4, 4 }, 0, GROUPS },
	{ TRUNK_BFLOAT16, 8192, 4096, SM_120, { 8, 8 }, 1, GROUPS },
	/* class 120 native, the PRO in its own forms (the default), from the native sweep of 25 October 2026, 21:00
     * (tmp_trunk/native_sweep.sh, every check passed), us at 1 / 8 rows: experts 79.7 / 562.8 (8 x 4), wq_a+wkv
     * 10.7 / 10.5, wq_b 31.2 / 31.2, wo_b 31.2 / 31.1, shared expert 29.0 / 29.8 (16 x 4), wo_a 24.0 / 24.0,
     * indexer 8.6 / 8.4, engram.wkv 101.3 / 103.1; a layer's linears about 207 us at a row against 453 emulated */
	{ EXPERT_GATE_UP, 2304, 5120, SM_120_NATIVE, { 8, 8 }, 0, GROUPS },
	{ EXPERT_DOWN, 5120, 2304, SM_120_NATIVE, { 4, 4 }, 0, GROUPS },
	{ TRUNK, 1280, 5120, SM_120_NATIVE, { 16, 16 }, 0, GROUPS },
	{ TRUNK, 512, 5120, SM_120_NATIVE, { 16, 16 }, 0, GROUPS },
	{ TRUNK, 32768, 1280, SM_120_NATIVE, { 2, 2 }, 0, GROUPS },
	{ TRUNK, 4096, 1280, SM_120_NATIVE, { 8, 8 }, 0, GROUPS },
	{ TRUNK, 5120, 8192, SM_120_NATIVE, { 8, 8 }, 0, GROUPS },
	{ TRUNK, 25600, 6144, SM_120_NATIVE, { 16, 16 }, 0, GROUPS },
	{ TRUNK, 2304, 5120, SM_120_NATIVE, { 16, 16 }, 0, GROUPS },
	{ TRUNK, 5120, 2304, SM_120_NATIVE, { 4, 4 }, 0, GROUPS },
	{ TRUNK,
	  5120,
	  15360,
	  SM_120_NATIVE,
	  { 16, 16 },
	  0,
	  GROUPS }, /* 5,120 x 15,360 */
	{ TRUNK_BFLOAT16, 8192, 4096, SM_120_NATIVE, { 8, 8 }, 0, TILES },
};
#undef SM_80
#undef SM_120
#undef SM_120_NATIVE
#undef EXPERT_GATE_UP
#undef EXPERT_DOWN
#undef TRUNK
#undef TRUNK_BFLOAT16
#undef GROUPS
#undef TILES
#undef INTERLEAVED_CHUNKS
#undef INTERLEAVED_TILES
