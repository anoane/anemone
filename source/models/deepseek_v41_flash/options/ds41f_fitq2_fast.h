/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_fitq2_fast.h: --fitq2_fast, a sum of bits, in one table. Every bit gives a FITQ 2.0 layer's calls faster
 * launches with the same bits as the plain ones (0), so a bit moves the time alone. The option's most and default, the
 * command's usage and the catalog's row (tools/cli/generate_help.py refuses one that lacks a bit's words) follow the
 * table. 16 is no bit of it: a sum with it is refused. The matrices of --fitq2_dense run their fast launches with any
 * bit.
 */
#ifndef DS41F_FITQ2_FAST_H
#define DS41F_FITQ2_FAST_H

#include "common/record_layout.h"

#define DS41F_FITQ2_FAST_STEP 1
#define DS41F_FITQ2_FAST_CHUNK 2
#define DS41F_FITQ2_FAST_BESIDE 4
#define DS41F_FITQ2_FAST_WIDE_STEP 8
#define DS41F_FITQ2_FAST_OWN_STEPS 32
#define DS41F_FITQ2_FAST_JOB_TILES 64
#define DS41F_FITQ2_FAST_SHORT_TILES 128

/* BIT(the bit, the split it acts on and the bit it does nothing without, 1 for a default, what it does) */
#define DS41F_FITQ2_FAST_BITS(BIT)                                                                    \
	BIT(DS41F_FITQ2_FAST_STEP, "either", 1,                                                       \
	    "a step's experts by their fast launches")                                                \
	BIT(DS41F_FITQ2_FAST_CHUNK, "either", 1, "a prompt chunk's")                                  \
	BIT(DS41F_FITQ2_FAST_BESIDE, "pp5_fitq2", 1,                                                  \
	    "a step's shared expert beside the routed ones")                                          \
	BIT(DS41F_FITQ2_FAST_WIDE_STEP, "tp4_fitq2, with 2", 1,                                       \
	    "steps of 9 rows and more by launches of their own")                                      \
	BIT(DS41F_FITQ2_FAST_OWN_STEPS, "either, with 1", 1,                                          \
	    "steps of 8 rows by the kernels of exactly their codes or of those from five bits on")    \
	BIT(DS41F_FITQ2_FAST_JOB_TILES, "pp5_fitq2's PRO, with 1", 1,                                 \
	    "a matrix read once for all of a step's rows (not on the 2.60-bit map: original layers)") \
	BIT(DS41F_FITQ2_FAST_SHORT_TILES, "either, with 2", 0,                                        \
	    "short runs for prompt tiles on class 80")

#define DS41F_FITQ2_FAST_OR(bit, where, is_default, words) | (bit)
#define DS41F_FITQ2_FAST_OR_DEFAULT(bit, where, is_default, words) \
	| ((is_default) != 0 ? (bit) : 0)
#define DS41F_FITQ2_FAST_ALL (0 DS41F_FITQ2_FAST_BITS(DS41F_FITQ2_FAST_OR))
#define DS41F_FITQ2_FAST_DEFAULT \
	(0 DS41F_FITQ2_FAST_BITS(DS41F_FITQ2_FAST_OR_DEFAULT))
/* every bit is in the table once: two of them would cancel out */
#define DS41F_FITQ2_FAST_XOR(bit, where, is_default, words) ^(bit)
RECORD_HOLDS(DS41F_FITQ2_FAST_ALL ==
	     (0 DS41F_FITQ2_FAST_BITS(DS41F_FITQ2_FAST_XOR)));

/* The sets that the program tests hold to one another: the plain launches, the default, all bits and the default
 * without one or another path */
#define DS41F_FITQ2_FAST_TESTED_SETS                     \
	{ 0u, (uint32_t)DS41F_FITQ2_FAST_DEFAULT,        \
	  (uint32_t)DS41F_FITQ2_FAST_ALL,                \
	  (uint32_t)DS41F_FITQ2_FAST_DEFAULT &           \
		  ~(uint32_t)DS41F_FITQ2_FAST_WIDE_STEP, \
	  (uint32_t)DS41F_FITQ2_FAST_DEFAULT &           \
		  ~(uint32_t)DS41F_FITQ2_FAST_JOB_TILES }

#endif
