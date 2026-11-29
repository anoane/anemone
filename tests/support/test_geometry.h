/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_geometry.h: the numbers of the model the engine's tests stand for, and the widths of the shapes they run, so
 * that a generic test reads no model's header. Test support: no part of the engine.
 *
 * Contract:
 *   - TEST_MODEL_<name> is the number <name> of the build's model today (its geometry header's <prefix>_<name>), the
 *     same value spelled alike, so that every case keeps its bytes; the model's own test holds each one equal to its
 *     model's.
 *   - TEST_<shape>_WIDTH is the width of a matrix a test runs: the hidden width, and the draft projection's input of
 *     three hidden rows.
 */
#ifndef TEST_GEOMETRY_H
#define TEST_GEOMETRY_H

#include "common/record_layout.h"

#define TEST_MODEL_DRAFT_BLOCK 5u /* the draft's proposals a round */
#define TEST_MODEL_WINDOW 128u /* the rows a window reads, its own among them */
#define TEST_MODEL_RING_SLOTS 4096u /* the window ring's slots */
#define TEST_MODEL_POOLED_RATIO 2u /* the positions a pool entry holds */
#define TEST_MODEL_CONTEXT_WITHOUT_CANDIDATES \
	16384u /* below it the candidate stage keeps every block */
#define TEST_MODEL_VOCABULARY_VALUE 129280u
#define TEST_MODEL_EXPERTS_PER_ROW 6u
#define TEST_MODEL_ENGRAM_ROWS_PER_TOKEN 24u /* a token's rows of a table */
#define TEST_MODEL_ENGRAM_LAYERS \
	0x4002ull /* bit l for layer l: the tables of layers 1 and 14 */
#define TEST_MODEL_STATE_ROW_BYTES 1024u /* a window row; a pool entry */
#define TEST_MODEL_STREAMS_ROW_BYTES 40960u /* a row of the four streams */
#define TEST_MODEL_SITE_ROW_BYTES 16u /* a row's pre (or post) weights */
#define TEST_HIDDEN_WIDTH 5120u
#define TEST_DRAFT_FEATURES_WIDTH 15360u /* three hidden rows */

/* the ring holds a window, and a position's slot is its remainder by the slots, a power of two */
RECORD_HOLDS(TEST_MODEL_RING_SLOTS >= TEST_MODEL_WINDOW &&
	     (TEST_MODEL_RING_SLOTS & (TEST_MODEL_RING_SLOTS - 1u)) == 0);

#endif
