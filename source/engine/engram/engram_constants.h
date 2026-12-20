/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * engram_constants.h: the constants of the n-gram hashing (engram.h), from a model's settings and its vocabulary.
 *
 * Contract:
 *   - A converted pack carries them, computed by the model's own reference code (tools/convert/engram_tables.py). A
 *     checkpoint served without a pack has none: this file computes the same numbers, and an engine test holds them
 *     against a converted pack's.
 *   - The token map. A token's text is its bytes read as UTF-8. One that is not UTF-8, or holds U+FFFD, stands for
 *     itself: its key is its bytes as the byte-level alphabet writes them. Any other's key is its text folded:
 *     compatibility decomposition, no accents, lower case, every run of spaces, tabs and line ends one space, no
 *     white space at its ends (a text that is one space stays), and its own text when nothing is left. Equal keys
 *     share an id, given in the order of the first token that has each. vocabulary_size of the settings is the
 *     count this must give: every multiplier derives from it.
 *   - A table's multipliers are the first draws of numpy's default generator seeded with MULTIPLIER_SEED times its
 *     layer, below half of what keeps an id's product inside signed 64 bits, doubled plus one. Its primes are the
 *     smallest above first_prime_floor not yet given, for each n-gram size from there again, for each head on.
 *   - STATUS_CORRUPT_PACK when the vocabulary gives another count than compressed_size or a range of rows ends behind
 *     its table; STATUS_INVALID_ARGUMENT for counts beyond engram.h's limits.
 */
#ifndef ENGRAM_CONSTANTS_H
#define ENGRAM_CONSTANTS_H

#include <stdint.h>

#include "common/status.h"
#include "engine/engram/engram.h"

#define ENGRAM_CONSTANT_TENSORS \
	6u /* engram.table_units, the seventh, is the pack's */

struct engram_settings {
	uint32_t table_count, lookback, head_count;
	uint32_t pad_token;
	uint32_t compressed_size;
	uint64_t smallest_range; /* a prime is at least this */
	uint32_t layers[ENGRAM_MAXIMUM_TABLES];
	uint64_t row_counts[ENGRAM_MAXIMUM_TABLES];
};
/* Token t is the bytes from byte_ends[t - 1] (0 for t = 0) to byte_ends[t]. */
struct engram_vocabulary {
	const uint32_t *byte_ends;
	const unsigned char *bytes;
	uint32_t token_count;
};
/* A tensor of a converted pack's last unit: its name, its type and shape, and where its values lie. */
struct engram_constant {
	const char *name;
	const void *values;
	uint64_t byte_count;
	uint32_t element_type; /* enum pack_element_type */
	uint32_t dimension_count;
	uint32_t dimensions[PACK_MAXIMUM_DIMENSIONS];
};
struct engram_constants {
	struct engram_constant tensors[ENGRAM_CONSTANT_TENSORS];
	int32_t *token_map;
	int32_t pad_id;
	int64_t multipliers[ENGRAM_MAXIMUM_TABLES * ENGRAM_MAXIMUM_LOOKBACK];
	int64_t primes[ENGRAM_MAXIMUM_TABLES * ENGRAM_MAXIMUM_ROWS_PER_TOKEN];
	int64_t offsets[ENGRAM_MAXIMUM_TABLES * ENGRAM_MAXIMUM_ROWS_PER_TOKEN];
	int64_t row_counts[ENGRAM_MAXIMUM_TABLES];
};

/* First user: the command line's snapshot source. constants_out is the caller's and its tensors point into it: it
 * stays where it is until engram_constants_free, which accepts an all-zero record. */
MUST_CHECK result_status
engram_constants_make(const struct engram_settings *settings,
		      const struct engram_vocabulary *vocabulary,
		      struct engram_constants *constants_out);
void engram_constants_free(struct engram_constants *constants);

#endif
