/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* engram_constants.h on a small vocabulary and two tables. The expected numbers are not the engine's: the ids come
 * from the fold written with Python's unicodedata, the multipliers from numpy's default_rng, the primes by hand. The
 * constants of a real model are compared with its converted pack's by tools/measure/snapshot_identity.c. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "engine/engram/engram_constants.h"

#define TABLES 2u
#define LOOKBACK 3u
#define HEADS 2u
#define ROWS ((LOOKBACK - 1u) * HEADS)
#define IDS 9u
#define PAD_TOKEN 13u
#define SMALLEST_RANGE 100u
#define FIRST_LAYER 1u
#define SECOND_LAYER 14u
#define FIRST_ROWS \
	420u /* the sum of the table's primes: its last range ends at its end */
#define SECOND_ROWS 508u
#define TEXT_BYTES 256u
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

static int failures;

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", message);
		failures++;
	}
}

static const char *const tokens[] = {
	"Hello",
	" hello",
	"\xC3\x89t\xC3\xA9", /* an accent on a capital and on a small letter */
	"ETE",
	" ",
	"  ",
	"a\t\n b",
	"A B",
	"\xFF", /* not UTF-8: its key is the letter of its byte */
	"\xC3\xBF", /* that letter, folded to y */
	"\xEF\xAC\x81n", /* the ligature fi */
	"fin",
	"\xCC\x81", /* an accent alone: nothing is left, its own text */
	"<pad>"
};
static const int32_t ids[COUNT_OF(tokens)] = { 0, 0, 1, 1, 2, 2, 3,
					       3, 4, 5, 6, 6, 7, 8 };
static const int64_t multipliers[TABLES * LOOKBACK] = {
	843736406823848137, 53288111315402585,	395923983274329303,
	745577134419431893, 567145429724040923, 340450904112452751
};
static const int64_t primes[TABLES * ROWS] = { 101, 103, 107, 109,
					       113, 127, 131, 137 };
static const int64_t offsets[TABLES * ROWS] = { 0, 101, 204, 311,
						0, 113, 240, 371 };
static const int64_t row_counts[TABLES] = { FIRST_ROWS, SECOND_ROWS };

static bool tensor_is(const struct engram_constant *tensor, const char *name,
		      const void *values, size_t byte_count)
{
	return strcmp(tensor->name, name) == 0 &&
	       tensor->byte_count == byte_count &&
	       memcmp(tensor->values, values, byte_count) == 0;
}

int main(void)
{
	static unsigned char text[TEXT_BYTES];
	static uint32_t ends[COUNT_OF(tokens)];
	uint32_t byte_count = 0;
	for (uint32_t token = 0; token < COUNT_OF(tokens); token++) {
		const uint32_t length = (uint32_t)strlen(tokens[token]);
		memcpy(text + byte_count, tokens[token], length);
		ends[token] = byte_count += length;
	}
	const struct engram_vocabulary vocabulary = { .byte_ends = ends,
						      .bytes = text,
						      .token_count = COUNT_OF(
							      tokens) };
	const struct engram_settings settings = {
		.table_count = TABLES,
		.lookback = LOOKBACK,
		.head_count = HEADS,
		.pad_token = PAD_TOKEN,
		.compressed_size = IDS,
		.smallest_range = SMALLEST_RANGE,
		.layers = { FIRST_LAYER, SECOND_LAYER },
		.row_counts = { FIRST_ROWS, SECOND_ROWS }
	};
	struct engram_constants constants = { 0 };
	const struct engram_constant *const tensor = constants.tensors;
	expect(engram_constants_make(&settings, &vocabulary, &constants) ==
		       STATUS_OK,
	       "the constants");
	expect(constants.token_map != NULL &&
		       tensor_is(&tensor[0], "engram.token_map", ids,
				 sizeof(ids)),
	       "equal keys share an id, in the order of the first token");
	expect(constants.pad_id == (int32_t)(IDS - 1u),
	       "the padding's id is its token's");
	bool is_found = constants.token_map != NULL;
	for (uint32_t index = 0; is_found && index < ENGRAM_CONSTANT_TENSORS;
	     index++) {
		const struct engram_constant *const one = &tensor[index];
		is_found = strcmp(one->name, "engram.token_map") == 0 ||
			   strcmp(one->name, "engram.pad_id") == 0 ||
			   tensor_is(one, "engram.multipliers", multipliers,
				     sizeof(multipliers)) ||
			   tensor_is(one, "engram.primes", primes,
				     sizeof(primes)) ||
			   tensor_is(one, "engram.offsets", offsets,
				     sizeof(offsets)) ||
			   tensor_is(one, "engram.row_counts", row_counts,
				     sizeof(row_counts));
	}
	expect(is_found, "multipliers, primes, offsets and rows");
	engram_constants_free(&constants);
	struct engram_settings refused = settings;
	refused.compressed_size = IDS + 1u;
	expect(engram_constants_make(&refused, &vocabulary, &constants) ==
		       STATUS_CORRUPT_PACK,
	       "a vocabulary of another size is refused");
	refused = settings;
	refused.row_counts[1] = SECOND_ROWS - 1u;
	expect(engram_constants_make(&refused, &vocabulary, &constants) ==
		       STATUS_CORRUPT_PACK,
	       "a range that ends behind its table is refused");
	refused = settings;
	refused.pad_token = COUNT_OF(tokens);
	expect(engram_constants_make(&refused, &vocabulary, &constants) ==
		       STATUS_INVALID_ARGUMENT,
	       "a padding token the vocabulary has not is refused");
#if CHECKING_HOOKS_ENABLED
	expect(fault_arm("engram_constants_memory", 1) &&
		       engram_constants_make(&settings, &vocabulary,
					     &constants) ==
			       STATUS_OUT_OF_MEMORY &&
		       fault_disarm() == 1,
	       "no memory for the map is reported");
#endif
	engram_constants_free(&constants);
	(void)printf("engram_constants_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
