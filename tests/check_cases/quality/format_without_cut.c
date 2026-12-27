/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A weight format added to the table without a cut of its own in tp_weights.c: a shard of it is refused by prepare and
 * by extract, and nothing is written. The table is the build's, with one made-up entry at a code it does not carry; its
 * storage is FP8's, whose lane groups the copy would otherwise cut. */
#define weight_format_operations_of carried_operations_of
#include "../../../source/engine/formats/weights/weight_format.c"
#undef weight_format_operations_of
const struct weight_format_operations *
weight_format_operations_of(enum weight_format_code format);

#include <stdio.h>
#include <string.h>

#include "engine/formats/weights/tp_weights.h"

#define TEST_OUTPUTS 64u
#define TEST_INPUTS 64u
#define TEST_BITS 8u
#define TEST_BYTES 8192u /* above the 64 x 64 codes and their scales */
#define TEST_POISON 0xA5

static const struct weight_format_operations made_up = {
	.name = "made_up",
	.codebook = EXL3_CODEBOOKS,
	.output_cut = E4M3_OUTPUTS_PER_SCALE,
	.input_cut = INPUTS_PER_SCALE,
	.stored_byte_count = e4m3_scaled_stored_byte_count
};

const struct weight_format_operations *
weight_format_operations_of(enum weight_format_code format)
{
	return format == WEIGHT_FORMAT_FLOAT16 ? &made_up :
						 carried_operations_of(format);
}

static unsigned failures;

static void expect(bool passed, const char *message)
{
	if (!passed) {
		failures++;
		(void)fprintf(stderr, "FAILED: %s\n", message);
	}
}

int main(void)
{
	static uint8_t source[TEST_BYTES], destination[TEST_BYTES],
		poison[TEST_BYTES];
	struct tensor_shard_description description = {
		.format = WEIGHT_FORMAT_E4M3_SCALED,
		.source_shape = { .output_size = TEST_OUTPUTS,
				  .input_size = TEST_INPUTS,
				  .bits_per_weight = TEST_BITS },
		.output_count = TEST_OUTPUTS / 2u,
		.input_count = TEST_INPUTS
	};
	struct tensor_shard_plan carried, refused;
	memset(destination, TEST_POISON, sizeof(destination));
	memset(poison, TEST_POISON, sizeof(poison));
	expect(tensor_shard_prepare(&description, &carried) == STATUS_OK &&
		       carried.source_byte_count <= TEST_BYTES,
	       "the same rectangle of the format whose storage this is");
	description.format = WEIGHT_FORMAT_FLOAT16;
	memset(&refused, TEST_POISON, sizeof(refused));
	expect(tensor_shard_prepare(&description, &refused) ==
			       STATUS_UNSUPPORTED &&
		       memcmp(&refused, poison, sizeof(refused)) == 0,
	       "a format without a cut has no plan");
	carried.description.format = WEIGHT_FORMAT_FLOAT16;
	expect(tensor_shard_extract(&carried, source, carried.source_byte_count,
				    destination, sizeof(destination)) ==
			       STATUS_UNSUPPORTED &&
		       memcmp(destination, poison, sizeof(destination)) == 0,
	       "a plan changed to a format without a cut copies nothing");
	return failures == 0 ? 0 : 1;
}
