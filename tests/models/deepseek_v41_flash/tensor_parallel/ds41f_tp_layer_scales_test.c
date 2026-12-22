/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tp_layer_scales_test.c: which FITQ layers hold one suh, read at the plan (ds41f_tp_layer_scales.h), from two
 * copies of weights whose bytes are all one value, so that every layer's are one. The read decides a layout alone, so
 * a copy that does not read never ends a start: with copy 0 answering an input/output error on every read the layers
 * are those of two good copies; a suh neither copy reads leaves its layer alone not shared; no copy reading, no
 * layer; the status is STATUS_OK in each. A copy 0 with a hole, zeros where every suh read of the first layer stands,
 * leaves that layer alone not shared: the load takes it from copy 1, whose suh are others. The hybrid map's original
 * layers are never shared.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/storage/storage_seam.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_layer_scales.h"

#define SCALES_COPIES 2u
#define SCALES_BLOCK_BYTES 4096u
#define SCALES_MOST_PACKS 8u
#define SCALES_BYTE 0x3c /* every byte of a sound copy */
#define SCALES_LAYER_READS 8u /* a layer's: four experts, gate and up */

/* which reads fail */
enum broken_reads {
	READS_NONE,
	READS_OF_COPY_0,
	READS_OF_FIRST_SUH, /* the first range asked for, from both copies */
	READS_ALL,
	ZEROS_OF_FIRST_LAYER /* copy 0's */
};
static enum broken_reads broken;
static uint64_t first_begin; /* the first range's */
static bool first_known;
static uint64_t
	layer_begins[SCALES_LAYER_READS]; /* the first pack's first layer's */
static uint32_t layer_reads;
static uint32_t failures;
/* the cases' packs, all open to the end: a pack's layers are read once, known by its address */
static struct pack_record *packs[SCALES_MOST_PACKS];
static uint32_t pack_count;

MUST_CHECK static result_status
scales_describe(const struct storage_reader *opened,
		struct storage_description *description_out)
{
	(void)opened;
	*description_out =
		(struct storage_description){ .byte_count = UINT64_MAX,
					      .copy_count = SCALES_COPIES,
					      .block_alignment_bytes =
						      SCALES_BLOCK_BYTES };
	return STATUS_OK;
}

MUST_CHECK static result_status
scales_read(const struct storage_reader *opened, uint32_t copy_index,
	    uint64_t byte_offset, void *destination, uint64_t byte_count)
{
	(void)opened;
	if (!first_known)
		first_begin = byte_offset;
	first_known = true;
	if (copy_index >= SCALES_COPIES)
		return STATUS_INVALID_ARGUMENT;
	if (broken == READS_ALL ||
	    (broken == READS_OF_COPY_0 && copy_index == 0) ||
	    (broken == READS_OF_FIRST_SUH && byte_offset == first_begin))
		return STATUS_INPUT_OUTPUT_ERROR;
	if (layer_reads < SCALES_LAYER_READS)
		layer_begins[layer_reads++] = byte_offset;
	bool hole = false;
	for (uint32_t read = 0; read < layer_reads; read++)
		hole = hole ||
		       (broken == ZEROS_OF_FIRST_LAYER && copy_index == 0 &&
			layer_begins[read] == byte_offset);
	memset(destination, hole ? 0 : SCALES_BYTE, (size_t)byte_count);
	return STATUS_OK;
}

static const struct storage_operations_record scales_storage = {
	.name = "one byte in two copies",
	.reader_describe = scales_describe,
	.reader_read = scales_read
};

/* The shared layers of a pack of its own; 0 where the call or the pack fails */
static uint64_t shared_layers(enum ds41f_test_mixed_defect map,
			      enum broken_reads reads, const char *what)
{
	static uint32_t opened; /* read by none */
	struct pack_record **const pack = &packs[pack_count++];
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_MIXED,
		.value = (uint16_t)map
	};
	const struct ds41f_tp_layer_scales *scales = NULL;
	broken = reads;
	first_known = false;
	const result_status status =
		ds41f_test_model_v41_pack_open(change, pack) != STATUS_OK ?
			STATUS_INVALID_ARGUMENT :
			ds41f_tp_layer_scales_of(*pack, &scales_storage,
						 (void *)&opened, &scales);
	if (status != STATUS_OK || scales == NULL) {
		(void)printf("FAILED: layer scales, %s: status %d\n", what,
			     (int)status);
		failures++;
		return 0;
	}
	return scales->layers;
}

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: layer scales: %s\n", what);
		failures++;
	}
}

int main(void)
{
	const uint64_t good = shared_layers(DS41F_TEST_MIXED_ONE_PAIR,
					    READS_NONE, "two good copies"),
		       hybrid = shared_layers(DS41F_TEST_MIXED_HYBRID,
					      READS_NONE, "the hybrid map");
	expect(good != 0 && hybrid != 0 && (hybrid & ~good) == 0 &&
		       hybrid != good,
	       "every FITQ layer is shared, the hybrid's original ones not");
	expect(shared_layers(DS41F_TEST_MIXED_ONE_PAIR, READS_OF_COPY_0,
			     "copy 0 unreadable") == good,
	       "copy 1 serves what copy 0 does not read");
	expect(shared_layers(DS41F_TEST_MIXED_ONE_PAIR, READS_OF_FIRST_SUH,
			     "one suh unreadable") == (good & (good - 1u)),
	       "a suh no copy reads leaves its layer alone not shared");
	expect(shared_layers(DS41F_TEST_MIXED_ONE_PAIR, ZEROS_OF_FIRST_LAYER,
			     "a hole in copy 0") == (good & (good - 1u)),
	       "a layer of zeros alone is not shared");
	expect(shared_layers(DS41F_TEST_MIXED_ONE_PAIR, READS_ALL,
			     "no copy readable") == 0,
	       "no layer is shared where no copy reads");
	while (pack_count != 0)
		pack_close(packs[--pack_count]);
	(void)printf("ds41f_tp_layer_scales_test %s\n",
		     failures == 0 ? "passed" : "FAILED");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
