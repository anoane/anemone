/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * expert_scales_test: the launches of kernel_expert_scales.cu and the codes of a packed matrix (expert_scales.h) on the
 * host. A record as expert_scales_records.h says gives the three launches, in their order and shapes, each with the
 * record; one that breaks a rule is refused with nothing written. Codes packed here word by word from
 * expert_scale_form.h come back from expert_scales_unpack for every base an entry can name, in each form.
 */
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/expert_scales.h"

#define MATRICES 3u
#define WEIGHT_BYTES 4096u
#define SCALE_WORDS 64u
#define SCALE_BYTES (SCALE_WORDS * sizeof(uint32_t))
#define FULL_BYTES (WEIGHT_BYTES + SCALE_BYTES)
#define PACKED_AT 65536u
#define RESULTS_AT 131072u
#define ARENA_BYTES 196608u
#define FIRST_KERNEL 5u
#define UNTOUCHED 0xA5
#define ENTRY_OFFSET 0x12340u
#define FORMS 2u
#define CODE_STEP 7u
#define NO_SUCH_FORM 3u
#define BASE_ALONE 4u

static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s\n", what);
		failures++;
	}
}

static const struct expert_scales_kernels kernels = {
	{ FIRST_KERNEL, FIRST_KERNEL + 1u, FIRST_KERNEL + 2u }
};
static const struct expert_scales_record sound = {
	.packed_offset = PACKED_AT,
	.result_offset = RESULTS_AT,
	.weight_bytes = WEIGHT_BYTES,
	.scale_words = SCALE_WORDS,
	.matrix_count = MATRICES,
	.form = EXPERT_SCALE_NIBBLES
};

static void refused(const struct expert_scales_record *record,
		    uint64_t arena_bytes,
		    const struct expert_scales_kernels *prepared,
		    const char *what)
{
	struct kernel_launch launches[EXPERT_SCALES_LAUNCHES], untouched;
	memset(launches, UNTOUCHED, sizeof(launches));
	memset(&untouched, UNTOUCHED, sizeof(untouched));
	bool is_untouched = expert_scales_prepare(record, arena_bytes, prepared,
						  launches) ==
			    STATUS_INVALID_ARGUMENT;
	for (uint32_t index = 0; index < EXPERT_SCALES_LAUNCHES; index++) {
		is_untouched = is_untouched &&
			       memcmp(&launches[index], &untouched,
				      sizeof(untouched)) == 0;
	}
	expect(is_untouched, what);
}

static void launches_run(void)
{
	struct kernel_launch launches[EXPERT_SCALES_LAUNCHES];
	expect(expert_scales_prepare(&sound, ARENA_BYTES, &kernels, launches) ==
		       STATUS_OK,
	       "a sound record is taken");
	for (uint32_t index = 0; index < EXPERT_SCALES_LAUNCHES; index++) {
		const bool is_measure = index == EXPERT_SCALES_MEASURE;
		expect(launches[index].kernel == FIRST_KERNEL + index &&
			       launches[index].grid[0] ==
				       (is_measure ? MATRICES :
						     EXPERT_SCALES_BLOCKS) &&
			       launches[index].grid[1] ==
				       (is_measure ? 1u : MATRICES) &&
			       launches[index].block[0] ==
				       EXPERT_SCALES_THREADS &&
			       launches[index].argument_byte_count ==
				       sizeof(sound) &&
			       memcmp(launches[index].argument, &sound,
				      sizeof(sound)) == 0,
		       "a launch: its kernel, shape and record");
	}
	struct expert_scales_record changed = sound;
	changed.form = EXPERT_SCALE_BYTES;
	refused(&changed, ARENA_BYTES, &kernels, "the pack's own form");
	changed.form = EXPERT_SCALE_NIBBLES + 1u;
	refused(&changed, ARENA_BYTES, &kernels, "no form");
	changed = sound;
	changed.matrix_count = 0;
	refused(&changed, ARENA_BYTES, &kernels, "no matrix");
	changed = sound;
	changed.scale_words++;
	refused(&changed, ARENA_BYTES, &kernels, "part of a load of codes");
	changed = sound;
	changed.weight_bytes++;
	refused(&changed, ARENA_BYTES, &kernels, "part of a piece of weights");
	changed = sound;
	changed.weight_bytes = 0;
	refused(&changed, ARENA_BYTES, &kernels, "no weights");
	changed = sound;
	changed.reserved_zero = 1;
	refused(&changed, ARENA_BYTES, &kernels, "a reserved field set");
	changed = sound;
	changed.packed_offset = FULL_BYTES;
	refused(&changed, ARENA_BYTES, &kernels, "packed over the full ones");
	changed = sound;
	changed.result_offset = PACKED_AT;
	refused(&changed, ARENA_BYTES, &kernels,
		"results over the packed ones");
	refused(&sound, RESULTS_AT + EXPERT_SCALES_RESULT_BYTES, &kernels,
		"an arena too short for the results");
	struct expert_scales_kernels missing = kernels;
	missing.of[EXPERT_SCALES_CHECK] = BACKEND_NO_KERNEL;
	refused(&sound, ARENA_BYTES, &missing, "a kernel not prepared");
	refused(NULL, ARENA_BYTES, &kernels, "no record");
}

static void codes_run(void)
{
	static const uint32_t spreads[FORMS] = { UINT8_MAX, 15u };
	unsigned char full[SCALE_BYTES], packed[SCALE_BYTES], read[SCALE_BYTES];
	for (uint32_t form = EXPERT_SCALE_BYTES; form < FORMS; form++) {
		const uint32_t groups = 1u << form, bits = CHAR_BIT >> form;
		for (uint32_t base = EXPERT_SCALE_BASE_SMALLEST;
		     base <= EXPERT_SCALE_BASE_LARGEST; base++) {
			const uint64_t entry =
				form == EXPERT_SCALE_BYTES ?
					ENTRY_OFFSET :
					EXPERT_SCALE_ENTRY(ENTRY_OFFSET, form,
							   base);
			memset(packed, 0, sizeof(packed));
			memset(read, UNTOUCHED, sizeof(read));
			for (uint32_t byte = 0; byte < SCALE_BYTES; byte++) {
				const uint32_t code =
					byte * CODE_STEP % (spreads[form] + 1u);
				const uint32_t word = byte / sizeof(uint32_t),
					       place = byte % sizeof(uint32_t);
				full[byte] =
					(unsigned char)(code +
							(form == 0 ? 0 : base));
				packed[(size_t)(word / groups) *
					       sizeof(uint32_t) +
				       place] |=
					(unsigned char)(code << word % groups *
									bits);
			}
			expert_scales_unpack(packed, SCALE_WORDS, entry, read);
			expect(memcmp(full, read, sizeof(full)) == 0,
			       "every code comes back");
			expect(EXPERT_SCALE_ENTRY_IS_NAMED(entry) &&
				       EXPERT_SCALE_MATRIX_OFFSET(entry) ==
					       ENTRY_OFFSET &&
				       EXPERT_SCALE_FORM_OF(entry) == form &&
				       (form == EXPERT_SCALE_BYTES ||
					EXPERT_SCALE_ENTRY_BASE(entry) == base),
			       "an entry names its matrix, form and base");
		}
	}
	expect(!EXPERT_SCALE_ENTRY_IS_NAMED(ENTRY_OFFSET + NO_SUCH_FORM) &&
		       !EXPERT_SCALE_ENTRY_IS_NAMED(ENTRY_OFFSET + BASE_ALONE),
	       "a form there is not, and a base without a form");
}

int main(void)
{
	launches_run();
	codes_run();
	(void)printf("expert_scales_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
