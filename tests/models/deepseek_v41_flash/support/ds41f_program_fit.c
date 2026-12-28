/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_program_fit.c: a program's launches against their cards and their records (ds41f_program_fit.h). */
#include "models/deepseek_v41_flash/support/ds41f_program_fit.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/engram/engram.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/fitq2/fitq2_launch_cover.h"
#include "engine/library/fitq2/fitq2_table_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_rows_records.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "support/host_memory_backend.h"
#include "support/kernel_limits.h"

bool ds41f_test_program_fits(const char *what,
			     const struct execution_program *program)
{
	for (uint32_t card = 0; card < program->card_count; card++) {
		const struct program_card_record *const own =
			&program->cards[card];
		if (!test_launches_fit(what, card, own->launches,
				       own->launch_count))
			return false;
		for (uint32_t at = 0; at < own->launch_count; at++) {
			struct test_host_memory_backend_kernel kernel;
			if (!test_host_memory_backend_kernel_of(
				    card, own->launches[at].kernel, &kernel) ||
			    test_fitq2_launch_covers(kernel.function_name,
						     &own->launches[at],
						     DS41F_HIDDEN))
				continue;
			(void)printf("%s: card %" PRIu32 ", launch %" PRIu32
				     "\n",
				     what, card, at);
			return false;
		}
	}
	return true;
}

static bool is_named(uint32_t card, const struct kernel_launch *launch,
		     const char *name)
{
	struct test_host_memory_backend_kernel kernel;
	return test_host_memory_backend_kernel_of(card, launch->kernel,
						  &kernel) &&
	       strcmp(kernel.function_name, name) == 0;
}

/* Whether the launch is the original's of a layer's values made by the table's kernel, from the same row of the card's
 * rows, which lie a row's bytes apart; the layer's bit into layers */
static bool is_table_of(uint32_t card, uint64_t rows_offset,
			const struct kernel_launch *launch,
			const struct kernel_launch *original, uint64_t *layers)
{
	struct ds41f_engram_values_arguments from;
	struct fitq2_table_record made;
	memcpy(&from, original->argument, sizeof(from));
	memcpy(&made, launch->argument, sizeof(made));
	for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
		if ((DS41F_ENGRAM_LAYERS >> layer & 1u) != 0 &&
		    made.unit == DS41F_TEST_FITQ2_TABLE_UNIT(layer))
			*layers |= 1ull << layer;
	return is_named(card, original, DS41F_KERNEL_ENGRAM_VALUES) &&
	       is_named(card, launch, "fitq2_table_values") &&
	       memcmp(launch->grid, original->grid, sizeof(launch->grid)) ==
		       0 &&
	       launch->branch == original->branch &&
	       (made.rows_offset - rows_offset) * ENGRAM_ROW_BYTES ==
		       (from.rows_offset - rows_offset) *
			       engram_row_bytes_of(EXL3_FITQ2_FQ6) &&
	       made.values_offset == from.values_offset &&
	       made.code == EXL3_FITQ2_FQ6 - EXL3_FITQ2_FQ0P5;
}

static bool same_or_table(const char *what, uint32_t card, uint32_t at,
			  const struct program_card_record *coded,
			  const struct program_card_record *program,
			  uint64_t *layers)
{
	const struct kernel_launch *const launch = &coded->launches[at],
					  *const original =
						  &program->launches[at];
	struct test_host_memory_backend_kernel kernel = { 0 }, other = { 0 };
	if (memcmp(launch, original, sizeof(*launch)) == 0 ||
	    is_table_of(card, coded->engram_rows_offset, launch, original,
			layers))
		return true;
	(void)test_host_memory_backend_kernel_of(card, launch->kernel, &kernel);
	(void)test_host_memory_backend_kernel_of(card, original->kernel,
						 &other);
	(void)printf("%s: card %" PRIu32 ", launch %" PRIu32
		     ": %s in place of %s\n",
		     what, card, at, kernel.function_name, other.function_name);
	return false;
}

bool ds41f_test_tables_alone_differ(const char *what,
				    const struct execution_program *original,
				    const struct execution_program *coded)
{
	uint64_t layers = 0;
	bool holds = original->card_count == coded->card_count &&
		     original->segment_count == coded->segment_count;
	for (uint32_t card = 0; holds && card < coded->card_count; card++) {
		const struct program_card_record
			*const own = &coded->cards[card],
			       *const other = &original->cards[card];
		holds = own->launch_count == other->launch_count &&
			own->engram_rows_offset == other->engram_rows_offset &&
			own->arena_byte_count == other->arena_byte_count &&
			own->engram_row_code == EXL3_FITQ2_FQ6 &&
			other->engram_row_code == 0;
		if (!holds)
			(void)printf("%s: card %" PRIu32
				     ": rows of code %" PRIu32 " and %" PRIu32
				     ", %" PRIu32 " and %" PRIu32 " launches\n",
				     what, card, own->engram_row_code,
				     other->engram_row_code, own->launch_count,
				     other->launch_count);
		for (uint32_t at = 0; holds && at < own->launch_count; at++)
			holds = same_or_table(what, card, at, own, other,
					      &layers);
	}
	if (holds && layers != DS41F_ENGRAM_LAYERS) {
		(void)printf("%s: tables of the layers %" PRIx64 "\n", what,
			     layers);
		return false;
	}
	return holds;
}
