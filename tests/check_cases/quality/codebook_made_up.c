/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A codebook added as exl3_codebooks.h says, by a row alone: its matrices' order on a card is its row's, and its layers'
 * entries are admitted over that order and over no other; a rank's two slice widths part a layer whose trellises are
 * repacked; and a prompt's INT8 operands are chosen and admitted by the row's planes. The table is the build's, with a
 * made-up row in one codebook's place: lane orders and the suh last, as FITQ's, and both slice widths in a call, as the
 * others'. No kernel of it is looked for: the backend knows every name. */
#define exl3_codebook_kernels_of carried_kernels_of
#include "../../../source/engine/library/exl3/exl3_codebooks.c"
#undef exl3_codebook_kernels_of
const struct exl3_codebook_kernels *exl3_codebook_kernels_of(uint32_t codebook);

#include <stdio.h>

#include "engine/library/exl3/exl3_tc_choices.h"

#define MADE_UP EXL3_CODEBOOK_A4NX
#define HIDDEN 5120u
#define SLICE 512u
#define ROUTES 8u
#define MOST_PAIRS 512u
#define EXPERTS 384u
#define ROUTE_EXPERTS 768u
#define CHUNK_ROWS 128u
#define ROTATION 1u
#define PLANES 3u /* enum exl3_prompt_planes */
#define WORDS 2u /* a trellis as stored, or repacked */
#define LIMIT 10.0f
#define ARENA_BYTES (UINT64_C(1) << 30)
#define REGION_BYTES (UINT64_C(1) << 26)

/* prompt_planes: each check's own */
static struct exl3_codebook_kernels made_up = { .part = "made_up_",
						.step_forms = FORM(F16) |
							      FORM(I8X2),
						.lane_orders = true,
						.slices_in_a_call = true,
						.suh_last = true };

const struct exl3_codebook_kernels *exl3_codebook_kernels_of(uint32_t codebook)
{
	return codebook == MADE_UP ? &made_up : carried_kernels_of(codebook);
}

static unsigned failures;

static void expect(bool passed, const char *message)
{
	if (!passed) {
		failures++;
		(void)fprintf(stderr, "FAILED: %s\n", message);
	}
}

MUST_CHECK static result_status
any_kernel(struct device_card *card, const char *module, const char *kernel,
	   uint32_t argument_bytes, uint32_t *kernel_out)
{
	(void)card;
	(void)module;
	(void)kernel;
	(void)argument_bytes;
	*kernel_out = 1u;
	return STATUS_OK;
}
static const struct backend_operations backend = { .kernel_prepare =
							   any_kernel };
static struct device_card *const card = (struct device_card *)(uintptr_t)1;
static const struct exl3_moe_geometry geometry = { .tc_module = "tc",
						   .tcp_module = "tcp",
						   .route_experts =
							   ROUTE_EXPERTS,
						   .most_rotation = ROTATION,
						   .hidden = HIDDEN,
						   .routes_per_row = ROUTES,
						   .most_pairs = MOST_PAIRS,
						   .experts = EXPERTS,
						   .wide_slice = SLICE,
						   .narrow_slice = SLICE };
enum { JOBS, HIDDEN_ROWS, OUTPUT, WORKSPACE, PICKS, TABLE };

MUST_CHECK static result_status step_prepare(struct exl3_tc_entries entries)
{
	const struct exl3_tc_record record = {
		.jobs_offset = REGION_BYTES * JOBS,
		.hidden_offset = REGION_BYTES * HIDDEN_ROWS,
		.output_offset = REGION_BYTES * OUTPUT,
		.workspace_offset = REGION_BYTES * WORKSPACE,
		.row_count = 1u,
		.job_capacity = ROUTES,
		.intermediate = SLICE,
		.bits_x2 = EXL3_BITS_X2_K3,
		.activation_limit = LIMIT
	};
	struct kernel_launch launches[EXL3_TC_LAUNCHES];
	return exl3_tc_prepare_entries(&record, entries, EXL3_TC_DEFAULT_FORMS,
				       &geometry, ARENA_BYTES, &backend, card,
				       launches);
}

/* A step of the made-up codebook's layer, its trellis repacked for the lane stream or not */
static void steps_check(void)
{
	for (uint32_t repacked = 0; repacked <= 1u; repacked++) {
		const struct exl3_tc_layer layer = {
			.codebook = MADE_UP,
			.order = exl3_card_order_of(MADE_UP, repacked != 0u)
		};
		const struct exl3_tc_choices choices = {
			.form = EXL3_TC_FORM_I8X2,
			.k_order = repacked != 0u ? EXL3_TC_LANE_STREAM :
						    EXL3_TC_LANE_TILES
		};
		struct exl3_tc_entries entries =
			exl3_tc_decode_entries(&layer, &choices);
		expect(layer.order.suh_last == 1u &&
			       layer.order.lane_stream == repacked,
		       "the order on a card is the row's");
		expect(entries.k_order == choices.k_order &&
			       step_prepare(entries) == STATUS_OK,
		       "a step over the order the load gives");
		entries.order.suh_last = 0u;
		expect(step_prepare(entries) == STATUS_INVALID_ARGUMENT,
		       "the suh where its kernels do not read it");
	}
}

/* One call takes both slice widths of this codebook, over the trellis as stored */
static void slices_check(void)
{
	const struct exl3_card_order stored =
					     exl3_card_order_of(MADE_UP, false),
				     repacked =
					     exl3_card_order_of(MADE_UP, true);
	expect(!exl3_tc_slices_part(MADE_UP, stored, ROTATION),
	       "both slice widths in a call over the trellis as stored");
	expect(exl3_tc_slices_part(MADE_UP, repacked, ROTATION),
	       "a call a slice width over the lane stream");
	expect(!exl3_tc_slices_part(MADE_UP, repacked, 0u),
	       "one slice width parts nothing");
}

MUST_CHECK static result_status chunk_prepare(struct exl3_tc_entries entries,
					      uint32_t rotation)
{
	const struct exl3_tcp_record record = {
		.picks_offset = REGION_BYTES * PICKS,
		.expert_offsets_offset = REGION_BYTES * TABLE,
		.hidden_offset = REGION_BYTES * HIDDEN_ROWS,
		.output_offset = REGION_BYTES * OUTPUT,
		.workspace_offset = REGION_BYTES * WORKSPACE,
		.row_count = CHUNK_ROWS,
		.intermediate = SLICE,
		.bits_x2 = EXL3_BITS_X2_K3,
		.activation_limit = LIMIT,
		.rotation = rotation,
		.shared_gate_up_rows = entries.shared_gate_up_rows != 0u ? 1u :
									   0u
	};
	struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
	uint32_t count = 0;
	return exl3_tcp_prepare_entries(&record, entries, EXL3_TCP_DEFAULT_FORM,
					&geometry, ARENA_BYTES, &backend, card,
					launches, &count);
}

/* A prompt chunk under each kind of planes, its trellis repacked or not: INT8 operands asked for are taken where the
 * planes go with the words, FP16 elsewhere; and INT8 by hand is refused elsewhere */
static void prompts_check(void)
{
	const struct exl3_tc_choices choices = {
		.shared_rows = EXL3_TC_SHARED_ROWS_SPREAD,
		.prefill_form = EXL3_TC_FORM_I8X2,
		.mul1_prefill_form = EXL3_TC_FORM_I8X2
	};
	for (uint32_t place = 0; place < PLANES * WORDS; place++) {
		const uint32_t repacked = place % WORDS;
		made_up.prompt_planes =
			(enum exl3_prompt_planes)(place / WORDS);
		const bool fits = made_up.prompt_planes ==
				  (repacked != 0u ? EXL3_PROMPT_STREAM_PLANES :
						    EXL3_PROMPT_STORED_PLANES);
		const struct exl3_tc_layer layer = {
			.codebook = MADE_UP,
			.shared_suh = true,
			.order = exl3_card_order_of(MADE_UP, repacked != 0u)
		};
		struct exl3_tc_entries entries =
			exl3_tc_prefill_entries(&layer, &choices);
		expect(entries.form == (fits ? EXL3_TC_FORM_I8X2 :
					       EXL3_TC_FORM_F16) &&
			       chunk_prepare(entries, 0u) == STATUS_OK,
		       "a chunk's operands by the row's planes");
		entries.form = EXL3_TC_FORM_I8X2;
		expect(chunk_prepare(entries, 0u) ==
			       (fits ? STATUS_OK : STATUS_INVALID_ARGUMENT),
		       "INT8 operands over words their planes do not go with");
		entries.form = EXL3_TC_FORM_F16;
		expect(chunk_prepare(entries, ROTATION) ==
			       (repacked != 0u ? STATUS_UNSUPPORTED :
						 STATUS_OK),
		       "both slice widths in a chunk's call over the lane stream");
	}
}

int main(void)
{
	steps_check();
	slices_check();
	prompts_check();
	return failures == 0 ? 0 : 1;
}
