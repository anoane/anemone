/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_tc_choices_test: the tensor-core MoE entries a layer's calls take (exl3_tc_choices.h) on the host, against
 * entries written out by hand: no choices; every choice at once on a layer of each codebook, so that each one's scope
 * shows; then FITQ's choices off one by one; the integer sums' values; and, on a backend that only counts kernels, the
 * product grid in a decode call's launches and the card orders a step, a prompt chunk and its statistics take.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_tc_choices.h"

#define ROTATION 1u
#define PRODUCT_BLOCKS 592u
#define HIDDEN 5120u
#define SLICE 512u
#define ROUTES 8u
#define MOST_PAIRS 512u
#define EXPERTS 384u
#define ROUTE_EXPERTS 768u
#define CHUNK_ROWS 128u
#define SUH_PLACES 3u /* the two, and a value that is none */
#define LIMIT 10.0f
#define ARENA_BYTES (UINT64_C(1) << 30)
#define REGION_BYTES (UINT64_C(1) << 26)
#define FIELDS (sizeof(struct exl3_tc_entries) / sizeof(uint32_t))

static uint32_t failures;

static void expect(bool holds, const char *what)
{
	if (!holds) {
		failures++;
		(void)fprintf(stderr, "FAILED: %s\n", what);
	}
}

/* the entries field by field: they hold no padding */
_Static_assert(sizeof(struct exl3_tc_entries) % sizeof(uint32_t) == 0,
	       "the entries are words");
static void expect_entries(struct exl3_tc_entries got,
			   struct exl3_tc_entries wanted, const char *what)
{
	uint32_t got_words[FIELDS], wanted_words[FIELDS];
	memcpy(got_words, &got, sizeof(got));
	memcpy(wanted_words, &wanted, sizeof(wanted));
	for (uint32_t field = 0; field < FIELDS; field++)
		if (got_words[field] != wanted_words[field]) {
			failures++;
			(void)fprintf(stderr,
				      "FAILED: %s: word %u is %u, not %u\n",
				      what, field, got_words[field],
				      wanted_words[field]);
		}
}

/* --placement=tp4_fitq's choices with a prefill form and a product grid, and A4NX's pointer steps */
static const struct exl3_tc_choices every_choice = {
	.form = EXL3_TC_FORM_I8X2,
	.product_blocks = PRODUCT_BLOCKS,
	.group_combine = true,
	.a4nx_pointer_steps = true,
	.k_order = EXL3_TC_LANE_STREAM,
	.two_blocks = true,
	.pointer_passes = true,
	.lean_items = true,
	.activate_ahead = true,
	.shared_rows = EXL3_TC_SHARED_ROWS_SPREAD,
	.integer_sums = 3u,
	.down_stash = true,
	.half_activation = true,
	.prefill_form = EXL3_TC_FORM_I8X2,
	.mul1_prefill_form = EXL3_TC_FORM_I8X2
};
static const struct exl3_tc_layer fitq_layer = {
	.codebook = EXL3_CODEBOOK_FITQ,
	.down_bits_x2 = EXL3_BITS_X2_K2_5,
	.input_rotation = EXL3_FITQ_WIDE_ROTATION,
	.shared_suh = true,
	.order = { .suh_last = 1u, .lane_stream = 1u }
};
/* the same with the trellis as stored: what a load without the lane stream leaves on the card */
static const struct exl3_tc_layer stored_layer = {
	.codebook = EXL3_CODEBOOK_FITQ,
	.down_bits_x2 = EXL3_BITS_X2_K2_5,
	.input_rotation = EXL3_FITQ_WIDE_ROTATION,
	.shared_suh = true,
	.order = { .suh_last = 1u }
};
/* every_choice on fitq_layer */
static const struct exl3_tc_entries fitq_decode = {
	.codebook = EXL3_CODEBOOK_FITQ,
	.form = EXL3_TC_FORM_I8X2,
	.down_bits_x2 = EXL3_BITS_X2_K2_5,
	.k_order = EXL3_TC_LANE_STREAM,
	.two_blocks = 1u,
	.shared_gate_up_rows = EXL3_TC_SHARED_ROWS_SPREAD,
	.pointer_passes = EXL3_TC_LEAN_P2_TABLE2,
	.activate_ahead = 1u,
	.input_rotation = EXL3_FITQ_WIDE_ROTATION,
	.product_blocks = PRODUCT_BLOCKS,
	.order = { .suh_last = 1u, .lane_stream = 1u }
};

static void codebooks_check(void)
{
	const struct exl3_tc_entries plain = {
		.codebook = EXL3_CODEBOOK_FITQ,
		.form = EXL3_TC_FORM_F16,
		.down_bits_x2 = EXL3_BITS_X2_K2_5,
		.input_rotation = EXL3_FITQ_WIDE_ROTATION,
		.order = { .suh_last = 1u }
	};
	const struct exl3_tc_choices none = { .group_combine = true };
	expect_entries(exl3_tc_decode_entries(&stored_layer, &none), plain,
		       "no choices, decode");
	expect_entries(exl3_tc_prefill_entries(&stored_layer, &none), plain,
		       "no choices, prefill");
	expect_entries(exl3_tc_decode_entries(&fitq_layer, &every_choice),
		       fitq_decode, "FITQ, decode");
	struct exl3_tc_entries prefill = plain;
	prefill.form = EXL3_TC_FORM_I8X2;
	prefill.k_order = EXL3_TC_LANE_STREAM;
	prefill.shared_gate_up_rows = EXL3_TC_SHARED_ROWS_SPREAD;
	prefill.order.lane_stream = 1u;
	expect_entries(exl3_tc_prefill_entries(&fitq_layer, &every_choice),
		       prefill, "FITQ, prefill");
	prefill.form = EXL3_TC_FORM_F16;
	prefill.shared_gate_up_rows = 0u;
	expect_entries(
		exl3_tc_prefill_entries(&fitq_layer, &none), prefill,
		"a repacked layer's prefill reads the lane stream whatever the decode takes");
	/* mul1: FP16 in the fragment order; the products' two blocks and pointer passes are another form's. Its prefill
	 * takes its own form, with rotation FP16 */
	struct exl3_tc_layer mul1 = { .codebook = EXL3_CODEBOOK_MUL1,
				      .shared_suh = true };
	struct exl3_tc_entries wanted = { .codebook = EXL3_CODEBOOK_MUL1,
					  .form = EXL3_TC_FORM_F16,
					  .two_blocks = 1u,
					  .pointer_passes = 1u,
					  .product_blocks = PRODUCT_BLOCKS };
	expect_entries(exl3_tc_decode_entries(&mul1, &every_choice), wanted,
		       "mul1, decode");
	prefill = (struct exl3_tc_entries){ .codebook = EXL3_CODEBOOK_MUL1,
					    .form = EXL3_TC_FORM_I8X2 };
	expect_entries(exl3_tc_prefill_entries(&mul1, &every_choice), prefill,
		       "mul1, prefill");
	prefill.form = EXL3_TC_FORM_F16;
	expect_entries(exl3_tc_prefill_entries(&mul1, &none), prefill,
		       "mul1, prefill by default");
	mul1.rotation = ROTATION;
	expect_entries(exl3_tc_prefill_entries(&mul1, &every_choice), prefill,
		       "mul1 with rotation, prefill");
	/* A4NX: the form, not FITQ's order; with rotation FP16 */
	struct exl3_tc_layer a4nx = { .codebook = EXL3_CODEBOOK_A4NX,
				      .shared_suh = true };
	wanted.codebook = EXL3_CODEBOOK_A4NX;
	wanted.form = EXL3_TC_FORM_I8X2;
	expect_entries(exl3_tc_decode_entries(&a4nx, &every_choice), wanted,
		       "A4NX, decode");
	a4nx.rotation = ROTATION;
	wanted.form = EXL3_TC_FORM_F16;
	expect_entries(exl3_tc_decode_entries(&a4nx, &every_choice), wanted,
		       "A4NX with rotation, decode");
}

/* FITQ's choices off one by one: what falls with each */
static void fitq_choices_check(void)
{
	struct exl3_tc_choices choices = every_choice;
	struct exl3_tc_entries wanted = fitq_decode;
	struct exl3_tc_layer layer = fitq_layer;
	layer.shared_suh = false;
	wanted.shared_gate_up_rows = 0u;
	wanted.pointer_passes = EXL3_TC_LEAN_ITEMS;
	expect_entries(exl3_tc_decode_entries(&layer, &choices), wanted,
		       "a suh a matrix: no shared rows, no integer sums");
	const struct exl3_tc_entries apart =
		exl3_tc_prefill_entries(&layer, &choices);
	expect(apart.form == EXL3_TC_FORM_F16 &&
		       apart.shared_gate_up_rows == 0u,
	       "a suh a matrix: the prefill's operands stay FP16, one a pair");
	wanted = fitq_decode;
	choices.lean_items = false;
	wanted.pointer_passes = 1u;
	expect_entries(exl3_tc_decode_entries(&fitq_layer, &choices), wanted,
		       "no lean items: the pointer passes alone");
	choices = every_choice;
	choices.pointer_passes = false;
	wanted.pointer_passes = 0u;
	expect_entries(exl3_tc_decode_entries(&fitq_layer, &choices), wanted,
		       "no pointer passes: no lean items either");
	choices = every_choice;
	choices.two_blocks = false;
	wanted.two_blocks = 0u;
	wanted.pointer_passes = 1u;
	expect_entries(exl3_tc_decode_entries(&fitq_layer, &choices), wanted,
		       "one block: no lean items");
	choices = every_choice;
	choices.k_order = EXL3_TC_LANE_TILES;
	wanted = fitq_decode;
	wanted.k_order = EXL3_TC_LANE_TILES;
	wanted.pointer_passes = 1u;
	wanted.order.lane_stream = 0u;
	expect_entries(exl3_tc_decode_entries(&stored_layer, &choices), wanted,
		       "lane tiles: no lean items");
	const struct exl3_tc_entries stored =
		exl3_tc_prefill_entries(&stored_layer, &choices);
	expect(stored.k_order == EXL3_TC_FRAGMENT_ORDER &&
		       stored.form == EXL3_TC_FORM_F16 &&
		       stored.shared_gate_up_rows != 0u,
	       "lane tiles: the prefill reads the trellis as stored, an operand a row");
	choices = every_choice;
	choices.form = EXL3_TC_FORM_I8_SPLIT;
	wanted.form = EXL3_TC_FORM_I8;
	wanted.k_order = EXL3_TC_FRAGMENT_ORDER;
	wanted.shared_gate_up_rows = 0u;
	wanted.activate_ahead = 0u;
	expect_entries(exl3_tc_decode_entries(&stored_layer, &choices), wanted,
		       "I8_SPLIT is I8 on FITQ, in the fragment order");
	choices = every_choice;
	choices.group_combine = false;
	choices.activate_ahead = false;
	wanted = fitq_decode;
	wanted.warp_combine = 1u;
	wanted.activate_ahead = 0u;
	expect_entries(exl3_tc_decode_entries(&fitq_layer, &choices), wanted,
		       "a warp a route, no activations ahead");
}

static void integer_sums_check(void)
{
	static const uint32_t pointers[EXL3_TC_INTEGER_SUMS_VALUES] = {
		EXL3_TC_LEAN_ITEMS,
		EXL3_TC_LEAN_INTEGER_SUMS,
		EXL3_TC_LEAN_INTEGER_DOWN,
		EXL3_TC_LEAN_P2_TABLE2,
		EXL3_TC_LEAN_P2_TABLE2_INTEGER_DOWN,
		EXL3_TC_LEAN_PORT_BANDS,
		EXL3_TC_LEAN_PORT_ACTIVATION,
		EXL3_TC_LEAN_PORT_DOWN_FLOAT,
		EXL3_TC_LEAN_PORT_DOWN_BF16
	};
	/* the row table's fallbacks: the down's stores, the activation's warps */
	static const struct {
		bool down_stash, half_activation;
		uint32_t table;
	} fallbacks[] = { { true, true, EXL3_TC_LEAN_P2_TABLE2 },
			  { false, true, EXL3_TC_LEAN_P2_TABLE2_PLAIN_STORES },
			  { true, false, EXL3_TC_LEAN_P2_TABLE2_ONE_WARP },
			  { false, false,
			    EXL3_TC_LEAN_P2_TABLE2_PLAIN_ONE_WARP } };
	for (size_t row = 0; row < sizeof(fallbacks) / sizeof(fallbacks[0]);
	     row++)
		for (uint32_t value = 0; value < EXL3_TC_INTEGER_SUMS_VALUES;
		     value++) {
			struct exl3_tc_choices choices = every_choice;
			choices.integer_sums = value;
			choices.down_stash = fallbacks[row].down_stash;
			choices.half_activation =
				fallbacks[row].half_activation;
			expect(exl3_tc_decode_entries(&fitq_layer, &choices)
					       .pointer_passes ==
				       (pointers[value] ==
							EXL3_TC_LEAN_P2_TABLE2 ?
						fallbacks[row].table :
						pointers[value]),
			       "an integer sums value's pointer passes, with or without its fallbacks");
		}
}

static uint32_t kernels;
MUST_CHECK static result_status
counted_kernel(struct device_card *card, const char *module, const char *kernel,
	       uint32_t argument_bytes, uint32_t *kernel_out)
{
	(void)card;
	(void)module;
	(void)kernel;
	(void)argument_bytes;
	*kernel_out = kernels++;
	return STATUS_OK;
}

/* A decode call of one row, prepared for no card: counted_kernel does not read it */
enum { JOBS, HIDDEN_ROWS, OUTPUT, WORKSPACE, PICKS, TABLE, STATS };
static const struct backend_operations counted_backend = {
	.kernel_prepare = counted_kernel
};
static const struct exl3_moe_geometry one_geometry = { .tc_module = "tc",
						       .tcp_module = "tcp",
						       .route_experts =
							       ROUTE_EXPERTS,
						       .hidden = HIDDEN,
						       .routes_per_row = ROUTES,
						       .most_pairs = MOST_PAIRS,
						       .experts = EXPERTS,
						       .wide_slice = SLICE,
						       .narrow_slice = SLICE };
static const struct exl3_tc_record one_row = {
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
MUST_CHECK static result_status
one_row_prepare(struct exl3_tc_entries entries,
		struct kernel_launch launches[EXL3_TC_LAUNCHES])
{
	struct device_card *const card = (struct device_card *)(uintptr_t)1;
	kernels = 0;
	return exl3_tc_prepare_entries(&one_row, entries, EXL3_TC_DEFAULT_FORMS,
				       &one_geometry, ARENA_BYTES,
				       &counted_backend, card, launches);
}

/* A prompt chunk of the same layer, and its statistics */
static const struct exl3_tcp_record one_chunk = {
	.picks_offset = REGION_BYTES * PICKS,
	.expert_offsets_offset = REGION_BYTES * TABLE,
	.hidden_offset = REGION_BYTES * HIDDEN_ROWS,
	.output_offset = REGION_BYTES * OUTPUT,
	.workspace_offset = REGION_BYTES * WORKSPACE,
	.row_count = CHUNK_ROWS,
	.intermediate = SLICE,
	.bits_x2 = EXL3_BITS_X2_K3,
	.activation_limit = LIMIT
};
MUST_CHECK static result_status
one_chunk_prepare(struct exl3_tc_entries entries)
{
	struct device_card *const card = (struct device_card *)(uintptr_t)1;
	struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
	uint32_t count = 0;
	return exl3_tcp_prepare_entries(&one_chunk, entries,
					EXL3_TCP_DEFAULT_FORM, &one_geometry,
					ARENA_BYTES, &counted_backend, card,
					launches, &count);
}
MUST_CHECK static result_status
one_stats_prepare(struct exl3_tc_entries entries)
{
	struct device_card *const card = (struct device_card *)(uintptr_t)1;
	struct kernel_launch launch;
	return exl3_tcp_stats_prepare(&one_chunk, entries, REGION_BYTES * STATS,
				      0u, 0u, &one_geometry, ARENA_BYTES,
				      &counted_backend, card, &launch);
}

/* The product grid: in the gate/up and the down product launches alone */
static void product_grid_check(void)
{
	enum { OPERANDS, GATE_UP, ACTIVATION, DOWN, COMBINE };
	struct exl3_tc_entries entries = { .codebook = EXL3_CODEBOOK_MUL1,
					   .form = EXL3_TC_FORM_F16 };
	struct kernel_launch own[EXL3_TC_LAUNCHES], given[EXL3_TC_LAUNCHES];
	expect(one_row_prepare(entries, own) == STATUS_OK,
	       "a call at the form's own product grid prepares");
	entries.product_blocks = PRODUCT_BLOCKS;
	expect(one_row_prepare(entries, given) == STATUS_OK,
	       "a call at a given product grid prepares");
	if (failures != 0)
		return;
	expect(own[GATE_UP].grid[0] == EXL3_TC_PRODUCT_BLOCKS &&
		       own[DOWN].grid[0] == EXL3_TC_PRODUCT_BLOCKS,
	       "FP16's own grid");
	expect(given[GATE_UP].grid[0] == PRODUCT_BLOCKS &&
		       given[DOWN].grid[0] == PRODUCT_BLOCKS,
	       "the given grid");
	given[GATE_UP].grid[0] = given[DOWN].grid[0] = EXL3_TC_PRODUCT_BLOCKS;
	expect(memcmp(own, given, sizeof(own)) == 0,
	       "nothing else of the launches differs");
}

/* A call reads the matrices as they lie on the card: the lane stream's words by its own k order and by no other */
static void card_order_check(void)
{
	struct exl3_tc_entries entries = { .codebook = EXL3_CODEBOOK_FITQ,
					   .form = EXL3_TC_FORM_I8X2 };
	struct kernel_launch launches[EXL3_TC_LAUNCHES];
	for (uint32_t order = 0; order < EXL3_TC_K_ORDERS; order++)
		for (uint32_t repacked = 0; repacked <= 1u; repacked++) {
			entries.k_order = order;
			entries.order = exl3_card_order_of(EXL3_CODEBOOK_FITQ,
							   repacked != 0u);
			expect(one_row_prepare(entries, launches) ==
				       ((order == EXL3_TC_LANE_STREAM) ==
							(repacked != 0u) ?
						STATUS_OK :
						STATUS_INVALID_ARGUMENT),
			       "the lane stream's k order and the repacked words go together");
		}
	/* the order a load gives: FITQ's and FITQ2's another than the source's, the lane stream FITQ's alone */
	for (uint32_t codebook = 0; codebook < EXL3_CODEBOOKS; codebook++) {
		const bool fitq = codebook == EXL3_CODEBOOK_FITQ;
		const struct exl3_card_order stored = exl3_card_order_of(
						     codebook, false),
					     repacked = exl3_card_order_of(
						     codebook, true);
		expect((stored.suh_last !=
			0u) == (fitq || codebook == EXL3_CODEBOOK_FITQ2) &&
			       stored.lane_stream == 0u &&
			       repacked.suh_last == stored.suh_last &&
			       (repacked.lane_stream != 0u) == fitq,
		       "a codebook's order on a card");
	}
}

/* A codebook's kernels know one place of a matrix's suh: FITQ's behind the row scales and svh, the others' behind the
 * trellis. A call over matrices of the other place would read other bytes: refused, a step's, a prompt's and its
 * statistics', and so are entries of no codebook, and at its own place FITQ2's as long as it has no kernels */
static void suh_place_check(void)
{
	struct kernel_launch launches[EXL3_TC_LAUNCHES] = { { 0 } };
	for (uint32_t codebook = 0; codebook <= EXL3_CODEBOOKS; codebook++)
		for (uint32_t last = 0; last < SUH_PLACES; last++) {
			const struct exl3_tc_entries entries = {
				.codebook = codebook,
				.form = EXL3_TC_FORM_F16,
				.order = { .suh_last = last }
			};
			const bool at_its_place =
				codebook < EXL3_CODEBOOKS &&
				last == (codebook == EXL3_CODEBOOK_FITQ ||
							 codebook ==
								 EXL3_CODEBOOK_FITQ2 ?
						 1u :
						 0u);
			const result_status wanted =
				!at_its_place ? STATUS_INVALID_ARGUMENT :
				codebook == EXL3_CODEBOOK_FITQ2 ?
						STATUS_UNSUPPORTED :
						STATUS_OK;
			expect(one_row_prepare(entries, launches) == wanted,
			       "a step reads the suh where the codebook's kernels do, or is refused");
			expect(one_chunk_prepare(entries) == wanted,
			       "a prompt chunk too");
			expect(one_stats_prepare(entries) == wanted,
			       "its statistics too");
			struct exl3_tc_record record;
			memcpy(&record, launches[0].argument, sizeof(record));
			expect(wanted != STATUS_OK || record.suh_last == last,
			       "the records name the place");
		}
}

/* Every form asked of every codebook: the one it has in its place, and entries its prepare admits; FITQ2 has none
 * yet */
static void forms_check(void)
{
	static const uint32_t taken[EXL3_CODEBOOKS][EXL3_TC_FORMS] = {
		[EXL3_CODEBOOK_MUL1] = { EXL3_TC_FORM_F16, EXL3_TC_FORM_F16,
					 EXL3_TC_FORM_F16, EXL3_TC_FORM_F16 },
		[EXL3_CODEBOOK_A4NX] = { EXL3_TC_FORM_F16, EXL3_TC_FORM_I8X2,
					 EXL3_TC_FORM_I8,
					 EXL3_TC_FORM_I8_SPLIT },
		[EXL3_CODEBOOK_FITQ] = { EXL3_TC_FORM_F16, EXL3_TC_FORM_I8X2,
					 EXL3_TC_FORM_I8, EXL3_TC_FORM_I8 },
		[EXL3_CODEBOOK_FITQ2] = { EXL3_TC_FORM_F16, EXL3_TC_FORM_F16,
					  EXL3_TC_FORM_F16, EXL3_TC_FORM_F16 }
	};
	for (uint32_t codebook = 0; codebook < EXL3_CODEBOOKS; codebook++)
		for (uint32_t form = 0; form < EXL3_TC_FORMS; form++) {
			const struct exl3_tc_layer layer = {
				.codebook = codebook,
				.order = exl3_card_order_of(codebook, false)
			};
			const struct exl3_tc_choices choices = {
				.form = form, .group_combine = true
			};
			const struct exl3_tc_entries entries =
				exl3_tc_decode_entries(&layer, &choices);
			struct kernel_launch launches[EXL3_TC_LAUNCHES];
			expect(entries.form == taken[codebook][form] &&
				       one_row_prepare(entries, launches) ==
					       (codebook == EXL3_CODEBOOK_FITQ2 ?
							STATUS_UNSUPPORTED :
							STATUS_OK),
			       "a form a codebook has, prepared");
		}
}

int main(void)
{
	codebooks_check();
	card_order_check();
	suh_place_check();
	fitq_choices_check();
	integer_sums_check();
	forms_check();
	product_grid_check();
	(void)printf("exl3_tc_choices_test: %s\n",
		     failures == 0 ? "passed" : "FAILED");
	return failures == 0 ? 0 : 1;
}
