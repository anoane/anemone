/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* exl3_tc.c: the five launches of exl3_tc.h. The record's ranges are checked against the arena and each other; the
 * instances follow the pair count (short or long slices), the rank's intermediate, the bit rate, the codebook and the
 * B operand's form (exl3_tc.h struct exl3_tc_entries: the experimental INT8 forms of A4NX), and a split call's down
 * width (the _d<width> operands, activations and down rows, its down products' and combine's records at that width). */
#include "exl3_tc.h"
#include "exl3.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/product_records.h"
#include "engine/program/arena_range.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/program/step_records.h"

#define OK STATUS_OK
#define TC_TRANSFORM 128u
#define TC_GATE_UP_SHORT_STEPS 20u /* k16 steps of a gate/up K slice: short 16 slices, long 8 */
#define TC_GATE_UP_LONG_STEPS 40u
#define TC_COLUMN_TILES 8u
#define TC_RING_STAGES 4u
#define TC_PRODUCT_WARPS (EXL3_TC_PRODUCT_THREADS / 32u)
#define TC_NAME_BYTES 64u
/* the name parts snprintf puts into the names: bounded, so no name can be cut short */
#define TC_SPLIT_BYTES \
	8u /* "_d" and a width name ("k2_5"), with its terminator */
#define TC_COLUMNS_BYTES 12u /* a form letter and a column count */
/* a 16 x 16 weight tile's bytes a unit of bits_x2: 256 weights of bits_x2 / 2 bits */
#define TC_TILE_BYTES_PER_BITS_X2 16u
#define TC_STEP_K 16u /* a product step's inputs (k16) */
/* the short down's inputs a step of each of its slices */
#define TC_SHORT_DOWN_K (TC_STEP_K * EXL3_TC_DOWN_SLICES)
#define TC_GATE_UP_LONG_SLICES 8u /* the long path's (EXL3_TC_GATE_UP_SLICES the short's) */
/* exl3_tc_entries.activate_ahead: the short activations ahead up to this many pairs, a pair a multiprocessor (CMP
 * 170HX: 74). An ahead block holds every slice's partials in registers, one resident a multiprocessor at the wide
 * width: past it, some multiprocessors take two pairs in turn and the base activations are faster. */
#define TC_AHEAD_PAIRS 74u
_Static_assert(TC_AHEAD_PAIRS <= EXL3_TC_LONG_PAIRS,
	       "ahead activations (_a) are short forms only");
/* exl3_tc's launches, in their order (EXL3_TC_LAUNCHES) */
enum tc_launch {
	TC_OPERANDS_LAUNCH,
	TC_GATE_UP_LAUNCH,
	TC_ACTIVATION_LAUNCH,
	TC_DOWN_LAUNCH,
	TC_COMBINE_LAUNCH
};
_Static_assert(TC_COMBINE_LAUNCH == EXL3_TC_COMBINE_LAUNCH &&
		       TC_COMBINE_LAUNCH + 1u == EXL3_TC_LAUNCHES,
	       "the combine: the last launch");

struct tc_region {
	uint64_t offset, bytes;
};

static bool tc_regions_valid(const struct tc_region *regions, uint32_t count, uint64_t arena_bytes)
{
	for (uint32_t region = 0; region < count; region++) {
		if (regions[region].offset % LINEAR_OFFSET_ALIGNMENT_BYTES !=
			    0 ||
		    regions[region].offset > arena_bytes ||
		    regions[region].bytes == 0 ||
		    regions[region].bytes >
			    arena_bytes - regions[region].offset)
			return false;
		for (uint32_t earlier = 0; earlier < region; earlier++)
			if (regions[region].offset < regions[earlier].offset + regions[earlier].bytes &&
			    regions[earlier].offset < regions[region].offset + regions[region].bytes)
				return false;
	}
	return true;
}

/* A record's intermediate: a TP rank's slice (640 or 512), or the geometry's full slice (a pipeline stage's whole
 * experts) where it has one */
static bool tc_is_full(uint32_t intermediate,
		       const struct exl3_moe_geometry *geometry)
{
	return geometry->full_slice != 0 &&
	       intermediate == geometry->full_slice;
}
static bool tc_intermediate_valid(uint32_t intermediate,
				  const struct exl3_moe_geometry *geometry)
{
	return intermediate == EXL3_TC_WIDE_INTERMEDIATE ||
	       intermediate == EXL3_TC_NARROW_INTERMEDIATE ||
	       tc_is_full(intermediate, geometry);
}

/* a products launch's rings: its warps' stages of a k step's tiles (lane tiles: none) */
static uint32_t tc_ring_bytes(uint32_t bits_x2, bool lane_tiles)
{
	return lane_tiles ? 0u :
			    TC_RING_STAGES * TC_COLUMN_TILES *
				    TC_TILE_BYTES_PER_BITS_X2 * bits_x2 *
				    TC_PRODUCT_WARPS;
}

static uint32_t tc_blocks(uint64_t tasks)
{
	return tasks < EXL3_TC_MOST_BLOCKS ? (uint32_t)tasks :
					     EXL3_TC_MOST_BLOCKS;
}

MUST_CHECK static result_status
tc_launch_bytes(const void *record, uint32_t record_bytes, const char *file,
		const char *name, uint32_t grid, uint32_t block,
		uint32_t shared, const struct backend_operations *backend,
		struct device_card *card, struct kernel_launch *launch_out)
{
	uint32_t kernel = BACKEND_NO_KERNEL;
	const result_status status = backend->kernel_prepare(
		card, file, name, record_bytes, &kernel);
	if (status != OK)
		return status;
	if (kernel == BACKEND_NO_KERNEL)
		return STATUS_UNSUPPORTED;
	struct kernel_launch launch = { .kernel = kernel,
					.grid = { grid, 1, 1 },
					.block = { block, 1, 1 },
					.dynamic_shared_byte_count = shared,
					.argument_byte_count = record_bytes };
	memcpy(launch.argument, record, record_bytes);
	*launch_out = launch;
	return OK;
}

MUST_CHECK static result_status
tc_launch(const struct exl3_tc_record *record, const char *file,
	  const char *name, uint32_t grid, uint32_t block, uint32_t shared,
	  const struct backend_operations *backend, struct device_card *card,
	  struct kernel_launch *launch_out)
{
	uint32_t kernel = BACKEND_NO_KERNEL;
	const result_status status = backend->kernel_prepare(
		card, file, name, sizeof(*record), &kernel);
	if (status != OK)
		return status;
	if (kernel == BACKEND_NO_KERNEL)
		return STATUS_UNSUPPORTED;
	struct kernel_launch launch = { .kernel = kernel,
					.grid = { grid, 1, 1 },
					.block = { block, 1, 1 },
					.dynamic_shared_byte_count = shared,
					.argument_byte_count =
						sizeof(*record) };
	memcpy(launch.argument, record, sizeof(*record));
	*launch_out = launch;
	return OK;
}

/* A B operand form's entry suffixes (exl3_tc_records.h enum exl3_tc_form): its products', and its operands' and
 * activation's */
static const char *const tc_form_products[EXL3_TC_FORMS] = { "", "_i8x2", "_i8",
							     "_i8s" };
static const char *const tc_form_operands[EXL3_TC_FORMS] = { "", "_i8x2", "_i8",
							     "_i8" };

/* A call's down matrices' bits_x2: entries.down_bits_x2 (a split call), else the record's; the entry part of a split
 * call's operands, activation and prefill down rows ("_d<width>", "" when not split) into part */
static uint32_t tc_down_bits_x2(uint32_t record_bits_x2,
				struct exl3_tc_entries entries)
{
	return entries.down_bits_x2 != 0 ? entries.down_bits_x2 :
					   record_bits_x2;
}
static void tc_split_part(uint32_t record_bits_x2, uint32_t down_bits_x2,
			  char part[TC_SPLIT_BYTES])
{
	const char *const width = exl3_width_name(down_bits_x2);
	(void)snprintf(
		part, TC_SPLIT_BYTES, "%s%s",
		down_bits_x2 != record_bits_x2 && width != NULL ? "_d" : "",
		down_bits_x2 != record_bits_x2 && width != NULL ? width : "");
}

/* The five launches of a call: the long forms from EXL3_TC_LONG_PAIRS pairs on, or the short ones (paired:
 * their products two slices an item at any pair count, without rotation). */
MUST_CHECK static result_status
tc_prepare(const struct exl3_tc_record *record,
	   const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	   const struct backend_operations *backend, struct device_card *card,
	   struct kernel_launch launches_out[EXL3_TC_LAUNCHES],
	   struct exl3_tc_entries entries, enum exl3_tc_call_forms forms)
{
	const bool short_forms = forms != EXL3_TC_DEFAULT_FORMS;
	if (record == NULL || geometry == NULL || geometry->tc_module == NULL ||
	    backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || launches_out == NULL || record->row_count == 0 ||
	    !tc_intermediate_valid(record->intermediate, geometry) ||
	    exl3_width_name(record->bits_x2) == NULL ||
	    exl3_width_name(tc_down_bits_x2(record->bits_x2, entries)) ==
		    NULL ||
	    exl3_codebook_part(entries.codebook) == NULL ||
	    forms >= EXL3_TC_CALL_FORMS || record->job_capacity == 0 ||
	    record->pass > EXL3_TC_KEEP_PAIRS ||
	    (record->pass == EXL3_TC_KEEP_PAIRS &&
	     geometry->tc_keep_module == NULL) ||
	    !(record->activation_limit >= 0.0f) ||
	    record->rotation > geometry->most_rotation ||
	    (record->rotation != 0 &&
	     record->intermediate != geometry->wide_slice) ||
	    record->shared_sum > 1u || entries.form >= EXL3_TC_FORMS ||
	    entries.k_order >= EXL3_TC_K_ORDERS || entries.two_blocks > 1u ||
	    entries.shared_gate_up_rows > 1u ||
	    entries.pointer_passes > EXL3_TC_LEAN_ITEMS ||
	    entries.activate_ahead > 1u ||
	    (entries.activate_ahead != 0u &&
	     entries.k_order != EXL3_TC_LANE_TILES &&
	     entries.k_order != EXL3_TC_LANE_STREAM) ||
	    (entries.pointer_passes == EXL3_TC_LEAN_ITEMS &&
	     (entries.codebook != EXL3_CODEBOOK_FITQ ||
	      entries.k_order != EXL3_TC_LANE_STREAM ||
	      entries.two_blocks == 0)))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t down_bits_x2 = tc_down_bits_x2(record->bits_x2, entries);
	if (!exl3_tc_width_supported(record->bits_x2) ||
	    !exl3_tc_width_supported(down_bits_x2))
		return STATUS_UNSUPPORTED; /* K4: the other families */
	/* the experimental INT8 forms: A4NX's and FITQ's base forms (no rotation, not paired; FITQ not I8_SPLIT);
	 * FITQ at any form: its base forms; the full intermediate: A4NX's base forms, FP16 or I8X2, not paired; a
	 * split call: no rotation */
	const bool fitq = entries.codebook == EXL3_CODEBOOK_FITQ;
	if ((entries.k_order != EXL3_TC_FRAGMENT_ORDER &&
	     (!fitq || entries.form != EXL3_TC_FORM_I8X2)) ||
	    (down_bits_x2 != record->bits_x2 && record->rotation != 0) ||
	    (entries.form != EXL3_TC_FORM_F16 &&
	     ((entries.codebook != EXL3_CODEBOOK_A4NX && !fitq) ||
	      record->rotation != 0 || forms == EXL3_TC_PAIRED_FORMS)) ||
	    (fitq &&
	     (entries.form == EXL3_TC_FORM_I8_SPLIT || record->rotation != 0 ||
	      forms == EXL3_TC_PAIRED_FORMS)) ||
	    (tc_is_full(record->intermediate, geometry) &&
	     (entries.codebook != EXL3_CODEBOOK_A4NX ||
	      forms == EXL3_TC_PAIRED_FORMS ||
	      (entries.form != EXL3_TC_FORM_F16 &&
	       entries.form != EXL3_TC_FORM_I8X2))) ||
	    /* shared operand rows: FITQ's lane forms (lane tiles, the lane stream) */
	    (entries.shared_gate_up_rows != 0 &&
	     (!fitq || (entries.k_order != EXL3_TC_LANE_TILES &&
			entries.k_order != EXL3_TC_LANE_STREAM))))
		return STATUS_UNSUPPORTED;
	const uint64_t pairs =
		(uint64_t)record->row_count * geometry->routes_per_row;
	if (pairs > geometry->most_pairs || record->job_capacity > pairs)
		return STATUS_INVALID_ARGUMENT;
	const struct tc_region regions[] = {
		{ record->jobs_offset,
		  (uint64_t)record->job_capacity *
			  sizeof(struct expert_job_record) },
		{ record->hidden_offset, (uint64_t)record->row_count *
						 geometry->hidden *
						 LINEAR_BFLOAT16_BYTES },
		{ record->workspace_offset,
		  exl3_tc_workspace_bytes(pairs, record->intermediate,
					  geometry->hidden) },
		{ record->output_offset, (uint64_t)record->row_count *
						 geometry->hidden *
						 EXL3_TC_WORD_BYTES },
		{ record->shared_offset, (uint64_t)record->row_count *
						 geometry->hidden *
						 LINEAR_BFLOAT16_BYTES }
		/* shared_sum's */
	};
	const uint32_t region_count =
		(uint32_t)(sizeof(regions) / sizeof(regions[0])) - (record->shared_sum != 0 ? 0u : 1u);
	if (!tc_regions_valid(regions, region_count, arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const bool is_long = !short_forms && pairs >= EXL3_TC_LONG_PAIRS;
	const bool mixed = record->rotation != 0;
	const bool paired = forms == EXL3_TC_PAIRED_FORMS && !mixed;
	/* the products' rings: a step of TC_COLUMN_TILES tiles at the pass's width (gate/up the record's, down the
	 * call's down width); lane tiles load to registers, no ring */
	const bool lane_tiles = entries.k_order == EXL3_TC_LANE_TILES ||
				entries.k_order == EXL3_TC_LANE_STREAM;
	/* two_blocks: the lane stream's products _i8x2r_b2, two blocks a multiprocessor like the ring forms */
	const bool two_blocks = entries.k_order == EXL3_TC_LANE_STREAM &&
				entries.two_blocks != 0;
	const uint32_t product_blocks =
		((fitq && entries.form == EXL3_TC_FORM_F16) || lane_tiles) &&
				!two_blocks ?
			EXL3_TC_FITQ_PRODUCT_BLOCKS :
			EXL3_TC_PRODUCT_BLOCKS;
	const uint32_t stash_bytes =
		paired ? EXL3_TC_STASH_BYTES * TC_PRODUCT_WARPS : 0u;
	const uint32_t products_shared_bytes =
		tc_ring_bytes(record->bits_x2, lane_tiles) + stash_bytes;
	const uint32_t down_shared_bytes =
		tc_ring_bytes(down_bits_x2, lane_tiles) + stash_bytes;
	/* gate/up: short 20 steps a slice, long 40; down: short 2 slices (20 steps at 640, 16 at 512), long the whole
	 * K; mixed (the geometry's widths): the wide forms, a narrow job's down at its own steps (t20n16, t40n32) */
	const uint32_t down_steps =
		is_long ? record->intermediate / TC_STEP_K :
			  record->intermediate / TC_SHORT_DOWN_K;
	const uint32_t narrow_steps = geometry->narrow_slice /
				      (is_long ? TC_STEP_K : TC_SHORT_DOWN_K);
	const char *const bits = exl3_width_name(record->bits_x2),
			  *const down_bits = exl3_width_name(down_bits_x2);
	const char *const codebook_part = exl3_codebook_part(entries.codebook);
	const char *const form_products = tc_form_products[entries.form],
			  *const form_operands = tc_form_operands[entries.form];
	char operands[TC_NAME_BYTES], gate_up[TC_NAME_BYTES],
		activation[TC_NAME_BYTES], down_name[TC_NAME_BYTES],
		split[TC_SPLIT_BYTES];
	tc_split_part(record->bits_x2, down_bits_x2, split);
	/* the natural k order's products _i8x2n; lane tiles' products, operands and activation _i8x2l (their operand
	 * bytes in the natural k order), the lane stream's products _i8x2r (two blocks _i8x2r_b2, at running pointers
	 * _i8x2r_b2p, with lean items _i8x2r_b2pl); A4NX's I8X2 at running pointers _i8x2p */
	const bool a4nx_pointers = entries.codebook == EXL3_CODEBOOK_A4NX &&
				   entries.form == EXL3_TC_FORM_I8X2 &&
				   entries.pointer_passes != 0;
	const char *const order =
		entries.k_order == EXL3_TC_NATURAL_ORDER ? "n" :
		two_blocks ? (entries.pointer_passes == EXL3_TC_LEAN_ITEMS ?
				      "r_b2pl" :
			      entries.pointer_passes != 0 ? "r_b2p" :
							    "r_b2") :
		entries.k_order == EXL3_TC_LANE_STREAM ? "r" :
		lane_tiles			       ? "l" :
		a4nx_pointers			       ? "p" :
							 "";
	const char *const operand_order = lane_tiles ? "l" : "";
	/* shared gate/up operand rows: the operands' and gate/up products' _s entries (exl3_tc_entries) */
	const char *const shared = entries.shared_gate_up_rows != 0 ? "_s" : "";
	/* EXL3_TC_KEEP_PAIRS: the operands' _k entries (the pair table kept), the keep-pairs module's */
	(void)snprintf(operands, sizeof(operands),
		       "exl3_tc_operands_%s%s%s%s%s%s%s",
		       is_long ? "long" : "short", mixed ? "_m" : "", split,
		       form_operands, operand_order, shared,
		       record->pass == EXL3_TC_KEEP_PAIRS ? "_k" : "");
	(void)snprintf(gate_up, sizeof(gate_up),
		       "exl3_tc_products_t%u%s_%s%s%s%s%s%s",
		       is_long ? TC_GATE_UP_LONG_STEPS : TC_GATE_UP_SHORT_STEPS,
		       paired ? "x2" : "", codebook_part, bits,
		       mixed ? "_m" : "", form_products, order, shared);
	(void)snprintf(
		activation, sizeof(activation),
		"exl3_tc_activate_s%u_%c%u%s%s%s%s",
		is_long ? TC_GATE_UP_LONG_SLICES : EXL3_TC_GATE_UP_SLICES,
		mixed ? 'm' : 'i', record->intermediate, split, form_operands,
		operand_order,
		entries.activate_ahead != 0u && pairs <= TC_AHEAD_PAIRS ? "_a" :
									  "");
	if (mixed)
		(void)snprintf(down_name, sizeof(down_name),
			       "exl3_tc_products_t%un%u_%s%s", down_steps,
			       narrow_steps, codebook_part, bits);
	else
		(void)snprintf(down_name, sizeof(down_name),
			       "exl3_tc_products_t%u%s_%s%s%s%s", down_steps,
			       paired ? "x2" : "", codebook_part, down_bits,
			       form_products, order);
	struct kernel_launch launches[EXL3_TC_LAUNCHES];
	/* the operands take the call's pass (EXL3_TC_KEEP_PAIRS: their _k entry), the others their own */
	struct exl3_tc_record call = *record, down = *record;
	call.pass = 0u;
	down.pass = 1u;
	down.bits_x2 = down_bits_x2;
	/* GNmac's geometry: an operand block a (pair, projection) behind block 0 (shared operand rows: a row), an
	 * activation block a pair */
	const uint64_t operand_items = entries.shared_gate_up_rows != 0 ?
					       record->row_count :
					       pairs * EXL3_TC_PROJECTIONS;
	const bool keep_pairs = record->pass == EXL3_TC_KEEP_PAIRS;
	result_status status = tc_launch(
		record,
		keep_pairs ? geometry->tc_keep_module : geometry->tc_module,
		operands, 1u + (uint32_t)operand_items, EXL3_TC_OPERAND_THREADS,
		0, backend, card, &launches[TC_OPERANDS_LAUNCH]);
	if (status == OK)
		status = tc_launch(&call, geometry->tc_module, gate_up,
				   product_blocks, EXL3_TC_PRODUCT_THREADS,
				   products_shared_bytes, backend, card,
				   &launches[TC_GATE_UP_LAUNCH]);
	if (status == OK)
		status = tc_launch(
			&call, geometry->tc_module, activation,
			pairs < EXL3_TC_ACTIVATE_GRID ? (uint32_t)pairs :
							EXL3_TC_ACTIVATE_GRID,
			LINEAR_THREADS_PER_WARP *
				(record->intermediate / TC_TRANSFORM),
			0, backend, card, &launches[TC_ACTIVATION_LAUNCH]);
	if (status == OK)
		status = tc_launch(&down, geometry->tc_module, down_name,
				   product_blocks, EXL3_TC_PRODUCT_THREADS,
				   down_shared_bytes, backend, card,
				   &launches[TC_DOWN_LAUNCH]);
	if (status == OK)
		status = tc_launch(&call, geometry->tc_module,
				   is_long ? "exl3_tc_combine_s1" :
					     "exl3_tc_combine_s2",
				   tc_blocks((uint64_t)record->row_count *
					     (geometry->hidden / TC_TRANSFORM)),
				   EXL3_TC_COMBINE_THREADS,
				   (uint32_t)(geometry->routes_per_row *
					      (TC_TRANSFORM * sizeof(double) +
					       sizeof(float) + sizeof(int))),
				   backend, card, &launches[TC_COMBINE_LAUNCH]);
	if (status == OK)
		memcpy(launches_out, launches, sizeof(launches));
	return status;
}

/* mul1 with FP16: the entries of every call before A4NX */
static const struct exl3_tc_entries tc_mul1_entries = { EXL3_CODEBOOK_MUL1,
							EXL3_TC_FORM_F16,
							0,
							EXL3_TC_FRAGMENT_ORDER,
							0,
							0,
							0,
							0 };

result_status exl3_tc_prepare(
	const struct exl3_tc_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_LAUNCHES])
{
	return tc_prepare(record, geometry, arena_byte_count, backend, card,
			  launches_out, tc_mul1_entries, EXL3_TC_DEFAULT_FORMS);
}

result_status exl3_tc_prepare_short(
	const struct exl3_tc_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_LAUNCHES])
{
	return tc_prepare(record, geometry, arena_byte_count, backend, card,
			  launches_out, tc_mul1_entries, EXL3_TC_SHORT_FORMS);
}

result_status exl3_tc_prepare_paired(
	const struct exl3_tc_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_LAUNCHES])
{
	return tc_prepare(record, geometry, arena_byte_count, backend, card,
			  launches_out, tc_mul1_entries, EXL3_TC_PAIRED_FORMS);
}

result_status exl3_tc_prepare_entries(
	const struct exl3_tc_record *record, struct exl3_tc_entries entries,
	enum exl3_tc_call_forms forms, const struct exl3_moe_geometry *geometry,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_LAUNCHES])
{
	return tc_prepare(record, geometry, arena_byte_count, backend, card,
			  launches_out, entries, forms);
}

/* The prefill form's GEMM shape bytes of exl3_tcp (kernel_exl3_tcp.cuh tcp_shape): stages of 64-row operand tiles and
 * the block's trellis tiles of four k16 steps, three deep. */
#define TCP_STAGES 3u
#define TCP_OPERAND_STAGE_BYTES (2u * 64u * 64u * 2u)
#define TCP_K_STEPS 4u
#define TCP_GEMM_WARPS 8u
#define TCP_ROUTE_ARRAYS 5u       /* tcp_route's shared int arrays of an expert each (and one more int) */
#define TCP_PAIRED_ROUTE_EXTRA 2u /* tcp_route_paired's two ints more */
#define TCP_EXPERT_MATRICES 3u /* an expert's offsets: gate, up, down */
#define TCP_TILE_COLUMNS 16u /* a tile's outputs */
/* tiles a warp of the wide GEMM forms (h640's 256-column blocks, the down GEMM) */
#define TCP_WIDE_TILES 2u
#define TCP_WIDE_BLOCK_COLUMNS \
	(TCP_TILE_COLUMNS * TCP_GEMM_WARPS * TCP_WIDE_TILES)
/* gate, then up; one joint pass to EXL3_TCP_JOINT_ROWS */
#define TCP_GATE_UP_PASSES 2u
#define TCP_HALVES 2u /* half_rows: the down GEMM and combine a half */
/* exl3_tcp_down: a pair a warp, TCP_DOWN_WARPS warps a block */
#define TCP_DOWN_BLOCK_PAIRS 2u
/* tcp_combine_task: a warp a 512-column span of a row, a span a warp of EXL3_TCP_COMBINE_THREADS */
#define TCP_COMBINE_SPAN_COLUMNS 512u
#define TCP_COMBINE_BLOCK_SPANS 8u
static uint32_t tcp_shared_bytes(uint32_t tiles_per_warp, uint32_t bits_x2)
{
	return TCP_STAGES * (TCP_OPERAND_STAGE_BYTES +
			     TCP_K_STEPS * TCP_GEMM_WARPS * tiles_per_warp *
				     TC_TILE_BYTES_PER_BITS_X2 * bits_x2);
}

/* A 640-column record's gate/up GEMMs: i640 (five 128-column blocks of a tile a warp) or h640 (two 256-column blocks
 * of two tiles a warp, then 128 columns of one): the same bits, each tile's operand rows read three times, not five.
 * The model's tcp forms card test (rc03_card): the h640 call 4.5% faster at 512 rows, 2.6% at 1,024 (K2 5.6%), even at
 * 2,048 (gate, then up: its tiles of more than 32 rows take two passes): the default takes it up to the joint rows. */
MUST_CHECK static result_status
tcp_prepare(const struct exl3_tcp_record *record,
	    const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	    const struct backend_operations *backend, struct device_card *card,
	    struct kernel_launch launches_out[EXL3_TCP_MOST_LAUNCHES],
	    uint32_t *launch_count_out, struct exl3_tc_entries entries,
	    enum exl3_tcp_call_form form)
{
	if (record == NULL || geometry == NULL ||
	    geometry->tcp_module == NULL || backend == NULL ||
	    backend->kernel_prepare == NULL || card == NULL ||
	    launches_out == NULL || launch_count_out == NULL ||
	    record->row_count == 0 || record->row_count > EXL3_TCP_CHUNK_ROWS ||
	    !tc_intermediate_valid(record->intermediate, geometry) ||
	    exl3_width_name(record->bits_x2) == NULL || record->pass != 0 ||
	    exl3_width_name(tc_down_bits_x2(record->bits_x2, entries)) ==
		    NULL ||
	    exl3_codebook_part(entries.codebook) == NULL ||
	    entries.form != EXL3_TC_FORM_F16 || form >= EXL3_TCP_CALL_FORMS ||
	    entries.k_order >= EXL3_TC_K_ORDERS ||
	    (entries.k_order == EXL3_TC_LANE_STREAM &&
	     entries.codebook != EXL3_CODEBOOK_FITQ) ||
	    record->rotation > geometry->most_rotation ||
	    (record->rotation != 0 &&
	     record->intermediate != geometry->wide_slice) ||
	    !(record->activation_limit >= 0.0f) ||
	    record->half_rows >= record->row_count || record->part != 0 ||
	    record->two_blocks > 1u || record->operand_residuals > 1u ||
	    (record->cone_layer != 0 &&
	     (record->cone_layer < geometry->cone_first_layer ||
	      record->cone_layer >= geometry->layers)))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t down_bits_x2 = tc_down_bits_x2(record->bits_x2, entries);
	if (!exl3_tc_width_supported(record->bits_x2) ||
	    !exl3_tc_width_supported(down_bits_x2))
		return STATUS_UNSUPPORTED;
	/* the full intermediate: A4NX's GEMMs at one block a multiprocessor; a split call: no rotation; FITQ: its base
	 * forms */
	const bool full = tc_is_full(record->intermediate, geometry);
	if ((full && (entries.codebook != EXL3_CODEBOOK_A4NX ||
		      record->two_blocks != 0 || record->rotation != 0)) ||
	    (down_bits_x2 != record->bits_x2 && record->rotation != 0) ||
	    (entries.codebook == EXL3_CODEBOOK_FITQ && record->rotation != 0))
		return STATUS_UNSUPPORTED;
	const uint64_t pairs =
		(uint64_t)record->row_count * geometry->routes_per_row;
	const struct tc_region regions[] = {
		{ record->picks_offset, pairs * sizeof(struct router_pick) },
		{ record->expert_offsets_offset, (uint64_t)geometry->experts *
							 TCP_EXPERT_MATRICES *
							 sizeof(uint64_t) },
		{ record->hidden_offset, (uint64_t)record->row_count *
						 geometry->hidden *
						 LINEAR_BFLOAT16_BYTES },
		{ record->workspace_offset,
		  exl3_tcp_workspace_bytes(
			  record->row_count, record->intermediate,
			  geometry->hidden, geometry->routes_per_row,
			  geometry->route_experts) },
		{ record->output_offset, (uint64_t)record->row_count *
						 geometry->hidden *
						 EXL3_TC_WORD_BYTES }
	};
	/* cone_layer: the route reads the step's rows (a step area or a view's: no alignment beyond the area's) */
	const uint64_t step_bytes =
		STEP_BLOCK_BYTES_VALUE +
		(uint64_t)record->row_count * STEP_ROW_BYTES_VALUE;
	if (!tc_regions_valid(regions, sizeof(regions) / sizeof(regions[0]), arena_byte_count) ||
	    (record->cone_layer != 0 &&
	     (record->step_offset > arena_byte_count || step_bytes > arena_byte_count - record->step_offset)))
		return STATUS_INVALID_ARGUMENT;
	const bool joint = record->row_count <= EXL3_TCP_JOINT_ROWS;
	const bool i640 = record->intermediate == EXL3_TC_WIDE_INTERMEDIATE,
		   mixed = record->rotation != 0;
	const bool h640 = i640 && !mixed &&
			  (form == EXL3_TCP_HYBRID_FORM ||
			   (form == EXL3_TCP_DEFAULT_FORM && joint));
	const uint32_t tiles = (uint32_t)exl3_tcp_tile_capacity(
		pairs, geometry->route_experts);
	const uint32_t gate_up_tpw =
		record->intermediate % TCP_WIDE_BLOCK_COLUMNS == 0 || h640 ?
			TCP_WIDE_TILES :
			1u;
	/* h640: the 256-column blocks and one of 128 columns */
	const uint32_t gate_up_column_blocks =
		record->intermediate /
			(TCP_TILE_COLUMNS * TCP_GEMM_WARPS * gate_up_tpw) +
		(h640 ? 1u : 0u);
	const uint32_t down_column_blocks =
		geometry->hidden /
		(TCP_TILE_COLUMNS * TCP_GEMM_WARPS * TCP_WIDE_TILES);
	char name[TC_NAME_BYTES], split[TC_SPLIT_BYTES];
	const char *const width_name = exl3_width_name(record->bits_x2),
			  *const down_width_name =
				  exl3_width_name(down_bits_x2);
	const char *const codebook_part = exl3_codebook_part(entries.codebook);
	tc_split_part(record->bits_x2, down_bits_x2, split);
	char columns[TC_COLUMNS_BYTES];
	(void)snprintf(columns, sizeof(columns), "%c%u", mixed ? 'm' : 'i',
		       record->intermediate);
	struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
	uint32_t count = 0;
	struct exl3_tcp_record part = *record;
	/* the prefill reads the trellis the decode's k order left: the lane stream's repacked words (the other orders
	 * the natural words) */
	part.lane_stream = entries.k_order == EXL3_TC_LANE_STREAM ? 1u : 0u;
	/* operand_residuals: FITQ's operand launches write each row's centre residual, its GEMMs' _rs forms read it
	 * (the same bits); the other codebooks sum no row */
	const bool fitq = entries.codebook == EXL3_CODEBOOK_FITQ;
	const bool row_residuals = record->operand_residuals != 0 && fitq;
	part.operand_residuals = row_residuals ? 1u : 0u;
	const char *const residuals = row_residuals ? "_rs" : "";
	/* two_blocks: the GEMMs' forms at two blocks a multiprocessor (kernel_exl3_tcp_moe.cuh's _b2); FITQ's with
	 * the row residuals only (_rs_b2), else its one-block forms */
	const char *const two_blocks =
		record->two_blocks != 0 && (!fitq || row_residuals) ? "_b2" :
								      "";
	/* half_rows: the paired route's and the retile's shared ints (tcp_route_paired), else tcp_route's */
	const bool halves = record->half_rows != 0;
	const uint32_t route_ints =
		halves ? TCP_ROUTE_ARRAYS * geometry->route_experts +
				 TCP_PAIRED_ROUTE_EXTRA :
			 TCP_ROUTE_ARRAYS * geometry->experts + 1u;
	result_status status = tc_launch_bytes(
		&part, sizeof(part), geometry->tcp_module, "exl3_tcp_route", 1u,
		EXL3_TCP_ROUTE_THREADS, (uint32_t)(route_ints * sizeof(int)),
		backend, card, &launches[count++]);
	const uint32_t passes[TCP_GATE_UP_PASSES] = {
		joint ? EXL3_TCP_GATE_AND_UP : EXL3_TCP_GATE, EXL3_TCP_UP
	};
	for (uint32_t index = 0;
	     index < (joint ? 1u : TCP_GATE_UP_PASSES) && status == OK;
	     index++) {
		part.pass = passes[index];
		const uint32_t projections = part.pass == EXL3_TCP_GATE_AND_UP ?
						     EXL3_TC_PROJECTIONS :
						     1u;
		(void)snprintf(name, sizeof(name), "exl3_tcp_operands%s",
			       residuals);
		status = tc_launch_bytes(&part, sizeof(part),
					 geometry->tcp_module, name,
					 tc_blocks(pairs * projections),
					 EXL3_TCP_OPERAND_THREADS, 0, backend,
					 card, &launches[count++]);
		(void)snprintf(name, sizeof(name),
			       "exl3_tcp_gemm_%s_%s_%s%s%s%s",
			       part.pass == EXL3_TCP_GATE_AND_UP ? "gate_up" :
			       part.pass == EXL3_TCP_GATE	 ? "gate" :
								   "up",
			       h640 ? "h640" : columns, codebook_part,
			       width_name, residuals, two_blocks);
		if (status == OK)
			status = tc_launch_bytes(
				&part, sizeof(part), geometry->tcp_module, name,
				tiles * projections * gate_up_column_blocks,
				EXL3_TCP_GEMM_THREADS,
				tcp_shared_bytes(gate_up_tpw, record->bits_x2),
				backend, card, &launches[count++]);
	}
	/* half_rows: each half's down tiles behind the gate/up GEMMs (the paired route's tiles span both halves) */
	part.pass = 0;
	if (halves && status == OK)
		status = tc_launch_bytes(&part, sizeof(part),
					 geometry->tcp_module,
					 "exl3_tcp_retile", 1u,
					 EXL3_TCP_ROUTE_THREADS,
					 (uint32_t)(route_ints * sizeof(int)),
					 backend, card, &launches[count++]);
	/* the down operands, down GEMM and combine of the whole call, or (half_rows) the whole call's down operands (a
	 * half's positions are not adjacent), then each half's down GEMM and combine in turn */
	const uint32_t parts[TCP_HALVES] = { halves ? EXL3_TCP_FIRST_HALF :
						      EXL3_TCP_WHOLE,
					     EXL3_TCP_SECOND_HALF };
	for (uint32_t index = 0;
	     index < (halves ? TCP_HALVES : 1u) && status == OK; index++) {
		part.part = parts[index];
		const uint64_t half = record->half_rows, rest = (uint64_t)record->row_count - half;
		const uint64_t rows =
			part.part == EXL3_TCP_FIRST_HALF  ? half :
			part.part == EXL3_TCP_SECOND_HALF ? rest :
							    record->row_count;
		part.pass = 0;
		(void)snprintf(name, sizeof(name), "exl3_tcp_down_%s%s%s",
			       columns, split, residuals);
		if (index == 0) {
			struct exl3_tcp_record whole = part;
			whole.part = EXL3_TCP_WHOLE;
			status = tc_launch_bytes(
				&whole, sizeof(whole), geometry->tcp_module,
				name,
				tc_blocks((pairs + TCP_DOWN_BLOCK_PAIRS - 1u) /
					  TCP_DOWN_BLOCK_PAIRS),
				EXL3_TCP_DOWN_THREADS, 0, backend, card,
				&launches[count++]);
		}
		/* the down GEMM and the combine (the down svh) at the call's down width */
		struct exl3_tcp_record down = part;
		down.bits_x2 = down_bits_x2;
		down.pass = EXL3_TCP_DOWN;
		(void)snprintf(name, sizeof(name),
			       "exl3_tcp_gemm_down_%s_%s%s%s%s", columns,
			       codebook_part, down_width_name, residuals,
			       two_blocks);
		if (status == OK)
			status = tc_launch_bytes(
				&down, sizeof(down), geometry->tcp_module, name,
				tiles * down_column_blocks,
				EXL3_TCP_GEMM_THREADS,
				tcp_shared_bytes(TCP_WIDE_TILES, down_bits_x2),
				backend, card, &launches[count++]);
		down.pass = 0;
		if (status == OK)
			status = tc_launch_bytes(
				&down, sizeof(down), geometry->tcp_module,
				"exl3_tcp_combine",
				(uint32_t)((rows * (geometry->hidden /
						    TCP_COMBINE_SPAN_COLUMNS) +
					    TCP_COMBINE_BLOCK_SPANS - 1u) /
					   TCP_COMBINE_BLOCK_SPANS),
				EXL3_TCP_COMBINE_THREADS, 0, backend, card,
				&launches[count++]);
	}
	if (status == OK) {
		memcpy(launches_out, launches,
		       sizeof(struct kernel_launch) * count);
		*launch_count_out = count;
	}
	return status;
}

result_status exl3_tcp_prepare(
	const struct exl3_tcp_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_MOST_LAUNCHES],
	uint32_t *launch_count_out)
{
	return tcp_prepare(record, geometry, arena_byte_count, backend, card,
			   launches_out, launch_count_out, tc_mul1_entries,
			   EXL3_TCP_DEFAULT_FORM);
}

result_status exl3_tcp_prepare_base(
	const struct exl3_tcp_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_MOST_LAUNCHES],
	uint32_t *launch_count_out)
{
	return tcp_prepare(record, geometry, arena_byte_count, backend, card,
			   launches_out, launch_count_out, tc_mul1_entries,
			   EXL3_TCP_BASE_FORM);
}

result_status exl3_tcp_prepare_hybrid(
	const struct exl3_tcp_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_MOST_LAUNCHES],
	uint32_t *launch_count_out)
{
	return tcp_prepare(record, geometry, arena_byte_count, backend, card,
			   launches_out, launch_count_out, tc_mul1_entries,
			   EXL3_TCP_HYBRID_FORM);
}

result_status exl3_tcp_prepare_entries(
	const struct exl3_tcp_record *record, struct exl3_tc_entries entries,
	enum exl3_tcp_call_form form, const struct exl3_moe_geometry *geometry,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_MOST_LAUNCHES],
	uint32_t *launch_count_out)
{
	return tcp_prepare(record, geometry, arena_byte_count, backend, card,
			   launches_out, launch_count_out, entries, form);
}

result_status exl3_tcp_stats_prepare(
	const struct exl3_tcp_record *record, uint64_t stats_offset,
	uint64_t rows_offset, uint64_t rows_capacity,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch *launch_out)
{
	if (record == NULL || geometry == NULL ||
	    geometry->tcp_module == NULL || backend == NULL ||
	    backend->kernel_prepare == NULL || card == NULL ||
	    launch_out == NULL || record->row_count == 0 ||
	    record->row_count > EXL3_TCP_CHUNK_ROWS ||
	    record->intermediate > EXL3_TCP_STATS_DOWN_COLUMNS)
		return STATUS_INVALID_ARGUMENT;
	const struct tc_region regions[] = {
		{ stats_offset,
		  exl3_tcp_stats_words(geometry->experts, geometry->hidden) *
			  EXL3_TC_WORD_BYTES },
		{ rows_offset,
		  rows_offset == 0 ?
			  0 :
			  EXL3_TCP_ROWS_HEADER_BYTES +
				  rows_capacity *
					  exl3_tcp_row_bytes(
						  geometry->hidden,
						  geometry->routes_per_row) }
	};
	const uint32_t region_count =
		rows_offset != 0 ?
			(uint32_t)(sizeof(regions) / sizeof(regions[0])) :
			1u; /* the sums alone */
	if (!tc_regions_valid(regions, region_count, arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const struct exl3_tcp_stats_record stats = {
		.call = *record,
		.stats_offset = stats_offset,
		.rows_offset = rows_offset,
		.rows_capacity = rows_capacity
	};
	return tc_launch_bytes(&stats, sizeof(stats), geometry->tcp_module,
			       "exl3_tcp_stats",
			       tc_blocks((uint64_t)record->row_count *
					 geometry->routes_per_row),
			       EXL3_TCP_OPERAND_THREADS, 0, backend, card,
			       launch_out);
}

bool exl3_tc_suh_rows_shared(const uint16_t *rows, uint32_t row_count,
			     uint32_t inputs)
{
	if (rows == NULL || row_count == 0 || inputs == 0)
		return false;
	const size_t row_bytes = (size_t)inputs * sizeof(*rows);
	for (uint32_t row = 1; row < row_count; row++)
		if (memcmp(rows, rows + (size_t)row * inputs, row_bytes) != 0)
			return false;
	return true;
}

/* the lane stream's repacking: a launch the gate and up matrices (projections 0 and 1) or the down ones (2) of every
 * expert, a block a band, the band's words in shared memory (EXL3_TC_LANE_BAND_K_TILES rows of tiles) */
#define TC_STREAM_GATE_UP_PROJECTIONS 2u
#define TC_STREAM_DOWN_PROJECTION 2u
result_status exl3_tc_lane_stream_prepare(
	const struct exl3_tc_stream_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch *launch_out)
{
	const bool down = record != NULL &&
			  record->first_projection == TC_STREAM_DOWN_PROJECTION;
	if (record == NULL || geometry == NULL || geometry->tc_module == NULL ||
	    backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || launch_out == NULL ||
	    !tc_intermediate_valid(record->intermediate, geometry) ||
	    !exl3_tc_width_supported(record->bits_x2) ||
	    (record->first_projection != 0 && !down) ||
	    record->projections !=
		    (down ? 1u : TC_STREAM_GATE_UP_PROJECTIONS) ||
	    record->expert_count == 0 ||
	    record->expert_count > geometry->experts)
		return STATUS_INVALID_ARGUMENT;
	const uint32_t inputs = down ? record->intermediate : geometry->hidden,
		       outputs = down ? geometry->hidden : record->intermediate;
	const struct tc_region regions[] = { { record->expert_offsets_offset,
					       (uint64_t)record->expert_count *
						       TCP_EXPERT_MATRICES *
						       sizeof(uint64_t) } };
	const uint64_t blocks = (uint64_t)inputs / EXL3_TC_STREAM_BAND_ROWS *
				record->expert_count * record->projections;
	if (inputs % EXL3_TC_STREAM_BAND_ROWS != 0 ||
	    outputs % (TCP_TILE_COLUMNS * EXL3_TC_LANE_BLOCK_N_TILES) != 0 ||
	    blocks > EXL3_TC_MOST_BLOCKS ||
	    !tc_regions_valid(regions, 1u, arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t band_bytes = EXL3_TC_LANE_BAND_K_TILES *
				    (outputs / TCP_TILE_COLUMNS) *
				    TC_TILE_BYTES_PER_BITS_X2 * record->bits_x2;
	return tc_launch_bytes(record, sizeof(*record), geometry->tc_module,
			       "exl3_tc_lane_stream", (uint32_t)blocks,
			       EXL3_TC_STREAM_THREADS, band_bytes, backend,
			       card, launch_out);
}

#ifdef DIAG_FULL_STEP_ROWS
#define TC_ROWS_REGIONS 3u /* the slots, the hidden rows, the job table */
result_status exl3_tc_rows_prepare(const struct exl3_tc_rows_record *record,
				   const struct exl3_moe_geometry *geometry,
				   uint64_t arena_byte_count,
				   const struct backend_operations *backend,
				   struct device_card *card,
				   struct kernel_launch *launch_out)
{
	if (record == NULL || geometry == NULL ||
	    geometry->tcp_module == NULL || backend == NULL ||
	    backend->kernel_prepare == NULL || card == NULL ||
	    launch_out == NULL || record->row_count == 0 ||
	    record->rows_offset == 0 || record->rows_capacity == 0 ||
	    record->job_capacity >
		    (uint64_t)record->row_count * geometry->routes_per_row)
		return STATUS_INVALID_ARGUMENT;
	const struct tc_region regions[TC_ROWS_REGIONS] = {
		{ record->rows_offset,
		  EXL3_TCP_ROWS_HEADER_BYTES +
			  record->rows_capacity *
				  exl3_tcp_row_bytes(geometry->hidden,
						     geometry->routes_per_row) },
		{ record->hidden_offset, (uint64_t)record->row_count *
						 geometry->hidden *
						 EXL3_TC_BF16_BYTES },
		{ record->jobs_offset,
		  (uint64_t)record->job_capacity *
			  sizeof(struct expert_job_record) }
	};
	if (!tc_regions_valid(regions, TC_ROWS_REGIONS, arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	return tc_launch_bytes(record, sizeof(*record), geometry->tcp_module,
			       "exl3_tc_rows", 1u, EXL3_TCP_OPERAND_THREADS, 0,
			       backend, card, launch_out);
}
#endif
