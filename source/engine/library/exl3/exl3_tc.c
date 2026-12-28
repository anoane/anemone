/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* exl3_tc.c: the five launches of exl3_tc.h. The record's ranges are checked against the arena and each other; the
 * instances follow the pair count (short or long slices), the rank's intermediate, the bit rate, the codebook and the
 * B operand's form (exl3_tc.h struct exl3_tc_entries: the experimental INT8 forms of A4NX), and a split call's down
 * width (the _d<width> operands, activations and down rows, its down products' and combine's records at that width). */
#include "exl3_tc.h"
#include "exl3.h"
#include "engine/library/exl3/exl3_codebooks.h"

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
/* the glue entries' names: a gate/up or down name, "_g" and the activation sums ("xq") */
#define TC_GLUE_NAME_BYTES (TC_NAME_BYTES + 4u)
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
/* integer sums' plain shape (P2-s4: four-slice items, plain int64 stores) from this many rows (the short forms);
 * fewer rows keep the reductions (_sx): the same integers, the same bytes */
#define TC_PLAIN_SUMS_ROWS 4u
/* EXL3_TC_LEAN_P2_TABLE's rows: P2's _sx at TC_TABLE_SX_ROWS (qs3: I11 +1.2..+1.5 % there), the quad spread from
 * TC_TABLE_SPREAD_FIRST rows (qs4a: call r8 -1.05 %) up to TC_TABLE_RANGES_FIRST, the block ranges from there
 * (qs4: call r24 -1.8..-3.3 %) */
#define TC_TABLE_SX_ROWS 2u
#define TC_TABLE_SPREAD_FIRST 8u
#define TC_TABLE_RANGES_FIRST 16u
/* research dcap (L5, EXL3_TC_LEAN_P2_TABLE_DOWN): the down's int64 sums up to this many rows, P2's down from the next
 * (dn against P2's: r8 and r24 3.0 to 6.1 % faster, r64 0.8 to 1.4 % slower). The _dx down stores each place's int64
 * once (a whole intermediate an item, plain stores): nothing to zero, so the table's _s operands serve it */
#define TC_INTEGER_DOWN_MOST_ROWS 26u
/* research (33/34, EXL3_TC_LEAN_P2_TABLE2; qs5, call-fair the judge, call the tie-break): the short rows from
 * TC_PLAIN_SUMS_ROWS take P2's plain gate/up (K2, K2.5; K3 the quad spread: cf -0.4 % against the block ranges, call
 * -0.2..-0.4 % against P2), from TC_TABLE2_MIDDLE_FIRST the quad spread (K2, K2.5) or the block ranges (K3: cf
 * -1.1..-2.0 % against qs and _sqsa), from TC_TABLE2_RANGES_FIRST the quad spread's block ranges (_sqsa: r16 r24 cf
 * -0.6..-1.9 % against a, r8 r12 ties at cf and call -0.1..-1.8 % against qs; 33b: r9-r15 28's quad spread); the long
 * rows the block ranges */
#define TC_TABLE2_MIDDLE_FIRST 6u
#define TC_TABLE2_RANGES_FIRST 8u
/* TABLE2 (33b, qs6c against 28): 28's quad spread again from this many rows up to TC_TABLE_RANGES_FIRST (r12, _sqsa
 * against _sqs: a tie, K3 cf +1.08 % on card 0), and 28's I11 at K3's one row (cf, I11 against _sx: cards 0, 1 and 3
 * -1.36, -0.05 and -0.34 us, card 4 +0.05) */
#define TC_TABLE2_SPREAD_AGAIN_FIRST 9u
/* TABLE2 (33c, qs7lo against 33b, cards 0, 1, 3 and 4: 37's plain block ranges _spa at two and three rows, call
 * -1.1..-1.6 us at two and -4.0..-5.6 at three, cf -0.5..-2.2 and -3.8..-5.8, the same bytes; one row keeps I11, 37's
 * +12..+20 % there) from this many rows under TC_PLAIN_SUMS_ROWS */
#define TC_TABLE2_LOW_RANGES_FIRST 2u
/* EXL3_TC_LEAN_P2_TABLE2_LOW_*: the form under TC_PLAIN_SUMS_ROWS rows, plain (board r3 K2.5: the gate/up 42.56 us,
 * 2.36 us a pair, against 2.09 at r4's block ranges; the call less the gate/up 38.1 us at r3, 38.9 at r4) */
static const uint32_t tc_table2_low_forms[] = {
	EXL3_TC_LEAN_INTEGER_SUMS, EXL3_TC_LEAN_BLOCK_RANGES,
	EXL3_TC_LEAN_QUAD_SPREAD, EXL3_TC_LEAN_SPREAD_RANGES, EXL3_TC_LEAN_FUSED
};
/* EXL3_TC_LEAN_GLUE_OPERANDS: the gate/up forms with a _g entry (TABLE2's to EXL3_TC_GLUE_MOST_ROWS rows) */
#define TC_GLUE_SUMS 5u
static const char *const tc_glue_sums[TC_GLUE_SUMS] = { "q1", "pa", "p", "qs",
							"qsa" };
/* EXL3_TC_LEAN_GLUE_ACTIVATION: the down entries with a _g entry end so (exl3_tc_products_t20_fitq_<width>...) */
#define TC_GLUE_LEAN_DOWN "_i8x2r_b2pl"
/* EXL3_TC_LEAN_P2_TABLE2_DOWN: L5's _dx down at TC_PLAIN_SUMS_ROWS to TC_TABLE2_MIDDLE_FIRST - 1 rows and from
 * TC_TABLE2_RANGES_FIRST to TC_INTEGER_DOWN_MOST_ROWS (qs5a, 30 against 28, call: r4 -1.0..-2.4 %, r8-r24 -0.7..-2.0 %;
 * r1 +4..+11 %, r6 +1.1..+1.6 %) */
/* research (31/32, EXL3_TC_LEAN_P2_TABLE_PREFETCH): the bytes the prefetch blocks put in L2, a kernel's measured time x
 * the gate/up's DRAM rate (nsys13, K2.5 card 0: the gate/up 12.3 MB in 11.9 us, 1.03 TB/s; at 3 rows the spread
 * operands 6.6 us, the activation 7.7 us); _PREFETCH2 TC_PREFETCH_DOUBLE times them */
#define TC_PREFETCH_GATE_UP_BYTES 6800000u
#define TC_PREFETCH_DOWN_BYTES 7900000u
#define TC_PREFETCH_DOUBLE 2u
/* research (I7): a quarter block's threads and the quarter blocks a product block */
#define TC_QUARTER_THREADS 128u
#define TC_QUARTER_BLOCKS 2u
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
/* a decode call's: the jobs, the hidden rows, the workspace and the output; with shared_sum's rows and a layer's one
 * gate and up suh */
#define TC_CALL_REGIONS 4u
#define TC_MOST_REGIONS 6u

/* Whether the entries read the matrices as they lie on the card: the suh at the one place the codebook's kernels know,
 * the lane stream's words by its own k order alone */
static bool tc_order_valid(struct exl3_tc_entries entries)
{
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(entries.codebook);
	return kernels != NULL &&
	       entries.order.suh_last == (kernels->suh_last ? 1u : 0u) &&
	       entries.order.lane_stream ==
		       (entries.k_order == EXL3_TC_LANE_STREAM ? 1u : 0u);
}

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
/* A call's operand module: the wide one at EXL3_FITQ_WIDE_ROTATION (the codebooks that have it), else the base one;
 * NULL where the call or the geometry has none */
static const char *tc_operand_module(struct exl3_tc_entries entries,
				     const char *base, const char *wide)
{
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(entries.codebook);
	return entries.input_rotation == 0 ? base :
	       entries.input_rotation == EXL3_FITQ_WIDE_ROTATION &&
			       kernels != NULL && kernels->wide_rotation ?
					     wide :
					     NULL;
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

/* EXL3_TC_LEAN_P2_TABLE, _DOWN, _PREFETCH(2) and TABLE2(_DOWN): the pointer passes of a call of rows at a width
 * (long: the long forms'); any other: itself */
static uint32_t tc_table_pointer(uint32_t pointer, uint32_t rows, bool is_long,
				 uint32_t bits_x2)
{
	if (pointer >= EXL3_TC_LEAN_P2_TABLE2_LOW_SUMS &&
	    pointer <= EXL3_TC_LEAN_P2_TABLE2_LOW_FUSED) {
		if (!is_long && rows < TC_PLAIN_SUMS_ROWS)
			return tc_table2_low_forms
				[pointer - EXL3_TC_LEAN_P2_TABLE2_LOW_SUMS];
		pointer = EXL3_TC_LEAN_P2_TABLE2; /* TABLE2's rows from there */
	}
	if (pointer == EXL3_TC_LEAN_P2_TABLE2 ||
	    pointer == EXL3_TC_LEAN_P2_TABLE2_DOWN ||
	    pointer == EXL3_TC_LEAN_P2_TABLE2_INTEGER_DOWN) {
		const bool wide = bits_x2 >= EXL3_BITS_X2_K3;
		if (is_long)
			return EXL3_TC_LEAN_BLOCK_RANGES;
		if (rows < TC_PLAIN_SUMS_ROWS)
			return rows >= TC_TABLE2_LOW_RANGES_FIRST ?
				       EXL3_TC_LEAN_BLOCK_RANGES :
				       EXL3_TC_LEAN_QUAD_ONE;
		if (rows < TC_TABLE2_MIDDLE_FIRST)
			return wide ? EXL3_TC_LEAN_QUAD_SPREAD :
				      EXL3_TC_LEAN_INTEGER_SUMS;
		if (rows < TC_TABLE2_RANGES_FIRST)
			return wide ? EXL3_TC_LEAN_BLOCK_RANGES :
				      EXL3_TC_LEAN_QUAD_SPREAD;
		return rows >= TC_TABLE2_SPREAD_AGAIN_FIRST &&
				       rows < TC_TABLE_RANGES_FIRST ?
			       EXL3_TC_LEAN_QUAD_SPREAD :
			       EXL3_TC_LEAN_SPREAD_RANGES;
	}
	if (pointer != EXL3_TC_LEAN_P2_TABLE &&
	    pointer != EXL3_TC_LEAN_P2_TABLE_DOWN &&
	    pointer != EXL3_TC_LEAN_P2_TABLE_PREFETCH &&
	    pointer != EXL3_TC_LEAN_P2_TABLE_PREFETCH2)
		return pointer;
	if (!is_long && rows < TC_PLAIN_SUMS_ROWS)
		return rows == TC_TABLE_SX_ROWS ? EXL3_TC_LEAN_INTEGER_SUMS :
						  EXL3_TC_LEAN_QUAD_ONE;
	return !is_long && rows >= TC_TABLE_SPREAD_FIRST &&
			       rows < TC_TABLE_RANGES_FIRST ?
		       EXL3_TC_LEAN_QUAD_SPREAD :
		       EXL3_TC_LEAN_BLOCK_RANGES;
}

/* EXL3_TC_LEAN_PORT_BANDS (research, the TensorFold port's down arithmetic P4f at every row, batch-invariant
 * after qs17d, whose bands changed a row's bits with the call's rows; P1's FP32 activation, a tie, left out):
 * the down's slice sum rounded once to FP32 in the down (_df) from this many rows on, both widths (qs16: call time
 * lower at 4 to 64 rows, 12 of 12 cells, energy 11; 1 and 2 rows slower, the paired slices halving the down's items),
 * under it in the combine (_s2f) from the slices' own stores: the same value */
#define TC_PORT_DOWN_ROWS 4u
/* EXL3_TC_LEAN_P2_TABLE2: the short lean down's partials staged and stored in whole 16-byte stores (54's _ds, the same
 * bits) from this many rows on, both widths (qs16: call time not slower at 8 to 64 rows, slower at 2 and 4) */
#define TC_DOWN_STASH_ROWS 8u
/* EXL3_TC_LEAN_P2_TABLE2: the short lane activations of plain and quad sums two warps an H128 block (61's _xph / _xqh /
 * _axph / _axqh, the same bits) up to this many rows, both widths (qs19 and qs19b: call time not slower at 1 to 4 rows,
 * slower at 24 and 48 at K2.5) */
#define TC_HALF_ACTIVATION_MOST_ROWS 4u
/* the combine in lane groups (EXL3_TC_COMBINE_TASKS tasks a block, the same bits) from this many rows on, both widths
 * (cg27: call time faster at 8 to 64 rows, slower at 1 and 2: a row's 40 tasks are 10 blocks); fewer rows, or
 * exl3_tc_entries.warp_combine, a warp a route (_w) */
#define TC_GROUP_COMBINE_LEAST_ROWS 8u
/* EXL3_TC_LEAN_PORT_DOWN_* (research P4): the down stores' entries, the wide slice's short down (20 steps a slice) */
#define TC_PORT_DOWN_STEPS 20u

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
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(entries.codebook);
	const char *const operand_module =
		geometry == NULL ?
			NULL :
			tc_operand_module(entries, geometry->tc_module,
					  geometry->tc_wide_module);
	if (record == NULL || geometry == NULL || geometry->tc_module == NULL ||
	    operand_module == NULL || backend == NULL ||
	    backend->kernel_prepare == NULL || card == NULL ||
	    launches_out == NULL || record->row_count == 0 ||
	    !tc_intermediate_valid(record->intermediate, geometry) ||
	    exl3_width_name(record->bits_x2) == NULL ||
	    exl3_width_name(tc_down_bits_x2(record->bits_x2, entries)) ==
		    NULL ||
	    kernels == NULL || forms >= EXL3_TC_CALL_FORMS ||
	    record->job_capacity == 0 || record->pass > EXL3_TC_KEEP_PAIRS ||
	    (record->pass == EXL3_TC_KEEP_PAIRS &&
	     geometry->tc_keep_module == NULL) ||
	    !(record->activation_limit >= 0.0f) ||
	    record->rotation > geometry->most_rotation ||
	    (record->rotation != 0 &&
	     record->intermediate != geometry->wide_slice) ||
	    record->shared_sum > 1u ||
	    (record->gate_up_suh_offset != 0 && entries.order.suh_last == 0u) ||
	    !tc_order_valid(entries) || record->suh_last != 0 ||
	    record->reserved_zero != 0 || entries.form >= EXL3_TC_FORMS ||
	    entries.k_order >= EXL3_TC_K_ORDERS || entries.two_blocks > 1u ||
	    entries.shared_gate_up_rows > EXL3_TC_SHARED_ROWS_SPREAD ||
	    entries.pointer_passes > EXL3_TC_LEAN_P2_TABLE2_PLAIN_ONE_WARP ||
	    ((entries.pointer_passes == EXL3_TC_LEAN_INTEGER_SUMS ||
	      entries.pointer_passes == EXL3_TC_LEAN_INTEGER_DOWN ||
	      entries.pointer_passes == EXL3_TC_LEAN_QUAD ||
	      entries.pointer_passes == EXL3_TC_LEAN_QUAD_SPREAD ||
	      entries.pointer_passes >= EXL3_TC_LEAN_LOAD_NO_ALLOCATE) &&
	     entries.shared_gate_up_rows == 0u) ||
	    entries.activate_ahead > 1u ||
	    (entries.activate_ahead != 0u &&
	     entries.k_order != EXL3_TC_LANE_TILES &&
	     entries.k_order != EXL3_TC_LANE_STREAM) ||
	    (entries.pointer_passes >= EXL3_TC_LEAN_ITEMS &&
	     (!kernels->lane_orders || entries.k_order != EXL3_TC_LANE_STREAM ||
	      entries.two_blocks == 0)))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t down_bits_x2 = tc_down_bits_x2(record->bits_x2, entries);
	if (!exl3_tc_width_supported(record->bits_x2) ||
	    !exl3_tc_width_supported(down_bits_x2))
		return STATUS_UNSUPPORTED; /* K4: the other families */
	/* the codebook's forms; an INT8 form: its base forms (no rotation, not paired), as every form of a codebook
	 * without both slices in a call, and a card's whole experts; a split call: no rotation; the k orders beside the
	 * fragment's: I8X2's, and shared operand rows their lane forms */
	const bool half = entries.form == EXL3_TC_FORM_F16,
		   base_only = !half || !kernels->slices_in_a_call,
		   lanes = entries.k_order == EXL3_TC_LANE_TILES ||
			   entries.k_order == EXL3_TC_LANE_STREAM,
		   whole = tc_is_full(record->intermediate, geometry);
	if (!exl3_codebook_takes(whole ? kernels->whole_forms :
					 kernels->step_forms,
				 entries.form) ||
	    (entries.k_order != EXL3_TC_FRAGMENT_ORDER &&
	     (!kernels->lane_orders || entries.form != EXL3_TC_FORM_I8X2)) ||
	    (down_bits_x2 != record->bits_x2 && record->rotation != 0) ||
	    (base_only && record->rotation != 0) ||
	    ((base_only || whole) && forms == EXL3_TC_PAIRED_FORMS) ||
	    (entries.shared_gate_up_rows != 0 &&
	     (!kernels->lane_orders || !lanes)))
		return STATUS_UNSUPPORTED;
	const uint64_t pairs =
		(uint64_t)record->row_count * geometry->routes_per_row;
	if (pairs > geometry->most_pairs || record->job_capacity > pairs)
		return STATUS_INVALID_ARGUMENT;
	struct tc_region regions[TC_MOST_REGIONS] = {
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
						 EXL3_TC_WORD_BYTES }
	};
	uint32_t region_count = TC_CALL_REGIONS;
	if (record->shared_sum != 0)
		regions[region_count++] =
			(struct tc_region){ record->shared_offset,
					    (uint64_t)record->row_count *
						    geometry->hidden *
						    LINEAR_BFLOAT16_BYTES };
	if (record->gate_up_suh_offset != 0)
		regions[region_count++] =
			(struct tc_region){ record->gate_up_suh_offset,
					    (uint64_t)geometry->hidden *
						    EXL3_HALF_BYTES };
	if (!tc_regions_valid(regions, region_count, arena_byte_count))
		return STATUS_INVALID_ARGUMENT;
	const bool is_long = !short_forms && pairs >= EXL3_TC_LONG_PAIRS;
	const uint32_t rows = record->row_count;
	/* EXL3_TC_LEAN_GLUE_OPERANDS, _ACTIVATION and _BOTH (research I3b, I3a, I3ab): TABLE2's forms and bytes, the
	 * operands in the gate/up launch, the activation in the down's, where glue and glue_activation (below) allow */
	const bool glue_pointer =
		entries.pointer_passes >= EXL3_TC_LEAN_GLUE_OPERANDS &&
		entries.pointer_passes <= EXL3_TC_LEAN_GLUE_BOTH;
	const bool glue_operands_pointer =
		entries.pointer_passes == EXL3_TC_LEAN_GLUE_OPERANDS ||
		entries.pointer_passes == EXL3_TC_LEAN_GLUE_BOTH;
	const bool glue_activation_pointer =
		entries.pointer_passes == EXL3_TC_LEAN_GLUE_ACTIVATION ||
		entries.pointer_passes == EXL3_TC_LEAN_GLUE_BOTH;
	if (glue_pointer)
		entries.pointer_passes = EXL3_TC_LEAN_P2_TABLE2;
	/* EXL3_TC_LEAN_P2_TABLE2_PLAIN_STORES (--fitq_decode_down_stash=0): TABLE2's forms, its down's own stores;
	 * EXL3_TC_LEAN_P2_TABLE2_(PLAIN_)ONE_WARP (--fitq_decode_half_activation=0): its activations one warp a
	 * block */
	const bool one_warp =
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2_ONE_WARP ||
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2_PLAIN_ONE_WARP;
	const bool plain_stores =
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2_PLAIN_STORES ||
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2_PLAIN_ONE_WARP;
	if (plain_stores || one_warp)
		entries.pointer_passes = EXL3_TC_LEAN_P2_TABLE2;
	/* EXL3_TC_LEAN_KEEP_* (research P7): TABLE2's forms, its spread ranges' sums (_sqsak) and / or its staged
	 * down's partials (_dsk) kept in L2 */
	const bool keep_sums = entries.pointer_passes ==
				       EXL3_TC_LEAN_KEEP_SUMS ||
			       entries.pointer_passes == EXL3_TC_LEAN_KEEP_BOTH;
	const bool keep_down = entries.pointer_passes ==
				       EXL3_TC_LEAN_KEEP_DOWN ||
			       entries.pointer_passes == EXL3_TC_LEAN_KEEP_BOTH;
	if (keep_sums || keep_down)
		entries.pointer_passes = EXL3_TC_LEAN_P2_TABLE2;
	/* EXL3_TC_LEAN_HALF_ACTIVATION (research P8): TABLE2's forms, its short lane activations two warps a block at
	 * every row; TABLE2 itself up to TC_HALF_ACTIVATION_MOST_ROWS rows */
	const bool halves_pointer = entries.pointer_passes ==
				    EXL3_TC_LEAN_HALF_ACTIVATION;
	if (halves_pointer)
		entries.pointer_passes = EXL3_TC_LEAN_P2_TABLE2;
	/* EXL3_TC_LEAN_COST_RANGES(_LOW) (research 47/48): TABLE2's forms, its quad spread's ranges by cost;
	 * EXL3_TC_LEAN_BANDS_COST_RANGES(_LOW) the same ranges on PORT_BANDS's forms */
	const bool bands_cost =
		entries.pointer_passes == EXL3_TC_LEAN_BANDS_COST_RANGES ||
		entries.pointer_passes == EXL3_TC_LEAN_BANDS_COST_RANGES_LOW;
	const bool cost_ranges =
		bands_cost ||
		entries.pointer_passes == EXL3_TC_LEAN_COST_RANGES ||
		entries.pointer_passes == EXL3_TC_LEAN_COST_RANGES_LOW;
	const char *const cost_sums =
		entries.pointer_passes == EXL3_TC_LEAN_COST_RANGES ||
				entries.pointer_passes ==
					EXL3_TC_LEAN_BANDS_COST_RANGES ?
			"qsb" :
			"qsc";
	if (cost_ranges)
		entries.pointer_passes = bands_cost ? EXL3_TC_LEAN_PORT_BANDS :
						      EXL3_TC_LEAN_P2_TABLE2;
	const bool halves_band =
		halves_pointer ||
		(entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2 &&
		 !one_warp && rows <= TC_HALF_ACTIVATION_MOST_ROWS);
	/* EXL3_TC_LEAN_PORT_ACTIVATION (research P1): TABLE2's forms with the FP32 activation */
	const bool port_activation = entries.pointer_passes ==
				     EXL3_TC_LEAN_PORT_ACTIVATION;
	/* EXL3_TC_LEAN_PORT_DOWN_* (research P4): TABLE2's forms with the short lean down's stores (_ds, _df, _db;
	 * _BANDS: _df from TC_PORT_DOWN_ROWS rows on, the combine _s2f where the slices store their own); TABLE2 itself
	 * _ds from TC_DOWN_STASH_ROWS rows on */
	const bool port_bands = entries.pointer_passes ==
				EXL3_TC_LEAN_PORT_BANDS;
	const uint32_t port_down =
		entries.pointer_passes >= EXL3_TC_LEAN_PORT_DOWN_STAGED ?
			entries.pointer_passes :
		entries.pointer_passes == EXL3_TC_LEAN_PORT_BANDS &&
				rows >= TC_PORT_DOWN_ROWS ?
			EXL3_TC_LEAN_PORT_DOWN_FLOAT :
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2 &&
				!plain_stores && rows >= TC_DOWN_STASH_ROWS ?
			EXL3_TC_LEAN_PORT_DOWN_STAGED :
			0u;
	if (entries.pointer_passes >= EXL3_TC_LEAN_PORT_ACTIVATION)
		entries.pointer_passes = EXL3_TC_LEAN_P2_TABLE2;
	const bool table_down =
		(entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE_DOWN &&
		 rows <= TC_INTEGER_DOWN_MOST_ROWS) ||
		(entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2_DOWN &&
		 ((rows >= TC_PLAIN_SUMS_ROWS &&
		   rows < TC_TABLE2_MIDDLE_FIRST) ||
		  (rows >= TC_TABLE2_RANGES_FIRST &&
		   rows <= TC_INTEGER_DOWN_MOST_ROWS))) ||
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2_INTEGER_DOWN;
	/* EXL3_TC_LEAN_P2_TABLE2_LOW_*, and TABLE2's from TC_TABLE2_LOW_RANGES_FIRST rows: plain under
	 * TC_PLAIN_SUMS_ROWS rows too */
	const bool table2 =
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2 ||
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2_DOWN ||
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE2_INTEGER_DOWN;
	const bool low_plain =
		!is_long && rows < TC_PLAIN_SUMS_ROWS &&
		((entries.pointer_passes >= EXL3_TC_LEAN_P2_TABLE2_LOW_SUMS &&
		  entries.pointer_passes <= EXL3_TC_LEAN_P2_TABLE2_LOW_FUSED) ||
		 (table2 && rows >= TC_TABLE2_LOW_RANGES_FIRST));
	const uint32_t prefetch_scale =
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE_PREFETCH ?
			1u :
		entries.pointer_passes == EXL3_TC_LEAN_P2_TABLE_PREFETCH2 ?
			TC_PREFETCH_DOUBLE :
			0u;
	entries.pointer_passes = tc_table_pointer(entries.pointer_passes, rows,
						  is_long, record->bits_x2);
	const bool mixed = record->rotation != 0;
	const bool paired = forms == EXL3_TC_PAIRED_FORMS && !mixed;
	/* the products' rings: a step of TC_COLUMN_TILES tiles at the pass's width (gate/up the record's, down the
	 * call's down width); lane tiles load to registers, no ring */
	const bool lane_tiles = lanes;
	/* two_blocks: the lane stream's products _i8x2r_b2, two blocks a multiprocessor like the ring forms */
	const bool two_blocks = entries.k_order == EXL3_TC_LANE_STREAM &&
				entries.two_blocks != 0;
	const uint32_t product_blocks = entries.product_blocks != 0 ?
						entries.product_blocks :
					((kernels->half_one_block && half) ||
					 lane_tiles) && !two_blocks ?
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
	const char *const codebook_part = kernels->part;
	const char *const form_products = tc_form_products[entries.form],
			  *const form_operands = tc_form_operands[entries.form];
	char operands[TC_NAME_BYTES], gate_up[TC_NAME_BYTES],
		activation[TC_NAME_BYTES], down_name[TC_NAME_BYTES],
		combine_name[TC_NAME_BYTES], split[TC_SPLIT_BYTES];
	tc_split_part(record->bits_x2, down_bits_x2, split);
	/* the natural k order's products _i8x2n; lane tiles' products, operands and activation _i8x2l (their operand
	 * bytes in the natural k order), the lane stream's products _i8x2r (two blocks _i8x2r_b2, at running pointers
	 * _i8x2r_b2p, with lean items _i8x2r_b2pl); A4NX's I8X2 at running pointers _i8x2p */
	const bool ring_pointers = kernels->ring_pointers &&
				   entries.form == EXL3_TC_FORM_I8X2 &&
				   entries.pointer_passes != 0;
	const char *const order =
		entries.k_order == EXL3_TC_NATURAL_ORDER ? "n" :
		two_blocks ? (entries.pointer_passes >= EXL3_TC_LEAN_ITEMS ?
				      "r_b2pl" :
			      entries.pointer_passes != 0 ? "r_b2p" :
							    "r_b2") :
		entries.k_order == EXL3_TC_LANE_STREAM ? "r" :
		lane_tiles			       ? "l" :
		ring_pointers			       ? "p" :
							 "";
	const char *const operand_order = lane_tiles ? "l" : "";
	/* shared gate/up operand rows: the operands' and gate/up products' _s entries (exl3_tc_entries) */
	const char *const shared = entries.shared_gate_up_rows != 0 ? "_s" : "";
	/* integer sums (EXL3_TC_LEAN_INTEGER_SUMS): the _sx operands and gate/up, _x activations (a group's sums) */
	const bool integer =
		entries.pointer_passes == EXL3_TC_LEAN_INTEGER_SUMS ||
		entries.pointer_passes == EXL3_TC_LEAN_INTEGER_DOWN ||
		entries.pointer_passes == EXL3_TC_LEAN_QUAD ||
		entries.pointer_passes == EXL3_TC_LEAN_QUAD_SPREAD ||
		entries.pointer_passes >= EXL3_TC_LEAN_LOAD_NO_ALLOCATE;
	/* EXL3_TC_LEAN_INTEGER_DOWN (EXL3_TC_LEAN_P2_TABLE_DOWN and _TABLE2_DOWN at their rows, _TABLE2_INTEGER_DOWN at
	 * every row): the down's _dx products and the combine's _x */
	const bool integer_down = entries.pointer_passes ==
					  EXL3_TC_LEAN_INTEGER_DOWN ||
				  table_down;
	/* EXL3_TC_LEAN_PAIRED_DOWN: the short down's two-slice items, _d2 */
	const bool paired_down =
		entries.pointer_passes == EXL3_TC_LEAN_PAIRED_DOWN && !is_long;
	const char *const shared_sums = integer ? "x" : "";
	/* P2-s4: the short shared forms from TC_PLAIN_SUMS_ROWS rows: the _s operands (nothing to zero), the gate/up
	 * _sp and the _xp activations. P2-long2: every long shared form the same way (a scale group's two slices an
	 * item, its int64 at the group's first slice: the long _x activation's sums as they were) */
	/* EXL3_TC_LEAN_QUAD_ONE: the short shared calls under TC_PLAIN_SUMS_ROWS rows the quad of one-slice items, _sq1
	 * (the plain planes, _s operands and _xp activations) */
	const bool quad_one = integer && entries.shared_gate_up_rows != 0 &&
			      !is_long &&
			      entries.pointer_passes == EXL3_TC_LEAN_QUAD_ONE &&
			      record->row_count < TC_PLAIN_SUMS_ROWS;
	const bool plain =
		(integer && entries.shared_gate_up_rows != 0 &&
		 (is_long || record->row_count >= TC_PLAIN_SUMS_ROWS ||
		  low_plain)) ||
		quad_one;
	/* EXL3_TC_LEAN_QUAD: the short plain forms' items of an output set in a block quarter, _sq and _xq;
	 * EXL3_TC_LEAN_QUAD_SPREAD: _sqs and _xq */
	const bool spread_no_store = entries.pointer_passes ==
				     EXL3_TC_LEAN_SPREAD_RANGES_NO_STORE;
	const bool quad =
		plain && !is_long &&
		(entries.pointer_passes == EXL3_TC_LEAN_QUAD ||
		 entries.pointer_passes == EXL3_TC_LEAN_QUAD_SPREAD ||
		 entries.pointer_passes == EXL3_TC_LEAN_FUSED ||
		 entries.pointer_passes == EXL3_TC_LEAN_SPREAD_RANGES ||
		 spread_no_store);
	const bool quad_spread =
		quad && (entries.pointer_passes == EXL3_TC_LEAN_QUAD_SPREAD ||
			 entries.pointer_passes == EXL3_TC_LEAN_SPREAD_RANGES ||
			 spread_no_store);
	/* EXL3_TC_LEAN_SPREAD_RANGES: the quad spread's _sqsa; _SPREAD_RANGES_NO_STORE: _sqsaz */
	const bool spread_ranges =
		quad && (entries.pointer_passes == EXL3_TC_LEAN_SPREAD_RANGES ||
			 spread_no_store);
	/* EXL3_TC_LEAN_LOAD_NO_ALLOCATE on (EXL3_TC_LEAN_FUSED, _COMBINE and _QUAD_ONE aside): the plain gate/up's load
	 * forms, _spn, _spf, _spd, _spc, _spe, _spl, _spb; I13 / I12's _spa, _spaf, _spg, _sph; _spaz, _spas */
	static const char *const load_sums[] = {
		"pn", "pf",  "pd", "pc", "",   "pe",  "pl", "pb", "",	 "",
		"pa", "paf", "pg", "ph", "pw", "pwa", "",   "pz", "paz", "pas"
	};
	const bool wide_store = entries.pointer_passes ==
				EXL3_TC_LEAN_RANGES_WIDE_STORE;
	const bool load_form =
		plain &&
		((entries.pointer_passes >= EXL3_TC_LEAN_LOAD_NO_ALLOCATE &&
		  entries.pointer_passes <= EXL3_TC_LEAN_RANGES_GLOBAL_STORE) ||
		 wide_store) &&
		entries.pointer_passes != EXL3_TC_LEAN_DOWN_PREFETCH &&
		entries.pointer_passes != EXL3_TC_LEAN_FUSED &&
		entries.pointer_passes != EXL3_TC_LEAN_COMBINE &&
		entries.pointer_passes != EXL3_TC_LEAN_QUAD_ONE;
	/* the wide input rotation: the operands a launch of their own (the wide module's), none of the research forms
	 * that fuse, combine or prefetch them */
	const bool wide = entries.input_rotation != 0;
	/* EXL3_TC_LEAN_FUSED: the quad's short shared calls of one width (no split), not keeping pairs: _sf operands,
	 * _sqf gate/up, the empty activation */
	const bool fused =
		quad && !wide && entries.pointer_passes == EXL3_TC_LEAN_FUSED &&
		split[0] == '\0' && record->pass != EXL3_TC_KEEP_PAIRS;
	/* EXL3_TC_LEAN_COMBINE: a whole call's (no split), not keeping pairs, at the down's t20 or t40 (the _c
	 * entries'): the _sc/_sxc operands, the down's _c, the empty combine */
	const bool combine = entries.pointer_passes == EXL3_TC_LEAN_COMBINE &&
			     !wide && split[0] == '\0' &&
			     record->pass != EXL3_TC_KEEP_PAIRS && !mixed &&
			     down_steps == (is_long ? TC_GATE_UP_LONG_STEPS :
						      TC_GATE_UP_SHORT_STEPS);
	/* EXL3_TC_LEAN_QUARTER_BLOCKS and _RANGES: the plain gate/up's _spw / _spwa in TC_QUARTER_THREADS-thread
	 * blocks, TC_QUARTER_BLOCKS of them a product block; EXL3_TC_LEAN_DOWN_PREFETCH: the lean down's _f */
	const bool quarter_blocks =
		load_form &&
		(entries.pointer_passes == EXL3_TC_LEAN_QUARTER_BLOCKS ||
		 entries.pointer_passes == EXL3_TC_LEAN_QUARTER_RANGES);
	const bool down_prefetch =
		entries.pointer_passes == EXL3_TC_LEAN_DOWN_PREFETCH && !mixed;
	const char *const
		operand_sums = fused ? "f" :
			       plain ? "" :
				       shared_sums,
		*const product_sums =
			load_form && wide_store ? "paw" :
			load_form ? load_sums[entries.pointer_passes -
					      EXL3_TC_LEAN_LOAD_NO_ALLOCATE] :
			fused	  ? "qf" :
			spread_ranges ? (spread_no_store ? "qsaz" :
					 cost_ranges	 ? cost_sums :
					 keep_sums	 ? "qsak" :
							   "qsa") :
			quad_spread   ? "qs" :
			quad	      ? "q" :
			quad_one      ? "q1" :
			plain	      ? "p" :
					shared_sums,
		*const activation_sums = quad		   ? "xq" :
					 plain && !is_long ? "xp" :
							     shared_sums;
	/* EXL3_TC_KEEP_PAIRS: the operands' _k entries (the pair table kept), the keep-pairs module's;
	 * EXL3_TC_SHARED_ROWS_SPREAD: the shared rows over EXL3_TC_SPREAD_PARTS CTAs a row, _o8 (the base module's;
	 * the integer sums' zeroing _sx operands too: _sx_o8) */
	const bool keep_pairs = record->pass == EXL3_TC_KEEP_PAIRS;
	const bool spread =
		entries.shared_gate_up_rows == EXL3_TC_SHARED_ROWS_SPREAD &&
		record->row_count <= EXL3_TC_SPREAD_MOST_ROWS && !keep_pairs;
	/* EXL3_TC_LEAN_P2_TABLE_PREFETCH(2): the short spread lane calls of integer sums at one width (not mixed, fused
	 * or combined): the operands' _o8_pf and the activation's _pf, their prefetch blocks after their own */
	const bool prefetch = prefetch_scale != 0u && !wide && spread &&
			      !is_long && !mixed && split[0] == '\0' &&
			      lane_tiles && entries.form == EXL3_TC_FORM_I8X2 &&
			      integer && !fused && !combine;
	const uint32_t gate_up_prefetch_blocks =
			       prefetch ? (TC_PREFETCH_GATE_UP_BYTES *
						   prefetch_scale +
					   EXL3_TC_PREFETCH_BLOCK_BYTES - 1u) /
						  EXL3_TC_PREFETCH_BLOCK_BYTES :
					  0u,
		       down_prefetch_blocks =
			       prefetch ? (TC_PREFETCH_DOWN_BYTES *
						   prefetch_scale +
					   EXL3_TC_PREFETCH_BLOCK_BYTES - 1u) /
						  EXL3_TC_PREFETCH_BLOCK_BYTES :
					  0u;
	(void)snprintf(operands, sizeof(operands),
		       "exl3_tc_operands_%s%s%s%s%s%s%s%s%s%s%s",
		       is_long ? "long" : "short", mixed ? "_m" : "", split,
		       form_operands, operand_order, shared, operand_sums,
		       combine ? "c" : "", spread ? "_o8" : "",
		       prefetch ? "_pf" : "", keep_pairs ? "_k" : "");
	(void)snprintf(gate_up, sizeof(gate_up),
		       "exl3_tc_products_t%u%s_%s%s%s%s%s%s%s",
		       is_long ? TC_GATE_UP_LONG_STEPS : TC_GATE_UP_SHORT_STEPS,
		       paired ? "x2" : "", codebook_part, bits,
		       mixed ? "_m" : "", form_products, order, shared,
		       product_sums);
	/* EXL3_TC_LEAN_PORT_ACTIVATION (research P1): the short lane activations of plain or quad sums at one width in
	 * FP32, _xpf / _xqf */
	const bool fp32_activation =
		port_activation && !is_long && !mixed && split[0] == '\0' &&
		lane_tiles && entries.form == EXL3_TC_FORM_I8X2 && !prefetch &&
		(strcmp(activation_sums, "xp") == 0 ||
		 strcmp(activation_sums, "xq") == 0);
	/* EXL3_TC_LEAN_HALF_ACTIVATION (research P8) and TABLE2's band: those (any split width, no prefetch) in two
	 * warps a block, _xph / _xqh */
	const bool halves_activation =
		halves_band && !is_long && !mixed && lane_tiles &&
		entries.form == EXL3_TC_FORM_I8X2 && !prefetch &&
		(strcmp(activation_sums, "xp") == 0 ||
		 strcmp(activation_sums, "xq") == 0);
	(void)snprintf(
		activation, sizeof(activation),
		"exl3_tc_activate_s%u_%c%u%s%s%s%s%s%s%s",
		is_long ? TC_GATE_UP_LONG_SLICES : EXL3_TC_GATE_UP_SLICES,
		mixed ? 'm' : 'i', record->intermediate, split, form_operands,
		operand_order,
		entries.activate_ahead != 0u && pairs <= TC_AHEAD_PAIRS ? "_a" :
		integer							? "_" :
									  "",
		activation_sums,
		fp32_activation	  ? "f" :
		halves_activation ? "h" :
				    "",
		prefetch ? "_pf" : "");
	if (mixed)
		(void)snprintf(down_name, sizeof(down_name),
			       "exl3_tc_products_t%un%u_%s%s", down_steps,
			       narrow_steps, codebook_part, bits);
	else
		(void)snprintf(down_name, sizeof(down_name),
			       "exl3_tc_products_t%u%s_%s%s%s%s%s", down_steps,
			       paired ? "x2" : "", codebook_part, down_bits,
			       form_products, order,
			       integer_down  ? "_dx" :
			       paired_down   ? "_d2" :
			       combine	     ? "_c" :
			       down_prefetch ? "_f" :
					       "");
	/* EXL3_TC_LEAN_PORT_DOWN_* (research P4): the short lean down (no suffix) at TC_PORT_DOWN_STEPS takes its _ds
	 * (EXL3_TC_LEAN_KEEP_DOWN: _dsk), _df or _db entry; the sums' combine reads one value a route output (_s1,
	 * _s1_b) */
	const size_t lean_down_length = strlen(down_name),
		     lean_suffix_length = strlen(TC_GLUE_LEAN_DOWN);
	const bool port_down_form =
		port_down != 0u && !is_long && !mixed &&
		down_steps == TC_PORT_DOWN_STEPS &&
		lean_down_length > lean_suffix_length &&
		strcmp(down_name + lean_down_length - lean_suffix_length,
		       TC_GLUE_LEAN_DOWN) == 0;
	if (port_down_form)
		(void)snprintf(down_name + lean_down_length,
			       sizeof(down_name) - lean_down_length, "%s",
			       port_down == EXL3_TC_LEAN_PORT_DOWN_STAGED ?
				       (keep_down ? "_dsk" : "_ds") :
			       port_down == EXL3_TC_LEAN_PORT_DOWN_FLOAT ?
				       "_df" :
				       "_db");
	const bool port_down_sums = port_down_form &&
				    port_down != EXL3_TC_LEAN_PORT_DOWN_STAGED;
	/* EXL3_TC_LEAN_GLUE_OPERANDS (research I3b): the short spread calls of one width up to EXL3_TC_GLUE_MOST_ROWS
	 * rows at two blocks a multiprocessor in TABLE2's gate/up forms there take the gate/up's _g entry (its first
	 * blocks run the operands) and an empty operands' launch, where the card holds the _g grid at once
	 * (backend kernel_resident_blocks) */
	const bool glue_call =
		glue_pointer && !wide && spread && !is_long && !mixed &&
		split[0] == '\0' && two_blocks && !quarter_blocks && !paired &&
		rows <= EXL3_TC_GLUE_MOST_ROWS && kernels->lane_orders &&
		backend->kernel_resident_blocks != NULL;
	bool glue_form = false;
	for (uint32_t sums = 0; sums < TC_GLUE_SUMS; sums++)
		glue_form = glue_form ||
			    strcmp(product_sums, tc_glue_sums[sums]) == 0;
	bool glue = glue_call && glue_operands_pointer && glue_form;
	/* EXL3_TC_LEAN_GLUE_ACTIVATION (research I3a): the lean down (no suffix) of the wide slice after the _xp or
	 * _xq activations takes its _gxp / _gxq entry, the activation's launch empty, where the card holds its grid at
	 * once */
	const size_t down_length = strlen(down_name),
		     lean_length = strlen(TC_GLUE_LEAN_DOWN);
	bool glue_activation = glue_call && glue_activation_pointer && !fused &&
			       !prefetch &&
			       record->intermediate == geometry->wide_slice &&
			       down_length > lean_length &&
			       strcmp(down_name + down_length - lean_length,
				      TC_GLUE_LEAN_DOWN) == 0 &&
			       (strcmp(activation_sums, "xp") == 0 ||
				strcmp(activation_sums, "xq") == 0);
	struct kernel_launch launches[EXL3_TC_LAUNCHES];
	/* the operands take the call's pass (EXL3_TC_KEEP_PAIRS: their _k entry), the others their own */
	struct exl3_tc_record kept = *record;
	kept.suh_last = entries.order.suh_last;
	struct exl3_tc_record call = kept, down = kept;
	call.pass = 0u;
	down.pass = 1u;
	down.bits_x2 = down_bits_x2;
	/* GNmac's geometry: an operand block a (pair, projection) behind block 0 (shared operand rows: a row), an
	 * activation block a pair */
	const uint64_t operand_items =
		spread ? (uint64_t)record->row_count * EXL3_TC_SPREAD_PARTS :
		entries.shared_gate_up_rows != 0 ? record->row_count :
						   pairs * EXL3_TC_PROJECTIONS;
	result_status status = OK;
	if (glue) {
		char glue_name[TC_GLUE_NAME_BYTES];
		(void)snprintf(glue_name, sizeof(glue_name), "%s_g", gate_up);
		uint32_t resident = 0u;
		status = tc_launch(&call, geometry->tc_module, glue_name,
				   product_blocks, EXL3_TC_PRODUCT_THREADS,
				   products_shared_bytes, backend, card,
				   &launches[TC_GATE_UP_LAUNCH]);
		glue = status == OK &&
		       backend->kernel_resident_blocks(
			       card, launches[TC_GATE_UP_LAUNCH].kernel,
			       EXL3_TC_PRODUCT_THREADS, products_shared_bytes,
			       &resident) == OK &&
		       resident >= product_blocks;
		if (glue)
			status = tc_launch(&call, geometry->tc_module,
					   "exl3_tc_fused_none", 1u,
					   LINEAR_THREADS_PER_WARP, 0, backend,
					   card, &launches[TC_OPERANDS_LAUNCH]);
		else
			status = OK;
	}
	if (status == OK && !glue)
		status = tc_launch(
			&kept,
			keep_pairs && !wide ? geometry->tc_keep_module :
					      operand_module,
			operands,
			1u + (uint32_t)operand_items + gate_up_prefetch_blocks,
			spread ? EXL3_TC_SPREAD_THREADS :
				 EXL3_TC_OPERAND_THREADS,
			0, backend, card, &launches[TC_OPERANDS_LAUNCH]);
	if (status == OK && !glue)
		status = tc_launch(&call, geometry->tc_module, gate_up,
				   quarter_blocks ?
					   product_blocks * TC_QUARTER_BLOCKS :
					   product_blocks,
				   quarter_blocks ? TC_QUARTER_THREADS :
						    EXL3_TC_PRODUCT_THREADS,
				   products_shared_bytes, backend, card,
				   &launches[TC_GATE_UP_LAUNCH]);
	if (status == OK && glue_activation) {
		char glue_down[TC_GLUE_NAME_BYTES];
		(void)snprintf(glue_down, sizeof(glue_down), "%s_g%s",
			       down_name, activation_sums);
		uint32_t resident = 0u;
		status = tc_launch(&down, geometry->tc_module, glue_down,
				   product_blocks, EXL3_TC_PRODUCT_THREADS,
				   down_shared_bytes, backend, card,
				   &launches[TC_DOWN_LAUNCH]);
		glue_activation = status == OK &&
				  backend->kernel_resident_blocks(
					  card, launches[TC_DOWN_LAUNCH].kernel,
					  EXL3_TC_PRODUCT_THREADS,
					  down_shared_bytes, &resident) == OK &&
				  resident >= product_blocks;
		if (glue_activation)
			status = tc_launch(&call, geometry->tc_module,
					   "exl3_tc_fused_none", 1u,
					   LINEAR_THREADS_PER_WARP, 0, backend,
					   card,
					   &launches[TC_ACTIVATION_LAUNCH]);
		else
			status = OK;
	}
	if (status == OK && !glue_activation)
		status = tc_launch(
			&call, geometry->tc_module,
			fused ? "exl3_tc_fused_none" : activation,
			fused ? 1u :
				(pairs < EXL3_TC_ACTIVATE_GRID ?
					 (uint32_t)pairs :
					 EXL3_TC_ACTIVATE_GRID) +
					down_prefetch_blocks,
			fused ? LINEAR_THREADS_PER_WARP :
				LINEAR_THREADS_PER_WARP *
					(record->intermediate / TC_TRANSFORM) *
					(halves_activation ?
						 EXL3_TC_HALVES_WARPS :
						 1u),
			0, backend, card, &launches[TC_ACTIVATION_LAUNCH]);
	if (status == OK && !glue_activation)
		status = tc_launch(&down, geometry->tc_module, down_name,
				   product_blocks, EXL3_TC_PRODUCT_THREADS,
				   down_shared_bytes, backend, card,
				   &launches[TC_DOWN_LAUNCH]);
	if (status == OK && combine)
		status = tc_launch(&call, geometry->tc_module,
				   "exl3_tc_fused_none", 1u,
				   LINEAR_THREADS_PER_WARP, 0, backend, card,
				   &launches[TC_COMBINE_LAUNCH]);
	else if (status == OK) {
		/* (row, H128 block) tasks a block: EXL3_TC_COMBINE_TASKS in lane groups, one a warp a route (_w) */
		const bool warp_combine = entries.warp_combine ||
					  record->row_count <
						  TC_GROUP_COMBINE_LEAST_ROWS;
		const uint32_t tasks = warp_combine ? 1u :
						      EXL3_TC_COMBINE_TASKS;
		(void)snprintf(
			combine_name, sizeof(combine_name), "%s%s",
			integer_down ? (is_long ? "exl3_tc_combine_s1_x" :
						  "exl3_tc_combine_s2_x") :
			port_down_sums && port_down ==
						  EXL3_TC_LEAN_PORT_DOWN_BF16 ?
				       "exl3_tc_combine_s1_b" :
			is_long || port_down_sums ? "exl3_tc_combine_s1" :
			port_bands		  ? "exl3_tc_combine_s2f" :
						    "exl3_tc_combine_s2",
			warp_combine ? "_w" : "");
		status = tc_launch(
			&call, geometry->tc_module, combine_name,
			tc_blocks(((uint64_t)record->row_count *
					   (geometry->hidden / TC_TRANSFORM) +
				   tasks - 1u) /
				  tasks),
			EXL3_TC_COMBINE_THREADS,
			(uint32_t)(warp_combine ?
					   geometry->routes_per_row *
						   (TC_TRANSFORM *
							    sizeof(double) +
						    sizeof(double) +
						    sizeof(int)) :
					   (size_t)EXL3_TC_COMBINE_TASKS *
						   geometry->routes_per_row *
						   TC_TRANSFORM *
						   sizeof(double)),
			backend, card, &launches[TC_COMBINE_LAUNCH]);
	}
	if (status == OK)
		memcpy(launches_out, launches, sizeof(launches));
	return status;
}

/* mul1 with FP16: the entries of every call before A4NX */
static const struct exl3_tc_entries tc_mul1_entries = {
	.codebook = EXL3_CODEBOOK_MUL1,
	.form = EXL3_TC_FORM_F16
};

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
/* the parts of `rows` rows a route tile falls into (the INT8 products' items) */
static uint32_t tcp_tile_parts(uint32_t rows)
{
	return (EXL3_TCP_TILE_ROWS + rows - 1u) / rows;
}
/* operand_bytes: a stage's operand rows (mul1's INT8 rows half the FP16 ones') */
static uint32_t tcp_shared_bytes(uint32_t operand_bytes,
				 uint32_t tiles_per_warp, uint32_t bits_x2)
{
	return TCP_STAGES *
	       (operand_bytes + TCP_K_STEPS * TCP_GEMM_WARPS * tiles_per_warp *
					TC_TILE_BYTES_PER_BITS_X2 * bits_x2);
}

/* Whether a prompt's INT8 operands go with the trellis as it lies on the card: the stored planes' with the words as
 * stored, the stream's with the repacked words and a gate/up operand row a row */
static bool tcp_planes_valid(enum exl3_prompt_planes planes, uint32_t k_order,
			     uint32_t shared_gate_up_rows)
{
	const bool stream = k_order == EXL3_TC_LANE_STREAM;
	return planes == EXL3_PROMPT_STORED_PLANES ?
		       !stream :
		       planes == EXL3_PROMPT_STREAM_PLANES && stream &&
			       shared_gate_up_rows != 0;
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
	const struct exl3_codebook_kernels *const kernels =
		exl3_codebook_kernels_of(entries.codebook);
	if (record == NULL || geometry == NULL ||
	    geometry->tcp_module == NULL || kernels == NULL ||
	    tc_operand_module(entries, geometry->tcp_module,
			      geometry->tcp_wide_module) == NULL ||
	    backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || launches_out == NULL || launch_count_out == NULL ||
	    record->row_count == 0 || record->row_count > EXL3_TCP_CHUNK_ROWS ||
	    !tc_intermediate_valid(record->intermediate, geometry) ||
	    exl3_width_name(record->bits_x2) == NULL || record->pass != 0 ||
	    exl3_width_name(tc_down_bits_x2(record->bits_x2, entries)) ==
		    NULL ||
	    (entries.form != EXL3_TC_FORM_F16 &&
	     entries.form != EXL3_TC_FORM_I8X2) ||
	    form >= EXL3_TCP_CALL_FORMS ||
	    entries.k_order >= EXL3_TC_K_ORDERS ||
	    (entries.form == EXL3_TC_FORM_I8X2 &&
	     !tcp_planes_valid(kernels->prompt_planes, entries.k_order,
			       record->shared_gate_up_rows)) ||
	    (entries.k_order == EXL3_TC_LANE_STREAM && !kernels->lane_orders) ||
	    record->rotation > geometry->most_rotation ||
	    (record->rotation != 0 &&
	     record->intermediate != geometry->wide_slice) ||
	    !(record->activation_limit >= 0.0f) ||
	    record->half_rows >= record->row_count || record->part != 0 ||
	    record->two_blocks > 1u || record->operand_residuals > 1u ||
	    record->shared_gate_up_rows > 1u ||
	    (record->shared_gate_up_rows != 0 && !kernels->lane_orders) ||
	    (record->gate_up_suh_offset != 0 && entries.order.suh_last == 0u) ||
	    !tc_order_valid(entries) || record->suh_last != 0 ||
	    record->reserved_zero != 0 ||
	    (record->cone_layer != 0 &&
	     (record->cone_layer < geometry->cone_first_layer ||
	      record->cone_layer >= geometry->layers)))
		return STATUS_INVALID_ARGUMENT;
	const uint32_t down_bits_x2 = tc_down_bits_x2(record->bits_x2, entries);
	if (!exl3_tc_width_supported(record->bits_x2) ||
	    !exl3_tc_width_supported(down_bits_x2))
		return STATUS_UNSUPPORTED;
	/* the full intermediate: FP16 GEMMs at one block a multiprocessor, where the codebook has whole experts; a
	 * split call: no rotation; INT8 products, the lane stream, and a codebook without both slices in a call: their
	 * base forms */
	const bool full = tc_is_full(record->intermediate, geometry);
	if ((full && (kernels->whole_forms == 0 || record->two_blocks != 0 ||
		      record->rotation != 0)) ||
	    (down_bits_x2 != record->bits_x2 && record->rotation != 0) ||
	    ((!kernels->slices_in_a_call || entries.form != EXL3_TC_FORM_F16 ||
	      entries.k_order == EXL3_TC_LANE_STREAM) &&
	     record->rotation != 0) ||
	    kernels->step_forms == 0) /* a codebook of no kernels */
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
						 EXL3_TC_WORD_BYTES },
		/* the last: none without a layer's one gate and up suh */
		{ record->gate_up_suh_offset,
		  (uint64_t)geometry->hidden * EXL3_HALF_BYTES }
	};
	const uint32_t region_count =
		(uint32_t)(sizeof(regions) / sizeof(regions[0])) -
		(record->gate_up_suh_offset != 0 ? 0u : 1u);
	/* cone_layer: the route reads the step's rows (a step area or a view's: no alignment beyond the area's) */
	const uint64_t step_bytes =
		STEP_BLOCK_BYTES_VALUE +
		(uint64_t)record->row_count * STEP_ROW_BYTES_VALUE;
	if (!tc_regions_valid(regions, region_count, arena_byte_count) ||
	    (record->cone_layer != 0 &&
	     (record->step_offset > arena_byte_count ||
	      step_bytes > arena_byte_count - record->step_offset)))
		return STATUS_INVALID_ARGUMENT;
	/* I8X2, its own operand rows and products: FITQ's lane stream with a gate/up operand row a row
	 * (kernel_exl3_tcp_lanes.cuh), gate and up in one launch at every row count; mul1's natural trellis
	 * (kernel_exl3_tcp_mul1.cuh) in the FP16 base forms' launches and items */
	const bool int8 = entries.form == EXL3_TC_FORM_I8X2;
	const bool lanes = int8 &&
			   kernels->prompt_planes == EXL3_PROMPT_STREAM_PLANES;
	const bool joint = record->row_count <= EXL3_TCP_JOINT_ROWS || lanes;
	const bool i640 = record->intermediate == EXL3_TC_WIDE_INTERMEDIATE,
		   mixed = record->rotation != 0;
	const bool h640 = i640 && !mixed && !int8 &&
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
		(lanes ? EXL3_TCP_LANE_WARP_COLUMNS * EXL3_TCP_LANE_DOWN_WARPS :
			 TCP_TILE_COLUMNS * TCP_GEMM_WARPS * TCP_WIDE_TILES);
	const uint32_t operand_stage_bytes =
		TCP_OPERAND_STAGE_BYTES / (int8 ? EXL3_HALF_BYTES : 1u);
	char name[TC_NAME_BYTES], split[TC_SPLIT_BYTES];
	const char *const width_name = exl3_width_name(record->bits_x2),
			  *const down_width_name =
				  exl3_width_name(down_bits_x2);
	const char *const codebook_part = kernels->part;
	tc_split_part(record->bits_x2, down_bits_x2, split);
	char columns[TC_COLUMNS_BYTES];
	(void)snprintf(columns, sizeof(columns), "%c%u", mixed ? 'm' : 'i',
		       record->intermediate);
	struct kernel_launch launches[EXL3_TCP_MOST_LAUNCHES];
	uint32_t count = 0;
	struct exl3_tcp_record part = *record;
	part.suh_last = entries.order.suh_last;
	/* the prefill reads the trellis the decode's k order left: the lane stream's repacked words (the other orders
	 * the natural words) */
	part.lane_stream = entries.k_order == EXL3_TC_LANE_STREAM ? 1u : 0u;
	/* operand_residuals: FITQ's operand launches write each row's centre residual, its GEMMs' _rs forms read it
	 * (the same bits); the other codebooks sum no row */
	const bool row_residuals = record->operand_residuals != 0 &&
				   kernels->row_residuals;
	part.operand_residuals = row_residuals ? 1u : 0u;
	const char *const residuals = lanes	    ? "_i8x2" :
				      int8	    ? "_i8x2q" :
				      row_residuals ? "_rs" :
						      "";
	/* two_blocks: the GEMMs' forms at two blocks a multiprocessor (kernel_exl3_tcp_moe.cuh's _b2); FITQ's with
	 * the row residuals only (_rs_b2), else its one-block forms */
	const char *const two_blocks =
		record->two_blocks != 0 && !int8 &&
				(!kernels->row_residuals || row_residuals) ?
			"_b2" :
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
		/* shared_gate_up_rows: the first pass's operand rows, one a row, are the second's too */
		if (index == 0 || record->shared_gate_up_rows == 0)
			status = tc_launch_bytes(
				&part, sizeof(part),
				tc_operand_module(entries, geometry->tcp_module,
						  geometry->tcp_wide_module),
				name,
				tc_blocks(record->shared_gate_up_rows != 0 ?
						  record->row_count :
						  pairs * projections),
				EXL3_TCP_OPERAND_THREADS, 0, backend, card,
				&launches[count++]);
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
				tiles * projections *
					(lanes ? tcp_tile_parts(
							 EXL3_TCP_LANE_GATE_UP_ROWS) :
						 gate_up_column_blocks),
				lanes ? record->intermediate /
						EXL3_TCP_LANE_WARP_COLUMNS *
						EXL3_TCP_LANE_WARP_THREADS :
					EXL3_TCP_GEMM_THREADS,
				lanes ? EXL3_TCP_LANE_SHARED_BYTES(
						EXL3_TCP_LANE_GATE_UP_ROWS,
						record->intermediate /
							EXL3_TCP_LANE_WARP_COLUMNS,
						record->bits_x2) :
					tcp_shared_bytes(operand_stage_bytes,
							 gate_up_tpw,
							 record->bits_x2),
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
				tiles * down_column_blocks *
					(lanes ? tcp_tile_parts(
							 EXL3_TCP_LANE_DOWN_ROWS) :
						 1u),
				lanes ? EXL3_TCP_LANE_DOWN_WARPS *
						EXL3_TCP_LANE_WARP_THREADS :
					EXL3_TCP_GEMM_THREADS,
				lanes ? EXL3_TCP_LANE_SHARED_BYTES(
						EXL3_TCP_LANE_DOWN_ROWS,
						EXL3_TCP_LANE_DOWN_WARPS,
						down_bits_x2) :
					tcp_shared_bytes(operand_stage_bytes,
							 TCP_WIDE_TILES,
							 down_bits_x2),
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
	const struct exl3_tcp_record *record, struct exl3_tc_entries entries,
	uint64_t stats_offset, uint64_t rows_offset, uint64_t rows_capacity,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch *launch_out)
{
	const char *const module =
		geometry == NULL ?
			NULL :
			tc_operand_module(entries, geometry->tcp_module,
					  geometry->tcp_wide_module);
	if (record == NULL || module == NULL || backend == NULL ||
	    backend->kernel_prepare == NULL || card == NULL ||
	    launch_out == NULL || record->row_count == 0 ||
	    record->row_count > EXL3_TCP_CHUNK_ROWS ||
	    record->intermediate > EXL3_TCP_STATS_DOWN_COLUMNS ||
	    !tc_order_valid(entries))
		return STATUS_INVALID_ARGUMENT;
	/* the sums read the FP16 operand rows, which a codebook of no kernels has not */
	if (entries.form != EXL3_TC_FORM_F16 ||
	    exl3_codebook_kernels_of(entries.codebook)->step_forms == 0)
		return STATUS_UNSUPPORTED;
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
	struct exl3_tcp_stats_record stats = { .call = *record,
					       .stats_offset = stats_offset,
					       .rows_offset = rows_offset,
					       .rows_capacity = rows_capacity };
	stats.call.suh_last = entries.order.suh_last;
	return tc_launch_bytes(&stats, sizeof(stats), module, "exl3_tcp_stats",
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
