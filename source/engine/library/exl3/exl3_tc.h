/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* exl3_tc.h: the five launches of one EXL3 layer's routed experts on the tensor cores (exl3_tc_records.h,
 * --exl3_tc_moe). Load-time preparation: no allocation or dispatch per token. The caller follows them with its
 * collective of the record's FP32 output (the BF16 recipe's ring with the shared expert). A refusal leaves the launch
 * table unchanged. */
#ifndef EXL3_TC_H
#define EXL3_TC_H

#include "engine/backend/backend_seam.h"
#include "exl3_tc_records.h"
#include "engine/formats/exl3/exl3_descriptor.h" /* struct exl3_moe_geometry, its forms */
#include "engine/formats/weights/exl3_storage.h"

MUST_CHECK result_status exl3_tc_prepare(
	const struct exl3_tc_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_LAUNCHES]);

/* Which entries a call launches: its matrices' codebook (enum exl3_codebook), its TC products' B operand (enum
 * exl3_tc_form; the prefill takes FP16, and I8X2 on FITQ's lane stream with a gate/up operand a row or on mul1 without
 * a rotation) and its down matrices' bits_x2 (0: the record's; another TC width: a split call, a layer's w2 at another
 * width than its w1 and w3, on a TP rank's slice or the full intermediate, without rotation: the _d<width> operands,
 * activation and prefill down rows, the down products and the combine at that width). The records leave them out, their
 * bytes 4823caa8's, so that mul1's entries keep their instructions; the functions without _entries are mul1's with
 * FP16. */
struct exl3_tc_entries {
	uint32_t codebook;
	uint32_t form;
	uint32_t down_bits_x2;
	/* FITQ's I8X2 products: enum exl3_tc_k_order (0, the fragment order, elsewhere); the lane stream also the
	 * prefill's (exl3_tcp_record.lane_stream) */
	uint32_t k_order;
	/* 1 (--fitq_decode_two_blocks=1): the lane stream's products two blocks a multiprocessor (_i8x2r_b2: the passes
	 * rolled, 128 registers, the same sums); 0 one block (_i8x2r); the other k orders ignore it */
	uint32_t two_blocks;
	/* 1 (--fitq_shared_operand_rows=1 on a layer whose routed gate and up matrices all hold the same suh, the
	 * host's check at load): one gate/up operand row a row of the call instead of one a (pair, projection), and
	 * the gate/up products reading it (the _s entries: lane tiles and the lane stream, not split by rotation); the
	 * same bytes as each pair's own, so the same sums. 0 elsewhere. EXL3_TC_SHARED_ROWS_SPREAD
	 * (--fitq_shared_operand_rows=2, exl3_tc_records.h): the same rows over EXL3_TC_SPREAD_PARTS CTAs a row (_o8,
	 * the same bytes) in calls of at most EXL3_TC_SPREAD_MOST_ROWS rows, the shared rows above. */
	uint32_t shared_gate_up_rows;
	/* 1 (--fitq_decode_pointer_passes=1) with two_blocks: the lane stream's products _i8x2r_b2p, the passes at
	 * running pointers, a loop of a constant count, two passes a turn where they fit and the column sums by dp4a
	 * (the same MMAs and sums); 0 _i8x2r_b2; one block and the other k orders ignore it. A4NX's I8X2: 1 its
	 * products _i8x2p, the ring's steps two a turn at running pointers while their refills lie within the item
	 * (the same MMAs in the same order); 0 _i8x2; A4NX's other forms ignore it. EXL3_TC_LEAN_ITEMS
	 * (--fitq_decode_lean_items=1) with FITQ's two blocks: the pointer passes' _i8x2r_b2pl, lean items (a hi lane
	 * and its lo partner each finishing half the outputs from one 32-bit exchange a sum: the same bits). */
	uint32_t pointer_passes;
	/* 1 (--fitq_decode_activate_ahead=1) with lane tiles or the lane stream: a call of few pairs (exl3_tc.c) the
	 * short forms' activations _a, each warp its own pair lookup and every slice's partials in flight at once
	 * (one block a multiprocessor: the registers to hold them; the same bits); more pairs, or 0, the base
	 * activations. */
	uint32_t activate_ahead;
	/* 1 (--exl3_tc_group_combine=0, the fallback): the combine a warp a route (the _w entries); 0 (the default) in
	 * lane groups, EXL3_TC_COMBINE_TASKS (row, H128 block) tasks a block, from exl3_tc.c's
	 * TC_GROUP_COMBINE_LEAST_ROWS rows on (fewer: _w); the same bits */
	uint32_t warp_combine;
	/* the gate and up matrices' input rotation: EXL3_FITQ_WIDE_ROTATION (FITQ's rot_in 1024: the operands of the
	 * geometry's wide modules, not the research forms that run them elsewhere); 0 the 128 of every other matrix */
	uint32_t input_rotation;
	/* the product launches' blocks (--exl3_tc_product_blocks); 0 the form's own count. A warp owns whole items: the
	 * grid changes their places, not the bits */
	uint32_t product_blocks;
	/* how the call's matrices lie on the card, from the plan that placed them; k_order the lane stream and
	 * order.lane_stream go together, or the call is refused */
	struct exl3_card_order order;
};
#define EXL3_TC_LEAN_ITEMS \
	2u /* exl3_tc_entries.pointer_passes: FITQ's pointer passes with lean items */
/* research (P2, 12 Dec 2026), exl3_tc_entries.pointer_passes: lean items whose shared rows' gate/up sums are exact
 * integers a scale group (int64 reductions of its slices': the short forms' one group, the long forms' four; the
 * operands' _sx zeroing them, the _x/_ax activations finishing each group once in FP64 and summing the groups in
 * order): not the fp64-slice reference's bits; down as EXL3_TC_LEAN_ITEMS */
#define EXL3_TC_LEAN_INTEGER_SUMS 3u
/* research (L5, 12 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS's gate/up and the lean down
 * items' plain int64 sums of the whole intermediate an output (_dx), finished once in FP64 by the combine's _x
 * entries (the pair's step and the output's row scale): not the fp64-slice reference's bits */
#define EXL3_TC_LEAN_INTEGER_DOWN 4u
/* research (P4, 12 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_ITEMS with the short down's two slices an
 * item (_d2: one item's digits, places and first loads for both, each slice's epilogue as before; the same bits),
 * halved to one where the items would fill too few warps */
#define EXL3_TC_LEAN_PAIRED_DOWN 5u
/* research (P2 quad, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS with the short plain
 * forms' four items of an output set in a block quarter's four warps, one int64 an output stored (_sq) and read by the
 * activation (_xq, _axq): the same integers, the same bits as EXL3_TC_LEAN_INTEGER_SUMS */
#define EXL3_TC_LEAN_QUAD 6u
/* research (P2 quad spread, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_QUAD with each warp of the
 * quarter adding and storing a quarter of the outputs (_sqs, read by _xq and _axq): 24 KiB of shared memory a block
 * against 36 KiB, the same integers, the same bits */
#define EXL3_TC_LEAN_QUAD_SPREAD 7u
/* research (idea 2 loads, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS with the plain
 * gate/up's lane stream past L1 (ld.global.nc.L1::no_allocate, _spn); LOAD_PREFETCH also each pass's pass after next to
 * L2 at its start (_spf), LOAD_DOUBLE the whole next pass in a second register set at its start (_spd),
 * LOAD_SLICE_PREFETCH PF2's slice-start L2 prefetch, not at K3 (_spc): the same integers, the same bits as
 * EXL3_TC_LEAN_INTEGER_SUMS */
#define EXL3_TC_LEAN_LOAD_NO_ALLOCATE 8u
#define EXL3_TC_LEAN_LOAD_PREFETCH 9u
#define EXL3_TC_LEAN_LOAD_DOUBLE 10u
#define EXL3_TC_LEAN_LOAD_SLICE_PREFETCH 11u
/* research (I1, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_QUAD with the activation fused into the
 * short shared gate/up (_sqf: a block's gate and up quarters of one output set, its rows' H128 blocks finished in the
 * block, the last block of a pair storing the row's down operand; the _sf operands zero the pairs' arrivals; the
 * activation launch empty): the same bytes as EXL3_TC_LEAN_QUAD. Other calls (long, under 4 rows, split, keep pairs)
 * as EXL3_TC_LEAN_INTEGER_SUMS */
#define EXL3_TC_LEAN_FUSED 12u
/* research (I2c, I9; 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_LOAD_NO_ALLOCATE with an L2 evict-first
 * policy on the lane stream (_spe), a 256-byte L2 fetch (_spl), or both (_spb): the same bits */
#define EXL3_TC_LEAN_LOAD_EVICT_FIRST 13u
#define EXL3_TC_LEAN_LOAD_SECTOR 14u
#define EXL3_TC_LEAN_LOAD_EVICT_SECTOR 15u
/* research (I3c, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS with the combine in the down's
 * last arrivals (the _sc/_sxc operands set each (row, H128 block)'s down arrivals, the down's _c entries count them
 * down and the last finishes the block as the combine does; the combine launch empty): the same bytes. Split and
 * keep-pairs calls as EXL3_TC_LEAN_INTEGER_SUMS */
#define EXL3_TC_LEAN_COMBINE 16u
/* research (I11, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS with the short shared calls
 * under 4 rows as the quad of one-slice items (_sq1: a block quarter's four warps one slice each of an output set's
 * quarter, one int64 an output at the quarter's first slice; the _s operands, nothing to zero; the _xp activations):
 * the same bytes, no zeroing and no int64 atomics */
#define EXL3_TC_LEAN_QUAD_ONE 17u
/* research (I13, I12; 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS with the plain gate/up's
 * items in block ranges (_spa: each block a contiguous range of the items, one band run of the lane stream a block's),
 * block ranges with the pass-after-next L2 prefetch (_spaf), and the prefetch of the next pass (_spg) or of the pass
 * four on (_sph): the same bits */
#define EXL3_TC_LEAN_BLOCK_RANGES 18u
#define EXL3_TC_LEAN_RANGES_PREFETCH 19u
#define EXL3_TC_LEAN_LOAD_PREFETCH_NEAR 20u
#define EXL3_TC_LEAN_LOAD_PREFETCH_FAR 21u
/* research (I7, I2b; 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS with the plain gate/up in
 * quarter blocks (their CTA shape: 4 warps a block, 4 blocks a multiprocessor; _spw, with block ranges _spwa), or with
 * the lean down's pass-after-next L2 prefetch (_f, not under 4 rows' calls alone: every call's down): the same bits */
#define EXL3_TC_LEAN_QUARTER_BLOCKS 22u
#define EXL3_TC_LEAN_QUARTER_RANGES 23u
#define EXL3_TC_LEAN_DOWN_PREFETCH 24u
/* research diagnostic (13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS with the plain gate/up's
 * stores dropped (_spz): WRONG outputs, a speed bound of a write-free gate/up for the card tests' timing only */
#define EXL3_TC_LEAN_NO_STORE 25u
/* research (13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS with the plain gate/up's block
 * ranges and the stores dropped (_spaz: WRONG outputs, the write-free bound over I13), or written as explicit global
 * stores past L1 (_spas: st.global.cg, the same bits) */
#define EXL3_TC_LEAN_RANGES_NO_STORE 26u
#define EXL3_TC_LEAN_RANGES_GLOBAL_STORE 27u
/* research (13 Dec 2026: one host-side table of the row gates), exl3_tc_entries.pointer_passes:
 * EXL3_TC_LEAN_INTEGER_SUMS with the form of each call chosen by its rows (exl3_tc.c's tc_table_pointer), every form
 * P2's bits: I11's quad of one-slice items at 1 and 3 rows, P2's _sx at 2, I13's block ranges at 4 to 7 rows and from
 * TC_TABLE_RANGES_FIRST rows on (the long forms too), the quad spread (qs) from TC_TABLE_SPREAD_FIRST rows to there */
#define EXL3_TC_LEAN_P2_TABLE 28u
/* research (qs + I13, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_QUAD_SPREAD with its
 * gate/up's items in block ranges of whole output sets (_sqsa): the same bits */
#define EXL3_TC_LEAN_SPREAD_RANGES 29u
/* research (dcap folded in, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_P2_TABLE with
 * L5's integer down (_dx, the combine's _x) up to exl3_tc.c's TC_INTEGER_DOWN_MOST_ROWS rows: the same bits */
#define EXL3_TC_LEAN_P2_TABLE_DOWN 30u
/* research (31/32, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_P2_TABLE with the next
 * kernel's weights put in L2 while the DRAM idles: the short spread operands' extra blocks prefetch the routed gate and
 * up trellises (_o8_pf), the activation's the down's (_pf), exl3_tc.c's budgets of each (_PREFETCH) or twice them
 * (_PREFETCH2): the same bits */
#define EXL3_TC_LEAN_P2_TABLE_PREFETCH 31u
#define EXL3_TC_LEAN_P2_TABLE_PREFETCH2 32u
/* research (13 Dec 2026, qs5: the crossover at call-fair), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_INTEGER_SUMS
 * with the form of each call chosen by its rows and width (exl3_tc.c's tc_table_pointer: I11 at 1 row, the plain block
 * ranges _spa at 2 and 3 (33c), P2's plain (K3: the quad spread) at 4 and 5, the quad spread (K3: the block ranges) at
 * 6 and 7, the quad spread's block ranges (_sqsa) at 8 and from 16 rows to the last short row, the quad spread at 9 to
 * 15 (33b), the block ranges long), every form P2's bits; _DOWN
 * with L5's _dx down (the combine's _x) at the rows where it led: L5's bytes there */
#define EXL3_TC_LEAN_P2_TABLE2 33u
#define EXL3_TC_LEAN_P2_TABLE2_DOWN 34u
/* research (13 Dec 2026: r2-r3 the largest small-row call deficit), exl3_tc_entries.pointer_passes:
 * EXL3_TC_LEAN_P2_TABLE2 with the short shared calls under 4 rows in a plain form of 4 rows and more: P2's plain _sp
 * (_LOW_SUMS), the block ranges _spa (_LOW_RANGES), the quad spread _sqs (_LOW_SPREAD), its block ranges _sqsa
 * (_LOW_SPREAD_RANGES) or I1's quad with the fused activation _sqf (_LOW_FUSED: the _sf operands, no activation); the
 * _s operands, the _xp / _xq activations: the same bits */
#define EXL3_TC_LEAN_P2_TABLE2_LOW_SUMS 36u
#define EXL3_TC_LEAN_P2_TABLE2_LOW_RANGES 37u
#define EXL3_TC_LEAN_P2_TABLE2_LOW_SPREAD 38u
#define EXL3_TC_LEAN_P2_TABLE2_LOW_SPREAD_RANGES 39u
#define EXL3_TC_LEAN_P2_TABLE2_LOW_FUSED 40u
/* research (3a, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_BLOCK_RANGES with the plain
 * gate/up's two halves of an output pair as one 16-byte store (_spaw): the same values to the same places */
#define EXL3_TC_LEAN_RANGES_WIDE_STORE 41u
/* research (P2i with the row table, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_P2_TABLE2's
 * gate/up form of each call with EXL3_TC_LEAN_INTEGER_DOWN's down (_dx, the combine's _x) at every row count:
 * EXL3_TC_LEAN_INTEGER_DOWN's bits (--fitq_decode_integer_sums=4) */
#define EXL3_TC_LEAN_P2_TABLE2_INTEGER_DOWN 42u
/* research diagnostic (13 Dec 2026: #21's bound on the serving form), exl3_tc_entries.pointer_passes:
 * EXL3_TC_LEAN_SPREAD_RANGES with the quad spread's stores dropped (_sqsaz): WRONG outputs, the write-free bound over
 * _sqsa for the card tests' timing only */
#define EXL3_TC_LEAN_SPREAD_RANGES_NO_STORE 43u
/* research (I3b, 13 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_P2_TABLE2 with the short
 * spread calls' operands in their gate/up launch up to EXL3_TC_GLUE_MOST_ROWS rows (the _g entries; the operands'
 * launch empty) where the card holds the gate/up's whole grid at once (backend kernel_resident_blocks), its forms
 * elsewhere: 33's bytes */
#define EXL3_TC_LEAN_GLUE_OPERANDS 44u
#define EXL3_TC_GLUE_MOST_ROWS 8u
/* research (I3a, I3ab: 13 Dec 2026): at the same calls, the activation in the down's launch instead
 * (45: the down's _gxp / _gxq entries at the wide slice, the activation's launch empty) or both (46), where the card
 * holds each _g grid at once: 33's bytes */
#define EXL3_TC_LEAN_GLUE_ACTIVATION 45u
#define EXL3_TC_LEAN_GLUE_BOTH 46u
/* research (47/48, 13 Dec 2026: the gate/up's r64 tail), exl3_tc_entries.pointer_passes:
 * EXL3_TC_LEAN_P2_TABLE2 with the quad spread's block ranges (_sqsa's calls) by cost, not by count (_sqsb: a job of
 * both group halves twice one plane's cost; _sqsc: 3/2): 33's bytes */
#define EXL3_TC_LEAN_COST_RANGES 47u
#define EXL3_TC_LEAN_COST_RANGES_LOW 48u
/* research (the TensorFold port, 13 Dec 2026: port first, then beat; per node and row band),
 * exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_P2_TABLE2's forms with the ported FP32 activation (P1: the short lane
 * activations _xpf / _xqf), a value of the exactness axis (not 33's bits; its quality measured): 49 at every row; 53
 * (batch-invariant, no P1) 55's down arithmetic at every row, 55's _df from exl3_tc.c's
 * TC_PORT_DOWN_ROWS and the combine _s2f under it (the same values). 50 and 51 (P2: the operand rows in FP32 one CTA a
 * row, and both) and 52 (P3: the combine in the down's last arrivals in FP32) were removed (qs13, qs14: never ahead);
 * they run as 33 */
#define EXL3_TC_LEAN_PORT_ACTIVATION 49u
#define EXL3_TC_LEAN_PORT_BANDS 53u
/* research (P4, 13 Dec 2026: the down partials' bytes, the census' first item),
 * exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_P2_TABLE2's forms with the short down's stores: 54 its partials staged
 * and stored in whole 16-byte stores (_ds, 33's bits); 55 and 56 its two slices an item summed in FP64 in the
 * combine's order and rounded once to FP32 (_df) or bf16 (_db), one value a route output read by the one-slice
 * combines (_s1, _s1_b): values of the exactness axis (not 33's bits) */
#define EXL3_TC_LEAN_PORT_DOWN_STAGED 54u
#define EXL3_TC_LEAN_PORT_DOWN_FLOAT 55u
#define EXL3_TC_LEAN_PORT_DOWN_BF16 56u
/* exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_P2_TABLE2's forms with each lane's own down partial stores, 33 before
 * it took 54's staged stores from exl3_tc.c's TC_DOWN_STASH_ROWS rows on (qs16, the 29 Oct rule: the same bits, call
 * time not slower there); --fitq_decode_down_stash=0, the fallback */
#define EXL3_TC_LEAN_P2_TABLE2_PLAIN_STORES 57u
/* research (P7, 13 Dec 2026: the exact lever before P6), exl3_tc_entries.pointer_passes:
 * EXL3_TC_LEAN_P2_TABLE2's forms with the quad spread's block ranges' int64 sums (58, _sqsak) or the staged down's
 * partials (59, _dsk) or both (60) stored with an L2 evict-last policy for their readers, the activation and the
 * combine: 33's bits */
#define EXL3_TC_LEAN_KEEP_SUMS 58u
#define EXL3_TC_LEAN_KEEP_DOWN 59u
#define EXL3_TC_LEAN_KEEP_BOTH 60u
/* research (P8, 14 Dec 2026), exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_P2_TABLE2's forms with the
 * short lane activations of plain and quad sums in two warps an H128 block (_xph, _xqh, _axph, _axqh: 33's bits) */
#define EXL3_TC_LEAN_HALF_ACTIVATION 61u
/* research (14 Dec 2026: the r48/r64 gap after P4f lies in the weight stream),
 * exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_PORT_BANDS with 47's or 48's quad spread's block ranges by cost (_sqsb,
 * _sqsc): 53's values */
#define EXL3_TC_LEAN_BANDS_COST_RANGES 62u
#define EXL3_TC_LEAN_BANDS_COST_RANGES_LOW 63u
/* exl3_tc_entries.pointer_passes: EXL3_TC_LEAN_P2_TABLE2's forms with its short lane activations one warp an H128 block
 * at every row (64), and with EXL3_TC_LEAN_P2_TABLE2_PLAIN_STORES's down too (65): 33 before it took 61's two-warp
 * activations up to exl3_tc.c's TC_HALF_ACTIVATION_MOST_ROWS rows (qs19, the 29 Oct rule: the same bits, call time not
 * slower there); --fitq_decode_half_activation=0, the fallback */
#define EXL3_TC_LEAN_P2_TABLE2_ONE_WARP 64u
#define EXL3_TC_LEAN_P2_TABLE2_PLAIN_ONE_WARP 65u
/* The forms of a call: exl3_tc_prepare's (long from EXL3_TC_LONG_PAIRS pairs), _short's, _paired's */
enum exl3_tc_call_forms {
	EXL3_TC_DEFAULT_FORMS,
	EXL3_TC_SHORT_FORMS,
	EXL3_TC_PAIRED_FORMS,
	EXL3_TC_CALL_FORMS
};
/* exl3_tc_prepare, _short or _paired (forms) for the entries of a codebook and form: an INT8 form takes A4NX's or
 * FITQ's base forms only (no rotation, not paired; FITQ not I8_SPLIT; STATUS_UNSUPPORTED otherwise); FITQ has no TCP
 * rotation; the natural k order and lane tiles FITQ's I8X2 only (STATUS_UNSUPPORTED otherwise) */
MUST_CHECK result_status exl3_tc_prepare_entries(
	const struct exl3_tc_record *record, struct exl3_tc_entries entries,
	enum exl3_tc_call_forms forms, const struct exl3_moe_geometry *geometry,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_LAUNCHES]);

/* exl3_tc_prepare with the short forms (16 gate/up slices, 2 down slices) at every row count: a row's sums
 * those of a call of fewer than EXL3_TC_LONG_PAIRS pairs (a thin step's), bit for bit (batch_thin_bits). */
MUST_CHECK result_status exl3_tc_prepare_short(
	const struct exl3_tc_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_LAUNCHES]);
/* exl3_tc_prepare_short with the gate/up and down products two adjacent slices a warp item (no rotation): the
 * short forms' partials bit for bit, half the items. */
MUST_CHECK result_status exl3_tc_prepare_paired(
	const struct exl3_tc_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_LAUNCHES]);

/* The prefill form's launches of one call (row_count 65 to 2,048): fills launches_out and *launch_count_out (6 with
 * the joint gate/up operands and GEMM, 8 with gate then up). */
MUST_CHECK result_status exl3_tcp_prepare(
	const struct exl3_tcp_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_MOST_LAUNCHES],
	uint32_t *launch_count_out);
/* exl3_tcp_prepare (which takes h640 for 640-column calls up to EXL3_TCP_JOINT_ROWS rows) with a
 * 640-column record's gate/up GEMMs always by the i640 form (_base) or always by the hybrid h640 form (_hybrid): the
 * same bits (the model's tcp forms card test); other records as exl3_tcp_prepare. */
MUST_CHECK result_status exl3_tcp_prepare_base(
	const struct exl3_tcp_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_MOST_LAUNCHES],
	uint32_t *launch_count_out);
MUST_CHECK result_status exl3_tcp_prepare_hybrid(
	const struct exl3_tcp_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_MOST_LAUNCHES],
	uint32_t *launch_count_out);
/* The GEMM forms of a prefill call: exl3_tcp_prepare's, _base's, _hybrid's */
enum exl3_tcp_call_form {
	EXL3_TCP_DEFAULT_FORM,
	EXL3_TCP_BASE_FORM,
	EXL3_TCP_HYBRID_FORM,
	EXL3_TCP_CALL_FORMS
};
/* exl3_tcp_prepare, _base or _hybrid (form) for the entries of a codebook (entries.form FP16, or I8X2, whose GEMM
 * shapes are its own whatever form says) */
MUST_CHECK result_status exl3_tcp_prepare_entries(
	const struct exl3_tcp_record *record, struct exl3_tc_entries entries,
	enum exl3_tcp_call_form form, const struct exl3_moe_geometry *geometry,
	uint64_t arena_byte_count, const struct backend_operations *backend,
	struct device_card *card,
	struct kernel_launch launches_out[EXL3_TCP_MOST_LAUNCHES],
	uint32_t *launch_count_out);
/* The lane stream's repacking (EXL3_TC_LANE_STREAM, exl3_tc_records.h struct exl3_tc_stream_record): one launch over
 * the gate and up or the down matrices of every expert in the offsets table, in place, once a load; the decode's
 * lane-stream products and a stream call's prefill read them after it */
MUST_CHECK result_status exl3_tc_lane_stream_prepare(
	const struct exl3_tc_stream_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch *launch_out);
/* The load's check for exl3_tc_entries.shared_gate_up_rows: true when each of row_count FP16 suh rows of inputs values
 * (one after another: a layer's routed gate and up matrices') holds the bytes of the first; false for none, NULL rows
 * or no inputs */
bool exl3_tc_suh_rows_shared(const uint16_t *rows, uint32_t row_count,
			     uint32_t inputs);
/* Diagnostics: the launch that adds a prepared call's routed operands to a layer's sums at stats_offset and, with
 * rows_offset, its rows to the slots there (struct exl3_tcp_stats_record), put behind the call's last launch */
MUST_CHECK result_status exl3_tcp_stats_prepare(
	const struct exl3_tcp_record *record, struct exl3_tc_entries entries,
	uint64_t stats_offset, uint64_t rows_offset, uint64_t rows_capacity,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch *launch_out);
#ifdef DIAG_FULL_STEP_ROWS
/* Diagnostics, DIAG_FULL_STEP_ROWS builds alone: the launch that lands a full program's decode TC MoE call's rows in
 * the slots at record->rows_offset (struct exl3_tc_rows_record), put behind the call's launches */
MUST_CHECK result_status exl3_tc_rows_prepare(
	const struct exl3_tc_rows_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch *launch_out);
#endif

#endif
