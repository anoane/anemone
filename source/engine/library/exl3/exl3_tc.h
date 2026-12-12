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

MUST_CHECK result_status exl3_tc_prepare(
	const struct exl3_tc_record *record,
	const struct exl3_moe_geometry *geometry, uint64_t arena_byte_count,
	const struct backend_operations *backend, struct device_card *card,
	struct kernel_launch launches_out[EXL3_TC_LAUNCHES]);

/* Which entries a call launches: its matrices' codebook (enum exl3_codebook), its TC products' B operand (enum
 * exl3_tc_form; the prefill takes FP16 only) and its down matrices' bits_x2 (0: the record's; another TC width: a split
 * call, a layer's w2 at another width than its w1 and w3, on a TP rank's slice or the full intermediate, without
 * rotation: the _d<width> operands, activation and prefill down rows, the down products and the combine at that
 * width). The records leave
 * them out, their bytes 4823caa8's, so that mul1's entries keep their instructions; the functions without _entries are
 * mul1's with FP16. */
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
	 * same bytes as each pair's own, so the same sums. 0 elsewhere. */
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
};
#define EXL3_TC_LEAN_ITEMS \
	2u /* exl3_tc_entries.pointer_passes: FITQ's pointer passes with lean items */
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
/* exl3_tcp_prepare, _base or _hybrid (form) for the entries of a codebook (entries.form FP16) */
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
	const struct exl3_tcp_record *record, uint64_t stats_offset,
	uint64_t rows_offset, uint64_t rows_capacity,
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
