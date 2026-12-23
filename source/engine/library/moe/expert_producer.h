/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * expert_producer.h: the routed experts' phase in fewer launches. The producer is one launch in place of the first two
 * of the routed experts (gate with up, then the quantization of the hidden vectors); the join one launch in place of
 * their row sum and the FFN site's post; the shared join one launch in place of the shared expert's down, the row sum
 * and the post. The kernels and their arithmetic: expert_producer_records.h.
 *
 * Contract: linear.h's for kernels, prepare functions, ranges and refusals (one error line,
 * STATUS_INVALID_ARGUMENT, the launch untouched); the model's hyper connection's for the streams of a site.
 *   - expert_fused_kernels_prepare asks a card for the producer's instances, once, from the module of the
 *     routed experts (on a card of ARITHMETIC_CLASS_SM_120_NATIVE their native builds); a model's kernels
 *     prepare asks for its joins after it (the model's expert join).
 *   - A description that names launches of linear.h is first handed to their prepare functions (linear_kernels: the
 *     card's linear kernels, whose launches are discarded): what they refuse is refused here, behind their one error
 *     line. What the fusion adds is checked beyond them, and every range against every other.
 *   - The producer takes the description of the routed experts (linear.h, linear_routed_experts_prepare's
 *     rules) and the range of its arrival counters (uint32 [job_count][gate_up_shape.output_size / 32]), which must
 *     hold zeros before its first launch: each launch leaves them so. It stands for launches
 *     LINEAR_ROUTED_EXPERTS_GATE_UP and _QUANTIZE: it reads the jobs, the experts' matrices, the rows' arrays
 *     and the hidden values of every pair, and writes hidden (of the pairs that stand in a job, as gate with up does),
 *     hidden_codes, hidden_exponents and hidden_operands (of every pair, as the quantizer does); it neither reads nor
 *     writes pair_output and row_output. It refuses also a row_count above LINEAR_MAXIMUM_ROWS, more pairs
 *     than EXPERT_PRODUCER_MOST_PAIRS and an output_size that is no multiple of 32.
 *   - The join stands for launch LINEAR_ROUTED_EXPERTS_ROW_SUM and the FFN site's post (the model's site post
 *     with routed sums); the shared join also for the shared expert's down (LINEAR_SHARED_EXPERT_DOWN,
 *     linear_trunk_quantized_prepare's rules for its matrix and rows), whose matrix has the model's hidden width
 *     outputs. Both take 1 to LINEAR_MAXIMUM_ROWS rows, as the post does, and a pair or more a row. They
 *     write the row sums into row_sums where its byte_count is not 0 (as the row sum writes them: a capture of the
 *     layer reads them, the model's program view); a row_sums of no bytes is not written, its offset not looked at.
 */
#ifndef EXPERT_PRODUCER_H
#define EXPERT_PRODUCER_H

#include <stdint.h>

#include "engine/backend/backend_seam.h"
#include "expert_producer_records.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/program/arena_range.h"
#include "common/status.h"

/* The handles of the producer on one card, one per count of LINEAR_EVERY_SLICE_COUNT, in its order (a model's
 * expert kernels' record holds them first: the model's expert join). */
struct expert_fused_kernels {
	uint32_t gate_up_quantize[LINEAR_SLICE_INSTANCES];
};

/* First user: the model's load, once for each open card (and the card test). On failure kernels_out is untouched. */
MUST_CHECK result_status expert_fused_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	uint32_t arithmetic_class, bool has_packed_scales,
	struct expert_fused_kernels *kernels_out);

/* One launch of expert_gate_up_quantize_<gate_up_slice_count>. */
MUST_CHECK result_status expert_producer_prepare(
	const struct linear_routed_experts_description *description,
	struct linear_range arrivals, uint64_t arena_byte_count,
	const struct linear_kernels_record *linear_kernels,
	const struct expert_fused_kernels *kernels,
	struct kernel_launch *launch_out);

#endif
