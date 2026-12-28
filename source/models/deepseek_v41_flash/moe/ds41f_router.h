/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_router.h: the launches of the router of one layer (ds41f_router_records.h), prepared once at load: the select,
 * whose job table the routed experts of the layer read (linear_routed_experts_prepare, linear.h), and the wide select,
 * whose sorted pairs, runs and expert tiles the wide products read (expert_tile_records.h) and whose job table the
 * routed experts read as a select's.
 *
 * Contract: linear.h's for prepare functions (arithmetic on a description; a refusal is
 * STATUS_INVALID_ARGUMENT with one error line and the launches untouched), and:
 *   - expert_count and pick_count: DS41F_EXPERTS and DS41F_EXPERTS_PER_ROW (router_select_entry), or
 *     DS41F_DRAFT_EXPERTS and DS41F_DRAFT_EXPERTS_PER_ROW (router_select_draft, the draft's
 *     router, of the fixed order alone: dspark_v1/DESIGN.md C4); any other pair is refused. E and P below are the pair.
 *   - experts is the description of those routed experts, its reserved field zero: 1 to
 *     LINEAR_MAXIMUM_ROWS rows of P pairs, P jobs a row, E2M1-scaled or EXL3 mul1 matrices in
 *     shapes the format stores. EXL3 uses separate pass preparation; the native linear factory remains E2M1-only.
 *     expert_offsets is the table the model writes at offsets at load ([384][3] whatever E: the
 *     first E entries are read): each entry a multiple of LINEAR_OFFSET_ALIGNMENT_BYTES, its matrix (gate and
 *     up: gate_up_shape, less gate_up_bytes_elsewhere, down: down_shape) wholly inside the experts' range. So every
 *     job the kernel writes, whatever the scores, is one linear.h asks of whoever writes a job table. The ranges, with
 *     all of experts', are checked as linear.h's: the job table and the experts' range for what the kernel touches, the
 *     nine others for sharing no byte (their prepare sizes them); scores, bias, offsets and affinities hold E experts.
 *   - order: LINEAR_ORDER_FIXED (ascending expert order) or LINEAR_ORDER_REFERENCE; the draft's
 *     router refuses the reference order (its 3-term order is not captured).
 *   - The wide select: the same table and order, 1 to STEP_WIDE_MOST_ROWS rows, its reserved field zero, each
 *     range its own, sized for row_count rows as its comment says. Its tiles name matrices as jobs do, checked here
 *     alone, for expert_weights (untouched), both shapes and the format: the wide products' prepare must refuse others.
 */
#ifndef DS41F_ROUTER_H
#define DS41F_ROUTER_H

#include <stdint.h>

#include "engine/backend/backend_seam.h"
#include "engine/library/block_scaled_linear/linear.h"
#include "engine/program/numerics.h"
#include "engine/program/arena_range.h"
#include "ds41f_router_records.h"
#include "engine/library/moe/moe_dispatch.h"
#include "common/status.h"

/* The router's handles on one card: the thin select's, the wide dispatch's (the library's record, at the
 * offsets its handles had here, the record's order), then the draft's. */
struct ds41f_router_kernels_record {
	uint32_t select;
	struct moe_dispatch_kernels dispatch;
	uint32_t select_draft; /* the draft's: ds41f_draft_kernels_prepare (ds41f_dspark.h) */
};

/* First user: the model's load, for each open card. Fails as linear_kernels_prepare does; prepares the first
 * five and leaves select_draft BACKEND_NO_KERNEL (a card without the draft keeps its handles: ds41f_dspark.h). */
MUST_CHECK result_status ds41f_router_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	struct ds41f_router_kernels_record *kernels_out);

struct ds41f_router_description {
	const struct linear_routed_experts_description *experts;
	const uint64_t
		*expert_offsets; /* [384][3]: what the arena holds at offsets */
	struct linear_range step; /* read: the step block */
	struct linear_range scores; /* read: router scores [row_count][384] */
	struct linear_range bias; /* read: float32 [384] */
	struct linear_range offsets; /* read: expert offsets [384][3] */
	struct linear_range affinities; /* written: float32 [row_count][384] */
	enum linear_order_code order;
	uint32_t expert_count; /* 384, or 128 for the draft's router */
	uint32_t pick_count; /* 6, 3 for a draft, 1 for ds41f_router_draft_one_prepare */
	uint64_t gate_up_bytes_elsewhere; /* as struct router_wide_description's (moe_dispatch.h) */
};
MUST_CHECK result_status
ds41f_router_select_prepare(const struct ds41f_router_description *description,
			    uint64_t arena_byte_count,
			    const struct ds41f_router_kernels_record *kernels,
			    struct kernel_launch *launch_out);

/* Only for a paired draft with one pick and DS41F_KERNEL_ROUTER_SELECT_DRAFT_ONE. */
MUST_CHECK result_status ds41f_router_draft_one_prepare(
	const struct ds41f_router_description *description,
	uint64_t arena_byte_count, uint32_t kernel,
	struct kernel_launch *launch_out);

#endif
