/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Startup numerical contract and decode_max's proposed tensor geometry. Host C11 only.
 *
 * exact selects original PP arithmetic, including the experimental output-sharded TP4 recipe. relaxed permits
 * the existing fixed alternate CMP trunk/expert
 * sums; fast currently permits the same sums on PP. Neither changes weight, cache or target-head formats.
 * A specified cmp_order overrides relaxed/fast's default. Explicit exact refuses a relaxed CMP order.
 * An absent numerics option retains the legacy cmp_order option, resolving its effective contract to relaxed.
 * TP2_PP2_PRO defaults to reference local products; its separate relaxation is sharded products/rank sums.
 *
 * TP2_PP2_PRO, TP4_PRO and TP2_SINGLE_SINGLE_PRO are explicit experimental text placements, with a native PRO
 * tail on layers29..39/head/the device draft. Local CMP order is reference. Exact TP4 replicates attention/shared work,
 * shards gate/up outputs into576 channels and down outputs into1280, and losslessly gathers hidden/FP32 sums.
 * Relaxed TP4 uses512/640/512/640 input-axis expert widths; TP2 uses1152. Its attention heads split evenly;
 * KV/router/mHC replicate. The explicit BF16 wire adds hop rounding. Main enforces state/scheduling limits.
 * TP4_EXL3 selects four class-80 cards for all40 target layers plus an unsharded
 * head/drafter on CMP0. Its reference local products and lossless full-K output
 * shards are exact within the selected EXL3 checkpoint; original-weight output
 * equivalence and every serving gate remain separate. Its optional expert order
 * is admitted separately by main, never inferred from relaxed CMP trunk order.
 * Admission qualifies no serving preset or speedup. TP5 remains a design-only unsupported geometry.
 * No arithmetic or placement is silently substituted. Main and host admission tests are the first users.
 *
 * Prepare functions allocate nothing, touch no card, and leave the complete output untouched on failure.
 * NULL arguments, invalid enumerators and inconsistent options are INVALID_ARGUMENT. A valid unsupported
 * execution contract is UNSUPPORTED. Text parsers take the option value exactly, with no surrounding spaces.
 */
#ifndef CLI_POLICY_H
#define CLI_POLICY_H

#include <stdbool.h>

#include "common/status.h"
#include "engine/program/numerics.h"
#include "engine/topology/gpu_splits.h"

struct startup_policy_request {
	enum numerics_code numerics;
	enum gpu_split_code placement;
	enum cmp_order_code cmp_order;
	bool numerics_was_given;
	bool cmp_order_was_given;
};

struct startup_policy {
	enum numerics_code numerics;
	enum gpu_split_code placement;
	enum cmp_order_code cmp_order;
};

struct model_options_operations;
/* The run's model's options (cli_options.c): its split support among them */
const struct model_options_operations *model_options(void);
struct model_descriptor;
/* The run's model's descriptor (cli_options.c) */
const struct model_descriptor *model_descriptor(void);
/* The run's model as parse_arguments takes it, first, so the axis expansion reads its tables: the first --model=
 * with a value among the options before the first positional argument names it (NULL for an unknown name), else
 * the build's first */
void model_chosen_resolve(int count, char **values);
struct model_tensor_operations;
/* The run's model's tensor table (cli_options.c; NULL: pipeline splits only) */
const struct model_tensor_operations *model_tensor(void);
struct model_head_offload_operations;
/* The run's model's head-offload table (NULL: none), its mode (0: none) and whether it banks (cli_options.c) */
const struct model_head_offload_operations *model_head_offload(void);
uint32_t head_offload_mode(void);
bool head_offload_banked(void);
struct model_encoder_operations;
/* The run's model's encoder table (cli_options.c; NULL: text only) */
const struct model_encoder_operations *model_encoder(void);

MUST_CHECK result_status numerics_from_text(const char *text,
					    enum numerics_code *numerics_out);
MUST_CHECK result_status execution_placement_from_text(
	const char *text, enum gpu_split_code *placement_out);
MUST_CHECK result_status
startup_policy_prepare(const struct startup_policy_request *request,
		       struct startup_policy *policy_out);
MUST_CHECK result_status
startup_policy_admit(const struct startup_policy *policy);

#endif
