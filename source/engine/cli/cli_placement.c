/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_placement.c: the weights placement, the tensor placement and its drain, the startup placement status.
 *
 */
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "models/model_prompt.h"
#include "common/hooks.h"
#include "engine/storage/load/loader.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/runtime/placement/placement.h"
#include "engine/storage/replicas/replicas.h"
#include "engine/engram/engram_disk.h"
#include "engine/engram/engram_fit.h"
#include "engine/storage/io/local_device.h"
#include "engine/storage/profile/storage_profile.h"
#include "engine/storage/autotune/storage_autotune.h"
#include "engine/server/server.h"
#include "engine/runtime/placement/session_fit.h"
#include "cli_stats_client.h"
#include "cli_policy.h"
#include "engine/program/numerics.h"
#include "engine/topology/gpu_splits.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "cli_model_folder.h"
#include "models/model_registry.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "cli_axes.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_images.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "engine/runtime/speculation/draft_lookup.h"
#include "engine/formats/pack/tokenizer_tables_pack.h"
#include "common/json.h"
#include "engine/engram/engram_step.h"
#include "engine/engram/engram_hot.h"
#include "cli.h"
#include "cli_golden_capture.h"

#include "cli_state.h"
#include "engine/topology/machine_topology.h"

/* --weights against --placement: an omitted placement is the family's default split (original: PP5; EXL3: TP4_EXL3),
 * an explicit one must run the family. load runs no TP placement: it keeps its own fill and only picks the family's
 * pack, so an explicit PP5 is load's own placement for either family. */
bool weights_placement_matches(bool placement_was_given)
{
	const bool exl3 = weights_family == WEIGHTS_EXL3;
	if (weights_family == WEIGHTS_UNSET ||
	    (!is_generating && execution_placement == GPU_SPLIT_PP5) ||
	    (placement_was_given &&
	     (gpu_splits[execution_placement].weights_family == WEIGHTS_EXL3) ==
		     exl3))
		return true;
	if (!placement_was_given) {
		if (exl3 && is_generating) {
			execution_placement = GPU_SPLIT_TP4_EXL3;
			(void)fputs(
				"weights exl3 -> GPU split TP4_EXL3 (default for the family)\n",
				stderr);
		}
		return true;
	}
	(void)fprintf(stderr,
		      "--weights=%s conflicts with --placement=%s: %s\n",
		      exl3 ? "exl3" : "original", placement_text,
		      exl3 ? "EXL3 weights run on GPU split TP4_EXL3" :
			     "GPU split TP4_EXL3 runs EXL3 weights");
	return false;
}

/* A tensor split this build runs: its rank groups, then its tail (gpu_splits.h; tp5 has no group) */
bool tensor_placement_selected(void)
{
	const struct gpu_split *const split = &gpu_splits[execution_placement];
	return split->shape == GPU_SPLIT_TENSOR && split->group_ranks != 0;
}

/* --image_prefix, by default 1; 0 on the tensor splits whose kept prefixes with images are not measured */
bool image_prefix_is_off(void)
{
	return image_prefix == IMAGE_PREFIX_AUTO ?
		       tensor_placement_selected() &&
			       !model_options()
					->splits[execution_placement]
					.image_prefixes :
		       image_prefix == 0;
}

bool shared_chunks_are_possible(void)
{
	return model_options()->splits[execution_placement]
			       .mixed_chunks_default != 0 &&
	       cmp_order == CMP_ORDER_REFERENCE && wide_rows != 0 &&
	       full_steps != 0 && batch_rows[0] == 0 &&
	       chunks_in_flight == 1u && prefill_fast_plan == 0 &&
	       prefill_prefix_stable == 0 && prefill_order == 0 &&
	       prefill_chunk_rows == 0 && prefill_decode_rows == 0 &&
	       (session_slots == 1u || prefill_prompt_chunks != 0);
}

uint32_t prefill_shared_chunks_applied(void)
{
	return prefill_shared_chunks != PREFILL_SHARED_CHUNKS_AUTO ?
		       prefill_shared_chunks :
	       is_serving && shared_chunks_are_possible() ? 1u :
							    0u;
}

uint32_t prefill_mixed_chunks_applied(void)
{
	if (prefill_mixed_chunks != PREFILL_MIXED_CHUNKS_AUTO) {
		return prefill_mixed_chunks;
	}
	return prefill_shared_chunks_applied() != 0 ?
		       model_options()
			       ->splits[execution_placement]
			       .mixed_chunks_default :
		       0u;
}

uint32_t prefill_taper_applied(void)
{
	if (prefill_taper != PREFILL_TAPER_AUTO)
		return prefill_taper;
	const uint32_t top = model_options()->prefill_schedule->ladder_top;
	const bool tapers = execution_placement == GPU_SPLIT_PP5 ||
			    execution_placement == GPU_SPLIT_PP5_FITQ2;
	return is_serving && tapers && prefill_shared_chunks_applied() != 0 &&
			       full_steps != 0 && wide_rows == top ?
		       1u :
		       0u;
}

/* Every peer reader must retire before either arena of its pair can close. Unknown completion retains the
 * entire pair through process teardown; neither a failed wait nor closing its partner is a retirement proof. */
uint32_t tensor_cards_drain(void)
{
	uint32_t retained = (1u << card_count) - 1u;
	const uint32_t members = gpu_splits[execution_placement].group_ranks;
	const result_status status = card_group_drain(
		&backend_cuda_value, cards, card_count, members,
		MACHINE_PRO_CARD, CARD_WAIT_LIMIT_NANOSECONDS, &retained);
	(void)status; /* retained remains the fail-closed ownership decision even after a failed wait */
	return retained;
}

int startup_placement_status(void)
{
	const struct startup_policy execution_policy = {
		.numerics = numerics,
		.placement = execution_placement,
		.cmp_order = cmp_order
	};
	if (startup_policy_admit(&execution_policy) != STATUS_OK) {
		(void)fprintf(
			stderr,
			"the requested TP placement is unsupported: tensor weight, state and program"
			" integration is not admitted by this build\n");
		return PROGRAM_FAILED;
	}
	const struct engine_option_values values = engine_values();
	return model_options()->startup_status(&values, stdout, stderr) ?
		       PROGRAM_SUCCEEDED :
		       PROGRAM_FAILED;
}
