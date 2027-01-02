/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_run.c: run_program and its step helpers.
 */
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "models/model_prompt.h"
#include "common/hooks.h"
#include "common/processor.h"
#include "common/refusal.h"
#include "engine/storage/load/loader.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/runtime/placement/placement.h"
#include "engine/storage/replicas/replicas.h"
#include "engine/engram/engram_disk.h"
#include "engine/engram/engram_fit.h"
#include "engine/storage/io/local_device.h"
#include "engine/storage/profile/storage_profile.h"
#include "engine/storage/autotune/storage_autotune.h"
#include "engine/storage/autotune/storage_autotune_load.h"
#include "engine/engram/engram_autotune.h"
#include "engine/engram/engram_profile.h"
#include "engine/server/server.h"
#include "engine/runtime/placement/session_fit.h"
#include "cli_stats_client.h"
#include "cli_policy.h"
#include "engine/topology/gpu_splits.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/storage/io/storage_snapshot.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "cli_model_folder.h"
#include "models/model_registry.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "cli_axes.h"
#include "cli_autotune.h"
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
#include "models/model_tensor.h"
#include "models/model_head_offload.h"
#include "models/model_encoder.h"
#include "engine/topology/machine_topology.h"

#define BYTES_PER_GIB 1073741824.0
#define SALT_OFFSET \
	0xCBF29CE484222325ull /* FNV-1a, 64 bits: a snapshot's arithmetic salt */
#define SALT_PRIME 0x100000001B3ull
#define CMP_SALT_TAG \
	0x434D505F4F524445ull /* separates relaxed CMP placement from the native PRO's salt */
#define LADDER_HALVES_SALT_TAG \
	0x48414C5645530000ull /* HALVES: --prefill_ladder_halves' programs */
#define JOIN_TAIL_SALT_TAG 0x4A4F494E5441494Cull /* JOINTAIL */
#define HOST_EXPERT_SALT_TAG \
	0x484F53545F455850ull /* HOST_EXP: host-expert layers keep reference expert order */
static double step_started_seconds; /* when the step that runs now began */

/* cli_state.h. The model's knobs that change its bits (CHANGES_BITS), each by its name and its values unless all are 0:
 * a later knob that is off leaves the identity of the sessions saved before it. */
uint64_t model_knobs_salt(uint64_t salt)
{
	const struct model_options_operations *const model = model_options();
	for (uint32_t row = 0; row < model->option_count; row++) {
		const struct number_option *const option = &model->options[row];
		uint32_t any = 0;
		for (uint32_t index = 0; index < option->most_numbers; index++)
			any |= option->numbers[index];
		if ((option->commands & CHANGES_BITS) == 0 || any == 0)
			continue;
		for (const char *letter = option->name; *letter != '\0';
		     letter++)
			salt = (salt ^ (unsigned char)*letter) * SALT_PRIME;
		for (uint32_t index = 0; index < option->most_numbers; index++)
			salt = (salt ^ option->numbers[index]) * SALT_PRIME;
	}
	return salt;
}

/* cli_state.h */
uint64_t placed_layers_salt(const struct pack_record *of_pack,
			    const uint32_t *card_of_unit, uint64_t salt)
{
	const struct pack_unit_record_2 *const units = pack_units_of(of_pack);
	const uint32_t unit_count = pack_header_of(of_pack)->unit_count;
	const bool is_relaxed = cmp_order == CMP_ORDER_RELAXED;
	for (uint32_t unit = 0; unit < unit_count; unit++)
		if (units[unit].unit_kind == PLACEMENT_UNIT_STAGE &&
		    units[unit].layer_index != PACK_NO_LAYER &&
		    descriptions[card_of_unit[unit]].arithmetic_class ==
			    ARITHMETIC_CLASS_SM_120_NATIVE)
			salt = (salt ^ units[unit].layer_index) * SALT_PRIME;
	if (is_relaxed)
		salt = (salt ^ CMP_SALT_TAG) * SALT_PRIME;
	for (uint32_t unit = 0; is_relaxed && unit < unit_count; unit++) {
		if (units[unit].unit_kind == PLACEMENT_UNIT_STAGE &&
		    units[unit].layer_index != PACK_NO_LAYER &&
		    descriptions[card_of_unit[unit]].arithmetic_class ==
			    ARITHMETIC_CLASS_SM_80)
			salt = (salt ^ units[unit].layer_index) * SALT_PRIME;
		if (units[unit].unit_kind == PLACEMENT_UNIT_ON_DEMAND &&
		    card_of_unit[unit] == PLACEMENT_IN_HOST_MEMORY)
			salt = (salt ^ HOST_EXPERT_SALT_TAG ^ unit) *
			       SALT_PRIME;
	}
	return salt;
}

/* cli_state.h. The knobs that choose a prompt's chunks and the rows of a step's program. A decode-round cap of the wide
 * rows is no cap (no chunk is wider), so it counts as none: a TP split's THIN serve of several sessions takes it by
 * default and then keeps the folder of one session (session_defaults). */
uint64_t step_forms_salt(uint64_t salt)
{
	const struct model_prefill_schedule *const schedule =
		model_options()->prefill_schedule;
	const uint32_t forms[] = {
		wide_rows,
		full_steps,
		prefill_cone,
		chunks_in_flight,
		prefill_margin,
		prefill_fast_plan,
		prefill_prefix_stable,
		prefill_chunk_rows,
		prefill_decode_rows == wide_rows ? 0u : prefill_decode_rows,
		prefill_tail_rows,
		prefill_front_tail,
		prefill_thin_tail,
		tp_pipeline_overlap,
		prefill_ladder_1024 != 0 ? schedule->ladder_top : 0,
		prefill_ladder_1536 != 0 ? schedule->ladder_1536_rows : 0,
		prefill_ladder_fine != 0 ? schedule->ladder_fine_count : 0
	};
	for (uint32_t index = 0; index < sizeof(forms) / sizeof(forms[0]);
	     index++)
		salt = (salt ^ forms[index]) * SALT_PRIME;
	for (uint32_t index = 0; index < PROGRAM_BATCH_COSTS; index++)
		salt = (salt ^ batch_rows[index]) * SALT_PRIME;
	/* on its own, so that every folder saved before keeps its name */
	if (prefill_join_tail != 0)
		salt = (salt ^ (JOIN_TAIL_SALT_TAG +
				(prefill_join_tail >= PREFILL_JOIN_PADDED ?
					 prefill_join_tail :
					 0u))) *
		       SALT_PRIME;
	if (prefill_ladder_halves != 0)
		salt = (salt ^ LADDER_HALVES_SALT_TAG) * SALT_PRIME;
	return salt;
}

/* Seconds on the monotonic clock; zero when it cannot be read. */
double monotonic_seconds(void)
{
	struct timespec now = { 0 };
	const bool clock_was_read = clock_gettime(CLOCK_MONOTONIC, &now) == 0;
	return clock_was_read ?
		       (double)now.tv_sec +
			       (double)now.tv_nsec / NANOSECONDS_PER_SECOND :
		       0.0;
}

/* struct load_request's progress: a slow load says that it moves, and one that hangs where it stopped. The loader's
 * readers wait for this: a stdout that takes no line goes without one. */
static void load_progress_written(uint64_t delivered_bytes, uint64_t all_bytes)
{
	struct pollfd out = { .fd = STDOUT_FILENO, .events = POLLOUT };
	if (poll(&out, 1u, 0) != 1 || (out.revents & POLLOUT) == 0)
		return;
	(void)printf("transfer: %.1f of %.1f GiB\n",
		     (double)delivered_bytes / BYTES_PER_GIB,
		     (double)all_bytes / BYTES_PER_GIB);
}

/* Ends a step: its line with its duration, or the error line that names it. True when it failed: the run ends. */
bool step_failed(const char *step_name, result_status status)
{
	const double now_seconds = monotonic_seconds();
	if (status == STATUS_OK) {
		(void)printf("%-20s %9.3f s\n", step_name,
			     now_seconds - step_started_seconds);
	} else { /* a product output, as the line of a step done: release compiles the log hooks out */
		(void)fprintf(stderr, "the step \"%s\" failed: %s%s%s\n",
			      step_name, status_text(status),
			      refusal_text()[0] != '\0' ? ": " : "",
			      refusal_text());
	}
	refusal_clear();
	step_started_seconds = now_seconds;
	return status != STATUS_OK;
}

/* --kernel_stack_release=1, before the fit reads the card's free memory: the driver's stack memory back
 * (backend_seam.h) and a line of the free memory before and after. A driver that keeps it stops no start: the fit
 * reads what is free. */
MUST_CHECK static result_status
card_stack_released(const struct backend_operations *backend, uint32_t card)
{
	struct card_description_record before = { 0 }, after = { 0 };
	if (kernel_stack_release == 0 || backend->kernel_stack_release == NULL)
		return STATUS_OK;
	result_status status =
		backend->card_describe(card_order[card], &before);
	if (status != STATUS_OK)
		return status;
	if (backend->kernel_stack_release(card_order[card]) != STATUS_OK) {
		(void)printf("card %" PRIu32
			     ": the driver keeps the kernels' stack memory\n",
			     card);
		return STATUS_OK;
	}
	status = backend->card_describe(card_order[card], &after);
	if (status == STATUS_OK)
		(void)printf(
			"card %" PRIu32
			": the kernels' stack memory released: %" PRIu64
			" -> %" PRIu64 " MiB free\n",
			card,
			(uint64_t)(before.memory_free_bytes / BYTES_PER_MIB),
			(uint64_t)(after.memory_free_bytes / BYTES_PER_MIB));
	return status;
}

/* A five-card pipeline's cards by class, in place of the axis rows' order or, where no row holds (load, --axes=off),
 * of the backend's: the four class-80 cards as the backend numbers them, then the class-120 card. Five cards that are
 * not four and one keep the order. */
MUST_CHECK static result_status
pipeline_cards_by_class(const struct backend_operations *backend)
{
	uint32_t order[MACHINE_MOST_CARDS] = { 0 }, class_80 = 0;
	bool pro_found = false;
	for (uint32_t card = 0; card < MACHINE_MOST_CARDS; card++) {
		struct card_description_record found = { 0 };
		const result_status status =
			backend->card_describe(card, &found);
		if (status != STATUS_OK)
			return status;
		if (found.arithmetic_class == ARITHMETIC_CLASS_SM_80)
			order[class_80++] = card;
		else if (found.arithmetic_class == ARITHMETIC_CLASS_SM_120) {
			order[MACHINE_CMP_CARDS] = card;
			pro_found = true;
		}
	}
	if (class_80 == MACHINE_CMP_CARDS && pro_found &&
	    memcmp(card_order, order, sizeof(order)) != 0) {
		(void)memcpy(card_order, order, sizeof(order));
		(void)printf("cards: the class-120 card, %" PRIu32
			     ", last (no --card_order was given)\n",
			     card_order[MACHINE_CMP_CARDS]);
	}
	return STATUS_OK;
}

/* The described cards of a split of four class-80 cards (gpu_splits.h) are such cards: a --card_order that names
 * another is refused with those that fit. */
MUST_CHECK static bool
four_cards_admitted(const struct backend_operations *backend,
		    uint32_t cards_found)
{
	const struct gpu_split *const split = &gpu_splits[execution_placement];
	uint32_t fitting[BACKEND_MAXIMUM_CARDS] = { 0 }, count = 0, card = 0;
	while (card < card_count &&
	       descriptions[card].arithmetic_class == ARITHMETIC_CLASS_SM_80)
		card++;
	if (split->card_count != MACHINE_CMP_CARDS || card == card_count)
		return true;
	(void)fprintf(
		stderr,
		"refused: --card_order: %s runs on class-80 cards alone, and card %" PRIu32
		" is none;",
		split->name, card_order[card]);
	if (gpu_split_cards_select(split, backend, cards_found, fitting,
				   &count) != STATUS_OK)
		(void)fprintf(stderr, " fewer than four are here");
	for (uint32_t index = 0; index < count; index++)
		(void)fprintf(stderr, "%s%" PRIu32,
			      index == 0 ? " these fit: " : ",",
			      fitting[index]);
	(void)fputc('\n', stderr);
	return false;
}

/* The cards a serve takes, as backend numbers and describes them (run_program's backend_cuda_value; a test's
 * stand-in of the workstation): with no --card_order the split's cards (gpu_split_cards_select: every card in the
 * backend's order, the TP4 map splits and PP4_FITQ2 four class-80 ones; pipeline_cards_by_class), each described into
 * descriptions; refused for no card, more than BACKEND_MAXIMUM_CARDS, a --card_order card the backend does not have or
 * one of another class than the split's (four_cards_admitted). */
MUST_CHECK result_status
serve_cards_describe(const struct backend_operations *backend)
{
	const bool every_card_is_taken = card_count == 0;
	uint32_t cards_found = 0;
	result_status status = backend->card_count(&cards_found);
	if (status == STATUS_OK &&
	    (cards_found == 0 || cards_found > BACKEND_MAXIMUM_CARDS)) {
		/* No card to load onto, or more cards than these arrays hold. */
		status = STATUS_UNSUPPORTED;
	}
	if (status == STATUS_OK && every_card_is_taken)
		status = gpu_split_cards_select(
			&gpu_splits[execution_placement], backend, cards_found,
			card_order, &card_count);
	if (status == STATUS_OK && card_count == MACHINE_MOST_CARDS &&
	    cards_found == MACHINE_MOST_CARDS && !word_given("--card_order=") &&
	    gpu_splits[execution_placement].shape == GPU_SPLIT_PIPELINE)
		status = pipeline_cards_by_class(backend);
	for (uint32_t card = 0; card < card_count && status == STATUS_OK;
	     card++) {
		status = card_order[card] >= cards_found ?
				 STATUS_INVALID_ARGUMENT /* no such card */
				 :
				 card_stack_released(backend, card);
		if (status == STATUS_OK)
			status = backend->card_describe(card_order[card],
							&descriptions[card]);
	}
	if (status == STATUS_OK && !four_cards_admitted(backend, cards_found))
		status = STATUS_UNSUPPORTED;
	return status;
}

/* Each card's arithmetic as the serve takes it, a line where it is not the reference's: the PRO's own unless
 * --pro_emulation=1 (the plan, programs and kernels follow the class), a CMP's relaxed order */
void serve_cards_arithmetic(void)
{
	for (uint32_t card = 0; card < card_count; card++) {
		if (descriptions[card].arithmetic_class ==
			    ARITHMETIC_CLASS_SM_80 &&
		    cmp_order == CMP_ORDER_RELAXED) {
			(void)printf(
				"card %" PRIu32
				": relaxed CMP trunk/expert order:"
				" sums and state bits change;"
				" --cmp_order=reference restores the reference order\n",
				card);
		}
		if (descriptions[card].arithmetic_class ==
			    ARITHMETIC_CLASS_SM_120 &&
		    pro_emulation == 0) {
			descriptions[card].arithmetic_class =
				ARITHMETIC_CLASS_SM_120_NATIVE;
			(void)printf(
				"card %" PRIu32
				": native arithmetic (its own tensor cores): outputs depend"
				" on the layers it holds; --pro_emulation=1: the same bits on every card,"
				" 2-4x slower\n",
				card);
		}
	}
}

/* The autotune stages after the copy, in their order (the owner's split of 9 Nov 2026): the load stage, then the
 * Engram stage; storage/autotune runs them from this table, the composition root's, and names neither */
const struct storage_autotune_stage cli_autotune_stages[CLI_AUTOTUNE_STAGES] = {
	{ "load", AUTOTUNE_STAGE_OPTION "load", storage_autotune_load_current,
	  storage_autotune_load_cli, AUTOTUNE_SECONDS_MOST, false },
	{ "engram", AUTOTUNE_STAGE_OPTION "engram",
	  storage_autotune_engram_current, storage_autotune_engram_cli,
	  AUTOTUNE_ENGRAM_SECONDS_MOST, true }
};
const struct storage_autotune_context cli_autotune_context = {
	CARD_WAIT_LIMIT_NANOSECONDS, STEP_DRIVER_ENGRAM_RECORDS
};

/* The engine's own device memory between the fit's read and the arenas, with margin: 11-12 MiB a card measured on
 * TP4_FITQ (13 Dec 2026) */
#define ARENA_ROOM_DRIFT_BYTES (64ull << 20u)

/* Before a card's arena opens (card: its place in card_order): its free memory read again. An arena that no longer
 * fits that free memory less the backend's reserve and --card_memory_kept_free_mib, the engine's own drift since the
 * fit (ARENA_ROOM_DRIFT_BYTES) allowed (another process took memory since the fit read it), is refused with a line
 * naming the card and the shortfall, before any weight moves. */
MUST_CHECK static result_status arena_room_held(uint32_t card,
						uint64_t arena_bytes)
{
	struct card_description_record now;
	const result_status status =
		backend_cuda_value.card_describe(card_order[card], &now);
	if (status != STATUS_OK)
		return status;
	const uint64_t kept =
		now.memory_reserved_bytes +
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	const uint64_t free_bytes =
		now.memory_free_bytes + ARENA_ROOM_DRIFT_BYTES;
	const uint64_t room = free_bytes > kept ? free_bytes - kept : 0u;
	if (arena_bytes <= room)
		return STATUS_OK;
	(void)fprintf(
		stderr,
		"refused: card %" PRIu32 " has %" PRIu64
		" MiB free before its arena of %" PRIu64
		" MiB (the fit counted %" PRIu64 " MiB free): %" PRIu64
		" MiB short after the backend's reserve and --card_memory_kept_free_mib; another process took card"
		" memory since the fit\n",
		card, (uint64_t)(now.memory_free_bytes / BYTES_PER_MIB),
		(uint64_t)(arena_bytes / BYTES_PER_MIB),
		(uint64_t)(descriptions[card].memory_free_bytes /
			   BYTES_PER_MIB),
		(uint64_t)((arena_bytes - room + BYTES_PER_MIB - 1u) /
			   BYTES_PER_MIB));
	return STATUS_OUT_OF_MEMORY;
}

/* Every TP card's arena still fits its card (arena_room_held), read before the first opens */
MUST_CHECK static result_status tensor_arenas_held(void)
{
	result_status status = STATUS_OK;
	for (uint32_t card = 0; card < card_count && status == STATUS_OK;
	     card++) {
		uint64_t arena_bytes = 0;
		status = instance.operations->arena_byte_count(plan, card,
							       &arena_bytes);
		status = status == STATUS_OK ?
				 arena_room_held(card, arena_bytes) :
				 status;
	}
	return status;
}

/* The TP split's cards opened and its weights loaded through the model's tensor table, the load's section applied
 * first */
MUST_CHECK static result_status tensor_cards_load(const void *tables,
						  uint64_t table_bytes)
{
	load_section_apply();
	/* A FITQ reader has one logical path but can load from several locations.
     * Report bytes and failed reads for each, including the host's preferred copy. */
	const struct snapshot_pack *overlay =
		fitq2_source_is_open() ? storage_snapshot_in_use() : NULL;
	const struct model_tensor_load_request request = {
		.backend = &backend_cuda_value,
		.cards = cards,
		.card_order = card_order,
		.card_count = card_count,
		.copy_count = overlay != NULL &&
					      overlay->copy_count > copy_count ?
				      overlay->copy_count :
				      copy_count,
		.storage = storage_operations,
		.reader = reader,
		.external_host_extents =
			engram_disk_external_extents(engram_disk),
		.wait_limit_nanoseconds = CARD_WAIT_LIMIT_NANOSECONDS,
		.load_threads = tp_load_threads,
		.load_reads_per_copy = tp_load_reads_per_copy,
		.load_host_reads_per_copy = tp_load_host_reads_per_copy,
		.load_host_threads = tp_load_host_threads,
		.load_copy_split = tp_load_copy_split,
		.load_piece_bytes = tp_load_piece_bytes,
		.load_copy_weights = tuned_load_active &&
						     load_tuned_weights != 0 ?
					     tuned_load_weights :
					     NULL,
		.tables = tables,
		.table_bytes = table_bytes,
		.out = stdout,
		.elastic_sessions = session_pool != 0,
		.granule_bytes_out = pool_granule_bytes
	};
	return model_tensor()->load(tensor_model, &request);
}

/* The model's dump what behind a generate (its program table's state_dump; STATUS_UNSUPPORTED without one) */
MUST_CHECK static result_status state_dump(enum model_state_dump what,
					   const char *path)
{
	return instance.operations->state_dump == NULL ?
		       STATUS_UNSUPPORTED :
		       instance.operations->state_dump(
			       plan, &backend_cuda_value, cards,
			       CARD_WAIT_LIMIT_NANOSECONDS, what, path, stderr);
}

/* DIAG_MOE_STATS=path (generate, capture, serve): the routed experts' prefill sums from zero behind the engine's
 * start, then to path behind the generation or the served requests (state_dump's MODEL_DUMP_MOE_STATS) */
static bool moe_stats_failed(bool write)
{
	const char *const path = getenv("DIAG_MOE_STATS");
	return path != NULL &&
	       step_failed(write ? "write the MoE stats" : "zero the MoE stats",
			   state_dump(MODEL_DUMP_MOE_STATS,
				      write ? path : NULL));
}

/* serve's mid-serve dump (DIAG_MOE_STATS, SIGUSR1: cli_serve.c), at the engine's idle point: the sums and rows so far
 * to path and path.layer<l> as behind the requests, then zeroed */
result_status moe_stats_written(const char *path)
{
	return state_dump(MODEL_DUMP_MOE_STATS, path);
}

#define BATCH_AUTO_EXECUTABLE \
	"/proc/self/exe" /* the rerun's program: this one, whatever path started it */

/* --- The BATCH fit oracle (concurrency=balanced's auto-batching, cli_axes.c batch_auto). A first run that may take
 * BATCH forks, in main() before any thread, card, socket or file of the run exists, two children whose parse is
 * pristine: each expands and parses the command with the split's BATCH set (axis_batch_oracle), one at
 * AXIS_BATCH_WIDE_SETTING's rows and one at the set's own, runs this program's own steps up to the TP fit with the
 * cards the parent describes (through a pipe: a child opens no card and no socket and writes to no output of the
 * parent's) and writes the most sessions BATCH holds (at an explicit count it does not hold: the most it does). Where
 * the row has fallback knobs the user's words leave to it (struct axis_choice batch_fallback, a TP4_FITQ BATCH's
 * --tp_draft_shards=0), two more children fit the set with them, at the same two rows. The parent, once its thin fit
 * resolved, reruns with BATCH (an exec) only where an oracle says BATCH holds at least max(thin, 2): at the wide rows
 * where those hold them, else the set's, else with the fallback knobs (wide rows first) where the set alone holds
 * fewer: a start BATCH cannot widen stays in this process. An explicit count thin steps do not hold takes the same
 * order, the count as its floor, before its refusal (batch_auto_explicit). A child whose BATCH expansion or parse is
 * refused answers 0 (BATCH holds none: thin steps, no rerun). A late, failed or crashed oracle of the set leaves
 * today's path (the exec at the set's rows, then the BATCH floor's fallback), and a line says so. --- */
#define BATCH_ORACLE_SLACK_SECONDS \
	10.0 /* the parent's wait for an answer past its own time from the fork to its thin fit */
#define ORACLE_STATUS_LINE_BYTES 256u /* a line of /proc/self/status */
#define ORACLE_DECIMAL_BASE 10
#define ORACLE_PIPE_ENDS 2 /* a pipe's read and write ends */
#define ORACLE_MS_PER_SECOND 1000.0
#define ORACLE_PAIR_BYTES 72u /* two oracles' answers, in a line's part */
#define ORACLE_LINE_BYTES 176u /* every oracle's */
/* each oracle's rerun word and route (cli_state.h enum oracle_kind) */
static const char *const rerun_words[ORACLES] = {
	AXIS_BATCH_AUTO_BATCH_WIDE, AXIS_BATCH_AUTO_BATCH,
	AXIS_BATCH_AUTO_BATCH_FALLBACK_WIDE, AXIS_BATCH_AUTO_BATCH_FALLBACK
};
static const char *const oracle_routes[ORACLES] = {
	"BATCH (concurrency=multiple's set) at --wide_rows=2048",
	"BATCH (concurrency=multiple's set)",
	"BATCH (concurrency=multiple's set) with its fallback knobs at --wide_rows=2048",
	"BATCH (concurrency=multiple's set) with its fallback knobs"
};
struct batch_oracle {
	pid_t pid; /* the child (parent side), else 0 */
	int cards_fd,
		answer_fd; /* the cards' pipe end and the answer's, each side its own */
};
static struct batch_oracle oracles[ORACLES] = { { 0, -1, -1 },
						{ 0, -1, -1 },
						{ 0, -1, -1 },
						{ 0, -1, -1 } };
static struct batch_oracle oracle_self = {
	0, -1, -1
}; /* in a child: its own pipe ends */
static bool oracle_is_child;
static double oracle_started; /* the fork's monotonic second (parent side) */

/* One thread in this process (Linux: /proc/self/status's Threads line): the fork's precondition. */
static bool single_threaded(void)
{
	FILE *const status = fopen("/proc/self/status", "re");
	char line[ORACLE_STATUS_LINE_BYTES];
	long threads = 0;
	while (status != NULL && fgets(line, sizeof(line), status) != NULL)
		if (strncmp(line, "Threads:", strlen("Threads:")) == 0)
			threads = strtol(line + strlen("Threads:"), NULL,
					 ORACLE_DECIMAL_BASE);
	if (status != NULL)
		(void)fclose(status);
	return threads == 1;
}

/* A child's descriptors: its standard ones on /dev/null, its two pipe ends, none other of the parent's. */
static bool oracle_child_descriptors(int cards_in, int answer_out)
{
	const int null = open("/dev/null", O_RDWR | O_CLOEXEC);
	bool ok = null >= 0;
	for (int standard = STDIN_FILENO; ok && standard <= STDERR_FILENO;
	     standard++)
		ok = dup2(null, standard) == standard;
	DIR *const open_files = opendir("/proc/self/fd");
	const int listing = open_files != NULL ? dirfd(open_files) : -1;
	for (struct dirent *entry = open_files != NULL ? readdir(open_files) :
							 NULL;
	     ok && entry != NULL; entry = readdir(open_files)) {
		const int descriptor =
			(int)strtol(entry->d_name, NULL, ORACLE_DECIMAL_BASE);
		if (descriptor > STDERR_FILENO && descriptor != cards_in &&
		    descriptor != answer_out && descriptor != listing)
			(void)close(descriptor);
	}
	if (open_files != NULL)
		(void)closedir(open_files);
	return ok && open_files != NULL;
}

/* A child's own state. The parent's record of the children forked before it holds descriptors closed here, whose
 * numbers this child's next files take: kept, oracle_cards_write would write into those files and close them. */
static bool oracle_child_begin(int cards_in, int answer_out)
{
	for (uint32_t kind = 0; kind < ORACLES; kind++)
		oracles[kind] = (struct batch_oracle){ 0, -1, -1 };
	oracle_is_child = true;
	oracle_self = (struct batch_oracle){ 0, cards_in, answer_out };
	return oracle_child_descriptors(cards_in, answer_out);
}

/* Child: its answer (the sessions BATCH holds; 0: none, a refused plan or a refused BATCH set), then its end. */
static void oracle_answer(uint32_t sessions)
{
	const ssize_t written =
		write(oracle_self.answer_fd, &sessions, sizeof(sessions));
	_exit(written == (ssize_t)sizeof(sessions) ? PROGRAM_SUCCEEDED :
						     PROGRAM_FAILED);
}

/* One child of kind (its pipes made here); false when it could not start (no oracle of that kind). */
static bool oracle_fork(enum oracle_kind kind, int argument_count,
			char **arguments)
{
	int cards_pipe[ORACLE_PIPE_ENDS] = { -1, -1 },
	    answer[ORACLE_PIPE_ENDS] = { -1, -1 };
	const pid_t parent = getpid();
	const pid_t child = pipe2(cards_pipe, O_CLOEXEC) == 0 &&
					    pipe2(answer, O_CLOEXEC) == 0 ?
				    fork() :
				    -1;
	if (child == 0) {
		/* the oracle: dies with its parent; its parse, fit and answer are run_program's own, then _exit */
		if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 ||
		    getppid() != parent ||
		    !oracle_child_begin(cards_pipe[0], answer[1]))
			_exit(PROGRAM_FAILED);
		axis_batch_oracle(kind == ORACLE_WIDE ||
					  kind == ORACLE_FALLBACK_WIDE,
				  kind == ORACLE_FALLBACK_WIDE ||
					  kind == ORACLE_FALLBACK);
		struct axis_arguments_record batch = { 0 };
		/* a refused BATCH set (its expansion or a refusal before the fit) holds none */
		if (!axis_expand(argument_count, arguments, &batch) ||
		    run_program(batch.count, batch.values, &batch) ==
			    PROGRAM_WRONG_USAGE)
			oracle_answer(0u);
		_exit(PROGRAM_FAILED); /* no answer: the parent takes today's path */
	}
	/* the parent keeps a started child's cards write end and answer read end, nothing else */
	for (int end = 0; end < ORACLE_PIPE_ENDS; end++) {
		if (cards_pipe[end] >= 0 && (child < 0 || end == 0))
			(void)close(cards_pipe[end]);
		if (answer[end] >= 0 && (child < 0 || end == 1))
			(void)close(answer[end]);
	}
	if (child > 0)
		oracles[kind] = (struct batch_oracle){ child, cards_pipe[1],
						       answer[0] };
	return child > 0;
}

/* The word of a serve's run with the savings of the cards' memory (savings_rerun), bound to this process's PID, which
 * an exec keeps: that run's own reruns are for the same count, so it stays, and a child's PID is another. */
#define SAVINGS_ENVIRONMENT "ANEMONE_FIT_SAVINGS"
#define SAVINGS_WORD_BYTES 24u
static void savings_word(char word[SAVINGS_WORD_BYTES])
{
	(void)snprintf(word, SAVINGS_WORD_BYTES, "%ld", (long)getpid());
}

void batch_oracle_start(int argument_count, char **arguments,
			const struct axis_arguments_record *thin)
{
	/* before the fork: the oracles plan as this run does */
	char process[SAVINGS_WORD_BYTES];
	savings_word(process);
	const char *const word = getenv(SAVINGS_ENVIRONMENT);
	session_savings = word != NULL && strcmp(word, process) == 0;
	if (thin == NULL || thin->batch_auto == NULL)
		return;
	const bool one_thread = single_threaded();
	(void)fflush(stdout);
	(void)fflush(stderr);
	oracle_started = monotonic_seconds();
	bool started = one_thread;
	const uint32_t kinds = thin->batch_fallback ? ORACLES :
						      ORACLE_FALLBACK_WIDE;
	for (uint32_t kind = 0; started && kind < kinds; kind++)
		started = oracle_fork((enum oracle_kind)kind, argument_count,
				      arguments);
	if (!started)
		(void)printf(
			"concurrency=balanced: no BATCH fit oracle (%s): a start that may take BATCH reruns to find "
			"its fit\n",
			one_thread ? "no fork" : "not single-threaded");
}

/* Child: the cards the parent described, in place of the backend's. */
MUST_CHECK static result_status oracle_cards_read(void)
{
	uint32_t count = 0;
	if (read(oracle_self.cards_fd, &count, sizeof(count)) !=
		    (ssize_t)sizeof(count) ||
	    count == 0 || count > BACKEND_MAXIMUM_CARDS ||
	    read(oracle_self.cards_fd, descriptions,
		 count * sizeof(descriptions[0])) !=
		    (ssize_t)(count * sizeof(descriptions[0])))
		return STATUS_INPUT_OUTPUT_ERROR;
	card_count = count;
	return STATUS_OK;
}

/* Parent: the cards it described, to each child (a child gone: its answer is missing, and today's path follows). */
static void oracle_cards_write(void)
{
	const size_t bytes = card_count * sizeof(descriptions[0]);
	for (uint32_t kind = 0; kind < ORACLES; kind++) {
		struct batch_oracle *const own = &oracles[kind];
		if (own->pid <= 0 || own->cards_fd < 0)
			continue;
		const bool sent =
			write(own->cards_fd, &card_count, sizeof(card_count)) ==
				(ssize_t)sizeof(card_count) &&
			write(own->cards_fd, descriptions, bytes) ==
				(ssize_t)bytes;
		(void)sent;
		(void)close(own->cards_fd);
		own->cards_fd = -1;
	}
}

static int64_t oracle_answers[ORACLES] = { -1, -1, -1, -1 };

/* Parent: each oracle's answer (-1: none) when wanted, within the bound of the parent's own time from the fork to its
 * thin fit and BATCH_ORACLE_SLACK_SECONDS; every child reaped (killed first when late or not wanted). A later call
 * gives the answers read before. */
static void oracle_answers_read(bool wanted, int64_t answers_out[ORACLES])
{
	const double now = monotonic_seconds();
	const double deadline =
		now + (now - oracle_started) + BATCH_ORACLE_SLACK_SECONDS;
	for (uint32_t kind = 0; kind < ORACLES; kind++) {
		struct batch_oracle *const own = &oracles[kind];
		answers_out[kind] = oracle_answers[kind];
		if (own->pid <= 0)
			continue;
		const double left = deadline - monotonic_seconds();
		struct pollfd ready = { own->answer_fd, POLLIN, 0 };
		uint32_t sessions = 0;
		const bool answered =
			wanted && left > 0.0 &&
			poll(&ready, 1, (int)(left * ORACLE_MS_PER_SECOND)) ==
				1 &&
			read(own->answer_fd, &sessions, sizeof(sessions)) ==
				(ssize_t)sizeof(sessions);
		if (!answered)
			(void)kill(own->pid, SIGKILL);
		int child_status = 0;
		(void)waitpid(own->pid, &child_status, 0);
		(void)close(own->answer_fd);
		if (own->cards_fd >= 0)
			(void)close(own->cards_fd);
		*own = (struct batch_oracle){ 0, -1, -1 };
		oracle_answers[kind] = answered ? (int64_t)sessions : -1;
		answers_out[kind] = oracle_answers[kind];
	}
}

/* Parent: oracles no thin fit consulted, killed and reaped (none: nothing). */
static void oracle_stop(void)
{
	int64_t unused[ORACLES];
	oracle_answers_read(false, unused);
}

/* A concurrency=balanced serve's rerun (cli_axes.h AXIS_BATCH_AUTO_ENVIRONMENT): the command's own words again, in
 * this process (its listener, files and cards are closed on exec), with batch_rerun_word's word in the environment.
 * Returns only when the exec failed: the run then goes on as it is. */
static void batch_auto_rerun(const struct axis_arguments_record *axis_arguments,
			     const char *kind, struct batch_floors floors,
			     bool over_rung)
{
	char word[BATCH_AUTO_WORD_BYTES];
	batch_rerun_word(word, kind, floors, over_rung);
	if (setenv(AXIS_BATCH_AUTO_ENVIRONMENT, word, 1) != 0)
		return;
	(void)fflush(stdout);
	(void)fflush(stderr);
	(void)execv(BATCH_AUTO_EXECUTABLE, axis_arguments->explicit_values);
	(void)fprintf(
		stderr,
		"concurrency=%s: the rerun failed (%s); this run goes on\n",
		axis_arguments->thin_if_refused ? "multiple" : "balanced",
		strerror(errno));
}

/* The fit ladder's rerun's word in the environment: this process's PID, which an exec keeps (another's is none) */
#define FIT_RUNG_ENVIRONMENT "ANEMONE_FIT_LADDER"
static void fit_rung_word(char word[BATCH_AUTO_WORD_BYTES])
{
	(void)snprintf(word, BATCH_AUTO_WORD_BYTES, "%ld", (long)getpid());
}

/* Whether this run is the ladder's rerun: its rung was weighed against the others, so where it holds sessions the
 * ladder is not asked again (the words left would add their settings to the rung's). The word is cleared once read:
 * nothing the run starts inherits it. */
static bool fit_rung_rerun_taken(void)
{
	char process[BATCH_AUTO_WORD_BYTES];
	fit_rung_word(process);
	const char *const word = getenv(FIT_RUNG_ENVIRONMENT);
	const bool is_taken = word != NULL && strcmp(word, process) == 0;
	(void)unsetenv(FIT_RUNG_ENVIRONMENT);
	return is_taken;
}

/* Whether the ladder's rerun runs with a rung, not with the split's spare word alone, which no BATCH was weighed
 * against: fit_rung_rerun puts the words it takes before the command's, a rung's first. */
static bool fit_rung_leads(const struct axis_arguments_record *axis_arguments)
{
	const char *const spare =
		model_options()->splits[execution_placement].fit_spare_word;
	return spare == NULL ||
	       strcmp(axis_arguments
			      ->explicit_values[ARGUMENTS_BEFORE_THE_OPTIONS],
		      spare) != 0;
}

/* The split's fit ladder's rerun (cli_fit.c fit_rung_for: rung, NULL for none, and the sessions it holds; spared_from
 * nonzero: the sessions the command's settings hold, which its spare word raises or holds alone, or of which the rung
 * holds more, cli_fit.c fit_rung_over): the command's own words with the rung's after the command word, as the
 * user's, in this process as batch_auto_rerun's. A rung whose keys the command gives is never taken, so a rerun's
 * refusal ends the ladder. A smaller front is a new fit, without a rung marker. Returns only on exec failure. */
static void fit_rerun(const struct axis_arguments_record *axis_arguments,
		      const char *rung, uint32_t sessions, uint32_t spared_from,
		      const struct program_limits *limits, bool front)
{
	const int count = axis_arguments->explicit_count;
	char *const words = strdup(rung);
	char **const values = (char **)calloc(
		(size_t)count + FIT_RUNG_WORDS_MOST + 1u, sizeof(*values));
	if (words == NULL || values == NULL) {
		(void)fputs(
			"session slots: the fit ladder has no memory to run again\n",
			stderr);
		free(words);
		free((void *)values);
		return;
	}
	int taken = 0;
	for (; taken < ARGUMENTS_BEFORE_THE_OPTIONS; taken++)
		values[taken] = axis_arguments->explicit_values[taken];
	for (char *word = words; word != NULL; taken++) {
		values[taken] = word;
		word = strchr(word, '\n');
		if (word != NULL)
			*word++ = '\0';
	}
	if (!front)
		fit_rung_report(stdout, rung, sessions, spared_from,
				limits->context_token_limit);
	/* a rung word in place of an axis set's own (focus=decode's draft layers, say), said plainly */
	const char *const focus = axis_arguments->selected[AXIS_FOCUS_VALUE];
	const bool spared_alone = spared_from == 1u && sessions == 1u;
	const char *const dropped_for = spared_alone ? "for one session of" :
						       "to fit";
	for (int index = ARGUMENTS_BEFORE_THE_OPTIONS; index < taken; index++)
		for (int set = 0; set < axis_arguments->count; set++) {
			const char *const given = axis_arguments->values[set];
			const size_t key_bytes =
				strcspn(values[index], "=") + 1u;
			if (axis_word_inserted(given) &&
			    strncmp(given, values[index], key_bytes) == 0 &&
			    strcmp(given, values[index]) != 0)
				(void)printf(
					"session slots: %s%s%sthe axes' %s dropped to %s %s %" PRIu32
					" tokens\n",
					focus != NULL ? "focus=" : "",
					focus != NULL ? focus : "",
					focus != NULL ? ": " : "", given,
					values[index], dropped_for,
					limits->context_token_limit);
		}
	for (int index = ARGUMENTS_BEFORE_THE_OPTIONS; index < count; index++)
		values[taken++] = axis_arguments->explicit_values[index];
	if (!front) {
		char word[BATCH_AUTO_WORD_BYTES];
		fit_rung_word(word);
		(void)setenv(FIT_RUNG_ENVIRONMENT, word, 1);
	}
	oracle_stop();
	(void)fflush(stdout);
	(void)fflush(stderr);
	(void)execv(BATCH_AUTO_EXECUTABLE, values);
	(void)fprintf(stderr,
		      "session slots: the fit ladder's rerun failed (%s)\n",
		      strerror(errno));
	free(words);
	free((void *)values);
}

static void fit_rung_rerun(const struct axis_arguments_record *axis_arguments,
			   const char *rung, uint32_t sessions,
			   uint32_t spared_from,
			   const struct program_limits *limits)
{
	if (rung != NULL)
		fit_rerun(axis_arguments, rung, sessions, spared_from, limits,
			  false);
}

/* The automatic large front would give both oracles the same rows. Use the wide one for the smaller
 * front instead. The set's oracle keeps the large rows. If the smaller front wins, start its own
 * fit from the original words, including its ladder. front_settings then supplies its math and join. */
static void front_fit_rerun(const struct axis_arguments_record *arguments,
			    const struct program_limits *limits, uint32_t large,
			    uint32_t smaller)
{
	if (arguments->batch_auto != NULL) {
		int64_t held[ORACLES];
		oracle_answers_read(true, held);
		if (session_slots_max) {
			if (held[ORACLE_WIDE] > (int64_t)smaller)
				smaller = (uint32_t)held[ORACLE_WIDE];
			if (held[ORACLE_FALLBACK_WIDE] > (int64_t)smaller)
				smaller = (uint32_t)held[ORACLE_FALLBACK_WIDE];
			/* The rest of this run prices only the large front, at both names for its rows. */
			oracle_answers[ORACLE_WIDE] = held[ORACLE_SET];
			oracle_answers[ORACLE_FALLBACK_WIDE] =
				held[ORACLE_FALLBACK];
		}
		uint32_t kind;
		large = (uint32_t)batch_oracle_best(oracle_answers, large,
						    &kind);
	}
	const uint32_t least = front_sessions_needed();
	if (large >= least && large >= smaller)
		return;
	(void)printf(
		"exactness=fast: --wide_rows=%u holds %u session(s) and needs at least %u, "
		"fitting " AXIS_BATCH_WIDE_SETTING " (%u before the ladder)\n",
		wide_rows, large, least, smaller);
	fit_rerun(arguments, AXIS_BATCH_WIDE_SETTING, smaller, large, limits,
		  true);
}

/* A given count of sessions that neither thin steps, BATCH nor the fit ladder holds: the command once more, from its
 * start, with knobs' savings of the cards' memory (savings_open; NULL: none is left). Returns only when no rerun took
 * place. */
static void savings_rerun(const struct axis_arguments_record *axis_arguments,
			  const char *knobs,
			  const struct program_limits *limits)
{
	if (knobs == NULL || axis_arguments == NULL)
		return;
	char word[SAVINGS_WORD_BYTES];
	savings_word(word);
	if (setenv(SAVINGS_ENVIRONMENT, word, 1) != 0)
		return;
	(void)printf(
		"session slots: %" PRIu32 " session(s) of %" PRIu32
		" tokens fit the cards in no form of this command: it runs again with what %s"
		" may save of their memory (the same outputs)\n",
		limits->session_capacity, limits->context_token_limit, knobs);
	oracle_stop();
	(void)fflush(stdout);
	(void)fflush(stderr);
	(void)execv(BATCH_AUTO_EXECUTABLE, axis_arguments->explicit_values);
	(void)fprintf(stderr, "session slots: that run failed (%s)\n",
		      strerror(errno));
}

/* Whether the command gives --wide_rows itself: every BATCH fit oracle, and its rerun, then runs those rows */
static bool rows_given(const struct axis_arguments_record *axis_arguments)
{
	return axis_arguments->front_count != 0 ||
	       explicit_key("--wide_rows=", axis_arguments->explicit_count,
			    axis_arguments->explicit_values);
}

/* An oracle's route, named without the wide rows where the command gives its own */
static const char *
oracle_route(const struct axis_arguments_record *axis_arguments, uint32_t kind)
{
	const bool given = rows_given(axis_arguments);
	return oracle_routes[given && kind == ORACLE_WIDE ? ORACLE_SET :
			     given && kind == ORACLE_FALLBACK_WIDE ?
							    ORACLE_FALLBACK :
							    kind];
}

/* Two oracles' answers: at the set's rows and at the wide ones, one where the command gives its rows */
static void oracle_pair_text(const int64_t held[ORACLES], enum oracle_kind own,
			     enum oracle_kind wide, bool given,
			     char text[ORACLE_PAIR_BYTES])
{
	if (given)
		(void)snprintf(text, ORACLE_PAIR_BYTES, "%" PRId64, held[own]);
	else
		(void)snprintf(text, ORACLE_PAIR_BYTES,
			       "%" PRId64 ", %" PRId64 " at --wide_rows=2048",
			       held[own], held[wide]);
}

/* The oracles' answers as a line's part, the fallback ones' where one of them answered */
static void oracles_text(const struct axis_arguments_record *axis_arguments,
			 const int64_t held[ORACLES],
			 char text[ORACLE_LINE_BYTES])
{
	const bool given = rows_given(axis_arguments),
		   fallback = held[ORACLE_FALLBACK] >= 0 ||
			      held[ORACLE_FALLBACK_WIDE] >= 0;
	char set_held[ORACLE_PAIR_BYTES], fallback_held[ORACLE_PAIR_BYTES] = "";
	oracle_pair_text(held, ORACLE_SET, ORACLE_WIDE, given, set_held);
	if (fallback)
		oracle_pair_text(held, ORACLE_FALLBACK, ORACLE_FALLBACK_WIDE,
				 given, fallback_held);
	(void)snprintf(text, ORACLE_LINE_BYTES, "%s%s%s", set_held,
		       fallback ? "; with its fallback knobs " : "",
		       fallback_held);
}

/* The BATCH route a concurrency=balanced serve's first run takes once its thin fit resolved sessions: its oracle
 * (batch_oracle_taken's, or, with the split's batch_most_sessions, batch_oracle_most's), *floor_out the least its rerun
 * serves (batch_least_over_thin); ORACLES (floor 0 where BATCH is not asked) for thin steps, no rerun. */
static uint32_t
batch_route_after_fit(const struct axis_arguments_record *axis_arguments,
		      uint32_t sessions, uint32_t context_most, bool rung_rerun,
		      int64_t held[ORACLES], uint32_t *floor_out)
{
	const struct axis_choice *const batch =
		axis_arguments != NULL ? axis_arguments->batch_auto : NULL;
	*floor_out = 0;
	if (batch == NULL || batch_serving() || sessions == 0u)
		return ORACLES;
	uint32_t floor = batch_least_over_thin(axis_arguments, context_most,
					       rung_rerun, sessions);
	if (floor > batch->serve_slots_most)
		return ORACLES;
	/* the BATCH fit oracles' answers: the first that holds the floor (batch_most_sessions: and a full step, or the
	 * most any of them holds), the wide rows before the set's and the set alone before its fallback knobs; the
	 * set's rows where its oracle gave no answer; none: thin steps here and no rerun */
	oracle_answers_read(true, held);
	if (batch_one_wide(axis_arguments, sessions, held))
		floor = 1u;
	*floor_out = floor;
	const uint32_t search_end = batch_search_end(batch);
	return search_end != 0u ?
		       batch_oracle_most(held, floor, search_end, false) :
		       batch_oracle_taken(held, floor);
}

/* A concurrency=balanced serve's first run, once its thin fit resolved sessions (cli_axes.c batch_auto): the command
 * runs again with its split's multiple row's BATCH set, which then serves as many sessions as it fits (the owner's
 * rule), where that holds cli_fit.c batch_least_over_thin's (batch_auto_floor); where it does not, or with BATCH
 * already chosen, thin steps stay. */
static void
batch_auto_after_fit(const struct axis_arguments_record *axis_arguments,
		     uint32_t sessions, uint32_t context_most, bool rung_rerun)
{
	int64_t held[ORACLES] = { 0 };
	uint32_t floor = 0;
	const uint32_t taken = batch_route_after_fit(axis_arguments, sessions,
						     context_most, rung_rerun,
						     held, &floor);
	if (floor == 0u)
		return;
	char answers[ORACLE_LINE_BYTES];
	oracles_text(axis_arguments, held, answers);
	if (taken == ORACLES) {
		(void)printf(
			"concurrency=balanced: %" PRIu32
			" session(s) fit with thin steps; BATCH holds %s (its fit oracle), under its floor of %" PRIu32
			": thin steps, no rerun\n",
			sessions, answers, floor);
		if (held[ORACLE_SET] >= AXIS_BATCH_AUTO_LEAST_SESSIONS &&
		    batch_set_serves_held(axis_arguments, context_most))
			(void)printf(
				"concurrency=balanced: --concurrency=multiple serves BATCH's %" PRId64
				", whose sessions step together\n",
				held[ORACLE_SET]);
		return;
	}
	if (taken == ORACLE_SET && held[ORACLE_SET] < 0)
		(void)printf(
			"concurrency=balanced: no answer from the BATCH fit oracle: the command runs again with "
			"BATCH, which runs thin steps again below its floor\n");
	(void)printf(
		"concurrency=balanced: %" PRIu32
		" session(s) fit with thin steps, which serve them one at a time; %s steps them together: the command "
		"runs again with it, to serve as many as BATCH fits (at least %" PRIu32
		"; its fit oracle: %s)\n",
		sessions, oracle_route(axis_arguments, taken), floor, answers);
	/* a rung's rerun holds them with the rung's words, which --concurrency=single alone may not take */
	if (held[taken] >= 0 && (int64_t)sessions > held[taken])
		(void)printf(
			"concurrency=balanced: BATCH, whose sessions step together, is taken though thin steps hold "
			"more; %s the %" PRIu32 "\n",
			rung_rerun ? "the fit ladder's hold" :
				     "--concurrency=single serves",
			sessions);
	wide_rows_report(stdout, axis_arguments, held, taken, context_most);
	batch_auto_rerun(axis_arguments, rerun_words[taken],
			 batch_floors_of(axis_arguments, held, taken, floor),
			 false);
}

/* A concurrency=balanced serve's first run at --session_slots=max whose thin steps hold no session (thin 0), or fewer
 * than rung (NULL: none holds one), its split's fit ladder's, which holds rung_sessions (cli_fit.c fit_rung_for,
 * fit_rung_over): the route of the most sessions (the owner's rule; a tie the rung's, but BATCH's over a rung of its
 * own, narrower rows, or at the wide rows; on the elastic pool a BATCH that fills its step over less than half as many
 * again as that step, batch_weighs_more), so the command runs again with BATCH where one of its fit oracles wins
 * (batch_oracle_over_rung), its floor one more than the rung's sessions, at most BATCH's most and what that oracle
 * holds (the rerun word's AXIS_BATCH_AUTO_OVER_RUNG); else a line says the rung's route stays (with no rung the
 * refusal follows). Returns only when no rerun took place. */
static void batch_over_rung(const struct axis_arguments_record *axis_arguments,
			    uint32_t thin, const char *rung,
			    uint32_t rung_sessions, uint32_t context_most)
{
	const struct axis_choice *const batch =
		axis_arguments != NULL ? axis_arguments->batch_auto : NULL;
	if (batch == NULL || batch_serving())
		return;
	int64_t held[ORACLES];
	oracle_answers_read(true, held);
	const uint32_t most = batch->serve_slots_most;
	const uint32_t taken = batch_oracle_over_rung(
		axis_arguments, held, rung_sessions, fit_rung_yields_tie(rung),
		batch_full_step(batch), batch_weighs_more(),
		batch_search_end(batch));
	if (taken == ORACLES && rung_sessions == 0u)
		return;
	uint32_t floor = rung_sessions < AXIS_BATCH_AUTO_LEAST_SESSIONS ?
				 AXIS_BATCH_AUTO_LEAST_SESSIONS :
			 rung_sessions < most ? rung_sessions + 1u :
						most;
	if (taken < ORACLES && held[taken] < (int64_t)floor)
		floor = (uint32_t)held[taken]; /* a tie, or a full step's */
	if (taken < ORACLES && held[taken] < (int64_t)rung_sessions)
		(void)printf(
			"concurrency=balanced: on the elastic pool a BATCH that fills its step of %" PRIu32
			", whose sessions step together, is taken over a fit ladder of less than half as many again\n",
			batch_full_step(batch));
	char answers[ORACLE_LINE_BYTES];
	oracles_text(axis_arguments, held, answers);
	(void)printf(
		"concurrency=balanced: thin steps hold %" PRIu32
		" session(s) at this command's settings, the split's fit ladder %" PRIu32
		" (one at a time); BATCH's fit oracle: %s; the route of the most sessions (a tie the rung's, but "
		"BATCH's over a rung of narrower rows or at the wide rows; BATCH at least %u): %s%s\n",
		thin, rung_sessions, answers,
		floor == 1u ? 1u : AXIS_BATCH_AUTO_LEAST_SESSIONS,
		taken == ORACLES ? "the fit ladder's" :
				   oracle_route(axis_arguments, taken),
		taken == ORACLES ? "" : ", which the command runs again with");
	if (taken < ORACLES) {
		wide_rows_report(stdout, axis_arguments, held, taken,
				 context_most);
		batch_auto_rerun(axis_arguments, rerun_words[taken],
				 batch_floors_of(axis_arguments, held, taken,
						 floor),
				 true);
	}
}

/* A serve at --session_slots=max whose thin steps hold sessions (thin): the rung of its fit ladder that holds more than
 * they do, where it is weighed (cli_fit.c fit_rung_over), and its sessions, unless concurrency=balanced takes BATCH
 * over it (batch_over_rung: then no return); NULL: the run's route stays. */
static const char *
rung_over_fit(const struct axis_arguments_record *axis_arguments, uint32_t thin,
	      const struct program_limits *limits, uint64_t kept_free_bytes,
	      uint32_t *unit_homes, uint32_t enough, uint32_t *sessions_out)
{
	const char *const rung = fit_rung_over(thin, limits, kept_free_bytes,
					       unit_homes, axis_arguments,
					       enough, sessions_out);
	if (rung != NULL)
		batch_over_rung(axis_arguments, thin, rung, *sessions_out,
				limits->context_token_limit);
	return rung;
}

/* A concurrency=balanced serve's first run at an explicit --session_slots its thin steps do not hold (cli_axes.c
 * batch_auto: 2 to its multiple row's most): the BATCH fit oracles, taken as batch_auto_after_fit takes them with the
 * count as the floor, so the first that holds it reruns the command with BATCH, which serves the count. thin_most, the
 * most thin steps hold, is the count or more where they hold it only without --rows' default second program
 * (second_rows_keep). Returns only when no rerun took place: true where none holds it (the split's fit ladder is asked
 * next, then batch_best_report). */
static bool
batch_auto_explicit(const struct axis_arguments_record *axis_arguments,
		    uint32_t sessions, uint32_t thin_most)
{
	const struct axis_choice *const batch =
		axis_arguments != NULL ? axis_arguments->batch_auto : NULL;
	if (batch == NULL || batch_serving() ||
	    sessions < AXIS_BATCH_AUTO_LEAST_SESSIONS ||
	    sessions > batch->serve_slots_most)
		return false;
	int64_t held[ORACLES];
	oracle_answers_read(true, held);
	const uint32_t taken = batch_oracle_taken(held, sessions);
	if (taken == ORACLES)
		return true;
	char answers[ORACLE_LINE_BYTES];
	oracles_text(axis_arguments, held, answers);
	if (thin_most < sessions)
		(void)printf("concurrency=balanced: %" PRIu32
			     " sessions do not fit with thin steps (%" PRIu32
			     " do)",
			     sessions, thin_most);
	else
		(void)printf(
			"concurrency=balanced: %" PRIu32
			" sessions fit with thin steps only without --rows' second program",
			sessions);
	(void)printf(
		"; %s %s: the command runs again with it (its fit oracle: %s)\n",
		oracle_route(axis_arguments, taken),
		held[taken] < 0 ?
			"gave no answer (below the count the rerun runs thin steps again)" :
			"holds them",
		answers);
	wide_rows_report(stdout, axis_arguments, held, taken,
			 options_limits().context_token_limit);
	batch_auto_rerun(axis_arguments, rerun_words[taken],
			 batch_floors_of(axis_arguments, held, taken, sessions),
			 false);
	return false;
}

/* The line before the refusal of a count that neither thin steps, BATCH (batch_auto_explicit) nor the split's fit
 * ladder holds: the better of thin steps' most and the oracles', its sessions and route (the refusal then names thin
 * steps' count as theirs alone, cli_fit.c sessions_refused) */
static void
batch_best_report(const struct axis_arguments_record *axis_arguments,
		  uint32_t sessions, uint32_t thin_most)
{
	int64_t held[ORACLES];
	oracle_answers_read(true, held);
	uint32_t best_kind = ORACLES;
	const int64_t best = batch_oracle_best(held, thin_most, &best_kind);
	char answers[ORACLE_LINE_BYTES];
	oracles_text(axis_arguments, held, answers);
	(void)fprintf(
		stderr,
		"concurrency=balanced: %" PRIu32
		" sessions fit neither with thin steps (%" PRIu32
		") nor with BATCH (its fit oracle: %s): the better of the two is %" PRId64
		" session(s), with %s; the split's fit ladder may hold more\n",
		sessions, thin_most, answers, best,
		best_kind == ORACLES ? "thin steps" :
				       oracle_route(axis_arguments, best_kind));
}

/* The BATCH rerun (batch_floor: batch_least_over_thin's, the least taken over the fit ladder's rung, or the count
 * --session_slots asks for; at the wide rows what they were chosen for), once its own fit planned (planned) sessions:
 * fewer, or a refused plan, run the command again at the set's own rows (batch_back), else with thin steps (the first
 * run's), so that the default never serves fewer on BATCH than that floor; else a line
 * says so. Returns only when that exec failed (the plan's outcome then stands). */
static void batch_auto_floor(const struct axis_arguments_record *axis_arguments,
			     result_status planned, uint32_t sessions)
{
	const unsigned floor =
		axis_arguments != NULL ? axis_arguments->batch_floor : 0u;
	if (floor == 0u)
		return;
	const enum batch_next next =
		batch_next_of(axis_arguments, planned, sessions);
	if (next == BATCH_NEXT_SERVES) {
		(void)printf(
			"concurrency=balanced: BATCH serves %" PRIu32
			" session%s (its floor %u: %s)\n",
			sessions, sessions == 1u ? "" : "s", floor,
			floor == 1u ?
				"the fit at --wide_rows=2048" :
			axis_arguments->batch_count_asked ?
				"the count --session_slots asks for" :
			axis_arguments->batch_back != 0u ?
				"what the first run chose these rows for" :
			axis_arguments->batch_over_rung ?
				"the least taken over the first run's fit ladder rung" :
			floor == batch_full_step(axis_arguments->choice) ?
				"a full step's sessions" :
				"the first run's sessions, at least 2");
		return;
	}
	(void)printf(
		"concurrency=balanced: BATCH %s %u sessions (%s): the command runs again with %s\n",
		planned == STATUS_OK ? "holds fewer than its floor of" :
				       "was refused at its floor of",
		floor, planned == STATUS_OK ? "its fit" : status_text(planned),
		next == BATCH_NEXT_SET_ROWS ?
			"BATCH in narrower chunks of a prompt" :
			"thin steps");
	batch_auto_rerun(
		axis_arguments,
		next == BATCH_NEXT_THIN ? AXIS_BATCH_AUTO_THIN :
		axis_arguments->batch_fallback ?
					  AXIS_BATCH_AUTO_BATCH_FALLBACK :
					  AXIS_BATCH_AUTO_BATCH,
		(struct batch_floors){ axis_arguments->batch_back, 0 },
		next == BATCH_NEXT_SET_ROWS && axis_arguments->batch_over_rung);
}

int run_program(int argument_count, char **arguments,
		const struct axis_arguments_record *axis_arguments)
{
	uint64_t budget_bytes_of_card[BACKEND_MAXIMUM_CARDS] = { 0 };
	uint64_t weight_budget_bytes_of_card[BACKEND_MAXIMUM_CARDS] = { 0 };
	struct model_description_record model_description = { 0 };
	struct text_tokenizer *tokenizer = NULL;
	char *front_end_files[FRONT_END_FILES] = { NULL };
	uint64_t front_end_byte_counts[FRONT_END_FILES] = { 0 };
	char *prompt = NULL;
	size_t prompt_byte_count = 0;
	uint32_t *token_ids = NULL;
	uint32_t token_count = 0;
	uint32_t *card_of_unit = NULL;
	uint32_t on_demand_units_per_owner = 0;
	result_status status = STATUS_OK;
	double first_step_started_seconds = 0.0;
	bool failed = false;
	/* From the first log, a closed pipe is an error, not a signal.
	 * Descriptors 0 to 2 are open first: the lowest free descriptor proves those below it are open. */
	(void)signal(SIGPIPE, SIG_IGN);
	for (int descriptor = STDIN_FILENO; descriptor <= STDERR_FILENO;
	     descriptor++) {
		if (fcntl(descriptor, F_GETFD) < 0 &&
		    open("/dev/null", O_RDWR) != descriptor) {
			LOG_ERROR(
				"descriptor %d is closed and could not be opened",
				descriptor);
			return PROGRAM_FAILED;
		}
	}
	(void)setvbuf(stdout, NULL, _IOLBF,
		      0); /* a step's line appears when the step is done */
	/* the build's model list, once at start */
	if (model_registry_check() != STATUS_OK)
		return PROGRAM_FAILED;
	if (argument_count == ARGUMENTS_BEFORE_THE_OPTIONS &&
	    strcmp(arguments[1], "--version") == 0)
		return printf("%sBuilt for %s\n", PROGRAM_ATTRIBUTION_NOTICE,
			      processor_build_name) < 0 ?
			       PROGRAM_FAILED :
			       PROGRAM_SUCCEEDED;
	if (argument_count > 1 && strcmp(arguments[1], "stats") == 0) {
		return stats_client_cli(argument_count, arguments);
	}
	if (argument_count > 1 && strcmp(arguments[1], "keygen") == 0) {
		return server_keygen_cli(argument_count, arguments);
	}
	if (argument_count == ARGUMENTS_BEFORE_THE_OPTIONS + 1 &&
	    strcmp(arguments[1], "storage-report") == 0) {
		int report_exit = EXIT_FAILURE;
		if (stage_profile_open(arguments[ARGUMENTS_BEFORE_THE_OPTIONS],
				       &report_exit))
			return report_exit;
	}
	if (argument_count > 1 &&
	    (strcmp(arguments[1], "storage-profile") == 0 ||
	     strcmp(arguments[1], "storage-device") == 0 ||
	     strcmp(arguments[1], "storage-room") == 0 ||
	     strcmp(arguments[1], "storage-report") == 0 ||
	     strcmp(arguments[1], "storage-scan") == 0))
		return storage_profile_cli(argument_count, arguments,
					   &storage_engram_member);
	if (argument_count > 1 && strcmp(arguments[1], "autotune") == 0)
		return storage_autotune_cli(argument_count, arguments,
					    cli_autotune_stages,
					    CLI_AUTOTUNE_STAGES,
					    &cli_autotune_context);
	if (argument_count > 1 && strcmp(arguments[1], "replicas") == 0)
		return replicas_cli(argument_count, arguments);
	if (argument_count > 1 && strcmp(arguments[1], "replicate") == 0) {
		return replicate_cli(argument_count, arguments);
	}
	if (scheduling_help_asked(argument_count, arguments)) {
		scheduling_usage(stdout);
		return PROGRAM_SUCCEEDED;
	}
	parse_given_words(
		axis_arguments != NULL ? axis_arguments->explicit_count :
					 argument_count,
		axis_arguments != NULL ? axis_arguments->explicit_values :
					 arguments);
	if (!parse_arguments(argument_count, arguments)) {
		/* The axis lines first, so a refused knob is traced to the axis value that inserted it. */
		axis_log(axis_arguments, stderr);
		if (axis_arguments != NULL &&
		    (axis_arguments->batch_floor != 0u ||
		     axis_arguments->thin_if_refused)) {
			(void)fprintf(
				stderr,
				"concurrency=%s: the BATCH set was refused (above): the command runs again "
				"with thin steps\n",
				axis_arguments->thin_if_refused ? "multiple" :
								  "balanced");
			batch_auto_rerun(axis_arguments, AXIS_BATCH_AUTO_THIN,
					 (struct batch_floors){ 0 }, false);
		}
		wrong_usage();
		return PROGRAM_WRONG_USAGE;
	}
	/* Product attribution stays on stderr; generated-token stdout retains its protocol. */
	if (fputs(PROGRAM_ATTRIBUTION_NOTICE, stderr) == EOF)
		return PROGRAM_FAILED;
	storage_profile_apply(argument_count, arguments);
	if (!storage_profile_is_valid && !storage_profile_is_off)
		storage_autotune_hint(stderr);
	storage_profile_roles(tuned_load_active, tuned_engram_active,
			      engram_ram_percent < ENGRAM_RAM_PERCENT);
	axis_log(axis_arguments, stderr);
	if (!engram_settings_resolve())
		return PROGRAM_WRONG_USAGE;
	const int placement_status = startup_placement_status();
	if (placement_status != PROGRAM_SUCCEEDED)
		return placement_status;
	first_step_started_seconds = step_started_seconds = monotonic_seconds();
	if (model_dir != NULL) {
		failed = step_failed("resolve the model folder",
				     model_folder_files(is_generating ||
							safetensors_dir !=
								NULL));
		status = failed ? STATUS_INPUT_OUTPUT_ERROR : status;
	}
	for (uint32_t file = 0; (is_generating || safetensors_dir != NULL) &&
				status == STATUS_OK && file < FRONT_END_FILES;
	     file++) {
		front_end_files[file] =
			front_end_paths[file] != NULL ?
				file_read(
					front_end_paths[file],
					file == TABLES_FILE &&
							model_dir != NULL ?
						&model_files
							[CLI_MODEL_FILE_TABLES] :
						NULL,
					&front_end_byte_counts[file]) :
				NULL;
		status = front_end_paths[file] != NULL &&
					 front_end_files[file] == NULL ?
				 STATUS_INPUT_OUTPUT_ERROR :
				 status;
	}
	status = !is_generating || status != STATUS_OK ?
			 status :
			 tokenizer_open(front_end_files[TABLES_FILE],
					front_end_byte_counts[TABLES_FILE],
					&tokenizer);
	if (is_serving) {
		const struct server_options options = {
			.storage_replica_info = storage_replica_info,
			.storage_replica_info_bytes =
				storage_replica_info_bytes,
			.bind_address = bind_address,
			.image_allow_private = image_allow_private != 0,
			.image_download_off = image_download == 0,
			.image_tokens = image_tokens,
			.image_whole = image_prefix_is_off(),
			.anthropic_messages = anthropic_messages != 0,
			.chat_render = chat_render != 0,
			.key_file = key_file,
			.stats_users = stats_users,
			.model_alias = model_alias,
			.image_processor = model_encoder() != NULL ?
						   model_encoder()->processor :
						   NULL,
			.image_token_id = model_descriptor()->image_token_id,
			.disable_prefix_reuse = prefix_reuse == 0,
			.prefix_reuse_tokens = prefix_reuse_tokens,
			.exact_prefix_reuse = prefix_reuse_exact,
			.cache_scope = cache_scope,
			.session_fork = session_fork,
			.session_grace_seconds = session_grace_seconds,
			.session_save_tokens = session_save_tokens,
			.session_load_tokens = session_load_tokens,
			.shared_prefix_tokens = shared_prefix_tokens,
			.session_idle_save_seconds = session_idle_save_seconds,
			.session_directory = session_directory,
			.session_directory_bytes =
				(uint64_t)session_directory_mib * BYTES_PER_MIB,
			.metrics = metrics != 0,
			.live_stats_interval_ms = live_stats_interval_ms,
			.live_stats_json = strcmp(live_stats_format, "json") ==
					   0,
			.live_stats_table =
				strcmp(live_stats_format, "table") == 0,
			.card_order = stats_card_order,
			.placement = stats_placement,
			.port = port,
			.queue_depth = queue_depth,
			.user_queue_depth = user_queue_depth,
			.queue_pass_loads = queue_pass_loads,
			.queue_overtakes = queue_overtakes,
			.defaults = { .seed = seed,
				      .max_tokens = generated_token_limit,
				      .reasoning_effort = reasoning_effort,
				      .draft_usage =
					      strcmp(draft_usage, "full") == 0 ?
						      CHAT_DRAFT_USAGE_FULL :
					      strcmp(draft_usage, "none") == 0 ?
						      CHAT_DRAFT_USAGE_NONE :
						      CHAT_DRAFT_USAGE_COMPACT,
				      .temperature = temperature,
				      .top_p = top_p,
				      .is_seeded = is_seed_given,
				      .is_calls_reference =
					      strcmp(calls_parsing,
						     "reference") == 0,
				      .format = model_registry_format(
					      model_chosen) }
		};
		/* the BATCH fit oracle's child opens no socket */
		failed = step_failed("open the tables and the socket",
				     status != STATUS_OK ? status :
				     oracle_is_child ? STATUS_OK :
						       server_open(&options,
								   &server));
	} else if (is_generating && !is_capturing) {
		const struct model_prompt_format *const format =
			model_registry_format(model_chosen);
		const struct model_prompt_options options = {
			.reasoning_effort =
				reasoning_effort != 0 ? reasoning_effort :
				format != NULL	      ? format->effort_highest :
							0u,
			.is_thinking = reasoning_effort != 0,
			.drops_thinking = true
		};
		const size_t prompt_capacity =
			(size_t)context_tokens * TOKENIZER_MAXIMUM_TOKEN_BYTES;
		prompt = prompt_token_ids_path == NULL ?
				 malloc(prompt_capacity) :
				 NULL;
		token_ids = calloc(context_tokens, sizeof(*token_ids));
		struct model_prompt_spans trusted = { 0 };
		status = status != STATUS_OK ?
				 status :
			 (prompt_token_ids_path == NULL && prompt == NULL) ||
					 token_ids == NULL ?
				 STATUS_OUT_OF_MEMORY :
			 prompt_token_ids_path == NULL && format == NULL ?
				 STATUS_UNSUPPORTED : /* no model's format */
			 prompt_token_ids_path != NULL ?
				 prompt_token_ids_parse(
					 front_end_files[MESSAGES_FILE],
					 (size_t)front_end_byte_counts
						 [MESSAGES_FILE],
					 tokenizer_vocabulary_size(tokenizer),
					 token_ids, context_tokens,
					 &token_count) :
				 format->render_spans(
					 front_end_files[MESSAGES_FILE],
					 front_end_byte_counts[MESSAGES_FILE],
					 NULL, 0, &options, prompt,
					 prompt_capacity, &prompt_byte_count,
					 &trusted);
		const bool is_rendered = status == STATUS_OK;
		status = is_rendered && prompt_token_ids_path == NULL ?
				 tokenizer_encode_spans(
					 tokenizer, prompt, prompt_byte_count,
					 trusted.spans, trusted.count,
					 token_ids, context_tokens,
					 &token_count) :
				 status;
		free(trusted.spans);
		/* Too long: render returns UNSUPPORTED, encode INVALID_ARGUMENT (its only refusal here).
		 * One more token must fit. */
		status = (is_rendered && status == STATUS_INVALID_ARGUMENT) ||
					 (status == STATUS_OK &&
					  (token_count == 0 ||
					   token_count == context_tokens)) ?
				 STATUS_UNSUPPORTED :
				 status;
		if (status == STATUS_UNSUPPORTED) {
			LOG_ERROR(
				"the prompt is empty, or it and one more token exceed --context_tokens");
		}
		failed = step_failed(prompt_token_ids_path != NULL ?
					     "read prompt token ids" :
					     "encode the prompt",
				     status);
	}
	if (!failed)
		failed = step_failed(
			"describe the safetensors folder",
			snapshot_source_open(
				front_end_files[TABLES_FILE],
				front_end_byte_counts[TABLES_FILE]));
	if (!failed)
		failed = step_failed("describe the FITQ 2.0 folder",
				     fitq2_source_open(oracle_is_child));
	if (!failed && copy_count != 0)
		storage_operations = pack_storage();
	/* auto opens the direct descriptors (DIRECT_DROPPED) and falls back to DROPPED when no replica is found
	 * below */
	storage_exl3_read_mode(map_reads == MAP_READS_AUTO ?
				       EXL3_READS_DIRECT_DROPPED :
				       (enum exl3_read_mode)map_reads);
	failed =
		failed ||
		step_failed("open the copies",
			    storage_operations->reader_open(
				    copy_paths, copy_count, &reader)) ||
		step_failed("open the pack", pack_open_entry(storage_operations,
							     reader, &pack)) ||
		step_failed("prepare the pack's digests",
			    snapshot_source_learn(storage_operations, reader,
						  pack));
	/* beside a FITQ 2.0 folder: checked where it was read */
	if (!failed && model_pack != NULL && !fitq2_source_is_open())
		failed = step_failed("check the folder's pack",
				     model_pack_opened(storage_operations,
						       reader,
						       pack_header_of(pack)));
	if (!failed && weights_family != WEIGHTS_UNSET)
		failed = step_failed("check the weight family",
				     pack_family_status(pack));
	if (!failed)
		model_instance_bind(pack,
				    model_pack != NULL ? model_pack->path :
							 pack_argument,
				    &instance);
	if (!failed && model_registry_select(model_chosen, model_folder != NULL,
					     &instance, pack) != STATUS_OK)
		failed = true; /* its one line names both models */
	if (!failed && pack_holds_exl3(pack) && !fitq2_source_is_open())
		failed = step_failed(
			"check the map's descriptor",
			map_descriptor_check(
				front_end_files[TABLES_FILE],
				front_end_byte_counts[TABLES_FILE]));
	if (!failed)
		failed = step_failed(
			"take the map's layout",
			map_layout_as_needed(
				pack,
				axis_arguments != NULL ?
					axis_arguments
						->selected[AXIS_FOCUS_VALUE] :
					NULL));
	if (!failed)
		failed = !turbo_load_copies(pack_header_of(pack));

	for (uint32_t copy = 0;
	     !failed && !tuned_load_active && copy < copy_count; copy++) {
		struct local_device_description device = { 0 };
		/* an EXL3 map: its largest source's drive */
		char bytes_path[EXL3_MAP_PATH_BYTES];
		const result_status described = local_device_describe(
			storage_device_path(copy_paths[copy], bytes_path),
			&device);
		const char *reason =
			described != STATUS_OK ?
				"device_disappeared_or_unknown" :
				local_device_media_refusal(
					&device, replica_external != 0);
		failed = step_failed(
			"record storage selection",
			storage_profile_note_loaded(stderr, &device, reason,
						    replica_floor_percent));
	}

	if (!failed && is_generating)
		failed = step_failed("fit the Engram tables in host memory",
				     engram_ram_fit());
	if (!failed && engram_ram_percent < ENGRAM_RAM_PERCENT &&
	    !oracle_is_child) {
		status = engram != NULL ? STATUS_OK :
					  engram_open(storage_operations,
						      reader, pack, &engram);
		if (status == STATUS_OK)
			status = engram_sources_prepare();
		if (status == STATUS_OK && engram_hot_set_path != NULL)
			status = engram_hot_start();
		if (status == STATUS_OK)
			status = engram_attach_disk(engram, engram_disk);
		if (status == STATUS_OK && engram_step_io != 0)
			status = engram_steps_start_or_fall_back();
		else if (status == STATUS_OK)
			(void)fprintf(
				stderr,
				"engram step io: off, per-row gathers at each card's visit (%s)\n",
				engram_step_io_default ?
					"not given: off by default in this command or on this GPU split; "
					"--engram_step_io=1 reads a step's blocks at submit" :
					"--engram_step_io=0");
		failed = step_failed("prepare disk Engram tables", status);
		if (failed && engram_ram_source == ENGRAM_RAM_AUTO &&
		    storage_operations != &storage_snapshot)
			engram_fit_disk_refusal_print(
				stderr, engram_ram_percent,
				storage_operations == &storage_direct);
	}
	/* --engram_fit_only: the fit, and disk tables it chose prepared (their sources admitted and scanned) */
	const bool stops_after_fit = !failed && engram_fit_only != 0;
	failed = failed || stops_after_fit;
	if (map_reads == MAP_READS_AUTO && copy_count == 1)
		storage_exl3_read_mode(EXL3_READS_DROPPED);
	if (!failed && is_generating) {
		instance.operations =
			instance.model != NULL ? instance.model->program : NULL;
		failed = step_failed("describe the model",
				     instance.operations == NULL ?
					     STATUS_UNSUPPORTED :
					     instance.operations->describe(
						     pack,
						     &model_description)) ||
			 step_failed("match the tokenizer",
				     tokenizer_vocabulary_size(tokenizer) ==
						     model_description
							     .vocabulary_size ?
					     STATUS_OK :
					     STATUS_INVALID_ARGUMENT);
	}
	struct program_limits limits = options_limits();
	if (!failed) {
		const uint64_t bytes_kept_free =
			(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
		const uint32_t unit_count = pack_header_of(pack)->unit_count;
		card_of_unit = calloc(unit_count, sizeof(*card_of_unit));
		/* the BATCH fit oracle's child takes the cards its parent described (it opens none) */
		status = oracle_is_child ?
				 oracle_cards_read() :
				 serve_cards_describe(&backend_cuda_value);
		failed = step_failed("describe the cards", status);
		if (!failed)
			oracle_cards_write();
		if (!failed)
			serve_cards_arithmetic();
		/* a card's budget: its free memory less what the backend reserves and less what the user keeps free */
		for (uint32_t card = 0; card < card_count && !failed; card++) {
			const struct card_description_record *const description =
				&descriptions[card];
			const uint64_t unreserved_bytes =
				description->memory_free_bytes >
						description
							->memory_reserved_bytes ?
					description->memory_free_bytes -
						description
							->memory_reserved_bytes :
					0;
			budget_bytes_of_card[card] =
				unreserved_bytes > bytes_kept_free ?
					unreserved_bytes - bytes_kept_free :
					0;
			weight_budget_bytes_of_card[card] =
				budget_bytes_of_card[card];
		}
		/* --session_slots=max: the most sessions the cards hold, by the same passes, plan and budgets as the
		 * placement below; on the TP splits the TP plan refuses a count it does not hold */
		uint32_t fitting = session_slots_max ? 0u : session_slots;
		/* the run is a rung's rerun (fit_rung_rerun) */
		bool rung_rerun = false;
		struct session_fit_cards fit_cards = {
			.model = instance.operations,
			.pack = pack,
			.layout_text = layout_text,
			.budget_bytes_of_card = budget_bytes_of_card,
			.card_count = card_count,
			.unit_count = unit_count,
			.card_of_unit = card_of_unit,
			.plan_grown = plan_grown
		};
		if (!failed)
			images_placed(&fit_cards, &limits);
		fit_cards.layout_text = layout_text;
		const struct slot_fit fit = { &fit_cards, bytes_kept_free,
					      card_of_unit, false };
		/* An explicit count's fitted most, for the report: searched before its TP plan is made (each trial plan
		 * is released). A refusal other than memory is no fit: the placement
		 * below, or the TP plan, makes it again at one session and names its step. */
		result_status fit_refusal = STATUS_OK;
		const uint32_t fitted_most =
			!failed && is_serving && !session_slots_max ?
				slots_most(&fit, &limits, &fit_refusal) :
				0u;
		struct images_fit images = { 0 };
		if (!failed)
			images = images_fit_tried(&fit, &limits);
		if (!failed && session_slots_max &&
		    !tensor_placement_selected())
			fitting = session_fit_most(&fit_cards, &limits,
						   SERVING_SLOTS_MOST,
						   &fit_refusal);
		/* an explicit count the cards do not hold: the split's spare word where they hold it without that
		 * setting, else refused with the fit's numbers, before any load; at max that word where they then hold
		 * more */
		const bool is_unheld = !failed && is_serving &&
				       !session_slots_max &&
				       !tensor_placement_selected() &&
				       session_fit(&fit_cards, &limits) ==
					       STATUS_OUT_OF_MEMORY;
		if (is_unheld || (!failed && session_slots_max &&
				  !tensor_placement_selected() &&
				  fit_refusal == STATUS_OK)) {
			uint32_t spared_sessions = 0;
			const char *const spared =
				fit_spare_for(&fit, fitting, &limits,
					      axis_arguments, &spared_sessions);
			fit_rung_rerun(axis_arguments, spared, spared_sessions,
				       session_slots_max ? fitting : 0u,
				       &limits);
		}
		if (is_unheld) {
			fit_spare_dropped(axis_arguments);
			failed = sessions_refused(&fit, &limits,
						  budget_bytes_of_card, false);
		}
		if (tensor_placement_selected()) {
			if (!failed && is_serving)
				second_rows_keep(axis_arguments);
			const bool front = !failed && is_serving &&
					   large_front();
			const bool automatic = front &&
					       front_may_narrow(axis_arguments);
			const bool prices_smaller = oracle_is_child &&
						    automatic &&
						    axis_arguments->batch_wide;
			const uint32_t smaller =
				front && session_slots_max &&
						(!oracle_is_child ||
						 prices_smaller) ?
					front_sessions(&fit, &limits) :
					0u;
			if (prices_smaller && session_slots_max)
				oracle_answer(smaller);
			result_status planned =
				failed ? STATUS_OK :
					 tensor_plan_fit(&limits,
							 bytes_kept_free,
							 card_of_unit,
							 tensor_served_sessions(
								 &limits));
			fitting = limits.session_capacity;
			/* the BATCH fit oracle: its answer (at an explicit count it does not hold, the most it
			 * does), then its end */
			if (oracle_is_child)
				oracle_answer(
					failed		     ? 0u :
					planned == STATUS_OK ? fitting :
					planned == STATUS_OUT_OF_MEMORY &&
							fitted_most < fitting ?
							       fitted_most :
							       0u);
			if (automatic && (planned == STATUS_OK ||
					  planned == STATUS_OUT_OF_MEMORY))
				front_fit_rerun(axis_arguments, &limits,
						planned == STATUS_OK ? fitting :
								       0u,
						smaller);
			if (planned == STATUS_OK && smaller > fitting) {
				(void)printf(
					"session slots: max holds %u sessions at --wide_rows=%u, %u at %u rows\n",
					fitting, wide_rows, smaller,
					AXIS_BATCH_WIDE_ROWS);
				narrower_front_hint(stdout);
			}
			if (!failed && is_serving)
				batch_auto_floor(axis_arguments, planned,
						 fitting);
			/* an explicit count thin steps do not hold: BATCH's rerun where its oracle holds it, else
			 * the fit ladder's, and where that holds it no line of batch_best_report */
			bool best_named =
				!failed && is_serving && !session_slots_max &&
				planned == STATUS_OUT_OF_MEMORY &&
				batch_auto_explicit(axis_arguments,
						    session_slots, fitted_most);
			/* sessions the command's settings do not hold (a BATCH serve the user chose: fewer than 2):
			 * the split's fit ladder's rerun, where a rung holds them; concurrency=balanced at max takes
			 * BATCH's where it holds as many. At max, where the rung is weighed (rung_weighed_over),
			 * also where thin steps hold sessions and the rung more of them. */
			const bool rung_taken = fit_rung_rerun_taken();
			rung_rerun = rung_taken && axis_arguments != NULL &&
				     fit_rung_leads(axis_arguments);
			int64_t batch_held[ORACLES] = { 0 };
			if (!failed && axis_arguments != NULL &&
			    axis_arguments->batch_auto != NULL &&
			    session_pool != 0 && session_slots_max)
				oracle_answers_read(true, batch_held);
			const uint32_t enough = fit_rungs_enough(
				axis_arguments, &limits, batch_held);
			uint32_t rung_sessions = 0, spared_from = 0;
			const char *rung =
				failed || oracle_is_child ?
					NULL :
					fit_rung_for(planned, fitting, &limits,
						     bytes_kept_free,
						     card_of_unit,
						     axis_arguments, enough,
						     &rung_sessions,
						     &spared_from);
			/* the count was asked beside --rows' default second program: where none holds it, without */
			const bool is_beside = second_rows_kept &&
					       planned == STATUS_OUT_OF_MEMORY;
			second_rows_kept = false;
			if (is_beside && rung == NULL) {
				planned = tensor_plan_fit(
					&limits, bytes_kept_free, card_of_unit,
					tensor_served_sessions(&limits));
				rung = fit_rung_for(planned, fitting, &limits,
						    bytes_kept_free,
						    card_of_unit,
						    axis_arguments, enough,
						    &rung_sessions,
						    &spared_from);
				best_named = best_named &&
					     planned == STATUS_OUT_OF_MEMORY;
			} else if (is_beside && fitted_most >= fitting) {
				spared_from = fitting;
			}
			if (!failed && !oracle_is_child && is_serving &&
			    batch_weighed_unheld(planned, rung, spared_from))
				batch_over_rung(axis_arguments, 0u, rung,
						rung_sessions,
						limits.context_token_limit);
			if (rung == NULL && !failed && !oracle_is_child &&
			    is_serving && session_slots_max &&
			    planned == STATUS_OK && !rung_taken) {
				rung = rung_over_fit(axis_arguments, fitting,
						     &limits, bytes_kept_free,
						     card_of_unit, enough,
						     &rung_sessions);
				spared_from = rung != NULL ? fitting : 0u;
			}
			fit_rung_rerun(axis_arguments, rung, rung_sessions,
				       spared_from, &limits);
			if (!failed && !oracle_is_child && is_serving &&
			    batch_unheld_thin(axis_arguments, planned, rung)) {
				(void)printf(
					"concurrency=multiple: BATCH holds %" PRIu32
					" of the %" PRIu32
					" sessions: the command runs again with thin steps, one session at a time\n",
					fitted_most, session_slots);
				batch_auto_rerun(axis_arguments,
						 AXIS_BATCH_AUTO_THIN,
						 (struct batch_floors){ 0 },
						 false);
			}
			if (!failed && !oracle_is_child)
				savings_rerun(axis_arguments,
					      savings_open(planned), &limits);
			if (best_named)
				batch_best_report(axis_arguments, session_slots,
						  fitted_most);
			/* a trial plan of the ladder's released the run's own: made again where no rerun took place */
			if (!failed && planned == STATUS_OK &&
			    tensor_model == NULL)
				planned = tensor_plan_prepare(
					&limits, bytes_kept_free, card_of_unit);
			if (!failed && planned == STATUS_OUT_OF_MEMORY)
				images_fit_report(&images, &limits, 0);
			failed = failed ||
				 (is_serving && !session_slots_max &&
				  planned == STATUS_OUT_OF_MEMORY &&
				  sessions_refused(
					  &fit, &limits, budget_bytes_of_card,
					  best_named ||
						  (axis_arguments != NULL &&
						   axis_arguments
							   ->batch_refused))) ||
				 (session_slots_max &&
				  planned == STATUS_OUT_OF_MEMORY &&
				  sessions_max_refused(
					  &(const struct slot_fit){
						  NULL, bytes_kept_free,
						  card_of_unit, false },
					  &limits)) ||
				 step_failed("plan TP2 shards and state",
					     planned);
		} else if (!failed && session_slots_max && fitting == 0u &&
			   fit_refusal == STATUS_OK) {
			failed = sessions_max_refused(&fit, &limits);
		}
		if (!failed && session_slots_max) {
			limits.session_capacity = fitting != 0u ? fitting : 1u;
			session_slots = limits.session_capacity;
			if (fit_refusal == STATUS_OK)
				sessions_max_report(
					&limits, budget_bytes_of_card,
					fitting == 1u ? single_session_defaults(
								&fit, &limits) :
							NULL);
		}
		if (!failed) {
			tp_queue_depth_report();
			batch_costs_report();
			pipeline_schedule_report();
		}
		if (!failed && is_serving && fit_refusal == STATUS_OK)
			sessions_fit_report(
				session_slots_max ? fitting : fitted_most,
				tensor_placement_selected() ?
					tensor_served_sessions(&limits) :
					UINT32_MAX,
				&limits, axis_arguments);
		if (!failed && is_serving && fit_refusal == STATUS_OK)
			images_fit_report(&images, &limits,
					  session_slots_max ? fitting :
							      fitted_most);
		if (!failed && is_serving && fit_refusal == STATUS_OK)
			batch_auto_after_fit(axis_arguments,
					     limits.session_capacity,
					     limits.context_token_limit,
					     rung_rerun);
		if (!failed && is_serving && large_front())
			failed = front_sessions_refused();
		if (!failed && is_serving)
			front_report(axis_arguments);
		if (!failed) /* behind every rerun above */
			second_rows_report(limits.session_capacity);
		oracle_stop(); /* an oracle no thin fit consulted: killed and reaped */
		if (!tensor_placement_selected()) {
			/* Generate: subtract the previous placement's state, then place again. These budgets
			 * are replayed by the model's placement test; changes must be made there too. */
			const struct placement_record placement = {
				card_of_unit, unit_count, card_count
			};
			status = failed		      ? status :
				 card_of_unit == NULL ? STATUS_OUT_OF_MEMORY :
							STATUS_OK;
			const uint32_t pass_count =
				is_generating ? PLACEMENT_STATE_PASSES : 1;
			for (uint32_t pass = 0;
			     pass < pass_count && status == STATUS_OK; pass++) {
				status =
					layout_text != NULL ?
						placement_from_layout_text(
							pack, layout_text,
							weight_budget_bytes_of_card,
							card_count, unit_count,
							card_of_unit) :
						placement_fill_in_order(
							pack,
							weight_budget_bytes_of_card,
							card_count, unit_count,
							card_of_unit,
							&on_demand_units_per_owner);
				for (uint32_t card = 0;
				     is_generating && card < card_count &&
				     status == STATUS_OK;
				     card++) {
					uint64_t state_bytes = 0;
					status = instance.operations
							 ->state_byte_count(
								 pack,
								 &placement,
								 &limits, card,
								 &state_bytes);
					weight_budget_bytes_of_card[card] =
						budget_bytes_of_card[card] >
								state_bytes ?
							budget_bytes_of_card
									[card] -
								state_bytes :
							0;
				}
			}
			uint64_t pinned_bytes =
				0; /* the routed experts left in host memory: refused before the load */
			status = !is_generating || status != STATUS_OK ?
					 status :
					 instance.operations->state_byte_count(
						 pack, &placement, &limits,
						 PLACEMENT_IN_HOST_MEMORY,
						 &pinned_bytes);
			if (is_generating && status == STATUS_OK &&
			    pinned_bytes != 0) {
				LOG_ERROR("the placement leaves %" PRIu64
					  " routed-expert bytes in host memory",
					  pinned_bytes);
				status = STATUS_UNSUPPORTED;
			}
			failed =
				failed ||
				step_failed("budget the cards", STATUS_OK) ||
				step_failed(
					speculative >= SPECULATIVE_DEVICE ?
						model_options()
							->device_draft_place_step :
						"place the units",
					status) ||
				step_failed("lay out the extents",
					    load_layout_create(
						    pack, card_of_unit,
						    unit_count, card_count,
						    &layout)) ||
				(is_generating &&
				 step_failed(
					 speculative >= SPECULATIVE_DEVICE ?
						 model_options()
							 ->device_draft_plan_step :
						 "plan the state",
					 plan_made(pack, layout, &limits)));
		}
	}
	/* the arenas grown as the fit grew them (plan_grown), each step named */
	if (!failed && head_offload_mode() != 0) {
		failed = step_failed("plan original target head offload",
				     head_shards_grown(plan));
	}
	if (!failed && head_offload_banked())
		failed = step_failed("plan original head flight banks",
				     head_banks_grown(plan));
	/* a card may hang while it is loaded too: the watch names the call, and does not end the start (cli_serve.c) */
	if (!failed && is_serving && driver_call_limit_seconds != 0) {
		status = backend_cuda_value.calls_watch(
			driver_call_limit_seconds, 0);
		failed = status != STATUS_OK &&
			 step_failed("watch the driver's calls", status);
	}
	/* an elastic pool's arenas are held at open, their growing ranges not at all (step.h) */
	if (!failed && tensor_model != NULL && session_pool == 0)
		failed = step_failed("hold the arenas' room",
				     tensor_arenas_held());
	if (!failed && tensor_model != NULL) {
		failed = step_failed(
			"load and qualify TP2 arenas",
			tensor_cards_load(front_end_files[TABLES_FILE],
					  front_end_byte_counts[TABLES_FILE]));
	}
	if (!failed && tensor_model == NULL) {
		struct load_request request = {
			.storage = storage_operations,
			.reader = reader,
			.backend = &backend_cuda_value,
			.pack = pack,
			.layout = layout,
			.external_host_extents =
				engram_disk_external_extents(engram_disk),
			.cards = cards,
			.card_descriptions = descriptions,
			.reader_threads_per_copy = load_readers_per_copy(
				reader_threads_per_copy,
				storage_operations == &storage_snapshot),
			.whole_extents = fitq2_source_is_open() ? 1u : 0u,
			.piece_bytes = (uint64_t)load_piece_mib * BYTES_PER_MIB,
			.stall_limit_nanoseconds =
				LOADER_DEFAULT_STALL_LIMIT_NANOSECONDS,
			.progress = load_progress_written
		};
		if (tuned_load_active && load_tuned_weights != 0)
			memcpy(request.copy_weights, tuned_load_weights,
			       sizeof(request.copy_weights));
		/* Open receiving cards with an arena for their placed weights and model state. */
		for (uint32_t card = 0;
		     card < card_count && status == STATUS_OK; card++) {
			uint64_t arena_bytes = layout->card_byte_count[card];
			status = is_generating ?
					 instance.operations->arena_byte_count(
						 plan, card, &arena_bytes) :
					 STATUS_OK;
			status = status == STATUS_OK &&
						 arena_bytes >
							 budget_bytes_of_card
								 [card] ?
					 STATUS_OUT_OF_MEMORY :
					 status;
			status = status == STATUS_OK && arena_bytes != 0 ?
					 arena_room_held(card, arena_bytes) :
					 status;
			if (status == STATUS_OK && arena_bytes != 0) {
				status = backend_cuda_value.card_open(
					card_order[card], arena_bytes,
					&cards[card]);
			}
		}
		failed = step_failed("open the cards", status) ||
			 step_failed("transfer and check",
				     load_run_entry(&request, &result)) ||
			 (is_generating &&
			  step_failed(
				  "bind the front end",
				  tokenizer_tables_match(
					  pack,
					  &(const struct pack_tables_view){
						  layout->byte_offset_of_extent,
						  layout->card_of_extent,
						  layout->extent_count,
						  layout->host_byte_count,
						  result.host_arena },
					  front_end_files[TABLES_FILE],
					  front_end_byte_counts[TABLES_FILE])));
	}
	if (!failed)
		snapshot_source_loaded(pack);
	if (!failed) {
		if (tensor_model == NULL) {
			/* a destination's rate is its bytes over the time until its own last piece arrived */
			const double transfer_seconds =
				(double)result.transfer_nanoseconds /
				NANOSECONDS_PER_SECOND;
			const double host_seconds =
				(double)result.host_arrival_nanoseconds /
				NANOSECONDS_PER_SECOND;
			const double host_gib =
				(double)layout->host_byte_count / BYTES_PER_GIB;
			for (uint32_t card = 0; card < card_count; card++) {
				const double card_seconds =
					(double)result
						.card_arrival_nanoseconds[card] /
					NANOSECONDS_PER_SECOND;
				const double card_gib =
					(double)layout->card_byte_count[card] /
					BYTES_PER_GIB;
				(void)printf(
					"card %" PRIu32
					" (%.*s, %.*s): %.2f GiB, %.2f GiB/s\n",
					card_order[card],
					CARD_NAME_CAPACITY - 1,
					descriptions[card].name,
					CARD_BUS_ADDRESS_CAPACITY - 1,
					descriptions[card].bus_address,
					card_gib,
					card_seconds > 0.0 ?
						card_gib / card_seconds :
						0.0);
			}
			for (uint32_t copy_index = 0; copy_index < copy_count;
			     copy_index++) {
				(void)printf(
					"copy %s: %.2f GiB read\n",
					copy_paths[copy_index],
					(double)result.byte_count_read_of_copy
							[copy_index] /
						BYTES_PER_GIB);
			}
			(void)printf(
				"host memory %.2f GiB, %.2f GiB/s, %" PRIu32
				" on-demand units per stage unit on its card, "
				"transfer %.3f s, check %.3f s, %" PRIu32
				" extents read again, %" PRIu32
				" copies dropped, "
				"total %.3f s\n",
				host_gib,
				host_seconds > 0.0 ? host_gib / host_seconds :
						     0.0,
				on_demand_units_per_owner, transfer_seconds,
				(double)result.check_nanoseconds /
					NANOSECONDS_PER_SECOND,
				result.extents_read_again,
				result.copies_dropped,
				step_started_seconds -
					first_step_started_seconds);
		}
		/* a snapshot's bits follow the recipe and the layers native cards compute: they salt its identity */
		uint64_t arithmetic_salt = model_knobs_salt(
			SALT_OFFSET ^ tensor_facts().recipe_identity);
		arithmetic_salt =
			placed_layers_salt(pack, card_of_unit, arithmetic_salt);
		/* the relaxed forms' sums follow the step's rows, and so do a TP split's */
		if (cmp_order == CMP_ORDER_RELAXED || tensor_model != NULL)
			arithmetic_salt = step_forms_salt(arithmetic_salt);
		struct engine_description_record engine_description = {
			.model_name = pack_header_of(pack)->model_name,
			.front_end_tables = front_end_files[TABLES_FILE],
			.front_end_table_byte_count =
				front_end_byte_counts[TABLES_FILE],
			.session_slot_count = limits.session_capacity,
			.context_token_limit = context_tokens,
			.pool_growth_tokens =
				session_pool != 0 ? session_pool_growth : 0,
			.session_file_limit_ms = session_file_limit_seconds *
						 CLI_MILLISECONDS_PER_SECOND,
			.vocabulary_size = model_description.vocabulary_size,
			.end_token_id = model_description.end_token_id,
			.ignore_eos = ignore_eos,
			.front_steps = prefill_cone,
			.wide_rows = wide_rows,
			.chunks_in_flight = chunks_in_flight,
			.prefill_margin = prefill_margin,
			.prefill_fast_plan = prefill_fast_plan,
			.prefill_join_tail = prefill_join_tail,
			.prefill_taper = prefill_taper_applied(),
			.prefill_prefix_stable = prefill_prefix_stable,
			.prefill_order = prefill_order,
			.prefill_order_wait =
				prefill_order >= PREFILL_ORDER_SHORTEST ?
					prefill_order_wait :
					0,
			.prefill_chat_turns = prefill_chat_turns,
			.prefill_lead_chunks = prefill_lead_chunks,
			.prefill_shared_chunks =
				prefill_shared_chunks_applied(),
			.prefill_mixed_chunks = prefill_mixed_chunks_applied(),
			.prefill_decode_every = prefill_decode_every,
			.prefill_chunk_rows = prefill_chunk_rows,
			.prefill_decode_rows = prefill_decode_rows,
			.prefill_decode_rounds = prefill_decode_rounds,
			.prefill_decode_waiters = prefill_decode_waiters,
			.prefill_decode_share = prefill_decode_share,
			.prefill_cone_skip = prefill_cone_skip,
			.prefill_tail_rows = prefill_tail_rows,
			.speculative_depth = speculative == SPECULATIVE_OFF ?
						     0 :
					     draft_positions < step_rows[0] ?
						     draft_positions :
						     step_rows[0] - 1u,
			.lookup_ngram_most = lookup_ngram_max,
			.lookup_ngram_least = lookup_ngram_min,
			.snapshot_identity = arithmetic_salt,
			/* a folder of which not every part was read has no digest: no session directory */
			.weights_digest =
				pack_extents_to_learn(pack) == NULL ?
					pack_header_of(pack)->header_digest :
					0,
			.image_math_identity =
				model_images_are_enabled(instance.operations,
							 plan) ?
					descriptions[model_encoder()
							     ->describe(plan)
							     .encoder_card]
						.arithmetic_class :
					0,
			.hybrid_lookup_min = speculative == SPECULATIVE_HYBRID ?
						     hybrid_lookup_min :
						     0,
			.draft_trace = draft_trace,
			.draft_policy = &draft_policy
		};
		memcpy(engine_description.batch_step_us, batch_step_us,
		       sizeof(batch_step_us));
		engine_description.prefill_first = prefill_first;
		engine_description.prefill_prompt_chunks =
			prefill_prompt_chunks;
		engine_description.draft_learned_acceptance =
			draft_learned_acceptance;
		engine_description.draft_session_acceptance =
			draft_session_acceptance;
		engine_description.draft_start_economic = draft_start_economic;
		engine_description.draft_lone_fixed =
			draft_lone_fixed_applied();
		engine_description.draft_lone_rounds = draft_lone_rounds;
		engine_description.draft_round_steps = draft_round_steps;
		engine_description.draft_sampled_block = draft_sampled_block;
		engine_description.batch_plan_ties = batch_plan_ties;
		engine_description.prefix_cold_plan_qualified =
			prefix_cold_plan_is_qualified() ? 1u : 0u;
		engine_description.prefix_thin_qualified =
			prefix_thin_is_qualified() ? 1u : 0u;
		failed = is_generating &&
			 (engine_failed_to_start(&engine_description) ||
			  stats_metadata_bound(card_of_unit) != STATUS_OK ||
			  moe_stats_failed(false) ||
			  (is_serving	? requests_failed(tokenizer) :
			   is_capturing ? capture_failed(argument_count,
							 arguments) :
					  prompt_failed_to_generate(
						  token_ids, token_count)));
		failed = failed ||
			 (is_generating && !is_serving &&
			  dump_draft_ring != NULL &&
			  step_failed("dump the draft rings",
				      state_dump(MODEL_DUMP_DRAFT_RING,
						 dump_draft_ring)));
		failed = failed || (is_generating && moe_stats_failed(true));
		failed = failed ||
			 (is_generating &&
			  getenv("DIAG_SAMPLER_NUCLEUS") != NULL &&
			  step_failed("count the samplers' nuclei",
				      state_dump(MODEL_DUMP_SAMPLER_COUNTS,
						 NULL)));
		failed = failed ||
			 (is_generating &&
			  getenv(STATE_DIGESTS_ENVIRONMENT) != NULL &&
			  step_failed("digest the state",
				      state_dump(MODEL_DUMP_STATE_DIGESTS,
						 NULL)));
		failed = ((fflush(stdout) != 0 || ferror(stdout) != 0) &&
			  step_failed("write the report",
				      STATUS_INPUT_OUTPUT_ERROR)) ||
			 failed;
	}
	engine_destroy(
		engine); /* the engine, then what it stepped, then the cards */
	step_driver_destroy(driver); /* with its lane */
	step_driver_destroy(lane_driver);
	for (uint32_t index = 0; index < lane_program_count; index++)
		instance.operations->program_destroy(lane_programs[index]);
	if (model_head_offload() != NULL)
		model_head_offload()->banks_destroy(head_program_banks);
	for (uint32_t index = 0;
	     instance.operations != NULL && index < program_count; index++) {
		instance.operations->program_destroy(programs[index]);
		instance.operations->program_destroy(image_programs[index]);
		instance.operations->program_destroy(beside_programs[index]);
		instance.operations->program_destroy(
			beside_image_programs[index]);
	}
	engram_close(engram);
	if (engram_steps != NULL)
		engram_steps_report();
	if (engram_steps_live(engram_steps) != 0)
		(void)fprintf(
			stderr,
			"engram step io: %u step records kept at shutdown: a read did not return in its limit, "
			"so their staging stays allocated\n",
			engram_steps_live(engram_steps));
	engram_steps_close(
		engram_steps); /* every driver's step records are gone with the driver, but a kept one */
	engram_disk_close(engram_disk);
	engram_hot_close(engram_hot); /* after the store that served it */
	storage_direct.reader_close(engram_source_reader);
	server_close(server);
	uint32_t head_retained_cards = 0;
	if (head_offload_mode() != 0 && plan != NULL &&
	    model_head_offload()->connected(plan)) {
		failed = step_failed(
				 "drain original head peer group",
				 card_group_drain(&backend_cuda_value, cards,
						  model_head_offload()->cards,
						  0, MACHINE_NO_CARD,
						  CARD_WAIT_LIMIT_NANOSECONDS,
						  &head_retained_cards)) ||
			 failed;
	}
	if (instance.operations != NULL && tensor_model == NULL) {
		instance.operations->plan_destroy(lane_plan);
		instance.operations->plan_destroy(plan);
	}
	const uint32_t open_lanes = card_group_close(
		&backend_cuda_value, lane_cards, BACKEND_MAXIMUM_CARDS, 0,
		CARD_WAIT_LIMIT_NANOSECONDS);
	const uint32_t retained_cards = tensor_model != NULL ?
						tensor_cards_drain() :
						head_retained_cards;
	if (retained_cards != 0) {
		(void)fprintf(
			stderr,
			"%s peer arenas retained after an unproven group drain: mask=0x%" PRIx32
			"\n",
			tensor_model != NULL ? "TP2" : "original head",
			retained_cards);
		failed = true;
	}
	const uint32_t open_cards = card_group_close(
		&backend_cuda_value, cards, BACKEND_MAXIMUM_CARDS,
		retained_cards, CARD_WAIT_LIMIT_NANOSECONDS);
	if (open_cards == 0 && tensor_model != NULL)
		model_tensor()->destroy(tensor_model);
	if (layout !=
	    NULL) { /* behind the cards; no arena was mapped without a layout that sizes it */
		load_host_arena_release(result.host_arena,
					layout->host_byte_count);
		load_layout_destroy(layout);
	}
	free(card_of_unit);
	pack_close(pack);
	storage_operations->reader_close(reader);
	fitq2_source_close();
	snapshot_source_close();
	tokenizer_close(tokenizer);
	for (uint32_t file = 0; file < FRONT_END_FILES; file++) {
		free(front_end_files[file]);
	}
	free(prompt);
	free(token_ids);
#if TIMING_HOOKS_ENABLED
	hooks_report(stderr);
#endif
	if ((open_lanes | open_cards) != 0) {
		/* a card whose work has not ended: the driver's own end waits for it without a limit, so none runs */
		(void)fflush(NULL);
		_exit(PROGRAM_FAILED);
	}
	return failed && !stops_after_fit ? PROGRAM_FAILED : PROGRAM_SUCCEEDED;
}
