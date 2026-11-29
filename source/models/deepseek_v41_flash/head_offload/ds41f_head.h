/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_head.h: the PP5 head off the result card: its ranks, banks and records, and the head's plan, launch, banks,
 * connection, initialisation and drain.
 */
#ifndef DS41F_HEAD_H
#define DS41F_HEAD_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "engine/program/arena_range.h"
#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/program/program_records.h"
#include "models/model_program.h"
#include "engine/storage/storage_seam.h"

struct ds41f_plan;

#define DS41F_HEAD_RANKS 4u
#define DS41F_HEAD_CARDS (DS41F_HEAD_RANKS + 1u)
#define DS41F_HEAD_SHARD_ROWS (DS41F_VOCABULARY_VALUE / DS41F_HEAD_RANKS)
#define DS41F_HEAD_CONTROL_ROW_BYTES 16u
#define DS41F_HEAD_BANKS 8u
#define DS41F_HEAD_MODE_LEASED 1u
#define DS41F_HEAD_MODE_BANKED 2u

/* Opt-in original PP5 target head. All ranges append behind ordinary/vision state. A PRO lease spanning
 * its first target visit through its last sampler/draft visit owns these shared planes across flights. */
struct ds41f_original_head_card {
	struct linear_range weights, hidden, logits;
	struct linear_range peer_words[DS41F_HEAD_RANKS];
	struct linear_range control_source, control_input[DS41F_HEAD_RANKS];
	struct linear_range pilot_step, pilot_source, pilot_result;
	struct linear_range bank_hidden[DS41F_HEAD_BANKS - 1u],
		bank_logits[DS41F_HEAD_BANKS - 1u];
};
struct ds41f_original_head {
	struct ds41f_original_head_card cards[DS41F_HEAD_CARDS];
	bool enabled, connected, initialised;
	uint32_t bank_count; /* 0: original leased mode; 1..8: immutable per-flight banks */
};

/* Plan before card open; initialise after ordinary arena_initialise, which zeros appended ranges too.
 * No operation occurs with the default-disabled plan. Failure never admits runtime; uncertain copies retain
 * their staging. Drain returns every open group member as retained if any member's completion is unproven. */
MUST_CHECK result_status
ds41f_original_head_plan(struct ds41f_plan *plan,
			 const struct card_description_record *descriptions);
MUST_CHECK result_status ds41f_original_head_banks_plan(struct ds41f_plan *plan,
							uint32_t bank_count);
enum ds41f_head_launch_kind {
	DS41F_HEAD_BROADCAST,
	DS41F_HEAD_DENSE,
	DS41F_HEAD_GATHER,
	DS41F_HEAD_SAMPLE,
	DS41F_HEAD_LAUNCH_KINDS
};
MUST_CHECK result_status ds41f_original_head_launch(
	const struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, enum ds41f_head_launch_kind kind,
	uint32_t rank, uint32_t bank, uint32_t rows,
	struct kernel_launch *launch_out);
struct ds41f_head_program_banks;
struct step_flight_programs;
MUST_CHECK result_status ds41f_original_head_banks_create(
	const struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct execution_program *const *programs,
	const struct execution_program *const *image_programs,
	uint32_t program_count, struct ds41f_head_program_banks **banks_out);
const struct step_flight_programs *
ds41f_original_head_bank_tables(const struct ds41f_head_program_banks *banks);
const struct visit_lease *
ds41f_original_head_owner_guard(const struct ds41f_head_program_banks *banks);
struct ds41f_head_bank_memory {
	size_t heap_bytes, source_launch_bytes, source_lease_count,
		program_metadata_bytes;
	uint32_t thin_programs, program_count, bank_count;
};
struct ds41f_head_bank_memory
ds41f_original_head_banks_memory(const struct ds41f_head_program_banks *banks);
void ds41f_original_head_banks_destroy(struct ds41f_head_program_banks *banks);
/* Cold address attachment only. An attempted first connection sets connected even when that call fails,
 * making whole-group retirement mandatory. No caller may retry this plan or start runtime on failure. */
MUST_CHECK result_status ds41f_original_head_connect(
	struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards);
MUST_CHECK result_status ds41f_original_head_initialise(
	struct ds41f_plan *plan, const struct pack_record *pack,
	const struct storage_operations_record *storage,
	const struct storage_reader *reader,
	const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds);

#endif
