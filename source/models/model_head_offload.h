/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_head_offload.h: what the engine shares with a model whose pipeline split moves its head off the result card
 * (DESIGN_v2 section 4.5, ruling Q4's names): the head's plan growths, its initialisation and started line, its
 * immutable flight banks and their tables, and the group the engine drains at shutdown.
 */
#ifndef MODEL_HEAD_OFFLOAD_H
#define MODEL_HEAD_OFFLOAD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "common/status.h"
#include "engine/backend/backend_seam.h"
#include "engine/storage/storage_seam.h"

struct model_plan;
struct pack_record;
struct card_description_record;
struct execution_program;
struct step_flight_programs;
struct visit_lease;
struct model_head_banks; /* the model's immutable flight banks */

/* What a model's flight banks hold (the banks' report line) */
struct model_head_bank_memory {
	size_t heap_bytes, source_launch_bytes, source_lease_count,
		program_metadata_bytes;
	uint32_t thin_programs, program_count, bank_count;
};

struct model_head_offload_operations {
	/* the run's head offload from its own knob: 0 none; banked: immutable flight banks, one a pipeline step */
	uint32_t (*mode)(void);
	bool (*banked)(void);
	/* plan_grown's two growths, each a named step: the head's shards on its cards, then bank_count flight banks */
	MUST_CHECK result_status (*shards_plan)(
		struct model_plan *plan,
		const struct card_description_record *descriptions);
	MUST_CHECK result_status (*banks_plan)(struct model_plan *plan,
					       uint32_t bank_count);
	/* after arena_initialise: the head's weights loaded on its cards and qualified; its started line to errors */
	MUST_CHECK result_status (*initialise)(
		struct model_plan *plan, const struct pack_record *pack,
		const struct storage_operations_record *storage,
		const struct storage_reader *reader,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		uint64_t wait_limit_nanoseconds);
	void (*started_line)(const struct model_plan *plan, FILE *errors);
	/* the flight banks over program_count text programs and their image programs (or NULL); their memory, their
	 * tables (NULL banks: NULL) and their owner guard; destroy accepts NULL */
	MUST_CHECK result_status (*banks_create)(
		const struct model_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct execution_program *const *programs,
		const struct execution_program *const *image_programs,
		uint32_t program_count, struct model_head_banks **banks_out);
	struct model_head_bank_memory (*memory)(
		const struct model_head_banks *banks);
	const struct step_flight_programs *(*bank_tables)(
		const struct model_head_banks *banks);
	const struct visit_lease *(*owner_guard)(
		const struct model_head_banks *banks);
	void (*banks_destroy)(struct model_head_banks *banks);
	/* plan's flight banks, and whether its head's peer group was connected: the engine then drains its cards */
	uint32_t (*bank_count)(const struct model_plan *plan);
	bool (*connected)(const struct model_plan *plan);
	uint32_t cards; /* the head's group: the result card and the head's ranks */
};

#endif
