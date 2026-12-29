/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_program.h: a model's program table: what the engine needs to know about a model to plan its cards, initialise
 * their arenas and prepare the programs they run.
 */
#ifndef MODEL_PROGRAM_H
#define MODEL_PROGRAM_H

#include <stdint.h>
#include <stdio.h>

#include "common/status.h"
#include "engine/program/program_records.h"
#include "engine/backend/backend_seam.h"

/*
 * model_program.h: what the engine needs to know about a model.
 *
 * Contract:
 *   - A model is described ONCE, at load, from its pack: its sizes, the state it needs under a placement, the plan
 *     of every card's arena and the program the cards run. Nothing here is called per token: the step driver
 *     (step.h) walks the program this seam made at load.
 *   - The loader finds the table of a pack's model through the registry (models/model_registry.h), by the
 *     name in the pack's header, its entry's descriptor's pack_model_name (models/model_entry.h). Every
 *     function of a table answers STATUS_UNSUPPORTED for a pack that names another model.
 *   - The units placement may move (a unit is what must sit together) are the pack's: the converter, which knows
 *     the model's tensors, wrote them (pack.h). They are told apart in model-neutral terms, so the loader and the
 *     planner never name a tensor. A stage unit runs in sequence and sits whole on one card. An on-demand unit is
 *     read when the stage unit that owns it routes to it: it sits on that unit's card or in host
 *     memory. A host-only unit never goes to a card. Units outside the layers (embedding, head, draft head,
 *     vision) are stage units like the layers.
 *   - A model owns its state layout (what a session keeps per token and per layer, with its mirrors, rings and
 *     workspace) and says in bytes what each card needs under a given placement, so the memory plan is made, and
 *     can fail, before anything is loaded. The plan puts that state behind each card's weights (loader.h).
 *   - A program is what the cards run for steps of one kind and up to one row count: per card its launches in order,
 *     cut into segments, the hand-offs between cards and the pauses for routed experts in host memory. A launch reads
 *     its rows' positions and sessions from the step area (step_records.h) or a view of it, which the step driver
 *     writes with it, so one program runs every step of its kind. The draft step area and its one-row views are
 *     written on each card that drafts (the result card; a tensor-parallel draft's every rank) by its verification
 *     launch, before any launch reads them. A DRAFTS step runs every segment, its draft tail a segment of each card
 *     that drafts; another stops before draft_segment_first (a front step still runs only its front).
 *   - A visit is a card's segments between segments of other cards: a layout may visit a card more than once a step,
 *     and the step driver may run another step's visit of that card between two of one step's (step.h). So each
 *     visit stands on its own: what it reads of the step (the step area, its views, the n-gram rows, the settings) the
 *     driver puts up again at its start, what its layers read of the rotation step its own step segment forms, and the
 *     rows it reads of another card come in by hand-offs before it. State flows forward: what a hand-off with an entry
 *     ratio carries is read by segments behind its after_segment alone, in this step or a later one. A card's rows
 *     that one visit writes or takes in and a later visit of the same card reads (a group's selection, the candidates)
 *     a lease names, which the driver keeps from being overwritten in between.
 *   - The first and today only model is in source/models/. Another model is another table and, where it needs
 *     arithmetic the present kernels lack, new kernels in every backend; the engine's other host parts do not
 *     name a model.
 */
/* First users: the loader, which logs it, and the engine, which reports the last three to a front end. */
struct model_description_record {
	uint32_t layer_count;
	uint32_t hidden_size;
	uint32_t vocabulary_size;
	uint32_t context_token_limit;
	uint32_t end_token_id; /* generating it ends a reply */
};

struct pack_record;
struct load_layout;
/* A model's plan. Declared, never defined: a model converts through void * (C11 6.3.2.3; STYLE: casts only to
 * or from void *), so no two models define one tag and generic code cannot dereference a plan. */
struct model_plan;

/* Every function refuses a NULL argument, a card index at or above the card count of its placement or plan (but
 * PLACEMENT_IN_HOST_MEMORY, which state_byte_count takes) and a limit out of range
 * (STATUS_INVALID_ARGUMENT, one error line), and leaves its outputs untouched on failure. */
/* The head kinds of the live statistics (engine_card_stats' head_mask): a model's language head, its device draft's
 * head and the draft's confidence head */
enum model_stats_head {
	MODEL_STATS_LANGUAGE_HEAD,
	MODEL_STATS_DRAFT_HEAD,
	MODEL_STATS_CONFIDENCE_HEAD,
	MODEL_STATS_HEADS
};

/* The dumps of a generate's diagnostics, behind the generation (the model's state_dump) */
enum model_state_dump {
	MODEL_DUMP_DRAFT_RING, /* --dump_draft_ring: the device draft's rings to a file, its weights' digests */
	MODEL_DUMP_STATE_DIGESTS, /* DIAG_STATE_DIGESTS: the digest of every block of each session's state */
	/* DIAG_MOE_STATS=path: the routed experts' operand sums to path, then zero (NULL: zero) */
	MODEL_DUMP_MOE_STATS,
	MODEL_DUMP_SAMPLER_COUNTS /* DIAG_SAMPLER_NUCLEUS: how the vocabulary shards' samplers found their nuclei */
};

/* From how many sessions that write answers on a step takes two of them (0: never): a pipeline's, and the decode
 * lane's beside a prompt, with that many of the lane's steps in flight at most meanwhile (0: as many as with fewer
 * sessions), and one more of them from lane_more_from sessions on (0: never) */
struct pair_step_choice {
	uint32_t users_from, lane_users_from, lane_steps, lane_more_from;
	uint32_t sessions; /* given: how many the program drafts for (0: two) */
	uint32_t max_users; /* the most that may share a step: a program for each number from two on */
	uint32_t target_rows; /* the most rows of such a step: above the usual one's, programs in two slabs too */
	struct shared_step_prices prices;
};

struct model_program_operations {
	MUST_CHECK result_status (*describe)(
		const struct pack_record *pack,
		struct model_description_record *description_out);
	/* First user: the planner, before anything is loaded. The bytes of state card_index needs under the placement,
     * or with PLACEMENT_IN_HOST_MEMORY the page-locked host memory the state needs. A placement that
     * pack_placement_is_valid refuses is STATUS_INVALID_ARGUMENT. */
	MUST_CHECK result_status (*state_byte_count)(
		const struct pack_record *pack,
		const struct placement_record *placement,
		const struct program_limits *limits, uint32_t card_index,
		uint64_t *byte_count_out);
	/* The offsets of every array behind each card's weights, for the layout of that placement. */
	MUST_CHECK result_status (*plan_create)(
		const struct pack_record *pack,
		const struct load_layout *layout,
		const struct program_limits *limits,
		struct model_plan **plan_out);
	void (*plan_destroy)(struct model_plan *plan); /* accepts NULL */
	/* Optional, after arena_initialise: the plan of the decode lane (step.h's step_lane_attach), the same
	 * weights and sessions with the areas of a thin step apart from the plan's, for plan_destroy before the
	 * plan's own; UNSUPPORTED for a plan made without a lane. most_beside_out: the most steps of it in flight
	 * while one of a prompt is. NULL: the model has none. */
	MUST_CHECK
		result_status (*plan_lane_create)(const struct model_plan *plan,
						  struct model_plan **lane_out,
						  uint32_t *most_beside_out);
	/* The arena card_open is given: the card's weights and its state, at most the layout's card_byte_count plus
     * state_byte_count under the placement and limits the plan was made for. */
	MUST_CHECK
	result_status (*arena_byte_count)(const struct model_plan *plan,
					  uint32_t card_index,
					  uint64_t *byte_count_out);
	/* Once the weights are loaded: the frequency words, the expert offset tables, the copies of weights kept in
     * state, every other state byte zero.
     * In relaxed CMP order also checks trunk and resident routed-expert scales, pinning fold or reference fallback
     * before any program is prepared. Programs must be discarded before this operation is repeated. */
	MUST_CHECK result_status (*arena_initialise)(
		struct model_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		uint64_t wait_limit_nanoseconds);
	/* Prepares the kernels on every card and the program of a kind for its steps of up to row_count rows (at most
     * the plan's row capacity, and what the kind allows), its slice counts from the plan's profile and order and each
     * card's arithmetic class. Programs of one plan and kind differ only in row_count, launches and the launch ranges
     * of their segments; of other kinds, in segments, views and hand-offs too. A kind outside the enumeration is
     * STATUS_INVALID_ARGUMENT, one this build makes no program of yet STATUS_UNSUPPORTED. */
	MUST_CHECK result_status (*program_prepare)(
		const struct model_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct card_description_record *descriptions,
		enum program_kind kind, uint32_t row_count,
		struct execution_program **program_out);
	void (*program_destroy)(
		struct execution_program *program); /* accepts NULL */
	/* What generic code reads of a plan (the live statistics' layers): its cards, its result card, a card's layers
	 * (bit l: the card runs layer l; 0 for a card past the plan's) and the limits it was made for; with no plan, 0
	 * and NULL. */
	uint32_t (*card_count)(const struct model_plan *plan);
	uint32_t (*result_card)(const struct model_plan *plan);
	uint64_t (*card_layers)(const struct model_plan *plan, uint32_t card);
	const struct program_limits *(*limits_of)(const struct model_plan *plan);
	/* Optional (NULL: the model has none). The dump what, read from the cards within wait_limit_nanoseconds:
	 * the file at path (MODEL_DUMP_DRAFT_RING's; NULL otherwise), its lines to errors */
	MUST_CHECK result_status (*state_dump)(
		const struct model_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		uint64_t wait_limit_nanoseconds, enum model_state_dump what,
		const char *path, FILE *errors);
	/* The live statistics' reads of its pack: each head kind's tensor name (NULL: none), and its first draft layer
	 * (a card that runs a layer at or past it, or a draft head, holds the draft) */
	const char *stats_head_names[MODEL_STATS_HEADS];
	uint32_t stats_draft_first_layer;
	/* Optional (NULL: the model has none). The image-capable counterpart of a text program of kind and row_count,
	 * prepared after all text programs, its image rows through the model's appended state */
	MUST_CHECK result_status (*image_program_prepare)(
		const struct model_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct card_description_record *descriptions,
		enum program_kind kind, uint32_t row_count,
		struct execution_program **program_out);
	/* Optional (NULL: the model has none). The second form of a text program of kind and row_count, or with
	 * has_images of its image variant, for prompt steps beside decoders (the scheduler chooses): the same bits by
	 * launches that leave more of a card to the decoders. *program_out NULL: the first form serves both. */
	MUST_CHECK result_status (*beside_program_prepare)(
		const struct model_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct card_description_record *descriptions,
		enum program_kind kind, uint32_t row_count, bool has_images,
		struct execution_program **program_out);
	/* Optional (NULL: the model has none). The thin program of row_count rows that drafts for choice_out->sessions
	 * sessions in one step (execution_program.draft_sessions); the choice says when the engine takes it.
	 * *program_out NULL: the plan was made without one. */
	MUST_CHECK result_status (*pair_program_prepare)(
		const struct model_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct card_description_record *descriptions,
		uint32_t row_count, struct execution_program **program_out,
		struct pair_step_choice *choice_out);
};

#endif
