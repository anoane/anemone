/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_tensor.h: what the engine shares with a model's tensor-parallel splits: the request a
 * TP split's plan is made from, and the model's tensor model, opaque to the engine, with its canonical plan, what
 * the engine reads of it and its programs.
 */
#ifndef MODEL_TENSOR_H
#define MODEL_TENSOR_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "common/status.h"
#include "engine/program/program_records.h"
#include "engine/storage/storage_seam.h"
#include "models/model_options.h"

struct pack_record;
struct card_description_record;
struct model_plan;
struct model_tensor; /* the model's tensor model */
struct backend_operations;
struct device_card;
struct storage_operations_record;
struct storage_reader;
struct execution_program;
struct step_companion_program;
struct step_front_program;

/* The granule the elastic fit rounds a slot's growing range to (the cards' own at open: the start re-checks with it) */
#define MODEL_TENSOR_POOL_FIT_GRANULE_BYTES (2ull << 20u)

/* What a TP split's plan is made for: the pack, the cards' descriptions (card_count of them), the limits, the bytes
 * each card keeps free and the engine's parsed values */
struct model_tensor_request {
	const struct pack_record *pack;
	const struct card_description_record *descriptions;
	uint32_t card_count;
	/* --session_pool=elastic: a card's arena counts against its free memory without its growing session ranges
	 * (program_records.h's session_range_grows: the pool backs them as sessions grow) except one slot's whole
	 * context and every other slot's first elastic_floor_tokens (MODEL_TENSOR_POOL_FIT_GRANULE_BYTES a range a slot
	 * more), and the first card keeps elastic_first_kept_bytes more free: the pool's budget (step.h) holds them all
	 * at once */
	bool elastic_sessions;
	uint32_t elastic_floor_tokens;
	uint64_t elastic_first_kept_bytes;
	/* The plan without the images the model's options ask for: what a start with images compares its fit with */
	bool without_images;
	/* --step_graphs=1: the fit keeps the model's measured step graphs too, which take an elastic pool's budget
	 * (a model may leave a static fit's to run eager where they find no room) */
	bool step_graphs;
	bool front_programs; /* the model has a front adapter in this build */
	/* second_thin is answered without that program where it finds no room: the split moves nothing to hold it */
	bool second_optional;
	bool second_thin; /* --rows=R,R: the kept step graphs hold the second THIN program's too */
	const struct program_limits *limits;
	uint64_t kept_free_bytes;
	const struct engine_option_values *values;
	/* The pack's reader, for what a model's plan takes from the weights themselves; NULL: it plans without */
	const struct storage_operations_record *storage;
	const struct storage_reader *reader;
};

/* What a TP split's load is given: the backend and the cards it opens (card c the backend's card_order[c], its arena
 * the plan's), the storage, its reader and its copies, the host extents an external source holds, the wait, the TP
 * load's settings (tp_load.h), the tuned copy weights (NULL: none), the front-end tables the pack must match, and the
 * stream of its load report */
struct model_tensor_load_request {
	const struct backend_operations *backend;
	struct device_card **cards;
	const uint32_t *card_order;
	uint32_t card_count, copy_count;
	const struct storage_operations_record *storage;
	const struct storage_reader *reader;
	const uint8_t *external_host_extents;
	uint64_t wait_limit_nanoseconds;
	uint32_t load_threads, load_reads_per_copy, load_host_reads_per_copy,
		load_host_threads, load_copy_split;
	/* --session_pool=elastic: the cards opened elastic (backend_seam.h's card_open_elastic), the extents of their
	 * growing session ranges (program_records.h's session_range_grows) left to the pool */
	bool elastic_sessions;
	uint64_t load_piece_bytes;
	const uint32_t *load_copy_weights; /* STORAGE_MAXIMUM_COPIES of them */
	const void *tables;
	uint64_t table_bytes;
	FILE *out;
	uint64_t *granule_bytes_out; /* with elastic_sessions: each card's granule (card_count entries) */
};

/* What the engine reads of a tensor model: its host arena and each pack extent's offset in it (NULL until it is
 * loaded), the arena's bytes, the identity of its recipe (a snapshot's salt) and its TP groups' members. image_card is
 * the card of the split whose plan without images leaves the most free, image_card_free_bytes what this plan leaves
 * there before the step graphs, and takes_images whether this plan holds the images' encoder on it. */
#define MODEL_AUXILIARY_WIDTHS 4u
struct model_auxiliary_programs {
	const struct execution_program *front, *merged;
	uint32_t graph;
};
struct model_tensor_facts {
	const void *host_arena;
	const uint64_t *host_offsets;
	uint64_t host_bytes;
	uint64_t recipe_identity;
	uint32_t group_members;
	bool takes_images;
	uint32_t image_card;
	uint64_t image_card_free_bytes;
	/* The padded full program may reuse the same auxiliary front. */
	struct device_card *auxiliary_card;
	struct model_auxiliary_programs auxiliary[MODEL_AUXILIARY_WIDTHS];
	bool fitted_auxiliary;
	bool cold_program_room; /* the ordinary arenas leave room for the extra cold prompt graphs */
	bool packed_upper;
};

#define MODEL_TENSOR_PROGRAMS_MOST_BYTES \
	128u /* a model's program description at most */

/* A tensor model's program description, kept by the engine for the model (describe writes it) */
struct model_tensor_programs {
	_Alignas(max_align_t) unsigned char bytes
		[MODEL_TENSOR_PROGRAMS_MOST_BYTES];
};

struct model_tensor_operations {
	/* The tensor model of request's split and its canonical plan, each pack unit's canonical home in unit_homes
	 * (identity and statistics only: the model's jobs load every replica and shard); STATUS_UNSUPPORTED on a card
	 * count the split does not take. Nothing is written on a refusal. */
	MUST_CHECK result_status (*create)(
		const struct model_tensor_request *request,
		uint32_t *unit_homes, struct model_tensor **tensor_out,
		struct model_plan **plan_out);
	void (*destroy)(struct model_tensor *tensor); /* accepts NULL */
	/* Opens request's cards, loads and qualifies the tensor model's weights on them and in the host arena, checks
	 * the front-end tables and writes the load report to request's out */
	MUST_CHECK result_status (*load)(
		struct model_tensor *tensor,
		const struct model_tensor_load_request *request);
	/* What the engine reads of tensor now (model_tensor_facts) */
	void (*facts)(const struct model_tensor *tensor,
		      struct model_tensor_facts *facts_out);
	/* The description its programs are prepared from (nothing is written on a refusal) */
	MUST_CHECK result_status (*describe)(
		const struct model_tensor *tensor,
		struct model_tensor_programs *programs_out);
	/* As describe, for the thin programs of the tensor model's decode lane (step.h's step_lane_attach), and the
	 * most of their steps beside a prompt's; UNSUPPORTED for a split made without one. Behind the load. */
	MUST_CHECK result_status (*describe_lane)(
		const struct model_tensor *tensor,
		struct model_tensor_programs *programs_out,
		uint32_t *most_beside_out);
	/* A program of kind and row_count on the split's cards, THIN by the TP2 composition and any other kind by the
	 * TP form, a BATCH one with verifiers (its draft walks; 0: rows / (draft positions + 1)), and the companions
	 * its steps take. padded_full selects a FULL program for one padded prompt (program_records.h).
	 * solo_full marks a regular FULL width excluded by the limit beside a decoder. guarded_full
	 * asks for a cold FULL with a stronger bound checked at submission. */
	MUST_CHECK result_status (*program_prepare)(
		const struct model_tensor_programs *programs,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct card_description_record *descriptions,
		enum program_kind kind, uint32_t row_count, uint32_t verifiers,
		bool padded_full, bool solo_full, bool guarded_full,
		uint32_t pair_first, struct execution_program **program_out,
		struct step_companion_program *companions_out);
	/* Optional, on the largest WIDE program after ordinary graph preparation. UNSUPPORTED
	 * leaves the whole ordinary step ladder usable. */
	MUST_CHECK result_status (*front_prepare)(
		const struct model_tensor *tensor,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct card_description_record *descriptions,
		const struct execution_program *wide,
		uint64_t wait_limit_nanoseconds,
		struct step_front_program *program_out);
	/* The image variant of program_prepare's program of kind and row_count, for a split planned with images: the
	 * same segments and companions, its launches reading the steps' image rows; UNSUPPORTED for a BATCH one */
	MUST_CHECK result_status (*image_program_prepare)(
		const struct model_tensor_programs *programs,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		const struct card_description_record *descriptions,
		enum program_kind kind, uint32_t row_count,
		struct execution_program **image_out);
};

#endif
