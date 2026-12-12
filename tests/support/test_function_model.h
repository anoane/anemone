/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_function_model.h: the tests' function model as a model entry (models/model_entry.h), the second user of the
 * model seam. No build lists it (model_list.c): a test registers it by checking it beside the build's own
 * (test_function_model_register) and gives it where an entry is asked for. Test support: no part of the engine.
 *
 * Contract:
 *   - Its descriptor holds the tests' numbers: the folder TEST_FUNCTION_MODEL_FOLDER, the pack model name
 *     TEST_FUNCTION_MODEL_NAME, contexts of TEST_FUNCTION_MODEL_CONTEXT_GRANULE up to TEST_FUNCTION_MODEL_CONTEXT_MOST,
 *     the kept granule and lag, the cone and the exact plan of engine_model_numbers.h, the draft block of
 *     test_geometry.h, no vision. Its step numbers are step_model_numbers.h's.
 *   - One checkpoint, TEST_FUNCTION_MODEL_RELEASE, of the synthetic format (test_prompt_format.h).
 *   - Its pack (test_function_model_pack_open: block 0 and the tables only, opened through test_memory_storage,
 *     which is reset first and then holds them): unit 0 the embedding, then each of the TEST_FUNCTION_MODEL_LAYERS
 *     layers a stage unit followed by its TEST_FUNCTION_MODEL_EXPERTS experts, each an on-demand unit, and the head
 *     last; the tensors embed.weight, layers.<l>.attn_norm.weight, layers.<l>.ffn.experts.<e>.<kind>.weight (the
 *     kinds w1, w2, w3 of the EXL3 map model below) and head.weight, bfloat16, or with expert_bits the routed
 *     matrices EXL3 of that stored width; names_another_model names TEST_FUNCTION_MODEL_OTHER_NAME in the header.
 *     Each tensor lies on a multiple of WEIGHT_FORMAT_MATRIX_ALIGNMENT_BYTES of its unit's one extent, which ends at
 *     least one byte behind it in whole blocks. A failure is the status of the memory, the storage or
 *     pack_open_entry, pack_out untouched. test_function_model_mixed_pack_open: that pack of expert_bits with its one
 *     routed matrix other EXL3 of other_bits instead (a layer of two widths); STATUS_INVALID_ARGUMENT for a matrix
 *     the pack does not hold. test_function_model_matrix_name: a routed matrix's tensor name, false for one the pack
 *     does not hold or a name that does not fit capacity bytes.
 *   - Its program table plans one card: its state behind the card's weights, each area on a multiple of
 *     TEST_FUNCTION_MODEL_AREA_ALIGNMENT bytes: the step area, the sessions' settings, the result, the head's logits
 *     [rows][TEST_FUNCTION_MODEL_VOCABULARY] float32 and a byte a position of each session's context. It prepares THIN
 *     programs alone (another kind of the enumeration STATUS_UNSUPPORTED) of one launch of kernel_fill that writes
 *     nothing, which a test's stand-in computes, as the serving fixture's model; arena_initialise fills the state
 *     with zeros. Every function refuses as model_program.h says: a pack of another model STATUS_UNSUPPORTED, a
 *     placement of more than one card, a context outside the descriptor's or not a multiple of its granule, rows
 *     above LINEAR_MAXIMUM_ROWS or no session STATUS_INVALID_ARGUMENT. test_function_model_image_plan_create: a plan
 *     of those limits on a card of no weights (refused as plan_create refuses them), behind its state each session's
 *     image record (struct model_image_session, model_encoder.h) and TEST_FUNCTION_MODEL_IMAGE_PATCH_BYTES of patches;
 *     its table's plan_destroy frees it.
 *   - Its encoder part has no tower: describe enables the encoder on an image plan alone (its records, patches,
 *     context and sessions), create and destroy hold no kernel, an image is never admitted and its prepare
 *     STATUS_UNSUPPORTED of no launch, a session's record is its spans as the engine keeps them, and no image
 *     processor (a request's decodable image unsupported).
 *   - Its options: no knob of its own, PP5 its one admitted split, every recipe off, no refusal, no axis table.
 *   - Its EXL3 map model: the pack's routed experts (TEST_FUNCTION_MODEL_LAYERS, _EXPERTS, _HIDDEN, _EXPERT_INNER),
 *     none established. No tensor or head part.
 *   - test_function_model_register: model_registry_check_list, _check_formats and _check_pretokenizers over the
 *     build's lists with the entry, the synthetic format and the test pre-tokenizer behind them; the first status
 *     that is not STATUS_OK.
 */
#ifndef TEST_FUNCTION_MODEL_H
#define TEST_FUNCTION_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/formats/pack/pack.h"
#include "engine/program/program_records.h"
#include "models/model_entry.h"

#define TEST_FUNCTION_MODEL_FOLDER "test_function_model"
#define TEST_FUNCTION_MODEL_NAME "Test-Function-Model"
#define TEST_FUNCTION_MODEL_OTHER_NAME "Test-Function-Model-Other"
#define TEST_FUNCTION_MODEL_RELEASE "test"
#define TEST_FUNCTION_MODEL_CONTEXT_GRANULE 16u
#define TEST_FUNCTION_MODEL_CONTEXT_MOST 65536u
#define TEST_FUNCTION_MODEL_LAYERS 2u
#define TEST_FUNCTION_MODEL_EXPERTS 4u
#define TEST_FUNCTION_MODEL_HIDDEN 256u
#define TEST_FUNCTION_MODEL_EXPERT_INNER 128u
#define TEST_FUNCTION_MODEL_VOCABULARY \
	260u /* the serving fixture's tokenizer's */
#define TEST_FUNCTION_MODEL_END_TOKEN 257u
#define TEST_FUNCTION_MODEL_AREA_ALIGNMENT 256u
#define TEST_FUNCTION_MODEL_MATRIX_NAME_BYTES 64u
#define TEST_FUNCTION_MODEL_IMAGE_PATCH_BYTES \
	256u /* an image plan's patches: the staging an attach takes */
#define TEST_FUNCTION_MODEL_IMAGE_ROWS \
	4096u /* a session's embedding window: rows of no tower, which no image reaches */
/* the units: the embedding, a layer's stage unit and experts, the head */
#define TEST_FUNCTION_MODEL_UNITS_PER_LAYER (1u + TEST_FUNCTION_MODEL_EXPERTS)
#define TEST_FUNCTION_MODEL_UNIT_COUNT \
	(TEST_FUNCTION_MODEL_LAYERS * TEST_FUNCTION_MODEL_UNITS_PER_LAYER + 2u)

struct model_plan; /* models/model_program.h: a plan, opaque */

/* A routed matrix of its pack: its layer, its expert and its kind (an index of the EXL3 map model's matrices) */
struct test_function_model_matrix {
	uint32_t layer, expert, kind;
};

extern const struct model_entry test_function_model_entry;

MUST_CHECK result_status
test_function_model_pack_open(uint32_t expert_bits, bool names_another_model,
			      struct pack_record **pack_out);
MUST_CHECK result_status test_function_model_mixed_pack_open(
	uint32_t expert_bits, struct test_function_model_matrix other,
	uint32_t other_bits, struct pack_record **pack_out);
/* test_function_model_pack_open's pack with its routed matrices of the A4NX codebook (WEIGHT_FORMAT_EXL3_A4NX) */
MUST_CHECK result_status test_function_model_a4nx_pack_open(
	uint32_t expert_bits, struct pack_record **pack_out);
/* that A4NX pack with layer's routed matrices bfloat16 (a hybrid map's original layer); STATUS_INVALID_ARGUMENT for a
 * layer the pack does not hold */
MUST_CHECK result_status test_function_model_hybrid_pack_open(
	uint32_t expert_bits, uint32_t layer, struct pack_record **pack_out);
MUST_CHECK bool
test_function_model_matrix_name(struct test_function_model_matrix matrix,
				char *name, size_t capacity);
MUST_CHECK result_status test_function_model_image_plan_create(
	const struct program_limits *limits, struct model_plan **plan_out);
MUST_CHECK result_status test_function_model_register(void);

#endif
