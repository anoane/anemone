/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_test_pack.h: packs of DeepSeek-V4.1-Flash's names and shapes, written as tables only, for the tests of the
 * model (ds41f_plan.h) and of its programs. Test support: no part of the engine.
 *
 * Contract:
 *   - The tensors are the reference's (REF and CFG as ds41f_geometry.h), stated here and not taken from
 *     ds41f_tensors.c: the tables below, each tensor with the enumerator of ds41f_tensors.h it stands for (DS41F_LAYERS
 *     for one no program reads) and the kind of layers that have it.
 *   - Units: unit 0 the embedding; layer l a stage unit at DS41F_TEST_MODEL_V41_LAYER_UNIT(l), then its 384 experts,
 *     each an on-demand unit; the head last (norm.weight, head.weight). One extent a unit: its tensors in the order of
 *     their names, each on a multiple of 64 bytes, at least one byte behind the last, whole blocks.
 *   - ds41f_test_model_v41_pack_open writes block 0 and the tables of that pack with one change and opens them through
 *     test_memory_storage, which then holds them (memory_storage.h, reset first): the pack has its whole size, about
 *     278 GiB, and no extent byte exists. DS41F_TEST_MODEL_V41_CHANGE_NONE writes the model's pack. A failure is the
 *     status of the memory, the storage or pack_open_entry, and leaves pack_out untouched.
 *   - ds41f_test_model_v41_five_cards writes the placement of first_token_plan.md 1.3: layer l and its experts on card
 *     l / 8, the embedding on card 0, the head on card 4; then unit moved_unit (below DS41F_TEST_MODEL_V41_UNIT_COUNT)
 *     on moved_to, a card or PLACEMENT_IN_HOST_MEMORY.
 *   - ds41f_test_model_v41_draft_pack_open writes the same pack with the draft head behind the head, as the converter
 *     orders it (dspark_v1/MAP_A_draft_model.md 2.1): draft stage s a stage unit outside the layers at
 *     DS41F_TEST_MODEL_V41_DRAFT_STAGE_UNIT(s), of its stage tensors and of the draft tensors its stage holds, then its
 *     128 experts, each an on-demand unit. ds41f_test_model_v41_draft_place puts every draft unit on one card.
 *   - ds41f_test_model_v41_tower_pack_open writes the draft pack with the image encoder's tensors
 *     (DS41F_TEST_MODEL_V41_TOWER_TENSORS: the config's 32 blocks of 1,024 and the projector to 5,120) in the second
 *     draft stage's unit, every tensor on a multiple of the encoder's alignment, as the model's packs have them.
 */
#ifndef DS41F_TEST_PACK_H
#define DS41F_TEST_PACK_H

#include <stdint.h>

#include "engine/formats/pack/pack.h"
#include "common/status.h"

#define DS41F_TEST_MODEL_V41_UNITS_PER_LAYER (1u + DS41F_EXPERTS)
#define DS41F_TEST_MODEL_V41_UNIT_COUNT \
	(DS41F_LAYERS * DS41F_TEST_MODEL_V41_UNITS_PER_LAYER + 2u)
#define DS41F_TEST_MODEL_V41_HEAD_UNIT (DS41F_TEST_MODEL_V41_UNIT_COUNT - 1u)
#define DS41F_TEST_MODEL_V41_LAYER_UNIT(layer) (1u + (layer) * DS41F_TEST_MODEL_V41_UNITS_PER_LAYER)
#define DS41F_TEST_MODEL_V41_EXPERT_UNIT(layer, expert) (DS41F_TEST_MODEL_V41_LAYER_UNIT(layer) + 1u + (expert))
#define DS41F_TEST_MODEL_V41_CARDS 5u
#define DS41F_TEST_MODEL_V41_LAYERS_PER_CARD 8u
#define DS41F_TEST_MODEL_V41_DIMENSIONS 2u
#define DS41F_TEST_MODEL_V41_LAYER_TENSORS 32u
#define DS41F_TEST_MODEL_V41_EXPERT_TENSORS 3u
#define DS41F_TEST_MODEL_V41_GLOBAL_TENSORS 3u
#define DS41F_TEST_MODEL_V41_DRAFT_UNITS_PER_STAGE (1u + DS41F_DRAFT_EXPERTS)
#define DS41F_TEST_MODEL_V41_DRAFT_UNIT_COUNT \
	(DS41F_TEST_MODEL_V41_UNIT_COUNT +    \
	 DS41F_DRAFT_STAGES * DS41F_TEST_MODEL_V41_DRAFT_UNITS_PER_STAGE)
#define DS41F_TEST_MODEL_V41_DRAFT_STAGE_UNIT(stage) \
    (DS41F_TEST_MODEL_V41_UNIT_COUNT + (stage) * DS41F_TEST_MODEL_V41_DRAFT_UNITS_PER_STAGE)
#define DS41F_TEST_MODEL_V41_DRAFT_EXPERT_UNIT(stage, expert) \
    (DS41F_TEST_MODEL_V41_DRAFT_STAGE_UNIT(stage) + 1u + (expert))
#define DS41F_TEST_MODEL_V41_DRAFT_STAGE_TENSORS 22u      /* of each stage: a layer's 21 that a stage has, the
                                                           * bias_vl */
#define DS41F_TEST_MODEL_V41_DRAFT_GLOBAL_TENSORS 6u
#define DS41F_TEST_MODEL_V41_TOWER_BLOCKS 32u
#define DS41F_TEST_MODEL_V41_TOWER_BLOCK_TENSORS 8u
#define DS41F_TEST_MODEL_V41_TOWER_GLOBAL_TENSORS 10u
#define DS41F_TEST_MODEL_V41_TOWER_TENSORS           \
	(DS41F_TEST_MODEL_V41_TOWER_GLOBAL_TENSORS + \
	 DS41F_TEST_MODEL_V41_TOWER_BLOCKS *         \
		 DS41F_TEST_MODEL_V41_TOWER_BLOCK_TENSORS)

/* The layers that have a tensor: every one, the sources, the 2-to-1 sources, the index layers, the n-gram layers. */
enum ds41f_test_model_v41_layers { DS41F_TEST_MODEL_V41_EVERY, DS41F_TEST_MODEL_V41_SOURCE, DS41F_TEST_MODEL_V41_POOLED,
                             DS41F_TEST_MODEL_V41_INDEX, DS41F_TEST_MODEL_V41_ENGRAM,
                                 DS41F_TEST_MODEL_V41_LAYER_KINDS };

struct ds41f_test_model_v41_tensor {
    uint32_t place;                             /* its enumerator of ds41f_tensors.h */
    const char *name;                           /* behind "layers.<l>." or "layers.<l>.ffn.experts.<e>." */
    uint32_t element_type;
    uint32_t dimensions[DS41F_TEST_MODEL_V41_DIMENSIONS];   /* outputs, inputs; 0 inputs for a vector */
    uint32_t weight_format;
    uint32_t bits_per_weight;
    uint32_t layers;                            /* enum ds41f_test_model_v41_layers */
};
/* DS41F_TEST_MODEL_V41_LAYER_TENSORS, _EXPERT_TENSORS (in the order of their names), _GLOBAL_TENSORS of them; the
 * layers of each kind, bit l for layer l. */
extern const struct ds41f_test_model_v41_tensor *const ds41f_test_model_v41_layer_tensors;
extern const struct ds41f_test_model_v41_tensor *const ds41f_test_model_v41_expert_tensors;
extern const struct ds41f_test_model_v41_tensor *const ds41f_test_model_v41_global_tensors;
extern const uint64_t *const ds41f_test_model_v41_layers_of_kind;
/* The draft's: DS41F_TEST_MODEL_V41_DRAFT_STAGE_TENSORS of each stage (names behind "mtp.<s>."; place DS41F_LAYERS
 * for the bias_vl, which no program reads), and DS41F_TEST_MODEL_V41_DRAFT_GLOBAL_TENSORS by whole name (place: their
 * enumerator of enum ds41f_draft_global), each in the unit of the stage its name gives. Its experts are
 * ds41f_test_model_v41_expert_tensors behind "mtp.<s>.ffn.experts.<e>.". */
extern const struct ds41f_test_model_v41_tensor *const ds41f_test_model_v41_draft_stage_tensors;
extern const struct ds41f_test_model_v41_tensor *const ds41f_test_model_v41_draft_global_tensors;

/* What a test changes in the pack before it is written: a tensor taken out, given another element type, number of
 * outputs or weight format (bits 0 for none), moved into another unit; or the pack names another model; or the hybrid
 * map's routed experts (_HYBRID: the 3.0 bpw A4NX delta pack's layers, its original layers E2M1, its split layers K2.5
 * for w1 and w3 and K3 for w2; with a value, PP5_A4NX's: the layers from the value on original, the others A4NX of one
 * width each, K2 and K2.5); or the mixed-width map's (_MIXED: FITQ, K3, the odd experts of layers 2 and 3 at a
 * second pair, K2.5 for w1 and w3 and K3 for w2; value DS41F_TEST_MIXED_THIRD_PAIR: layer 2's expert 2 at a third,
 * K3 and K2; DS41F_TEST_MIXED_UP_APART: layer 2's expert 1's w3 at K3, its w1 at K2.5; DS41F_TEST_MIXED_ONE_PAIR:
 * every expert at K3, a single-width FITQ map; DS41F_TEST_MIXED_HYBRID: _HYBRID's layers in FITQ, its original ones
 * E2M1); or a FITQ 2.0 map's (_FITQ2: w1 and w3 fq2p5, or of the stored width value where that is not 0; w2 fq3;
 * with a name, value is that routed matrix's alone; with DS41F_TEST_FITQ2_DENSE in value its attention, shared
 * experts and n-gram projections too: fq6, fq4 and plain8, and with DS41F_TEST_FITQ2_NARROWER beside it only wq_b,
 * wo_b, the shared experts, the even layers' wo_a and wkv and the odd layers' wq_a; with
 * DS41F_TEST_FITQ2_NARROW_DOWN in it w2 fq1 for fq3; with DS41F_TEST_FITQ2_EVERY_PAIR in it every pair of a gate's
 * and up's code and a down's in every layer; with DS41F_TEST_FITQ2_THREE_CODES in it the three from fq1p5 on in
 * turn, an expert's all of one; with DS41F_TEST_FITQ2_TABLES in it a block of each n-gram table in fq6, of unit
 * DS41F_TEST_FITQ2_TABLE_UNIT(layer), with DS41F_TEST_FITQ2_ORIGINAL_TABLES one of the original's rows; with
 * DS41F_TEST_FITQ2_ORIGINAL_FROM(layer) in it the routed experts from that layer on original). */
enum ds41f_test_model_v41_change_kind {
	DS41F_TEST_MODEL_V41_CHANGE_NONE,
	DS41F_TEST_MODEL_V41_CHANGE_REMOVE,
	DS41F_TEST_MODEL_V41_CHANGE_ELEMENT,
	DS41F_TEST_MODEL_V41_CHANGE_OUTPUTS,
	DS41F_TEST_MODEL_V41_CHANGE_FORMAT,
	DS41F_TEST_MODEL_V41_CHANGE_UNIT,
	DS41F_TEST_MODEL_V41_CHANGE_MODEL,
	DS41F_TEST_MODEL_V41_CHANGE_EXL3,
	DS41F_TEST_MODEL_V41_CHANGE_HYBRID,
	DS41F_TEST_MODEL_V41_CHANGE_MIXED,
	DS41F_TEST_MODEL_V41_CHANGE_FITQ2
};
enum ds41f_test_mixed_defect {
	DS41F_TEST_MIXED_TWO_PAIRS,
	DS41F_TEST_MIXED_THIRD_PAIR,
	DS41F_TEST_MIXED_UP_APART,
	DS41F_TEST_MIXED_ONE_PAIR,
	DS41F_TEST_MIXED_HYBRID
};
#define DS41F_TEST_FITQ2_DENSE \
	0x100u /* a bit of value beside the stored width */
#define DS41F_TEST_FITQ2_NARROW_DOWN 0x200u
#define DS41F_TEST_FITQ2_EVERY_PAIR 0x400u
#define DS41F_TEST_FITQ2_TABLES 0x800u
#define DS41F_TEST_FITQ2_ORIGINAL_TABLES 0x1000u
#define DS41F_TEST_FITQ2_TABLE_UNIT(layer) (1.0f / (float)((layer) + 1u))
#define DS41F_TEST_FITQ2_NARROWER 0x2000u
#define DS41F_TEST_FITQ2_THREE_CODES 0x4000u
#define DS41F_TEST_FITQ2_NARROWER_PERIOD \
	2u /* its even layers and its odd ones differ */
#define DS41F_TEST_FITQ2_LAYER_SHIFT 16u
#define DS41F_TEST_FITQ2_ORIGINAL_FROM(layer) \
	((uint32_t)(layer) << DS41F_TEST_FITQ2_LAYER_SHIFT)
struct ds41f_test_model_v41_change {
    enum ds41f_test_model_v41_change_kind kind;
    const char *name;                           /* the whole name of the tensor it changes */
    uint32_t value;
};

MUST_CHECK result_status ds41f_test_model_v41_pack_open(
	struct ds41f_test_model_v41_change change, struct pack_record **pack_out);
MUST_CHECK result_status ds41f_test_model_v41_draft_pack_open(
	struct ds41f_test_model_v41_change change, struct pack_record **pack_out);
MUST_CHECK result_status
ds41f_test_model_v41_tower_pack_open(struct ds41f_test_model_v41_change change,
				     struct pack_record **pack_out);
void ds41f_test_model_v41_five_cards(uint32_t *card_of_unit, uint32_t moved_unit, uint32_t moved_to);
void ds41f_test_model_v41_draft_place(uint32_t *card_of_unit, uint32_t card);

#endif
