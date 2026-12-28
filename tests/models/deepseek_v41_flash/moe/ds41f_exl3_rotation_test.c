/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_exl3_rotation_test.c: --exl3_expert_rotation's host arithmetic (exl3_tc_records.h): for each rotation mode,
 * rank, target layer and expert, the width the rank's records give the expert (ds41f_exl3_tc_width at the record's
 * rotation and intermediate) is the width of the chunk the loader takes (ds41f_exl3_tc_chunk_of: chunks 512, 640,
 * 512, 640); every expert's four chunks lie on four distinct ranks; and the ranks' columns of a layer add up to the
 * expected (four-way: 576 on average on every rank; three-way: 512 on rank 0, 597.3 on ranks 1-3). The width groups'
 * mask (ds41f_exl3_tc_narrow_mask) at a rank's rotation of a layer sets an expert's bit exactly where the loader's
 * chunk is narrow, and the layer predicates (ds41f_exl3_tc_layer_rotated, _layer_rotation) rotate a target layer on
 * four ranks alone. The loader's chunk (ds41f_exl3_tc_expert_chunk) is a rotated layer's ds41f_exl3_tc_chunk_of; a
 * layer the rotation leaves keeps each rank's own chunk, but under the four-way rotation with the draft's layers on
 * every rank an odd one takes the rank pair's other (the alternation), its chunks again on four distinct ranks; no
 * rotation, the rank's own. The three-way rotation by layer: no record rotated, every expert and either format of a
 * target layer at one chunk a rank, rank 0's its own, the four chunks on four ranks, and each of ranks 1-3 narrow in a
 * third of the target layers; a draft layer at the rank's own. The four-way rotation by layer: the same with chunk
 * (rank + layer) % 4 on every rank, each narrow in half of the target layers, a draft layer too where every rank holds
 * the draft (draft_layers), else at the rank's own.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"

#define RANKS 4u
#define LAYERS 43u /* the walk's target layers and more: every rotation phase */
#define FAILURES_SHOWN 10
/* the chunks alternate, narrow then mixed; four-way: half the experts at each width; three-way: chunks 1 and 3
 * mixed, 2 narrow */
#define CHUNK_PAIR 2u
#define FOUR_WAY_WIDTHS 2u
#define THREE_WAY_MIXED_CHUNKS 2u
#define EXPERTS DS41F_EXL3_TCP_EXPERTS
#define NARROW (DS41F_EXL3_TC_MIXED_WIDTH - DS41F_EXL3_TC_NARROWER)
#define MASK_WORDS                                       \
	((EXPERTS + DS41F_EXL3_TC_MASK_WORD_BITS - 1u) / \
	 DS41F_EXL3_TC_MASK_WORD_BITS)
#define TARGET_BITS 3u /* any EXL3 layer's bits (0: an original-format layer) */
#define TWO_RANKS 2u

static int failures;

static void expect(bool condition, const char *what, uint32_t mode, uint32_t rank, uint32_t layer, uint32_t expert)
{
	if (!condition) {
		failures++;
		if (failures < FAILURES_SHOWN)
			printf("exl3_rotation_test: %s (mode %u rank %u layer %u expert %u)\n", what, mode, rank, layer,
			       expert);
	}
}

/* chunk c of the 2,304 columns: 512, 640, 512, 640 (exl3_format.h's 128-column split, rank c's chunk) */
static uint32_t chunk_width(uint32_t chunk)
{
	return chunk % CHUNK_PAIR == 0 ? NARROW : DS41F_EXL3_TC_MIXED_WIDTH;
}

/* the narrow mask of each mode's rank and layer against the loader's chunks: four-way half the experts narrow, a
 * third on the three-way ranks 1-3, none (rotation 0, the rank's one width) on the three-way rank 0 */
static void narrow_masks(void)
{
	static const uint32_t modes[] = { DS41F_EXL3_TC_ROTATION_FOUR_WAY,
					  DS41F_EXL3_TC_ROTATION_THREE_WAY };
	for (uint32_t chunk = 0; chunk < RANKS; chunk++)
		expect(ds41f_exl3_tc_chunk_width(chunk) == chunk_width(chunk),
		       "the header's chunk width", 0, chunk, 0, 0);
	for (uint32_t index = 0; index < sizeof(modes) / sizeof(modes[0]);
	     index++) {
		const uint32_t mode = modes[index];
		for (uint32_t rank = 0; rank < RANKS; rank++)
			for (uint32_t layer = 0; layer < LAYERS; layer++) {
				const bool first =
					mode == DS41F_EXL3_TC_ROTATION_THREE_WAY &&
					rank == 0;
				const uint32_t rotation =
					ds41f_exl3_tc_rotation_of(mode, rank,
								  layer);
				uint64_t mask[MASK_WORDS];
				ds41f_exl3_tc_narrow_mask(rotation, EXPERTS,
							  mask, MASK_WORDS);
				uint32_t narrow = 0;
				for (uint32_t expert = 0; expert < EXPERTS;
				     expert++) {
					const bool set =
						((mask[expert /
						       DS41F_EXL3_TC_MASK_WORD_BITS] >>
						  (expert %
						   DS41F_EXL3_TC_MASK_WORD_BITS)) &
						 1u) != 0;
					const bool narrow_chunk =
						chunk_width(
							ds41f_exl3_tc_chunk_of(
								mode, rank,
								layer,
								expert)) ==
						NARROW;
					expect(set == (narrow_chunk && !first),
					       "an expert's mask bit is its chunk's narrowness",
					       mode, rank, layer, expert);
					narrow += set ? 1u : 0u;
				}
				expect(narrow ==
					       (mode == DS41F_EXL3_TC_ROTATION_FOUR_WAY ?
							EXPERTS /
								FOUR_WAY_WIDTHS :
						first ? 0u :
							EXPERTS /
								DS41F_EXL3_TC_THREE_WAY_RANKS),
				       "the narrow group's experts", mode, rank,
				       layer, EXPERTS);
				expect((rotation == 0) == first,
				       "no rotation on the three-way rank 0 alone",
				       mode, rank, layer, EXPERTS);
				const bool target = layer < DS41F_LAYERS;
				expect(ds41f_exl3_tc_layer_rotation(
					       mode, rank, RANKS, layer,
					       TARGET_BITS) ==
					       (target ? rotation : 0u),
				       "a target layer's rotation", mode, rank,
				       layer, EXPERTS);
				expect(ds41f_exl3_tc_layer_rotated(
					       mode, RANKS, layer,
					       TARGET_BITS) == target &&
					       !ds41f_exl3_tc_layer_rotated(
						       mode, RANKS, layer, 0) &&
					       !ds41f_exl3_tc_layer_rotated(
						       mode, TWO_RANKS, layer,
						       TARGET_BITS) &&
					       !ds41f_exl3_tc_layer_rotated(
						       0, RANKS, layer,
						       TARGET_BITS),
				       "a rotated layer: a target layer's EXL3 on four ranks",
				       mode, rank, layer, EXPERTS);
			}
	}
}

/* the loader's chunk: rotated layers, the layers the rotation leaves (with and without the draft's layers on every
 * rank), and no rotation (mode 0) */
static void loader_chunks(void)
{
	static const uint32_t modes[] = { 0u, DS41F_EXL3_TC_ROTATION_FOUR_WAY,
					  DS41F_EXL3_TC_ROTATION_THREE_WAY };
	for (uint32_t index = 0; index < sizeof(modes) / sizeof(modes[0]);
	     index++)
		for (uint32_t draft_layers = 0; draft_layers <= 1u;
		     draft_layers++)
			for (uint32_t rotated = 0; rotated <= 1u; rotated++)
				for (uint32_t layer = 0; layer < LAYERS;
				     layer++) {
					const uint32_t mode = modes[index];
					const bool alternation =
						mode == DS41F_EXL3_TC_ROTATION_FOUR_WAY &&
						draft_layers != 0 &&
						layer % CHUNK_PAIR != 0;
					uint32_t held = 0;
					for (uint32_t rank = 0; rank < RANKS;
					     rank++) {
						const uint32_t chunk =
							ds41f_exl3_tc_expert_chunk(
								mode,
								draft_layers !=
									0,
								rank, layer,
								rotated != 0,
								layer);
						const uint32_t expected =
							mode != 0 && rotated != 0 ?
								ds41f_exl3_tc_chunk_of(
									mode,
									rank,
									layer,
									layer) :
							alternation ?
								rank ^ 1u :
								rank;
						expect(chunk == expected,
						       "the loader's chunk",
						       mode, rank, layer,
						       layer);
						held |= 1u << chunk;
					}
					expect(held == (1u << RANKS) - 1u,
					       "a layer's chunks on four distinct ranks",
					       mode, RANKS, layer, layer);
				}
}

/* the three-way rotation by layer: one chunk a rank for a target layer's every expert, balanced over the layers */
static void layer_rotation(void)
{
	const uint32_t mode = DS41F_EXL3_TC_ROTATION_LAYERS;
	uint32_t narrow_layers[RANKS] = { 0 };
	for (uint32_t layer = 0; layer < LAYERS; layer++) {
		const bool target = layer < DS41F_LAYERS;
		uint32_t held = 0;
		for (uint32_t rank = 0; rank < RANKS; rank++) {
			expect(!ds41f_exl3_tc_layer_rotated(mode, RANKS, layer,
							    TARGET_BITS) &&
				       ds41f_exl3_tc_layer_rotation(
					       mode, rank, RANKS, layer,
					       TARGET_BITS) == 0,
			       "by layer: no record is rotated", mode, rank,
			       layer, 0);
			const uint32_t chunk = ds41f_exl3_tc_expert_chunk(
				mode, true, rank, layer, false, 0);
			for (uint32_t expert = 0; expert < EXPERTS; expert++)
				expect(ds41f_exl3_tc_expert_chunk(
					       mode, (expert & 1u) != 0, rank,
					       layer, false, expert) == chunk,
				       "by layer: every expert at one chunk",
				       mode, rank, layer, expert);
			expect((target && rank != 0) || chunk == rank,
			       "by layer: rank 0 and a draft layer keep theirs",
			       mode, rank, layer, 0);
			held |= 1u << chunk;
			narrow_layers[rank] +=
				target && chunk_width(chunk) == NARROW ? 1u :
									 0u;
		}
		expect(held == (1u << RANKS) - 1u,
		       "by layer: a layer's chunks on four distinct ranks",
		       mode, RANKS, layer, 0);
	}
	for (uint32_t rank = 1; rank < RANKS; rank++)
		expect(narrow_layers[rank] >=
				       DS41F_LAYERS /
					       DS41F_EXL3_TC_THREE_WAY_RANKS &&
			       narrow_layers[rank] <=
				       DS41F_LAYERS / DS41F_EXL3_TC_THREE_WAY_RANKS +
					       1u,
		       "by layer: ranks 1-3 narrow in a third of the layers",
		       mode, rank, DS41F_LAYERS, narrow_layers[rank]);
}

/* the four-way rotation by layer: chunk (rank + layer) % 4 for a layer's every expert, the ranks level */
static void layer_rotation_four_way(void)
{
	const uint32_t mode = DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY;
	uint32_t narrow_layers[RANKS] = { 0 };
	for (uint32_t layer = 0; layer < LAYERS; layer++) {
		const bool target = layer < DS41F_LAYERS;
		uint32_t held = 0, held_alone = 0;
		for (uint32_t rank = 0; rank < RANKS; rank++) {
			expect(!ds41f_exl3_tc_layer_rotated(mode, RANKS, layer,
							    TARGET_BITS) &&
				       ds41f_exl3_tc_layer_rotation(
					       mode, rank, RANKS, layer,
					       TARGET_BITS) == 0,
			       "four ways by layer: no record is rotated", mode,
			       rank, layer, 0);
			for (uint32_t expert = 0; expert < EXPERTS; expert++)
				expect(ds41f_exl3_tc_expert_chunk(
					       mode, true, rank, layer, false,
					       expert) ==
					       (rank + layer) % RANKS,
				       "four ways by layer: every expert at the layer's chunk",
				       mode, rank, layer, expert);
			const uint32_t alone = ds41f_exl3_tc_expert_chunk(
				mode, false, rank, layer, false, 0);
			expect(alone ==
				       (target ? (rank + layer) % RANKS : rank),
			       "four ways by layer: a draft on one rank keeps its own",
			       mode, rank, layer, 0);
			held |= 1u << (rank + layer) % RANKS;
			held_alone |= 1u << alone;
			narrow_layers[rank] +=
				target && chunk_width(alone) == NARROW ? 1u :
									 0u;
		}
		expect(held == (1u << RANKS) - 1u && held_alone == held,
		       "four ways by layer: a layer's chunks on four distinct ranks",
		       mode, RANKS, layer, 0);
	}
	for (uint32_t rank = 0; rank < RANKS; rank++)
		expect(narrow_layers[rank] == DS41F_LAYERS / FOUR_WAY_WIDTHS,
		       "four ways by layer: every rank narrow in half of the layers",
		       mode, rank, DS41F_LAYERS, narrow_layers[rank]);
}

int main(void)
{
	static const uint32_t modes[] = { DS41F_EXL3_TC_ROTATION_FOUR_WAY,
					  DS41F_EXL3_TC_ROTATION_THREE_WAY };
	for (uint32_t index = 0; index < sizeof(modes) / sizeof(modes[0]); index++) {
		const uint32_t mode = modes[index];
		for (uint32_t layer = 0; layer < LAYERS; layer++) {
			uint64_t columns[RANKS] = { 0 };
			for (uint32_t expert = 0; expert < EXPERTS; expert++) {
				uint32_t held = 0;
				for (uint32_t rank = 0; rank < RANKS; rank++) {
					const uint32_t chunk = ds41f_exl3_tc_chunk_of(
						mode, rank, layer, expert);
					const uint32_t rotation =
						ds41f_exl3_tc_rotation_of(mode, rank,
								    layer);
					/* a record without rotation is the rank's one width: its chunk's for every
					 * expert */
					const uint32_t intermediate =
						rotation != 0 ?
							DS41F_EXL3_TC_MIXED_WIDTH :
							chunk_width(chunk);
					expect(chunk < RANKS, "a chunk of four", mode, rank, layer, expert);
					expect(ds41f_exl3_tc_width(intermediate,
							     rotation,
							     expert) ==
						       chunk_width(chunk),
					       "the record's width is the loaded chunk's",
					       mode, rank, layer, expert);
					expect(rotation != 0 ||
						       ds41f_exl3_tc_chunk_of(
							       mode, rank,
							       layer,
							       0) == chunk,
					       "an unrotated rank holds one chunk",
					       mode, rank, layer, expert);
					held |= 1u << chunk;
					columns[rank] += chunk_width(chunk);
				}
				expect(held == (1u << RANKS) - 1u, "an expert's chunks on four distinct ranks", mode,
				       RANKS, layer, expert);
			}
			/* four-way: half the experts at each width on every rank; three-way: rank 0 all narrow, ranks
			 * 1-3 a third of the experts at each of chunks 1, 2 and 3 (640, 512, 640) */
			const uint64_t four_way =
				(uint64_t)EXPERTS / FOUR_WAY_WIDTHS *
				(NARROW + DS41F_EXL3_TC_MIXED_WIDTH);
			const uint64_t three_way =
				(uint64_t)EXPERTS / DS41F_EXL3_TC_THREE_WAY_RANKS *
				(NARROW +
				 THREE_WAY_MIXED_CHUNKS * DS41F_EXL3_TC_MIXED_WIDTH);
			for (uint32_t rank = 0; rank < RANKS; rank++) {
				const bool expected =
					mode == DS41F_EXL3_TC_ROTATION_FOUR_WAY ?
						columns[rank] == four_way :
					rank == 0 ? columns[rank] ==
							    (uint64_t)EXPERTS *
								    NARROW :
						    columns[rank] == three_way;
				expect(expected, "the rank's columns of the layer", mode, rank, layer, EXPERTS);
			}
		}
	}
	narrow_masks();
	loader_chunks();
	layer_rotation();
	layer_rotation_four_way();
	printf("exl3_rotation_test %s\n", failures == 0 ? "passed" : "failed");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
