/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_split_overlap_program_test: ds41f_tp_stage.h's split_overlap on an EXL3 TP4 plan of the BF16 recipe (head and
 * draft shards, TP draft layers, TC MoE, trunk and head MMA, owner sums) on the host memory backend. The wide and full
 * programs of 1,024 rows with split_overlap carry the two half views behind the slabs' and, on every card, three side
 * runs a split layer (each run's resume and join marks once); without it they carry no branch. The step driver takes
 * the thin, wide and full programs with split_overlap, with the owner sums and with the copy-engine sums, and with
 * its pipeline (mode 5: the attention in halves, a layer's last sums beside the next layer's first half, as a side
 * run in place of the copies' own runs on the main run; every side run resumed and joined once), and its 2,048-row
 * programs (halves of 1,024 rows, a wide launch each), and without TP draft layers (the window kernel then prepared
 * for chunk_core's window writes on every card). On the hybrid map (the 3.0 bpw A4NX delta pack's layout: 7 original
 * layers, 27 split layers of w1 and w3 at K2.5 and w2 at K3), with the joint down mode at 2,048 rows, every card's thin
 * program runs each original layer's routed experts by the original narrow kernels and each other layer's on the TC
 * MoE (a split layer's by the _dk3 operands), its wide and full programs (the wide one's walk: layers 0 to 20's
 * front) each original layer's halves by the ordered wide kernels and each split layer's prefill call by the _dk3 down
 * rows. Without split_overlap, on the owner rings and on the copy-engine rings, a wide program whose router refuses
 * its table (an entry moved off the alignment) is refused: the ring sums behind the router keep its refusal.
 * --tp_engram_split=1 puts a rank's own gate, one lossless ring and the add in place of each n-gram gate, none of them
 * while a side run is open.
 * --tp_index_key_shares=1 (every program's key_shares_check): each row of layers 2, 8 and 14 scanned once over the
 * card's own keys, its picks sent to every card before their merge writes its selection.
 * --index_span_kernels at 1M: the scans and selections of layers 2, 8 and 14 of the wide and full programs by the
 * span forms, on every card, in chunks of 2,048 rows and of 512, whose scans take 32 rows a launch; none in the thin.
 * Every thin, wide and full program made here holds the data flow of its attention (support/ds41f_attention_flow.h):
 * what a launch reads was written behind what it is made from, so in the same layer. */
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "models/deepseek_v41_flash/builder/ds41f_builder.h"
#include "engine/backend/copy_records.h"
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "engine/library/rings/exact_ring_records.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/runtime/step/step.h"
#include "support/step_model_numbers.h"
#include "engine/program/program_attach.h"
#include "support/host_memory_backend.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan_records.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_share_records.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/support/ds41f_attention_flow.h"
#include "models/deepseek_v41_flash/support/ds41f_span_names.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"

#define SPLIT_CARDS DS41F_TP4_RANKS
#define SPLIT_CARD_BYTES 4096u
#define SPLIT_TITLE_BYTES 128u
#define SPLIT_REPORTED_BYTES (1ull << 40u)
#define SPLIT_SESSIONS 8u
#define SPLIT_THIN_ROWS 6u
#define SPLIT_WIDE_ROWS 1024u
#define SPLIT_LADDER_1536_ROWS 1536u /* --prefill_ladder_1536's programs */
#define SPLIT_WIDEST_ROWS 2048u /* DS41F_TP_SPLIT_MOST_ROWS */
#define SPLIT_PROGRAMS 3u
#define SPLIT_FULL 2 /* the PROGRAM_FULL program's index in a program table */
#define SPLIT_MIB_SHIFT 20u
/* the most MiB a thin TP4_FITQ serve took for its step graphs on a card, 13-20 Dec 2026 (ds41f_tp_stage.h); at 1M */
#define SPLIT_GRAPH_MIB_512_ROWS 152u
#define SPLIT_GRAPH_MIB_1024_ROWS 340u
#define SPLIT_GRAPH_MIB_2048_ROWS_256K 804u
#define SPLIT_GRAPH_MIB_2048_ROWS 940u
#define SPLIT_GRAPH_MIB_SECOND_THIN 12u
#define SPLIT_GRAPH_SPARE_PART \
	8u /* ds41f_tp_thin_graph_bytes: at most this part above the most measured */
#define SPLIT_HALVES 2u /* a split slab's two halves, each a view */
#define SPAN_LAYERS 3u /* layers 2, 8 and 14: the pooled index sources */
#define SPAN_WRONG UINT32_MAX /* no count: a launch is not as it has to be */
#define SPLIT_TAIL_ROWS 128u /* --prefill_tail_rows: a full program of two 64-row tail chunks */
#define SPLIT_LONG_TAIL_ROWS 320u /* --prefill_tail_rows=320: and one of five, unsplit */
#define SPLIT_WIDEST_TAIL_ROWS 448u /* --prefill_tail_rows=448: and one of seven, unsplit */
#define SPLIT_THIN_TAIL_ROWS 40u /* --prefill_thin_tail: a full program of 40 rows in a thin step's forms */
#define SPLIT_THIN_TAIL_LEAST 16u
#define SPLIT_WAIT_NS 1000000000ull
#define SPLIT_RUNS_A_LAYER 3u
#define SPLIT_MARKS (LAUNCH_SIDE_MORE + 1u) /* a count for each branch */
#define SPLIT_SKINNY_BF16 4u /* --dense_skinny_bf16=4 */

static uint32_t failures;
static struct device_card
	*cards[SPLIT_CARDS]; /* the host cards, opened once for every model */
static bool draft_layers = true; /* false: the draft on the result card alone (its window kernel there alone) */
static uint32_t rotation; /* --exl3_expert_rotation of the next programs_prepare */
static bool track_c_knobs; /* --tp_gather_balance=1 and --tp_pool_chunk=1 for the next programs_prepare */
static bool balance_alone; /* with track_c_knobs: --tp_gather_balance=1 alone */
static bool balance_wide; /* with track_c_knobs and balance_alone: --tp_gather_balance=2 (the wide programs') */
static uint32_t full_split; /* --tp_full_split_overlap of the next programs_prepare */
static uint32_t tail_rows; /* --prefill_tail_rows of the next programs_prepare */
static bool tail_overlay; /* --prefill_tail_overlay=1 for the next programs_prepare */
static bool
	compact_scratch; /* --tp_compact_scratch=1 for the next programs_prepare */
static bool
	exchange_ahead; /* --tp_exchange_priority=1 for the next programs_prepare */
static bool index_share; /* --tp_index_share=1 for the next programs_prepare */
static bool engram_split; /* --tp_engram_split=1 for the next programs_prepare */
static bool
	embedding_in_host; /* --tp_embedding_in_host=1 for the next programs_prepare */
static bool
	index_key_shares; /* --tp_index_key_shares=1 for the next programs_prepare */
static bool tail_sets; /* --prefill_tail_sets=1 for the next programs_prepare */
static bool thin_tail; /* --prefill_thin_tail=1 for the next programs_prepare */
static uint32_t chunk_rows; /* 0, or the full program's rows below the model's wide_rows */
static bool pool_chunk_alone; /* --tp_pool_chunk=1 without gather_balance for the next programs_prepare */
static bool pool_gather; /* --tp_pool_gather=1 for the next programs_prepare */
static uint32_t cone_behind; /* --prefill_dead_halves=1's full_cone_behind for the next programs_prepare */
static bool router_first_whole; /* --tp_router_first_whole=1 for the next programs_prepare */
static bool rows_trimmed; /* --prefill_dead_halves=2 for the next programs_prepare */
static bool queries_piece; /* --tp_queries_piece=1 for the next programs_prepare */
static bool index_span; /* --tp_index_span=1 for the next programs_prepare */
static uint32_t
	span_rows; /* a span's scan launch in the last programs_prepare's stages (0: they differ) */
static uint32_t context_tokens =
	DS41F_CONTEXT_WITHOUT_CANDIDATES; /* of the next programs_prepare */
static bool balance_weighted; /* --tp_gather_balance=3 for the next programs_prepare */
static uint32_t skinny_bf16; /* --dense_skinny_bf16 for the next programs_prepare */
static bool core_compact_halves; /* --tp_core_compact_halves=1 for the next programs_prepare */
static bool
	hybrid; /* the hybrid map (DS41F_TEST_MODEL_V41_CHANGE_HYBRID) for the next programs_prepare */
static bool
	router_moved; /* the next programs_prepare: its wide program alone, a router entry moved */
static bool
	thin_only; /* the next programs_prepare: its thin program alone (a thin-capacity model) */
/* router_moved's entry: expert 0's up matrix in layer 2's table on card 0 (a layer of the wide walk's routed experts),
 * eight bytes off the alignment: a place no form of an entry names (engine/formats/weights/expert_scale_form.h) */
#define MOVED_ROUTER_LAYER 2u
#define MOVED_ROUTER_BYTES 8u
/* the hybrid map's original layers and split layers (ds41f_test_pack.c), and those a wide program's walk takes (layers
 * 0 to 19 and layer 20's front: 9 original; 0-8 and 10-19 split) */
#define HYBRID_ORIGINAL_LAYERS 7u
#define HYBRID_SPLIT_LAYERS 27u
#define HYBRID_WIDE_ORIGINAL_LAYERS 1u
#define HYBRID_WIDE_SPLIT_LAYERS 19u
/* --tp_core_compact_halves=1: a split layer's two halves' tp2_join copies of the core values into wo_a's rows less */
#define CORE_COMPACT_LAYER_LAUNCHES 2u
/* --tp_queries_piece=1: a 1,024-row half's span queries less its piece's, and wq_b's heads copy into the full rows */
#define QUERIES_PIECE_HALF_LAUNCHES \
	(SPLIT_WIDEST_ROWS / 2u / DS41F_SPAN_ROWS)
/* --tp_router_first_whole=1: a split layer's first half's router gather (copies to three peers, READY, DONE) less */
#define FIRST_WHOLE_LAUNCHES (SPLIT_CARDS - 1u + POOL_GATHER_BARRIERS)
#define DEAD_HALVES_MARGIN 127u /* --prefill_dead_halves=1 at --prefill_margin's default */
/* --tp_pool_gather=1: a pooled source layer's half (layers 2, 8, 14; each half's) adds two ranges' copies to three
 * peers, READY and DONE */
#define POOL_GATHER_POOLED_LAYERS 3u
#define POOL_GATHER_HALVES 2u
#define POOL_GATHER_RANGES 2u   /* wkv's products and wgate's scores */
#define POOL_GATHER_BARRIERS 2u /* READY and DONE */
#define POOL_GATHER_HALF_LAUNCHES (POOL_GATHER_RANGES * (SPLIT_CARDS - 1u) + POOL_GATHER_BARRIERS)

#define SHARED_INDEX_CONTEXT 262144u
#define SHARED_INDEX_GATHERS 5u
/* index_share on a thin-capacity stage (row capacity 8, a channel a layer): 128K shares layer 20 alone (its
 * selections and candidates), 1M every shared layer; a stage of fewer rows than the gather writes shares none */
#define THIN_SHARE_CASES 3u
#define THIN_SHARE_128K 131072u
#define THIN_SHARE_1M 1048576u
#define THIN_SHARE_128K_GATHERS 2u

static void expect(bool condition, const char *what)
{
	if (!condition) {
		printf("split_overlap_program_test: %s\n", what);
		failures++;
	}
}

/* Each card's branch marks of a program: side launches, resumes, joins, more side runs. */
static void branches(const struct execution_program *program,
		     uint32_t marks[SPLIT_CARDS][SPLIT_MARKS])
{
	memset(marks, 0, sizeof(uint32_t) * SPLIT_CARDS * SPLIT_MARKS);
	for (uint32_t card = 0; card < program->card_count && card < SPLIT_CARDS; card++)
		for (uint32_t index = 0; index < program->cards[card].launch_count; index++)
			marks[card][program->cards[card].launches[index].branch]++;
}

/* The launches of card's part of program whose kernel's function name starts with prefix */
static uint32_t named_launches(const struct execution_program *program,
			       uint32_t card, const char *prefix)
{
	uint32_t count = 0;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		struct test_host_memory_backend_kernel kernel;
		count += test_host_memory_backend_kernel_of(
				 card,
				 program->cards[card].launches[index].kernel,
				 &kernel) &&
					 strncmp(kernel.function_name, prefix,
						 strlen(prefix)) == 0 ?
				 1u :
				 0u;
	}
	return count;
}

/* Every rank's n-gram gate on the card's main run with no side run open: its ring and the add right behind it */
static bool engram_rings_apart(const struct execution_program *program,
			       uint32_t card)
{
	static const char *const names[] = { "engram_own_gate_entry",
					     "exact_ring", "engram_add_entry" };
	const struct kernel_launch *const launches =
		program->cards[card].launches;
	const uint32_t count = sizeof(names) / sizeof(names[0]);
	uint32_t next = 0; /* of names; 0: outside a gate's three */
	bool open = false, apart = true;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		const uint32_t branch = launches[index].branch;
		struct test_host_memory_backend_kernel kernel = { 0 };
		(void)test_host_memory_backend_kernel_of(
			card, launches[index].kernel, &kernel);
		open = branch == LAUNCH_SIDE || branch == LAUNCH_SIDE_MORE ||
		       (open && branch != LAUNCH_JOIN);
		if (next == 0 && strcmp(kernel.function_name, names[0]) != 0)
			continue;
		apart = apart && !open &&
			strncmp(kernel.function_name, names[next],
				strlen(names[next])) == 0;
		next = (next + 1u) % count;
	}
	return apart && next == 0;
}

/* The program's embedding launches on card (a step's and the draft's), all of form and of one place; else 0. */
static uint32_t embeddings_of(const struct execution_program *program,
			      uint32_t card, enum ds41f_embedding_form form)
{
	uint32_t count = 0;
	uint64_t place = 0;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		const struct kernel_launch *const launch =
			&program->cards[card].launches[index];
		struct test_host_memory_backend_kernel kernel = { 0 };
		struct ds41f_hyper_embed_arguments embed = { 0 };
		(void)test_host_memory_backend_kernel_of(card, launch->kernel,
							 &kernel);
		if (strcmp(kernel.function_name, DS41F_KERNEL_HYPER_EMBED) != 0)
			continue;
		memcpy(&embed, launch->argument, sizeof(embed));
		if (embed.embedding_form != (uint32_t)form ||
		    (count != 0 && embed.embedding_offset != place))
			return 0;
		place = embed.embedding_offset;
		count++;
	}
	return count;
}

static uint32_t
	context_norms; /* main_norm's launches in the programs made here */
/* The draft context, whose arrays lie in the attention core's scratch: main_norm's launches of its pieces with no side
 * run open and no launch of a core between them. */
static bool draft_context_apart(const struct execution_program *program,
				uint32_t card)
{
	bool open = false, apart = true, core_behind = false;
	const uint32_t earlier = context_norms;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		const struct kernel_launch *const launch =
			&program->cards[card].launches[index];
		struct test_host_memory_backend_kernel kernel = { 0 };
		struct ds41f_hyper_draft_inputs_arguments inputs = { 0 };
		(void)test_host_memory_backend_kernel_of(card, launch->kernel,
							 &kernel);
		open = launch->branch == LAUNCH_SIDE ||
		       launch->branch == LAUNCH_SIDE_MORE ||
		       (open && launch->branch != LAUNCH_JOIN);
		if (strcmp(kernel.function_name,
			   DS41F_KERNEL_HYPER_DRAFT_INPUTS) == 0)
			memcpy(&inputs, launch->argument, sizeof(inputs));
		core_behind = core_behind ||
			      (context_norms != earlier &&
			       strncmp(kernel.function_name, "attention_core_",
				       strlen("attention_core_")) == 0);
		if (inputs.mode != DS41F_HYPER_ROW_NORM)
			continue;
		context_norms++;
		apart = apart && !open && !core_behind;
	}
	return apart;
}

/* A program's picks of its key shares' rows, and what the walk of a card's launches found */
enum picks_state { PICKS_NONE, PICKS_WRITTEN, PICKS_SENT };
struct key_shares_walk {
	const struct ds41f_tp2_stage_plan *stage;
	const struct ds41f_card *card;
	const struct ds41f_tp2_program_description *build;
	enum picks_state rows[SPLIT_WIDEST_ROWS];
	uint32_t copies[SPLIT_WIDEST_ROWS]; /* to the peers, since the picks */
	uint32_t scanned[DS41F_WALK_LAYERS], merged[DS41F_WALK_LAYERS];
	uint64_t merges, rings, sends; /* launches */
	bool apart; /* no ring of picks beside a side run */
	bool ordered; /* written, sent, merged, in this order */
};

/* The layer whose arrays, one a layer at offsets, hold offset; DS41F_WALK_LAYERS: none */
static uint32_t layer_of(const uint64_t *offsets, uint64_t bytes,
			 uint64_t offset)
{
	uint32_t layer = 0;
	while (layer < DS41F_WALK_LAYERS &&
	       (offsets[layer] == PROGRAM_NOWHERE || offset < offsets[layer] ||
		offset - offsets[layer] >= bytes))
		layer++;
	return layer;
}

/* The picks' row at offset of share's, shares stride apart; SPLIT_WIDEST_ROWS: none */
static uint32_t picks_row(const struct key_shares_walk *walk, uint64_t offset,
			  uint32_t share, uint64_t stride)
{
	const uint64_t first =
		walk->stage->key_picks.byte_offset + share * stride;
	const uint64_t row =
		offset < first ? SPLIT_WIDEST_ROWS :
				 (offset - first) / DS41F_INDEX_PICKS_ROW_BYTES;
	return row < SPLIT_WIDEST_ROWS &&
			       offset - first ==
				       row * DS41F_INDEX_PICKS_ROW_BYTES ?
		       (uint32_t)row :
		       SPLIT_WIDEST_ROWS;
}

/* rows picks from first on go from the state before to after; a merge's or a copy's ends in one of all of them */
static void picks_move(struct key_shares_walk *walk, uint32_t first,
		       uint32_t rows, enum picks_state before,
		       enum picks_state after)
{
	walk->ordered = walk->ordered && rows != 0 &&
			first < SPLIT_WIDEST_ROWS &&
			rows <= SPLIT_WIDEST_ROWS - first;
	for (uint32_t row = first; row < first + rows && walk->ordered; row++) {
		walk->ordered = walk->rows[row] == before;
		walk->rows[row] = after;
		walk->copies[row] = 0;
	}
}

/* A copy to a peer: of the picks, whole rows to the same rows of the same share there */
static void picks_copy(struct key_shares_walk *walk,
		       const struct exchange_copy_arguments *copy)
{
	const struct linear_range picks = walk->stage->key_picks;
	const uint32_t rank = walk->stage->description.rank;
	const uint64_t stride = ds41f_key_picks_stride(
		walk->build->canonical->limits.row_capacity);
	if (picks.byte_count == 0 || copy->source.offset < picks.byte_offset ||
	    copy->source.offset - picks.byte_offset >= picks.byte_count)
		return;
	const uint32_t first =
		picks_row(walk, copy->source.offset, rank, stride);
	const uint32_t rows =
		(uint32_t)(copy->byte_count / DS41F_INDEX_PICKS_ROW_BYTES);
	uint32_t places = 0; /* the cards whose own picks lie there */
	for (uint32_t card = 0; card < SPLIT_CARDS; card++)
		places +=
			card != rank && copy->destination.offset -
							walk->build
								->stages[card]
								->key_picks
								.byte_offset ==
						copy->source.offset -
							picks.byte_offset ?
				1u :
				0u;
	walk->sends++;
	walk->ordered = walk->ordered && places != 0 &&
			first < SPLIT_WIDEST_ROWS &&
			rows <= SPLIT_WIDEST_ROWS - first &&
			copy->byte_count ==
				(uint64_t)rows * DS41F_INDEX_PICKS_ROW_BYTES;
	for (uint32_t row = first; row < first + rows && walk->ordered; row++) {
		walk->ordered = walk->rows[row] == PICKS_WRITTEN;
		walk->copies[row]++;
		if (walk->copies[row] == SPLIT_CARDS - 1u)
			walk->rows[row] = PICKS_SENT;
	}
}

static void picks_launch(struct key_shares_walk *walk, const char *function,
			 const struct kernel_launch *launch, bool side_open)
{
	const uint32_t rank = walk->stage->description.rank;
	const uint64_t eight = ds41f_key_picks_stride(LINEAR_MAXIMUM_ROWS);
	if (strcmp(function, DS41F_KERNEL_INDEX_SCAN) == 0) {
		struct ds41f_index_scan_arguments_record scan;
		memcpy(&scan, launch->argument, sizeof(scan));
		const uint32_t layer = layer_of(walk->card->key_tiles_offset,
						1u, scan.keys_offset);
		walk->ordered = walk->ordered && layer < DS41F_WALK_LAYERS &&
				scan.key_share ==
					ds41f_key_share_of(walk->card, layer);
		if (scan.key_share != 0 && walk->ordered)
			walk->scanned[layer] += scan.row_count;
	} else if (strcmp(function, DS41F_KERNEL_INDEX_PICKS) == 0) {
		struct ds41f_index_picks_arguments own;
		memcpy(&own, launch->argument, sizeof(own));
		const uint64_t whole = ds41f_key_picks_stride(
			walk->build->canonical->limits.row_capacity);
		const uint32_t row =
			picks_row(walk, own.picks_offset, rank, whole);
		walk->ordered = walk->ordered && own.key_share == rank + 1u;
		picks_move(walk,
			   row < SPLIT_WIDEST_ROWS ?
				   row :
				   picks_row(walk, own.picks_offset, rank,
					     eight),
			   launch->grid[0], PICKS_NONE, PICKS_WRITTEN);
	} else if (strcmp(function, DS41F_KERNEL_INDEX_RING) == 0) {
		struct ds41f_index_ring_arguments arguments;
		memcpy(&arguments, launch->argument, sizeof(arguments));
		const struct exact_ring_arguments ring = arguments.ring;
		const uint32_t rows = launch->grid[0] / DS41F_INDEX_RING_PARTS;
		walk->ordered =
			walk->ordered &&
			ring.bank_offset ==
				walk->stage->key_picks_bank.byte_offset &&
			arguments.picks.key_share == rank + 1u &&
			arguments.picks.picks_offset ==
				ring.input_offset + rank * eight &&
			rows > 0 && rows <= LINEAR_MAXIMUM_ROWS &&
			rows * DS41F_INDEX_RING_PARTS == launch->grid[0];
		picks_move(walk, 0, rows, PICKS_NONE, PICKS_WRITTEN);
		walk->rings++;
		walk->apart = walk->apart && !side_open;
		walk->ordered = walk->ordered &&
				ring.input_offset ==
					walk->stage->key_picks.byte_offset &&
				ring.output_offset == ring.input_offset &&
				(uint64_t)ring.packs_per_owner *
						EXACT_RING_PACK_BYTES ==
					eight;
		for (uint32_t row = 0; row < LINEAR_MAXIMUM_ROWS; row++)
			if (walk->rows[row] == PICKS_WRITTEN)
				picks_move(walk, row, 1u, PICKS_WRITTEN,
					   PICKS_SENT);
	} else if (strcmp(function, DS41F_KERNEL_INDEX_MERGE) == 0) {
		struct ds41f_index_merge_arguments merge;
		memcpy(&merge, launch->argument, sizeof(merge));
		const uint32_t layer = layer_of(
			walk->card->selection_offset,
			(uint64_t)walk->build->canonical->limits.row_capacity *
				DS41F_SELECTION_ROW_BYTES,
			merge.selection_offset);
		walk->merges++;
		walk->ordered = walk->ordered && layer < DS41F_WALK_LAYERS;
		if (walk->ordered)
			walk->merged[layer] += launch->grid[0];
		picks_move(walk,
			   picks_row(walk, merge.picks_offset, 0u,
				     merge.share_stride),
			   launch->grid[0], PICKS_SENT, PICKS_NONE);
	}
}

/* --index_span_kernels on a card: the program without it but that each launch ds41f_test_takes_span_form names is by
 * its span form. How many scans are; SPAN_WRONG: another launch differs. */
static uint32_t span_scans(const struct program_card_record *usual,
			   const struct program_card_record *spans,
			   uint32_t card)
{
	uint32_t scans = 0;
	bool is_exact = usual->launch_count == spans->launch_count;
	for (uint32_t index = 0; index < usual->launch_count && is_exact;
	     index++) {
		struct test_host_memory_backend_kernel own, taken;
		static struct kernel_launch expected; /* not of the frame */
		expected = usual->launches[index];
		const struct kernel_launch *const launch =
			&spans->launches[index];
		if (test_host_memory_backend_kernel_of(card, expected.kernel,
						       &own) &&
		    ds41f_test_takes_span_form(own.function_name, &expected)) {
			is_exact = test_host_memory_backend_kernel_of(
					   card, launch->kernel, &taken) &&
				   strcmp(taken.function_name,
					  own.function_name) != 0 &&
				   strcmp(ds41f_test_usual_name(
						  taken.function_name),
					  own.function_name) == 0;
			expected.kernel = launch->kernel;
			scans += strcmp(own.function_name,
					DS41F_KERNEL_INDEX_SCAN) == 0 ?
					 1u :
					 0u;
		}
		is_exact = is_exact &&
			   memcmp(&expected, launch, sizeof(expected)) == 0;
	}
	return is_exact ? scans : SPAN_WRONG;
}

static uint64_t picks_merges, picks_rings,
	picks_sends; /* of the programs made here */
/* --tp_index_key_shares: every scan is of the keys its card holds, and a layer whose keys the cards share takes each
 * row's selection from every card's picks, written and sent before; its ring runs beside no other exchange. */
static void key_shares_check(const struct execution_program *program,
			     const struct ds41f_tp2_program_description *build)
{
	const uint32_t rows = program->row_count;
	for (uint32_t card = 0; card < program->card_count; card++) {
		struct key_shares_walk walk = {
			.stage = build->stages[card],
			.card = &build->views[card]->cards[card],
			.build = build,
			.apart = true,
			.ordered = true
		};
		bool open = false;
		for (uint32_t index = 0;
		     index < program->cards[card].launch_count; index++) {
			const struct kernel_launch *const launch =
				&program->cards[card].launches[index];
			open = launch->branch == LAUNCH_SIDE ||
			       launch->branch == LAUNCH_SIDE_MORE ||
			       (open && launch->branch != LAUNCH_JOIN);
			struct test_host_memory_backend_kernel kernel = { 0 };
			if (launch->kernel == BACKEND_COPY) {
				struct exchange_copy_arguments copy;
				memcpy(&copy, launch->argument, sizeof(copy));
				picks_copy(&walk, &copy);
			} else if (test_host_memory_backend_kernel_of(
					   card, launch->kernel, &kernel)) {
				picks_launch(&walk,
					     ds41f_test_usual_name(
						     kernel.function_name),
					     launch, open);
			}
		}
		bool whole = true;
		for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
			const bool shared =
				ds41f_key_share_of(walk.card, layer) != 0;
			whole = whole &&
				walk.merged[layer] == walk.scanned[layer] &&
				(shared ?
					 walk.merged[layer] >= rows &&
						 walk.merged[layer] <
							 rows + LINEAR_MAXIMUM_ROWS :
					 walk.merged[layer] == 0);
		}
		expect(walk.ordered,
		       "index_key_shares: picks written, sent to every card, then merged");
		expect(walk.apart,
		       "index_key_shares: no ring of picks beside a side run");
		expect(whole,
		       "index_key_shares: each row of the layers of shared keys scanned and merged once");
		picks_merges += walk.merges;
		picks_rings += walk.rings;
		picks_sends += walk.sends;
	}
}

static struct ds41f_attention_flow_totals flow; /* of every program made here */

/* A program's attention holds on every card as made, and does not in the altered copies. */
static void flow_check(const struct execution_program *program,
		       const struct ds41f_tp2_program_description *build)
{
	char title[SPLIT_TITLE_BYTES];
	(void)snprintf(title, sizeof(title),
		       "split_overlap_program_test: kind %u, %" PRIu32 " rows",
		       (unsigned int)program->kind, program->row_count);
	expect(ds41f_attention_flow_failures(program, build->views,
					     build->stages, title, &flow) == 0,
	       "a program's attention reads what its own layer wrote");
	for (uint32_t card = 0; card < program->card_count; card++)
		expect(draft_context_apart(program, card),
		       "the draft context has the core's scratch to itself");
}

/* Every array held was read by some program (compact rows stand for the full ones in most, and a balance may leave a
 * card no scan), so no kernel of the check's table has lost its name. */
static void flow_reads_check(void)
{
	uint64_t reads = 0;
	for (uint32_t held = 0; held < DS41F_ATTENTION_FLOW_ARRAYS; held++) {
		expect(flow.reads[held] != 0,
		       "each array of the data flow is read by some program");
		reads += flow.reads[held];
	}
	expect(context_norms != 0, "some program holds the draft context");
	printf("data flow of the programs: %" PRIu64 " reads; %" PRIu64
	       " wrong in the altered copies\n",
	       reads, flow.altered);
}

static bool programs_prepare(uint32_t split, uint32_t exchange, bool chunk_core,
			     uint32_t wide_rows,
			     struct execution_program *programs[SPLIT_PROGRAMS])
{
	struct pack_record *pack = NULL;
	const struct ds41f_test_model_v41_change change = {
		.kind = hybrid ? DS41F_TEST_MODEL_V41_CHANGE_HYBRID :
				 DS41F_TEST_MODEL_V41_CHANGE_EXL3
	};
	if (ds41f_test_model_v41_draft_pack_open(change, &pack) != STATUS_OK) {
		printf("split_overlap_program_test: the fixture did not open\n");
		return false;
	}
	struct ds41f_tp2_model_description description = {
		.limits = { context_tokens,
			    wide_rows,
			    SPLIT_SESSIONS,
			    STATE_WIDTH_16,
			    LINEAR_PROFILE_PRECISION,
			    LINEAR_ORDER_FIXED,
			    CMP_ORDER_REFERENCE,
			    DS41F_DRAFT_BLOCK,
			    { { 0, 0 } } },
		.tensor_layout = DS41F_TP_LAYOUT_QUAD_ALL,
		.wire_format = ORDERED_PUSH_BF16,
		.head_shards = true,
		.draft_shards = true,
		.draft_layers = draft_layers,
		.exl3_fast_products = true,
		.exl3_wide_entry = true,
		.replicated_embedding = true,
		.exl3_tc_moe = true,
		.trunk_mma = true,
		.head_mma = true,
		.ordered_wide = true,
		.wide_exchange = exchange,
		.split_overlap = split,
		.full_split_overlap = full_split,
		.tail_rows = tail_rows,
		.tail_overlay = tail_overlay,
		.compact_scratch = compact_scratch,
		.exchange_priority = exchange_ahead ? 1u : 0u,
		.index_share = index_share,
		.engram_split = engram_split,
		.embedding_in_host = embedding_in_host,
		.index_key_shares = index_key_shares,
		.tail_sets = tail_sets,
		.thin_tail = thin_tail,
		.chunk_core = chunk_core,
		.exl3_expert_rotation = rotation,
		.gather_balance = balance_weighted ?
					  DS41F_GATHER_BALANCE_WEIGHTED :
				  !track_c_knobs ? 0u :
				  balance_wide	 ? DS41F_GATHER_BALANCE_WIDE :
						   DS41F_GATHER_BALANCE_ALL,
		.pool_chunk = (track_c_knobs && !balance_alone) ||
			      pool_chunk_alone,
		.pool_gather = pool_gather,
		.full_cone_behind = cone_behind,
		.router_first_whole = router_first_whole,
		.dead_rows_trimmed = rows_trimmed,
		.queries_piece = queries_piece,
		.index_span = index_span,
		.dense_skinny_bf16 = skinny_bf16,
		.core_compact_halves = core_compact_halves
	};
	static struct card_description_record reported[SPLIT_CARDS];
	static bool opened;
	for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
		reported[card].arithmetic_class = ARITHMETIC_CLASS_SM_80;
		reported[card].memory_total_bytes = reported[card].memory_free_bytes = SPLIT_REPORTED_BYTES;
		description.cards[card] = reported[card];
	}
	if (!opened) { /* the host cards once, for both models */
		test_host_memory_backend_reset(SPLIT_CARDS, SPLIT_CARD_BYTES);
		for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
			test_host_memory_backend_set_arithmetic_class(
				card, ARITHMETIC_CLASS_SM_80);
			if (test_host_memory_backend.card_open(
				    card, SPLIT_CARD_BYTES, &cards[card]) !=
			    STATUS_OK) {
				printf("split_overlap_program_test: card %" PRIu32 " did not open\n", card);
				pack_close(pack);
				return false;
			}
		}
		opened = true;
	}
	struct ds41f_tp2_model *model = NULL;
	struct ds41f_tp2_program_description build = { 0 };
	const result_status created =
		ds41f_tp2_model_create(pack, &description, &model);
	const result_status described =
		created != STATUS_OK ?
			created :
			ds41f_tp2_model_program_description(model, &build);
	if (described != STATUS_OK) {
		printf("split_overlap_program_test: the model (split %" PRIu32
		       "): %s / %s\n",
		       split, status_text(created), status_text(described));
		ds41f_tp2_model_destroy(model);
		pack_close(pack);
		return false;
	}
	span_rows = build.stages[0]->index_rows;
	for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
		const struct ds41f_tp2_stage_plan *const stage =
			build.stages[card];
		const uint64_t *const arrays =
			stage->model->cards[card].array_offset;
		span_rows = stage->index_rows == span_rows ? span_rows : 0u;
		expect(stage->index_rows == 0 ||
			       (stage->index_scores.byte_offset ==
					arrays[DS41F_ARRAY_ATTENTION_SCORES] &&
				stage->index_scores.byte_offset +
						stage->index_scores.byte_count <=
					arrays[DS41F_ARRAY_GROUPS]),
		       "index_span: a span's scores inside the attention core's scratch");
	}
	if (router_moved) {
		const struct ds41f_card *const card =
			&build.canonical->cards[0];
		unsigned char *const entry =
			card->image +
			(card->expert_table_offset[MOVED_ROUTER_LAYER] -
			 card->state_offset - card->slots_byte_count) +
			(size_t)DS41F_TENSOR_UP * sizeof(uint64_t);
		uint64_t kept = 0;
		(void)memcpy(&kept, entry, sizeof(kept));
		const uint64_t moved = kept + MOVED_ROUTER_BYTES;
		(void)memcpy(entry, &moved, sizeof(moved));
		struct execution_program *refused = NULL;
		struct step_companion_program companions = { 0 };
		const result_status prepared = ds41f_tp_program_prepare(
			&build, &test_host_memory_backend, cards, reported,
			PROGRAM_WIDE, wide_rows, &refused, &companions);
		(void)memcpy(entry, &kept, sizeof(kept));
		expect(prepared != STATUS_OK,
		       "a wide program whose router refuses its table is refused on a ring exchange");
		free(prepared == STATUS_OK ? refused : NULL);
		ds41f_tp2_model_destroy(model);
		pack_close(pack);
		return true;
	}
	const enum program_kind kinds[SPLIT_PROGRAMS] = { PROGRAM_THIN,
							  PROGRAM_WIDE,
							  PROGRAM_FULL };
	const uint32_t rows[SPLIT_PROGRAMS] = { SPLIT_THIN_ROWS, wide_rows, chunk_rows != 0 ? chunk_rows : wide_rows };
	for (uint32_t index = 0; index < (thin_only ? 1u : SPLIT_PROGRAMS);
	     index++) {
		struct step_companion_program companions = { 0 };
		const result_status prepared = ds41f_tp_program_prepare(
			&build, &test_host_memory_backend, cards, reported,
			kinds[index], rows[index], &programs[index],
			&companions);
		if (prepared != STATUS_OK) {
			printf("split_overlap_program_test: program %" PRIu32
			       " (split %" PRIu32 "): %s\n",
			       index, split, status_text(prepared));
			/* a machine without the kernels' builds: what this call holds is freed before the refusal */
			for (uint32_t earlier = 0; earlier < index; earlier++) {
				free(programs[earlier]);
				programs[earlier] = NULL;
			}
			ds41f_tp2_model_destroy(model);
			pack_close(pack);
			return false;
		}
		for (uint32_t card = 0; card < programs[index]->card_count; card++) {
			const uint32_t none = 0; /* no engram tables on the host backend */
			memcpy((void *)(uintptr_t)&programs[index]->cards[card].engram_tables, &none, sizeof(none));
		}
		flow_check(programs[index], &build);
		key_shares_check(programs[index], &build);
	}
	if (split != 0) {
		struct step_driver *driver = NULL;
		const result_status taken = step_driver_create(
			&test_host_memory_backend, cards,
			(const struct execution_program *const *)programs,
			SPLIT_PROGRAMS, NULL, &test_step_model_numbers,
			SPLIT_WAIT_NS, &driver);
		expect(taken == STATUS_OK,
		       "the step driver takes the thin, wide and full programs with halves");
		step_driver_destroy(driver);
	}
	ds41f_tp2_model_destroy(model);
	pack_close(pack);
	return true;
}

/* The programs at 1M with chunks of wide_rows rows, without --index_span_kernels and with it: on every card the
 * chunks' scans of layers 2, 8 and 14 and their selections by the span forms, the thin program the same. */
static void span_kernels_check(uint32_t exchange, uint32_t wide_rows)
{
	struct execution_program *made[SPLIT_HALVES][SPLIT_PROGRAMS] = { 0 };
	const uint32_t was_kernels = ds41f_index_span_kernels;
	bool is_ready = true;
	index_span = pool_chunk_alone = true;
	context_tokens = DS41F_CONTEXT_MOST;
	for (uint32_t with = 0; with < SPLIT_HALVES; with++) {
		ds41f_index_span_kernels = with;
		is_ready = programs_prepare(DS41F_SPLIT_JOINT, exchange, true,
					    wide_rows, made[with]) &&
			   is_ready;
	}
	ds41f_index_span_kernels = was_kernels;
	context_tokens = DS41F_CONTEXT_WITHOUT_CANDIDATES;
	index_span = pool_chunk_alone = false;
	expect(is_ready, "index_span_kernels: the programs at 1M prepare");
	for (uint32_t index = 0; index < SPLIT_PROGRAMS && is_ready; index++)
		for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
			const uint32_t scans =
				span_scans(&made[0][index]->cards[card],
					   &made[1][index]->cards[card], card);
			printf("program %" PRIu32 " card %" PRIu32
			       " chunks of %" PRIu32 ": %" PRIu32
			       " scans by the span form\n",
			       index, card, wide_rows, scans);
			expect(scans != SPAN_WRONG &&
				       (scans != 0) == (index != 0) &&
				       scans % SPAN_LAYERS == 0,
			       "index_span_kernels: a chunk's spans of layers 2, 8 and 14 alone");
		}
	for (uint32_t index = 0; index < SPLIT_PROGRAMS; index++) {
		free(made[0][index]);
		free(made[1][index]);
	}
}

/* The launches at priority 1 are card's exchange kernels (tp_exchange_*), all of them and no other */
static bool exchanges_ahead(const struct execution_program *program,
			    uint32_t card)
{
	bool apart = true;
	for (uint32_t index = 0; index < program->cards[card].launch_count;
	     index++) {
		const struct kernel_launch *const launch =
			&program->cards[card].launches[index];
		struct test_host_memory_backend_kernel kernel;
		const bool exchange =
			test_host_memory_backend_kernel_of(card, launch->kernel,
							   &kernel) &&
			strncmp(kernel.function_name, "tp_exchange_",
				strlen("tp_exchange_")) == 0;
		apart = apart && launch->priority == (exchange ? 1u : 0u);
	}
	return apart;
}

/* The card's launches of two programs: as many, each the same kernel, grid, block, record bytes and branch. */
static bool same_launches(const struct execution_program *first,
			  const struct execution_program *second, uint32_t card)
{
	const uint32_t count = first->cards[card].launch_count;
	bool same = count == second->cards[card].launch_count;
	for (uint32_t launch = 0; launch < count && same; launch++) {
		const struct kernel_launch *const
			one = &first->cards[card].launches[launch],
			*const other = &second->cards[card].launches[launch];
		same = one->kernel == other->kernel &&
		       one->branch == other->branch &&
		       one->argument_byte_count == other->argument_byte_count &&
		       memcmp(one->grid, other->grid, sizeof(one->grid)) == 0 &&
		       memcmp(one->block, other->block, sizeof(one->block)) ==
			       0;
	}
	return same;
}

/* --expert_tile_rows on the hybrid map: a chunk's original layers take the ordered tiles from so many rows and no
 * chunk of fewer rows does, at PP5's limit and at the TP splits' own default, v0.0.17's */
static void hybrid_tile_rows_check(uint32_t exchange)
{
	static const uint32_t limits[] = { EXPERT_ORDERED_MINIMUM_ROWS,
					   DS41F_TP_EXPERT_TILE_ROWS };
	static const uint32_t rows[] = { SPLIT_WIDE_ROWS,
					 STEP_FULL_GRANULE_ROWS,
					 SPLIT_TAIL_ROWS,
					 STEP_WIDE_LEAST_ROWS };
	const uint32_t given = ds41f_expert_tile_rows;
	hybrid = true;
	for (uint32_t limit = 0; limit < sizeof(limits) / sizeof(limits[0]);
	     limit++)
		for (uint32_t index = 0; index < sizeof(rows) / sizeof(rows[0]);
		     index++) {
			struct execution_program *programs[SPLIT_PROGRAMS] = {
				0
			};
			ds41f_expert_tile_rows = limits[limit];
			chunk_rows = rows[index];
			const bool prepared = programs_prepare(
				0, exchange, true, SPLIT_WIDE_ROWS, programs);
			expect(prepared,
			       "the hybrid map's full programs of 64 to 1,024 rows prepare");
			for (uint32_t card = 0; prepared && card < SPLIT_CARDS;
			     card++) {
				const uint32_t tiles = named_launches(
					programs[SPLIT_FULL], card,
					"expert_ordered_wide_gate_up");
				if (card == 0)
					printf("hybrid, --expert_tile_rows=%" PRIu32
					       ", %" PRIu32 " rows: %" PRIu32
					       " launches of ordered tiles\n",
					       limits[limit], rows[index],
					       tiles);
				expect(tiles ==
					       (rows[index] >= limits[limit] ?
							HYBRID_ORIGINAL_LAYERS :
							0u),
				       "the original layers take the ordered tiles from --expert_tile_rows rows alone");
			}
			for (uint32_t kind = 0; kind < SPLIT_PROGRAMS; kind++)
				free(programs[kind]);
		}
	hybrid = false;
	chunk_rows = 0;
	ds41f_expert_tile_rows = given;
}

int main(void)
{
	struct execution_program *whole[SPLIT_PROGRAMS] = { 0 },
				 *split[SPLIT_PROGRAMS] = { 0 },
				 *engines[SPLIT_PROGRAMS] = { 0 },
				 *cores[SPLIT_PROGRAMS] = { 0 },
				 *pipelined[SPLIT_PROGRAMS] = { 0 },
				 *widest[SPLIT_PROGRAMS] = { 0 },
				 *drafted[SPLIT_PROGRAMS] = { 0 },
				 *joint[SPLIT_PROGRAMS] = { 0 },
				 *joint_widest[SPLIT_PROGRAMS] = { 0 },
				 *four_way[SPLIT_PROGRAMS] = { 0 },
				 *three_way[SPLIT_PROGRAMS] = { 0 },
				 *balanced[SPLIT_PROGRAMS] = { 0 },
				 *balance_only[SPLIT_PROGRAMS] = { 0 },
				 *balance_wide_only[SPLIT_PROGRAMS] = { 0 },
				 *mixed[SPLIT_PROGRAMS] = { 0 },
				 *down_halves[SPLIT_PROGRAMS] = { 0 },
				 *tail_plain[SPLIT_PROGRAMS] = { 0 },
				 *tail_forms[SPLIT_PROGRAMS] = { 0 };
	/* the copy-engine sums (both sites) with split_overlap: prepared and taken by the driver */
	/* and chunk_core's core over the chunk */
	const uint32_t owners = DS41F_TP_EXCHANGE_OWNER_SUMS,
		       rings = DS41F_TP_EXCHANGE_CE_RINGS;
	if (!programs_prepare(0, owners, false, SPLIT_WIDE_ROWS, whole) ||
	    !programs_prepare(DS41F_SPLIT_OVERLAP, owners, false,
			      SPLIT_WIDE_ROWS, split) ||
	    !programs_prepare(DS41F_SPLIT_OVERLAP, rings, false,
			      SPLIT_WIDE_ROWS, engines) ||
	    !programs_prepare(DS41F_SPLIT_OVERLAP, rings, true,
			      SPLIT_WIDE_ROWS, cores) ||
	    !programs_prepare(DS41F_SPLIT_PIPELINE, rings, true,
			      SPLIT_WIDE_ROWS, pipelined) ||
	    !programs_prepare(DS41F_SPLIT_PIPELINE, rings, true,
			      SPLIT_WIDEST_ROWS, widest) ||
	    !programs_prepare(DS41F_SPLIT_JOINT, rings, true,
			      SPLIT_WIDE_ROWS, joint) ||
	    !programs_prepare(DS41F_SPLIT_JOINT, rings, true,
			      SPLIT_WIDEST_ROWS, joint_widest)) {
		printf("split_overlap_program_test: the programs did not prepare\n");
		return 1;
	}
	/* the router's refusal kept across the owner rings' and the copy-engine rings' sums */
	struct execution_program *unprepared[SPLIT_PROGRAMS] = { 0 };
	router_moved = true;
	expect(programs_prepare(0, DS41F_TP_EXCHANGE_OWNER_RINGS, false,
				SPLIT_WIDE_ROWS, unprepared) &&
		       programs_prepare(0, rings, false, SPLIT_WIDE_ROWS,
					unprepared),
	       "the models of the moved router entry are made");
	router_moved = false;
	draft_layers = false;
	if (!programs_prepare(DS41F_SPLIT_PIPELINE, rings, true,
			      SPLIT_WIDE_ROWS, drafted)) {
		printf("split_overlap_program_test: the programs without TP draft layers did not prepare\n");
		return 1;
	}
	for (uint32_t index = 1; index < SPLIT_PROGRAMS; index++) {
		uint32_t off[SPLIT_CARDS][SPLIT_MARKS], on[SPLIT_CARDS][SPLIT_MARKS];
		branches(whole[index], off);
		branches(split[index], on);
		for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
			const uint32_t slabs =
				SPLIT_WIDE_ROWS / LINEAR_MAXIMUM_ROWS;
			expect(whole[index]->cards[card].view_count == 0 ||
				       whole[index]->cards[card].view_count == slabs,
			       "without split_overlap a wide card's views are its slabs");
			expect(split[index]->cards[card].view_count == 0 ||
				       split[index]->cards[card].view_count == slabs + SPLIT_HALVES,
			       "with split_overlap a wide card's views are its slabs and the two halves");
			expect(off[card][LAUNCH_SIDE] == 0 &&
				       off[card][LAUNCH_RESUME] == 0 &&
				       off[card][LAUNCH_JOIN] == 0,
			       "without split_overlap no branch");
			expect(on[card][LAUNCH_RESUME] ==
					       on[card][LAUNCH_JOIN] &&
				       on[card][LAUNCH_RESUME] %
						       SPLIT_RUNS_A_LAYER ==
					       0 &&
				       (on[card][LAUNCH_RESUME] == 0) ==
					       (on[card][LAUNCH_SIDE] == 0),
			       "with split_overlap three side runs a split layer, each resumed and joined once");
			printf("program %" PRIu32 " card %" PRIu32
			       ": launches %" PRIu32 " -> %" PRIu32
			       ", split layers %" PRIu32
			       ", side launches %" PRIu32 "\n",
			       index, card,
			       whole[index]->cards[card].launch_count,
			       split[index]->cards[card].launch_count,
			       on[card][LAUNCH_RESUME] / SPLIT_RUNS_A_LAYER,
			       on[card][LAUNCH_SIDE]);
		}
	}
	for (uint32_t index = 1; index < SPLIT_PROGRAMS; index++)
		printf("program %" PRIu32 " card 0 with chunk_core: launches %" PRIu32 " -> %" PRIu32 "\n", index,
		       engines[index]->cards[0].launch_count, cores[index]->cards[0].launch_count);
	for (uint32_t index = 1; index < SPLIT_PROGRAMS; index++) {
		uint32_t on[SPLIT_CARDS][SPLIT_MARKS], piped[SPLIT_CARDS][SPLIT_MARKS];
		branches(cores[index], on);
		branches(pipelined[index], piped);
		for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
			const uint32_t runs = on[card][LAUNCH_RESUME];
			const uint32_t piped_runs = piped[card][LAUNCH_RESUME];
			expect(piped_runs == piped[card][LAUNCH_JOIN] &&
				       piped_runs != 0 &&
				       piped[card][LAUNCH_SIDE_MORE] <
					       on[card][LAUNCH_SIDE_MORE],
			       "the pipeline: each side run resumed and joined once, fewer FFN sums on the main run");
			printf("program %" PRIu32 " card %" PRIu32
			       " pipelined: launches %" PRIu32 " -> %" PRIu32
			       ", side runs %" PRIu32 " -> %" PRIu32
			       ", more side runs %" PRIu32 " -> %" PRIu32 "\n",
			       index, card,
			       cores[index]->cards[card].launch_count,
			       pipelined[index]->cards[card].launch_count, runs,
			       piped_runs, on[card][LAUNCH_SIDE_MORE],
			       piped[card][LAUNCH_SIDE_MORE]);
		}
	}
	for (uint32_t index = 1; index < SPLIT_PROGRAMS; index++) {
		uint32_t marks[SPLIT_CARDS][SPLIT_MARKS];
		branches(widest[index], marks);
		expect(widest[index]->cards[0].view_count ==
				       SPLIT_WIDEST_ROWS / LINEAR_MAXIMUM_ROWS +
					       SPLIT_HALVES &&
			       marks[0][LAUNCH_RESUME] ==
				       marks[0][LAUNCH_JOIN] &&
			       marks[0][LAUNCH_RESUME] != 0,
		       "2,048 rows: the slabs' views and two halves of 1,024, every side run resumed and joined once");
		printf("program %" PRIu32
		       " of 2,048 rows card 0: launches %" PRIu32
		       ", side runs %" PRIu32 "\n",
		       index, widest[index]->cards[0].launch_count,
		       marks[0][LAUNCH_RESUME]);
	}
	/* the joint mode: as many side runs as the pipeline (the FFN sums of A beside B's shared expert) */
	for (uint32_t index = 1; index < SPLIT_PROGRAMS; index++) {
		uint32_t piped[SPLIT_CARDS][SPLIT_MARKS], joined[SPLIT_CARDS][SPLIT_MARKS],
			 wide[SPLIT_CARDS][SPLIT_MARKS];
		branches(pipelined[index], piped);
		branches(joint[index], joined);
		branches(joint_widest[index], wide);
		for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
			expect(joined[card][LAUNCH_RESUME] ==
					       piped[card][LAUNCH_RESUME] &&
				       joined[card][LAUNCH_JOIN] ==
					       piped[card][LAUNCH_JOIN] &&
				       wide[card][LAUNCH_RESUME] ==
					       wide[card][LAUNCH_JOIN],
			       "the joint mode: the pipeline's side runs, each resumed and joined once");
			printf("program %" PRIu32 " card %" PRIu32
			       " joint: launches %" PRIu32 " -> %" PRIu32
			       ", 2,048 rows %" PRIu32 ", side runs %" PRIu32
			       "\n",
			       index, card,
			       pipelined[index]->cards[card].launch_count,
			       joint[index]->cards[card].launch_count,
			       joint_widest[index]->cards[card].launch_count,
			       joined[card][LAUNCH_RESUME]);
		}
	}
	/* --exl3_expert_rotation: the joint programs of 2,048 rows with both rotations, the same launches a card */
	draft_layers = true; /* as joint_widest's */
	rotation = DS41F_EXL3_TC_ROTATION_FOUR_WAY;
	const bool four_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_WIDEST_ROWS, four_way);
	rotation = DS41F_EXL3_TC_ROTATION_THREE_WAY;
	const bool three_ready = programs_prepare(DS41F_SPLIT_JOINT, rings,
						  true, SPLIT_WIDEST_ROWS,
						  three_way);
	static const uint32_t layer_rotations[] = {
		DS41F_EXL3_TC_ROTATION_LAYERS,
		DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY
	};
	bool layers_ready = true;
	for (uint32_t way = 0;
	     way < sizeof(layer_rotations) / sizeof(layer_rotations[0]);
	     way++) {
		struct execution_program *by_layer[SPLIT_PROGRAMS] = { 0 };
		rotation = layer_rotations[way];
		const bool is_ready = programs_prepare(DS41F_SPLIT_JOINT, rings,
						       true, SPLIT_WIDEST_ROWS,
						       by_layer);
		layers_ready = layers_ready && is_ready;
		for (uint32_t index = 0; index < SPLIT_PROGRAMS && is_ready;
		     index++) {
			for (uint32_t card = 0; card < SPLIT_CARDS; card++)
				expect(by_layer[index]->cards[card]
						       .launch_count ==
					       joint_widest[index]
						       ->cards[card]
						       .launch_count,
				       "rotated by layer: the unrotated launch count");
			free(by_layer[index]);
		}
	}
	rotation = 0;
	expect(four_ready && three_ready && layers_ready,
	       "the rotated joint programs prepare");
	for (uint32_t index = 1; index < SPLIT_PROGRAMS && four_ready && three_ready; index++)
		for (uint32_t card = 0; card < SPLIT_CARDS; card++)
			expect(four_way[index]->cards[card].launch_count ==
					       joint_widest[index]->cards[card].launch_count &&
				       three_way[index]->cards[card].launch_count ==
					       joint_widest[index]->cards[card].launch_count,
			       "the rotated programs: the unrotated launch count");
	/* --tp_gather_balance=1 and --tp_pool_chunk=1: the joint programs of 2,048 rows prepare; the 640-column ranks
	 * (1, 3) scan no slab, the 512-column ones scan theirs too; every card's pool writes a launch a piece */
	track_c_knobs = true;
	const bool balanced_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_WIDEST_ROWS, balanced);
	balance_alone = true;
	const bool balance_ready = programs_prepare(DS41F_SPLIT_JOINT, rings,
						    true, SPLIT_WIDEST_ROWS,
						    balance_only);
	balance_wide = true;
	const bool wide_balance_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_ROWS, balance_wide_only);
	balance_wide = false;
	balance_alone = false;
	track_c_knobs = false;
	expect(balance_ready, "the joint programs with gather_balance alone prepare");
	for (uint32_t index = 1; index < SPLIT_PROGRAMS && balance_ready; index++)
		for (uint32_t card = 0; card < SPLIT_CARDS; card++)
			printf("program %" PRIu32 " card %" PRIu32 " gather_balance: launches %" PRIu32
			       " -> %" PRIu32 "\n",
			       index, card, joint_widest[index]->cards[card].launch_count,
			       balance_only[index]->cards[card].launch_count);
	/* --tp_gather_balance=2: the wide program's launches gather_balance's, the full program's the default's */
	expect(wide_balance_ready, "the joint programs with gather_balance of the wide programs prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && wide_balance_ready && balance_ready; card++)
		expect(balance_wide_only[1]->cards[card].launch_count == balance_only[1]->cards[card].launch_count &&
			       balance_wide_only[SPLIT_FULL]->cards[card].launch_count ==
				       joint_widest[SPLIT_FULL]->cards[card].launch_count,
		       "gather_balance 2: the wide program balanced, the full program as without it");
	/* --tp_full_split_overlap=5 with --tp_split_overlap=6: the 2,048-row wide program the joint mode's, the full
	 * program the pipeline's */
	full_split = DS41F_SPLIT_PIPELINE;
	const bool mixed_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_WIDEST_ROWS, mixed);
	full_split = 0;
	expect(mixed_ready, "the joint programs with the pipeline's full program prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && mixed_ready; card++)
		expect(mixed[1]->cards[card].launch_count == joint_widest[1]->cards[card].launch_count &&
			       mixed[SPLIT_FULL]->cards[card].launch_count ==
				       widest[SPLIT_FULL]->cards[card].launch_count,
		       "full_split_overlap: the wide program the joint mode's, the full program the pipeline's");
	/* mode 7: the joint call's down GEMM and combine a half each (three launches more a split layer), the joint
	 * mode's side runs, each resumed and joined once */
	const bool down_ready = programs_prepare(DS41F_SPLIT_JOINT_DOWN,
						 rings, true, SPLIT_WIDEST_ROWS,
						 down_halves);
	expect(down_ready, "the joint programs with a half's down GEMMs prepare");
	for (uint32_t index = 1; index < SPLIT_PROGRAMS && down_ready; index++) {
		uint32_t joint_marks[SPLIT_CARDS][SPLIT_MARKS], down_marks[SPLIT_CARDS][SPLIT_MARKS];
		branches(joint_widest[index], joint_marks);
		branches(down_halves[index], down_marks);
		for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
			const uint32_t joint_launches = joint_widest[index]->cards[card].launch_count;
			const uint32_t down_launches = down_halves[index]->cards[card].launch_count;
			printf("program %" PRIu32 " card %" PRIu32 " a half's down GEMMs: launches %" PRIu32
			       " -> %" PRIu32 "\n", index, card, joint_launches, down_launches);
			expect(down_launches > joint_launches &&
				       (down_launches - joint_launches) %
						       EXL3_TCP_PART_LAUNCHES ==
					       0 &&
				       down_marks[card][LAUNCH_RESUME] ==
					       joint_marks[card][LAUNCH_RESUME] &&
				       down_marks[card][LAUNCH_JOIN] ==
					       joint_marks[card][LAUNCH_JOIN],
			       "mode 7: a part of three launches more a split layer, the joint mode's side runs");
		}
	}
	/* --prefill_tail_rows=128: the 128-row full program takes its 64-row groups in the 64-row chunk's forms (the
	 * decode TC MoE's launches, trunk_mma's _64 form a group); a wide program of 128 rows too (cli_engine_start.c
	 * prepares one with --prefill_front_tail alone: no ladder has 128 rows then) */
	const bool plain_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_TAIL_ROWS, tail_plain);
	tail_rows = SPLIT_TAIL_ROWS;
	const bool tail_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_TAIL_ROWS, tail_forms);
	tail_rows = 0;
	expect(plain_ready && tail_ready, "the 128-row programs with and without the tail's forms prepare");
	/* --prefill_tail_rows=320: the 320-row full program in the tail's forms (five 64-row groups, one decode TC MoE
	 * call, no split halves) prepares, the ladder's 256-row one not a tail program */
	struct execution_program *long_tail[SPLIT_PROGRAMS] = { 0 },
				 *ladder_256[SPLIT_PROGRAMS] = { 0 },
				 *ladder_256_plain[SPLIT_PROGRAMS] = { 0 };
	tail_rows = SPLIT_LONG_TAIL_ROWS;
	const uint32_t ladder_rows = STEP_FULL_GRANULE_ROWS;
	const bool long_ready = programs_prepare(DS41F_SPLIT_JOINT, rings,
						 true, SPLIT_LONG_TAIL_ROWS,
						 long_tail) &&
				programs_prepare(DS41F_SPLIT_JOINT, rings,
						 true, ladder_rows, ladder_256);
	tail_rows = 0;
	const bool ladder_plain_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true, ladder_rows,
				 ladder_256_plain);
	expect(long_ready && ladder_plain_ready, "the 320-row tail program and the 256-row ladder programs prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && long_ready && ladder_plain_ready; card++) {
		uint32_t marks[SPLIT_CARDS][SPLIT_MARKS];
		branches(long_tail[SPLIT_FULL], marks);
		printf("card %" PRIu32
		       " 320-row tail program: launches %" PRIu32
		       ", side runs %" PRIu32 "\n",
		       card, long_tail[SPLIT_FULL]->cards[card].launch_count,
		       marks[card][LAUNCH_SIDE]);
		expect(ladder_256[SPLIT_FULL]->cards[card].launch_count ==
			       ladder_256_plain[SPLIT_FULL]->cards[card].launch_count,
		       "tail_rows 320: the 256-row full program as without it");
	}
	/* --prefill_tail_rows=448: the 448-row full program in the tail's forms (seven 64-row groups, one decode TC MoE
	 * call of 2,688 pairs) and the 320-row one beside it prepare */
	struct execution_program *widest_tail[SPLIT_PROGRAMS] = { 0 },
				 *widest_long[SPLIT_PROGRAMS] = { 0 };
	tail_rows = SPLIT_WIDEST_TAIL_ROWS;
	const bool widest_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_TAIL_ROWS, widest_tail) &&
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_LONG_TAIL_ROWS, widest_long);
	tail_rows = 0;
	expect(widest_ready, "the 448-row tail program and the 320-row one beside it prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && widest_ready && long_ready; card++) {
		printf("card %" PRIu32 " 448-row tail program: launches %" PRIu32 "\n", card,
		       widest_tail[SPLIT_FULL]->cards[card].launch_count);
		expect(widest_long[SPLIT_FULL]->cards[card].launch_count ==
			       long_tail[SPLIT_FULL]->cards[card].launch_count,
		       "tail_rows 448: the 320-row tail program as with tail_rows 320");
	}
	/* --prefill_tail_overlay=1: the tail programs' TC MoE workspace over the prefill form's: the same launches */
	struct execution_program *overlay_widest[SPLIT_PROGRAMS] = { 0 },
				 *overlay_long[SPLIT_PROGRAMS] = { 0 },
				 *overlay_short[SPLIT_PROGRAMS] = { 0 };
	tail_rows = SPLIT_WIDEST_TAIL_ROWS;
	tail_overlay = true;
	const bool overlay_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_TAIL_ROWS, overlay_widest) &&
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_LONG_TAIL_ROWS, overlay_long) &&
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_TAIL_ROWS, overlay_short);
	tail_overlay = false;
	tail_rows = 0;
	expect(overlay_ready, "tail_overlay: the 448-, 320- and 128-row tail programs prepare");
	/* --tp_compact_scratch=1: the same launches of the tail programs and of the 2,048-row ones, other offsets */
	struct execution_program *compact_widest[SPLIT_PROGRAMS] = { 0 },
				 *compact_short[SPLIT_PROGRAMS] = { 0 },
				 *compact_chunk[SPLIT_PROGRAMS] = { 0 },
				 *apart_chunk[SPLIT_PROGRAMS] = { 0 };
	tail_rows = SPLIT_WIDEST_TAIL_ROWS;
	tail_overlay = true;
	bool compact_ready = programs_prepare(DS41F_SPLIT_JOINT, rings, true,
					      SPLIT_WIDEST_ROWS, apart_chunk);
	compact_scratch = true;
	compact_ready = compact_ready &&
			programs_prepare(DS41F_SPLIT_JOINT, rings, true,
					 SPLIT_WIDEST_ROWS, compact_chunk) &&
			programs_prepare(DS41F_SPLIT_JOINT, rings, true,
					 SPLIT_WIDEST_TAIL_ROWS,
					 compact_widest) &&
			programs_prepare(DS41F_SPLIT_JOINT, rings, true,
					 SPLIT_TAIL_ROWS, compact_short);
	tail_overlay = compact_scratch = false;
	tail_rows = 0;
	expect(compact_ready,
	       "compact_scratch: the 2,048-row and the tail programs prepare");
	for (uint32_t card = 0;
	     card < SPLIT_CARDS && compact_ready && overlay_ready; card++)
		for (uint32_t program = 0; program < SPLIT_PROGRAMS; program++)
			expect(same_launches(compact_chunk[program],
					     apart_chunk[program], card) &&
				       same_launches(compact_widest[program],
						     overlay_widest[program],
						     card) &&
				       same_launches(compact_short[program],
						     overlay_short[program],
						     card),
			       "compact_scratch: each program's launches as without it");
	/* and on each wide exchange (--tp_wide_exchange): the pushes' joins take no step block with one slot */
	for (uint32_t exchange = 0; exchange <= DS41F_TP_EXCHANGE_CE_RINGS;
	     exchange++) {
		struct execution_program *apart[SPLIT_PROGRAMS] = { 0 },
					 *compact[SPLIT_PROGRAMS] = { 0 };
		bool exchange_ready = programs_prepare(
			0, exchange, false, SPLIT_WIDE_ROWS, apart);
		compact_scratch = true;
		exchange_ready = exchange_ready &&
				 programs_prepare(0, exchange, false,
						  SPLIT_WIDE_ROWS, compact);
		compact_scratch = false;
		expect(exchange_ready,
		       "compact_scratch: every wide exchange prepares");
		for (uint32_t program = 0; program < SPLIT_PROGRAMS; program++) {
			for (uint32_t card = 0;
			     card < SPLIT_CARDS && exchange_ready; card++)
				expect(same_launches(compact[program],
						     apart[program], card),
				       "compact_scratch: each wide exchange's launches as without it");
			free(apart[program]);
			free(compact[program]);
		}
	}
	/* --tp_exchange_priority=1: the same launches, the exchange kernels alone ahead of the others */
	struct execution_program *ahead[SPLIT_PROGRAMS] = { 0 };
	exchange_ahead = true;
	const bool ahead_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_WIDEST_ROWS, ahead);
	exchange_ahead = false;
	expect(ahead_ready, "exchange priority: the programs prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && ahead_ready; card++)
		for (uint32_t program = 0; program < SPLIT_PROGRAMS; program++)
			expect(same_launches(ahead[program],
					     joint_widest[program], card) &&
				       exchanges_ahead(ahead[program], card),
			       "exchange priority: the same launches, the exchanges alone ahead");
	for (uint32_t program = 0; program < SPLIT_PROGRAMS; program++)
		free(ahead[program]);
	/* --tp_index_share=1 at 256K: in the thin program each of layers 2, 8, 14 and 20 gathers its selections
	 * and layer 20 its candidates, five rings more; a rank past the program's rows scans those layers not;
	 * the wide and full programs as without it */
	struct execution_program *every_row[SPLIT_PROGRAMS] = { 0 },
				 *shared_rows[SPLIT_PROGRAMS] = { 0 };
	context_tokens = SHARED_INDEX_CONTEXT;
	bool share_ready = programs_prepare(DS41F_SPLIT_JOINT, rings, true,
					    SPLIT_WIDEST_ROWS, every_row);
	index_share = true;
	share_ready = share_ready &&
		      programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				       SPLIT_WIDEST_ROWS, shared_rows);
	index_share = false;
	context_tokens = DS41F_CONTEXT_WITHOUT_CANDIDATES;
	expect(share_ready, "index_share: the programs of 256K prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && share_ready; card++) {
		expect(named_launches(shared_rows[0], card, "exact_ring") ==
				       named_launches(every_row[0], card,
						      "exact_ring") +
					       SHARED_INDEX_GATHERS &&
			       named_launches(shared_rows[0], card,
					      "index_scan") <=
				       named_launches(every_row[0], card,
						      "index_scan"),
		       "index_share: five gathers more in the thin program");
		for (uint32_t program = 1; program < SPLIT_PROGRAMS; program++)
			expect(same_launches(shared_rows[program],
					     every_row[program], card),
			       "index_share: the wide and full programs as without it");
	}
	/* --tp_index_share=1 on a thin-capacity stage (--wide_rows=0: row capacity 8, each layer its own channels
	 * behind the banks, which follow channel 0's ring): the thin program prepares at 128K (layer 20's two
	 * gathers) and at 1M (five), its gathers on channel 0's peer table (the review's tensor_parallel 0: refused
	 * at layer 2 before). A gather writes 8 rows: a stage of 6 has none, it would write past its arrays */
	static const struct {
		uint32_t context, capacity, gathers;
	} thin_cases[THIN_SHARE_CASES] = {
		{ THIN_SHARE_128K, LINEAR_MAXIMUM_ROWS,
		  THIN_SHARE_128K_GATHERS },
		{ THIN_SHARE_1M, LINEAR_MAXIMUM_ROWS, SHARED_INDEX_GATHERS },
		{ THIN_SHARE_1M, SPLIT_THIN_ROWS, 0 }
	};
	thin_only = true;
	for (uint32_t at = 0; at < THIN_SHARE_CASES; at++) {
		struct execution_program *thin_plain[SPLIT_PROGRAMS] = { 0 },
					 *thin_shared[SPLIT_PROGRAMS] = { 0 };
		context_tokens = thin_cases[at].context;
		bool thin_ready = programs_prepare(
			0, rings, false, thin_cases[at].capacity, thin_plain);
		index_share = true;
		thin_ready = thin_ready &&
			     programs_prepare(0, rings, false,
					      thin_cases[at].capacity,
					      thin_shared);
		index_share = false;
		expect(thin_ready,
		       "index_share: a thin-capacity stage's thin program prepares at 128K and at 1M");
		for (uint32_t card = 0; card < SPLIT_CARDS && thin_ready;
		     card++)
			expect(named_launches(thin_shared[0], card,
					      "exact_ring") ==
				       named_launches(thin_plain[0], card,
						      "exact_ring") +
					       thin_cases[at].gathers,
			       "index_share: a thin-capacity stage's gathers: 2 at 128K, 5 at 1M, 0 below 8 rows");
		free(thin_plain[0]);
		free(thin_shared[0]);
	}
	thin_only = false;
	context_tokens = DS41F_CONTEXT_WITHOUT_CANDIDATES;
	static const uint32_t engram_forms[] = { 0, DS41F_SPLIT_PIPELINE,
						 DS41F_SPLIT_JOINT,
						 DS41F_SPLIT_JOINT_DOWN };
	for (uint32_t at = 0;
	     at < sizeof(engram_forms) / sizeof(engram_forms[0]); at++) {
		struct execution_program *held[SPLIT_PROGRAMS] = { 0 },
					 *ranks[SPLIT_PROGRAMS] = { 0 };
		const uint32_t engram_rows = engram_forms[at] == 0 ?
						     SPLIT_WIDE_ROWS :
						     SPLIT_WIDEST_ROWS;
		bool engram_ready = programs_prepare(engram_forms[at], rings,
						     true, engram_rows, held);
		engram_split = true;
		engram_ready = engram_ready &&
			       programs_prepare(engram_forms[at], rings, true,
						engram_rows, ranks);
		engram_split = false;
		expect(engram_ready,
		       "engram_split: the programs of every split form prepare");
		for (uint32_t program = 0;
		     program < SPLIT_PROGRAMS && engram_ready; program++)
			for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
				const uint32_t gates =
					named_launches(held[program], card,
						       "engram_gate_entry");
				expect(gates != 0 &&
					       named_launches(
						       ranks[program], card,
						       "engram_own_gate_entry") ==
						       gates &&
					       named_launches(
						       ranks[program], card,
						       "engram_add_entry") ==
						       gates &&
					       named_launches(
						       ranks[program], card,
						       "engram_gate_entry") ==
						       0 &&
					       named_launches(ranks[program],
							      card,
							      "exact_ring") ==
						       named_launches(
							       held[program],
							       card,
							       "exact_ring") +
							       gates,
				       "engram_split: a rank's gate, a ring and an add for each gate");
				expect(engram_rings_apart(ranks[program], card),
				       "engram_split: no n-gram ring beside a side run");
			}
		for (uint32_t program = 0; program < SPLIT_PROGRAMS;
		     program++) {
			free(held[program]);
			free(ranks[program]);
		}
	}
	/* --tp_embedding_in_host=1: every embedding of a rank, the draft's too, by the card's one address word; as many
	 * launches as without it */
	struct execution_program *tables[SPLIT_PROGRAMS] = { 0 },
				 *words[SPLIT_PROGRAMS] = { 0 };
	bool host_ready = programs_prepare(DS41F_SPLIT_PIPELINE, rings, true,
					   SPLIT_WIDEST_ROWS, tables);
	embedding_in_host = true;
	host_ready = host_ready &&
		     programs_prepare(DS41F_SPLIT_PIPELINE, rings, true,
				      SPLIT_WIDEST_ROWS, words);
	embedding_in_host = false;
	expect(host_ready, "embedding_in_host: the programs prepare");
	for (uint32_t program = 0; program < SPLIT_PROGRAMS; program++) {
		for (uint32_t card = 0; card < SPLIT_CARDS && host_ready;
		     card++) {
			const uint32_t embeds = embeddings_of(
				tables[program], card, DS41F_EMBEDDING_BF16);
			expect(embeds != 0 &&
				       embeddings_of(
					       words[program], card,
					       DS41F_EMBEDDING_BY_ADDRESS) ==
					       embeds &&
				       tables[program]->cards[card]
						       .launch_count ==
					       words[program]
						       ->cards[card]
						       .launch_count,
			       "embedding_in_host: every embedding by the card's address word");
		}
		free(tables[program]);
		free(words[program]);
	}
	/* --tp_index_key_shares=1 in every split form, without chunk_core (its picks by the ring), over spans, with
	 * the candidates' context, with tail programs and on a stage of thin steps alone: key_shares_check */
	static const struct {
		uint32_t split, exchange, rows, context, tail;
		bool chunk_core, spans, thin;
		bool sends; /* some of its picks go by copies */
	} key_forms[] = { { 0, DS41F_TP_EXCHANGE_OWNER_SUMS, SPLIT_WIDE_ROWS, 0,
			    0, false, false, false, false },
			  { DS41F_SPLIT_OVERLAP, DS41F_TP_EXCHANGE_CE_RINGS,
			    SPLIT_WIDE_ROWS, 0, 0, true, false, false, false },
			  { DS41F_SPLIT_PIPELINE, DS41F_TP_EXCHANGE_CE_RINGS,
			    SPLIT_WIDE_ROWS, 0, 0, true, false, false, true },
			  { DS41F_SPLIT_PIPELINE, DS41F_TP_EXCHANGE_CE_RINGS,
			    SPLIT_WIDE_ROWS, 0, 0, false, false, false, false },
			  { DS41F_SPLIT_PIPELINE, DS41F_TP_EXCHANGE_OWNER_SUMS,
			    SPLIT_WIDE_ROWS, 0, 0, true, false, false, false },
			  { DS41F_SPLIT_JOINT, DS41F_TP_EXCHANGE_CE_RINGS,
			    SPLIT_WIDEST_ROWS, SHARED_INDEX_CONTEXT, 0, true,
			    true, false, true },
			  { DS41F_SPLIT_JOINT, DS41F_TP_EXCHANGE_CE_RINGS,
			    SPLIT_WIDEST_TAIL_ROWS, 0, SPLIT_WIDEST_TAIL_ROWS,
			    true, false, false, false },
			  { 0, DS41F_TP_EXCHANGE_CE_RINGS, LINEAR_MAXIMUM_ROWS,
			    THIN_SHARE_1M, 0, false, false, true, false } };
	index_key_shares = true;
	for (uint32_t at = 0; at < sizeof(key_forms) / sizeof(key_forms[0]);
	     at++) {
		struct execution_program *shares[SPLIT_PROGRAMS] = { 0 };
		context_tokens = key_forms[at].context != 0 ?
					 key_forms[at].context :
					 DS41F_CONTEXT_WITHOUT_CANDIDATES;
		tail_rows = key_forms[at].tail;
		index_span = key_forms[at].spans;
		thin_only = key_forms[at].thin;
		picks_merges = picks_rings = picks_sends = 0;
		const bool is_ready = programs_prepare(
			key_forms[at].split, key_forms[at].exchange,
			key_forms[at].chunk_core, key_forms[at].rows, shares);
		expect(is_ready,
		       "index_key_shares: the programs of every form prepare");
		printf("index_key_shares: split %" PRIu32 ", %" PRIu32
		       " rows, chunk_core %d: %" PRIu64 " merges, %" PRIu64
		       " rings, %" PRIu64 " copies\n",
		       key_forms[at].split, key_forms[at].rows,
		       (int)key_forms[at].chunk_core, picks_merges, picks_rings,
		       picks_sends);
		expect(!is_ready || (picks_merges != 0 && picks_rings != 0 &&
				     (picks_sends != 0) == key_forms[at].sends),
		       "index_key_shares: copies in the pipeline's halves, the ring elsewhere");
		for (uint32_t program = 0; program < SPLIT_PROGRAMS; program++)
			free(shares[program]);
	}
	index_key_shares = index_span = thin_only = false;
	tail_rows = 0;
	context_tokens = DS41F_CONTEXT_WITHOUT_CANDIDATES;
	/* --prefill_tail_sets=1: a tail program's trunk products one launch (and one reduce) over its 64-row groups */
	struct execution_program *sets_widest[SPLIT_PROGRAMS] = { 0 },
				 *sets_short[SPLIT_PROGRAMS] = { 0 };
	tail_rows = SPLIT_WIDEST_TAIL_ROWS;
	tail_overlay = tail_sets = true;
	const bool sets_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_TAIL_ROWS, sets_widest) &&
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_TAIL_ROWS, sets_short);
	tail_overlay = tail_sets = false;
	tail_rows = 0;
	expect(sets_ready, "tail_sets: the 448- and 128-row tail programs prepare");
	/* --prefill_thin_tail=1: full programs of 16 to 56 rows in a thin step's forms (without it, none below 64 rows:
	 * ds41f_program_trunk_mma.c refuses them) */
	struct execution_program *thin_forms[SPLIT_PROGRAMS] = { 0 },
				 *thin_least[SPLIT_PROGRAMS] = { 0 };
	tail_rows = SPLIT_LONG_TAIL_ROWS;
	chunk_rows = SPLIT_THIN_TAIL_ROWS;
	thin_tail = true;
	const bool thin_ready = programs_prepare(DS41F_SPLIT_JOINT, rings,
						 true, SPLIT_LONG_TAIL_ROWS,
						 thin_forms);
	chunk_rows = SPLIT_THIN_TAIL_LEAST;
	const bool least_ready = programs_prepare(DS41F_SPLIT_JOINT, rings,
						  true, SPLIT_LONG_TAIL_ROWS,
						  thin_least);
	chunk_rows = 0;
	thin_tail = false;
	tail_rows = 0;
	expect(thin_ready && least_ready, "thin_tail: the 40- and 16-row full programs prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && thin_ready && least_ready; card++)
		printf("card %" PRIu32 " thin_tail: 40-row full program launches %" PRIu32 ", 16-row %" PRIu32 "\n",
		       card, thin_forms[SPLIT_FULL]->cards[card].launch_count,
		       thin_least[SPLIT_FULL]->cards[card].launch_count);
	for (uint32_t card = 0; card < SPLIT_CARDS && sets_ready && widest_ready && tail_ready; card++) {
		printf("card %" PRIu32 " tail_sets: 448-row tail program launches %" PRIu32 " -> %" PRIu32
		       ", 128-row %" PRIu32 " -> %" PRIu32 "\n",
		       card, widest_tail[SPLIT_FULL]->cards[card].launch_count,
		       sets_widest[SPLIT_FULL]->cards[card].launch_count,
		       tail_forms[SPLIT_FULL]->cards[card].launch_count,
		       sets_short[SPLIT_FULL]->cards[card].launch_count);
		expect(sets_widest[SPLIT_FULL]->cards[card].launch_count <
				       widest_tail[SPLIT_FULL]->cards[card].launch_count &&
			       sets_short[SPLIT_FULL]->cards[card].launch_count <
				       tail_forms[SPLIT_FULL]->cards[card].launch_count,
		       "tail_sets: fewer launches in the tail programs");
	}
	for (uint32_t card = 0; card < SPLIT_CARDS && overlay_ready && widest_ready && tail_ready; card++)
		expect(overlay_widest[SPLIT_FULL]->cards[card].launch_count ==
				       widest_tail[SPLIT_FULL]->cards[card].launch_count &&
			       overlay_long[SPLIT_FULL]->cards[card].launch_count ==
				       long_tail[SPLIT_FULL]->cards[card].launch_count &&
			       overlay_short[SPLIT_FULL]->cards[card].launch_count ==
				       tail_forms[SPLIT_FULL]->cards[card].launch_count,
		       "tail_overlay: each tail program's launches as without it");
	for (uint32_t card = 0; card < SPLIT_CARDS && plain_ready && tail_ready; card++) {
		printf("card %" PRIu32 " 128-row full program, the tail's forms: launches %" PRIu32 " -> %" PRIu32 "\n",
		       card, tail_plain[SPLIT_FULL]->cards[card].launch_count,
		       tail_forms[SPLIT_FULL]->cards[card].launch_count);
		expect(tail_forms[1]->cards[card].launch_count != tail_plain[1]->cards[card].launch_count &&
			       tail_forms[SPLIT_FULL]->cards[card].launch_count !=
				       tail_plain[SPLIT_FULL]->cards[card].launch_count,
		       "tail_rows: the full and the wide program of 128 rows in the tail's forms");
	}
	/* --tp_pool_gather=1 (with --tp_pool_chunk=1): the wide and the full program of 2,048 rows gather the pooled
	 * source layers' compressor products, the thin program as without it */
	struct execution_program *pool_plain[SPLIT_PROGRAMS] = { 0 },
				 *pool_gathered[SPLIT_PROGRAMS] = { 0 };
	pool_chunk_alone = true;
	const bool pool_plain_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_ROWS, pool_plain);
	pool_gather = true;
	const bool pool_gathered_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_ROWS, pool_gathered);
	pool_gather = pool_chunk_alone = false;
	expect(pool_plain_ready && pool_gathered_ready, "the joint programs with and without pool_gather prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && pool_plain_ready && pool_gathered_ready; card++) {
		printf("card %" PRIu32 " pool_gather: wide launches %" PRIu32 " -> %" PRIu32 ", full %" PRIu32
		       " -> %" PRIu32 "\n", card, pool_plain[1]->cards[card].launch_count,
		       pool_gathered[1]->cards[card].launch_count, pool_plain[SPLIT_FULL]->cards[card].launch_count,
		       pool_gathered[SPLIT_FULL]->cards[card].launch_count);
		const uint32_t more = POOL_GATHER_POOLED_LAYERS * POOL_GATHER_HALVES * POOL_GATHER_HALF_LAUNCHES;
		const uint32_t thin = pool_plain[0]->cards[card].launch_count;
		const uint32_t wide = pool_plain[1]->cards[card].launch_count;
		const uint32_t full = pool_plain[SPLIT_FULL]->cards[card].launch_count;
		expect(pool_gathered[0]->cards[card].launch_count == thin &&
			       pool_gathered[1]->cards[card].launch_count == wide + more &&
			       pool_gathered[SPLIT_FULL]->cards[card].launch_count == full + more,
		       "pool_gather: the gathers' launches more in the wide and full programs, the thin one unchanged");
	}
	/* --prefill_dead_halves=1: the full programs of 1,024 and 2,048 rows (joint mode 6, and 7 at 2,048) leave a
	 * dead
	 * half's sums and gathers (fewer launches, every side run resumed and joined once); the thin and wide ones the
	 * same */
	struct execution_program *dead_wide[SPLIT_PROGRAMS] = { 0 },
				 *dead_widest[SPLIT_PROGRAMS] = { 0 },
				 *dead_down[SPLIT_PROGRAMS] = { 0 };
	cone_behind = program_full_cone_behind(DS41F_KEPT_LAG - 1u, 1u, 1u, 0,
					       DEAD_HALVES_MARGIN, 1u);
	expect(cone_behind == STEP_FULL_GRANULE_ROWS - DEAD_HALVES_MARGIN,
	       "the exact plan's bound: a granule less the margin");
	const bool dead_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDE_ROWS, dead_wide) &&
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_ROWS, dead_widest) &&
		programs_prepare(DS41F_SPLIT_JOINT_DOWN, rings, true,
				 SPLIT_WIDEST_ROWS, dead_down);
	cone_behind = 0;
	expect(dead_ready, "the programs with dead halves prepare");
	/* --prefill_dead_halves=2: the 2,048-row full programs' sums copy each half's live rows alone (no more launches
	 * than 1's: a quarter of no live row copies nothing), every side run resumed and joined once */
	struct execution_program *trimmed[SPLIT_PROGRAMS] = { 0 };
	cone_behind = program_full_cone_behind(DS41F_KEPT_LAG - 1u, 1u, 1u, 0,
					       DEAD_HALVES_MARGIN, 1u);
	rows_trimmed = true;
	const bool trimmed_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_WIDEST_ROWS, trimmed);
	rows_trimmed = false;
	cone_behind = 0;
	expect(trimmed_ready, "the programs with trimmed dead rows prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && trimmed_ready && dead_ready; card++) {
		uint32_t marks[SPLIT_CARDS][SPLIT_MARKS];
		branches(trimmed[SPLIT_FULL], marks);
		printf("card %" PRIu32 " trimmed dead rows: full launches %" PRIu32 " -> %" PRIu32 "\n", card,
		       dead_widest[SPLIT_FULL]->cards[card].launch_count,
		       trimmed[SPLIT_FULL]->cards[card].launch_count);
		expect(trimmed[SPLIT_FULL]->cards[card].launch_count <=
				       dead_widest[SPLIT_FULL]->cards[card].launch_count &&
			       trimmed[1]->cards[card].launch_count ==
				       dead_widest[1]->cards[card].launch_count &&
			       marks[card][LAUNCH_RESUME] ==
				       marks[card][LAUNCH_JOIN],
		       "trimmed dead rows: at most 1's full launches, the wide program the same, side runs whole");
	}
	struct execution_program **const dead_sets[] = { dead_wide, dead_widest,
							 dead_down };
	struct execution_program **const live_sets[] = { joint, joint_widest,
							 down_halves };
	for (uint32_t set = 0; set < sizeof(dead_sets) / sizeof(dead_sets[0]) && dead_ready; set++) {
		uint32_t marks[SPLIT_CARDS][SPLIT_MARKS];
		branches(dead_sets[set][SPLIT_FULL], marks);
		for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
			printf("set %" PRIu32 " card %" PRIu32
			       " dead halves: full launches %" PRIu32
			       " -> %" PRIu32 ", side runs %" PRIu32 "\n",
			       set, card,
			       live_sets[set][SPLIT_FULL]->cards[card].launch_count,
			       dead_sets[set][SPLIT_FULL]->cards[card].launch_count,
			       marks[card][LAUNCH_RESUME]);
			for (uint32_t index = 0; index + 1u < SPLIT_PROGRAMS; index++)
				expect(dead_sets[set][index]->cards[card].launch_count ==
					       live_sets[set][index]->cards[card].launch_count,
				       "dead halves: the thin and wide programs as without them");
			expect(dead_sets[set][SPLIT_FULL]->cards[card].launch_count <
					       live_sets[set][SPLIT_FULL]
						       ->cards[card]
						       .launch_count &&
				       marks[card][LAUNCH_RESUME] ==
					       marks[card][LAUNCH_JOIN],
			       "dead halves: fewer full launches, every side run resumed and joined once");
		}
	}
	/* --tp_router_first_whole=1: the 2,048-row wide and full programs lose a gather of the first half's router a
	 * split layer: launches a multiple of the gather's fewer */
	struct execution_program *first_whole[SPLIT_PROGRAMS] = { 0 };
	router_first_whole = true;
	const bool first_whole_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_ROWS, first_whole);
	router_first_whole = false;
	expect(first_whole_ready, "the joint programs with router_first_whole prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && first_whole_ready; card++)
		for (uint32_t index = 1; index < SPLIT_PROGRAMS; index++) {
			const uint32_t fewer = joint_widest[index]->cards[card].launch_count -
					       first_whole[index]->cards[card].launch_count;
			printf("program %" PRIu32 " card %" PRIu32 " router_first_whole: %" PRIu32 " launches fewer\n",
			       index, card, fewer);
			expect(fewer != 0 && fewer % FIRST_WHOLE_LAUNCHES == 0,
			       "router_first_whole: whole gathers of the first half's router fewer");
		}
	/* --tp_queries_piece=1: the 2,048-row wide and full programs' queries a piece (a half's), with no heads copy */
	struct execution_program *pieces_queries[SPLIT_PROGRAMS] = { 0 };
	queries_piece = true;
	const bool queries_piece_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_ROWS, pieces_queries);
	queries_piece = false;
	expect(queries_piece_ready, "the joint programs with queries_piece prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && queries_piece_ready; card++)
		for (uint32_t index = 0; index < SPLIT_PROGRAMS; index++) {
			const uint32_t fewer = joint_widest[index]->cards[card].launch_count -
					       pieces_queries[index]->cards[card].launch_count;
			printf("program %" PRIu32 " card %" PRIu32 " queries_piece: %" PRIu32 " launches fewer\n",
			       index, card, fewer);
			expect(index == 0 ? fewer == 0 : fewer != 0 && fewer % QUERIES_PIECE_HALF_LAUNCHES == 0,
			       "queries_piece: the thin program the same, a half's span queries and copy fewer");
		}
	/* --tp_index_span=1 (with --tp_pool_chunk=1): the wide and full programs' index scans a span of 8 slabs a
	 * launch */
	struct execution_program *spans[SPLIT_PROGRAMS] = { 0 };
	index_span = pool_chunk_alone = true;
	const bool spans_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_WIDEST_ROWS, spans);
	index_span = pool_chunk_alone = false;
	expect(spans_ready, "the joint programs with index_span prepare");
	const uint32_t index_layers = (uint32_t)__builtin_popcountll(
			       DS41F_INDEX_LAYERS),
		       wide_layers = (uint32_t)__builtin_popcountll(
			       DS41F_INDEX_LAYERS &
			       ((1ull << DS41F_DECODER_FIRST_LAYER) - 1u));
	for (uint32_t card = 0;
	     card < SPLIT_CARDS && spans_ready && pool_plain_ready; card++) {
		uint32_t wide_fewer = 0;
		for (uint32_t index = 0; index < SPLIT_PROGRAMS; index++) {
			const uint32_t fewer = pool_plain[index]->cards[card].launch_count -
					       spans[index]->cards[card].launch_count;
			wide_fewer = index == 1u ? fewer : wide_fewer;
			printf("program %" PRIu32 " card %" PRIu32 " index_span: %" PRIu32 " launches fewer\n",
			       index, card, fewer);
			expect(index == 0 ? fewer == 0 :
				       fewer != 0 && fewer < pool_plain[index]->cards[card].launch_count,
			       "index_span: the thin program the same, fewer wide and full launches");
			/* layer 20 (every entry of the index scored, more launches a scan than the layers before it) */
			expect(index != SPLIT_PROGRAMS - 1u ||
				       fewer * wide_layers >
					       wide_fewer * index_layers,
			       "index_span: layer 20 of two wide launches' rows by spans too");
		}
	}
	/* a longer context: a span's scores of 64 rows fit the attention core's scratch at every context limit (2,048
	 * rows), so a chunk takes no more scan launches; the rotation adds no launch (by_layer above) */
	uint32_t shorter[SPLIT_PROGRAMS][SPLIT_CARDS] = { { 0 } };
	static const uint32_t contexts[] = { DS41F_TP_THIN_GRAPH_SHORT_CONTEXT,
					     DS41F_CONTEXT_MOST };
	for (size_t at = 0; at < sizeof(contexts) / sizeof(contexts[0]); at++) {
		struct execution_program *longer[SPLIT_PROGRAMS] = { 0 };
		index_span = pool_chunk_alone = true;
		context_tokens = contexts[at];
		const bool longer_ready =
			programs_prepare(DS41F_SPLIT_JOINT, rings, true,
					 SPLIT_WIDEST_ROWS, longer);
		context_tokens = DS41F_CONTEXT_WITHOUT_CANDIDATES;
		index_span = pool_chunk_alone = false;
		expect(longer_ready,
		       "the joint programs with index_span prepare at a longer context");
		expect(span_rows == DS41F_SPAN_ROWS,
		       "index_span: 64 rows a scan launch at 256K and at 1M with chunks of 2,048 rows");
		for (uint32_t index = 0; index < SPLIT_PROGRAMS && longer_ready;
		     index++) {
			for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
				const uint32_t launches =
					longer[index]->cards[card].launch_count;
				printf("program %" PRIu32 " card %" PRIu32
				       " context %" PRIu32 ": %" PRIu32
				       " launches\n",
				       index, card, contexts[at], launches);
				expect(at == 0 ||
					       launches == shorter[index][card],
				       "1M of context: every program's launches the same");
				shorter[index][card] = launches;
			}
			free(longer[index]);
		}
	}
	span_kernels_check(rings, SPLIT_WIDEST_ROWS);
	span_kernels_check(rings, SPLIT_WIDE_ROWS / SPLIT_HALVES);
	/* by the chunk's rows at 1M (a stage's thin program alone): 1,024 rows hold the whole span, 512 half of it */
	static const struct {
		uint32_t rows, taken;
	} span_cases[] = { { SPLIT_WIDE_ROWS, DS41F_SPAN_ROWS },
			   { SPLIT_WIDE_ROWS / SPLIT_HALVES,
			     DS41F_SPAN_ROWS / SPLIT_HALVES } };
	index_span = pool_chunk_alone = thin_only = true;
	context_tokens = DS41F_CONTEXT_MOST;
	for (size_t at = 0; at < sizeof(span_cases) / sizeof(span_cases[0]);
	     at++) {
		struct execution_program *thin[SPLIT_PROGRAMS] = { 0 };
		expect(programs_prepare(0, rings, true, span_cases[at].rows,
					thin) &&
			       span_rows == span_cases[at].taken,
		       "index_span: at 1M 64 rows a scan launch with chunks of 1,024 rows, 32 with 512");
		free(thin[0]);
	}
	index_span = pool_chunk_alone = thin_only = false;
	context_tokens = DS41F_CONTEXT_WITHOUT_CANDIDATES;
	/* what the fit keeps covers the most a serve's graphs took on a card, and is at most an eighth above it */
	static const struct {
		uint32_t rows, context, most_mib;
		bool second_thin;
	} graph_readings[] = {
		{ SPLIT_WIDE_ROWS / SPLIT_HALVES, DS41F_CONTEXT_MOST,
		  SPLIT_GRAPH_MIB_512_ROWS, false },
		{ SPLIT_WIDE_ROWS, DS41F_CONTEXT_MOST,
		  SPLIT_GRAPH_MIB_1024_ROWS, false },
		{ SPLIT_WIDEST_ROWS, DS41F_TP_THIN_GRAPH_SHORT_CONTEXT,
		  SPLIT_GRAPH_MIB_2048_ROWS_256K, false },
		{ SPLIT_WIDEST_ROWS, DS41F_CONTEXT_MOST,
		  SPLIT_GRAPH_MIB_2048_ROWS, false },
		{ SPLIT_WIDEST_ROWS, DS41F_CONTEXT_MOST,
		  SPLIT_GRAPH_MIB_2048_ROWS + SPLIT_GRAPH_MIB_SECOND_THIN,
		  true }
	};
	for (size_t at = 0;
	     at < sizeof(graph_readings) / sizeof(graph_readings[0]); at++) {
		const uint64_t kept = ds41f_tp_thin_graph_bytes(
				       graph_readings[at].rows,
				       graph_readings[at].context,
				       graph_readings[at].second_thin),
			       most = (uint64_t)graph_readings[at].most_mib
				      << SPLIT_MIB_SHIFT;
		expect(kept >= most &&
			       kept - most <= most / SPLIT_GRAPH_SPARE_PART,
		       "the fit keeps a thin serve's step graphs, rounded up");
	}
	/* --tp_gather_balance=3 (with --tp_pool_chunk=1): every rank a part of the index scans, the wider ranks fewer
	 * slabs: the cards' launches as many in all as with quarters, not each card's */
	struct execution_program *weighted[SPLIT_PROGRAMS] = { 0 };
	balance_weighted = pool_chunk_alone = true;
	const bool weighted_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_WIDEST_ROWS, weighted);
	balance_weighted = pool_chunk_alone = false;
	expect(weighted_ready, "the joint programs with the weighted gather balance prepare");
	for (uint32_t index = 0; index < SPLIT_PROGRAMS && weighted_ready && pool_plain_ready; index++) {
		uint32_t plain_all = 0, weighted_all = 0, moved = 0;
		for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
			plain_all += pool_plain[index]->cards[card].launch_count;
			weighted_all += weighted[index]->cards[card].launch_count;
			moved += pool_plain[index]->cards[card].launch_count !=
				 weighted[index]->cards[card].launch_count;
			printf("program %" PRIu32 " card %" PRIu32 " weighted gather balance: launches %" PRIu32
			       " -> %" PRIu32 "\n", index, card, pool_plain[index]->cards[card].launch_count,
			       weighted[index]->cards[card].launch_count);
		}
		expect(plain_all == weighted_all && (index == 0) == (moved == 0),
		       "weighted gather balance: as many launches in all, the chunked programs' moved between cards");
	}
	/* the four prefill knobs of round 4 together (--tp_queries_piece, --tp_index_span, --dense_skinny_bf16=4,
	 * --tp_gather_balance=3 with --tp_pool_chunk=1): the programs prepare, the thin one as without them */
	struct execution_program *combined[SPLIT_PROGRAMS] = { 0 };
	queries_piece = index_span = balance_weighted = pool_chunk_alone = true;
	skinny_bf16 = SPLIT_SKINNY_BF16;
	const bool combined_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_WIDEST_ROWS, combined);
	queries_piece = index_span = balance_weighted = pool_chunk_alone = false;
	skinny_bf16 = 0;
	expect(combined_ready, "the joint programs with the four prefill knobs prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && combined_ready && pool_plain_ready; card++) {
		printf("card %" PRIu32 " the four knobs: launches %" PRIu32 " / %" PRIu32 " / %" PRIu32 "\n", card,
		       combined[0]->cards[card].launch_count, combined[1]->cards[card].launch_count,
		       combined[SPLIT_FULL]->cards[card].launch_count);
		expect(combined[0]->cards[card].launch_count == pool_plain[0]->cards[card].launch_count &&
			       combined[SPLIT_FULL]->cards[card].launch_count <
				       pool_plain[SPLIT_FULL]->cards[card].launch_count,
		       "the four knobs: the thin program as without them, the full one fewer launches");
	}
	/* --tp_core_compact_halves=1: the split halves' cores write wo_a's compact rows, two copies a split layer
	 * fewer */
	struct execution_program *halves_compact[SPLIT_PROGRAMS] = { 0 };
	core_compact_halves = true;
	const bool halves_compact_ready =
		programs_prepare(DS41F_SPLIT_JOINT, rings, true,
				 SPLIT_WIDEST_ROWS, halves_compact);
	/* and with the round's defaults beside it: mode 7, dead halves (trimmed), pool gather, at 2,048 and 1,024 rows
	 * */
	struct execution_program *compact_defaults[SPLIT_PROGRAMS] = { 0 },
				 *compact_wide[SPLIT_PROGRAMS] = { 0 };
	cone_behind = STEP_FULL_GRANULE_ROWS - DEAD_HALVES_MARGIN;
	rows_trimmed = pool_gather = true;
	const bool compact_defaults_ready =
		programs_prepare(DS41F_SPLIT_JOINT_DOWN, rings, true,
				 SPLIT_WIDEST_ROWS, compact_defaults) &&
		programs_prepare(DS41F_SPLIT_JOINT_DOWN, rings, true,
				 SPLIT_WIDE_ROWS, compact_wide);
	cone_behind = 0;
	rows_trimmed = pool_gather = false;
	core_compact_halves = false;
	expect(compact_defaults_ready, "core_compact_halves with mode 7, dead halves and pool gather prepares");
	/* --prefill_ladder_1536: a 1,536-row plan's programs (split halves of 768 rows) with mode 7, dead halves and
	 * pool
	 * gather prepare */
	struct execution_program *ladder_1536[SPLIT_PROGRAMS] = { 0 };
	cone_behind = STEP_FULL_GRANULE_ROWS - DEAD_HALVES_MARGIN;
	rows_trimmed = pool_gather = true;
	bool ladder_1536_ready =
		programs_prepare(DS41F_SPLIT_JOINT_DOWN, rings, true,
				 SPLIT_LADDER_1536_ROWS, ladder_1536);
	/* --prefill_ladder_fine: 1,792, 1,280 and 768-row plans alike (split halves of 896, 640 and 384 rows) */
	static const uint32_t fine_rows[] = { 1792u, 1280u, 768u };
	for (uint32_t fine = 0; fine < sizeof(fine_rows) / sizeof(fine_rows[0]); fine++) {
		struct execution_program *fine_set[SPLIT_PROGRAMS] = { 0 };
		ladder_1536_ready =
			programs_prepare(DS41F_SPLIT_JOINT_DOWN, rings, true,
					 fine_rows[fine], fine_set) &&
			ladder_1536_ready;
		for (uint32_t index = 0; index < SPLIT_PROGRAMS; index++)
			free(fine_set[index]);
	}
	cone_behind = 0;
	rows_trimmed = pool_gather = false;
	expect(ladder_1536_ready, "the 1,536, 1,792, 1,280 and 768-row programs prepare");
	expect(halves_compact_ready, "the joint programs with core_compact_halves prepare");
	for (uint32_t card = 0; card < SPLIT_CARDS && halves_compact_ready; card++)
		for (uint32_t index = 0; index < SPLIT_PROGRAMS; index++) {
			const uint32_t fewer = joint_widest[index]->cards[card].launch_count -
					       halves_compact[index]->cards[card].launch_count;
			printf("program %" PRIu32 " card %" PRIu32 " core_compact_halves: %" PRIu32 " launches fewer\n",
			       index, card, fewer);
			expect(index == 0 ? fewer == 0 : fewer != 0 && fewer % CORE_COMPACT_LAYER_LAUNCHES == 0,
			       "core_compact_halves: the thin program the same, two copies a split layer fewer");
		}
	expect(balanced_ready, "the joint programs with gather_balance and pool_chunk prepare");
	for (uint32_t index = 1; index < SPLIT_PROGRAMS && balanced_ready; index++)
		for (uint32_t card = 0; card < SPLIT_CARDS; card++) {
			printf("program %" PRIu32 " card %" PRIu32 " gather_balance + pool_chunk: launches %" PRIu32
			       " -> %" PRIu32 "\n", index, card, joint_widest[index]->cards[card].launch_count,
			       balanced[index]->cards[card].launch_count);
			expect(balanced[index]->cards[card].launch_count <
				       joint_widest[index]->cards[card].launch_count,
			       "gather_balance and pool_chunk: fewer launches on every card");
		}
	/* the hybrid map against the EXL3 map, the same recipe (joint down, 2,048 rows, the copy-engine rings) */
	struct execution_program *hybrid_exl3[SPLIT_PROGRAMS] = { 0 },
				 *hybrid_map[SPLIT_PROGRAMS] = { 0 };
	draft_layers = true;
	const bool exl3_prepared =
		programs_prepare(DS41F_SPLIT_JOINT_DOWN, rings, true,
				 SPLIT_WIDEST_ROWS, hybrid_exl3);
	hybrid = true;
	const bool hybrid_prepared =
		exl3_prepared &&
		programs_prepare(DS41F_SPLIT_JOINT_DOWN, rings, true,
				 SPLIT_WIDEST_ROWS, hybrid_map);
	hybrid = false;
	expect(hybrid_prepared,
	       "the hybrid map's thin, wide and full programs prepare and the driver takes them");
	for (uint32_t card = 0; hybrid_prepared && card < SPLIT_CARDS; card++) {
		const struct execution_program *const thin = hybrid_map[0],
						      *const exl3_thin =
							      hybrid_exl3[0];
		expect(named_launches(thin, card, "expert_gate_up_") ==
				       named_launches(exl3_thin, card,
						      "expert_gate_up_") +
					       HYBRID_ORIGINAL_LAYERS &&
			       named_launches(exl3_thin, card,
					      "exl3_tc_operands_short") ==
				       named_launches(thin, card,
						      "exl3_tc_operands_short") +
					       HYBRID_ORIGINAL_LAYERS &&
			       named_launches(thin, card,
					      "exl3_tc_operands_short_dk3") ==
				       HYBRID_SPLIT_LAYERS &&
			       named_launches(exl3_thin, card,
					      "exl3_tc_operands_short_d") == 0,
		       "the hybrid thin program: the original layers' routed experts the original kernels, the split "
		       "layers' the _dk3 operands");
		for (uint32_t index = 1; index < SPLIT_PROGRAMS; index++) {
			const uint32_t original_layers =
				index == SPLIT_FULL ?
					HYBRID_ORIGINAL_LAYERS :
					HYBRID_WIDE_ORIGINAL_LAYERS;
			const uint32_t split_layers =
				index == SPLIT_FULL ? HYBRID_SPLIT_LAYERS :
						      HYBRID_WIDE_SPLIT_LAYERS;
			expect(named_launches(hybrid_map[index], card,
					      "expert_ordered_wide_gate_up") ==
					       named_launches(
						       hybrid_exl3[index], card,
						       "expert_ordered_wide_gate_up") +
						       original_layers *
							       SPLIT_HALVES &&
				       named_launches(hybrid_map[index], card,
						      "exl3_tcp_down_") ==
					       named_launches(
						       hybrid_exl3[index], card,
						       "exl3_tcp_down_") -
						       original_layers &&
				       named_launches(hybrid_map[index], card,
						      "exl3_tcp_down_i640_dk3") +
						       named_launches(
							       hybrid_map[index],
							       card,
							       "exl3_tcp_down_i512_dk3") ==
					       split_layers,
			       "the hybrid wide and full programs: the original layers' halves by the ordered wide "
			       "kernels, no prefill TC call; the split layers' prefill calls by the _dk3 down rows");
		}
		printf("hybrid card %" PRIu32 ": thin launches %" PRIu32
		       " -> %" PRIu32 ", wide %" PRIu32 " -> %" PRIu32
		       ", split down rows %" PRIu32 "\n",
		       card, exl3_thin->cards[card].launch_count,
		       thin->cards[card].launch_count,
		       hybrid_exl3[1]->cards[card].launch_count,
		       hybrid_map[1]->cards[card].launch_count,
		       named_launches(hybrid_map[1], card,
				      "exl3_tcp_down_i640_dk3") +
			       named_launches(hybrid_map[1], card,
					      "exl3_tcp_down_i512_dk3"));
	}
	hybrid_tile_rows_check(rings);
	struct execution_program **const sets[] = {
		hybrid_exl3,	hybrid_map,
		whole,		split,
		engines,	cores,
		pipelined,	widest,
		drafted,	joint,
		joint_widest,	four_way,
		three_way,	balanced,
		balance_only,	balance_wide_only,
		mixed,		down_halves,
		tail_plain,	tail_forms,
		pool_plain,	pool_gathered,
		dead_wide,	dead_widest,
		dead_down,	first_whole,
		trimmed,	long_tail,
		ladder_256,	ladder_256_plain,
		pieces_queries, spans,
		weighted,	combined,
		halves_compact, compact_defaults,
		compact_wide,	ladder_1536,
		widest_tail,	widest_long,
		overlay_widest, overlay_long,
		overlay_short,	sets_widest,
		compact_widest, compact_short,
		compact_chunk,	apart_chunk,
		sets_short,	thin_forms,
		thin_least,	every_row,
		shared_rows
	};
	for (uint32_t set = 0; set < sizeof(sets) / sizeof(sets[0]); set++)
		for (uint32_t index = 0; index < SPLIT_PROGRAMS; index++)
			free(sets[set][index]);
	for (uint32_t card = 0; card < SPLIT_CARDS; card++)
		test_host_memory_backend.card_close(cards[card], SPLIT_WAIT_NS);
	flow_reads_check();
	printf("split_overlap_program_test %s\n", failures == 0 ? "passed" : "failed");
	return failures == 0 ? 0 : 1;
}
