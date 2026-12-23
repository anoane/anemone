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
 * Every wide and full program made here holds the data flow of its attention (flow_wrong): what a launch reads was
 * written behind what it is made from, so in the same layer; a full program without its last launch of qr does not. */
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_core_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state_records.h"
#include "models/deepseek_v41_flash/builder/ds41f_builder.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_hyper_connection_records.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan_records.h"
#include "engine/backend/copy_records.h"
#include "engine/library/bf16_linear/dense_linear_records.h"
#include "engine/library/bf16_linear/trunk_mma_records.h"
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "engine/library/block_scaled_linear/relaxed_linear_records.h"
#include "engine/library/tensor_parallel/tp_join_records.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/runtime/step/step.h"
#include "support/step_model_numbers.h"
#include "engine/program/program_attach.h"
#include "support/host_memory_backend.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"

#define SPLIT_CARDS DS41F_TP4_RANKS
#define SPLIT_CARD_BYTES 4096u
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

/* The data flow of a program's attention on one card. A TP card's launches are one segment, so the program does not
 * say where a layer ends. A site's first launch here writes its hidden rows; every row of the arrays below keeps
 * which launch wrote the hidden row it descends from, through the array it is made from, and a launch that reads the
 * row must find the hidden row of now. A row that a layer reads and does not write descends from the layer before's and
 * counts as wrong. Not held: a stage's compact rows (a rank's own heads and core output between wq_b, the joins and
 * wo_a), the exchanges' inboxes and the experts. A gather's rows of the compressor's products (--tp_pool_gather) are
 * taken as the peers' copies bring them: each card computes its own and copies them out. */
#define FLOW_ARRAYS 13u
#define FLOW_GRID_0 UINT32_MAX /* flow_access.rows_at: the launch's grid[0] */
#define FLOW_GRID_1 (UINT32_MAX - 1u) /* and its grid[1] */
#define FLOW_PACKED_IN_A_ROW 2u /* BF16 rows in a float32 one */
#define FLOW_CONTROL_PARTS 2u /* the control's writes of qr: those of a program's first half */
#define FLOW_AT(record, field) ((uint32_t)offsetof(struct record, field))

static const struct flow_array {
	enum ds41f_array array, made_from; /* itself: the hidden rows */
} flow_arrays[FLOW_ARRAYS] = {
	{ DS41F_ARRAY_HIDDEN, DS41F_ARRAY_HIDDEN },
	{ DS41F_ARRAY_QUERY_RANK, DS41F_ARRAY_HIDDEN },
	{ DS41F_ARRAY_WINDOW_INPUT, DS41F_ARRAY_HIDDEN },
	{ DS41F_ARRAY_QUERY_NORMED, DS41F_ARRAY_QUERY_RANK },
	{ DS41F_ARRAY_HEADS, DS41F_ARRAY_QUERY_NORMED },
	{ DS41F_ARRAY_QUERIES, DS41F_ARRAY_QUERY_NORMED },
	{ DS41F_ARRAY_ATTENTION_OUTPUT, DS41F_ARRAY_QUERIES },
	{ DS41F_ARRAY_INDEX_HEADS, DS41F_ARRAY_QUERY_NORMED },
	{ DS41F_ARRAY_INDEX_QUERIES, DS41F_ARRAY_INDEX_HEADS },
	{ DS41F_ARRAY_INDEX_WEIGHTS, DS41F_ARRAY_HIDDEN },
	{ DS41F_ARRAY_COMPRESSOR_KV, DS41F_ARRAY_HIDDEN },
	{ DS41F_ARRAY_LATENT, DS41F_ARRAY_COMPRESSOR_KV },
	{ DS41F_ARRAY_KEY_INPUT, DS41F_ARRAY_LATENT },
};

/* The arrays' bytes a row, of their own table (ds41f_tensors.h) */
#define FLOW_ROW_BYTES(array, row_bytes, fixed_bytes, holder, rows) [DS41F_ARRAY_##array] = (uint64_t)(row_bytes),
static const uint64_t flow_row_bytes[DS41F_ARRAY_COUNT] = { DS41F_ARRAYS(FLOW_ROW_BYTES) };
#undef FLOW_ROW_BYTES

/* The offsets of the kernels' records (functions whose names start with function) that name rows of those arrays; a
 * product's two ends name one of them or an array not held. */
#define FLOW_COUNTED(record, field) FLOW_AT(record, field), FLOW_AT(record, row_count)
static const struct flow_access {
	const char *function;
	uint32_t offset_at; /* the byte of the offset in the record */
	uint32_t rows_at; /* the byte of the row count, or FLOW_GRID_* */
	bool is_write;
} flow_accesses[] = {
	{ DS41F_KERNEL_HYPER_MIX_FINISH, FLOW_AT(ds41f_hyper_finish_arguments, hidden_offset), FLOW_GRID_1, true },
	{ DS41F_KERNEL_ATTENTION_PREPARE, FLOW_AT(ds41f_attention_prepare_arguments, query_rank_offset), FLOW_GRID_0,
	  false },
	{ DS41F_KERNEL_ATTENTION_PREPARE, FLOW_AT(ds41f_attention_prepare_arguments, window_input_offset), FLOW_GRID_0,
	  false },
	{ DS41F_KERNEL_ATTENTION_PREPARE, FLOW_AT(ds41f_attention_prepare_arguments, query_normed_offset), FLOW_GRID_0,
	  true },
	{ DS41F_KERNEL_ATTENTION_WINDOW, FLOW_AT(ds41f_attention_prepare_arguments, window_input_offset), FLOW_GRID_0,
	  false },
	{ DS41F_KERNEL_ATTENTION_QUERIES, FLOW_AT(ds41f_attention_queries_arguments, heads_offset), FLOW_GRID_1,
	  false },
	{ DS41F_KERNEL_ATTENTION_QUERIES, FLOW_AT(ds41f_attention_queries_arguments, index_heads_offset), FLOW_GRID_1,
	  false },
	{ DS41F_KERNEL_ATTENTION_QUERIES, FLOW_AT(ds41f_attention_queries_arguments, queries_offset), FLOW_GRID_1,
	  true },
	{ DS41F_KERNEL_ATTENTION_QUERIES, FLOW_AT(ds41f_attention_queries_arguments, index_queries_offset), FLOW_GRID_1,
	  true },
	{ DS41F_KERNEL_ATTENTION_COMPRESSOR, FLOW_AT(ds41f_attention_compressor_arguments, kv_offset), FLOW_GRID_0,
	  false },
	{ DS41F_KERNEL_ATTENTION_COMPRESSOR, FLOW_AT(ds41f_attention_compressor_arguments, latent_offset), FLOW_GRID_0,
	  true },
	{ DS41F_KERNEL_ATTENTION_KEY, FLOW_AT(ds41f_attention_key_arguments, key_input_offset), FLOW_GRID_0, false },
	{ DS41F_KERNEL_INDEX_SCAN, FLOW_COUNTED(ds41f_index_scan_arguments_record, queries_offset), false },
	{ DS41F_KERNEL_INDEX_SCAN, FLOW_COUNTED(ds41f_index_scan_arguments_record, weights_offset), false },
	{ DS41F_KERNEL_ATTENTION_CORE, FLOW_AT(ds41f_attention_core_arguments_record, queries_offset), FLOW_GRID_0,
	  false },
	{ DS41F_KERNEL_ATTENTION_CORE, FLOW_AT(ds41f_attention_core_arguments_record, output_offset), FLOW_GRID_0,
	  true },
	{ KERNEL_DENSE_LINEAR_STEM, FLOW_COUNTED(dense_linear_arguments, rows_offset), false },
	{ KERNEL_DENSE_LINEAR_STEM, FLOW_COUNTED(dense_linear_arguments, output_offset), true },
	{ TRUNK_MMA_WIDE_KERNEL, FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, values_offset), false },
	{ TRUNK_MMA_WIDE_KERNEL, FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, output_offset), true },
	{ KERNEL_ORDERED_WIDE_BFLOAT16_SMALL, FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, values_offset), false },
	{ KERNEL_ORDERED_WIDE_BFLOAT16_SMALL, FLOW_COUNTED(trunk_relaxed_bfloat16_arguments, output_offset), true },
	{ KERNEL_RELAXED_REDUCE, FLOW_COUNTED(trunk_relaxed_reduce_arguments, output_offset[0]), true },
	{ KERNEL_RELAXED_REDUCE, FLOW_COUNTED(trunk_relaxed_reduce_arguments, output_offset[1]), true },
	{ KERNEL_TP2_JOIN, FLOW_COUNTED(tp2_join_arguments, source_offset), false },
	{ KERNEL_TP2_JOIN, FLOW_COUNTED(tp2_join_arguments, output_offset), true },
};

/* Whether the launch takes the compressor's products packed as BF16 (a source of one row an entry), half the float32
 * row of their array */
static bool flow_is_packed(const struct kernel_launch *launch, const struct flow_access *access)
{
	struct ds41f_attention_compressor_arguments compressor;
	struct dense_linear_arguments dense;
	memcpy(&compressor, launch->argument, sizeof(compressor));
	memcpy(&dense, launch->argument, sizeof(dense));
	return strcmp(access->function, DS41F_KERNEL_ATTENTION_COMPRESSOR) == 0 ?
		       compressor.ratio == DS41F_DIRECT_RATIO :
		       dense.output_type == DENSE_BFLOAT16;
}

/* The entry of flow_arrays whose rows on the card hold offset, FLOW_ARRAYS for none */
static uint32_t flow_array_at(const struct ds41f_plan *plan, uint32_t card, uint64_t offset)
{
	uint32_t held = 0;
	for (; held < FLOW_ARRAYS; held++) {
		const enum ds41f_array array = flow_arrays[held].array;
		const uint64_t start = plan->cards[card].array_offset[array];
		if (start != PROGRAM_NOWHERE && offset >= start &&
		    offset < start + plan->limits.row_capacity * flow_row_bytes[array])
			break;
	}
	return held;
}

/* The reads of the card's launches that find rows of another hidden row (above), with no write of qr from launch
 * qr_end on; reads[] the launches that read each array. */
static uint32_t flow_wrong(const struct execution_program *program,
			   const struct ds41f_plan *plan, uint32_t card,
			   uint32_t qr_end, uint32_t reads[FLOW_ARRAYS])
{
	/* of each row, 1 + the launch that wrote its hidden row; 0: not written */
	static uint32_t hidden_of[DS41F_ARRAY_COUNT][SPLIT_WIDEST_ROWS];
	uint32_t wrong = 0;
	memset(hidden_of, 0, sizeof(hidden_of));
	memset(reads, 0, FLOW_ARRAYS * sizeof(reads[0]));
	for (uint32_t index = 0; index < program->cards[card].launch_count; index++) {
		const struct kernel_launch *const launch = &program->cards[card].launches[index];
		struct test_host_memory_backend_kernel kernel;
		struct exchange_copy_arguments copy;
		memcpy(&copy, launch->argument, sizeof(copy));
		const uint32_t copied = launch->kernel == BACKEND_COPY ?
						flow_array_at(plan, card, copy.source.offset) :
						FLOW_ARRAYS;
		if (copied < FLOW_ARRAYS && flow_arrays[copied].array == DS41F_ARRAY_COMPRESSOR_KV)
			memcpy(hidden_of[DS41F_ARRAY_COMPRESSOR_KV], hidden_of[DS41F_ARRAY_HIDDEN],
			       sizeof(hidden_of[DS41F_ARRAY_HIDDEN]));
		if (!test_host_memory_backend_kernel_of(card, launch->kernel, &kernel))
			continue;
		for (uint32_t at = 0; at < sizeof(flow_accesses) / sizeof(flow_accesses[0]); at++) {
			const struct flow_access *const access = &flow_accesses[at];
			uint64_t offset = 0;
			uint32_t row_count = 0;
			if (strncmp(kernel.function_name, access->function, strlen(access->function)) != 0)
				continue;
			memcpy(&offset, launch->argument + access->offset_at, sizeof(offset));
			const uint32_t held = flow_array_at(plan, card, offset);
			if (held == FLOW_ARRAYS ||
			    (access->is_write && index >= qr_end &&
			     flow_arrays[held].array == DS41F_ARRAY_QUERY_NORMED))
				continue;
			if (access->rows_at == FLOW_GRID_0 || access->rows_at == FLOW_GRID_1)
				row_count = launch->grid[access->rows_at == FLOW_GRID_0 ? 0 : 1];
			else
				memcpy(&row_count, launch->argument + access->rows_at, sizeof(row_count));
			const enum ds41f_array array = flow_arrays[held].array;
			const bool is_packed = array == DS41F_ARRAY_COMPRESSOR_KV && flow_is_packed(launch, access);
			const uint64_t row_bytes = flow_row_bytes[array] / (is_packed ? FLOW_PACKED_IN_A_ROW : 1u);
			const uint32_t first_row =
				(uint32_t)((offset - plan->cards[card].array_offset[array]) / row_bytes);
			const uint32_t end = first_row + row_count;
			bool holds = row_count != 0 && end <= SPLIT_WIDEST_ROWS;
			for (uint32_t row = first_row; row < end && holds; row++) {
				const uint32_t hidden = hidden_of[DS41F_ARRAY_HIDDEN][row];
				if (access->is_write)
					hidden_of[array][row] = array == DS41F_ARRAY_HIDDEN ?
									index + 1u :
									hidden_of[flow_arrays[held].made_from][row];
				else
					holds = hidden != 0 && hidden_of[array][row] == hidden;
			}
			reads[held] += access->is_write ? 0u : 1u;
			wrong += holds ? 0u : 1u;
		}
	}
	return wrong;
}

static uint64_t flow_reads[FLOW_ARRAYS]; /* the launches that read each array, of every program checked */
static uint64_t flow_unwritten; /* the wrong reads of the copies without the later writes of qr */

/* A wide or full program's attention holds on every card as made, and does not without the writes of qr of its second
 * half. */
static void flow_check(const struct execution_program *program,
		       const struct ds41f_tp2_program_description *build)
{
	for (uint32_t card = 0; card < program->card_count; card++) {
		const uint32_t launches = program->cards[card].launch_count;
		uint32_t reads[FLOW_ARRAYS];
		const uint32_t unwritten =
			flow_wrong(program, build->views[card], card, launches / FLOW_CONTROL_PARTS, reads);
		const uint32_t wrong = flow_wrong(program, build->views[card], card, launches, reads);
		for (uint32_t held = 0; held < FLOW_ARRAYS; held++)
			flow_reads[held] += reads[held];
		flow_unwritten += unwritten;
		if (wrong != 0)
			printf("split_overlap_program_test: card %" PRIu32 ", %" PRIu32 " rows: %" PRIu32
			       " reads of the attention's arrays find rows of a layer before\n",
			       card, program->row_count, wrong);
		expect(wrong == 0, "a program's attention reads what its own layer wrote");
		expect(unwritten != 0, "a program without its later writes of qr reads rows of a layer before");
	}
}

/* Every array held was read by some program (compact rows stand for the heads and the core's output in most, and a
 * balance may leave a card no scan), so no entry of flow_accesses has lost its kernel's name. */
static void flow_reads_check(void)
{
	uint64_t reads = 0;
	for (uint32_t held = 0; held < FLOW_ARRAYS; held++) {
		expect(flow_reads[held] != 0, "each array of the data flow is read by some program");
		reads += flow_reads[held];
	}
	printf("data flow of the wide and full programs: %" PRIu64 " reads; %" PRIu64
	       " wrong without the later writes of qr\n",
	       reads, flow_unwritten);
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
		if (kinds[index] != PROGRAM_THIN)
			flow_check(programs[index], &build);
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
	rotation = DS41F_EXL3_TC_ROTATION_LAYERS;
	struct execution_program *by_layer[SPLIT_PROGRAMS] = { 0 };
	const bool layers_ready = programs_prepare(
		DS41F_SPLIT_JOINT, rings, true, SPLIT_WIDEST_ROWS, by_layer);
	rotation = 0;
	expect(four_ready && three_ready && layers_ready,
	       "the rotated joint programs prepare");
	for (uint32_t index = 0; index < SPLIT_PROGRAMS && layers_ready;
	     index++) {
		for (uint32_t card = 0; card < SPLIT_CARDS; card++)
			expect(by_layer[index]->cards[card].launch_count ==
				       joint_widest[index]
					       ->cards[card]
					       .launch_count,
			       "rotated by layer: the unrotated launch count");
		free(by_layer[index]);
	}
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
	for (uint32_t card = 0; card < SPLIT_CARDS && spans_ready && pool_plain_ready; card++)
		for (uint32_t index = 0; index < SPLIT_PROGRAMS; index++) {
			const uint32_t fewer = pool_plain[index]->cards[card].launch_count -
					       spans[index]->cards[card].launch_count;
			printf("program %" PRIu32 " card %" PRIu32 " index_span: %" PRIu32 " launches fewer\n",
			       index, card, fewer);
			expect(index == 0 ? fewer == 0 :
				       fewer != 0 && fewer < pool_plain[index]->cards[card].launch_count,
			       "index_span: the thin program the same, fewer wide and full launches");
		}
	/* a longer context: a span's scores of fewer rows, so a chunk takes more scan launches and its step graph more
	 * memory, what ds41f_tp_thin_graph_bytes keeps by the context; the rotation adds no launch (by_layer above) */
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
					       (index == 0 ?
							launches ==
								shorter[index]
								       [card] :
							launches >
								shorter[index]
								       [card]),
				       "1M of context: the thin program's launches the same, more wide and full ones");
				shorter[index][card] = launches;
			}
			free(longer[index]);
		}
	}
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
