/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_fitq2_dense_program_test.c: the programs of a FITQ 2.0 map that gives the attention, the shared experts and the
 * n-gram projections too (--fitq2_dense=1; the test pack's DS41F_TEST_FITQ2_DENSE), on the host memory backend, on
 * five pipeline cards of both classes and on TP4, thin, wide and full, with the fast launches and the plain ones.
 *   - Every program is made: each dense launch's operands fit the array they are given, or the prepare refuses it.
 *   - Of a pipeline's thin and full programs every such matrix has its launches once; of a wide one, which ends in
 *     layer 20, some have. A step's fast shared gate and up are one launch of both.
 *   - Every product has its own operands launch right ahead of it in the chain, with its record: no call reads what
 *     another one left in the workspace. In both halves of a tensor split's chunk too (--tp_split_overlap=7), where
 *     each half writes operands, sums and outputs of its own rows alone; a rank's heads (wq_b), which have one place
 *     for both, are read before the other half writes them.
 *   - The heads' array holds wo_a's operands on a pipeline card: the last launch to write any byte a queries launch
 *     reads there is wq_b's product, never an operands launch. Shown failing once: wo_a's operands ahead of the
 *     queries.
 *   - A chunk's wide codes are laid out as cells on the CMPs of a pipeline, in the routed experts' workspace, chunks of
 *     1,024 and of 2,048 rows, maps whose routed experts end at layer 28, 32, 36 and 40: no launch between the cells
 *     and their product names an address there, and behind them every address is written before it is read, so that
 *     they lie over nothing that a launch still reads. Shown failing: a shared expert's hidden values written between
 *     the cells and their product, and cells between those and the down product. A prompt's cone is a step's row flags:
 *     it changes no launch.
 *   - A map that gives a part of them (--fitq2_dense=2; DS41F_TEST_FITQ2_NARROWER): the same, and a launch of an
 *     original matrix reads quantized rows made behind the last operands that lay over them. Shown failing: every
 *     launch that makes such rows left out in turn.
 *   - A program that is refused leaves its kind, rows, card, layer and the reason as text (common/refusal.h).
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/refusal.h"
#include "engine/library/block_scaled_linear/expert_relaxed_records.h"
#include "engine/library/block_scaled_linear/linear_records.h"
#include "engine/library/fitq2/fitq2_dense.h"
#include "engine/library/fitq2/fitq2_dense_fast_records.h"
#include "engine/library/fitq2/fitq2_dense_records.h"
#include "engine/library/fitq2/fitq2_moe_records.h"
#include "engine/library/moe/moe_dispatch_records.h"
#include "engine/library/tensor_parallel/tp_join_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_output_records.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state_records.h"
#include "models/deepseek_v41_flash/builder/ds41f_builder.h"
#include "models/deepseek_v41_flash/hyper_connection/ds41f_site_front_records.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/support/ds41f_program_fit.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"
#include "support/host_memory_backend.h"

#define CARDS DS41F_TEST_MODEL_V41_CARDS
#define SESSIONS 2u
#define REPORTED_BYTES (1ull << 40u)
#define CARD_BYTES 4096u
#define WAIT_NS 1000000000ull
#define STEP_FLOOR 0x1p-7f
#define CUT_BYTES 128u
#define REFUSED_LAYER 3u
#define REFUSED_LAYER_TEXT ", layer 3, behind the card's "
#define CHUNK_ROWS 1024u
#define HALF_ROWS 512u
#define TALL_CHUNK_ROWS 2048u
/* the first layer with original experts: inside the last CMP's layers, the PRO's first, inside the PRO's */
#define CMP_CUT 28u
#define PRO_FIRST 32u
#define PRO_CUT 36u
#define LAST_CMP (CARDS - 2u)
#define FRESH_RANGES 64u /* more than a card's launches write there apart */
#define DECIMAL 10
#define SLAB_ROWS 8u
#define LAYER_MATRICES \
	8u /* wq_a, wq_b, wkv, wo_a, wo_b and the shared w1, w3, w2 */
#define EVEN_LAYER_MATRICES 7u /* of a part: all but wq_a */
#define ODD_LAYER_MATRICES 6u /* all but wkv and wo_a */
#define NARROWER_MATRICES                             \
	((EVEN_LAYER_MATRICES + ODD_LAYER_MATRICES) * \
	 (DS41F_LAYERS / DS41F_TEST_FITQ2_NARROWER_PERIOD))
#define MAPS 2u /* every dense matrix from the folder, and a part */
#define HEAD_ROW_BYTES ((uint64_t)DS41F_HEAD_DIMS * sizeof(uint16_t))

struct program_case {
	enum program_kind kind;
	uint32_t rows;
};
static const struct program_case programs[] = { { PROGRAM_THIN, 1u },
						{ PROGRAM_THIN, SLAB_ROWS },
						{ PROGRAM_WIDE, CHUNK_ROWS },
						{ PROGRAM_FULL, CHUNK_ROWS } };
struct bytes {
	uint64_t first, end;
};

static int failures;
static struct device_card *cards[CARDS];
static struct card_description_record reported[CARDS];

static void expect(bool condition, const char *split,
		   const struct program_case *program, const char *what)
{
	if (!condition) {
		(void)printf("FAILED: %s, kind %u of %u rows: %s\n", split,
			     program == NULL ? 0u : (uint32_t)program->kind,
			     program == NULL ? 0u : program->rows, what);
		failures++;
	}
}

static bool begins(uint32_t card, const struct kernel_launch *launch,
		   const char *name)
{
	struct test_host_memory_backend_kernel kernel;
	return test_host_memory_backend_kernel_of(card, launch->kernel,
						  &kernel) &&
	       strncmp(kernel.function_name, name, strlen(name)) == 0;
}

static bool meet(struct bytes first, struct bytes second)
{
	return first.first < second.end && second.first < first.end &&
	       first.first < first.end && second.first < second.end;
}

enum dense_role { DENSE_NONE, DENSE_OPERANDS, DENSE_PRODUCTS, DENSE_PAIR };
/* A dense launch: what it is, its (first) record, and what it writes: a product's outputs, its operands or its parts'
 * sums */
struct dense_launch {
	enum dense_role role;
	bool is_fast, has_cells;
	struct fitq2_dense_record record;
	struct bytes output, scratch;
};

static struct bytes dense_output(const struct fitq2_dense_record *record)
{
	return (struct bytes){ record->output_offset,
			       record->output_offset +
				       (uint64_t)record->row_count *
					       record->outputs *
					       sizeof(uint16_t) };
}

static struct dense_launch dense_of(uint32_t card,
				    const struct kernel_launch *launch)
{
	struct dense_launch dense = { .role = DENSE_NONE };
	struct test_host_memory_backend_kernel kernel;
	if (!begins(card, launch, "fitq2_dense_") ||
	    !test_host_memory_backend_kernel_of(card, launch->kernel, &kernel))
		return dense;
	const char *const run = strstr(kernel.function_name, "_rows_");
	struct fitq2_dense_record *const record = &dense.record;
	/* a pair's record begins with gate's */
	memcpy(record, launch->argument, sizeof(*record));
	const uint64_t first = record->workspace_offset,
		       operands_end =
			       first + fitq2_dense_workspace_bytes(
					       (uint64_t)record->row_count *
						       record->segment_count,
					       record->inputs);
	dense.is_fast = run != NULL;
	if (begins(card, launch, "fitq2_dense_operands")) {
		dense.role = DENSE_OPERANDS;
		dense.has_cells = strstr(kernel.function_name, "_cells") !=
				  NULL;
		dense.scratch = (struct bytes){
			first,
			operands_end +
				fitq2_dense_counter_bytes(
					record->counter_count) +
				(dense.has_cells ? (uint64_t)record->inputs *
							   record->outputs :
						   0u)
		};
		return dense;
	}
	dense.role = strstr(kernel.function_name, "_pair") != NULL ?
			     DENSE_PAIR :
			     DENSE_PRODUCTS;
	dense.output = dense_output(record);
	const uint64_t run_rows =
		run == NULL ? 0u :
			      strtoul(run + strlen("_rows_"), NULL, DECIMAL);
	if (record->counter_count != 0) /* a counter a tile of a run */
		dense.scratch = (struct bytes){
			operands_end,
			operands_end +
				fitq2_dense_counter_bytes(
					record->counter_count) +
				(uint64_t)launch->grid[0] * launch->grid[1] *
					run_rows * FITQ2_DENSE_BLOCK *
					sizeof(int64_t)
		};
	return dense;
}

/* Whether what each queries launch reads of the heads was written last by a product. queries_out: their count */
static bool heads_are_whole(uint32_t card, const struct kernel_launch *launches,
			    uint32_t count, uint32_t *queries_out)
{
	bool is_whole = true;
	*queries_out = 0;
	for (uint32_t at = 0; at < count; at++) {
		if (!begins(card, &launches[at],
			    DS41F_KERNEL_ATTENTION_QUERIES))
			continue;
		struct ds41f_attention_queries_arguments record;
		memcpy(&record, launches[at].argument, sizeof(record));
		const struct bytes heads = {
			record.heads_offset,
			record.heads_offset + (uint64_t)launches[at].grid[1] *
						      record.heads_row_heads *
						      HEAD_ROW_BYTES
		};
		bool is_product = false;
		for (uint32_t before = at; before-- > 0;) {
			const struct dense_launch dense =
				dense_of(card, &launches[before]);
			is_product = meet(heads, dense.output);
			if (is_product || meet(heads, dense.scratch))
				break;
		}
		is_whole = is_whole && is_product;
		*queries_out += 1u;
	}
	return is_whole;
}

/* A card's first operands launch in the heads' array put ahead of the queries launch before it is found */
static bool order_is_seen(uint32_t card, const struct kernel_launch *launches,
			  uint32_t count)
{
	struct kernel_launch *const moved = malloc(count * sizeof(*moved));
	uint32_t queries = 0, queries_at = UINT32_MAX, ignored = 0;
	bool is_seen = false;
	for (uint32_t at = 0; moved != NULL && at < count && !is_seen; at++) {
		if (begins(card, &launches[at], DS41F_KERNEL_ATTENTION_QUERIES))
			queries_at = at;
		if (queries_at == UINT32_MAX ||
		    !begins(card, &launches[at], "fitq2_dense_operands"))
			continue;
		memcpy(moved, launches, count * sizeof(*moved));
		moved[queries_at] = launches[at];
		moved[at] = launches[queries_at];
		is_seen = heads_are_whole(card, launches, count, &queries) &&
			  !heads_are_whole(card, moved, count, &ignored);
	}
	free(moved);
	return is_seen;
}

/* Whether a launch between the two reads the outputs at offset: the queries, or a copy of the rows */
static bool is_read_between(uint32_t card, const struct kernel_launch *launches,
			    uint32_t first, uint32_t end, uint64_t offset)
{
	for (uint32_t at = first + 1u; at < end; at++) {
		struct ds41f_attention_queries_arguments queries;
		struct tp2_join_arguments copy;
		memcpy(&queries, launches[at].argument, sizeof(queries));
		memcpy(&copy, launches[at].argument, sizeof(copy));
		if ((begins(card, &launches[at],
			    DS41F_KERNEL_ATTENTION_QUERIES) &&
		     queries.heads_offset == offset) ||
		    (begins(card, &launches[at], KERNEL_TP2_JOIN) &&
		     copy.source_offset == offset))
			return true;
	}
	return false;
}

/* Whether the products at, of half a chunk, leave the other half's of the same matrix ahead of them whole: their
 * operands and sums apart, and their outputs too, or read before (a rank's wq_b, whose heads have one compact place) */
static bool halves_are_apart(uint32_t card,
			     const struct kernel_launch *launches, uint32_t at)
{
	const struct dense_launch own = dense_of(card, &launches[at]),
				  operands = dense_of(card, &launches[at - 1u]);
	for (uint32_t before = at; before-- > 1u;) {
		const struct dense_launch other =
			dense_of(card, &launches[before]);
		if (own.record.row_count == HALF_ROWS &&
		    other.role == DENSE_PRODUCTS &&
		    other.record.tiles_offset == own.record.tiles_offset)
			return !meet(operands.scratch,
				     dense_of(card, &launches[before - 1u])
					     .scratch) &&
			       (!meet(own.output, other.output) ||
				is_read_between(card, launches, before, at,
						other.record.output_offset));
	}
	return true;
}

/* The dense launches of a program: matrices by what multiplies them, and the products of half a chunk */
struct dense_counts {
	uint32_t products, fast, pairs, halves;
	uint32_t cells[CARDS]; /* a card's matrices laid out as cells */
	bool is_ordered; /* every product behind its own operands, a chunk's halves apart */
};

static struct dense_counts
dense_counts_of(const struct execution_program *program)
{
	struct dense_counts counts = { .is_ordered = true };
	for (uint32_t card = 0; card < program->card_count; card++) {
		const struct kernel_launch *const launches =
			program->cards[card].launches;
		uint32_t operands = 0, products = 0;
		for (uint32_t at = 0; at < program->cards[card].launch_count;
		     at++) {
			const struct dense_launch dense =
				dense_of(card, &launches[at]);
			operands += dense.role == DENSE_OPERANDS ? 1u : 0u;
			counts.cells[card] += dense.has_cells ? 1u : 0u;
			counts.pairs += dense.role == DENSE_PAIR ? 1u : 0u;
			if (dense.role != DENSE_PRODUCTS)
				continue;
			products++;
			counts.fast += dense.is_fast ? 1u : 0u;
			counts.halves +=
				dense.record.row_count == HALF_ROWS ? 1u : 0u;
			const bool is_ordered =
				at != 0 &&
				dense_of(card, &launches[at - 1u]).role ==
					DENSE_OPERANDS &&
				memcmp(launches[at - 1u].argument,
				       launches[at].argument,
				       sizeof(dense.record)) == 0 &&
				(launches[at].branch == LAUNCH_CHAIN ||
				 (launches[at].branch == LAUNCH_SIDE &&
				  launches[at - 1u].branch == LAUNCH_SIDE));
			const bool is_apart =
				at == 0 || halves_are_apart(card, launches, at);
			if (!is_ordered || !is_apart)
				(void)printf(
					"card %u, launch %u, %u x %u, %u rows, branches %u and %u: %s\n",
					card, at, dense.record.outputs,
					dense.record.inputs,
					dense.record.row_count,
					at == 0 ? 0u : launches[at - 1u].branch,
					launches[at].branch,
					is_ordered ? "over the other half" :
						     "without its operands");
			counts.is_ordered = counts.is_ordered && is_ordered &&
					    is_apart;
		}
		counts.is_ordered = counts.is_ordered && operands == products;
		counts.products += products;
	}
	return counts;
}

/* A chunk's cells on a pipeline: of a CMP's matrices alone, and inside the experts' workspace, where no
 * launch between the operands and their product writes: they follow each other (dense_counts_of) */
static void check_cells(const struct ds41f_plan *plan,
			const struct execution_program *program,
			const struct dense_counts *counts,
			const struct program_case *asked, const char *split)
{
	bool is_inside = true;
	uint32_t cells = 0;
	for (uint32_t card = 0; card < CARDS; card++) {
		const struct linear_range *const room =
			&plan->cards[card].fitq2_workspace;
		const struct program_card_record *const made =
			&program->cards[card];
		for (uint32_t at = 0; at < made->launch_count; at++) {
			const struct dense_launch dense =
				dense_of(card, &made->launches[at]);
			is_inside =
				is_inside &&
				(!dense.has_cells ||
				 (dense.scratch.first >= room->byte_offset &&
				  dense.scratch.end <=
					  room->byte_offset +
						  room->byte_count));
		}
		cells += counts->cells[card];
	}
	expect(is_inside, split, asked,
	       "cells lie in the routed experts' workspace");
	expect(counts->cells[CARDS - 1u] == 0, split, asked,
	       "the PRO's products decode for themselves");
	expect((cells != 0) == (asked->rows == CHUNK_ROWS && counts->fast != 0),
	       split, asked, "a chunk's wide codes are laid out as cells");
}

/* What the launches of a pipeline's chunk write in the pair arrays' bytes: the place of the address in their record,
 * and a row's bytes where others read from inside */
struct pair_writer {
	const char *kernel;
	size_t place;
	uint32_t row_bytes;
};
#define QUANTIZED(array)              \
	{ KERNEL_ACTIVATION_QUANTIZE, \
	  offsetof(struct activation_quantize_arguments, array##_offset), 0 }
#define HIDDEN_OF(kernel)                                        \
	{ kernel,                                                \
	  offsetof(struct expert_relaxed_wide_gate_up_arguments, \
		   hidden_offset),                               \
	  0 }
#define DOWN_OF(kernel)                                                       \
	{ kernel,                                                             \
	  offsetof(struct expert_relaxed_wide_down_arguments, output_offset), \
	  0 }
static const struct pair_writer pair_writers[] = {
	{ "fitq2_dense_operands",
	  offsetof(struct fitq2_dense_record, workspace_offset), 0 },
	{ "fitq2_chunk_operands",
	  offsetof(struct fitq2_moe_record, workspace_offset), 0 },
	{ DS41F_KERNEL_ATTENTION_QUERIES,
	  offsetof(struct ds41f_attention_queries_arguments, queries_offset),
	  0 },
	{ DS41F_KERNEL_ATTENTION_QUERIES,
	  offsetof(struct ds41f_attention_queries_arguments,
		   index_queries_offset),
	  DS41F_INDEX_QUERIES_ROW_BYTES },
	{ KERNEL_TRUNK_HIDDEN_VALUE,
	  offsetof(struct trunk_hidden_arguments, hidden_offset), 0 },
	QUANTIZED(codes),
	QUANTIZED(exponents),
	QUANTIZED(operands),
	HIDDEN_OF(KERNEL_EXPERT_ORDERED_WIDE_GATE_UP),
	HIDDEN_OF(KERNEL_EXPERT_ORDERED_WIDE_SMALL_GATE_UP),
	DOWN_OF(KERNEL_EXPERT_ORDERED_WIDE_DOWN),
	DOWN_OF(KERNEL_EXPERT_ORDERED_WIDE_SMALL_DOWN)
};

/* The next address in the range that a launch's record holds, from *place on */
static bool address_next(const struct kernel_launch *launch, struct bytes range,
			 size_t *place, uint64_t *address)
{
	for (; *place + sizeof(*address) <= launch->argument_byte_count;
	     *place += sizeof(*address)) {
		memcpy(address, launch->argument + *place, sizeof(*address));
		if (*address >= range.first && *address < range.end)
			return true;
	}
	return false;
}

/* The bytes a launch writes at an address its record holds at place, or none: then it reads there. A dense record names
 * the output in both its launches */
static struct bytes written_at(uint32_t card,
			       const struct kernel_launch *launch, size_t place,
			       uint64_t address)
{
	const struct dense_launch dense = dense_of(card, launch);
	if (dense.role != DENSE_NONE &&
	    place == offsetof(struct fitq2_dense_record, output_offset))
		return dense_output(&dense.record);
	for (size_t at = 0; at < sizeof(pair_writers) / sizeof(pair_writers[0]);
	     at++)
		if (pair_writers[at].place == place &&
		    begins(card, launch, pair_writers[at].kernel))
			return (struct bytes){
				address,
				address + 1u +
					(uint64_t)pair_writers[at].row_bytes *
						launch->grid[1]
			};
	return (struct bytes){ 0, 0 };
}

/* Whether a launch is one of those that share the experts' workspace: the walk knows what each of them writes. Any
 * other has no place in the cells' range, whoever wrote there last */
static bool shares_workspace(uint32_t card, const struct kernel_launch *launch)
{
	bool shares = begins(card, launch, "fitq2_");
	for (size_t at = 0; at < sizeof(pair_writers) / sizeof(pair_writers[0]);
	     at++)
		shares = shares ||
			 begins(card, launch, pair_writers[at].kernel);
	return shares;
}

/* The launches that make quantized rows; any other launch that names their place reads them there */
static const char *const row_makers[] = { KERNEL_ACTIVATION_QUANTIZE,
					  DS41F_KERNEL_SITE_FRONT_STEM,
					  DS41F_KERNEL_FFN_FRONT_STEM,
					  DS41F_KERNEL_ATTENTION_GROUPS_STEM };

/* Whether no launch reads quantized rows over which a folder's operands were written since they were made, the launch
 * at left_out taken as not there; its place in the launches is the count where none is left out */
static bool rows_are_whole(const struct ds41f_card *own, uint32_t card,
			   const struct kernel_launch *launches, uint32_t count,
			   uint32_t rows, uint32_t left_out)
{
	const uint64_t first = own->array_offset[DS41F_ARRAY_ROW_OPERANDS];
	const struct bytes operands = {
		first,
		first + (uint64_t)rows * DS41F_WIDEST_ROW * sizeof(uint16_t)
	};
	bool is_overwritten = false;
	for (uint32_t at = 0; at < count; at++) {
		const struct dense_launch dense = dense_of(card, &launches[at]);
		size_t place = 0;
		uint64_t address = 0;
		bool is_maker = false;
		is_overwritten =
			is_overwritten ||
			(at != left_out && meet(dense.scratch, operands));
		if (at == left_out || dense.role != DENSE_NONE ||
		    !address_next(&launches[at], operands, &place, &address))
			continue;
		for (size_t of = 0;
		     of < sizeof(row_makers) / sizeof(row_makers[0]); of++)
			is_maker = is_maker ||
				   begins(card, &launches[at], row_makers[of]);
		if (is_overwritten && !is_maker)
			return false;
		is_overwritten = false;
	}
	return true;
}

/* The launches of a card without which one would read a folder's operands as quantized rows */
static uint32_t rows_makers_needed(const struct ds41f_card *own, uint32_t card,
				   const struct kernel_launch *launches,
				   uint32_t count, uint32_t rows)
{
	uint32_t needed = 0;
	for (uint32_t at = 0; at < count; at++)
		needed += rows_are_whole(own, card, launches, count, rows, at) ?
				  0u :
				  1u;
	return needed;
}

/* Whether the cells that the launch at first lays lie over nothing another one reads: their product follows before any
 * launch names an address in their range, and behind it what is read there was written there since */
static bool cells_are_kept(uint32_t card, const struct kernel_launch *launches,
			   uint32_t count, uint32_t first)
{
	const struct dense_launch cells = dense_of(card, &launches[first]);
	struct bytes written[FRESH_RANGES];
	uint32_t written_count = 0, product = first + 1u;
	size_t place = 0;
	uint64_t address = 0;
	while (product < count &&
	       (place = 0, !address_next(&launches[product], cells.scratch,
					 &place, &address)))
		product++;
	const struct dense_launch reader =
		product < count ? dense_of(card, &launches[product]) : cells;
	if (reader.role != DENSE_PRODUCTS ||
	    memcmp(launches[product].argument, launches[first].argument,
		   sizeof(cells.record)) != 0)
		return false;
	for (uint32_t at = product + 1u; at < count; at++)
		for (place = 0; address_next(&launches[at], cells.scratch,
					     &place, &address);
		     place += sizeof(address)) {
			const struct bytes own =
				written_at(card, &launches[at], place, address);
			const struct bytes named = { address, address + 1u };
			bool is_fresh = false;
			for (uint32_t seen = 0;
			     seen < written_count && !is_fresh; seen++)
				is_fresh = meet(named, written[seen]);
			if ((own.end == 0 && !is_fresh) ||
			    !shares_workspace(card, &launches[at]))
				return false;
			if (own.end != 0 && !is_fresh) {
				if (written_count == FRESH_RANGES)
					return false;
				written[written_count++] = own;
			}
		}
	return true;
}

/* Whether the check fails with moved_count launches from first on put right behind the one at behind */
static bool move_is_seen(uint32_t card, const struct kernel_launch *launches,
			 uint32_t count, uint32_t first, uint32_t moved_count,
			 uint32_t behind)
{
	struct kernel_launch *const moved = malloc(count * sizeof(*moved));
	if (moved == NULL)
		return false;
	memcpy(moved, launches, count * sizeof(*moved));
	const uint32_t ahead = behind + 1u - first - moved_count;
	memcpy(moved + first, launches + first + moved_count,
	       ahead * sizeof(*moved));
	memcpy(moved + first + ahead, launches + first,
	       moved_count * sizeof(*moved));
	bool is_kept = true;
	for (uint32_t at = 0; at < count; at++)
		is_kept = is_kept && (!dense_of(card, &moved[at]).has_cells ||
				      cells_are_kept(card, moved, count, at));
	free(moved);
	return !is_kept;
}

/* Whether the check fails where the prefill cone behind the cells at first finds its picks at their first byte */
static bool stray_is_seen(uint32_t card, const struct kernel_launch *launches,
			  uint32_t count, uint32_t first)
{
	struct kernel_launch *const moved = malloc(count * sizeof(*moved));
	if (moved == NULL)
		return false;
	memcpy(moved, launches, count * sizeof(*moved));
	const struct bytes cells = dense_of(card, &launches[first]).scratch;
	uint32_t cone = first;
	while (cone < count &&
	       !begins(card, &moved[cone], KERNEL_ROUTER_WIDE_CONE))
		cone++;
	if (cone < count)
		memcpy(moved[cone].argument +
			       offsetof(struct router_wide_cone_arguments,
					picks_offset),
		       &cells.first, sizeof(cells.first));
	const bool is_kept = cells_are_kept(card, moved, count, first);
	free(moved);
	return cone < count && !is_kept;
}

/* Every card's cells of a chunk's full program; the planted orders on the first card, the cone's picks on the last
 * CMP */
static void check_cells_kept(const struct ds41f_plan *plan, uint32_t rows,
			     const char *split)
{
	const struct program_case asked = { PROGRAM_FULL, rows };
	struct execution_program *program = NULL;
	expect(ds41f_program_prepare(plan, &test_host_memory_backend, cards,
				     reported, asked.kind, rows,
				     &program) == STATUS_OK,
	       split, &asked, "the program is made");
	if (program == NULL)
		return;
	for (uint32_t card = 0; card < CARDS; card++) {
		const struct kernel_launch *const launches =
			program->cards[card].launches;
		const uint32_t count = program->cards[card].launch_count;
		uint32_t cells = 0, first = 0, last = 0, hidden = 0;
		bool is_kept = true;
		for (uint32_t at = 0; at < count; at++) {
			if (dense_of(card, &launches[at]).has_cells) {
				is_kept = is_kept &&
					  cells_are_kept(card, launches, count,
							 at);
				first = cells == 0 ? at : first;
				last = hidden == 0 ? at : last;
				cells++;
			}
			if (hidden == 0 && cells != 0 &&
			    begins(card, &launches[at],
				   KERNEL_TRUNK_HIDDEN_VALUE))
				hidden = at;
		}
		expect(is_kept, split, &asked,
		       "the cells lie over nothing a launch still reads");
		expect((cells != 0) == (card != CARDS - 1u), split, &asked,
		       "every CMP has cells");
		expect(card != LAST_CMP ||
			       (cells != 0 &&
				stray_is_seen(card, launches, count, first)),
		       split, &asked,
		       "a cone's picks over the cells are found");
		if (card != 0)
			continue;
		expect(hidden != 0, split, &asked,
		       "a shared expert behind the cells");
		expect(hidden != 0 &&
			       move_is_seen(card, launches, count, last,
					    FITQ2_DENSE_LAUNCHES, hidden),
		       split, &asked,
		       "cells between hidden values and their reader are found");
		expect(hidden != 0 && move_is_seen(card, launches, count,
						   last + 1u, 1u, hidden),
		       split, &asked,
		       "hidden values between cells and their product are found");
	}
	ds41f_program_destroy(program);
}

static void check_pipeline_program(const struct ds41f_plan *plan,
				   const struct program_case *asked,
				   const char *split, bool is_fast,
				   bool is_narrower)
{
	struct execution_program *program = NULL;
	const result_status status = ds41f_program_prepare(
		plan, &test_host_memory_backend, cards, reported, asked->kind,
		asked->rows, &program);
	expect(status == STATUS_OK, split, asked, "the program is made");
	if (status != STATUS_OK)
		return;
	expect(ds41f_test_program_fits(split, program), split, asked,
	       "every launch fits its card and covers its work");
	const struct dense_counts counts = dense_counts_of(program);
	uint32_t queries = 0, makers_needed = 0;
	bool is_whole = true, are_rows_whole = true;
	for (uint32_t card = 0; card < CARDS; card++) {
		uint32_t own = 0;
		is_whole = heads_are_whole(card, program->cards[card].launches,
					   program->cards[card].launch_count,
					   &own) &&
			   is_whole;
		queries += own;
		are_rows_whole =
			rows_are_whole(&plan->cards[card], card,
				       program->cards[card].launches,
				       program->cards[card].launch_count,
				       asked->rows,
				       program->cards[card].launch_count) &&
			are_rows_whole;
		if (is_narrower && asked->kind == PROGRAM_THIN)
			makers_needed += rows_makers_needed(
				&plan->cards[card], card,
				program->cards[card].launches,
				program->cards[card].launch_count, asked->rows);
	}
	const uint32_t every = is_narrower ?
				       NARROWER_MATRICES :
				       DS41F_LAYERS * LAYER_MATRICES +
					       (uint32_t)__builtin_popcountll(
						       DS41F_INDEX_LAYERS) +
					       (uint32_t)__builtin_popcountll(
						       DS41F_ENGRAM_LAYERS);
	expect(are_rows_whole, split, asked,
	       "an original matrix reads its own quantized rows");
	expect((makers_needed != 0) ==
		       (is_narrower && asked->kind == PROGRAM_THIN),
	       split, asked,
	       "a launch that made them is missed when it is left out");
	expect(counts.products != 0 &&
		       (asked->kind == PROGRAM_WIDE ||
			counts.products + FITQ2_DENSE_PAIR * counts.pairs ==
				every),
	       split, asked, "every dense matrix has its launches once");
	expect(counts.pairs == (is_fast && asked->kind == PROGRAM_THIN ?
					DS41F_LAYERS :
					0u),
	       split, asked, "a step's gate and up are one launch");
	expect(counts.is_ordered, split, asked,
	       "every product has its own operands ahead of it");
	expect(counts.fast == (is_fast ? counts.products : 0u), split, asked,
	       "the products are the ones asked for");
	check_cells(plan, program, &counts, asked, split);
	expect(is_whole && queries != 0, split, asked,
	       "no operands lie over heads that a queries launch still reads");
	if (asked->kind == PROGRAM_THIN)
		expect(order_is_seen(0, program->cards[0].launches,
				     program->cards[0].launch_count),
		       split, asked,
		       "operands ahead of the queries launch are found");
	ds41f_program_destroy(program);
}

/* A layer whose wq_a is cut short: the program is refused, and the kept text says which, where and by how much */
static void check_refusal(struct ds41f_plan *plan, const char *split)
{
	static const char *const parts[] = {
		"a thin program of 1 rows, card ", REFUSED_LAYER_TEXT,
		"a dense FITQ 2.0 matrix: the range of ",
		"the matrix holds 128 bytes"
	};
	struct execution_program *program = NULL;
	struct linear_range *const stored =
		&plan->layer_tensors[REFUSED_LAYER][DS41F_TENSOR_QUERY_DOWN]
			 .stored;
	const uint64_t whole = stored->byte_count;
	stored->byte_count = CUT_BYTES;
	refusal_clear();
	expect(ds41f_program_prepare(plan, &test_host_memory_backend, cards,
				     reported, programs[0].kind,
				     programs[0].rows,
				     &program) == STATUS_INVALID_ARGUMENT,
	       split, &programs[0], "a matrix cut short is refused");
	for (uint32_t part = 0; part < sizeof(parts) / sizeof(parts[0]); part++)
		expect(strstr(refusal_text(), parts[part]) != NULL, split,
		       &programs[0], refusal_text());
	stored->byte_count = whole;
}

/* A layer of original routed experts whose shared one, the map's, got no least step at load: no program that walks it
 * is made (a wide one ends ahead of the layers asked for here) */
static void check_no_step(struct ds41f_plan *plan, uint32_t layer,
			  const char *split)
{
	for (size_t at = 0; at < sizeof(programs) / sizeof(programs[0]); at++) {
		struct execution_program *program = NULL;
		if (programs[at].kind == PROGRAM_WIDE)
			continue;
		plan->fitq2_step_floor[layer] = 0.0f;
		refusal_clear();
		expect(ds41f_program_prepare(plan, &test_host_memory_backend,
					     cards, reported, programs[at].kind,
					     programs[at].rows, &program) ==
				       STATUS_INVALID_ARGUMENT &&
			       strstr(refusal_text(),
				      "has no least activation step") != NULL,
		       split, &programs[at],
		       "a shared expert without its least step is refused");
		plan->fitq2_step_floor[layer] = STEP_FLOOR;
	}
}

/* The map's plan on the five cards; both out for the caller to destroy */
static bool pipeline_plan(const struct pack_record *pack, uint32_t row_capacity,
			  const char *split, struct load_layout **layout_out,
			  struct ds41f_plan **plan_out)
{
	static uint32_t card_of_unit[DS41F_TEST_MODEL_V41_UNIT_COUNT];
	struct program_limits limits = { DS41F_CONTEXT_WITHOUT_CANDIDATES,
					 row_capacity,
					 SESSIONS,
					 STATE_WIDTH_16,
					 LINEAR_PROFILE_PRECISION,
					 LINEAR_ORDER_FIXED,
					 CMP_ORDER_REFERENCE,
					 0,
					 { { 0, 0 } } };
	DS41F_PP_EXL3_TC(limits) = 1u;
	ds41f_test_model_v41_five_cards(card_of_unit,
					DS41F_TEST_MODEL_V41_UNIT_COUNT, 0);
	const bool is_made =
		load_layout_create(pack, card_of_unit,
				   DS41F_TEST_MODEL_V41_UNIT_COUNT, CARDS,
				   layout_out) == STATUS_OK &&
		ds41f_plan_create(pack, *layout_out, &limits, plan_out) ==
			STATUS_OK;
	expect(is_made, split, NULL, "the plan is made");
	for (uint32_t layer = 0; is_made && layer < DS41F_LAYERS; layer++)
		(*plan_out)->fitq2_step_floor[layer] = STEP_FLOOR;
	return is_made;
}

static void check_pipeline(const struct pack_record *pack, bool is_fast,
			   bool is_narrower)
{
	const char *const split =
		is_narrower ? (is_fast ? "a pipeline, a part, fast launches" :
					 "a pipeline, a part, plain launches") :
			      (is_fast ? "a pipeline, fast launches" :
					 "a pipeline, plain launches");
	struct load_layout *layout = NULL;
	struct ds41f_plan *plan = NULL;
	const bool is_made =
		pipeline_plan(pack, CHUNK_ROWS, split, &layout, &plan);
	for (uint32_t at = 0;
	     is_made && at < sizeof(programs) / sizeof(programs[0]); at++)
		check_pipeline_program(plan, &programs[at], split, is_fast,
				       is_narrower);
	if (is_made)
		check_refusal(plan, split);
	ds41f_plan_destroy(plan);
	load_layout_destroy(layout);
}

/* The cells of maps whose routed experts are the original ones from a layer on: a part of a CMP's, all of the PRO's, a
 * part of them, none */
static bool check_cut_maps(struct ds41f_test_model_v41_change change)
{
	static const struct {
		uint32_t original_from;
		const char *split;
	} maps[] = { { CMP_CUT, "28 layers of experts" },
		     { PRO_FIRST, "32 layers of experts" },
		     { PRO_CUT, "36 layers of experts" },
		     { DS41F_LAYERS, "every layer's experts" } };
	const uint32_t value = change.value;
	for (size_t at = 0; at < sizeof(maps) / sizeof(maps[0]); at++) {
		struct pack_record *pack = NULL;
		struct load_layout *layout = NULL;
		struct ds41f_plan *plan = NULL;
		change.value = value | DS41F_TEST_FITQ2_ORIGINAL_FROM(
					       maps[at].original_from);
		if (ds41f_test_model_v41_pack_open(change, &pack) != STATUS_OK)
			return false;
		if (pipeline_plan(pack, TALL_CHUNK_ROWS, maps[at].split,
				  &layout, &plan)) {
			for (uint32_t program = 0;
			     program < sizeof(programs) / sizeof(programs[0]);
			     program++)
				check_pipeline_program(
					plan, &programs[program],
					maps[at].split, true,
					(value & DS41F_TEST_FITQ2_NARROWER) !=
						0);
			if (maps[at].original_from == CMP_CUT) {
				check_no_step(plan, CMP_CUT, "a CMP's layer");
				check_no_step(plan, PRO_FIRST,
					      "the PRO's layer");
			}
			check_cells_kept(plan, CHUNK_ROWS, maps[at].split);
			check_cells_kept(plan, TALL_CHUNK_ROWS, maps[at].split);
		}
		ds41f_plan_destroy(plan);
		load_layout_destroy(layout);
		pack_close(pack);
	}
	return true;
}

static void check_tensor_split(const struct pack_record *pack, bool is_fast,
			       bool is_narrower)
{
	const char *const split =
		is_narrower ? (is_fast ? "TP4, a part, fast launches" :
					 "TP4, a part, plain launches") :
			      (is_fast ? "TP4, fast launches" :
					 "TP4, plain launches");
	struct ds41f_tp2_model_description description = {
		.limits = { DS41F_CONTEXT_WITHOUT_CANDIDATES,
			    CHUNK_ROWS,
			    SESSIONS,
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
		.draft_layers = true,
		.replicated_embedding = true,
		.exl3_fast_products = true,
		.exl3_wide_entry = true,
		.exl3_tc_moe = true,
		.trunk_mma = true,
		.head_mma = true,
		.ordered_wide = true,
		.wide_exchange = DS41F_TP_EXCHANGE_CE_RINGS,
		.graph_branches = 1u,
		.split_overlap = DS41F_SPLIT_JOINT_DOWN,
		.chunk_core = true
	};
	memcpy(description.cards, reported,
	       DS41F_TP4_RANKS * sizeof(reported[0]));
	struct ds41f_tp2_model *model = NULL;
	struct ds41f_tp2_program_description build = { 0 };
	const bool is_made =
		ds41f_tp2_model_create(pack, &description, &model) ==
			STATUS_OK &&
		ds41f_tp2_model_program_description(model, &build) == STATUS_OK;
	expect(is_made, split, NULL, "the model is made");
	for (uint32_t card = 0; is_made && card < DS41F_TP4_RANKS; card++)
		for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
			model->views[card]->fitq2_step_floor[layer] =
				model->stages[card]
					->model->fitq2_step_floor[layer] =
					STEP_FLOOR;
	for (uint32_t at = 0;
	     is_made && at < sizeof(programs) / sizeof(programs[0]); at++) {
		struct execution_program *program = NULL;
		struct step_companion_program companions = { 0 };
		const bool is_ready =
			ds41f_tp_program_prepare(
				&build, &test_host_memory_backend, cards,
				reported, programs[at].kind, programs[at].rows,
				&program, &companions) == STATUS_OK;
		expect(is_ready, split, &programs[at], "the program is made");
		if (!is_ready)
			continue;
		expect(ds41f_test_program_fits(split, program), split,
		       &programs[at],
		       "every launch fits its card and covers its work");
		const struct dense_counts counts = dense_counts_of(program);
		expect(counts.is_ordered && counts.products != 0, split,
		       &programs[at],
		       "every product has its own operands ahead of it");
		bool are_rows_whole = true;
		uint32_t makers_needed = 0;
		for (uint32_t card = 0; card < DS41F_TP4_RANKS; card++) {
			const struct ds41f_card *const own =
				&model->views[card]->cards[card];
			const struct program_card_record *const made =
				&program->cards[card];
			are_rows_whole = rows_are_whole(own, card,
							made->launches,
							made->launch_count,
							programs[at].rows,
							made->launch_count) &&
					 are_rows_whole;
			if (is_narrower && programs[at].kind == PROGRAM_THIN)
				makers_needed += rows_makers_needed(
					own, card, made->launches,
					made->launch_count, programs[at].rows);
		}
		expect(are_rows_whole, split, &programs[at],
		       "an original matrix reads its own quantized rows");
		expect((makers_needed != 0) ==
			       (is_narrower &&
				programs[at].kind == PROGRAM_THIN),
		       split, &programs[at],
		       "a launch that made them is missed when it is left out");
		expect((counts.halves != 0) ==
			       (programs[at].rows == CHUNK_ROWS),
		       split, &programs[at], "a chunk runs in halves");
		expect(counts.pairs ==
			       (is_fast && programs[at].kind == PROGRAM_THIN ?
					DS41F_LAYERS * DS41F_TP4_RANKS :
					0u),
		       split, &programs[at],
		       "a step's gate and up are one launch");
		free(program);
	}
	ds41f_tp2_model_destroy(model);
}

int main(void)
{
	(void)setvbuf(stdout, NULL, _IOLBF,
		      0); /* a failure's line survives a sanitizer's stop */
	static const uint32_t values[MAPS] = {
		DS41F_TEST_FITQ2_DENSE,
		DS41F_TEST_FITQ2_DENSE | DS41F_TEST_FITQ2_NARROWER
	};
	struct pack_record *packs[MAPS] = { 0 }, *draft_packs[MAPS] = { 0 };
	bool is_ready = true;
	for (uint32_t map = 0; map < MAPS; map++) {
		const struct ds41f_test_model_v41_change change = {
			.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
			.value = values[map]
		};
		is_ready = is_ready &&
			   ds41f_test_model_v41_pack_open(
				   change, &packs[map]) == STATUS_OK &&
			   ds41f_test_model_v41_draft_pack_open(
				   change, &draft_packs[map]) == STATUS_OK;
	}
	const uint32_t fast_asked = ds41f_fitq2_fast;
	for (uint32_t is_fast = 0; is_ready && is_fast <= 1u; is_fast++) {
		ds41f_fitq2_fast = is_fast != 0 ? DS41F_FITQ2_FAST_ALL : 0u;
		test_host_memory_backend_reset(CARDS, CARD_BYTES);
		for (uint32_t card = 0; card < CARDS; card++) {
			const bool is_last = card == CARDS - 1u;
			reported[card].arithmetic_class =
				is_last ? ARITHMETIC_CLASS_SM_120_NATIVE :
					  ARITHMETIC_CLASS_SM_80;
			reported[card].memory_total_bytes =
				reported[card].memory_free_bytes =
					REPORTED_BYTES;
			test_host_memory_backend_set_arithmetic_class(
				card, is_last ? ARITHMETIC_CLASS_SM_120 :
						ARITHMETIC_CLASS_SM_80);
			is_ready = test_host_memory_backend.card_open(
					   card, CARD_BYTES, &cards[card]) ==
					   STATUS_OK &&
				   is_ready;
		}
		for (uint32_t map = 0; is_ready && map < MAPS; map++) {
			const struct ds41f_test_model_v41_change change = {
				.kind = DS41F_TEST_MODEL_V41_CHANGE_FITQ2,
				.value = values[map]
			};
			check_pipeline(packs[map], is_fast != 0, map != 0);
			if (is_fast != 0)
				is_ready = check_cut_maps(change);
			check_tensor_split(draft_packs[map], is_fast != 0,
					   map != 0);
		}
		for (uint32_t card = 0; card < CARDS; card++)
			if (cards[card] != NULL)
				test_host_memory_backend.card_close(cards[card],
								    WAIT_NS);
	}
	ds41f_fitq2_fast = fast_asked;
	expect(is_ready, "the map", NULL,
	       "the packs and the host cards are opened");
	for (uint32_t map = 0; map < MAPS; map++) {
		pack_close(packs[map]);
		pack_close(draft_packs[map]);
	}
	(void)printf("ds41f_fitq2_dense_program_test: %d failures\n", failures);
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
