/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The program holds no session addresses. Build the short lists of state
 * transfers anew from the committed slot and the absolute row position. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds41f_tp_row_internal.h"
#include "ds41f_tp_row_fold.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "engine/backend/copy_records.h"

#define RANKS DS41F_ROW_OWNERS
#define PIECE LINEAR_WIDE_MOST_ROWS
#define LAST DS41F_CANDIDATE_SOURCE
#define HALO_BYTES ((uint64_t)DS41F_WINDOW_BEHIND * DS41F_STATE_ROW_BYTES)
#define QUARTER_BYTES ((uint64_t)PIECE * DS41F_STATE_ROW_BYTES)
#define TRANSFERS \
	(3u * RANKS) /* wraps, pooled records, halos and the retained pair */
#define INPUT_LAUNCHES 2u /* embedding and rotation */
#define TRY(call)                                     \
	do {                                          \
		const result_status result_ = (call); \
		if (result_ != STATUS_OK)             \
			return result_;               \
	} while (0)

static const struct ds41f_row_weights *
weights(const struct ds41f_tp_row_run *run, uint32_t rank)
{
	return &run->model->row_attention->card[rank];
}
static const struct ds41f_card *layout(const struct ds41f_tp_row_run *run,
				       uint32_t rank)
{
	return &run->model->views[rank]->cards[rank];
}

static bool shared_keys(uint32_t layer)
{
	return (DS41F_KEY_SHARE_LAYERS & DS41F_BIT(layer)) != 0 && layer < LAST;
}
static uint64_t ring(const struct ds41f_tp_row_run *run, uint32_t rank,
		     uint32_t layer)
{
	return layout(run, rank)->ring_offset[layer] +
	       run->slot * DS41F_RING_SESSION_BYTES;
}
static uint64_t pool(const struct ds41f_tp_row_run *run, uint32_t rank,
		     uint32_t layer)
{
	return layout(run, rank)->pool_offset[layer] +
	       run->slot * run->model->views[rank]->pool_session_bytes[layer];
}
static uint64_t physical(const struct ds41f_tp_row_run *run, uint32_t rank,
			 uint32_t layer)
{
	return layout(run, rank)->key_tiles_offset[layer] +
	       run->slot * run->model->views[rank]->key_session_bytes[layer];
}
static uint64_t keys(const struct ds41f_tp_row_run *run, uint32_t rank,
		     uint32_t layer)
{
	return layer == LAST ?
		       physical(run, rank, layer) :
		       weights(run, rank)->dense_keys[layer].byte_offset;
}

struct transfers {
	uint32_t count;
	struct kernel_launch moves[TRANSFERS];
};
MUST_CHECK static result_status move(const struct ds41f_tp_row_run *run,
				     struct transfers *list, uint32_t r,
				     uint32_t to, uint64_t source,
				     uint64_t destination, uint64_t bytes)
{
	const uint64_t from_size = run->wide->cards[r].arena_byte_count,
		       to_size = run->wide->cards[to].arena_byte_count;
	if (list->count >= TRANSFERS || bytes > from_size ||
	    source > from_size - bytes || bytes > to_size ||
	    destination > to_size - bytes)
		return STATUS_INVALID_ARGUMENT;
	const struct exchange_copy_arguments args = {
		{ EXCHANGE_OWN_ARENA, source },
		{ r == to ? EXCHANGE_OWN_ARENA :
			    weights(run, r)->peers + to * sizeof(uint64_t),
		  destination },
		bytes
	};
	struct kernel_launch *const launch = &list->moves[list->count++];
	launch->kernel = BACKEND_COPY;
	launch->argument_byte_count = sizeof(args);
	memcpy(launch->argument, &args, sizeof(args));
	return STATUS_OK;
}

/* A shifted front keeps the last granule private to the last rank.
 * No ring transfer straddles the wrap. */
static MUST_CHECK result_status ring_copy(const struct ds41f_tp_row_run *run,
					  struct transfers *list,
					  uint32_t layer, uint32_t r,
					  uint32_t to, uint32_t first,
					  uint32_t rows)
{
	while (rows) {
		const uint32_t slot = first % DS41F_RING_SLOTS;
		const uint32_t remaining = DS41F_RING_SLOTS - slot;
		const uint32_t n = rows < remaining ? rows : remaining;
		const uint64_t offset = (uint64_t)slot * DS41F_STATE_ROW_BYTES;
		TRY(move(run, list, r, to, ring(run, r, layer) + offset,
			 ring(run, to, layer) + offset,
			 (uint64_t)n * DS41F_STATE_ROW_BYTES));
		first += n;
		rows -= n;
	}
	return STATUS_OK;
}

static MUST_CHECK result_status entry_copy(const struct ds41f_tp_row_run *run,
					   struct transfers *list,
					   uint32_t layer, uint32_t r,
					   uint32_t to, uint32_t start,
					   uint32_t rows)
{
	const uint32_t ratio = layer == LAST ? DS41F_DIRECT_RATIO :
					       DS41F_POOLED_RATIO;
	const uint64_t first = start / ratio;
	const uint64_t entries = (start + rows) / ratio - first;
	TRY(move(run, list, r, to,
		 keys(run, r, layer) + first * DS41F_KEY_BYTES,
		 keys(run, to, layer) + first * DS41F_KEY_BYTES,
		 entries * DS41F_KEY_BYTES));
	return move(run, list, r, to,
		    pool(run, r, layer) + first * DS41F_STATE_ROW_BYTES,
		    pool(run, to, layer) + first * DS41F_STATE_ROW_BYTES,
		    entries * DS41F_STATE_ROW_BYTES);
}

#define VECTOR_BYTES ((uint64_t)DS41F_HEAD_DIMS * sizeof(float))
#define PAIR_BYTES (DS41F_ATTENTION_SLOT_VECTORS * VECTOR_BYTES)
static const struct ds41f_row_pool *
pooled_append(const struct ds41f_tp_row_run *run, uint32_t rank, uint32_t layer)
{
	return run->rank[rank].pooled +
	       __builtin_popcountll(DS41F_KEY_SHARE_LAYERS &
				    (DS41F_BIT(layer) - 1u));
}

static uint64_t pair_slot(const struct ds41f_tp_row_run *run, uint32_t rank,
			  uint32_t layer, uint32_t position)
{
	const struct ds41f_attention_compressor_arguments *const c =
		&pooled_append(run, rank, layer)->compressor;
	return c->slots_offset + run->slot * c->slots_session_stride +
	       (position % DS41F_ATTENTION_COMPRESSOR_SLOTS) * PAIR_BYTES;
}

static MUST_CHECK result_status moved_publish(const struct ds41f_tp_row_run *run,
					      uint32_t r,
					      const struct ds41f_row_task *task)
{
	const uint32_t layer = task->layer, start = run->first + r * PIECE;
	const uint32_t end = run->first + run->rows;
	const uint32_t last = RANKS - 1u;
	const uint32_t live = r == last ? end - start : PIECE;
	const bool entries = shared_keys(layer) || layer == LAST;
	struct transfers list = { 0 };
	if (task->kind == DS41F_ROW_PUBLISH) {
		for (uint32_t j = 1; j < RANKS; ++j)
			TRY(ring_copy(run, &list, layer, r, (r + j) % RANKS,
				      start, live));
		/* Every reader has retired. The first rank still holds the
		 * previous generation in the unpublished interval. */
		if (!r) {
			TRY(ring_copy(run, &list, layer, r, last, end,
				      STEP_FULL_GRANULE_ROWS));
			if (entries)
				TRY(entry_copy(run, &list, layer, r, last, end,
					       STEP_FULL_GRANULE_ROWS));
		}
	} else {
		if (layer < LAST && r < last)
			TRY(ring_copy(run, &list, layer, r, r + 1u,
				      start + live - DS41F_WINDOW_BEHIND,
				      DS41F_WINDOW_BEHIND));
		if (entries)
			for (uint32_t j = 1; j < RANKS; ++j)
				TRY(entry_copy(run, &list, layer, r,
					       (r + j) % RANKS, start, live));
		/* All compressors have finished. Every long piece kept
		 * the same slot, so the final live pair replaces it. */
		if (shared_keys(layer) && r == last && end % DS41F_POOLED_RATIO)
			for (uint32_t j = 0; j < RANKS; ++j)
				TRY(move(run, &list, r, j,
					 weights(run, r)->workspace.byte_offset,
					 pair_slot(run, j, layer, end - 1u),
					 PAIR_BYTES));
	}
	return list.count ? run->backend->launch_run(run->rank[r].wire,
						     list.moves, list.count) :
			    STATUS_OK;
}

MUST_CHECK static result_status publish(const struct ds41f_tp_row_run *run,
					uint32_t r,
					const struct ds41f_row_task *task)
{
	struct transfers list = { 0 };
	const uint32_t l = task->layer, h = task->part;
	if (run->rows == DS41F_ROW_MOVED_ROWS)
		return moved_publish(run, r, task);
	if (task->kind == DS41F_ROW_PUBLISH) {
		const uint64_t start = r * QUARTER_BYTES;
		for (uint32_t j = 1; j < RANKS; j++) {
			const uint32_t peer = (r + j) % RANKS;
			TRY(move(run, &list, r, peer, ring(run, r, l) + start,
				 ring(run, peer, l) + start, QUARTER_BYTES));
		}
	} else {
		/* A3 ends where the preceding front ended. A0 can still be reading
		 * its old left edge. Stash A3 outside the head partials until B0
		 * appends, when every local A0 head is finished. */
		const uint32_t next = (r + 1u) % RANKS;
		const uint64_t edge = (r + 1u) * QUARTER_BYTES - HALO_BYTES;
		const uint64_t stash =
			weights(run, 0)->workspace.byte_offset +
			(uint64_t)RANKS * PIECE * DS41F_HIDDEN_ROW_BYTES;
		if (l < LAST &&
		    (next || (!h && run->rows == DS41F_ROW_FRONT_ROWS)))
			TRY(move(run, &list, r, next, ring(run, r, l) + edge,
				 next ? ring(run, next, l) + edge : stash,
				 HALO_BYTES));
		if (l < LAST && h && !r)
			TRY(move(run, &list, r, r, stash,
				 ring(run, r, l) + DS41F_RING_SESSION_BYTES -
					 HALO_BYTES,
				 HALO_BYTES));
		if (shared_keys(l) || l == LAST) {
			const uint32_t ratio = l == LAST ? DS41F_DIRECT_RATIO :
							   DS41F_POOLED_RATIO;
			const uint64_t first =
				(run->first + (h * RANKS + r) * PIECE) / ratio;
			const uint64_t entries = PIECE / ratio;
			for (uint32_t j = 1; j < RANKS; j++) {
				const uint32_t peer = (r + j) % RANKS;
				TRY(move(run, &list, r, peer,
					 keys(run, r, l) +
						 first * DS41F_KEY_BYTES,
					 keys(run, peer, l) +
						 first * DS41F_KEY_BYTES,
					 entries * DS41F_KEY_BYTES));
				TRY(move(run, &list, r, peer,
					 pool(run, r, l) +
						 first * DS41F_STATE_ROW_BYTES,
					 pool(run, peer, l) +
						 first * DS41F_STATE_ROW_BYTES,
					 entries * DS41F_STATE_ROW_BYTES));
			}
		}
	}
	return list.count ? run->backend->launch_run(run->rank[r].wire,
						     list.moves, list.count) :
			    STATUS_OK;
}

MUST_CHECK static result_status drain(const struct ds41f_tp_row_run *run,
				      bool both)
{
	for (uint32_t r = 0; r < RANKS; r++) {
		if (both)
			TRY(run->backend->launch_wait(run->rank[r].wire,
						      run->limit));
		TRY(run->backend->launch_wait(run->rank[r].main, run->limit));
	}
	return STATUS_OK;
}

/* The first odd row consumes the preceding even pair. Rank zero
 * already has it. Forward each other pair after the two projections
 * and keep the last live one outside the trailing scratch granule. */
static MUST_CHECK result_status odd_append(const struct ds41f_tp_row_run *run,
					   uint32_t layer)
{
	const uint32_t cut = DS41F_ROW_POOL_OPS - DS41F_ROW_POOL_END;
	for (uint32_t r = 0; r < RANKS; ++r) {
		const struct ds41f_row_pool *const record =
			pooled_append(run, r, layer);
		const struct ds41f_attention_compressor_arguments *const c =
			&record->compressor;
		const bool last = r + 1u == RANKS;
		const uint32_t to = last ? r : r + 1u;
		const uint32_t row =
			PIECE - 1u - (last ? STEP_FULL_GRANULE_ROWS : 0u);
		const uint64_t offset = row * VECTOR_BYTES;
		const uint64_t target =
			last ? weights(run, r)->workspace.byte_offset :
			       pair_slot(run, to, layer,
					 run->first + r * PIECE + row);
		struct transfers list = { 0 };
		TRY(run->backend->launch_run(run->rank[r].main, record->ops,
					     cut));
		TRY(move(run, &list, r, to, c->kv_offset + offset, target,
			 VECTOR_BYTES));
		TRY(move(run, &list, r, to, c->score_offset + offset,
			 target + VECTOR_BYTES, VECTOR_BYTES));
		TRY(run->backend->launch_run(run->rank[r].main, list.moves,
					     list.count));
	}
	TRY(drain(run, false));
	for (uint32_t r = 0; r < RANKS; ++r)
		TRY(run->backend->launch_run(run->rank[r].main,
					     pooled_append(run, r, layer)->ops +
						     cut,
					     DS41F_ROW_POOL_END));
	return STATUS_OK;
}

/* On a prefix hit reconstruct the private history from all four physical
 * shares. Save only this front's own tiles at the end of each group. */
MUST_CHECK static result_status tiles(const struct ds41f_tp_row_run *run,
				      uint32_t layer, bool refresh)
{
	const uint32_t divisor = DS41F_POOLED_RATIO * DS41F_KEYS_PER_TILE;
	/* Read the whole boundary tiles before updating a shifted interval,
	 * including the previous generation under the trailing scratch. */
	const uint32_t stride = divisor * RANKS;
	const uint32_t begin = run->first / stride;
	const uint32_t end = (run->first + run->rows + stride - 1u) / stride;
	const uint32_t loaded =
		run->rows == DS41F_ROW_MOVED_ROWS ?
			((run->first + PIECE * RANKS + stride - 1u) / stride) *
				RANKS :
			run->first / divisor;
	const uint32_t count = refresh ? loaded : end - begin;
	struct ds41f_row_tiles_arguments args = { .first_tile = refresh ? 0 :
									  begin,
						  .refresh = refresh };
	for (uint32_t r = 0; r < RANKS; r++)
		args.share[r] = physical(run, r, layer);
	for (uint32_t r = 0; r < RANKS; r++) {
		args.rank = r;
		args.peers = weights(run, r)->peers;
		args.dense = keys(run, r, layer);
		struct kernel_launch launch = {
			.kernel = run->rank[r].tiles,
			.grid = { count, 1, 1 },
			.block = { DS41F_ROW_TILE_THREADS, 1, 1 },
			.argument_byte_count = sizeof(args)
		};
		memcpy(launch.argument, &args, sizeof(args));
		TRY(run->backend->launch_run(run->rank[r].main, &launch, 1));
	}
	return STATUS_OK;
}

/* At a cut the worker scratch and both return planes are dead. The next
 * WIDE or BATCH is free to reuse everything except this private range. */
MUST_CHECK static result_status continuation(const struct ds41f_tp_row_run *run,
					     uint32_t end, bool save)
{
	uint32_t source = end;
	while (source && !shared_keys(source - 1u))
		source--;
	for (uint32_t r = 0; r < RANKS; r++) {
		const struct program_card_record *pc = run->wide->cards + r;
		const struct linear_range area = weights(run, r)->workspace;
		const uint64_t loc[] = {
			pc->streams_offset, pc->carried_pre_offset,
			source ? layout(run, r)->selection_offset[source - 1u] :
				 0
		};
		const uint32_t sizes[] = { DS41F_STREAMS_ROW_BYTES,
					   DS41F_SITE_ROW_BYTES,
					   DS41F_SELECTION_ROW_BYTES };
		struct transfers list = { 0 };
		uint64_t used = 0;
		for (uint32_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]);
		     i++) {
			const uint64_t bytes =
				(uint64_t)sizes[i] *
				(uint64_t)(run->rows == DS41F_ROW_FRONT_ROWS ?
						   DS41F_TP_SPLIT_MOST_ROWS :
						   PIECE);
			const uint64_t parked = area.byte_offset + used;
			if (used + bytes > area.byte_count || !source)
				return STATUS_UNSUPPORTED;
			TRY(move(run, &list, r, r, save ? loc[i] : parked,
				 save ? parked : loc[i], bytes));
			used += bytes;
		}
		TRY(run->backend->launch_run(run->rank[r].main, list.moves,
					     list.count));
	}
	return STATUS_OK;
}
static struct device_card *queue(const struct ds41f_row_rank *rank,
				 enum ds41f_row_task_kind kind)
{
	return ds41f_tp_row_wire(kind) ? rank->wire : rank->main;
}
MUST_CHECK static result_status group(struct ds41f_tp_row_run *run)
{
	const struct ds41f_row_schedule *plan =
		(run->rows == DS41F_ROW_FRONT_ROWS ? run->plan : run->single) +
		run->stage;
	const struct backend_operations *ops = run->backend;
	uint32_t i = 0;
	for (; i < plan->count; i++) {
		const struct ds41f_row_task *task = plan->tasks + i;
		if (task->kind == DS41F_ROW_SHARES)
			break;
		if (task->kind == DS41F_ROW_APPEND &&
		    run->rows == DS41F_ROW_MOVED_ROWS &&
		    (run->first % DS41F_POOLED_RATIO) &&
		    shared_keys(task->layer)) {
			if (task->after || task->part)
				return STATUS_INVALID_ARGUMENT;
			TRY(odd_append(run, task->layer));
			for (uint32_t r = 0; r < RANKS; ++r)
				TRY(ops->mark_record(run->rank[r].main, i));
			continue;
		}
		if (task->kind == DS41F_ROW_GATE && !task->part) {
			const uint32_t table = (uint32_t)__builtin_popcountll(
				DS41F_ENGRAM_LAYERS &
				(DS41F_BIT(task->layer) - 1u));
			TRY(run->supply.request(run->supply.context, table,
						STEP_TABLE_CONSUME));
		}
		for (uint32_t r = 0; r < RANKS; r++) {
			const struct ds41f_row_rank *rank = run->rank + r;
			struct device_card *stream = queue(rank, task->kind);
			if (task->after) {
				const uint32_t mark = task->after - 1u;
				/* A return reads only this worker's result and writes
				 * its own plane. The receiving fold waits for every sender. */
				const bool local = ds41f_prefill_row_waits &&
						   task->kind ==
							   DS41F_ROW_RETURN;
				for (uint32_t j = local ? r : 0u;
				     j < (local ? r + 1u : RANKS); j++)
					TRY(ops->mark_follow(
						stream,
						queue(run->rank + j,
						      plan->tasks[mark].kind),
						mark));
			}
			if (task->kind == DS41F_ROW_BORDER ||
			    task->kind == DS41F_ROW_PUBLISH)
				TRY(publish(run, r, task));
			else
				TRY(ops->graph_run(
					stream,
					rank->graph[task->kind][task->layer]
						   [task->part]));
			/* Even a rank with no border to send must publish a mark. */
			TRY(ops->mark_record(stream, i));
		}
	}
	/* Work already queued gives the host time to gather. Each NEXT
	 * request follows a completed stage containing that table's last reader. */
	if (!run->stage)
		TRY(run->supply.request(run->supply.context, 1u,
					STEP_TABLE_CURRENT));
	if (run->stage == 1u || run->stage + 1u == DS41F_ROW_STAGES)
		TRY(run->supply.request(run->supply.context,
					run->stage == 1u ? 0u : 1u,
					STEP_TABLE_NEXT));
	TRY(drain(run, true));
	for (; i < plan->count; i++)
		TRY(tiles(run, plan->tasks[i].layer, false));
	if (run->stage + 1u < DS41F_ROW_STAGES)
		TRY(continuation(
			run, (run->stage + 1u) * DS41F_ROW_STAGE_LAYERS, true));
	return drain(run, false);
}

/* The rows that a front of row_count writes, 0 where it may not begin at first. */
static uint32_t rows_written(uint32_t first, uint32_t row_count)
{
	switch (row_count) {
	case DS41F_ROW_FRONT_ROWS:
	case DS41F_ROW_SHORT_ROWS:
		return first % DS41F_ROW_SHORT_ROWS == 0 ? row_count : 0u;
	case DS41F_ROW_MOVED_ROWS:
		return first != 0 ? DS41F_ROW_SHORT_ROWS : 0u;
	default:
		return 0;
	}
}

result_status ds41f_tp_row_stage(struct ds41f_tp_row_run *run, uint32_t first,
				 uint32_t row_count, uint32_t slot,
				 uint32_t stage, bool refresh)
{
	const uint32_t written = rows_written(first, row_count);
	if (!run || !run->supply.request || slot >= RANKS ||
	    stage >= DS41F_ROW_STAGES || !written ||
	    first >= DS41F_CONTEXT_MOST || written > DS41F_CONTEXT_MOST - first)
		return STATUS_INVALID_ARGUMENT;
	if (stage && (stage != run->stage || slot != run->slot ||
		      row_count != run->rows || first != run->first))
		return STATUS_INVALID_ARGUMENT;
	if (!stage) {
		/* An abandoned partial front is never the predecessor of a hit. A
		 * moved one always takes the boundary tiles anew (tiles). */
		refresh = refresh || row_count == DS41F_ROW_MOVED_ROWS ||
			  !run->complete || run->slot != slot ||
			  run->first + run->rows != first;
		run->complete = false;
		run->slot = slot;
		run->first = first;
		run->rows = row_count;
		run->stage = 0;
		if (refresh && first) {
			for (uint32_t l = 0; l < LAST; l++)
				if (shared_keys(l))
					TRY(tiles(run, l, true));
			TRY(drain(run, false));
		}
	} else
		TRY(continuation(run, stage * DS41F_ROW_STAGE_LAYERS, false));
	/* WIDE starts with embedding then rotation. Rebuild rotation after
	 * every yield, preserving the restored residual on a continuation. */
	for (uint32_t r = 0; r < RANKS; r++) {
		const uint32_t skip = stage != 0;
		TRY(run->backend->launch_run(
			run->rank[r].main, run->wide->cards[r].launches + skip,
			INPUT_LAUNCHES - skip));
	}
	TRY(group(run));
	run->complete = ++run->stage == DS41F_ROW_STAGES;
	return STATUS_OK;
}

struct step_front_supply *ds41f_tp_row_supply(struct ds41f_tp_row_run *run)
{
	return &run->supply;
}
void ds41f_tp_row_destroy(struct ds41f_tp_row_run *run)
{
	if (!run)
		return;
	for (uint32_t r = 0; r < RANKS; r++)
		if (run->rank[r].wire &&
		    !run->backend->card_close(run->rank[r].wire, run->limit))
			(void)fprintf(
				stderr,
				"TP row copy queue failed to close on rank %u\n",
				r);
	free(run);
}
MUST_CHECK static result_status open_queues(struct ds41f_tp_row_run *run,
					    struct device_card *const *cards)
{
	const struct backend_operations *ops = run->backend;
	for (uint32_t s = 0; s < DS41F_ROW_STAGES; s++)
		if (!ds41f_tp_row_group_schedule(s, run->plan + s) ||
		    !ds41f_tp_row_single_schedule(s, run->single + s) ||
		    run->single[s].count > BACKEND_MAXIMUM_MARKS ||
		    run->plan[s].count > BACKEND_MAXIMUM_MARKS)
			return STATUS_UNSUPPORTED;
	for (uint32_t r = 0; r < RANKS; r++) {
		struct ds41f_row_rank *rank = run->rank + r;
		rank->main = cards[r];
		run->supply.offset[r] = weights(run, r)->table_rows.byte_offset;
		run->supply.table_bytes =
			weights(run, r)->table_rows.byte_count /
			(uint32_t)__builtin_popcountll(DS41F_ENGRAM_LAYERS);
		TRY(ops->kernel_prepare(
			cards[r], DS41F_ROW_FOLD_MODULE, DS41F_ROW_TILES_ENTRY,
			sizeof(struct ds41f_row_tiles_arguments),
			&rank->tiles));
		TRY(ops->queue_open(cards[r], BACKEND_QUEUE_LANE, &rank->wire));
		for (uint32_t j = 0; j < RANKS; j++)
			if (j != r)
				TRY(ops->peer_connect(
					rank->wire, cards[j], 0,
					weights(run, r)->peers +
						j * sizeof(uint64_t)));
	}
	return drain(run, true);
}
result_status
ds41f_tp_row_prepare(const struct ds41f_tp2_model *model,
		     const struct backend_operations *backend,
		     struct device_card *const *cards,
		     const struct card_description_record *descriptions,
		     const struct execution_program *wide, uint64_t limit,
		     struct ds41f_tp_row_run **out, uint32_t *stages)
{
	if (!model || !model->ready || !model->row_attention || !backend ||
	    !cards || !descriptions || !out || !stages || !wide ||
	    wide->kind != PROGRAM_WIDE || wide->card_count != RANKS ||
	    wide->row_count != DS41F_TP_SPLIT_MOST_ROWS ||
	    !ds41f_prefill_row_owners || !backend->queue_open ||
	    !backend->peer_connect || !backend->graph_capture ||
	    !backend->graph_run || !backend->mark_record ||
	    !backend->mark_follow)
		return STATUS_UNSUPPORTED;
	struct ds41f_tp_row_run *run = calloc(1, sizeof(*run));
	if (!run)
		return STATUS_OUT_OF_MEMORY;
	run->model = model;
	run->backend = backend;
	run->wide = wide;
	run->limit = limit;
	result_status status = open_queues(run, cards);
	if (status == STATUS_OK)
		status = ds41f_tp_row_record(run, cards, descriptions);
	if (status != STATUS_OK) {
		ds41f_tp_row_destroy(run);
		if (status == STATUS_BUSY_VALUE) {
			(void)fprintf(
				stderr,
				"TP row graph capacity exhausted, using ordinary prefill.\n");
			return STATUS_UNSUPPORTED;
		}
		return status;
	}
	*out = run;
	*stages = DS41F_ROW_STAGES;
	return STATUS_OK;
}
