/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Specialize the prepared WIDE templates. All addresses in a graph are
 * invariant across positions and sessions. The step views select the rows.
 * Decline other launch layouts before admitting any work. */
#include "ds41f_tp_program_internal.h"
#include "ds41f_tp_row_internal.h"
#include "ds41f_tp_row_piece.h"
#include "ds41f_tp_row_fold.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "engine/backend/copy_records.h"
#include "engine/library/tensor_parallel/tp_join_records.h"

#define RANKS DS41F_ROW_OWNERS
#define LAST DS41F_CANDIDATE_SOURCE
#define HALVES DS41F_CHUNK_HALVES
#define Q LINEAR_WIDE_MOST_ROWS
#define OWNER_LIMIT 1024u
#define GRAPH_LIMIT 256u
#define CE_SUM 2u
#define ROUTE_COUNT 4u
#define OP_PAIR 2u
#define TAIL_OPS 3u
#define TABLE_OPS 6u
#define TABLE_VALUE 3u
#define TABLE_KEY 4u
#define POOL_PREP 11u
#define POOL_ROTATE 3u
#define POOL_KEY 4u
#define POOL_SCAN 5u
#define WINDOW_CORE 3u
#define HANDOVER_OPS 5u
#define HANDOVER_KEY 4u
#define SPAN_OPS (DS41F_INDEX_SPLIT_LAUNCH_COUNT + OP_PAIR)

typedef struct kernel_launch launch;
struct recording {
	struct ds41f_tp_row_run *run;
	const struct ds41f_builder *builder;
	const struct ds41f_row_weights *weights;
	const struct program_card_record *pc;
	uint32_t rank, layer, count;
	uint64_t last_output;
	uint32_t scores, values;
	const launch *pairs[(LAST + 1u) * HALVES], *sums[LAST * HALVES],
		*adds[HALVES * OP_PAIR];
	const launch *mix, *finish;
	launch batch[GRAPH_LIMIT];
};

#define REQUIRE(expr)                              \
	do {                                       \
		if (!(expr))                       \
			return STATUS_UNSUPPORTED; \
	} while (0)
#define TRY(call)                                     \
	do {                                          \
		const result_status result_ = (call); \
		if (result_ != STATUS_OK)             \
			return result_;               \
	} while (0)
/* Launch arguments are byte records, with no struct alignment promise. */
static bool unpack(const launch *op, void *out, size_t bytes)
{
	if (op->argument_byte_count != bytes)
		return false;
	memcpy(out, op->argument, bytes);
	return true;
}
#define READ(op, obj) REQUIRE(unpack((op), &(obj), sizeof(obj)))
#define PUT(op) TRY(put(rec, (op), NULL, 0))
#define EMIT(op, obj) TRY(put(rec, (op), &(obj), sizeof(obj)))

MUST_CHECK static result_status put(struct recording *rec, const launch *src,
				    const void *arg, size_t bytes)
{
	REQUIRE(rec->count < GRAPH_LIMIT && !src->reply &&
		(!arg || src->argument_byte_count == bytes));
	launch *dst = rec->batch + rec->count++;
	*dst = *src;
	dst->branch = LAUNCH_CHAIN;
	if (arg)
		memcpy(dst->argument, arg, bytes);
	return STATUS_OK;
}
MUST_CHECK static result_status
capture(struct recording *rec, enum ds41f_row_task_kind kind, uint32_t part)
{
	struct ds41f_row_rank *rank = rec->run->rank + rec->rank;
	REQUIRE(part < RANKS && rec->count);
	const bool wire = ds41f_tp_row_wire(kind);
	for (uint32_t i = 0; i < rec->count; i++)
		REQUIRE((rec->batch[i].kernel == BACKEND_COPY) == wire);
	const uint32_t count = rec->count;
	rec->count = 0;
	return rec->run->backend->graph_capture(
		wire ? rank->wire : rank->main, rec->batch, count,
		&rank->graph[kind][rec->layer][part]);
}
MUST_CHECK static result_status anchors(struct recording *rec)
{
	const struct ds41f_builder *b = rec->builder;
	const struct program_card_record *pc = rec->pc;
	REQUIRE(pc->launch_count > OP_PAIR &&
		pc->launches[0].kernel == b->hyper.embed &&
		pc->launches[1].kernel == b->state.rotation);
	uint32_t pairs = 0, sums = 0, adds = 0;
	for (uint32_t i = 0; i < pc->launch_count; i++) {
		const launch *op = pc->launches + i;
		if (op->kernel == b->pair_product_kernel) {
			REQUIRE(pairs < (LAST + 1u) * HALVES);
			rec->pairs[pairs++] = op;
		}
		if (op->kernel == b->tensor_ce_kernels[CE_SUM]) {
			REQUIRE(sums < LAST * HALVES);
			rec->sums[sums++] = op;
		}
		if (op->kernel == b->engram.add) {
			REQUIRE(adds < HALVES * OP_PAIR);
			rec->adds[adds++] = op;
		}
	}
	REQUIRE(pairs == (LAST + 1u) * HALVES && sums == LAST * HALVES &&
		adds == HALVES * OP_PAIR);
	return STATUS_OK;
}

/* The last worker may run while A1 returns from the original output.
 * The upper end of parking is free until both streams drain. Attention
 * and its cross-half halo occupy the opposite end during the next append. */
static uint64_t private_output(const struct recording *rec)
{
	const struct linear_range area = rec->weights->workspace;
	return area.byte_offset + area.byte_count -
	       (uint64_t)DS41F_TP_SPLIT_MOST_ROWS * DS41F_HIDDEN_ROW_BYTES;
}
/* Translate each remote address word to the copy queue's replica slot. */
MUST_CHECK static result_status transfer(struct recording *rec, const launch *v,
					 uint32_t count, bool returning,
					 uint32_t wave)
{
	const struct ordered_push_arguments *from =
		&rec->run->model->stages[rec->rank]
			 ->channels[returning]
			 .collective.arguments;
	for (uint32_t j = 0; j < count; j++) {
		struct exchange_copy_arguments args;
		READ(v + j, args);
		REQUIRE(args.source.address_word_offset == EXCHANGE_OWN_ARENA &&
			args.byte_count);
		const uint32_t peer =
			(rec->rank + 1u + j / (returning ? 1u : OP_PAIR)) %
			RANKS;
		if (peer != rec->rank) {
			REQUIRE(args.destination.address_word_offset ==
				from->peer_table_offset +
					offsetof(struct ordered_collective_peer,
						 arena_address) +
					peer * sizeof(struct ordered_collective_peer));
			args.destination.address_word_offset =
				rec->weights->peers + peer * sizeof(uint64_t);
		} else
			REQUIRE(args.destination.address_word_offset ==
				EXCHANGE_OWN_ARENA);
		if (ds41f_prefill_row_waits && returning &&
		    wave + 1u == RANKS) {
			const uint64_t stripe =
				(uint64_t)DS41F_TP_SPLIT_MOST_ROWS / RANKS *
				DS41F_HIDDEN_ROW_BYTES;
			REQUIRE(args.source.offset ==
					rec->last_output + peer * stripe &&
				args.byte_count == stripe);
			args.source.offset =
				private_output(rec) + peer * stripe;
		}
		EMIT(v + j, args);
		if (!j && returning &&
		    ds41f_tp_row_return_split(rec->layer, wave))
			TRY(capture(rec, DS41F_ROW_RETURN, wave));
	}
	return STATUS_OK;
}
MUST_CHECK static result_status exchanges(struct recording *rec, uint32_t count)
{
	const launch *v = rec->finish;
	uint32_t at = HALVES * (1u + ROUTE_COUNT), requests = 0, returns = 0,
		 workers = 0;
	REQUIRE(count >= at + TAIL_OPS);
	while (at < count - TAIL_OPS) {
		if (v[at].kernel == BACKEND_COPY) {
			const uint32_t first = at;
			while (at < count && v[at].kernel == BACKEND_COPY)
				at++;
			REQUIRE(at + OP_PAIR <= count &&
				(at - first == RANKS ||
				 at - first == RANKS * OP_PAIR));
			const bool returning = at - first == RANKS;
			TRY(transfer(rec, v + first, at - first, returning,
				     returns));
			if (returning) {
				const bool split = ds41f_tp_row_return_split(
					rec->layer, returns);
				TRY(capture(rec,
					    split ? DS41F_ROW_RETURN_REST :
						    DS41F_ROW_RETURN,
					    returns++));
			} else
				TRY(capture(rec, DS41F_ROW_REQUEST,
					    requests++));
			at += OP_PAIR; /* events replace ready and done */
		} else {
			REQUIRE(v[at].branch == LAUNCH_RESUME);
			while (at < count && v[at].branch != LAUNCH_JOIN)
				PUT(v + at++);
			REQUIRE(at < count &&
				v[at].kernel ==
					rec->builder->tensor_join_kernel);
			if (ds41f_prefill_row_waits && workers + 1u == RANKS) {
				struct tp2_join_arguments join;
				READ(v + at, join);
				REQUIRE(!join.output_slot_stride &&
					join.row_count ==
						DS41F_TP_SPLIT_MOST_ROWS &&
					join.output_row_stride == DS41F_HIDDEN);
				rec->last_output = join.output_offset;
				join.output_offset = private_output(rec);
				REQUIRE(join.output_offset >=
					rec->weights->workspace.byte_offset +
						(uint64_t)RANKS * Q *
							DS41F_HIDDEN_ROW_BYTES +
						(uint64_t)DS41F_WINDOW_BEHIND *
							DS41F_STATE_ROW_BYTES);
				EMIT(v + at, join);
				at++;
			} else
				PUT(v + at++);
			TRY(capture(rec, DS41F_ROW_WORK, workers++));
		}
	}
	REQUIRE(requests == RANKS && returns == RANKS && workers == RANKS &&
		at + TAIL_OPS == count);
	struct ds41f_row_fold_arguments base;
	READ(v + at, base);
	for (uint32_t h = 0; h < HALVES; h++) {
		struct ds41f_row_fold_arguments fold = base;
		fold.parts += (uint64_t)h * Q * DS41F_HIDDEN_ROW_BYTES;
		fold.output += (uint64_t)h * Q * DS41F_HIDDEN_ROW_BYTES;
		struct ds41f_hyper_post_arguments post;
		READ(v + at + 1u + h, post);
		REQUIRE(post.output_offset == fold.output);
		EMIT(v + at, fold);
		rec->batch[rec->count - 1u].grid[1] = Q;
		PUT(v + at + 1u + h);
		TRY(capture(rec, DS41F_ROW_FOLD_POST, h));
	}
	return STATUS_OK;
}
MUST_CHECK static result_status table(struct recording *rec, uint32_t h)
{
	const uint32_t l = rec->layer;
	if (!(DS41F_ENGRAM_LAYERS & DS41F_BIT(l)))
		return STATUS_OK;
	const uint32_t index = (uint32_t)__builtin_popcountll(
		DS41F_ENGRAM_LAYERS & (DS41F_BIT(l) - 1u));
	const launch *add = rec->adds[HALVES * index + h];
	REQUIRE(add - rec->pc->launches >= TABLE_OPS &&
		(add - TABLE_OPS)->kernel == rec->builder->engram.values &&
		(add - OP_PAIR)->kernel == rec->builder->engram.own_gate);
	struct ds41f_engram_add_arguments args;
	READ(add, args);
	struct ds41f_engram_values_arguments values;
	READ(add - TABLE_OPS, values);
	const uint64_t table_bytes = rec->run->supply.table_bytes;
	const uint64_t relative =
		table_bytes * index + h * (table_bytes / HALVES);
	REQUIRE(values.rows_offset == rec->pc->engram_rows_offset + relative &&
		relative + table_bytes / HALVES <=
			rec->weights->table_rows.byte_count);
	values.rows_offset = rec->weights->table_rows.byte_offset + relative;
	EMIT(add - TABLE_OPS, values);
	PUT(add - TABLE_OPS + 1);
	struct trunk_relaxed_quantized_arguments key, value;
	READ(add - TABLE_KEY, key);
	READ(add - TABLE_VALUE, value);
	REQUIRE(value.output_offset[0] == args.addend_offset);
	PUT(add - TABLE_VALUE);
	for (uint32_t i = 0; i < RANKS; i++) {
		struct ds41f_engram_own_gate_arguments gate;
		READ(add - OP_PAIR, gate);
		REQUIRE(gate.gates_offset == args.gates_offset &&
			gate.gate_rows == args.gate_rows);
		REQUIRE(ds41f_tp_row_gate_bind(rec->weights, l, i, &key,
					       &gate));
		EMIT(add - TABLE_KEY, key);
		EMIT(add - OP_PAIR, gate);
	}
	PUT(add);
	return capture(rec, DS41F_ROW_GATE, h);
}

MUST_CHECK static result_status selection(struct recording *rec,
					  const launch *v, const launch *end)
{
	const struct ds41f_index_scan_kernels *scan_kernels =
		&rec->builder->scan;
	const struct ds41f_card *layout =
		&rec->run->model->views[rec->rank]->cards[rec->rank];
	for (uint32_t row = 0; row < Q; row += DS41F_SPAN_ROWS, v += SPAN_OPS) {
		REQUIRE(end - v >= SPAN_OPS &&
			v->kernel == scan_kernels->span_scan &&
			(v + SPAN_OPS - 1)->kernel == scan_kernels->picks);
		struct ds41f_index_scan_arguments_record scan;
		struct ds41f_index_split_arguments split;
		READ(v, scan);
		READ(v + 1, split);
		REQUIRE(scan.row_first == row &&
			ds41f_tp_row_scan_bind(
				rec->weights, rec->layer,
				layout->array_offset[DS41F_ARRAY_GROUPS], &scan,
				&split));
		EMIT(v, scan);
		for (uint32_t j = 1; j <= DS41F_INDEX_SPLIT_LAUNCH_COUNT; j++) {
			REQUIRE(v[j].kernel ==
				scan_kernels->span_split[j - 1u]);
			EMIT(v + j, split);
		}
	}
	return STATUS_OK;
}
/* Place the second result in unused parking. The halo follows the four
 * projection partials and the previous B1 may still occupy the far end. */
static uint64_t second_values(const struct recording *rec)
{
	return private_output(rec) -
	       (uint64_t)Q * DS41F_STEP_CORE_HEADS * DS41F_STATE_ROW_BYTES;
}

MUST_CHECK static result_status
paired_core(struct recording *rec, const launch *core, uint32_t first_head)
{
	struct ds41f_attention_core_arguments_record scores;
	struct ds41f_attention_pair_arguments values;
	READ(core, scores);
	READ(core + 1, values.core);
	REQUIRE(core->kernel == rec->builder->core.attention_core_rank_scores &&
		core[1].kernel ==
			rec->builder->core.attention_core_rank_values &&
		scores.heads_per_block == DS41F_STEP_CORE_HEADS &&
		scores.output_row_heads == DS41F_STEP_CORE_HEADS &&
		!scores.step_row_first && core->grid[0] == Q &&
		core[1].grid[0] == Q &&
		memcmp(&scores, &values.core, sizeof(scores)) == 0);
	scores.first_head = first_head;
	scores.heads_per_block = DS41F_ATTENTION_PAIR_HEADS;
	values.core = scores;
	values.second_output_offset = second_values(rec);
	REQUIRE(values.second_output_offset >=
		rec->weights->workspace.byte_offset +
			(uint64_t)RANKS * Q * DS41F_HIDDEN_ROW_BYTES +
			(uint64_t)DS41F_WINDOW_BEHIND * DS41F_STATE_ROW_BYTES);
	launch op = core[0];
	op.kernel = rec->scores;
	op.dynamic_shared_byte_count = DS41F_ATTENTION_PAIR_SCORES_BYTES;
	EMIT(&op, scores);
	op = core[1];
	op.kernel = rec->values;
	op.block[0] = DS41F_ATTENTION_PAIR_VALUE_THREADS;
	op.dynamic_shared_byte_count = DS41F_ATTENTION_PAIR_VALUES_BYTES;
	op.argument_byte_count = sizeof(values);
	EMIT(&op, values);
	return STATUS_OK;
}

MUST_CHECK static result_status attention(struct recording *rec, uint32_t h)
{
	const uint32_t l = rec->layer, piece = HALVES * l + h;
	const struct ds41f_builder *b = rec->builder;
	const launch *a = rec->pairs[piece], *s = rec->sums[piece];
	const bool pooled = (DS41F_KEY_SHARE_LAYERS & DS41F_BIT(l)) != 0;
	REQUIRE(s - a > (pooled ? POOL_PREP + POOL_ROTATE + POOL_SCAN :
				  OP_PAIR + OP_PAIR));
	TRY(table(rec, h));
	PUT(rec->mix + (size_t)OP_PAIR * h);
	PUT(rec->mix + (size_t)OP_PAIR * h + 1);
	PUT(a);
	if (pooled) {
		for (uint32_t j = 0; j < RANKS; j++)
			for (uint32_t k = 1; k <= OP_PAIR; k++) {
				struct dense_linear_arguments part;
				READ(a + k, part);
				REQUIRE(ds41f_tp_row_pool_part(&part, rec->rank,
							       j));
				EMIT(a + k, part);
			}
	}
	const launch *prep = a + (pooled ? POOL_PREP : 1u);
	const launch *query = prep + (pooled ? 1u : OP_PAIR);
	const launch *rotate = query + (pooled ? POOL_ROTATE : 1u);
	REQUIRE(prep->kernel == b->state.prepare &&
		rotate->kernel == b->state.queries &&
		rotate[1].kernel == b->state.window);
	PUT(prep);
	PUT(rotate + 1);
	if (pooled) {
		struct ds41f_attention_key_arguments key;
		REQUIRE(rotate[OP_PAIR].kernel == b->state.compressor &&
			rotate[POOL_KEY].kernel == b->state.key);
		PUT(rotate + OP_PAIR);
		PUT(rotate + POOL_KEY - 1);
		READ(rotate + POOL_KEY, key);
		REQUIRE(ds41f_tp_row_key_bind(rec->weights, l, &key));
		EMIT(rotate + POOL_KEY, key);
		if (!h) {
			/* The moved front may start on the second member of a pair.
			 * Keep the same launches available for a cut before compression. */
			struct ds41f_row_pool *const pool =
				rec->run->rank[rec->rank].pooled +
				__builtin_popcountll(DS41F_KEY_SHARE_LAYERS &
						     (DS41F_BIT(l) - 1u));
			REQUIRE(rec->count == DS41F_ROW_POOL_OPS);
			READ(rotate + OP_PAIR, pool->compressor);
			REQUIRE(pool->compressor.slot_mode ==
				DS41F_ATTENTION_COMPRESSOR_SLOTS_INLINE);
			memcpy(pool->ops, rec->batch, sizeof(pool->ops));
		}
	} else {
		REQUIRE(prep[1].kernel == b->groups_half_kernel);
		PUT(prep + 1);
	}
	TRY(capture(rec, DS41F_ROW_APPEND, h));
	const launch *core = rotate + OP_PAIR;
	if (pooled) {
		core = rotate + POOL_SCAN;
		while (core < s && core->kernel != b->scan.merge)
			core++;
		REQUIRE(core < s);
		core++;
	}
	const uint32_t nc = l < OP_PAIR ? WINDOW_CORE : OP_PAIR;
	REQUIRE(s - core > nc + OP_PAIR);
	const launch *groups = core + nc;
	REQUIRE(groups[1].kernel == b->groups_half_kernel &&
		groups[OP_PAIR].kernel == b->rank_output_kernel);
	struct tp_exchange_arguments sum[RANKS];
	const bool paired = ds41f_prefill_row_heads && nc == OP_PAIR;
	const uint32_t width = paired ? OP_PAIR : 1u;
	struct ds41f_tp_row_group ready[OP_PAIR];
	for (uint32_t i = 0; i < RANKS; i++) {
		struct ds41f_tp_row_group group;
		READ(query, group.query);
		READ(rotate, group.rotate);
		READ(core, group.core);
		READ(groups, group.groups);
		READ(groups + OP_PAIR, group.output);
		READ(s, group.sum);
		REQUIRE(group.query.weights_offset ==
			rec->weights->matrix[l][DS41F_ROW_QUERY][rec->rank]
				.byte_offset);
		REQUIRE(ds41f_tp_row_group_bind(rec->weights, l, i, &group));
		sum[i] = group.sum;
		EMIT(query, group.query);
		if (pooled && !i) {
			PUT(query + 1);
			PUT(query + OP_PAIR);
		}
		EMIT(rotate, group.rotate);
		rec->batch[rec->count - 1u].grid[0] =
			group.rotate.head_count + group.rotate.index_head_count;
		if (pooled && !i)
			TRY(selection(rec, rotate + POOL_SCAN, core));
		ready[i % width] = group;
		if (i % width + 1u != width)
			continue;
		if (paired) {
			TRY(paired_core(rec, core, ready[0].core.first_head));
			ready[1].groups.values_offset = second_values(rec);
		} else {
			for (uint32_t j = 0; j < nc; j++) {
				struct ds41f_attention_core_arguments_record
					pass;
				READ(core + j, pass);
				pass.first_head = group.core.first_head;
				EMIT(core + j, pass);
			}
		}
		for (uint32_t j = 0; j < width; j++) {
			EMIT(groups, ready[j].groups);
			PUT(groups + 1);
			EMIT(groups + OP_PAIR, ready[j].output);
		}
	}
	struct ds41f_hyper_post_arguments post;
	READ(rec->finish + h, post);
	REQUIRE(post.output_offset == sum[0].collective.output_offset);
	for (uint32_t i = 0; i < RANKS; i++)
		EMIT(s, sum[i]);
	PUT(rec->finish + h);
	for (uint32_t i = 0; i < ROUTE_COUNT; i++)
		PUT(rec->finish + HALVES + (size_t)h * ROUTE_COUNT + i);
	return capture(rec, DS41F_ROW_HEADS, h);
}
/* Layer 20 ends after the direct pool and key writer. The ordinary upper
 * stack consumes the replicated state, without gathering lower residuals. */
MUST_CHECK static result_status handover(struct recording *rec, uint32_t h)
{
	const launch *a = rec->pairs[LAST * HALVES + h],
		     *tail = rec->pairs[(LAST + 1u) * HALVES - 1u];
	const struct program_card_record *pc = rec->pc;
	REQUIRE(pc->launches + pc->launch_count - tail ==
		HANDOVER_OPS + OP_PAIR);
	const launch *prep = tail + OP_PAIR;
	REQUIRE(prep->kernel == rec->builder->state.prepare);
	PUT(rec->mix + (size_t)OP_PAIR * h);
	PUT(rec->mix + (size_t)OP_PAIR * h + 1);
	PUT(a);
	PUT(a + 1);
	struct trunk_ordered_pair_arguments products;
	READ(a, products);
	struct dense_linear_arguments pool, project;
	READ(a + 1, pool);
	READ(prep + OP_PAIR + h, project);
	struct ds41f_attention_prepare_arguments prepare;
	struct ds41f_attention_compressor_arguments compressor;
	struct ds41f_attention_key_arguments key;
	READ(prep, prepare);
	READ(prep + 1, compressor);
	READ(prep + HANDOVER_KEY, key);
	const uint64_t step =
		pc->views[pc->view_count - HALVES + h].block_offset;
	prepare.step_offset = compressor.step_offset = key.step_offset = step;
	prepare.rotation_offset += (uint64_t)h * Q * DS41F_ROTATION_ROW_BYTES;
	compressor.rotation_offset = key.rotation_offset =
		prepare.rotation_offset;
	prepare.query_rank_offset = products.first.output_offset;
	prepare.window_input_offset = products.second_output_offset;
	prepare.query_normed_offset +=
		(uint64_t)h * Q * products.first.output_size * sizeof(uint16_t);
	compressor.kv_offset = pool.output_offset;
	compressor.latent_offset = project.rows_offset;
	key.key_input_offset = project.output_offset;
	REQUIRE(compressor.ratio == DS41F_DIRECT_RATIO &&
		key.ratio == DS41F_DIRECT_RATIO && pool.row_count == Q &&
		project.row_count == Q);
	EMIT(prep, prepare);
	rec->batch[rec->count - 1u].grid[0] = Q;
	EMIT(prep + 1, compressor);
	rec->batch[rec->count - 1u].grid[0] = Q;
	PUT(prep + OP_PAIR + h);
	EMIT(prep + HANDOVER_KEY, key);
	rec->batch[rec->count - 1u].grid[0] = Q;
	return capture(rec, DS41F_ROW_APPEND, h);
}

MUST_CHECK static result_status
record_rank(struct recording *rec, struct ds41f_builder *b,
	    struct ds41f_made_program *m, struct ds41f_tp2_layer_plan *t,
	    const struct ds41f_tp2_program_description *desc,
	    struct device_card *const *cards,
	    const struct card_description_record *descriptions)
{
	const uint32_t rows = DS41F_TP_SPLIT_MOST_ROWS,
		       slabs = rows / LINEAR_MAXIMUM_ROWS, r = rec->rank;
	const struct program_card_record *pc = rec->run->wide->cards + r;
	rec->pc = pc;
	rec->builder = b;
	rec->weights = rec->run->model->row_attention->card + r;
	if (ds41f_prefill_row_heads) {
		REQUIRE(descriptions[r].arithmetic_class ==
			ARITHMETIC_CLASS_SM_80);
		TRY(rec->run->backend->kernel_prepare(
			cards[r], DS41F_MODULE_ATTENTION_CORE,
			DS41F_KERNEL_ATTENTION_CORE_PAIR_SCORES,
			DS41F_ATTENTION_CORE_ARGUMENT_BYTES, &rec->scores));
		TRY(rec->run->backend->kernel_prepare(
			cards[r], DS41F_MODULE_ATTENTION_CORE,
			DS41F_KERNEL_ATTENTION_CORE_PAIR_VALUES,
			sizeof(struct ds41f_attention_pair_arguments),
			&rec->values));
	}
	REQUIRE(pc->view_count == slabs + HALVES);
	m->program.kind = PROGRAM_WIDE;
	m->cards[r] = *pc;
	memcpy(m->views[r], pc->views, pc->view_count * sizeof(*pc->views));
	m->cards[r].views = m->views[r];
	m->cards[r].launches = m->launches;
	for (uint32_t l = 0; l <= LAST; l++) {
		rec->layer = l;
		*b = (struct ds41f_builder){ .plan = desc->canonical,
					     .backend = rec->run->backend,
					     .cards = cards,
					     .descriptions = descriptions,
					     .made = m,
					     .rows = rows,
					     .chunk_rows = rows,
					     .program_rows = rows,
					     .slab_count = slabs,
					     .half_view_first = slabs + 1u,
					     .half_rows = Q,
					     .tensor_slices = desc->slice_count,
					     .head_stream_kernel =
						     BACKEND_NO_KERNEL };
		b->launches[r] = m->launches;
		b->launch_capacity[r] = OWNER_LIMIT;
		m->cards[r].launch_count = 0;
		TRY(ds41f_tp2_program_select(b, desc, t, r, l));
		if (!l)
			TRY(anchors(rec));
		TRY(ds41f_tp_row_mix(b, l));
		const uint32_t mix = m->cards[r].launch_count;
		REQUIRE(mix == HALVES * OP_PAIR);
		rec->mix = m->launches;
		if (l < LAST) {
			rec->finish = m->launches + mix;
			TRY(ds41f_tp_row_finish(b, l));
			TRY(exchanges(rec, m->cards[r].launch_count - mix));
		}
		for (uint32_t h = 0; h < HALVES; h++)
			TRY(l < LAST ? attention(rec, h) : handover(rec, h));
	}
	return STATUS_OK;
}

result_status
ds41f_tp_row_record(struct ds41f_tp_row_run *run,
		    struct device_card *const *cards,
		    const struct card_description_record *descriptions)
{
	struct ds41f_tp2_program_description desc = { 0 };
	TRY(ds41f_tp2_model_program_description(run->model, &desc));
	struct ds41f_made_program *m =
		calloc(1, sizeof(*m) + OWNER_LIMIT * sizeof(launch));
	struct ds41f_builder *b = calloc(1, sizeof(*b));
	struct ds41f_tp2_layer_plan *t = calloc(1, sizeof(*t));
	struct recording *rec = calloc(1, sizeof(*rec));
	result_status status = m && b && t && rec ? STATUS_OK :
						    STATUS_OUT_OF_MEMORY;
	for (uint32_t r = 0; r < RANKS && status == STATUS_OK; r++) {
		rec->run = run;
		rec->rank = r;
		status = record_rank(rec, b, m, t, &desc, cards, descriptions);
	}
	free(rec);
	free(t);
	free(b);
	free(m);
	return status;
}
