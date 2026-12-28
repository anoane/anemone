/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_arena_names: the areas of a card's state that no program names (ds41f_arena_names.h) */
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/copy_records.h"
#include "models/deepseek_v41_flash/support/ds41f_arena_names.h"

#define NAMES_MOST_AREAS 1024u
#define NAMES_FIRST_ROOM 4096u
#define COUNT_OF(table) ((uint32_t)(sizeof(table) / sizeof((table)[0])))

struct area {
	const char *name;
	uint64_t offset;
	uint64_t byte_count; /* 0: up to the next area */
	uint32_t index; /* the layer, or the channel */
	uint64_t unnamed_bytes; /* of the area up to the next one, no launch naming it */
};

/* The offsets of struct ds41f_card: the arrays, and one a layer */
#define ARRAY_NAME(array, row_bytes, fixed_bytes, holder, rows) \
	[DS41F_ARRAY_##array] = #array,
static const char *const array_names[DS41F_ARRAY_COUNT] = { DS41F_ARRAYS(
	ARRAY_NAME) };
#undef ARRAY_NAME
#define CARD_AREA(field) { #field, offsetof(struct ds41f_card, field) }
static const struct card_area {
	const char *name;
	size_t at;
} layer_areas[] = {
	CARD_AREA(selection_offset),  CARD_AREA(ring_offset),
	CARD_AREA(checkpoint_offset), CARD_AREA(compressor_offset),
	CARD_AREA(pool_offset),	      CARD_AREA(key_tiles_offset),
}, card_areas[] = {
	CARD_AREA(official_scratch_offset),
	CARD_AREA(front_scratch_offset),
	CARD_AREA(exl3_scratch_offset),
	CARD_AREA(sampler_counts_offset),
	CARD_AREA(lane_sampler_counts_offset),
	CARD_AREA(moe_stats_offset),
	CARD_AREA(moe_rows_offset),
}, card_ranges[] = {
	CARD_AREA(exl3_tc_workspace), CARD_AREA(exl3_tcp_workspace),
	CARD_AREA(fitq2_workspace),   CARD_AREA(fitq2_scratch),
	CARD_AREA(fitq2_counters),
};
#undef CARD_AREA
#define STAGE_RANGE(field) \
	{ #field, offsetof(struct ds41f_tp2_stage_plan, field) }
static const struct card_area stage_ranges[] = {
	STAGE_RANGE(compact),
	STAGE_RANGE(exact_hidden),
	STAGE_RANGE(exact_sums),
	STAGE_RANGE(dense_input),
	STAGE_RANGE(index_scores),
	STAGE_RANGE(index_share_banks),
	STAGE_RANGE(engram_banks),
	STAGE_RANGE(key_picks),
	STAGE_RANGE(key_picks_bank),
	STAGE_RANGE(sampler_exchange),
	STAGE_RANGE(sampler_peers),
	STAGE_RANGE(sampler_settings),
	STAGE_RANGE(sampler_settings_peers),
	STAGE_RANGE(draft_area),
	STAGE_RANGE(draft_peers),
	STAGE_RANGE(draft_counters),
	STAGE_RANGE(batch_results),
	STAGE_RANGE(batch_logits),
	STAGE_RANGE(batch_rounds),
	STAGE_RANGE(batch_drafts),
	STAGE_RANGE(batch_rows),
	STAGE_RANGE(exl3_tc_workspace),
	STAGE_RANGE(exl3_tcp_workspace),
	STAGE_RANGE(exl3_tail_workspace),
	STAGE_RANGE(fitq2_workspace),
	STAGE_RANGE(fitq2_step_workspace),
	STAGE_RANGE(fitq2_scratch),
	STAGE_RANGE(fitq2_counters),
	STAGE_RANGE(exl3_group_jobs[0]),
	STAGE_RANGE(exl3_group_jobs[1]),
	STAGE_RANGE(exl3_group_picks[0]),
	STAGE_RANGE(exl3_group_picks[1]),
	STAGE_RANGE(exl3_group_sums),
	STAGE_RANGE(trunk_mma_partials),
	STAGE_RANGE(trunk_mma_set_partials),
	STAGE_RANGE(router_partials),
	STAGE_RANGE(sampler_entry),
	STAGE_RANGE(sampler_top_k),
	STAGE_RANGE(sampler_top_k_peers),
};
#undef STAGE_RANGE

static bool exact_recipe(const struct ds41f_tp2_stage_plan *stage)
{
	return stage != NULL && stage->description.exact_output_shards;
}
static bool one_attention_owner(const struct ds41f_tp2_stage_plan *stage)
{
	return stage != NULL && stage->description.attention_owner;
}
static bool fitq2_dense(const struct ds41f_tp2_stage_plan *stage)
{
	return stage != NULL &&
	       ds41f_fitq2_matrix(
		       &stage->model->layer_tensors[DS41F_LAYERS - 1u]
						   [DS41F_TENSOR_OUTPUT]);
}

/* The areas that a start may leave without a name, and where; reason: why they stand */
static const struct {
	const char *name;
	bool (*holds)(const struct ds41f_tp2_stage_plan *stage);
	const char *reason;
} idle_areas[] = {
	{ "channel inboxes", exact_recipe,
	  "the exact rings carry every sum; the start's proof of the peers still runs the push over them" },
	{ "compact", exact_recipe,
	  "the wide forms that read it belong to the BF16 recipe" },
	{ "ENGRAM_ROWS", one_attention_owner, "the owner's card alone adds" },
	{ "ENGRAM_VALUES", one_attention_owner, "the owner's card alone adds" },
	{ "ENGRAM_PROJECTION", one_attention_owner,
	  "the owner's card alone adds" },
	{ "trunk_mma_set_partials", fitq2_dense,
	  "the products' form is chosen by this size" },
	{ "trunk_mma_partials", fitq2_dense,
	  "the products' form is chosen by this size" },
};

struct areas {
	struct area all[NAMES_MOST_AREAS];
	uint32_t count;
	uint64_t end; /* where the state ends */
};

static void area_add(struct areas *areas, const struct ds41f_card *plan,
		     const char *name, uint32_t index, uint64_t offset,
		     uint64_t byte_count)
{
	if (offset < plan->state_offset || offset >= areas->end)
		return;
	if (areas->count == NAMES_MOST_AREAS)
		abort(); /* a plan of more areas than this check was made for */
	areas->all[areas->count++] =
		(struct area){ name, offset, byte_count, index, 0 };
}

static void ranges_add(struct areas *areas, const struct ds41f_card *plan,
		       const void *record, const struct card_area *table,
		       uint32_t count)
{
	for (uint32_t index = 0; index < count; index++) {
		struct linear_range range;
		memcpy(&range, (const char *)record + table[index].at,
		       sizeof(range));
		if (range.byte_count != 0)
			area_add(areas, plan, table[index].name, 0,
				 range.byte_offset, range.byte_count);
	}
}

static void channels_add(struct areas *areas, const struct ds41f_card *plan,
			 const struct ds41f_tp2_stage_plan *stage)
{
	for (uint32_t index = 0; index < stage->channel_count; index++) {
		const struct ds41f_tp2_stage_channel *const channel =
			&stage->channels[index];
		if (index >= DS41F_TP2_SITES &&
		    channel->ring_offset ==
			    stage->channels[channel->site].ring_offset)
			continue; /* the layers share a site's */
		area_add(areas, plan, "channel peers", index,
			 channel->collective.arguments.peer_table_offset, 0);
		area_add(areas, plan, "channel inboxes", index,
			 channel->collective.arguments.region_offset, 0);
		if (channel->ring_bank_bytes != 0 ||
		    channel->ring_row_bytes != 0) {
			area_add(areas, plan, "ring banks", index,
				 channel->ring_offset, 0);
			area_add(areas, plan, "the largest ring bank", index,
				 channel->ring_offset +
					 ds41f_ring_bank_start(
						 channel->ring_bank_bytes,
						 channel->ring_row_bytes,
						 stage->ring_rows),
				 0);
		}
		if (channel->dense_ring_bank_bytes != 0)
			area_add(areas, plan, "dense ring banks", index,
				 channel->dense_ring_offset, 0);
	}
}

static int area_order(const void *first, const void *second)
{
	const uint64_t a = ((const struct area *)first)->offset,
		       b = ((const struct area *)second)->offset;
	return a < b ? -1 : a > b;
}
static int offset_order(const void *first, const void *second)
{
	const uint64_t a = *(const uint64_t *)first,
		       b = *(const uint64_t *)second;
	return a < b ? -1 : a > b;
}

/* The offsets named, once each in ascending order once offsets_sort ran */
struct offsets {
	uint64_t *all;
	size_t count, room;
	uint64_t end; /* where the state ends */
};

static void offset_add(struct offsets *named, const struct ds41f_card *plan,
		       uint64_t offset)
{
	if (offset < plan->state_offset || offset >= named->end)
		return;
	if (named->count == named->room) {
		named->room = named->room == 0 ? NAMES_FIRST_ROOM :
						 named->room + named->room;
		uint64_t *const all =
			realloc(named->all, named->room * sizeof(*named->all));
		if (all == NULL)
			abort();
		named->all = all;
	}
	named->all[named->count++] = offset;
}

static void place_add(struct offsets *named, const struct ds41f_card *plan,
		      const struct exchange_place *place)
{
	offset_add(named, plan,
		   place->address_word_offset == EXCHANGE_OWN_ARENA ?
			   place->offset :
			   place->address_word_offset);
}

static void launch_names(struct offsets *named, const struct ds41f_card *plan,
			 const struct kernel_launch *launch)
{
	if (launch->kernel == BACKEND_COPY) {
		struct exchange_copy_arguments copy;
		memcpy(&copy, launch->argument, sizeof(copy));
		place_add(named, plan, &copy.source);
		place_add(named, plan, &copy.destination);
		return;
	}
	for (uint32_t byte = 0;
	     byte + sizeof(uint64_t) <= launch->argument_byte_count;
	     byte += (uint32_t)sizeof(uint64_t)) {
		uint64_t value;
		memcpy(&value, (const char *)launch->argument + byte,
		       sizeof(value));
		offset_add(named, plan, value);
	}
}

/* Whether an offset of [first, end) is named */
static bool range_is_named(const struct offsets *named, uint64_t first,
			   uint64_t end)
{
	size_t low = 0, high = named->count;
	while (low < high) {
		const size_t middle = low + ((high - low) >> 1u);
		if (named->all[middle] < first)
			low = middle + 1u;
		else
			high = middle;
	}
	return low < named->count && named->all[low] < end;
}

static bool area_is_inside_named(const struct areas *areas,
				 const struct offsets *named, uint64_t first,
				 uint64_t end)
{
	for (uint32_t index = 0; index < areas->count; index++) {
		const struct area *const area = &areas->all[index];
		if (area->byte_count != 0 && area->offset <= first &&
		    area->offset + area->byte_count >= end &&
		    range_is_named(named, area->offset, area->offset + 1u))
			return true;
	}
	return false;
}

static bool area_may_be_idle(const char *name,
			     const struct ds41f_tp2_stage_plan *stage)
{
	for (uint32_t index = 0; index < COUNT_OF(idle_areas); index++)
		if (strcmp(idle_areas[index].name, name) == 0 &&
		    idle_areas[index].holds(stage))
			return true;
	return false;
}

/* Prints each area without a name whose name's areas together hold more than the limit; returns how many */
static uint32_t unnamed_print(const struct areas *areas, uint32_t card,
			      const char *title)
{
	uint32_t printed = 0;
	for (uint32_t index = 0; index < areas->count; index++) {
		const struct area *const area = &areas->all[index];
		uint64_t of_name = 0;
		for (uint32_t other = 0; other < areas->count; other++)
			if (strcmp(areas->all[other].name, area->name) == 0)
				of_name += areas->all[other].unnamed_bytes;
		if (area->unnamed_bytes == 0 ||
		    of_name <= DS41F_ARENA_NAMES_UNNAMED_MOST_BYTES)
			continue;
		(void)fprintf(stderr,
			      "%s, card %" PRIu32
			      ": no launch names %s %" PRIu32 ", %" PRIu64
			      " bytes at %" PRIu64 "\n",
			      title, card, area->name, area->index,
			      area->unnamed_bytes, area->offset);
		printed++;
	}
	return printed;
}

uint32_t
ds41f_arena_names_missing(const struct ds41f_card *plan, uint64_t state_end,
			  const struct ds41f_tp2_stage_plan *stage,
			  uint32_t card,
			  const struct execution_program *const *programs,
			  uint32_t program_count, const char *title)
{
	static struct areas areas;
	areas.count = 0;
	areas.end = state_end;
	for (uint32_t array = 0; array < DS41F_ARRAY_COUNT; array++)
		area_add(&areas, plan, array_names[array], 0,
			 plan->array_offset[array], 0);
	for (uint32_t index = 0; index < COUNT_OF(layer_areas); index++)
		for (uint32_t layer = 0; layer < DS41F_WALK_LAYERS; layer++) {
			uint64_t offset;
			memcpy(&offset,
			       (const char *)plan + layer_areas[index].at +
				       layer * sizeof(offset),
			       sizeof(offset));
			area_add(&areas, plan, layer_areas[index].name, layer,
				 offset, 0);
		}
	for (uint32_t index = 0; index < COUNT_OF(card_areas); index++) {
		uint64_t offset;
		memcpy(&offset, (const char *)plan + card_areas[index].at,
		       sizeof(offset));
		area_add(&areas, plan, card_areas[index].name, 0, offset, 0);
	}
	ranges_add(&areas, plan, plan, card_ranges, COUNT_OF(card_ranges));
	if (stage != NULL) {
		ranges_add(&areas, plan, stage, stage_ranges,
			   COUNT_OF(stage_ranges));
		channels_add(&areas, plan, stage);
	}
	qsort(areas.all, areas.count, sizeof(areas.all[0]), area_order);
	struct offsets named = { .end = state_end };
	for (uint32_t index = 0; index < program_count; index++) {
		if (programs[index] == NULL)
			continue;
		const struct program_card_record *const own =
			&programs[index]->cards[card];
		for (uint32_t launch = 0; launch < own->launch_count; launch++)
			launch_names(&named, plan, &own->launches[launch]);
		for (uint32_t kept = 0;
		     kept < programs[index]->checkpoint_count; kept++)
			if (programs[index]->checkpoints[kept].card == card)
				offset_add(&named, plan,
					   programs[index]
						   ->checkpoints[kept]
						   .checkpoint_offset);
	}
	if (named.count != 0)
		qsort(named.all, named.count, sizeof(named.all[0]),
		      offset_order);
	for (uint32_t index = 0; index < areas.count; index++) {
		struct area *const area = &areas.all[index];
		const uint64_t end = index + 1u < areas.count ?
					     areas.all[index + 1u].offset :
					     state_end;
		if (!range_is_named(&named, area->offset, end) &&
		    !area_is_inside_named(&areas, &named, area->offset, end) &&
		    !area_may_be_idle(area->name, stage))
			area->unnamed_bytes = end - area->offset;
	}
	free(named.all);
	return unnamed_print(&areas, card, title);
}
