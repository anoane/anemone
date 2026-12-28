/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Cold real-model metadata, budgets, borrowed image ownership and failure before any payload/card work.
 * MAIN owns execution. The storage holds only model tables; no real tensor payload or GPU is touched here.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "common/hooks.h"
#include "engine/storage/load/loader.h"
#include "support/host_memory_backend.h"
#include "support/memory_storage.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_vision.h"

#define TEST_CARDS DS41F_TP2_PROGRAM_CARDS
#define TEST_PRO DS41F_TP2_PRO_CARD
#define TEST_MEMORY_BYTES (128ull << 30u)
#define TEST_KEPT_BYTES 4096ull
#define TEST_RESERVED_BYTES 8192ull
#define TEST_WAIT_NANOSECONDS 1000000000ull
#define TEST_IMAGE_CARD \
	2u /* images_check: the encoder's card and the sessions */
#define TEST_IMAGE_SESSIONS 3u
#define TEST_HOST_EMBEDDING_ROUNDING \
	4096u /* host_embedding_check: the word and the areas' alignment */
#define TEST_HOST_PAGES 2u /* TEST_HOST_BYTES in whole 2 MiB pages */
#define TEST_HOST_BYTES  \
	((3ull << 20u) + \
	 1u) /* the arena choice's host layout: not a whole number of 2 MiB pages */

static int failures;
static uint32_t allocations, retired, waited;
static unsigned char card_handles[TEST_CARDS];
static _Alignas(BACKEND_STAGING_ALIGNMENT_BYTES) unsigned char staged;

static void expect(bool condition, const char *message)
{
	if (!condition) {
		(void)fprintf(stderr, "TP2 model: %s\n", message);
		failures++;
	}
}

static struct ds41f_tp2_model_description description_make(void)
{
	struct ds41f_tp2_model_description description = {
		.limits = { DS41F_CONTEXT_WITHOUT_CANDIDATES,
			    LINEAR_MAXIMUM_ROWS,
			    1,
			    STATE_WIDTH_16,
			    LINEAR_PROFILE_PRECISION,
			    LINEAR_ORDER_FIXED,
			    CMP_ORDER_REFERENCE,
			    STEP_DRAFT_MOST,
			    { { 0, 0 } } },
		.kept_free_bytes = TEST_KEPT_BYTES
	};
	for (uint32_t card = 0; card < TEST_CARDS; card++) {
		description.cards[card].arithmetic_class =
			card == TEST_PRO ? ARITHMETIC_CLASS_SM_120_NATIVE :
					   ARITHMETIC_CLASS_SM_80;
		description.cards[card].memory_total_bytes = TEST_MEMORY_BYTES;
		description.cards[card].memory_free_bytes = TEST_MEMORY_BYTES;
		description.cards[card].memory_reserved_bytes =
			TEST_RESERVED_BYTES;
	}
	return description;
}

static void metadata_check(const struct ds41f_tp2_model *model)
{
	expect(!model->ready && model->host_arena == NULL &&
		       model->host_offsets == NULL && !model->load_attempted,
	       "cold object publishes no attachable RAM or readiness");
	expect(model->canonical->embedding_card == 0 &&
		       model->canonical->result_card == TEST_PRO &&
		       model->canonical->globals[DS41F_TENSOR_EMBEDDING].card ==
			       0 &&
		       model->canonical->globals[DS41F_TENSOR_HEAD].card ==
			       TEST_PRO,
	       "canonical global embedding/head ownership resolved");
	uint64_t jobs = 0, destination_end[TEST_CARDS] = { 0 };
	const struct pack_tensor *const tensors =
		pack_tensors_of(model->host_load.pack);
	uint32_t previous_extent = 0, previous_tensor = 0, previous_card = 0;
	for (uint32_t index = 0; index < model->gpu_load.description.job_count;
	     index++) {
		const struct tp_load_job *const job = &model->jobs[index];
		const uint32_t extent = tensors[job->tensor_index].extent_index;
		expect(index == 0 || extent > previous_extent ||
			       (extent == previous_extent &&
				(job->tensor_index > previous_tensor ||
				 (job->tensor_index == previous_tensor &&
				  job->card > previous_card))),
		       "merged jobs ordered by extent/tensor/card");
		expect(job->destination_offset >= destination_end[job->card],
		       "per-card destinations remain monotone");
		destination_end[job->card] =
			job->destination_offset +
			(job->mode == TP_LOAD_FULL ?
				 tensors[job->tensor_index].byte_count :
				 job->shard.shard_byte_count);
		previous_extent = extent;
		previous_tensor = job->tensor_index;
		previous_card = job->card;
	}
	for (uint32_t card = 0; card < TEST_CARDS; card++) {
		jobs += model->stages[card]->job_count;
		expect(memcmp(model->views[card]->cards,
			      model->canonical->cards,
			      sizeof(model->canonical->cards)) == 0 &&
			       memcmp(model->views[card]->layer_card,
				      model->canonical->layer_card,
				      sizeof(model->canonical->layer_card)) ==
				       0 &&
			       model->canonical->cards[card].image ==
				       model->stages[card]
					       ->model->cards[card]
					       .image,
		       "all views borrow canonical card metadata; stage remains the only image owner");
		for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++) {
			if ((model->canonical->cards[card].layers >> layer &
			     1u) != 0)
				expect(model->views[card]
						       ->layer_tensors
							       [layer]
							       [DS41F_TENSOR_QUERY_UP]
						       .card == card,
				       "owned layer tensors retain local rank/card");
		}
	}
	expect(jobs == model->gpu_load.description.job_count,
	       "merged loader includes every stage tensor job");
	expect(model->output_workspace_bytes >=
			       DS41F_EMBEDDING_COPY_PIECE_BYTES &&
		       model->output_workspace_bytes >=
			       model->gpu_load.output_workspace_byte_count,
	       "shared initializer workspace includes the draft embedding copy chunk");
	struct ds41f_tp2_program_description program = { 0 };
	expect(ds41f_tp2_model_program_description(model, &program) ==
			       STATUS_OK &&
		       program.canonical == model->canonical &&
		       program.slice_count == DS41F_TP2_DEFAULT_SLICES &&
		       model->recipe_identity ==
			       (DS41F_TP2_PROGRAM_RECIPE ^ program.slice_count),
	       "program factory descriptor and arithmetic identity agree");
}

static bool card_metadata_equal(const struct ds41f_card *first,
				const struct ds41f_card *second)
{
	struct ds41f_card left = *first, right = *second;
	left.image = NULL;
	right.image = NULL;
	return memcmp(&left, &right, sizeof(left)) == 0 &&
	       (first->image_byte_count == 0 ||
		memcmp(first->image, second->image, first->image_byte_count) ==
			0);
}

static void original_wide_scratch_check(const struct pack_record *pack,
					uint32_t capacity)
{
	struct ds41f_tp2_model_description description = description_make();
	description.tensor_layout = DS41F_TP_LAYOUT_QUAD;
	description.exact_output_shards = true;
	description.limits.linear_order = LINEAR_ORDER_REFERENCE;
	description.limits.row_capacity = capacity;
	struct ds41f_tp2_model *zero = NULL, *repeated = NULL, *wide = NULL;
	expect(ds41f_tp2_model_create(pack, &description, &zero) == STATUS_OK &&
		       zero != NULL,
	       "original wide scratch: default-off exact QUAD prepares");
	description.original_wide_experts = false;
	expect(ds41f_tp2_model_create(pack, &description, &repeated) ==
			       STATUS_OK &&
		       repeated != NULL,
	       "original wide scratch: explicit zero prepares");
	description.original_wide_experts = true;
	expect(ds41f_tp2_model_create(pack, &description, &wide) == STATUS_OK &&
		       wide != NULL,
	       "original wide scratch: enabled exact QUAD prepares");
	if (zero == NULL || repeated == NULL || wide == NULL)
		goto done;
	expect(zero->gpu_load.description.job_count ==
			       repeated->gpu_load.description.job_count &&
		       zero->gpu_load.description.job_count ==
			       wide->gpu_load.description.job_count &&
		       memcmp(zero->jobs, repeated->jobs,
			      (size_t)zero->gpu_load.description.job_count *
				      sizeof(*zero->jobs)) == 0 &&
		       memcmp(zero->jobs, wide->jobs,
			      (size_t)zero->gpu_load.description.job_count *
				      sizeof(*zero->jobs)) == 0,
	       "original wide scratch: both controls and enabled path retain literal loader jobs");
	const uint64_t alignment = DS41F_ARRAY_ALIGNMENT_BYTES;
	const uint64_t owned = (DS41F_FUSED_SCRATCH_BYTES + alignment - 1u) /
			       alignment * alignment;
	for (uint32_t card = 0; card < TEST_CARDS; card++) {
		const struct ds41f_tp2_stage_plan *const old =
			zero->stages[card];
		const struct ds41f_tp2_stage_plan *const stage =
			wide->stages[card];
		const struct ds41f_card *const before =
			&zero->canonical->cards[card];
		const struct ds41f_card *const after =
			&wide->canonical->cards[card];
		expect(card_metadata_equal(before,
					   &repeated->canonical->cards[card]) &&
			       old->communication_byte_count ==
				       repeated->stages[card]
					       ->communication_byte_count,
		       "original wide scratch: zero retains images, arena and channel bytes");
		if (card == TEST_PRO) {
			expect(!stage->description.original_wide_experts &&
				       card_metadata_equal(before, after) &&
				       old->communication_byte_count ==
					       stage->communication_byte_count,
			       "original wide scratch: native PRO allocation remains literal");
			continue;
		}
		const uint64_t base_end =
			after->state_offset + stage->base_state_byte_count;
		const uint64_t gathered_growth =
			(uint64_t)(capacity - LINEAR_MAXIMUM_ROWS) *
			((size_t)(DS41F_EXPERTS_PER_ROW * DS41F_EXPERT_INNER) *
				 sizeof(uint16_t) +
			 DS41F_HIDDEN * sizeof(float));
		expect(before->front_scratch_offset ==
				       before->array_offset
					       [DS41F_ARRAY_ROUTER_PICKS] &&
			       old->compact.byte_offset == base_end &&
			       after->front_scratch_offset == base_end &&
			       after->producer_arrivals_offset ==
				       base_end +
					       DS41F_SITE_FRONT_SCRATCH_BYTES &&
			       stage->compact.byte_offset == base_end + owned &&
			       base_end >=
				       after->array_offset[DS41F_ARRAY_JOBS] &&
			       base_end >=
				       after->array_offset
						       [DS41F_ARRAY_ROUTER_PICKS] +
					       (uint64_t)capacity *
						       DS41F_EXPERTS_PER_ROW *
						       sizeof(struct router_pick) &&
			       base_end >= after->state_offset +
						   after->slots_byte_count +
						   after->image_byte_count &&
			       base_end <= after->arena_byte_count &&
			       owned <= after->arena_byte_count - base_end,
		       "original wide scratch: counters own an aligned, cleared range beyond router arrays");
		expect(after->arena_byte_count - before->arena_byte_count ==
				       owned + gathered_growth &&
			       stage->communication_byte_count -
					       old->communication_byte_count ==
				       owned + gathered_growth &&
			       memcmp(after, &stage->model->cards[card],
				      sizeof(*after)) == 0,
		       "original wide scratch: arena and channels count scratch and gathers once");
		struct ds41f_card normalized = *after;
		normalized.front_scratch_offset = before->front_scratch_offset;
		normalized.producer_arrivals_offset =
			before->producer_arrivals_offset;
		normalized.arena_byte_count = before->arena_byte_count;
		expect(card_metadata_equal(before, &normalized),
		       "original wide scratch: other card fields, arrays and weights remain literal");
		for (uint32_t view = 0; view < TEST_CARDS; view++)
			expect(memcmp(after, &wide->views[view]->cards[card],
				      sizeof(*after)) == 0,
			       "original wide scratch: every program view inherits the dedicated canonical offsets");
	}
done:
	ds41f_tp2_model_destroy(wide);
	ds41f_tp2_model_destroy(repeated);
	ds41f_tp2_model_destroy(zero);
}

/* --decode_lane: each stage grows by the lane's areas alone, and the lane's own stage has its per-step arrays and its
 * channels there, the sessions' states of the stage and no job; its sites share a channel as a wide stage's do. */
static void decode_lane_check(const struct pack_record *pack)
{
	struct ds41f_tp2_model_description description = description_make();
	description.tensor_layout = DS41F_TP_LAYOUT_QUAD;
	description.limits.row_capacity = STEP_WIDE_LEAST_ROWS;
	struct ds41f_tp2_model *plain = NULL, *model = NULL;
	expect(ds41f_tp2_model_create(pack, &description, &plain) ==
			       STATUS_OK &&
		       plain != NULL,
	       "decode lane: the model without one prepares");
	description.decode_lane = true;
	expect(ds41f_tp2_model_create(pack, &description, &model) ==
			       STATUS_OK &&
		       model != NULL,
	       "decode lane: the model with one prepares");
	for (uint32_t card = 0;
	     plain != NULL && model != NULL && card < TEST_CARDS; card++) {
		const struct ds41f_tp2_stage_plan *const stage =
			model->stages[card];
		const struct ds41f_card *const own =
			&model->canonical->cards[card];
		struct ds41f_card whole = *own;
		struct ds41f_tp2_stage_plan *lane = NULL;
		whole.lane_offset = 0;
		whole.arena_byte_count =
			plain->canonical->cards[card].arena_byte_count;
		expect(own->lane_offset == whole.arena_byte_count &&
			       own->arena_byte_count > own->lane_offset &&
			       card_metadata_equal(
				       &whole, &plain->canonical->cards[card]),
		       "decode lane: a stage's own areas are those without it");
		expect(ds41f_tp2_stage_lane_create(plain->stages[card],
						   &lane) ==
				       STATUS_INVALID_ARGUMENT &&
			       lane == NULL,
		       "decode lane: a stage without its areas has none");
		if (ds41f_tp2_stage_lane_create(stage, &lane) != STATUS_OK) {
			expect(false, "decode lane: the lane's stage");
			continue;
		}
		const struct ds41f_card *const thin = &lane->model->cards[card];
		expect(lane->job_count == 0 &&
			       lane->model->limits.row_capacity ==
				       LINEAR_MAXIMUM_ROWS &&
			       thin->arena_byte_count ==
				       own->arena_byte_count &&
			       thin->array_offset[DS41F_ARRAY_JOBS] >=
				       own->lane_offset &&
			       memcmp(thin->ring_offset, own->ring_offset,
				      sizeof(own->ring_offset)) == 0 &&
			       memcmp(thin->pool_offset, own->pool_offset,
				      sizeof(own->pool_offset)) == 0,
		       "decode lane: thin steps over the lane's areas and the stage's states");
		bool apart = lane->channel_count == stage->channel_count;
		for (uint32_t index = 0; apart && index < lane->channel_count;
		     index++) {
			const struct ds41f_tp2_stage_channel *const channel =
				&lane->channels[index];
			apart = channel->collective.arguments.region_offset >=
					own->lane_offset &&
				channel->collective.arguments.region_offset ==
					lane->channels[channel->site]
						.collective.arguments
						.region_offset &&
				channel->collective.arena_byte_count ==
					own->arena_byte_count;
		}
		expect(apart,
		       "decode lane: a channel a site, apart from the stage's");
		ds41f_tp2_stage_plan_destroy(lane);
	}
	ds41f_tp2_model_destroy(model);
	ds41f_tp2_model_destroy(plain);
}

static void exl3_wide_scratch_check(const struct pack_record *pack,
				    uint32_t capacity)
{
	struct ds41f_tp2_model_description description = description_make();
	description.tensor_layout = DS41F_TP_LAYOUT_QUAD_ALL;
	description.exact_output_shards = true;
	description.exl3_wide_entry = true;
	description.limits.linear_order = LINEAR_ORDER_REFERENCE;
	description.limits.row_capacity = capacity;
	struct ds41f_tp2_model *zero = NULL, *repeated = NULL;
	expect(ds41f_tp2_model_create(pack, &description, &zero) == STATUS_OK &&
		       zero != NULL,
	       "original wide scratch: independent EXL3 wide control prepares");
	description.original_wide_experts = false;
	expect(ds41f_tp2_model_create(pack, &description, &repeated) ==
			       STATUS_OK &&
		       repeated != NULL,
	       "original wide scratch: independent EXL3 explicit-zero control prepares");
	if (zero != NULL && repeated != NULL) {
		for (uint32_t card = 0; card < DS41F_TP4_RANKS; card++) {
			const struct ds41f_card *const planned =
				&zero->canonical->cards[card];
			expect(planned->front_scratch_offset ==
					       planned->array_offset
						       [DS41F_ARRAY_ROUTER_PICKS] &&
				       card_metadata_equal(
					       planned, &repeated->canonical
								 ->cards[card]),
			       "original wide scratch: EXL3 retains its alias and literal arena layout");
		}
	}
	ds41f_tp2_model_destroy(repeated);
	ds41f_tp2_model_destroy(zero);
}

/* --tp_images=1: a split with images is the split without them, byte for byte up to its text arena, then every rank's
 * window of image rows and records, and on one card the encoder with the tower's jobs. */
/* a TP4 split of a map whose ranks each embed */
static struct ds41f_tp2_model_description quad_all_make(void)
{
	struct ds41f_tp2_model_description description = description_make();
	description.tensor_layout = DS41F_TP_LAYOUT_QUAD_ALL;
	description.wire_format = ORDERED_PUSH_BF16;
	description.exl3_product_order = EXL3_REFERENCE_ORDER;
	description.exl3_wide_entry = true;
	description.replicated_embedding = true;
	description.limits.linear_order = LINEAR_ORDER_REFERENCE;
	description.limits.row_capacity = LINEAR_WIDE_MOST_ROWS;
	description.limits.session_capacity = TEST_IMAGE_SESSIONS;
	description.limits.draft_positions = DS41F_DRAFT_BLOCK;
	description.exl3_fast_products = true;
	description.wide_exchange = DS41F_TP_EXCHANGE_CE_RINGS;
	return description;
}

static void images_check(const struct pack_record *pack)
{
	struct ds41f_tp2_model_description description = quad_all_make();
	struct ds41f_tp2_model *plain = NULL, *model = NULL, *refused = NULL;
	expect(ds41f_tp2_model_create(pack, &description, &plain) ==
			       STATUS_OK &&
		       !plain->canonical->vision.enabled,
	       "images: the split without them prepares");
	description.images = true;
	description.image_card = TEST_IMAGE_CARD;
	expect(ds41f_tp2_model_create(pack, &description, &model) ==
			       STATUS_OK &&
		       model->canonical->vision.enabled,
	       "images: the split with them prepares");
	const uint32_t rows =
		ds41f_vision_session_rows_least(LINEAR_WIDE_MOST_ROWS);
	const uint64_t row_bytes =
		DS41F_VISION_MAXIMUM_LANGUAGE_WIDTH * sizeof(uint16_t);
	for (uint32_t card = 0;
	     plain != NULL && model != NULL && card < DS41F_TP4_RANKS; card++) {
		const struct ds41f_tp2_stage_plan *const stage =
			model->stages[card];
		const struct ds41f_model_vision *const own =
			&stage->model->vision;
		const struct ds41f_model_vision *const all =
			&model->canonical->vision;
		const uint64_t bytes =
			model->canonical->cards[card].arena_byte_count;
		const uint64_t text =
			plain->canonical->cards[card].arena_byte_count;
		const bool encodes = card == TEST_IMAGE_CARD;
		expect(bytes > text && own->session_rows == rows &&
			       own->session_embeddings.byte_count ==
				       (uint64_t)TEST_IMAGE_SESSIONS * rows *
					       row_bytes &&
			       all->rank_embeddings[card] ==
				       own->session_embeddings.byte_offset &&
			       all->rank_metadata[card] ==
				       own->session_metadata.byte_offset &&
			       own->session_metadata.byte_offset >= text,
		       "images: every rank holds each session's rows and record behind its arena");
		expect((own->merged.byte_count != 0) == encodes &&
			       (own->scratch.byte_count != 0) == encodes &&
			       (own->weights.projector1.byte_count != 0) ==
				       encodes,
		       "images: one card holds the encoder");
		expect(stage->job_count ==
			       plain->stages[card]->job_count +
				       (encodes ? DS41F_VISION_TENSORS :
						  DS41F_LAYERS),
		       "images: the tower's jobs on its card, the routing biases on every one");
		uint64_t weights = 0;
		for (uint32_t layer = 0; layer < DS41F_LAYERS; layer++)
			weights += own->router_bias[layer].byte_count;
		expect(weights == (uint64_t)DS41F_LAYERS * DS41F_EXPERTS *
					  sizeof(float),
		       "images: the routing biases of every layer");
	}
	if (model != NULL)
		expect(model->canonical->vision.rank_count == DS41F_TP4_RANKS &&
			       model->canonical->vision.encoder_card ==
				       TEST_IMAGE_CARD &&
			       model->canonical->vision.merged.byte_offset ==
				       model->stages[TEST_IMAGE_CARD]
					       ->model->vision.merged
					       .byte_offset,
		       "images: the split's record names the encoder's card and the ranks");
	struct ds41f_tp2_model_description other = description;
	other.replicated_embedding = false;
	expect(ds41f_tp2_model_create(pack, &other, &refused) != STATUS_OK &&
		       refused == NULL,
	       "images: refused where card 0 alone embeds");
	other = description;
	other.decode_lane = true;
	expect(ds41f_tp2_model_create(pack, &other, &refused) != STATUS_OK &&
		       refused == NULL,
	       "images: refused with a decode lane");
	other = description;
	other.image_card = DS41F_TP4_RANKS;
	expect(ds41f_tp2_model_create(pack, &other, &refused) != STATUS_OK &&
		       refused == NULL,
	       "images: refused on a card outside the ranks");
	ds41f_tp2_model_destroy(model);
	ds41f_tp2_model_destroy(plain);
}

MUST_CHECK static result_status allocation_fail(uint64_t bytes, void **out)
{
	(void)bytes;
	allocations++;
	if (allocations == 1u) {
		/* No callback may read this stand-in: the second allocation fails before any I/O or upload. */
		*out = &staged;
		return STATUS_OK;
	}
	return STATUS_INJECTED_FAULT;
}

static void staging_retire(void *memory)
{
	expect(memory == NULL || memory == &staged,
	       "retirement receives only the owned staging stand-in");
	retired++;
}

MUST_CHECK static result_status card_wait(struct device_card *card,
					  uint64_t limit)
{
	(void)card;
	(void)limit;
	waited++;
	return STATUS_TIMED_OUT;
}

MUST_CHECK static result_status peer_connect(struct device_card *accessor,
					     struct device_card *owner,
					     uint64_t owner_offset,
					     uint64_t address_word_offset)
{
	(void)accessor;
	(void)owner;
	(void)owner_offset;
	(void)address_word_offset;
	expect(false, "no peer setup before failed workspace allocation");
	return STATUS_UNSUPPORTED;
}

static void load_failure(struct ds41f_tp2_model *model,
			 const struct storage_reader *reader)
{
	struct backend_operations backend = test_host_memory_backend;
	backend.staging_allocate = allocation_fail;
	backend.staging_retire = staging_retire;
	backend.launch_wait = card_wait;
	backend.peer_connect = peer_connect;
	struct device_card *cards[TEST_CARDS];
	for (uint32_t card = 0; card < TEST_CARDS; card++)
		cards[card] = (void *)&card_handles[card];
	struct ds41f_tp2_model_load_request request = {
		.backend = &backend,
		.cards = cards,
		.storage = &test_memory_storage,
		.reader = reader,
		.wait_limit_nanoseconds = TEST_WAIT_NANOSECONDS
	};
	expect(ds41f_tp2_model_load(model, &request) ==
			       STATUS_INVALID_ARGUMENT &&
		       allocations == 0,
	       "unqualified pairs refuse before allocations or work");
	for (uint32_t card = 0; card < TEST_PRO; card++)
		request.qualified_writer_masks[card] = 1u << (card ^ 1u);
	backend.staging_retire = NULL;
	expect(ds41f_tp2_model_load(model, &request) ==
			       STATUS_INVALID_ARGUMENT &&
		       allocations == 0,
	       "missing safe staging retirement refuses before work");
	backend.staging_retire = staging_retire;
	expect(ds41f_tp2_model_load(model, &request) == STATUS_INJECTED_FAULT &&
		       allocations == DS41F_TP2_RANKS &&
		       retired == DS41F_TP2_RANKS && waited == TEST_CARDS &&
		       !model->ready && model->host_arena == NULL &&
		       model->host_offsets == NULL,
	       "allocation failure drains every card, retires owned staging and never publishes RAM/ready");
	expect(ds41f_tp2_model_load(model, &request) ==
			       STATUS_INVALID_ARGUMENT &&
		       allocations == DS41F_TP2_RANKS,
	       "failed load object cannot be reused");
}

MUST_CHECK static result_status allocation_kept(uint64_t bytes, void **out)
{
	(void)bytes;
	allocations++;
	*out = &staged; /* no callback reads it: the load fails first */
	return STATUS_OK;
}

static uint64_t exchange_bytes;
static uint32_t exchanges_taken, exchanges_freed;

/* the first call has no room; the next one gives a stand-in, which nothing reads or fills: every read fails first */
MUST_CHECK static result_status exchange_counted(uint64_t bytes, void **out)
{
	exchange_bytes = bytes;
	exchanges_taken++;
	if (exchanges_taken == 1u)
		return STATUS_OUT_OF_MEMORY;
	*out = &staged;
	return STATUS_OK;
}

static void exchange_given_back(void *exchange)
{
	expect(exchange == &staged, "host embedding: its own memory goes back");
	exchanges_freed++;
}

MUST_CHECK static result_status
exchange_never(struct device_card *card, const void *exchange, uint64_t word)
{
	(void)card;
	(void)exchange;
	(void)word;
	expect(false, "host embedding: no word is written after a failed load");
	return STATUS_UNSUPPORTED;
}

/* A load of model whose embedding_in_host memory the backend has not, has no room for or gives; each fails, and the
 * memory it had goes back with the model. */
static void host_embedding_load(const struct pack_record *pack,
				const struct ds41f_tp2_model_description *asked,
				const struct storage_reader *reader)
{
	const uint32_t found = pack_find_tensor(pack, "embed.weight",
						sizeof("embed.weight") - 1u);
	enum turn { NO_MEMORY_KIND, NO_ROOM, READS_FAIL, TURNS };
	static const result_status answers[TURNS] = {
		[NO_MEMORY_KIND] = STATUS_UNSUPPORTED,
		[NO_ROOM] = STATUS_OUT_OF_MEMORY,
		[READS_FAIL] = STATUS_INPUT_OUTPUT_ERROR
	};
	for (uint32_t turn = 0; turn < TURNS; turn++) {
		struct ds41f_tp2_model *model = NULL;
		if (ds41f_tp2_model_create(pack, asked, &model) != STATUS_OK) {
			expect(false, "host embedding: a fresh load object");
			continue;
		}
		struct backend_operations backend = test_host_memory_backend;
		backend.staging_allocate = allocation_kept;
		backend.staging_retire = staging_retire;
		backend.launch_wait = card_wait;
		backend.peer_connect = peer_connect;
		backend.exchange_allocate =
			turn == NO_MEMORY_KIND ? NULL : exchange_counted;
		backend.exchange_free = exchange_given_back;
		backend.exchange_attach = exchange_never;
		struct device_card *cards[TEST_CARDS];
		for (uint32_t card = 0; card < TEST_CARDS; card++)
			cards[card] = (void *)&card_handles[card];
		struct ds41f_tp2_model_load_request request = {
			.backend = &backend,
			.cards = cards,
			.storage = &test_memory_storage,
			.reader = reader,
			.wait_limit_nanoseconds = TEST_WAIT_NANOSECONDS
		};
		for (uint32_t card = 0; card < DS41F_TP4_RANKS; card++)
			request.qualified_writer_masks[card] =
				((1u << DS41F_TP4_RANKS) - 1u) ^ (1u << card);
		const uint32_t taken = exchanges_taken;
		const result_status status =
			ds41f_tp2_model_load(model, &request);
		expect((status == answers[turn] ||
			(turn == READS_FAIL && status != STATUS_OK)) &&
			       !model->ready && exchanges_freed == 0 &&
			       exchanges_taken ==
				       taken + (turn == NO_MEMORY_KIND ? 0u :
									 1u),
		       "host embedding: the load fails and says why");
		expect((model->embedding_memory != NULL) ==
			       (turn == READS_FAIL),
		       "host embedding: the model keeps the memory it got");
		ds41f_tp2_model_destroy(model);
		expect(exchanges_freed == (turn == READS_FAIL ? 1u : 0u),
		       "host embedding: it goes with the model");
	}
	expect(found != PACK_NOT_FOUND &&
		       exchange_bytes ==
			       pack_extents_of(
				       pack)[pack_tensors_of(pack)[found]
						     .extent_index]
				       .byte_count,
	       "host embedding: the memory holds the embedding's extent");
	exchanges_taken = exchanges_freed = 0;
}

/* --tp_embedding_in_host: no card loads embed.weight, each holds an address word in its place, and nothing else
 * changes; refused where card 0 alone embeds. */
static void host_embedding_check(const struct pack_record *pack,
				 const struct storage_reader *reader)
{
	struct ds41f_tp2_model_description description = quad_all_make();
	struct ds41f_tp2_model *plain = NULL, *model = NULL, *refused = NULL;
	expect(ds41f_tp2_model_create(pack, &description, &plain) == STATUS_OK,
	       "host embedding: the split without it prepares");
	description.embedding_in_host = true;
	expect(ds41f_tp2_model_create(pack, &description, &model) == STATUS_OK,
	       "host embedding: the split with it prepares");
	const uint32_t found = pack_find_tensor(pack, "embed.weight",
						sizeof("embed.weight") - 1u);
	for (uint32_t card = 0;
	     plain != NULL && model != NULL && card < DS41F_TP4_RANKS; card++) {
		const struct linear_range whole =
			plain->views[card]
				->globals[DS41F_TENSOR_EMBEDDING]
				.stored;
		const struct linear_range word =
			model->views[card]
				->globals[DS41F_TENSOR_EMBEDDING]
				.stored;
		const struct ds41f_card *const with =
			&model->canonical->cards[card];
		const uint64_t before =
			plain->canonical->cards[card].arena_byte_count;
		expect(whole.byte_count == DS41F_DRAFT_EMBEDDING_BYTES &&
			       word.byte_count == BACKEND_ADDRESS_WORD_BYTES &&
			       word.byte_offset % DS41F_ARRAY_ALIGNMENT_BYTES ==
				       0 &&
			       word.byte_offset >= with->state_offset &&
			       word.byte_offset + word.byte_count <=
				       with->arena_byte_count,
		       "host embedding: an address word in the card's state");
		expect(with->arena_byte_count + whole.byte_count - before <=
			       TEST_HOST_EMBEDDING_ROUNDING,
		       "host embedding: the card is smaller by the table");
		expect(model->stages[card]->job_count + 1u ==
			       plain->stages[card]->job_count,
		       "host embedding: one tensor less to load");
		for (uint32_t job = 0; job < model->stages[card]->job_count;
		     job++)
			expect(model->stages[card]->jobs[job].tensor_index !=
				       found,
			       "host embedding: no card loads it");
	}
	ds41f_tp2_model_destroy(model);
	ds41f_tp2_model_destroy(plain);
	host_embedding_load(pack, &description, reader);
	description.replicated_embedding = false;
	expect(ds41f_tp2_model_create(pack, &description, &refused) !=
			       STATUS_OK &&
		       refused == NULL,
	       "host embedding: refused where card 0 alone embeds");
}

#if CHECKING_HOOKS_ENABLED
/* SF1 in the TP model (SFF2): the arena is an unaccounted MAP_NORESERVE mapping exactly when the request names an
 * external extent, else posix_memalign's as before. The arena's fault point fails the allocation after the choice is
 * recorded, so no host memory or card is touched. */
static void arena_choice(const struct pack_record *pack,
			 const struct storage_reader *reader)
{
	const uint32_t extents = pack_header_of(pack)->extent_count;
	unsigned char *const external = calloc(extents, 1);
	expect(external != NULL, "arena choice: the external extent flags");
	for (uint32_t external_tables = 0;
	     external != NULL && external_tables <= 1u; external_tables++) {
		struct ds41f_tp2_model_description description =
			description_make();
		struct ds41f_tp2_model *model = NULL;
		if (ds41f_tp2_model_create(pack, &description, &model) !=
		    STATUS_OK) {
			expect(false, "arena choice: a fresh load object");
			continue;
		}
		external[0] = (unsigned char)external_tables;
		struct backend_operations backend = test_host_memory_backend;
		backend.staging_allocate = allocation_kept;
		backend.staging_retire = staging_retire;
		backend.launch_wait = card_wait;
		backend.peer_connect = peer_connect;
		struct device_card *cards[TEST_CARDS];
		for (uint32_t card = 0; card < TEST_CARDS; card++)
			cards[card] = (void *)&card_handles[card];
		struct ds41f_tp2_model_load_request request = {
			.backend = &backend,
			.cards = cards,
			.storage = &test_memory_storage,
			.reader = reader,
			.wait_limit_nanoseconds = TEST_WAIT_NANOSECONDS,
			.external_host_extents = external
		};
		for (uint32_t card = 0; card < TEST_PRO; card++)
			request.qualified_writer_masks[card] = 1u
							       << (card ^ 1u);
		/* the draft pack has no HOST_ONLY extent: the plan is given host bytes, which the fault stops before
		 * any read */
		model->host_load.host_byte_count = TEST_HOST_BYTES;
		const uint64_t whole = (model->host_load.host_byte_count +
					TP_HOST_ARENA_PAGE_BYTES - 1u) /
				       TP_HOST_ARENA_PAGE_BYTES *
				       TP_HOST_ARENA_PAGE_BYTES;
		load_host_arena_last = (struct load_host_arena_record){ 0 };
		const bool armed = fault_arm("tp_host_arena", 1);
		const result_status status =
			ds41f_tp2_model_load(model, &request);
		const bool reached = fault_disarm() > 0;
		expect(armed && reached && status == STATUS_OUT_OF_MEMORY &&
			       !model->ready && model->host_arena == NULL &&
			       whole == TEST_HOST_PAGES *
						TP_HOST_ARENA_PAGE_BYTES,
		       "arena choice: the arena's allocation is reached and its failure fails the load");
		expect(external_tables != 0 ?
			       load_host_arena_last.flags ==
					       (MAP_PRIVATE | MAP_ANONYMOUS |
						MAP_NORESERVE) &&
				       load_host_arena_last.byte_count ==
					       whole + TP_HOST_ARENA_PAGE_BYTES :
			       load_host_arena_last.flags == 0 &&
				       load_host_arena_last.byte_count == whole,
		       external_tables != 0 ?
			       "arena choice: an external extent maps the arena with MAP_NORESERVE, one page longer" :
			       "arena choice: no external extent keeps posix_memalign's arena of the whole layout");
		ds41f_tp2_model_destroy(model);
	}
	free(external);
}
#endif

int main(void)
{
	struct pack_record *pack = NULL;
	struct ds41f_tp2_model *model = NULL;
	struct storage_reader *reader = NULL;
	const char *const paths[] = { "tables-only" };
	test_memory_storage_reset();
	const struct ds41f_test_model_v41_change change = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_NONE
	};
	bool ready = ds41f_test_model_v41_draft_pack_open(change, &pack) ==
			     STATUS_OK &&
		     test_memory_storage.reader_open(paths, 1, &reader) ==
			     STATUS_OK;
	struct ds41f_tp2_model_description description = description_make();
	if (ready)
		ready = ds41f_tp2_model_create(pack, &description, &model) ==
			STATUS_OK;
	expect(ready,
	       "cold full TP2 load object prepares from independent real-model metadata");
	if (ready) {
		metadata_check(model);
		struct ds41f_tp2_model *refused = NULL;
		description.limits.context_token_limit = DS41F_CONTEXT_GRANULE;
		expect(ds41f_tp2_model_create(pack, &description, &refused) ==
				       STATUS_INVALID_ARGUMENT &&
			       refused == NULL,
		       "small-context index scratch refused for TP only");
		description = description_make();
		description.cards[0].memory_free_bytes =
			model->canonical->cards[0].arena_byte_count +
			TEST_RESERVED_BYTES + TEST_KEPT_BYTES - 1u;
		expect(ds41f_tp2_model_create(pack, &description, &refused) ==
				       STATUS_OUT_OF_MEMORY &&
			       refused == NULL,
		       "arena plus reserved and kept bytes bounded before GPU open");
		load_failure(model, reader);
#if CHECKING_HOOKS_ENABLED
		arena_choice(pack, reader);
#endif
	}
	ds41f_tp2_model_destroy(model);
	ds41f_tp2_model_destroy(NULL);
	if (pack != NULL) {
		original_wide_scratch_check(pack, STEP_WIDE_LEAST_ROWS);
		original_wide_scratch_check(pack, STEP_WIDE_LEAST_ROWS *
							  DS41F_TP2_RANKS);
		original_wide_scratch_check(pack, LINEAR_WIDE_MOST_ROWS);
		decode_lane_check(pack);
	}
	pack_close(pack);
	test_memory_storage.reader_close(reader);
	test_memory_storage_reset();
	reader = NULL;
	pack = NULL;
	const struct ds41f_test_model_v41_change exl3 = {
		.kind = DS41F_TEST_MODEL_V41_CHANGE_EXL3
	};
	expect(ds41f_test_model_v41_draft_pack_open(exl3, &pack) == STATUS_OK,
	       "original wide scratch: independent EXL3 metadata opens");
	if (pack != NULL) {
		exl3_wide_scratch_check(pack, STEP_WIDE_LEAST_ROWS);
		exl3_wide_scratch_check(pack,
					STEP_WIDE_LEAST_ROWS * DS41F_TP2_RANKS);
		exl3_wide_scratch_check(pack, LINEAR_WIDE_MOST_ROWS);
	}
	pack_close(pack);
	test_memory_storage_reset();
	pack = NULL;
	expect(ds41f_test_model_v41_tower_pack_open(exl3, &pack) == STATUS_OK,
	       "images: the EXL3 metadata with the image encoder opens");
	const bool reads = test_memory_storage.reader_open(paths, 1, &reader) ==
			   STATUS_OK;
	expect(reads, "host embedding: the tables' reader opens");
	if (pack != NULL && reads) {
		images_check(pack);
		host_embedding_check(pack, reader);
	}
	pack_close(pack);
	test_memory_storage.reader_close(reader);
	test_memory_storage_reset();
	if (failures == 0)
		(void)puts(
			"TP2 model: cold metadata/ownership/budget and failed-load retirement fixture passed");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
