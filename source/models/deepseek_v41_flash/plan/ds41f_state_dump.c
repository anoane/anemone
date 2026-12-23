/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_state_dump.c: the draft ring and state digest dumps.
 */
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <string.h>
#include <unistd.h>

#include "common/hooks.h"
#include "models/deepseek_v41_flash/attention/ds41f_attention_state_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "ds41f_plan.h"
#include "engine/formats/digest/pack_digest.h"
#include "models/model_program.h"
#include "ds41f_state_dump.h"
#include "engine/program/step_records.h"
#include "common/status.h"
#include "engine/program/program_records.h"
#include "engine/backend/backend_seam.h"
#include "engine/program/arena_range.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "engine/library/sampling/sampler_shard_records.h"

#define DRAFT_RING_DUMP_ROWS \
	512u /* the dump's window rows of session 0, positions 0 .. 511, a draft stage */
#define DIGEST_MIX_PRIME \
	1099511628211ull /* FNV-1a 64: mixes a layer's tensor digests in order */
#define DRAFT_LAST_STAGE \
	2u /* the dump's third draft stage ring (DS41F_DRAFT_STAGES) */
/* the dump's four pieces of the draft logits' first 2 MiB */
enum draft_logits_piece {
	DRAFT_LOGITS_FIRST,
	DRAFT_LOGITS_SECOND,
	DRAFT_LOGITS_THIRD,
	DRAFT_LOGITS_FOURTH
};

/* The digest of the words that hold range on card (the backend digests whole words). */
MUST_CHECK static result_status
aligned_digest(const struct backend_operations *backend,
	       struct device_card *card, uint64_t wait_limit_nanoseconds,
	       struct linear_range range, uint64_t *digest_out)
{
	const uint64_t word = PACK_DIGEST_WORD_BYTES,
		       first = range.byte_offset / word * word;
	const uint64_t end =
		(range.byte_offset + range.byte_count + word - 1u) / word *
		word;
	return backend->digest(card, first, end - first, wait_limit_nanoseconds,
			       digest_out);
}

/* generate diagnostics (--dump_draft_ring): on the result card, session 0's window rows 0 .. DRAFT_RING_DUMP_ROWS - 1
 * of each draft stage's ring, stage by stage, then the last draft's rotations (8 rows), step area, collapse rows,
 * result areas, normed rows (HIDDEN, 8 rows) and Markov rows, to path, behind the generation. */
MUST_CHECK static result_status
draft_ring_dump(const struct ds41f_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		uint64_t wait_limit_nanoseconds, const char *path, FILE *errors)
{
	const uint32_t card = plan->result_card;
	const uint64_t bytes =
		(uint64_t)DRAFT_RING_DUMP_ROWS * DS41F_STATE_ROW_BYTES;
	const uint64_t positions = plan->limits.draft_positions,
		       *const arrays = plan->cards[card].array_offset;
	const struct linear_range ranges[] = {
		{ plan->cards[card].ring_offset[DS41F_DRAFT_FIRST_LAYER],
		  bytes },
		{ plan->cards[card].ring_offset[DS41F_DRAFT_FIRST_LAYER + 1u],
		  bytes },
		{ plan->cards[card].ring_offset[DS41F_DRAFT_FIRST_LAYER +
						DRAFT_LAST_STAGE],
		  bytes },
		{ arrays[DS41F_ARRAY_ROTATION],
		  (uint64_t)(LINEAR_MAXIMUM_ROWS * DS41F_ROTATION_ROW_BYTES) },
		{ arrays[DS41F_ARRAY_DRAFT_STEP],
		  STEP_BLOCK_BYTES_VALUE + positions * STEP_ROW_BYTES_VALUE },
		{ arrays[DS41F_ARRAY_DRAFT_COLLAPSE],
		  positions * DS41F_HIDDEN_ROW_BYTES },
		{ arrays[DS41F_ARRAY_DRAFT_RESULTS],
		  positions * STEP_DRAFT_RESULT_BYTES },
		{ arrays[DS41F_ARRAY_HIDDEN],
		  (uint64_t)(LINEAR_MAXIMUM_ROWS * DS41F_HIDDEN_ROW_BYTES) },
		{ arrays[DS41F_ARRAY_DRAFT_MARKOV],
		  positions * DS41F_MARKOV_RANK * sizeof(uint16_t) },
		/* the draft logits' first 2 MiB (DIAG_DRAFT_PROBE's probes; else the logits) */
		{ arrays[DS41F_ARRAY_DRAFT_LOGITS], bytes },
		{ arrays[DS41F_ARRAY_DRAFT_LOGITS] + bytes, bytes },
		{ arrays[DS41F_ARRAY_DRAFT_LOGITS] + DRAFT_LOGITS_THIRD * bytes,
		  bytes },
		{ arrays[DS41F_ARRAY_DRAFT_LOGITS] +
			  DRAFT_LOGITS_FOURTH * bytes,
		  bytes },
	};
	void *staging = NULL;
	result_status status = backend->staging_allocate(bytes, &staging);
	FILE *const file = status == STATUS_OK ? fopen(path, "wb") : NULL;
	status = status == STATUS_OK && file == NULL ?
			 STATUS_INPUT_OUTPUT_ERROR :
			 status;
	for (uint32_t range = 0;
	     range < sizeof(ranges) / sizeof(ranges[0]) && status == STATUS_OK;
	     range++) {
		uint64_t ticket = 0;
		const uint64_t range_bytes = ranges[range].byte_count;
		status = range_bytes > bytes ?
				 STATUS_INVALID_ARGUMENT :
				 backend->download_begin(
					 cards[card], ranges[range].byte_offset,
					 staging, range_bytes, &ticket);
		status = status == STATUS_OK ?
				 backend->upload_wait(cards[card], ticket,
						      wait_limit_nanoseconds) :
				 status;
		status = status == STATUS_OK && fwrite(staging, 1, range_bytes,
						       file) != range_bytes ?
				 STATUS_INPUT_OUTPUT_ERROR :
				 status;
	}
	status = file != NULL && fclose(file) != 0 && status == STATUS_OK ?
			 STATUS_INPUT_OUTPUT_ERROR :
			 status;
	if (staging != NULL)
		backend->staging_free(staging);
	/* the weights the result card holds, digested (memory a step might overwrite): each walk layer's tensors mixed
	 * into one line (the draft stages' one a tensor too), the globals and the draft's globals one a line */
	for (uint32_t layer = 0;
	     layer < DS41F_WALK_LAYERS && status == STATUS_OK; layer++) {
		uint64_t mixed = 0;
		for (uint32_t index = 0;
		     index < DS41F_TENSOR_LAYER_COUNT && status == STATUS_OK;
		     index++) {
			const struct ds41f_tensor *const tensor =
				&plan->layer_tensors[layer][index];
			uint64_t digest = 0;
			if (tensor->stored.byte_count == 0 ||
			    tensor->card != card)
				continue;
			status = aligned_digest(backend, cards[card],
						wait_limit_nanoseconds,
						tensor->stored, &digest);
			mixed = (mixed ^ digest) * DIGEST_MIX_PRIME;
			if (layer >= DS41F_DRAFT_FIRST_LAYER)
				(void)fprintf(errors,
					      "weights draft stage %" PRIu32
					      " tensor %" PRIu32
					      " digest %016" PRIx64 "\n",
					      layer - DS41F_DRAFT_FIRST_LAYER,
					      index, digest);
		}
		(void)fprintf(errors,
			      "weights layer %" PRIu32 " digest %016" PRIx64
			      "\n",
			      layer, mixed);
	}
	for (uint32_t index = 0;
	     index < DS41F_TENSOR_GLOBALS + DS41F_TENSOR_DRAFT_GLOBALS &&
	     status == STATUS_OK;
	     index++) {
		const struct ds41f_tensor *const tensor =
			index < DS41F_TENSOR_GLOBALS ?
				&plan->globals[index] :
				&plan->draft_globals[index -
						     DS41F_TENSOR_GLOBALS];
		uint64_t digest = 0;
		if (tensor->stored.byte_count == 0 || tensor->card != card)
			continue;
		status = aligned_digest(backend, cards[card],
					wait_limit_nanoseconds, tensor->stored,
					&digest);
		(void)fprintf(errors,
			      "weights global %" PRIu32 " digest %016" PRIx64
			      "\n",
			      index, digest);
	}
	return status;
}

/* generate and serve diagnostics (DIAG_STATE_DIGESTS in the environment): behind the generation or the served
 * requests, the digest of every STATE_DIGEST_BLOCK_BYTES block of each session's state on each card, a line each on
 * stderr: per walk layer the card holds, its ring, compressor (a block a slot: only an open group's is read again),
 * pool, key tiles and prompt checkpoint (two runs' lines name the first layer, kind and block they differ in: which
 * rows' arithmetic depends on the chunking). */
#define STATE_DIGEST_BLOCK_BYTES UINT64_C(65536)
#define STATE_DIGEST_SLOT_BYTES \
	(DS41F_COMPRESSOR_SESSION_BYTES / DS41F_ATTENTION_COMPRESSOR_SLOTS)
#define STATE_DIGEST_KINDS 5u
#define STATE_DIGEST_COMPRESSOR 1u /* in kind_names */
MUST_CHECK static result_status
session_digests(const struct ds41f_plan *plan,
		const struct backend_operations *backend,
		struct device_card *const *cards,
		uint64_t wait_limit_nanoseconds, uint32_t session, FILE *errors)
{
	static const char *const kind_names[STATE_DIGEST_KINDS] = {
		"ring", "compressor", "pool", "keys", "window"
	};
	result_status status = STATUS_OK;
	for (uint32_t card = 0; card < plan->card_count && status == STATUS_OK;
	     card++) {
		const struct ds41f_card *const holder = &plan->cards[card];
		const uint64_t layers = ds41f_walk_layers(holder);
		for (uint32_t layer = 0;
		     layer < DS41F_WALK_LAYERS && status == STATUS_OK;
		     layer++) {
			if ((layers >> layer & 1u) == 0)
				continue;
			const struct linear_range ranges[STATE_DIGEST_KINDS] = {
				{ holder->ring_offset[layer],
				  DS41F_RING_SESSION_BYTES },
				{ holder->compressor_offset[layer],
				  DS41F_COMPRESSOR_SESSION_BYTES },
				{ holder->pool_offset[layer],
				  plan->pool_session_bytes[layer] },
				{ holder->key_tiles_offset[layer],
				  plan->key_session_bytes[layer] },
				{ holder->checkpoint_offset[layer],
				  DS41F_CHECKPOINT_SESSION_BYTES }
			};
			for (uint32_t kind = 0;
			     kind < STATE_DIGEST_KINDS && status == STATUS_OK;
			     kind++) {
				const uint64_t bytes = ranges[kind].byte_count;
				const uint64_t block =
					kind == STATE_DIGEST_COMPRESSOR ?
						STATE_DIGEST_SLOT_BYTES :
						STATE_DIGEST_BLOCK_BYTES;
				for (uint64_t done = 0;
				     ranges[kind].byte_offset !=
					     PROGRAM_NOWHERE &&
				     done < bytes && status == STATUS_OK;
				     done += block) {
					const struct linear_range part = {
						ranges[kind].byte_offset +
							session * bytes + done,
						bytes - done < block ?
							bytes - done :
							block
					};
					uint64_t digest = 0;
					status = aligned_digest(
						backend, cards[card],
						wait_limit_nanoseconds, part,
						&digest);
					(void)fprintf(errors,
						      "state session %" PRIu32
						      " card %" PRIu32
						      " layer %" PRIu32
						      " %s block %" PRIu64
						      " digest %016" PRIx64
						      "\n",
						      session, card, layer,
						      kind_names[kind],
						      done / block, digest);
				}
			}
		}
	}
	return status;
}

MUST_CHECK static result_status
state_digests(const struct ds41f_plan *plan,
	      const struct backend_operations *backend,
	      struct device_card *const *cards, uint64_t wait_limit_nanoseconds,
	      FILE *errors)
{
	result_status status = STATUS_OK;
	for (uint32_t session = 0;
	     session < plan->limits.session_capacity && status == STATUS_OK;
	     session++)
		status = session_digests(plan, backend, cards,
					 wait_limit_nanoseconds, session,
					 errors);
	return status;
}

/* generate and capture diagnostics (DIAG_MOE_STATS=path): each card's prefill-call sums of every layer
 * (exl3_tcp_stats_words a layer, exl3_tc_records.h) appended to path card by card, then zeroed; NULL path: zeroed only
 * (before the generation). DIAG_MOE_ROWS: each layer a card records, its rows (exl3_tcp_row_bytes each) to
 * path.layer<l>, then its count zeroed. */
#define MOE_STATS_CHUNK_BYTES (16ull << 20)
#define MOE_ROWS_PATH_BYTES 4096u
#define MOE_ROWS_SUFFIX ".layer"
MUST_CHECK static result_status
moe_rows(const struct ds41f_card *plan_card, uint32_t card, uint32_t layer,
	 const struct backend_operations *backend, struct device_card *device,
	 uint64_t wait_limit_nanoseconds, const char *path, void *staging,
	 FILE *errors)
{
	const uint64_t region = ds41f_moe_rows_region(plan_card, layer);
	const uint64_t row_bytes =
		exl3_tcp_row_bytes(DS41F_HIDDEN, DS41F_EXPERTS_PER_ROW);
	uint64_t ticket = 0, rows = 0;
	result_status status = backend->download_begin(
		device, region, staging, EXL3_TCP_ROWS_HEADER_BYTES, &ticket);
	status = status == STATUS_OK ?
			 backend->upload_wait(device, ticket,
					      wait_limit_nanoseconds) :
			 status;
	if (status != STATUS_OK)
		return status;
	memcpy(&rows, staging, sizeof(rows));
	rows = rows < plan_card->moe_rows_slots ? rows :
						  plan_card->moe_rows_slots;
	char name[MOE_ROWS_PATH_BYTES];
	FILE *file = NULL;
	if (path != NULL) {
		const int length = snprintf(name, sizeof(name), "%s%s%" PRIu32,
					    path, MOE_ROWS_SUFFIX, layer);
		file = length > 0 && (size_t)length < sizeof(name) ?
			       fopen(name, "wb") :
			       NULL;
		status = file == NULL ? STATUS_INPUT_OUTPUT_ERROR : status;
	}
	const uint64_t bytes = file != NULL ? rows * row_bytes : 0;
	for (uint64_t done = 0; done < bytes && status == STATUS_OK;
	     done += MOE_STATS_CHUNK_BYTES) {
		const uint64_t chunk = bytes - done < MOE_STATS_CHUNK_BYTES ?
					       bytes - done :
					       MOE_STATS_CHUNK_BYTES;
		status = backend->download_begin(
			device, region + EXL3_TCP_ROWS_HEADER_BYTES + done,
			staging, chunk, &ticket);
		status = status == STATUS_OK ?
				 backend->upload_wait(device, ticket,
						      wait_limit_nanoseconds) :
				 status;
		status = status == STATUS_OK && fwrite(staging, 1, chunk,
						       file) != chunk ?
				 STATUS_INPUT_OUTPUT_ERROR :
				 status;
	}
	status = file != NULL && fclose(file) != 0 && status == STATUS_OK ?
			 STATUS_INPUT_OUTPUT_ERROR :
			 status;
	memset(staging, 0, EXL3_TCP_ROWS_HEADER_BYTES);
	status = status == STATUS_OK ?
			 backend->upload_begin(device, region, staging,
					       EXL3_TCP_ROWS_HEADER_BYTES,
					       &ticket) :
			 status;
	status = status == STATUS_OK ?
			 backend->upload_wait(device, ticket,
					      wait_limit_nanoseconds) :
			 status;
	(void)fprintf(errors,
		      "moe rows card %" PRIu32 ": layer %" PRIu32 ", %" PRIu64
		      " rows %s\n",
		      card, layer, rows,
		      path != NULL ? "written, zeroed" : "zeroed");
	return status;
}

MUST_CHECK static result_status
moe_stats(const struct ds41f_plan *plan,
	  const struct backend_operations *backend,
	  struct device_card *const *cards, uint64_t wait_limit_nanoseconds,
	  const char *path, FILE *errors)
{
	const uint64_t bytes =
		DS41F_LAYERS *
		exl3_tcp_stats_words(DS41F_EXPERTS, DS41F_HIDDEN) *
		sizeof(float);
	void *staging = NULL;
	result_status status =
		backend->staging_allocate(MOE_STATS_CHUNK_BYTES, &staging);
	FILE *const file =
		status == STATUS_OK && path != NULL ? fopen(path, "wb") : NULL;
	status = status == STATUS_OK && path != NULL && file == NULL ?
			 STATUS_INPUT_OUTPUT_ERROR :
			 status;
	for (uint32_t card = 0; card < plan->card_count && status == STATUS_OK;
	     card++) {
		const uint64_t offset = plan->cards[card].moe_stats_offset;
		for (uint64_t done = 0;
		     offset != 0 && done < bytes && status == STATUS_OK;
		     done += MOE_STATS_CHUNK_BYTES) {
			const uint64_t chunk =
				bytes - done < MOE_STATS_CHUNK_BYTES ?
					bytes - done :
					MOE_STATS_CHUNK_BYTES;
			uint64_t ticket = 0;
			if (file != NULL) {
				status = backend->download_begin(cards[card],
								 offset + done,
								 staging, chunk,
								 &ticket);
				status =
					status == STATUS_OK ?
						backend->upload_wait(
							cards[card], ticket,
							wait_limit_nanoseconds) :
						status;
				status = status == STATUS_OK &&
							 fwrite(staging, 1,
								chunk,
								file) != chunk ?
						 STATUS_INPUT_OUTPUT_ERROR :
						 status;
			}
			memset(staging, 0, chunk);
			status = status == STATUS_OK ?
					 backend->upload_begin(cards[card],
							       offset + done,
							       staging, chunk,
							       &ticket) :
					 status;
			status = status == STATUS_OK ?
					 backend->upload_wait(
						 cards[card], ticket,
						 wait_limit_nanoseconds) :
					 status;
		}
		if (offset != 0)
			(void)fprintf(errors,
				      "moe stats card %" PRIu32 ": %" PRIu64
				      " bytes %s\n",
				      card, bytes,
				      file != NULL ? "written, zeroed" :
						     "zeroed");
		for (uint32_t layer = 0;
		     layer < DS41F_LAYERS && status == STATUS_OK; layer++)
			status = ds41f_moe_rows_region(&plan->cards[card],
						       layer) != 0 ?
					 moe_rows(&plan->cards[card], card,
						  layer, backend, cards[card],
						  wait_limit_nanoseconds, path,
						  staging, errors) :
					 status;
	}
	status = file != NULL && fclose(file) != 0 && status == STATUS_OK ?
			 STATUS_INPUT_OUTPUT_ERROR :
			 status;
	if (staging != NULL)
		backend->staging_free(staging);
	return status;
}

/* DIAG_SAMPLER_NUCLEUS: a line a card, its sampler shard's rows (the decode lane's with them) by who found their
 * nucleus (the same on every card) */
MUST_CHECK static result_status
sampler_counts(const struct ds41f_plan *plan,
	       const struct backend_operations *backend,
	       struct device_card *const *cards,
	       uint64_t wait_limit_nanoseconds, FILE *errors)
{
	void *staging = NULL;
	result_status status =
		backend->staging_allocate(SAMPLER_SHARD_COUNTS_BYTES, &staging);
	for (uint32_t card = 0; card < plan->card_count && status == STATUS_OK;
	     card++) {
		const uint64_t blocks[] = {
			plan->cards[card].sampler_counts_offset,
			plan->cards[card].lane_sampler_counts_offset
		};
		uint32_t rows[SAMPLER_SHARD_COUNTS] = { 0 };
		for (size_t block = 0;
		     block < sizeof(blocks) / sizeof(blocks[0]) &&
		     blocks[block] != 0 && status == STATUS_OK;
		     block++) {
			uint64_t ticket = 0;
			status = backend->download_begin(
				cards[card], blocks[block], staging,
				SAMPLER_SHARD_COUNTS_BYTES, &ticket);
			status = status == STATUS_OK ?
					 backend->upload_wait(
						 cards[card], ticket,
						 wait_limit_nanoseconds) :
					 status;
			uint32_t counted[SAMPLER_SHARD_COUNTS] = { 0 };
			if (status == STATUS_OK)
				memcpy(counted, staging, sizeof(counted));
			for (uint32_t way = 0; way < SAMPLER_SHARD_COUNTS;
			     way++)
				rows[way] += counted[way];
		}
		if (blocks[0] == 0 || status != STATUS_OK)
			continue;
		(void)fprintf(errors,
			      "sampler nucleus card %" PRIu32 ": %" PRIu32
			      " rows by the lists; by the search %" PRIu32
			      " (a list full), %" PRIu32
			      " (the lists under top_p), %" PRIu32
			      " (no lists)\n",
			      card, rows[SAMPLER_SHARD_COUNT_LISTED],
			      rows[SAMPLER_SHARD_COUNT_FULL],
			      rows[SAMPLER_SHARD_COUNT_SHORT],
			      rows[SAMPLER_SHARD_COUNT_UNLISTED]);
	}
	if (staging != NULL)
		backend->staging_free(staging);
	return status;
}

MUST_CHECK result_status ds41f_state_dump(
	const struct ds41f_plan *plan, const struct backend_operations *backend,
	struct device_card *const *cards, uint64_t wait_limit_nanoseconds,
	enum model_state_dump what, const char *path, FILE *errors)
{
	return what == MODEL_DUMP_DRAFT_RING ?
		       draft_ring_dump(plan, backend, cards,
				       wait_limit_nanoseconds, path, errors) :
	       what == MODEL_DUMP_MOE_STATS ?
		       moe_stats(plan, backend, cards, wait_limit_nanoseconds,
				 path, errors) :
	       what == MODEL_DUMP_SAMPLER_COUNTS ?
		       sampler_counts(plan, backend, cards,
				      wait_limit_nanoseconds, errors) :
		       state_digests(plan, backend, cards,
				     wait_limit_nanoseconds, errors);
}
