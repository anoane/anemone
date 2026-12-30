/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The separate card owns the four input banks, the graphs and the pinned
 * reply allocation. The four ranks still own the step and its outputs. */
#include "ds41f_sum_trunk.h"
#include "common/refusal.h"
#include "ds41f_tp_model.h"
#include "ds41f_tp_layer.h"
#include "models/model_tensor.h"
#include "models/deepseek_v41_flash/builder/ds41f_builder.h"
#include "engine/library/prepare_checks.h"

#include <inttypes.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define SUM_COUNT \
	(DS41F_DECODER_FIRST_LAYER * DS41F_SUM_SITES * DS41F_SUM_BANKS)
#define SUM_PILOT UINT64_C(0x1310010110010011)
_Static_assert(DS41F_SUM_SLAB_BYTES %
			       (DS41F_SUM_VECTOR_BYTES * DS41F_SUM_THREADS) ==
		       0,
	       "whole blocks");
_Static_assert(DS41F_TP_SPLIT_MOST_ROWS == DS41F_SUM_SLOTS * DS41F_SUM_SLAB,
	       "two banks of slots");

void ds41f_sum_close(struct ds41f_sum_card *sum)
{
	if (sum == NULL)
		return;
	/* The rank cards are closed first. A failed close retains the mapping
     * used by the outstanding graph until process exit. */
	const bool closed = sum->card == NULL ||
			    sum->backend->card_close(sum->card, sum->wait);
	if (!closed)
		LOG_ERROR(
			"sum card did not close, keeping its page-locked replies");
	if (closed && sum->host != NULL)
		sum->backend->exchange_free(sum->host);
	for (uint32_t i = 0; i < DS41F_SUM_WIDTHS - 1u; i++) {
		struct ds41f_sum_card *const small = sum->smaller[i];
		if (small == NULL)
			continue;
		free(small->launches);
		free(small->trunk);
		free(small);
	}
	free(sum->trunk);
	free(sum->launches);
	free(sum);
}

MUST_CHECK static result_status drained(struct ds41f_sum_card *sum,
					struct device_card *card,
					result_status status)
{
	const result_status waited = sum->backend->launch_wait(card, sum->wait);
	return status == STATUS_OK ? waited : status;
}

result_status ds41f_sum_transfer(struct ds41f_sum_card *sum,
				 struct device_card *card, uint64_t at,
				 void *memory, uint64_t bytes, bool read_back)
{
	uint64_t ticket = 0;
	const result_status status =
		read_back ? sum->backend->download_begin(card, at, memory,
							 bytes, &ticket) :
			    sum->backend->upload_begin(card, at, memory, bytes,
						       &ticket);
	return status == STATUS_OK ?
		       sum->backend->upload_wait(card, ticket, sum->wait) :
		       status;
}

void ds41f_sum_launch_set(struct kernel_launch *launch, uint32_t kernel,
			  const struct ds41f_sum_arguments *a, bool reduce)
{
	prepare_launch_fill(
		launch, kernel,
		reduce ? a->stride / DS41F_SUM_HALF_SLABS / DS41F_SUM_THREADS :
			 1u,
		1u, reduce ? DS41F_SUM_THREADS : DS41F_SUM_WAIT_THREADS, 0, a,
		sizeof(*a));
}

/* Prove all four remote publications against an independent host read
 * from the receiving arena. Then reset every slot while drained. */
MUST_CHECK static result_status routes_ready(struct ds41f_sum_card *sum,
					     struct device_card **cards,
					     unsigned char *scratch)
{
	const struct backend_operations *const backend = sum->backend;
	memset(scratch, 0, DS41F_SUM_INPUT);
	result_status status = ds41f_sum_transfer(sum, sum->card, 0, scratch,
						  DS41F_SUM_INPUT, false);
	for (uint32_t rank = 0; status == STATUS_OK && rank < DS41F_SUM_RANKS;
	     rank++) {
		struct device_card *const card = cards[rank];
		const uint64_t at = sum->control[rank];
		const struct ds41f_sum_arguments a = {
			.control = at,
			.step = at +
				offsetof(struct ds41f_sum_control, sequence),
			.rank = rank,
			.tag = rank + 1u
		};
		const uint64_t identity = SUM_PILOT + rank;
		memcpy(scratch + offsetof(struct ds41f_sum_control, sequence),
		       &identity, sizeof(identity));
		status = ds41f_sum_transfer(sum, card, at, scratch,
					    DS41F_SUM_LINE, false);
		status = DS41F_THEN(backend->peer_connect(
			card, sum->card, 0,
			at + offsetof(struct ds41f_sum_control, peer)));
		status = DS41F_THEN(
			backend->exchange_attach(card, sum->host, at));
		struct kernel_launch launch;
		ds41f_sum_launch_set(&launch, sum->post[rank], &a, false);
		status = DS41F_THEN(backend->launch_run(card, &launch, 1));
		status = drained(sum, card, status);
		status = DS41F_THEN(ds41f_sum_transfer(
			sum, sum->card, (uint64_t)(rank + 1u) * DS41F_SUM_LINE,
			scratch, DS41F_SUM_LINE, true));
		uint32_t generation = 0, tag = 0;
		uint64_t sequence = 0;
		memcpy(&generation, scratch, sizeof(generation));
		memcpy(&tag, scratch + sizeof(generation), sizeof(tag));
		memcpy(&sequence, scratch + sizeof(generation) + sizeof(tag),
		       sizeof(sequence));
		if (status == STATUS_OK &&
		    (generation != 1u || tag != a.tag || sequence != identity))
			status = STATUS_DEVICE_ERROR;
		memset(scratch, 0, DS41F_SUM_LINE);
		const uint32_t start =
			offsetof(struct ds41f_sum_control, sequence);
		status = DS41F_THEN(
			ds41f_sum_transfer(sum, card, at + start, scratch,
					   DS41F_SUM_LINE - start, false));
	}
	status = DS41F_THEN(ds41f_sum_transfer(sum, sum->card, 0, scratch,
					       DS41F_SUM_INPUT, false));
	status = DS41F_THEN(backend->exchange_attach(sum->card, sum->host, 0));
	return drained(sum, sum->card, status);
}

/* The auxiliary device has no model or session slots of its own.
 * Check it before opening the four ranks and again before using it. */
MUST_CHECK static result_status
sum_available(const struct model_tensor_load_request *request, uint32_t ordinal)
{
	const struct backend_operations *const backend = request->backend;
	const result_status status = backend->card_idle == NULL ?
					     STATUS_UNSUPPORTED :
					     backend->card_idle(ordinal);
	if (status == STATUS_UNSUPPORTED) {
		(void)fprintf(
			request->out,
			"warning: --tp_sum_card=%" PRIu32
			" may be shared (NVML occupancy or process identity unknown)\n",
			ordinal);
		return STATUS_OK;
	}
	if (status != STATUS_OK)
		REFUSED("--tp_sum_card=%" PRIu32 " %s", ordinal,
			status == STATUS_BUSY_VALUE ?
				"is busy with another compute client" :
				"cannot check the device");
	return status;
}

result_status ds41f_sum_plan(struct ds41f_tp2_model *model,
			     const struct model_tensor_load_request *request,
			     uint32_t ordinal)
{
	const struct backend_operations *const backend = request->backend;
	const uint32_t rows = model->canonical->limits.row_capacity;
	if (request->card_count != DS41F_SUM_RANKS || model->sum != NULL ||
	    (rows != DS41F_TP_SPLIT_MOST_ROWS && rows != DS41F_TP_LARGE_ROWS)) {
		REFUSED("--tp_sum_card needs four ranks and one 2048- or 4096-row front");
		return STATUS_UNSUPPORTED;
	}
	if (model->description.embedding_in_host || model->description.images) {
		REFUSED("--tp_sum_card needs device embeddings and a text-only plan");
		return STATUS_UNSUPPORTED;
	}
	if (backend->exchange_allocate == NULL ||
	    backend->exchange_attach == NULL ||
	    backend->exchange_free == NULL || backend->graph_capture == NULL ||
	    backend->graph_run == NULL || backend->peer_connect == NULL) {
		REFUSED("--tp_sum_card needs peer writes, step graphs and page-locked exchange memory");
		return STATUS_UNSUPPORTED;
	}
	for (uint32_t rank = 0; rank < DS41F_SUM_RANKS; rank++) {
		if (request->card_order[rank] == ordinal ||
		    model->description.cards[rank].arithmetic_class !=
			    ARITHMETIC_CLASS_SM_80) {
			REFUSED("--tp_sum_card=%" PRIu32
				" needs a separate class 120 card beside four class 80 ranks",
				ordinal);
			return STATUS_INVALID_ARGUMENT;
		}
	}
	struct card_description_record description;
	uint32_t count = 0;
	result_status status = backend->card_count(&count);
	if (status != STATUS_OK || ordinal >= count) {
		REFUSED("--tp_sum_card=%" PRIu32
			" is missing from the visible cards",
			ordinal);
		return status != STATUS_OK ? status : STATUS_INVALID_ARGUMENT;
	}
	status = backend->card_describe(ordinal, &description);
	if (status != STATUS_OK ||
	    description.arithmetic_class != ARITHMETIC_CLASS_SM_120) {
		REFUSED("--tp_sum_card=%" PRIu32 " must be a class 120 card",
			ordinal);
		return status != STATUS_OK ? status : STATUS_UNSUPPORTED;
	}
	status = sum_available(request, ordinal);
	if (status != STATUS_OK)
		return status;
	struct ds41f_sum_card *const sum = calloc(1, sizeof(*sum));
	if (sum == NULL)
		return STATUS_OUT_OF_MEMORY;
	model->sum = sum;
	sum->rows = rows;
	sum->backend = backend;
	sum->wait = request->wait_limit_nanoseconds;
	status = ds41f_sum_layout(sum, model);
	if (status != STATUS_OK) {
		REFUSED("--tp_sum_card cannot plan the arena for split Engram and front weights");
		return status;
	}
	(void)fprintf(request->out,
		      "TP sum card plan %" PRIu32 " rows=%" PRIu32
		      " arena=%" PRIu64 " reserve=%" PRIu64 " free=%" PRIu64
		      " page-locked=%" PRIu64 " bytes\n",
		      ordinal, rows, sum->bytes,
		      description.memory_reserved_bytes,
		      description.memory_free_bytes, sum->host_bytes);
	if (sum->shared || sum->packed)
		(void)fprintf(request->out,
			      "TP sum card shared=%u packed=%u nodes=%" PRIu32
			      "\n",
			      (unsigned)sum->shared, (unsigned)sum->packed,
			      sum->capacity);
	if (description.memory_free_bytes < sum->bytes ||
	    description.memory_reserved_bytes >
		    description.memory_free_bytes - sum->bytes) {
		REFUSED("--tp_sum_card=%" PRIu32
			" lacks room for the planned arena and driver reserve",
			ordinal);
		return STATUS_OUT_OF_MEMORY;
	}
	return STATUS_OK;
}

result_status ds41f_sum_open(struct ds41f_tp2_model *model,
			     const struct model_tensor_load_request *request,
			     uint32_t ordinal)
{
	struct ds41f_sum_card *const sum = model->sum;
	const struct backend_operations *const backend = request->backend;
	if (sum == NULL || sum->card != NULL)
		return STATUS_INVALID_ARGUMENT;
	result_status status = sum_available(request, ordinal);
	if (status != STATUS_OK)
		return status;
	sum->launches = calloc(sum->capacity, sizeof(*sum->launches));
	if (sum->launches == NULL)
		return STATUS_OUT_OF_MEMORY;
	status = backend->card_open(ordinal, sum->bytes, &sum->card);
	status = DS41F_THEN(
		backend->exchange_allocate(sum->host_bytes, &sum->host));
	if (status == STATUS_OK)
		memset(sum->host, 0, (size_t)DS41F_SUM_HEADER);
	const uint32_t bytes = sizeof(struct ds41f_sum_arguments);
	status = DS41F_THEN(backend->kernel_prepare(sum->card, DS41F_SUM_MODULE,
						    "sum_arrive", bytes,
						    &sum->arrive));
	status = DS41F_THEN(backend->kernel_prepare(sum->card, DS41F_SUM_MODULE,
						    "sum_reduce", bytes,
						    &sum->reduce));
	status = DS41F_THEN(backend->kernel_prepare(
		sum->card, DS41F_SUM_MODULE, "sum_reply", bytes, &sum->reply));
	for (uint32_t rank = 0; status == STATUS_OK && rank < DS41F_SUM_RANKS;
	     rank++) {
		sum->control[rank] =
			model->canonical->cards[rank].arena_byte_count -
			DS41F_SUM_LINE;
		status = backend->kernel_prepare(request->cards[rank],
						 DS41F_SUM_MODULE, "sum_post",
						 bytes, &sum->post[rank]);
		status = DS41F_THEN(backend->kernel_prepare(
			request->cards[rank], DS41F_SUM_MODULE, "sum_wait",
			bytes, &sum->receive[rank]));
		if (sum->packed)
			status = DS41F_THEN(backend->kernel_prepare(
				request->cards[rank], DS41F_SUM_WIRE_MODULE,
				"sum_pack",
				sizeof(struct ds41f_sum_pack_arguments),
				&sum->pack[rank]));
		if (sum->packed && sum->shared)
			status = DS41F_THEN(backend->kernel_prepare(
				request->cards[rank], DS41F_SUM_WIRE_MODULE,
				"sum_unpack", sizeof(struct fitq2_moe_record),
				&sum->unpack[rank]));
	}
	void *scratch = NULL;
	status = DS41F_THEN(
		backend->staging_allocate(DS41F_SUM_STAGING, &scratch));
	status = DS41F_THEN(ds41f_sum_kernels(sum));
	status = DS41F_THEN(
		ds41f_sum_weights(sum, model, request->cards, scratch));
	status = DS41F_THEN(routes_ready(sum, request->cards, scratch));
	if (scratch != NULL)
		backend->staging_retire(scratch);
	if (status == STATUS_OK)
		(void)fprintf(request->out,
			      "TP sum card %" PRIu32 " rows=%" PRIu32
			      " arena=%" PRIu64 " page-locked=%" PRIu64
			      " bytes, four peer posts verified\n",
			      ordinal, sum->rows, sum->bytes, sum->host_bytes);
	return status;
}

result_status ds41f_sum_capture(struct ds41f_sum_card *sum,
				const struct execution_program *program)
{
	const bool joined = program->kind == PROGRAM_FULL &&
			    program->padded_full;
	if (sum->merged != NULL || sum->count != sum->capacity ||
	    program->card_count != DS41F_SUM_RANKS ||
	    program->front_segment_count != DS41F_SUM_RANKS ||
	    program->row_count != sum->rows ||
	    (!joined &&
	     (sum->program != NULL || program->kind != PROGRAM_WIDE)))
		return STATUS_INVALID_ARGUMENT;
	for (uint32_t rank = 0; rank < DS41F_SUM_RANKS; rank++)
		if (sum->sums[rank] != SUM_COUNT)
			return STATUS_INVALID_ARGUMENT;
	if (sum->program != NULL)
		return STATUS_OK;
	result_status status = sum->backend->graph_capture(
		sum->card, sum->launches, sum->count, &sum->graph);
	status = drained(sum, sum->card, status);
	if (status == STATUS_OK) {
		if (joined)
			sum->merged = program;
		else
			sum->program = program;
		free(sum->launches);
		sum->launches = NULL;
	}
	return status;
}
