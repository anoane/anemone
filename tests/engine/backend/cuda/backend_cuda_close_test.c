/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* card_close of the CUDA backend on cards that have stopped answering, with no card: this program's own functions stand
 * in for the driver's, and a stream it hangs never ends its work. The close comes back at its limit, says so, and keeps
 * the card, its memory and the staging it reads; it neither waits inside the driver nor queues an event; what stays
 * open fails its card, so the group's drain keeps the group (card_group_drain) and only sound cards close. Once the
 * stream answers, the same calls close everything. A copy without a ticket keeps its staging as one with a ticket does,
 * and an elastic open that is refused hands out the card it cannot close. */
#include <cuda.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "engine/backend/backend_seam.h"
#include "engine/topology/machine_topology.h"

#define CARDS MACHINE_MOST_CARDS
#define MOST_STREAMS 32u
#define LIMIT_NANOSECONDS 2000000ull
#define LONGEST_SECONDS \
	60 /* for a close with that limit, on a machine as busy as may be */
#define BLOCK_BYTES 4096ull
#define ARENA_BYTES (4ull * BLOCK_BYTES)
#define DEVICE_BYTES (1ull << 34)
#define CAPABILITY_MAJOR 8
#define ATTRIBUTE_VALUE 64 /* any other one: a limit, or a place on the bus */
#define HUNG_CARD 2u
#define CMP_GROUP ((1u << MACHINE_CMP_CARDS) - 1u)
#define FIRST_ADDRESS 4096u
#define GRANULE_BYTES (2ull << 20u)
#define ELASTIC_GRANULES \
	3u /* the middle one grows: an elastic open backs the two others, a run each */

/* The driver's streams, by the order they were made; the state of each. */
enum stream_state { ANSWERS, HANGS, FAILS };
static struct driver_stream {
	enum stream_state state;
	bool is_open;
} streams[MOST_STREAMS];
static uint32_t stream_count;
static enum stream_state made_state; /* the next streams' */
static int64_t device_blocks, registered_blocks, retained_contexts;
static int64_t reserved_ranges, memory_handles, mapped_runs;
static uint32_t handles_left; /* a further cuMemCreate finds the card full */
static uint32_t events_recorded, waits_inside;
static int failures;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

/* ---- the driver ---- */

/* Stands for each object the backend only passes back: a context, a module, a function. */
static unsigned char token;
static void *const object = &token;

CUresult CUDAAPI cuInit(unsigned int flags)
{
	return flags == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuDeviceGetCount(int *count)
{
	*count = (int)CARDS;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGet(CUdevice *device, int ordinal)
{
	*device = ordinal;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetAttribute(int *value, CUdevice_attribute attribute,
				      CUdevice device)
{
	*value = attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ?
			 CAPABILITY_MAJOR :
		 attribute == CU_DEVICE_ATTRIBUTE_PCI_BUS_ID ? device :
							       ATTRIBUTE_VALUE;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetName(char *name, int length, CUdevice device)
{
	(void)snprintf(name, (size_t)length, "stand-in %d", device);
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetPCIBusId(char *address, int length, CUdevice device)
{
	(void)snprintf(address, (size_t)length, "0000:%02d:00.0", device);
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceTotalMem(size_t *bytes, CUdevice device)
{
	(void)device;
	*bytes = DEVICE_BYTES;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext *context, CUdevice device)
{
	(void)device;
	retained_contexts++;
	*context = object;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPushCurrent(CUcontext context)
{
	return context != NULL ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

CUresult CUDAAPI cuCtxPopCurrent(CUcontext *context)
{
	*context = object;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetDevice(CUdevice *device)
{
	*device = 0;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetStreamPriorityRange(int *least, int *greatest)
{
	*least = 0;
	*greatest = 0;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGetErrorName(CUresult error, const char **name)
{
	(void)error;
	*name = "an error of the stand-in";
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleLoadData(CUmodule *module, const void *image)
{
	*module = object;
	return image != NULL ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuModuleUnload(CUmodule module)
{
	return module != NULL ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuModuleGetFunction(CUfunction *function, CUmodule module,
				     const char *name)
{
	*function = object;
	return module != NULL && name != NULL ? CUDA_SUCCESS :
						CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemAlloc(CUdeviceptr *address, size_t byte_count)
{
	device_blocks++;
	*address = FIRST_ADDRESS + (CUdeviceptr)device_blocks;
	return byte_count != 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemFree(CUdeviceptr address)
{
	device_blocks--;
	return address != 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemHostRegister(void *memory, size_t byte_count,
				   unsigned int flags)
{
	(void)flags;
	registered_blocks++;
	return memory != NULL && byte_count != 0 ? CUDA_SUCCESS :
						   CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemHostUnregister(void *memory)
{
	registered_blocks--;
	return memory != NULL ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr to, const void *from,
				   size_t byte_count, CUstream stream)
{
	return to != 0 && from != NULL && byte_count != 0 && stream != NULL ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemcpyDtoHAsync(void *to, CUdeviceptr from,
				   size_t byte_count, CUstream stream)
{
	return cuMemcpyHtoDAsync(from, to, byte_count, stream);
}

CUresult CUDAAPI cuMemcpyDtoDAsync(CUdeviceptr to, CUdeviceptr from,
				   size_t byte_count, CUstream stream)
{
	return to != 0 && from != 0 && byte_count != 0 && stream != NULL ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr to, unsigned char value,
				 size_t byte_count, CUstream stream)
{
	return to != 0 && value == 0 && byte_count != 0 && stream != NULL ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

/* an elastic arena's memory: a reserved range, its runs created and mapped */

CUresult CUDAAPI cuMemGetAllocationGranularity(
	size_t *granule_bytes, const CUmemAllocationProp *property,
	CUmemAllocationGranularity_flags flags)
{
	*granule_bytes = GRANULE_BYTES;
	return property != NULL &&
			       flags == CU_MEM_ALLOC_GRANULARITY_RECOMMENDED ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr *address, size_t byte_count,
				     size_t alignment, CUdeviceptr place,
				     unsigned long long flags)
{
	reserved_ranges++;
	*address = GRANULE_BYTES;
	return byte_count != 0 && alignment == GRANULE_BYTES && place == 0 &&
			       flags == 0 ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemAddressFree(CUdeviceptr address, size_t byte_count)
{
	reserved_ranges--;
	return address != 0 && byte_count != 0 ? CUDA_SUCCESS :
						 CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle *handle,
			     size_t byte_count,
			     const CUmemAllocationProp *property,
			     unsigned long long flags)
{
	if (handles_left == 0)
		return CUDA_ERROR_OUT_OF_MEMORY;
	handles_left--;
	memory_handles++;
	*handle = 1u;
	return byte_count != 0 && property != NULL && flags == 0 ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle)
{
	memory_handles--;
	return handle != 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemMap(CUdeviceptr address, size_t byte_count, size_t offset,
			  CUmemGenericAllocationHandle handle,
			  unsigned long long flags)
{
	mapped_runs++;
	return address != 0 && byte_count != 0 && offset == 0 && handle != 0 &&
			       flags == 0 ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemUnmap(CUdeviceptr address, size_t byte_count)
{
	mapped_runs--;
	return address != 0 && byte_count != 0 ? CUDA_SUCCESS :
						 CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemSetAccess(CUdeviceptr address, size_t byte_count,
				const CUmemAccessDesc *access, size_t count)
{
	return address != 0 && byte_count != 0 && access != NULL &&
			       count == 1u ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuStreamCreateWithPriority(CUstream *stream,
					    unsigned int flags, int priority)
{
	(void)priority;
	if (flags != CU_STREAM_NON_BLOCKING || stream_count == MOST_STREAMS)
		return CUDA_ERROR_INVALID_VALUE;
	streams[stream_count] = (struct driver_stream){ made_state, true };
	void *const made = &streams[stream_count++];
	*stream = made;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamCreate(CUstream *stream, unsigned int flags)
{
	return cuStreamCreateWithPriority(stream, flags, 0);
}

static struct driver_stream *stream_of(CUstream stream)
{
	void *const made = stream;
	return made;
}

CUresult CUDAAPI cuStreamDestroy(CUstream stream)
{
	expect(stream_of(stream)->state == ANSWERS,
	       "no stream goes whose work has not ended");
	stream_of(stream)->is_open = false;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamQuery(CUstream stream)
{
	const enum stream_state state = stream_of(stream)->state;
	return state == ANSWERS ? CUDA_SUCCESS :
	       state == HANGS	? CUDA_ERROR_NOT_READY :
				  CUDA_ERROR_ILLEGAL_ADDRESS;
}

/* The driver's would not come back from a stream that hangs. */
CUresult CUDAAPI cuStreamSynchronize(CUstream stream)
{
	waits_inside++;
	return cuStreamQuery(stream);
}

/* An event passes once the stream it was last recorded on answers. */
struct driver_event {
	CUstream stream;
};

static struct driver_event *event_of(CUevent event)
{
	void *const made = event;
	return made;
}

CUresult CUDAAPI cuEventCreate(CUevent *event, unsigned int flags)
{
	(void)flags;
	struct driver_event *const own = calloc(1, sizeof(*own));
	void *const made = own;
	*event = made;
	return own != NULL ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}

CUresult CUDAAPI cuEventDestroy(CUevent event)
{
	free(event_of(event));
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventRecord(CUevent event, CUstream stream)
{
	events_recorded++;
	event_of(event)->stream = stream;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventQuery(CUevent event)
{
	return event_of(event)->stream == NULL ?
		       CUDA_SUCCESS :
		       cuStreamQuery(event_of(event)->stream);
}

CUresult CUDAAPI cuStreamWaitEvent(CUstream stream, CUevent event,
				   unsigned int flags)
{
	return stream != NULL && event != NULL && flags == 0 ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

/* ---- the closes ---- */

/* A close's answer, with what it may not do: take long, wait inside the driver, queue anything. */
static bool closed(struct device_card *card, uint64_t limit)
{
	struct timespec began = { 0 }, ended = { 0 };
	const uint32_t recorded = events_recorded;
	(void)clock_gettime(CLOCK_MONOTONIC, &began);
	const bool is_closed = backend_cuda_value.card_close(card, limit);
	(void)clock_gettime(CLOCK_MONOTONIC, &ended);
	expect(ended.tv_sec - began.tv_sec < LONGEST_SECONDS,
	       "a close comes back about its limit");
	expect(waits_inside == 0, "a close waits nowhere inside the driver");
	expect(events_recorded == recorded, "a close queues no event");
	return is_closed;
}

/* The card at index, open; its stream is the next one made. */
static struct device_card *opened(uint32_t index)
{
	struct device_card *card = NULL;
	expect(backend_cuda_value.card_open(index, ARENA_BYTES, &card) ==
			       STATUS_OK &&
		       card != NULL,
	       "a card opens");
	return card;
}

/* The stream of a card, of its copies aside or of its lane hangs, or answers with an error; with an upload under way,
 * whose staging the caller gives back meanwhile. */
static void one_card_run(enum stream_state state, bool aside)
{
	const uint32_t first = stream_count;
	void *staging = NULL;
	uint64_t ticket = 0;
	struct device_card *const card = opened(0);
	expect(backend_cuda_value.staging_allocate(BLOCK_BYTES, &staging) ==
			       STATUS_OK &&
		       backend_cuda_value.side_open(card, BLOCK_BYTES) ==
			       STATUS_OK &&
		       backend_cuda_value.upload_begin(card, 0, staging,
						       BLOCK_BYTES,
						       &ticket) == STATUS_OK,
	       "an upload is under way");
	const int64_t blocks = device_blocks;
	streams[aside ? stream_count - 1u : first].state = state;
	expect(!closed(card, 0) && !closed(card, LIMIT_NANOSECONDS),
	       "the close of a card whose work does not end says so");
	backend_cuda_value.staging_free(staging);
	expect(device_blocks == blocks && registered_blocks == 1,
	       "the card's memory and the staging it reads stay");
	expect(backend_cuda_value.upload_begin(card, 0, staging, BLOCK_BYTES,
					       &ticket) != STATUS_OK &&
		       backend_cuda_value.launch_wait(
			       card, LIMIT_NANOSECONDS) == STATUS_DEVICE_ERROR,
	       "the card has failed");
	for (uint32_t index = first; index < stream_count; index++)
		streams[index].state = ANSWERS;
	expect(closed(card, 0) && device_blocks == 0 && registered_blocks == 0,
	       "once its work has ended the close gives everything back");
	expect(!closed(card, 0), "a closed card does not close again");
}

/* A side download has no ticket: its block stays through later uploads and their waits, and once the caller has given
 * it back, until its card closes. Memory of no block is refused, as a copy with a ticket refuses it. */
static void side_download_run(void)
{
	const uint32_t first = stream_count;
	void *staging = NULL;
	uint64_t ticket = 0;
	unsigned char own_memory[1] = { 0 };
	struct device_card *const card = opened(0);
	expect(backend_cuda_value.staging_allocate(BLOCK_BYTES, &staging) ==
			       STATUS_OK &&
		       backend_cuda_value.side_open(card, BLOCK_BYTES) ==
			       STATUS_OK,
	       "a card with side copies");
	expect(backend_cuda_value.side_download_begin(card, 0, 0, 0, own_memory,
						      sizeof(own_memory)) ==
		       STATUS_INVALID_ARGUMENT,
	       "a side download into memory of no block is refused");
	expect(backend_cuda_value.side_download_begin(
		       card, 0, 0, 0, staging, BLOCK_BYTES) == STATUS_OK &&
		       backend_cuda_value.upload_begin(card, 0, staging,
						       BLOCK_BYTES,
						       &ticket) == STATUS_OK &&
		       backend_cuda_value.upload_wait(
			       card, ticket, LIMIT_NANOSECONDS) == STATUS_OK,
	       "a side download, and an upload behind it has ended");
	streams[first].state = HANGS;
	expect(backend_cuda_value.launch_wait(card, LIMIT_NANOSECONDS) ==
		       STATUS_TIMED_OUT,
	       "the card stops answering");
	backend_cuda_value.staging_free(staging);
	expect(registered_blocks == 1 && !closed(card, LIMIT_NANOSECONDS) &&
		       registered_blocks == 1,
	       "the staging it writes stays while the card is open");
	streams[first].state = ANSWERS;
	expect(closed(card, 0) && device_blocks == 0 && registered_blocks == 0,
	       "and goes with the card");
}

/* An elastic open whose second run the card has no room for: a card that answers is closed again; one that hangs on
 * the first run's zeros stays open and is the caller's, who closes it once it answers. */
static void elastic_open_run(enum stream_state state)
{
	static const uint64_t growing[][BACKEND_EXTENT_WORDS] = {
		{ GRANULE_BYTES, 2u * GRANULE_BYTES }
	};
	const uint32_t first = stream_count;
	uint64_t granule_bytes = 0;
	struct device_card *card = NULL;
	made_state = state;
	handles_left = 1u;
	expect(backend_cuda_value.card_open_elastic(
		       0, ELASTIC_GRANULES * GRANULE_BYTES, growing, 1u,
		       &granule_bytes, &card) == STATUS_OUT_OF_MEMORY,
	       "an elastic open without room is refused");
	made_state = ANSWERS;
	expect((card != NULL) == (state != ANSWERS) &&
		       mapped_runs == (state != ANSWERS ? 1 : 0),
	       "its card comes out only where it stays open");
	if (card != NULL) {
		expect(card_group_close(&backend_cuda_value, &card, 1u, 0,
					LIMIT_NANOSECONDS) == 1u,
		       "the run's end sees it open");
		streams[first].state = ANSWERS;
		expect(closed(card, 0), "it closes once it answers");
	}
	expect(device_blocks == 0 && reserved_ranges == 0 &&
		       memory_handles == 0 && mapped_runs == 0,
	       "nothing of it is left");
}

/* The end of a run (cli_run.c) with the lane of one card hung: the lanes, the group's drain, the cards. */
static void machine_run(uint32_t group_ranks)
{
	struct device_card *cards[CARDS] = { NULL }, *lanes[CARDS] = { NULL };
	uint32_t kept = 0;
	stream_count = 0;
	for (uint32_t card = 0; card < CARDS; card++) {
		cards[card] = opened(card);
		expect(backend_cuda_value.queue_open(cards[card],
						     BACKEND_QUEUE_LANE,
						     &lanes[card]) == STATUS_OK,
		       "a card's lane opens");
	}
	/* a card's stream, then its lane's */
	struct driver_stream *const hung =
		&streams[HUNG_CARD * (stream_count / CARDS) + 1u];
	hung->state = HANGS;
	expect(card_group_close(&backend_cuda_value, lanes, CARDS, 0,
				LIMIT_NANOSECONDS) == 1u << HUNG_CARD,
	       "the hung lane alone stays open");
	if (group_ranks != 0)
		expect(card_group_drain(&backend_cuda_value, cards, CARDS,
					group_ranks, MACHINE_PRO_CARD,
					LIMIT_NANOSECONDS,
					&kept) == STATUS_DEVICE_ERROR &&
			       kept == CMP_GROUP,
		       "the drain keeps the group of a card whose lane is open");
	expect(!closed(cards[HUNG_CARD], LIMIT_NANOSECONDS),
	       "a card does not close before its lane");
	const uint32_t open = card_group_close(&backend_cuda_value, cards,
					       CARDS, kept, LIMIT_NANOSECONDS);
	expect(open == (group_ranks != 0 ? CMP_GROUP : 1u << HUNG_CARD),
	       "every other card closes");
	uint32_t open_streams = 0;
	for (uint32_t index = 0; index < stream_count; index++)
		open_streams += streams[index].is_open ? 1u : 0u;
	expect(open_streams == (group_ranks != 0 ? MACHINE_CMP_CARDS : 1u) + 1u,
	       "and gives its stream back");
	hung->state = ANSWERS;
	expect(closed(lanes[HUNG_CARD], 0), "the lane closes once it answers");
	for (uint32_t card = 0; card < CARDS; card++)
		if ((open >> card & 1u) != 0)
			expect(closed(cards[card], 0), "then its card");
	expect(device_blocks == 0, "nothing is left on a card");
}

int main(void)
{
	uint32_t card_count = 0;
	expect(backend_cuda_value.card_count(&card_count) == STATUS_OK &&
		       card_count == CARDS && retained_contexts == CARDS,
	       "the stand-in's cards are the backend's");
	expect(closed(NULL, 0), "no card is closed at once");
	one_card_run(HANGS, false);
	one_card_run(HANGS, true);
	one_card_run(FAILS, false);
	side_download_run();
	elastic_open_run(ANSWERS);
	elastic_open_run(HANGS);
	machine_run(0);
	machine_run(MACHINE_CMP_CARDS);
	(void)printf("backend_cuda_close_test: %s\n",
		     failures == 0 ? "PASS" : "FAIL");
	return failures == 0 ? 0 : 1;
}
