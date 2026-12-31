/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* card_close of the CUDA backend on cards that have stopped answering, with no card: this program's own functions stand
 * in for the driver's, and a stream it hangs never ends its work. The close comes back at its limit, says so, and keeps
 * the card, its memory and the staging it reads; it neither waits inside the driver nor queues an event; what stays
 * open fails its card, so the group's drain keeps the group (card_group_drain) and only sound cards close. Once the
 * stream answers, the same calls close everything. A copy without a ticket keeps its staging as one with a ticket does,
 * and an elastic open that is refused hands out the card it cannot close.
 * A driver call that does not return ends a process whose backend watches its calls (calls_watch), and its last words
 * name the card, the call and the card's work; behind calls_watch_last so does a call that was open then, and no later
 * one: the end of a server, by a signal or an engine's failure, that waits for the thread in it. A wait whose process
 * stood still for longer than its limit goes on. A call that fails is named as it is written, not by the version that
 * cuda.h makes of it, in its line and as a fault point. */
#include <cuda.h>
#include <inttypes.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "common/hooks.h"
#include "engine/backend/backend_seam.h"
#include "engine/backend/copy_records.h"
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
#define WORDS_BYTES 4096u
#define PIPE_ENDS 2
#define HUNG_STATUS 42
#define HUNG_ALARM_SECONDS \
	60u /* ends the test where a watch with a limit of a second does not */
#define UNWATCHED_SECONDS \
	4u /* the life of a process whose call began behind calls_watch_last; the watch would have ended it before */
#define START_NAMED_SECONDS 3 /* a few looks behind the limit of one */
#define LOOK_NANOSECONDS \
	1000000 /* between two looks for a thread that is lost */
#define WORK_ROWS 1024u
#define MAPPED_DISTANCE (1ull << 40)
#define HALF_BLOCK (BLOCK_BYTES / 2u)
#define EXCHANGE_AND_STAGING 2 /* the blocks of exchange_run */
#define WORD_HALVES 2u
#define WORD_HALF_BITS 32u
#define UNREADY_QUERIES 3u /* the one that stops, and looks after the stop */
#define STOPPED_LIMIT_NANOSECONDS \
	5000000000ull /* more seconds than that wait has looks: a busy machine does not use it up */
#define STOPPED_SECONDS 8 /* longer than that limit */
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
static const void *copy_host;
static unsigned int registered_flags; /* the last block's */
static CUdeviceptr word_places[WORD_HALVES];
static unsigned int
	word_halves[WORD_HALVES]; /* the last two 32-bit words written */
static uint32_t words_written;
static uint32_t handles_left; /* a further cuMemCreate finds the card full */
static uint32_t events_recorded, waits_inside;
static bool records_hang; /* cuEventRecord does not return */
static atomic_bool is_lost; /* and a thread is in it */
static bool pushes_fail; /* cuCtxPushCurrent answers with an error */
static bool query_stops; /* the next cuStreamQuery stops this process */
static uint32_t queries_unready; /* the next ones say that the work goes on */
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
	return context != NULL && !pushes_fail ? CUDA_SUCCESS :
						 CUDA_ERROR_INVALID_CONTEXT;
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
	registered_flags = flags;
	registered_blocks++;
	return memory != NULL && byte_count != 0 ? CUDA_SUCCESS :
						   CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemHostUnregister(void *memory)
{
	registered_blocks--;
	return memory != NULL ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

/* a mapped block's address on a card: the host's, moved, so that a caller that takes the host's own is found */
CUresult CUDAAPI cuMemHostGetDevicePointer(CUdeviceptr *address, void *memory,
					   unsigned int flags)
{
	*address = (CUdeviceptr)(uintptr_t)memory + MAPPED_DISTANCE;
	return flags == 0 && (registered_flags &
			      CU_MEMHOSTREGISTER_DEVICEMAP) != 0 ?
		       CUDA_SUCCESS :
		       CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr to, unsigned int value,
				  size_t count, CUstream stream)
{
	word_halves[words_written % WORD_HALVES] = value;
	word_places[words_written % WORD_HALVES] = to;
	words_written++;
	return count == 1u && stream != NULL ? CUDA_SUCCESS :
					       CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr to, const void *from,
				   size_t byte_count, CUstream stream)
{
	copy_host = from;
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

/* Record the edges and CPU addresses the backend hands the graph driver. */
enum copy_node { SEND_A, READ_A, SEND_B, READ_B, AFTER_READS, COPY_NODES };
#define COPY_PART (HALF_BLOCK / 2u)
static struct {
	uint32_t edges[COPY_NODES];
	const void *from[COPY_NODES];
	void *to[COPY_NODES];
	unsigned int count;
} copies;

CUresult CUDAAPI cuGraphCreate(CUgraph *graph, unsigned int flags)
{
	memset(&copies, 0, sizeof(copies));
	void *const address = &copies;
	*graph = address;
	return flags == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuGraphAddMemcpyNode(CUgraphNode *node, CUgraph graph,
				      const CUgraphNode *dependencies,
				      size_t count, const CUDA_MEMCPY3D *copy,
				      CUcontext context)
{
	const uint32_t i = copies.count;
	if (graph == NULL || context == NULL || i >= COPY_NODES ||
	    copy->WidthInBytes != COPY_PART || copy->Height != 1 ||
	    copy->Depth != 1)
		return CUDA_ERROR_INVALID_VALUE;
	for (size_t dep = 0; dep < count; dep++) {
		uint32_t found = 0;
		while (found < i &&
		       (const void *)dependencies[dep] != &copies.edges[found])
			found++;
		if (found == i)
			return CUDA_ERROR_INVALID_VALUE;
		copies.edges[i] |= 1u << found;
	}
	if (copy->srcMemoryType == CU_MEMORYTYPE_HOST &&
	    copy->dstMemoryType == CU_MEMORYTYPE_DEVICE)
		copies.from[i] = copy->srcHost;
	else if (copy->srcMemoryType == CU_MEMORYTYPE_DEVICE &&
		 copy->dstMemoryType == CU_MEMORYTYPE_HOST)
		copies.to[i] = copy->dstHost;
	else
		return CUDA_ERROR_INVALID_VALUE;
	void *const edge = &copies.edges[i];
	*node = edge;
	copies.count++;
	return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphInstantiateWithFlags(CUgraphExec *executable,
					     CUgraph graph,
					     unsigned long long flags)
{
	void *const address = &copies;
	*executable = address;
	return graph != NULL && flags == 0 ? CUDA_SUCCESS :
					     CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuGraphUpload(CUgraphExec executable, CUstream stream)
{
	return executable != NULL && stream != NULL ? CUDA_SUCCESS :
						      CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuGraphExecDestroy(CUgraphExec executable)
{
	return executable != NULL ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuGraphDestroy(CUgraph graph)
{
	return graph != NULL ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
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
	if (query_stops) {
		query_stops = false;
		(void)raise(SIGSTOP);
	}
	if (queries_unready != 0) {
		queries_unready--;
		return CUDA_ERROR_NOT_READY;
	}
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
	atomic_store(&is_lost, records_hang);
	while (records_hang)
		(void)pause();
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

/* Exchange memory: one block at a time, its address on the card, moved as the driver moves it, written in two halves
 * into the card's word, from any byte of it on; every other address and word is refused, nothing written. */
static void exchange_run(void)
{
	struct device_card *const card = opened(0);
	void *exchange = NULL, *second = NULL, *staging = NULL;
	const uint64_t word = ARENA_BYTES - BACKEND_ADDRESS_WORD_BYTES;
	expect(backend_cuda_value.staging_allocate(BLOCK_BYTES, &staging) ==
			       STATUS_OK &&
		       (registered_flags & CU_MEMHOSTREGISTER_DEVICEMAP) == 0 &&
		       backend_cuda_value.exchange_attach(
			       card, staging, word) == STATUS_INVALID_ARGUMENT,
	       "a staging block is no exchange memory");
	expect(backend_cuda_value.exchange_allocate(0, &exchange) ==
			       STATUS_INVALID_ARGUMENT &&
		       backend_cuda_value.exchange_allocate(
			       BLOCK_BYTES, NULL) == STATUS_INVALID_ARGUMENT &&
		       backend_cuda_value.exchange_allocate(
			       BLOCK_BYTES, &exchange) == STATUS_OK &&
		       exchange != NULL && *(unsigned char *)exchange == 0,
	       "exchange memory begins as zeros");
	expect(backend_cuda_value.exchange_allocate(BLOCK_BYTES, &second) ==
			       STATUS_BUSY_VALUE &&
		       second == NULL &&
		       registered_blocks == EXCHANGE_AND_STAGING,
	       "one block at a time");
	const unsigned char *const inside =
		(const unsigned char *)exchange + HALF_BLOCK;
	const uint32_t before = words_written;
	expect(backend_cuda_value.exchange_attach(card, NULL, word) ==
			       STATUS_INVALID_ARGUMENT &&
		       backend_cuda_value.exchange_attach(
			       card,
			       (const unsigned char *)exchange + BLOCK_BYTES,
			       word) == STATUS_INVALID_ARGUMENT &&
		       backend_cuda_value.exchange_attach(card, exchange,
							  word + 1u) ==
			       STATUS_INVALID_ARGUMENT &&
		       backend_cuda_value.exchange_attach(card, exchange,
							  ARENA_BYTES) ==
			       STATUS_INVALID_ARGUMENT &&
		       words_written == before,
	       "no address and no word outside theirs");
	expect(backend_cuda_value.exchange_attach(card, inside, word) ==
			       STATUS_OK &&
		       words_written == before + WORD_HALVES,
	       "the card's word is written");
	const uint32_t low = before % WORD_HALVES, high = 1u - low;
	expect(((uint64_t)word_halves[high] << WORD_HALF_BITS |
		word_halves[low]) ==
			       (uint64_t)(uintptr_t)inside + MAPPED_DISTANCE &&
		       word_places[high] == word_places[low] + sizeof(uint32_t),
	       "it holds the card's own address of that byte");
	struct kernel_launch launch = { .kernel = BACKEND_COPY,
					.argument_byte_count =
						EXCHANGE_COPY_ARGUMENT_BYTES };
	struct exchange_copy_arguments copy = {
		.source = { word, 0 },
		.destination = { EXCHANGE_OWN_ARENA, 0 },
		.byte_count = HALF_BLOCK
	};
	memcpy(launch.argument, &copy, sizeof(copy));
	expect(backend_cuda_value.launch_run(card, &launch, 1) == STATUS_OK &&
		       copy_host == inside,
	       "H2D uses the host address behind the word");
	copy.source.offset++;
	memcpy(launch.argument, &copy, sizeof(copy));
	expect(backend_cuda_value.launch_run(card, &launch, 1) ==
		       STATUS_INVALID_ARGUMENT,
	       "H2D stays within the attached suffix");
	copy.destination = (struct exchange_place){ word, 0 };
	copy.source.offset = 0;
	memcpy(launch.argument, &copy, sizeof(copy));
	expect(backend_cuda_value.launch_run(card, &launch, 1) ==
		       STATUS_INVALID_ARGUMENT,
	       "two host endpoints refused");
	copy.source = (struct exchange_place){ EXCHANGE_OWN_ARENA, 0 };
	copy.byte_count--;
	copy.destination.offset++;
	memcpy(launch.argument, &copy, sizeof(copy));
	expect(backend_cuda_value.launch_run(card, &launch, 1) == STATUS_OK &&
		       copy_host == inside + 1u,
	       "D2H uses the host destination offset");
	/* Two independent runs, then a join. An upload need not wait for
	 * the reply to its predecessor. Inspect both graph directions. */
	struct kernel_launch nodes[COPY_NODES];
	for (uint32_t i = 0; i < COPY_NODES; i++) {
		const bool down = i == READ_A || i >= READ_B;
		const struct exchange_place local = { EXCHANGE_OWN_ARENA,
						      i * COPY_PART };
		const struct exchange_place host = { word, i < SEND_B ?
								   0 :
								   COPY_PART };
		copy = (struct exchange_copy_arguments){ down ? host : local,
							 down ? local : host,
							 COPY_PART };
		nodes[i] = launch;
		memcpy(nodes[i].argument, &copy, sizeof(copy));
	}
	nodes[READ_A].reply = LAUNCH_REPLY;
	nodes[READ_B].reply = LAUNCH_REPLY_JOIN;
	uint32_t graph = 0;
	expect(backend_cuda_value.graph_capture(card, nodes, READ_B, &graph) ==
			       STATUS_INVALID_ARGUMENT &&
		       backend_cuda_value.graph_capture(
			       card, &nodes[SEND_B], AFTER_READS - SEND_B,
			       &graph) == STATUS_INVALID_ARGUMENT,
	       "a reply needs both ends");
	nodes[SEND_B].branch = LAUNCH_SIDE;
	expect(backend_cuda_value.graph_capture(card, nodes, COPY_NODES,
						&graph) ==
		       STATUS_INVALID_ARGUMENT,
	       "a reply stays within its run");
	nodes[SEND_B].branch = LAUNCH_CHAIN;
	expect(backend_cuda_value.graph_capture(card, nodes, COPY_NODES,
						&graph) == STATUS_OK &&
		       copies.count == COPY_NODES &&
		       copies.edges[SEND_A] == 0 &&
		       copies.edges[READ_A] == 1u &&
		       copies.edges[SEND_B] == 1u &&
		       copies.edges[READ_B] ==
			       ((1u << READ_A) | (1u << SEND_B)) &&
		       copies.edges[AFTER_READS] == (1u << READ_B) &&
		       copies.to[SEND_A] == inside &&
		       copies.from[READ_A] == inside,
	       "graph copies overlap until the join");
	expect(closed(card, 0), "the card closes");
	backend_cuda_value.exchange_free(staging);
	expect(registered_blocks == EXCHANGE_AND_STAGING,
	       "a staging block is not freed so");
	backend_cuda_value.exchange_free(exchange);
	backend_cuda_value.exchange_free(NULL);
	expect(registered_blocks == 1 &&
		       backend_cuda_value.exchange_allocate(
			       BLOCK_BYTES, &exchange) == STATUS_OK,
	       "the block goes back, and the next one is given");
	backend_cuda_value.exchange_free(exchange);
	backend_cuda_value.staging_free(staging);
	expect(registered_blocks == 0, "and all of it goes");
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

/* run(argument) in a process of its own, before this process's own first call of the backend: what it writes on stderr
 * into text, of WORDS_BYTES; how it ends. */
static int child_run(void (*run)(uint32_t argument), uint32_t argument,
		     char *text)
{
	int words[PIPE_ENDS] = { -1, -1 };
	size_t used = 0;
	ssize_t count = 0;
	int status = 0;
	expect(pipe(words) == 0, "the pipe of a child's words");
	(void)fflush(NULL);
	const pid_t child = fork();
	if (child == 0) {
		(void)dup2(words[1], STDERR_FILENO);
		run(argument);
		_exit(failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
	}
	(void)close(words[1]);
	while (used < WORDS_BYTES - 1u &&
	       (count = read(words[0], text + used, WORDS_BYTES - 1u - used)) >
		       0)
		used += (size_t)count;
	text[used] = '\0';
	(void)close(words[0]);
	expect(child > 0 && waitpid(child, &status, 0) == child,
	       "a child ends");
	(void)printf("%s", text);
	return status;
}

/* Card 2 makes a call that does not return, after calls that do: the watch's limit is watch_seconds; with 0 the
 * end has begun before that one, and the process's own alarm ends it. */
static void hung_call(uint32_t watch_seconds)
{
	struct device_card *const card = opened(HUNG_CARD);
	const uint32_t limit = watch_seconds == 0 ? 1u : watch_seconds;
	if (backend_cuda_value.calls_watch(limit, HUNG_STATUS) != STATUS_OK ||
	    backend_cuda_value.mark_record(card, 0) != STATUS_OK)
		_exit(EXIT_FAILURE);
	if (watch_seconds == 0)
		backend_cuda_value.calls_watch_last();
	backend_cuda_value.work_note(card, "a step", WORK_ROWS);
	records_hang = true;
	(void)alarm(watch_seconds == 0 ? UNWATCHED_SECONDS :
					 HUNG_ALARM_SECONDS);
	const result_status returned = backend_cuda_value.mark_record(card, 0);
	(void)returned;
	expect(false, "a call that hangs does not come back");
}

static void hung_call_run(uint32_t watch_seconds)
{
	char text[WORDS_BYTES] = "";
	const int status = child_run(hung_call, watch_seconds, text);
	if (watch_seconds == 0) {
		/* a debug build's information lines are there too */
		expect(WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM &&
			       strstr(text, "has not returned") == NULL,
		       "the watch ends nothing for a call of the end itself");
		return;
	}
	expect(WIFEXITED(status) && WEXITSTATUS(status) == HUNG_STATUS,
	       "a call that does not return ends the process");
	expect(strstr(text,
		      "cuda: card 2 (0000:02:00.0): cuEventRecord has not returned for 1 s;"
		      " its last work: a step, 1024 rows\n") != NULL,
	       "the last words name the card, the call and its work");
}

static void *thread_lost(void *card)
{
	const result_status returned = backend_cuda_value.mark_record(card, 0);
	(void)returned;
	expect(false, "the lost thread does not come back");
	return NULL;
}

static void stop_requested(int signal_number)
{
	(void)signal_number;
	backend_cuda_value.calls_watch_last();
}

/* cli_serve.c's end of a server whose step pipeline's thread is lost in a call: this thread goes on, after a signal or
 * with the engine failed, and closes the card, which that thread holds. */
static void lost_call(uint32_t is_signal)
{
	const struct sigaction stop = { .sa_handler = stop_requested };
	const struct timespec look = { .tv_nsec = LOOK_NANOSECONDS };
	struct device_card *const card = opened(HUNG_CARD);
	pthread_t lost;
	records_hang = true;
	(void)alarm(HUNG_ALARM_SECONDS);
	if (backend_cuda_value.calls_watch(1u, HUNG_STATUS) != STATUS_OK ||
	    sigaction(SIGTERM, &stop, NULL) != 0 ||
	    pthread_create(&lost, NULL, thread_lost, card) != 0)
		_exit(EXIT_FAILURE);
	while (!atomic_load(&is_lost))
		(void)nanosleep(&look, NULL);
	if (is_signal != 0)
		(void)raise(SIGTERM);
	else
		backend_cuda_value.calls_watch_last();
	const bool is_closed =
		backend_cuda_value.card_close(card, LIMIT_NANOSECONDS);
	(void)is_closed;
	expect(false, "a card whose lock is lost does not close");
}

/* cli_run.c's start and cli_serve.c's serving: the watch runs before a card is open and only names a call that hangs;
 * once it is started again with an exit status, the same call ends the process. */
static void start_call(uint32_t unused)
{
	const struct timespec look = { .tv_nsec = LOOK_NANOSECONDS };
	const struct timespec named = { .tv_sec = START_NAMED_SECONDS };
	pthread_t lost;
	(void)unused;
	(void)alarm(HUNG_ALARM_SECONDS);
	if (backend_cuda_value.calls_watch(1u, 0) != STATUS_OK)
		_exit(EXIT_FAILURE);
	struct device_card *const card = opened(HUNG_CARD);
	records_hang = true;
	if (pthread_create(&lost, NULL, thread_lost, card) != 0)
		_exit(EXIT_FAILURE);
	while (!atomic_load(&is_lost))
		(void)nanosleep(&look, NULL);
	(void)nanosleep(&named, NULL);
	(void)fprintf(stderr, "the start goes on\n");
	if (backend_cuda_value.calls_watch(1u, HUNG_STATUS) != STATUS_OK)
		_exit(EXIT_FAILURE);
	for (;;)
		(void)pause();
}

static void start_call_run(void)
{
	char text[WORDS_BYTES] = "";
	const int status = child_run(start_call, 0, text);
	const char *const line = strstr(
		text,
		"cuda: card 2 (0000:02:00.0): cuEventRecord has not returned for 1 s");
	const char *const alive = strstr(text, "the start goes on\n");
	const char *const end = strstr(text, "the process ends");
	expect(line != NULL && alive != NULL && line < alive,
	       "a start's watch names the call that hangs and the start goes on");
	expect(alive != NULL && end != NULL && end > alive &&
		       WIFEXITED(status) && WEXITSTATUS(status) == HUNG_STATUS,
	       "the same call ends the process once it serves");
}

static void lost_call_run(uint32_t is_signal)
{
	char text[WORDS_BYTES] = "";
	const int status = child_run(lost_call, is_signal, text);
	expect(WIFEXITED(status) && WEXITSTATUS(status) == HUNG_STATUS &&
		       strstr(text,
			      "cuda: card 2 (0000:02:00.0): cuEventRecord has not returned for 1 s") !=
			       NULL,
	       is_signal != 0 ?
		       "a server told to stop does not wait for a lost thread" :
		       "a failed engine's end names the call that is lost");
}

/* A call whose name cuda.h defines as another one fails: in the stand-in, or as a fault. */
static void named_call(uint32_t is_fault)
{
	struct device_card *const card = opened(0);
	pushes_fail = is_fault == 0;
#if CHECKING_HOOKS_ENABLED
	expect(is_fault == 0 || fault_arm("backend_cuda_cuCtxPushCurrent", 1),
	       "a fault is armed");
#endif
	expect(backend_cuda_value.launch_wait(card, 0) == STATUS_DEVICE_ERROR,
	       "a call that fails is a device error");
#if CHECKING_HOOKS_ENABLED
	expect(is_fault == 0 || fault_disarm() != 0,
	       "the fault of a call is reached by the call's own name");
#endif
}

static void named_call_run(uint32_t is_fault)
{
	char text[WORDS_BYTES] = "";
	const int status = child_run(named_call, is_fault, text);
	expect(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS &&
		       strstr(text, "cuda: cuCtxPushCurrent failed") != NULL,
	       "a call that fails is named as it is written");
}

/* A process of its own that is stopped while it waits for a card, for longer than the wait's limit: the card's work
 * ends a few looks after the process goes on, and the wait says so. */
static void stopped_wait_run(void)
{
	const struct timespec stop = { .tv_sec = STOPPED_SECONDS };
	int status = 0;
	(void)fflush(NULL);
	const pid_t child = fork();
	if (child == 0) {
		struct device_card *const card = opened(0);
		query_stops = true;
		queries_unready = UNREADY_QUERIES;
		_exit(backend_cuda_value.launch_wait(
			      card, STOPPED_LIMIT_NANOSECONDS) == STATUS_OK ?
			      EXIT_SUCCESS :
			      EXIT_FAILURE);
	}
	expect(child > 0 && waitpid(child, &status, WUNTRACED) == child &&
		       WIFSTOPPED(status),
	       "the process stops inside a wait");
	(void)nanosleep(&stop, NULL);
	expect(child > 0 && kill(child, SIGCONT) == 0 &&
		       waitpid(child, &status, 0) == child &&
		       WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS,
	       "the time a process stands still is no wait for a card");
}

int main(void)
{
	uint32_t card_count = 0;
	hung_call_run(
		1u); /* before this process's own first call of the backend */
	hung_call_run(0);
	start_call_run();
	lost_call_run(0);
	lost_call_run(1u);
	named_call_run(0);
#if CHECKING_HOOKS_ENABLED
	named_call_run(1u);
#endif
	stopped_wait_run();
	expect(backend_cuda_value.card_count(&card_count) == STATUS_OK &&
		       card_count == CARDS && retained_contexts == CARDS,
	       "the stand-in's cards are the backend's");
	expect(closed(NULL, 0), "no card is closed at once");
	one_card_run(HANGS, false);
	one_card_run(HANGS, true);
	one_card_run(FAILS, false);
	side_download_run();
	exchange_run();
	elastic_open_run(ANSWERS);
	elastic_open_run(HANGS);
	machine_run(0);
	machine_run(MACHINE_CMP_CARDS);
	(void)printf("backend_cuda_close_test: %s\n",
		     failures == 0 ? "PASS" : "FAIL");
	return failures == 0 ? 0 : 1;
}
