/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * backend_cuda.c: the table backend_cuda_value of backend_seam.h, on the CUDA driver interface: the cards, staging
 * memory, the copies and the digest. What a card runs is in backend_cuda_launch.c; backend_cuda_card.h is what the
 * two share, and no other file of the engine includes a vendor header. Where the seam leaves a choice:
 *   - The first call initialises the driver, once, and retains every card's primary context for the life of the
 *     process (also when a later card then fails it). If it fails, an error line says why and every function answers
 *     DEVICE_ERROR (UNSUPPORTED above BACKEND_MAXIMUM_CARDS, as for staging on a machine with no card).
 *   - A card handle is the address of a record of this file: a closed card and an address that is no card are
 *     STATUS_INVALID_ARGUMENT. A card's mutex guards its open state: every call of a card takes it and makes
 *     the card's context current; a call that waits asks the driver under the mutex and sleeps without it.
 *   - The staging mutex guards only the table of blocks and is never held with a card's. No mutex is held while the
 *     driver page-locks or frees a block, in the first card's context, which several threads may have current.
 *   - A download is an upload in the other direction: one ring, one sequence of tickets. A copy is unfinished, also
 *     for BUSY, until upload_wait has reported it finished. The first driver error a call of an open card reports
 *     fails the card and every ticket not yet reported finished, issued or not. A copy of a failed card, one whose
 *     begin failed too, may read or write its staging memory until card_close.
 *   - A card runs one digest kernel at a time: a digest waits inside its limit for its turn and for a kernel whose
 *     caller gave up, and with a limit of 0 begins none. card_close asks the driver, until its limit, whether every
 *     stream of the card is empty and releases nothing before: nothing else stops a copy that reads staging. It never
 *     waits inside the driver nor queues an event, which a card that has stopped answering may never take.
 *   - arithmetic_class is ARITHMETIC_CLASS_SM_120 or _SM_80, or 0 for an older card, which card_open
 *     refuses (UNSUPPORTED). An arena or staging block the driver does not give is OUT_OF_MEMORY, whatever its reason.
 *   - Every driver call is a fault point named backend_cuda_<function>; reading a link file is backend_cuda_link_read.
 */
#include "backend_cuda_card.h"

#include <ctype.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "engine/formats/digest/pack_digest.h"
#if TIMING_HOOKS_ENABLED
#include <math.h>
#endif

#define NANOSECONDS_PER_SECOND 1000000000ull
#define NANOSECONDS_PER_MILLISECOND 1000000ull
#define POLL_INTERVAL_NANOSECONDS \
	20000ull /* between two looks at an event: a card's hand-off waits for it (step_pipeline.c) */
#define COMPUTE_CAPABILITY_MAJOR_SM_120 12
#define COMPUTE_CAPABILITY_MAJOR_SM_80 8
#define MAXIMUM_MULTIPROCESSOR_COUNT \
	4096 /* far above any card: it bounds the grid of the digest kernel */
#define DIGEST_THREADS_PER_BLOCK 256u
#define DIGEST_BLOCKS_PER_MULTIPROCESSOR \
	8u /* about what a multiprocessor runs at once */
#define NO_CARD_INDEX \
	BACKEND_MAXIMUM_CARDS /* a record behind the cards, for an index past them */
#define QUEUE_INDEX(queue, card)                                          \
	(NO_CARD_INDEX + 1u + (uint32_t)(queue) * BACKEND_MAXIMUM_CARDS + \
	 (card)) /* a card's further queue (queue_open) */
#define RECORD_COUNT QUEUE_INDEX(BACKEND_QUEUES, 0u)
#define PRIORITY_HALVES \
	2 /* a queue of images goes halfway between the card's own and its decode lane */
#define LINK_TEXT_CAPACITY \
	128 /* the path of a file of the bus device, then what is read of it */
#define DECIMAL 10
#define ADDRESS_HALF_BITS 32u
#if TIMING_HOOKS_ENABLED
#define MICROSECONDS_PER_MILLISECOND 1000.0
#endif

/* The whole GT/s current_link_speed begins with ("2.5 GT/s PCIe" gives 2), at the index of its link generation. */
static const unsigned long link_speeds[] = { 0, 2, 5, 8, 16, 32, 64 };

/* A staging block's reader by a copy without a ticket (side_download_begin): its card's close retires it, no wait. */
#define READER_UNTIL_CLOSE UINT64_MAX

static pthread_once_t backend_once = PTHREAD_ONCE_INIT;
static result_status backend_status =
	STATUS_DEVICE_ERROR; /* written once, inside the initialisation */
static uint32_t backend_card_count = 0;
static struct device_card cards[RECORD_COUNT];
static struct watched_calls card_calls[RECORD_COUNT]; /* of cards, by index */
_Thread_local struct watched_calls *cuda_entered_calls;
struct staging_block {
	void *address;
	uint64_t byte_count;
	uint64_t reader_ticket[RECORD_COUNT];
	bool released, reclaiming, registered;
};
static pthread_mutex_t staging_mutex =
	PTHREAD_MUTEX_INITIALIZER; /* guards the four below */
static struct staging_block
	staging_blocks[BACKEND_MAXIMUM_STAGING_BLOCKS]; /* the first are alive: */
static uint32_t staging_block_count = 0; /* this many */
static uint32_t staging_blocks_awaited =
	0; /* being page-locked by the driver now: the limit counts them too */
static void *exchange_block =
	NULL; /* the block exchange_allocate gave, one of them; staging_mutex */

uint64_t cuda_monotonic_nanoseconds(void)
{
	struct timespec now;
	if (clock_gettime(CLOCK_MONOTONIC, &now) != 0 || now.tv_sec < 0 ||
	    now.tv_nsec < 0) {
		return 0;
	}
	return (uint64_t)now.tv_sec * NANOSECONDS_PER_SECOND +
	       (uint64_t)now.tv_nsec;
}

bool cuda_sleep_before_next_poll(struct counted_wait *wait,
				 uint64_t wait_limit_nanoseconds)
{
	const uint64_t now = cuda_monotonic_nanoseconds();
	const uint64_t waited = counted_wait_look(wait, now);
	struct timespec interval = { 0 };
	if (now == 0 || waited >= wait_limit_nanoseconds) {
		return false;
	}
	const uint64_t left = wait_limit_nanoseconds - waited;
	interval.tv_nsec = (long)(left < POLL_INTERVAL_NANOSECONDS ?
					  left :
					  POLL_INTERVAL_NANOSECONDS);
	(void)clock_nanosleep(
		CLOCK_MONOTONIC, 0, &interval,
		NULL); /* cut short by a signal, it is a sooner look */
	return true;
}

/* A failed driver call is written in every build (a release has no log hooks): the call, the CUDA card of the
 * current context and the driver's name for the error, so a card that fails says why. */
bool cuda_driver_succeeded(const char *function_name, CUresult result)
{
	const char *error_name = NULL;
	if (result == CUDA_SUCCESS) {
		return true;
	}
	if (cuGetErrorName(result, &error_name) != CUDA_SUCCESS ||
	    error_name == NULL) {
		error_name = "an unnamed error";
	}
	CUdevice device = 0;
	if (cuCtxGetDevice(&device) == CUDA_SUCCESS)
		(void)fprintf(stderr, "cuda: %s failed on CUDA card %d: %s\n",
			      function_name, (int)device, error_name);
	else
		(void)fprintf(stderr, "cuda: %s failed: %s\n", function_name,
			      error_name);
	return false;
}

/* Whether the card lies after the other on the bus: the domain, then the bus, then the device. */
static bool address_after(const struct backend_cuda_bus_place *card,
			  const struct backend_cuda_bus_place *other)
{
	if (card->domain != other->domain)
		return card->domain > other->domain;
	return card->bus != other->bus ? card->bus > other->bus :
					 card->device > other->device;
}

bool backend_cuda_bus_order(uint32_t count,
			    struct backend_cuda_bus_place places[],
			    char line[BACKEND_CUDA_ORDER_LINE_BYTES])
{
	bool moved = false;
	/* a stable insertion sort */
	for (uint32_t index = 1; index < count; index++) {
		const struct backend_cuda_bus_place card = places[index];
		uint32_t place = index;
		for (; place > 0 && address_after(&places[place - 1], &card);
		     place--)
			places[place] = places[place - 1];
		places[place] = card;
		moved = moved || place != index;
	}
	char ordinals[BACKEND_CUDA_ORDER_LINE_BYTES] = "";
	size_t used = 0;
	for (uint32_t index = 0;
	     moved && index < count && used < sizeof(ordinals); index++) {
		const int written = snprintf(ordinals + used,
					     sizeof(ordinals) - used, "%s%d",
					     index == 0 ? "" : ",",
					     places[index].ordinal);
		used = written < 0 ? sizeof(ordinals) : used + (size_t)written;
	}
	const int length =
		moved && used < sizeof(ordinals) ?
			snprintf(
				line, BACKEND_CUDA_ORDER_LINE_BYTES,
				"cards: numbered by PCI address, not in the driver's order: cards 0 to %" PRIu32
				" are its ordinals %s (--card_order orders the cards)\n",
				count - 1u, ordinals) :
			0;
	if (length <= 0 || (size_t)length >= BACKEND_CUDA_ORDER_LINE_BYTES)
		line[0] = '\0';
	return moved;
}

/* Each visible card's PCI domain, bus and device, in the driver's order. The reads have their own fault point, so the
 * card's other attribute reads keep their call numbers. */
static bool
cards_bus_places(int device_count,
		 struct backend_cuda_bus_place places[BACKEND_MAXIMUM_CARDS])
{
	static const CUdevice_attribute fields[] = {
		CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID,
		CU_DEVICE_ATTRIBUTE_PCI_BUS_ID,
		CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID
	};
	for (int ordinal = 0; ordinal < device_count; ordinal++) {
		struct backend_cuda_bus_place *const place = &places[ordinal];
		uint32_t *const values[] = { &place->domain, &place->bus,
					     &place->device };
		CUdevice device = 0;
		bool read = DRIVER_CALL(cuDeviceGet, &device, ordinal);
		for (size_t field = 0;
		     read && field < sizeof(fields) / sizeof(fields[0]);
		     field++) {
			int value = 0;
			read = cuda_driver_succeeded(
				       "cuDeviceGetAttribute",
				       FAULT_POINT(backend_cuda_pci_address) ?
					       CUDA_ERROR_UNKNOWN :
					       cuDeviceGetAttribute(
						       &value, fields[field],
						       device)) &&
			       value >= 0;
			*values[field] = read ? (uint32_t)value : 0u;
		}
		if (!read)
			return false;
		place->ordinal = ordinal;
	}
	return true;
}

/* Run once: describes every card, whose record is all zero, and retains its context; backend_status says how. */
static void backend_initialise(void)
{
	const CUresult result = FAULT_POINT(backend_cuda_cuInit) ?
					CUDA_ERROR_UNKNOWN :
					cuInit(0);
	int device_count =
		0; /* stays 0 where the driver finds no card: its CUDA_ERROR_NO_DEVICE is no failure */
	if (result != CUDA_ERROR_NO_DEVICE &&
	    (!cuda_driver_succeeded("cuInit", result) ||
	     !DRIVER_CALL(cuDeviceGetCount, &device_count))) {
		return;
	}
	if (device_count < 0 || device_count > BACKEND_MAXIMUM_CARDS) {
		LOG_ERROR(
			"the driver counts %d cards: more than this engine drives",
			device_count);
		backend_status = STATUS_UNSUPPORTED;
		return;
	}
	struct backend_cuda_bus_place places[BACKEND_MAXIMUM_CARDS] = { 0 };
	if (!cards_bus_places(device_count, places)) {
		LOG_ERROR("the cards' PCI addresses cannot be read");
		return;
	}
	/* a product output, as the other startup lines: release prints it too */
	char order_line[BACKEND_CUDA_ORDER_LINE_BYTES];
	if (backend_cuda_bus_order((uint32_t)device_count, places, order_line))
		(void)fputs(order_line, stderr);
	for (int device_index = 0; device_index < device_count;
	     device_index++) {
		struct device_card *const card = &cards[device_index];
		struct card_description_record *const description =
			&card->description;
		char *const bus_address =
			description
				->bus_address; /* made lower case: as the file system spells it */
		CUdevice device = 0;
		size_t memory_total_bytes = 0;
		int capability = 0;
		int multiprocessors = 0;
		/* The driver is not offered the last byte of a text;
		 * bytes after its terminator are zeroed below. */
		if (!DRIVER_CALL(cuDeviceGet, &device,
				 places[device_index].ordinal) ||
		    !DRIVER_CALL(cuDeviceGetName, description->name,
				 CARD_NAME_CAPACITY - 1, device) ||
		    !DRIVER_CALL(cuDeviceGetPCIBusId, bus_address,
				 CARD_BUS_ADDRESS_CAPACITY - 1, device) ||
		    !DRIVER_CALL(cuDeviceTotalMem, &memory_total_bytes,
				 device) ||
		    !DRIVER_CALL(cuDeviceGetAttribute, &capability,
				 CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
				 device) ||
		    !DRIVER_CALL(cuDeviceGetAttribute, &multiprocessors,
				 CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
				 device) ||
		    multiprocessors < 1 ||
		    multiprocessors > MAXIMUM_MULTIPROCESSOR_COUNT ||
		    !cuda_launch_limits_read(card, device) ||
		    pthread_mutex_init(&card->mutex, NULL) != 0 ||
		    !DRIVER_CALL(cuDevicePrimaryCtxRetain, &card->context,
				 device)) {
			LOG_ERROR("card %d cannot be used (%d multiprocessors)",
				  device_index, multiprocessors);
			return;
		}
		for (char *byte = bus_address; *byte != '\0'; byte++) {
			*byte = (char)tolower((unsigned char)*byte);
		}
		memset(description->name + strlen(description->name), 0,
		       sizeof(description->name) - strlen(description->name));
		memset(bus_address + strlen(bus_address), 0,
		       sizeof(description->bus_address) - strlen(bus_address));
		const bool is_sm_120 = capability >=
				       COMPUTE_CAPABILITY_MAJOR_SM_120;
		const bool is_sm_80 = !is_sm_120 &&
				      capability >=
					      COMPUTE_CAPABILITY_MAJOR_SM_80;
		description->arithmetic_class =
			is_sm_120 ? ARITHMETIC_CLASS_SM_120 :
			is_sm_80  ? ARITHMETIC_CLASS_SM_80 :
				    0;
		card->architecture = is_sm_120 ? "sm_120a" :
				     is_sm_80  ? "sm_80" :
						 "";
		description->memory_total_bytes = memory_total_bytes;
		description->memory_reserved_bytes =
			BACKEND_CUDA_MEMORY_RESERVED_BYTES;
		card->digest_most_blocks = (uint32_t)multiprocessors *
					   DIGEST_BLOCKS_PER_MULTIPROCESSOR;
	}
	LOG_INFORMATION("the CUDA driver is initialised: %d cards",
			device_count);
	backend_card_count = (uint32_t)device_count;
	backend_status = STATUS_OK;
}

MUST_CHECK static result_status backend_start(void)
{
	return pthread_once(&backend_once, backend_initialise) == 0 ?
		       backend_status :
		       STATUS_DEVICE_ERROR;
}

/* The end of the calls of the card this thread has entered, then of its hold on the card. */
static void card_unlock(struct device_card *card)
{
	calls_end(&card_calls[card - cards]);
	cuda_entered_calls = NULL;
	(void)pthread_mutex_unlock(&card->mutex);
}

struct open_card_state *cuda_card_enter(struct device_card *card,
					bool must_be_open,
					result_status *status_out)
{
	const uintptr_t record_index = ((uintptr_t)card - (uintptr_t)cards) /
				       sizeof(cards[0]); /* wraps below them */
	*status_out = backend_start();
	if (*status_out != STATUS_OK) {
		return NULL;
	}
	*status_out = STATUS_INVALID_ARGUMENT;
	const bool is_record =
		record_index < backend_card_count ||
		(record_index >= QUEUE_INDEX(0u, 0u) &&
		 record_index < RECORD_COUNT &&
		 (record_index - QUEUE_INDEX(0u, 0u)) % BACKEND_MAXIMUM_CARDS <
			 backend_card_count);
	if (card == NULL || !is_record || card != &cards[record_index]) {
		return NULL;
	}
	*status_out = STATUS_DEVICE_ERROR;
	if (pthread_mutex_lock(&card->mutex) != 0) {
		return NULL;
	}
	cuda_entered_calls = &card_calls[record_index];
	if (must_be_open && !card->state.is_open) {
		*status_out = STATUS_INVALID_ARGUMENT;
	} else if (DRIVER_CALL(cuCtxPushCurrent, card->context)) {
		*status_out = STATUS_OK;
		return &card->state;
	} else if (must_be_open) { /* an open card reports a device error: it begins no new work */
		card->state.first_failed_ticket =
			card->state.last_ticket_finished + 1;
	}
	card_unlock(card);
	return NULL;
}

void cuda_card_leave(struct device_card *card)
{
	CUcontext popped_context = NULL;
	(void)DRIVER_CALL(cuCtxPopCurrent, &popped_context);
	card_unlock(card);
}

MUST_CHECK result_status cuda_event_poll(struct open_card_state *state,
					 CUevent event)
{
	cuda_call_begins("cuEventQuery", NULL);
	const CUresult result = FAULT_POINT(backend_cuda_cuEventQuery) ?
					CUDA_ERROR_UNKNOWN :
					cuEventQuery(event);
	if (result == CUDA_ERROR_NOT_READY) {
		return STATUS_TIMED_OUT;
	}
	if (cuda_driver_succeeded("cuEventQuery", result)) {
		return STATUS_OK;
	}
	state->first_failed_ticket = state->last_ticket_finished + 1;
	return STATUS_DEVICE_ERROR;
}

/* An elastic arena (backend_seam.h's card_open_elastic): its reserved range, the holds on each granule, and its runs,
 * each one allocation mapped over granules [first, first + count) (count 0: a free entry); run_of names a granule's
 * run + 1 (0: unbacked). call is the arena_hold that backed the run, so a refused hold gives back its own runs. */
struct backing_run {
	uint64_t first, count, call;
	CUmemGenericAllocationHandle handle;
};
struct arena_backing {
	uint64_t granule_bytes, granule_count, calls;
	uint16_t *holds;
	uint32_t *run_of;
	struct backing_run *runs;
	uint32_t run_count,
		run_capacity; /* entries used (or freed since), entries allocated */
	CUmemAllocationProp property;
	CUmemAccessDesc access
		[BACKEND_MAXIMUM_CARDS]; /* the card's own, then each connected peer's */
	uint32_t access_count;
};
#define MOST_GRANULE_HOLDS UINT16_MAX
#define FIRST_RUN_CAPACITY 64u
#define RUN_CAPACITY_GROWTH 2u /* a full run table's growth factor */
#define CARD_OPEN_CLOSE_NANOSECONDS \
	10000000000ull /* a refused elastic open's wait for its card */

MUST_CHECK static result_status mark_status(struct open_card_state *state,
					    bool succeeded);

/* Unmaps run index, gives back its allocation and leaves its granules unbacked. The card's work is done. */
static void run_free(struct open_card_state *state, uint32_t index)
{
	struct arena_backing *const backing = state->backing;
	struct backing_run *const run = &backing->runs[index];
	(void)DRIVER_CALL(cuMemUnmap,
			  state->arena_address +
				  run->first * backing->granule_bytes,
			  (size_t)(run->count * backing->granule_bytes));
	(void)DRIVER_CALL(cuMemRelease, run->handle);
	for (uint64_t granule = run->first; granule < run->first + run->count;
	     granule++)
		backing->run_of[granule] = 0;
	*run = (struct backing_run){ 0 };
}

/* Backs granules [first, first + count) with one new run of hold call, zeroed ahead of any later work of the card (a
 * static arena's state starts as zeros, as the model's arena initialisation leaves it): on its stream, or with a decode
 * lane (queue_open) on the lane's, whose few steps end soon, and the card's stream waits for it; no step queued before
 * reads the new granules. On a refusal nothing of it is left. */
MUST_CHECK static result_status run_back(struct open_card_state *state,
					 CUstream lane, uint64_t first,
					 uint64_t count, uint64_t call)
{
	struct arena_backing *const backing = state->backing;
	uint32_t index = 0;
	while (index < backing->run_count && backing->runs[index].count != 0)
		index++;
	if (index == backing->run_capacity) {
		const uint32_t capacity =
			backing->run_capacity == 0 ?
				FIRST_RUN_CAPACITY :
				backing->run_capacity * RUN_CAPACITY_GROWTH;
		struct backing_run *const runs =
			capacity <= backing->run_capacity ?
				NULL :
				realloc(backing->runs,
					capacity * sizeof(*runs));
		if (runs == NULL)
			return STATUS_OUT_OF_MEMORY;
		backing->runs = runs;
		backing->run_capacity = capacity;
	}
	const CUdeviceptr address =
		state->arena_address + first * backing->granule_bytes;
	const size_t byte_count = (size_t)(count * backing->granule_bytes);
	CUmemGenericAllocationHandle handle = 0;
	cuda_call_begins("cuMemCreate", NULL);
	const CUresult created =
		FAULT_POINT(backend_cuda_cuMemCreate) ?
			CUDA_ERROR_OUT_OF_MEMORY :
			cuMemCreate(&handle, byte_count, &backing->property, 0);
	if (created == CUDA_ERROR_OUT_OF_MEMORY)
		return STATUS_OUT_OF_MEMORY;
	if (!cuda_driver_succeeded("cuMemCreate", created))
		return STATUS_DEVICE_ERROR;
	const bool is_mapped =
		DRIVER_CALL(cuMemMap, address, byte_count, 0, handle, 0);
	CUevent zeroed = NULL;
	const bool is_zeroed =
		is_mapped &&
		DRIVER_CALL(cuMemSetAccess, address, byte_count,
			    backing->access, backing->access_count) &&
		DRIVER_CALL(cuMemsetD8Async, address, 0, byte_count,
			    lane != NULL ? lane : state->stream) &&
		(lane == NULL ||
		 (DRIVER_CALL(cuEventCreate, &zeroed,
			      CU_EVENT_DISABLE_TIMING) &&
		  DRIVER_CALL(cuEventRecord, zeroed, lane) &&
		  DRIVER_CALL(cuStreamWaitEvent, state->stream, zeroed, 0)));
	(void)(zeroed == NULL || DRIVER_CALL(cuEventDestroy, zeroed));
	if (!is_zeroed) {
		(void)(!is_mapped ||
		       DRIVER_CALL(cuMemUnmap, address, byte_count));
		(void)DRIVER_CALL(cuMemRelease, handle);
		return STATUS_DEVICE_ERROR;
	}
	backing->runs[index] =
		(struct backing_run){ first, count, call, handle };
	backing->run_count += index == backing->run_count ? 1u : 0u;
	for (uint64_t granule = first; granule < first + count; granule++)
		backing->run_of[granule] = index + 1u;
	return STATUS_OK;
}

/* Gives back every run and the reserved range. The card's work is done. */
static void backing_release(struct open_card_state *state)
{
	struct arena_backing *const backing = state->backing;
	for (uint32_t index = 0; index < backing->run_count; index++)
		if (backing->runs[index].count != 0)
			run_free(state, index);
	(void)(state->arena_address == 0 ||
	       DRIVER_CALL(cuMemAddressFree, state->arena_address,
			   (size_t)(backing->granule_count *
				    backing->granule_bytes)));
	free(backing->holds);
	free(backing->run_of);
	free(backing->runs);
	free(backing);
	state->backing = NULL;
	state->arena_address = 0;
}

/* The arena of an opening card: one allocation, or (granule_bytes_out not NULL) a reserved range of granules with no
 * backing, reached by the card itself until peer_connect adds its peers. */
static bool arena_obtain(struct open_card_state *state,
			 uint64_t arena_byte_count, uint64_t *granule_bytes_out)
{
	if (granule_bytes_out == NULL)
		return DRIVER_CALL(cuMemAlloc, &state->arena_address,
				   (size_t)arena_byte_count);
	CUdevice device = 0;
	size_t granule_bytes = 0;
	struct arena_backing *const backing = calloc(1, sizeof(*backing));
	bool is_obtained = backing != NULL &&
			   DRIVER_CALL(cuCtxGetDevice, &device);
	if (is_obtained) {
		backing->property = (CUmemAllocationProp){
			.type = CU_MEM_ALLOCATION_TYPE_PINNED,
			.location = { .type = CU_MEM_LOCATION_TYPE_DEVICE,
				      .id = device }
		};
		backing->access[0] = (CUmemAccessDesc){
			{ .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = device },
			CU_MEM_ACCESS_FLAGS_PROT_READWRITE
		};
		backing->access_count = 1;
		state->backing = backing;
		is_obtained =
			DRIVER_CALL(cuMemGetAllocationGranularity,
				    &granule_bytes, &backing->property,
				    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) &&
			granule_bytes != 0;
	}
	if (is_obtained) {
		backing->granule_bytes = granule_bytes;
		backing->granule_count =
			(arena_byte_count + granule_bytes - 1u) / granule_bytes;
		backing->holds =
			calloc(backing->granule_count, sizeof(*backing->holds));
		backing->run_of = calloc(backing->granule_count,
					 sizeof(*backing->run_of));
		is_obtained =
			backing->holds != NULL && backing->run_of != NULL &&
			DRIVER_CALL(cuMemAddressReserve, &state->arena_address,
				    (size_t)(backing->granule_count *
					     granule_bytes),
				    granule_bytes, 0, 0);
	}
	if (is_obtained)
		*granule_bytes_out = granule_bytes;
	else if (backing != NULL && state->backing == backing)
		backing_release(state); /* its runs, range and tables */
	else
		free(backing); /* never attached */
	return is_obtained;
}

/* Gives back each thing an open card obtained and leaves it closed. Its context is current, nothing is in flight. A
 * queue's arena is its card's. */
static void card_release(struct open_card_state *state)
{
	state->arena_address = state->is_queue ? 0 : state->arena_address;
	for (uint32_t event_index = 0; event_index < CARD_EVENT_COUNT;
	     event_index++) {
		(void)(state->events[event_index] == NULL ||
		       DRIVER_CALL(cuEventDestroy, state->events[event_index]));
	}
#if TIMING_HOOKS_ENABLED
	for (uint32_t event_index = 0; event_index < MEASURE_EVENT_COUNT;
	     event_index++) {
		(void)(state->measurement_events[event_index] == NULL ||
		       DRIVER_CALL(cuEventDestroy,
				   state->measurement_events[event_index]));
	}
#endif
	(void)(state->stream == NULL ||
	       DRIVER_CALL(cuStreamDestroy, state->stream));
	for (uint32_t event_index = 0; event_index < SIDE_EVENT_COUNT;
	     event_index++) {
		(void)(state->side_events[event_index] == NULL ||
		       DRIVER_CALL(cuEventDestroy,
				   state->side_events[event_index]));
	}
	(void)(state->side_stream == NULL ||
	       DRIVER_CALL(cuStreamDestroy, state->side_stream));
	(void)(state->side_up_stream == NULL ||
	       DRIVER_CALL(cuStreamDestroy, state->side_up_stream));
	(void)(state->side_mailbox == 0 ||
	       DRIVER_CALL(cuMemFree, state->side_mailbox));
	for (uint32_t graph_index = 0; graph_index < BACKEND_MAXIMUM_GRAPHS;
	     graph_index++) {
		(void)(state->graph_executables[graph_index] == NULL ||
		       DRIVER_CALL(cuGraphExecDestroy,
				   state->graph_executables[graph_index]));
		(void)(state->graphs[graph_index] == NULL ||
		       DRIVER_CALL(cuGraphDestroy, state->graphs[graph_index]));
	}
	cuda_modules_unload(state);
	(void)(state->sum_address == 0 ||
	       DRIVER_CALL(cuMemFree, state->sum_address));
	if (state->backing != NULL)
		backing_release(state);
	(void)(state->arena_address == 0 ||
	       DRIVER_CALL(cuMemFree, state->arena_address));
	*state = (struct open_card_state){ 0 };
}

MUST_CHECK static result_status card_count(uint32_t *card_count_out)
{
	const result_status status = backend_start();
	if (status == STATUS_OK && card_count_out != NULL) {
		*card_count_out = backend_card_count;
	}
	return status == STATUS_OK && card_count_out == NULL ?
		       STATUS_INVALID_ARGUMENT :
		       status;
}

/* What a file of the card's bus device begins with: the link generation of that speed, or the number of a width; 0
 * when unread or unknown. Only the characters of a bus address become part of the path. No mutex is held. */
static uint32_t link_file_value(const struct device_card *card,
				const char *file_name, bool is_speed)
{
	const char *const bus_address = card->description.bus_address;
	char text[LINK_TEXT_CAPACITY];
	const int path_length = snprintf(text, sizeof(text),
					 "/sys/bus/pci/devices/%s/%s",
					 bus_address, file_name);
	const bool path_is_sound =
		path_length > 0 && (size_t)path_length < sizeof(text) &&
		bus_address[0] != '\0' &&
		bus_address[strspn(bus_address, "0123456789abcdef:.")] == '\0';
	const int descriptor =
		!path_is_sound || FAULT_POINT(backend_cuda_link_read) ?
			-1 :
			open(text, O_RDONLY | O_CLOEXEC);
	const ssize_t byte_count =
		descriptor < 0 ? -1 : read(descriptor, text, sizeof(text) - 1);
	if (descriptor >= 0) {
		(void)close(descriptor);
	}
	text[byte_count > 0 ? byte_count : 0] = '\0';
	const unsigned long number = strtoul(
		text, NULL,
		DECIMAL); /* 0 without digits; ULONG_MAX when too long */
	uint32_t generation = sizeof(link_speeds) / sizeof(link_speeds[0]) - 1;
	while (generation > 0 && link_speeds[generation] != number) {
		generation--;
	}
	return is_speed		    ? generation :
	       number <= UINT32_MAX ? (uint32_t)number :
				      0;
}

MUST_CHECK static result_status
card_describe(uint32_t card_index,
	      struct card_description_record *description_out)
{
	struct device_card *const card =
		&cards[card_index < NO_CARD_INDEX ? card_index : NO_CARD_INDEX];
	size_t free_bytes = 0;
	size_t total_bytes = 0;
	result_status status = STATUS_OK;
	if (cuda_card_enter(card, false, &status) == NULL) {
		return status;
	}
	const bool is_read =
		description_out != NULL &&
		DRIVER_CALL(cuMemGetInfo, &free_bytes, &total_bytes);
	cuda_card_leave(card);
	if (!is_read) {
		return description_out == NULL ? STATUS_INVALID_ARGUMENT :
						 STATUS_DEVICE_ERROR;
	}
	const uint32_t speed_now =
		link_file_value(card, "current_link_speed",
				true); /* the lowest while it idles */
	const uint32_t card_most =
		link_file_value(card, "max_link_speed", true);
	const uint32_t port_most = link_file_value(
		card, "../max_link_speed", true); /* the port: its parent */
	const uint32_t stated = card_most < port_most ? card_most : port_most;
	*description_out =
		card->description; /* every byte: the two texts are zero-filled, nothing is padding */
	description_out->memory_free_bytes = free_bytes;
	description_out->link_lane_count =
		link_file_value(card, "current_link_width", false);
	description_out->link_generation = speed_now > stated ? speed_now :
								stated;
	return STATUS_OK;
}

/* The NVML v3 compute query uses the v2 process record. Keep the optional
 * driver library independent of toolkit development headers. */
struct compute_process {
	unsigned int pid;
	unsigned long long bytes;
	unsigned int gpu_instance, compute_instance;
};
#define COMPUTE_MORE_PROCESSES 7 /* NVML_ERROR_INSUFFICIENT_SIZE */
#define INITIAL_PID_NAMESPACE 0xeffffffcu /* Linux PROC_PID_INIT_INO */

MUST_CHECK static result_status process_idle(unsigned int pid)
{
	/* A device query returns host PIDs even in a container. Only compare
	 * them in Linux's initial PID namespace. */
	struct stat record;
	if (stat("/proc/self/ns/pid", &record) != 0 ||
	    record.st_ino != INITIAL_PID_NAMESPACE)
		return STATUS_UNSUPPORTED;
	return pid == (unsigned int)getpid() ? STATUS_OK : STATUS_BUSY_VALUE;
}

/* Only the optional auxiliary card needs NVML. The primary context
 * retained at startup may already make this process visible to it.
 * One slot suffices. If a second process exists the card is busy. */
MUST_CHECK static result_status compute_idle(const char *bus)
{
	void *const lib = dlopen("libnvidia-ml.so.1", RTLD_LOCAL | RTLD_NOW);
	if (lib == NULL)
		return STATUS_UNSUPPORTED;
	int (*init)(void), (*stop)(void);
	int (*lookup)(const char *, void **);
	int (*running)(void *, unsigned int *, struct compute_process *);
	_Static_assert(sizeof(init) == sizeof(void *) &&
			       sizeof(stop) == sizeof(void *) &&
			       sizeof(lookup) == sizeof(void *) &&
			       sizeof(running) == sizeof(void *),
		       "POSIX function addresses");
	void *sym = dlsym(lib, "nvmlInit_v2");
	memcpy((void *)&init, (const void *)&sym, sizeof(init));
	sym = dlsym(lib, "nvmlShutdown");
	memcpy((void *)&stop, (const void *)&sym, sizeof(stop));
	sym = dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2");
	memcpy((void *)&lookup, (const void *)&sym, sizeof(lookup));
	sym = dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3");
	memcpy((void *)&running, (const void *)&sym, sizeof(running));
	result_status status = STATUS_UNSUPPORTED;
	if (init != NULL && stop != NULL && lookup != NULL && running != NULL &&
	    init() == 0) {
		void *device;
		if (lookup(bus, &device) == 0) {
			unsigned int n = 1;
			struct compute_process process = { 0 };
			const int rc = running(device, &n, &process);
			if (rc == COMPUTE_MORE_PROCESSES)
				status = STATUS_BUSY_VALUE;
			else if (rc == 0)
				status = n == 0 ? STATUS_OK :
					 n == 1 ? process_idle(process.pid) :
						  STATUS_BUSY_VALUE;
		}
		(void)stop();
	}
	(void)dlclose(lib);
	return status;
}

MUST_CHECK static result_status card_idle(uint32_t card_index)
{
	struct device_card *const card =
		&cards[card_index < NO_CARD_INDEX ? card_index : NO_CARD_INDEX];
	result_status status = STATUS_OK;
	const struct open_card_state *const state =
		cuda_card_enter(card, false, &status);
	if (state == NULL)
		return status;
	const bool opened = state->is_open;
	cuda_card_leave(card);
	return opened ? STATUS_BUSY_VALUE :
			compute_idle(card->description.bus_address);
}

MUST_CHECK static result_status kernel_stack_release(uint32_t card_index)
{
	struct device_card *const card =
		&cards[card_index < NO_CARD_INDEX ? card_index : NO_CARD_INDEX];
	result_status status = STATUS_OK;
	if (cuda_card_enter(card, false, &status) == NULL)
		return status;
	const bool is_released =
		DRIVER_CALL(cuCtxSetLimit, CU_LIMIT_STACK_SIZE, 0);
	cuda_card_leave(card);
	return is_released ? STATUS_OK : STATUS_DEVICE_ERROR;
}

/* card_open, or card_open_elastic when granule_bytes_out is not NULL (backend_seam.h). */
MUST_CHECK static result_status card_open_with(uint32_t card_index,
					       uint64_t arena_byte_count,
					       uint64_t *granule_bytes_out,
					       struct device_card **card_out)
{
	struct device_card *const card =
		&cards[card_index < NO_CARD_INDEX ? card_index : NO_CARD_INDEX];
	CUmodule digest_module = NULL;
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, false, &status);
	if (state == NULL) {
		return status;
	}
	/* the digest's module is the card's first: UNSUPPORTED when this build has no kernels for the card */
	status = card_out == NULL || arena_byte_count == 0 || state->is_open ?
			 STATUS_INVALID_ARGUMENT :
			 cuda_module_of(card, state, "kernel_pack_digest",
					&digest_module);
	if (status == STATUS_OK) {
		bool is_obtained = arena_obtain(state, arena_byte_count,
						granule_bytes_out) &&
				   DRIVER_CALL(cuModuleGetFunction,
					       &state->digest_function,
					       digest_module,
					       "kernel_pack_digest") &&
				   DRIVER_CALL(cuMemAlloc, &state->sum_address,
					       sizeof(uint64_t)) &&
				   DRIVER_CALL(cuStreamCreate, &state->stream,
					       CU_STREAM_NON_BLOCKING);
		for (uint32_t event_index = 0;
		     is_obtained && event_index < CARD_EVENT_COUNT;
		     event_index++) {
			is_obtained = DRIVER_CALL(cuEventCreate,
						  &state->events[event_index],
						  CU_EVENT_DISABLE_TIMING);
		}
#if TIMING_HOOKS_ENABLED
		for (uint32_t event_index = 0;
		     is_obtained && event_index < MEASURE_EVENT_COUNT;
		     event_index++) {
			is_obtained = DRIVER_CALL(
				cuEventCreate,
				&state->measurement_events[event_index],
				CU_EVENT_DEFAULT);
		}
#endif
		state->arena_byte_count = arena_byte_count;
		state->is_open = is_obtained;
		status = is_obtained		   ? STATUS_OK :
			 state->arena_address == 0 ? STATUS_OUT_OF_MEMORY :
						     STATUS_DEVICE_ERROR;
		if (!is_obtained) {
			card_release(state);
		}
	}
	if (status == STATUS_OK) {
		*card_out = card;
	}
	cuda_card_leave(card);
	return status;
}

MUST_CHECK static result_status card_open(uint32_t card_index,
					  uint64_t arena_byte_count,
					  struct device_card **card_out)
{
	return card_open_with(card_index, arena_byte_count, NULL, card_out);
}

/* The open elastic card's state with [first, first + count) inside its granules, or NULL (status_out says why). */
static struct open_card_state *elastic_enter(struct device_card *card,
					     uint64_t first, uint64_t count,
					     result_status *status_out)
{
	struct open_card_state *const state =
		cuda_card_enter(card, true, status_out);
	if (state == NULL)
		return NULL;
	const struct arena_backing *const backing = state->backing;
	*status_out = backing == NULL || count == 0 ||
				      first > backing->granule_count ||
				      count > backing->granule_count - first ?
			      STATUS_INVALID_ARGUMENT :
		      state->first_failed_ticket != 0 ? STATUS_DEVICE_ERROR :
							STATUS_OK;
	if (*status_out != STATUS_OK) {
		cuda_card_leave(card);
		return NULL;
	}
	return state;
}

MUST_CHECK static result_status arena_hold(struct device_card *card,
					   uint64_t first, uint64_t count)
{
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		elastic_enter(card, first, count, &status);
	if (state == NULL)
		return status;
	struct arena_backing *const backing = state->backing;
	const uint64_t end = first + count, call = ++backing->calls;
	/* the card's decode lane, if one is open (queue_open) */
	const struct device_card *const lane_card =
		state->is_queue ?
			NULL :
			&cards[QUEUE_INDEX(BACKEND_QUEUE_LANE, card - cards)];
	const CUstream lane = lane_card != NULL && lane_card->state.is_open ?
				      lane_card->state.stream :
				      NULL;
	for (uint64_t granule = first; granule < end && status == STATUS_OK;
	     granule++)
		status = backing->holds[granule] == MOST_GRANULE_HOLDS ?
				 STATUS_INVALID_ARGUMENT :
				 STATUS_OK;
	/* each run of unbacked granules, one allocation */
	for (uint64_t granule = first; granule < end && status == STATUS_OK;) {
		uint64_t past = granule;
		while (past < end && backing->run_of[past] == 0)
			past++;
		status = past == granule ? STATUS_OK :
					   run_back(state, lane, granule,
						    past - granule, call);
		granule = past == granule ? granule + 1u : past;
	}
	for (uint32_t index = 0;
	     status != STATUS_OK && index < backing->run_count; index++)
		if (backing->runs[index].count != 0 &&
		    backing->runs[index].call == call)
			run_free(state, index);
	for (uint64_t granule = first; granule < end && status == STATUS_OK;
	     granule++)
		backing->holds[granule]++;
	status = status == STATUS_DEVICE_ERROR ? mark_status(state, false) :
						 status;
	cuda_card_leave(card);
	return status;
}

/* Whether the range touches a run that no hold keeps any more; with is_freed each such run goes back. A run one held
 * granule keeps stays backed whole, so a card's used memory can lie a few granules above the holds' count (mem8, 21 Dec
 * 2026, K3 with four paused and resumed sessions: one step of 8 MiB a card that comes and goes with the rounds while
 * the pool's own count stays the same, as on v0.0.15: no leak). */
static bool has_unheld_run(struct open_card_state *state, uint64_t first,
			   uint64_t end, bool is_freed)
{
	struct arena_backing *const backing = state->backing;
	bool has_one = false;
	for (uint64_t granule = first; granule < end;) {
		const uint32_t run_of = backing->run_of[granule];
		const struct backing_run run =
			run_of == 0 ?
				(struct backing_run){ granule, 1u, 0, 0 } :
				backing->runs[run_of - 1u];
		bool is_kept = run_of == 0;
		for (uint64_t member = run.first;
		     !is_kept && member < run.first + run.count; member++)
			is_kept = backing->holds[member] != 0;
		if (!is_kept && is_freed)
			run_free(state, run_of - 1u);
		has_one = has_one || !is_kept;
		granule = run.first + run.count;
	}
	return has_one;
}

/* What others queue while this waits touches none of the range (backend_seam.h), so the wait is for what is queued
 * now. A card that does not end it keeps the range as it was: written in every build, as a failed driver call is. */
MUST_CHECK static result_status arena_drop(struct device_card *card,
					   uint64_t first, uint64_t count,
					   uint64_t wait_limit_nanoseconds)
{
	const uint64_t end = first + count;
	result_status status = STATUS_OK;
	struct open_card_state *state =
		elastic_enter(card, first, count, &status);
	if (state == NULL)
		return status;
	for (uint64_t granule = first; granule < end && status == STATUS_OK;
	     granule++)
		status = state->backing->holds[granule] == 0 ?
				 STATUS_INVALID_ARGUMENT :
				 STATUS_OK;
	for (uint64_t granule = first; granule < end && status == STATUS_OK;
	     granule++)
		state->backing->holds[granule]--;
	const bool waits = status == STATUS_OK &&
			   has_unheld_run(state, first, end, false);
	cuda_card_leave(card);
	if (!waits)
		return status;
	const result_status waited =
		cuda_work_wait(card, DROP_EVENT, wait_limit_nanoseconds);
	state = elastic_enter(card, first, count, &status);
	if (state == NULL)
		return status;
	if (waited == STATUS_OK)
		(void)has_unheld_run(state, first, end, true);
	for (uint64_t granule = first; granule < end && waited != STATUS_OK;
	     granule++)
		state->backing->holds[granule]++;
	cuda_card_leave(card);
	if (waited == STATUS_TIMED_OUT)
		(void)fprintf(
			stderr,
			"cuda: card %s has not ended its queued work in %" PRIu64
			" ms: the arena keeps what a session gives back\n",
			card->description.bus_address,
			(uint64_t)(wait_limit_nanoseconds /
				   NANOSECONDS_PER_MILLISECOND));
	return waited;
}

/* The index of the block a range begins in and lies wholly inside, or staging_block_count. Staging mutex held. */
static uint32_t staging_block_holding(const void *range, uint64_t byte_count)
{
	for (uint32_t block_index = 0; block_index < staging_block_count;
	     block_index++) {
		const uint64_t block_byte_count =
			staging_blocks[block_index].byte_count;
		const uint64_t offset = (uintptr_t)range -
					(uintptr_t)staging_blocks[block_index]
						.address; /* wraps below it */
		if (offset < block_byte_count &&
		    byte_count <= block_byte_count - offset) {
			return block_index;
		}
	}
	return staging_block_count;
}

/* staging_allocate's block, registered with flags */
MUST_CHECK static result_status block_allocate(uint64_t byte_count,
					       unsigned int flags,
					       void **page_locked_memory_out)
{
	const uint64_t alignment = BACKEND_STAGING_ALIGNMENT_BYTES;
	const bool is_valid = page_locked_memory_out != NULL &&
			      byte_count != 0 &&
			      byte_count <= UINT64_MAX - alignment;
	CUcontext popped_context = NULL;
	void *address = NULL;
	const result_status status = backend_start();
	if (status != STATUS_OK) {
		return status;
	}
	if (!is_valid) {
		return STATUS_INVALID_ARGUMENT;
	}
	if (backend_card_count == 0) {
		return STATUS_UNSUPPORTED;
	}
	if (pthread_mutex_lock(&staging_mutex) != 0) {
		return STATUS_DEVICE_ERROR;
	}
	const bool has_room = staging_block_count + staging_blocks_awaited <
			      BACKEND_MAXIMUM_STAGING_BLOCKS;
	staging_blocks_awaited +=
		has_room ?
			1 :
			0; /* its place in the table is kept while the driver works */
	(void)pthread_mutex_unlock(&staging_mutex);
	if (!has_room) {
		return STATUS_BUSY_VALUE;
	}
	byte_count = (byte_count + alignment - 1) / alignment * alignment;
	/* Mapped here on 2 MiB pages and registered, not allocated by the driver: measured 9.1 against 1.9 GiB/s. Still
     * seconds for a large block, so no mutex is held. */
	address = mmap(NULL, (size_t)byte_count, PROT_READ | PROT_WRITE,
		       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	address = address == MAP_FAILED ? NULL : address;
	if (address != NULL &&
	    madvise(address, (size_t)byte_count, MADV_HUGEPAGE) != 0) {
		LOG_WARNING_ENTRY(
			"no 2 MiB pages for staging memory: page-locking will be slow");
	}
	const bool has_context =
		address != NULL &&
		DRIVER_CALL(cuCtxPushCurrent, cards[0].context);
	if (address != NULL &&
	    !(has_context && DRIVER_CALL(cuMemHostRegister, address,
					 (size_t)byte_count, flags))) {
		(void)munmap(address, (size_t)byte_count);
		address = NULL;
	}
	if (has_context) {
		(void)DRIVER_CALL(cuCtxPopCurrent, &popped_context);
	}
	if (pthread_mutex_lock(&staging_mutex) != 0) {
		return STATUS_DEVICE_ERROR;
	} /* the block stays unlisted */
	staging_blocks_awaited--;
	if (address != NULL) {
		staging_blocks[staging_block_count++] =
			(struct staging_block){ .address = address,
						.byte_count = byte_count,
						.registered = true };
	}
	(void)pthread_mutex_unlock(&staging_mutex);
	if (address != NULL) {
		*page_locked_memory_out = address;
	}
	return address != NULL ? STATUS_OK : STATUS_OUT_OF_MEMORY;
}

MUST_CHECK static result_status staging_allocate(uint64_t byte_count,
						 void **page_locked_memory_out)
{
	return block_allocate(byte_count, CU_MEMHOSTREGISTER_PORTABLE,
			      page_locked_memory_out);
}

/* Staging mutex guards ownership and copy readers. Card operations take their
 * card mutex FIRST; no holder of staging_mutex enters a card. A reserved next
 * ticket is recorded before submission: event failure can queue a copy while
 * issuing no public ticket, and that reservation survives until proven drain. */
static bool staging_has_readers(const struct staging_block *block)
{
	for (uint32_t card = 0; card < RECORD_COUNT; card++) {
		if (block->reader_ticket[card] != 0) {
			return true;
		}
	}
	return false;
}

/* Card mutex held. A successful public wait retires only covered reservations;
 * a successful actual stream drain retires every reader of this card. */
static bool staging_readers_retire(uint32_t card, uint64_t ticket, bool drained)
{
	bool reclaim = false;
	if (pthread_mutex_lock(&staging_mutex) != 0) {
		return false;
	}
	for (uint32_t index = 0; index < staging_block_count; index++) {
		uint64_t *const reader =
			&staging_blocks[index].reader_ticket[card];
		if (drained || *reader <= ticket) {
			*reader = 0;
		}
		reclaim = reclaim ||
			  (staging_blocks[index].released &&
			   !staging_has_readers(&staging_blocks[index]));
	}
	(void)pthread_mutex_unlock(&staging_mutex);
	return reclaim;
}

/* Teardown/retirement only. Fixed stack snapshot bounds each attempt to one
 * pass, even if unregister/unmap fail. No callback/user owner is retained.
 * Reclaiming excludes concurrent frees; released blocks accept no new copy. */
static void staging_reclaim(void)
{
	void *candidates[BACKEND_MAXIMUM_STAGING_BLOCKS];
	uint32_t count = 0;
	if (pthread_mutex_lock(&staging_mutex) != 0) {
		return;
	}
	for (uint32_t index = 0; index < staging_block_count; index++) {
		const struct staging_block *const block =
			&staging_blocks[index];
		if (block->released && !block->reclaiming &&
		    !staging_has_readers(block)) {
			candidates[count++] = block->address;
		}
	}
	(void)pthread_mutex_unlock(&staging_mutex);
	for (uint32_t next = 0; next < count; next++) {
		void *const address = candidates[next];
		if (pthread_mutex_lock(&staging_mutex) != 0) {
			return;
		}
		uint32_t index = staging_block_holding(address, 0);
		const bool found = index < staging_block_count &&
				   staging_blocks[index].address == address &&
				   staging_blocks[index].released &&
				   !staging_blocks[index].reclaiming &&
				   !staging_has_readers(&staging_blocks[index]);
		const uint64_t bytes =
			found ? staging_blocks[index].byte_count : 0;
		bool registered = found && staging_blocks[index].registered;
		if (found) {
			staging_blocks[index].reclaiming = true;
		}
		(void)pthread_mutex_unlock(&staging_mutex);
		if (!found) {
			continue;
		}
		CUcontext popped = NULL;
		if (registered &&
		    DRIVER_CALL(cuCtxPushCurrent, cards[0].context)) {
			registered = !DRIVER_CALL(cuMemHostUnregister, address);
			(void)DRIVER_CALL(cuCtxPopCurrent, &popped);
		}
		const bool unmapped = !registered &&
				      munmap(address, (size_t)bytes) == 0;
		if (pthread_mutex_lock(&staging_mutex) != 0) {
			return;
		}
		index = staging_block_holding(address, 0);
		if (index < staging_block_count &&
		    staging_blocks[index].address == address) {
			if (unmapped) {
				staging_blocks[index] =
					staging_blocks[--staging_block_count];
			} else {
				staging_blocks[index].registered = registered;
				staging_blocks[index].reclaiming = false;
			}
		}
		(void)pthread_mutex_unlock(&staging_mutex);
	}
}

/* Caller relinquishes ownership. A pending/failed copy is kept by this backend
 * table, not the destroyed step driver. Failed unregister/unmap stays listed. */
static void staging_free(void *page_locked_memory)
{
	if (page_locked_memory == NULL ||
	    pthread_mutex_lock(&staging_mutex) != 0) {
		return;
	}
	const uint32_t index = staging_block_holding(page_locked_memory, 0);
	const bool found = index < staging_block_count &&
			   staging_blocks[index].address == page_locked_memory;
	if (found) {
		staging_blocks[index].released = true;
	}
	(void)pthread_mutex_unlock(&staging_mutex);
	if (!found) {
		LOG_ERROR(
			"staging_free: %p is not the start of a staging block",
			page_locked_memory);
		return;
	}
	staging_reclaim();
}

/* Exchange memory (backend_seam.h): a staging block that every card's kernels reach too. */
MUST_CHECK static result_status exchange_allocate(uint64_t byte_count,
						  void **exchange_out)
{
	void *memory = NULL;
	if (exchange_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	const result_status status = block_allocate(
		byte_count,
		CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
		&memory);
	if (status != STATUS_OK)
		return status;
	if (pthread_mutex_lock(&staging_mutex) != 0)
		return STATUS_DEVICE_ERROR;
	const bool is_first = exchange_block == NULL;
	exchange_block = is_first ? memory : exchange_block;
	(void)pthread_mutex_unlock(&staging_mutex);
	if (!is_first) {
		staging_free(memory);
		return STATUS_BUSY_VALUE;
	}
	*exchange_out = memory;
	return STATUS_OK;
}

static void exchange_free(void *exchange)
{
	if (exchange == NULL || pthread_mutex_lock(&staging_mutex) != 0)
		return;
	const bool is_known = exchange == exchange_block;
	exchange_block = is_known ? NULL : exchange_block;
	(void)pthread_mutex_unlock(&staging_mutex);
	if (is_known)
		staging_free(exchange);
	else
		LOG_ERROR("exchange_free: %p is not the exchange memory",
			  exchange);
}

/* A side upload (backend_seam.h) queued, its ticket event behind it on the card's stream: source -> mailbox on the copy
 * stream (behind the card stream's last read of the region), then mailbox -> arena on the card's stream. The region's
 * filled event orders the two halves, its drained event the next use of the region. */
static bool side_copy_queued(struct open_card_state *state,
			     CUdeviceptr arena_range, const void *source,
			     void *destination, uint64_t byte_count,
			     uint32_t region, uint64_t mailbox_byte_offset,
			     CUevent ticket_event)
{
	const CUdeviceptr box = state->side_mailbox + mailbox_byte_offset;
	const CUevent filled = state->side_events[SIDE_FILLED_EVENT(region)],
		      drained = state->side_events[SIDE_DRAINED_EVENT(region)];
	const size_t bytes = (size_t)byte_count;
	if (destination != NULL)
		return false; /* side downloads take no ticket: side_download_begin */
	return DRIVER_CALL(cuStreamWaitEvent, state->side_up_stream, drained,
			   0) &&
	       DRIVER_CALL(cuMemcpyHtoDAsync, box, source, bytes,
			   state->side_up_stream) &&
	       DRIVER_CALL(cuEventRecord, filled, state->side_up_stream) &&
	       DRIVER_CALL(cuStreamWaitEvent, state->stream, filled, 0) &&
	       DRIVER_CALL(cuMemcpyDtoDAsync, arena_range, box, bytes,
			   state->stream) &&
	       DRIVER_CALL(cuEventRecord, drained, state->stream) &&
	       DRIVER_CALL(cuEventRecord, ticket_event, state->stream);
}

/* Queues one copy between a range of the arena and a range of one staging block, and gives it the next ticket: a
 * download when it has a destination, else an upload from source. */
MUST_CHECK static result_status
copy_begin(struct device_card *card, uint64_t arena_byte_offset,
	   const void *source, void *destination, uint64_t byte_count,
	   uint64_t *ticket_out, uint32_t side_region,
	   uint64_t mailbox_byte_offset)
{
	const void *const staged_range = destination != NULL ? destination :
							       source;
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL) {
		return status;
	}
	const CUdeviceptr arena_range =
		state->arena_address +
		arena_byte_offset; /* used once the range is checked */
	const uint64_t ticket = state->last_ticket_issued + 1;
	const uint32_t reader = (uint32_t)(card - cards);
	const bool staging_is_locked = pthread_mutex_lock(&staging_mutex) == 0;
	const uint32_t block =
		staging_is_locked ?
			staging_block_holding(staged_range, byte_count) :
			BACKEND_MAXIMUM_STAGING_BLOCKS;
	const bool range_is_staged = staging_is_locked &&
				     block < staging_block_count &&
				     !staging_blocks[block].released;
	status = ticket_out == NULL || byte_count == 0 || !range_is_staged ||
				 arena_byte_offset > state->arena_byte_count ||
				 byte_count > state->arena_byte_count -
						      arena_byte_offset ?
			 STATUS_INVALID_ARGUMENT :
		 state->first_failed_ticket != 0 ? STATUS_DEVICE_ERROR :
		 ticket - state->last_ticket_finished > UPLOAD_RING ?
						   STATUS_BUSY_VALUE :
						   STATUS_OK;
	status = status == STATUS_OK && ticket == 0 ? STATUS_UNSUPPORTED :
						      status;
	const bool is_side = side_region < BACKEND_SIDE_REGIONS;
	status = status == STATUS_OK && is_side &&
				 (state->side_stream == NULL ||
				  mailbox_byte_offset >
					  state->side_mailbox_bytes ||
				  byte_count > state->side_mailbox_bytes -
						       mailbox_byte_offset) ?
			 STATUS_INVALID_ARGUMENT :
			 status;
	if (status == STATUS_OK &&
	    staging_blocks[block].reader_ticket[reader] != READER_UNTIL_CLOSE) {
		staging_blocks[block].reader_ticket[reader] = ticket;
	}
	if (staging_is_locked) {
		(void)pthread_mutex_unlock(&staging_mutex);
	}
	if (status == STATUS_OK &&
	    (is_side ? side_copy_queued(state, arena_range, source, destination,
					byte_count, side_region,
					mailbox_byte_offset,
					state->events[ticket % UPLOAD_RING]) :
	     destination != NULL ?
		       DRIVER_CALL(cuMemcpyDtoHAsync, destination, arena_range,
				   (size_t)byte_count, state->stream) &&
			       DRIVER_CALL(cuEventRecord,
					   state->events[ticket % UPLOAD_RING],
					   state->stream) :
		       DRIVER_CALL(cuMemcpyHtoDAsync, arena_range, source,
				   (size_t)byte_count, state->stream) &&
			       DRIVER_CALL(cuEventRecord,
					   state->events[ticket % UPLOAD_RING],
					   state->stream))) {
		state->last_ticket_issued = ticket;
		*ticket_out = ticket;
		if (destination == NULL) {
			COUNTER_ADD(backend_cuda_upload_bytes, byte_count);
		}
		if (destination != NULL) {
			COUNTER_ADD(backend_cuda_download_bytes, byte_count);
		}
	} else if (status == STATUS_OK) {
		state->first_failed_ticket = state->last_ticket_finished + 1;
		status = STATUS_DEVICE_ERROR;
	}
	cuda_card_leave(card);
	return status;
}

MUST_CHECK static result_status upload_begin(struct device_card *card,
					     uint64_t arena_byte_offset,
					     const void *page_locked_source,
					     uint64_t byte_count,
					     uint64_t *upload_ticket_out)
{
	return copy_begin(card, arena_byte_offset, page_locked_source, NULL,
			  byte_count, upload_ticket_out, BACKEND_SIDE_REGIONS,
			  0);
}

MUST_CHECK static result_status download_begin(struct device_card *card,
					       uint64_t arena_byte_offset,
					       void *page_locked_destination,
					       uint64_t byte_count,
					       uint64_t *download_ticket_out)
{
	return copy_begin(card, arena_byte_offset, NULL,
			  page_locked_destination, byte_count,
			  download_ticket_out, BACKEND_SIDE_REGIONS, 0);
}

/* backend_seam.h's side copies. */
MUST_CHECK static result_status side_open(struct device_card *card,
					  uint64_t mailbox_bytes)
{
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL) {
		return status;
	}
	if (state->side_stream != NULL || mailbox_bytes == 0) {
		status = STATUS_INVALID_ARGUMENT;
	} else {
		bool is_made = DRIVER_CALL(cuStreamCreate, &state->side_stream,
					   CU_STREAM_NON_BLOCKING) &&
			       DRIVER_CALL(cuStreamCreate,
					   &state->side_up_stream,
					   CU_STREAM_NON_BLOCKING) &&
			       DRIVER_CALL(cuMemAlloc, &state->side_mailbox,
					   (size_t)mailbox_bytes);
		for (uint32_t event_index = 0;
		     is_made && event_index < SIDE_EVENT_COUNT; event_index++)
			is_made = DRIVER_CALL(cuEventCreate,
					      &state->side_events[event_index],
					      CU_EVENT_DISABLE_TIMING);
		state->side_mailbox_bytes = is_made ? mailbox_bytes : 0;
		if (!is_made) { /* nothing was queued on any of it: give it back */
			for (uint32_t event_index = 0;
			     event_index < SIDE_EVENT_COUNT; event_index++) {
				(void)(state->side_events[event_index] ==
					       NULL ||
				       DRIVER_CALL(
					       cuEventDestroy,
					       state->side_events[event_index]));
				state->side_events[event_index] = NULL;
			}
			(void)(state->side_mailbox == 0 ||
			       DRIVER_CALL(cuMemFree, state->side_mailbox));
			(void)(state->side_stream == NULL ||
			       DRIVER_CALL(cuStreamDestroy,
					   state->side_stream));
			(void)(state->side_up_stream == NULL ||
			       DRIVER_CALL(cuStreamDestroy,
					   state->side_up_stream));
			state->side_mailbox = 0;
			state->side_stream = NULL;
			state->side_up_stream = NULL;
			status = STATUS_OUT_OF_MEMORY;
		}
	}
	cuda_card_leave(card);
	return status;
}

/* The range's staging block has the card for its reader until the card closes: a copy without a ticket is under way.
 * false: no block of the caller's holds the range. */
static bool staging_reader_kept(const struct device_card *card,
				const void *range, uint64_t byte_count)
{
	if (pthread_mutex_lock(&staging_mutex) != 0)
		return false;
	const uint32_t block = staging_block_holding(range, byte_count);
	const bool is_held = block < staging_block_count &&
			     !staging_blocks[block].released;
	if (is_held)
		staging_blocks[block].reader_ticket[card - cards] =
			READER_UNTIL_CLOSE;
	(void)pthread_mutex_unlock(&staging_mutex);
	return is_held;
}

/* No ticket: its event would finish out of the card stream's queue order (upload_wait's assumption). */
MUST_CHECK static result_status
side_download_begin(struct device_card *card, uint64_t arena_byte_offset,
		    uint32_t region, uint64_t mailbox_byte_offset,
		    void *page_locked_destination, uint64_t byte_count)
{
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL) {
		return status;
	}
	status = region >= BACKEND_SIDE_REGIONS || state->side_stream == NULL ||
				 page_locked_destination == NULL ||
				 byte_count == 0 ||
				 arena_byte_offset > state->arena_byte_count ||
				 byte_count > state->arena_byte_count -
						      arena_byte_offset ||
				 mailbox_byte_offset >
					 state->side_mailbox_bytes ||
				 byte_count > state->side_mailbox_bytes -
						      mailbox_byte_offset ?
			 STATUS_INVALID_ARGUMENT :
		 state->first_failed_ticket != 0 ? STATUS_DEVICE_ERROR :
		 !staging_reader_kept(card, page_locked_destination,
				      byte_count) ?
						   STATUS_INVALID_ARGUMENT :
						   STATUS_OK;
	const CUevent
		filled = region < BACKEND_SIDE_REGIONS ?
				 state->side_events[SIDE_FILLED_EVENT(region)] :
				 NULL,
		drained =
			region < BACKEND_SIDE_REGIONS ?
				state->side_events[SIDE_DRAINED_EVENT(region)] :
				NULL;
	const CUdeviceptr box = state->side_mailbox + mailbox_byte_offset;
	if (status == STATUS_OK &&
	    !(DRIVER_CALL(cuStreamWaitEvent, state->stream, drained, 0) &&
	      DRIVER_CALL(cuMemcpyDtoDAsync, box,
			  state->arena_address + arena_byte_offset,
			  (size_t)byte_count, state->stream) &&
	      DRIVER_CALL(cuEventRecord, filled, state->stream) &&
	      DRIVER_CALL(cuStreamWaitEvent, state->side_stream, filled, 0) &&
	      DRIVER_CALL(cuMemcpyDtoHAsync, page_locked_destination, box,
			  (size_t)byte_count, state->side_stream) &&
	      DRIVER_CALL(cuEventRecord, drained, state->side_stream))) {
		state->first_failed_ticket = state->last_ticket_finished + 1;
		status = STATUS_DEVICE_ERROR;
	}
	if (status == STATUS_OK) {
		COUNTER_ADD(backend_cuda_download_bytes, byte_count);
	}
	cuda_card_leave(card);
	return status;
}

MUST_CHECK static result_status
side_upload_begin(struct device_card *card, uint64_t arena_byte_offset,
		  uint32_t region, uint64_t mailbox_byte_offset,
		  const void *page_locked_source, uint64_t byte_count,
		  uint64_t *ticket_out)
{
	return region >= BACKEND_SIDE_REGIONS ?
		       STATUS_INVALID_ARGUMENT :
		       copy_begin(card, arena_byte_offset, page_locked_source,
				  NULL, byte_count, ticket_out, region,
				  mailbox_byte_offset);
}

MUST_CHECK static result_status upload_wait(struct device_card *card,
					    uint64_t ticket,
					    uint64_t wait_limit_nanoseconds)
{
	struct counted_wait wait =
		counted_wait_begun(cuda_monotonic_nanoseconds());
	result_status status = STATUS_OK;
	bool reclaim = false;
	do {
		struct open_card_state *const state =
			cuda_card_enter(card, true, &status);
		if (state == NULL) {
			return status;
		}
		status = state->first_failed_ticket != 0 &&
					 ticket >= state->first_failed_ticket ?
				 STATUS_DEVICE_ERROR :
			 ticket == 0 || ticket > state->last_ticket_issued ?
				 STATUS_INVALID_ARGUMENT :
			 ticket <= state->last_ticket_finished ?
				 STATUS_OK :
				 cuda_event_poll(
					 state,
					 state->events[ticket % UPLOAD_RING]);
		if (status == STATUS_OK &&
		    ticket > state->last_ticket_finished) {
			state->last_ticket_finished =
				ticket; /* the stream is a queue: every earlier one has finished too */
		}
		if (status == STATUS_OK) {
			reclaim = staging_readers_retire(
				(uint32_t)(card - cards), ticket, false);
		}
		cuda_card_leave(card);
	} while (status == STATUS_TIMED_OUT &&
		 cuda_sleep_before_next_poll(&wait, wait_limit_nanoseconds));
	if (status == STATUS_OK && reclaim) {
		staging_reclaim();
	}
	return status;
}

/* backend_seam.h's queue_open. */
MUST_CHECK static result_status queue_open(struct device_card *card,
					   enum backend_queue queue,
					   struct device_card **queue_out)
{
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL) {
		return status;
	}
	struct device_card *const opened =
		state->is_queue || (uint32_t)queue >= BACKEND_QUEUES ?
			NULL :
			&cards[QUEUE_INDEX(queue, card - cards)];
	if (opened == NULL || queue_out == NULL || opened->state.is_open) {
		cuda_card_leave(card);
		return STATUS_INVALID_ARGUMENT;
	}
	opened->context = card->context;
	opened->architecture = card->architecture;
	opened->description = card->description;
	opened->launch_limits = card->launch_limits;
	opened->digest_most_blocks = card->digest_most_blocks;
	/* modules of its own, loaded as its programs name their kernels: a module's globals (the FITQ operands' spread
	 * barrier, the glue's tickets) serve one call at a time, so two queues never share them */
	struct open_card_state *const own = &opened->state;
	*own = (struct open_card_state){
		.arena_address = state->arena_address,
		.arena_byte_count = state->arena_byte_count,
		.digest_function = state->digest_function,
		.is_queue = true
	};
	int least = 0, greatest = 0;
	bool is_obtained =
		DRIVER_CALL(cuMemAlloc, &own->sum_address, sizeof(uint64_t)) &&
		DRIVER_CALL(cuCtxGetStreamPriorityRange, &least, &greatest) &&
		DRIVER_CALL(cuStreamCreateWithPriority, &own->stream,
			    CU_STREAM_NON_BLOCKING,
			    queue == BACKEND_QUEUE_LANE ?
				    greatest :
				    least + (greatest - least) /
						    PRIORITY_HALVES);
	for (uint32_t event_index = 0;
	     is_obtained && event_index < CARD_EVENT_COUNT; event_index++) {
		is_obtained = DRIVER_CALL(cuEventCreate,
					  &own->events[event_index],
					  CU_EVENT_DISABLE_TIMING);
	}
#if TIMING_HOOKS_ENABLED
	for (uint32_t event_index = 0;
	     is_obtained && event_index < MEASURE_EVENT_COUNT; event_index++) {
		is_obtained = DRIVER_CALL(cuEventCreate,
					  &own->measurement_events[event_index],
					  CU_EVENT_DEFAULT);
	}
#endif
	own->is_open = is_obtained;
	if (is_obtained) {
		*queue_out = opened;
	} else {
		card_release(own);
	}
	cuda_card_leave(card);
	return is_obtained ? STATUS_OK : STATUS_DEVICE_ERROR;
}

/* Whether everything queued on an open card has ended, also on one that failed: asks each of its streams. */
MUST_CHECK static result_status
streams_poll(const struct open_card_state *state)
{
	const CUstream streams[] = { state->stream, state->side_stream,
				     state->side_up_stream };
	result_status status = STATUS_OK;
	for (size_t index = 0; index < sizeof(streams) / sizeof(streams[0]) &&
			       status == STATUS_OK;
	     index++) {
		if (streams[index] == NULL)
			continue;
		cuda_call_begins("cuStreamQuery", NULL);
		const CUresult result =
			FAULT_POINT(backend_cuda_cuStreamQuery) ?
				CUDA_ERROR_UNKNOWN :
				cuStreamQuery(streams[index]);
		status = result == CUDA_ERROR_NOT_READY ? STATUS_TIMED_OUT :
			 cuda_driver_succeeded("cuStreamQuery", result) ?
							  STATUS_OK :
							  STATUS_DEVICE_ERROR;
	}
	return status;
}

/* Whether a further queue of the card at index is open (queue_open); a queue has none. */
static bool has_open_queue(uint32_t index)
{
	bool is_open = false;
	for (uint32_t queue = 0;
	     index < NO_CARD_INDEX && queue < BACKEND_QUEUES; queue++) {
		result_status status = STATUS_OK;
		struct device_card *const own =
			&cards[QUEUE_INDEX(queue, index)];
		if (cuda_card_enter(own, true, &status) != NULL)
			cuda_card_leave(own);
		is_open = is_open || status != STATUS_INVALID_ARGUMENT;
	}
	return is_open;
}

/* An open card begins no new work. */
static void card_failed(struct device_card *card)
{
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL)
		return; /* closed, or failed by the call itself */
	state->first_failed_ticket = state->last_ticket_finished + 1;
	cuda_card_leave(card);
}

static bool card_close(struct device_card *card,
		       uint64_t wait_limit_nanoseconds)
{
	struct counted_wait wait =
		counted_wait_begun(cuda_monotonic_nanoseconds());
	const uintptr_t place = ((uintptr_t)card - (uintptr_t)cards) /
				sizeof(cards[0]); /* wraps below them */
	const uint32_t index = place < RECORD_COUNT ? (uint32_t)place :
						      NO_CARD_INDEX;
	const bool is_queue = index > NO_CARD_INDEX;
	const bool has_queue = has_open_queue(index);
	result_status status = STATUS_INVALID_ARGUMENT;
	if (card == NULL)
		return true;
	do {
		struct open_card_state *const state =
			cuda_card_enter(card, true, &status);
		if (state == NULL)
			break;
		status = has_queue ? STATUS_BUSY_VALUE : streams_poll(state);
		if (status == STATUS_OK) {
			(void)staging_readers_retire(index, 0, true);
			card_release(state);
		}
		cuda_card_leave(card);
	} while (status == STATUS_TIMED_OUT &&
		 cuda_sleep_before_next_poll(&wait, wait_limit_nanoseconds));
	if (status == STATUS_OK) {
		staging_reclaim();
		return true;
	}
	if (status == STATUS_INVALID_ARGUMENT || index == NO_CARD_INDEX) {
		LOG_ERROR("card_close: not an open card of this backend");
		return false;
	}
	card_failed(card);
	if (is_queue) /* its card's arena is still in use */
		card_failed(&cards[(index - QUEUE_INDEX(0u, 0u)) %
				   BACKEND_MAXIMUM_CARDS]);
	/* written in every build, as a failed driver call is */
	(void)fprintf(
		stderr,
		"cuda: %scard %s %s (limit %" PRIu64
		" ms): it stays open, with its memory, until the process ends\n",
		is_queue ? "a queue of " : "", card->description.bus_address,
		has_queue ? "has a queue that stays open" :
		status == STATUS_TIMED_OUT ?
			    "has not ended its queued work" :
			    "does not say that its work has ended",
		(uint64_t)(wait_limit_nanoseconds /
			   NANOSECONDS_PER_MILLISECOND));
	return false;
}

/* The call that launched the kernel owns it while it waits for it: until it has read the sum, failed, or given up at
 * its limit. The next call then lets that kernel finish before it launches its own. */
MUST_CHECK static result_status digest(struct device_card *card,
				       uint64_t arena_byte_offset,
				       uint64_t byte_count,
				       uint64_t wait_limit_nanoseconds,
				       uint64_t *digest_out)
{
	struct counted_wait wait =
		counted_wait_begun(cuda_monotonic_nanoseconds());
	unsigned long long word_count = byte_count / PACK_DIGEST_WORD_BYTES;
	const uint64_t blocks_needed =
		(word_count + (DIGEST_THREADS_PER_BLOCK - 1)) /
		DIGEST_THREADS_PER_BLOCK;
	bool owns_the_kernel = false;
	result_status status = STATUS_OK;
	result_status give_up_status = STATUS_OK;
	uint64_t sum = 0;
	do {
		struct open_card_state *const state =
			cuda_card_enter(card, true, &status);
		if (state == NULL) {
			return status;
		}
		CUdeviceptr words_address =
			state->arena_address + arena_byte_offset;
		const CUevent event = state->events[DIGEST_EVENT];
		status =
			digest_out == NULL ||
					arena_byte_offset %
							PACK_DIGEST_WORD_BYTES !=
						0 ||
					byte_count % PACK_DIGEST_WORD_BYTES !=
						0 ||
					arena_byte_offset >
						state->arena_byte_count ||
					byte_count > state->arena_byte_count -
							     arena_byte_offset ?
				STATUS_INVALID_ARGUMENT :
			state->first_failed_ticket != 0 ?
				STATUS_DEVICE_ERROR :
			byte_count == 0 || owns_the_kernel ?
				STATUS_OK :
			wait_limit_nanoseconds == 0 ?
				STATUS_TIMED_OUT /* who only asks begins no kernel */
			:
			state->digest_has_a_waiter ?
				STATUS_TIMED_OUT /* the turn of another call */
			:
			state->digest_kernel_is_in_flight ?
				cuda_event_poll(state,
						event) /* its caller gave up */
				:
				STATUS_OK;
		if (status == STATUS_OK && byte_count != 0) {
			if (!owns_the_kernel) {
				/* Zeroing and the kernel queue behind earlier
				 * uploads in this stream. */
				void *kernel_parameters[] = {
					&words_address, &word_count,
					&state->sum_address
				};
				const unsigned int block_count =
					blocks_needed < card->digest_most_blocks ?
						(unsigned int)blocks_needed :
						card->digest_most_blocks;
				owns_the_kernel =
					DRIVER_CALL(cuMemsetD32Async,
						    state->sum_address, 0,
						    sizeof(sum) /
							    sizeof(uint32_t),
						    state->stream) &&
					DRIVER_CALL(cuLaunchKernel,
						    state->digest_function,
						    block_count, 1, 1,
						    DIGEST_THREADS_PER_BLOCK, 1,
						    1, 0, state->stream,
						    kernel_parameters, NULL) &&
					DRIVER_CALL(cuEventRecord, event,
						    state->stream);
				status = owns_the_kernel ? STATUS_OK :
							   STATUS_DEVICE_ERROR;
				COUNTER_ADD(backend_cuda_digest_bytes,
					    byte_count);
			}
			if (status == STATUS_OK) {
				status = cuda_event_poll(state, event);
			}
			if (status == STATUS_OK &&
			    !DRIVER_CALL(cuMemcpyDtoH, &sum, state->sum_address,
					 sizeof(sum))) {
				status = STATUS_DEVICE_ERROR;
			}
			if (status == STATUS_DEVICE_ERROR) {
				state->first_failed_ticket =
					state->last_ticket_finished + 1;
			}
			state->digest_kernel_is_in_flight =
				owns_the_kernel && status == STATUS_TIMED_OUT;
			state->digest_has_a_waiter =
				state->digest_kernel_is_in_flight;
		}
		cuda_card_leave(card);
	} while (status == STATUS_TIMED_OUT &&
		 cuda_sleep_before_next_poll(&wait, wait_limit_nanoseconds));
	if (status == STATUS_TIMED_OUT && owns_the_kernel &&
	    cuda_card_enter(card, true, &give_up_status) != NULL) {
		card->state.digest_has_a_waiter =
			false; /* the kernel runs on: the next digest lets it finish first */
		cuda_card_leave(card);
	}
	if (status == STATUS_OK) {
		*digest_out = sum;
	}
	return status;
}

/* Fails the open card behind a driver error of a mark (the top: the first driver error fails the card). */
MUST_CHECK static result_status mark_status(struct open_card_state *state,
					    bool succeeded)
{
	if (!succeeded && state->first_failed_ticket == 0) {
		state->first_failed_ticket = state->last_ticket_finished + 1;
	}
	return succeeded ? STATUS_OK : STATUS_DEVICE_ERROR;
}

/* backend_seam.h's marks: mark m is the card's event MARK_EVENT_FIRST + m, recorded on its stream. */
MUST_CHECK static result_status mark_record(struct device_card *card,
					    uint32_t mark)
{
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL) {
		return status;
	}
	status =
		mark >= BACKEND_MAXIMUM_MARKS ?
			STATUS_INVALID_ARGUMENT :
		state->first_failed_ticket != 0 ?
			STATUS_DEVICE_ERROR :
		state->side_stream != NULL ?
			mark_status(/* both streams: the copy stream behind the card's */
				    state,
				    DRIVER_CALL(
					    cuEventRecord,
					    state->side_events[SIDE_JOIN_EVENT],
					    state->stream) &&
					    DRIVER_CALL(
						    cuStreamWaitEvent,
						    state->side_stream,
						    state->side_events
							    [SIDE_JOIN_EVENT],
						    0) &&
					    DRIVER_CALL(
						    cuEventRecord,
						    state->events
							    [MARK_EVENT_FIRST +
							     mark],
						    state->side_stream)) :
			mark_status(
				state,
				DRIVER_CALL(
					cuEventRecord,
					state->events[MARK_EVENT_FIRST + mark],
					state->stream));
	cuda_card_leave(card);
	return status;
}

/* The owner's event is read under its mutex, then the card's stream waits for it under the card's: never both held
 * (the driver lets a stream wait for another context's event). */
MUST_CHECK static result_status
mark_follow(struct device_card *card, struct device_card *owner, uint32_t mark)
{
	result_status status = STATUS_OK;
	const struct open_card_state *const owned =
		cuda_card_enter(owner, true, &status);
	if (owned == NULL) {
		return status;
	}
	const CUevent event = mark < BACKEND_MAXIMUM_MARKS ?
				      owned->events[MARK_EVENT_FIRST + mark] :
				      NULL;
	cuda_card_leave(owner);
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL) {
		return status;
	}
	status = event == NULL ?
			 STATUS_INVALID_ARGUMENT :
		 state->first_failed_ticket != 0 ?
			 STATUS_DEVICE_ERROR :
			 mark_status(state,
				     DRIVER_CALL(cuStreamWaitEvent,
						 state->stream, event, 0) &&
					     (state->side_up_stream == NULL ||
					      DRIVER_CALL(cuStreamWaitEvent,
							  state->side_up_stream,
							  event, 0)));
	cuda_card_leave(card);
	return status;
}

/* backend_seam.h's mark_passed: the mark's event polled (cuda_event_poll: TIMED_OUT while the stream has not passed
 * it). */
MUST_CHECK static result_status mark_passed(struct device_card *card,
					    uint32_t mark, bool *passed_out)
{
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL) {
		return status;
	}
	status = mark >= BACKEND_MAXIMUM_MARKS || passed_out == NULL ?
			 STATUS_INVALID_ARGUMENT :
		 state->first_failed_ticket != 0 ?
			 STATUS_DEVICE_ERROR :
			 cuda_event_poll(
				 state, state->events[MARK_EVENT_FIRST + mark]);
	if (passed_out != NULL) {
		*passed_out = status == STATUS_OK;
	}
	status = status == STATUS_TIMED_OUT ? STATUS_OK : status;
	cuda_card_leave(card);
	return status;
}

/* An elastic arena reached by accessor's card too: its backing now, and (access) every run backed later. */
MUST_CHECK static result_status
backing_connect(struct open_card_state *state,
		const struct device_card *accessor)
{
	struct arena_backing *const backing = state->backing;
	CUdevice device = 0;
	int available = 0;
	if (!DRIVER_CALL(cuDeviceGetByPCIBusId, &device,
			 accessor->description.bus_address) ||
	    !DRIVER_CALL(cuDeviceCanAccessPeer, &available, device,
			 backing->access[0].location.id))
		return mark_status(state, false);
	if (available == 0)
		return STATUS_UNSUPPORTED;
	for (uint32_t index = 0; index < backing->access_count; index++)
		if (backing->access[index].location.id == device)
			return STATUS_OK;
	if (backing->access_count == BACKEND_MAXIMUM_CARDS)
		return STATUS_UNSUPPORTED;
	const CUmemAccessDesc access = { { .type = CU_MEM_LOCATION_TYPE_DEVICE,
					   .id = device },
					 CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
	bool is_reached = true;
	for (uint32_t index = 0; is_reached && index < backing->run_count;
	     index++) {
		const struct backing_run *const run = &backing->runs[index];
		is_reached =
			run->count == 0 ||
			DRIVER_CALL(
				cuMemSetAccess,
				state->arena_address +
					run->first * backing->granule_bytes,
				(size_t)(run->count * backing->granule_bytes),
				&access, 1);
	}
	backing->access[backing->access_count] = access;
	backing->access_count += is_reached ? 1u : 0u;
	return mark_status(state, is_reached);
}

/* Whether word names a whole aligned address word of the card's arena (backend_seam.h's address words). */
static bool address_word_fits(const struct open_card_state *state,
			      uint64_t word)
{
	return word % BACKEND_ADDRESS_WORD_BYTES == 0 &&
	       word <= state->arena_byte_count &&
	       BACKEND_ADDRESS_WORD_BYTES <= state->arena_byte_count - word;
}

/* Queues address into the card's address word, for every launch queued after. */
MUST_CHECK static result_status
address_word_write(struct open_card_state *state, uint64_t word,
		   CUdeviceptr address)
{
	return mark_status(
		state,
		DRIVER_CALL(cuMemsetD32Async, state->arena_address + word,
			    (unsigned int)address, 1, state->stream) &&
			DRIVER_CALL(
				cuMemsetD32Async,
				state->arena_address + word + sizeof(uint32_t),
				(unsigned int)(address >> ADDRESS_HALF_BITS), 1,
				state->stream));
}

/* Past capacity a word remains available to kernels alone. Reattaching
 * an existing word replaces its bounds and memory type together. */
static void copy_word_keep(struct open_card_state *state, uint64_t word,
			   CUdeviceptr address, uint64_t byte_count, bool host)
{
	uint32_t entry = 0;
	while (entry < state->peer_word_count &&
	       state->peer_words[entry].word != word)
		entry++;
	if (entry == PEER_WORD_CAPACITY)
		return;
	state->peer_words[entry] =
		(struct peer_word){ word, address, byte_count, host };
	if (entry == state->peer_word_count)
		state->peer_word_count++;
}

/* The exchange block's address in this card's context, from the byte exchange names on. */
MUST_CHECK static result_status
exchange_attach(struct device_card *card, const void *exchange, uint64_t word)
{
	if (exchange == NULL || pthread_mutex_lock(&staging_mutex) != 0)
		return STATUS_INVALID_ARGUMENT;
	void *const block = exchange_block;
	const uint32_t index = staging_block_holding(exchange, 1);
	const bool is_inside = block != NULL && index < staging_block_count &&
			       staging_blocks[index].address == block;
	const uint64_t remaining =
		is_inside ? staging_blocks[index].byte_count -
				    ((uintptr_t)exchange - (uintptr_t)block) :
			    0;
	(void)pthread_mutex_unlock(&staging_mutex);
	if (!is_inside)
		return STATUS_INVALID_ARGUMENT;
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL)
		return status;
	CUdeviceptr address = 0;
	if (!address_word_fits(state, word))
		status = STATUS_INVALID_ARGUMENT;
	else if (state->first_failed_ticket != 0)
		status = STATUS_DEVICE_ERROR;
	else if (!DRIVER_CALL(cuMemHostGetDevicePointer, &address, block, 0))
		status = mark_status(state, false);
	else
		status = address_word_write(
			state, word,
			address + ((uintptr_t)exchange - (uintptr_t)block));
	if (status == STATUS_OK)
		copy_word_keep(state, word, (CUdeviceptr)(uintptr_t)exchange,
			       remaining, true);
	cuda_card_leave(card);
	return status;
}

/* Load-time opt-in. Group drain before close/rewrite is the caller's contract; never hold two card locks. */
MUST_CHECK static result_status peer_connect(struct device_card *accessor,
					     struct device_card *owner,
					     uint64_t owner_offset,
					     uint64_t word)
{
	result_status status = STATUS_OK;
	struct open_card_state *state = cuda_card_enter(owner, true, &status);
	if (state == NULL)
		return status;
	if (state->backing != NULL && accessor != owner &&
	    state->first_failed_ticket == 0)
		status = backing_connect(state, accessor);
	if (status != STATUS_OK) {
		cuda_card_leave(owner);
		return status;
	}
	const CUdeviceptr owner_address = state->arena_address;
	const uint64_t owner_bytes = state->arena_byte_count;
	const bool owner_failed = state->first_failed_ticket != 0;
	cuda_card_leave(owner);
	if (owner_offset >= owner_bytes ||
	    owner_address > UINT64_MAX - owner_offset)
		return STATUS_INVALID_ARGUMENT;
	if (owner_failed)
		return STATUS_DEVICE_ERROR;
	state = cuda_card_enter(accessor, true, &status);
	if (state == NULL)
		return status;
	if (!address_word_fits(state, word)) {
		status = STATUS_INVALID_ARGUMENT;
	} else if (state->first_failed_ticket != 0) {
		status = STATUS_DEVICE_ERROR;
	} else if (accessor != owner) {
		CUdevice accessor_device = 0, owner_device = 0;
		int available = 0;
		const bool described =
			DRIVER_CALL(cuCtxGetDevice, &accessor_device) &&
			DRIVER_CALL(cuDeviceGetByPCIBusId, &owner_device,
				    owner->description.bus_address) &&
			DRIVER_CALL(cuDeviceCanAccessPeer, &available,
				    accessor_device, owner_device);
		if (!described) {
			status = mark_status(state, false);
		} else if (available == 0) {
			status = STATUS_UNSUPPORTED;
		} else {
			cuda_call_begins("cuCtxEnablePeerAccess", NULL);
			const CUresult connected =
				FAULT_POINT(
					backend_cuda_cuCtxEnablePeerAccess) ?
					CUDA_ERROR_UNKNOWN :
					cuCtxEnablePeerAccess(owner->context,
							      0);
			if (connected == CUDA_SUCCESS ||
			    connected ==
				    CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
				status = STATUS_OK;
			} else if (connected ==
					   CUDA_ERROR_PEER_ACCESS_UNSUPPORTED ||
				   connected == CUDA_ERROR_TOO_MANY_PEERS ||
				   connected == CUDA_ERROR_NOT_SUPPORTED) {
				status = STATUS_UNSUPPORTED;
			} else {
				status = mark_status(
					state, cuda_driver_succeeded(
						       "cuCtxEnablePeerAccess",
						       connected));
			}
		}
	}
	if (status == STATUS_OK)
		status = address_word_write(state, word,
					    owner_address + owner_offset);
	if (status == STATUS_OK)
		copy_word_keep(state, word, owner_address + owner_offset,
			       owner_bytes - owner_offset, false);
	cuda_card_leave(accessor);
	return status;
}

#if TIMING_HOOKS_ENABLED
MUST_CHECK static result_status
timer_cuda_measure_record(struct device_card *card, bool is_begin)
{
	result_status status = STATUS_OK;
	struct open_card_state *const state =
		cuda_card_enter(card, true, &status);
	if (state == NULL)
		return status;
	if (state->first_failed_ticket != 0) {
		status = STATUS_DEVICE_ERROR;
	} else if ((is_begin &&
		    state->measurement_phase != CUDA_MEASURE_IDLE) ||
		   (!is_begin &&
		    state->measurement_phase != CUDA_MEASURE_BEGUN)) {
		status = is_begin ? STATUS_BUSY_VALUE : STATUS_INVALID_ARGUMENT;
	} else {
		status = mark_status(
			state,
			DRIVER_CALL(cuEventRecord,
				    state->measurement_events
					    [is_begin ? MEASURE_BEGIN_EVENT :
							MEASURE_END_EVENT],
				    state->stream));
		if (status == STATUS_OK)
			state->measurement_phase = is_begin ?
							   CUDA_MEASURE_BEGUN :
							   CUDA_MEASURE_ENDED;
	}
	cuda_card_leave(card);
	return status;
}

MUST_CHECK static result_status
timer_cuda_measure_begin(struct device_card *card)
{
	return timer_cuda_measure_record(card, true);
}

MUST_CHECK static result_status timer_cuda_measure_end(struct device_card *card)
{
	return timer_cuda_measure_record(card, false);
}

MUST_CHECK static result_status
timer_cuda_measure_elapsed_us(struct device_card *card,
			      uint64_t wait_limit_nanoseconds,
			      double *microseconds_out)
{
	if (microseconds_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	struct counted_wait wait =
		counted_wait_begun(cuda_monotonic_nanoseconds());
	result_status status = STATUS_OK;
	do {
		struct open_card_state *const state =
			cuda_card_enter(card, true, &status);
		if (state == NULL)
			return status;
		status = state->first_failed_ticket != 0 ?
				 STATUS_DEVICE_ERROR :
			 state->measurement_phase != CUDA_MEASURE_ENDED ?
				 STATUS_INVALID_ARGUMENT :
				 cuda_event_poll(state,
						 state->measurement_events
							 [MEASURE_END_EVENT]);
		if (status == STATUS_OK) {
			float milliseconds = 0;
			status = mark_status(
				state,
				DRIVER_CALL(cuEventElapsedTime, &milliseconds,
					    state->measurement_events
						    [MEASURE_BEGIN_EVENT],
					    state->measurement_events
						    [MEASURE_END_EVENT]));
			if (status == STATUS_OK &&
			    (!isfinite(milliseconds) || milliseconds < 0))
				status = mark_status(state, false);
			if (status == STATUS_OK) {
				*microseconds_out =
					(double)milliseconds *
					MICROSECONDS_PER_MILLISECOND;
				state->measurement_phase = CUDA_MEASURE_IDLE;
			}
		}
		cuda_card_leave(card);
	} while (status == STATUS_TIMED_OUT &&
		 cuda_sleep_before_next_poll(&wait, wait_limit_nanoseconds));
	return status;
}
#endif

/* The two formats this build's kernels decode, on a card of either arithmetic class. Needs no open card. */
static bool format_supported(uint32_t card_index,
			     enum weight_format_code format)
{
	const bool is_decoded = format == WEIGHT_FORMAT_E2M1_SCALED ||
				format == WEIGHT_FORMAT_E4M3_SCALED;
	return is_decoded && backend_start() == STATUS_OK &&
	       card_index < backend_card_count &&
	       cards[card_index].description.arithmetic_class != 0;
}

/* backend_seam.h's: the card opened elastic, then each gap between the growing extents held, from the granule of its
 * first byte to the granule of its last. A refusal closes the card again; one that then stays open is the caller's. */
MUST_CHECK static result_status
card_open_elastic(uint32_t card_index, uint64_t arena_byte_count,
		  const uint64_t (*growing)[BACKEND_EXTENT_WORDS],
		  uint32_t growing_count, uint64_t *granule_bytes_out,
		  struct device_card **card_out)
{
	if (granule_bytes_out == NULL || card_out == NULL ||
	    (growing == NULL && growing_count != 0))
		return STATUS_INVALID_ARGUMENT;
	uint64_t (*const extents)[BACKEND_EXTENT_WORDS] =
		calloc((size_t)growing_count + 1u, sizeof(*extents));
	if (extents == NULL)
		return STATUS_OUT_OF_MEMORY;
	for (uint32_t index = 0; index < growing_count; index++) {
		uint32_t place = index;
		for (; place > 0 && extents[place - 1u][0] > growing[index][0];
		     place--) {
			extents[place][0] = extents[place - 1u][0];
			extents[place][1] = extents[place - 1u][1];
		}
		extents[place][0] = growing[index][0];
		extents[place][1] = growing[index][1];
	}
	uint64_t granule = 0;
	struct device_card *opened = NULL;
	result_status status =
		card_open_with(card_index, arena_byte_count, &granule, &opened);
	uint64_t from = 0;
	for (uint32_t index = 0; status == STATUS_OK && index <= growing_count;
	     index++) {
		const uint64_t to = index < growing_count &&
						    extents[index][0] <
							    arena_byte_count ?
					    extents[index][0] :
					    arena_byte_count;
		if (to > from)
			status = arena_hold(opened, from / granule,
					    (to - 1u) / granule -
						    from / granule + 1u);
		from = index < growing_count && extents[index][1] > from ?
			       extents[index][1] :
			       from;
	}
	free(extents);
	if (status == STATUS_OK) {
		*granule_bytes_out = granule;
		*card_out = opened;
	} else if (opened != NULL &&
		   !card_close(opened, CARD_OPEN_CLOSE_NANOSECONDS)) {
		*card_out = opened;
	}
	return status;
}

/* The names of the cards and their queues for the watch's last words, then its start: call_watch.h. */
MUST_CHECK static result_status calls_watch(uint32_t limit_seconds,
					    int exit_status)
{
	const result_status status = backend_start();
	if (status != STATUS_OK)
		return status;
	/* named once: a second start finds the watch's thread reading the names */
	for (uint32_t index = 0;
	     index < RECORD_COUNT && card_calls[index].owner[0] == '\0';
	     index++) {
		const uint32_t card = index < NO_CARD_INDEX ?
					      index :
					      (index - NO_CARD_INDEX - 1u) %
						      BACKEND_MAXIMUM_CARDS;
		(void)snprintf(card_calls[index].owner,
			       sizeof(card_calls[index].owner),
			       "cuda: %scard %" PRIu32 " (%s)",
			       index > NO_CARD_INDEX ? "a queue of " : "", card,
			       cards[card].description.bus_address);
	}
	return call_watch_start(card_calls, RECORD_COUNT, limit_seconds,
				exit_status);
}

static void work_note(struct device_card *card, const char *work, uint32_t rows)
{
	const uintptr_t place = ((uintptr_t)card - (uintptr_t)cards) /
				sizeof(cards[0]); /* wraps below them */
	if (place < RECORD_COUNT)
		call_work_note(&card_calls[place], work, rows);
}

const struct backend_operations backend_cuda_value = {
	.name = "cuda",
	.card_count = card_count,
	.card_describe = card_describe,
	.card_idle = card_idle,
	.kernel_stack_release = kernel_stack_release,
	.card_open = card_open,
	.card_close = card_close,
	.queue_open = queue_open,
	.staging_allocate = staging_allocate,
	.staging_free = staging_free,
	.staging_retire = staging_free,
	.upload_begin = upload_begin,
	.upload_wait = upload_wait,
	.digest = digest,
	.download_begin = download_begin,
	.kernel_prepare = cuda_kernel_prepare,
	.kernel_resident_blocks = cuda_kernel_resident_blocks,
	.launch_run = cuda_launch_run,
	.launch_wait = cuda_launch_wait,
	.format_supported = format_supported,
	.graph_capture = cuda_graph_capture,
	.graph_run = cuda_graph_run,
	.mark_record = mark_record,
	.mark_follow = mark_follow,
	.mark_passed = mark_passed,
	.side_open = side_open,
	.side_download_begin = side_download_begin,
	.side_upload_begin = side_upload_begin,
	.exchange_allocate = exchange_allocate,
	.exchange_free = exchange_free,
	.exchange_attach = exchange_attach,
	.peer_connect = peer_connect,
	.card_open_elastic = card_open_elastic,
	.arena_hold = arena_hold,
	.arena_drop = arena_drop,
	.calls_watch = calls_watch,
	.calls_watch_last = call_watch_last,
	.work_note = work_note,
#if TIMING_HOOKS_ENABLED
	.measure_begin = timer_cuda_measure_begin,
	.measure_end = timer_cuda_measure_end,
	.measure_elapsed_us = timer_cuda_measure_elapsed_us,
#endif
};
