/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * vmm_pool_probe: whether a card can hold session state in a pool of driver virtual memory (VMM) granules mapped on
 * demand, and at what cost: the measurements an elastic session pool's design rests on (v0.0.13 serving A4).
 *
 * Every visible card in turn, each in its own primary context; no peer access is ever asked for or granted:
 *   - the VMM attribute and the allocation granularity (minimum and recommended) of pinned card memory;
 *   - create + map + set-access of one granule, each timed on the host (median, p99, max over --granules), and the
 *     unmap + release of each;
 *   - the streaming read rate of a kernel over the VMM range against the same bytes from cudaMalloc (best of 5, both
 *     checksummed against the host's);
 *   - a graph captured over a reserved range with only its first granule mapped; the rest is mapped after the capture,
 *     the graph replayed and every granule's word checked; then one granule is unmapped, released, re-created and
 *     mapped at the same address, and a second replay must land there too.
 *
 *   vmm_pool_probe [--granules N] [--corrupt]
 *
 * --corrupt flips one word of the VMM range before the read, so the checksum check must fail (the proof that it can).
 * Exit status 0 only when every card supports VMM, every checksum matches and both replays land. Measurement tool:
 * not part of the engine.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BYTES_PER_MIB (1024ull * 1024ull)
#define BYTES_PER_GB 1.0e9
#define NANOSECONDS_PER_MILLISECOND 1.0e6
#define MILLISECONDS_PER_SECOND 1000.0
#define DEFAULT_GRANULES \
	2048u /* 4 GiB of 2 MiB granules: the timed maps, also the read range */
#define MOST_GRANULES 16384u
#define WORDS_PER_LOAD 4u
#define BYTES_PER_LOAD (WORDS_PER_LOAD * sizeof(uint32_t))
#define THREADS_PER_BLOCK 256
#define BLOCKS_PER_SM 4
#define READ_REPEATS 5
#define PATTERN_MULTIPLIER \
	2654435761u /* Knuth's multiplicative hash constant */
#define GRAPH_GRANULES 32u
#define REMAPPED_GRANULE 7u
#define PERCENTILE_99 0.99
#define MAX_CARDS 16
#define DECIMAL_BASE 10

static int driver_ok(CUresult result, const char *what)
{
	if (result == CUDA_SUCCESS)
		return 1;
	const char *name = "unknown";
	(void)cuGetErrorName(result, &name);
	fprintf(stderr, "%s failed: %s\n", what, name);
	return 0;
}

static int runtime_ok(cudaError_t result, const char *what)
{
	if (result == cudaSuccess)
		return 1;
	fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(result));
	return 0;
}

static double now_milliseconds(void)
{
	struct timespec now;
	(void)clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec * MILLISECONDS_PER_SECOND +
	       (double)now.tv_nsec / NANOSECONDS_PER_MILLISECOND;
}

static int ascending(const void *left, const void *right)
{
	const double a = *(const double *)left, b = *(const double *)right;
	return (a > b) - (a < b);
}

/* median / p99 / max of count timings (sorted in place) */
static void report_timings(const char *name, double *milliseconds,
			   uint32_t count)
{
	qsort(milliseconds, count, sizeof(*milliseconds), ascending);
	const uint32_t p99 = (uint32_t)((double)(count - 1u) * PERCENTILE_99);
	printf("  %-22s median %.4f ms  p99 %.4f ms  max %.4f ms  (%u granules)\n",
	       name, milliseconds[count / 2u], milliseconds[p99],
	       milliseconds[count - 1u], count);
}

__global__ void fill_pattern_kernel(uint32_t *words, uint64_t word_count)
{
	const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
	const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
	for (uint64_t word = first; word < word_count; word += stride)
		words[word] = (uint32_t)word * PATTERN_MULTIPLIER;
}

/* 16-byte loads spread evenly over the buffer, folded into one word per block */
__global__ void read_checksum_kernel(const uint4 *loads, uint64_t load_count,
				     uint32_t *block_checksums)
{
	const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
	const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
	uint32_t folded = 0;
	for (uint64_t load = first; load < load_count; load += stride) {
		const uint4 value = loads[load];
		folded ^= value.x ^ value.y ^ value.z ^ value.w;
	}
	__shared__ uint32_t block_fold[THREADS_PER_BLOCK];
	block_fold[threadIdx.x] = folded;
	__syncthreads();
	for (unsigned int half = THREADS_PER_BLOCK / 2; half > 0; half /= 2) {
		if (threadIdx.x < half)
			block_fold[threadIdx.x] ^=
				block_fold[threadIdx.x + half];
		__syncthreads();
	}
	if (threadIdx.x == 0)
		block_checksums[blockIdx.x] = block_fold[0];
}

/* one thread per granule: its first word = granule * PATTERN_MULTIPLIER + the generation held in granule 0's last
 * word (so a replay's value comes from memory the graph reads, not from its captured arguments) */
__global__ void granule_mark_kernel(uint32_t *range, uint64_t words_per_granule,
				    uint32_t granule_count)
{
	const uint32_t granule = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t generation = range[words_per_granule - 1u];
	if (granule < granule_count)
		range[(uint64_t)granule * words_per_granule] =
			granule * PATTERN_MULTIPLIER + generation;
}

static uint32_t host_pattern_checksum(uint64_t word_count)
{
	uint32_t folded = 0;
	for (uint64_t word = 0; word < word_count; word++)
		folded ^= (uint32_t)word * PATTERN_MULTIPLIER;
	return folded;
}

struct vmm_card {
	CUdevice device;
	CUmemAllocationProp properties;
	CUmemAccessDesc access;
	size_t granularity;
};

/* create + map + set-access of one granule at address; times each step when the timing pointers are given */
static int granule_map(const struct vmm_card *card, CUdeviceptr address,
		       CUmemGenericAllocationHandle *handle_out,
		       double *create_ms, double *map_ms, double *access_ms)
{
	double started = now_milliseconds();
	if (!driver_ok(cuMemCreate(handle_out, card->granularity,
				   &card->properties, 0),
		       "cuMemCreate"))
		return 0;
	double done = now_milliseconds();
	if (create_ms != NULL)
		*create_ms = done - started;
	started = done;
	if (!driver_ok(cuMemMap(address, card->granularity, 0, *handle_out, 0),
		       "cuMemMap"))
		return 0;
	done = now_milliseconds();
	if (map_ms != NULL)
		*map_ms = done - started;
	started = done;
	if (!driver_ok(cuMemSetAccess(address, card->granularity, &card->access,
				      1),
		       "cuMemSetAccess"))
		return 0;
	if (access_ms != NULL)
		*access_ms = now_milliseconds() - started;
	return 1;
}

static int granule_unmap(const struct vmm_card *card, CUdeviceptr address,
			 CUmemGenericAllocationHandle handle)
{
	return driver_ok(cuMemUnmap(address, card->granularity),
			 "cuMemUnmap") &&
	       driver_ok(cuMemRelease(handle), "cuMemRelease");
}

/* best-of-READ_REPEATS read rate (GB/s) over words, with the checksum checked; 0 on any failure or mismatch */
static double read_rate(const cudaDeviceProp *device_properties,
			uint32_t *words, uint64_t bytes, int corrupt)
{
	const uint64_t word_count = bytes / sizeof(uint32_t),
		       load_count = bytes / BYTES_PER_LOAD;
	const unsigned int block_count =
		(unsigned int)device_properties->multiProcessorCount *
		BLOCKS_PER_SM;
	uint32_t *block_checksums = NULL;
	uint32_t *host_checksums =
		(uint32_t *)malloc(block_count * sizeof(uint32_t));
	cudaEvent_t started = NULL, stopped = NULL;
	double best = 0.0;
	int ok = host_checksums != NULL &&
		 runtime_ok(cudaMalloc(&block_checksums,
				       block_count * sizeof(uint32_t)),
			    "cudaMalloc checksums") &&
		 runtime_ok(cudaEventCreate(&started), "event") &&
		 runtime_ok(cudaEventCreate(&stopped), "event");
	if (ok) {
		fill_pattern_kernel<<<block_count, THREADS_PER_BLOCK>>>(
			words, word_count);
		ok = runtime_ok(cudaGetLastError(), "fill");
	}
	if (ok && corrupt) {
		const uint32_t wrong = ~0u;
		ok = runtime_ok(cudaMemcpy(words + word_count / 2u, &wrong,
					   sizeof(wrong),
					   cudaMemcpyHostToDevice),
				"corrupt");
	}
	ok = ok && runtime_ok(cudaDeviceSynchronize(), "fill sync");
	uint32_t checksum = 0;
	for (int repeat = 0; ok && repeat < READ_REPEATS; repeat++) {
		float milliseconds = 0.0f;
		ok = runtime_ok(cudaEventRecord(started), "record");
		read_checksum_kernel<<<block_count, THREADS_PER_BLOCK>>>(
			(const uint4 *)words, load_count, block_checksums);
		ok = ok && runtime_ok(cudaGetLastError(), "read") &&
		     runtime_ok(cudaEventRecord(stopped), "record") &&
		     runtime_ok(cudaEventSynchronize(stopped), "read sync") &&
		     runtime_ok(cudaEventElapsedTime(&milliseconds, started,
						     stopped),
				"elapsed");
		const double rate =
			(double)bytes /
			((double)milliseconds / MILLISECONDS_PER_SECOND) /
			BYTES_PER_GB;
		best = rate > best ? rate : best;
	}
	ok = ok && runtime_ok(cudaMemcpy(host_checksums, block_checksums,
					 block_count * sizeof(uint32_t),
					 cudaMemcpyDeviceToHost),
			      "checksums");
	for (unsigned int block = 0; ok && block < block_count; block++)
		checksum ^= host_checksums[block];
	const int matches = ok && checksum == host_pattern_checksum(word_count);
	if (ok && !matches)
		printf("  read checksum MISMATCH (%08x)\n", checksum);
	if (started != NULL)
		(void)cudaEventDestroy(started);
	if (stopped != NULL)
		(void)cudaEventDestroy(stopped);
	if (block_checksums != NULL)
		(void)cudaFree(block_checksums);
	free(host_checksums);
	return matches ? best : 0.0;
}

/* the capture-then-map replay check: 1 when both replays land in every granule */
static int graph_replay_check(const struct vmm_card *card)
{
	const uint64_t range_bytes =
		(uint64_t)GRAPH_GRANULES * card->granularity;
	const uint64_t words_per_granule = card->granularity / sizeof(uint32_t);
	CUmemGenericAllocationHandle handles[GRAPH_GRANULES] = { 0 };
	uint32_t mapped = 0, generation = 1, landed = 0;
	CUdeviceptr range = 0;
	cudaStream_t stream = NULL;
	cudaGraph_t graph = NULL;
	cudaGraphExec_t executable = NULL;
	int ok = driver_ok(cuMemAddressReserve(&range, range_bytes,
					       card->granularity, 0, 0),
			   "reserve graph range") &&
		 granule_map(card, range, &handles[0], NULL, NULL, NULL);
	mapped = ok ? 1u : 0u;
	uint32_t *const words = (uint32_t *)(uintptr_t)range;
	ok = ok &&
	     runtime_ok(cudaStreamCreateWithFlags(&stream,
						  cudaStreamNonBlocking),
			"stream") &&
	     runtime_ok(cudaStreamBeginCapture(
				stream, cudaStreamCaptureModeThreadLocal),
			"begin capture");
	if (ok) {
		granule_mark_kernel<<<1, GRAPH_GRANULES, 0, stream>>>(
			words, words_per_granule, GRAPH_GRANULES);
		ok = runtime_ok(cudaGetLastError(), "capture launch");
		ok = runtime_ok(cudaStreamEndCapture(stream, &graph),
				"end capture") &&
		     ok &&
		     runtime_ok(cudaGraphInstantiate(&executable, graph, 0),
				"instantiate");
	}
	/* the rest of the range is mapped only now, after the capture */
	for (; ok && mapped < GRAPH_GRANULES; mapped++)
		ok = granule_map(
			card, range + (CUdeviceptr)mapped * card->granularity,
			&handles[mapped], NULL, NULL, NULL);
	for (int replay = 0; ok && replay < 2; replay++) {
		if (replay ==
		    1) { /* one granule re-created at the same address */
			const CUdeviceptr address =
				range + (CUdeviceptr)REMAPPED_GRANULE *
						card->granularity;
			ok = granule_unmap(card, address,
					   handles[REMAPPED_GRANULE]) &&
			     granule_map(card, address,
					 &handles[REMAPPED_GRANULE], NULL, NULL,
					 NULL);
			generation++;
		}
		ok = ok &&
		     runtime_ok(cudaMemcpy(words + words_per_granule - 1u,
					   &generation, sizeof(generation),
					   cudaMemcpyHostToDevice),
				"generation") &&
		     runtime_ok(cudaGraphLaunch(executable, stream),
				"replay") &&
		     runtime_ok(cudaStreamSynchronize(stream), "replay sync");
		uint32_t granules_ok = 0;
		for (uint32_t granule = 0; ok && granule < GRAPH_GRANULES;
		     granule++) {
			uint32_t word = 0;
			ok = runtime_ok(
				cudaMemcpy(&word,
					   words + (uint64_t)granule *
							   words_per_granule,
					   sizeof(word),
					   cudaMemcpyDeviceToHost),
				"read back");
			granules_ok +=
				ok && word == granule * PATTERN_MULTIPLIER +
								generation ?
					1u :
					0u;
		}
		printf("  graph replay %d (%s): %u of %u granules hold the replay's word\n",
		       replay + 1,
		       replay == 0 ? "granules 1-31 mapped after capture" :
				     "granule 7 re-created after replay 1",
		       granules_ok, GRAPH_GRANULES);
		landed += granules_ok == GRAPH_GRANULES ? 1u : 0u;
	}
	if (executable != NULL)
		(void)cudaGraphExecDestroy(executable);
	if (graph != NULL)
		(void)cudaGraphDestroy(graph);
	if (stream != NULL)
		(void)cudaStreamDestroy(stream);
	for (uint32_t granule = 0; granule < mapped; granule++)
		(void)granule_unmap(
			card, range + (CUdeviceptr)granule * card->granularity,
			handles[granule]);
	if (range != 0)
		(void)cuMemAddressFree(range, range_bytes);
	return ok && landed == 2u;
}

/* one card: 1 when every check passed */
static int probe_card(int ordinal, uint32_t granules, int corrupt)
{
	cudaDeviceProp device_properties;
	struct vmm_card card;
	memset(&card, 0, sizeof(card));
	int supported = 0;
	CUcontext context = NULL;
	if (!runtime_ok(cudaSetDevice(ordinal), "cudaSetDevice") ||
	    !runtime_ok(cudaFree(NULL), "context") ||
	    !runtime_ok(cudaGetDeviceProperties(&device_properties, ordinal),
			"properties") ||
	    !driver_ok(cuCtxGetCurrent(&context), "current context") ||
	    !driver_ok(cuDeviceGet(&card.device, ordinal), "cuDeviceGet") ||
	    !driver_ok(
		    cuDeviceGetAttribute(
			    &supported,
			    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
			    card.device),
		    "VMM attribute"))
		return 0;
	printf("card %d: %s (sm_%d%d, %d SMs, %.0f MiB): VMM supported %d\n",
	       ordinal, device_properties.name, device_properties.major,
	       device_properties.minor, device_properties.multiProcessorCount,
	       (double)device_properties.totalGlobalMem / (double)BYTES_PER_MIB,
	       supported);
	if (!supported)
		return 0;
	card.properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
	card.properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
	card.properties.location.id = card.device;
	card.access.location = card.properties.location;
	card.access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
	size_t recommended = 0;
	if (!driver_ok(cuMemGetAllocationGranularity(
			       &card.granularity, &card.properties,
			       CU_MEM_ALLOC_GRANULARITY_MINIMUM),
		       "granularity") ||
	    !driver_ok(cuMemGetAllocationGranularity(
			       &recommended, &card.properties,
			       CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
		       "granularity"))
		return 0;
	printf("  granularity: minimum %.1f MiB, recommended %.1f MiB\n",
	       (double)card.granularity / (double)BYTES_PER_MIB,
	       (double)recommended / (double)BYTES_PER_MIB);
	const uint64_t range_bytes = (uint64_t)granules * card.granularity;
	double *const timings =
		(double *)calloc(5u * (size_t)granules, sizeof(double));
	CUmemGenericAllocationHandle *const handles =
		(CUmemGenericAllocationHandle *)calloc(
			granules, sizeof(CUmemGenericAllocationHandle));
	CUdeviceptr range = 0;
	uint32_t mapped = 0;
	int ok = timings != NULL && handles != NULL &&
		 driver_ok(cuMemAddressReserve(&range, range_bytes,
					       card.granularity, 0, 0),
			   "reserve");
	double *const create_ms = timings, *const map_ms = timings + granules,
		      *const access_ms = map_ms + granules,
		      *const total_ms = access_ms + granules,
		      *const release_ms = total_ms + granules;
	const double map_started = now_milliseconds();
	for (; ok && mapped < granules; mapped++) {
		ok = granule_map(&card,
				 range + (CUdeviceptr)mapped * card.granularity,
				 &handles[mapped], &create_ms[mapped],
				 &map_ms[mapped], &access_ms[mapped]);
		total_ms[mapped] =
			create_ms[mapped] + map_ms[mapped] + access_ms[mapped];
	}
	const double map_wall = now_milliseconds() - map_started;
	double vmm_rate = 0.0, plain_rate = 0.0;
	if (ok) {
		printf("  mapped %u granules (%.0f MiB) in %.1f ms\n", granules,
		       (double)range_bytes / (double)BYTES_PER_MIB, map_wall);
		report_timings("create", create_ms, granules);
		report_timings("map", map_ms, granules);
		report_timings("set access", access_ms, granules);
		report_timings("create+map+access", total_ms, granules);
		vmm_rate = read_rate(&device_properties,
				     (uint32_t *)(uintptr_t)range, range_bytes,
				     corrupt);
	}
	for (uint32_t granule = 0; granule < mapped; granule++) {
		const double started = now_milliseconds();
		ok = granule_unmap(&card,
				   range + (CUdeviceptr)granule *
						   card.granularity,
				   handles[granule]) &&
		     ok;
		release_ms[granule] = now_milliseconds() - started;
	}
	if (mapped == granules && granules != 0)
		report_timings("unmap+release", release_ms, granules);
	if (range != 0)
		(void)cuMemAddressFree(range, range_bytes);
	uint32_t *plain = NULL;
	if (ok && runtime_ok(cudaMalloc(&plain, range_bytes), "cudaMalloc")) {
		plain_rate =
			read_rate(&device_properties, plain, range_bytes, 0);
		(void)cudaFree(plain);
	}
	printf("  read: VMM range %.1f GB/s, cudaMalloc %.1f GB/s (%.1f %%)\n",
	       vmm_rate, plain_rate,
	       plain_rate > 0.0 ? 100.0 * vmm_rate / plain_rate : 0.0);
	const int replayed = ok && graph_replay_check(&card);
	free(timings);
	free(handles);
	printf("  card %d: %s\n", ordinal,
	       ok && vmm_rate > 0.0 && plain_rate > 0.0 && replayed ? "PASS" :
								      "FAIL");
	return ok && vmm_rate > 0.0 && plain_rate > 0.0 && replayed;
}

int main(int argument_count, char **arguments)
{
	uint32_t granules = DEFAULT_GRANULES;
	int corrupt = 0;
	for (int index = 1; index < argument_count; index++) {
		if (strcmp(arguments[index], "--corrupt") == 0) {
			corrupt = 1;
		} else if (strcmp(arguments[index], "--granules") == 0 &&
			   index + 1 < argument_count) {
			const unsigned long value =
				strtoul(arguments[++index], NULL, DECIMAL_BASE);
			granules = value >= GRAPH_GRANULES &&
						   value <= MOST_GRANULES ?
					   (uint32_t)value :
					   0u;
		} else {
			granules = 0;
		}
	}
	if (granules == 0) {
		fprintf(stderr,
			"usage: vmm_pool_probe [--granules %u..%u] [--corrupt]\n",
			GRAPH_GRANULES, MOST_GRANULES);
		return 2;
	}
	int card_count = 0;
	if (!driver_ok(cuInit(0), "cuInit") ||
	    !runtime_ok(cudaGetDeviceCount(&card_count), "card count") ||
	    card_count < 1 || card_count > MAX_CARDS)
		return 1;
	int passed = 0;
	for (int ordinal = 0; ordinal < card_count; ordinal++) {
		passed += probe_card(ordinal, granules, corrupt);
		(void)cudaDeviceReset();
	}
	printf("vmm_pool_probe: %d of %d cards pass\n", passed, card_count);
	return passed == card_count ? 0 : 1;
}
