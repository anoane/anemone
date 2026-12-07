/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fp4_rounding_check: the serving kernels' FP4 rounding (ds41f_attention_fp4.cuh, the pool's FP4 records of
 * --attention_pool_fp4) against the reference's own (official/ds41f_official_state.cu official_fp4_row, compiled here
 * from that file), bit for bit, on one card: rows of 512 values in groups of 16 (E4M3 scales: pool entries) and of 128
 * in groups of 32 (E8M0: the reference's index keys and queries). official_fp4_row takes bfloat16 values and writes
 * FP16 (permutation 0); fp4_pair takes a thread's float pairs, rounds them to bfloat16 itself, and its results are
 * written to FP16 the same way. The pool's rows also go through a record and back, as the compressor writes it and
 * the core reads it: fp4_pair_codes into a row's 288-byte record, fp4_halves of each 8 dims to FP16, against
 * official_fp4_row's bits. Inputs are seeded:
 * random magnitudes over float32's range per group, every E2M1 midpoint and its bfloat16 neighbours at exact scales,
 * groups below each floor, above E4M3's largest, zeros of both signs, infinities and not-a-numbers; once as bfloat16
 * values (the reference's inputs) and once as float32 values that bfloat16 cannot hold (fp4_pair's own rounding).
 * Prints one line per case and exits 0 when every bit agrees.
 *
 *   nvcc -O3 -std=c++17 -Isource -Igenerated --fmad=false -DDS41F_UNIT -DCHECKING_HOOKS_ENABLED=0 -DNDEBUG \
 *       -arch=sm_80 -o fp4_rounding_check tools/models/deepseek_v41_flash/measure/fp4_rounding_check.cu (sm_120a: PRO)
 *
 * Measurement tool: not part of the engine.
 */
#include "models/deepseek_v41_flash/official/ds41f_official_state.cu"
#include "models/deepseek_v41_flash/attention/ds41f_attention_fp4.cuh"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_THREADS 128u
#define CHECK_ROWS 32768u
#define POOL_WIDTH 512u
#define POOL_GROUP 16u
#define KEY_WIDTH 128u
#define KEY_GROUP 32u
#define SHOWN_MISMATCHES 8u
#define E2M1_MIDPOINTS 7u
#define RECORD_DIMS 8u /* of one fp4_halves */
#define RECORD_CODE_BYTES (RECORD_DIMS / DS41F_POOL_FP4_CODES_A_BYTE)

static const float e2m1_midpoints[E2M1_MIDPOINTS] = { 0.25f, 0.75f, 1.25f,
						      1.75f, 2.5f,  3.5f,
						      5.0f };

/* official_fp4_row of each row (block x): the reference's bits. */
__global__ void official_rows(const uint16_t *inputs, uint16_t *outputs,
			      uint32_t width, uint32_t group)
{
	const size_t row = blockIdx.x;
	official_fp4_row(inputs + row * width, outputs + row * width, width,
			 group, 0, 0);
}

/* A pool row's record and back: fp4_pair_codes on a thread's pairs into the row's record (a byte of two codes a pair,
 * a group's first lane its scale), then fp4_halves of each 8 dims to FP16, as the compressor and the core do. */
__global__ void record_rows(const float *inputs, unsigned char *records,
			    uint16_t *outputs)
{
	const size_t row = blockIdx.x;
	unsigned char *const record =
		records + row * DS41F_POOL_FP4_ENTRY_BYTES;
	for (uint32_t pair = threadIdx.x; pair < POOL_WIDTH / DS41F_PAIR_VALUES;
	     pair += blockDim.x) {
		const float *const in =
			inputs + row * POOL_WIDTH + pair * DS41F_PAIR_VALUES;
		uint32_t scale;
		record[pair] = (unsigned char)fp4_pair_codes(
			make_float2(in[0], in[1]), &scale);
		if (pair % DS41F_FP4_E4M3_LANES == 0)
			record[DS41F_POOL_FP4_CODES_BYTES +
			       pair / DS41F_FP4_E4M3_LANES] =
				(unsigned char)scale;
	}
	__syncthreads();
	for (uint32_t eight = threadIdx.x; eight < POOL_WIDTH / RECORD_DIMS;
	     eight += blockDim.x) {
		const uint4 halves = fp4_halves(
			*(const uint32_t *)(record + eight * RECORD_CODE_BYTES),
			record[DS41F_POOL_FP4_CODES_BYTES +
			       eight * RECORD_DIMS / POOL_GROUP]);
		memcpy(outputs + row * POOL_WIDTH + eight * RECORD_DIMS,
		       &halves, sizeof(halves));
	}
}

/* fp4_pair on a thread's pairs 2 p, 2 p + 1, p = thread + 128 k, as the state kernels hold them. */
__global__ void serving_rows(const float *inputs, uint16_t *outputs,
			     uint32_t width, uint32_t group)
{
	const size_t row = blockIdx.x;
	for (uint32_t pair = threadIdx.x; pair < width / DS41F_PAIR_VALUES;
	     pair += blockDim.x) {
		const float *const in =
			inputs + row * width + pair * DS41F_PAIR_VALUES;
		const float2 rounded = fp4_pair(make_float2(in[0], in[1]),
						group / DS41F_PAIR_VALUES,
						group == POOL_GROUP);
		outputs[row * width + pair * DS41F_PAIR_VALUES] =
			__half_as_ushort(__float2half_rn(rounded.x));
		outputs[row * width + pair * DS41F_PAIR_VALUES + 1u] =
			__half_as_ushort(__float2half_rn(rounded.y));
	}
}

static uint64_t seed_state = 0x9E3779B97F4A7C15ull;
static uint64_t next_random(void)
{
	seed_state ^= seed_state << 13;
	seed_state ^= seed_state >> 7;
	seed_state ^= seed_state << 17;
	return seed_state;
}
static float uniform(void)
{
	return (float)(next_random() >> 40) * 0x1p-24f;
}
static uint16_t bfloat16_bits(
	float value) /* to nearest, a tie to even, as linear_bfloat16_bits */
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof(bits));
	if (isnan(value))
		return 0x7FC0u;
	return (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}
static float bfloat16_value(uint16_t bits)
{
	const uint32_t word = (uint32_t)bits << 16;
	float value;
	memcpy(&value, &word, sizeof(value));
	return value;
}
static float bfloat16_next(float value,
			   int direction) /* the bfloat16 value beside value */
{
	return bfloat16_value((uint16_t)(bfloat16_bits(value) + direction));
}

/* A group's values: kind 0 random, 1 the midpoints at an exact scale, 2 below the floor, 3 above E4M3's largest,
 * 4 zeros, 5 infinities and not-a-numbers. */
static void fill_group(float *values, uint32_t group, uint32_t kind,
		       int is_bfloat16)
{
	const int exponent = (int)(next_random() % 60u) - 40;
	/* kind 1's scale s, the group's: an E4M3 value (16) or a power of two (32); its largest, 6 s, makes it the scale */
	const float scale =
		group == POOL_GROUP ?
			ldexpf(1.0f + (float)(next_random() % 8u) / 8.0f,
			       (int)(next_random() % 14u) - 6) :
			ldexpf(1.0f, (int)(next_random() % 40u) - 20);
	for (uint32_t index = 0; index < group; index++) {
		const float sign = (next_random() & 1u) != 0 ? -1.0f : 1.0f;
		float value = 0.0f;
		if (kind == 0) {
			value = sign *
				ldexpf(0.5f + uniform(),
				       exponent - (int)(next_random() % 12u));
		} else if (kind == 1) {
			const float midpoint =
				e2m1_midpoints[next_random() % E2M1_MIDPOINTS] *
				scale;
			const int side = index % 3u == 0 ? 0 :
					 index % 3u == 1 ? 1 :
							   -1;
			value = index == 0 ?
					DS41F_FP4_LARGEST * scale :
				side == 0 ?
					sign * midpoint :
					sign * bfloat16_next(midpoint, side);
		} else if (kind == 2) {
			value = sign *
				ldexpf(uniform(),
				       group == POOL_GROUP ?
					       -12 :
					       -128 - (int)(next_random() %
							    8u));
		} else if (kind == 3) {
			value = sign * ldexpf(0.5f + uniform(),
					      12 + (int)(next_random() % 100u));
		} else if (kind == 4) {
			value = sign * 0.0f;
		} else {
			const uint64_t pick = next_random() % 4u;
			value = pick == 0 ? sign * INFINITY :
				pick == 1 ? NAN :
					    sign * ldexpf(uniform(), exponent);
		}
		if (is_bfloat16) {
			value = bfloat16_value(bfloat16_bits(value));
		} else if (isfinite(value) && value != 0.0f &&
			   bfloat16_value(bfloat16_bits(value)) == value) {
			value = nextafterf(
				value,
				0.0f); /* a float32 that bfloat16 cannot hold */
		}
		values[index] = value;
	}
}

static int check(uint32_t width, uint32_t group, int is_bfloat16,
		 const char *what)
{
	const size_t count = (size_t)CHECK_ROWS * width;
	float *values = (float *)malloc(count * sizeof(float));
	uint16_t *inputs = (uint16_t *)malloc(count * sizeof(uint16_t));
	uint16_t *official = (uint16_t *)malloc(count * sizeof(uint16_t));
	uint16_t *serving = (uint16_t *)malloc(count * sizeof(uint16_t));
	uint16_t *recorded = (uint16_t *)malloc(count * sizeof(uint16_t));
	const int has_records = group == POOL_GROUP;
	uint32_t kinds[6] = { 0 };
	for (size_t first = 0; first < count; first += group) {
		const uint64_t pick = next_random() % 16u;
		const uint32_t kind = pick < 10 ? 0u :
				      pick < 12 ? 1u :
				      pick < 13 ? 2u :
				      pick < 14 ? 3u :
				      pick < 15 ? 4u :
						  5u;
		kinds[kind]++;
		fill_group(values + first, group, kind, is_bfloat16);
	}
	for (size_t index = 0; index < count; index++)
		inputs[index] = bfloat16_bits(
			values[index]); /* the reference's input: the float's bfloat16 */
	float *device_values;
	uint16_t *device_inputs, *device_official, *device_serving,
		*device_recorded;
	unsigned char *device_records;
	cudaMalloc(&device_values, count * sizeof(float));
	cudaMalloc(&device_inputs, count * sizeof(uint16_t));
	cudaMalloc(&device_official, count * sizeof(uint16_t));
	cudaMalloc(&device_serving, count * sizeof(uint16_t));
	cudaMalloc(&device_recorded, count * sizeof(uint16_t));
	cudaMalloc(&device_records,
		   (size_t)CHECK_ROWS * DS41F_POOL_FP4_ENTRY_BYTES);
	cudaMemcpy(device_values, values, count * sizeof(float),
		   cudaMemcpyHostToDevice);
	cudaMemcpy(device_inputs, inputs, count * sizeof(uint16_t),
		   cudaMemcpyHostToDevice);
	/* cudaLaunchKernel: the formatter leaves no triple-chevron launch whole */
	void *official_arguments[] = { &device_inputs, &device_official, &width,
				       &group };
	void *serving_arguments[] = { &device_values, &device_serving, &width,
				      &group };
	cudaLaunchKernel((const void *)official_rows, dim3(CHECK_ROWS),
			 dim3(CHECK_THREADS), official_arguments, 0, 0);
	cudaLaunchKernel((const void *)serving_rows, dim3(CHECK_ROWS),
			 dim3(CHECK_THREADS), serving_arguments, 0, 0);
	void *record_arguments[] = { &device_values, &device_records,
				     &device_recorded };
	if (has_records)
		cudaLaunchKernel((const void *)record_rows, dim3(CHECK_ROWS),
				 dim3(CHECK_THREADS), record_arguments, 0, 0);
	const cudaError_t status = cudaDeviceSynchronize();
	cudaMemcpy(official, device_official, count * sizeof(uint16_t),
		   cudaMemcpyDeviceToHost);
	cudaMemcpy(serving, device_serving, count * sizeof(uint16_t),
		   cudaMemcpyDeviceToHost);
	cudaMemcpy(recorded, device_recorded, count * sizeof(uint16_t),
		   cudaMemcpyDeviceToHost);
	size_t mismatches = 0, nonzero = 0, shown = 0, record_mismatches = 0;
	for (size_t index = 0; index < count; index++) {
		nonzero += (official[index] & 0x7FFFu) != 0;
		if (has_records && official[index] != recorded[index]) {
			if (shown++ < SHOWN_MISMATCHES)
				printf("  record mismatch at %zu: input %a, official 0x%04x, through the record 0x%04x\n",
				       index, (double)values[index],
				       official[index], recorded[index]);
			record_mismatches++;
		}
		if (official[index] != serving[index]) {
			if (shown++ < SHOWN_MISMATCHES)
				printf("  mismatch at %zu: input %a (bfloat16 0x%04x), official 0x%04x, serving 0x%04x\n",
				       index, (double)values[index],
				       inputs[index], official[index],
				       serving[index]);
			mismatches++;
		}
	}
	printf("%s: width %u group %u, %zu values (%u random, %u midpoint, %u floor, %u saturated, %u zero, %u special "
	       "groups), %zu nonzero results, %zu mismatches, %s, cuda %s\n",
	       what, width, group, count, kinds[0], kinds[1], kinds[2],
	       kinds[3], kinds[4], kinds[5], nonzero, mismatches,
	       has_records ? (record_mismatches == 0 ? "records equal" :
						       "RECORDS DIFFER") :
			     "no records",
	       cudaGetErrorString(status));
	cudaFree(device_values);
	cudaFree(device_inputs);
	cudaFree(device_official);
	cudaFree(device_serving);
	cudaFree(device_recorded);
	cudaFree(device_records);
	free(values);
	free(inputs);
	free(official);
	free(serving);
	free(recorded);
	return mismatches == 0 && record_mismatches == 0 &&
			       status == cudaSuccess ?
		       0 :
		       1;
}

int main(void)
{
	int device = 0;
	cudaDeviceProp properties;
	cudaGetDevice(&device);
	cudaGetDeviceProperties(&properties, device);
	printf("card %d: %s, sm_%d%d\n", device, properties.name,
	       properties.major, properties.minor);
	int failed = 0;
	failed |= check(POOL_WIDTH, POOL_GROUP, 1, "pool, bfloat16 inputs");
	failed |= check(KEY_WIDTH, KEY_GROUP, 1, "keys, bfloat16 inputs");
	failed |= check(POOL_WIDTH, POOL_GROUP, 0, "pool, float32 inputs");
	failed |= check(KEY_WIDTH, KEY_GROUP, 0, "keys, float32 inputs");
	printf(failed ? "FAIL\n" : "PASS: every bit agrees\n");
	return failed;
}
