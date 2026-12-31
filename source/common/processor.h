/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * processor.h: whether this processor has the instruction sets the build was made for (HOST_ARCHITECTURE).
 *
 * Contract:
 *   - processor.c and source/main.c are compiled for every x86-64 processor (the Makefile's START_CHECK_OBJECTS), so
 *     that the answer comes before the first instruction a processor may lack. processor_build.c is compiled as the
 *     rest of the program is, and holds data alone: what the compiler was told it may use.
 *   - The sets are those the compiler uses by itself or this source names. A virtual machine that hides another one,
 *     which no instruction here needs, is not refused.
 */
#ifndef PROCESSOR_H
#define PROCESSOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* SET(the compiler's macro of a build that may use the set, the set's name in -m and __builtin_cpu_supports) */
#define PROCESSOR_SETS(SET)                         \
	SET(__SSE3__, "sse3")                       \
	SET(__SSSE3__, "ssse3")                     \
	SET(__SSE4_1__, "sse4.1")                   \
	SET(__SSE4_2__, "sse4.2")                   \
	SET(__POPCNT__, "popcnt")                   \
	SET(__LZCNT__, "lzcnt")                     \
	SET(__BMI__, "bmi")                         \
	SET(__BMI2__, "bmi2")                       \
	SET(__MOVBE__, "movbe")                     \
	SET(__F16C__, "f16c")                       \
	SET(__FMA__, "fma")                         \
	SET(__AVX__, "avx")                         \
	SET(__AVX2__, "avx2")                       \
	SET(__SHA__, "sha")                         \
	SET(__GFNI__, "gfni")                       \
	SET(__AVXVNNI__, "avxvnni")                 \
	SET(__AVX512F__, "avx512f")                 \
	SET(__AVX512CD__, "avx512cd")               \
	SET(__AVX512BW__, "avx512bw")               \
	SET(__AVX512DQ__, "avx512dq")               \
	SET(__AVX512VL__, "avx512vl")               \
	SET(__AVX512IFMA__, "avx512ifma")           \
	SET(__AVX512VBMI__, "avx512vbmi")           \
	SET(__AVX512VBMI2__, "avx512vbmi2")         \
	SET(__AVX512VNNI__, "avx512vnni")           \
	SET(__AVX512BITALG__, "avx512bitalg")       \
	SET(__AVX512VPOPCNTDQ__, "avx512vpopcntdq") \
	SET(__AVX512FP16__, "avx512fp16")

#define PROCESSOR_SET_PLACE(macro, name) PROCESSOR_SET##macro,
enum { PROCESSOR_SETS(PROCESSOR_SET_PLACE) PROCESSOR_SET_COUNT };
#undef PROCESSOR_SET_PLACE

struct processor_set {
	const char *name;
	bool is_needed; /* the build may use it */
	bool is_present; /* the processor and the system have it */
};

/* A set's macro as the compiler left it (processor_build.c): "1" in a build that may use the set, else its name. */
extern const char *const processor_build_macros[PROCESSOR_SET_COUNT];
/* The processor and the compiler of the build, for a person: "znver4, GCC 14.2.0". */
extern const char processor_build_name[];

void processor_sets_read(struct processor_set sets[static PROCESSOR_SET_COUNT]);
/* The names of the sets that are needed and not present, separated by spaces, in output (ended by a zero, cut at its
 * capacity, at least 1). Returns how many they are. */
uint32_t processor_missing_write(char *output, size_t capacity,
				 const struct processor_set *sets,
				 size_t count);

#endif
