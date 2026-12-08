/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_beam.h: the cards' FITQ beam search (fitq_beam.cu), the words of fitq_beam_reference.c bit for bit.
 * fitq_beam_encode(kS 8/10/12, keep 8..512 (powers of two), lookahead, tail_keep (keep..512), tail_steps (0: none;
 * with the lookahead), tiles, targets [256][tiles], weights [column_tiles][16] or NULL, column_tiles, words
 * [kS * 2][tiles], tile_sse [tiles] or NULL, stream): device pointers; 0 or the CUDA error.
 * fitq_beam_kernel(kind): the next calls' kernel, the same words either way: FITQ_BEAM_FAST (the default: items a
 * thread, a warp's candidates inserted together, the sort in registers) or FITQ_BEAM_COMMITTED (32da22cd's: a unit a
 * thread, the sort in shared memory); 0 or cudaErrorInvalidValue.
 * fitq_beam_sm80_kernels(on): the unweighted fast beam at keep 32 to 256 on sm_80 runs sm_80's own kernels, the same
 * words (on, the default: faster on the CMP 170HX; 0 turns it off). A process-wide knob.
 * fitq_beam_group_append(on): the fast kernel appends a group's candidates to its ring at once and checks the table's
 * overflow after its inserts, the same words (on, the default; 0: a unit at a time, the overflow polled every round).
 * A process-wide knob.
 */
#ifndef FITQ_BEAM_H
#define FITQ_BEAM_H

#include <cuda_runtime.h>
#include <stdint.h>

#define FITQ_BEAM_FAST 0
#define FITQ_BEAM_COMMITTED 1

#ifdef __cplusplus
extern "C" {
#endif

int fitq_beam_encode(int symbol_bits, int keep, int lookahead, int tail_keep,
		     int tail_steps, long tiles, const float *targets,
		     const float *weights, long column_tiles, uint32_t *words,
		     float *tile_sse, cudaStream_t stream);
int fitq_beam_kernel(int kind);
void fitq_beam_sm80_kernels(int on);
void fitq_beam_group_append(int on);

#ifdef __cplusplus
}
#endif

#endif
