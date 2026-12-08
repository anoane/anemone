/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_beam_reference.h: the normative FITQ beam search on the CPU (fitq_beam_reference.c: its arithmetic, order and
 * arguments); fitq_beam.cu's kernels give its words bit for bit.
 */
#ifndef FITQ_BEAM_REFERENCE_H
#define FITQ_BEAM_REFERENCE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

double fitq_beam_reference_encode(int symbol_bits, int keep, int lookahead,
				  int tail_keep, int tail_steps, long tiles,
				  const float *targets, const float *weights,
				  long column_tiles, uint32_t *words,
				  float *tile_cost);

#ifdef __cplusplus
}
#endif

#endif
