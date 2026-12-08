/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq_trellis.h: the CPU search of FITQ's monolithic codes (fitq_trellis.c), the reference of fitq_trellis.cu's.
 * fitq_encode_tiles(kS, keep, tiles, targets [tiles][256], words [tiles][kS * 2]): the plain search;
 * fitq_encode_tiles_lookahead: with the closure lookahead; fitq_encode_tiles_tail(kS, keep, tail_keep, tail_steps,
 * ...): with pass 2's beam widened to tail_keep over the tail_steps positions before the lookahead's. Each returns the
 * summed squared error. fitq_decode_tiles(kS, tiles, words, values [tiles][256]): the decoder for checks.
 */
#ifndef FITQ_TRELLIS_H
#define FITQ_TRELLIS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

double fitq_encode_tiles(int symbol_bits, int keep, long tiles,
			 const float *targets, uint32_t *words);
double fitq_encode_tiles_lookahead(int symbol_bits, int keep, long tiles,
				   const float *targets, uint32_t *words);
double fitq_encode_tiles_tail(int symbol_bits, int keep, int tail_keep,
			      int tail_steps, long tiles, const float *targets,
			      uint32_t *words);
void fitq_decode_tiles(int symbol_bits, long tiles, const uint32_t *words,
		       uint8_t *values);

#ifdef __cplusplus
}
#endif

#endif
