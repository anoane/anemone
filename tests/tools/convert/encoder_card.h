/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * encoder_card.h: what the encoders' card tests (tests/tools/convert/<encoder>_card_test.c) share. Each computes its
 * cases once with the encoder's CPU reference, then on every card this process sees, and holds the card's outputs to
 * the reference's bit for bit (encoder_card_same); its inputs are its reference test's (encoder_fixture.h).
 * encoder_card_count: the cards, each named on stdout (none: 0, and the test fails). encoder_card_upload: bytes on the
 * current card, a copy of host's (host NULL: unset); NULL when the card refuses. encoder_card_download: the card's
 * bytes into host once the card's work is done; false when either fails. encoder_card_same: the two outputs' bytes
 * equal (a float compares by its bits: the sign of a zero and a NaN's payload count).
 */
#ifndef ENCODER_CARD_H
#define ENCODER_CARD_H

#include <cuda_runtime.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

static inline int encoder_card_count(void)
{
	int cards = 0;
	if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) {
		(void)fprintf(stderr, "FAILED: no card\n");
		return 0;
	}
	for (int card = 0; card < cards; card++) {
		struct cudaDeviceProp properties;
		if (cudaGetDeviceProperties(&properties, card) == cudaSuccess)
			(void)printf("card %d: %s, compute capability %d.%d\n",
				     card, properties.name, properties.major,
				     properties.minor);
	}
	return cards;
}

static inline void *encoder_card_upload(const void *host, size_t bytes)
{
	void *card = NULL;
	if (cudaMalloc(&card, bytes) != cudaSuccess)
		return NULL;
	if (host != NULL && cudaMemcpy(card, host, bytes,
				       cudaMemcpyHostToDevice) != cudaSuccess) {
		(void)cudaFree(card);
		return NULL;
	}
	return card;
}

static inline bool encoder_card_download(void *host, const void *card,
					 size_t bytes)
{
	return cudaDeviceSynchronize() == cudaSuccess &&
	       cudaMemcpy(host, card, bytes, cudaMemcpyDeviceToHost) ==
		       cudaSuccess;
}

static inline bool encoder_card_same(const void *first, const void *second,
				     size_t bytes)
{
	return memcmp(first, second, bytes) == 0;
}

#endif
