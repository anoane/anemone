/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef IMAGE_FETCH_H
#define IMAGE_FETCH_H
#include "image.h"
#include <stdbool.h>
#include <time.h>

/* Admission is purely syntactic. At preparation, every hop shares the request deadline and is pinned
 * to a checked numeric address. Success transfers an allocation of at most IMAGE_MAX_BYTES. */
bool image_remote_url(const char *url, size_t count);
/* Whether a numeric IPv4 or IPv6 address is a public destination, the check each hop's addresses pass unless private
 * destinations are allowed */
bool image_fetch_public(const char *numeric);
MUST_CHECK result_status image_fetch(const char *url, size_t count,
				     bool allow_private,
				     struct timespec *deadline,
				     uint8_t **bytes_out, size_t *count_out);
typedef MUST_CHECK result_status (*image_fetch_function)(
	const char *url, size_t count, bool allow_private,
	struct timespec *deadline, uint8_t **bytes_out, size_t *count_out);
#endif
