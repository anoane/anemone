/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Startup binding only; private to main and its source tests. No new runtime seam. */
#ifndef TOKENIZER_TABLES_PACK_H
#define TOKENIZER_TABLES_PACK_H

#include <stdint.h>

#include "pack.h"
#include "common/status.h"

/* What the binder reads of a load: each extent's offset in its destination and its card, and the host
 * arena and its bytes. The cli fills it from its load layout and result. */
struct pack_tables_view {
	const uint64_t *byte_offset_of_extent;
	const uint32_t *card_of_extent;
	uint32_t extent_count;
	uint64_t host_byte_count;
	const void *host_arena;
};

/* Call only after load_run succeeded for this immutable pack/layout/result. The externally opened tables stay
 * immutable through engine_destroy. Exact bytes, rather than vocabulary size, bind the tokenizer used for prompt
 * encoding and response decoding to the checked loaded checkpoint. No allocation, card work or token-path call.
 * Missing tables: UNSUPPORTED. Bad metadata/placement: CORRUPT_PACK; differing external bytes: INVALID_ARGUMENT.
 * The pack digest detects damage, not malicious substitution or checkpoint provenance. */
MUST_CHECK result_status tokenizer_tables_match(
	const struct pack_record *pack, const struct pack_tables_view *view,
	const void *external_tables, uint64_t external_byte_count);

#endif
