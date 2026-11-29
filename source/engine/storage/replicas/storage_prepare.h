/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef STORAGE_PREPARE_H
#define STORAGE_PREPARE_H
#include "engine/storage/io/local_device.h"
#include "common/json.h"
#include "common/sha256.h"
#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#define PREPARE_CHUNKS_MOST 16384u
#define PREPARE_CHUNK_BYTES (64u << 20u)
struct prepare_manifest {
	char source[PATH_MAX], pack_identity[SHA256_HEX_BYTES];
	char hashes[PREPARE_CHUNKS_MOST][SHA256_HEX_BYTES];
	uint64_t bytes, chunk_bytes;
	uint32_t chunks, known;
};
struct prepare_file {
	FILE *stream;
	char temporary[PATH_MAX], final[PATH_MAX];
};
MUST_CHECK result_status prepare_hash(const void *bytes, size_t count,
				      char output[SHA256_HEX_BYTES]);
/* The digests of two strings of one length in one interleaved pass (sha256_of_two); each equals prepare_hash's. */
MUST_CHECK result_status prepare_hash_two(const void *first, const void *second,
					  size_t count,
					  char first_output[SHA256_HEX_BYTES],
					  char second_output[SHA256_HEX_BYTES]);
MUST_CHECK result_status prepare_manifest_read(const char *path,
					       struct prepare_manifest *output);
MUST_CHECK result_status prepare_manifest_write(
	const char *path, const struct prepare_manifest *manifest);
MUST_CHECK result_status prepare_file_open(const char *path,
					   struct prepare_file *file);
MUST_CHECK result_status prepare_file_commit(struct prepare_file *file);
void prepare_file_abort(struct prepare_file *file);
/* A JSON string of text; a byte sequence that is no UTF-8 is written as U+FFFD. */
void prepare_json_text(FILE *output, const char *text);
/* Whether text is UTF-8 throughout, so that prepare_json_text records it exactly. */
bool prepare_utf8_text(const char *text);

#define PREPARE_MANIFEST_SCHEMA 1u
#define PREPARE_MOST_CHUNK_BYTES (64u << 20u)

struct prepare_document {
	char *bytes, *scratch_bytes;
	struct json_value root;
	struct json_scratch scratch;
};
MUST_CHECK result_status storage_device_key_for(
	const char *path, bool external, char key[SHA256_HEX_BYTES],
	struct local_device_description *description);
void prepare_document_close(struct prepare_document *document);
bool prepare_document_open(const char *path, struct prepare_document *document);
struct json_value prepare_document_member(struct prepare_document *document,
					  struct json_value object,
					  const char *name);
bool prepare_document_text(struct prepare_document *document,
			   struct json_value value, char *output,
			   size_t capacity);
bool prepare_json_number(struct json_value value, uint64_t most,
			 uint64_t *output);
bool prepare_document_field(struct prepare_document *document,
			    struct json_value object, const char *name,
			    uint64_t most, uint32_t *output);
bool prepare_hex_key(const char *key);
void prepare_digest_text(const unsigned char digest[SHA256_DIGEST_BYTES],
			 char key[SHA256_HEX_BYTES]);

#endif
