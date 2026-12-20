/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * safetensors.h: what the safetensors files of a folder store, and where.
 *
 * Contract:
 *   - safetensors_folder_open reads the header of every regular "*.safetensors" file of a folder and no other byte. A
 *     name that more than one file stores is the LAST file's in the order of the file names, as
 *     tools/convert/make_pack.py reads a folder. The tensors are given sorted by name, as unsigned bytes, a shorter
 *     name before a longer one it begins.
 *   - It refuses, with STATUS_CORRUPT_PACK and the reason in problem: a header that is no JSON object of at most
 *     SAFETENSORS_HEADER_LIMIT bytes inside its file, a name twice in one file or written with an escape, a tensor
 *     whose dtype no pack stores, with more than PACK_MAXIMUM_DIMENSIONS dimensions, a dimension beyond 32 bits,
 *     bytes outside the file, or another count of them than its shape and its dtype need; a folder without such a
 *     file. A file or folder that cannot be read is STATUS_INPUT_OUTPUT_ERROR.
 *   - The folder owns its paths and names until safetensors_folder_close, which accepts an all-zero record.
 */
#ifndef SAFETENSORS_H
#define SAFETENSORS_H

#include <stdint.h>

#include "common/status.h"
#include "engine/formats/pack/pack.h"

#define SAFETENSORS_HEADER_LIMIT 536870912ull /* as make_pack.py has it */
#define SAFETENSORS_FILES_MOST 4096u
#define SNAPSHOT_PROBLEM_BYTES \
	512u /* of the one line that says why a folder is refused */

struct safetensors_file {
	char *path;
	char *header; /* its JSON text, which holds the names */
	uint64_t byte_count;
	uint64_t device, inode;
};

struct safetensors_tensor {
	const char *name; /* not NUL-terminated */
	uint32_t name_byte_count;
	uint32_t file_index;
	uint32_t element_type; /* enum pack_element_type */
	uint32_t dimension_count;
	uint32_t dimensions[PACK_MAXIMUM_DIMENSIONS];
	uint64_t byte_offset; /* in the file */
	uint64_t byte_count;
};

struct safetensors_folder {
	struct safetensors_file *files;
	struct safetensors_tensor *tensors;
	uint32_t file_count, tensor_count;
};

/* First user: the snapshot's pack (snapshot_pack.h). On failure folder_out is untouched. */
MUST_CHECK result_status safetensors_folder_open(
	const char *folder_path, struct safetensors_folder *folder_out,
	char problem[SNAPSHOT_PROBLEM_BYTES]);
void safetensors_folder_close(struct safetensors_folder *folder);
/* The tensor of the name stem followed by suffix (a string), or NULL. */
const struct safetensors_tensor *
safetensors_find(const struct safetensors_folder *folder, const char *stem,
		 uint32_t stem_byte_count, const char *suffix);

#endif
