/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * exl3_descriptor.h: an EXL3 map's descriptor, the sidecar <map>.descriptor.json that
 * make_virtual_pack.py writes beside the map, read once at startup when the pack holds EXL3 matrices,
 * after it opens and before anything loads. Private to the engine's sources.
 *
 * Contract:
 *   - The sidecar is the map's real path (its links followed; the path as given when it does not resolve) with
 *     EXL3_DESCRIPTOR_SUFFIX behind it. When nothing is at that path (nor can be: its name is over NAME_MAX), what the
 *     open pack carries decides, whatever path or reader opened it: a pack on the model's established list (its
 *     header_digest and file_byte_count) is served by default, any other only with admits_unrated
 *     (--exl3_unrated_map=1: no quality claim), refused otherwise, naming its digest; one line says which.
 *   - Otherwise each rule must hold, else one error line names the sidecar and the field, with the status
 *     STATUS_UNSUPPORTED for a format version, model, codebook or quality this build does not serve,
 *     STATUS_INPUT_OUTPUT_ERROR for a file that cannot be read, STATUS_OUT_OF_MEMORY, and STATUS_INVALID_ARGUMENT for
 *     every other rule:
 *       a regular file of at most EXL3_DESCRIPTOR_MOST_BYTES bytes holding one JSON object, no key twice in an
 *       object; format_version 1 or 2, then exactly the members the converter writes (2: codebooks too); the members
 *       that bind, each of its type (a text holds a byte other than a space, a SHA-256 is 64 lower-case hexadecimal
 *       digits):
 *       map: logical_bytes and pack_header_digest the open pack's file_byte_count and header_digest;
 *       architecture.model_type the model's; quantiser.source a text; codebook.mul1_multiplier EXL3_MUL1_MULTIPLIER,
 *       as "0x%08X"; front_end_tables_sha256 the tables' sha256 when they were read (tables not NULL) and it is not
 *       null;
 *       experts: the model's layers, experts_per_layer, hidden and intermediate, and each matrix kind's
 *       [outputs, inputs];
 *       widths: for each layer (its decimal, 0 to layers - 1, once each) and each kind, the count of matrices of each
 *       width ("K3", "K2.5": the converter's names), equal to what the pack's records give: every routed matrix
 *       (the model's expert_tensor_name of its layer, expert and kind) is an EXL3 matrix (mul1, A4NX or FITQ,
 *       exl3_storage.h) of its kind's shape, and the pack holds no other EXL3 matrix. Every width is one the build
 *       decodes, as the pack's open has checked (pack.h);
 *       codebooks (version 2): for each layer and kind, the word ("mul1", "a4nx", "fitq", "fitq_h1024") of the one
 *       codebook its matrices hold (fitq_h1024: FITQ at its rot_in 1024); version 1 names none, and every routed matrix
 *       must be mul1;
 *       widths_summary: those counts summed by width ("matrices"), and the layers by their one width, "mixed" for a
 *       layer of more than one ("layers");
 *       quality: {"status": "none"}, only with admits_unrated, refused otherwise, naming the map; {"status":
 *       "established", "reference": text}; or {"status": "recorded", "record": an absolute path, "sha256": that
 *       file's, which is read and checked}. A descriptor's quality decides whether or not its pack is listed. A pack
 *       of any A4NX or FITQ matrix is served only with admits_unrated or on its codebook's split, whatever its quality
 *       (STATUS_UNSUPPORTED).
 *   - On success one line gives the sidecar, its sha256, the quantiser's source, the widths, the A4NX or FITQ matrices
 *     (when any) and the quality. The sidecar and a recorded capture are read once, and nothing of them is kept.
 */
#ifndef EXL3_DESCRIPTOR_H
#define EXL3_DESCRIPTOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "engine/formats/pack/pack.h"
#include "common/status.h"

#define EXL3_DESCRIPTOR_SUFFIX ".descriptor.json"
#define EXL3_DESCRIPTOR_MOST_BYTES \
	1048576u /* 1 MiB: a map's is about 6 KB, a width table of a (layer, kind) each */
#define EXL3_DESCRIPTOR_MATRIX_KINDS \
	3u /* a routed expert's matrices: gate, up, down (the converter's EXPERT_MATRICES) */
#define EXL3_DESCRIPTOR_OPT_IN "--exl3_unrated_map=1"

/* A routed expert's matrix of one kind: its name's part (expert_tensor_name's kind) */
struct exl3_descriptor_matrix {
	const char *kind;
	uint32_t outputs, inputs;
};

/* A pack whose quality is established without a descriptor beside it, by what it carries; named on the startup line */
struct exl3_established_pack {
	const char *name;
	uint64_t header_digest, file_byte_count;
};

/* The forms the tensor-core MoE's bodies (exl3_tc.h) are built in: a rank's intermediate slice of the i640 or the
 * i512 forms. */
#define EXL3_TC_WIDE_INTERMEDIATE 640u
#define EXL3_TC_NARROW_INTERMEDIATE 512u

/* A model's instance of the bodies the prepares launch, which its routed experts must fit (exl3_descriptor_tc_check):
 * the module of its decode form (kernel_exl3_tc_moe.cuh) and of its prefill form (kernel_exl3_tcp_moe.cuh), each
 * built by the model's own unit from the numbers here (its EXL3_TC_MOE_ macros): the hidden width, routes a row, the
 * routed pairs of one decode call at most, the experts and the prefill route's (an expert a half), the mixed forms'
 * widths (a rotated record's experts at wide_slice or narrow_slice, its rotation 1 to most_rotation), and the layers,
 * the prefill form's cone layers from cone_first_layer (its kernels skip a row's cone relative to it) to layers - 1. */
struct exl3_moe_geometry {
	const char *tc_module;
	/* the decode form's operands of pass EXL3_TC_KEEP_PAIRS (their _k entries); NULL: none */
	const char *tc_keep_module;
	const char *tcp_module;
	/* the operands of both forms at EXL3_FITQ_WIDE_ROTATION (their base modules' entry names); NULL: none */
	const char *tc_wide_module, *tcp_wide_module;
	uint32_t hidden, routes_per_row, most_pairs, experts, route_experts;
	uint32_t wide_slice, narrow_slice;
	uint32_t full_slice; /* a pipeline stage's whole experts' intermediate (no TP slice); 0: none */
	uint32_t most_rotation;
	uint32_t cone_first_layer, layers;
};

/* What the model requires of a map: config.json's model_type, its routed experts' geometry and their matrices' names
 * in its packs (expert_tensor_name: layer `layer`'s expert `expert`'s matrix of kind `kind` written into name, of
 * `bytes` bytes, snprintf's count returned), its established packs; and, for the tensor-core MoE alone
 * (exl3_descriptor_tc_check), the model's instance of its kernels (NULL: none) */
struct exl3_descriptor_model {
	const char *model_type;
	uint32_t layers, experts_per_layer, hidden, intermediate;
	struct exl3_descriptor_matrix matrices[EXL3_DESCRIPTOR_MATRIX_KINDS];
	int (*expert_tensor_name)(char *name, size_t bytes, uint32_t layer,
				  uint32_t expert, const char *kind);
	const struct exl3_established_pack *established;
	uint32_t established_count;
	const struct exl3_moe_geometry *moe;
};

/* What a map's check admits beyond the established and recorded maps: nothing (EXL3_MAP_RATED), a map of no quality
 * record (EXL3_MAP_UNRATED: --exl3_unrated_map=1, no quality claim), or an A4NX map only, which its GPU split's choice
 * opts into (EXL3_MAP_A4NX_SPLIT: tp4_a4nx, whose measured quality its help states): a map without an A4NX matrix,
 * or without a descriptor that counts them, is refused there, a hybrid map (original_layers, format_version 3: the
 * layers whose routed experts keep the original format) admitted; a FITQ map only likewise (EXL3_MAP_FITQ_SPLIT:
 * tp4_fitq, R&D), a hybrid one admitted; EXL3_MAP_A4NX_PIPELINE (pp5_a4nx) an A4NX map, a hybrid map only (its PRO's
 * layers the original ones). The other admissions refuse a hybrid map. A bool true or false is UNRATED or RATED. */
enum exl3_map_admission {
	EXL3_MAP_RATED,
	EXL3_MAP_UNRATED,
	EXL3_MAP_A4NX_SPLIT,
	EXL3_MAP_FITQ_SPLIT,
	EXL3_MAP_A4NX_PIPELINE
};

/* map_path: the map as the run names it; tables: the front end's tables when the command read them, else NULL. */
MUST_CHECK result_status exl3_descriptor_check(
	const char *map_path, const struct pack_record *pack,
	const struct exl3_descriptor_model *model, const char *tables,
	uint64_t table_byte_count, enum exl3_map_admission admission);

/* --exl3_tc_moe=1: the model named model_name against the geometry its instance of the tensor-core MoE's kernels is
 * built for (model->moe, exl3_tc.h) at ranks TP ranks (rotation: --exl3_expert_rotation's value): an instance, then
 * experts.hidden, experts.experts_per_layer and experts.layers each the kernels' value, and every rank's chunk of
 * experts.intermediate (exl3_format.h's split, which must take the shape) of the i640 or i512 forms; with a rotation,
 * chunk c the narrow slice for an even c and the wide one for an odd c, as the mixed forms read them. Else
 * STATUS_UNSUPPORTED with one line naming the model and the first field that differs. Nothing is printed on success. */
MUST_CHECK result_status exl3_descriptor_tc_check(
	const char *model_name, const struct exl3_descriptor_model *model,
	uint32_t ranks, uint32_t rotation);

#endif
