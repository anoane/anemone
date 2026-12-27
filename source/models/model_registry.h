/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * model_registry.h: the models this build carries, an entry each, and the instance of one that a run binds. Private
 * to the engine's sources.
 *
 * Contract:
 *   - An entry is a model module's: its model_program table and its routed experts as EXL3 maps and the tensor-core MoE
 *     read them (exl3_descriptor.h), NULL for a model with no EXL3 map (model_entry.h). model_registry_find
 *     gives the entry whose descriptor's pack_model_name a pack's header names; model_registry_program its
 *     table.
 *   - An instance is a run's model: the entry its pack names (NULL: none this build carries), that entry's table once
 *     the run has described the model (generate and serve; NULL before, and for load), and the EXL3 map as the run
 *     names it (its descriptor's place). A run binds one when its pack has opened, and every later choice of the
 *     model reads it. A swap would drain and free an instance; the run's pack, plan and cards join it later.
 *   - model_instance_map_check is the step "check the map's descriptor": an instance of no entry with EXL3 maps is
 *     STATUS_UNSUPPORTED with one line naming the model the pack names; else exl3_descriptor_check of the map against
 *     the entry's routed experts, then, with tc_ranks (0: the tensor-core MoE is not selected), the entry's
 *     exl3_descriptor_tc_check at that many ranks and the rotation.
 */
#ifndef MODEL_REGISTRY_H
#define MODEL_REGISTRY_H

#include <stdbool.h>
#include <stdint.h>

#include "model_program.h"
#include "model_entry.h"
#include "model_prompt.h"
#include "engine/formats/pack/pack.h"
#include "common/status.h"
#include "engine/formats/exl3/exl3_descriptor.h"

/* The build's models in MODELS' order (model_list.c, which tools/build/write_model_list.sh writes from the
 * Makefile's MODELS): an entry each, the first the default; no model names a registry symbol here. */
extern const struct model_entry *const model_list[];
extern const uint32_t model_list_count;

const struct model_entry *model_registry_find(const char *model_name);
/* The table of the model a pack's header names, or NULL for a model this build does not carry. It reads at
 * most PACK_MODEL_NAME_CAPACITY bytes of model_name: a NULL name, or one with no NUL among them, finds none. */
const struct model_program_operations *
model_registry_program(const char *model_name);
/* The entry of a model folder (--model's name), or NULL for a folder this build does not carry. */
const struct model_entry *model_registry_named(const char *folder_name);
/* The build's default model, model_list[0]; NULL in a build of no model. */
const struct model_entry *model_registry_default(void);
/* The prompt format of an entry's checkpoint (its one served checkpoint, [0]), or NULL for a NULL entry,
 * one without checkpoints or one whose format the build does not carry (model_registry_check refuses that build) */
const struct model_prompt_format *
model_registry_format(const struct model_entry *entry);
/* Once at start: every entry of count has a descriptor and a program table, an options table (when it has one: a
 * model without one serves no command line, which the cli refuses) holds every table and call the cli reads, and
 * its folder and pack model names are non-empty, shorter than PACK_MODEL_NAME_CAPACITY and each of them unique; else
 * one error line naming the first entry that is not, and STATUS_INVALID_ARGUMENT. model_registry_check checks the
 * build's list. */
MUST_CHECK result_status model_registry_check_list(
	const struct model_entry *const *entries, uint32_t count);
MUST_CHECK result_status model_registry_check(void);
/* Once at start, in model_registry_check: every format of the list has a non-empty name, unique, its render and its
 * end of reasoning, and efforts within MODEL_PROMPT_MOST_EFFORT; every checkpoint of entries names a format of the
 * list; else one error line naming the first that does not, and STATUS_INVALID_ARGUMENT. */
MUST_CHECK result_status model_registry_check_formats(
	const struct model_entry *const *entries, uint32_t count,
	const struct model_prompt_format *const *formats,
	uint32_t format_count);
/* Once at start, in model_registry_check: every pre-tokenizer of the list has its check and its segment encoder, class
 * bits of its kind's only (from TOKENIZER_CLASS_KIND_FIRST on) and a tables kind no other has; else one error line
 * naming the first that does not, and STATUS_INVALID_ARGUMENT. */
MUST_CHECK result_status model_registry_check_pretokenizers(
	const struct pretokenizer *const *pretokenizers, uint32_t count);

struct model_instance {
	const struct model_entry *model;
	const struct model_program_operations *operations;
	const char *map_path;
};

/* The instance of the model the open pack names, its table not yet taken */
void model_instance_bind(const struct pack_record *pack, const char *map_path,
			 struct model_instance *instance_out);

/* The checkpoint of model that lists a pack of this header digest and size, or NULL: a pack states no checkpoint, its
 * digest is what names it. First users: model_registry_select, the command line's snapshot source. */
const struct model_checkpoint *
model_registry_checkpoint(const struct model_entry *model,
			  uint64_t header_digest, uint64_t file_byte_count);
/* At pack open: the instance's model must be the chosen one (--model's when is_named, else the build's default) when
 * the pack names a model this build carries, and the pack's checkpoint (model_registry_checkpoint's, which a startup
 * line then names; [0] for a pack no checkpoint lists, as a map's) must name the format the run took before the pack
 * opened, model_registry_format(chosen); else one line naming both, and who chose, and STATUS_INVALID_ARGUMENT. A
 * pack of a model the build does not carry keeps the refusal of its later steps. */
MUST_CHECK result_status model_registry_select(
	const struct model_entry *chosen, bool is_named,
	const struct model_instance *instance, const struct pack_record *pack);
/* model_registry_select's format rule: checkpoint of model (below its count) names model_registry_format(chosen)'s
 * format; else one line naming both and STATUS_INVALID_ARGUMENT */
MUST_CHECK result_status model_registry_checkpoint_check(
	const struct model_entry *chosen, const struct model_entry *model,
	uint32_t checkpoint);

MUST_CHECK result_status model_instance_map_check(
	const struct model_instance *instance, const struct pack_record *pack,
	const char *tables, uint64_t table_byte_count,
	struct exl3_map_admission admission, uint32_t tc_ranks,
	uint32_t rotation);

#endif
