/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_snapshot.c: contract in ds41f_snapshot.h. */
#include "ds41f_snapshot.h"

#include <stdio.h>
#include <string.h>

#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/engram/ds41f_engram_rows_records.h"

#define MOST_NUMBER_DIGITS 9u
#define DECIMAL_BASE 10u

/* The groups in the order they run. */
enum ds41f_unit_group {
	GROUP_VISION,
	GROUP_EMBEDDING,
	GROUP_LAYER,
	GROUP_HEAD,
	GROUP_DRAFT,
	GROUP_COUNT
};

/* The rest of a name not yet read. */
struct rest {
	const char *text;
	uint32_t count;
};

static bool take_word(struct rest *rest, const char *word)
{
	const uint32_t length = (uint32_t)strlen(word);
	if (rest->count < length || memcmp(rest->text, word, length) != 0)
		return false;
	rest->text += length;
	rest->count -= length;
	return true;
}

static bool is_word(struct rest rest, const char *word)
{
	return take_word(&rest, word) && rest.count == 0;
}

/* A number as a name writes it, no leading zero, and the dot behind it. */
static bool take_number(struct rest *rest, uint32_t *number_out)
{
	uint32_t number = 0, digits = 0;
	while (digits < rest->count && rest->text[digits] >= '0' &&
	       rest->text[digits] <= '9' && digits <= MOST_NUMBER_DIGITS)
		number = number * DECIMAL_BASE +
			 (uint32_t)(rest->text[digits++] - '0');
	if (digits == 0 || digits > MOST_NUMBER_DIGITS ||
	    digits == rest->count || rest->text[digits] != '.' ||
	    (digits > 1u && rest->text[0] == '0'))
		return false;
	rest->text += digits + 1u;
	rest->count -= digits + 1u;
	*number_out = number;
	return true;
}

static struct snapshot_place ds41f_place(const char *name,
					 uint32_t name_byte_count)
{
	static const char *const image_words[] = { "image_start", "image_end",
						   "image_newline" };
	const struct snapshot_place none = { .role = SNAPSHOT_NO_ROLE };
	struct rest rest = { .text = name, .count = name_byte_count };
	struct snapshot_place place = { .role = SNAPSHOT_STAGE };
	for (size_t word = 0;
	     word < sizeof(image_words) / sizeof(image_words[0]); word++)
		if (is_word(rest, image_words[word]))
			return place;
	if (take_word(&rest, "vision.") || take_word(&rest, "aligner."))
		return place;
	if (is_word(rest, "embed.weight")) {
		place.group = GROUP_EMBEDDING;
		return place;
	}
	if (is_word(rest, "norm.weight") || take_word(&rest, "head.")) {
		place.group = GROUP_HEAD;
		return place;
	}
	place.group = take_word(&rest, "layers.") ? GROUP_LAYER : GROUP_DRAFT;
	if ((place.group == GROUP_DRAFT && !take_word(&rest, "mtp.")) ||
	    !take_number(&rest, &place.block))
		return none;
	if (place.group == GROUP_LAYER && is_word(rest, "engram.embed.weight"))
		place.role = SNAPSHOT_TABLE_VALUES;
	else if (place.group == GROUP_LAYER &&
		 is_word(rest, "engram.embed.scale"))
		place.role = SNAPSHOT_TABLE_SCALES;
	else if (take_word(&rest, "ffn.experts."))
		place.role = take_number(&rest, &place.expert) ?
				     SNAPSHOT_EXPERT :
				     SNAPSHOT_NO_ROLE;
	return place;
}

/* The matrices beside the routed experts that a folder has in its codes, under the names of their own: of a layer, and
 * outside the layers. */
static bool is_dense_matrix(struct rest rest)
{
	static const char *const globals[] = { "embed.weight", "head.weight" };
	static const char *const matrices[] = { "attn.wq_a.weight",
						"attn.wq_b.weight",
						"attn.wkv.weight",
						"attn.wo_a.weight",
						"attn.wo_b.weight",
						"attn.indexer.wq_b.weight",
						"attn.indexer.wk.weight",
						"ffn.shared_experts.w1.weight",
						"ffn.shared_experts.w2.weight",
						"ffn.shared_experts.w3.weight",
						"engram.wkv.weight" };
	uint32_t layer = 0;
	bool is_known = false;
	for (size_t at = 0; at < sizeof(globals) / sizeof(globals[0]); at++)
		is_known = is_known || is_word(rest, globals[at]);
	if (is_known || !take_word(&rest, "layers.") ||
	    !take_number(&rest, &layer))
		return is_known;
	for (size_t at = 0; at < sizeof(matrices) / sizeof(matrices[0]); at++)
		is_known = is_known || is_word(rest, matrices[at]);
	return is_known;
}

/* The routed experts, "layers.L.ffn.experts.E.w1.weight" and its siblings: w1 and w3 are the halves of the record
 * gate_up, in this order, w2 is down. Then the dense matrices, each a record of its name, a shared expert's bound to
 * each other, and the n-gram tables, whose rows a pack keeps as "layers.L.engram.embed.rows". Every other tensor is the
 * original's. */
static bool ds41f_fitq2_place(const char *name, uint32_t name_byte_count,
			      struct fitq2_source *source_out)
{
	struct rest rest = { .text = name, .count = name_byte_count };
	uint32_t layer = 0, expert = 0;
	if (is_dense_matrix(rest) &&
	    name_byte_count < sizeof(source_out->record)) {
		(void)snprintf(source_out->record, sizeof(source_out->record),
			       "%.*s", (int)name_byte_count, name);
		source_out->first_output = 0;
		source_out->sign_group = FITQ2_OWN_SIGNS;
		source_out->is_bound = take_word(&rest, "layers.") &&
				       take_number(&rest, &layer) &&
				       take_word(&rest, "ffn.shared_experts.");
		return true;
	}
	if (!take_word(&rest, "layers.") || !take_number(&rest, &layer))
		return false;
	if (is_word(rest, DS41F_ENGRAM_ROWS_NAME)) {
		(void)snprintf(source_out->record, sizeof(source_out->record),
			       "layers.%u.engram.embed.weight", layer);
		source_out->first_output = 0;
		source_out->sign_group = FITQ2_OWN_SIGNS;
		return true;
	}
	if (!take_word(&rest, "ffn.experts.") || !take_number(&rest, &expert))
		return false;
	const bool is_down = is_word(rest, "w2.weight"),
		   is_up = is_word(rest, "w3.weight");
	if (!is_down && !is_up && !is_word(rest, "w1.weight"))
		return false;
	(void)snprintf(source_out->record, sizeof(source_out->record),
		       "layers.%u.ffn.experts.%u.%s", layer, expert,
		       is_down ? "down" : "gate_up");
	source_out->first_output = is_up ? DS41F_EXPERT_INNER : 0u;
	/* a layer's gate and up products read its rows once, turned by the first expert's signs */
	source_out->sign_group = is_down ? FITQ2_OWN_SIGNS : layer;
	return true;
}

const struct model_snapshot ds41f_snapshot = {
	.pack = { .pack_name = DS41F_MODEL_NAME,
		  .group_count = GROUP_COUNT,
		  .layer_group = GROUP_LAYER,
		  .place = ds41f_place },
	.engram = { .object = "text_config",
		    .layers = "engram_layer_ids",
		    .row_counts = "engram_num_embeddings",
		    .lookback = "engram_max_ngram_size",
		    .head_count = "engram_n_heads",
		    .head_bytes = "engram_head_dim",
		    .smallest_range = "engram_vocab_size",
		    .pad_token = "engram_pad_token_id",
		    .compressed_size = "engram_compressed_vocab_size" },
	.fitq2 = { .model_type = DS41F_CONFIG_MODEL_TYPE,
		   .experts = { .module = "ffn.experts",
				.layers = DS41F_LAYERS,
				.per_layer = DS41F_EXPERTS,
				.hidden = DS41F_HIDDEN,
				.inner = DS41F_EXPERT_INNER },
		   .place = ds41f_fitq2_place }
};
