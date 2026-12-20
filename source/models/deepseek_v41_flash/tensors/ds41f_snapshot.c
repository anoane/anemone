/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_snapshot.c: contract in ds41f_snapshot.h. */
#include "ds41f_snapshot.h"

#include <string.h>

#include "models/deepseek_v41_flash/ds41f_geometry.h"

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
		    .compressed_size = "engram_compressed_vocab_size" }
};
