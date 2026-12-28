/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <string.h>

#include "engine/formats/exl3/exl3_layer_widths.h"
#include "engine/formats/weights/exl3_storage.h"

#define MASK_WORD_BITS 64u

_Static_assert(EXL3_FITQ2_PLAIN8 - EXL3_FITQ2_FQ0P5 + 1u ==
		       EXL3_LAYER_JOB_WIDTHS,
	       "a layer may hold every pair of the format's widths");
_Static_assert(EXL3_LAYER_WIDTH_PAIRS - 1u <= UINT8_MAX,
	       "an expert's place has eight bits");

bool exl3_layer_widths_add(struct exl3_layer_widths *widths, uint32_t expert,
			   struct exl3_width_pair pair)
{
	const uint32_t most = widths->is_width_a_job ? EXL3_LAYER_WIDTH_PAIRS :
						       EXL3_LAYER_GROUP_PAIRS;
	uint32_t place = 0;
	while (place < widths->pair_count &&
	       (widths->pairs[place].gate_up != pair.gate_up ||
		widths->pairs[place].down != pair.down))
		place++;
	if (expert >= EXL3_LAYER_MOST_EXPERTS || place == most)
		return false;
	if (place == widths->pair_count) {
		widths->pairs[place] = pair;
		widths->pair_count++;
	}
	widths->pair_of[expert] = (uint8_t)place;
	return true;
}

void exl3_layer_widths_mask(const struct exl3_layer_widths *widths,
			    uint32_t pair, uint64_t *mask, uint32_t words)
{
	memset(mask, 0, words * sizeof(*mask));
	for (uint32_t expert = 0; expert < EXL3_LAYER_MOST_EXPERTS &&
				  expert / MASK_WORD_BITS < words;
	     expert++)
		if (widths->pair_of[expert] == pair)
			mask[expert / MASK_WORD_BITS] |=
				(uint64_t)1u << (expert % MASK_WORD_BITS);
}

/* by their bits: a stored half width is a larger number than the next whole one's, but the widths a job names (FITQ2's)
 * are in order as stored */
static uint32_t narrower(const struct exl3_layer_widths *widths, uint32_t one,
			 uint32_t other)
{
	const bool is_less = widths->is_width_a_job ?
				     other < one :
				     exl3_bits_x2(other) < exl3_bits_x2(one);
	return is_less ? other : one;
}

struct exl3_width_pair
exl3_layer_widths_least(const struct exl3_layer_widths *widths)
{
	struct exl3_width_pair least = widths->pairs[0];
	for (uint32_t pair = 1; pair < widths->pair_count; pair++) {
		least.gate_up = narrower(widths, least.gate_up,
					 widths->pairs[pair].gate_up);
		least.down =
			narrower(widths, least.down, widths->pairs[pair].down);
	}
	return least;
}

bool exl3_layer_widths_equal(const struct exl3_layer_widths *one,
			     const struct exl3_layer_widths *other)
{
	bool equal =
		one->pair_count == other->pair_count &&
		one->is_width_a_job == other->is_width_a_job &&
		memcmp(one->pair_of, other->pair_of, sizeof(one->pair_of)) == 0;
	for (uint32_t pair = 0; equal && pair < one->pair_count; pair++)
		equal = equal &&
			one->pairs[pair].gate_up ==
				other->pairs[pair].gate_up &&
			one->pairs[pair].down == other->pairs[pair].down;
	return equal;
}
