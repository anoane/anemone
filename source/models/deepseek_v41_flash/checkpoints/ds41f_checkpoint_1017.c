/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_checkpoint_1017.c: checkpoint 1017's established EXL3 packs, the table the descriptor model reads
 * (ds41f_model.c).
 */
#include "ds41f_checkpoint_1017.h"

#include "engine/formats/exl3/exl3_descriptor.h"

const struct exl3_established_pack
	ds41f_1017_established_packs[DS41F_1017_ESTABLISHED_PACK_COUNT] =
		DS41F_1017_ESTABLISHED_EXL3_PACKS;
