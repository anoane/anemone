/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_checkpoint_1017.h: checkpoint 1017 of DeepSeek-V4.1-Flash: the EXL3 packs whose quality is established without
 * a descriptor beside them (exl3_descriptor.h).
 */
#ifndef DS41F_CHECKPOINT_1017_H
#define DS41F_CHECKPOINT_1017_H

#include <stdint.h>

#include "engine/formats/exl3/exl3_descriptor.h"

/* The EXL3 packs whose quality is established without a descriptor beside them (exl3_descriptor.h), by what the pack
 * carries: TP4_EXL3's default 2.9 bpw map, its pack's header digest and size as P1's rebuilt map's descriptor b0612d2f
 * records them (EXL3_FLEXIBILITY_DESIGN.md 3a') */
#define DS41F_1017_EXL3_29_SOURCE \
	"LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw @ 0be63c33"
#define DS41F_1017_EXL3_29_HEADER_DIGEST UINT64_C(17897322250946657769)
#define DS41F_1017_EXL3_29_BYTES UINT64_C(424522379264)
#define DS41F_1017_ESTABLISHED_EXL3_PACKS                         \
	{                                                         \
		{                                                 \
			DS41F_1017_EXL3_29_SOURCE,                \
				DS41F_1017_EXL3_29_HEADER_DIGEST, \
				DS41F_1017_EXL3_29_BYTES          \
		}                                                 \
	}
#define DS41F_1017_ESTABLISHED_PACK_COUNT \
	1u /* the entries of DS41F_1017_ESTABLISHED_EXL3_PACKS */
extern const struct exl3_established_pack
	ds41f_1017_established_packs[DS41F_1017_ESTABLISHED_PACK_COUNT];

#endif
