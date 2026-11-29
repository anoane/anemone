/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's TP exchange instance (ds41f_tp_exchange.cu): its module and its phase protocol. */
#ifndef DS41F_TP_EXCHANGE_PHASES_H
#define DS41F_TP_EXCHANGE_PHASES_H

#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "engine/library/tensor_parallel/tp_exchange_records.h"

#define DS41F_MODULE_TP_EXCHANGE "ds41f_tp_exchange"
/* Phases a layer: an exchange's layer argument is 8 l + 2 + 2 h, h the half of split_overlap's chunk (0 without it),
 * its pipeline's gathers at 8 l + 0, 1 and 5, each where no other exchange of its channel runs beside it, and its
 * layer count DS41F_TP_EXCHANGE_PHASES for every exchange of every program, so a region's phases keep increasing. */
#define DS41F_TP_EXCHANGE_LAYER_PHASES 8u
#define DS41F_TP_EXCHANGE_PHASES (DS41F_TP_EXCHANGE_LAYER_PHASES * DS41F_LAYERS)
RECORD_HOLDS(DS41F_TP_EXCHANGE_PHASES <= TP_EXCHANGE_MOST_PHASES);

#endif
