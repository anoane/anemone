/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ds41f_snapshot.h: which unit each tensor of a published checkpoint belongs to, as the converter's pack_units.py has
 * it (MODEL_UNIT_GROUPS), and config.json's names for the settings of the n-gram tables. */
#ifndef DS41F_SNAPSHOT_H
#define DS41F_SNAPSHOT_H

#include "models/model_snapshot.h"

extern const struct model_snapshot ds41f_snapshot;

#endif
