/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The model's instances of the generic cone products (ds41f_dense_linear.cu, ds41f_trunk_relaxed.cu): their modules
 * and their prefill cone, whose layers are the decoder layers. The instances compile the cone's first layer in; the
 * builders pass the same range to the hosts' checks. */
#ifndef DS41F_LINEAR_RECORDS_H
#define DS41F_LINEAR_RECORDS_H

#include "models/deepseek_v41_flash/ds41f_geometry.h"

#define DS41F_MODULE_DENSE_LINEAR "ds41f_dense_linear"
#define DS41F_MODULE_TRUNK_RELAXED "ds41f_trunk_relaxed"
#define DS41F_CONE_FIRST_LAYER DS41F_DECODER_FIRST_LAYER
#define DS41F_CONE_LAYER_COUNT (DS41F_LAYERS - DS41F_DECODER_FIRST_LAYER)

#endif
