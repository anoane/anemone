/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* A generic unit that includes a model's numbers: the compile-time firewall refuses it (self_test). */
#include "models/deepseek_v41_flash/ds41f_geometry.h"

int generic_unit_layers(void);
int generic_unit_layers(void)
{
	return (int)DS41F_LAYERS;
}
