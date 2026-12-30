#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# TP4_FITQ2 on four CMP 170HX, a free RTX PRO 6000 helps to read prompts: the same answers as without it.
#   bash tp4_fitq2_pro.sh print | serve | unit      sudo bash tp4_fitq2_pro.sh install | remove      (boot.env holds the paths)
. "$(dirname "$0")/boot_common.sh"
preset_main tp4_fitq2 1 0 "${1:-print}"
