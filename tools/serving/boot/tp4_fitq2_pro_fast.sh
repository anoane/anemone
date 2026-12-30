#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# TP4_FITQ2 with the RTX PRO 6000 and --exactness=fast: the fastest prompts Anemone has, answers can change.
#   bash tp4_fitq2_pro_fast.sh print | serve | unit      sudo bash tp4_fitq2_pro_fast.sh install | remove      (boot.env holds the paths)
. "$(dirname "$0")/boot_common.sh"
preset_main tp4_fitq2 1 1 "${1:-print}"
