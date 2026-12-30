#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# TP4_FITQ2 on four CMP 170HX with --exactness=fast: long prompts are read faster, answers can change.
#   bash tp4_fitq2_fast.sh print | serve | unit      sudo bash tp4_fitq2_fast.sh install | remove      (boot.env holds the paths)
. "$(dirname "$0")/boot_common.sh"
preset_main tp4_fitq2 0 1 "${1:-print}"
