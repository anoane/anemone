#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# TP4_FITQ2 on four CMP 170HX, the usual answers: one user or a few, the fastest writing on these cards.
#   bash tp4_fitq2.sh print | serve | unit      sudo bash tp4_fitq2.sh install | remove      (boot.env holds the paths)
. "$(dirname "$0")/boot_common.sh"
preset_main tp4_fitq2 0 0 "${1:-print}"
