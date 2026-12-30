#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# PP5_FITQ2 on four CMP 170HX and an RTX PRO 6000 that holds layers too: the most sessions, for many users.
#   bash pp5_fitq2.sh print | serve | unit      sudo bash pp5_fitq2.sh install | remove      (boot.env holds the paths)
. "$(dirname "$0")/boot_common.sh"
preset_main pp5_fitq2 0 0 "${1:-print}"
