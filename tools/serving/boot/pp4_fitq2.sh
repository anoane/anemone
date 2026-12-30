#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# PP4_FITQ2 on four CMP 170HX, whole layers on each card: more sessions, and writers are held up less by prompts.
#   bash pp4_fitq2.sh print | serve | unit      sudo bash pp4_fitq2.sh install | remove      (boot.env holds the paths)
. "$(dirname "$0")/boot_common.sh"
preset_main pp4_fitq2 0 0 "${1:-print}"
