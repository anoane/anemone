#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# PP5_FITQ2 with the faster arithmetic for prompts: long prompts are read faster, answers can change.
#   bash pp5_fitq2_fast.sh print | serve | unit      sudo bash pp5_fitq2_fast.sh install | remove      (boot.env holds the paths)
. "$(dirname "$0")/boot_common.sh"
preset_main pp5_fitq2 0 1 "${1:-print}"
