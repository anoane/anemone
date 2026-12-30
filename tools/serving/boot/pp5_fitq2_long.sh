#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# PP5_FITQ2 for long prompts and few users: the fast setting, and more cards read a prompt at the same time. Fewer sessions; answers can change.
#   bash pp5_fitq2_long.sh print | serve | unit      sudo bash pp5_fitq2_long.sh install | remove      (boot.env holds the paths)
. "$(dirname "$0")/boot_common.sh"
preset_main pp5_fitq2 0 long "${1:-print}"
