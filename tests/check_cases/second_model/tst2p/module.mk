# SPDX-License-Identifier: AGPL-3.0-or-later
# self_test's planted second model: its one file includes a header of the build's first model, which the layering
# refuses (L2) when this folder is read as a model folder (layering_lint.py --model-folder).
models/tst2p_REQUIRES := models
MODEL_PREFIX_tst2p := tst2p
