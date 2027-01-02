<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Axis table

Generated from `tools/cli/axes.json` (the engine's sections) and `tools/models/deepseek_v41_flash/cli/axes.json` (the model's) by `tools/cli/generate_axes.py`.
Registry SHA256: `3624e1074c21606080162228b98ba4f4219ba0ba425bd6a3a90fe7ccb18f425b` (engine), `38d674850e788193281739a2d974bf6627927134a42fb0fd05dcab899ccbd495` (model).

The four selectors apply to generate, serve and capture. Capture runs one session and refuses multiple. There are no selectable names or aliases.

| Axis | Values | Meaning |
| --- | --- | --- |
| `--category` | code / prose / structured / vision / balanced | Workload kind; balanced is beneficial across the applicable measured workloads. Scope and missing mixed-user gates remain explicit per strategy. |
| `--exactness` | exact / balanced / fast | Exact requires the pinned original arithmetic, state, sampling and execution contracts. Balanced admits scoped zero-added-error or empirically established noise; fast also permits a separately qualified accuracy/speed tradeoff. Identical admitted non-lossy balanced plans are available at fast without adding arithmetic changes. No noise tolerance is inferred. |
| `--concurrency` | single / multiple / balanced | C1 workload, separately qualified C2-C8 workloads, or a measured compromise across both; this selector is not session_slots or a numeric batch size. |
| `--focus` | balanced / ttft / decode / prefill | Measured compromise, first-token latency, decode rate, or prefill rate. |

Each model's GPU splits, their knob sets and routes, the tiers' error classes and the evidence: [DeepSeek-V4.1-Flash](../models/deepseek_v41_flash/cli/AXES.md).
