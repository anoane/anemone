<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Documentation

| Guide | Contents |
| --- | --- |
| [Build](../BUILD.md) | Linux toolchain, source-only build and native checks. |
| [Install](../INSTALL.md) | Prepared models, deployment, authentication and HTTP requests. |
| [FITQ 2.0 presets](PRESETS.md) | The ten ways to start checkpoint 1214 with a FITQ 2.0 folder: a boot script for each, what fast switches, speed at every prompt length and user count, quality. |
| [Engines](ENGINES.md) | Anemone beside TensorFold on the same four cards and beside MoNaiZi-170HX on the same five, at 150 W: every prompt length, every number of users, MIA, Fraser, quality and full commands |
| [Four cards at 250 W](POWER.md) | The four-card FITQ 2.0 presets at 150 W and 250 W a card: speed, clock, draw, temperature, quality, with every server's command. |
| [Benchmark commands](BENCHMARK_COMMANDS.md) | The full command of the server behind every table of v0.0.24-beta, as the runs wrote it down |
| [Server profiles](models/deepseek_v41_flash/SERVER_PROFILES.md) | Original exact, original balanced and EXL3 balanced; all 169 serve option spellings. |
| [Prometheus metrics](METRICS.md) | Optional endpoint, authentication policy, metric families and label keys. |
| [User manual](USAGE.md) | Commands, HTTP API, sampling, sessions, advanced knobs and client templates. |
| [Serving manual](models/deepseek_v41_flash/SERVING.md) | DeepSeek-V4.1-Flash's placements, quick starts, per-split axis values, own knobs, recipes and compact serve-flag reference. |
| [Model files](models/deepseek_v41_flash/MODEL_FILES.md) | Every file format and sidecar: what it is for, its size, how it is made and when it is needed. |
| [Model data](models/deepseek_v41_flash/MODEL_DATA.md) | Hugging Face revisions, input manifests, tokenizer, pack and EXL3-map preparation. |
| [Measurement history](HISTORY.md) | Earlier README tables by release and checkpoint, with commands, test conditions and comparisons. |
| [Full comparison matrix](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md) | All component/benchmark/profile rows and dated comparisons. |
| [Benchmark methods](models/deepseek_v41_flash/results/BENCHMARKS.md) | Rates, sample counts, qualification limits and implementation citations. |
| [Golden metrics](models/deepseek_v41_flash/results/GOLDEN_METRICS.md) | Current unmeasured scope and clearly dated measured quality. |
| [Development](DEVELOPMENT.md) | Source layout, generators and optional checks. |
| [Credits](CREDITS.md) | Community acknowledgements, reference projects and PR contributors. |
| [Style](STYLE.md) | C/CUDA source conventions. |
| [Validation](VALIDATION.md) | Build proof and the limits of recorded tests. |

The public tree contains current guides and curated numerical results. Private
operator handoffs, development diaries, process logs and duplicate historical
Markdown are archived separately. Measured comparisons keep their dates,
source/binary identities and limitations; removing notebooks does not turn
missing or failed tests into passes.
