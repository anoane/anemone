<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Anemone user manual

**Checkpoints.** Every measurement in this manual (speeds, session counts, fits, quality figures and
receipts) is checkpoint 1017's (DeepSeek-V4.1-Flash-1017) unless it names checkpoint 1214. Since v0.0.14-beta
checkpoint 1214 is served on PP5 and TP4_FITQ: its speeds and quality are in the [README](../README.md#quality-on-checkpoint-1214)
and in [GOLDEN_METRICS.md](models/deepseek_v41_flash/results/GOLDEN_METRICS.md).

The owner recommends running `anemone autotune` once before serving, and again
after hardware changes. Engine-native preparation copies replicas, tunes load
and Engram I/O separately and saves a profile that later starts automatically
reload. See [storage preparation](user/STORAGE_PROFILE.md) for real token-ID inputs, bounded/resumable
leases and required native qualification before activating a candidate. Startup
never runs this work implicitly. The Engram stage replays real prompts as token
ids (`--tokens`): make them from the prompts of the public golden dataset
([anoane/anemone-ds41f1017-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden)),
one messages file a prompt, with `tools/models/deepseek_v41_flash/measure/engram_trace tokenize`; without
`--tokens`, `anemone autotune PACK` skips that stage and names it.

See [the release notes](../RELEASE_NOTES.md) for each release's changes and limits, and their [measured scope](../RELEASE_NOTES.md#measured-scope) (the v0.0.2-alpha section's: the comparison tables keep their 6 November measurements) for the verified benchmark scope and explicit deferred work; [the matrix](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md) preserves dated results and individual dispositions.

For **v0.0.9-beta** setup and the three release serve recipes, use
[SERVER_PROFILES.md](models/deepseek_v41_flash/SERVER_PROFILES.md). It maps the serve options of the dated
6 November version source `6b9e276fe4da6750be46c874e5fb5c0ee2a46871` to that
parser's defaults and resolved profile values, adds `--metrics`, and marks `C` the
rows that give the current parser's values; later options (Engram, storage,
Messages and others) are documented below and in [the knob catalogue](../tools/cli/KNOBS.md).
Its command arrays passed the v0.0.9-beta parser at source
`587896d9a3560c479ee797d009fc86461a7cbf6b`. The detailed definitions and dated
example receipts below retain their original numerical-engine epoch; current
GPU execution results are in [the comparison matrix](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md).

**6 November 2026 post-merge refresh.** This manual describes `engine_batch` main **69d4d967880fb39c9ed3f82bf646f95149374d04**, distributed as **the 6 November 2026 build**. Stable-prefix prefill, session forks, all four axes and order3 are now main options. Copy32, snapshot v5, TP5 and M25 remain branch work, as do explicitly pending O selectors. [Section 15](models/deepseek_v41_flash/SERVING.md#15-compact-serve-flag-reference) is the compact reference for every accepted serve flag.

The implementation is authoritative. Validation receipts remain in the documentation packet; source filenames below are plain references where a location-bound hyperlink would fail after moving this file from the source root to docs/. In particular, an option being recognized is different from its selected placement, model, CUDA program and memory plan being admitted. Every executable Anemone example below has a receipt in evidence/examples.json. The clean release rebuild is byte-identical to the 6 November 2026 build. Positive checks use its unchanged axis resolver, parser and early startup policy with one early return before model files, sockets or the CUDA backend; negative checks also run the actual shipped 6 November 2026 binary. The additional parsed data files are the public numeric calibration fixture and the public eight-ID prompt fixture; credential files were not read. They establish syntax, option interactions checked there and resolved defaults; they do not establish GPU residency, numerical equivalence, HTTP client compatibility or throughput. Refused examples retain the binary's own refusal. No inference or GPU job was run for this manual.

`anemone` in the examples means this snapshot's binary. Run from a directory containing `messages.json`, `tokenizer.bin`, and either `model.exl3map` or `original.anemone`, or substitute your absolute paths. These are explicit path placeholders, not downloads or files created by the example. `tokenizer.bin` is Anemone's prepared tokenizer tables, not an arbitrary Hugging Face tokenizer JSON. `model.exl3map` is a valid prepared EXL3 map with its referenced files present; `original.anemone` is the original-weight pack. The local parser checks use these literal path arguments without loading them.

## Table of contents

- [1. What Anemone is](#1-what-anemone-is)
- [2. Hardware and placement](#2-hardware-and-placement)
  - [2.1 The five-card machine](#21-the-five-card-machine)
- [3. Weight formats and prepared inputs](#3-weight-formats-and-prepared-inputs)
  - [3.1 EXL3 weights](#31-exl3-weights)
  - [3.2 Original FP8 / FP4 weights](#32-original-fp8--fp4-weights)
  - [3.3 Messages and model identity](#33-messages-and-model-identity)
  - [3.4 Weight family and model folder](#34-weight-family-and-model-folder)
- [4. Building from source](#4-building-from-source)
- [6. The HTTP API](#6-the-http-api)
  - [6.1 Transport, endpoints and authentication](#61-transport-endpoints-and-authentication)
  - [6.2 Chat Completions and streaming](#62-chat-completions-and-streaming)
  - [6.3 Stateless Responses](#63-stateless-responses)
  - [6.4 Tools and their results](#64-tools-and-their-results)
  - [6.5 Session identity and cache isolation](#65-session-identity-and-cache-isolation)
  - [6.6 Stable prefixes, session forks and parent hints](#66-stable-prefixes-session-forks-and-parent-hints)
  - [6.7 pi configuration](#67-pi-configuration)
  - [6.8 Codex CLI configuration](#68-codex-cli-configuration)
- [7. Four-axis configuration](#7-four-axis-configuration)
  - [7.1 Availability and meanings](#71-availability-and-meanings)
  - [7.2 Partial selections and explicit overrides](#72-partial-selections-and-explicit-overrides)
  - [7.3 Pinned tuple map and limits](#73-pinned-tuple-map-and-limits)
  - [7.4 Mapping individual knobs](#74-mapping-individual-knobs)
  - [7.5 Native help and held tuples](#75-native-help-and-held-tuples)
- [8. Every knob, grouped by subsystem](#8-every-knob-grouped-by-subsystem)
  - [8.1. Loader and turbo replicas](#81-loader-and-turbo-replicas)
  - [8.2. Memory, slots, context and 1M](#82-memory-slots-context-and-1m)
  - [8.3. Prefill and chunk planning](#83-prefill-and-chunk-planning)
  - [8.4. Decode and scheduling](#84-decode-and-scheduling)
  - [8.5. Draft and speculative policy](#85-draft-and-speculative-policy)
  - [8.6. Attention, index and Engram](#86-attention-index-and-engram)
  - [8.7. MoE and expert products](#87-moe-and-expert-products)
  - [8.8. Tensor transport, graphs and overlap](#88-tensor-transport-graphs-and-overlap)
  - [8.9. Precision, exactness, head and dense forms](#89-precision-exactness-head-and-dense-forms)
  - [8.10. Cache, prefix reuse and snapshots](#810-cache-prefix-reuse-and-snapshots)
  - [8.11. HTTP server, authentication and queues](#811-http-server-authentication-and-queues)
  - [8.12. Sampling, output and template controls](#812-sampling-output-and-template-controls)
  - [8.13. Logging, profiling and diagnostic dumps](#813-logging-profiling-and-diagnostic-dumps)
  - [8.14. Original weights and PRO arithmetic](#814-original-weights-and-pro-arithmetic)
  - [8.15. Axes and branch feature boundaries](#815-axes-and-branch-feature-boundaries)
  - [8.16. Environment variables, debugging and sanitizers](#816-environment-variables-debugging-and-sanitizers)
- [10. Precision words and how to compare results](#10-precision-words-and-how-to-compare-results)
  - [10.1 Teacher-forced logits: `anemone capture`](#101-teacher-forced-logits-anemone-capture)
- [11. Monitoring, logs and receipts](#11-monitoring-logs-and-receipts)
- [12. Troubleshooting](#12-troubleshooting)
  - [12.1 Out of memory at 1M](#121-out-of-memory-at-1m)
  - [12.2 Boot failures and unsupported combinations](#122-boot-failures-and-unsupported-combinations)
  - [12.3 CLI refusal examples](#123-cli-refusal-examples)
  - [12.4 Safe recovery and reproduction](#124-safe-recovery-and-reproduction)
- [13. Source map, version boundaries and example evidence](#13-source-map-version-boundaries-and-example-evidence)
- [14. Alphabetical knob index](#14-alphabetical-knob-index)
- [DeepSeek-V4.1-Flash: its placements, quick starts, per-split values, own knobs, recipes and compact serve-flag reference (SERVING.md)](models/deepseek_v41_flash/SERVING.md)

## 1. What Anemone is

Anemone is a native C11/CUDA inference and serving engine for DeepSeek-V4.1-Flash. Its prepared pack/map, fixed model geometry, tokenizer, chat template, draft model, placement planner and CUDA programs work together. It is not a general loader for arbitrary model architectures. The same engine can load weights for inspection, generate from a messages file, or serve an OpenAI-compatible HTTP interface. The serving process schedules independent session slots and can reuse eligible prompt state or persist snapshots.

The three primary commands are `load`, `generate` and `serve`. All options precede positional files. Generate normally takes a messages file, tokenizer tables, and one or more copies of the weight source. The generate-only --prompt_token_ids route replaces the messages positional input and requires exactly one weight source; section 9.7 gives its public reference fixture. Serve takes tokenizer tables and weight copies. Load takes weight copies. Do not supply generate's messages file to serve: it would become the tokenizer argument. The parser does not resolve filenames by extension.

A THIN program verifies one drafting session at a time; it can still have several target rows for speculative verification. A BATCH program combines rows from several verifiers in one step and needs compatible row capacities, verifier counts, draft forms and memory. A wide or full program handles prompt chunks. These are prepared programs with specific shapes, rather than arbitrary row counts created on demand.

## 2. Hardware and placement

### 2.1 The five-card machine

The reference machine has **four CMP 170HX cards** and an **RTX PRO 6000**. The CMPs are GA100, arithmetic class 80, compiled for `sm_80`; the measured machine has 74 SMs and 64 GiB per CMP, on PCIe Gen2 x16. The PRO is Blackwell, **class 120 native**, compiled for **`sm_120a`**, with 96 GiB. The comparison work uses an AMD EPYC 9J14 host. Large host memory matters: the Engram tables alone occupy approximately 188.8 GiB before other host allocations. Storage bandwidth, pinned memory and card-to-host topology all affect startup and runtime. See COMPARISON_MATRIX.md, hardware and Z1 and the `Makefile`.

On the measured machine the CMP backend ordinals are `0,1,3,4` and the PRO is `2`. Thus `--card_order=0,1,3,4,2` puts the PRO last in the five-card order. Without `--card_order` the five-card pipelines find that order by class on any machine of four class-80 cards and one class-120 card. Those are recorded machine-specific backend ordinals. Recheck the engine's card descriptions on another host; do not assume an NVML index or an environment visibility list has the same numbering. TP4_EXL3 automatically selects four class-80 CMPs when card order is omitted. Card ordinals are not PP5 layout indices: layout `card 4` means the fifth selected card.

DeepSeek-V4.1-Flash's placements (2.2) and its native PRO arithmetic policy (2.3): [SERVING.md](models/deepseek_v41_flash/SERVING.md#2-hardware-and-placement).

## 3. Weight formats and prepared inputs

### 3.1 EXL3 weights

The EXL3 route uses routed experts from the pinned **LibertAI 2.9-bpw checkpoint**, together with the original pack's non-expert tensors. Layers 18–22 use K2 and the other main layers use K3. [MODEL_DATA.md](models/deepseek_v41_flash/MODEL_DATA.md) gives the exact repositories, revisions, source hashes and CPU preparation commands. The `.exl3map` reader validates its logical pack extents and digests. Keep the map and its referenced source files together or preserve their expected paths. Turbo replicas can hold receipted flat copies of those logical bytes on other drives.

Four expert parts are the reference partition. Eight parts are a separate order-changing option. The FP32/full-K route and the BF16/TC route use different product, transport and reduction forms. An EXL3 reference result is a reference for that weight/arithmetic family, not official-original-model equivalence. Changing weights is distinct from changing activation or cache arithmetic.

The EXL3 expert kernels are also built for the RTX PRO 6000, for whole (unsharded) matrices: the plain sm_120a modules emulate class 80's sums (`--pro_emulation=1`) and the `_native` modules use the PRO's own, the default. No placement holds EXL3 layers on the PRO yet: TP4_EXL3 runs on four CMPs, and its tensor-parallel products, the relaxed order and the BF16/TC forms stay CMP-only.

### 3.2 Original FP8 / FP4 weights

The original family retains the prepared original FP8 dense and FP4 routed-expert weights and their scales. Use an Anemone original pack, not raw checkpoint shards as positional arguments. The recorded original frontend pack is 517,258,440,704 bytes; the raw prepared file is much larger than the EXL3 expert checkpoint. The loader's digests protect the stored contents; they do not prove arithmetic equivalence between PP5, TP, native PRO and an external inference implementation. R&D log of 5 Nov 2026, original actual-driver capture identity.

Anemone has no main command-line switch that automatically converts original FP8/FP4 weights to EXL3, and no general runtime `--kv_fp8` selector in this snapshot. The existing state includes FP16 window/pool/index representations; proposed packed reference-rounded caches are separate R&D, not an omitted user setting.

### 3.3 Messages and model identity

A minimal generate messages file is a JSON array:

```json
[{"role":"user","content":"Write a Python function that adds two integers."}]
```

The CLI renders this through the model's chat template. The server receives the equivalent array in the HTTP `messages` field. The prepared pack contains the canonical model name. Omit the HTTP `model` field to use that canonical name, or set `--model_alias=anemone` on serve and use `"model":"anemone"` as in this manual's HTTP examples. A different non-null model name receives 404.

### 3.4 Weight family and model folder

Two options name the model instead of the positional files; omitting both keeps the positional form unchanged.

- `--placement=tp4_a4nx` (new in v0.0.10-beta) is GPU split TP4_A4NX: TP4_EXL3's engine, recipes and auto-batching
  on the four CMPs over an A4NX map (codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw, 2.2 bits a weight, 5 sessions of
  1M (v0.0.13-beta; 4 on v0.0.10-beta to v0.0.12-beta) where the 2.9 bpw map fits two, one up to v0.0.18). Choosing the split is the map's opt-in, so `--exl3_unrated_map` is not needed; a
  map without A4NX matrices (the 2.9 bpw map) is refused on it, naming `--placement=tp4_exl3`. It also serves a
  hybrid A4NX map (descriptor `format_version` 3, `original_layers`), such as the 3.0 bpw delta pack
  Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB: its 7 MXFP4 layers run the original routed experts on the
  CMPs, its layers of two widths (w1 and w3 at 2.5 bits, w2 at 3) the tensor-core MoE's split entries
  ([MODEL_DATA.md](models/deepseek_v41_flash/MODEL_DATA.md)); PP5_A4NX takes only a hybrid map whose original layers
  are the PRO's, and every other split refuses one. The 3.0 bpw map takes 221.8 GB of the four CMPs (the 2.2 bpw map
  163.7 GB), cards 1 and 3 the most (58.5 GB of weights each: they hold the 640-column chunks), so at 1M it serves one
  session, and only with `--wide_rows=1024` (at the default 2,048 wide rows not even one fits); at 64K it serves five,
  on thin steps (its BATCH fit holds two). On the 435-case golden corpus at 6 rows (I8X2, full reference) its top-1
  agreement is 96.58 % (2.2 bpw map 93.89 %, TP4_EXL3's 2.9 bpw map 96.20 %), NLL 0.110272 (exact 0.074156), PPL
  1.116582 (1.0368x of exact; 2.2 bpw 1.0996x, 2.9 bpw 1.0446x), KL mean 0.0365; on the 54-case selection 97.17 % (2.2
  bpw 94.31 %, 2.9 bpw 96.81 %), NLL 0.104631 (exact 0.080001, 2.2 bpw 0.159080). Measured on an R&D build
  on 5 December 2026: at 1M
  (`--wide_rows=1024`) it prefills 256K at 3,773 tok/s and 1M at 3,594 tok/s, decodes at 107.5 tok/s after the 1M prompt
  and at 264.9 tok/s at Fraser C1; at 64K (5 sessions, whose step graphs fill cards 1 and 3, so their later segments run
  eager) structured donor decode is 355.7 tok/s at C1 and 352.9 tok/s in all at C8 (thin steps), Fraser C1 239.1 tok/s
  (first token 1,384 ms) and strict cold prefill 3,922 tok/s (the 2.2 bpw map in the same window, 8 sessions on BATCH:
  381.5, 1,005.1, 278.8 and 3,715 tok/s). Its own defaults:
  `--exl3_tc_form=1` (I8X2 decode operands), `--numerics=relaxed` (exact is refused: the split has no reference
  recipe) and, with `--model_dir`, the folder's `a4nx.exl3map`. On the 2.2 bpw map it is fast and lossy against
  TP4_EXL3's 2.9 bpw map:
  on the 435-case golden corpus at 6 rows (full reference, FP16 operands) top-1 93.89 % (2.9 bpw: 96.20 %), NLL
  0.169101, PPL 1.184240 (1.0996x of exact; 2.9 bpw 1.0446x), KL mean 0.0937; its I8X2 operands are within noise of FP16
  operands on the 54-case selection (NLL 0.159080 against 0.159054). Its axis table is TP4_EXL3's on the A4NX map, and
  exactness=exact is held. It is an opt-in split, never another split's default.

- `--placement=tp4_fitq` (new in v0.0.11-beta; R&D, opt-in, lossy, never a default) is GPU split TP4_FITQ:
  TP4_A4NX's
  settings over a FITQ map (FITQ 1.0 routed experts, weight format 7, encoded in tree from the original pack:
  [MODEL_DATA.md](models/deepseek_v41_flash/MODEL_DATA.md)). Choosing the split is the map's opt-in; a map without FITQ
  matrices is refused on it. Its own defaults: `--exl3_tc_moe=1` (the other expert paths refuse a FITQ layer),
  `--exl3_tc_form=1`, `--numerics=relaxed` (exact is refused) and, with `--model_dir`, the folder's `fitq.exl3map`. Its
  axis table is TP4_A4NX's on the FITQ map. The in-tree t3 map (about 2.9 bits a weight, plain squared error) on the
  54-case golden selection at 6 rows: NLL 0.139644 (exact 0.080001), top-1 95.13 % (TP4_A4NX's 2.2 bpw map 0.159080 /
  94.31 %, TP4_EXL3's 2.9 bpw map 0.115053 / 96.79 %); it fits one session of 1M and, at 65,536 tokens, 10 on thin
  steps and 8 on BATCH with its fallback knobs ([SERVING.md](models/deepseek_v41_flash/SERVING.md) 5.3b). The public
  v3 hybrid map (six layers' routed experts in the original MXFP4) is larger: one session of 524,288 tokens with
  `--wide_rows=1024`, or two of 262,144, not 1M. Since v0.0.12-beta a layer whose experts hold two width pairs
  (`fitq_allocate.py`'s maps) serves as two expert groups; every other split refuses such a layer.
  Which map gives back exact details of a long prompt better changed with the text on checkpoint 1214 (four prompts of
  109K to 887K tokens: [SERVING.md](models/deepseek_v41_flash/SERVING.md) 5.3b).
  On checkpoint 1214's two maps (K3 and hybrid) a default start at 1M serves two sessions, with chunks of 1,024
  rows and one pipeline step, since a layer's one suh is stored once a card (`--fitq_layer_input_scales`);
  `--session_slots=1` keeps one session, with chunks of 2,048 rows and two pipeline steps.
- `--placement=pp5_a4nx` (new in v0.0.11-beta, opt-in) is GPU split PP5_A4NX: PP5's pipeline, plan and recipes over
  a hybrid map
  whose CMP layers' routed experts are A4NX and whose PRO layers keep the original format (the PRO has no A4NX
  kernels; [MODEL_DATA.md](models/deepseek_v41_flash/MODEL_DATA.md) makes the map, `make_virtual_pack.py
  --original-layers 30-39`). An A4NX layer's experts run on the tensor cores at the full intermediate (2,304 columns, no
  TP slice): a decode step's from its job table with `--exl3_tc_form`'s operand (I8X2 by default on the split, read
  without `--exl3_tc_moe`; 0 or 1 alone, as the full intermediate takes FP16 or I8X2: 2 and 3 are refused at the
  parse), a prefill chunk's from the wide router's picks; the attention, the shared experts and the PRO keep PP5's
  arithmetic.
  Choosing the split is the map's opt-in; `--model_dir`'s default is the folder's `pp5_a4nx.exl3map`, and only a hybrid
  A4NX map is admitted (a map without `original_layers` is refused, naming why). A layout (`--layout`) must keep the
  map's original layers on the PRO: an A4NX layer on the PRO is refused when its program is prepared. Its axis table
  is PP5's over the hybrid map; exactness=exact is held (no reference recipe). Without `--layout` the layout follows
  the map's original tail, its original layers that run to layer 39, and startup prints the one it takes (`layout: ...
  for the map's original layers from 30 (D30, in place of the axis layout)`): `29-39` keeps the axis table's layouts
  (R5, PP5's default, in the base), `30-39` takes D30 (focus=prefill: P30), `31-39` B31 and `32-39` P32. Any other tail
  is refused, naming `--layout`, and a `--layout` the user gives is kept. Each layout is `vision: card 0; embedding:
  card 0; ` + its layers + `; head: card 4; draft head: card 4`, with the layers:

  | Name | Layers (cards 0, 1, 2, 3; the PRO, card 4) |
  |---|---|
  | D30 | `layers 0..6: card 0; layers 7..13: card 1; layers 14..21: card 2; layers 22..29: card 3; layers 30..39: card 4` |
  | P30 | `layers 0..5: card 0; layers 6..11: card 1; layers 12..17: card 2; layers 18..29: card 3; layers 30..39: card 4` |
  | B31 | `layers 0..7: card 0; layers 8..15: card 1; layers 16..23: card 2; layers 24..30: card 3; layers 31..39: card 4` |
  | P32 | `layers 0..7: card 0; layers 8..15: card 1; layers 16..21: card 2; layers 22..31: card 3; layers 32..39: card 4` |

  On the 2.2 bpw checkpoint ([MODEL_DATA.md](models/deepseek_v41_flash/MODEL_DATA.md) makes the three maps; the
  balanced one is the folder's `pp5_a4nx.exl3map`), at 1M:

  | Map (layout) | Role | Sessions | 256K prefill | 4 x 128K prefill / decode | 1M prefill / decode | Fraser C1 / C4 / C6 / all sessions | Golden top-1 |
  |---|---|---|---|---|---|---|---|
  | `30-39` (D30) | balanced | 11 | 4,210 | 4,186 / 289.6 | 3,897 / 90.1 | 176.1 / 444.4 / 456.0 / 469.5 | 54 cases: 95.05 % |
  | `30-39` (P30, focus=prefill) | prefill | 11 | 4,695 | 4,667 / 266.6 | 4,346 / 92.6 | 173.2 / 367.1 / 376.3 / 385.9 | 54 cases: 95.05 % |
  | `32-39` (P32) | capacity | 22 | 3,398 | 3,454 / 300.6 | 2,972 / 89.3 | 169.9 / 426.8 / 453.0 / 472.5 | 435 cases: 94.22 % |
  | `29-39` (R5) | quality | 6 | 3,942 | 3,922 / 275.9 | 3,657 / 90.9 | 169.8 / 414.4 / 428.6 / 428.6 | 54: 95.30 %, 435: 94.65 % |

  All in tok/s (the prefill rates and decode in all; Fraser in all), measured on R&D builds on 5 and 6 December 2026;
  PP5 on the
  original weights in the same window, 6 sessions: 4,789, 4,799 / 288.7, 4,366 / 89.3 and 176.7 / 427.8 / 444.3.
  Golden at 6 rows, I8X2, full reference. The balanced map's top-1 on the 54 cases is 0.25 pp under the quality
  map's, about one paired standard error (0.23 pp); NLL 0.145680, KL mean 0.0682 (`29-39` 0.141560; `32-39` 0.149407,
  0.0718; exact 0.080001). On all 435 cases `29-39` has NLL 0.151512, PPL 1.163592 (1.0804x of exact), KL mean 0.0769,
  and `32-39` 0.160043, 1.173561 (1.0897x), 0.0848 (exact NLL 0.074156). P30's card 3 holds 12 layers, the
  pipeline's slowest stage, so its decode in all trails D30's; its prefill leads. The quality map's texts at 4 sessions
  equal its texts at one (T=0), and on the 30-39 map D30's texts equal P30's. With all 22 sessions of the capacity
  serve busy (21 short Fraser streams, then a 956,353-token prompt in the last), the long prompt's answer is found,
  its first token after 558 s (1,713 tok/s of prefill beside 21 decoders, which keep about 112 tok/s in all).
  TP4_A4NX on the same checkpoint has golden-435 top-1 93.89 %, PP5 on the original weights 98.21 % on the 54 cases.
  The commands:

  ```sh
  anemone serve --placement=pp5_a4nx "$DATA/tokenizer.bin" "$DATA/pp5_a4nx.exl3map"                  # balanced: D30
  anemone serve --placement=pp5_a4nx --focus=prefill "$DATA/tokenizer.bin" "$DATA/pp5_a4nx.exl3map"  # P30
  anemone serve --placement=pp5_a4nx "$DATA/tokenizer.bin" "$DATA/pp5_a4nx_32.exl3map"               # capacity: P32
  anemone serve --placement=pp5_a4nx "$DATA/tokenizer.bin" "$DATA/pp5_a4nx_29.exl3map"               # quality: R5
  ```

- `--placement=pp5_fitq2` and `--placement=tp4_fitq2` (R&D, opt-in, lossy) are GPU splits PP5_FITQ2 and TP4_FITQ2: PP5's
  pipeline and TP4_EXL3's four tensor-parallel cards over a FITQ 2.0 folder, both from the same one.
  `--placement=pp4_fitq2` is that pipeline over the four CMP cards alone. Nothing is
  converted: the routed experts are read from the folder as it was downloaded, everything else (attention, shared
  experts, embedding, head, draft, n-gram tables) from the original pack or, with `--safetensors_dir`, the original
  folder. The start says which layers come from which.
  - `--fitq2_dir=FOLDER[,FOLDER...]` names the folder (default: `fitq2/` in `--model_dir`). The first holds
    `fitq_manifest.json` and every shard that is needed; a further one, on another disk, may hold some of them, and the
    load then reads from both. Every shard is checked against the manifest's sha256 at the first start; a later start
    knows it by size, time and inode (`~/.config/anemone/fitq2-checked.txt`). Needed are the manifest and the shards
    that hold the routed experts, and with `--fitq2_dense` those of the other matrices too; the draft's, the vision
    tower's and, without `--fitq2_tables=1`, the n-gram tables' are never read. Of the 2.60 bpw folder that is shards 4
    to 44, of the 3.25 bpw one 4 to 55 (219.2 GB), and with `--fitq2_dense` 1 to 3 as well (226.3 GB).
  - `--fitq2_dense=1` (default 0) takes the matrices beside the routed experts from the folder too: attention, shared
    experts, n-gram projections, index keys, embedding and head. Norms, routers and draft stay the original's, so its
    pack or folder is needed with every value. A start line counts what came from the folder.
    PP5_FITQ2 with 32 layers from the 2.60 bpw map holds 19 sessions of 1M with 1 and `--decode_lane=0`, 18 with a
    decode lane, its default. `--fitq2_dense=2` takes every shared expert, and of the other matrices only those that the
    folder has in fewer bits than the original: a `plain8` matrix, the index keys, the embedding and the head save no
    memory, so they stay the original's. `--fitq2_dense=3` leaves the shared experts out too. Any value but 0 is
    refused on the other placements, and so is `--fitq2_tables=1`.
  - `--fitq2_tables=1` (default 0) serves the folder's own n-gram tables in place of the original's: their shards must
    be in the folder. The 2.60-bit map has them in `fq6`, 194 bytes a row in place of 264, so they take 139.5 GiB of
    host memory in place of 195.3. The card that reads a row decodes it. They are served from memory alone, every table
    whole (`--engram_ram_percent=100`, or auto where they fit). It is for a machine with less host memory: the answers
    are a little farther from the original weights' (28 prompts of 2K and 4K tokens on PP5_FITQ2: KL 0.0430 in place of
    0.0409), a prompt is read as fast, and the two shards with the tables take 149.0 GB of disk beside the original pack.
  - `--fitq2_fast=0..239` (default 239, every bit, on TP4_FITQ2 and 111 elsewhere) is a sum of bits: 1 runs a step's FITQ 2.0 experts by their fast
    launches, 2 a prompt chunk's, 4 runs the shared expert of a PP5_FITQ2 step beside the routed ones instead of behind
    them, 8 gives TP4_FITQ2's steps of 9 rows and more, those of several users, launches of their own instead of a
    chunk's (it does nothing without 2), 32 runs steps of 8 rows by kernels for exactly a layer's codes, 64 lets
    PP5_FITQ2's PRO read a matrix once for all of a step's rows in the layers of `fq3` to `fq4`: on the 3.25-bit map,
    not on the 2.60-bit one, whose PRO runs original layers alone (32 and 64 do nothing without 1), and 128 reads a
    prompt chunk's experts on the CMP cards in short runs (it does nothing without 2). A sum with 16 is
    refused: it is no bit. The matrices of `--fitq2_dense` run their fast launches with every value but 0. The outputs
    are the same bit for bit: 0, the plain launches, is for finding a fault.
  - Every code of the format is read: `fq0p5` to `fq6` and `plain8`, another one a matrix if the folder has it so. The
    order of the bits that the kernels want is made while a shard is read, in the same bytes.
  - Only TP4_FITQ2, PP5_FITQ2 and PP4_FITQ2 accept `--fitq2_original_from=N`. Other splits refuse even an explicit 40.
    The routed experts of layers N to 39 keep their original weights. With 40 every layer comes
    from the folder. Without it PP5_FITQ2 follows the folder: 32, so that the PRO runs original layers, or 40 where the
    folder's matrices hold 3 bits a weight or more (the start's line `fitq2: --fitq2_original_from=40 by the folder`
    names the figure). The pipeline's layout follows both, `vision: card 0; embedding: card 0; ` + the layers +
    `; head: card 4; draft head: card 4`:

  | Name | `--fitq2_original_from` | Layers (cards 0, 1, 2, 3; the PRO, card 4) |
  |---|---|---|
  | F32 | 32 | `layers 0..8: card 0; layers 9..17: card 1; layers 18..23: card 2; layers 24..31: card 3; layers 32..39: card 4` |
  | F40 | 40 | `layers 0..8: card 0; layers 9..16: card 1; layers 17..21: card 2; layers 22..27: card 3; layers 28..39: card 4` |
  | W40 | 40, a folder of 3 bits a weight or more | `layers 0..8: card 0; layers 9..15: card 1; layers 16..21: card 2; layers 22..28: card 3; layers 29..39: card 4` |

  - `--spread_prompt_layers=1` (default 0) is for a server that reads long prompts and has few answers running beside
    them. Every chunk of a prompt runs layers 0 to 19, and the cuts above have 16 to 18 of these on cards 0 and 1; with
    1 cards 0, 1 and 2 share them out, and card 0 takes the last layers before the PRO's too. Prompts are read faster
    and answers beside them come slower: with the 3.25 bpw map a cold prompt of 60K tokens at 6,447 in place of 5,770
    tok/s, four users without a prompt 244.3 in place of 254.3 tok/s together, and three users beside such a prompt 79.4
    in place of 128.9. No axis sets it; `--layout` wins over it.

  | Name | In place of | Layers |
  |---|---|---|
  | S32 | F32, below 3 bits a weight | `layers 0..3: card 0; layers 4..11: card 1; layers 12..19: card 2; layers 20..27: card 3; layers 28..30: card 0; layers 31..39: card 4` |
  | S40 | F40 | `layers 0..5: card 0; layers 6..12: card 1; layers 13..19: card 2; layers 20..26: card 3; layers 27: card 0; layers 28..39: card 4` |
  | SW40 | W40, with `vision: card 2` | `layers 0..4: card 0; layers 5..12: card 1; layers 13..19: card 2; layers 20..26: card 3; layers 27..28: card 0; layers 29..39: card 4` |

  Refused, with the reason: a folder of another model or of other activation blocks than 128 inputs, a missing or
  changed shard, two input sign vectors in one layer's gate and up records, `--fitq2_dir` on another split, either split
  without a folder, and an EXL3 map beside it.

  Sessions of 1M that fit, by the serve's own fit on the reference machine:

  | Start | 2.60 bpw map (162.9 GiB of routed experts) | 3.25 bpw map (204.8 GiB) |
  |---|---:|---:|
  | PP5_FITQ2, no other option | 18 (F32) | 16 (W40) |
  | PP5_FITQ2, `--fitq2_original_from=40` | 22 (F40) | 16 (its default) |
  | PP5_FITQ2, `--wide_rows=2048` | 18 (F32), 21 (F40) | 15 (W40) |
  | TP4_FITQ2, no other option | 4, 2,048 rows a prompt chunk | 1, 2,048 rows |
  | TP4_FITQ2, a number of sessions asked for | 5 with `--session_slots=5`, 1,024 rows | 2 with `--session_slots=2 --wide_rows=512`, which take turns |

  For several users of the 3.25 bpw map take PP5_FITQ2. The last row's starts put the token embedding into host memory
  and divide index keys among the cards
  ([`--tp_embedding_in_host`](models/deepseek_v41_flash/SERVING.md#knob-tp_embedding_in_host),
  [`--tp_index_key_shares`](models/deepseek_v41_flash/SERVING.md#knob-tp_index_key_shares)): the same answers, no speed
  figure yet, so no start does it by itself. TP4_FITQ2 reads a prompt in chunks of 2,048 rows where its cards hold as
  many sessions so as at 1,024, else in chunks of 1,024: 4 of 1M at 2,048 rows, at 1,024 where a card has some 170 to
  1,380 MiB less free. The start's line says which it took and what the other holds; `--session_slots=4` is tried at
  both before it is refused, a given `--wide_rows` at that alone. Beside decoding users a chunk has at most 1,024 rows
  either way (`--prefill_decode_rows=1024`, part of the BATCH set).

  On TP4_FITQ2, `--tp_sum_card=N` lets an idle fifth card handle sums, residuals, Engram gates,
  norms and routing in the first 20 layers. Give its visible number. It must be a class 120 card
  outside the four class 80 cards. The largest step and the 1,024-row steps share its memory.
  `--tp_sum_1024=0` turns off only the 1,024-row WIDE front on the fifth card.
  `--prefill_join_tail` selects the merged widths independently. The usual split of 5,
  step graphs and one chunk in flight are required.

  The fifth card needs at least 691 MiB free for 2,048 rows or 974 MiB for 4,096, including 256 MiB of
  driver reserve. The start prints the exact bytes for its arena, reserve, free memory and page-locked replies
  (about 20 or 40 MiB). Each rank needs peer writes to that card. Startup checks for other
  compute clients through NVML before loading and again before use. It refuses a known busy card. An unavailable
  check or uncertain process identity gives a warning. A later client can still open the card. Use device
  embeddings and a text-only plan. Fixed and elastic session pools can use this option.

  With four CMP 170HX and an RTX PRO 6000, map 2.60 and four 1M sessions, adding the fifth card at 2,048 rows
  cut the first token of a cold 60K from 9.96 to 9.15 seconds, 32K from 5.75 to 5.37 and 8K from 2.00 to 1.98.
  Up to 4K the difference was under 1%. Both starts gave the same answers, and a separate comparison at eight
  lengths matched every logit bit. These measurements used split Engram and expert rotation 4 on both sides.

  Several users on PP5_FITQ2 share the cards' steps by default, with the same bits for each. From 7 users who write on a
  step takes up to four of them ([`--pair_users_from`](models/deepseek_v41_flash/SERVING.md#knob-pair_users_from),
  [`--pair_max_users`](models/deepseek_v41_flash/SERVING.md#knob-pair_max_users)). While a prompt is read, up to five
  steps of the users are in flight, from 5 users on three steps of up to four users
  ([`--decode_lane`](models/deepseek_v41_flash/SERVING.md#knob-decode_lane),
  [`--lane_pair_users_from`](models/deepseek_v41_flash/SERVING.md#knob-lane_pair_users_from),
  [`--lane_pair_steps`](models/deepseek_v41_flash/SERVING.md#knob-lane_pair_steps)); the prompt's first token comes
  later for it. `--focus=prefill` or `ttft` turns that towards the prompt, `--concurrency=single` is for a server with
  one user. `--pair_users_from=0 --lane_pair_users_from=0 --decode_lane=1` gives v0.0.21-beta's steps.

  ```sh
  anemone serve --placement=pp5_fitq2 --card_order=0,1,3,4,2 --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"
  anemone serve --placement=tp4_fitq2 --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"
  ```

- `--weights=original|exl3` names the weight family. Without `--placement` it selects the family's default GPU split
  (original: PP5; EXL3: TP4_EXL3). Without an axis flag startup prints `weights exl3 -> GPU split TP4_EXL3 (default
  for the family)`; with one, the selected row sets `--placement` and the `axes gpu_split=tp4_exl3 tuple=…` line names
  the split. A value other than `original` or `exl3` refuses as such.
  An explicit `--placement` of the other family refuses, naming both (`--weights=exl3 conflicts with --placement=pp5`),
  as does a pack argument of the other kind (`.exl3map` or not) and, once it is open, a pack whose matrices are of the
  other family. Without `--weights` the family is what `--placement` and the pack imply, as before. The axis tables
  are keyed on the split and the family: with `--weights=exl3` and no `--placement`, an axis flag selects TP4_EXL3's
  row, and a `--weights` value the split does not run refuses, naming both. `load` runs no TP placement: with
  `--weights=exl3` it keeps its own placement (an explicit `--placement=pp5` included) and only takes the EXL3 map.
- `--model_dir=FOLDER` reads the model from one folder: `tokenizer.bin`, and `original.anemone` or, with
  `--weights=exl3` or `--placement=tp4_exl3`, the EXL3 map `NAME.exl3map` (`--exl3_map`, default `model`). It replaces the tables and pack arguments; generate
  keeps its messages file as the one positional argument (without it the parse refuses). Each name may be a link (a
  pack linked in from another disk): it is resolved once to its real path, must be a regular file, and every opened
  descriptor that serves the load (the pack reader, the turbo-load reader, the EXL3 map's direct reads, the tables)
  must have the resolved device and inode, so a swap in between refuses; the tables open without blocking. The fixed
  name sets the reader, never the link target's suffix. Startup prints each file as `original.anemone -> <real path>
  (device <major>:<minor>)`, with the pack's model name and header and tables digests. `/v1/models` and the storage
  profile take the pack's identity; turbo replicas match a receipt by the pack's real path, size and header digest, so
  a link re-pointed to another copy needs its own replicas. The folder path is at most 1023 bytes. An
  `.exl3map` keeps its own absolute source paths. (v0.0.21-beta and v0.0.22-beta
  did not take the pack this way on PP5_FITQ2 and TP4_FITQ2.)
- `--safetensors_dir=FOLDER` serves the original weights from an unmodified Hugging Face folder instead of
  `original.anemone`; the pack stays the default and the bytes that reach the cards are the same. The tables come from
  `--model_dir` (which then needs no `original.anemone`) or from the positional `TABLES`, without a PACK argument. With
  one `.exl3map` the folder takes the place of the pack the map was made from, which the map must name by a path that
  ends in `.anemone` (a map that names none is refused with the folder). `load` takes it with `--model_dir` only. The folder's `config.json`, names, types and shapes must be the model's, and it refuses beside a second copy.
  The folder states no digests: once every extent was read, startup prints the digests of the pack it would convert to.
  Load replicas are not searched, and an n-gram hot set made for the pack is refused. Every file and when it is
  needed: [MODEL_FILES.md](models/deepseek_v41_flash/MODEL_FILES.md).
- `--exl3_map=NAME` picks the folder's EXL3 map `NAME.exl3map` (default `model`, so `model.exl3map`), so one folder
  holds several maps of one model with one `tokenizer.bin` and one `original.anemone`. It is resolved as the folder's
  other files are. It needs `--model_dir` and a folder pack that is the EXL3 map (`--weights=exl3` or
  `--placement=tp4_exl3`), and refuses otherwise, naming it; a name with `/`, or one whose file name would exceed 255
  bytes, refuses as such.
- An EXL3 map's descriptor, `<map>.descriptor.json` beside the map's real file (written by
  `tools/models/deepseek_v41_flash/convert/make_virtual_pack.py`), is read at startup in the step `check the map's descriptor`, before anything
  loads, and checked against the open pack (its size, header digest and every routed matrix's width), the model and
  the tables; a disagreement refuses, naming the field ([MODEL_DATA.md](models/deepseek_v41_flash/MODEL_DATA.md)). Its quality decides the
  serve: `established` and `recorded` serve by default; `none` (no NLL/PPL capture or qualification covers the map) is
  refused, naming the map, unless `--exl3_unrated_map=1` is given, which serves it with no quality claim. Startup prints
  `exl3 descriptor: <path> sha256 <digest>: ...` with the quality. With no descriptor, what the open pack carries
  decides, whatever path or reader opened it (a copy of the map, a flat replica, the storage profile's copies): a pack
  the model lists as established by its header digest and size (TP4_EXL3's 2.9 bpw map) is served by default, any
  other only with `--exl3_unrated_map=1`, and refused otherwise, naming its digest.

```sh
anemone serve --weights=exl3 --model_dir=/mnt/fastdisk/anemone-model-data-v1/data --context_tokens=65536 --concurrency=single
anemone serve --weights=exl3 --model_dir=/mnt/fastdisk/anemone-model-data-v1/data --exl3_map=turboderp268 --exl3_unrated_map=1
anemone generate --model_dir=/mnt/fastdisk/anemone-model-data-v1/data messages.json
```

### Four CMP 170HX and an RTX PRO 6000: the fastest start

[PRESETS.md](PRESETS.md) has a boot script for these starts and the newest measurements of all ten FITQ 2.0 presets, on both
maps. The figures here are from the days before the release.

Use the 2.60 bpw map. Here the RTX PRO 6000 is visible as card 2. Give its number on your machine.
Leave it free for the server.

This start keeps the usual answers. The fifth card helps read prompts. The server asks for as many
sessions as fit, each with a million tokens of context.

```sh
anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"
```

This start also joins the last part of a prompt and uses faster arithmetic. Answers can change. Both ideas come from
[MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX) by Zack ([@ZackO2o](https://github.com/ZackO2o)).

```sh
anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --exactness=fast --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"
```

Both try 4,096 rows at a time. If that costs a session, try `--wide_rows=2048`.
The second command then skips the join and the arithmetic that needs 4,096 rows.
Both switches also work with `generate` and `capture`. Capture uses one session.

**Speed** — One cold prompt, four CMP 170HX at 150 W on PCIe Gen2 x16, 1M context, 4,096 rows at a time.
Milliseconds until the first token, mean of two server starts with three prompts each.

| Prompt tokens | Usual answers, five cards | `--exactness=fast`, five cards | `--exactness=fast`, four cards |
| ---: | ---: | ---: | ---: |
| 40 | 55 | 55 | 55 |
| 500 | 375 | 226 | 225 |
| 1,000 | 576 | 299 | 567 |
| 2,000 | 791 | 472 | 759 |
| 2,700 | 1,064 | 619 | 684 |
| 4,000 | 1,344 | 696 | 860 |
| 8,000 | 1,977 | 1,070 | 1,391 |
| 16,000 | 2,981 | 1,933 | 2,395 |
| 32,000 | 5,107 | 3,364 | 4,445 |
| 60,000 | 8,581 (6,992 tok/s) | 6,053 (9,912 tok/s) | 8,052 (7,451 tok/s) |

The same prompt of 60,000 tokens while three other users are being answered, mean of two server starts:

| | Usual answers, five cards | `--exactness=fast`, five cards | `--exactness=fast`, four cards |
| --- | ---: | ---: | ---: |
| First token of the long prompt | 14.61 s | 12.27 s | 14.38 s |
| Three users together during the prompt | 92.3 tok/s | 91.5 tok/s | 91.0 tok/s |
| Slowest of the three | 30.4 tok/s | 30.2 tok/s | 29.9 tok/s |
| Longest wait between two pieces of text | 371 ms | 342 ms | 344 ms |

Every start here holds four sessions of 1M tokens. The fullest card keeps 664 MiB free with the first command and
472 MiB with the second.

**Quality** — Only the second command changes answers. The test compares each start with the original weights.
It counts how far the next-word chances move (KL divergence, lower is closer), over 64 positions of a chat prompt and
128 of the other texts.

| Prompts | Number | Usual answers | Second command |
| --- | ---: | ---: | ---: |
| Chat prompts, 500 to 3,500 tokens | 48 | 0.00855 | 0.00837 |
| Chat prompts, 9,000 to 31,000 tokens | 48 | 0.00091 | 0.00115 |
| Prose, code and technical texts, 400 to 3,700 tokens | 36 | 0.02440 | 0.02446 |
| Prose, code and technical texts, 6,000 to 31,000 tokens | 96 | 0.01969 | 0.02004 |

The 48 long chat prompts ran with `--prefill_fast_math=29`, one part less than the second command's 61: without the
packed form of the joined step's sums.

Every row stayed inside the limit set before the test, a rise of about 0.001. Code moves most: 0.00842 to 0.00909 on
the 32 long code texts. The first choice of word agreed with the original almost as often: 11,916 against 11,933
of 12,288 positions on the long texts.

`--exactness=fast` also works on four cards, without `--tp_sum_card`. The averages are about the same there
(0.02004 on the long texts), but the test did not settle that the rise stays under the limit.

## 4. Building from source

Build on the Linux inference host. The repository Makefile explicitly says to build on the server, not the development laptop. This snapshot targets Zen 4 (`-march=znver4`), links the CUDA driver library, and builds CUDA images for `sm_80` and `sm_120a`, including native-PRO variants. The dated 6 November snapshot environment used GCC 15.2 and CUDA 13.4, and [BUILD.md](../BUILD.md) records the v0.0.4-alpha toolchain; use a compatible toolkit/driver and toolchain rather than treating a successful laptop compile as qualification. `Makefile`, COMPARISON_MATRIX.md, A7.

Export or copy the pinned source into an isolated Linux directory, excluding any existing build tree and `.git`. From that engine directory:


```sh
make -j32 build/release/anemone
```

The recorded release binary and clean-build verification are documented in [BUILD.md](../BUILD.md)
and [VALIDATION.md](VALIDATION.md). Compare your binary hash against the recorded toolchain and flags.

The snapshot prints its full usage for top-level `--help` and `serve --help`, with exit2; those are usage refusals rather than a dedicated successful help command. `serve --help-scheduling` is dedicated help and exits0. Stats/replicate help prints their usage with exit2, while keygen reports its required user syntax with exit1. The captured help receipts preserve these differences.

The executable is `build/release/anemone`. Build outputs stay under your checkout's `build/`
directory; `make clean` removes them. A source archive is sufficient to build: the Makefile
discovers source files rather than requiring a Git worktree.

| Target | Purpose | Operational notes |
| --- | --- | --- |
| `release` | Optimized, hardened shipping binary | Checking and timing hooks compiled out. A release range can therefore refuse diagnostic settings accepted by profile/debug. |
| `profile` | Release optimization with timing hooks | Use for measured profiling; do not assume its overhead is the release overhead. |
| `debug` | Address/undefined-behavior sanitizers and hooks | Host debugging; card tests remain separately authorized work. |
| `thread` | ThreadSanitizer and hooks | Host concurrency checking. Do not infer GPU kernel coverage. |
| `check` | Lint, header checks, analysis, tests and self-test | A complete development check suite, not a required first server launch. |
| `card_tests` | Tests needing cards | Run only in an allocated, isolated GPU window. This manual did not run it. |
| `clean` | Remove generated build outputs | Scope cleanup to your own checkout/build. |

Compile parallelism consumes CPU and temporary disk. Keep sufficient free space for CUDA images, linked tests and final binaries. A full build can produce many test executables; preserve the shipping binary and receipts before removing your own build directory. Never delete another session's builds to make room.

## 6. The HTTP API

The default-off [Anthropic Messages adapter](ANTHROPIC_MESSAGES.md) adds
`POST /v1/messages` with `--anthropic_messages=1`. Its supported subset and
version-specific controls are documented separately.

### 6.1 Transport, endpoints and authentication

The default listener is numeric address `127.0.0.1`, port **8321**. Serve is HTTP/1.1, with HTTP/1.0 also accepted, one request per connection and `Connection: close`. It is not a TLS listener. For another machine's access, select an appropriate bind address and supply transport/authentication through your deployment. With a key file, all routes except health require `Authorization: Bearer …`; requests without valid credentials receive 401 before their bodies are read. No key material belongs in command-line literals or this manual.

| Method and path | Behavior |
| --- | --- |
| `GET /health` | Health endpoint; 503 once the engine failed. The server then answers what is open with an error and ends by itself with a failure code, so a service manager restarts it. |
| `GET /v1/models` | Canonical model and configured alias information. |
| `POST /v1/chat/completions` | Full Chat request, JSON or SSE response. |
| `POST /v1/chat/completions/render` | For a cache-aware router: takes the body of `POST /v1/chat/completions` and answers `{"token_ids":[…]}`, the prompt's token IDs exactly as that request is served with (tools, reasoning effort, response format and the server's defaults included), without generating. It takes no queue place or session slot, so a full queue does not refuse it. Renders do not use the request cache of tokenized text: they neither claim, evict nor refresh any entry, and each encodes its whole prompt. Requests with images are refused (400, `images_not_supported`), as is a prompt that leaves no token of the context free. The statistics' global part counts these as `render_requests` and `render_ms`; one refused is in neither `refused_400` nor its user's `refused`. |
| `GET /load` | `{"server_load": N}`: the requests in flight now, waiting, generating or having their images prepared. It needs no `--metrics`, and with a key file any valid key. |
| `POST /v1/responses` | Stateless plaintext Responses adapter over the same rendering/decoder. |
| `GET /v1/anemone/stats` | Live counters, subject to authentication and stats-user policy. In its global part `served_requests` counts answers given whole, `failed_requests` errors and `cancelled_requests` answers cut short because the client left or the server stopped. |
| `GET /metrics` | Prometheus 0.0.4 text when [`--metrics=1`](#knob-metrics); same stats authentication/ACL, anonymous without a key file. Disabled requests follow unknown-path behavior. See [metrics](METRICS.md). |

A POST needs one `Content-Length` or HTTP/1.1 `Transfer-Encoding: chunked` (not both; chunk extensions and trailers are read and ignored); curl supplies a length for the fixed inline JSON examples. Other transfer codings are refused (501). The maximum request body, counted as decoded bytes for a chunked body, is 67,092,480 bytes (64 MiB less the head), header bytes 16,384, header fields 64, and message count 4,096. Output/request rendering buffers are bounded at 64 MiB. A prompt must leave room for at least one generated token within the slot context. Queue exhaustion returns 503 with `Retry-After`, not a silent fallback to a smaller model. See `source/engine/server/server.h`, `source/engine/server/api/chat_completions.h`.

### 6.2 Chat Completions and streaming

Before these HTTP examples, serve with `--model_alias=anemone`, or replace/omit the model field. `ANEMONE_API_KEY` is a placeholder environment variable set privately by the operator. The example commands are not sent to a running server during documentation checks; their bodies are checked with the compiled native request readers.


```sh
curl -N -sS -H "Authorization: Bearer $ANEMONE_API_KEY" -H 'Content-Type: application/json' -H 'x-session-affinity: manual-session-001' -H 'x-client-request-id: request-001' http://127.0.0.1:8321/v1/chat/completions --data-binary '{"model":"anemone","messages":[{"role":"user","content":"Write a Python function that adds two integers."}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":256,"temperature":0,"store":false,"session_id":"manual-session-001"}'
```

Check: `http_chat_stream` — the 6 November 2026 build's native HTTP body reader accepted the body; curl was not sent. Receipt: examples.json.


Chat accepts system, developer, user, assistant and tool roles. Developer renders as system. Content can be text, null or supported text/image parts. Vision requires an image-capable model and placement: PP5, or a TP4 split of a map started with [`--tp_images=1`](models/deepseek_v41_flash/SERVING.md#knob-tp_images). Prior assistant `reasoning_content`, tool calls and tool result IDs must be retained when the application needs the same rendered history.

User and tool content arrays can interleave text and images, in order, across any number of turns. Chat accepts `{"type":"image_url","image_url":{"url":"…","detail":"auto"}}` or the URL string directly in `image_url`; `format`, `cache_control` and other hints beside the URL are ignored. `"detail":"low"` (beside the URL in Chat, on the part in Responses) prepares the image as if its longer side were 512 pixels, by the rule of DeepSeek's serving recipe: a 1,920 x 1,080 screenshot takes 192 prompt tokens in place of 968, and small print in it is lost; an image of 512 pixels or less is unchanged, and `high`, `auto`, `original` or any other value is the default. [`--image_tokens`](#knob-image_tokens) caps every image's tokens from the server's side. Responses accepts `{"type":"input_image","image_url":"…"}`, also inside a `function_call_output` array. Messages accepts [image blocks](ANTHROPIC_MESSAGES.md) with `base64` or `url` sources, in user content and in tool results. A `file_id` or `file` source is refused by name (the engine holds no files). The engine recognizes the bytes, never the declared type: PNG (every color type and depth, interlaced, an APNG's default image), JPEG with 8-bit samples (baseline, extended and progressive, any subsampling, restart markers; no EXIF rotation, as the model's reference processor), lossy and lossless WebP (an animation's first frame), GIF (the first frame) and uncompressed 24/32-bit BMP. Transparent pixels show a near-white ground (253, 253, 253), partly transparent ones are blended over it: PNG alpha and `tRNS`, WebP alpha, a GIF's transparent index and the canvas around a smaller first frame; a 32-bit BMP's fourth byte is ignored. This is what DeepSeek's serving recipe does and departs from the model repository's `image_processor.py`, whose `convert("RGB")` drops transparency, so that black text on a transparent ground turns black on black (v0.0.16-beta and older did the same). An opaque image's pixels equal Pillow's `convert("RGB")`. Arithmetic-coded, lossless and 12-bit JPEG, TIFF, HEIF/HEIC, AVIF, JPEG 2000, JPEG XL, ICO, PDF and SVG are refused with `unsupported_image_format` and their name. Base64 data URLs accept mixed case, `image/jpg` and any other type, parameters before `;base64`, whitespace in the payload, missing padding and the URL-safe alphabet; a typed base64 source may also hold a whole data URL.

The limits are 256 images per request (`image_count_limit`), 16 MiB per encoded image (`image_bytes_limit`), 32,768 pixels a side, 33,554,432 pixels per image and 1,073,741,824 pixels in all of a request's images together (`image_pixels_limit`), 256 scans per JPEG (`image_scans_limit`), and 2 GiB of a request's original bytes and prepared patches in host memory (`image_memory_limit`), all 400. A serve without an image encoder (TP4_PRO, and the TP4 splits of a map without `--tp_images=1`) refuses every image with 400, `images_not_supported`. On PP5 images cost no extra VRAM or session slots; on the TP4 splits `--tp_images=1` takes card memory for the encoder and each session (TP4_FITQ at 1M then holds one session by default, not two). Everywhere they cost host RAM: each holds up to about 10.8 MB of patches (9,216 x 588 BF16 values) besides its encoded bytes until its request's answer ends, so every running request can hold up to the 2 GiB above. Large images can be misread: of three seven-segment two-digit numbers, all three were read right up to 896 pixels a side (508 image tokens), one of three at 1,120 pixels (758) and one or two at 1,344 pixels (994), on PP5 and on TP4_FITQ alike, the misreads mostly in one bar of a digit. Smaller copies of the same pictures were read right. At those two sizes the patches and the prompt rows equal the official code's bit for bit, and each pass of the encoder's plan, run on the host, equals the official pass within a rounding, so no fault of the engine's image path was found; on a CMP the encoder's output equals PyTorch's bit for bit at grids of 39 x 39, 80 x 80, 93 x 93 and 42 x 216 patches. The splits the engine plans put the encoder on a CMP (on PP5 card 0, or where more sessions fit with it on another CMP that one, [`--image_encoder_by_fit`](#knob-image_encoder_by_fit); on a TP4 split the CMP with the most room); only a `--layout` file with `vision: card 4` puts it on the PRO, where 39 x 39 and 42 x 216 equal PyTorch's and larger square grids differ in places (at 80 x 80 in 58 of 3,732,480 values, a relative RMS of 4.8e-6; at 93 x 93 of 0.027, where PyTorch's own two cards differ by 0.047; the same in v0.0.16-beta). The request body may hold up to 67,092,480 bytes (64 MiB less the 16 KiB head), so a long history can carry several screenshots in base64; above that the answer is 413. A session holds the embeddings of eight largest images (8,192 rows) on card 0 at most; a longer image history is encoded in prompt order just before the prefill chunks that read it, the rows of finished images are reused, and images in a kept prompt prefix are not encoded again. Four worker threads download, decode and prepare images; no image is decoded on the server's poller. Up to 16 image requests are held, four running and the rest waiting in arrival order; the next is 503 with `Retry-After`. HTTP and HTTPS image URLs are downloaded by default (new in v0.0.12-beta; v0.0.11-beta refused them with `remote_image_url`): the server makes these outbound requests through the Linux host's `/usr/bin/curl` and resolves names with `/usr/bin/getent`, so both must be installed for remote images. Inline images need neither. [`--image_download=0`](#knob-image_download) refuses image URLs by name as v0.0.11-beta did. All downloads for a request share eight seconds. Each URL allows three redirects, with a fresh destination check at each hop. If a connection fails, the downloader can try other validated addresses within the same deadline. Proxies and client credentials are disabled. Keep [`--image_allow_private=0`](#knob-image_allow_private) (the default on every axis) to reject local and private destinations. Setting it to 1 lets clients request images on networks reachable by the server, including loopback.

**What a conversation with images keeps** (from v0.0.17-beta, by [`--image_prefix`](#knob-image_prefix): on PP5 and TP4_FITQ by default; on the other TP splits, as before, one more image anywhere has the whole prompt read again). The next turn keeps what its session slot, its copy in host memory or its file in the session directory holds before the first image that session does not hold: a text conversation that gets a screenshot keeps the text, and one that gets another screenshot keeps all before it, its earlier images included, which are not encoded again. The images held must be the prompt's first ones, each with the same bytes, place, `detail` and `--image_tokens`; where an earlier image was changed, removed or replaced, nothing of that session is kept, for each image's identity holds all images before it. A kept prefix never ends inside an image: a turn that was left while it read one goes on from the image's place. The rest is as for text: [`--prefix_reuse`](#knob-prefix_reuse) with its precision class, [`--prefix_reuse_tokens`](#knob-prefix_reuse_tokens) (a shorter kept prefix is read again), and at most 3,968 tokens behind what the slot ran unless a prompt-end checkpoint stands there; `--prefix_reuse_exact` and `--prefill_prefix_stable` read a prompt with images cold. Prompts with images share a beginning ([`--shared_prefix_tokens`](#knob-shared_prefix_tokens)) up to their first image. Session files of v0.0.16-beta and older that hold images are read cold, those of text load as before.

The key request controls are:

| Field | Accepted values and meaning |
| --- | --- |
| `model` | Absent/null, canonical name or configured alias; otherwise 404. |
| `max_tokens`, `max_completion_tokens` | Integer output limits; when both are present, the smaller applies. The context still bounds total prompt plus output. |
| `temperature` | HTTP finite value 0–2; 0 is greedy. This HTTP bound is narrower than the CLI float parser. |
| `top_p` | Greater than 0 and no greater than 1. |
| `top_k` | OpenAI Chat extension: integer 0–2097152, default0/off. Rank raw logits with lowest-ID ties, then apply temperature and top_p to the retained set; T0 remains greedy. Positive truncation defines a distinct sampling reference. |
| `seed` | HTTP unsigned 64-bit; CLI seed is unsigned 32-bit. Omitted server seed uses the request's random seed policy. |
| `stream` | Boolean; true selects server-sent events. |
| `stream_options.include_usage` | Boolean; optional terminal usage chunk. No other stream-options control is promised. |
| `stop` | One nonempty string or up to four strings, each at most 256 bytes. Matches content, not reasoning. |
| `n` | Only 1. Multiple choices per request are not implemented. |
| `reasoning_effort` | Numeric 0–100 or aliases: none/off→0; minimal/low→50; medium/high/xhigh→75; max→100. |
| `thinking` | Object holding only `type: enabled` or `disabled`. Disabled overrides effort; enabled with zero effort refuses. Null is malformed. |
| `response_format` | `{"type":"text"}`, `{"type":"json_object"}` or `{"type":"json_schema","json_schema":{"name":…,"schema":{…}}}` (Responses: `text.format`). The answer is then JSON that fits, see [JSON answers](#json-answers). Not beside rendered tools. |
| `store` | False only; no durable response-object service. |
| `service_tier` | `auto` or `default` only. |
| `anemone_draft_usage` | `none`, `compact`, `full`; overrides the response draft-statistics verbosity. |
| `cache_control` | Accepted and ignored on the request, a message, a content part and a tool: the server manages cache lifetime. |

Streaming Chat emits a role chunk, text/reasoning/tool deltas, a finish chunk, optional usage, then `[DONE]`. A failure after the response head emits an error and no `[DONE]`, and so does a stop of the server, which answers the requests without a response head with 503; clients must not count an interrupted stream as completion. Completion tokens and reasoning tokens come from native token-phase accounting, not characters or an external tokenizer. Stops or EOS normally finish `stop`; the configured output limit finishes `length`; properly emitted closed calls finish `tool_calls` unless the limit was reached.

Unsupported generation controls receive a 400 naming the field. Examples include legacy `functions` / `function_call`, prompt-cache retention, thinking-token budgets and priority guarantees. Unknown nonempty fields are not assumed harmless. A null, false, zero or empty compatibility member is only tolerated according to the actual reader's rules.

<a id="json-answers"></a>

#### JSON answers

With `json_object` the answer is a JSON object; with `json_schema` it is JSON that fits the schema, `strict` or not.
Reasoning is not held to it: the answer begins behind it. A limit (`max_tokens`, the context) or a `stop` string may
still cut the answer, which then finishes `length` or `stop` before its JSON ends.

How it works: the cards sample and draft as always, and the server checks every token drawn. One that would leave the
format is never given out; another is drawn from the same logits among those that fit, by the same temperature, `top_p`,
`top_k` and seed. So an answer that fits by itself is, token for token, the one drawn from the same prompt without a
`response_format`.

- **Say it in the prompt.** A schema is written into the prompt on the first system message, as the model's reference
  encoder writes it (a system message is added where there is none). `json_object` is not: ask for JSON in the
  messages. A model not told of JSON opens with prose: tokens are then drawn again and rows run again, and the answer
  is poor. Measured on PP5 with 20 questions, six at a time: without a word of JSON one token in 45 was drawn again at
  temperature 0 and one in 35 at 1 (rows run again: one in 60 and in 44); with "Answer as JSON." one in about 980 and
  no row.
- **An answer that does not keep to it ends.** After 64 tokens drawn again, plus one for every 8 tokens of the answer,
  the request ends with the error code `response_format_unmet`. So does one whose next fitting token is not found within
  about a tenth of a second, which takes a schema with dozens of alternatives open at once. The server and its other
  sessions go on. A token drawn again under such a schema may leave the least likely ones out of `top_p` and `top_k`.
- **Schemas read:** `type`, `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`,
  `const`, `anyOf` and local `$ref` (`#`, `#/$defs/…`), with notes such as `title` and `description`. Any other
  keyword is refused with 400 and its name (`schema_keyword_unsupported`), never ignored.
- **Limits**, each a 400 with its code: 64 KiB of schema, 32 levels of it, 4,096 parts, 256 properties an object, 64
  alternatives at one place, no `$ref` that leads back to itself without a value between. An answer nests at most 64
  deep, not counting what is inside a value of `enum` or `const`.
- **Stricter than the schema:** an `enum` or `const` value has one spelling (`json.dumps`'s), a key beside the declared
  ones holds no escape, a declared key comes once, and white space is at most 128 bytes in a row.
- `GET /v1/anemone/stats` counts `constraint_redraws`, the tokens drawn again, `constraint_reruns`, those whose row had
  to run again first because another session's step had begun, and `constraint_redraw_ms`, the time the server took to
  draw them, in which it begins no step for anybody.

It is refused with 400 on a server whose steps leave no whole row of logits to draw from: with
`--original_head_offload=1`, and with a `--batch_rows` given by hand without `--batch_wide_head=1`, which TP4_PRO's
`--original_batch=1` does not take: leave both out there. The starts that take
BATCH by themselves (TP4_EXL3 and TP4_FITQ where it holds the sessions) have that switch and serve these requests;
v0.0.19 refused them on every BATCH server. On BATCH a token is drawn again before the next step begins, so no row runs
again, and every session of the step waits for it; how long says
[`--batch_wide_head`](models/deepseek_v41_flash/SERVING.md#knob-batch_wide_head). With `--head_screen=1`, PP5's default,
a step leaves none: the first token drawn again behind the answer's first one has its row run once more, for the whole
logits, which costs one step (`constraint_reruns`). The answer's later rows then keep theirs, but for the later steps of
a round that `--draft_round_steps` cuts. The answers and the tokens are the same with `--head_screen=0`.

### 6.3 Stateless Responses

Send complete plaintext history on every request and **`store:false`**. `input` can be a string or supported message/function-call/output items; `instructions` supplies the instruction text. Responses does not restore `previous_response_id`, conversations or encrypted reasoning state. This route is an adapter over the same model/decoder, not a hosted response database.


```sh
curl -N -sS -H "Authorization: Bearer $ANEMONE_API_KEY" -H 'Content-Type: application/json' -H 'x-session-affinity: manual-session-001' -H 'x-client-request-id: request-001' http://127.0.0.1:8321/v1/responses --data-binary '{"model":"anemone","input":[{"role":"user","content":[{"type":"input_text","text":"Write a Python function that adds two integers."}]}],"stream":true,"store":false,"max_output_tokens":256,"metadata":{"session_id":"manual-session-001"}}'
```

Check: `http_responses_stream` — the 6 November 2026 build's native HTTP body reader accepted the body; curl was not sent. Receipt: examples.json.


Responses streaming uses item, text and function events, with terminal completed, incomplete or failed events. It does not use Chat's `[DONE]` protocol as its completion contract. Request identity is computed from the original Responses body and recognized headers before internal Chat conversion. Preserve full prior function calls and outputs when resubmitting history. `source/engine/server/api/server_responses_request.c`.

### 6.4 Tools and their results

Function tools are rendered into the prompt. The engine emits a function call; the application executes the tool and sends the result in later history. Anemone does not run arbitrary tools on the HTTP server's behalf.

| Field | What it does |
| --- | --- |
| `tool_choice: "auto"` (default), `"none"` | The model decides; or the tools are not rendered. |
| `tool_choice: "required"` | The answer is tool calls alone, one or more. |
| `tool_choice: {"type":"function","function":{"name":…}}` | The same, calls of this function alone (Responses: the name beside the type). |
| `parallel_tool_calls: false` | At most one call; with a `tool_choice` that asks for a call, exactly one. |
| `strict: true` in a function | Its calls fit its `parameters` whole; a keyword this server does not read is refused with 400. |

Each of the last four holds the answer to the tools the way [JSON answers](#json-answers) are held to a schema: every
token is checked, and one that would leave the call format, name no declared tool, leave out a required parameter or
give a declared one a value of another type is drawn again. A function without `strict:true` is held to the keywords
read there and the others are passed over. Text may come before the calls unless `tool_choice` asks for one. Reasoning
is not held. The limits are the same, with 1 MiB for the tools; `tool_choice` with a name that no tool has is refused
with the code `tool_choice_unknown`. Servers that refuse a JSON `response_format` refuse these too, and without these
fields nothing is checked: the calls are read as before.



```sh
curl -N -sS -H "Authorization: Bearer $ANEMONE_API_KEY" -H 'Content-Type: application/json' -H 'x-session-affinity: manual-session-001' -H 'x-client-request-id: request-001' http://127.0.0.1:8321/v1/chat/completions --data-binary '{"model":"anemone","messages":[{"role":"user","content":"Get the weather in Rome."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Look up weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"strict":false}}],"tool_choice":"auto","parallel_tool_calls":true,"max_tokens":256,"temperature":0,"store":false}'
```

Check: `http_tools` — the 6 November 2026 build's native HTTP body reader accepted the body; curl was not sent. Receipt: examples.json.


A Responses follow-up can carry the full user turn, function call and result:


```sh
curl -N -sS -H "Authorization: Bearer $ANEMONE_API_KEY" -H 'Content-Type: application/json' -H 'x-session-affinity: manual-session-001' -H 'x-client-request-id: request-001' http://127.0.0.1:8321/v1/responses --data-binary '{"model":"anemone","input":[{"role":"user","content":"Get the weather in Rome."},{"type":"function_call","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Rome\"}"},{"type":"function_call_output","call_id":"call_1","output":"{\"temperature_c\":18}"}],"store":false,"max_output_tokens":256}'
```

Check: `http_tool_results` — the 6 November 2026 build's native HTTP body reader accepted the body; curl was not sent. Receipt: examples.json.


An application must match the model-generated `call_id` rather than always using the illustrative `call_1`. Validate tool arguments before executing them. Partial or malformed DSML blocks can remain text; only properly recognized calls receive tool-call semantics. Streaming calls are delivered as complete call deltas once the native reader has an entire invoke, not as a guarantee of one character per event.

### 6.5 Session identity and cache isolation

Cache identity is not authentication. An API key establishes an authenticated user; client identity signals divide that user's cache namespace. The no-key mode shares the anonymous username `-`, so supply stable explicit identities if isolation is required.

| `--cache_scope` | Namespace | Consequence |
| --- | --- | --- |
| `0` (default) | Authenticated user plus every supplied recognized identity | Keeps sessions/projects distinct. Keep the complete set of identity values stable across turns. |
| `1` | Authenticated user only | Explicitly permits that user's sessions to share eligible prompt content. |
| `2` | Global | Explicitly permits cross-user/session content reuse; not the default isolation policy. |

Recognized body strings are `user`, `user_id`, `safety_identifier`, `prompt_cache_key`, `cache_salt`, `session_id`, `conversation_id`. Recognized metadata strings are `session_id`, `sessionId`, `conversation_id`, `conversationId`, `prompt_cache_key`, `cache_key`, `user_id`. Missing, null and empty strings add no identity. Values are exact decoded UTF-8, with 512 bytes per string and 8,192 bytes in the tagged namespace; bad types/limits and repeated recognized headers return 400.

Recognized headers are `session_id`, `session-id`, `x-session-id`, **`x-session-affinity`**, `x-opencode-session`, `x-opencode-session-id`, `x-conversation-id`, `agent-session-id`, `x-litellm-session-id`, `thread-id`, `x-openwebui-chat-id`, `x-openwebui-user-id`, `x-task-id`, `x-opencode-project`, `openai-project`, `openai-organization`, `x-claude-code-session-id`. Their tagged presence matters: sending a session ID in a different recognized header is not necessarily the same namespace.

**`x-client-request-id` is ignored for cache identity.** It can vary per request. It is not a replacement for a session identifier. A stable `session_id` body value and/or `x-session-affinity` header can preserve a namespace; changing either recognized value changes the namespace in scope 0. Do not confuse `x-client-request-id` with the recognized `x-session-id`. See `source/engine/server/server_cache.c`.

Namespace equality is only the first reuse gate. The engine also checks the rendered token prefix, reachable state, cold provenance, compressor boundaries, snapshot arithmetic salt, images and the selected exact-reuse policy. `cached_tokens=0` can therefore be correct even with a stable session ID. It counts the prompt tokens a request did not read: where a continuation has to read the end of the kept prefix again for the last layers' state, or all of it, those tokens are not in it. A grace interval reduces needless eviction when another unprotected idle slot is available; it does not reserve a slot or refuse new work when every slot is protected.

`--prefix_reuse=0` forces cold prefill and conflicts with a session directory. Mode 0 of `--prefix_reuse_exact` is the legacy policy, not a blanket same-bits assertion. Modes 1 and 2 restrict reuse to qualified same-length cold-provenance prefixes and compatible row-invariant forms; growing stable-prefix reuse is available through the main, default-off `--prefill_prefix_stable=1` form and its own admission gates. A snapshot persists model state, not a stored Responses object. Snapshot v5 preserves the complete namespace; unscoped old v3 files are not silently imported into scoped reuse.

### 6.6 Stable prefixes, session forks and parent hints

`--prefill_prefix_stable=0` retains the legacy cold form. Opting into1 creates a **new numerical identity**: fixed-capacity prefill forms and closed eight-row prefixes. Its own-cold references are separate from stable0. It requires TP4_EXL3/BF16, CE5, column owners and invariant THIN/BATCH bits, matched FULL/WIDE split modes, gather0, full/cone/skip1, one chunk, both chunk caps0, sufficient margin, wide1024 or2048, and reserved multi-slot prefill. Images and a session directory are refused on this main stable path. Copy32 and checkpoint-bearing v5 snapshots are **branch, not in main yet**.


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=2048 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=2 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --card_memory_kept_free_mib=0 --draft_policy=0 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --batch_core_once=2 --session_slots=1 --prefill_prefix_stable=1 --prefix_reuse=1 --prefix_reuse_exact=2 tokenizer.bin model.exl3map
```

Check: `stable_prefix` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


`--session_fork=0` remains the default. Opting into1 permits an independent child-slot copy only after matching the authenticated hard owner and a qualified stable1 donor. Startup also requires scope0 and immutable producer cold-plan capability; that capability is derived by the engine and is not a user flag. With stable0, a parser-accepted fork flag does not authorize cross-session copies: the runtime falls back cold. No-axis defaults and same-session prefix policy are not promoted to a new exactness claim by enabling forks.


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=1 --step_graphs=1 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_learned_acceptance=1 --draft_base_us=13000 --draft_tail_us=0 --draft_row_us=1200 --tp_split_least_rows=512 --card_memory_kept_free_mib=0 --batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8 --batch_wide_head=1 --batch_draft_rows=1 --draft_policy=0 --batch_core_once=3 --draft_session_acceptance=0 --batch_plan_ties=0 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --session_slots=8 --prefill_first=1 --prefill_decode_rounds=1 --prefill_decode_waiters=0 --prefill_order=2 --key_file=/secure/anemone.keys --session_fork=1 --prefill_prefix_stable=1 --prefill_decode_rows=0 --prefill_chunk_rows=0 --cache_scope=0 --prefix_reuse=1 --prefix_reuse_exact=0 tokenizer.bin model.exl3map
```

Check: `fork` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


A donor must be idle, not read-leased, from a different complete namespace, and carry valid ordinary state, live generations, prefix reach and stable provenance. Anonymous namespaces cannot establish authenticated hard ownership. Failed/cancelled copies must drain and clear unpublished destination history; backend failure poisons the engine. Checkpoint-only donor state and branch v5 imports are not admitted by this policy.

With forks enabled, `x-anemone-fork-of` is a session hint and `x-codex-parent-thread-id` is a thread hint; the latter can also occur in Responses `client_metadata`. Responses `client_metadata.session_id` and `thread_id` are additional tagged namespace signals in this mode. Hints are not ownership credentials and do not join the child's namespace. Values must be valid nonempty strings of1–512bytes without control characters, duplicate hint headers refuse, and supplied aliases must agree. A thread hint never matches a root-session identity. With forks disabled these fork-specific identity extensions are not enabled. `source/engine/server/server_cache.c`, `source/engine/server/server_forks.c`.

### 6.7 Pi configuration

Use the installed Pi agent's `~/.pi/agent/models.json`. Merge this provider/model
entry into the existing file; preserve unrelated providers. The display name is
exactly **Anemone DeepSeek-V4.1-Flash-1017**. The wire model ID stays `anemone`,
matching `--model_alias=anemone` in the
[complete server commands](models/deepseek_v41_flash/SERVER_PROFILES.md#choose-a-recipe). The name does not
select an exactness tier, allocate contexts or promise four 1M sessions.

This is a template: replace the entire `baseUrl` and `apiKey` placeholder strings
before connecting. `baseUrl` is the endpoint reachable from the Pi client,
ending in `/v1`. For Pi on the same host as the example server, that is
`http://127.0.0.1:8321/v1`. For `apiKey`, use the literal JSON expression
`"$ANEMONE_API_KEY"` after setting that environment variable privately as below.
Pi's [provider documentation](https://raw.githubusercontent.com/badlogic/pi-mono/main/packages/coding-agent/docs/models.md)
describes its environment interpolation; no credential command is needed.

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "anemone": {
      "baseUrl": "<populate>",
      "api": "openai-completions",
      "apiKey": "<populate: see the private key instructions below>",
      "models": [
        {
          "id": "anemone",
          "name": "Anemone DeepSeek-V4.1-Flash-1017",
          "reasoning": false,
          "input": [
            "text"
          ],
          "contextWindow": 65536,
          "maxTokens": 8192,
          "samplingParams": {
            "temperature": 1,
            "top_p": 1,
            "reasoning_effort": 0,
            "store": false
          }
        }
      ]
    }
  }
}
```

`input` enables text only. `reasoning:false` and the explicit request effort 0
keep this entry on the documented no-reasoning route. The sampling defaults are
T=1/top_p=1 and `store:false`; they are accepted Anemone request fields. This
configuration does not claim source-identical stochastic tokens. See
[request controls](models/deepseek_v41_flash/SERVER_PROFILES.md#request-sampling-and-output-controls) for
T0 fixtures, reasoning and the difference between startup defaults and HTTP limits.

Set the two client limits to match the server you actually started:

| Running server recipe | `contextWindow` | Example `maxTokens` | Scope |
| --- | ---: | ---: | --- |
| Original balanced | 65536 | 8192 | Matches the published per-slot allocation; no full-context or Pi-session qualification is inferred. |
| EXL3 balanced or separate guard | 65536 | 8192 | Same client limits; the guard's identity/quality limits remain separate. |
| Original strict exact | 512 | 128 | One session only; the complete Pi prompt, tool definitions, history and output must fit 512. This is not an agent-session qualification. |
| Checkpoint 1214 (`original_1214`, `fitq_1214`) | 1048576 | 262144 | The profiles pin no context: each session holds the default 1,048,576 tokens, and prompt plus output must fit it. |

These are per-request/per-slot values. Increasing `contextWindow` in Pi does not
allocate memory or raise the engine limit. The complete prompt plus output must
fit the slot, so `maxTokens` alone is not a total-context allowance.

#### Create the server's user/key list

Run the following from the built repository on the server, choosing a new private
file. The first command refuses to overwrite an existing list. Generated keys go
directly into the file; they are not printed to the terminal:

```sh
(
  set -e -C
  umask 077
  ./build/release/anemone keygen --user=alice > anemone-users.keys
  ./build/release/anemone keygen --user=bob >> anemone-users.keys
  chmod 600 anemone-users.keys
)
```

Use one unique username/key per line, up to 64 users. Names contain 1–32 ASCII
letters, digits, dot, underscore or hyphen. Keygen emits the username, underscore
and 64 lowercase hex characters; the **complete line** is that user's bearer
key. Duplicate users/keys and malformed lists refuse. The file must be a nonempty
regular file with no group/other permissions. The server's named-user list and
the detached `stats` client's single-key file are different formats.

Keygen obtains 32 random bytes (256 bits) with Linux `getrandom(..., 0)`, using
the kernel's cryptographically secure random source and waiting for its
initialization. The implementation retries interrupted/partial reads, fails on
other read errors and clears its temporary random buffer. See
[Linux getrandom(2)](https://man7.org/linux/man-pages/man2/getrandom.2.html) and
[the implementation](../source/engine/server/server_keys.c).

Add `--key_file=/absolute/private/anemone-users.keys` to the chosen full serve
command, **before its two data filenames**. It is read at startup. All routes
except health then require a valid key; the file is a user list, not an environment
variable or a JSON object. See [server authentication](#811-http-server-authentication-and-queues).

Give the Pi client only its own complete user-key line through a private channel.
In **Bash** on that client, enter it without putting the value into a command or
shell history, then start Pi from that environment:

```sh
IFS= read -r -s -p 'Anemone user key: ' ANEMONE_API_KEY
printf '\n'
export ANEMONE_API_KEY
```

Set the template's `apiKey` to `"$ANEMONE_API_KEY"`; Pi resolves it in its own
process. In Pi, open `/model` and select `Anemone DeepSeek-V4.1-Flash-1017` from the
`anemone` provider. For a server of checkpoint 1214 started with its profile
(`--model_alias=DeepSeek-V4.1-Flash-1214`, [SERVER_PROFILES.md](models/deepseek_v41_flash/SERVER_PROFILES.md#checkpoint-1214-pp5-and-tp4_fitq-new-in-v0014-beta)),
set the model's `id` to `DeepSeek-V4.1-Flash-1214`, its `name` to `Anemone DeepSeek-V4.1-Flash-1214`, `contextWindow`
to 1048576 and `maxTokens` to 262144 (the limits table above). A static shared session header would collapse independent
sessions; use the client's supported per-session identity mechanism when needed.

The template and balanced/exact capacity variants passed the installed Pi 1.3.0
public JSON schema on Linux. Actual CLI key generation, private file creation,
native user-list parsing and duplicate/permission refusals were checked with
disposable keys that were deleted without printing them. The public Pi loader
was inspected without loading user configuration, auth storage, extensions or
credential commands. This checks configuration structure and Anemone key handling;
it is not an end-to-end Pi tool/reasoning/streaming run. The separate four
[model/HTTP smokes](models/deepseek_v41_flash/SERVER_PROFILES.md#evidence-and-limits-of-this-setup-check)
passed on their stated 6b9/spdx_02 epoch.

### 6.8 Codex CLI configuration

Merge this provider into the Codex user configuration. `env_key` names the variable without a dollar sign; it does not contain the secret. The provider uses HTTP Responses with SSE and disables the WebSocket transport because Anemone exposes HTTP here. [Official OpenAI configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference).

```toml
model = "anemone"
model_provider = "anemone"

[model_providers.anemone]
name = "Anemone"
base_url = "http://127.0.0.1:8321/v1"
env_key = "ANEMONE_API_KEY"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
```

Select the `anemone` provider/model in Codex and keep the server alias consistent. The client must send full plaintext history with `store:false`; a client version requiring stored response chains, encrypted reasoning restoration, hosted tools or unsupported strict schemas needs adaptation. This connection template and syntax checks do not establish that every feature of every Codex release is supported. Anemone's actual refusal identifies an unsupported request field.

## 7. Four-axis configuration

### 7.1 Availability and meanings

**All four selectors are main options at 69d4d96.** The shipped resolver, registry and generated help are authoritative; the Phase1 e4c188e catalog is retained only in the archived Phase1 packet. They apply to generate, serve and capture. Capture refuses multiple. There are no named presets, aliases or `--profile=NAME` in the current four-axis design. Do not copy historical profile examples from an old R&D note. Pinned axes, registry.

| Axis | Every value and its meaning |
| --- | --- |
| `--category` | `code`: code workload priority; `prose`: prose workload; `structured`: structured output; `vision`: vision benchmark category, held; `balanced`: beneficial across applicable measured workloads; scope and missing mixed-user gates are stated per strategy. On every GPU split the balanced category set is empty. On PP5 and TP4_PRO, code adds draft depth 7 (`--draft_block=7 --draft_positions=7`); on TP4_EXL3, fixed draft prices (`--draft_policy=0`), and prose and structured keep the BATCH step menu (concurrency=multiple only). |
| `--exactness` | `exact`: reference arithmetic after all required equivalence/state/form gates; `balanced`: current HC/current forms, no newly selected unqualified loss; `fast`: identical selectable non-lossy balanced plans, plus separately qualified accuracy/speed tradeoffs. Original weights admit the bounded PP THIN serial M1 exact recipe described in section 9.7. Exact runs one session at its reference recipe's context limit, the one exception to "no row pins the context or the slots" (PP5: `--context_tokens=512 --session_slots=1`, the official reference refuses a longer context; TP4_EXL3: `--session_slots=1` at the default context). On TP4_EXL3, exact is the same shaping and strictness on quantized weights, not official-exact (owner, 6 Nov): `--numerics=exact --tp_wire_bf16=0 --speculative=2 --rows=8` (exact numerics, the reference order, the FP32 wire, pipeline depth 1, one session; the exact-FP32 arm measured for the per-split tables on 8 Nov 2026, 158.1/117.2/85.8 tok/s C1), and startup logs `axes class=exact shaping on quantized weights (not official-exact)`. Exact never carries relaxed numerics or the BF16 wire. On TP4_FITQ2 fast uses 4,096 rows, joins the last step and selects faster prompt arithmetic. |
| `--concurrency` | `single`: the split's C1 route (PP5: `--rows=8`, the rows its base's draft block 7 needs; PP5_FITQ2's serve: plain PP5's draft, one user writes 122.8 tok/s in place of 105.9 with stories and 240.3 in place of 227.8 with code, 28 December 2026, 3.25 bpw map, while 16 users would lose 2.3 % and 1.1 % ([`--draft_policy`](#knob-draft_policy)); TP4_PRO and TP4_EXL3: the base itself, at pipeline depth 2, measured at 1 serving slot); `multiple`: C2–C8 recipe (PP5_FITQ2's serve at the default start's pipeline depth of 5, for its steps take several users; PP5 at pipeline depth 8, measured at 8 serving slots, on serve with the experts' scale codes in 4 bits, `--expert_scale_bits=4`: the same bits, 8 sessions of 1M in place of 6, for one stream behind 99,175 tokens at 105.1 tok/s in place of 105.8, six together at 324.5 in place of 322.1 and a cold prompt of 99,162 tokens after 16.07 s in place of 15.96, 22 Dec 2026; `--expert_scale_bits=8` beside it takes that back, and loads a pack whose codes do not fit 4 bits, which such a serve otherwise refuses by name once it is loaded; TP4_EXL3 BATCH, which on serve applies up to `--session_slots=32` (max: the fit's count up to 32; 8 sessions a step, more of them in turns), above it the row runs its concurrency=balanced row, thin steps for as many sessions as fit; held on TP4_PRO); `balanced`: nothing beyond the base. No axis set pins `--context_tokens` or `--session_slots` (9 Nov: context is the user's choice, default 1M, and serve takes as many sessions as fit, `--session_slots=max`, the raw defaults since U5a); only the exact reference recipes keep their own geometry (see exactness). A TP serve of several slots with the device draft and no explicit depth or BATCH takes `--pipeline_steps=2` (the TP bases' depth; one flight is refused there), and the `TP queue depth` startup line says it was the default; an explicit `--pipeline_steps=1` with several slots still refuses. This is not a numeric slot count. |
| `--focus` | `balanced`: measured tradeoff among objectives; `ttft`: time to first token; `decode`: output rate; `prefill`: prompt-processing rate. A focus name does not promise a latency bound. TTFT gives a PP5 serve `--prefill_lead_chunks=3`: of prompts read together the first answers sooner, the last later, and the total rate falls (two cold prompts of 53,865 tokens: the first token of the first 19.3 -> 13.9 s, both together 5,535 -> 5,458 tok/s); on PP5_FITQ2 ttft and prefill give the serve `--decode_lane=2` for its 5: a cold prompt of 60,000 tokens beside 8 users has its first token after 15.7 s, not 19.7, and the users write 299 tok/s together, not 356 (28 December 2026, 3.25 bpw map); it adds nothing on the other splits. Decode adds the L4 layout on PP5 and gives its serve `--decode_lane_hold=100`: beside a prompt that is read, running answers are faster and the prompt's first token comes later (23 December 2026, one run an arm, a cold prompt of 53,863 tokens sent beside the answers: while it is read one decoder runs at 56.9 -> 80.3 tok/s and three at 54.3 -> 76.4 tok/s each; over the whole answers, which begin before the prompt and may end after it, that is 78.1 -> 87.5 and 67.9 -> 82.8 tok/s; the prompt's first token comes after 10.57 -> 11.45 s and 12.30 -> 13.75 s; on the base's R5 layout a follow-up turn among six conversations 0.89 -> 1.14 s). PP5_FITQ2's serve keeps its decode lane as it is; there `--lane_pair_steps=4` lets 12 and 15 users beside a cold prompt of 60,000 tokens write 416 and 465 tok/s together, not 387 and 394, the prompt's first token comes 3.3 and 4.4 s later, and 5 and 8 users gain nothing. Prefill gives a PP5 serve `--prefill_mixed_chunks=0`: a long prompt read beside others ends 1 to 4 % sooner, and a short one behind it waits longer (869 tokens 1.33 -> 2.50 s). Decode also gives arm 1 (`--draft_policy=1 --draft_session_acceptance=6`) with 6 rows (`--rows=6`) on TP4_PRO, and layer drafting on TP4_EXL3. |

`--placement` picks the GPU split, and each split has its own table: PP5 (the default when `--placement` is omitted), PP5_A4NX, TP4_PRO, TP4_EXL3 (EXL3 weights), TP4_A4NX and TP4_FITQ. PP5_FITQ2 runs PP5_A4NX's table and TP4_FITQ2 TP4_FITQ's, each with words of its own in place of some, which `anemone help axes` lists behind the bases. The resolver never switches the split. Each selected axis value adds its knob set to the split's **base**, and each knob belongs to one axis per split, so the sets never conflict. The base is the set of knobs whose effective value is the same in every measured route of the split, less the measurement-protocol pins and the knobs the axes own (pipeline depth, draft policy, draft costs and session acceptance), and less every pin that equals the split's raw engine default; `anemone help axes` prints each base with the raw-default pins it omits:

DeepSeek-V4.1-Flash's split bases: [SERVING.md](models/deepseek_v41_flash/SERVING.md#axes-split-bases).

A generate or serve without axis flags takes the balanced row. On TP4_FITQ2 a sum card selects multiple unless you give a concurrency. The owner's rule, 1M context per session (`--context_tokens=1048576`) and on serve `--session_slots=max`, is the raw defaults, and no axis set pins either. `--session_slots=max` (serve only) parses as 8 for every parse-time default and admission check; a max that resolves to one session then takes the defaults of `--session_slots=1` (each serve's pipeline depth with the device draft, TP4_EXL3's draft depth policy), so one session runs what an explicit count of one runs, however it was reached (TP4_EXL3 at 1M up to v0.0.18, whose cards held one: the measured one-slot recipe, fixed draft depth); and while only one session's command is live, a thin serve of several sessions on TP4_EXL3 or TP4_A4NX drafts at that fixed depth too ([`--draft_lone_fixed`](#knob-draft_lone_fixed), default 1); at the planning step the engine's own host fit takes the most sessions, by bisection over 1..1024 (SERVING_SLOTS_MOST, a bound on the index arithmetic, not a cap), whose placement fits the cards' budgets (PP5: the placement passes, no routed expert in host memory, the plan and every arena within its card's budget; the TP splits: the TP plan, each trial made and released, then made once at the count found). Max and 1M context are also the raw defaults (owner, 9 Nov: "allow as many as 1M context can fit"; "if a user wants only 256K, then you can multiply sessions by 4x"): at 1M, measured 16 Nov 2026 on v0.0.3-alpha, a plain default serve of each split on the reference machine (the placement, the tables, the pack or map and its verified copies, no other option; no other engine on the cards) fits PP5 5 sessions, TP4_PRO 1 and TP4_EXL3 1 with the 2.9 bpw map (2 with the opt-in 2.68 bpw map), each start printing `session slots: max -> N of 1048576 tokens each`. Measured 16 Nov 2026 on v0.0.3-alpha (each serve's own `session slots: max -> N` line on the reference machine, nothing else on the cards; PP5's cards, free/budget MiB in its card order: 64438/64182 64597/64341 64597/64341 64597/64341 96621/96365), the sessions that fit are in the table below. PP5 grows less than the context shrinks: its first card binds, and there a session also takes 80 MiB of image embeddings (from v0.0.18-beta fewer where that wins a session: [`--image_session_rows`](#knob-image_session_rows)) and 32 MiB of window rings whatever its context. An explicit `--session_slots=N` the cards do not hold is refused before any load, with the most that fit at that context and the longest context at which N fit; nothing is shrunk. On PP5 the screened head's 84 MiB on the PRO take no session: a count that the cards hold only without them, or one session more at max, runs the same command again with `--head_screen=0`, the same outputs, and says so. Only memory makes a count not fit: a refusal of the placement or the plan (a layout, a DSpark card rule) is reported by its own step at one session, and a context that is not a multiple of 16 tokens is refused at parse. A TP4_EXL3 BATCH serve's fit bisects 1 to 32 sessions (its round table's), its BATCH arena and step graphs counted, and its refusal gives the most that fit and the longest context of its count; a serve with BATCH knobs takes `--session_slots=max` or a count up to 32 (TP4_A4NX: 8; original BATCH: exactly 8). At the resolved count each BATCH program's draft walks are clamped to the sessions, 8 at most, and programs larger than the first that holds a whole step of them are not prepared. A knob that serves one session (`--official_reference`; `--prefill_prefix_stable`, `--prefix_reuse_exact` or `--session_fork` without `--prefill_first` or `--prefill_order`) given without `--session_slots` takes one session and says so (`serve: <knob> serves one session...: --session_slots defaults to 1`); with an explicit count above 1, or max, it is refused, named. A PP5 serve of several sessions with any device draft (`--draft=dspark` or `--draft=hybrid`) and no explicit depth takes five flights. **Speed above saturation: the aggregate is shared.** PP5 saturates at about C4-C5 (one drawing session a flight; C4 to C8 aggregates prose 415 to 416, code 506 to 511, structured 806 to 812 tok/s) and TP4_EXL3 at about C8; above that the aggregate stays at the saturated rate and each session gets aggregate / C (PP5 prose about 26 tok/s a session at C16, 13 at C32), with TTFT growing with the decoders that share the cards. Sessions take their turns round robin, so none starves. Startup prints `session slots: max -> N of C tokens each; cards (free/budget MiB): ...` (with N = 1, only where one session would not fit under the one-session defaults or they refuse a given knob, such as `--tp_pipeline_overlap` without `--pipeline_steps`, also `(multi-session defaults kept: <reason>)`), and refuses when not even one session fits: the context is never shrunk. When the run's wide steps are wider than 1,024 rows and `--wide_rows=1024` would fit, the refusal says so and how many sessions it holds (TP4_A4NX on the 3.0 bpw map at 1M: `--wide_rows=1024 fits 1`), since the step arrays and graphs of the wider steps alone can decide the fit. A split with a fit ladder (TP4_FITQ: `--exl3_expert_rotation=3` at the command's rows, then with `--wide_rows=1024`, then without the rotation `--wide_rows=1024`, then `--wide_rows=512`, then `--wide_rows=1024 --tp_replicated_embedding=0`, then `--wide_rows=512 --tp_replicated_embedding=0`, the rungs without the rotation each measured to keep the split's outputs of prompts within one chunk; the rotation by layer levels the ranks' weights, so on the K3 map of checkpoint 1214 one session of 1M takes the default's 2,048 rows, and two take 1,024 (20 Dec 2026, one session of 1M: a 50K first token 13.50 s against 14.98 at 1,024 rows without it, MIA one stream 402.2 / 343.2 / 210.4 tok/s structured / code / prose against 398.0 / 339.7 / 209.5); under `--focus=prefill` the ladder opens with the same two rungs, then the embedding not replicated before the narrower rows: `--wide_rows=1024`, then `--wide_rows=1024 --tp_replicated_embedding=0`, then the 512-row rungs, so without the rotation rung 1M serves at 1,024 rows, a first token about 9 % sooner than at 512 for about 2.5 % slower one-stream decode. The rotation changes the TP sum order, so a rotation rung's outputs differ from the no-rotation route at the same rows (golden 435, paired: KL to the golden 0.020474 against 0.020575, level) and the exact recipe never takes one; where the command's settings hold the sessions an explicit `--session_slots` asks for (256K, one session) no rung is taken; last, each rung without the rotation again with `--tp_draft_layers=0`: without the rotation `--focus=decode`'s draft layers leave ranks 1 and 3 short at 1M, so it serves 1M with the default's draft, at `--wide_rows=1024 --tp_replicated_embedding=0` (the embedding not replicated before the narrower rows, as for `--focus=prefill`), and says so before the rerun, `session slots: focus=decode: the axes' --tp_draft_layers=1 dropped to --tp_draft_layers=0 to fit 1048576 tokens`) does not refuse there when a rung holds the sessions: a serve or generate whose settings hold not even one session of the context (or fewer than an explicit `--session_slots`) prints `session slots: N session(s) of C tokens do not fit the cards at this command's settings; the split's fit ladder holds them with <words> (the same outputs): the command runs again with it` (a rotation rung: `(the TP sum order changes: outputs differ from the no-rotation route at the same rows; golden 435 level)`; at `--session_slots=max`: `session slots: max: not one session of C tokens fits the cards at this command's settings; the split's fit ladder holds N with <words> ...`, N the most sessions the rung holds) and runs the same command again in the same process (exec, before any weight loads) with the first rung whose trial plan holds them (at `--session_slots=max` on the elastic pool the rung that holds the most, below), its words taken as the user's. At `--session_slots=max` a concurrency=balanced serve first weighs that rung against BATCH's fit oracles (below), the route of the most sessions (the owner's rule), a tie the rung's, but BATCH's where it holds as many at 2,048-row prompt steps (since v0.0.18) or where the rung's own rows are narrower (since v0.0.19: TP4_EXL3's `--wide_rows=1024`): `concurrency=balanced: thin steps hold 0 session(s) at this command's settings, the split's fit ladder N (one at a time); BATCH's fit oracle: ...; the route of the most sessions (a tie the rung's, but BATCH's over a rung of narrower rows or at the wide rows; BATCH at least 2): <route>`, and where that is BATCH's the command runs again with it, its floor N + 1 (at most what BATCH holds), and its lines name that floor `the least taken over the first run's fit ladder rung` (TP4_FITQ, both maps of 1214 at 512K on the static pool: the first rung's 3 against BATCH's 4 with `--tp_draft_layers=0`). At `--session_slots=max` and from 524,288 tokens of context on, thin steps that hold sessions are weighed too: the rung such a start takes when they hold none runs the command again where it holds more of them than they do, and more than BATCH where concurrency=balanced takes that next (a tie is the rung's where it keeps the command's prompt step rows, but not over BATCH's own set at 2,048), printed as `session slots: max: N session(s) of C tokens at this command's settings; M with <rung>`. TP4_FITQ settings that run the draft layers tensor-parallel without the rotation (`--focus=decode`, `--tp_draft_layers=1` in the command, or `--concurrency=multiple --exl3_expert_rotation=0`) ask for the rung at every context (since v0.0.18): those layers leave ranks 1 and 3 short. Of 64K, on checkpoint 1214's two maps and both pools, such settings hold at most 2 sessions as thin steps, where the rung holds 10 to 14, and 4 to 6 on BATCH, where its ladder held 8 in v0.0.18, BATCH's most then (since v0.0.19 as many as fit, up to 32). On the elastic pool, where a slot holds its session's tokens and not a context, a BATCH that fills its step of 8 sessions, which step together, is taken over a rung of fewer than 12, half as many again, and over one of more where it holds more sessions, or as many at 2,048 rows (TP4_FITQ, checkpoint 1214, 2,048 rows: at 1M BATCH's 12 over the rung's 11 on the K3 map and 10 over 9 on the hybrid, at 512K 19 over 17 and 17 over 15); with `--focus=decode` or `--tp_draft_layers=1` the rung is taken wherever it holds more than BATCH. `--focus=decode` with 1M contexts on the hybrid map then takes a rung of 512-row prompt chunks with the draft on one card, 10 sessions: a cold prompt is read more slowly there than in v0.0.17's chunks of 1,024 rows (6 sessions), which `--concurrency=single` or `--tp_draft_layers=1` beside it keeps, with 7 sessions. On the elastic pool the ladder gives the rung that holds the most sessions (a tie: the earlier), to thin steps and to `--concurrency=multiple`'s BATCH, so from 524,288 tokens of context on a card with more free memory serves no fewer; at shorter contexts a start whose own settings hold one session keeps them, where a card with less memory takes the rung's several. Two starts there keep an earlier rung, and with it its wider chunks or draft layers: a concurrency=balanced one whose BATCH holds its eight takes the first that holds one (steps that run together; where the narrower rung held nine, a card with more memory takes those eight), and one with a `--focus` the first that holds four, with `--focus=decode` also more than BATCH does, or else the one that holds the most (since v0.0.18). On both pools a start at `--session_slots=max` goes on from such a rung to a later one of no narrower rows that holds more sessions (since v0.0.19: `--focus=decode --exl3_expert_rotation=0` at 512K, elastic, from the 512-row rung to `--wide_rows=1024 --tp_draft_layers=0`). The static pool otherwise keeps the first rung too, for its wider chunks, also where a narrower one holds more (TP4_FITQ at 512K with `--concurrency=single`, both maps of 1214, on cards with 3 to 3.5 GiB less free memory than the reference machine's: 1 session at 2,048 rows, 2 with `--exl3_expert_rotation=3 --wide_rows=1024`). At shorter contexts the command's own route stays: BATCH, which steps its sessions together, and with `--concurrency=single` the sessions of the command's settings, one at a time at full speed (TP4_FITQ at 256K: 3 on 1214's K3 map, 2 on the hybrid; `--exl3_expert_rotation=3` holds 6 there and is the user's to give). An explicit `--session_slots=N` keeps N sessions at the command's settings where they fit. At as many sessions the rung's thin steps keep their 2,048-row prompt steps: on the hybrid map at 512K with `--session_slots=2` on both routes, BATCH gave 2 streams 227.0 tok/s against 182.2 but a 50K prompt's first token 15.1 s against 13.2 (21 Dec 2026). A rung whose keys the command gives is skipped, so an explicit `--wide_rows` keeps the refusal and the rerun's own words end the ladder. So is a rung whose rows a given word cannot stand beside: `--prefill_chunk_rows` or `--prefill_decode_rows` above them, or a nonzero `--prefill_tail_rows`, `--prefill_front_tail` or `--prefill_thin_tail` beside a 512-row rung. A width rung keeps the outputs of prompts within one chunk; a longer prompt's chunks round at the rung's rows (13 Dec 2026: a 50K prompt's T=0 text differs at 512, 1,024 and 2,048 rows, not with the embedding not replicated), and the rerun line then says `(the same outputs of prompts within one chunk; a longer prompt rounds at these rows)`. Under the exact recipe (`--numerics=exact`, as `--exactness=exact` sets) a rung's `--wide_rows` word is left out: the width the exact outputs were recorded at stays, only the rung's other words are tried, and where none holds the start is refused. A BATCH serve the user chose (`--concurrency=multiple`, no `--session_slots`) that holds fewer than 2 sessions takes the split's BATCH ladder the same way, at BATCH's own rows (TP4_FITQ: `--tp_draft_layers=0`, then `--tp_draft_layers=0 --tp_replicated_embedding=0`; with the set's `--exl3_expert_rotation=3` the 1214 maps hold 5 sessions of 256K, 3 (K3) and 2 (hybrid) of 512K and 1 of 1M without a rung), one session where no rung holds 2. From 524,288 tokens of context on, on both pools, it also takes the rung that holds more sessions than its settings do (since v0.0.18; at 512K on the static pool 4 on both 1214 maps, at 1M 2); a rung with `--tp_draft_layers=0` runs the draft layers on one card, so a step takes longer (the K3 map at 1M, elastic: 8 streams 392 to 396 tok/s in all against 423 to 426), which the rerun line says, with the `--session_slots` that keeps the settings; a concurrency=balanced rerun keeps its own floor (below). Every serve start also prints `N session(s) fit at C tokens of context on this split; a shorter --context_tokens gives more` (with an explicit count, `; serving S (--session_slots)` before the advice; where a split's served bound holds the count, as TP4_PRO's 6 sessions and 1.5M session tokens do, the line ends `this GPU split serves at most N at this context (its served bound)` in place of the advice). TP4_EXL3's and TP4_FITQ's concurrency=multiple BATCH sets serve up to 32 sessions, 8 of them in a step and more in turns (since v0.0.19; TP4_A4NX's up to 8), so a serve with `--session_slots` above that runs the row's concurrency=balanced row (thin steps) and that line begins `concurrency=multiple:` and ends `; BATCH serves at most 32`; a count from 9 to 32 beside a word BATCH refuses (`--pipeline_steps=2`) runs that row too, as up to v0.0.18: the start prints the refusal, then `concurrency=multiple: the BATCH set was refused (above): the command runs again with thin steps`, and its line ends `; thin steps: BATCH was refused beside this command's words or holds fewer`; so does such a count that the cards do not hold with BATCH, nor with a rung of its fit ladder (TP4_EXL3 at 131,072 tokens with `--exl3_expert_rotation=0 --session_slots=9`): the start prints `concurrency=multiple: BATCH holds N of the 9 sessions: the command runs again with thin steps, one session at a time` (not with a `--batch_rows` of your own, which is refused); `--context_tokens=65536 --session_slots=8` runs BATCH as measured. A concurrency=balanced serve (the default) of TP4_EXL3, TP4_FITQ or TP4_A4NX whose BATCH fit oracle holds at least F sessions prints `concurrency=balanced: N session(s) fit with thin steps ...: the command runs again with it, to serve as many as BATCH fits (at least F; its fit oracle: ...)` and runs the same command again in the same process (exec, before any weight or Engram table loads) with concurrency=multiple's BATCH set, which serves as many sessions as it fits when that is at least F (the thin count, at least 2, or the 8 of a full step where that is taken over more thin steps, below: `concurrency=balanced: BATCH serves M sessions (its floor F: ...)`), else the command runs again with thin steps. On the static pool of TP4_FITQ and TP4_EXL3, from 32,768 tokens of context on, a BATCH that fills its step of 8 sessions is taken whatever thin steps hold (since v0.0.19), 2,048-row prompt steps first: from two users on it gives more tok/s, at 8 about twice. On TP4_FITQ it also holds more sessions there (1214's K3 map at 32K: 15, thin steps 12). On TP4_EXL3 it holds fewer than thin steps (1214's 2.9 bpw map: 9 of 128K, thin steps 13; 14 of 64K, thin steps 21). v0.0.18 served no more on 1214's maps, whose experts did not rotate: a host fit at the reference machine's free memory and up to 6 GiB below it says so, the rule itself asks for the full step alone. The start's lines name both counts: `concurrency=balanced: BATCH, whose sessions step together, is taken though thin steps hold more; --concurrency=single serves the 13`, and `concurrency=balanced: BATCH serves 9 sessions at --wide_rows=2048; at 1,024 rows it holds 12 (--concurrency=multiple)`. A BATCH that fills no step there needs as many sessions as thin steps; where it holds fewer, a line names them, `concurrency=balanced: --concurrency=multiple serves BATCH's 7, whose sessions step together`, where that word serves this count: at `--session_slots=max`, but not where the set's own fit ladder may hold more (TP4_FITQ from 524,288 tokens on, or with `--exl3_expert_rotation=0`). That rule weighs thin steps at the command's own settings; where those hold no session, on cards with less free memory than the reference machine's, the fit ladder's start is taken over BATCH where it holds more sessions. Below 32,768 tokens the route of the most sessions is taken, and so it is at any context where the command sets the plan's memory itself: `--wide_rows`, `--step_graphs=0` or `--exl3_expert_rotation`, on TP4_FITQ also `--tp_router_gather_rows`, `--tp_draft_layers`, `--tp_replicated_embedding`, `--kernel_stack_release` or `--fitq_layer_input_scales`, on TP4_EXL3 also `--exl3_expert_parts`, `--exl3_tc_moe` or `--tp_wire_bf16`. An explicit `--session_slots=1`, concurrency=single, explicit BATCH knobs, an explicit `--pipeline_steps` other than 1 or, on TP4_FITQ, a nonzero `--exl3_expert_rotation` (the rotation rungs' rerun) keep thin steps with no rerun. BATCH's fit is tried at `--wide_rows=2048`, at its set's 1,024 rows, then at both with `--tp_draft_layers=0` where the set allows it: the first that holds F is taken; on TP4_FITQ and, since v0.0.19, TP4_EXL3 the first that fills a step of 8 sessions, also where a later one holds more (the start then says how many 1,024 rows hold, and names `--concurrency=multiple` where that serves them), and where none does the one that holds the most, among equals one at 2,048 rows (1214's K3 map, from v0.0.14's start: 128K 5 -> 8 sessions, 256K 3 -> 6, 512K 1 -> 3). The rerun's environment word `ANEMONE_CONCURRENCY_AUTO` is internal, bound to the process and cleared once read; set by hand it is refused. An explicit `--session_slots=N` or `--context_tokens` wins; with an explicit context, max is the most sessions at that context. **`--axes=off`** runs the raw engine defaults with nothing inserted (the pre-stage-3 no-axis behaviour, used by gates and references that pin their own argv); it refuses together with any axis flag. tp5, tp2_pp2_pro and tp2_single_single_pro have no table: without axis flags they keep their raw defaults, and any axis flag refuses there. An axis cannot silently replace your checkpoint.

The sessions that fit on each of DeepSeek-V4.1-Flash's splits: [SERVING.md](models/deepseek_v41_flash/SERVING.md#axes-sessions-that-fit).

A recipe may yield one of its knobs to the axis that owns it: the recipe's measured value runs wherever that axis's set of the row gives none. The PP5 multiple recipe yields its layout this way to focus=decode and focus=prefill; its draft is dropped for the base's (v0.0.15). Every TP4_PRO row that is not held runs the base (pipeline depth 2, as many serving slots as fit on serve), with the card order it pins (`--card_order=0,1,3,4,2`): the TP model needs the SM_120 PRO at stage 4, and the engine's default order 0,1,2,3,4 puts it at ordinal 2 on the reference workstation (TP4_EXL3 keeps its automatic CMP-only selector). Every TP4_EXL3 row that is not held runs THIN (single, balanced; a balanced serve reruns with BATCH, which serves as many sessions as it fits, where that is at least the thin count and 2, or a full step's 8 on the elastic pool and, from 32,768 tokens on, on the static one) or BATCH (multiple; on serve up to `--session_slots=32`, above it THIN), and focus=decode adds layer drafting on each of them. A declared cross-axis bound is applied at composition, and startup prints it after its key on the `axes from` line: a cap clamps a knob that another source sets above its bound (`--rows` caps the verified draft depth at rows - 1), and a floor raises one below what another source needs (on TP4_EXL3 BATCH, sharded draft rows keep their draft layers, so `--tp_draft_layers` is raised to 1: "--tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)"). AXES.md lists every row with an applied bound. Bounds act on the final values, explicit ones included, and change only inserted knobs: an explicit `--tp_draft_shards=1` keeps the raise and `--tp_draft_shards=0` removes it, and an explicit `--rows` caps an inserted depth at its own value less 1; the note then says "from the user". On TP4_EXL3 the draft's shards need the target head's and its tensor-parallel layers need the draft's shards, so two caps follow an explicit 0: `--tp_head_shards=0` lowers the inserted `--tp_draft_shards` to 0 ("--tp_draft_shards 1 -> 0 (bounded by --tp_head_shards=0 from the user)"), and a final `--tp_draft_shards` of 0, given or so lowered, lowers an inserted `--tp_draft_layers` to 0; a bound reads its bounding knob after that knob's own bounds, so the BATCH floor then raises nothing. An explicit bounded knob is never altered and is validated as usual. Known difference from a development build of 8 Nov 2026 (accepted at the stage 3 review, 9 Nov 2026): `generate` on TP4_EXL3 with category=balanced and concurrency=multiple takes no `--batch_step_us` price (a development build of 8 Nov 2026 inserted 19500), while serve's measured BATCH plan gets the CLI's own menu, and no generate speed is claimed. Category=code runs fixed policy 0 without a menu in both commands (per-split x3); a development build of 8 Nov 2026 did the same on code/multiple/decode, while on code/multiple ttft and prefill it ran batch_adaptive's menu.

DeepSeek-V4.1-Flash's split for original-weight single-user decode: [SERVING.md](models/deepseek_v41_flash/SERVING.md#axes-original-single-user-decode).

The rows cap also bounds `--draft_block`. Where one source of a row sets `--rows` and another sets `--draft_block` or `--draft_positions` above rows - 1, both are clamped, and startup names the clamp, for example `axes from category=code: --draft_block 7 -> 5 (bounded by --rows=6 from focus=decode) --draft_positions 7 -> 5 (bounded by --rows=6 from focus=decode)` on TP4_PRO, or `(bounded by --rows=6 from concurrency=single)` on PP5_A4NX. On TP4_PRO code/single/decode is therefore rows 6, arm 1 and block/depth 5 on the base (pipeline depth 2), the r5s arm measured at one serving slot (232.3 tok/s code C1; the unclamped stack, r5c, ran 208.5 tok/s, 10.2 % below r5s). An explicit `--draft_positions` still wins and is validated as usual (above the clamped block it refuses). The bound acts on the final rows: an explicit `--rows=6` keeps the clamp (the note then says "from the user"), `--rows=8` lifts it, so the sets' own depth 7 is inserted.

Every set is inserted on every row of its split. A set of draft knobs (category=code's depth, focus=decode's arm 1 on TP4_PRO, category=code's prices on TP4_EXL3) acts only with speculation. Every base runs DSpark, so these sets are active on every table row; where the final speculation is off, for example under an explicit `--speculative=0`, `axes from` marks each such line `(inactive: no device draft on this route)`.

The basis of each of DeepSeek-V4.1-Flash's stage-3 route rows: [SERVING.md](models/deepseek_v41_flash/SERVING.md#axes-route-row-basis).

### 7.2 Partial selections and explicit overrides

With **no axes selected, the split's all-balanced row runs** (section 7.1: the base); `--axes=off` keeps the raw CLI defaults with nothing inserted. An unset axis takes its balanced value, so a partial selection resolves to the row with balanced on every unset axis. Under exact, an unset concurrency takes the reference recipe's single session. The startup line `axes gpu_split=<split> tuple=<category>/<exactness>/<concurrency>/<focus>` names the resolved row, and one `axes from <axis>=<value>: <knobs>` line names the axis behind every inserted knob.

Explicit low-level knobs win over axis-inserted settings in either argument order. An explicit BATCH (`--batch_rows`) runs one pipeline step, so a split base's inserted `--pipeline_steps` of another depth yields to it, and startup's `axes from` line says so; an explicit `--pipeline_steps` still wins, and BATCH still refuses any depth but 1. This rule does not waive ordinary numeric, duplicate-option, startup, program or memory gates. Repeating an explicit low-level option is still an error; explicit precedence is not permission to supply two raw values. An explicit override also changes the measured recipe, so the source tuple's performance or identity evidence no longer automatically applies.

A complete TP4_EXL3 tuple of DeepSeek-V4.1-Flash and what it inserts: [SERVING.md](models/deepseek_v41_flash/SERVING.md#axes-exl3-complete-tuple).


A category-only partial takes balanced on the unset axes. On TP4_EXL3, code/balanced/balanced/balanced inserts `--draft_policy=0` and the split's baseline (`--speculative=2 --rows=8,6`); the 6 November 2026 receipt below predates the per-split tables:


```sh
anemone serve --placement=tp4_exl3 --speculative=2 --rows=8 --context_tokens=65536 --category=code tokenizer.bin model.exl3map
```

Check: `axis_partial` — expected refusal of the 6 November 2026 build: axes category=code exactness=unset concurrency=unset focus=unset weight_family=exl3 axes refused: selected values need different settings for the unset axes; supply those axes. No axis defaults have b Receipt: examples.json.



```sh
anemone serve --placement=tp4_exl3 --speculative=2 --rows=8 --context_tokens=65536 --category=prose --exactness=balanced --concurrency=single tokenizer.bin model.exl3map
```

Check: `axis_partial_same_plan` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


These two examples put an explicit depth override on opposite sides of the axes. Both resolve to depth3; explicit aliases also retain the documented override key.


```sh
anemone serve --draft_positions=3 --placement=tp4_exl3 --category=code --exactness=balanced --concurrency=single --focus=decode tokenizer.bin model.exl3map
```

Check: `axis_override_before` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.



```sh
anemone serve --placement=tp4_exl3 --category=code --exactness=balanced --concurrency=single --focus=decode --draft_positions=3 tokenizer.bin model.exl3map
```

Check: `axis_override_after` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


### 7.3 Pinned tuple map and limits

Each non-empty knob set of DeepSeek-V4.1-Flash's splits: [SERVING.md](models/deepseek_v41_flash/SERVING.md#axes-tuple-map).

Holds: vision on every split; exact on TP4_PRO, and on PP5 and TP4_EXL3 with concurrency multiple or balanced; multiple on TP4_PRO. Every value not listed is an empty set over the base; the TP splits' concurrency=single is the base itself. Original exact is admitted only in the bounded serial M1 scope in section 9.7; broader generation/state/cache forms remain open. A fast tuple is its balanced tuple and its split's fast set: on PP5 the pool's FP4 records (`--attention_pool_fp4=1`, lossy with a measured loss) and, under focus=prefill, the PR layout they free memory for ([SERVING.md](models/deepseek_v41_flash/SERVING.md#axes-tuple-map)); TP4_PRO and TP4_EXL3 have none, so there a fast tuple equals its balanced tuple. Other lossy routes require measured error budgets. An unrelated component proof does not close a full tuple's gates.

### 7.4 Mapping individual knobs

The per-knob strategy listings below retain historical declarations, including unselected alternatives. A listing labelled "Shipped resolver writes" records those declared strategy values; the current tuple map and generated axis table determine what is actually selected. The current tables keep the measured TP4_PRO (pipeline depth 2, 1 serving slot) and PP5 (pipeline depth 8, 8 serving slots) recipes as the concurrency sets of their own splits. PP5 policy component declarations do not admit new sets.

Every knob entry below states its numerical class, relevant axis domains, and the actual values written by the pinned S strategies where present. A knob omitted by the shipped resolver remains an explicit user control or inherited raw default; that is not a missing “balanced” value. Resource, authentication and logging knobs are usually orthogonal to the axes. A mapping describes intended optimization scope, not automatic admission of arbitrary joins. The canonical strategies are expanded into real commands in the recipes and examples; their names are documentation identifiers, not selectable CLI profiles.

### 7.5 Native help and held tuples

The shipped binary now exposes generated help and prefix-filtered knob lookup:


```sh
anemone help axes
```

Check: `help_axes` — the 6 November 2026 build's help printed; no model/backend opened. Receipt: examples.json.



```sh
anemone help knobs prefill_
```

Check: `help_knobs_prefill` — the 6 November 2026 build's help printed; no model/backend opened. Receipt: examples.json.

`anemone help --model=FOLDER axes` and `anemone help --model=FOLDER knobs [prefix]` print the axes and the knob rows
of the model FOLDER names, the build's first model by default; a folder the build does not carry is refused.


Original-weight exactness=exact admits the one-session PP THIN serial M1 recipe at capacity 512; on TP4_EXL3 it runs the one-session exact-shaping set (not official-exact). Additional lossy fast routes remain held; fast reuses selectable non-lossy balanced plans unchanged. A feature being merged does not establish its complete model, state or quality qualification. The code/multiple/balanced and other full mixed-envelope holds remain explicit in the current registry. The tuple table below marks every held rule, including mixed rules whose component recipes separately passed. No automatic axis recipe selects order3, stable1 or session_fork1.

## 8. Every knob, grouped by subsystem

Admission shorthand follows the pinned catalog: **G0** is the general exact-case, range/arity, uniqueness, positional-file and loaded-pack contract; **T** adds TP placement/program/state gates; **B** adds compatible BATCH geometry/verifier/cost/slot gates; **F** adds the EXL3 exact-cone/tail prerequisites; **D** is the target-bit evidence condition across speculative verification widths/forms. These labels do not replace the specific interaction text below or authorize an untested join.

Use the complete recipes in [SERVER_PROFILES.md](models/deepseek_v41_flash/SERVER_PROFILES.md) as a starting point; add overrides before the data filenames. The reference below covers every numeric record in main's option table and every custom or auxiliary CLI name. **All main numeric values are unsigned32 decimal scalars or bounded comma lists.** A range shown as parser bounds is lexical acceptance; the following semantic values/gates can be narrower. For lists, the range applies to each element and the listed arity is a maximum, not a requirement to fill zero placeholders. Options precede files and repeated identical option spellings refuse. The distinct draft_positions/speculative_depth aliases share a value but have separate occurrence counters: supplying both is accepted and the later value wins on this main parser. Prefer one spelling. Replicate has its separately documented last-wins repeat rule. No spaces, signs, hex, empty fields or trailing commas are accepted in a numeric list.

Defaults below come from the compiled native parser under raw PP5 and minimally selected EXL3 THIN, then explicit conditional rules in source/engine/cli/. They are not silently copied from the older S catalog. A sample may intentionally set a control to0 to retain/disable a path; the receipt records the actual value. Runtime/weight/card validation remains required for all samples.

The model's own knobs (an option row below source/models/deepseek_v41_flash/, or an environment variable only its units read) are in [SERVING.md chapter 8](models/deepseek_v41_flash/SERVING.md#8-every-knob-grouped-by-subsystem), under the same section numbers.

### 8.1. Loader and turbo replicas

The loader validates the pack/map and every loaded extent. TP card loading and host-arena loading have separate worker pools. Copies mean identical readable logical weight sources, not different checkpoints. Receipted replicas on other physical drives can reduce startup time without changing weight bytes. Direct I/O and page-cache eviction interact with replicas and storage topology; the auto policy is conditional. Replica creation is storage-intensive and should run outside a competing inference/load window. Replicate options are unsigned64 and are the documented last-wins exception to the main parser's duplicate rule.

<a id="knob-card_order"></a>

#### `--card_order`

**Type/range:** unsigned32 comma list, at most 16 elements; parser 0..15; semantic values: 0..15; comma list, at most16. **Default:** Automatic backend enumeration/fill; the TP4 map splits (TP4_EXL3, TP4_A4NX, TP4_FITQ) take four class-80 cards, whatever their name: those with the most memory, the earlier in PCI order of equal ones (v0.0.15; before, four CMPs only). The table's zero is array storage, not a request for card0 only. **Commands:** load, generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Choose backend card ordinals in stage-fill order.

Native help describes the selected path as: `--card_order=1,0,2`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** An explicit order always wins and must fit the selected placement. Whether the model fits the cards taken is the load plan's to say. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. Shipped resolver writes: `original_tp_serial2`: `0,1,3,4,2` (all/generate); `original_pp_depth8`: `0,1,3,4,2` (all/generate); `original_pp_depth5`: `0,1,3,4,2` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0,1,3,4,2` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-reader_threads_per_copy"></a>

#### `--reader_threads_per_copy`

**Type/range:** unsigned32 decimal scalar; parser 1..16; semantic values: 1..16. **Default:** 4, and 16 from a safetensors folder. **Commands:** load, generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Allocate this many asynchronous readers per pack copy.

Native help describes the selected path as: `--reader_threads_per_copy=1..16 (default 4, 16 from a safetensors folder: the PP loader's readers a copy)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to tune the named read/worker path while checking startup time and identical load receipts; it does not tune token generation.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Real PP5 serve loads (15 Nov 2026, from the source and three replicas, A D D A): 4 readers loaded in 16.442 and 16.399 s against 16.854 and 17.207 s with 2 (+3.58 %, spread 2.07 %), every extent digest-checked; 2 is the earlier default. From the 1214 safetensors folder (20 Dec 2026, PP5 at 1M, one start each, until `/health` answers): 69.0 s with 4, 61.4 with 8, 56.5 with 12, 54.7 with 16; 52.6 from the pack with 4. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-tp_load_threads"></a>

#### `--tp_load_threads`

**Type/range:** unsigned32 decimal scalar; parser 0..64; semantic values: 0..64. **Default:** 32. **Commands:** load, generate, serve. **Placement:** all TP placements; original or EXL3.

**Mechanics.** Load TP card weights concurrently; zero keeps the serial loader.

Native help describes the selected path as: `--tp_load_threads=0..64 (default 32; TP placements: the cards' load on N workers beside the host arena's, the same bytes; 0: the serial loads)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to tune the named read/worker path while checking startup time and identical load receipts; it does not tune token generation.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rh04: 32 workers 31.1 s versus 16 workers 33.9 s; same loaded bytes (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-turbo_load"></a>

#### `--turbo_load`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Discover and read receipted replicas beside the given copies, on drives holding none of them; 0: exactly the given copies.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to tune the named read/worker path while checking startup time and identical load receipts; it does not tune token generation.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rh03 serve ready32.48s with replica versus47.93s single-copy and192.18s serial; receipts equal. Joint loader epoch, not an isolated storage benchmark (R&D log, 4 Nov 2026). Measured on 15 Nov 2026 with one binary: PP5 from `TABLES PACK COPY`, whose two copies turned the search off, loaded in 29.63 s against 16.94 s from `TABLES PACK` with the search's four copies. Since 17 Nov 2026 the search runs beside given copies too: a replica on a drive that holds a given copy is refused (`duplicate_physical_device`), a given copy on no described drive (an anonymous `st_dev`: btrfs, ZFS; or a medium that names no drive: overlay, a loop or virtual block device, FUSE, a network filesystem) ends the search with one line naming it (`unknown_physical_topology`: no replica is admitted beside it), a copy on tmpfs or ramfs shares no drive and the search runs beside it, a load given more than one copy prints one `turbo load: the load reads N copies:` line naming each copy and whether it was given or found (a storage profile's tuned load names its copies on its `storage load:` line instead), and `--turbo_load=0` keeps exactly the given copies. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-map_reads"></a>

#### `--map_reads`

**Type/range:** unsigned32 decimal scalar; parser 0..4; semantic values: 0 buffered;1 drop;2 direct;3 direct+drop;4 auto. **Default:** 4 auto:3 when receipted replicas are found, otherwise1. **Commands:** load, generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Choose buffered/direct EXL3-map reads and page-cache eviction policy.

Native help describes the selected path as: `--map_reads=0..4 (default 4: 3 with replicas, else 1; 3: an EXL3 map's aligned pieces O_DIRECT, the rest buffered then dropped from the page cache; 0: all buffered and kept; 1: all buffered then dropped; 2: aligned O_DIRECT, rest kept)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to tune the named read/worker path while checking startup time and identical load receipts; it does not tune token generation.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rh01: modes 0/1/2 TP4 load 36.7..38.4/29.8..31.5/32.3 s; rh08 single-copy mode3 62.5 s versus mode1 45.9 s (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-tp_load_host_threads"></a>

#### `--tp_load_host_threads`

**Type/range:** unsigned32 decimal scalar; parser 0..64; semantic values: 0..64. **Default:** 16; explicit0 inherits tp_load_threads. **Commands:** load, generate, serve. **Placement:** all TP placements; original or EXL3.

**Mechanics.** Load the host arena with this many workers; zero follows TP load threads.

Native help describes the selected path as: `--tp_load_host_threads=0..64 (default 16; the host arena's threads; 0: as many as --tp_load_threads)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to tune the named read/worker path while checking startup time and identical load receipts; it does not tune token generation.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rh03:32 host workers34.616s,8 workers34.780s; rh04 chooses32 card/16 host workers after measured sweep; receipts equal (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-tp_load_copy_split"></a>

#### `--tp_load_copy_split`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0 soonest; 1 fixed roles; 2 roles with stealing. **Default:** 2. **Commands:** load, generate, serve. **Placement:** all TP placements; original or EXL3.

**Mechanics.** Choose the copy of each TP load read. A TP load has two roles: the host arena's chunks and the cards' extents.
- 2 (default): the host arena prefers copy zero and the cards the last copy; on an EXL3 map these are the map's contiguous native extents and a flat replica's EXL3 extents. A role's preferred copy is held for it only while that role has reads left to claim; once it has claimed its last read, that copy serves the other role too, and a middle copy (three or more) serves both throughout. Among the copies a read may use, it goes to the one soonest to finish it.
- 1: each role reads only its preferred copy (the default since 9 Nov 2026, kept for comparison): a middle copy is never read, and a role that finishes first leaves its drive idle.
- 0: every read goes to the copy soonest to finish it, whatever its role.

Every extent is still checked against its digest, with fallback to the other copies. The `TP load roles:` startup line shows what each copy delivered to each role.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to tune the named read/worker path while checking startup time and identical load receipts; it does not tune token generation.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rh06/rh08 with replica reads: fixed roles 29.7 versus 31.0 s soonest; joint policy, no isolated speed claim (R&D log, 4 Nov 2026). On 9 Nov 2026 (TP4_EXL3, two copies, fixed roles) copy 1 sat idle 9.3 s while copy 0 read on; stealing roles were measured the same day, before they became the default. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-tp_load_reads_per_copy"></a>

#### `--tp_load_reads_per_copy`

**Type/range:** unsigned32 decimal scalar; parser 0..64; semantic values: 0..64. **Default:** 0. **Commands:** load, generate, serve. **Placement:** all TP placements; original or EXL3.

**Mechanics.** Limit TP in-flight reads per copy; zero is unlimited.

Native help describes the selected path as: `--tp_load_reads_per_copy=0..64 (default 0; reads in flight a copy at most, 0: no limit)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to tune the named read/worker path while checking startup time and identical load receipts; it does not tune token generation.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rh03:limit4 36.245s,limit8 35.854s; rh01 limit2 79.957s in older epoch. No selected limit improves retained unlimited default (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-rate_mib-replicate"></a>

#### `--rate_mib` — replicate

**Type/range:** unsigned64 scalar; 0..17592 MiB/s (UINT64_MAX /1048576 /1000000000). **Default:** 2048 **Commands:** replicate. **Placement:** all placements/recipes.

**Mechanics.** Throttle replica copy rate in MiB/s; zero is unlimited.

**Use and interactions.** Parser accepts repeated replica options with last value; source/target are positional. Admission: source pack must open; target capacity/receipt/device gates.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/storage/replicas/replicas.c:488, source/engine/storage/replicas/replicas.h. Unmeasured isolated effect. Source: `source/engine/storage/replicas/replicas.c` and shipped knob catalog.


<a id="knob-floor_gib-replicate"></a>

#### `--floor_gib` — replicate

**Type/range:** unsigned64 scalar; 0..17179869183 GiB (UINT64_MAX /1073741824). **Default:** 100 **Commands:** replicate. **Placement:** all placements/recipes.

**Mechanics.** Keep this much free space on replica volumes.

**Use and interactions.** Parser accepts repeated replica options with last value; source/target are positional. Admission: source pack must open; target capacity/receipt/device gates.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/storage/replicas/replicas.c:488, source/engine/storage/replicas/replicas.h. Unmeasured isolated effect. Source: `source/engine/storage/replicas/replicas.c` and shipped knob catalog.


<a id="knob-prune-replicate"></a>

#### `--prune` — replicate

**Type/range:** unsigned64 scalar; 0 or1. **Default:** 0 **Commands:** replicate. **Placement:** all placements/recipes.

**Mechanics.** Remove receipted older-source replicas before copying.

**Use and interactions.** Parser accepts repeated replica options with last value; source/target are positional. Admission: source pack must open; target capacity/receipt/device gates.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/storage/replicas/replicas.c:488, source/engine/storage/replicas/replicas.h. Unmeasured isolated effect. Source: `source/engine/storage/replicas/replicas.c` and shipped knob catalog.


<a id="knob-adopt-replicate"></a>

#### `--adopt` — replicate

**Type/range:** a path, COPY. **Default:** unset. **Commands:** replicate (`anemone replicate --adopt=COPY [--replica_external=0|1] SOURCE`). **Placement:** all placements/recipes.

**Mechanics.** Adopt an existing full copy of SOURCE as a turbo load replica, without copying a byte. It is meant for a copy made before receipts existed, or by hand.
1. The copy must be a regular file you own (not a symbolic link), of the source's size, not the source itself, and on an admitted drive other than the source's.
2. Every block is read with direct reads and checked: the header and tables, the header equal to the source's, and every extent's digest. The file must not change while it is read.
3. Only then is it hard-linked into its drive's replica directory and given its receipt. The copy keeps its own name, so anything that names it still works.

A copy that fails the check gets no name and no receipt, and the first differing extent is named. A copy already adopted is not read again. The directory is the first of the search's directories on that drive that exists, else one made: `$HOME/anemone_engram_rnd/replicas` on HOME's filesystem (where autotune puts the root filesystem's replicas), then `<mount>/anemone_engram_rnd/replicas` and `<mount>/anemone/replicas`. The startup replica search reads the same three directories.

**Use and interactions.** Takes one SOURCE and no DIRECTORY; `--replica_external` applies. Admission: source pack must open; the copy's file, size and drive gates. The check reads the whole copy, so run it in an admitted copy window.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe; every extent stays digest-checked at load. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup. The shipped resolver does not insert this control; it remains explicit, with no automatic axis mapping.

**Measured effect.** source/engine/storage/replicas/replicas.c (replicas_adopt), source/engine/storage/replicas/replicas.h, tests/engine/storage/replicas/replica_adopt_test.c. The check reads the whole copy (517 GB for the original pack). Source: `source/engine/storage/replicas/replicas.c` and shipped knob catalog.


### 8.2. Memory, slots, context and 1M

Context capacity is prompt plus generated tokens per independent slot. Ordinary rows size a THIN verification program; wide rows size prefill programs. Neither is a client batch size or a guarantee of available card memory. The numeric parser deliberately has broad bounds, followed by alignment, placement and prepared-program gates. The planner subtracts kept-free bytes before placing weights/state/scratch. An explicit PP5 layout names selected-card indices, includes every required stage exactly once and is one quoted argv item.

<a id="knob-card_memory_kept_free_mib"></a>

#### `--card_memory_kept_free_mib`

**Type/range:** unsigned32 decimal scalar; parser 0..1048576; semantic values: 0..1048576. **Default:** 0. **Commands:** load, generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Subtract this many MiB from each card's placement budget.

Native help describes the selected path as: `--card_memory_kept_free_mib=N`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. Shipped resolver writes: `batch_fixed`: `0` (all/generate); `batch_adaptive`: `0` (all/generate); `batch_session`: `0` (all/generate); `thin_fixed`: `0` (all/generate); `batch_compromise`: `0` (all/generate); `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate); `thin_full_layers`: `0` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-kernel_stack_release"></a>

#### `--kernel_stack_release`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 the driver keeps its stack memory; 1 it goes back to the cards. **Default:** 1. **Commands:** load, generate, serve. **Placement:** all placements/recipes.

**Mechanics.** With each context the CUDA driver holds memory for its kernels' local memory (registers spilled to memory, arrays on a thread's stack): 1,024 bytes a thread for every thread a card can run. No kernel of the engine has any: the kernel build refuses one. With 1 the engine sets that limit to 0 before the fit reads the card's free memory, so the fit counts the memory it gives back. Startup prints a line a card: `card N: the kernels' stack memory released: X -> Y MiB free`.

**Use and interactions.** `--session_slots=max` fits more (v0.0.17's counts): PP5 at its 1,024 rows: 512K 10 -> 11 sessions, 128K 24 -> 25, 64K 31 -> 32; 1M (6) and 256K (17) keep their count. TP4_FITQ, K3 map: 1M 1 -> 2 sessions (at 1,024 rows instead of 2,048), 256K 6 -> 7, elastic pool at 512K 11 -> 12, and 2,048 rows instead of 1,024 at 64K and at 256K with the elastic pool; hybrid map: no default start changes. `--concurrency=single` gains a session in ten of twenty starts (both maps, both pools, five contexts from 64K to 1M) and on the static pool keeps 2,048 rows in every one; on the elastic pool it takes 1,024 rows at 512K and 1M ([`--session_pool`](#knob-session_pool)). No count falls. These counts are this knob's alone: with [`--fitq_layer_input_scales`](models/deepseek_v41_flash/SERVING.md#knob-fitq_layer_input_scales) the hybrid map holds two sessions at 1M too, by default. At 1M the second session costs one user the speed of a cold prompt, not of decode (22 Dec 2026, development builds; the default's two sessions at 1,024 rows, and in brackets one session at 2,048, which v0.0.17-beta's release executable reads in 10.7 s on both maps and v0.0.18-beta's in 10.2 s on the hybrid map and 10.1 s on K3): a cold prompt of 50,000 tokens takes 12.14 s (11.00) on the K3 map and 12.17 s (11.05) on the hybrid, with `--fitq_prefill_form=0` 14.63 s (12.83) and 14.42 s (12.75); one user's structured / code / prose decode runs at 405.6 / 351.3 / 210.0 tok/s (403.9 / 345.1 / 210.9) on K3 and 389.6 / 336.6 / 196.7 (387.3 / 330.6 / 188.4) on the hybrid. `--concurrency=single` keeps one session at 2,048 rows; two users' figures are in [SERVING.md](models/deepseek_v41_flash/SERVING.md#53b-tp4_fitq-a-fitq-map-rd). 0 keeps the driver's memory. In v0.0.17-beta it also kept the fits of v0.0.16-beta, on TP4_FITQ together with `--fitq_layer_input_scales=0`; v0.0.18 frees other memory too, so there these words no longer do. The driver would take the memory again at the launch of a kernel that has local memory. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** none; no axis value sets it.

**Measured effect.** 22 December 2026, checkpoint 1214, PP5, six sessions of 1M, 0 -> 1: the least free memory while it served 384 -> 532 MiB on the fullest CMP 170HX and 792 -> 1,074 MiB on the PRO 6000 (148 and 282 MiB more), and the driver never took it back: two cold prompts of 53,865 tokens together 20.43 and 20.44 s, six streams 313.4 and 313.2 tok/s in all, an image's first token 0.439 s in both. At 1,536 rows PP5 now holds the same six sessions of 1M (five before): one cold prompt of 53,865 tokens 10.45 -> 10.18 s (5,154 -> 5,290 tok/s), six together 62.91 -> 61.12 s, two together level; at 512K, 128K and 64K it holds one or two sessions fewer than 1,024 rows, which stay the default. The session counts above are the engine's own fit on the host.

Source: `source/engine/backend/cuda/backend_cuda.c` (`kernel_stack_release`), `source/engine/cli/cli_run.c` (`card_stack_released`) and the shipped knob catalog.

<a id="knob-session_slots"></a>

#### `--session_slots`

**Type/range:** unsigned32 decimal scalar, or `max`; parser 1..1024 (SERVING_SLOTS_MOST); semantic values: 1..1024 and max. **Default:** max on serve: as many sessions of the context as the cards hold; on TP4_PRO at most 6 sessions and 1.5M session tokens in all (an explicit count above that is refused at startup, and so is a start whose first card keeps under 1280 MiB free after the arenas; RELEASE_NOTES.md's Limits) (the fit by bisection; parsing and its defaults see 8). On TP4_EXL3 and TP4_A4NX (since v0.0.10-beta) a concurrency=balanced serve (the default: no concurrency axis, or `--concurrency=balanced`) asks, before any thread, card or weight is opened, how many sessions the concurrency=multiple BATCH set fits (a forked child that runs the fit alone, at 2,048 and at 1,024 wide rows); where that is at least the thin count and 2, or at `--session_slots=max` a full step's 8 (on the elastic pool; on the static one with TP4_EXL3 and TP4_FITQ from 32,768 tokens on), the command runs again once with that set and serves that many sessions, on TP4_EXL3 and TP4_FITQ at 2,048 wide rows only where a full step fits there, else at the rows of the most sessions; where 1,024 rows hold more, a start line says how many (TP4_A4NX at 1M: 5 on BATCH at 1,024 rows; the 2.9 bpw map of 1214 at 1M on the static pool: 2 with thin steps and 2 on BATCH, which it serves). Up to v0.0.18 BATCH held at most 8 sessions, and a thin fit of more stayed thin. An explicit count from 2 to 32 (TP4_A4NX: 8) that thin steps do not hold takes the same fit oracles before its refusal: where one holds the count (the set at 2,048 or 1,024 wide rows, then with the row's fallback knobs), the command runs again with it and serves the count (TP4_A4NX at 8 x 65,536 on the 3.0 bpw A4NX map: thin steps hold 5, BATCH with `--tp_draft_layers=0` 8); where none does, the split's fit ladder is asked (TP4_EXL3: `--wide_rows=1024`, since v0.0.19), and where that does not hold the count either the refusal stands, after a line naming the better of thin steps and BATCH, its sessions and route (the fit ladder may hold more). A BATCH set the command's own knobs refuse (the BATCH row's `--prefill_order=3` with `--prefix_reuse_exact`, `--session_fork` or `--prefill_prefix_stable`) holds none: thin steps, no rerun. A late, failed or crashed fit oracle leads to the BATCH rerun all the same (not where the split's fit ladder is weighed: an oracle without an answer then counts as holding none), which runs the command a third time with thin steps where BATCH is refused or holds fewer than its floor; a line says so at each step. **Commands:** serve. **Placement:** all placements/recipes.

In `help axes`, additions marked `(serve only)` do not apply to generate. After fitting the slots, the start names explicit `--pair_max_users` and enabled `--pair_draft_top1` when neither queue can share steps. The lane needs a slot for its reader as well as the writers. It also names a `--step_shell_kernels` mask that needs the other split or BATCH.

**Pipeline step kernels** are selected with `--step_shell_kernels=32`, the default on PP5, PP5_FITQ2 and PP4_FITQ2. PP5_A4NX accepts it and keeps 0. Eight-row steps on CMP use the fixed shapes, with the same bits. `--step_shell_kernels=0` gives the general kernels back. On TP the bit has no effect, and the start says so. TP4_FITQ2 BATCH keeps its own default of 1.

**Pipeline attention** uses the existing `--core_row_blocks` setting. Value 4 adds the two-block scores and joined values for spans of 64 rows beside decoders. TP splits refuse 4. Defaults remain 2 and, on PP5_FITQ2, 3.

On a pipeline, the 32 in `--pair_users_from` and `--lane_pair_users_from` limits the threshold. Even sessions above slot 32 can share steps. BATCH keeps its separate limit.

**Mechanics.** Allocate this many independent active session slots. An explicit count the cards do not hold is refused before any load with the most that fit and the longest context of that count. On a TP4 split of a map a given count may hold a session or more than max finds: only for a given count that fits in no form does a serve run again and take the token embedding and part of the index keys off the cards (`--tp_embedding_in_host`, `--tp_index_key_shares`), the same bits; its steps may then be thin ones or its prompt steps narrower. A serve with BATCH knobs keeps at most 32 open, on TP4_A4NX 8 (max: the fit's count up to that; original BATCH exactly 8). A BATCH step holds up to 8 sessions, or as many as its rows where `--batch_rows` gives fewer than 8. Where more of them decode at once, each step takes the 8 that waited longest: of N open sessions one sits out at most (N - 1) / 8 full steps in a row, rounded down, so at most 1 of up to 16 and 3 of 32 (a BATCH program of R rows, fewer than 8, seats R sessions: then (N - 1) / R). A step with a prompt's last front rows (the front's rows past a multiple of 64) serves that prompt alone and comes on top of these, so beside a prompt that has such rows left a session may wait a few steps more. Up to 8 decoding sessions run as on a serve of 8.

**Use and interactions.** Values above1 require serve; device draft plus THIN multiple slots requires pipeline_steps>1. Measured S10/e4c188e one1048576-token trueTHIN slot allocates with15MiB minimum CMP free: selected8/256, both2048/1024 reference pairs,15MiaAI signatures and cold9 pass; cold3795tok/s, Fraser1435.85/1443.60ms. Capacity plus short requests only, not full1Mwork/pi/peak envelope. Earlier S04 BATCH8/one-verifier slot125MiB/cold3207 retains its different recipe/source. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. Shipped resolver writes: `batch_fixed`: `8` (serve); `batch_adaptive`: `8` (serve); `batch_session`: `8` (serve); `thin_fixed`: `1` (serve); `batch_compromise`: `8` (serve); `original_tp_serial2`: `1` (serve); `original_pp_depth8`: `8` (serve); `original_pp_depth5`: `8` (serve); `thin_full_layers`: `1` (serve). The `original_reference_serial_m1` exact strategy additionally inserts `1` for serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-wide_rows"></a>

#### `--wide_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..4096; semantic values: 0..4096. **Default:** 0 before axes. TP4_FITQ2 takes 4096 with a sum card or fast. **Commands:** generate, serve, capture. **Placement:** all placements/recipes.

**Mechanics.** Prepare a wide prefill program of this many rows; zero disables it.

**Use and interactions.** Nonzero requires prefill_cone and >=64 rows. At 4,096 rows a TP4_FITQ2 serve needs four sessions. With `--session_slots=max` it reports when 2,048 rows would hold more. Overall row capacity must fit the model geometry. A start takes its split's rows from the axis row: 1,024 on PP5, PP5_A4NX and PP5_FITQ2; on TP4_FITQ2 2,048 for one user and, for several, 2,048 on the default start where the cards hold as many sessions so as at 1,024, else 1,024 (`--concurrency=multiple` by hand: 1,024). Admission: G0.

**Precision class:** same bits on TP4_EXL3 at chunks above 64 rows; TP4_FITQ: the chunk's rows move prefill bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. Shipped resolver writes: `batch_fixed`: `1024` (all/generate); `batch_adaptive`: `1024` (all/generate); `batch_session`: `1024` (all/generate); `thin_fixed`: `2048` (all/generate); `batch_compromise`: `2048` (all/generate); `original_tp_serial2`: `1024` (all/generate); `original_pp_depth8`: `1024` (all/generate); `original_pp_depth5`: `1024` (all/generate); `thin_full_layers`: `2048` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-rows"></a>

#### `--rows`

**Type/range:** unsigned32 decimal scalar, or a comma list of two; parser 1..8 each; the second below the first. **Default:** 1 on every raw placement; the usable speculative TP recipes explicitly select8, the thin steps of TP4_FITQ (since v0.0.18) and TP4_EXL3 (since v0.0.19) `8,6`. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Set ordinary THIN step row capacity (and proposal capacity minus one). A second, lower count (`--rows=8,6`) adds a THIN program of so many rows: a step takes the narrowest program that holds its rows, so a lone session's rounds of five drafts (six rows) run in the one of 6 rows while a prompt's steps of 7 or 8 rows keep theirs. A serve with BATCH programs (`--batch_rows`; a TP split's default serve sets them by itself from two sessions on) prepares no THIN program: there the second count does nothing. The second program's step graphs take 4 to 12 MiB a card. The fit keeps 16 MiB for them on TP4_FITQ, on the elastic pool and with `--tp_images=1`, and nothing on another static start. A second count that you did not give yourself never costs a session: where the cards hold one more without it, the start leaves that program out and a line `step rows:` says so. Nor does it cost BATCH, whose sessions step together, its place: a count of 2 or more given under `--concurrency=balanced` is asked of thin steps, BATCH and the fit ladder with that program first, and at `--session_slots=max` BATCH takes a tie over a rung that holds its sessions only without it. On a TP split it costs no other program its graphs either: they are captured last, and where a card has no room for them the start leaves the program out, with such a line.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. Shipped resolver writes: `batch_fixed`: `8` (all/generate); `batch_adaptive`: `8` (all/generate); `batch_session`: `8` (all/generate); `thin_fixed`: `8,6` (all/generate); `batch_compromise`: `8` (all/generate); `original_tp_serial2`: `8` (all/generate); `thin_fixed_fitq`: `8,6` (all/generate); `original_pp_depth8`: `8` (all/generate); `original_pp_depth5`: `8` (all/generate); `thin_full_layers`: `8` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `1` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect, v0.0.18 (23 Dec 2026, TP4_FITQ, thin steps, one user, 1M, `--session_slots=1`, three runs a kind, tok/s structured / code / prose).** K3 map of 1214: `--rows=8` 406.5 / 346.8 / 212.2, `--rows=8,6` 422.6 / 360.0 / 220.2, `--rows=6` 422.6 / 359.6 / 220.2. Hybrid map (K2.5 and K3 with six layers in the original format): 389.1 / 331.9 / 189.1, 405.2 / 345.4 / 196.6 and 405.1 / 344.9 / 196.7. The texts are equal. First tokens of cold prompts are `--rows=8`'s with `8,6` (K3 map: 7 tokens 15.5 ms, 9 tokens 24.3 ms, 1,007 tokens 587 ms); `--rows=6` alone takes a step more (22.7, 25.7 and 593 ms). Every logit with `8,6` equals `--rows=8`'s, on both maps, on golden 54 (7,969 positions) and long54even (6,853).

**Measured effect, v0.0.19 (23 Dec 2026, TP4_EXL3 on thin steps with 1214's 2.9 bpw map (LibertAIDAI, layers 18 to 22 at K2) and `--exl3_expert_rotation=3`, one user, 1M, `--session_slots=1`, v0.0.18's executable, two starts a value and three runs a kind in each, tok/s structured / code / prose).** `--rows=8` 318.4 / 219.1 / 151.1, `--rows=8,6` 328.3 / 225.9 / 155.4; every text at T=0 is equal, and so is every logit on golden 54 (7,969 positions) and long54even (6,853). The second program's step graphs take 4 to 12 MiB a card.


<a id="knob-context_tokens"></a>

#### `--context_tokens`

**Type/range:** unsigned32 decimal scalar; parser 1..1048576; semantic values: 1..1048576. **Default:** 1048576 per slot for every raw placement, generate and serve (owner, 9 Nov); smaller capacities are explicit. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Allocate the maximum prompt-plus-generation context per slot.

**Use and interactions.** Model capacity must be positive and a multiple of16; TP also requires at least16384. Measured S10 trueTHIN one1048576-token slot allocates with15MiB minimum CMP free and short C1/cold/Fraser work passes (gxf_s10_single_1m_strict_s10_v1.json); not full1M work, pi, peak memory or eight1Mslots. Earlier S04 BATCH8/one-verifier125MiB is historical and separate. Capacity is an explicit raw override, not an inserted axis default. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The `original_reference_serial_m1` exact strategy additionally inserts `512` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-layout"></a>

#### `--layout`

**Type/range:** text/enum; <=4096-byte statements joined by semicolon+space: <units>: card <c> or experts kept: <units>: <n>. **Default:** automatic fill **Commands:** load, generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Override the pipeline splits' (PP5, PP5_A4NX, PP5_FITQ2) unit placement.

**Use and interactions.** PP5, PP5_A4NX and PP5_FITQ2 only. Units are embedding/vision/head/draft head or layers a..b, c (up to16 ranges/statement); exact spaces required. Each stage must be assigned once, ranges must exist in order, card indices and kept counts must fit, and card budgets may not be exceeded (placement.h:16..35). Admission: G0.

**Precision class:** order-changing. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. Shipped resolver writes: `original_pp_depth8`: `vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` (all/generate); `original_pp_depth5`: `vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts the pinned card layout in section 9.7 for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


### 8.3. Prefill and chunk planning

One chunk in flight uses the exact cone planner. The front region, full programs behind it, whole256-row granules, tail programs and THIN tail remainders form one planned sequence. Adding ladder entries can reduce wasted work but increases the prepared set and memory. The automatic tail choices are conditional: eligible THIN with wide2048 gets tail448/front2/thin-tail1/fine1; eligible BATCH retains tail128/front1/thin-tail0/fine0 for the measured 1M memory plan. Ineligible routes use tail0. Explicit values override these choices but must pass the shared tail gates.

<a id="knob-full_steps"></a>

#### `--full_steps`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Use full programs behind the prefill front.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `original_tp_serial2`: `1` (all/generate); `original_pp_depth8`: `1` (all/generate); `original_pp_depth5`: `1` (all/generate); `thin_full_layers`: `1` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-chunks_in_flight"></a>

#### `--chunks_in_flight`

**Type/range:** unsigned32 decimal scalar; parser 1..8; semantic values: 1..8. **Default:** 1. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Bound chunk steps in flight; one uses the exact cone planner.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits in the rc02ab recipe; TP4_FITQ: 2 gives other prefill bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `original_tp_serial2`: `1` (all/generate); `original_pp_depth8`: `1` (all/generate); `original_pp_depth5`: `1` (all/generate); `thin_full_layers`: `1` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `1` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** rc02ab exact1 versus2: 30K11.859 ->9.430 s, Fraser2.431 ->1.857 s; same bits in that recipe (R&D log, 2 Nov 2026). Not on TP4_FITQ (t3a, v3 map, 256K, 1,024 wide rows, 1 session, 13 Dec 2026): 2 gave 50K 16.39 s against the controls' 14.77 s (+11 %) and another probe50k text (88f98fb5 against aecdb0ff). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_margin"></a>

#### `--prefill_margin`

**Type/range:** unsigned32 decimal scalar; parser 1..3967; semantic values: 1..3967. **Default:** 127. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Keep this many full rows beyond the prefill cone.

Native help describes the selected path as: `--prefill_margin=1..3967 (default 127; 3967 the reference's; with --chunks_in_flight=1, the exact plan (64-row chunks only where 1,024-row chunks, two in flight, take them): full rows beyond a prompt's cone; fewer: more front rows, the same bits, a kept prefix there runs a cone again)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits on TP4_EXL3 (joint recipe); TP4_FITQ unmeasured. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rc02ab margin127 exact plan: 30K about -1.0 s; joint recipe, same bits (R&D log, 2 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_fast_math"></a>

#### `--prefill_fast_math`

On TP4_FITQ2, `--exactness=fast` selects 61 with a sum card and 49 without one. A smaller width
drops bit 32, giving 29 and 17. An explicit value wins. The usual setting is 0.

Choose 0 for the usual arithmetic or 1 for the CMP router, HC mix and TP4 attention projections
in TP4_FITQ2, PP4_FITQ2, PP5_FITQ2 and PP5. Other placements reject a nonzero value.
The mask accepts values in 0..63 and rejects unavailable bits. Bits 4 (PRO arithmetic) and 8
(packed transfers) require TP4_FITQ2 with a sum card. A nonzero setting can change the answer.

Bit 32 requires TP4_FITQ2 with `--wide_rows=4096`. It applies only to the upper layers
of a merged `--prefill_join_tail=3` pass. Each rank sends signed INT8 partials with an FP32
scale per 128 values. The owner adds the decoded partials in the usual order and packs
the completed sum again for the return. Bit 32 works independently of bit 8 and the fifth card.

Bit 16 selects online attention for the pooled layers of TP4_FITQ2 wide chunks with the rank
core enabled and at least 512 rows per rank launch. A block reads each group of 32 keys once.
It rescales the running FP32 result as the maximum grows. Rounding the weights at each group
can change the result. It needs bit 1 of `--tp_chunk_kernels`, `--core_softmax_once=1` and `--core_row_blocks`
above 0, as they are by default: a start without one of them is refused. Other placements ignore this bit.

Bit 1 covers wide and full prompt programs of at least 512 rows, counted before splitting the
work into halves. Thin steps, the drawing row, decoding and non-CMP stages keep their usual
arithmetic. They can still see different hidden states and KV entries from the prompt.

Bits 4 and 8 apply to programs using `--tp_sum_card` on TP4_FITQ2, including the largest WIDE
program, optional 1,024-row WIDE and the merged passes described under `--prefill_join_tail` below. With 4 the fifth card computes
the shared expert and, on layers 1 through 19 except 2, 8 and 14, the first query and KV products
in its native arithmetic. On those layers the four ranks receive 1,792 BF16 values per row instead
of the 5,120 inputs. Use 4 alone only for tests. The full FP32 routed sums increase traffic.

Add 8 for signed INT8 partial sums with a floating scale per 128 values. With both bits set, the
fifth card also returns routed experts' INT8 inputs with 40 scales per row. Only 4 requires the
extra product weights. Check the printed plan before sizing the pool.

When the CMP runs the front it computes all 384 router scores locally. In whole groups of 64 rows, tensor cores multiply
the BF16 operands and accumulate in FP32. The final reduction adds six partials up to 512 rows and
three above that. This changes rounding and can change the selected experts. Allow 4.5 KiB per
row of capacity with a minimum allocation for 1,024 rows on cards with layers.

On TP4_FITQ2 the same bit covers wq_b, wo_a and wo_b with block-scaled E4M3 weights.
Each rank expands one layer into 20, 16 and 20 MiB of BF16 weights. Both halves read the
same expansion. Row conversion shares scratch with the router, up to 32 MiB for 2,048 rows.
The usual FP16 rounding of the inputs stays. Each dot product now accumulates continuously
in FP32 across 32-input blocks and rescales once before BF16 output rounding. The default
scales and adds the individual block results. This bit keeps the activation quantizers.

Each site has 24 coefficients per row. The stored FP32 weights are unchanged. For each weight, take
the nearest BF16 value and repeat twice on the FP32 remainder. The tensor cores multiply the BF16
streams by all three parts and accumulate in FP32. The site also computes the sum of squares in this
order. It reduces 32 partials per result in a fixed order, then applies the RMS factor. Both reductions
round at different points from the default. Replicated sites use the same order on every CMP. The
setting does not disable activation quantization or change the weight map. Each mix needs
2.8125 MiB plus 4 KiB per row of capacity in the same scratch area as the router and projection rows.

The option participates in session identity. Keep it fixed for a kept prefix. Even with fixed sampling,
a prompt read in different chunk sizes can cross the threshold and reach a different first token. Test
prefix reuse and cold starts separately.

Full-vocabulary KL against original 1214 on the 24 histories, release54, long28 and eight 16K prompts,
and cold prompt tokens per second with the option off and on, are pending paired runs. The isolated
measurements alone give neither result.

<a id="knob-prefill_fast_plan"></a>

#### `--prefill_fast_plan`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Choose the largest fitting prefill program instead of the exact plan.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** order-changing. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_chunk_rows"></a>

#### `--prefill_chunk_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..4096; semantic values: parser0..4096; nonzero multiple256 and <=wide_rows; measured scope<=2048. **Default:** 0. **Commands:** generate, serve. **Placement:** all placements with exact one-flight prefill.

**Mechanics.** Cap all exact-plan prefill chunks.

The parser accepts whole 256-row granules through 4,096. A nonzero cap must fit `--wide_rows`. This parser limit does not extend the measured range or a placement's supported widths.

**Use and interactions.** Requires chunks_in_flight1, prefill_fast_plan0; reject with P exact reuse until combined proof. Admission: G0.

**Precision class:** same bits in the fixed-cap references; TP4_FITQ: the chunk's rows move prefill bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Fixed-cap solo references pass. M7d86c45 default passes three reference fixtures and15/15mixed texts; this is not blanket proof of every cap/placement (packet R&D log, 5 Nov 2026 19:14). TP4_FITQ probe50k T=0 (nsg512, 13 Dec 2026): 512 88f98fb5 against 1,024's aecdb0ff. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_cone_skip"></a>

#### `--prefill_cone_skip`

**Type/range:** unsigned32 decimal scalar; parser 0..3; semantic values: 0 none;1 dead rows of the decoder's attention cores, of a CMP card's wide trunks and of the routed experts;2 last-row cone;3 mode1 with every trunk. **Default:** 1. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Skip dead cone work; modes two/three extend the retained optimization. The routed experts skip on every placement but the tensor splits of the original weights (TP4_PRO and both TP2 splits), whose shards take every row: an EXL3, A4NX or FITQ map's (on the four-card splits with `--exl3_tc_moe=1`), a FITQ 2.0 folder's, and the original ones of PP5, PP5_A4NX and PP5_FITQ2. A PRO card's trunks take every row.

Native help describes the selected path as: `--prefill_cone_skip=0..3 (default 1: a full step's rows past the cone skip the decoder layers' attention cores, the wide trunks of CMP cards and the routed experts (not tp4_pro's and tp2's), the same bits; a later prompt keeping --prefill_margin tokens fewer or more runs no cone again; 2: the last row's cone, one fewer; 3: 1 with every trunk; 0: none skip)] --chunks_in_flight=1..8 (default 1, the exact plan; 2 the reference plan)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_tail_rows"></a>

#### `--prefill_tail_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..448; semantic values: 0,128,320,448. **Default:** 0 when ineligible;128 with eligible wide1024 or BATCH;448 with eligible wide2048+ THIN and with TP4_FITQ2 BATCH. Other BATCH retains128. **Commands:** generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Prepare 128/320/448-row full tail programs; zero disables them.

Native help describes the selected path as: `--prefill_tail_rows=0|128|320|448 (default 128, 448 with --wide_rows=2048 and no BATCH and on tp4_fitq2's BATCH, where it applies: tp4_exl3, --chunks_in_flight=1, --wide_rows of 1024 or more, --exl3_tc_moe=1, --tp_trunk_mma=1: the exact plan's 64-row tail chunks two (320: five, 448: seven or five, else two) a step, each in the 64-row chunk's forms; 0 one a step)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Nonzero only128/320/448; requires TP4_EXL3, chunks_in_flight1, fast_plan0, full_steps1, wide_rows>=1024, TC MoE and trunk MMA. Admission: G0; T; F.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** gsk01 448 versus320 THIN: 2K1696 ->1722 tok/s, cold3798 ->3818; same bits. BATCH defaults128 for memory (R&D log, 4 Nov 2026), but on TP4_FITQ2: 4 sessions of 1M at 2,048 rows, prompts of 471 to 59,189 tokens and next turns of 613 to 8,029: 54 to 180 ms sooner where their last chunks change, the same where they do not (27 Dec 2026); 80 MiB more a card, the host fit holds as many sessions at 64K, 128K, 256K, 512K, 768K and 1M. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_join_tail"></a>

#### `--prefill_join_tail`

**TP4_FITQ2, generate, serve and capture.** Fast takes **3** at 4,096 rows. Otherwise the default is **0**. Use **0** when answers must be repeatable
against the usual settings. Try **2** for a short text prompt alone on the engine when time to the first
token matters more than reproducing the same answer. Even at temperature zero the answer can change.

**How it works.** With **1**, the engine can join the last few chunks into a step of 1,920 or 640 rows.
With **2**, a fresh prompt of 66 to 2,048 tokens also fits in one pass up to the last token. The engine
rounds the space for that pass up to a multiple of 256 rows, leaves the spare rows inactive and reads
the last token separately to start the answer. Longer prompts keep the cuts of **1** where they fit.
For example, 2,700 tokens take 2,048 rows, then 640, then the last 12 including the draw. A rewind
before the last token of a padded pass can require the engine to repeat work.

The pass starts only with no other ready session, no reused prefix, no images and an answer to draw.
It cannot start while another user is writing. A writer arriving after launch cannot interrupt the pass.
Modes **2** and **3** exclude active `--prefill_shared_chunks=1`. With shared BATCH chunks, `--exactness=fast` leaves the join off.
For **1** and **2** use `--wide_rows=2048`, one chunk in flight, full steps and the usual uncapped prompt plan. Leave
the prefill cone and its row skipping enabled for **2**. Allow about **350 MiB extra per card** for
the additional graphs. The least free memory after setup went from 959 to 611 MiB with four sessions
of 1M each. Leave the option off if memory is tight or most requests arrive while others are writing.

With **3** use `--wide_rows=4096`, one chunk in flight, the uncapped plan, full steps and cone skipping.
At 2,562 to 2,817 tokens and from 3,842 tokens the final pass runs the lower layers on up to 2,816
or 4,096 rows and narrows the upper layers to the last 2,688 slots. The engine prices preceding fronts and the final pass
together. The first front takes any spare capacity. The last token draws separately. Another writer
can wait about a second for the largest pass to finish. Answers can change. A rewind before the draw
can repeat work.

With **3** and bit 32 of `--prefill_fast_math`, prompts of 281–320 and 327–513 tokens use a
512-row pass on the four main cards. A 320-row step and a short draw cost less at 321–326.
From 2,818 to 3,841 tokens the engine can place a front before a full 2,816-row pass.
Allow about 35 MiB extra per card for the additional graph.

With **3**, `--tp_sum_card`, all four bits of math 29 and a split minimum of at most 1,024 rows,
the fifth card runs the lower layers of the final pass at 1,024, 2,048, 3,072 or 4,096 rows.
The first three widths keep all rows for the upper layers. They cover prompts of 770–1,025,
1,794–2,049 and 2,562–3,073 tokens. Adding bit 32 extends those ranges to 514–1,025,
1,026–2,049 and 2,050–3,073. With that bit longer prompts can put a front before a full 3,072-row pass.
A 4,096-row pass keeps the usual 2,688-row suffix.

**First token and answers with mode 2.** Checkpoint 1214, 2.60 bits per weight, four CMP 170HX cards, 29 December
2026. All TP4_FITQ2 measurements here used the previous router setting (`--tp_router_gather_rows=1024`).
The current default of 2,048 scores larger chunks locally. The times below are medians to the first
nonempty piece on a server with four sessions of 1M, two starts per setting, 11 cold prompts per length
and start. We compared the generated text through at most 24 tokens. Both starts gave the same counts.

| Prompt tokens | Default (ms) | Mode 2 (ms) | Identical answers out of 11 |
|---:|---:|---:|---:|
| 500 | 375.95 | 246.94 | 6 |
| 1,000 | 576.73 | 373.67 | 5 |
| 2,000 | 800.43 | 692.53 | 4 |
| 2,700 | 1,152.23 | 939.96 | 8 |
| 4,000 | 1,444.05 | 1,448.58 | 11 |
| 8,000 | 2,140.19 | 2,149.85 | 11 |

At 4,000 and 8,000 the cuts stayed the same and there was no speed gain.
In a separate trace of mode 2, copies between cards ran with no arithmetic on any card for 28 ms at
500 tokens and 263 ms at 2,000. Recording the trace slowed the requests by about 62 and 46 ms
respectively against the medians on the same server with recording off.

**Next-token scores.** At 32K context we gave both settings the same continuation tokens. A smaller
mean KL divergence means closer next-token probabilities to the reference. First choices count positions
where the most probable token agreed with the reference. The two counts can move in opposite directions.

| Prompts and reference | Mean KL, default → 2 | Matching first choices, default → 2 |
|---|---:|---:|
| 54 golden, stored original-weight scores | 0.01569341 → 0.01586169 | 7,761 → 7,760 of 7,969 |
| 28 long, stored original-weight scores | 0.05440141 → 0.05444328 | 3,313 → 3,317 of 3,584 |

The settings gave different scores on 18 of the 54 golden prompts and 8 of the 28 long prompts.
The changed golden prompts had 66 to 452 tokens. The changed long prompts had 2,049 to 2,261 tokens
and used the same cuts as mode 1.

<a id="knob-prefill_ladder_1024"></a>

#### `--prefill_ladder_1024`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Add 1024-row programs below larger wide programs.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri01 with front_tail: 30K -82 ms; same bits, joint recipe (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_ladder_1536"></a>

#### `--prefill_ladder_1536`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Add 1536-row programs below larger wide programs.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri06 1905-token prompt -84 ms; same bits (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_ladder_fine"></a>

#### `--prefill_ladder_fine`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1 for wide2048+ THIN;0 for BATCH or smaller wide programs. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Add 1792/1280/768-row exact-plan programs.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri07/gsi10 THIN cold prefill +0.8%, about200 MiB/card extra; same bits (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_ladder_halves"></a>

#### `--prefill_ladder_halves`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 1 chunks of 1,024, 512, 256, 128 and 64 rows; 0 of 1,024, 256 and 64. **Default:** 0. **Commands:** generate, serve. **Placement:** PP5, PP5_FITQ2.

**Mechanics.** With `--prefill_shared_chunks=1` a chunk takes the largest prepared size that a fifth of the rows left fills. The sizes lie a factor of four apart, so where a fifth of the rows is 1,000 the chunk still holds 256. With 1 the start also prepares the half of a size whose next one is a quarter of it: 512 and 128 rows.

**Use and interactions.** For prompts of 500 to 5,000 tokens and for the last 5,000 rows of longer ones. The programs take card memory at the start. Refused without `--prefill_shared_chunks=1`. Sessions saved with one value are not read with the other. Admission: G0.

**Precision class:** same bits, for the reason `--prefill_shared_chunks` gives. **Four-axis mapping:** none; it stays at 0 until measured.

**Measured effect.** None yet on cards. Source: `source/engine/cli/cli_engine_start.c` (`serve_programs_choose`) and the shipped knob catalog.


<a id="knob-prefill_front_tail"></a>

#### `--prefill_front_tail`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0..2. **Default:** 0 without tail;1 with other tails;2 with tail448. **Commands:** generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use tail programs for the front region; two also uses the longer full tails.

Native help describes the selected path as: `--prefill_front_tail=0|1|2 (default 1 where the tail program applies, 2 with the 448-row tail: a wide one for the front region's tail too, its bits; 2: its 320- and 448-row ones and the thin-tail ones too)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Nonzero requires a tail program. Admission: G0; T; F.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rk04k THIN with448 tail: 30K8.214 ->8.190 s; same bits (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_thin_tail"></a>

#### `--prefill_thin_tail`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1 with a tail and no BATCH;0 otherwise. **Commands:** generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use 16..56-row programs for rows below a 64-row tail.

**Use and interactions.** Nonzero requires a tail program; automatic default only without BATCH. Admission: G0; T; F.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rk09y/z 2K1.144 ->1.117s (-27ms),1905token1.141 ->1.075s (-66ms),same bits after final fixes; earlier rejected versions must not be reused (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_cone"></a>

#### `--prefill_cone`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Use a bounded front region with a prepared prefill cone.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `original_tp_serial2`: `1` (all/generate); `original_pp_depth8`: `1` (all/generate); `original_pp_depth5`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_prefix_stable"></a>

#### `--prefill_prefix_stable`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 or1. **Default:** 0. **Commands:** generate, serve. **Placement:** TP4_EXL3 stable-prefix recipe.

**Mechanics.** Use fixed-capacity prefill forms with closed eight-row prefixes.

**Use and interactions.** Requires TP4_EXL3 BF16 wire, column owners, CE5, gather0, matched FULL/WIDE split forms, batch_thin_bits1, full_steps1/cone1/skip1, chunks1, fast_plan0, both M caps0, reserved prefill, margin>=7, wide1024 or2048; no images; isolated prefix19 refuses session storage (full P23 format5 is a separate unqualified prototype); multi-slot requires prefill-first or order1/2. Growing reuse needs known cold provenance, nonshrinking child, generated/sampling-row clipping, floor8, child cold-plan/cone and post-rounding reach checks; hard-owner authorization is separate. Parent/child must retain immutable stable1 identity. Integrated in merge_batch. Admission: Default off; real parser and engine admission apply.

**Precision class:** order-changing (new cold form); same bits relative to its qualified own-cold recipe. **Four-axis mapping:** Candidate TP4_EXL3 text cache form in exactness=exact, conditional on its cold/state/capacity gates; no automatic category/concurrency/focus selection. Copy32 targets prefill/TTFT copying only after device proof.

**Measured effect.** Prefix-only19/8c18f8a on main39980 is P final knob-default0/exact-cache-tier request; do not merge full P80 copy/v5 prototype. Fresh39 six complete cold arms14/19/14,114requests pass unchanged no-loss reader: THIN prefill ratio0.99884138(95%0.99679661-1.00268666),TTFT0.99777899(0.99398414-1.00548634); BATCH prefill0.99985033(0.99910103-1.00116771),TTFT1.00159642(0.99389811-1.00713069). Historical source15THIN strict failure retained. Whole39 exit1 belongs to separate copy32OOM diagnostic, not cold-arm failure. Core174native/checkpoint/1M and shared accepted14/Q11 references pass; standalone19 CLI refs DID NOT RUN. A resulting-main old/new2048/1024 gate still required; no automatic S exact tuple or full official-reference claim (R&D log, 5 Nov 2026 14:32,14:42; evidence/xc39_v3/cold_performance.json; MERGE_v3.md). Integrated prefix-only candidate8c18f8a; no copy32 or snapshotv5. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


### 8.4. Decode and scheduling

Prefill ordering chooses which prompt advances; decode cadence chooses when already-started requests get their ordinary program. The two decisions solve different waits. A qualified TP4 map BATCH serve with 1,024 or 2,048 wide rows takes a 1,024-row decode cap, one round, no waiters and a share of 20 (22 on TP4_FITQ2). Its serve axes give order 3. Without an order word that combination of cap, rounds and waiters gives order 2. A qualifying multi-session TP4 map THIN serve keeps whole chunks and gives decoders a share of 20. Other routes have no automatic cap. Setting the cap to zero leaves an explicit or axis order in force. BATCH row lists and verifier lists are parallel prepared-program descriptions; duplicates in these two lists are allowed, while most numeric lists require distinct values.

<a id="knob-batch_rows"></a>

#### `--batch_rows`

**Type/range:** unsigned32 comma list, at most 10 elements; parser 1..64; semantic values: 1..64; comma list, at most10. **Default:** No BATCH list (zero-filled internal array); THIN programs are prepared. With `--concurrency=multiple`, and where a balanced serve takes BATCH, `8,8,12,12,16,24,32,48`, on TP4_FITQ2 `8,8,8,12,16,24,32,48`, less the programs no step of the serve's sessions takes. **Commands:** generate, serve. **Placement:** BATCH of the TP4 splits of a map (TP4_EXL3, TP4_A4NX, TP4_FITQ, TP4_FITQ2) or the separately constrained original_batch pilot.

**Mechanics.** Prepare BATCH programs at these row capacities instead of THIN programs. A serve keeps up to 32 sessions open on them (TP4_A4NX: 8). The ordinary menus take up to eight users per step. TP4_FITQ2 can take up to sixteen with explicit verifier counts.

Both menus require `--pipeline_steps=1`. Programs of eight rows or fewer walk as thin programs.

**Use and interactions.** Requires pipeline_steps=1 and a TP4 split of a map or the separately constrained original_batch1 TP4_PRO pilot. Multiple EXL3 programs with device draft require batch_draft_rows=1; repeated row counts require explicit distinct verifier counts. Overall prepared capacity max(rows,wide_rows,batch_rows,draft_block) must be at least64; EXL3 BATCH programs may use1..64 rows. Original BATCH requires exactly48 rows/eight verifiers and all original_batch row gates; it is not arbitrary original BATCH admission. Admission: G0; T; B.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. TP4_FITQ2 takes its own menu in place of the one of the TP4_FITQ rows it runs. Shipped resolver writes: `batch_fixed`: `8,8,12,12,16,24,32,48`, `8` (generate); `batch_adaptive`: `8,8,12,12,16,24,32,48`, `8` (generate); `batch_session`: `8,8,12,12,16,24,32,48`, `8` (generate); `batch_compromise`: `8,8,12,12,16,24,32,48`, `8` (generate).

**Measured effect.** TP4_FITQ2 has a menu of its own since v0.0.22-beta: `8,8,8,12,16,24,32,48` with `--batch_verifiers=1,2,4,4,4,4,8,8`. A step of three or four users has a program of 8 rows, which holds each user's own token and first draft; before, the smallest one for them had 12 rows. The plan picks the program step by step: the small one for stories and prose, those of 16 and 24 rows where most drafts are taken (code, lists). In its place the program of 12 rows for two users went.

The 2.60-bit map of DeepSeek-V4.1-Flash-1214 at 1M with four sessions and chunks of 2,048 rows, 28 Dec 2026, one executable, two starts each, the same texts; at T=0 and at T=1 every answer was equal in both menus:

| tok/s of all users together | 8,8,12,12,... | 8,8,8,12,... |
|---|---:|---:|
| four users, stories, T=0 | 269.5, 271.6 | 315.3, 316.5 |
| four users, stories, T=1 | 272.5, 269.7 | 307.4, 308.2 |
| four users, a story, code, prose and a list, T=0 | 329.4, 331.4 | 329.5, 330.9 |
| three users | 263.3, 264.9 | 276.1, 281.5 |
| two users | 226.3, 226.0 | 226.8, 228.3 |
| one user, T=0 | 176.4, 176.9 | 174.7, 175.4 |
| three users beside a cold prompt of 60,000 tokens | 49.4, 49.8 | 63.0, 63.1 |
| that prompt's first token | 15.82, 15.80 s | 15.87, 15.84 s |

A step of 8 rows for four users took 19.7 ms, one of 12 rows 26.3, of 16 rows 30.5. The way back: `--batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8`. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-batch_step_us"></a>

#### `--batch_step_us`

**Type/range:** unsigned32 comma list, at most 10 elements; parser 0..1000000000; semantic values: 0 off, or distinct positive costs from 1 to 1000000000; never mix0 into a list; comma list, at most10. **Default:** No raw prices. Eligible omitted-policy measured EXL3 BATCH receives19500,21500,28600,30000,32000,39000,46000,58000us, on TP4_FITQ2's own menu14300,18800,19700,26300,30500,37400,44000,55500us. Explicit policy or costs preserve their former behavior. **Commands:** generate, serve. **Placement:** BATCH of the TP4 splits of a map (TP4_EXL3, TP4_A4NX, TP4_FITQ, TP4_FITQ2).

**Mechanics.** Supply per-program measured costs for the BATCH expected-token planner. The costs are where it starts: each landed step moves its program's cost an eighth of the way to the time that step took. A program that fewer than 8 steps took keeps its given cost's proportion to the program that just ran, so the given costs need to be right against one another only (up to v0.0.21-beta it kept the given cost itself, and a server whose steps are shorter than the given ones never tried it).

**Use and interactions.** A sole0 explicitly disables the menu, including on unbatched shapes. Any multi-entry list containing0 refuses. Positive entries require batch_rows and exactly one distinct cost per BATCH program, ordered by row count then verifier count; duplicate prices refuse. With omitted policy/costs only, the measured EXL3 BF16/DSpark5/reference/core2-or3 family and canonical rows8,8,12,12,16,24,32,48/verifiers1,2,2,4,4,4,8,8 receives19500,21500,28600,30000,32000,39000,46000,58000, and TP4_FITQ2's own menu (`--batch_rows`) its own14300,18800,19700,26300,30500,37400,44000,55500. Its first six are measured (28 Dec 2026, the 2.60 bpw map at 1M with four sessions); those of 32 and 48 rows, which a step takes from five sessions on, are estimates by the other menu's proportion to the program of 24 rows. `--category=prose` and `structured` name the same prices as a start without a category. `--category=code` names none and drafts at a fixed depth (`--draft_policy=0`), so a step takes the smallest program that holds its rows; on TP4_FITQ2 nobody has measured that. A list of two or more of a menu's programs in its order receives their costs: its first ones, or those a serve keeps for its sessions, for example `--batch_rows=8,8,8,12,16,24 --batch_verifiers=1,2,4,4,4,4` on TP4_FITQ2 with four sessions (up to v0.0.21-beta only the whole menu of eight had them, and such a list ran without). Explicit policy, a list with any other program, a reordered one or nonqualifying math gets no automatic costs; the start then says "BATCH programs: no step costs are known". Explicit positive prices remain selectable; source/engine/runtime/scheduler/scheduler.c validates count. Admission: G0; T; B; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. Shipped resolver writes: `batch_adaptive`: `19500,21500,28600,30000,32000,39000,46000,58000`, `19500` (generate); `batch_session`: `19500,21500,28600,30000,32000,39000,46000,58000`, `19500` (generate); `batch_compromise`: `19500,21500,28600,30000,32000,39000,46000,58000`, `19500` (generate).

**Measured effect.** No isolated effect measured. TP4_FITQ2's own prices came with its menu: [`--batch_rows`](#knob-batch_rows). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-batch_verifiers"></a>

#### `--batch_verifiers`

**Type/range:** unsigned32 comma list, at most 10 elements; parser 1..16. Counts above eight require TP4_FITQ2 with `--batch_draft_rows=1 --tp_draft_layers=1`. **Default:** Unset/derived with the BATCH geometry; not a literal single verifier0. Beside the menus of `--batch_rows` `1,2,2,4,4,4,8,8`, on TP4_FITQ2 `1,2,4,4,4,4,8,8`, each at most the serve's sessions. **Commands:** generate, serve. **Placement:** BATCH of the TP4 splits of a map or the separately constrained original_batch pilot.

**Mechanics.** Supply each BATCH program's drafting-session capacity. Counts above eight use two groups of up to eight on the same target step. Each group finishes before the next reuses its draft storage. The largest program determines how many writers can step together. The maximum target size remains 64 rows. Custom programs need explicit prices to enable step planning. Use a single program with `--batch_rows=16 --batch_verifiers=16 --batch_step_us=0` to run anchors only. The TP plan keeps its device draft block, but no step runs the draft tail in this configuration.

The verifier counts follow the surviving programs when a serve trims its menu. See [the price table](#knob-batch_step_us) for omitted versus explicit costs.

**Use and interactions.** Nonempty requires batch_rows and an entry for every BATCH program; extra trailing entries are ignored. Each used count must fit session_slots and each BATCH row/verifier pair must be unique. Attachment requires an idle, unstarted BATCH driver (source/engine/runtime/step/step_image_programs.c:177). Admission: G0; T; B; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. Shipped resolver writes: `batch_fixed`: `1,2,2,4,4,4,8,8`, `1` (generate); `batch_adaptive`: `1,2,2,4,4,4,8,8`, `1` (generate); `batch_session`: `1,2,2,4,4,4,8,8`, `1` (generate); `batch_compromise`: `1,2,2,4,4,4,8,8`, `1` (generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_first"></a>

#### `--prefill_first`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Prefer another session's wide/full prefill chunk before ordinary steps.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. Shipped resolver writes: `batch_fixed`: `1` (serve); `batch_adaptive`: `1` (serve); `batch_session`: `1` (serve); `batch_compromise`: `1` (serve).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_order"></a>

#### `--prefill_order`

**Type/range:** unsigned32 decimal scalar; parser 0..4; semantic values: 0 round-robin chunks;1 command arrival order;2 shortest remaining prompt;3 shortest with concurrent short residuals;4 order 3 with equal prompts finished one after another. **Default:** 3 on the TP4 map BATCH serve axis rows. Without an order word, 2 with the qualified 1024-row cap, one round and no waiters, otherwise 0. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Choose round-robin chunks, command arrival order, shortest remaining prompt or shared short residuals. Since v0.0.10-beta, orders 2 and 3 never finish prompts at about one progress one after another: the leader is the prompt with the fewest tokens left, and the prompts whose tokens left exceed the leader's by at most the smaller of an eighth of the leader's whole length and the leader's own tokens left (at least one wide chunk) share chunks round-robin (the oldest last chunk first, then the older command). Every prompt in that band has fewer tokens left than every prompt outside it and at most twice the leader's (or one wide chunk more), so no prompt takes a chunk ahead of one with fewer left outside its band (`--prefill_order_wait` still gives the oldest prompt one step after its count of steps of others in a row): a prompt with under half as many tokens left, or a nearly finished one, goes first, and a later prompt with over twice a nearly finished one's tokens left does not share with it. Four 1M prompts sent together now get their first tokens together, where order 3 finished them one after another (a better median first token and a worse worst). Order 4 keeps v0.0.9-beta's order 3 with those serial ties. Chunks depend on their own prompt's rows alone, so outputs are the same on every order.

The 1,024-row cap can be selected at 1,024 or 2,048 wide rows. An explicit order wins over the serve axis row.

**Use and interactions.** Orders 3 and 4 require the qualified TP4 map BF16 BATCH recipe; they reject prefix_reuse_exact1/2, session_fork1 and prefill_prefix_stable1. An explicit order overrides the axis choice. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. The BATCH serve rows give order 3. The pipeline and TP THIN bases keep order 0.

**Measured effect.** N xd13/frozen24 prefix_reuse1 same-binary order2->0 warm-code probe: C1/C2/C4/C8 TTFT medians15.348/26.221/52.603/131.152->15.295/26.310/42.449/55.001ms; following-token rates268.148/347.388/448.756/541.992->268.891/347.679/530.509/722.848tok/s. Each arm has47 strict records with paired cache classes and equal T0 text/native-count/finish; candidate follows control by44.0-44.5s. BATCH8 one-owner C1 is not THIN. Actual fixed0/session0/learn1/costs14300,0,690/core2 has no batch_step_us menu. Code-only warm TTFT/decode evidence, not all-category, mixed, long-prompt continuity or a changed S default/axis (R&D logs, 5 Nov 2026 05:17,05:32; evidence/xd13_v1_measure/warm_order_ttft.json). Historical isolated N source8dd9dfc/main39980 adds order3: short no-chunk residuals fitting the prepared THIN budget share a head thin turn, retaining order2 fairness, long chunks and decode-due exclusions. CLI requires qualified bounded_batch1024/BF16 row-independent family and prefix_reuse_exact0; generic API fixtures are not broader CLI admission. Future P/Q join must also exclude stable1 canonical form even global exact0/fork0, and fork1/global0, until their cold-plan proof. Preserve prior automatic0/2 outcomes or refusals. Three builds,123parser cases, focused ASan/TSan and87CUDA-image identity pass; paired xd18 on frozen35 passes both-width reference stages; complete cross-order/Fraser/warm review and a new-default three-pass gate remain separate. That S epoch accepted0..2; shipped main accepts3 under its strict gate; no axis enables3 (R&D log, 5 Nov 2026 13:02,13:29; R&D log, 5 Nov 2026 12:41). N xd18/frozen35 completes255responses(40coldmixed,74Fraser,141warm) plusboth-width references with observed outputs/counts/request identities equal. Order2->3 warmC4/C8codeTTFT52.731/127.670->42.439/54.534ms, aggregate427.096/516.019->471.466/610.583tok/s. Matchedorder0C4/C8TTFT41.916/54.317ms; code3stays+0.523/+0.217ms aboveit. Strict coldgap468.254->470.319ms andFraserC4/C8median4104.95/7628.50->4110.40/7632.40ms FAIL; no tolerance/default pass. This is35RATE2/canonical-menu data, not pure37/defaultthree-pass qualification. That historical S source did not parse3 or selectit (R&D log, 5 Nov 2026 14:55; xd18saved-dataanalysis).  N four-commit integration487000f/6c2aa48/3d1c9ec/a110d06 now accepts3 within that gate; no axis selects3. Pure37 xd20 warm C4/C8 code throughput improves7.856%/16.844% versus2; C2/cold gates fail, so automatic2 remains. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_order_wait"></a>

#### `--prefill_order_wait`

**Type/range:** unsigned32 decimal scalar; parser 0..1024; semantic values: 0..1024. **Default:** 16. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Bound shortest-order waiting in serving scheduler ticks.

Native help describes the selected path as: `--prefill_order_wait=0..1024 (default 16; with 2: after N steps of shorter prompts in a row, a step of the oldest; 0: none)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_lead_chunks"></a>

#### `--prefill_lead_chunks`

**Type/range:** unsigned32 decimal scalar; parser 1..4; semantic values: 1 every prompt a chunk a turn; n the prompt nearest its end n chunks a turn, every other one. **Default:** 1; 3 with `--focus=ttft` on PP5. **Commands:** serve. **Placement:** all placements; measured on PP5.

**Mechanics.** Prompts read at the same time take their wide and full chunks in turns, one each, so prompts of one length that arrive together also end together. With n above 1 the one with the fewest rows left keeps the turn for n chunks: it ends sooner, and its last steps run beside the others' chunks. Every other prompt still takes a chunk each turn; no prompt waits for another's whole prompt. Each prompt's outputs are the same. With `--prefill_shared_chunks=1` a chunk that the lead prompt's last rows do not fill takes the next prompt's rows too, so where a prompt's chunks begin and end can change; its outputs do not.

**Use and interactions.** For a server whose users want the first answer early and accept the cost: the last prompt's first token comes later and the prompts together run at a lower rate. No effect on one prompt alone, with `--prefill_order` other than 0, whose order picks the prompt, or while `--prefill_decode_rows` cuts the chunks beside decoding sessions; startup then prints `prefill lead chunks: N without effect` and why. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** focus=ttft on PP5 gives 3 on serve, at a cost: with two cold prompts of 53,865 tokens the first one answers after 13.9 s, not 19.3, but the last one after 19.7 s, not 19.5, and both together run at 5,458 tok/s, not 5,535. The other splits are not measured and keep 1. A given value wins.

**Measured effect.** PP5 R5, six sessions of 1M, cold prompts of 53,865 tokens sent at once, with `--prefill_shared_chunks=1`, 22 December 2026 (two prompts: four runs with 1, two each with 2 and 3; four prompts: two runs each):

| Prompts | `--prefill_lead_chunks` | First token, first prompt | First token, mean | First token, last prompt | Together |
|---|---|---|---|---|---|
| 2 | 1 (default) | 19.3 s | 19.4 s | 19.5 s | 5,535 tok/s |
| 2 | 2 | 15.2 s | 17.4 s | 19.5 s | 5,517 tok/s |
| 2 | 3 | 13.9 s | 16.8 s | 19.7 s | 5,458 tok/s |
| 4 | 1 (default) | 37.1 s | 37.8 s | 38.1 s | 5,649 tok/s |
| 4 | 2 | 27.0 s | 34.8 s | 38.5 s | 5,598 tok/s |
| 4 | 3 | 22.7 s | 32.9 s | 38.8 s | 5,553 tok/s |

Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`chunk_turn_after`) and the shipped knob catalog.


<a id="knob-prefill_shared_chunks"></a>

#### `--prefill_shared_chunks`

**Range** is 0 or 1 for generate and serve. With 1, prompts can share a chunk. Eligible PP5, PP5_FITQ2 and PP4_FITQ2 servers use 1 by default. Other runs use 0.

**TP4_FITQ2 BATCH serve** accepts 1 as an experiment. The default stays 0 pending logit and latency checks. Use `--concurrency=multiple` for the shortest-first BATCH recipe with reference CMP order, the exact plan and one chunk in flight. A balanced serve applies the switch when it selects BATCH. THIN leaves it off. Keep mixed chunks, ladder halves and thin-tail programs off. The head prompt goes first. Prompts tied on remaining granules can fill a larger program of the same form. Front and full rows stay separate. A 64-row group stays in a tail program and short prompts can share a BATCH step. The decode cap and share still apply. A single prompt keeps its plan.

**Pipelines**

**Mechanics.** A wide or full step has room for up to `--wide_rows` rows. With 0 it takes the next rows of one prompt, in the sizes of the exact plan: whole chunks, then 256 rows, then 64, then steps of 8 rows, so short prompts that arrive together go through the cards one small step after another. With 1 the prompt whose turn it is gives its next rows and the other prompts fill the step behind them. A chunk takes at most a pipeline depth's part of the rows all prompts still have, at least 64, so every card has work until the last row. The prompts' last rows, which draw their first tokens, still go together in steps of 8.

**Use and interactions.** For prompts that arrive together, and for a prompt alone (measured from 500 to 54,000 tokens). In a crowd that arrives at once the first prompt may wait a little longer; the mean and the last first token come sooner. Where prompts keep arriving, the mean comes sooner too, but the longest wait of one prompt can grow (36 prompts of 1,000 tokens below). A session that decodes meanwhile is a little behind for the first two seconds and ahead from the sixth: the prompts leave the cards sooner. Refused with `--prefill_order`, `--prefill_chunk_rows`, `--prefill_decode_rows`, `--prefill_fast_plan=1`, `--prefill_prefix_stable=1`, `--chunks_in_flight` above 1, BATCH, `--prefill_prompt_chunks=0` with several slots, and the relaxed CMP order (`--cmp_order=relaxed`, or `--numerics=relaxed` or `fast` without `--cmp_order=reference`); a serve that gives one of these without this option keeps 0. Admission: G0.

**Precision class:** same bits. On these pipelines with the reference CMP order, which `--numerics=exact` (the default) gives them, a row's arithmetic follows neither its launch's row count nor the rows beside it; with the relaxed order it follows the row count, so another user's prompt would change an answer: that is why the two are refused together. The kept state differs only in bytes that no later row reads: compressor slots already pooled, and ring rows older than the attention window. **Four-axis mapping:** none; the default holds on every row of PP5 with the reference CMP order, and on PP5_FITQ2, which takes PP5_A4NX's axis rows. A given value wins.

**Measured effect.** PP5 R5, six sessions of 1M, cold prompts sent at once, one output token each, 22 December 2026, mean of two runs; 613 of 613 answers the same:

| Prompts | First token of the last prompt, 0 | 1 |
|---|---|---|
| 1 of 500 tokens | 0.305 s | 0.252 s |
| 1 of 2,000 | 1.001 s | 0.745 s |
| 4 of 500 | 1.009 s | 0.854 s |
| 8 of 500 | 2.165 s | 1.587 s |
| 16 of 500 | 4.428 s | 3.417 s |
| 4 of 2,000 | 2.922 s | 2.491 s |
| 8 of 2,000 | 6.314 s | 4.264 s |
| 24 of 2,000 | 25.0 s | 12.0 s |

With 16 sessions of 64K: a prompt of 4,051 tokens alone 1.59 against 1.28 s, of 15,961 tokens 3.96 against 3.54 s, of 53,867 tokens 10.43 against 9.99 s (5,163 against 5,391 tok/s); 16 prompts of 61 to 5,800 tokens together: mean first token 9.27 against 3.21 s, the last one 10.03 against 6.97 s. Two sessions that decode beside eight prompts of 2,095 tokens: 201 against 213 tok/s together.

With 36 sessions of 16K, prompts of 446 tokens in all of them: mean first token 5.57 against 3.30 s; prompts of 61 to 5,800 tokens: 19.3 against 6.3 s, the last one 21.1 against 13.8 s. A session that decodes beside eight prompts of 1,840 tokens has 495 tokens after 7.45 s with 0 and 577 with 1; after two seconds it has 124 and 109.

What it costs, six sessions of 1M: a session that decodes while eight prompts of 2,000 tokens are read gives its 627 tokens at 113.9 tok/s with 0 and at 110.2 with 1; the last prompt's first token comes after 6.54 and 5.08 s. Of 36 prompts of 1,000 tokens, six at a time, the longest wait for a first token is 2.51 s with 0 and 3.26 s with 1; the mean is 1.82 and 1.74 s, and all are done after 11.2 and 10.8 s.

Six sessions that answer with 200 tokens each, the first already held and five prompts to read (five such sets, each read in two starts of the server, 195 of 195 answers the same): together they have 123 tokens after one second with 0 and 171 with 1, 678 and 770 after two seconds; the first token comes after 0.81 and 0.57 s in the mean, the last one after 1.12 and 0.99 s. The session that was held takes 2.49 and 2.59 s for its answer. With nothing left to read each session runs at 129.4 and 129.2 tok/s.

Conversations with follow-up turns, six sessions of 1M (first prompts of 2,000 to 6,000 tokens, five follow-ups each of 300 to 800 tokens behind the kept ones, 80 tokens an answer at most; 173 of 173 answers the same, 122 of 140 follow-ups shared a chunk):

| Conversations | 0 | 1 |
|---|---|---|
| six, all done | 25.2 s | 20.4 s |
| tokens of all together | 97.3 tok/s | 120.1 tok/s |
| a first prompt's first token, mean | 9.09 s | 5.11 s |
| a follow-up's first token, mean | 1.40 s | 0.99 s |
| a follow-up from its request to its last token, mean | 2.51 s | 2.25 s |
| a follow-up's answer once it has begun, median | 63.0 tok/s | 55.2 tok/s |
| five beside a prompt of 30,000 tokens, all done | 29.6 s | 22.9 s |
| that prompt's first token | 16.4 s | 13.7 s |

Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`shared_flight_taken`, `shared_chunk_rows`) and the shipped knob catalog.


<a id="knob-prefill_mixed_chunks"></a>

#### `--prefill_mixed_chunks`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 2 as 1, and a prompt takes more than one chunk a turn beside a much longer one; 1 a short prompt's chunk takes a long prompt's next rows too; 0 a chunk holds rows of one kind. **Default:** with shared chunks, 1 on PP5 and 2 on PP5_FITQ2. Otherwise 0. PP5's `--focus=prefill` gives a serve 0. **Commands:** serve. **Placement:** PP5, PP5_FITQ2.

**Mechanics.** The decoder's layers read only a prompt's last 2,541 tokens (`--prefill_margin` with the cone), so a chunk of tokens before them leaves those layers out and never reaches the PRO; a chunk within them runs every layer. With 0 a chunk holds tokens of one of the two kinds. A prompt of 1,000 tokens beside one of 50,000 is all of the second kind and the long prompt almost all of the first, so the short one goes alone, in chunks of 256 and 64 rows and steps of 8, and behind each of them the long prompt takes a whole chunk. With 1 the short prompt's chunk is filled with the long prompt's next tokens: one large chunk that carries both, in which the decoder's layers skip the long prompt's rows. The short prompt's last tokens, 16 at most, go right behind it. Where the tokens before a prompt's last 2,541 end in less than a whole chunk, they join the chunks behind them when that makes fewer steps, while another prompt is read beside it. A prompt that is read alone keeps the chunks it has with 0.

**Use and interactions.** For a server where a short prompt, a follow-up or a picture arrives while a long prompt is read. No prompt is held back: every one takes a chunk each turn as before. The price is the long prompt's: read beside others it can end 1 to 4 % later, for its rows in a short prompt's chunk come in smaller portions and make a few steps more. PP5's `--focus=prefill` or a given 0 avoids that. 1 and 2 need `--prefill_shared_chunks=1` and are refused without it. Admission: G0.

With 2 a prompt of at least three chunks of `--wide_rows` new tokens takes up to eight chunks a turn in place of one, from its second turn on: while it has the fewest tokens left of the prompts that still have chunks, and another one still has more than four times all its new tokens to read. Several prompts of 8,000 tokens behind one of 60,000 are so read sooner, and the long one still takes a chunk between their turns. With lead 1, prompts of like length keep one chunk a turn. An explicit `--prefill_lead_chunks=2` through `4` replaces the automatic eight-chunk rule. The shortest eligible prompt still takes up to that many chunks a turn.

**Precision class:** same bits, for the reason `--prefill_shared_chunks` gives. **Four-axis mapping:** PP5's `--focus=prefill` gives a serve 0; balanced, ttft and decode follow `--prefill_shared_chunks`: 1. PP5_FITQ2 takes 2 with shared chunks for every focus and concurrency. The shorter prompts get earlier first tokens even with decode focus. Single tunes a step for one user and still allows other prompts to queue. A given value wins.

**Measured effect.** On PP5_FITQ2 with the 3.25 map and 16 sessions of 1M, three 8K prompts behind a 60K prompt beside eight writers got their first token in 7.5 s with 2 and 11.6 s with 1. The eight writers together gave 300 and 305 tok/s respectively (two starts each, 28 December 2026). Give 1 to keep the previous tradeoff.

PP5 R5, six sessions of 1M, T=0, cold prompts, 22 December 2026, 0 -> 1, means of four runs, two for the picture and the conversation's turns; every text the same.

| | 0 | 1 |
|---|---|---|
| first token 3 s behind a prompt of 53,864 tokens: 869 tokens | 2.50 s | 1.33 s |
| the same with a decoder beside both (23 December) | 2.80 s | 1.46 s |
| 114 tokens | 2.16 s | 1.41 s |
| a picture of 1,006 tokens with its text | 3.98 s | 2.06 s |
| a conversation beside it: turns 2 and 3 | 1.71, 3.24 s | 1.38, 1.38 s |
| all its turns and the long prompt done | 15.3 s | 14.5 s |
| the long prompt's first token: beside the 869 tokens | 10.26 s | 10.30 s |
| beside the 114 tokens | 10.14 s | 10.24 s |
| beside the decoder and 869 tokens (23 December) | 11.66 s | 11.82 s |
| beside the conversation | 10.89 s | 11.35 s |

Six conversations of several turns on R5 (23 December 2026, two runs each, means, T=0, every text the same), 0 -> 1: 57.9 -> 61.4 tok/s an answer, a follow-up's first token after 0.96 -> 0.98 s, a request's whole time 2.77 -> 2.63 s (mean; the longest 7.44 -> 7.16 s), all done after 19.63 -> 18.61 s. With a prompt of 32,398 tokens among them: 60.2 -> 58.8 tok/s an answer, a follow-up's first token after 1.75 -> 1.37 s, a request's whole time 3.52 -> 3.34 s (mean; the longest 14.98 -> 14.14 s), all done after 22.39 -> 20.92 s. A request's whole time is apart between the runs of 0 and of 1 in both cases; the tok/s of the six conversations alone are not (56.9 and 58.9 with 0, 58.8 and 63.9 with 1).

On 23 December 2026, three runs each: 24 prompts of 2,091 tokens sent at once are read in 13.59 s with 0 and 13.48 s with 1 (13.51 to 13.67 and 13.44 to 13.52 s). 9,673 tokens read alone have their first token after 2.50 s with either. The decoder beside a long prompt and 869 tokens writes 62.6 tok/s with 0 and 61.9 with 1.

Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`shared_flight_taken`, `shared_chunk_kind`, `ending_prompt`) and the shipped knob catalog.


<a id="knob-prefill_decode_every"></a>

#### `--prefill_decode_every`

**Type/range:** unsigned32 decimal scalar; parser 0..64; semantic values: 0..64. **Default:** 0. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** After this many head chunks one step of the decoding sessions comes first (on BATCH at most 8 of them, those that waited longest); with `--prefill_decode_rows` a whole decode round; zero disables it.

**Use and interactions.** Nonzero requires prefill_order=1 or2; order0 refuses at engine creation. Old implementation has whole-chunk gaps; no bounded-pause guarantee. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** gsk13 order2/every1:short post-first11.45 ->9.25s,longTTFT13.93 ->14.83s; FraserC4/C8 TTFT3745/6763 ->3814/6994ms;20/20 text agreement; remains off (R&D log, 4 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_decode_waiters"></a>

#### `--prefill_decode_waiters`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 or1. **Default:** 0 on every no-axis route. **Commands:** serve. **Placement:** all placements with exact one-flight prefill.

**Mechanics.** Keep whole chunks/one round while multiple prompts wait.

**Use and interactions.** The TP4 map BATCH serve axes supply a cap of 1024, one round, no waiters and order 3. An explicit setting wins. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. Shipped resolver writes: `batch_fixed`: `0` (serve); `batch_adaptive`: `0` (serve); `batch_session`: `0` (serve); `batch_compromise`: `0` (serve).

**Measured effect.** Gxp31 waiter512/4:0.470s max content gap, worst TTFT ratio1.07907 including all three arrivals; C8 E2E368.24tok/s. Fixed1024/1/waiters0 selected with ratio1.07868 and pilot C8 E2E373.41. These are joint policies, not an isolated waiter gain (packet R&D log, 5 Nov 2026 19:14). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_decode_rounds"></a>

#### `--prefill_decode_rounds`

**Type/range:** unsigned32 decimal scalar; parser 1..64; semantic values: 1..64. **Default:** 1 (including qualified BATCH), unless explicitly overridden. **Commands:** serve. **Placement:** all placements with exact one-flight prefill.

**Mechanics.** Run this many ordinary decode rounds between capped chunks. On BATCH a round of more than 8 decoding sessions is as many steps as seat each of them once (two of up to 16), so a long prompt's chunk never comes between a session and its turn; the rounds behind a chunk are at most 64 steps in all.

Native help describes the selected path as: `--prefill_decode_rounds=1..64 (ordinary decode rounds per interval; see --help-scheduling for defaults)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Requires M burst/fairness fix; bound not a TTFT guarantee. With cap 0 the raw defaults are one round, no waiters and order 0. An order from the axes or the command still applies. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. Shipped resolver writes: `batch_fixed`: `1` (serve); `batch_adaptive`: `1` (serve); `batch_session`: `1` (serve); `batch_compromise`: `1` (serve).

**Measured effect.** Gxp33 fixed1024/1:0.477757s maximum gap, together short/long TTFT3.92157/15.38475s, short post-first completion7.76530s. Gxp26 actual default:0.476522s gap; refs/mixed/decode identity pass. Joint-policy scope (packet R&D log, 5 Nov 2026 19:14). t7c (TP4_FITQ thin, 131K, 13 Dec 2026): 1 with `--prefill_decode_rows` at the wide rows (1,024) gave the decoding stream 5.2-5.4 tok/s beside two cold 50K prompts against 2.8-3.1, texts equal. 1 with `--prefill_decode_rows=2048` (t5a, TP4_FITQ, 14 Dec 2026, 65536 x 3 thin slots, `--wide_rows=2048`), which every thin serve of several sessions takes by itself since `--prefill_decode_share`: the decoding stream 2.50-2.77 tok/s against 1.43-1.69, texts equal. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefill_decode_share"></a>

#### `--prefill_decode_share`

**Type/range:** unsigned32 decimal scalar; parser 0..100 (percent). **Default:** with an active cap on qualified BATCH, 30 on TP4_FITQ2 (22 with `--focus=prefill` or `ttft`) and 20 on other TP4 maps. With a cap on an eligible multi-session TP4 map THIN serve, 20. Otherwise 0. **Commands:** serve. **Placement:** where `--prefill_decode_rows` applies: exact one-flight prefill.

**Mechanics.** On a split whose cards all work on each step, a decoding session can only run between a prompt's chunks. After each chunk the engine runs as many ordinary decode rounds as keep decoding within this share of the time (the chunk's measured time and the rounds' together, by the mean time of the last rounds), and at least `--prefill_decode_rounds`; the part of a round that does not fit is kept for the next chunk. The count follows the prompt's chunk size, the split and the number of decoding sessions by itself.

**Use and interactions.** 20 leaves a prompt at least 80 % of the time where the rounds `--prefill_decode_rounds` asks for fit in the rest, 0 keeps the fixed count, 100 runs the most rounds (64). On TP4_FITQ2 40 is the next step for users who write beside a prompt: they write faster, and the prompt's first token comes later. On BATCH a round of 17 to 24 decoding sessions is 3 steps and one of 25 to 32 is 4, more than 20 % beside chunks of 1,024 rows: a prompt then keeps about 74 % and 68 % of the time (by a chunk of 316 ms and steps of 37.8 ms, TP4_FITQ), and each of them gets its step. No effect without `--prefill_decode_rows` or while several prompts wait under `--prefill_decode_waiters=1`. Beside a TP4_FITQ decode lane (`--decode_lane`) no rounds join a chunk: while a decoder is on the lane, the prompts' queue holds its next step after each chunk for share / (100 - share) of the chunk's time, with one prompt step in flight.

**Precision class:** same bits: only the turns follow the clock; every step's programs and rows are those of one round. **Four-axis mapping:** Category: orthogonal to content. Exactness: the same bits at every value. Concurrency: any serve of several sessions on a TP split takes it, whatever the axis value. Focus: on TP4_FITQ2's BATCH prefill and ttft set 22, no other value sets it; 0 reads a prompt fastest.

**Measured effect.** TP4_FITQ, 1214, four sessions at 1M, 20 Dec 2026, T=0, beside a cold 54K prompt, 0 -> 20. K3 map, thin steps, 2,048-row chunks, expert rotation 2: one decoder 3.7 to 3.8 -> 23.1 to 23.8 tok/s, the prompt 3,507 to 3,534 -> 2,955 to 2,976 tok/s; two decoders 3.3 to 3.7 and 1.3 to 1.4 -> 21.9 and 10.6 to 10.7, the prompt 3,488 to 3,513 -> 2,950 to 2,958. Hybrid map, BATCH with 1,024-row chunks, the rest of a round not yet carried over to the next chunk: one decoder 7.4 to 7.7 -> 25.1 to 25.3, the prompt 3,096 to 3,102 -> 2,693 to 2,698; three together 27.9 -> 52.6, the prompt 2,953 -> 2,737; four streams without a prompt 221.3 to 222.1 -> 222.0 to 222.2. Every text the same as with 0. TP4_FITQ2, 1214, BATCH, four sessions at 1M, 1,024-row chunks beside users, 27 Dec 2026 (f2share1, open window, two starts each), three users, a story each, beside a cold 60K prompt, 20 -> 22: 42.8 -> 46.8 tok/s together, the prompt 3,898 -> 3,803 tok/s, the longest gap 389 -> 390 ms; beside an 8K prompt 50.6 -> 54.3 and 2,578 -> 2,511. `--exl3_expert_rotation=3 --tp_draft_layers=0 --engram_ahead=0 --tp_split_overlap=7` with 20 (`--wide_rows=1024` by its fit): 44.9 and 3,531 tok/s, 431 ms; 46.4 and 2,325. 23: 49.0 and 3,753; 26: 55.5 and 3,609. Measured with `--prefill_tail_rows=128` and `--routed_first=0`. TP4_FITQ2, 2.60 bpw map, BATCH, four sessions of 1M, 1,024-row chunks beside users, 29 Dec 2026 (share23, a comparison while other work ran on the machine, one start and two prompts each), three users, a story each at T=0, beside a cold 60K prompt, 22 | 30 | 40 | 60: 65 | 91 | 123 | 189 tok/s together, the prompt's first token after 15.7 | 17.5 | 20.5 | 30.9 s, the longest gap 383 to 385 ms, every text the same. Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`engine_burst_rounds`).


<a id="knob-prefill_decode_rows"></a>

#### `--prefill_decode_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..4096; semantic values: parser0..4096; nonzero multiple256 and <=wide_rows; measured scope<=2048. **Default:** Serve qualified BATCH at 1,024 or 2,048 wide rows:1024 (TP4_FITQ2's chunks of 2,048 rows are so for a prompt alone); a TP4_EXL3, TP4_A4NX, TP4_FITQ or TP4_FITQ2 THIN serve of several sessions: `--wide_rows` (no chunk is cut; `--prefill_decode_share`'s rounds run between them); generate/other:0. Explicit0 opts out. **Commands:** serve. **Placement:** exact one-flight prefill. The automatic cap applies to the eligible THIN and BATCH recipes below.

**Mechanics.** Cap prefill chunks while decoders are active.

**Use and interactions.** Automatic BATCH selection needs a TP4 map, BF16 wire with column owners, 1024 or 2048 wide rows, full steps, TC MoE, trunk MMA, prefill_first=1, batch_thin_bits=1 and the exact one-flight plan. For THIN with several sessions on a TP4 map, the automatic cap needs full steps, a nonzero wide width in whole granules and no stable prefix, exact reuse or fork. Positive cap enables fair decode cursor even when nonbinding. Nonzero cap refused with exact prefix reuse. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. Shipped resolver writes: `batch_fixed`: `1024` (serve); `batch_adaptive`: `1024` (serve); `batch_session`: `1024` (serve); `batch_compromise`: `1024` (serve).

**Concurrent prompts (13 Dec 2026).** With a cap and no `--prefill_order` head (`--prefill_order=0`: PP5's production turns; with `--prefill_prompt_chunks` 1 or 0), the chunk turn after a decode round goes to the next chunk-ready prompt of the prompts' own round, never to whichever prompt the decode round's cursor reaches next, so prompts admitted together take chunks in turn (concurrent prefills are never serialised). Before, PP5's production argv with `--prefill_decode_rows=256 --prefill_decode_rounds=1` ran two concurrent 50K prompts one after the other (beside a decoding stream, the two requests ended 21.7 and 41.1 s after they were sent; without the cap 23.7 and 23.8 s). Each prompt's chunks are its own rows at the same cap: the same bits. **Measured effect.** M7d86c45/gxp26 actual default1024/1/waiters0/order2:0.476522s gap; Fraser C1/C4/C8 TTFT1569.6/4106.4/7631.6ms; aggregate E2E205.09/317.50/373.37tok/s versus old order2 C4/C8 320.79/384.30. Both reference widths,15/15mixed and141/141decode pairs pass; THIN/generate unchanged. Joint policy, not an isolated cap gain (packet R&D log, 5 Nov 2026 19:14). t7c (TP4_FITQ thin, 131K, `--wide_rows=1024`, 13 Dec 2026, control / on / on / control with `--prefill_decode_rounds=1`): a cap equal to the wide rows never binds and only interleaves decode rounds; the decoding stream beside two cold 50K prompts ran 5.2-5.4 tok/s against 2.8-3.1, texts equal, the prompts' mean wall equal (29.49 against 29.50 s) but their wall spread 10.2-10.3 % against 5.3-5.4 %. t5a (65536 x 3 thin slots, `--wide_rows=2048`, 14 Dec 2026, control / on / on / control at 2048/1): the decoding stream ran 2.50-2.77 tok/s against 1.43-1.69, its largest gap 0.88 s against 1.33-1.34 s and 142.6-143.7 tok/s after the reads against 141.0-141.6; every text equal (the 50K probe, the decoding stream, both prompts' answers); the prompts' mean wall 26.01 s against 26.59 s, the later prompt 27.2 s against 26.6 s (wall spread 9.3 % against 0.25 %). Every thin serve of several sessions on a TP4 split of a map takes the wide rows and one round by itself (`--prefill_decode_share`). BATCH has its recipe's 1,024 rows and one round with every `--focus`, also beside an explicit `--wide_rows=2048`: up to v0.0.21-beta `--focus=decode` on TP4_FITQ and TP4_FITQ2 gave 2,048 there, and with them longer pauses. A cap below the wide rows cuts a prompt's chunks and so changes its bits. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.



<a id="knob-prefill_prompt_chunks"></a>

#### `--prefill_prompt_chunks`

**Type/range:** unsigned32 scalar, 0 or 1. **Default:** 1 on a TP split's THIN serve (no `--batch_rows`; of several sessions since 7 Dec 2026, of one session too since 21 Dec 2026), else 0 (the raw default on PP5 and on BATCH). The PP5, PP5_A4NX and PP5_FITQ2 axis bases set 1 on serve except for the exact reference. No concurrency axis value sets it on a TP split: there an explicit 0 gives 0. An explicit value wins. **Command:** serve only. The real parser refuses generate and values above 1.

**Mechanics.** With value 1, a chunk-ready prompt owner keeps its prepared FULL/WIDE program and cannot donate a foreign row to ordinary decode BATCH. The scheduler retains the selected prompt or decoder turn when a full pipeline or checkpoint barrier forces a landing; successful submissions advance ownership. A chunk-ready prompt that a decoders' step passes over keeps the round's cursor, so its chunk takes the next step, wherever its slot lies among the decoders' (unless a decode round or a `--prefill_order` head reserves the step). Decoders continue to progress during prefill, and short tails with no prepared chunk can still pack. Value 0 preserves the previous mixed-row behavior and its identity. A1 has a conditional version-2 snapshot salt; the P/Q namespace grammar is unchanged. The snapshot identity holds the resolved value. One session's prompt meets no other session's rows at either value, so a TP THIN serve of one session takes 1 too and keeps the session folder (`--session_directory`) of several: a restart with another slot count loads its saved sessions. v0.0.16 reads none of the sessions v0.0.15 saved on a TP split, of one slot, of several or on BATCH (see `--session_directory`).

**Use and interactions.** The measured output-stability recipe is `--prefill_prompt_chunks=1 --prefill_first=0 --prefill_order=0` on TP4_EXL3 BF16 BATCH. It removes the observed transition where prompt position 128 enters BATCH48 and the next FULL128 chunk starts at 129, selecting different reduction forms. The guard is a scheduling change with no model/kernel/arithmetic change; it is not the rejected `--tp_batch_invariant` arithmetic prototype. Other placements/shapes receive no new identity or cost qualification from these measurements.

**TP THIN (7 Dec 2026).** Without reserved prefill (`--prefill_order=0`, `--prefill_first=0` and no decode cap, THIN's defaults), a decoders' THIN step at 0 took a prompt's FULL/WIDE chunk rows and ran them in the 8-row thin program's forms rather than the chunk's, so a prompt admitted beside decoding sessions parted from its solo text (TP4_A4NX at 65,536 tokens; in R&D, an R&D build on the 3.0 bpw A4NX map, which v0.0.10-beta does not load, 5 thin sessions: 6/6 late streams diverged, 10/10 admitted at once matched; on v0.0.10-beta's pre-fix executable, the 2.2 bpw map at 42 thin sessions with `--tp_parallel_launch=1`: 2 of 16 streams sent 3 s apart matched at 0, 16 of 16 at 1; BATCH 48/48). At 1 a chunk-ready prompt's next step is its own chunk: chunks take turns by owner, no prompt waits for another to finish, and a prompt's last rows and logits row still share thin steps with the decoders. The host test `prefill_interleave_test` gives each row the value of its program's form and parts from solo at 0, keeping solo bits at 1.

**TP THIN measured (7 Dec 2026, R&D builds, the same build at 1 and, in brackets, 0).** On the 3.0 bpw map (5 thin sessions), 16 of 16 streams sent 3 s apart equal to solo at 1 (2 of 16), among them all 6 admitted late and all 8 overlapping a decoding session, the single-session control's text equal at 227.8 tok/s (228.8), late streams' first token 28-35 s (41-59 s), overlapping 1.4-1.6 s (2.4-11.9 s). Cost, Fraser T=0 streams of 2,048 tokens, tokens over the batch's wall from its first send (the median of 3 batches sent at once, the mean of 2 sent 3 s apart), with the 90th-percentile first token over their streams: on the 3.0 bpw map, C4 at once 206.4 tok/s (206.6), 5.49 s (5.46 s); C5 at once 205.4 (205.5), 6.87 s (6.81 s); C4 sent 3 s apart 206.0 (179.1), 1.56 s (8.96 s), 8/8 equal to solo (2/8); on the 2.2 bpw map with `--card_memory_kept_free_mib=1024` (40 thin sessions, every step graph kept), C8 at once 216.5 (216.5), 10.47 s (10.41 s), 24/24 equal (24/24); C8 sent 3 s apart 216.2 (178.9), 1.70 s (16.23 s), 16/16 (2/16); single sessions 8/8 equal at 0 and 1 on both maps.

**PP5 (v0.0.9-beta).** On PP5 the guard removes a long prefill's head-of-line blocking: a prompt that arrives while another prefills gets its chunks between the long one's, so its first token comes within seconds, and the long prompt shares the turns. Measured in R&D on 30 Nov 2026 (L4 with the draft set (--draft_session_acceptance=6 --draft_block=7 --draft_positions=7), PP5 at 1M with 6 serving slots, the same build off -> on): Fraser C4 aggregate 432.4 -> 446.7 tok/s (+3.3 %), C6 438.9 -> 463.5 (+5.6 %), C1 181.1 -> 174.1 (at noise); three short Fraser prompts arriving 5, 15 and 25 s into a 262K prefill: their TTFT median/worst 55/62 s -> 5.6-6.3/6.5-6.8 s, the long prompt's 83 -> 95-102 s. Outputs identical on 5 fixed Fraser T=0 inputs and the mixed texts; confirmed on R5. PP5's axis base therefore serves with 1; `--prefill_prompt_chunks=0` restores the mixed rows.

**Measured identity and cost.** Final A passes **96/96** mixed concurrent-vs-solo comparisons of full text, reasoning, native completion count and finish reason, with prefix reuse disabled and cached_tokens=0; all **16/16** solo signatures match a development build of 5 Nov 2026, donor identities pass **423/423**, and both canonical 2,048/1,024-row selected-record hashes are retained. In the matched same-binary off→on C8 comparison, code aggregate throughput is **650.632→639.194 tok/s (−1.76%)**, while code stream decode is **84.730→85.488 (+0.90%)**. Prose aggregate is **494.805→509.798 (+3.03%, approximately +3.0%)**. The code aggregate cost keeps BATCH's default at 0; no C1 speedup is claimed from the variable off-arm C1 result.

Frozen cold HTTP bodies, three repetitions and zero cached tokens give actual lengths 2,054/32,770: wall time **1.174852/8.982810→1.180643/9.019600 s**, approximately **+0.49%/+0.41%** (about **+0.5%**). These are prompt-plus-first-token costs, not isolated kernel times. No full-vocabulary zero-delta measurement or general quality gain is inferred from the selected-record/output identities. Source: Track N `FINAL_7.md` and `MERGE_REQUEST_A_v7.md`, final release 60 / head 8aebac2.

**When to choose it versus prefill_first=1.** Choose this explicit guard when retaining the measured first0/order0 decode behavior while needing the stronger mixed-request output stability. First1 is the separate broader prompt-priority choice and also passes 96/96 in that campaign; it has a different measured throughput/latency tradeoff. Keep first1/order2 as the separate long-prefill latency option. A's progress test passes 20/20 identities with an already-emitting stream advancing during the same unfinished 29,775-token prompt; its largest content gap is 1.577896 s. This proves progress, not parity with the unmatched historical order2 0.466 s result. A avoids the measured foreign-row odd start; it does not globally repair the separately open cached odd-start FULL compressor carry-slot hazard.

**Precision class and axes.** Scheduling/output-stability policy within the recorded arithmetic family; A0's identity is unchanged. The proposed measured mapping is category code/prose/structured, exactness=balanced, concurrency=multiple, focus=decode/balanced; code's fastest aggregate setting remains 0, while 1 is the prose/output-stability candidate. For **exactness above balanced**, prefer this scheduling rule as a dependency only after qualification with the original arithmetic; reject the B arithmetic rewrite. The EXL3 96-request gate does not qualify the original exact profile. Category-balanced/compromise, single, vision, fast and original PP5 obtain no new admission from it; the flag's defaults are PP5's axis base (v0.0.9-beta) and, on a TP split's THIN serve of several sessions, the code's (7 Dec 2026), not a concurrency axis value.

**Example.** The measured flags and power settings remain those of the Track N receipts; this parser-checked deployment command is not a fresh reproduction of the rate table.

```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=1 --step_graphs=1 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_learned_acceptance=1 --draft_base_us=13000 --draft_tail_us=0 --draft_row_us=1200 --tp_split_least_rows=512 --card_memory_kept_free_mib=0 --batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8 --batch_wide_head=1 --batch_draft_rows=1 --draft_policy=0 --batch_core_once=3 --draft_session_acceptance=0 --batch_plan_ties=0 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --session_slots=8 --prefix_reuse=0 --prefill_decode_rows=1024 --prefill_decode_rounds=1 --prefill_decode_waiters=0 --prefill_first=0 --prefill_order=0 --prefill_prompt_chunks=1 tokenizer.bin model.exl3map
```

Check: `recipe_prompt_chunks` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

### 8.5. Draft and speculative policy

Speculation proposes tokens and verifies them with the target. Allocated DSpark block depth, proposal cap, confidence policy and economic prices are separate controls. Reducing verified proposals does not necessarily reduce device draft work. In a development build of 5 Nov 2026, omitted policy resolves to fixed0 for true EXL3 single-slot THIN and rate2 for EXL3 BATCH or configured multiple slots; EXL3 CLI priors are14300/0/690us, learn1, session0, core3. Other placements retain cost1, learn0,12700/2200/2700us,core2. Only a complete measured EXL3 BATCH geometry with omitted policy and omitted costs receives the automatic eight-price menu. Explicit policy2 retains the old no-automatic-menu behavior; explicit batch_step_us0 disables planning prices. A draft change is same-target-bits only with verification-width/form invariance.

<a id="knob-draft_learned_acceptance"></a>

#### `--draft_learned_acceptance`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** PP5/TP4_PRO and other original placements: 0; TP4_EXL3 THIN: 1. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Update the draft policy's shared confidence table from outcomes.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `0` (all/generate); `batch_compromise`: `1` (all/generate); `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate); `thin_full_layers`: `0` (all/generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_session_acceptance"></a>

#### `--draft_session_acceptance`

**Type/range:** unsigned32 decimal scalar; parser 0..11; semantic values: 0 shared table;1 session ratio;2 log-odds shift;3 Platt scale+shift;4 shift+hindsight;5 full depth while measured match>=0.82;6 position-local EMA;7 middle scout;8 second-position scout;9 natural selector;10 conditional residual calibration;11 actual successful BATCH shape costs. **Default:** 0; 6 on TP4_PRO with `--focus=decode`, on PP5_A4NX and PP5_FITQ2, but 0 there with `--concurrency=multiple` (6 again with `--focus=decode`) and on PP5_FITQ2's serve with `--concurrency=single`. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Scale proposal acceptance by the current session's measured outcomes.

**Use and interactions.** Modes6..11 are implemented:6 position-local EMA,7 middle scout,8 second-position scout,9 natural selector,10 conditional residual calibration,11 actual successful BATCH shape costs. Modes0..10 adjust draft-depth acceptance/calibration; mode11 additionally uses worker-private measured prices. They do not directly replace a target operator, but changed proposal depth can select different target widths/forms: draft-only classification requires target-bit preservation (gate D). Session acceptance is a measured-route modifier. TP4_PRO with `--focus=decode` defaults to 6. Plain PP5 defaults to 0. PP5 depth5 session6 and TTFT10 observations remain unselected component metadata; no held tuple is admitted. The session6 proseC4 p90 TTFT cost is about26ms; session10 preserves that measured PP5 TTFT tail. EXL3 retains its recorded0/5 assignments; modes7..9 and11 remain explicit alternatives. Exact and prefill mappings are unchanged. Inherited N text/ID checks alone do not establish selected-logit invariance or a universal tuple. Mode11 has no new integration recommendation under the later N too-slow/no-merge review; parser availability is distinct from promotion (S main.c:857; scheduler.c:60-80; R&D log, 5 Nov 2026 03:34 and R&D logs, 5 Nov 2026 04:38). Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `0` (all/generate); `batch_adaptive`: `0` (all/generate); `batch_session`: `5` (all/generate); `thin_fixed`: `0` (all/generate); `batch_compromise`: `0` (all/generate); `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate); `thin_full_layers`: `0` (all/generate).

**Measured effect.** gxd01b session5+ties: code C8 724.8 versus661.5 (+9.6%); prose572.8 versus492.9 (+16.2%); code C1 240.9 versus244.8 (-1.6%); joint recipe (R&D log, 5 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-batch_plan_ties"></a>

#### `--batch_plan_ties`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** Cut planned drafts only between unequal predicted reach.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; B; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `0` (all/generate); `batch_adaptive`: `0` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `0` (all/generate); `batch_compromise`: `0` (all/generate); `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate); `thin_full_layers`: `0` (all/generate).

**Measured effect.** gxd01b joint session5+ties results: code/prose C8 +9.6/+16.2%; isolated gain unmeasured (R&D log, 5 Nov 2026). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_start_economic"></a>

#### `--draft_start_economic`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Start DSpark at policy depth instead of a single-proposal probe.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_lone_fixed"></a>

#### `--draft_lone_fixed`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 1. **Commands:** generate, serve. **Placement:** the splits whose several sessions take the rate draft objective (TP4_EXL3, TP4_A4NX), thin steps, no `--draft_policy`.

**Mechanics.** Several sessions draft at the rate objective (the most tokens a microsecond, about 4.0 tokens a step at Fraser C1); one session at the fixed depth (about 4.7). With 1, a step whose only live command is one session's drafts at the fixed depth, as a one-session serve does; 0 keeps the rate objective whatever the live sessions. Each step's make-up counts the live commands, so a command that arrives changes the next step: the step in flight ends as planned (at most its draft rows), and the arriving prompt takes the next step's rows as before (no head-of-line blocking). BATCH keeps its own step plan (its measured step costs), and an explicit `--draft_policy` its own policy.

**Precision class:** draft-only: the verified tokens are the target's at any depth. **Four-axis mapping:** Concurrency: balanced (thin steps of several sessions); no axis row inserts it (a default). Focus: decode.

**Measured effect.** An R&D build, TP4_A4NX on the 2.2 bpw map at 64K, 8 sessions on thin steps (`--pipeline_steps=2`), 6 December 2026: Fraser C1 273.2 tok/s at 4.70 tokens a step (248.1 at 3.76 with `--draft_lone_fixed=0`), C8 214.4 tok/s in all (216.4; batches 214.0-218.4 against 215.1-217.9); T=0 texts equal with and without it (10/10, C1 and C4). Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`lone_session`, `proposals_taken`) and `source/engine/cli/cli_options.c` (`draft_lone_fixed_applied`).


<a id="knob-draft_lone_rounds"></a>

#### `--draft_lone_rounds`

**Values** 0..1, default 0. **Commands** generate, serve. **Placement** PP5, PP5_A4NX and PP5_FITQ2.

Set 1 to let a lone writer with --draft_policy=1 use the rate table for cut rounds. Set --draft_round_steps=2..4 and allow at least two pipeline steps. Two live sessions restore the cost objective. Modes 10 and 11 keep one step. The command end and a move between queues both wait for void steps. With 1 the live counters rounds_in_several_steps and void_steps count cuts and discarded steps.

<a id="knob-prefill_chat_turns"></a>

#### `--prefill_chat_turns`

Serve on PP5 and PP5_FITQ2. The default 0 keeps the usual order. With 1, use `--prefill_ladder_halves=1`, mixed chunks 1 or 2 and `--prefill_lead_chunks=1`. When each chat adds up to two wide chunks to a kept prefix, shorter turns go first. Every eighth chunk follows the rotating order. The cap falls to half a chunk while at least three and a half chunks wait. This applies when the prompts have the queue to themselves.

<a id="knob-tp_chunk_kernels"></a>

#### `--tp_chunk_kernels`

**Values** 0..15, default 15, 0 the general launches of v0.0.22-beta. **Commands** load, generate, serve. **Placement** TP4_FITQ2.

Add the bits to select chunk kernels, with the same bits in every result. 1 uses the rank attention core for pooled wide halves from 512 rows. 2 selects expert slices at 512 rows and narrow downs at 1024. 4 selects paired query and key products, packed conversions, the staged router and atomic expert masks. 8 groups the rotations and layer 20 state writes of wide chunks from 512 rows on. The rank form needs --core_row_blocks and --core_softmax_once enabled. Other shapes keep the general launches. Measured with the 2.60 bpw map (28 Dec 2026, 4 sessions of 1M, comparisons and not release speeds), 0 -> 7: a cold 60K prompt alone 5,149 -> 5,274 tok/s, beside three users 3,844 -> 4,024 tok/s, its first token after 16.29 -> 15.56 s; the users as fast; every text the same.

<a id="knob-prefill_focus_share"></a>

#### `--prefill_focus_share`

**Values** 0..1, default 0. **Commands** serve. **Placement** TP4_FITQ2.

Set 1 to choose the decode share beside a prompt by focus on eligible BATCH and multi-session THIN serves. Decode gets 60 percent, prefill 22 and other focuses 40. An explicit --prefill_decode_share wins. With 0 keep the usual 30 for BATCH, 22 there with focus prefill or ttft, and 20 for THIN. The share requires a decode cap.

<a id="knob-draft_round_steps"></a>

#### `--draft_round_steps`

**Type/range:** unsigned32 decimal scalar; parser 1..4. **Default:** 2 on PP5 (its axis base) and on PP5_FITQ2's serve with `--concurrency=single`; 1 otherwise. **Commands:** generate, serve. **Placement:** PP5, PP5_A4NX and PP5_FITQ2 with `--pipeline_steps=2` or more and `--draft_policy=2`. Policy 1 also uses the cuts with [`--draft_lone_rounds=1`](#knob-draft_lone_rounds).

**Mechanics.** A round verifies a session's next token and the drafts behind it. In one step, a refused draft is known only when the whole step has passed every card. With 2 or more, a lone session's round is cut into up to so many steps that set out together: the second begins with the draft behind the first one's last row and follows it down the pipeline on cards that would be idle. When a step refuses a draft, the steps behind it are void, and the next round sets out at once. The cut is the one with the most expected tokens a microsecond, from the drafts' confidences and the acceptance table; a step is priced by a lone PP5 round's measured time for its rows (14.4 ms for one row to 27.7 ms for eight, scaled by `--draft_base_us`), and a step behind another lands the RTX PRO's share of its time (30 %) after it at the soonest.

**Use and interactions.** Only while one session is live: with two sessions or more, or a second session reading its prompt, every round is one step again (two decoding sessions with cut rounds lost 3 % on PP5). The other policies, BATCH and `--draft_session_acceptance=10` or `11` keep one step. A command ends once its void steps have landed, a few milliseconds after its last token, and a session goes to the decode lane's queue (`--decode_lane`) or back only behind them. `--draft_round_steps=1` gives one step a round.

**Precision class:** draft-only: the verified tokens are the target's whatever the cut. **Four-axis mapping:** PP5 base (all balanced values) and every PP5 set: 2; its gain is one live session's (concurrency=single), and several sessions are level, so the base holds it (a faster path with identical texts is the default, owner 29 Oct 2026); other splits: none.

**Measured effect.** PP5 at its default start (R5, 6 serving slots at 1M, checkpoint 1214), 48 prompts of six kinds (16 to 912 tokens, up to 256 generated), 20 December 2026, the same executable, one step a round (two runs) -> 2, tok/s over the whole run: one stream 135.3 -> 141.8 at T=0 and 125.2 -> 130.4 at T=1; two streams (24 prompts) 224.5 -> 224.1 and 210.6 -> 210.1; six streams at T=0 341.6 -> 341.7. One stream at T=0 by kind, while active: chat 117.8 -> 129.2, code 177.1 -> 183.5, math 175.6 -> 184.4, multilingual 123.0 -> 132.7, structured 238.2 -> 236.9, tools 221.2 -> 226.4. Three Fraser prompts, one stream, T=0: 160.8 -> 169.8 (code 170.6 -> 176.0, prose 126.1 -> 138.3, structured 235.8 -> 235.9). Every text is the same. Before the measured step prices (one card's quarter of the rate policy's line, two sessions cut too), structured prompts lost at one stream (255.8 -> 242.9) and two streams lost 3 %. Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`round_continued`, `round_voided`) and `source/engine/runtime/speculation/draft_policy.c` (`draft_round_cut`, `round_step_us`).


<a id="knob-speculative"></a>

#### `--speculative`

**Type/range:** unsigned32 decimal scalar; parser 0..3; semantic values: 0 off;1 lookup;2 DSpark;3 hybrid. **Default:** PP5/TP4_PRO and other original placements: 0; TP4_EXL3 THIN: 2. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Choose off, n-gram lookup, checkpoint DSpark or hybrid proposals.

**Use and interactions.** Nonzero requires rows>1. Every TP startup requires DSpark or hybrid (2/3); off/lookup refuse there. Device/hybrid depth cannot exceed draft_block; multi-slot THIN requires pipeline_steps>1. Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `2` (all/generate); `batch_adaptive`: `2` (all/generate); `batch_session`: `2` (all/generate); `thin_fixed`: `2` (all/generate); `batch_compromise`: `2` (all/generate); `original_tp_serial2`: `2` (all/generate); `original_pp_depth8`: `2` (all/generate); `original_pp_depth5`: `2` (all/generate); `thin_full_layers`: `2` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** 3 against 2 on PP5_FITQ2 with the 3.25-bit map, 16 sessions of 1M, chunks of 1,024 rows, two starts each, in an open window (28 December 2026), 2 -> 3, tok/s: a file edit that repeats most of a file, one user 222.6 -> 230.4, four users together 792.8 -> 816.6, eight 890.4 -> 908.5; stories 105.6 -> 105.9, 408.3 -> 402.6 and 511.2 -> 511.4; code 245.2 -> 246.0, 842.5 -> 838.1 and 897.5 -> 891.8. Every text is the same. A copied draft is at most as long as the cards' own block of five tokens, whose proposals already stand at 87 % in such an edit, so copies took 13 % of one user's rounds and brought 5.31 -> 5.45 tokens a round. 2 stays the default; 3 is for one user or a few whose answers repeat long parts of the prompt. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_policy"></a>

#### `--draft_policy`

**Type/range:** unsigned32 decimal scalar; parser 0..3; semantic values: 0 fixed;1 cost;2 rate;3 adaptive. **Default:** Original placements1 (cost); EXL3 true single-slot THIN0 (fixed), EXL3 BATCH or configured multiple slots2 (rate), but 0 with `--category=code`. The axis rows give PP5 and PP5_FITQ2's serve with `--concurrency=single` 2, and TP4_PRO, and PP5_A4NX and PP5_FITQ2 with `--concurrency=multiple`, 0 (with `--draft_session_acceptance=0`), but with `--focus=decode` 1 (and 6). Explicit values bypass the omitted-policy rule. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Choose fixed, cost, rate or adaptive proposal-depth selection.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `0` (all/generate); `batch_adaptive`: `2` (all/generate); `batch_session`: `2` (all/generate); `thin_fixed`: `0` (all/generate); `batch_compromise`: `2` (all/generate); `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate); `thin_full_layers`: `0` (all/generate).

**Measured effect.** Controlled S06/d71cd05 binary76c98fc7 evidence: canonical head_shards1/head_stream1/draft_shards1/draft_layers0 with policy0 passes full8/256 selected-record references and15 C1 MiaAI native/text/finish checks in gxf_s06_code_single_short. Fixed0 C1 code230.959/prose158.954/structured330.108 tok/s; cold prefill3909 tok/s with cached0; Fraser C1 median/worst1379.4/1395.1 ms. Changing only policy0 to1, with the other concrete flags equal, fails the30K selected-record gate: all8 IDs agree but6 selected F32 logits differ, max about7.63e-5. Policy1 MD5ff1489cffe4194bb52fe36eef08056c9 equals the older S04gxf15 policy1 file despite that older recipe being unsharded. This controlled result does not establish a head-sharding cause; target width/form or selected-logit provenance remains under investigation. No current policy1 speed is measured, and fixed0 results do not transfer to it. Those S06 raw defaults were unchanged during that experiment. Current main39980c7 resolves omitted EXL3 policies to fixed0 or RATE2; other placements retain1. Cost1 still lacks same-bits-to-fixed-canonical balanced qualification. Source: evidence/xf_axes_numerics_v3/thin_current_30k.*; R&D logs (5 Nov 2026 04:38). Historical N gxd01c/01a code264.3/244.8 and prose162.7/168.7 tok/s retain their different joint-recipe scope, not this controlled S comparison. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.

**PP5_FITQ2 (v0.0.22).** The split drafts by the cost objective with `--draft_session_acceptance=6`.
`--concurrency=single` gives its serve plain PP5's draft in its place, each word a knob: `--draft_policy=2
--draft_session_acceptance=0 --draft_block=7 --draft_positions=7 --draft_sampled_block=5 --draft_base_us=14430
--draft_tail_us=1600 --draft_row_us=1450 --draft_round_steps=2`. They suit a server for one user; many users who write
code lose, so the other values of the axis keep the split's own. With one serving slot (`--session_slots=1`) one step is
in flight and no round is cut. Measured with the 3.25 bpw map, 16 sessions at 1M and `--pair_users_from=7`, 28 December
2026, the mean of two starts, the split's own settings -> these, in tok/s: one user 105.9 -> 122.8 with stories and
227.8 -> 240.3 with code; the sum of 2, 4, 6 and 8 users the same within 1.2 %; of 12 and 16 users 577.8 -> 568.7 and
636.4 -> 621.6 with stories, 912.1 -> 897.8 and 912.4 -> 902.6 with code. The slowest of 8, 12 and 16 users: with
stories 45.5 -> 51.8, 35.5 -> 41.6 and 28.2 -> 34.5, with code 88.8 -> 84.3, 67.5 -> 62.2 and 47.0 -> 44.7. Three users
beside a cold prompt of 60K tokens: 180.1 -> 180.4. The answers are the same texts. Since v0.0.23-beta the split's own
draft probes sooner (`--draft_probe_rounds=3`) and gives several users more than these figures, so take
`--concurrency=single` for one user alone.


<a id="knob-draft_threshold"></a>

#### `--draft_threshold`

**Type/range:** unsigned32 decimal scalar; parser 0..1000; semantic values: 0..1000. **Default:** 100. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Set the minimum draft confidence in thousandths.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_base_us"></a>

#### `--draft_base_us`

**Type/range:** unsigned32 decimal scalar; parser 1..1000000000; semantic values: 1..1000000000. **Default:** PP5/TP4_PRO and other original placements: 12700; TP4_EXL3 THIN: 14300. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Estimate the base verification-step cost in microseconds.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `13000` (all/generate); `batch_adaptive`: `13000` (all/generate); `batch_session`: `13000` (all/generate); `thin_fixed`: `12700` (all/generate); `batch_compromise`: `13000` (all/generate); `original_tp_serial2`: `12700` (all/generate); `original_pp_depth8`: `12700` (all/generate); `original_pp_depth5`: `12700` (all/generate); `thin_full_layers`: `12700` (all/generate).

**Measured effect.** Measured S06 xf11/gxf_s06_rate_control_pair versus gxf_s06_rate_priors_pair: RATE2, learn1/session0/ties0/core2 and identical MiaAI→M-arrivals→Fraser. Joint base/row prices 13000/1200 to 14300/690 microseconds, tail fixed0. Code C1/C2/C4/C8 changes +6.001/+3.526/+7.396/+0.446%; prose C2/C8 changes -6.168/-2.463%. Full selected8/256 references and141 cross-arm request/text/native-count/finish signatures agree; sampled native decode advances during long prefill in both warm repetitions. Fraser median deltas C1/C4/C8 +0.65/+4.50/+8.55 ms; worst deltas -5.70/+28.30/+7.00 ms. Warm-short maximum SSE gap 0.473578 to0.469387 s; no native-token timing claim. The historical zero-margin Fraser screen fails. The maintainer later accepted the N31 raw-default bucket under its noise interpretation; that selection does not rewrite this failure or by itself qualify a bounded S tuple. CPU builds/tests overlapped parts of these windows; no isolated causal or universal optimum claim. No cold/mixed/1M/full-logit/official qualification in this pair. Source: evidence/s06_rate_pair_review_v2.json. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_tail_us"></a>

#### `--draft_tail_us`

**Type/range:** unsigned32 decimal scalar; parser 0..1000000000; semantic values: 0..1000000000. **Default:** PP5/TP4_PRO and other original placements: 2200; TP4_EXL3 THIN: 0. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Estimate fixed tail cost in microseconds.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `0` (all/generate); `batch_adaptive`: `0` (all/generate); `batch_session`: `0` (all/generate); `thin_fixed`: `2200` (all/generate); `batch_compromise`: `0` (all/generate); `original_tp_serial2`: `2200` (all/generate); `original_pp_depth8`: `2200` (all/generate); `original_pp_depth5`: `2200` (all/generate); `thin_full_layers`: `2200` (all/generate).

**Measured effect.** Tail0 is held fixed in the scoped S06 xf11 joint base/row-price pair; no isolated tail effect was measured. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_row_us"></a>

#### `--draft_row_us`

**Type/range:** unsigned32 decimal scalar; parser 1..1000000000; semantic values: 1..1000000000. **Default:** PP5/TP4_PRO and other original placements: 2700; TP4_EXL3 THIN: 690. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Estimate each additional verification row's cost in microseconds.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `1200` (all/generate); `batch_adaptive`: `1200` (all/generate); `batch_session`: `1200` (all/generate); `thin_fixed`: `2700` (all/generate); `batch_compromise`: `1200` (all/generate); `original_tp_serial2`: `2700` (all/generate); `original_pp_depth8`: `2700` (all/generate); `original_pp_depth5`: `2700` (all/generate); `thin_full_layers`: `2700` (all/generate).

**Measured effect.** Measured S06 xf11/gxf_s06_rate_control_pair versus gxf_s06_rate_priors_pair: RATE2, learn1/session0/ties0/core2 and identical MiaAI→M-arrivals→Fraser. Joint base/row prices 13000/1200 to 14300/690 microseconds, tail fixed0. Code C1/C2/C4/C8 changes +6.001/+3.526/+7.396/+0.446%; prose C2/C8 changes -6.168/-2.463%. Full selected8/256 references and141 cross-arm request/text/native-count/finish signatures agree; sampled native decode advances during long prefill in both warm repetitions. Fraser median deltas C1/C4/C8 +0.65/+4.50/+8.55 ms; worst deltas -5.70/+28.30/+7.00 ms. Warm-short maximum SSE gap 0.473578 to0.469387 s; no native-token timing claim. The historical zero-margin Fraser screen fails. The maintainer later accepted the N31 raw-default bucket under its noise interpretation; that selection does not rewrite this failure or by itself qualify a bounded S tuple. CPU builds/tests overlapped parts of these windows; no isolated causal or universal optimum claim. No cold/mixed/1M/full-logit/official qualification in this pair. Source: evidence/s06_rate_pair_review_v2.json. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_probe_rounds"></a>

#### `--draft_probe_rounds`

**Type/range:** unsigned32 decimal scalar; parser 1..1048576; semantic values: 1..1048576. **Default:** 8; 3 on a serve of PP5_FITQ2 and PP4_FITQ2, but 8 there with `--concurrency=single` and `--axes=off`. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Give one proposal after this many policy rounds without a device draft.

**PP5_FITQ2 and PP4_FITQ2 (v0.0.23).** Their cost objective gives a round no draft where the last one looks weak, and then none is computed for the next round either: at 8 one weak draft costs a user seven rounds. 3 is the default of their serve. Only the count of rounds changes, never a token. Measured on PP5_FITQ2 at 1M, 29 December 2026, 8 -> 3, the mean of two starts of three turns each, tok/s of all users together; stories of 256 tokens. The 3.25 bpw map: 4 users 300.0 -> 343.3, 8 users 397.5 -> 454.7, 16 users 516.3 -> 588.7, one user 103.3 -> 104.7. The 2.60 bpw map: 296.0 -> 351.7, 399.9 -> 502.3 and 522.0 -> 670.5. Where a draft seldom looks weak nothing changes: one user's prose 155.8 -> 155.8 and 160.7 -> 160.6, 8 users with code 927.1 -> 923.2 and 949.6 -> 949.5, three users beside a cold prompt of 60K tokens 192.5 -> 192.9 (3.25 map). PP4_FITQ2 with the 2.60 bpw map is as fast with 3 as with 8: one, 4 and 8 users 94.6 -> 94.1, 205.8 -> 205.2 and 250.8 -> 252.9, 8 users with code 609.7 -> 617.3. The answers are the same texts. `--draft_probe_rounds=8` gives v0.0.22-beta's rounds.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The two pipelines' own words insert it with concurrency balanced and multiple; no axis row does.

**Measured effect.** PP5_FITQ2 above; elsewhere unmeasured. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-hybrid_lookup_prior"></a>

#### `--hybrid_lookup_prior`

**Type/range:** unsigned32 decimal scalar; parser 0..1000; semantic values: 0..1000. **Default:** 500. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Set lookup acceptance prior in thousandths.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-hybrid_lookup_min"></a>

#### `--hybrid_lookup_min`

**Type/range:** unsigned32 decimal scalar; parser 1..16; semantic values: 1..16. **Default:** 3. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Use lookup in hybrid mode only from this n-gram length.

**Use and interactions.** Hybrid requires <=lookup_ngram_max. Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_block"></a>

#### `--draft_block`

**Type/range:** unsigned32 decimal scalar; parser 5..7; semantic values: 5..7. **Default:** 5. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Set the device draft block capacity.

**Use and interactions.** Device/hybrid; TP allocates a block of5..7. Explicit draft_positions above the block refuses; omitted depth clamps to the block. Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `5` (all/generate); `batch_adaptive`: `5` (all/generate); `batch_session`: `5` (all/generate); `thin_fixed`: `5` (all/generate); `batch_compromise`: `5` (all/generate); `original_tp_serial2`: `5` (all/generate); `original_pp_depth8`: `5` (all/generate); `original_pp_depth5`: `5` (all/generate); `thin_full_layers`: `5` (all/generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_sampled_block"></a>

#### `--draft_sampled_block`

**Type/range:** unsigned32 decimal scalar; 0, or 5 to `--draft_block`. **Default:** 5 on PP5 (its axis base) and on PP5_FITQ2's serve with `--concurrency=single`; 0 otherwise. **Commands:** generate, serve. **Placement:** PP5, PP5_A4NX and PP5_FITQ2, thin steps with the device draft (`--speculative=2` or `3`); the TP splits and BATCH refuse it.

**Mechanics.** The draft proposes a block of positions behind each round. With `--draft_block=7` a greedy request accepts enough of the last two to pay for them; a request with a temperature above 0 accepts fewer, and each position costs time on the card that also computes the target's head. With a value here, the requests that sample draft a block of so many positions, and every other request keeps `--draft_block`. Both run in the same programs: the round's verification writes the draft's rows, and the kernels behind it stop at their count.

**Use and interactions.** Set per request, by its temperature, so greedy and sampled requests run side by side. `--draft_positions` still bounds the proposals a round verifies. The acceptance table has its own rows for sampled requests; `--draft_base_us`, `--draft_tail_us` and `--draft_row_us` are shared.

**Precision class:** draft-only: the verified tokens are the target's whatever the block. **Four-axis mapping:** PP5 base (all balanced values) and every PP5 set: 5; other splits: none.

**Measured effect.** PP5, layout R5, 48 prompts of six kinds (16 to 912 tokens, up to 256 generated), T=1, two runs an arm, v0.0.14's draft (block 5, the cost policy) against block 7 with this at 5, both kinds by the rate policy: whole run, one stream 123.3 / 123.1 -> 125.2 / 125.0 tok/s, three 279.3 / 277.6 -> 280.3 / 280.4, six 319.0 / 315.8 -> 319.7 / 319.1; every text equal. Block 7 for every request lost with six streams at T=1 (266.8 / 265.0 -> 261.9 / 262.7, layout L4, 27 prompts). Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`draft_block_of`) and `source/models/deepseek_v41_flash/draft/ds41f_dspark.cu` (`verify_matches_entry`).


<a id="knob-draft_positions"></a>

#### `--draft_positions`

**Type/range:** unsigned32 decimal scalar; parser 1..7; semantic values: 1..7. **Default:** Raw cap7; DSpark/hybrid with default block5 clips an omitted cap to5. An explicit cap above the allocated block refuses. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Bound proposals verified per round.

**Use and interactions.** Also set by speculative_depth. Device/hybrid explicit depth must not exceed draft_block; actual depth is min(value,rows-1). TP allocates draft_block5..7 independently, so proposal caps1..4 remain admitted. Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `5` (all/generate); `batch_adaptive`: `5` (all/generate); `batch_session`: `5` (all/generate); `thin_fixed`: `5` (all/generate); `batch_compromise`: `5` (all/generate); `original_tp_serial2`: `5` (all/generate); `original_pp_depth8`: `5` (all/generate); `original_pp_depth5`: `5` (all/generate); `thin_full_layers`: `5` (all/generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-speculative_depth"></a>

#### `--speculative_depth`

**Type/range:** unsigned32 decimal scalar; parser 1..7; semantic values: 1..7. **Default:** Same destination as draft_positions: raw7, default DSpark clip5. Each spelling is unique, but supplying both distinct aliases is accepted on main and the later value wins. Prefer one spelling. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Alias of draft_positions.

**Use and interactions.** Same destination as draft_positions; axis expansion treats aliases as one override key. Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


The main branch has a checked alias edge case: both spellings together are accepted, and this example resolves depth5. Reversing their order resolves4; repeating the same spelling is refused. S alias expansion treats them as one explicit override key, which is a separate behavior.


```sh
anemone serve --placement=tp4_exl3 --speculative=2 --rows=8 --draft_positions=4 --speculative_depth=5 tokenizer.bin model.exl3map
```

Check: `alias_depth_last5` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

<a id="knob-lookup_ngram_max"></a>

#### `--lookup_ngram_max`

**Type/range:** unsigned32 decimal scalar; parser 1..16; semantic values: 1..16. **Default:** 4. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Set the longest lookup suffix searched.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-lookup_ngram_min"></a>

#### `--lookup_ngram_min`

**Type/range:** unsigned32 decimal scalar; parser 1..16; semantic values: 1..16. **Default:** 2. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Set the shortest lookup suffix searched.

**Use and interactions.** Must not exceed lookup_ngram_max. Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_calibration"></a>

#### `--draft_calibration`

**Type/range:** text/enum; path to <4096-byte file; exactly112 integers0..1000. **Default:** none **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Override draft acceptance priors in mode/position/bin order.

**Use and interactions.** Exactly112 whitespace-separated unsigned integers0..1000, optional trailing whitespace, no extra tokens, at most4095 bytes. Overrides acceptance priors only; cost knobs are independent (cli_options.c draft_calibration_read). Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Draft policy/calibration target-bit qualification follows gate D and the controlled S06 policy finding. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


The example's `usage_evidence/calibration.txt` contains exactly112 whitespace-separated500 values. This is a public synthetic prior fixture, not a credential. The file must be shorter than4096bytes, values0..1000, with no extra token. The stale80-value source comment does not override the 2×7×8 loop.

<a id="knob-draft"></a>

#### `--draft`

**Type/range:** text/enum; lookup / dspark / hybrid. **Default:** off **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Select speculative proposal source by name.

**Use and interactions.** Draft aliases must agree with explicit speculative; layout only PP5; no secrets printed. Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Draft policy/calibration target-bit qualification follows gate D and the controlled S06 policy finding. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


Lookup-only uses the host n-gram proposer; DSpark uses the device draft; hybrid can use both. Consistent draft/speculative spellings can coexist only if they select the same mode.


```sh
anemone serve --placement=pp5 --rows=8 --draft=lookup tokenizer.bin original.anemone
```

Check: `draft_lookup` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


```sh
anemone serve --placement=tp4_exl3 --rows=8 --draft=hybrid --context_tokens=65536 tokenizer.bin model.exl3map
```

Check: `draft_hybrid` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

### 8.6. Attention, index and Engram

Attention state, compressor pools and sparse index selection have ownership and live-range constraints across slabs and chunks. A same-bits optimization can gather only the necessary rows or write a compact half without changing the attention reduction. Experimental owner/state choices have stricter placement gates. Engram host staging remains a host-memory path; sharing identical masks reduces duplicate staging, not the logical contents of the tables.

<a id="knob-engram_shared"></a>

#### `--engram_shared`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 or1. **Default:** 0. **Commands:** generate, serve. **Placement:** all TP placements where shared gathers are admitted.

**Mechanics.** Gather identical TP Engram inputs once into a shared pinned block.

**Use and interactions.** TP-only, immutable per-step input; no CPU expert offload. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** xp04k2024-token fixture: baseline gather0/dense16 TTFT1.121s; gather1/dense16 1.111s; gather1/dense8/32/64 1.109/1.106/1.108s. Selected records identical, natural EOS after2tokens; single pass, not cold full benchmark or256-token decode proof. Prior gather A/B1.115/1.109/1.106/1.116s. Default0 retained (R&D log, 5 Nov 2026 19:36). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


### 8.7. MoE and expert products

EXL3 weight decode, TC products, expert partition and transport are distinct choices. Wide-kernel product and entry optimizations can preserve existing words, while TC arithmetic, rotations and alternative parts can change rounding/order. The 148-block grid and occupancy choices were measured for specific shapes; a larger block count is not inherently faster. MoE choices only affect the named EXL3 BF16/TC path when it is enabled; an inert flag does not convert a weight family.

### 8.8. Tensor transport, graphs and overlap

Transport chooses where partials are copied and summed; overlap chooses when independent work can run. Copy-engine exchange can preserve a named sum order, whereas changing FP32 wire to BF16 adds rounding. Graph partitions, side branches, slab/piece rings and two-half schedules must share valid program dependencies and memory ownership. An extra pipeline step can merely queue another complete flight. Only the separately gated original TP4_PRO overlap path creates distinct CMP-prefix/PRO-tail workers.

<a id="knob-engram_ahead"></a>

#### `--engram_ahead`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 1. **Commands:** serve. **Placement:** TP placements at `--pipeline_steps=1`, with the Engram tables in host memory.

**Mechanics.** A prompt chunk of 2,048 rows needs about 26 MB of n-gram rows, which the host gathers from the tables. With 1 it gathers those of the prompt's next chunk while the chunk before runs, into the same staging block, once that chunk's own rows are on every card. The next step compares the rows it has with those gathered and gathers again where they differ, so a prompt that arrives or is cancelled, another chunk size or a decode step in between costs only the rows that changed.

**Use and interactions.** A deeper pipeline gathers at the submit, behind the step in flight, and needs none of it; tables read by step I/O are not gathered ahead. About 0.9 MB of host memory. Admission: G0; T.

**Precision class:** same bits. No automatic axis mapping.

<a id="knob-tp_parallel_launch"></a>

#### `--tp_parallel_launch`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0..2. **Default:** 2 on TP4_FITQ, TP4_FITQ2 and TP4_EXL3, else 0. **Commands:** load, generate, serve. **Placement:** all TP placements; PP ignores this tensor control.

**Mechanics.** Launch each TP card's graph groups from a separate host thread; 2 does so for a front (prefill)
step's groups only and launches other graph steps' groups in turn from the step's thread, as 0 does. On TP4_FITQ
(13 December 2026, v3 map, ABBA on one binary, texts equal) 1 took a 50K first token 1.0 % sooner at 256K and 0.4 %
sooner at 1M focus=prefill, and one-stream decode 0.25 to 0.4 % slower; the decode trace showed four threads' graph
launches at 1.65 ms a call against 0.18 ms in turn, so the split's default is 2. Startup turns it on by itself
whenever a TP driver runs segments eager (`--step_graphs=0`, or a card named by "step graphs: full on card"):
one thread enqueueing an eager group card after card fills the first card's launch queue while that card's first
collective waits for a card not yet enqueued, the exchange's deadline trap (before v0.0.10-beta).

TP4_EXL3, 2.9 bpw K3 map of the original DeepSeek-V4.1-Flash-1214 weights, BATCH with 8 sessions of 524,288 tokens on the elastic pool, on one executable of v0.0.19's branch (23 Dec 2026), means over both values of `--tp_exchange_priority`:

| Case | 0 | 2 |
|---|---:|---:|
| a decoder beside a 16,000-token prompt (12 each) | 21.30 tok/s | 21.30 tok/s |
| that prompt's first token | 6.993 s | 6.925 s |
| cold prompt of 1,000 tokens (10 each) | 999 ms | 995 ms |
| cold prompt of 2,261 tokens (10 each) | 1,634 ms | 1,630 ms |
| 8 users, structured text, all together (2 each) | 803.5 tok/s | 802.7 tok/s |
| 8 users, code | 558.2 tok/s | 557.1 tok/s |
| 8 users, prose | 499.9 tok/s | 499.2 tok/s |

No case is slower beyond its spread. One session of 1M: a cold prompt of 53,865 tokens 13.37 s with 0 and 13.30 s with 2; one stream 318.0 and 318.1 tok/s of structured text. The texts at T=0 were equal.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

<a id="knob-tp_pipeline_timer_slack"></a>

#### `--tp_pipeline_timer_slack`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP placements at `--pipeline_steps` 2 or more (TP4_FITQ's single and balanced rows; `--tp_pipeline_overlap`'s TP4_PRO workers); inert in BATCH, at depth 1 and on PP.

**Mechanics.** 1: the TP group coordinator (THIN at `--pipeline_steps` 2 or more) and `--tp_pipeline_overlap`'s
workers sleep with the card workers' 1 us timer slack, so their polls of a card's wait see a step's end on time;
0 keeps the process's 50 us. The same launches and the same bits either way.

**Use and interactions.** The default on every axis; 0 is the fallback. Measured on an R&D build, TP4_FITQ's single
row at
65,536 tokens (7 Dec 2026, C1, ABBA): 268.60 -> 268.98 tok/s (17.575 -> 17.554 ms/step), the first token
1405.9 -> 1402.5 ms, texts identical. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Measured through this knob on the release branch's pre-fix executable, whose startup did not start the launchers by itself (7 Dec 2026): TP4_A4NX's 2.2 bpw map at 65,536 tokens with `--session_slots=max` (42 thin sessions, card 0's step graphs full, its later segments eager), Fraser T=0: at 1 it served 8 single-session requests and two batches of 8 sent 3 s apart without the exchange's deadline trap that stopped 0 at its first request, and the 8 single-session texts equal the same executable's with every step graph kept (40 sessions, `--card_memory_kept_free_mib=1024`), 8 of 8. Since v0.0.10-beta the startup starts the launchers itself whenever a TP split runs segments eager. Source: `source/engine/cli/cli_options.c` and `cli_engine_start.c`.


<a id="knob-session_pool"></a>

#### `--session_pool`

**Type/range:** `static` or `elastic`. **Default:** `static`. **Commands:** generate, serve. **Placement:** the TP splits (CUDA virtual memory on every card); refused elsewhere.

**Mechanics.** `elastic` opens each card's arena as a fixed reservation of virtual addresses: everything but the
growing session ranges (each layer's pool and key tiles, a range of at least 32 MiB a session that grows with its
tokens) is backed at open, with access for every TP card; a growing range is backed in granules as its session
grows (`--session_pool_ahead` ahead of its furthest step), shared boundary granules counted, and given back when
the session is discarded or trimmed. A session whose growth a card refuses all the same (another program took the
memory) fails alone and gives back all it holds for the others: its next turn prefills again from the start, while one
that fails for its own reasons (an answer that does not keep to its schema) keeps what it read. The layout, the strides, the programs and the graphs are the static arena's,
so the same kernels read the same addresses: the same bits. The fit counts each arena without its growing ranges
but with one session's whole context and every other slot's first step held at once (2 x `--session_pool_ahead`
tokens a slot, in 2 MiB granules), so a request of the whole context is always served, as `static` serves it, and
keeps the pool's own 256 MiB and the split's least free on card 0 free too; startup prints each card's pool budget
(its free memory after the arenas, less `--card_memory_kept_free_mib`, 256 MiB and the split's least free on
card 0) and granule, and refuses with a line when a card's budget, in its own granules, cannot hold those. On a
thin-step split with `--step_graphs=1` the fit also keeps each card's step graphs free, by the rows and the context:
160 MiB a card at 512 rows, 320 at 1,024 and 808 at 2,048; above 262,144 tokens of context 160, 360 and 944 (the most
measured on TP4_FITQ at 1M: 152, 340 and 940). The budget itself is read after the graphs are made. With
`--session_slots=max` a pool whose cards back fewer slots beside the whole context than the fit planned serves as many
as every card backs, with a startup line (`elastic session pool: --session_slots=max serves S of the P sessions the fit
planned ...`); an explicit count still refuses. A serve admits a request only where, on every card, the granules of its prompt plus its max_new_tokens
fit the budget beside the other slots' reserves (a running session's reserve: its prompt and limit; an idle one's:
its tokens). Short of that, the request first takes back the least recently used idle slots' reserves: with
`--session_directory`, a session holding at least `--session_save_tokens` tokens in no snapshot is saved there first
(the request waits for the save; a directory on a RAM file system such as /dev/shm makes it a host-RAM spill) and its
next turn loads it, the same bits; otherwise it keeps nothing and its next turn prefills again: the kept turn's text
at T=0, but on TP4_FITQ not its bits at T=1 (FITQ's prefill bits follow the chunk rows). `--exactness=exact` serves
one session and so reclaims nothing; once it admits several, it reclaims through the session directory only, until
TP4_FITQ's prefill is chunk-row invariant. Then the request waits in turn for a running session to end; one that does not fit even alone is refused with 503 and the pool's message,
never 500. Elastic admission reserves the prompt plus `max_tokens`: a request without
`max_tokens`/`max_completion_tokens` reserves the rest of the 1M context, so such requests run one at a time, or as
many at once as the pool holds whole contexts. Clients should send `max_tokens`, or start elastic with an explicit
`--generated_tokens`. A snapshot load or a fork into a slot makes this room first too, and counts as that slot's reserve.
`GET /v1/anemone/stats` counts it in its global part: `pool_sessions_reclaimed` (idle sessions taken back; also counts empty slots it takes back; v0.0.15),
`pool_sessions_spilled` (of them, those the session directory keeps for their next turn), `pool_spill_bytes` (the
snapshot bytes the saves before a drop wrote), `pool_spill_loads` (of those, the ones loaded again, each
once; a session saved because another prompt took its slot is no spill: its load counts under `snapshots_loaded`
alone), and `pool_held_requests` with `pool_held_ms` (the requests admitted after waiting at their queue's head for
room, and how long they waited).
`request_prepare_ms` and `request_prepare_longest_ms` give the time that reading, rendering and encoding of chat
requests took, in all and for the longest; no stream is sent meanwhile. `render_requests` and `render_ms` give the
number and the time of the same work for `POST /v1/chat/completions/render`, which holds the streams likewise;
`request_prepare_longest_ms` covers these too, `request_prepare_ms` does not.

**Sessions on TP4_FITQ.** At 1M with `--session_slots=max` the reference machine holds, by the host fit, 17 sessions on
the K3 map of checkpoint 1214 and 16 on the hybrid map (v0.0.17: 15 and 14), with `--concurrency=single` on thin steps,
one session a step, and since v0.0.19 with `--concurrency=multiple` on BATCH, 8 sessions a step in turns (v0.0.18: 8 in
all). A prompt is then read in 1,024-row chunks, a cold one of 50K tokens in 10 to 13 % more time than in 2,048-row
chunks (measured on the static pool's default start, K3 map; 14 % with `--fitq_prefill_form=0`). The default keeps
2,048-row chunks on BATCH, with 12 and 10 sessions (v0.0.18: 8 on both), and its start names the count at 1,024 rows.
`--exl3_expert_rotation=3 --wide_rows=2048` keeps them on thin steps, with 11 and 9 sessions (v0.0.17: 7 and 6).

**Precision class:** same bits. **Four-axis mapping:** none: `static` on every split and axis value.

**Measured effect, v0.0.15 (20 Dec 2026, TP4_FITQ with 1214's hybrid map, K2.5 and K3 with six layers in the original
format, not K3 alone; 1M, `--session_slots=max`, `--wide_rows=1024`).** The fit keeps one whole context backable: 2 slots (`static`: 1) over a pool of 3,557 MiB on cards 1 and 3, ready in 46 s. A prompt of
957,307 tokens had its first token after 297.7 s; 856 MiB were still free on those cards. One stream decoded 351.1 tok/s
alone and 22.8 beside a cold prompt of 66,269 tokens (its first token after 21.5 s, the stream's longest gap 0.54 s),
the same text.

**Measured effect, earlier builds.** Until v0.0.15 the fit planned the slots by their first steps, not by the context, so
at 1M the pool could hold far less than one context-length request, which `static` serves: on TP4_FITQ's balanced set
(14 Dec 2026, `--session_slots=max`: 4 slots, so the BATCH set at `--wide_rows=2048`) cards 1 and 3 kept a 607 MiB pool,
which held two 50K prompts beside a 4,000-token generator (about 100K live tokens in all) and refused a 1,046,528-token
prompt with 503, where `static` holds one session of the whole 1M. TP4_FITQ BATCH (13 Dec 2026, a smoke run): at 64K x 4 sessions,
`static` fits 8 slots and `elastic` 14; at 1M x 4, `static` fits 1 and `elastic` 7; on the four identity prompts T=0
shas equal `static`'s (at 1M against the 64K control) and seeded T=1 shas at 64K x 4, C1 equal to C4; MIA c4 structured
741.7-750.6 tok/s against `static`'s 748.2 (inside noise). At 1M with `--session_slots=max` (14 Dec 2026) the elastic
pool opens 4 slots against `static`'s 1 (ready in 41 s; on the four prompts at C1 and C4, T=0 and seeded T=1 shas equal
`static`'s at 1M; MIA c4 structured / code / prose 744.1 / 545.4 / 430.2 tok/s), sharing the pool above: a request
longer than it holds gets 503. On that 4-slot set (14 Dec 2026, BATCH at `--wide_rows=2048`), one streaming generator
decoded 123.9 tok/s alone and 7.1 tok/s during a 50K cold read beside it, and the reader took 16.1 s. A decode stream
next to a concurrent 50K prefill drops to 7-9 tok/s on every multi-session split (14 Dec 2026, build 3f8b7ac0, its
kernel code the release's: PP5 9.2, TP4_EXL3 7.5, TP4_A4NX 8.0, elastic TP4_FITQ 7.1), as in v0.0.12-beta.
The other TP splits were measured the same day on build 3f8b7ac0 (kernels identical to the release) at 1M with
`--session_slots=max`, each against
its static arm in the same lease. On all three, T=0 and seeded T=1 texts equal `static`'s on the four identity prompts,
one stream and four. MIA c4 aggregate is given as structured / code / prose:
- TP4_A4NX opens 62 slots against `static`'s 5 sessions and admits a 1,046,528-token prompt. Past 8 slots the balanced
  concurrency keeps thin steps: 376.3 / 248.8 / 159.7 tok/s against `static`'s 757.4 / 511.7 / 422.8.
- TP4_EXL3 (2.68 bpw map) opens 25 slots against 2 and refuses the 1,046,528-token prompt with 503 (a 1,967 MiB pool on
  cards 1 and 3). It gives 310.7 / 215.5 / 138.2 against 438.9 / 290.6 / 239.7.
- TP4_PRO serves its bound of 1 session at 1M on both pools, with 280.9 / 200.7 / 146.5 against 280.8 / 201.0 / 146.4.
  It refuses the 1,046,528-token prompt with 503 (a 3,087 MiB pool on card 0), where `static` reserves the whole
  context for its session.
So `elastic` stays a knob on every split.

<a id="knob-session_pool_ahead"></a>

#### `--session_pool_ahead`

**Type/range:** unsigned32 decimal scalar; parser 0..the model's context. **Default:** 8192. **Commands:** generate, serve. **Placement:** with `--session_pool=elastic`; inert otherwise.

**Mechanics.** The tokens an elastic session's growing ranges are backed past its furthest step, in steps of N
(a session at t tokens holds (t / N + 2) x N, capped at the context), so a step maps granules at most once in N
tokens. 0 backs exactly the live prefix: a kernel reading past it faults on unbacked addresses (the over-read
audit), which a margin of one granule hides. **Precision class:** same bits.

<a id="knob-session_pool_growth"></a>

#### `--session_pool_growth`

**Type/range:** unsigned32 decimal scalar; 0, or 64 to the model's context. **Default:** 0 (off). **Commands:** serve. **Placement:** with `--session_pool=elastic`; inert otherwise.

**Mechanics.** At 0 the elastic pool admits a request only where its prompt and its whole `max_tokens` fit, so one
without `max_tokens` reserves the rest of the 1M context and the next waits. At N a request reserves its prompt and N
tokens, and N more each time it decodes to within N / 2 of the end: its limit and its context stay what they were. A
reserve that cannot move on first takes back idle sessions, the least recently used first, saved as before where there
is a `--session_directory`. Only when that is not enough, and a session's next step would pass its reserve, the
youngest running session is paused: its pages go to host memory (an anonymous memory file, at most the bytes its tokens
hold on the cards) and come back, oldest first, when the room is there. Nothing is computed again, so its text is the
one it would have had. A new request waits as long as its prompt and N tokens do not fit beside what the running ones
reserve, though a slot is free, and also while a running one waits. The oldest running session always finishes: the
pool backs one whole context and no older session is paused for a younger one. A request whose prompt and limit do not
fit the pool even alone still gets 503. If the host has no memory for a paused session's pages, that request fails.

`GET /v1/anemone/stats` counts it in its global part: `pool_reserve_steps` (reserves moved on),
`pool_sessions_paused`, `pool_sessions_resumed`, `pool_pause_bytes` and `pool_pause_ms` (the pages moved, both ways).
Each entry of its `cards` has `pool_held_bytes`, what the sessions hold of the pool now, and `pool_budget_bytes`.

**Precision class:** same bits. **Four-axis mapping:** none yet. **Measured effect:** TP4_FITQ with 1214's
hybrid map (not K3 alone) at 1M context, 2 slots, 150 W a card, 20 Dec 2026, about 8K-token prompts with 4,330 tokens written, T=0. Where no session
is paused, decode alone is 350.5 tok/s at 0 and 350.4 at 8192 (351.1 without `max_tokens`), four requests over the two
slots 310.4 and 310.8 tok/s (311.2). With the pool capped at 65,536 tokens, 4 slots and N 512, one session is paused: its
77 MB move out and back in 102 ms together, its stream stands still for 4.33 s until there is room, and each text equals
the one of the same session alone.

<a id="knob-session_host_copy"></a>

#### `--session_host_copy`

**Type/range:** unsigned32 scalar, 0 to 2. **Default:** 0 (off). **Commands:** generate, serve. **Placement:** with
`--session_pool=elastic`. Mode 1 has no effect on a static pool. Mode 2 requires TP4_FITQ2, elastic, positive
`--session_pool_ahead` and no test cap. It also maps every slot's first reach before serving. These pages stay
mapped when the slot empties, with their full charge deducted once from each card's budget. A new session
still starts with an empty history. This moves the first allocation out of a running writer's next step.

**Mechanics.** At 1 or 2 the start pins one page-locked host copy of every slot's growing ranges, its pool entries and key
tiles, for a slot's whole context. The cards of a TP split hold the same bytes in these ranges, and the copy holds them
once, given by one card (from v0.0.17-beta; before, every card pinned its own): 3,200 MiB for each slot of 1M with FP16
entries, so four slots at 1M pin 12.5 GiB, where the four cards of TP4_FITQ pinned 50 GiB (six slots: 18.75 against 75
GiB; calculated from the ranges' sizes). Behind the steps, on each card's queue, a session is downloaded each time it is
1,024 tokens past what the copy holds: the units wholly below the first row of the step alone. A rewind, a load or a
clone copies again from there, and a new session in the slot from its start. Under `--tp_pipeline_overlap` each side of
the pipeline copies its own cards' ranges. A start with a deferred mirror refuses it.

The pause path: where `--session_pool_growth` pauses a session, its pages go out to the copy (what it lacks, the last
unit too) and come back from it, not through the anonymous memory file. Nothing is computed again, so the resumed text is
the one it would have had.

**Precision class:** same bits. **Four-axis mapping:** none (R&D). **Measured effect:** h1a (21 Dec 2026, TP4_FITQ, K3
map layout_k3 36127962, two FP16 slots at 1M), off against on: decode alone 365.7 / 318.3 / 159.9 against 365.9 / 318.1
/ 159.9 tok/s (structured / code / prose), cold 50K first token 15.344 against 15.358 s, every text the same. h1b (K3,
four sessions of 15,489 tokens in a pool of 81,408 tokens, growth 512): a pause 44.9 / 42.3 ms against 94.3 / 77.2 ms
through the memory file, a resume 24.2 against 27.4 ms, every answer the same as alone; ready 59.2 against 49.6 s.
h1d (22 Dec 2026, the same map, slots and pool), one copy against a copy a card: the pool's part of the start 2.42
against 9.56 s, ready 51.9 against 57.9 s, four pauses 37.6 to 43.9 against 37.2 to 44.2 ms, two resumes 24.4 and 23.7
against 24.2 and 24.3 ms, every answer the same.

<a id="knob-session_pool_tokens"></a>

#### `--session_pool_tokens`

**Type/range:** unsigned32 decimal scalar; parser 0..4294967295. **Default:** 0 (none). **Commands:** generate, serve. **Placement:** with `--session_pool=elastic`; inert otherwise.

**Mechanics.** Each card's elastic pool backs at most what one session of N tokens holds there (its growing ranges
at N tokens and the reach ahead, in its granules), below the budget its free memory gives; as a paged cache's
block-count override bounds its blocks. A test lever, never a serving setting: with it startup asks for every slot's
first step alone (one token's reach a slot: 2 x `--session_pool_ahead` tokens), not for one whole context beside them,
and refuses a cap short of that. A small cap makes the
admission take back idle slots' reserves (their next turn prefills again, or loads the snapshot a
`--session_directory` took first) and queue requests behind running ones.

**Precision class:** same bits. **Four-axis mapping:** none (test only). **Measured effect:** none of its own;
the lever of the reclaim identity test (a reclaimed session's next turn against a never-reclaimed control).


<a id="knob-step_graphs"></a>

#### `--step_graphs`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0..2. **Default:** 0. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Capture/replay prepared CUDA step graphs instead of eager launches. 1 captures the steps' own programs; 2 captures the second form of the prompt chunks too, which PP5 runs while sessions decode beside a prompt ([`--core_row_blocks=2`](models/deepseek_v41_flash/SERVING.md#knob-core_row_blocks)) and which 1 launches kernel by kernel. On a split without second forms 2 is 1. Startup prints each card's free memory before and after the graphs (`step graphs: card free MiB 0: A -> B ...`; with 2 `A -> B -> C`, B before the second form's graphs). A card whose graphs find no more card memory keeps the graphs it captured and runs its later segments eager, with the same kernels and bits; the serve starts (v0.0.8-alpha exited with a device error). A second line names such cards (`step graphs: full on card ...`). The session fit counts the sessions, not the graphs, so no session is given up for them: fewer `--session_slots`, or more `--card_memory_kept_free_mib`, keep every graph. Graph memory, measured 30 Nov 2026 at 1M with --session_slots=max: PP5 24-112 MiB a card (6 sessions, every graph fits); TP4_PRO about 980 MiB a CMP and 24 MiB on the PRO, every graph fits at its 1 session (at 2 sessions, which its fit no longer holds, card 0's graphs filled after 388 MiB); TP4_EXL3 on the 2.9 bpw map about 930 MiB a card, 1 session, every graph fits.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `original_tp_serial2`: `1` (all/generate); `original_pp_depth8`: `1` (all/generate); `original_pp_depth5`: `1` (all/generate); `thin_full_layers`: `1` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `1` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** 2 against 1 on PP5 (24 December 2026, six sessions of 1M, prompts of 53,863 tokens beside one and three decoders, 24 prompts of 2K by six users): the same texts and no difference in speed shown; the readings scatter by more than 1 %. The second form's graphs take 8 to 30 MiB a card at 1M, 256K and 64K with `--session_slots=max`. 1 against 0: unmeasured as an isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-pipeline_steps"></a>

#### `--pipeline_steps`

**Type/range:** unsigned32 decimal scalar; parser 1..8; semantic values: 1..8. **Default:** Before axis settings, a THIN serve with several sessions and a device or hybrid draft takes 5 on PP5, PP5_A4NX and PP5_FITQ2, or 2 on TP. Other raw starts take 1. The TP4 THIN axis base can supply 2 even for one session. On serve with multiple concurrency, PP5 and PP5_A4NX take 8 and PP5_FITQ2 takes 5. An explicit depth wins. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Bound ordinary step pipeline depth.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `2` (all/generate); `batch_compromise`: `1` (all/generate); `original_tp_serial2`: `2` (all/generate); `original_pp_depth8`: `8`, `2` (generate); `original_pp_depth5`: `5`, `2` (generate); `thin_full_layers`: `2` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `1` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Original PP5 source75 repaired pair: depth2->5 cold prefill3502->4450tok/s; Fraser C1/C4/C8 medianTTFT1475.55/6739.35/12005.55->1278.75/4308.65/7165.80ms, aggregateE2E159.306/272.776/281.481->161.620/446.244/465.998tok/s. Independent literal source/config/power/cold/lifetime and46Fraser+9fixed API identities pass. NativeV1 check_failed/exit1 are preserved; repair-aware controller/root derived proof passes. Not the separate three-genre decode sweep,1M,official equality or S10 serving result. The f52c9c5 depth5 default is now merged for the qualifying raw serve route; current parser receipts verify it. The original PP5 multiple-concurrency axis selects depth 8. The slot count is resolved separately. No original TTFT/prefill tuple is admitted by this note (R&D log, 5 Nov 2026 11:21). Integration batch applies f52c9c5; explicit depths retain their values. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-pipeline_order"></a>

#### `--pipeline_order`

**Type/range:** one word: `oldest` or `diagonal`. **Default:** `oldest` (the raw default, v0.0.8-alpha's schedule); PP5's axis base (a serve or generate without axis flags, and every PP5 row but the exact reference) inserts `diagonal`. **Commands:** generate, serve. **Placement:** ordinary PP pipelines (pipeline depth 2 or more); inert on TP4_PRO and TP4_EXL3, whose flights one coordinator runs, under `--tp_pipeline_overlap` and without a pipeline.

**Mechanics.** Each card of a pipeline has a worker that queues the card's next ready task, a step's visit of the card. `oldest` queues the oldest step's. `diagonal` queues the task of the least diagonal: a step's sequence plus the index of its visit, the later step first on a tie. A layout that hands rows back to an earlier card visits that card twice a step, and the oldest step's second visit waits for another card's work; with `diagonal` the card queues the next step's first visit ahead of it, so its stream keeps working.

**Precision class:** same bits (the order of independent visits changes nothing a step computes). **Four-axis mapping:** PP5 base (all balanced values) and every PP5 set: `diagonal`; TP splits: none. **Measured effect:** alone it gains nothing (a hand-off still counts as sent once its copies are queued); with `--pipeline_arrival=front` it carries the base's and focus=prefill's measured recipes. On R9 with the gate, `oldest` and `diagonal` measured alike at 256K and 1M (29 Nov 2026 R&D). Startup prints the schedule: `pipeline: depth N pipeline_order=... pipeline_arrival=... pipeline_retire=... side_copies=...`.

<a id="knob-pipeline_arrival"></a>

#### `--pipeline_arrival`

**Type/range:** `queued`, `front`, `returns` or `all`. **Default:** `queued` (raw); the base of PP5, PP5_A4NX and PP5_FITQ2 `front`, with focus=prefill `all`. **Commands:** generate, serve. **Placement:** ordinary PP pipelines on the cards (the CUDA backend's mark polling); inert elsewhere.

**Mechanics.** A step's hand-off between two cards counts as sent once its copies are queued (`queued`), or only once they arrived: the sender's mark passed, which the receiving card's worker polls every 50 us while it has work. `front` gates a front step's hand-offs (prefill chunks), `all` every step's (decode too) on the cards' main queues. `returns` is `front` and the hand-offs of a decode step to a card it visited before, on the main queues and the decode lane's, while another step is in flight: queued ahead, such a second visit holds the card, and the worker that waits for it, from the other sessions' steps while its own step is on the other cards. One user alone keeps the second visit queued ahead, and a layout that visits every card once a step runs as with `front`. With the gate, a card queues a visit only behind work that can run at once, so its in-order stream never holds another card's work.

**Precision class:** same bits. **Four-axis mapping:** PP5 base `front`; focus=prefill `all`. **Measured effect** (29 Nov 2026 R&D, PP5 at 1M with 6 serving slots, against v0.0.8-alpha's L4): R9 1M 1.07x without the gate, 1.34x with it; Z8 1M 1.40x (front) and 1.404x (all), C4 0.84x (front) and 0.90x (all); L4 and R5 within 2 % of v0.0.8-alpha with it. Outputs identical to v0.0.8-alpha on the fixed Fraser T=0 inputs.

<a id="knob-pipeline_retire"></a>

#### `--pipeline_retire`

**Type/range:** `drain` or `mark`. **Default:** `drain` (raw, and PP5's base); PP5 focus=prefill `mark`. **Commands:** generate, serve. **Placement:** ordinary PP pipelines on the cards, pipeline depth 2 or more; inert elsewhere.

**Mechanics.** `drain` ends a step on a card with a wait for the whole card behind the step's last task. `mark` records the slot's retire mark there instead and lets the worker go on to its next ready task; the step is done on the card once the mark passed (polled), or after a wait for the card when nothing else of it is in flight. A step's slot is still taken again only once every card retired it.

**Precision class:** same bits. **Four-axis mapping:** focus=prefill only, with large side copies. **Measured effect:** a gain only together with `--side_copies=large` (focus=prefill's recipe: 1M 1.60x). Without side copies it costs C4 11-14 %: on L4 with the base's draft set, against the same window's v0.0.8-alpha with that draft set, `drain` C4 0.968x and `mark` 0.856x (C1 1.005x both, outputs identical 5/5).

<a id="knob-side_copies"></a>

#### `--side_copies`

**Type/range:** `off`, `large` or `all`. **Default:** `off` (raw, and PP5's base); PP5 focus=prefill `large`. **Commands:** generate, serve. **Placement:** ordinary PP pipelines on the cards; inert on the TP splits, under `--tp_pipeline_overlap`, with BATCH and without a pipeline.

**Mechanics.** A row hand-off moves a chunk's rows through host memory: a download on the sending card and an upload on the receiving one, both on the card's own stream between its kernels. With side copies each card gets a download stream and an upload stream and a device mailbox region per hand-off; the rows are snapshotted into the region on the card's stream and copied on the side streams, so the kernels' stream waits for neither. `large` moves copies of a MiB or more (a prefill step's; a decode step's stay), `all` every copy of a hand-off that has a region. The mailboxes (about one hand-off's bytes a region) are allocated when the pipeline starts, after the step graphs; a card that refuses its mailbox keeps its copies on its stream, and startup prints `side copies: cards ... side-open`.

**Precision class:** same bits. **Four-axis mapping:** focus=prefill only. **Measured effect:** with one copy stream a card it gained nothing; with the two streams, retirement by mark and the ticket wait (focus=prefill's recipe) 1M 1.60x, 256K 1.22x, C4 0.97x against v0.0.8-alpha's L4. On R5 the same set cost C4 (0.90x of the same window's v0.0.8-alpha with the base's draft set), so the base keeps it off.

### 8.9. Precision, exactness, head and dense forms

The exact/raw numerical selector is separate from S's exactness axis. Changing product forms, head dispatch or row splits can change target bits even when the storage type is unchanged. The reference local CMP order is required by TP admission. Some selectors restore THIN-style split order across larger BATCH forms, but those claims retain their stated shape and source boundary. Profile/checking controls are constrained by compile-time hooks; the evaluated release range below takes precedence over an old help catalog.

<a id="knob-linear_profile"></a>

#### `--linear_profile`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 precision;1 speed. **Default:** 0. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Choose precision or speed linear-product preparation.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to compare a specific numerical form against a pinned control. A matching output string is insufficient for an arithmetic-identity claim.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Selects measured slice counts; reference-order chains remain identical across slices. Isolated profile0/1 whole-workload effect unmeasured (source/engine/library/block_scaled_linear/linear.c, trunk01). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-linear_order"></a>

#### `--linear_order`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 fixed;1 reference. **Default:** 1. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Choose fixed (zero) or source reference (one) product accumulation order.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to compare a specific numerical form against a pinned control. A matching output string is insufficient for an arithmetic-identity claim.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `original_tp_serial2`: `1` (all/generate); `original_pp_depth8`: `1` (all/generate); `original_pp_depth5`: `1` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `1` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-numerics"></a>

#### `--numerics`

**Type/range:** text/enum; exact / relaxed / fast. **Default:** exact **Commands:** load, generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Choose admitted startup numerical policy.

**Use and interactions.** Explicit exact refuses relaxed CMP order; relaxed/fast default to relaxed CMP order only for PP5, PP5_A4NX and PP5_FITQ2. TP placements retain reference CMP order and refuse explicit relaxed. Exact is admitted only for PP5, PP5_A4NX, PP5_FITQ2, TP4_PRO and TP4_EXL3; TP4_A4NX, TP4_FITQ and TP4_FITQ2 default to relaxed. Admission: G0.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `relaxed` (all/generate); `batch_adaptive`: `relaxed` (all/generate); `batch_session`: `relaxed` (all/generate); `thin_fixed`: `relaxed` (all/generate); `batch_compromise`: `relaxed` (all/generate); `original_tp_serial2`: `exact` (all/generate); `original_pp_depth8`: `exact` (all/generate); `original_pp_depth5`: `exact` (all/generate); `thin_full_layers`: `relaxed` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `exact` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** source/engine/cli/cli_policy.c:101..135; the R&D pipeline notes of 5 Nov 2026. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-placement"></a>

#### `--placement`

**Type/range:** text/enum; pp5 / tp4_pro / tp4_exl3 / tp4_a4nx / tp4_fitq / pp5_a4nx / tp4_fitq2 / pp5_fitq2 / tp2_pp2_pro / tp2_single_single_pro. **Default:** pp5 **Commands:** load, generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Choose prepared weight/state placement.

**Use and interactions.** tp5 parses in policy helper but is refused by admission. PP5, PP5_A4NX and PP5_FITQ2 permit layout; TP layouts refuse it. Native PRO output depends on its layers. `tp4_a4nx` runs TP4_EXL3's engine on an A4NX map alone (section 3.4): lossy against the 2.9 bpw map, `--exl3_tc_form=1` and relaxed numerics its defaults, no exact recipe. `tp4_fitq` (R&D) does the same on a FITQ map alone, with `--exl3_tc_moe=1`. `pp5_a4nx` runs PP5's pipeline over a hybrid A4NX map (section 3.4): lossy, `--exl3_tc_form=1` its default. `tp4_fitq2` and `pp5_fitq2` (R&D) run TP4_EXL3's engine and PP5's pipeline over a FITQ 2.0 folder (`--fitq2_dir`) beside the original weights: lossy. Admission: G0.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `tp4_exl3` (all/generate); `batch_adaptive`: `tp4_exl3` (all/generate); `batch_session`: `tp4_exl3` (all/generate); `thin_fixed`: `tp4_exl3` (all/generate); `batch_compromise`: `tp4_exl3` (all/generate); `original_tp_serial2`: `tp4_pro` (all/generate); `original_pp_depth8`: `pp5` (all/generate); `original_pp_depth5`: `pp5` (all/generate); `thin_full_layers`: `tp4_exl3` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `pp5` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** source/engine/cli/cli_policy.c; COMPARISON_MATRIX.md recipe epochs; no isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-cmp_order"></a>

#### `--cmp_order`

**Type/range:** text/enum; reference / relaxed. **Default:** reference **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Choose CMP trunk/expert order-changing.

**Use and interactions.** Explicit numerics=exact requires reference; omitted numerics resolves legacy relaxed CMP to relaxed policy. Admission: G0.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `reference` (all/generate); `batch_adaptive`: `reference` (all/generate); `batch_session`: `reference` (all/generate); `thin_fixed`: `reference` (all/generate); `batch_compromise`: `reference` (all/generate); `original_tp_serial2`: `reference` (all/generate); `original_pp_depth8`: `reference` (all/generate); `original_pp_depth5`: `reference` (all/generate); `thin_full_layers`: `reference` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `reference` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** source/engine/cli/cli_policy.c. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.



### 8.10. Cache, prefix reuse and snapshots

The default namespace policy is scope0 and prefix reuse is enabled, with exact-reuse mode0. A cache hit needs both namespace equality and eligible numerical/state provenance. Exact modes1/2 restrict same-length cold-provenance reuse and require row-invariant forms; main's stable1 adds qualified growing-prefix reuse with a separate cold identity; it does not enable the copy32/v5 branch. Snapshot policy uses actual saved token progress and arithmetic/namespace identity. Omitted save/load/idle thresholds use1024/256/120; the main CLI requires positive values. The server API zero-initialized default convention is not accepted explicit CLI syntax.

<a id="knob-prefix_reuse"></a>

#### `--prefix_reuse`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Reuse eligible cached prompt prefixes instead of prefilling cold.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0. A prefix-cache hit of N tokens starts the prompt's prefill at N, which shifts a long prompt's chunk plan, so the same 1M prompt can give a different T=0 text after even a short hit (TP4_A4NX, 14 Dec 2026: a 1,046,556-token prompt after two short requests reused 2 cached tokens and gave a different T=0 text; with `--prefix_reuse=0` it gave the text of the same prompt with no cache hit). Compare long fills on a fresh server or with `--prefix_reuse=0`. On TP4_FITQ a request that goes on from kept tokens may word its answer differently than a cold one at T=0, also where the kept ones are a prompt that another client left half read: the wording follows how the prompt is cut into steps, and the same cuts gave the same text. The kept tokens follow the steps that read them too: a prompt of up to 64 tokens is read in thin steps and a longer one in a chunk, and a prompt that went on from the first two tokens of another had one text behind the first kind and another behind the second. The words of the earlier prompt changed no bit (the K3 map of checkpoint 1214, 18 earlier prompts of 7 to 100 tokens, two with other words at each length, 20 Dec 2026). A kept prefix shorter than `--prefix_reuse_tokens` (default 64 on the TP splits; 0 on PP5, PP5_A4NX and PP5_FITQ2) is read again with the prompt, except on TP4_FITQ where a short prompt's kept tokens hold its cold read's bits (see there), so on a TP split such a hit of 2 tokens before a long prompt now reads cold. Whoever needs the cold text at T=0 on TP4_FITQ behind a longer shared beginning sets `--prefix_reuse=0`: the same question behind a longer one with the same beginning then kept its text. On PP5 the texts were equal in this test (20 Dec 2026, `tools/serving/session_isolation_check.py --parts=l`).

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** order-changing (cross-plan risk; see P). **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. Shipped resolver writes: `batch_fixed`: `0` (serve); `batch_adaptive`: `0` (serve); `batch_session`: `0` (serve); `thin_fixed`: `0` (serve); `batch_compromise`: `0` (serve); `original_tp_serial2`: `0` (serve); `original_pp_depth8`: `0` (serve); `original_pp_depth5`: `0` (serve); `thin_full_layers`: `0` (serve). The `original_reference_serial_m1` exact strategy additionally inserts `0` for serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** xc01 baseline: cold-solo TTFT median0.712954s versus legacy repeat0.014448s; repeat text matches cold14/16. 25005-token cold7.697177s versus repeat0.015356s agrees; 6004-token repeat differs. Observed speed/identity tradeoff, not exact-cache qualification (R&D log, 4 Nov 2026 16:07; baseline_repeat_cost.json). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-prefix_reuse_tokens"></a>

#### `--prefix_reuse_tokens`

**Type/range:** 0..the model's context. **Default:** 0 on PP5, PP5_A4NX and PP5_FITQ2 (their axis bases on serve, every PP5 row
but the exact reference); 64 (the least wide step's rows) on the TP splits and with `--axes=off`. **Commands:** serve.
**Placement:** all placements/recipes.

**Mechanics.** With `--prefix_reuse=1`, a request reuses what its session slot holds of its prompt only where that is at
least this many tokens; a shorter kept prefix, such as the BOS and role tokens every prompt begins with, is read again
with the prompt, at most 63 rows more. 0 reuses any kept prefix (the behaviour before 21 Dec 2026). A conversation's next
turn keeps its whole history as before.

On TP4_FITQ, and since v0.0.19 on TP4_EXL3 with the experts' rotation by layer (`--exl3_expert_rotation=3`, its
default), a shorter prefix stays where it holds the bits of the prompt's own cold read: the prompt has at most 64 tokens, so its cold read runs in thin steps, and the slot read the kept tokens in thin steps too (up to 8 rows, 48 under
BATCH, or a thin-tail program). There a row's bits follow its token, its place and the rows before it, not the rows
beside it, under `--tp_wire_bf16=1`, `--tp_ring_column_owners=1`, `--batch_thin_bits=1` and `--tp_decode_round_once=0`
(the defaults; with any other value every shorter prefix is read again). The target head alone has another form for a step of one row, so a prefix
is cut by a few tokens where the last row would run alone in one of the two reads and beside others in the other. So a
short prompt sent again goes on from its kept tokens, and those hold the cold read's bits. The answer's own tokens may
still be drawn in the other head form, in a step of one row in one run and beside drafts in the other, as drafts do in
general: the two forms' logits are about 2 millionths of their size apart, so a near tie could go the other way at T=0.
In 400 of 400 answers at T=0 the text was that of a serve with `--prefix_reuse=0` (21 Dec 2026, both maps of checkpoint
1214: prompts of 24 to 66 tokens and a long one, behind long, short and longer requests, at 1M with one slot and with
two and at 64K with eight). Under BATCH every logit was bit-equal; in thin steps those that differed were drawn in the
other head form, at most 2.25 millionths apart. TP4_EXL3 (23 Dec 2026, 1214's 2.9 bpw map, layers 18 to 22 at K2, the
rest at K3): every layer and the cache bit-equal at 1, 2, 6 and 8 rows a step (2,061 positions); behind 2 to 64 kept
tokens all 109 answers were the cold serve's, at 512K with two slots and at 64K with eight, every logit bit-equal under
BATCH; in thin steps 81 of 2,060 were drawn in the other head form, at most 2.03 millionths apart.

**Use and interactions.** A kept prefix of fewer than 64 tokens was read in thin steps by a short request and in a chunk
by a longer one, and on TP4_FITQ a long prompt behind it took a different T=0 text after each (see `--prefix_reuse`). At
64, such a prompt is read with its own plan and gives its cold text whichever request the slot ran before. A short
prompt's drafts may still follow what the slot ran before, and with them its speed and the head form of a token. PP5 and
PP5_A4NX reuse any kept prefix, as v0.0.15 did: at 64 PP5 read the short kept prefixes of repeated prompts again (MIA's
24, 38 and 30 tokens), its first token at one stream went from 0.02 to 0.05-0.06 s and code at six streams from 489.9
to 351.2 tok/s, and its T=0 texts keep their bits behind a short kept prefix (lease reuse1, 21 Dec 2026: five prompts
of 20 to 35 tokens at T=0, each cold then twice again, gave the same text on all 30 sends at 64 and at 0, the repeats
reusing 18 to 34 tokens at 0 with first token 0.015-0.018 s; PP5_A4NX is unmeasured). The cost of 64 falls on short
repeated prompts: except on TP4_FITQ and TP4_EXL3, one whose kept prefix is under 64 tokens is read whole again, so on PP5 its first
token went from 0.015-0.018 s to 0.042-0.055 s (reuse1) and code at six streams from 489.9 to 351.2 tok/s. Behind a
long prompt it is the few kept tokens read again: about 0.04 s of a 17 s first token on 58,715 tokens (TP4_FITQ, queue5).

**Precision class:** sum order (cross-plan risk; see P). **Four-axis mapping:** PP5's and PP5_A4NX's axis bases, and with the latter PP5_FITQ2, give 0
on serve; no axis value sets it.

**Measured effect.** TP4_FITQ K3 (layout_k3 36127962), one session slot, T=0 (21 Dec 2026): a 58,715-token prompt behind
2 kept tokens gave three texts, one after a 1,207-token request, one after a 19-token one whatever its words, and the
cold one with `--prefix_reuse=0`, each the same every time. At 64 the four runs (two after each request) read it from 0
cached tokens and all gave the cold text; its first token came after 17.024 to 17.103 s, against 16.984 to 17.069 s
reusing the 2 tokens.


<a id="knob-prefix_reuse_exact"></a>

#### `--prefix_reuse_exact`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0 legacy;1 final-row repeat;2 cold-plan boundaries. **Default:** 0. **Commands:** serve. **Placement:** serve: mode0 legacy on admitted placements; nonzero TP4_EXL3 only.

**Mechanics.** Admit same-length cold-provenance prompt prefixes through repeat or cold-plan boundaries.

**Use and interactions.** Nonzero requires TP4_EXL3, ring_column_owners1, batch_thin_bits1, chunks_in_flight1, prefill_fast_plan0, prefill_chunk_rows0 and prefill_decode_rows0; multiple slots require prefill_first1 or prefill_order1/2. Namespace equality precedes numeric admission. Modes1/2 require known cold_prompt_count equal to this request length, no image and no imported snapshot. Kept tokens round down to an eight-token boundary. Mode1 additionally keeps exactly prompt_count-1 and not before decoder_from; mode2 calls the child-length cold-plan boundary helper and validates any fallback checkpoint. Ordinary reach lag is<=3968; otherwise only a valid checkpoint can reuse. Prefix_reuse0 disables reuse. Server open refuses any session_directory with exact mode1/2. No nonshrinking/growing stable1 or fork admission exists in this merged source (S main.c:935,1368; server.c:66-135,1232). Admission: G0; nonzero startup and cold-provenance gates in Interactions.

**Precision class:** same bits within the qualified cold recipe; target-form invariance required. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The `original_reference_serial_m1` exact strategy additionally inserts `0` for serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Merged raw/default0 retains legacy policy. P c52ce71 modes1/2 retain16cold+160warm+14stress and separate114coldABA/xc08 checkpoint proofs; Q final06 gpq05 closes its57request BATCH coldABA, not a fresh114matrix. main 5029986 mpqa2048/mpqb1024 passes full8/256 selected records06:15:58-06:19:13; fresh S8d6bb95 qualification is separate. No automatic axis selection or original-weight-equivalence claim. Unmerged P stable1 extension evidence is confined to its branch row (R&D logs, 4-5 Nov 2026; R&D log, 5 Nov 2026 06:23). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-cache_scope"></a>

#### `--cache_scope`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0 session;1 user;2 global. **Default:** 0. **Commands:** serve. **Placement:** serve: all admitted placements; explicit namespace policy.

**Mechanics.** Choose the namespace used for tokenizer, slot and snapshot reuse.

Native help describes the selected path as: `--cache_scope=0|1|2 (default 0: API user plus session/cache signals; 1: API user; 2: global)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** 0 SESSION combines authenticated user with every recognized body/metadata/session-header identity; absent/null/empty values add no signal. UTF-8 identity strings<=512bytes each and total<=8192bytes; invalid types/limits or repeated identity headers return400. 1 USER scopes by authenticated user only; 2 GLOBAL explicitly permits cross-user/session content reuse. Anonymous requests share user "-". Namespaces gate tokenizer/KV/snapshot matching and convey neither authorization nor stored-response semantics. Snapshot v5 binds the complete namespace on the opened descriptor; old unscopedv3 files remain untouched. No session_fork or automatic same-owner cloning is parsed by S (S main.c:937; server_cache.c:180; server_sessions.c:39,150,255; server.h:42). Admission: G0; namespace/snapshot/idle eligibility in Interactions.

**Precision class:** same bits; service and reuse eligibility policy. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Merged default0. Frozen Q gpq01 namespace112/112, final06 native/Responses and gpq05 cold controls pass within their epochs; the real-client gpq06 passes18Responses/17laterhits, not paired latency evidence. main 5029986 both-width references and one-slot two-user Chat/Responses smoke pass: each HTTP200/1905input/8output, equal content/reasoning, cache0 for both users. First pre-binary permission failure remains retained. Service policy orthogonal to all axes; no S axes/default change (R&D log, 5 Nov 2026 03:20,04:20,06:19,06:23). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-session_grace_seconds"></a>

#### `--session_grace_seconds`

**Type/range:** unsigned32 decimal scalar; parser 0..3600; semantic values: 0..3600. **Default:** 30. **Commands:** serve. **Placement:** serve: all admitted placements; idle-slot policy.

**Mechanics.** Prefer retaining a recently finished namespace when choosing an idle slot.

Native help describes the selected path as: `--session_grace_seconds=0..3600 (default 30; 0 disables affinity grace)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** CLI0..3600 seconds; default30, zero disables grace. Protection is a preference, never a reservation that stalls dispatch: if all free slots are protected one is still chosen. Only idle slots qualify; explicit-session affinity breaks equal-prefix ties without bypassing namespace/content/image/reach checks (S main.c:939; server.c:137-197; server.h:50,114). Admission: G0; namespace/snapshot/idle eligibility in Interactions.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Merged default30. Q namespace/affinity and merged smoke proofs are aggregate service-policy evidence; isolated latency/capacity effect unmeasured. Orthogonal to the four axes; no automatic mapping. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-image_allow_private"></a>

#### `--image_allow_private`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 0. **Commands:** serve. **Placement:** serve: all admitted placements; image URLs only.

**Mechanics.** 0 refuses an image URL whose destination is loopback, private, link-local, unique-local, shared, multicast, reserved, documentation (2001:db8::/32, 3fff::/20 and the IPv4 test nets), 6to4, the IETF protocol block 2001::/23 or an address mapped onto one of these; 1 admits every destination the server reaches, loopback included. Names resolve through `/usr/bin/getent`; each resolved address is checked, the connection pinned to a checked address, and every redirect (three at most) checked again.

**Use and interactions.** Set 1 only where every client may make the server fetch from its networks. Without effect under `--image_download=0`. Admission: G0.

**Precision class:** same bits; request admission policy. **Four-axis mapping:** no axis maps it; 0 on every axis.

**Measured effect.** None (an admission check). Source: `source/engine/input/image/image_fetch.c`.


<a id="knob-image_download"></a>

#### `--image_download`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 1. **Commands:** serve. **Placement:** serve: all admitted placements; image URLs only.

**Mechanics.** 1 downloads HTTP(S) image URLs on the image workers through `/usr/bin/curl` (public destinations unless `--image_allow_private=1`; eight seconds a request, three redirects, no proxy or client credentials). 0 refuses a request with an image URL by name before any work (400, `remote_image_url`), as v0.0.11-beta refused every image URL; data URLs and base64 sources are unaffected.

**Use and interactions.** New in v0.0.12-beta. Set 0 on a server that must make no outbound requests, or on a host without `/usr/bin/curl` and `/usr/bin/getent`. Admission: G0.

**Precision class:** same bits; request admission policy. **Four-axis mapping:** no axis maps it; 1 on every axis.

**Measured effect.** None (an admission check). Source: `source/engine/server/server.c`.


<a id="knob-image_tokens"></a>

#### `--image_tokens`

**Type/range:** unsigned32 decimal scalar; parser 64..1024. **Default:** 1024. **Commands:** serve. **Placement:** serve: the placements with an image encoder (PP5; a TP4 split of a map with `--tp_images=1`).

**Mechanics.** The most prompt tokens one image takes. An image whose grid would take more is resized to fit, aspect kept, by the model's own rule with this number in place of its 1,024 (`vision_max_n_token` of the official `image_processor.py`); smaller images are unchanged. A request asks for less on one image with `detail: low`; the smaller of the two applies.

**Use and interactions.** An image's encoder time and prompt share fall with its tokens: at 256 a 1,920 x 1,080 screenshot takes 233 tokens in place of 968. Fine print is lost with them. A session holds the encoded rows of at most 30 images its prompt has not passed yet; near 64 those are fewer rows than a step takes, and a prompt of more images is then read in steps that end where they do (up to v0.0.16-beta no image was that small). Images are part of a prompt's identity by their prepared size too, so a session kept or saved under another value is not reused for a prompt with images. Admission: G0.

**Precision class:** lossy below 1024 (the image is read at a lower resolution). **Four-axis mapping:** no axis maps it; 1024 on every axis.

**Measured effect.** Prompt tokens of one image at 1,024 / at 256 / with `detail: low`: 1,920 x 1,080 takes 968 / 233 / 192, 1,344 x 1,344 994 / 242 / 184, 1,080 x 2,400 947 / 244 / 202. First token of a picture of 224 tokens (`detail: low`) in 0.53 s on PP5, of 1,000 tokens (`detail: high`) in 3.32 s, both before [`--image_wide_blocks`](models/deepseek_v41_flash/SERVING.md#knob-image_wide_blocks); with it a picture of 1,344 pixels a side alone, 1,002 prompt tokens, takes 0.81 s, one of 546 pixels, 192 tokens, 0.20 s. Source: `source/models/deepseek_v41_flash/vision/ds41f_vision_processor.c`.


<a id="knob-image_encoder_by_fit"></a>

#### `--image_encoder_by_fit`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 1. **Commands:** serve. **Placement:** serve on PP5, PP5_A4NX and PP5_FITQ2; a TP4 split's plan puts its encoder on the CMP with the most room itself.

**Mechanics.** The image encoder takes 1.2 GiB beside the text layers of one card, and PP5's layouts give it card 0, the card that also holds every session's image rows ([`--image_session_rows`](#knob-image_session_rows)) and the embedding. With 1, a serve that asks for more sessions than fit so ([`--session_slots`](#knob-session_slots), `max` included) tries the encoder on every other card of the same kind and takes the one with which the most sessions fit, of equal ones the one with the most room left; the line `images: N session(s) of C tokens fit with the encoder on card K and R image rows a session` at the start names it, with the count without the choice. An encoded image's rows then go through host memory to card 0, whose embedding reads them as before. 0 leaves the encoder on the layout's card.

**Use and interactions.** Nothing moves where the sessions asked for fit already, where another card bounds them (six sessions of 1M on PP5's default layout), or with a layout of your own: [`--layout`](#knob-layout) keeps its `vision: card N`. The PRO 6000 is never chosen for it, for the encoder's bits differ there on large images. A saved session's folder ([`--session_directory`](#knob-session_directory)) does not follow the encoder's card: what a server saved with the encoder on one of these cards, sessions with images included, a server with it on another loads. The choice makes trial plans of the start's own fit and opens nothing. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** no axis maps it; 1 on every axis.

**Measured effect.** PP5's default layout, checkpoint 1214, sessions by the start's fit with `--image_session_rows=8192`, 0 -> 1: 512K 11 -> 12, 256K 17 -> 22, 128K 25 -> 31, 64K 32 -> 40; 1M 6 and 6. That is with 64,721 MiB free on card 0, 64,745 on the other CMPs and 97,047 on the PRO 6000, what a start with [`--kernel_stack_release=1`](#knob-kernel_stack_release) reads where nothing else runs on the cards. Started on the reference machine at 128K with `--session_slots=max` (22 Dec 2026): 25 -> 31 sessions. The encoder gives the same bytes on each of the four CMPs, at 1,120 and at 1,344 pixels a side, and prompts of one and of 20 such images the same tokens and logits. On a quiet machine (lease r18, 22 Dec 2026), first token of a prompt with one image of 1,344 pixels: 0.77 s with either; with 20 of them (19,924 tokens): 10.7 s with the encoder on card 0, 10.8 with it on card 3. A text stream that runs alone at 196 tok/s runs at 178 tok/s beside one such image with the encoder on card 0 and at 181 to 183 with it on card 3, its longest pause 41 ms and 40 to 43 ms (28 alone); beside the prompt of 20 at 171 and 180 tok/s, 41 and 37 ms (one run each). Source: `source/engine/runtime/placement/session_fit.c`.


<a id="knob-image_session_rows"></a>

#### `--image_session_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..8192; other than 0 at least `--wide_rows` + 3,072 (at most 8,192), else the start is refused. **Default:** 0. **Commands:** serve. **Placement:** serve on every split with an image encoder.

**Mechanics.** A session keeps the rows of its prompt's images on the card that holds the embedding, 10 KiB a row, in a window: images whose tokens were all read make room for the next ones, which are encoded when the prompt's next step could reach one that is not there. 8,192 rows (80 MiB) hold eight images of the most tokens. With 0 a layer split gives each session 8,192 rows, unless smaller windows let more of the sessions fit that [`--session_slots`](#knob-session_slots) asks for; then it gives as many as those sessions leave room for, and the start's `images:` line names them. A TP split keeps a window on every card and takes the least. N gives every session N rows.

**Use and interactions.** The least holds every image one step can reach (the one its first row lies in, those that begin in its rows, and the end of the window an image does not fit), so no step ends sooner than with 8,192 rows: a smaller window changes how often a prompt stops for new images, not its steps. Only a prompt with more images than its window holds stops more often. The choice is made together with [`--image_encoder_by_fit`](#knob-image_encoder_by_fit): 8,192 rows with the encoder on either card first, smaller windows only for a session more. A saved session holds no image rows, so its folder does not follow the window. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** no axis maps it; 0 on every axis.

**Measured effect.** A prompt of 20 images of 1,000 tokens each, in steps of 1,024 rows, stops for new images 3 times at 8,192 rows, 5 times at 5,120 and 7 times at 4,096, the first time included; each stop waits for the prompt's steps in flight (counted by `ds41f_step_images_test`). PP5's default layout, checkpoint 1214, sessions by the start's fit, 8192 -> 0: 256K 22 -> 23 (7,168 rows each), 128K 31 -> 40 and 64K 40 -> 54 (4,096 rows); 1M 6 and 6, 512K 12 and 12, with the free memory named at [`--image_encoder_by_fit`](#knob-image_encoder_by_fit). The last session needs nearly all of it: 48 MiB less a card give 39 of 128K and 72 MiB less 53 of 64K. v0.0.18-beta's executable, started with `--session_slots=max` (23 Dec 2026), holds 12 sessions of 512K, 23 of 256K, 40 of 128K and 54 of 64K, v0.0.17-beta's 11, 17, 25 and 32; each start answered. Started on the reference machine at 128K with `--session_slots=max` (22 Dec 2026): 31 -> 40 sessions, and the price on a quiet machine: the first token of a prompt of 20 images of 1,344 pixels (19,924 tokens) comes after 11.5 s in place of 10.8; with one image it stays at 0.77 s, a text stream beside either keeps its speed (181 to 183 and 180 tok/s), and all tokens and logits are the same. Source: `source/engine/runtime/placement/session_fit.c`.


<a id="knob-image_queue"></a>

#### `--image_queue`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 1. **Commands:** serve. **Placement:** serve on PP5, PP5_A4NX and PP5_FITQ2; a TP4 split's steps take every card at once, so its images keep their turns.

**Mechanics.** An image is 32 layers of the encoder on one card, about 0.2 s of work. With 1 that card gets a queue of its own for images: an image's patches, its layers and the way of its rows to card 0 are queued as one chain, and the server goes on with the steps of other prompts and of decoders and looks now and then whether the chain has ended. Then the prompt's record on card 0 is written, and its own rows are read as before. Images of several prompts are encoded one at a time, the prompts in turn. The queue goes ahead of a prompt's chunks on the encoder's card and behind a decoder's steps. With 0 each layer is a turn between the steps, and each turn first waits until every step in flight has landed: beside a prompt that is read an image then waits 32 times for a whole pipeline.

**Use and interactions.** A prompt's images still wait for that prompt's own steps in flight, whose rows read the window an image is written to ([`--image_session_rows`](#knob-image_session_rows)), and its steps wait for its images. A request that is cancelled ends at once; its image runs to its end and is dropped, and until then the session takes no new request's images. A session's record on card 0 is written through the same staging memory as an image: so the first step of a request whose session's last request had images, or whose own images all lie in the prefix it keeps, also waits, for at most one image of each other session. No other prompt waits for an image, and no decoder. Either value works with the encoder on every card [`--image_encoder_by_fit`](#knob-image_encoder_by_fit) may choose. 0 is for comparison. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** no axis maps it; 1 on every axis.

**Measured effect.** PP5 R5, a picture of 1,344 by 1,344 pixels (1,006 tokens) and a cold prompt of 53,862 tokens, checkpoint 1214, 22 December 2026; the encoder is on card 0 at 1M and on card 3 at 512K. First tokens in seconds, `--image_queue=0` -> `1`:

| Sent | 1M, six sessions | 512K, twelve sessions |
|---|---|---|
| The picture alone | 0.86 -> 0.89 | 0.89 -> 0.89 |
| The prompt alone | 9.9 -> 9.9 | 10.0 -> 10.0 |
| The prompt, the picture 3 s later | picture 14.0 -> 4.0, prompt 17.4 -> 10.5 | picture 14.1 -> 3.9, prompt 17.5 -> 10.3 |
| The picture, the prompt 0.1 s later | picture 17.9 -> 4.2, prompt 18.6 -> 10.5 | picture 17.9 -> 4.1, prompt 18.7 -> 10.3 |
| The prompt, two pictures of two users 3 s later | pictures 15.5 and 16.8 -> 2.6 and 4.2, prompt 19.2 -> 11.2 | pictures 15.5 and 16.8 -> 2.2 and 3.6, prompt 19.2 -> 10.6 |

A session that decodes beside a picture loses nothing: at 1M its 627 tokens end after 4.26 -> 4.18 s, the picture sent after 3 s has its first token 1.32 -> 1.04 s later and its answer of 54 tokens ends after 4.69 -> 4.43 s (at 145 -> 137 tok/s, since it now begins while the other session still decodes). The largest gap between two tokens is 73 ms with either value, and 80 to 81 ms with five sessions at 1M. The same texts in every arm; as many sessions fit at 1M, 512K, 256K, 128K and 64K. About 2 s of the picture's 4 are its own prompt's: its last steps take turns with the long prompt's chunks, as those of a short text do (875 tokens sent 3 s behind the same prompt: 2.8 s). With one layer queued ahead instead of the whole image the picture behind the long prompt takes 7.4 s, and beside one decoder 1.53 s, whose 627 tokens then end after 4.06 s; its largest gap is no shorter. Source: `source/engine/runtime/step/step_images.c`.


<a id="knob-image_prefix"></a>

#### `--image_prefix`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 1; on TP4_EXL3, TP4_A4NX and TP4_PRO 0. **Commands:** serve. **Placement:** serve: the placements with an image encoder (PP5; a TP4 split of a map with `--tp_images=1`).

**Mechanics.** 1 compares a prompt with images against a held session image by image: the tokens before the first image that session does not hold are kept, its earlier images included. 0 compares it with all its images at once, as v0.0.16-beta did: one more, one fewer or another image and nothing of that session is kept, and the prompt shares no beginning with others ([`--shared_prefix_tokens`](#knob-shared_prefix_tokens)). Prompts without images are the same with both.

**Use and interactions.** A conversation that gets a screenshot a turn needs 1: with 0 every turn encodes all its images again. On TP4_FITQ a kept prefix with images moves the logits against a cold read as a kept prefix of text does (below). TP4_EXL3, TP4_A4NX and TP4_PRO are not measured and stay at 0; `--image_prefix=1` turns it on there. [`--prefix_reuse`](#knob-prefix_reuse) and [`--prefix_reuse_tokens`](#knob-prefix_reuse_tokens) apply as for text. Admission: G0.

**Precision class:** as a kept prefix of text (`--prefix_reuse`). **Four-axis mapping:** no axis maps it; the split's default on every axis.

**Measured effect.** One conversation, a new screenshot of 1,000 prompt tokens in each turn, 7,339 tokens at turn 6, first token of turns 1 to 6 (before `--image_wide_blocks`): PP5 3.32, 3.42, 3.54, 3.65, 3.80, 3.90 s, v0.0.16-beta 3.83, 6.84, 9.79, 12.78, 15.74, 18.96 s; TP4_FITQ (K3) 3.42, 3.55, 3.67, 3.78, 3.91, 4.03 s, v0.0.16-beta 3.92, 7.06, 10.18, 13.27, 16.32, 19.32 s. PP5's tokens and printed logits equal those of cold reads.

On TP4_FITQ (K3) the same conversation was read turn by turn and each of its prompts cold, and so was one of text alone, each screenshot as as many tokens of text, by v0.0.16's code (22 Dec 2026, one session slot, temperature 0, turns 1 to 6; the difference between the two reads at each drawn token):

| | Images, `--image_prefix=1` | Text alone, v0.0.16-beta's code |
|---|---:|---:|
| Drawn tokens, all the same as cold | 212 of 212 | 224 of 224 |
| Drawn token's logit: mean, median, 95 of 100, largest | 0.223, 0.141, 0.569, 4.943 | 0.203, 0.138, 0.515, 1.750 |
| First to second token's distance: mean, largest | 0.197, 1.188 | 0.207, 1.068 |
| Largest change of a drawn token's log probability | 0.00002 | 0.026 |

The largest logit move is one token's, the last digit of `4817` in turn 1 (71.20 against 66.26). The second token's logit moves with it (57.33 against 51.98), so its probability is 0.999998 in both reads: at that place the level all logits share lies between the two it takes elsewhere, about 30 and about 205, and the next largest move is 1.083. First token at turn 6 in that run, with an earlier form of `--image_wide_blocks`: 2.04 s, cold 7.44 s. Source: `source/engine/input/image/request_images.c`, `source/engine/cli/cli_placement.c`.


<a id="knob-session_save_tokens"></a>

#### `--session_save_tokens`

**Type/range:** unsigned32 decimal scalar; parser 1..1048576; semantic values: 1..1048576. **Default:** 1024 when omitted; explicit CLI0 is refused (server API zero-initialization is a separate convention). **Commands:** serve. **Placement:** serve: configured eligible snapshot store on admitted placements.

**Mechanics.** Require this many processed tokens absent from a snapshot before saving.

Native help describes the selected path as: `--session_save_tokens=N (default 1024)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** CLI1..1048576; default1024. API zero selects1024 but is not a CLI spelling. With a session directory, eviction/idle/shutdown saves require at least this many processed-minus-saved tokens; a continuing same-namespace prefix also checks the discarded unsaved suffix. Snapshot v5, namespace, image and engine state eligibility remain; this knob cannot enable a directory with prefix_reuse0 or exact reuse1/2 (S main.c:941; server.c:1232; server_sessions.c:407-423,616-654; server.h:111). Admission: G0; namespace/snapshot/idle eligibility in Interactions.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Merged default1024. Snapshot and namespace correctness proofs do not supply an isolated performance result; no automatic axes mapping. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-session_load_tokens"></a>

#### `--session_load_tokens`

**Type/range:** unsigned32 decimal scalar; parser 1..1048576; semantic values: 1..1048576. **Default:** 256 when omitted; explicit CLI0 is refused. **Commands:** serve. **Placement:** serve: configured eligible snapshot store on admitted placements.

**Mechanics.** Require this much reusable-token gain before loading a snapshot.

Native help describes the selected path as: `--session_load_tokens=N (default 256)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** CLI1..1048576; default256. API zero selects256 but is not a CLI spelling. Select only a namespace/image-compatible valid snapshot that keeps more than the current slot and gains>=this threshold. Complete opened-file v5 header/token/namespace and engine load checks remain. Session directory requires prefix_reuse1 and exact reuse0 (S main.c:943; server.c:1232; server_sessions.c:255-286,423-445; server.h:112). Admission: G0; namespace/snapshot/idle eligibility in Interactions.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Merged default256. Version/namespace/replacement correctness gates do not measure an isolated latency or throughput gain; no automatic axes mapping. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-shared_prefix_tokens"></a>

#### `--shared_prefix_tokens`

**Type/range:** 0..the model's context; 0 is off. **Default:** 0. **Commands:** serve. **Placement:** every split with
front steps, with a `--session_directory`; inert without one.

**Mechanics.** Agents often begin with the same instructions and tools. Where a prompt and others the server knows (they
wait, run, lie in a session slot or in the session directory) begin with the same tokens, at least this many, that
beginning runs once and is saved like a session; the prompt goes on from it in its slot and every other loads it.

- **Who shares:** only prompts of one cache namespace, see `--cache_scope`. At its default (0) nothing passes between
  API users, neither tokens nor waiting times nor `cached_tokens`; sessions of one user that send a session identity are
  apart too. `--cache_scope=1` shares among one user's sessions, `--cache_scope=2` among all users. Choose 2 only where
  users may learn that another sent the same beginning.
- **Images:** a prompt with images shares what stands before its first one.
- **Where the beginning ends:** at the place that spares most, its tokens times the prompts that share them. It runs in
  the steps of the prompt's own cold run, and ends where the cold runs of the prompts that wait for it have a wide
  chunk's end too. So it ends at least a cone and its margin before the end of each (6,381 tokens on
  DeepSeek-V4.1-Flash); a prompt runs those itself.
- **Who waits:** a prompt whose beginning is on its way for another waits for that, instead of computing it again, and
  before its slot saves the session it drops (v0.0.16: before, a prompt whose slot saved first ran a beginning of its
  own). Other prompts, the same user's too, are not held up.
- **The first of its kind** runs whole, as before: nothing shares its beginning yet.
- **Use a RAM file system** (`--session_directory=/dev/shm/...`) or an NVMe disk: loading a beginning takes milliseconds
  there.
- **Not shared:** prompts whose slot already keeps this many tokens, and servers with
  `--prefill_prefix_stable` or `--prefix_reuse_exact`.

`usage.prompt_tokens_details.cached_tokens` counts a beginning only for the prompts that load it. In
`GET /v1/anemone/stats` (for `--stats_users`), `shared_prefixes` counts the beginnings run once and
`shared_prefix_waits` the requests that waited for one. `prefix_lost_requests` and `prefix_lost_tokens`
count the prompts that began cold though an idle slot of their namespace had run more than 3,968 of their first
tokens, and those tokens (its session went on too far behind them); a server that counted any says so when it stops.
Under `--prefill_prefix_stable` and `--prefix_reuse_exact`, which read a prompt cold for its bits' sake, they stay 0.

**Precision class:** on PP5, same bits as the cold prompt's own steps. A later prompt too short for that cut, or one that
meets the beginning in a slot or the session directory at another place, has the class of `--prefix_reuse` (sum order);
on the TP splits, so does every prompt that loads a beginning (measured on TP4_FITQ, below).
**Four-axis mapping:** none.

**Measured effect.** 21 Dec 2026, v0.0.16 (the wait before a slot saves included). Prompts of 22,191 and 22,192
tokens with a 21K beginning, sent together, each session its own identity, `--cache_scope=1`, at 4096 against 0 in the
same run, first token (s):

| Split, sessions | 2 | 3 | 4 |
|---|---|---|---|
| PP5, 6 slots | 8.915, 10.258 (9.518, 9.574) | 9.772, 12.236, 12.281 (13.415..13.544) | 10.241, 14.743, 14.803, 14.865 (19.184..19.369) |
| TP4_FITQ K3, 2 slots | 15.735, 15.827 (15.659, 15.732) | 10.979, 11.069, 13.361 (15.746, 15.818, 18.119) | 10.998, 11.091, 15.006, 15.080 (15.751..19.798) |

TP4_FITQ K3 is the map layout_k3 (36127962) at `--wide_rows=512 --exl3_expert_rotation=2`; there the third and fourth
prompts also wait for a slot. At 2 sessions the second runs a beginning that nobody loads. The next turns take as
long in both arms, and every text equals the one at 0. Bits: three prompts of 25,289, 25,428 and 25,566 tokens, the
third loading 18,880 shared tokens. On PP5 all three saved sessions equal the cold runs' bytes (0 of 191,916 4 KiB
blocks differ). On TP4_FITQ K3 the two cold ones do too, but the one that loaded differs in 38,104 of 64,080 blocks,
although its answer is the same.


<a id="knob-session_idle_save_seconds"></a>

#### `--session_idle_save_seconds`

**Type/range:** unsigned32 decimal scalar; parser 1..86400; semantic values: 1..86400. **Default:** 120 when omitted; explicit CLI0 is refused. **Commands:** serve. **Placement:** serve: configured eligible snapshot store on admitted placements.

**Mechanics.** Wait this long without work before starting an eligible idle snapshot save.

Native help describes the selected path as: `--session_idle_save_seconds=1..86400 (default 120)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** CLI1..86400 seconds; default120. API zero selects120 but is not a CLI spelling. Idle saving requires store present, healthy engine, no queued or active commands and a slot meeting session_save_tokens; then saves one eligible slot at a time. Shutdown saving uses its separate drain path and does not wait this idle timer. Directory requires prefix_reuse1 and exact reuse0 (S main.c:945; server_sessions.c:616-654; server.h:113-115). Admission: G0; namespace/snapshot/idle eligibility in Interactions.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Merged default120. No isolated snapshot-I/O/performance measurement or automatic axes mapping. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-session_file_limit_seconds"></a>

#### `--session_file_limit_seconds`

**Type/range:** unsigned32 decimal scalar; parser 1..3600. **Default:** 10. **Commands:** serve. **Placement:** serve: configured eligible snapshot store on admitted placements.

**Mechanics.** How long a session's file may move no byte before the server gives it up. The other sessions' tokens go on while a file moves: the disk's reads and writes go on beside their steps, up to 256 MiB ahead of the cards or behind them, and the copies between the cards and that memory take turns with the steps. The steps' turn ends with the first that lands and those in flight behind it; the file's takes what the disk has ready, at most 40 ms. So no token waits for a disk or for a whole file, also not when a file is given up. A slow disk that moves never reaches the limit. One that does not answer at all does: a load is then a miss (the prompt is computed, the file stays), a save leaves its session unsaved in its slot.

**Use and interactions.** After a limit the server prints `server: the session folder … did not answer for 10 s`, and saves and loads nothing until the folder answers. It asks with a small file it writes to the disk and removes, after 1 s, then after twice as long each time in a row, up to 64 s, and prints `server: the session folder answers again`. Sessions unsaved until then are saved as before; one whose file is written whole after all, only after its limit, counts as saved and is not written again. At the server's end the unsaved sessions are saved one after the other. When a save gets no answer, the server asks the folder again after 1 s, then after 2 s, and goes on with the next session once it answers; the session that got none is tried again behind the others. After three such saves in a row, or when the small file gets no answer either, it leaves the folder and prints `server: the session folder does not answer: sessions not saved, their last tokens lost:` and their number. So the end waits at most about 33 s without progress at the default limit: allow the service that long to stop. The engine keeps what a held disk may still write to: at most two such moves, 256 MiB of page-locked memory and eight threads each, however many requests come, and the store one thread. The memory of the next move, 256 MiB too, is there from the server's start.

A network folder keeps what was written and sends it when the file is synced or closed. On NFS, SMB, 9P and Ceph the engine therefore syncs the file behind each piece of 4 MiB, eight at once, and each sync that returns counts as progress: a save takes as long as the network needs, and reaches the limit only below about 3.4 MB/s at the default. No such folder was measured. A FUSE folder (sshfs, mounts of object stores) is not synced so, as some of them send the whole file again at each sync: there the close may be one step that moves no byte the server sees and lasts as long as the network needs for the whole file (2.65 GB at 1 Gbit/s: about 21 s), so set the limit higher than that. A request that takes the slot of a session not saved yet waits until that session is written, on a network folder for as long as the network needs (2.65 GB at 1 Gbit/s: about 21 s, computed), and so does every other request that needs a save or a load meanwhile. A folder that says at a sync or at the close that it has no room fails the save: the file goes, the session stays in its slot. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** no axis maps it.

**Measured effect.** PP5 with the original weights, two slots of 1M, 22 Dec 2026, a build whose file moves in one go against this one (before -> now). One session streams 1,500 tokens while another session's file is loaded, three loads each:

| File | Longest pause of the stream, each load | First token of the returning session, median |
|---|---|---|
| 1.15 GB (about 300,000 tokens) | 143.7, 140.8, 140.4 -> 63.9, 58.3, 62.5 ms | 0.208 -> 0.291 s |
| 2.65 GB (about 770,000 tokens) | 307.1, 312.6, 313.6 -> 80.2, 77.2, 75.4 ms | 0.401 -> 0.530 s |

So the stream pauses less, 80.2 ms at the longest in one of the three loads of the larger file, and the session that comes back waits longer for its first token. A larger file costs both of them more; none above 2.65 GB was measured. Whole saves beside the stream, two each: 118.0 and 116.5 -> 139.3 and 152.3 ms for 1.15 GB, 279.0 and 279.6 -> 376.3 and 325.9 ms for 2.65 GB; the longest pause in those requests, which load a file too, 298.1 to 322.0 -> 63.8 to 77.5 ms. With nothing beside it a load is faster than before: 122.5 -> 95.8 ms for 1.15 GB, 299.3 -> 228.5 ms for 2.65 GB, one load each.

TP4_FITQ on the K3 map (`layout_k3`, digest 36127962), the original weights, `--session_slots=2 --exl3_expert_rotation=3 --wide_rows=1024`, the same two builds on the same day, a stream of 900 tokens, three loads each:

| File | Longest pause of the stream, each load | First token of the returning session, median |
|---|---|---|
| 1.13 to 1.15 GB (about 300,000 tokens) | 189.7, 185.5, 187.8 -> 59.6, 59.1, 58.8 ms | 0.267 -> 0.339 s |
| 1.77 to 1.79 GB (about 500,000 tokens) | 287.8, 283.9, 285.8 -> 60.7, 71.9, 59.8 ms | 0.380 -> 0.506 s |

Whole saves beside that stream, two each: 178.3 and 188.1 -> 248.3 and 249.9 ms for 1.14 to 1.16 GB, 285.7 and 292.5 -> 390.2 and 391.0 ms for 1.78 to 1.80 GB. The longest pause in those requests, each a new prompt of 351 tokens too, 192.7 to 307.0 -> 119.2 to 121.4 ms; the same prompts without a save pause the stream for 118.3 to 124.8 ms. With nothing beside it a load takes as long as before: 177.0 -> 176.2 ms and 271.9 -> 271.7 ms, one load each. No other map and no larger file was measured on TP4_FITQ. Source: `source/engine/runtime/step/step_snapshot.c`, `source/engine/runtime/scheduler/scheduler_sessions.c`, `source/engine/server/server_folder.c`.


<a id="knob-driver_call_limit_seconds"></a>

#### `--driver_call_limit_seconds`

**Type/range:** unsigned32 decimal scalar; parser 0..3600. **Default:** 120. **Commands:** serve. **Placement:** serve: all admitted placements.

**Mechanics.** How long one call of the card driver may take before the server ends itself; 0 never ends it. A card that hangs can hold a launch inside the driver. The thread that made it is then lost, with everything that waits for it. Where a step pipeline's threads launch the steps (`--pipeline_steps` above 1), the engine in most cases fails after 10 seconds or little more and ends each open answer with an error, but it cannot give that card back. Where a prompt is being read and the lost launch keeps the card's lock, the engine does not fail and the answers stay open until the process ends. Elsewhere, and so on every BATCH server, the lost thread is the one that runs the engine: no request ends any more, with an answer or an error. A thread of the server therefore looks at the cards' calls once a second. Where one call is still the same after this many looks in a row, the process writes a line for each card with such a call on stderr and ends with **exit status 3**:

```text
cuda: card 2 (0000:c1:00.0): cuLaunchKernel of ds41f_router_entry has not returned for 120 s; its last work: a step, 1024 rows
a driver call that does not return: the process ends, its cards' work and open sessions with it
```

A step graph is named as `cuGraphLaunch of a step graph`. Answers that are still open break off without an error event, and sessions that are not saved are lost. A service manager with `Restart=on-failure` (INSTALL.md) starts the server again.

**Use and interactions.** The watch takes calls from the end of the start (the line with the port) until SIGINT, SIGTERM or the engine's failure, for a start and an end have calls that rightly take minutes. A call that is open then it still counts to the limit, from the call's begin: a card that hangs already does not hold the server's end, and with the default the line and status 3 come before the SIGALRM that ends the process 120 seconds after an engine's failure. That alarm alone ends it with 0 or with a limit much above the default. A call that begins to hang after the signal, while the last answers and saves end, counts as soon as the server's run is over: with a step pipeline after about 10 seconds, without one after up to about 10 minutes. Only a call that begins behind the run, as the cards are given back, is not counted: after an engine's failure SIGALRM ends the process; after a healthy stop such a call holds it until a second signal, or until the service manager's limit (`TimeoutStopSec`). Looks are counted, not time: a server on PP5 that was stopped with every thread (SIGSTOP, a frozen control group, a debugger) goes on. On a TP split the cards wait for each other by their own clock, 5 billion cycles: a stop of more than about 2 seconds in the middle of a step can end in a device error there, and that is final for the engine. Give 0 where a debugger holds single threads, or where a tool such as ncu or a sanitizer makes one launch take minutes. The page-locking of host memory is not watched. A launch into a card's full queue also waits inside the driver and is no fault; the limit is twelve times the 10 seconds after which a card whose steps have not moved fails the engine.

**Precision class:** same bits. **Four-axis mapping:** no axis maps it.

**Measured effect.** Not measured on its own. Before each driver call its name is stored, a few writes to memory without a lock, a clock or a system call.

<a id="knob-session_directory_mib"></a>

#### `--session_directory_mib`

**Type/range:** unsigned32 decimal scalar; parser 1..4294967295. **Default:** 262144 (256 GiB). **Commands:** serve. **Placement:** serve: configured eligible snapshot store on admitted placements.

**Mechanics.** Bound a session directory's snapshots to this many MiB. The bound counts for one identity's folder, not
for the whole directory (`--session_directory`), and a folder indexes at most 64 snapshots. While there is room a
snapshot goes only when a newer one serves all that it serves (a session of up to 3,968 tokens keeps its newest). A
longer session leaves one per save: an earlier one alone serves a turn that is begun again from there.
**A full folder:** the store writes a new snapshot whole, then removes others until bound and index hold (the new one
stays even alone), in this order:

1. files that the server could not read at its start (past the bound only), then snapshots whose load failed;
2. earlier snapshots of a session that has a longer one, whatever pictures came since; a beginning that two sessions go
   on from is not one of them;
3. the least recently used, as within 1 and 2.

A snapshot that a waiting request is about to load is spared: it goes for the index only when there is no other, and
past the bound it stays until the next save behind that load, or behind the request's own end. What is past the
bound when a save begins, the first after a restart too, goes before its file is written, in the same order. So a long
session makes room out of its own earlier snapshots before any other session's goes. After a restart a
session's earlier snapshots count as such from its next save on, and the snapshots found count as used when their files
were written (of one time: in the order of their names), because no file says when it was last loaded. One snapshot
stays even when it alone is past the bound. So a folder holds at most the bound or one snapshot, whichever is larger,
plus the snapshot being written and those spared: its disk needs room for these. A directory that served two
checkpoints can hold twice that. Files longer than the server's context stay and are not counted. With
`--session_pool=elastic`, a `--session_directory` on a RAM file system (/dev/shm) makes this the host-RAM bound of the
spill that saves an idle session before the pool takes its reserve back.

Native help describes the selected path as: `--session_directory_mib=N (default 262144: the snapshots' most MiB, the least needed go)`.

**Precision class:** same bits. **Four-axis mapping:** explicit, no axis value. **Measured effect:** none of its own
(R&D, 14 Dec 2026: the cap of the spill tiers' reclaim arms).


<a id="knob-session_directory"></a>

#### `--session_directory`

**Type/range:** text/enum; path. **Default:** none **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Persist eligible session snapshots in this directory (requires prefix_reuse=1).

A saved session holds the model's state, so only a server that computes the same bits may load it. Each server keeps
its sessions in `<directory>/v5/<identity>/`; the server prints that folder and the number of sessions in it when it
starts. The directory and the server's folders in it must belong to the server's user, and nobody else may write them
(`chmod go-w`). A start checks the directory and its `v5` folder before it reads the weights. The `<identity>` folder,
whose name comes from the weights' digest, is made and checked only after them, so a start that it refuses has read
the weights first. The identity is a 64-bit hash of:

- the weights: the pack's header digest, which covers the digest of every extent. On a split that runs from an EXL3
  map (TP4_EXL3, TP4_A4NX, TP4_FITQ, PP5_A4NX) it is the map's, which covers the expert files and the pack's parts
  the map uses;
- the tokenizer's tables;
- the arithmetic: the split's recipe, the layers the native PRO computes, the state's width, the linear profile and
  order, the CMP order, and every model knob whose precision class is not the same bits on every split;
- on a TP split and with `--cmp_order=relaxed`: the knobs that choose a prompt's chunks and the steps' rows, because
  the sums there follow them;
- whether a prompt's chunks keep steps of their own (`--prefill_prompt_chunks`).

Context length, draft and storage knobs are not part of it, nor are slots and scheduling on PP5, nor the image encoder's
card and the sessions' windows of image rows ([`--image_encoder_by_fit`](#knob-image_encoder_by_fit),
[`--image_session_rows`](#knob-image_session_rows)). Change those and the sessions still load. A server with a shorter context leaves the sessions that are too long for it on disk. On a TP split
without `--batch_rows`, the prefill scheduling knobs choose the prompt's chunks, so they choose another folder. One slot
or several keep one folder: the decode-round cap that several slots take by default is the wide rows, which no chunk
exceeds, so it counts as no cap, and one slot takes `--prefill_prompt_chunks=1` as several do. On TP4_FITQ and TP4_EXL3
another context length or number of slots may also take another rung of the fit ladder, or BATCH in place of thin steps,
with other chunks (on TP4_FITQ also another expert rotation), and so another folder: the lines a start prints name its
rung, its kind of step and its rows.

A pipeline's cuts ([`--layout`](#knob-layout), or the ones a default takes) count only by the layers the PRO holds, as
its arithmetic is its own: cuts that move layers from one CMP card to another keep the folder and its sessions; cuts that
move a layer on or off the PRO take another. Nothing is refused then: the prompts are read again, and the other folder
stays on the disk, unread, until you remove it. The start prints the folder in use (`server: sessions in
<directory>/v5/<identity>: N saved`), so the others under `v5` are those of other cuts, weights or knobs: go back to
them with the words you had, or remove them as below.

A new release may take another folder too, and then computes those sessions again. In v0.0.17 every TP4_FITQ start does:
its prompts' expert products run over INT8 planes by default
([`--fitq_prefill_form=1`](models/deepseek_v41_flash/SERVING.md#knob-fitq_prefill_form)), which gives other bits. With
`--fitq_prefill_form=0`, v0.0.16's products, a start goes on from v0.0.16's folder, but for those of the table: the
memory v0.0.17 frees on each card ([`--kernel_stack_release`](#knob-kernel_stack_release),
[`--fitq_layer_input_scales`](models/deepseek_v41_flash/SERVING.md#knob-fitq_layer_input_scales)) or the elastic pool's
fit ladder ([`--session_pool`](#knob-session_pool)) gives them other chunk rows, BATCH's steps or another expert rotation
(checkpoint 1214's K3 and hybrid maps at `--session_slots=max` unless a count is given; host fit on the reference
machine, contexts of 32K to 1M):

| Start | Static pool | `--session_pool=elastic` |
| --- | --- | --- |
| default, and with `--focus=prefill` | 1M (2,048-row chunks before, BATCH at 1,024 rows now) and 64K (1,024 before, 2,048 now) on both maps, 128K on the hybrid map (2,048 before, 1,024 now) | 256K on both maps, 1M on the K3 map, 128K on the hybrid map (1,024 before, 2,048 now) |
| `--focus=decode` | 64K on both maps, 256K on the K3 map | 256K and 128K on both maps |
| `--concurrency=single` | none | 1M and 512K on both maps (2,048 before, 1,024 now) |
| `--concurrency=multiple` | 1M on both maps, 256K on the K3 map | 1M on both maps |
| `--session_slots=1` or `2` | 512K with 1 (no rotation now), 1M with 2 (BATCH now), on both maps | none |

Words that keep v0.0.16's folder for them in v0.0.17, each with `--fitq_prefill_form=0`: at 1M on the static pool
`--concurrency=single`, which is v0.0.16's default start there (one session, 2,048-row chunks), and v0.0.16's thin steps
with `--session_slots=2`; on the elastic pool with `--concurrency=single`, `--exl3_expert_rotation=3 --wide_rows=2048`;
for every other start of the table but `--concurrency=multiple` at 1M on the elastic pool,
`--kernel_stack_release=0 --fitq_layer_input_scales=0`. v0.0.18 frees other memory too, so in it the last two words no
longer lead there: give the start's rows, kind of step and rotation instead, `--wide_rows`, `--concurrency=single` or
`--concurrency=multiple` and `--exl3_expert_rotation`, as v0.0.16's start printed them. PP5 keeps its folder. v0.0.16 did the same to every TP serve
of v0.0.15 but TP4_PRO's with several slots.

Remove the folders that no start of the release in use prints, by hand, once every server on the directory runs that
release and has printed its own: nothing else reads them.

On TP4_FITQ v0.0.18 goes on from v0.0.17's folder, but for the starts below: the memory it frees on each card (no
scratch for EXL3 experts that no layer runs) gives them more sessions, wider chunks or the other kind of step. The words
of the last column, beside the start's own, keep v0.0.17's folder with at least as many sessions (checkpoint 1214's K3
and hybrid maps at `--session_slots=max` unless a count is given; host fit on the reference machine at 32K, 64K, 128K,
256K, 512K, 768K and 1M, the default also at 24K, 28K, 30K, 31K and 33K):

| Start | Pool | Where, and what it runs now | Words that keep v0.0.17's folder |
| --- | --- | --- | --- |
| default, and with `--focus=prefill` | static | 30K and 31K on both maps, 24K and 28K on the hybrid map, 32K and 33K on the K3 map: 10 to 12 sessions as thin steps, BATCH's 8 before | `--concurrency=multiple --wide_rows=2048` |
| the same | static | 768K on the hybrid map: 2 sessions as thin steps, BATCH's 2 before | `--concurrency=multiple --wide_rows=2048` |
| the same | elastic | 1M on the hybrid map: 2,048-row chunks, 1,024 before | `--concurrency=multiple` |
| `--focus=decode`, also with `--concurrency=single` | static | 1M on both maps: 2,048-row chunks, 1,024 before | `--wide_rows=1024` |
| `--focus=decode` | static | 768K on both maps: BATCH's 2 sessions at 1,024-row chunks, 1 at 2,048 rows before | `--concurrency=single` |
| `--focus=decode` | static | 512K on both maps: 3 sessions (K3) or 2,048-row chunks (hybrid) | `--session_slots=2 --wide_rows=1024` |
| `--focus=decode` | static | 256K on the hybrid map: 5 sessions, 4 before | `--session_slots=4 --wide_rows=1024` |
| `--focus=decode` | elastic | 512K on both maps and 768K on the K3 map: 9 and 12 (K3) or 13 (hybrid) sessions as thin steps, BATCH's 8 before | `--concurrency=multiple` |
| `--focus=decode` | elastic | 1M on the hybrid map: 10 sessions at 512-row chunks without the expert rotation, 6 at 1,024 rows before, so a cold prompt is read more slowly | `--concurrency=single` (7 sessions) |
| `--concurrency=multiple`, also with `--focus=decode` | static | 512K on both maps: 4 sessions, 2 before | `--session_slots=2` |
| the same | static | 256K on the hybrid map: 5 sessions, 4 before | `--session_slots=4` |
| `--concurrency=multiple --focus=decode` | elastic | 1M on the hybrid map: 8 sessions, 5 before | `--session_slots=5` |
| `--session_slots=1` | elastic | 512K on both maps, 768K on the K3 map: no expert rotation | `--exl3_expert_rotation=3` |
| `--session_slots=1` | static | 768K on the K3 map: no expert rotation | `--exl3_expert_rotation=3` |
| `--session_slots=2` | static | 512K on both maps: 2,048-row chunks, 1,024 before | `--wide_rows=1024` |
| `--session_slots=2` | elastic | 1M on the K3 map: 2,048-row chunks, 1,024 before | `--wide_rows=1024` |
| `--session_slots=N` | static | 2 of 768K on both maps, 3 of 512K on the K3 map, 5 of 256K on the hybrid map: 1,024-row chunks, 2,048 before, so a cold prompt is read more slowly | `--wide_rows=2048` |
| the same | elastic | at 1M 7 on both maps, 8 on the K3 map, 6 on the hybrid map: 1,024-row chunks, 2,048 before, so a cold prompt is read more slowly | `--wide_rows=2048` |

With `--exl3_expert_rotation=0` on the elastic pool a v0.0.18 start may print the fit ladder's session count and then
serve BATCH's 8 (512K on the hybrid map: 8, 16 in v0.0.17); `--concurrency=single` serves at least the printed count.
Since v0.0.19 BATCH then serves the printed count or more (768K on the K3 map with `--focus=prefill`: 12, 8 before).

Other starts with a count of 1 to 8 may take wider chunks than v0.0.17, BATCH for thin steps, or no expert rotation:
the rows, the kind of step and the rotation that v0.0.17's start printed, given as words, keep its folder. In the last
two rows BATCH's own set now fits, which runs the draft layers on every card and is asked before its fallback on one.

At 64K and below, a start on the static pool that gives `--tp_draft_layers=0`, `--tp_replicated_embedding=0` or, beside
`--focus=decode`, `--wide_rows=1024` may now serve more than 8 sessions as thin steps where v0.0.17 took BATCH's 8:
`--concurrency=multiple` keeps the folder, with `--wide_rows=2048` where the start gives no rows and with
`--tp_draft_layers=0` beside `--tp_replicated_embedding=0`.

TP4_EXL3 and TP4_A4NX get the same memory. A default start there whose thin steps hold a session more than before may
hold more than BATCH does and then serves them as thin steps, from another folder (TP4_EXL3 at 512K: 5 sessions, BATCH's
4 before): `--concurrency=multiple` keeps BATCH and the folder.

On TP4_FITQ v0.0.19 goes on from v0.0.18's folder, but where BATCH, whose serve now keeps up to 32 sessions open, takes
the place of v0.0.18's thin steps: 291 of 3,744 starts in the same host fit (at 16K too), each with as many sessions as
before or more. With no other words than these:

| Start | Static pool | `--session_pool=elastic` |
| --- | --- | --- |
| default, and with `--focus=prefill` | 16K to 31K on both maps, 32K and 33K on the K3 map | 512K and 768K on both maps |
| `--focus=decode` | 16K to 64K on both maps | 16K to 256K and 768K on both maps, 512K on the K3 map |
| `--wide_rows=1024` | 16K to 64K on both maps | 512K to 1M on both maps |

They keep v0.0.18's rows, with these exceptions. On the static pool, `--exl3_expert_rotation=0` at 16K on the K3 map
(20 sessions, 15 before) and `--focus=decode` or `--tp_draft_layers=1` at 32K on the hybrid map (18, 13 before) take
1,024 rows, 2,048 before. `--focus=decode --exl3_expert_rotation=0` goes from 512 rows to 1,024 with more sessions, on the
elastic pool at 16K to 256K and on the static pool at 768K. With as many sessions as before,
`--exl3_expert_rotation=0` at 16K on the K3 map's elastic pool takes 1,024 rows, 2,048 before: `--wide_rows=2048` keeps
v0.0.18's rows and folder there and holds 13 sessions, 8 before.
`--concurrency=single` beside the start's own words and the rows and rotation v0.0.18 printed, as `--wide_rows` and
`--exl3_expert_rotation`, keeps v0.0.18's folder and its sessions.

Since v0.0.19 TP4_EXL3 rotates the experts' chunks by layer (another order of the ranks' sums) and saves its sessions in
another folder, but not with `--exactness=exact`. Sessions that v0.0.18 saved stay on disk and are not read;
their prompts are read again, once. `--exl3_expert_rotation=0` keeps v0.0.18's folder where the start then prints v0.0.18's
rows and kind of step (`--concurrency=single` for thin steps), and its fewer sessions.

v0.0.18 names images by another digest than v0.0.17, so a session with images that v0.0.17 saved is not loaded: its
prompt is read again, once. Sessions of text alone still load.

A server reads, changes and deletes files in its own folder only. Another checkpoint, another map or another recipe on
the same directory gets another folder, and what it finds elsewhere stays as it is. Nothing removes a folder whose
identity no server uses any more: delete it by hand.

Releases up to v0.0.14 kept all snapshots together in `<directory>/v4/`, and nothing in those files names the weights
that made them. They are no longer loaded. They stay where they are, uncounted; delete `<directory>/v4/*.snapshot` by
hand once no older release uses them.

Every file carries two digests: one of its head and tokens, checked when the server starts and again before a load,
and one of the model's state, checked while it loads. A file that was damaged or cut short is deleted, a line on
stderr says so if that happens at a load, and the prompt is computed as if nothing had been saved. A file that could not
be read for another reason, such as too many open files, stays. A save that fails,
for example because the disk is full, leaves no file and does not disturb the session in its slot. It is not tried
again: a line on stderr gives the reason, and `snapshot_saves_failed` in the global part of `GET /v1/anemone/stats`
counts it. A server told to stop sees the saves under way through, as long as the folder answers. One that is killed leaves a `.partial` file,
which the next server deletes. The digests find damage; they are not a protection against somebody who can write to the
directory.

**Use and interactions.** Startup refuses the directory when the weights' digest is not known, and when it belongs to
another user or others can write to it (a plain `mkdir` under umask 002 makes such a one: `chmod go-w`). Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-session_fork"></a>

#### `--session_fork`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 or1. **Default:** 0. **Commands:** serve. **Placement:** Qualified stable-prefix TP4_EXL3 recipe.

**Mechanics.** Copy an eligible same-owner prefix into an independent child session slot.

**Use and interactions.** Startup requires cache_scope0. Runtime needs prefix reuse, >1slots, max_tokens>0, healthy engine and no prior attempt. Idle/read-unleased donor: different full namespace, same authenticated hard owner; hints confer no authority. Cold-plan kept>0, reach>=kept, reach-kept<=3968; ordinary state only, never checkpoint-only. Reserve/check real generations/read lease, drain copies before publication; failed/cancelled accepted clone clears destination history and may retry cold only if engine healthy. Backend failure poisons the engine; no aliases. Growing children additionally need P stable1 provenance; no invented snapshot/checkpoint proof (Qfork main.c:947,1377; server_forks.c:19,34,130,205). Latest native92af3e2 requires stable1 for every new cross-session copy; stable0 falls back cold. Existing legacy same-session behavior is retained, not newly qualified bit-exact. Admission: Default off; cache_scope0 and qualified producer capability required.

**Precision class:** same bits for exact-copy service policy; target-form qualification required. **Four-axis mapping:** Orthogonal service policy; all categories only where qualified, concurrency=multiple independent slots, cache reuse/TTFT scope. No automatic tuple or official-exact claim. The `original_reference_serial_m1` exact strategy additionally inserts `0` for serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Q92af3e2 is integrated default off. Complete gpq12 fresh24-request legacy fallback supplement passed; gpq11 retains its earlier whole-job failure. New cross-session copies require stable1; donor ownership, namespace, leases and generations remain checked. An integration smoke on main is independently required (MERGE_A21_v4.md). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


### 8.11. HTTP server, authentication and queues

The listening socket, bearer-user authentication and fair waiting queues are independent of model arithmetic. A named server key file can contain several users; a detached stats client takes a single-key file with a different format. Never read or paste a key file into a troubleshooting log. Waiting queue depth excludes active slots. Per-user FIFO and inter-user round robin prevent one waiting user from consuming every reserved queue place unless the operator explicitly chooses that policy.

Generate a named key privately, then protect the resulting key file with owner-only permissions before serving. The documentation check discards the generated stdout and never reads a key file. Keygen itself does not set the file mode; use an owner-only umask in the deployment shell.

<a id="knob-queue_depth"></a>

#### `--queue_depth`

**Type/range:** unsigned32 decimal scalar; parser 1..64; semantic values: 1..64. **Default:** 64. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Bound all waiting server requests; one more is answered 503 with Retry-After. A waiting request holds
no card memory: its record and 4 bytes a prompt token of the host's, 160 KB for a 40K prompt and 4 MiB for one of 1M
tokens, and with images their files and prepared patches, tens of MB for an ordinary request and at most 2 GiB. The
images of all waiting requests together stay within 8 GiB (four of the largest): a request whose images would pass
that while others wait is 503 with Retry-After as well. So a burst of saved sessions after a restart waits its turn.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-queue_pass_loads"></a>

#### `--queue_pass_loads`

**Values** 0..1, default 0. **Commands** serve. **Placement** all placements.

Let another named session of a user start while one loads a snapshot. Keep each explicit session in order and run one request of it at a time. Requires --cache_scope=0. A session is the full cache namespace of the user and supplied identity fields. An anonymous turn cannot pass a load. Saves and turns already granted keep their priority.

<a id="knob-queue_overtakes"></a>

#### `--queue_overtakes`

**Type/range:** 0..64. **Default:** 0. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Where more requests come than sessions fit, the others wait, and a user's requests start in the order they
came. With N above 0 a new request goes ahead of its user's waiting ones that have at least twice its prompt tokens to
read, so a short question does not wait until a long prompt is read and answered. Tokens a session slot already holds do
not count, so the next turn of a long conversation is short. Each request is passed at most N times, then nothing passes
it any more. Users still take turns, and running requests are never interrupted.

**Precision class:** same bits. **Four-axis mapping:** none.

**Measured effect.** TP4_FITQ K3 (layout_k3 36127962), one session slot, T=0, one user's requests sent together (21 Dec
2026): one that runs (1,207 prompt tokens), a 58,715-token prompt, then six 19-token questions. At 0 the questions'
first tokens came 19.363 to 21.395 s after sending; at 4 the four that may pass came after 1.824, 1.967, 2.275 and
2.500 s, the long prompt's after 19.958 s instead of 18.799 s, and the last two questions' after 20.548 and 21.487 s
instead of 20.455 and 21.395 s. The questions' texts were the same. On TP4_FITQ the overtaken prompt's text can move
with its chunking at T=0, as with any prefill beside decode: here the long prompt took its first 2 tokens from what the
slot held (`--prefix_reuse`), read at 0 by the 1,207-token request and at 4 by a 19-token one, and each order repeats
its own text.


<a id="knob-user_queue_depth"></a>

#### `--user_queue_depth`

**Type/range:** unsigned32 decimal scalar; parser 1..64; semantic values: 1..64. **Default:** Omitted: automatic max(1,queue_depth/2), and without `--key_file` queue_depth, represented internally by0. Explicit CLI0 is refused; accepted explicit values are1..queue_depth. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Bound waiting requests per API user.

**Use and interactions.** Must not exceed queue_depth; omitted becomes half global queue (at least1), so that another user finds a place. Without a key file every request is one user's, and the whole queue is theirs. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-port"></a>

#### `--port`

**Type/range:** unsigned32 decimal scalar; parser 1..65535; semantic values: 1..65535. **Default:** 8321. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Listen on this TCP port.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-bind_address"></a>

#### `--bind_address`

**Type/range:** text/enum; numeric IPv4/IPv6. **Default:** 127.0.0.1 **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Bind the server listener.

**Use and interactions.** Ordinary command/parser and runtime value gates apply. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-key_file"></a>

#### `--key_file`

**Type/range:** text/enum; path. **Default:** none **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Read API-user authentication records at startup.

**Use and interactions.** Regular, nonempty file <=1MiB with no group/other permission bits; at most64 unique users/keys, exact record format validated (server_keys.c:43..143). Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-stats_users"></a>

#### `--stats_users`

**Type/range:** text/enum; comma list of <=64 usernames; each1..32 ASCII letters/digits/._-. **Default:** all authenticated users; open stats when auth disabled **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Authorize named users to access the statistics endpoint.

**Use and interactions.** Requires key_file; no empty names; endpoint authorization allowlist, independent of live-statistics presentation (server.c:595..600,1056..1072). Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-model"></a>

#### `--model`

**Type/range:** text; a model folder of this build (`deepseek_v41_flash`), the folder name only, not a path and no alias. **Default:** the build's first model. **Commands:** load, generate, serve, and `help --model=FOLDER axes|knobs`. **Placement:** all placements/recipes.

**Mechanics.** Choose the model a run serves: its pack must hold that model.

**Use and interactions.** A folder this build does not carry is refused at parse ("names no model folder of this build"); a pack of another model this build carries is refused at its open, with one line naming both. Admission: G0.

**Precision class:** same bits. The shipped resolver does not insert this control.


<a id="knob-model_alias"></a>

#### `--model_alias`

**Type/range:** text/enum; 1..63 bytes. **Default:** none **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Add a request/listing model alias.

**Use and interactions.** Supplied alias must fit63 bytes; adds a name without replacing the model identity (server.c:1011..1013). Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-port-stats"></a>

#### `--port` — stats

**Type/range:** text/enum; 1..65535. **Default:** required **Commands:** stats. **Placement:** all placements/recipes.

**Mechanics.** Choose statistics server port.

**Use and interactions.** Stats command contract only. Admission: G0; stats numeric host/port required; duplicates refuse.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_stats_client.c:76 and server.c stats key reader. Unmeasured performance effect. Source: `source/engine/cli/cli_stats_client.c` and shipped knob catalog.


<a id="knob-key_file-stats"></a>

#### `--key_file` — stats

**Type/range:** text/enum; path. **Default:** none **Commands:** stats. **Placement:** all placements/recipes.

**Mechanics.** Read a statistics API key without exposing it.

**Use and interactions.** Single-key file:16..4096 ASCII letters/digits/-._~+/=, optional final CR/LF; regular file with no group/other permissions. Multi-record/commented serve key files refuse (server.c:961..995). Admission: G0; stats numeric host/port required; duplicates refuse.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_stats_client.c:76 and server.c stats key reader. Unmeasured performance effect. Source: `source/engine/cli/cli_stats_client.c` and shipped knob catalog.


<a id="knob-user-keygen"></a>

#### `--user` — keygen

**Type/range:** text/enum; 1..32 ASCII letters/digits/dot/underscore/hyphen. **Default:** required **Commands:** keygen. **Placement:** all placements/recipes.

**Mechanics.** Choose the user for key generation.

**Use and interactions.** None beyond command contract. Admission: exactly one --user argument.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/server/server_keys.c:230. Unmeasured; no model computation. Source: `source/engine/server/server_keys.c` and shipped knob catalog.


### 8.12. Sampling, output and template controls

The CLI establishes defaults for serving requests; the HTTP body can override supported controls. Greedy temperature0 is deterministic only with the same numerical path, prompt, state, seed-sensitive controls and schedule invariants. CLI seed32 and HTTP seed64 have different ranges. The output limit is generated tokens, not total context. Reasoning effort changes template/thinking behavior and is not a hard budget on hidden reasoning tokens.

<a id="knob-generated_tokens"></a>

#### `--generated_tokens`

**Type/range:** unsigned32 decimal scalar; parser 1..4294967295; semantic values: 1..4294967295. **Default:** Generate64; serve4294967295 (effective context still bounds it). **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Set the output-token cap for generate. In serve, set the default output limit for requests that omit one; an explicit request max_tokens/max_completion_tokens replaces this default. Context capacity still bounds execution.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to set the request default deliberately; hold the rendered prompt and numerical recipe fixed when comparing output.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-seed"></a>

#### `--seed`

**Type/range:** unsigned32 decimal scalar; parser 0..4294967295; semantic values: 0..4294967295. **Default:** Generate0; serve draws a request seed when neither request nor server explicitly seeds. CLI value0 explicitly seeds, not random. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Set sampler seed; omitted serving requests draw a seed.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to set the request default deliberately; hold the rendered prompt and numerical recipe fixed when comparing output.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-reasoning_effort"></a>

#### `--reasoning_effort`

**Type/range:** unsigned32 decimal scalar; parser 0..100; semantic values: 0..100. **Default:** 0. **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Set template reasoning effort from zero (off) through 100.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0.

Use this to set the request default deliberately; hold the rendered prompt and numerical recipe fixed when comparing output.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-temperature"></a>

#### `--temperature`

**Type/range:** finite floating-point scalar; finite float >=0. **Default:** 0 **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Set sampling temperature; zero is greedy.

**Use and interactions.** Ordinary command/parser and runtime value gates apply. Admission: G0.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-top_p"></a>

#### `--top_p`

**Type/range:** finite floating-point scalar; float >0 and <=1. **Default:** 1 **Commands:** generate, serve. **Placement:** all placements/recipes.

**Mechanics.** Set nucleus probability cutoff.

**Use and interactions.** Ordinary command/parser and runtime value gates apply. Admission: G0.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_usage"></a>

#### `--draft_usage`

**Type/range:** text/enum; none / compact / full. **Default:** compact **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Choose draft statistics detail in responses.

**Use and interactions.** Ordinary command/parser and runtime value gates apply. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.



<a id="knob-dsml_parsing"></a>

#### `--dsml_parsing`

**Type/range:** text/enum; tolerant / reference. **Default:** tolerant **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** How tool calls in DSML are read, for Chat Completions, Messages and Responses alike. `tolerant` reads the grammar of source/models/deepseek_v41_flash/prompt/ds41f_tool_calls.h: a marker head in any spacing (at most 16 spaces, tabs, CRs or LFs at each of its places), with U+FF5C or `|` bars, `DSML` and the keyword in any case, `calls`, `function_calls` or `tool_calls` for the block. Attributes come in any order and quoting, and left-out closings are implied at the end token. At a request limit (finish `length`) an invoke the limit cut, closed neither by its own closing nor by a following invoke or block head, never goes out as a call: it goes out as content text, counted `cut_at_limit`, while the complete calls before it still go out as calls, in all three APIs. A block starts anywhere in the content, and in reasoning where the reference rule looks. A block opened by the reference's exact head is read by the reference first: each invoke it accepts gives the reference's arguments, its name trimmed and resolved as below. From the first invoke it refuses, one unfinished at the end, or a whole closing block head in any spelling (which then stops generation as in any block), the rest of the block is read tolerantly, its text between tags trimmed. Names resolve against the request's declared tools: exactly, else ignoring case and `-`/`_`, never by prefix. An unknown name goes out as written, so the client's unknown-tool error lets the model retry. Text between tags goes out as content; a marker head it forms with the content before it is counted stray. A block with no named call goes out as text. `reference` is v0.0.5's (v0.0.5-alpha's) exact rule: a block only after `\n\n<｜DSML｜ calls`, and a malformed block as text.

**Use and interactions.** Each repair is counted by kind in `anemone_dsml_repairs_total` (docs/METRICS.md); with `--metrics` the server reads a finished answer's block once more to count them. A request with tools keeps its declared names until its answer finishes. `reference` is for audits and golden parity. Ordinary command/parser and runtime value gates apply. Admission: G0.

**Precision class:** same bits (output parsing only: generation, sampling and every token are unchanged). **Four-axis mapping:** tolerant on every value of category, exactness, concurrency and focus, on every split; no axis inserts `reference`, an explicit override only. Focus: no speed effect (parsing on the HTTP poller).

**Measured effect.** tests/models/deepseek_v41_flash/prompt/ds41f_chat_tool_calls_test.c and tools/models/deepseek_v41_flash/tool_calls/ (the grammar's model, its variant corpus and fuzz). No cost measured. Source: `source/engine/server/api/chat_completions.c` and shipped knob catalog.


<a id="knob-ignore_eos"></a>

#### `--ignore_eos`

**Type/range:** unsigned32, 0 or 1. **Default:** 0 on every placement. **Commands:** generate, serve; non-speculative THIN only. Value 1 continues after EOS until the ordinary output/context limit, useful for the reference fixture's fixed 256-draw horizon. Normal serving should retain EOS stopping. Nonzero refuses speculation or BATCH; existing placement/engine gates still apply.

**Precision and axes.** Output stopping policy, not a model-arithmetic change. It does not synchronize stochastic RNG or enable a new numerical tier. The exact reference fixture uses T=0 and explicit1 to continue after draw135; no axis turns it on automatically. Cost is the additional requested post-EOS generation, with no isolated speed measurement. Source: source/engine/cli/cli_options.c and Track R USAGE_REFERENCE_v4.md.


<a id="knob-prompt_token_ids"></a>

#### `--prompt_token_ids`

**Type/range:** nonempty file path; default absent on every placement. **Command:** generate only. The file is a nonempty JSON array of unsigned decimal IDs below the pack vocabulary size, with room left for generation. It replaces the messages-file input, bypasses tokenization/chat rendering and accepts exactly one weight source. It supplies prompt IDs, never generated tokens or activations. Standard positional syntax is TOKENIZER_TABLES WEIGHT_SOURCE after this option, with no messages positional argument. Serve refuses the option.

**Precision, effects and axes.** Input/template control, with no change to model arithmetic. Use it to reproduce the published eight-ID serial source without an appended assistant prefix. The original exact fixture's full-head/ID/logit proofs are scoped in section 9.7; no isolated speed gain or general exactness admission is implied by bypassing tokenization. No axis inserts a token-ID filename. Source: source/engine/cli/cli_fit.c prompt_token_ids_parse and Track R USAGE_REFERENCE_v4.md.


### 8.13. Logging, profiling and diagnostic dumps

Logging and counter presentation normally observe the selected computation, but observation overhead is not measured as zero. Release compiles timing/checking hooks out. The main parser's evaluated bounds can therefore reduce a diagnostic option to zero only. Dumps and environment probes are research interfaces with file/format and semantic constraints; they are not normal API output or stable model-result formats.

<a id="knob-metrics"></a>

#### `--metrics`

**Type/range:** unsigned32 decimal scalar, 0 or 1. **Default:** 0. **Commands:** serve.
**Placement:** all admitted recipes; this observation option does not select numerical kernels.

**Mechanics.** Enable `GET /metrics` on the serving listener, using Prometheus text exposition 0.0.4.
With zero, the parser treats `/metrics` exactly like an unknown path, before authentication,
method and GET-body policy. With one, bearer authentication and `--stats_users` apply as they
do to JSON stats; without `--key_file`, access is anonymous.

**Use and interactions.** See [METRICS.md](METRICS.md) for exported families, label keys,
units, buckets and compatibility limits. The exported model identity must be valid UTF-8
without carriage returns; invalid identities refuse startup. Failed scrapes do not count
as failed generations. Existing JSON stats and live printing remain independently available.

**Precision class:** observation only; arithmetic is unchanged. The option is explicit and
default-off, with no automatic four-axis selection. Native overhead/equivalence evidence is
recipe/binary specific; the source contract and host checks do not qualify every deployment.


<a id="knob-live_stats"></a>

#### `--live_stats`

**Type/range:** unsigned32 decimal scalar; parser 0..60000; semantic values: 0..60000. **Default:** 0. **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Print server counters at this interval in milliseconds; zero disables them.

**Use and interactions.** Nonzero must be >=100ms. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-draft_trace"></a>

#### `--draft_trace`

**Type/range:** unsigned32 decimal scalar; parser 0..0; semantic values: 0 in release; 0 or 1 in debug/thread/profile. **Default:** 0. **Commands:** generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Print per-round draft anchors and proposals for diagnostics.

**Use and interactions.** Release accepts only 0; debug/thread/profile accept 0 or 1, with optional diagnostics compiled only when timing hooks are enabled (N c565010, S095a3eb). No axis enables it. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


In this release build the evaluated upper bound is0, so the checked example disables tracing. A profile/debug build with timing hooks has a different upper bound; repeat its parser check before enabling1.

<a id="knob-dump_draft_ring"></a>

#### `--dump_draft_ring`

**Type/range:** text/enum; path. **Default:** none **Commands:** generate; serve parser also accepts it but serving performs no dump. **Placement:** all placements/recipes.

**Mechanics.** Write diagnostic draft-ring rows at shutdown.

**Use and interactions.** Ordinary command/parser and runtime value gates apply. The common text parser also recognizes this spelling on serve; the dump itself is guarded by !is_serving and remains inert there. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-live_stats_format"></a>

#### `--live_stats_format`

**Type/range:** text/enum; text / json / table. **Default:** text **Commands:** serve. **Placement:** all placements/recipes.

**Mechanics.** Choose live server statistics format.

**Use and interactions.** Ordinary command/parser and runtime value gates apply. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-host-stats"></a>

#### `--host` — stats

**Type/range:** text/enum; numeric IPv4/IPv6. **Default:** 127.0.0.1 **Commands:** stats. **Placement:** all placements/recipes.

**Mechanics.** Connect to a statistics server.

**Use and interactions.** Stats command contract only. Admission: G0; stats numeric host/port required; duplicates refuse.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_stats_client.c:76 and server.c stats key reader. Unmeasured performance effect. Source: `source/engine/cli/cli_stats_client.c` and shipped knob catalog.


<a id="knob-interval_ms-stats"></a>

#### `--interval_ms` — stats

**Type/range:** text/enum; 100..60000. **Default:** 1000 **Commands:** stats. **Placement:** all placements/recipes.

**Mechanics.** Poll counters at this interval.

**Use and interactions.** Stats command contract only. Admission: G0; stats numeric host/port required; duplicates refuse.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_stats_client.c:76 and server.c stats key reader. Unmeasured performance effect. Source: `source/engine/cli/cli_stats_client.c` and shipped knob catalog.


<a id="knob-format-stats"></a>

#### `--format` — stats

**Type/range:** text/enum; text / json / table. **Default:** text **Commands:** stats. **Placement:** all placements/recipes.

**Mechanics.** Choose statistics presentation.

**Use and interactions.** Stats command contract only. Admission: G0; stats numeric host/port required; duplicates refuse.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_stats_client.c:76 and server.c stats key reader. Unmeasured performance effect. Source: `source/engine/cli/cli_stats_client.c` and shipped knob catalog.


<a id="knob-once-stats"></a>

#### `--once` — stats

**Type/range:** flag; flag without value. **Default:** false **Commands:** stats. **Placement:** all placements/recipes.

**Mechanics.** Print one statistics response and exit.

**Use and interactions.** Stats command contract only. Admission: G0; stats numeric host/port required; duplicates refuse.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** source/engine/cli/cli_stats_client.c:76 and server.c stats key reader. Unmeasured performance effect. Source: `source/engine/cli/cli_stats_client.c` and shipped knob catalog.


<a id="knob-help-scheduling"></a>

#### `--help-scheduling`

**Type/range:** flag; flag without value. **Default:** not requested **Commands:** serve. **Placement:** host help; no model or card opened.

**Mechanics.** Print scheduling examples and measured pause/TTFT tradeoffs without opening a model.

**Use and interactions.** Exactly anemone serve --help-scheduling; do not append model paths or axis options. Preserve the dedicated help when merging topic routing. Admission: Exactly anemone serve --help-scheduling.

**Precision class:** same bits. **Four-axis mapping:** Category: orthogonal to content. Exactness: preserve the selected recipe subject to the stated cache/layout/diagnostic gates. Concurrency: resource/namespace policy, not an automatic single/multiple choice. Focus: operational startup, capacity, cache or observation as described. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** M7d86c45/xp04: all required reference/boot/mixed/decode gates pass; table retains scoped pilot tradeoffs and final default. M12qualified BATCH1024 only; S qualification independent (packet R&D log, 5 Nov 2026 19:14). Source: `source/engine/cli/cli_run.c` and shipped knob catalog.


### 8.14. Original weights and PRO arithmetic

These controls belong to the original FP8/FP4 placement family. Native PRO math is the default and layer boundaries are part of the numerical recipe. The original experiment controls have strict composition gates: original BATCH is exactly48rows/eight verifiers/eight slots/depth1 with its named exclusions, not arbitrary EXL3 BATCH porting. Original wide experts, exact chunk core and staging each need their own allowed shapes. Compatible TP4_PRO wide experts now default1; other named pilots retain0. PP5 multi-session DSpark serve defaults depth5 when omitted, while explicit axis settings retain their chosen depths.

<a id="knob-pro_emulation"></a>

#### `--pro_emulation`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** original PP5 PRO layers; nonzero refused on TP.

**Mechanics.** Emulate class-80 sums on the PRO; zero uses class-120 native arithmetic.

Native help describes the selected path as: `--pro_emulation=0|1 (default 0: the PRO's own arithmetic, bits depend on the placement)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Native PRO outputs depend on layers placed there; emulation costs2..4x on affected PP5 PRO products. Nonzero is refused by every current TP startup path (MEMORY.md; cli_placement.c startup_placement_status). With emulation, an output fed an infinity or a not-a-number can be a not-a-number where a CMP gives the IEEE result (section 2.3); finite inputs give a CMP's bits. Admission: G0.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


<a id="knob-tp_pipeline_overlap"></a>

#### `--tp_pipeline_overlap`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** generate, serve. **Placement:** original TP4_PRO, native PRO tail, pipeline depth>=2.

**Mechanics.** Run the CMP prefix and native PRO tail on disjoint workers.

**Use and interactions.** Nonzero requires TP4_PRO, pipeline_steps>=2, no BATCH, exact numerics, native PRO, precision/reference linear and CMP-reference, FP32 wire, code_wire0 and attention_owner0. Prepared overlap topology refuses images, mirrors, backward transfers and expert pauses. Source availability does not enable an axis or qualify an untested join (S main.c:1227; step_pipeline.c:682). Admission: G0; T.

**Precision class:** same bits in recorded current-recipe scope; joins unqualified. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Merged default0. Inherited XO06 preservation and XO09 source434a895/rndo_05 gxo10/11 serving pass:12 cells and141 request/text/native-count pairs per window. TP C2-C8 improves41-47%; code C1/C2/C4/C8 serial220.75/201.47/206.24/207.30 versus overlap220.50/284.58/295.79/304.48 tok/s. Best measured PP5 remains faster at C2-C8. Prefix_reuse1 warm decode scope, not fresh S prefix_reuse0, all-step logits/state, mixed or TTFT qualification. No active S axis selects nonzero (R&D log, 5 Nov 2026 01:19). Source: `source/engine/cli/cli_options.c` and shipped knob catalog.


### 8.15. Axes and branch feature boundaries

The four axes are main selectors with explicit holds; they are not branch-only. Other entries in this subsection are still branch, not in main yet: copy32, snapshotv5, TP5/M25 and the pending O query/dense-shard experiments. A branch refusal is not a branch boot proof. Source availability, numerical qualification, capacity and automatic tuple admission remain separate. Stable1 and session_fork are now documented in their main cache/prefill subsystems, default0, without automatic axes or an official-reference claim.

<a id="knob-category"></a>

#### `--category`

**Type/range:** text/enum; code / prose / structured / vision / balanced. **Default:** unset: balanced (an empty set on every split) **Commands:** generate, serve. **Placement:** GPU split tables pp5 (default), pp5_a4nx, tp4_pro, tp4_exl3, tp4_a4nx and tp4_fitq; pp5_fitq2 runs pp5_a4nx's and tp4_fitq2 tp4_fitq's, each with words of its own; `--placement` picks the split and no tuple changes it.

**Mechanics.** Choose the workload objective; EXL3 balanced requires its scoped mixed-user benchmark; on TP4_EXL3, code adds fixed draft prices. The measured TP4_PRO single-user decode recipe is GPU split TP4_PRO's concurrency=single set.

**Use and interactions.** Explicit low-level knobs and existing aliases override inserted settings in either order. Duplicate axis selection refuses. No named presets or aliases exist. An unset axis takes balanced, so a partial tuple resolves to that row of the split's table. Admission: No axes: CLI unchanged. A held value refuses with its reason, and a split without a table refuses any axis flag; ordinary startup/model gates remain authoritative..

**Precision class:** axis-dependent; see help axes. **Four-axis mapping:** Selector itself; all values and partial-resolution rules are in section7. No axis is selected by default. This selector is parsed on main; held values refuse.

**Measured effect.** tools/cli/axes.json -> generated/engine/cli/cli_axes.inc / tools/cli/AXES.md; cli_axes.c; tests/models/deepseek_v41_flash/options/ds41f_axes_test.c. S04 gxf11/gxf12 and completed S05 gxf_s05_default1024 are scoped measurements. Corrected S06 THIN/numerical and S07 original windows have separate pending gates; each strategy identifies its source epoch. Source: `source/main.c` (main's axis_expand), `source/engine/cli/cli_axes.c` and shipped knob catalog.


<a id="knob-exactness"></a>

#### `--exactness`

**Type/range:** text/enum; exact / balanced / fast. **Default:** unset: balanced (an empty set on every split) **Commands:** generate, serve, capture. **Placement:** GPU split tables pp5 (default), pp5_a4nx, tp4_pro, tp4_exl3, tp4_a4nx and tp4_fitq; pp5_fitq2 runs pp5_a4nx's and tp4_fitq2 tp4_fitq's, each with words of its own; `--placement` picks the split and no tuple changes it.

**Mechanics.** Choose original-weight serial M1 reference arithmetic, current reproducible arithmetic, or qualified bounded-loss arithmetic. Original exact is admitted only within section 9.7; EXL3 exact runs the exact-shaping set on quantized weights (not official-exact).

**Use and interactions.** TP4_FITQ2 fast takes `--wide_rows=4096 --prefill_join_tail=3` and `--prefill_fast_math=61` with a sum card or `49` without it. Explicit low-level knobs and existing aliases override inserted settings in either order. Duplicate axis selection refuses. No named presets or aliases exist. An unset axis takes balanced, so a partial tuple resolves to that row of the split's table. Admission: No axes: CLI unchanged. A held value refuses with its reason, and a split without a table refuses any axis flag; ordinary startup/model gates remain authoritative..

**Precision class:** axis-dependent; see help axes. **Four-axis mapping:** Selector itself; all values and partial-resolution rules are in section7. No axis is selected by default. This selector is parsed on main; held values refuse.

**Measured effect.** tools/cli/axes.json -> generated/engine/cli/cli_axes.inc / tools/cli/AXES.md; cli_axes.c; tests/models/deepseek_v41_flash/options/ds41f_axes_test.c. S04 gxf11/gxf12 and completed S05 gxf_s05_default1024 are scoped measurements. Corrected S06 THIN/numerical and S07 original windows have separate pending gates; each strategy identifies its source epoch. Source: `source/main.c` (main's axis_expand), `source/engine/cli/cli_axes.c` and shipped knob catalog.



<a id="knob-concurrency"></a>

#### `--concurrency`

**Type/range:** text/enum; single / multiple / balanced. **Default:** multiple with a sum card outside capture, otherwise balanced **Commands:** generate, serve, capture. **Placement:** GPU split tables pp5 (default), pp5_a4nx, tp4_pro, tp4_exl3, tp4_a4nx and tp4_fitq; pp5_fitq2 runs pp5_a4nx's and tp4_fitq2 tp4_fitq's, each with words of its own; `--placement` picks the split and no tuple changes it.

**Mechanics.** Choose a C1 recipe, a C2-C8 recipe, or a measured compromise.

**Use and interactions.** Explicit low-level knobs and existing aliases override inserted settings in either order. Duplicate axis selection refuses. No named presets or aliases exist. An unset axis takes balanced, so a partial tuple resolves to that row of the split's table. Admission: No axes: CLI unchanged. A held value refuses with its reason, and a split without a table refuses any axis flag; ordinary startup/model gates remain authoritative..

**Precision class:** axis-dependent; see help axes. **Four-axis mapping:** Selector itself; all values and partial-resolution rules are in section7. No axis is selected by default. This selector is parsed on main; held values refuse.

**Measured effect.** tools/cli/axes.json -> generated/engine/cli/cli_axes.inc / tools/cli/AXES.md; cli_axes.c; tests/models/deepseek_v41_flash/options/ds41f_axes_test.c. S04 gxf11/gxf12 and completed S05 gxf_s05_default1024 are scoped measurements. Corrected S06 THIN/numerical and S07 original windows have separate pending gates; each strategy identifies its source epoch. Source: `source/main.c` (main's axis_expand), `source/engine/cli/cli_axes.c` and shipped knob catalog.


<a id="knob-focus"></a>

#### `--focus`

**Type/range:** text/enum; balanced / ttft / decode / prefill. **Default:** unset: balanced (an empty set on every split) **Commands:** generate, serve. **Placement:** GPU split tables pp5 (default), pp5_a4nx, tp4_pro, tp4_exl3, tp4_a4nx and tp4_fitq; pp5_fitq2 runs pp5_a4nx's and tp4_fitq2 tp4_fitq's, each with words of its own; `--placement` picks the split and no tuple changes it.

**Mechanics.** Choose the optimization objective within the selected numerical tier.

**Use and interactions.** Explicit low-level knobs and existing aliases override inserted settings in either order. Duplicate axis selection refuses. No named presets or aliases exist. An unset axis takes balanced, so a partial tuple resolves to that row of the split's table. Admission: No axes: CLI unchanged. A held value refuses with its reason, and a split without a table refuses any axis flag; ordinary startup/model gates remain authoritative..

**Precision class:** axis-dependent; see help axes. **Four-axis mapping:** Selector itself; all values and partial-resolution rules are in section7. No axis is selected by default. This selector is parsed on main; held values refuse.

**Measured effect.** tools/cli/axes.json -> generated/engine/cli/cli_axes.inc / tools/cli/AXES.md; cli_axes.c; tests/models/deepseek_v41_flash/options/ds41f_axes_test.c. S04 gxf11/gxf12 and completed S05 gxf_s05_default1024 are scoped measurements. Corrected S06 THIN/numerical and S07 original windows have separate pending gates; each strategy identifies its source epoch. Source: `source/main.c` (main's axis_expand), `source/engine/cli/cli_axes.c` and shipped knob catalog.


<a id="knob-session_snapshot_format"></a>

#### `--session_snapshot_format` — branch, not in main yet

**Type/range:** text/enum; 4 or5. **Default:** 4 **Commands:** serve (pending P; unavailable in S). **Placement:** engine_rnd_p only; see source.

**Mechanics.** Choose the legacy snapshot wire format or the checkpoint-bearing v5 format.

**Use and interactions.** Branch-only P full prototype f95615f/18. Format5 requires prefill_prefix_stable1 and prefix_reuse_exact2. Stable snapshots require format5; stable/namespace/hard-owner/opened-FD gates remain. Version5 uses a separate header/subdirectory, strict payload and checkpoint layout identity, drains actual LOAD copies and publishes only after ordinary plus optional checkpoint completion. Imported stable provenance is recognized only after verified LOAD. Legacy4 remains the default. Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** same bits for exact-copy service policy; target-form qualification required. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Branch-only P23/b12744b plus test-only80f23b9, default4. Actual format5 eviction/restart LOADs retain25000/25016tokens and260771840/260817920bytes; native/visible output equals cold, HTTP TTFT311.510/282.318ms versus7246.065cold. Actual8192-generated source serializesG8272/255604736payloadbytes. Overall xc38v4 exit1: anonymous child correctly cold-misses under Q hard-owner rule; harness wrongly expected a fork hit. Full checkpoint restart/fork and authenticated import proof remain UNQUALIFIED; prepared40v2 not queued under pause. No namespace or product gate weakened, no automatic axis (R&D log, 5 Nov 2026 13:16,13:28; results/gxc38v4snapshot/partial_read.json qualified=false). Source: `source/engine/cli/` and shipped knob catalog.


<a id="knob-prefill_small_copy_rows"></a>

#### `--prefill_small_copy_rows` — branch, not in main yet

**Type/range:** text/enum; parser0..32; admitted0 or32. **Default:** 0 **Commands:** generate, serve (pending P; unavailable in S). **Placement:** engine_rnd_p only; see source.

**Mechanics.** Prepare an extra FULL program with bounded padded prefill copies.

**Use and interactions.** Nonzero requires prefill_prefix_stable1 and every stable1 gate. Additional immutable FULL retains largest physical wide capacity; only padded headless steps with actual rows<=32 select it. Attention-quarter and FFN owner-segment CE copies stop after32program rows; physical offsets, math/owners/reduction and READY/DONE/empty handshakes remain. Ordinary steps exclude this alternative; preparation rejects non-FULL/non-EXL3/non-BF16-CE5 or invalid eight-row bounds (P main.c:908,1380,1980; step_image_programs.c:172; model_v41_program.c:5701). Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** same bits within qualified64K stable1; strict cold/1M admission held. **Four-axis mapping:** Candidate TP4_EXL3 text cache form in exactness=exact, conditional on its cold/state/capacity gates; no automatic category/concurrency/focus selection. Copy32 targets prefill/TTFT copying only after device proof.

**Measured effect.** Frozen18 xc38v4 full306 native/observable PASS:102cold+204warm, all accepted IDs/selected-logit bits equal own cold;102/102 cold controls equal accepted form14. Short append warm ABA362.311/214.198/362.160ms, ratio0.59301(95%0.58865-0.59810); phase345.339/199.033/344.657ms, ratio0.57608(0.56739-0.58491); tool-cycle warm ratio0.99616(0.91396-1.00434). Strict cold gate FAILS: short ratio1.00116886(1.00069573-1.00243898); tool1.00172992,phase0.92088957. Sampling intervals do not bound hardware drift. 1M readiness fails before token0. Manual/default0/HOLD; no active axes, default or legacy-speed parity. Full window exit1 remains separate from completed306 leaves (R&D log, 5 Nov 2026 13:10,13:28; results/gxc38v4/small_copy_report.json). Source: `source/engine/cli/` and shipped knob catalog.


### 8.16. Environment variables, debugging and sanitizers

#### Environment names renamed on 6 Nov

| Old name | New name |
| --- | --- |
| `ANEMONE_DIAG_DRAFT_PROBE` | `DIAG_DRAFT_PROBE` |
| `ANEMONE_DIAG_DRAFT_SKIP_FFN` | `DIAG_DRAFT_SKIP_FFN` |
| `ANEMONE_DIAG_DRAFT_STAGES` | `DIAG_DRAFT_STAGES` |
| `ANEMONE_DIAG_STATE_DIGESTS` | `DIAG_STATE_DIGESTS` |
| `ANEMONE_SOCKET_DESCRIPTOR` | `INFERENCE_SOCKET_FD` |
| `ANEMONE_TRANSPORT_CHECK_ONLY` | `DEVICE_TRANSPORT_CHECK` |

Only the old-name column is retained for migration lookup. Headings, assignments, receipt labels, anchors and index targets use the new names. `ANEMONE_API_KEY` remains a client-only placeholder; public API names, binary/file names, CLI flags and format magic were not renamed. The transport/socket names belong to the standalone measurement worker rather than normal serve configuration.


`CUDA_DEVICE_ORDER` belongs to the CUDA driver, and the engine leaves it as it is: the engine numbers the cards by PCI address (domain, bus, device) itself, so `--card_order` and `--layout` name the same cards whatever the variable says. Earlier releases numbered them as the driver does, fastest first by default, which made the RTX PRO 6000 card 0 and refused a PP5 start with `not even one session ... fits`. The engine renumbers the visible cards by PCI address and ignores the order of a `CUDA_VISIBLE_DEVICES` list too: `--card_order` orders the cards, and when the engine's numbering differs from the driver's, startup prints one line, `cards: numbered by PCI address, not in the driver's order: cards 0 to N-1 are its ordinals ...`. Which cards a `CUDA_VISIBLE_DEVICES` list of ordinals selects is still read in the driver's numbering, fastest first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`: give such a list with that setting, or name the cards by UUID.

The production source has exactly seven literal `getenv` diagnostic names (the four below the renaming table, `DIAG_MOE_STATS`, `DIAG_MOE_ROWS` and `DIAG_SAMPLER_NUCLEUS`). They are diagnostic interfaces; there is no environment-based alternative spelling for every CLI knob. The scan receipt is getenv_locations.txt. Presence tests count even an empty value or string0 as enabled. No engine default reads a user key from an environment variable; `ANEMONE_API_KEY` in this manual belongs to HTTP clients.

<a id="knob-diag_state_digests"></a>

#### `DIAG_STATE_DIGESTS`

**Type/range/default:** presence; absent by default. **Mechanics/use:** At the shutdown of generate or serve, compute and emit digests of every session's state tensors, a line a 64 KiB block with its session, card, layer and array: two runs' lines name the first block they differ in. A serve of long contexts prints many lines (each session's whole arrays). Refused at the start with `--session_pool=elastic`: there a session has memory for the tokens it holds alone, and the digests read its whole arrays. **Precision and axes:** Same-bits observation; diagnostic overhead unmeasured. Category/exactness/concurrency/focus orthogonal, no automatic axis setting. **Measured effect:** no isolated timing or whole-workload gain is established. Source: `source/engine/cli/cli_run.c`, `source/models/deepseek_v41_flash/plan/ds41f_state_dump.c`.


```sh
DIAG_STATE_DIGESTS=1 anemone generate --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=2048 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=2 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --card_memory_kept_free_mib=0 --draft_policy=0 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 messages.json tokenizer.bin model.exl3map
```

Check: `env_DIAG_STATE_DIGESTS` — environment supplied and argv parsed; diagnostic computation was not executed. Receipt: examples.json.

<a id="knob-diag_moe_stats"></a>

#### `DIAG_MOE_STATS`

**Type/range/default:** a file path; absent by default. **Mechanics/use:** generate, capture and serve, on a TP4 split whose routed experts run the tensor-core MoE (`--exl3_tc_moe=1`: TP4_EXL3, TP4_A4NX, TP4_FITQ). The plan reserves each card's sums of every layer (about 354 MB a card) and every prefill call of more than 64 rows adds, per routed pair, its route weight squared times each rotated input squared to its expert's sums: the gate/up input (the hidden row times the gate's signs, then H128) and the down input (the card's slice of the intermediate). The sums read FP16 operand rows, so TP4_FITQ's prefill default is `--fitq_prefill_form=0` with this variable set (an explicit 1 is refused). The sums are zeroed behind the engine's start and written to the path behind the generation (serve: behind the requests, once a signal stops the server), card by card (`exl3_tcp_stats_words` floats a layer: `source/engine/library/exl3/exl3_tc_records.h`). `tools/models/deepseek_v41_flash/convert/fitq_moe_stats.py` reads the file: its spread report and error budget, and the column weights of `fitq_encode.py --stats` (MODEL_DATA.md). **Precision and axes:** observation only: the step's own launches and their bits are unchanged, one more launch behind each prefill call's last; no axis sets it. **Measured effect:** none claimed (a diagnostic; its atomics add time to prefill). Source: `source/engine/library/exl3/kernel_exl3_tcp_moe.cuh` (`exl3_tcp_stats`), `source/models/deepseek_v41_flash/plan/ds41f_state_dump.c`.


```sh
DIAG_MOE_STATS=calib.f32 anemone generate --placement=tp4_fitq --context_tokens=65536 --generated_tokens=16 calib.json tokenizer.bin fitq.exl3map
```

<a id="knob-diag_moe_rows"></a>

#### `DIAG_MOE_ROWS`

**Type/range/default:** a list of decoder layers, `l0,l1,...`, then optionally `:slots`; absent by default; read only with `DIAG_MOE_STATS`. **Mechanics/use:** TP4 rank r records the prefill rows of the list's layers r, r + 4, r + 8, ...: the same launch behind each prefill call claims a slot a live row (65,536 slots a rank without `:slots`, about 674 MB reserved; `:slots` sets the rank's count, 10,288 bytes a slot; shared evenly by its layers, the rows past them dropped) and copies its FFN input (bfloat16, the hidden width) and its routes (expert, route weight). Each layer's rows go behind the generation to `<DIAG_MOE_STATS path>.layer<l>` (`exl3_tcp_row_bytes` a row, any order: `source/engine/library/exl3/exl3_tc_records.h`). `tools/models/deepseek_v41_flash/convert/fitq_ldlq.py --rows <layer>:<file>` forms each expert's input Hessians from them (MODEL_DATA.md). Only prefill calls on the wide path are recorded, and the decoder layers (20 on) of a prompt's front steps never run: a prompt within its cone and margin, with `--prefill_margin=3967 --prefill_cone_skip=0` (about 6,000 tokens), runs every row through every layer; longer calibration text goes in several such prompts: requests to one `serve` (its rows written at its stop) load the map once for all of them. SIGUSR1 to that `serve` writes the sums and rows so far without a stop, at the engine's next idle point (no request running; requests that arrive meanwhile wait), to `<path>.dump<n>` and `<path>.dump<n>.layer<l>` (n from 1), zeroes them, then creates the empty marker `<path>.dump<n>.done` (a line `moe dump <n>: ...` on stderr either way): a script renames the files once the marker exists, so one `serve` takes a whole corpus in arena-sized rounds. **Precision and axes:** observation only, as `DIAG_MOE_STATS`. **Measured effect:** none claimed. Source: as `DIAG_MOE_STATS`.


```sh
DIAG_MOE_STATS=calib.f32 DIAG_MOE_ROWS=$(seq -s, 0 39) anemone generate --placement=tp4_fitq --context_tokens=65536 --prefill_margin=3967 --prefill_cone_skip=0 --generated_tokens=4 calib_1.json tokenizer.bin fitq.exl3map
```

<a id="knob-diag_sampler_nucleus"></a>

#### `DIAG_SAMPLER_NUCLEUS`

**Type/range/default:** presence; absent by default. **Mechanics/use:** generate and serve on a TP split with `--tp_head_shards=1` and `--sampler_top_k_single` 1 or 2. Each card counts its sampler's rows with a top_p below 1 (the target's, and the draft's with `--tp_draft_top_p=1`) by who found the nucleus: the cards' lists, or the 33 passes because a list was full, because the lists held less than top_p, or because there were no lists to look in. The decode lane's rows (`--decode_lane`) count with them. Behind the generation (serve: behind the requests) a line a card, `sampler nucleus card 0: N rows by the lists; by the search N (a list full), N (the lists under top_p), N (no lists)`, the same numbers on every card. Other splits print nothing. 16 bytes a card, and 16 for a decode lane. **Precision and axes:** observation only: the same bits; no axis sets it. **Measured effect:** none claimed (one atomic addition a row and card). Source: `source/engine/library/sampling/kernel_sampler_shard.cu`, `source/models/deepseek_v41_flash/plan/ds41f_state_dump.c`.


```sh
DIAG_SAMPLER_NUCLEUS=1 anemone generate --placement=tp4_fitq --generated_tokens=256 --temperature=1 --top_p=0.95 messages.json tokenizer.bin fitq.exl3map
```

#### Test and measurement programs are separate executables

The repository also has `getenv` calls in host/card tests and standalone measurement tools. They are not `anemone serve` knobs, do not become production settings, and must not be used to bypass GPU allocation. The full C-source scan is retained in all_environment_uses.txt. Test/probe variables include the following; their accepted values/defaults are scoped to the named executable, not the main parser.

| Variable or family | Executable scope / behavior |
| --- | --- |
| `TP_TEST_EXACT`, `TP_TEST_RAW` | TP program tests; presence selects comparison modes. |
| `RING_DUMP_DIRECTORY`, `RING_BANK_AUDIT` | Ring dump/audit tests; path or presence gate. |
| `PROGRAM_HISTOGRAM`, `BATCH_DRIVER_DEBUG` | EXL3 program tests; histogram/debug observation. |
| `VISION_TEST_ALIGNER_BIAS_LAST` | Vision reference helper; explicitly selected aligner ordering. |
| `VISION_TRACE_DIRECTORY`, `VISION_TRACE_REFERENCE_DIRECTORY` | Vision test trace destinations/reference input. |
| `UNDER_GPU_RUN` | Card-test authorization guard, not a main placement selector. |
| `TMPDIR` | Teacher-forced test temporary directory; fallback `/tmp`. |
| `DEVICE_TRANSPORT_CHECK`, `INFERENCE_SOCKET_FD` | Standalone transport measurement worker: check-only presence and supplied socket descriptor. |
| `CROSS_CLASS_MMA_ONLY`, `CROSS_CLASS_KERNEL` | Standalone cross-class arithmetic measurement: restrict mode or select kernel name. |
| `MINIMUM_EXPONENT` | Cross-class model-fit tool; absent sentinel -100000. |

Dynamic environment names in those test helpers are developer fixtures, not a supported server environment API. Standard loader/driver/sanitizer variables are interpreted by those external runtimes. This manual does not promise that `CUDA_VISIBLE_DEVICES` replaces the engine's backend card-order contract. Sanitizer build configuration lives in the Makefile; sanitizer option variables do not alter numerical admission. Only the separately recorded host tests were executed; no card-test/tool invocation or GPU job was run.

## 10. Precision words and how to compare results

| Term | Meaning in this manual | What it does not establish |
| --- | --- | --- |
| **Exact** | The explicitly named arithmetic/reference contract, with its scope stated. Raw `numerics=exact` chooses the engine's exact route. | Equality to the official original model unless all required official gates are proved. |
| **Same bits** | Identical compared bits for the named tensors/records/state under the stated source, recipe, input and schedule. Often an optimization with unchanged arithmetic. | All-vocabulary, all-context, all-row-width or all-placement equivalence from a limited comparison. |
| **Reference arithmetic** | A pinned set of weight formats, product forms, norm/HC operations, reduction order, cache rounding, head and sampling behavior. | A universal numeric mode transferable across weight families. EXL3 reference arithmetic is not official-exact. |
| **Order-changing** | Different products, reductions, dispatched numerical forms, or sampler/output behavior; rounding can differ even with unchanged stored weights. Catalog `sum order` is rendered this way. | Necessarily fewer bits of storage, or necessarily a measurable quality loss. |
| **Lossy** | An explicit rounding/storage/operand approximation relative to the comparison family, such as BF16 transport instead of lossless FP32. | An admitted fast tier without paired error and whole-workload performance evidence. |
| **Precision up** | A format/arithmetic change intended to retain more precision, still changing results relative to the old reference. | Automatic official equivalence or a free same-bits optimization. |
| **Draft-only, conditional** | A proposal-policy/draft computation change whose target verifier retains the required bits for every selected width/form. | Target invariance merely because accepted text or token IDs match. If width/form invariance is unproved, retain order-changing qualification. |

Always name what was compared: token IDs, selected F32 logits, full-vocabulary logits, prompt IDs, canonical saved state, tools/reasoning text, token counts or finish reasons. Selected-record equality is more informative than decoded-text equality but narrower than full logits/state. A speedup at C8 is aggregate unless explicitly per stream; C1 is ordinarily per stream. Prefill throughput, decode throughput, TTFT, end-to-end aggregate rate and maximum pause are different metrics.

The pinned S numerical smoke compared eight teacher-forced EXL3 rows with the original cached-one-row fixture: mean/max KL **0.22399302 / 1.10730062 nats**, raw logit RMS/max **0.965879499 / 6.40786219**, top1 **7/8**. This combines weight/arithmetic/placement/head effects and is not held-out corpus PPL, T=0 generation agreement or an isolated head/draft measurement. Do not recast it as a universal quality bound. S thin_fixed numerical receipt, COMPARISON_MATRIX.md precision definitions.

### 10.1 Teacher-forced logits: `anemone capture`

`anemone capture` measures the head of any split, map and step shape against the golden dataset
([anoane/anemone-ds41f1017-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden), checkpoint 1017's;
a local copy, read only; checkpoint 1214's release54 golden (54 cases, 7,969 positions) was made with `tools/golden/make_golden_root.py`; golden 435, which holds its cases, is published as `anoane/anemone-ds41f1214-golden`). It is `generate`'s whole path (parse, axes as generate's, load, plan, programs, driver, engine, one session)
whose front end submits each golden case as one forced continuation: the case's prompt as usual, then the golden tokens
committed in place of the draws. At each landing it reads the full F32 head rows the sampler read, from the cards that
hold them, checks each row and streams it to disk in the scorer's candidate layout.

```sh
anemone capture --placement=tp4_exl3 --capture_rows=6 \
  --capture_golden=GOLDEN_ROOT --capture_cases=tools/models/deepseek_v41_flash/golden/selections/release54.txt --capture_out=OUT TABLES MAP
"$PYTHON" tools/golden/golden_capture_score.py GOLDEN_ROOT OUT --descriptor MAP.descriptor.json \
  --output OUT/QUALITY_RECORD.json
"$PYTHON" tools/golden/golden_capture_score.py GOLDEN_ROOT OUT --descriptor MAP.descriptor.json --compact \
  --output OUT/QUALITY_RECORD_COMPACT.json
```

A map capture (EXL3, A4NX or FITQ) is scored with the map's descriptor (`MAP.descriptor.json`, written beside the map);
a capture of the original weights (`TABLES PACK`) takes no `--descriptor`.

- **Options** (`anemone help knobs`): `--capture_golden=ROOT`, `--capture_cases=KEYS` (one `set/id` a line, in run order;
  `tools/golden/golden_cases.py ROOT` lists all), `--capture_out=OUT`, `--capture_rows=R` (1, or 2 to
  speculative_depth + 1; default speculative_depth + 1), `--capture_positions=N` (the first N positions, pilots;
  truncated, not scored) and `--capture_free=1` (an ordinary T=0 command of each prompt as well: its tokens and logit
  bits). Every other option and axis flag is generate's, and is what is measured. Refused with capture, named:
  `--temperature` other than 0, `--top_p` other than 1, `--generated_tokens`, `--ignore_eos`, `--prompt_token_ids`,
  `--reasoning_effort` (each case decides), `--batch_rows`, `--original_head_offload`, `--dump_draft_ring` and any
  `DIAG_` variable (out of scope), and `--head_screen=1` (a screened step keeps no whole logits).
- **The step shape is part of what is measured.** On TP4_EXL3 a 2-8-row step's head takes the MMA form and a one-row
  step the dense stream, so R = 6 (the verify steps most decode runs) and R = 1 give different bits from position 1 on.
  TP4_EXL3's quality number is R = 6, with R = 1 recorded beside it. On the exact PP5 route (`--exactness=exact`,
  context 512, no speculation) R is 1 and the capture gives the golden's own `logits.f32` byte for byte.
  Prompts of release54 and golden 435 have 452 tokens at most, so they never fill a chunk above 512 wide rows: a change of
  the wide rows or of a chunk's sums is scored on long54 too (54 prompts of 2,049 to 27,901 tokens, every length odd, keys
  `selections/long54.txt`) and on long54even (the same prompts at even lengths, keys `selections/long54even.txt`),
  whose last chunks start at an odd position ([GOLDEN_METRICS.md](models/deepseek_v41_flash/results/GOLDEN_METRICS.md)).
- **Each row is a witness:** its position and input token, every logit finite, the draw its lowest-ID argmax and the
  draw's logit bits the row's; at the case's last landing the driver's committed history must be the prompt and the
  golden tokens but the last (`conditioning_ids.json`). A failure fails the case and the run, one line on stderr
  naming the case, the position and the witness.
- **Output:** `OUT/cases/<set>/<id>/` holds `metadata.json` (`teacher_forced`, the three alignment hashes, and a
  `capture` object: the executable's, argv's and pack header's SHA-256, the EXL3 map's descriptor's SHA-256
  (`descriptor_sha256`, null without one), version, placement, weights, map, rows, context, truncated, logits digest,
  witnessed positions), `prompt_ids.json`, `token_ids.json`, `conditioning_ids.json`, `logits.f32`
  (`[positions][129280]` F32), `native_drawn_ids.json` and `witness.json` (per position: its row's position and input
  token, the step's rows, the row's place in it, the draw and its logit's bits); `OUT/CAPTURE_MANIFEST.json` the plan
  digest (the executable, the argv, the keys file, `ROOT/MANIFEST.json`), those digests, the cases, the positions kept
  and their rows' bytes, the argv's words and the `capture` object, and `OUT/cases.jsonl` one line a finished case. A
  digest that cannot be made (the executable, the keys file, the pack header, a `ROOT/MANIFEST.json` or a map's
  descriptor that is there) refuses the capture before anything is written, named. A row is 517,120 bytes: the 54 cases
  take 4.07 GB, all 435 34.3 GB; the capture refuses to start below the remaining rows plus 1 GiB of free space.
- **Resume:** run the same command again. A finished case is skipped, a `.partial` folder is captured again, and an
  OUT of another plan, a key listed twice and a set or case folder that is a link (nothing is removed through one) are
  refused. The scorer refuses a capture that has not finished every planned case, a case listed twice and a golden
  whose `MANIFEST.json` is not the one captured.
- **Checkpoint binding (v0.0.14-beta).** `golden_capture_score.py` refuses a capture of another checkpoint's pack: an
  original-weight capture's pack header SHA-256 must be the golden's (its metadata's `checkpoint`; a golden without
  one is 1017's), and an EXL3/FITQ map capture needs `--descriptor DESCRIPTOR` (the map's descriptor, whose SHA-256
  the capture recorded) whose `map.native_pack_header_digest` is the golden's pack header digest
  ([golden_score.md](../tools/golden_score.md)).
- **Reduced on the cards: `--capture_store=topk64|scores`.** Instead of writing every row, the cards that hold the
  head's parts reduce each landed row in place after the step (kernel_capture_score: the part's largest logit, its
  sums in double, its top 64 or the reference's tokens' logits) and the host combines the parts in double:
  `topk64` writes each case's `topk64.bin` in golden_score.py's compact layout (top 64 tokens and log probabilities,
  logsumexp, the scored token's log probability, the top-1 margin, the tail), 800 bytes a position, not 517,120;
  `scores` with `--capture_reference=REF` (a `topk64` capture, or any folder of `cases/<set>/<id>/topk64.bin` with
  the case's `prompt_ids.json` and `token_ids.json`) writes `scores.bin`, each position's KL against REF's row over
  its top 64 and tail bucket (score_compact's, before its clamp at 0), the scored token's NLL, logsumexp and both
  top 1s, and adds `kl_sum`, `nll_sum` and `top1_equal` to the case's `cases.jsonl` line. Each case's
  `metadata.json` names the store and its file's SHA-256 (`logits_sha256` null; `reference_sha256` for scores). The
  witnesses are the same. `scores` needs `--capture_rows` below the thin program's rows (its input goes up to a row
  the step did not land), so it is not for the exact PP5 route; `topk64` is.

```sh
anemone capture --capture_store=topk64 ... --capture_out=REF TABLES PACK            # the reference, once
anemone capture --capture_store=scores --capture_reference=REF ... --capture_out=OUT TABLES MAP
```

- **Scope:** one session, cold prompts (no prefix reuse, fork or snapshot), T=0 heads; not BATCH heads, not the
  offloaded head, not a speed measurement. The record's NLL, perplexity and top-1 agreement weight every position
  equally (tools/golden_score.md).

## 11. Monitoring, logs and receipts

Enable `--live_stats` for periodic counters and choose text, JSON or table formatting. The server stats endpoint and detached `stats` client report a running process without loading another model. The client accepts a numeric IPv4/IPv6 address, requires a port, and can print once. A client key file is a single-key file; it is not the named multi-user server key database. No credentials were read to validate this example:


```sh
anemone stats --host=127.0.0.1 --port=8321 --key_file=/secure/anemone-stats.key --interval_ms=1000 --format=table --once
```

Check: `stats_poll` — the 6 November 2026 build's native stats parser accepted; no connection or credential read. Receipt: examples.json.


Inspect readiness and placement logs before accepting traffic: selected cards, weight family, arithmetic/wire class, context/slot capacity, prepared rows/programs, loader receipts and free memory. Keep the command line, binary hash, commit, model/map/pack identity and any explicit layout together. A command that parses but fails planning is a refused run, not a performance sample. A server “ready” line is an allocation/startup event, not an official-equivalence proof.

For performance receipts include power settings, concurrency, prompt/output shape, temperature/seed policy, warm/cold status, cached tokens, prefix policy, native output counts, finish reasons, TTFT distributions and inter-token pauses. An allocation result at 1M and a benchmark at 65,536 are separate receipts. Keep control/candidate source epochs visible; inherited numbers are labeled throughout this manual.

Use a profile build for enabled timing hooks. Release compiles those hooks out: `--draft_trace` accepts only 0 in release and 0 or 1 in debug/thread/profile. `--linear_profile` accepts 0 or 1 in every build mode, subject to the selected recipe's precision requirements. Sanitizer results should state the build and test scope rather than imply GPU execution from a host-only pass.

`SIGINT` and `SIGTERM` stop the server. **SIGHUP reloads configured server keys transactionally**: a failed reload retains the old set, lifetime user totals retain their ordinals, and in-flight requests keep their authenticated username. Do not use SIGHUP as a shutdown command. This is the server's implemented signal contract; the main signal-array name alone is not sufficient to infer it. Closing/resetting a client connection cancels its active generation at the next step or removes its queued request. Streaming errors and cancellations must remain distinct from normal finish events. The engine drains in-flight work before releasing state. Every wait of it is bounded, but a launch is not: a step launched kernel by kernel (`--step_graphs=0`, a card whose step graphs are full, an image step, PP5's prompt chunks beside decoders) on a card that has stopped answering blocks in the driver once the card's launch queue is full. `--driver_call_limit_seconds` ends the server for that with status 3, also in its end where the launch blocked before the first signal or the engine's failure. One that blocks after the first signal, while the last answers and saves end, counts once these have ended or been given up. One that blocks behind them, as the cards are given back, holds the process until a second signal, or, after an engine's failure, until SIGALRM ends it. A card that has not ended its work 10 seconds after its close began stays open: a line says so (`cuda: card <address> has not ended its queued work (limit 10000 ms): it stays open, with its memory, until the process ends`), and the process ends with status 1, as after every failure of a card; each such card, and each decode lane or image queue of one, takes 10 seconds of its own. On a TP split a card that has not ended its work keeps its whole group open, and the line is `TP2 peer arenas retained after an unproven group drain: mask=0x<cards>` (bit c: card c of the run) in place of the first; the status is 1 as well. A second signal during these closes ends the process at once. `source/engine/cli/cli_serve.c`, `source/engine/server/server.h`.

## 12. Troubleshooting

### 12.1 Out of memory at 1M

First distinguish lexical acceptance, model/state planning, arena allocation, graph preparation and a runtime allocation failure. The `context_tokens` numeric maximum is not a guarantee that the selected slots, wide rows, BATCH forms, tails, graphs and scratch banks fit. Every slot reserves its own state; more slots multiply important allocations. A larger wide ladder adds prepared programs and workspace. Other processes and kept-free reservations reduce the available budget.

Start from the one-slot 1M recipe. For BATCH, keep wide1024/tail128/fine0; do not add the 2K compromise ladder. Check the actual card free-memory receipt. Reduce slot count or context when capacity is insufficient; do not disable validation or reinterpret an OOM as a parser bug. `card_memory_kept_free_mib` reserves more space, so increasing it reduces placement capacity. The main stable-prefix and fork opt-ins, and the separate branch-only small-copy/v5 features, have their own capacity and prepared-set evidence. Do not transfer a stable0 fit to stable1 or a checkpoint-bearing branch.

The historical 15/53 MiB headroom is small enough that a source change or an additional graph can invalidate it. No eight-slot 1M guarantee follows from either historical boot. The exact selected recipe and requested card set must be requalified in an authorized GPU window.

### 12.2 Boot failures and unsupported combinations

| Symptom | Likely cause and corrective action |
| --- | --- |
| Usage text, exit 2 | Check exact case, `--name=value`, decimal range, list arity, repeated option spellings and conflicting draft/speculative selectors, command scope and that every option is before the first file. |
| TP requires DSpark/reference CMP/context | Use DSpark/hybrid, reference CMP products, native PRO, rows≤8 and context≥16384. A scalar-row non-speculative raw command is not an admitted TP boot. |
| BF16 wire requires relaxed TP | Select relaxed/fast numerics explicitly and a TP placement; exact plus BF16 wire is refused. |
| TP5 refuses | Expected: TP5 remains branch-only. A recognized internal enum does not admit the geometry. |
| Axis command refuses | Axes are main; inspect invalid values, duplicate selectors, incompatible partial plans or a scope refusal for exact beyond one session, lossy fast, vision or mixed qualification. |
| A TP `load` command refuses | TP is an inference startup route here, not the load-only command's admitted path. |
| Original experiment refuses | Exact TP4_PRO pilots have strict exclusion lists. Do not join BATCH, wide experts, chunk core, overlap, code/owner or staging controls unless that composition is admitted. |
| Card/peer/program preparation fails | Check actual card classes/order, CUDA driver, topology, memory budgets and prepared row/state shape. Syntax success proves none of those resources. |
| Pack/map fails or digest mismatch | Use the correct prepared family and readable source extents. Restore matching original bytes or a valid receipted replica; do not bypass digests. |
| Snapshot is ignored | Check namespace, arithmetic salt, format version, token prefix and valid reach. A snapshot is not a durable Responses object. |
| Cache unexpectedly cold | Check complete identity set, scope, rendered tokens, prefix mode and cold provenance; missing exact-reuse boundary or a changed header can be sufficient. |
| Cache unexpectedly shared | Check scope1/2 and anonymous `-`; request IDs alone do not isolate a session. |
| HTTP400 | Read `error.param` and the message. Common causes are unsupported fields, strict tools, stored-response chains, malformed identity and an overfull context. |
| HTTP401/403 | Confirm server key permissions, bearer authentication and stats-user authorization. Do not print key files for diagnosis. |
| HTTP408 | The request came too slowly: its head must be whole 30 s after the connection (up to v0.0.18-beta head and body together had 600 s), its body 600 s after the head. Open the connection when the request is ready; a client, proxy or load balancer that opens connections ahead of their requests meets this. |
| HTTP503 / Retry-After | Queue or per-user waiting limit: capacity pressure, try again. So also from a server that stops, to every request without an answer yet: try again once it runs. On the elastic session pool also a request that the whole pool cannot hold, which every retry meets again: its message says whether fewer `max_tokens` or only a shorter prompt helps, and a larger pool takes it too. A failed engine is a 503 of `/health` alone; its server ends with a failure code. |
| `the drawn token's logit is no number` | A card's result holds NaN or infinity: faulty card memory, a kernel or a map. Since v0.0.19 this ends the engine, and with it the server, with a failure code instead of going out as text. Run the same prompt again and keep the line; if it comes back at the same position, check the map's digest, else the card. |
| Long pauses behind a prompt | Use an admitted exact chunk/decode cadence. More decode rounds can improve completion/pause while worsening new-request TTFT. |
| Same text but changed numerical receipt | Compare native selected/full logits and state, not just tokens. Policy-driven verifier widths and PRO layer boundaries can change arithmetic. |

### 12.3 CLI refusal examples

Stable-prefix and session-fork examples above are now accepted main commands. Small-copy, snapshot v5 and M25 remain checked main refusals:


```sh
anemone serve --placement=tp4_exl3 --speculative=2 --rows=8 --context_tokens=65536 --prefill_prefix_stable=1 --prefill_small_copy_rows=32 tokenizer.bin model.exl3map
```

Check: `copy32` — expected refusal of the 6 November 2026 build: usage: anemone load|generate|serve [--card_order=1,0,2] [--numerics=exact|relaxed|fast (default exact; relaxed/fast enable fixed alternate CMP sums)] [--placement=pp5|tp4_pro|tp4_exl3|tp2_pp2_pro|tp2_ Receipt: examples.json.



```sh
anemone serve --placement=tp4_exl3 --speculative=2 --rows=8 --context_tokens=65536 --session_snapshot_format=5 tokenizer.bin model.exl3map
```

Check: `branch_session_snapshot_format` — expected refusal of the 6 November 2026 build: usage: anemone load|generate|serve [--card_order=1,0,2] [--numerics=exact|relaxed|fast (default exact; relaxed/fast enable fixed alternate CMP sums)] [--placement=pp5|tp4_pro|tp4_exl3|tp2_pp2_pro|tp2_ Receipt: examples.json.



```sh
anemone serve --placement=tp4_exl3 --speculative=2 --rows=8 --context_tokens=65536 --tp_core_queries=1 tokenizer.bin model.exl3map
```

Check: `branch_m25` — expected refusal of the 6 November 2026 build: usage: anemone load|generate|serve [--card_order=1,0,2] [--numerics=exact|relaxed|fast (default exact; relaxed/fast enable fixed alternate CMP sums)] [--placement=pp5|tp4_pro|tp4_exl3|tp2_pp2_pro|tp2_ Receipt: examples.json.


A branch host-channel TP5 launch is also refused by this main parser:


```sh
anemone serve --placement=tp5 --tp5_host_channels=1 --speculative=2 --rows=8 tokenizer.bin original.anemone
```

Check: `branch_tp5_host` — expected refusal of the 6 November 2026 build: usage: anemone load|generate|serve [--card_order=1,0,2] [--numerics=exact|relaxed|fast (default exact; relaxed/fast enable fixed alternate CMP sums)] [--placement=pp5|tp4_pro|tp4_exl3|tp2_pp2_pro|tp2_ Receipt: examples.json.


### 12.4 Safe recovery and reproduction

Preserve the failing argv, stderr, binary/source hashes, source-family identity and any planning receipt before changing settings. Change one subsystem at a time where possible. A failed clone/backend operation can poison the engine; retrying a request on that process is not a substitute for a healthy restart. Use a fresh cold baseline when investigating reuse. Reproduce a reported performance problem with the same power, context allocation, source epoch and prefix policy before attributing it to one knob.

No GPU diagnostic command is hidden in this manual's validation scripts. The evidence binaries stop before file/socket/backend initialization, and the HTTP probe calls native request readers only. For an actual smoke or sanitizer run, coordinate an isolated GPU window with the owning session first.

## 13. Source map, version boundaries and example evidence

Current implementation and the [server profile guide](models/deepseek_v41_flash/SERVER_PROFILES.md) define
the supported contract. Dated parser checks and benchmark results retain their
original scope; a parser check does not load weights or qualify a full workload.

| Source | Purpose |
| --- | --- |
| `source/engine/cli/` | Numeric options, parser, resolved defaults and startup admission. |
| `source/engine/cli/cli_policy.h` | Weight-family, placement and numerical contracts. |
| `source/engine/server/server.h`, `source/engine/server/api/chat_completions.h` | HTTP, authentication and request contracts. |
| `source/engine/server/server_cache.c`, `source/engine/server/server_forks.c` | Cache and session identity. |
| `source/engine/server/api/server_responses_request.c` | Stateless Responses fields and explicit refusals. |
| `tools/cli/KNOBS.md`, `tools/cli/axes.json` | Reviewed knobs and axis registry. |

See [benchmark methods](models/deepseek_v41_flash/results/BENCHMARKS.md) for formulas and qualification limits,
and [development](DEVELOPMENT.md) for generators and host checks. Exact remains
the bounded one-session, capacity-512 original-weight recipe. Client templates
do not establish full agent, tool, reasoning or stored-response compatibility.

## 14. Alphabetical knob index

| Knob | Context | Availability |
| --- | --- | --- |
| [`--adopt`](#knob-adopt-replicate) | replicate | main |
| [`--a4nx_decode_pointer_steps`](models/deepseek_v41_flash/SERVING.md#knob-a4nx_decode_pointer_steps) | main CLI | main |
| [`--attention_pool_fp4`](models/deepseek_v41_flash/SERVING.md#knob-attention_pool_fp4) | main CLI | main |
| [`--batch_context_slabs`](models/deepseek_v41_flash/SERVING.md#knob-batch_context_slabs) | main CLI | main |
| [`--batch_core_once`](models/deepseek_v41_flash/SERVING.md#knob-batch_core_once) | main CLI | main |
| [`--batch_draft_rows`](models/deepseek_v41_flash/SERVING.md#knob-batch_draft_rows) | main CLI | main |
| [`--batch_draft_slots_head`](models/deepseek_v41_flash/SERVING.md#knob-batch_draft_slots_head) | main CLI | main |
| [`--batch_draft_wide`](models/deepseek_v41_flash/SERVING.md#knob-batch_draft_wide) | main CLI | main |
| [`--batch_grouped_rows`](models/deepseek_v41_flash/SERVING.md#knob-batch_grouped_rows) | main CLI | main |
| [`--batch_plan_ties`](#knob-batch_plan_ties) | main CLI | main |
| [`--batch_row_sets`](models/deepseek_v41_flash/SERVING.md#knob-batch_row_sets) | main CLI | main |
| [`--batch_rows`](#knob-batch_rows) | main CLI | main |
| [`--batch_step_us`](#knob-batch_step_us) | main CLI | main |
| [`--batch_tc_paired`](models/deepseek_v41_flash/SERVING.md#knob-batch_tc_paired) | main CLI | main |
| [`--batch_thin_bits`](models/deepseek_v41_flash/SERVING.md#knob-batch_thin_bits) | main CLI | main |
| [`--batch_verifiers`](#knob-batch_verifiers) | main CLI | main |
| [`--batch_wide_head`](models/deepseek_v41_flash/SERVING.md#knob-batch_wide_head) | main CLI | main |
| [`--bind_address`](#knob-bind_address) | main CLI | main |
| [`--cache_scope`](#knob-cache_scope) | main CLI | main |
| [`--card_memory_kept_free_mib`](#knob-card_memory_kept_free_mib) | main CLI | main |
| [`--card_order`](#knob-card_order) | main CLI | main |
| [`--category`](#knob-category) | main CLI | main |
| [`--chunks_in_flight`](#knob-chunks_in_flight) | main CLI | main |
| [`--cmp_order`](#knob-cmp_order) | main CLI | main |
| [`--concurrency`](#knob-concurrency) | main CLI | main |
| [`--context_tokens`](#knob-context_tokens) | main CLI | main |
| [`--core_softmax_once`](models/deepseek_v41_flash/SERVING.md#knob-core_softmax_once) | main CLI | main |
| [`--core_row_blocks`](models/deepseek_v41_flash/SERVING.md#knob-core_row_blocks) | main CLI | main |
| [`--expert_tile_rows`](models/deepseek_v41_flash/SERVING.md#knob-expert_tile_rows) | main CLI | main |
| [`--decode_lane`](models/deepseek_v41_flash/SERVING.md#knob-decode_lane) | main CLI | main |
| [`--decode_lane_hold`](models/deepseek_v41_flash/SERVING.md#knob-decode_lane_hold) | main CLI | main |
| [`--pair_users_from`](models/deepseek_v41_flash/SERVING.md#knob-pair_users_from) | main CLI | main |
| [`--pair_max_users`](models/deepseek_v41_flash/SERVING.md#knob-pair_max_users) | main CLI | main |
| [`--pair_target_rows`](models/deepseek_v41_flash/SERVING.md#knob-pair_target_rows) | main CLI | main |
| [`--pair_draft_top1`](models/deepseek_v41_flash/SERVING.md#knob-pair_draft_top1) | main CLI | main |
| [`--lane_pair_users_from`](models/deepseek_v41_flash/SERVING.md#knob-lane_pair_users_from) | main CLI | main |
| [`--lane_pair_steps`](models/deepseek_v41_flash/SERVING.md#knob-lane_pair_steps) | main CLI | main |
| [`--lane_more_steps_from`](models/deepseek_v41_flash/SERVING.md#knob-lane_more_steps_from) | main CLI | main |
| [`--dense_skinny_bf16`](models/deepseek_v41_flash/SERVING.md#knob-dense_skinny_bf16) | main CLI | main |
| [`--dense_skinny_f32`](models/deepseek_v41_flash/SERVING.md#knob-dense_skinny_f32) | main CLI | main |
| [`--dense_staged`](models/deepseek_v41_flash/SERVING.md#knob-dense_staged) | main CLI | main |
| [`--draft_base_us`](#knob-draft_base_us) | main CLI | main |
| [`--draft_bf16_operands`](models/deepseek_v41_flash/SERVING.md#knob-draft_bf16_operands) | main CLI | main |
| [`--draft_bf16_rows`](models/deepseek_v41_flash/SERVING.md#knob-draft_bf16_rows) | main CLI | main |
| [`--draft_block`](#knob-draft_block) | main CLI | main |
| [`--draft_calibration`](#knob-draft_calibration) | main CLI | main |
| [`--draft_learned_acceptance`](#knob-draft_learned_acceptance) | main CLI | main |
| [`--draft_lone_fixed`](#knob-draft_lone_fixed) | main CLI | main |
| [`--draft_policy`](#knob-draft_policy) | main CLI | main |
| [`--draft_positions`](#knob-draft_positions) | main CLI | main |
| [`--draft_probe_rounds`](#knob-draft_probe_rounds) | main CLI | main |
| [`--draft_quantized_embedding`](models/deepseek_v41_flash/SERVING.md#knob-draft_quantized_embedding) | main CLI | main |
| [`--draft_quantized_head`](models/deepseek_v41_flash/SERVING.md#knob-draft_quantized_head) | main CLI | main |
| [`--draft_race_percent`](models/deepseek_v41_flash/SERVING.md#knob-draft_race_percent) | main CLI | main |
| [`--head_screen`](models/deepseek_v41_flash/SERVING.md#knob-head_screen) | main CLI | main |
| [`--draft_lone_rounds`](#knob-draft_lone_rounds) | main CLI | main |
| [`--prefill_chat_turns`](#knob-prefill_chat_turns) | main CLI | main |
| [`--tp_chunk_kernels`](#knob-tp_chunk_kernels) | main CLI | main |
| [`--prefill_focus_share`](#knob-prefill_focus_share) | main CLI | main |
| [`--queue_pass_loads`](#knob-queue_pass_loads) | main CLI | main |
| [`--draft_round_steps`](#knob-draft_round_steps) | main CLI | main |
| [`--draft_row_us`](#knob-draft_row_us) | main CLI | main |
| [`--draft_sampled_block`](#knob-draft_sampled_block) | main CLI | main |
| [`--draft_session_acceptance`](#knob-draft_session_acceptance) | main CLI | main |
| [`--draft_start_economic`](#knob-draft_start_economic) | main CLI | main |
| [`--draft_tail_us`](#knob-draft_tail_us) | main CLI | main |
| [`--draft_threshold`](#knob-draft_threshold) | main CLI | main |
| [`--draft_trace`](#knob-draft_trace) | main CLI | main |
| [`--draft_usage`](#knob-draft_usage) | main CLI | main |
| [`--driver_call_limit_seconds`](#knob-driver_call_limit_seconds) | main CLI | main |
| [`--dsml_parsing`](#knob-dsml_parsing) | main CLI | main |
| [`--draft`](#knob-draft) | main CLI | main |
| [`--dump_draft_ring`](#knob-dump_draft_ring) | main CLI | main |
| [`--engram_shared`](#knob-engram_shared) | main CLI | main |
| [`--engram_ahead`](#knob-engram_ahead) | main CLI | main |
| [`--exactness`](#knob-exactness) | main CLI | main |
| [`--expert_scale_bits`](models/deepseek_v41_flash/SERVING.md#knob-expert_scale_bits) | main CLI | main |
| [`--exl3_expert_parts`](models/deepseek_v41_flash/SERVING.md#knob-exl3_expert_parts) | main CLI | main |
| [`--exl3_expert_rotation`](models/deepseek_v41_flash/SERVING.md#knob-exl3_expert_rotation) | main CLI | main |
| [`--exl3_fast_products`](models/deepseek_v41_flash/SERVING.md#knob-exl3_fast_products) | main CLI | main |
| [`--exl3_prefill_form`](models/deepseek_v41_flash/SERVING.md#knob-exl3_prefill_form) | main CLI | main |
| [`--exl3_tc_form`](models/deepseek_v41_flash/SERVING.md#knob-exl3_tc_form) | main CLI | main |
| [`--exl3_tc_group_combine`](models/deepseek_v41_flash/SERVING.md#knob-exl3_tc_group_combine) | main CLI | main |
| [`--exl3_tc_moe`](models/deepseek_v41_flash/SERVING.md#knob-exl3_tc_moe) | main CLI | main |
| [`--exl3_tc_product_blocks`](models/deepseek_v41_flash/SERVING.md#knob-exl3_tc_product_blocks) | main CLI | main |
| [`--exl3_tcp_two_blocks`](models/deepseek_v41_flash/SERVING.md#knob-exl3_tcp_two_blocks) | main CLI | main |
| [`--exl3_wide_entry`](models/deepseek_v41_flash/SERVING.md#knob-exl3_wide_entry) | main CLI | main |
| [`--fitq_decode_activate_ahead`](models/deepseek_v41_flash/SERVING.md#knob-fitq_decode_activate_ahead) | main CLI | main |
| [`--fitq_decode_down_stash`](models/deepseek_v41_flash/SERVING.md#knob-fitq_decode_down_stash) | main CLI | main |
| [`--fitq_decode_half_activation`](models/deepseek_v41_flash/SERVING.md#knob-fitq_decode_half_activation) | main CLI | main |
| [`--fitq_decode_integer_sums`](models/deepseek_v41_flash/SERVING.md#knob-fitq_decode_integer_sums) | main CLI | main |
| [`--fitq_decode_k_order`](models/deepseek_v41_flash/SERVING.md#knob-fitq_decode_k_order) | main CLI | main |
| [`--fitq_decode_lean_items`](models/deepseek_v41_flash/SERVING.md#knob-fitq_decode_lean_items) | main CLI | main |
| [`--fitq_decode_pointer_passes`](models/deepseek_v41_flash/SERVING.md#knob-fitq_decode_pointer_passes) | main CLI | main |
| [`--fitq_decode_two_blocks`](models/deepseek_v41_flash/SERVING.md#knob-fitq_decode_two_blocks) | main CLI | main |
| [`--fitq_layer_input_scales`](models/deepseek_v41_flash/SERVING.md#knob-fitq_layer_input_scales) | main CLI | main |
| [`--fitq_prefill_form`](models/deepseek_v41_flash/SERVING.md#knob-fitq_prefill_form) | main CLI | main |
| [`--fitq_prefill_row_sums`](models/deepseek_v41_flash/SERVING.md#knob-fitq_prefill_row_sums) | main CLI | main |
| [`--fitq_shared_operand_rows`](models/deepseek_v41_flash/SERVING.md#knob-fitq_shared_operand_rows) | main CLI | main |
| [`--floor_gib`](#knob-floor_gib-replicate) | replicate | main |
| [`--focus`](#knob-focus) | main CLI | main |
| [`--format`](#knob-format-stats) | stats | main |
| [`--full_steps`](#knob-full_steps) | main CLI | main |
| [`--generated_tokens`](#knob-generated_tokens) | main CLI | main |
| [`--help-scheduling`](#knob-help-scheduling) | main CLI | main |
| [`--host`](#knob-host-stats) | stats | main |
| [`--hybrid_lookup_min`](#knob-hybrid_lookup_min) | main CLI | main |
| [`--hybrid_lookup_prior`](#knob-hybrid_lookup_prior) | main CLI | main |
| [`--ignore_eos`](#knob-ignore_eos) | main CLI | main |
| [`--image_allow_private`](#knob-image_allow_private) | main CLI | main |
| [`--image_download`](#knob-image_download) | main CLI | main |
| [`--image_encoder_by_fit`](#knob-image_encoder_by_fit) | main CLI | main |
| [`--image_prefix`](#knob-image_prefix) | main CLI | main |
| [`--image_queue`](#knob-image_queue) | main CLI | main |
| [`--image_session_rows`](#knob-image_session_rows) | main CLI | main |
| [`--image_tokens`](#knob-image_tokens) | main CLI | main |
| [`--index_keys_fp4`](models/deepseek_v41_flash/SERVING.md#knob-index_keys_fp4) | main CLI | main |
| [`--index_scan_segments`](models/deepseek_v41_flash/SERVING.md#knob-index_scan_segments) | main CLI | main |
| [`--index_span_kernels`](models/deepseek_v41_flash/SERVING.md#knob-index_span_kernels) | main CLI | main |
| [`--interval_ms`](#knob-interval_ms-stats) | stats | main |
| [`--kernel_stack_release`](#knob-kernel_stack_release) | main CLI | main |
| [`--key_file`](#knob-key_file) | main CLI | main |
| [`--key_file`](#knob-key_file-stats) | stats | main |
| [`--layout`](#knob-layout) | main CLI | main |
| [`--linear_order`](#knob-linear_order) | main CLI | main |
| [`--linear_profile`](#knob-linear_profile) | main CLI | main |
| [`--live_stats_format`](#knob-live_stats_format) | main CLI | main |
| [`--live_stats`](#knob-live_stats) | main CLI | main |
| [`--lookup_ngram_max`](#knob-lookup_ngram_max) | main CLI | main |
| [`--lookup_ngram_min`](#knob-lookup_ngram_min) | main CLI | main |
| [`--map_reads`](#knob-map_reads) | main CLI | main |
| [`--metrics`](#knob-metrics) | main CLI | main |
| [`--model`](#knob-model) | main CLI | main |
| [`--model_alias`](#knob-model_alias) | main CLI | main |
| [`--numerics`](#knob-numerics) | main CLI | main |
| [`--official_hc_rows`](models/deepseek_v41_flash/SERVING.md#knob-official_hc_rows) | main CLI | main |
| [`--official_reference`](models/deepseek_v41_flash/SERVING.md#knob-official_reference) | main CLI | main |
| [`--once`](#knob-once-stats) | stats | main |
| [`--original_batch`](models/deepseek_v41_flash/SERVING.md#knob-original_batch) | main CLI | main |
| [`--original_chunk_core`](models/deepseek_v41_flash/SERVING.md#knob-original_chunk_core) | main CLI | main |
| [`--original_dense_shards`](models/deepseek_v41_flash/SERVING.md#knob-original_dense_shards) | main CLI | branch, not in main yet |
| [`--original_dense_staged`](models/deepseek_v41_flash/SERVING.md#knob-original_dense_staged) | main CLI | main |
| [`--original_queries_piece`](models/deepseek_v41_flash/SERVING.md#knob-original_queries_piece) | main CLI | branch, not in main yet |
| [`--original_wide_experts`](models/deepseek_v41_flash/SERVING.md#knob-original_wide_experts) | main CLI | main |
| [`--pipeline_arrival`](#knob-pipeline_arrival) | main CLI | main |
| [`--pipeline_order`](#knob-pipeline_order) | main CLI | main |
| [`--pipeline_retire`](#knob-pipeline_retire) | main CLI | main |
| [`--pipeline_steps`](#knob-pipeline_steps) | main CLI | main |
| [`--placement`](#knob-placement) | main CLI | main |
| [`--port`](#knob-port) | main CLI | main |
| [`--port`](#knob-port-stats) | stats | main |
| [`--prefill_chunk_rows`](#knob-prefill_chunk_rows) | main CLI | main |
| [`--prefill_cone_skip`](#knob-prefill_cone_skip) | main CLI | main |
| [`--prefill_cone`](#knob-prefill_cone) | main CLI | main |
| [`--prefill_dead_halves`](models/deepseek_v41_flash/SERVING.md#knob-prefill_dead_halves) | main CLI | main |
| [`--prefill_decode_every`](#knob-prefill_decode_every) | main CLI | main |
| [`--prefill_decode_rounds`](#knob-prefill_decode_rounds) | main CLI | main |
| [`--prefill_decode_rows`](#knob-prefill_decode_rows) | main CLI | main |
| [`--prefill_decode_share`](#knob-prefill_decode_share) | main CLI | main |
| [`--prefill_decode_waiters`](#knob-prefill_decode_waiters) | main CLI | main |
| [`--prefill_fast_plan`](#knob-prefill_fast_plan) | main CLI | main |
| [`--prefill_first`](#knob-prefill_first) | main CLI | main |
| [`--prefill_front_tail`](#knob-prefill_front_tail) | main CLI | main |
| [`--prefill_join_tail`](#knob-prefill_join_tail) | main CLI | main |
| [`--prefill_ladder_1024`](#knob-prefill_ladder_1024) | main CLI | main |
| [`--prefill_ladder_1536`](#knob-prefill_ladder_1536) | main CLI | main |
| [`--prefill_ladder_fine`](#knob-prefill_ladder_fine) | main CLI | main |
| [`--prefill_ladder_halves`](#knob-prefill_ladder_halves) | main CLI | main |
| [`--prefill_lead_chunks`](#knob-prefill_lead_chunks) | main CLI | main |
| [`--prefill_margin`](#knob-prefill_margin) | main CLI | main |
| [`--prefill_order_wait`](#knob-prefill_order_wait) | main CLI | main |
| [`--prefill_order`](#knob-prefill_order) | main CLI | main |
| [`--prefill_prefix_stable`](#knob-prefill_prefix_stable) | main CLI | main |
| [`--prefill_prompt_chunks`](#knob-prefill_prompt_chunks) | main CLI | main |
| [`--prefill_small_copy_rows`](#knob-prefill_small_copy_rows) | main CLI | branch, not in main yet |
| [`--prefill_tail_overlay`](models/deepseek_v41_flash/SERVING.md#knob-prefill_tail_overlay) | main CLI | main |
| [`--prefill_shared_chunks`](#knob-prefill_shared_chunks) | main CLI | main |
| [`--prefill_mixed_chunks`](#knob-prefill_mixed_chunks) | main CLI | main |
| [`--prefill_tail_rows`](#knob-prefill_tail_rows) | main CLI | main |
| [`--prefill_tail_sets`](models/deepseek_v41_flash/SERVING.md#knob-prefill_tail_sets) | main CLI | main |
| [`--prefill_thin_tail`](#knob-prefill_thin_tail) | main CLI | main |
| [`--prefix_reuse_exact`](#knob-prefix_reuse_exact) | main CLI | main |
| [`--prefix_reuse`](#knob-prefix_reuse) | main CLI | main |
| [`--prefix_reuse_tokens`](#knob-prefix_reuse_tokens) | main CLI | main |
| [`--pro_emulation`](#knob-pro_emulation) | main CLI | main |
| [`--prompt_token_ids`](#knob-prompt_token_ids) | main CLI | main |
| [`--prune`](#knob-prune-replicate) | replicate | main |
| [`--queue_depth`](#knob-queue_depth) | main CLI | main |
| [`--queue_overtakes`](#knob-queue_overtakes) | main CLI | main |
| [`--rate_mib`](#knob-rate_mib-replicate) | replicate | main |
| [`--reader_threads_per_copy`](#knob-reader_threads_per_copy) | main CLI | main |
| [`--reasoning_effort`](#knob-reasoning_effort) | main CLI | main |
| [`--routed_first`](models/deepseek_v41_flash/SERVING.md#knob-routed_first) | main CLI | main |
| [`--rows`](#knob-rows) | main CLI | main |
| [`--sampler_top_k_single`](models/deepseek_v41_flash/SERVING.md#knob-sampler_top_k_single) | main CLI | main |
| [`--seed`](#knob-seed) | main CLI | main |
| [`--session_directory`](#knob-session_directory) | main CLI | main |
| [`--session_fork`](#knob-session_fork) | main CLI | main |
| [`--session_grace_seconds`](#knob-session_grace_seconds) | main CLI | main |
| [`--session_host_copy`](#knob-session_host_copy) | main CLI | main |
| [`--session_idle_save_seconds`](#knob-session_idle_save_seconds) | main CLI | main |
| [`--session_file_limit_seconds`](#knob-session_file_limit_seconds) | main CLI | main |
| [`--session_directory_mib`](#knob-session_directory_mib) | main CLI | main |
| [`--session_load_tokens`](#knob-session_load_tokens) | main CLI | main |
| [`--shared_prefix_tokens`](#knob-shared_prefix_tokens) | main CLI | main |
| [`--session_save_tokens`](#knob-session_save_tokens) | main CLI | main |
| [`--session_pool`](#knob-session_pool) | main CLI | main |
| [`--session_pool_ahead`](#knob-session_pool_ahead) | main CLI | main |
| [`--session_pool_growth`](#knob-session_pool_growth) | main CLI | main |
| [`--session_pool_tokens`](#knob-session_pool_tokens) | main CLI | main |
| [`--session_slots`](#knob-session_slots) | main CLI | main |
| [`--session_snapshot_format`](#knob-session_snapshot_format) | main CLI | branch, not in main yet |
| [`--side_copies`](#knob-side_copies) | main CLI | main |
| [`--span_core`](models/deepseek_v41_flash/SERVING.md#knob-span_core) | main CLI | main |
| [`--speculative_depth`](#knob-speculative_depth) | main CLI | main |
| [`--speculative`](#knob-speculative) | main CLI | main |
| [`--stats_users`](#knob-stats_users) | main CLI | main |
| [`--step_graphs`](#knob-step_graphs) | main CLI | main |
| [`--step_shell_kernels`](models/deepseek_v41_flash/SERVING.md#knob-step_shell_kernels) | main CLI | main |
| [`--temperature`](#knob-temperature) | main CLI | main |
| [`--top_p`](#knob-top_p) | main CLI | main |
| [`--tp5_expert_csf`](models/deepseek_v41_flash/SERVING.md#knob-tp5_expert_csf) | main CLI | branch, not in main yet |
| [`--tp5_expert_sidecar`](models/deepseek_v41_flash/SERVING.md#knob-tp5_expert_sidecar) | main CLI | branch, not in main yet |
| [`--tp5_host_channels`](models/deepseek_v41_flash/SERVING.md#knob-tp5_host_channels) | main CLI | branch, not in main yet |
| [`--tp5_original_draft`](models/deepseek_v41_flash/SERVING.md#knob-tp5_original_draft) | main CLI | branch, not in main yet |
| [`--tp5_pro_third`](models/deepseek_v41_flash/SERVING.md#knob-tp5_pro_third) | main CLI | branch, not in main yet |
| [`--tp_attention_owner`](models/deepseek_v41_flash/SERVING.md#knob-tp_attention_owner) | main CLI | main |
| [`--tp_bf16_slab_rings`](models/deepseek_v41_flash/SERVING.md#knob-tp_bf16_slab_rings) | main CLI | main |
| [`--tp_chunk_core`](models/deepseek_v41_flash/SERVING.md#knob-tp_chunk_core) | main CLI | main |
| [`--tp_compact_scratch`](models/deepseek_v41_flash/SERVING.md#knob-tp_compact_scratch) | main CLI | main |
| [`--tp_code_wire`](models/deepseek_v41_flash/SERVING.md#knob-tp_code_wire) | main CLI | main |
| [`--tp_core_compact_halves`](models/deepseek_v41_flash/SERVING.md#knob-tp_core_compact_halves) | main CLI | main |
| [`--tp_core_heads`](models/deepseek_v41_flash/SERVING.md#knob-tp_core_heads) | main CLI | main |
| [`--tp_core_queries`](models/deepseek_v41_flash/SERVING.md#knob-tp_core_queries) | main CLI | branch, not in main yet |
| [`--tp_decode_round_once`](models/deepseek_v41_flash/SERVING.md#knob-tp_decode_round_once) | main CLI | main |
| [`--tp_draft_layers`](models/deepseek_v41_flash/SERVING.md#knob-tp_draft_layers) | main CLI | main |
| [`--tp_draft_shards`](models/deepseek_v41_flash/SERVING.md#knob-tp_draft_shards) | main CLI | main |
| [`--tp_draft_top_p`](models/deepseek_v41_flash/SERVING.md#knob-tp_draft_top_p) | main CLI | main |
| [`--tp_exact_dense`](models/deepseek_v41_flash/SERVING.md#knob-tp_exact_dense) | main CLI | main |
| [`--tp_exchange_priority`](models/deepseek_v41_flash/SERVING.md#knob-tp_exchange_priority) | main CLI | main |
| [`--tp_front_branch`](models/deepseek_v41_flash/SERVING.md#knob-tp_front_branch) | main CLI | main |
| [`--tp_full_split_overlap`](models/deepseek_v41_flash/SERVING.md#knob-tp_full_split_overlap) | main CLI | main |
| [`--tp_gather_balance`](models/deepseek_v41_flash/SERVING.md#knob-tp_gather_balance) | main CLI | main |
| [`--tp_graph_branches`](models/deepseek_v41_flash/SERVING.md#knob-tp_graph_branches) | main CLI | main |
| [`--tp_graph_parts`](models/deepseek_v41_flash/SERVING.md#knob-tp_graph_parts) | main CLI | main |
| [`--tp_head_mma`](models/deepseek_v41_flash/SERVING.md#knob-tp_head_mma) | main CLI | main |
| [`--tp_head_shards`](models/deepseek_v41_flash/SERVING.md#knob-tp_head_shards) | main CLI | main |
| [`--tp_head_stream`](models/deepseek_v41_flash/SERVING.md#knob-tp_head_stream) | main CLI | main |
| [`--tp_images`](models/deepseek_v41_flash/SERVING.md#knob-tp_images) | main CLI | main |
| [`--image_wide_blocks`](models/deepseek_v41_flash/SERVING.md#knob-image_wide_blocks) | main CLI | main |
| [`--tp_index_share`](models/deepseek_v41_flash/SERVING.md#knob-tp_index_share) | main CLI | main |
| [`--tp_embedding_in_host`](models/deepseek_v41_flash/SERVING.md#knob-tp_embedding_in_host) | main CLI | main |
| [`--tp_index_key_shares`](models/deepseek_v41_flash/SERVING.md#knob-tp_index_key_shares) | main CLI | main |
| [`--tp_engram_split`](models/deepseek_v41_flash/SERVING.md#knob-tp_engram_split) | main CLI | main |
| [`--tp_index_span`](models/deepseek_v41_flash/SERVING.md#knob-tp_index_span) | main CLI | main |
| [`--tp_launch_trims`](models/deepseek_v41_flash/SERVING.md#knob-tp_launch_trims) | main CLI | main |
| [`--tp_load_copy_split`](#knob-tp_load_copy_split) | main CLI | main |
| [`--tp_load_host_threads`](#knob-tp_load_host_threads) | main CLI | main |
| [`--tp_load_reads_per_copy`](#knob-tp_load_reads_per_copy) | main CLI | main |
| [`--tp_load_threads`](#knob-tp_load_threads) | main CLI | main |
| [`--tp_ordered_wide`](models/deepseek_v41_flash/SERVING.md#knob-tp_ordered_wide) | main CLI | main |
| [`--tp_parallel_launch`](#knob-tp_parallel_launch) | main CLI | main |
| [`--tp_piece_rings`](models/deepseek_v41_flash/SERVING.md#knob-tp_piece_rings) | main CLI | main |
| [`--tp_pipeline_overlap`](#knob-tp_pipeline_overlap) | main CLI | main |
| [`--tp_pipeline_timer_slack`](#knob-tp_pipeline_timer_slack) | main CLI | main |
| [`--tp_pool_chunk`](models/deepseek_v41_flash/SERVING.md#knob-tp_pool_chunk) | main CLI | main |
| [`--tp_pool_gather`](models/deepseek_v41_flash/SERVING.md#knob-tp_pool_gather) | main CLI | main |
| [`--tp_queries_piece`](models/deepseek_v41_flash/SERVING.md#knob-tp_queries_piece) | main CLI | main |
| [`--tp_replicated_embedding`](models/deepseek_v41_flash/SERVING.md#knob-tp_replicated_embedding) | main CLI | main |
| [`--tp_ring_column_owners`](models/deepseek_v41_flash/SERVING.md#knob-tp_ring_column_owners) | main CLI | main |
| [`--tp_ring_live_rows`](models/deepseek_v41_flash/SERVING.md#knob-tp_ring_live_rows) | main CLI | main |
| [`--tp_router_first_whole`](models/deepseek_v41_flash/SERVING.md#knob-tp_router_first_whole) | main CLI | main |
| [`--tp_router_gather_rows`](models/deepseek_v41_flash/SERVING.md#knob-tp_router_gather_rows) | main CLI | main |
| [`--tp_router_mma`](models/deepseek_v41_flash/SERVING.md#knob-tp_router_mma) | main CLI | main |
| [`--tp_split_least_rows`](models/deepseek_v41_flash/SERVING.md#knob-tp_split_least_rows) | main CLI | main |
| [`--tp_split_overlap`](models/deepseek_v41_flash/SERVING.md#knob-tp_split_overlap) | main CLI | main |
| [`--tp_trunk_mma_fused`](models/deepseek_v41_flash/SERVING.md#knob-tp_trunk_mma_fused) | main CLI | main |
| [`--tp_trunk_mma_thin_splits`](models/deepseek_v41_flash/SERVING.md#knob-tp_trunk_mma_thin_splits) | main CLI | main |
| [`--tp_trunk_mma`](models/deepseek_v41_flash/SERVING.md#knob-tp_trunk_mma) | main CLI | main |
| [`--tp_trunk_shape_slices`](models/deepseek_v41_flash/SERVING.md#knob-tp_trunk_shape_slices) | main CLI | main |
| [`--tp_wide_exchange`](models/deepseek_v41_flash/SERVING.md#knob-tp_wide_exchange) | main CLI | main |
| [`--tp_wire_bf16`](models/deepseek_v41_flash/SERVING.md#knob-tp_wire_bf16) | main CLI | main |
| [`--turbo_load`](#knob-turbo_load) | main CLI | main |
| [`--user_queue_depth`](#knob-user_queue_depth) | main CLI | main |
| [`--user`](#knob-user-keygen) | keygen | main |
| [`--wide_rows`](#knob-wide_rows) | main CLI | main |
| [`DIAG_DRAFT_PROBE`](models/deepseek_v41_flash/SERVING.md#knob-diag_draft_probe) | environment | main diagnostic |
| [`DIAG_DRAFT_SKIP_FFN`](models/deepseek_v41_flash/SERVING.md#knob-diag_draft_skip_ffn) | environment | main diagnostic |
| [`DIAG_DRAFT_STAGES`](models/deepseek_v41_flash/SERVING.md#knob-diag_draft_stages) | environment | main diagnostic |
| [`DIAG_STATE_DIGESTS`](#knob-diag_state_digests) | environment | main diagnostic |
| [`DIAG_MOE_STATS`](#knob-diag_moe_stats) | environment | main diagnostic |
| [`DIAG_MOE_ROWS`](#knob-diag_moe_rows) | environment | main diagnostic |
| [`DIAG_SAMPLER_NUCLEUS`](#knob-diag_sampler_nucleus) | environment | main diagnostic |
