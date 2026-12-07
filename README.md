# Anemone v0.0.10-beta

SPDX-License-Identifier: AGPL-3.0-or-later

Anemone is a native C11/CUDA inference engine for DeepSeek-V4.1-Flash-1017.
Copyright (C) 2026 Fabiano Anemone <fabiano.anemone@gmail.com>.

**Beta software:** This project is experimental and may still contain bugs.
It is developed with careful coding practices, sanitizers in debug/test builds,
and many test cases.

Features include **experimental vision support** for PNG/JPEG image inputs and an
included [pi.dev configuration template](docs/USAGE.md#67-pi-configuration).
Vision execution and quality qualification remain incomplete; the original exact
recipe is text-only. See the [user manual](docs/USAGE.md) for input and profile limits.

## What makes Anemone different

- **Turbo load.** Verified copies of the model on every local NVMe drive are read in parallel as one weighted array,
  with O_DIRECT and io_uring, checking each chunk's digest as it is read. The engine finds the copies by their
  receipts, so there is no RAID to set up. A prepared model is serving in **30 s (EXL3 TP4) and 48 s (original PP5)**,
  against about 205 s to 10 minutes for the vLLM-based engines on the same cards
  ([A11](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#a-identity-provenance-packaging)).
- **Turbo Engram.** The 189 GiB of Engram n-gram tables stay in host RAM by default. When they don't fit, the engine
  keeps the largest share that does, reads the rest from NVMe and prints why. Disk tables are read a whole step at a
  time on io_uring threads for each copy, with every block verified and a stalled read retried on another copy.
  Serving PP5 from disk, a 131K-token cold prefill took **27.4 s against 27.2 s from RAM**. Decode was 2.2 % slower
  at one session and equal at four and eight ([ENGRAM_PLACEMENT.md](docs/models/deepseek_v41_flash/ENGRAM_PLACEMENT.md)).
- **Mining cards plus one workstation card.** The original FP8/FP4 weights run as a five-stage pipeline over four CMP
  170HX and one RTX PRO 6000 Blackwell, with native Blackwell arithmetic on the PRO. In the comparison below it has
  the fastest strict cold prefill (**4,006 tok/s**, the CMPs at 150 W) and the highest Fraser aggregates at four and
  eight users. EXL3 runs on the four CMP 170HX alone. PP5's default prefills a 1M-token prompt at **4,375 tok/s** and
  decodes after it at **89.4 tok/s**, v0.0.9-beta's speed with the same outputs; the lossy fast tier with
  `--focus=prefill` prefills it at **6,558 tok/s** ([below](#v0010-beta-against-v009-beta-2-december-2026)).
- **Four 1M sessions on the four CMPs.** GPU split TP4_A4NX (`--placement=tp4_a4nx`, opt-in) serves the 2.2 bpw A4NX map
  of DeepSeek-V4.1-Flash-1017 with TP4_EXL3's engine: 4 sessions of 1M where the 2.9 bpw map fits one, four 1M prompts
  prefilled together at **3,808 tok/s** and decoded at **243.7 tok/s** in all. On the comparison's commands
  (65,536 tokens x 8 sessions) it has the fastest donor decode in the comparison below: **375.6 tok/s** at one
  structured stream and **995.0 tok/s** at eight. It trades quality for that: 93.89 % top-1 agreement with the exact
  reference on the golden corpus, against 96.20 % for the 2.9 bpw map.
- **Batching chosen at startup.** A TP4_EXL3 or TP4_A4NX serve asks, before it loads anything, how many sessions its
  batched recipe fits, and runs it when that holds the sessions configured, up to 8. Prompts with about as many tokens
  left share the prefill instead of waiting for each other, so four 1M prompts get their first tokens together, and a
  prompt with under half as many tokens left still goes first.
- **1M tokens for every session.** Each session gets the full 1,048,576-token context by default, and the startup
  fit serves as many sessions as the cards hold ([below](#sessions-and-context)). PP5's lossy fast tier
  (`--exactness=fast`) keeps the attention pools as the reference's FP4 records and fits 12 sessions of 1M where the
  default fits 6.
- **Exactness by choice.** The exact profile reproduces the pinned original serial reference: over 263 positions all
  34,000,640 full-vocabulary F32 logits match (XR57, the exact recipe's qualification,
  [original_reference_serial_m1](tools/models/deepseek_v41_flash/cli/AXES.md#original_reference_serial_m1)). It is the reference the golden
  scores compare against: over all 435 golden cases (66,409 positions) the default routes reach 98.01 % (PP5),
  98.01 % (TP4_PRO), 96.20 % (TP4_EXL3) and 93.89 % (the A4NX map) top-1 agreement with it ([GOLDEN_METRICS.md](docs/models/deepseek_v41_flash/results/GOLDEN_METRICS.md)). Four profile axes
  (category, exactness, concurrency, focus) pick the rest.
- **Lossless, compact state.** FP16 state carriers at about 3,200 bytes per token per card: the smallest lossless
  footprint in the comparison ([H7](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#h-kv-cache-and-state-memory)).
- **Storage autotune.** `anemone autotune` prepares and verifies the copies and tunes the load and the Engram step
  I/O for each machine, in separate stages with their own parameters: the copy stage records its decisions beside the
  profile, the load stage writes the profile's load section, and the Engram stage, replaying real prompts, its engram
  section ([STORAGE_PROFILE.md](docs/user/STORAGE_PROFILE.md)).
- **Proven changes.** Every merge has CPU proof on the reference machine:
  - address, thread and undefined-behaviour sanitizers;
  - an adversarial review of the code;
  - object or dry-run identity outside its intended changes.
  GPU output identity is checked at the [release check](RELEASE_NOTES.md#release-check), on PP5, TP4_PRO, TP4_EXL3 and
  TP4_A4NX.
- **Small and self-contained.** C11 host code and CUDA kernels, linking only libc, libm and the CUDA driver. Formats,
  hashing, asynchronous I/O and the HTTP server are all implemented in the tree.

## Sessions and context

Every session gets the full 1M context (`--context_tokens=1048576`, the default). The number of sessions defaults
to `--session_slots=max`: at startup the engine fits as many full-context sessions as the cards hold, and prints
`session slots: max -> N of 1048576 tokens each`. A context is never shrunk automatically. If not even one session
fits, the start is refused.

| Profile and placement | Sessions at 1M (default) |
| --- | ---: |
| Original weights, PP5 (4 × CMP 170HX + RTX PRO 6000), the default | 6 |
| Original weights, PP5, `--exactness=fast` (FP4 attention pool records, lossy) | 12 (8 with `--focus=prefill`) |
| Original weights, `--placement=tp4_pro` | 1 (the memory holds 2, which do not serve: see the Limits) |
| EXL3 balanced, TP4, 2.9 bpw map (default) | 1 |
| A4NX, `--placement=tp4_a4nx` (2.2 bpw map, opt-in, lossy) | 4 (on BATCH, chosen at startup) |
| EXL3, TP4, 2.68 bpw map (opt-in, no quality claim yet) | 2 (memory fit of 16 Nov; 2 x 1M is unmeasured: see the Limits) |
| Original exact | 1 session of 512 tokens (bounded recipe) |

Measured with the startup fit of a plain default serve of each placement on the reference machine, with no other
engine on the cards: the placement, the tables, the pack or map and its verified copies, and no other option. PP5 was
measured on 17 Nov 2026 (v0.0.4-alpha) and again on 2 Dec 2026 (v0.0.10-beta, 6; 12 with `--exactness=fast`), TP4_PRO
and EXL3 on 30 Nov 2026 (v0.0.9-beta), TP4_A4NX on 2 Dec 2026 (v0.0.10-beta), the 2.68 bpw map on 16 Nov 2026
(v0.0.3-alpha). TP4_PRO's memory holds 2 sessions of 1M, but 2 x 1M
tokens fault on the first request ([RELEASE_NOTES.md](RELEASE_NOTES.md)'s Limits), so its fit holds at most 6 sessions
and 1.5M session tokens, the plans that served with every slot busy, and the start prints `session slots: max -> 1 of
1048576 tokens each`; a start whose first card keeps under 1280 MiB after the arenas is refused. For PP5 that is
`serve --placement=pp5` with the tables and the pack only: the default resolver applies the PP5 base recipe itself, and
the start prints `session slots: max -> 6 of 1048576 tokens each` (5 on v0.0.3-alpha). On 16 Nov 2026 it was
ready in about 24 s, loading 195 GiB of host
memory at 16.6 GiB/s from three verified copies. That start read each copy with 2 PP loader readers; the default is now
4, which loaded real PP5 serves in 16.42 s against 17.03 s with 2
([`--reader_threads_per_copy`](docs/USAGE.md#knob-reader_threads_per_copy)). The benchmark recipes in
[SERVER_PROFILES.md](docs/models/deepseek_v41_flash/SERVER_PROFILES.md) pin 65,536 tokens × 8 sessions for the comparison runs: drop those two
options to serve 1M sessions. More memory per card, or a smaller context, fits more sessions.

To trade context for sessions by hand:
- `--context_tokens=N`: the context of every session, a multiple of 16, at least 16,384 on TP placements. For
  example, v0.0.8-alpha's original balanced PP5 recipe (L4) fit 30 sessions at `--context_tokens=65536` (28 on
  v0.0.3-alpha); v0.0.9-beta's R5 recipe was not re-measured at that context.
- `--session_slots=N`: a fixed count. A count the cards cannot hold is refused before the load, with the most that
  fit.

See [SERVER_PROFILES.md](docs/models/deepseek_v41_flash/SERVER_PROFILES.md#memory-slots-context-and-1m) for the memory options.

## First-time setup: replicas and autotune

Run this once per machine, and again after adding or replacing a drive.
[STORAGE_PROFILE.md](docs/user/STORAGE_PROFILE.md) has every option.

1. **Prepare the model packs** ([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)) and build ([BUILD.md](BUILD.md)).
2. **Copy the pack to your other NVMe drives.** The copy stage finds the local drives, copies the pack and verifies
   every chunk. It writes the receipts that serving uses to find the copies:
   ```sh
   anemone autotune /srv/model.anemone --stage=copy --profile=/srv/runtime/storage-profile.json
   ```
   Copies live in `<mount>/anemone_engram_rnd/replicas/`, owned by the user that runs the engine. On a mount whose
   root that user cannot write, create `<mount>/anemone_engram_rnd` once and give it to that user (`sudo mkdir`,
   `sudo chown`). Give `--target=<mount>/anemone_engram_rnd/replicas/<name>.anemone` to choose drives yourself. A run
   that stops resumes when you run the same command again.
3. **Tune the load (optional).** The load stage measures the TP host load on these copies and writes a candidate
   section into the profile. `--qualify` enables it:
   ```sh
   anemone autotune /srv/model.anemone --stage=load --profile=/srv/runtime/storage-profile.json
   anemone autotune /srv/model.anemone --stage=load --profile=/srv/runtime/storage-profile.json --qualify
   ```
4. **Tune the Engram step I/O (optional).** It matters only when the Engram fit puts tables on disk. The Engram
   stage replays real prompts through serving's step I/O on these copies and writes a candidate section into the
   profile; `--qualify` enables it. Make its token files from the prompts of the public golden dataset
   ([anoane/anemone-ds41f1017-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden)), one
   messages file a prompt, with `tools/models/deepseek_v41_flash/measure/engram_trace` (`make -f tools/models/deepseek_v41_flash/measure/engram_trace.mk`):
   ```sh
   build/release/engram_trace tokenize tokenizer.bin prompt1.json /srv/prompt1_ids.u32
   anemone autotune /srv/model.anemone --stage=engram --tokens=/srv/prompt1_ids.u32 --tokens=/srv/prompt2_ids.u32 --profile=/srv/runtime/storage-profile.json
   anemone autotune /srv/model.anemone --stage=engram --profile=/srv/runtime/storage-profile.json --qualify
   ```
   `anemone autotune /srv/model.anemone --tokens=... --profile=...` without `--stage` runs steps 2, 3 and 4 in order
   and skips a stage whose section already names this pack and these copies (`--retune` measures it again).
5. **Serve** with a command from [SERVER_PROFILES.md](docs/models/deepseek_v41_flash/SERVER_PROFILES.md). Turbo load opens the verified copies
   by itself: the startup lines `turbo load: copy N <path>` name them. The Engram fit prints where the tables go
   (`engram ram percent: …`). The engine numbers the visible cards by PCI address itself, whatever the order of a
   `CUDA_VISIBLE_DEVICES` list (`--card_order` orders them); every command still sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
   so that a `CUDA_VISIBLE_DEVICES` list of ordinals selects the same cards ([INSTALL.md](INSTALL.md#card-placement)).

## Target hardware

| Weight format | Target GPU configuration |
| --- | --- |
| EXL3 (and A4NX, TP4_A4NX) | **4 × NVIDIA CMP 170HX** |
| Original FP8/FP4 weights | **4 × NVIDIA CMP 170HX + 1 × NVIDIA RTX PRO 6000 Blackwell** |

The reference build targets Linux x86-64 and an AMD Zen 4 CPU. Both weight
families also use the original pack for shared tensors and Engram; runtime
Engram alone needs about 188.8 GiB of host RAM before other allocations.
Original balanced inference uses native PRO arithmetic, so results depend on
which layers the PRO owns. Hardware targets do not imply that every context,
concurrency or exactness combination is qualified.

## Build

From the repository root, with the CUDA toolkit and driver development library
installed:

```sh
env -i PATH=/usr/local/cuda/bin:/usr/bin:/bin make -j32 release
env -i HOME="$(mktemp -d)" PATH=/usr/local/cuda/bin:/usr/bin:/bin make host_tests
env -i PATH=/usr/local/cuda/bin:/usr/bin:/bin make -j32 header_check
```

The recorded toolchain is CUDA 13.5 V13.5.37, GCC 14.2.0 and GNU Make 4.4.1.
Release compilation and inference use C/CUDA; Python is an optional dependency
for model preparation, code generation and analysis tools. No model weights
are required to compile or run native host tests. See [BUILD.md](BUILD.md).

## Prepare models and serve

The current recipes use these model sources:

| Weight source | Hugging Face repository | Pinned revision |
| --- | --- | --- |
| EXL3 routed experts, 2.9 bpw | [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) | [0be63c3337](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/tree/0be63c3337efbb2a0061d5b8bb4006fa186d433f) |
| A4NX routed experts, 2.2 bpw (TP4_A4NX, opt-in) | [codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw](https://huggingface.co/codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw) | [2aaf191ccb](https://huggingface.co/codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw/tree/2aaf191ccb6078319ed41c1bc85ed1b2e6f2c093) |
| Original weights and shared tensors | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | [1bae0e1088](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) |

EXL3 and A4NX still require the original pack for shared tensors, vision, DSpark and Engram.

[MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md) gives the public Hugging Face repositories,
exact revisions, source manifests and tokenizer/pack/EXL3-map commands.
[INSTALL.md](INSTALL.md) explains installation, authentication and HTTP use.

Choose a complete launch command from [SERVER_PROFILES.md](docs/models/deepseek_v41_flash/SERVER_PROFILES.md):

| Profile | Scope |
| --- | --- |
| EXL3 balanced | Four-CMP TP4; separate quantized weight family. The default mixed-output identity gate has a recorded failure. |
| TP4_A4NX balanced | Four-CMP TP4 over the 2.2 bpw A4NX map, opt-in and lossy (93.89 % top-1 agreement on the golden corpus); 4 sessions of 1M on BATCH. |
| Original balanced | Original weights over PP5 with native PRO arithmetic. |
| Original exact | Bounded original PP THIN serial M1: one session, 512 total tokens. |

The profile guide explains the 169 serve option spellings of the 6 November parser
and `--metrics`, marking the rows with current values, with resolved defaults,
request controls and unsupported combinations; later options are in the user manual
and [the knob catalogue](tools/cli/KNOBS.md). The [user manual](docs/USAGE.md)
covers the HTTP API, other commands and a [Pi configuration template](docs/USAGE.md#67-pi-configuration)
with private user/key-list generation. Its placeholders contain no real endpoint
or API key.

## Measured performance and limits

### v0.0.10-beta against v0.0.9-beta (2 December 2026)

Original PP5 on the reference machine at 1M context with `--session_slots=max` (6 sessions), each profile a plain serve
of its own defaults, v0.0.9-beta's release executable run first and last in the same window; the v0.0.9-beta column is
the mean of those two runs. PP5's default, `--focus=decode` and `--focus=prefill` run v0.0.9-beta's settings, and on
fixed T=0 inputs their outputs equal v0.0.9-beta's. The full tables, their method and the limits are in
[RELEASE_NOTES.md](RELEASE_NOTES.md#measured) and the matrix's
[V13](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v13-v0010-beta-on-the-release-branchs-earlier-and-pre-fix-executables-pp5-at-1m-pp5s-fast-tier-tp4_a4nx-and-tp4_exl3-batching-2-3-dec-2026).

| PP5, 1M sessions | v0.0.9-beta | v0.0.10-beta default (R5) | `--focus=decode` (L4) | `--focus=prefill` (Z8) |
| --- | ---: | ---: | ---: | ---: |
| Sessions of 1M at startup | 6 | 6 | 6 | 6 |
| 256K prefill, one cold needle (tok/s) | 4817 | 4793 | 4364 | 5009 |
| 256K decode after it (tok/s) | 88.7 | 90.9 | 98.2 | 91.1 |
| 4 x 128K prefill at once, all (tok/s) | 4776 | 4767 | 4447 | 4873 |
| 4 x 128K decode at once, all (tok/s) | 276.6 | 279.0 | 296.5 | 272.7 |
| 1M prefill, one cold needle (tok/s) | 4379 | 4375 | 3691 | 4961 |
| 1M decode after it, 1,024 tokens (tok/s) | 88.4 | 89.4 | 88.8 | 88.4 |
| Fraser C1 (tok/s, median of 3) | 174.5 | 173.8 | 179.9 | 175.4 |
| Fraser C1 first token (ms) | 1518 | 1527 | 1355 | 1496 |
| Fraser C4, all (tok/s, median of 3 batches) | 430.5 | 440.6 | 437.4 | 409.6 |
| Fraser C4 first token (ms) | 4574 | 4591 | 4173 | 4704 |
| Fraser C6, all (tok/s, median of 3 batches) | 449.0 | 445.1 | 455.1 | 442.7 |
| Fraser C6 first token (ms) | 6152 | 6094 | 5762 | 6479 |

PP5's fast tier (`--exactness=fast`, lossy) serves 12 sessions of 1M (170.8 tok/s at Fraser C1 and 456.8 tok/s in all
with the 12 at once); with `--focus=prefill` it serves 8 and prefills a 1M prompt at **6,558 tok/s**.
`--concurrency=multiple` (pipeline depth 8): Fraser C4 445.7 tok/s (v0.0.9-beta 436.5), C6 454.7 tok/s (452.0), C8 390.5
tok/s (398.5). Four 1M sessions at once on the default recipe found all four needles, prefilled at 4,395 tok/s in all
and decoded at 275.1 tok/s in all (v0.0.9-beta 4,408 and 285.8 in this window; its decode, 266.8 on 1 Dec, varies from
run to run); on TP4_A4NX (3 December, the release branch's pre-fix executable, SHA-256 prefix abdc7836, before the
release's two thin TP fixes) at 3,808 and 243.7 tok/s, every prompt's first token after 1,075 s. Fraser T=0 at 512K, one
user, 10 repetitions: median 178.9 tok/s (v0.0.9-beta 175.1). The PP5 rows ran on 2 December on the release branch's
earlier executable, whose PP5 path is the release's ([VALIDATION.md](docs/VALIDATION.md)). Prompts arriving into a
nearly finished one on TP4_A4NX at 1M (the pre-fix executable, the earlier one's in brackets): a 1,022,968-token prompt
with 39,928 tokens left when a second of its length and a 45,687-token prompt arrive gives its first token 20.1 s after
their arrival (25.8 s) and the short one 24.8 s (37.9 s); the second long prompt no longer takes chunks ahead of them
([RELEASE_NOTES.md](RELEASE_NOTES.md#measured), every case).

### 2 December 2026 measurements

Anemone v0.0.10-beta's pre-fix executable (SHA-256 prefix abdc7836) on 3 December 2026 (the PP5 column: on 2 December,
the release branch's earlier executable, whose PP5 path is the release's) with the documented balanced commands
([SERVER_PROFILE_COMMANDS.json](docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json): EXL3 balanced on the 2.9
bpw map, TP4_A4NX balanced on the A4NX map, original PP5 balanced) and the 5-6 November protocols, the CMP cards at
their 150 W limit (the November runs set them to 180 W); v0.0.9-beta's release executable on the same commands in the
same windows gives the same donor and cold-prefill cells within 0.8 % and the Fraser cells within 3.1 %, either way
(the matrix's
[V13](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v13-v0010-beta-on-the-release-branchs-earlier-and-pre-fix-executables-pp5-at-1m-pp5s-fast-tier-tp4_a4nx-and-tp4_exl3-batching-2-3-dec-2026)).
On these commands (65,536 tokens x 8 sessions) TP4_EXL3 runs BATCH by its command's knobs (with the turns prefill order,
`--prefill_order=0`) and TP4_A4NX chooses it at startup. Donor decode permits prefix reuse. Conditional-head quality
covers all 435 cases and 66,409 positions (18 Nov 2026; TP4_A4NX's 1 Dec 2026 with FP16 operands, and its paired rows
with its default I8X2 operands, on an R&D build of the same kernels), with exact quality reported as reference
self-comparison; Original exact's C1 decode is the 6 November measurement. Protocols and qualification limits are in the
[full matrix](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md),
[benchmark methods](docs/models/deepseek_v41_flash/results/BENCHMARKS.md) and
[golden metrics](docs/models/deepseek_v41_flash/results/GOLDEN_METRICS.md).

| Measurement | TP4 EXL3 balanced | TP4_A4NX balanced | Original PP5 balanced | Original exact |
| --- | ---: | ---: | ---: | ---: |
| C1 structured donor decode (tok/s) | 315.5 | 375.6 | 247.6 | 7.8 (6 November 2026) |
| C8 structured aggregate donor decode (tok/s) | 865.9 | 995.0 | 806.2 | outside one-session, capacity 512 scope |
| Strict cold prefill, nine cached=0 requests (tok/s) | 3166.0 | 3713.0 | 4006.0 | outside one-session, capacity 512 scope |
| Paired conditional-head top1 agreement | 7627/7878 (96.81%) | 7430/7878 (94.31%) | 7737/7878 (98.21%) | 7878/7878 (100.00%) |
| Paired conditional-head perplexity | 1.121 | 1.172 | 1.096 | 1.083 |

## Engine comparison

A compact view of the configurations recorded in the [full matrix](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md).
Original PP5 uses native PRO arithmetic; outputs depend on assigned layers.

| Property | Anemone EXL3 balanced | Anemone TP4_A4NX balanced | Anemone original PP5 weights balanced | Curtis | Morrow | GNmac |
| --- | --- | --- | --- | --- | --- | --- |
| Runtime | C11/CUDA | C11/CUDA | C11/CUDA | vLLM | vLLM | vLLM |
| GPUs | 4 × CMP 170HX | 4 × CMP 170HX | 4 × CMP 170HX + RTX PRO 6000 Blackwell | 4 × CMP 170HX | 4 × CMP 170HX | 4 × CMP 170HX |
| Placement | TP4 | TP4 | Layer PP5 | TP4 | TP4 | TP4; PP4 option |
| Routed weights | EXL3 hybrid | A4NX 2.2 bpw (EXL3 bytes, A4NX codebook) | Original FP8/FP4 | EXL3 hybrid | EXL3 hybrid | EXL3 hybrid |
| State/KV storage | FP16 carriers | FP16 carriers | FP16 carriers | BF16 | BF16 | FP8 + BF16 RoPE |
| Drafting | DSpark | DSpark | DSpark | DSpark | DSpark | DSpark |

## Benchmark comparison

Anemone's columns are v0.0.10-beta's pre-fix executable on **3 December 2026** (PP5's: 2 December, as above), the
documented balanced commands and the
5-6 November protocols ([C1/C8 donor decode](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v1-11-donor-decode-gnmacs-pinned-client-180-w-aggregate-toks-c1-per-stream)
with prefix reuse allowed, [cold prefill](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v2-prefill), the
matrix's [V13](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v13-v0010-beta-on-the-release-branchs-earlier-and-pre-fix-executables-pp5-at-1m-pp5s-fast-tier-tp4_a4nx-and-tp4_exl3-batching-2-3-dec-2026)),
with the CMP cards at their 150 W limit; the 6 November Anemone runs set the CMPs to 180 W, and the peers' power is in
the full matrix. TP4_A4NX runs the 2.2 bpw A4NX map, lossy against the 2.9 bpw map of the EXL3 column.
Peer values retain their recorded dates and recipes; Curtis uses the speed lane.
Power settings and sample counts are recorded in the full matrix. These are point estimates.

Anemone's [startup times (A11)](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#a-identity-provenance-packaging)
run from a fresh process to serving readiness, with model files and optional NVMe
replicas already prepared. Anemone excludes the one-time NVMe replica creation/copy;
OS/storage caches were not cleared. Peer measurements retain their process/container
boundaries and startup gates. [Fraser C1 TTFT](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v3-fraser-27k-prompt-thinking-off-2048-token-cap-t0)
measures time to first token for the 2.7K-token prompt.

| Metric | Anemone EXL3 balanced | Anemone TP4_A4NX balanced | Anemone original PP5 weights balanced | Curtis | Morrow | GNmac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Donor C1 structured (tok/s) | 315.5 | 375.6 | 247.6 | 291.4 | 312.5 | 355.8 |
| Donor C1 code (tok/s) | 227.5 | 276.3 | 190.6 | 212.3 | 245.5 | 259.8 |
| Donor C1 prose (tok/s) | 160.8 | 196.5 | 129.6 | 150.9 | 164.2 | 193.6 |
| Donor C8 structured, aggregate (tok/s) | 865.9 | 995.0 | 806.2 | 806.8 | 779.8 | 886.3 |
| Donor C8 code, aggregate (tok/s) | 598.1 | 739.0 | 547.4 | 475.0 | 436.0 | 609.3 |
| Donor C8 prose, aggregate (tok/s) | 468.6 | 592.7 | 422.5 | 348.6 | 433.7 | 448.4 |
| Strict cold prefill, nine requests (tok/s) | 3166.0 | 3713.0 | 4006.0 | 1746.0 | 3807.0 | 2343.0 |
| Fraser C1 TTFT (ms) | 1622.2 | 1426.0 | 1502.8 | 1518.0 | 857.0 | 1118.0 |
| Prepared-model start to serving (s; Anemone replica copy excluded) | 31.4 | 46.5 (A4NX map read from one NVMe copy, no replica; includes the BATCH rerun) | 19.2 | 499.0 | ~210–420 | ~205 |

## Fraser comparison

[Fraser protocol](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v3-fraser-27k-prompt-thinking-off-2048-token-cap-t0):
2.7K-token prompt, thinking off, 2,048-token output cap and T=0. Anemone uses v0.0.10-beta's pre-fix executable on
**3 December 2026** (PP5's column: 2 December, as above) with the documented balanced commands, the CMP cards at 150 W
(the 6 November Anemone runs: 180 W); peer measurements retain their recorded dates, recipes and power. Curtis uses the
speed lane. C1, C4 and C8 mean one, four and eight concurrent users. Values are medians; end-to-end aggregate rates
include time to first token (TTFT). Original PP5 uses native PRO arithmetic, so outputs depend on assigned layers.

| Metric | Anemone EXL3 balanced | Anemone TP4_A4NX balanced | Anemone original PP5 weights balanced | Curtis | Morrow | GNmac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 per-stream decode (tok/s) | 228.9 | 267.9 | 175.1 | 214.1 | 231.8 | 253.8 |
| C1 end-to-end aggregate (tok/s) | 192.8 | 224.6 | 154.5 | 183.9 | 210.2 | 221.6 |
| C1 TTFT (ms) | 1622.2 | 1426.0 | 1502.8 | 1518.0 | 857.0 | 1118.0 |
| C4 per-stream decode (tok/s) | 100.8 | 126.4 | 146.7 | 74.2 | 94.6 | 103.0 |
| C4 end-to-end aggregate (tok/s) | 303.4 | 373.1 | 435.4 | 258.6 | 316.2 | 339.8 |
| C4 TTFT (ms) | 6368.8 | 5554.9 | 4540.6 | 4610.0 | 3547.0 | 3450.0 |
| C8 per-stream decode (tok/s) | 64.0 | 80.5 | 74.5 | 55.5 | 55.2 | 63.1 |
| C8 end-to-end aggregate (tok/s) | 362.5 | 438.1 | 453.7 | 361.9 | 361.9 | 421.1 |
| C8 TTFT (ms) | 12631.7 | 11105.8 | 7512.1 | 6993.0 | 6825.0 | 5081.0 |

## R&D and contributions

A large R&D pipeline remains to improve kernels, loading, memory use, parallelism,
scheduling, long-context handling, vision and numerical qualification. Help, reviews,
feedback, bug and issue reports, and pull requests are all appreciated.
See the [full matrix](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md) for remaining work and
[development guide](docs/DEVELOPMENT.md) for contributing and validation commands.
[CONTRIBUTING.md](CONTRIBUTING.md) sets the bar for pull requests and issues: one change at a time, only the code
that is needed, every linter clean, long testing on all four builds, and evidence for every claim.

## Repository guide

- [Documentation index](docs/README.md): public guides and results.
- [Development](docs/DEVELOPMENT.md): checks, generators and source layout.
- [Tools](tools/README.md): source programs, dependencies and examples.
- [Release notes](RELEASE_NOTES.md): version scope and known limits.
- [Contributing](CONTRIBUTING.md): the standards for pull requests, issues and requests.
- [Validation](docs/VALIDATION.md): build verification and evidence boundaries.

The tree contains source, required build inputs and curated public results.
Development notebooks, operator handoffs and raw workstation logs are retained
outside the public repository. Generated build outputs belong in `build/`.

## Credits

Special thanks to:

- **Curtis** ([@BBacktesting](https://x.com/BBacktesting)) — [CurtisAccelerate](https://github.com/CurtisAccelerate).
- **Morrow** ([@Morrowmake](https://x.com/Morrowmake)) — [CMP 170HX inference work](https://github.com/Morrowmake/vllm-cmp170hx).
- **GNmac** ([@GNmac](https://x.com/GNmac)) — [CMP 170HX project](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx).
- **Sean Phan** ([@seanphan](https://x.com/seanphan)) — [PixelML/club-170hx](https://github.com/PixelML/club-170hx).
- **Turboderp** ([@turboderp_](https://x.com/turboderp_)) — [ExLlamaV3](https://github.com/turboderp-org/exllamav3).
- **Petri Krohn** ([@PetriKrohn](https://github.com/PetriKrohn)) — [CMP 170HX unlock research](https://github.com/dartraiden/NVIDIA-patcher/issues/73) and the [FACEB13D talk](https://talks.mrmcd.net/2026/talk/ZDRJLV/), with Jon Pry, Cab, Humvee55, BlackSun, duggasco, Amogh Munikote and the others named in the [full credits](docs/CREDITS.md).
- Members of the private **CMP 170HX Owners** group chat on X.
- The [**cmpunlocker Discord channel**](https://discord.gg/CdHSakKSFv).

Thanks also to the authors, maintainers, contributors and PR reviewers behind the
engines, kernels, quantization tools, recipes and GPU tooling reviewed during Anemone's
development, including DeepSeek, Turboderp/ExLlamaV3, vLLM, SGLang, llama.cpp,
Morrowmake, CurtisAccelerate, GNmac-lab, PixelML, FlashInfer, DeepGEMM, FlashMLA,
TensorFold, Strata, FreeToken, EXLR8 and the CMP 170HX community.
The [full credits](docs/CREDITS.md) link the reference projects, pinned source revisions,
consulted PRs and their contributors. Research references and inspiration are credited
alongside benchmark baselines; their individual licenses and notices remain with their projects.

## License and attribution

Licensed under [AGPL-3.0-or-later](LICENSE.md), including its existing section 7(b)
author-attribution term. Preserve Fabiano Anemone <fabiano.anemone@gmail.com> in
LICENSE, README and the program's version/startup notice. Source headers and
`REUSE.toml` describe file licensing. Modified network-serving versions must
provide their corresponding source as required by the existing license.
