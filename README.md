# Anemone v0.0.24-beta

SPDX-License-Identifier: AGPL-3.0-or-later

Anemone is a native C11/CUDA inference engine for DeepSeek-V4.1-Flash: checkpoint 1214 (since v0.0.14-beta, on PP5 and
TP4_FITQ; since v0.0.21-beta also with a FITQ 2.0 folder, on PP5_FITQ2 and TP4_FITQ2, and since v0.0.23-beta on
PP4_FITQ2) and checkpoint 1017. The measurements on this page are checkpoint 1017's unless they name 1214: 1214's [quality](#quality-on-checkpoint-1214) and
[speeds](#checkpoint-1214-on-the-reference-machine) are below. TP4_PRO, TP4_EXL3, TP4_A4NX and
PP5_A4NX are unqualified on 1214: TP4_PRO would load the 1214 pack (PP5's two files) but has no 1214 gate or
measurement, no A4NX map of 1214 exists, and TP4_EXL3 runs a public EXL3 map of 1214 with `--exl3_unrated_map=1` ([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)).
Copyright (C) 2026 Fabiano Anemone <fabiano.anemone@gmail.com>.

**Beta software:** This project is experimental and may still contain bugs.
It is developed with careful coding practices, sanitizers in debug/test builds,
and many test cases.

Features include **experimental vision support** for PNG, JPEG (progressive too), WebP, GIF and BMP image inputs, up
to 256 images a request, and an included [pi.dev configuration template](docs/USAGE.md#67-pi-configuration).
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
  170HX and one RTX PRO 6000 Blackwell, with native Blackwell arithmetic on the PRO. On v0.0.11-beta (8 December
  2026) its strict cold prefill was **3,992 tok/s**, the fastest in the comparison below (v0.0.10-beta 4,006.0; the
  CMPs at 150 W). EXL3 runs on the four CMP 170HX alone. With production's settings (6 sessions of 1M), v0.0.12-beta's
  release executable answers a fresh 1,046,559-token prompt first in **284.7 s** (about 3,676 tok/s) and then decodes at
  **85.4 tok/s** (v0.0.11-beta 284.9 s and 88.0 tok/s; single runs, up to about 20 % apart between runs); on
  v0.0.10-beta the lossy fast tier with `--focus=prefill` prefilled a 1M prompt at **6,558 tok/s**
  ([RELEASE_NOTES.md](RELEASE_NOTES.md#measured-1)).
- **Five 1M sessions on the four CMPs.** GPU split TP4_A4NX (`--placement=tp4_a4nx`, opt-in) serves the 2.2 bpw A4NX map
  of DeepSeek-V4.1-Flash-1017 with TP4_EXL3's engine: 5 sessions of 1M (v0.0.12-beta 4) where the 2.9 bpw map fits two (one
  up to v0.0.18), on BATCH (on v0.0.10-beta's pre-fix executable four 1M prompts prefilled together at
  **3,808 tok/s** and decoded at **243.7 tok/s** in all). On
  the comparison's commands (65,536 tokens x 8 sessions) its donor decode on v0.0.11-beta was **383.3 tok/s**
  at one structured stream and **1,030.5 tok/s** at eight, the fastest in the comparison (v0.0.10-beta 375.6 and
  995.0). It trades quality for that: 93.89 % top-1 agreement with the exact reference on the golden
  corpus, against 96.20 % for the 2.9 bpw map. It also serves hybrid A4NX maps, among them the 3.0 bpw delta pack
  (96.58 %).
- **FITQ on the four CMPs, with Anemone's own model.** GPU split TP4_FITQ (`--placement=tp4_fitq`, R&D, opt-in, lossy)
  serves FITQ 1.0 maps with the tensor-core MoE, among them the published model
  [anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw),
  the in-tree encoder's map at exactly the byte budget of the public v3 map. One session of the full 1M now fits (the
  fit ladder's 512 wide rows): a 1,046,556-token prompt is answered first in **367.5 s**, then decoded at **114.2
  tok/s** (v0.0.12-beta's own fit was one session of 512K). One structured stream decodes at **384.5 tok/s** (383.2).
  On the v3 weights against vLLM 0.35.0 on the same cards, Anemone leads at one stream (**385.0** / 296.1 / 204.3 tok/s
  against 364.4 / 279.6 / 179.2), on the 1M first token (**366.6 s** against 696.9) and on decode after it (**105.5
  tok/s** against 50.1); vLLM leads at four and eight streams and on the 50K prefill (4,276 against 2,870 tok/s)
  ([below](#tp4_fitq-on-v0013-beta)). Against v3 at equal bytes the published model has the lower KL on the
  public golden corpus (0.027879 against 0.029063, its 95 % interval just reaching zero; NLL and top-1 agreement at
  noise) and on the fresh92 held-out half that chose it among the cycle's candidates, measured with the encoder's own
  forward (0.033447 against 0.044179), and the higher KL on the engine's dev set (0.05750 against 0.05579); its decode
  kernels against TensorFold are in
  [FITQ_STATUS.md](docs/models/deepseek_v41_flash/results/FITQ_STATUS.md).
- **FITQ 2.0 folders, as they are downloaded.** Three GPU splits, all R&D, opt-in and lossy, read the routed experts
  from a FITQ 2.0 folder and everything else from the original weights; no map or pack is made of the folder. PP5_FITQ2
  (`--placement=pp5_fitq2`) is PP5's pipeline over the four CMP 170HX and the PRO, PP4_FITQ2 (`--placement=pp4_fitq2`,
  new in v0.0.23-beta) the same pipeline over the four CMPs alone, and TP4_FITQ2 (`--placement=tp4_fitq2`) has the four
  CMPs work on every layer together. Since v0.0.24-beta the PRO can help TP4_FITQ2 read prompts (`--tp_sum_card=N`, the
  same answers as four cards with its settings), and `--exactness=fast` there shortens the wait for a first token again and changes answers a little
  ([USAGE.md](docs/USAGE.md#four-cmp-170hx-and-an-rtx-pro-6000-the-fastest-start)). All sixteen codes of the format have kernels, `fq0p5` to `fq6` and `plain8`, in any
  mix. Two folders of checkpoint 1214 are served. [Morrowmake's of 2.60
  bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) leaves room for 18 sessions of 1M on
  PP5_FITQ2, 10 on PP4_FITQ2 and 4 on TP4_FITQ2. [AdrienBrault's of 3.25
  bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) is closer to the original weights
  and leaves room for 16, 2 and 1. The start lines and the speeds are
  [below](#pp5-and-the-map-splits-on-checkpoint-1214-v0024-beta).
- **Images from real clients.** The image forms of Chat Completions, Responses and Anthropic Messages are all
  accepted, `cache_control` anywhere and chunked request bodies included; images are decoded by content, HTTP(S) image
  URLs are downloaded by the server (new; `--image_download=0` refuses them), up to 256 images a request at no extra
  VRAM or session cost (a session's embedding rows are a ring, refilled in prompt order; up to about 10.8 MB of host
  RAM an image until the prefill), and each refusal names its reason and limit
  ([USAGE.md](docs/USAGE.md#62-chat-completions-and-streaming)).
- **PP5 over an A4NX map.** GPU split PP5_A4NX (`--placement=pp5_a4nx`, opt-in, lossy) keeps the PRO's layers
  original and runs the CMPs' layers in A4NX: on R&D builds, 11 sessions of 1M on the 2.2 bpw checkpoint's balanced
  map, 22 on its capacity map ([USAGE.md](docs/USAGE.md)).
- **Exact top-k at full speed.** Sampling with top_k finds its cutoff in one pass, with the same tokens as the former
  64-pass bisection: on a v0.0.11-beta R&D build, T=1 with top_k=20 decoded at **122.0 tok/s** on TP4_EXL3 (91.1 with
  the bisection), **121.8** on TP4_A4NX (86.5) and **90.3** on PP5 (67.6), the top_k=0 rate
  ([RELEASE_NOTES.md](RELEASE_NOTES.md#v0011-beta)).
- **Encoders in the tree.** FITQ 1.0 is read and written from its specification, and `make encoders` builds the FITQ
  encoder's card searches (trellis, cooperative beam, block LDLQ with exact card Hessians), the EXL3 tile quantizer and
  the A4NX tile search, each held bit for bit to a CPU reference by host and card tests, with no dependency
  ([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)).
- **Batching chosen at startup.** A TP4_EXL3 or TP4_FITQ serve asks, before it loads anything, how many sessions its
  batched recipe fits, and runs it when that holds the sessions configured, up to 32, of which 8 share a step and more
  take turns. Prompts with about as many tokens left share the prefill instead of waiting for each other, so four 1M
  prompts get their first tokens together, and a prompt with under half as many tokens left still goes first.
- **1M tokens for every session.** Each session gets the full 1,048,576-token context by default, and the startup
  fit serves as many sessions as the cards hold ([below](#sessions-and-context)). PP5's lossy fast tier
  (`--exactness=fast`) keeps the attention pools as the reference's FP4 records and fits 14 sessions of 1M where the
  default fits 6.
- **Exactness by choice.** The exact profile reproduces the pinned original serial reference: over 263 positions all
  34,000,640 full-vocabulary F32 logits match (XR57, the exact recipe's qualification,
  [original_reference_serial_m1](tools/models/deepseek_v41_flash/cli/AXES.md#original_reference_serial_m1)). It is the reference the golden
  scores compare against: over all 435 golden cases (66,409 positions) the default routes reach 98.01 % (PP5),
  98.01 % (TP4_PRO), 96.20 % (TP4_EXL3 with `--exl3_expert_rotation=0`, its default up to v0.0.18; with the new default, on checkpoint 1214 against its own reference, 96.31 %) and 93.89 % (the A4NX map) top-1 agreement with it ([GOLDEN_METRICS.md](docs/models/deepseek_v41_flash/results/GOLDEN_METRICS.md)). Four profile axes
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
  GPU output identity is checked at each release check: v0.0.13-beta's [release check](RELEASE_NOTES.md#release-check)
  on PP5, TP4_PRO, TP4_EXL3, TP4_A4NX, PP5_A4NX and TP4_FITQ (checkpoint 1017); v0.0.14-beta's to
  v0.0.24-beta's on checkpoint 1214 ([VALIDATION.md](docs/VALIDATION.md)).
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
| Original weights, PP5, `--exactness=fast` (FP4 attention pool records, lossy) | 14 (8 with `--focus=prefill`) |
| Original weights, `--placement=tp4_pro` | 1 (the memory holds 2, which do not serve: see the Limits) |
| EXL3 balanced, TP4, 2.9 bpw map (default) | 2 (on BATCH, chosen at startup; planned by the start's fit; 1 up to v0.0.18) |
| A4NX, `--placement=tp4_a4nx` (2.2 bpw map, opt-in, lossy) | 5 (on BATCH, chosen at startup) |
| A4NX, `--placement=tp4_a4nx`, 3.0 bpw hybrid map (opt-in, lossy) | 1 (only with `--wide_rows=1024`) |
| A4NX hybrid map, `--placement=pp5_a4nx` (opt-in, lossy) | 11 (22 with the `32-39` map, 6 with `29-39`) |
| FITQ, `--placement=tp4_fitq`, the published 1214 maps, hybrid and K3 (R&D, opt-in, lossy) | 2 (1,024-row prompt chunks); 1 with `--concurrency=single` (2,048-row chunks) |
| FITQ 2.0, `--placement=pp5_fitq2`, the 2.60 bpw folder of 1214 (R&D, opt-in, lossy) | 18 (22 with `--fitq2_original_from=40`) |
| FITQ 2.0, `--placement=pp5_fitq2`, the 3.25 bpw folder of 1214 (R&D, opt-in, lossy) | 16 |
| FITQ 2.0, `--placement=pp4_fitq2` (four CMP cards, no PRO), the 2.60 bpw folder of 1214 (R&D, opt-in, lossy) | 10 |
| FITQ 2.0, `--placement=pp4_fitq2`, the 3.25 bpw folder of 1214 (R&D, opt-in, lossy) | 2 |
| FITQ 2.0, `--placement=tp4_fitq2`, the 2.60 bpw folder of 1214 (R&D, opt-in, lossy) | 4 (on BATCH, chosen at startup) |
| FITQ 2.0, `--placement=tp4_fitq2`, the 3.25 bpw folder of 1214 (R&D, opt-in, lossy) | 1: for several users take PP5_FITQ2 |
| FITQ, `--placement=tp4_fitq`, the published 1017 model or the v3 map (R&D, opt-in, lossy) | 1 (v0.0.13-beta, at the fit ladder's `--wide_rows=512`) |
| EXL3, TP4, 2.68 bpw map (opt-in, no quality claim yet) | 2 (memory fit of 16 Nov; 2 x 1M is unmeasured: see the Limits) |
| Original exact | 1 session of 512 tokens (bounded recipe) |

Measured with the startup fit of a plain default serve of each placement on the reference machine, with no other engine
on the cards: the placement, the tables, the pack or map and its verified copies, and no other option. PP5 was measured
on 17 Nov 2026 (v0.0.4-alpha) and again on 24 Dec 2026 (v0.0.19-beta, 6; 14 with `--exactness=fast`), TP4_PRO on
30 Nov 2026 (v0.0.9-beta), EXL3 on 24 Dec 2026 (v0.0.19-beta, checkpoint 1214's map), TP4_A4NX on 14 Dec 2026 (v0.0.13-beta; 4 from v0.0.10-beta to v0.0.12-beta), the 2.68 bpw map
on 16 Nov 2026 (v0.0.3-alpha), and on R&D builds of v0.0.11-beta's development line on 5-6 Dec 2026 the 3.0 bpw map and
PP5_A4NX (the 2.2 bpw checkpoint's maps, [USAGE.md](docs/USAGE.md)); TP4_FITQ on the v3 map and the published model on
14 Dec 2026 (v0.0.13-beta): at 1M the default 2,048 wide rows leave ranks 1 and 3 short by 2,178 MiB (their expert
blocks are the intermediate split's larger shares), so the fit ladder ran the serve again at `--wide_rows=512` and
printed the rung (v0.0.12-beta refused the start, naming the context it does not shrink). The FITQ 2.0 rows are
v0.0.24-beta's fit of 30 Dec 2026. Since v0.0.15-beta the ladder
first levels the cards (`--exl3_expert_rotation=3`), which holds 2,048 rows on both 1214 maps (20 Dec 2026); the 1017 maps
were not started again. Since v0.0.17-beta a map's layer scales are held once a layer, and the plain default start on
both 1214 maps holds 2 sessions of 1M at 1,024 rows (22 Dec 2026). TP4_PRO's memory holds 2
sessions of 1M, but 2 x 1M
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
options to serve 1M sessions. More memory per card fits more sessions.

To trade context for sessions by hand:
- `--context_tokens=N`: the context of every session, a multiple of 16, at least 16,384 on TP placements. For
  example, PP5's default start with `--session_slots=max` holds 54 sessions at `--context_tokens=65536` (v0.0.17-beta 32).
- `--session_slots=N`: a fixed count. A count the cards cannot hold is refused before the load, with the most that
  fit.

See [SERVER_PROFILES.md](docs/models/deepseek_v41_flash/SERVER_PROFILES.md#memory-slots-context-and-1m) for the memory options.

## First-time setup: replicas and autotune

Run this once per machine, and again after adding or replacing a drive.
[STORAGE_PROFILE.md](docs/user/STORAGE_PROFILE.md) has every option.

1. **Prepare the model packs** ([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)) and build ([BUILD.md](BUILD.md)).
   To start without a pack, serve the downloaded Hugging Face folder as it is with `--safetensors_dir`
   ([MODEL_FILES.md](docs/models/deepseek_v41_flash/MODEL_FILES.md) says which files each route needs).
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
| EXL3, A4NX (TP4_A4NX), FITQ (TP4_FITQ) and FITQ 2.0 (TP4_FITQ2 and PP4_FITQ2) | **4 × NVIDIA CMP 170HX** |
| Original FP8/FP4 weights, alone or under an A4NX map (PP5_A4NX) or a FITQ 2.0 folder (PP5_FITQ2) | **4 × NVIDIA CMP 170HX + 1 × NVIDIA RTX PRO 6000 Blackwell** |

The reference build targets Linux x86-64 and an AMD Zen 4 CPU. Every weight
family also uses the original pack for shared tensors and Engram; runtime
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
| A4NX routed experts, 3.0 bpw delta pack (TP4_A4NX and PP5_A4NX, opt-in) | [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB) | [c58b32dc33](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB/tree/c58b32dc33dbc7051b3cfd2080f8cc7802c46603) |
| FITQ routed experts, 3.0 bpw hybrid (TP4_FITQ, R&D, opt-in, lossy) | [anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw) | [265a894edc](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw/tree/265a894edc6180a2abcf71cfc97b3a8435775551) |
| Original weights of checkpoint 1214 (PP5, and the native pack a 1214 FITQ map is encoded from) | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | [8108c1f477](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) |
| Checkpoint 1214's PP5 pack, ready to serve (PP5; Anemone's own, each file's SHA-256 in its `SHA256SUMS`) | [anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5) | [main](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5/tree/main) |
| FITQ routed experts of checkpoint 1214, 3.0 bpw hybrid (TP4_FITQ, R&D, opt-in, lossy; Anemone's own) | [anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw) | [main](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw/tree/main) |
| FITQ routed experts of checkpoint 1214, 3.0 bpw, all 40 MoE layers (TP4_FITQ, R&D; Anemone's own) | [anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw) | [main](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw/tree/main) |
| FITQ 2.0 folder of checkpoint 1214, 2.60 bpw (PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2, R&D, opt-in, lossy) | [Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) | [7909f6e2e8](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw/tree/7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1) |
| FITQ 2.0 folder of checkpoint 1214, 3.25 bpw (PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2, R&D, opt-in, lossy) | [AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) | [41d8f8f3b3](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw/tree/41d8f8f3b323a9cb1ddfce66d60d060d0ed57ff9) |
| Original weights and shared tensors | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | [1bae0e1088](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) |

EXL3, A4NX, FITQ and FITQ 2.0 still require the original pack for shared tensors, vision, DSpark and Engram (the EXL3,
A4NX maps and the first FITQ map above are checkpoint 1017's; the anoane 1214 FITQ maps are encoded from the 1214
pack). The FITQ model's card gives its map commands (`make_hybrid.py`, then `make_virtual_pack.py --original-layers
9,24-26,28,29`).

[MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md) gives the public Hugging Face repositories,
exact revisions, source manifests and tokenizer/pack/EXL3-map commands.
[INSTALL.md](INSTALL.md) explains installation, authentication and HTTP use.

Choose a complete launch command from [SERVER_PROFILES.md](docs/models/deepseek_v41_flash/SERVER_PROFILES.md):

| Profile | Scope |
| --- | --- |
| EXL3 balanced | Four-CMP TP4; separate quantized weight family. The default mixed-output identity gate has a recorded failure. |
| TP4_A4NX balanced | Four-CMP TP4 over the 2.2 bpw A4NX map, opt-in and lossy (93.89 % top-1 agreement on the golden corpus); 5 sessions of 1M on BATCH. |
| Original balanced | Original weights over PP5 with native PRO arithmetic. |
| Original exact | Bounded original PP THIN serial M1: one session, 512 total tokens. |
| FITQ 2.0, PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2 | Checkpoint 1214's original weights with the routed experts of a FITQ 2.0 folder, opt-in and lossy; 18, 10 and 4 sessions of 1M with the 2.60 bpw folder, 16, 2 and 1 with the 3.25 bpw one. |
| 1214 balanced, PP5 and TP4_FITQ | Checkpoint 1214 (since v0.0.14-beta) from its own data folder (`--model_dir`) on each split's all-balanced row; the 1214 quality and both splits' speeds [below](#quality-on-checkpoint-1214). |

The profile guide explains the 169 serve option spellings of the 6 November parser
and `--metrics`, marking the rows with current values, with resolved defaults,
request controls and unsupported combinations; later options are in the user manual
and [the knob catalogue](tools/cli/KNOBS.md). The [user manual](docs/USAGE.md)
covers the HTTP API, other commands and a [Pi configuration template](docs/USAGE.md#67-pi-configuration)
with private user/key-list generation. Its placeholders contain no real endpoint
or API key.

## Measured performance and limits

### Quality on checkpoint 1214

Anemone captured each 1214 recipe as published and Anemone's golden scorer
(`tools/golden/golden_capture_score.py`) scored the captures against the public golden
[anoane/anemone-ds41f1214-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden): greedy generations
of the exact 1214 model, 435 cases and 66,272 positions, 54,412 of them confident (the original's top-1 probability
≥ 0.90). KL is taken over the full vocabulary; standard errors come from a bootstrap over cases (2,000 resamples). The
model cards: [anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5),
[anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw)
and [anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw).

Hardware: the PP5 row ran on 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W + 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W; the TP4_FITQ rows on 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W.

| Route (checkpoint 1214) | KL mean / p95 / p99 / share > 1 | NLL / ΔNLL vs the original | Perplexity (original) | Top-1 / top-5 agreement | Confident flips (p ≥ 0.90) |
| --- | --- | --- | --- | --- | --- |
| PP5 balanced, original weights (the default), v0.0.14-beta and v0.0.15-beta | 0.0079 ± 0.0005 / 0.0370 / 0.1481 / 0.02 % | 0.0911 / +0.0076 ± 0.0007 | 1.0954 (1.0871) | 98.24 % ± 0.10 / 93.19 % (top-1 in top-5: 99.997 %) | 0.013 % (7 / 54,412) |
| TP4_FITQ, FITQ 3.0 bpw hybrid, v0.0.15-beta | 0.0185 ± 0.0010 / 0.0969 / 0.3310 / 0.14 % | 0.1011 / +0.0176 ± 0.0013 | 1.1064 (1.0871) | 97.20 % ± 0.15 / 91.44 % (top-1 in top-5: 99.99 %) | 0.064 % (35 / 54,412) |
| TP4_FITQ, FITQ 3.0 bpw hybrid, v0.0.14-beta | 0.0185 ± 0.0011 / 0.0948 / 0.3302 / 0.13 % | 0.1014 / +0.0178 ± 0.0014 | 1.1067 (1.0871) | 97.22 % ± 0.15 / 91.38 % (top-1 in top-5: 99.98 %) | 0.070 % (38 / 54,412) |
| TP4_FITQ, FITQ 3.0 bpw K3, v0.0.15-beta | 0.0205 ± 0.0012 / 0.1019 / 0.3690 / 0.19 % | 0.1038 / +0.0202 ± 0.0014 | 1.1094 (1.0871) | 97.08 % ± 0.16 / 91.23 % (top-1 in top-5: 99.98 %) | 0.055 % (30 / 54,412) |
| TP4_FITQ, FITQ 3.0 bpw K3, v0.0.14-beta | 0.0206 ± 0.0012 / 0.1020 / 0.3697 / 0.19 % | 0.1037 / +0.0201 ± 0.0015 | 1.1093 (1.0871) | 97.07 % ± 0.16 / 91.22 % (top-1 in top-5: 99.99 %) | 0.053 % (29 / 54,412) |

### Checkpoint 1214 on the reference machine

Every setup ran on the reference machine: PP5 on 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W + 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W; TP4_FITQ and the vLLM sm80 fork on 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W
(the RTX PRO 6000 not used). **The tables here are v0.0.18-beta's; v0.0.24-beta's own, PP5, the three FITQ 2.0 splits and TP4_EXL3, are [below](#pp5-and-the-map-splits-on-checkpoint-1214-v0024-beta).**
v0.0.19-beta and v0.0.20-beta were not benchmarked (single comparisons: [RELEASE_NOTES.md](RELEASE_NOTES.md#changed-defaults)). Anemone v0.0.18-beta's release executable
served the three 1214 recipes ([DeepSeek-V4.1-Flash-1214-anemone-pp5](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5), [DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw), [DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw)). [domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) `81c22b9`, a vLLM sm80 fork serving the original 1214 weights, was
built from source and run with its defaults except: the four CMP cards only, `PRIVILEGED=0`, `--max-logprobs=128` for
scoring and `--cpu-offload-gb=16`. That repository targets 4 × 80 GB: its weights need 286 GiB without the Engram
tables, more than 4 × 64 GiB holds, so 16 GiB per card stay in host RAM and are read over PCIe. Only its quality is given here:
its speed with that offload says nothing about the engine.

A fifth setup, [adrienbrault/deepseek-v4.1-flash-4x-cmp170hx](https://github.com/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx) `54dbfc3` with [AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) `b916952`, was not measured: its serving configuration states `reproduction_complete: false`, the public
model preparation still assembles the 1017 checkpoint with an A4NX pack, the export of its 1214 mix (10 MXFP4 + 30
FITQ 3.0 layers) is not published, the quant is one 472 GB file, and the repository requires 3 × 80 + 1 × 64 GiB.

**Quality** (Anemone's rows are v0.0.14-beta's; v0.0.15-beta's are above), on the public golden [anoane/anemone-ds41f1214-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) (435 cases, 66,272 positions, 54,412 of them confident; teacher-forced on
the golden's token ids). One scorer reads the same record from every engine: per position the candidate's top 128
tokens with their log probabilities and the log probability of the golden token (Anemone: from full-vocabulary
captures; vLLM: `prompt_logprobs=128`). KL is taken over the golden's top-64 tokens the record holds (63.6 of 64 on
average) plus one bin for the rest, a lower bound of the full-vocabulary KL; on the Anemone rows it reproduces the
full-vocabulary values above within 0.2 % (PP5 0.007865 vs 0.007871). NLL, perplexity, top-1, top-5 and confident
flips are exact. Standard errors are clustered by case.

Hardware: the Anemone PP5 rows ran on 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W + 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W; the Anemone TP4_FITQ rows on 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W; the vLLM sm80 fork row on 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W (TP4; the RTX PRO 6000 not used).

| Setup | KL mean ± se / p95 / p99 / share > 1 | NLL / ΔNLL vs the original | Perplexity (original) | Top-1 / top-5 agreement | Confident flips (p ≥ 0.90) |
| --- | --- | --- | --- | --- | --- |
| Anemone PP5 balanced, original weights | 0.0079 ± 0.0005 / 0.0370 / 0.1475 / 0.02 % | 0.0911 / +0.0076 ± 0.0007 | 1.0954 (1.0871) | 98.24 % ± 0.10 / 93.19 % (top-1 in top-5: 99.997 %) | 0.013 % (7 / 54,412) |
| Anemone TP4_FITQ, FITQ 3.0 bpw hybrid | 0.0185 ± 0.0011 / 0.0948 / 0.3302 / 0.13 % | 0.1014 / +0.0178 ± 0.0013 | 1.1067 (1.0871) | 97.22 % ± 0.15 / 91.38 % (top-1 in top-5: 99.983 %) | 0.070 % (38 / 54,412) |
| Anemone TP4_FITQ, FITQ 3.0 bpw K3 | 0.0206 ± 0.0012 / 0.1019 / 0.3685 / 0.19 % | 0.1037 / +0.0201 ± 0.0015 | 1.1093 (1.0871) | 97.07 % ± 0.16 / 91.22 % (top-1 in top-5: 99.988 %) | 0.053 % (29 / 54,412) |
| vLLM sm80 fork [domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) `81c22b9`, original weights | 0.0068 ± 0.0004 / 0.0314 / 0.1206 / 0.02 % | 0.0908 / +0.0073 ± 0.0006 | 1.0951 (1.0871) | 98.27 % ± 0.10 / 93.33 % (top-1 in top-5: 100.000 %) | 0.015 % (8 / 54,412) |

**Speed.** One client for every engine (the MIA and Fraser benches of Anemone's serving baseline), streamed, every
request at temperature 0 with thinking disabled (the servers' own defaults, T=1 top_p=1 on Anemone, are overridden
by each request). The number in brackets after each setup is its settings note below: the exact serve command, the
axes and the fit. A further figure in parentheses in Anemone's rows is v0.0.17-beta's release executable's, given where
a measured value differs. Parallel streams are sent at
the same moment and run at the same time (each stream holds its own session); aggregate = all completion tokens / wall
time from the first request to the last token, prefill included.

- **MIA**: the pinned MiaAI-Lab `bench_decode.py` (6278ecb): structured, code and prose prompts, 400-token cap, warmed;
  1 stream: median of 5 runs; N streams: median of 3 runs of N at once. Decode tok/s counts after the first token; the
  code prompt's answer ends after about 50 tokens. DSpark accepted tokens a step: the engine's draft counters over the
  1-stream runs. On TP4_FITQ and, since v0.0.19, TP4_EXL3 a short prompt (up to 64 tokens) sent again goes on from its
  kept tokens where they hold its cold read's bits, as MIA's repeats do here. An answer's tokens may be drawn in the
  target head's other form (a thin step of one row), about 2 millionths apart: on TP4_EXL3 81 of 2,060 logits, none under
  BATCH. All T=0 texts were those of cold reads (TP4_FITQ 400 of 400, TP4_EXL3 109 of 109). TP4_PRO and TP4_A4NX read a
  short prompt again (`--prefix_reuse_tokens`; not measured on checkpoint 1214).
- **Fraser**: one fixed code prompt of 2,677 tokens after a fresh `[LocalMaxxing cache-bust nonce: N]` line, top_p
  1, 2,048 tokens, every stream checked to return all 2,048 (none truncated). Cold: fresh nonces, so no prefix can
  hit (5 rounds at 1 stream, 3 rounds of N at once); per-stream prefill tok/s = prompt tokens / first-token time,
  aggregate prefill = all prompt tokens / time to the last stream's first token. Warm: one more round re-sending the
  last cold round's requests unchanged (the same nonces), so the prompt is in the server's prefix cache; cached
  tokens as the server reports them. At 1,048,576 tokens v0.0.14-beta reported the hit but read the prompt again;
  since v0.0.15-beta the server answers from the kept tokens.
- **50K cold prefill**: 50,000 tokens of War and Peace after a fresh nonce, 1 output token; median of 3 after a
  discarded run. **128K context**: a fresh-nonce prompt of 129,024 tokens, then 256 tokens; first token and decode.
- **Context**: Anemone serves 1,048,576 tokens a session. The 65,536-token rows are a benchmark setting only, to
  show the aggregate of many parallel streams: the bench needs about 4,800 tokens a session (Fraser's 2,677-token
  prompt + 2,048 tokens; MIA under 1,000), so 8,192 is the smallest power of two that runs it untruncated.

*1 stream, 1,048,576-token context* (TP4_FITQ: a serve for one user, `--concurrency=single`: one session on thin steps,
which since v0.0.18-beta take a program of six rows beside the one of eight, `--rows=8,6`. A default start holds two
sessions and runs BATCH from eight rows: the next table)

Hardware: the Anemone PP5 rows ran on 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W + 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W; the Anemone TP4_FITQ rows on 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W (TP4; the RTX PRO 6000 not used).

| Setup (settings) | Context tokens; sessions served; **parallel streams** | MIA decode tok/s: structured / code / prose | MIA first token (s) | DSpark accepted tokens a step | Fraser decode tok/s | Fraser cold first token (s); prefill tok/s | Fraser warm first token (s); cached tokens | 50K cold prefill tok/s (time) | 128K context: first token, prefill tok/s; decode tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anemone PP5 balanced, original weights [1] | 1,048,576; 6 served; 1 | 252.3 / 175.9 / 144.8 (248.3 / 173.3 / 140.9) | 0.01 / 0.02 / 0.02 | 5.33 / 3.64 / 2.05 (5.33 / 3.64 / 2.02) | 201.0 (195.5) | 0.99; 2,691 (1.09; 2,465) | 0.02; 2,676 (0.02; 2,672) | 5,638 (8.87 s) (5,310 (9.42 s)) | 21.9 s, 5,884; 111.5 (23.3 s, 5,530; 100.8) |
| Anemone TP4_FITQ, FITQ 3.0 bpw hybrid [2] | 1,048,576; 1 served; 1 | 398.9 / 345.3 / 196.5 (384.5 / 332.8 / 189.4) | 0.01 / 0.01 / 0.01 | 4.96 / 4.22 / 1.98 | 293.1 (278.8) | 1.20; 2,223 (1.23; 2,174) | 0.01; 2,676 (0.01; 2,674) | 4,926 (10.16 s) (4,667 (10.72 s)) | 25.2 s, 5,123; 135.6 (26.7 s, 4,837; 129.9) |
| Anemone TP4_FITQ, FITQ 3.0 bpw K3 [3] | 1,048,576; 1 served; 1 | 415.7 / 359.3 / 219.6 (405.6 / 345.4 / 211.5) | 0.01 / 0.01 / 0.01 | 4.96 / 4.22 / 2.24 | 302.2 (283.3) | 1.19; 2,254 (1.20; 2,234) | 0.01; 2,670 (0.02; 2,674) | 4,943 (10.12 s) (4,674 (10.70 s)) | 25.2 s, 5,126; 134.3 (26.7 s, 4,827; 137.6) |

*Maximum parallel streams, 1,048,576-token context* (all the 1M sessions that fit, each stream its own session)

Hardware: the Anemone PP5 rows ran on 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W + 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W; the Anemone TP4_FITQ rows on 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W (TP4; the RTX PRO 6000 not used).

| Setup (settings) | Context tokens; sessions served; **parallel streams** | MIA aggregate tok/s: structured / code / prose | MIA per stream tok/s | MIA first token (s) | Fraser aggregate tok/s | Fraser per stream decode tok/s | Fraser cold first token median / max (s); aggregate prefill tok/s | Fraser warm first token (s); cached tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anemone PP5 balanced, original weights [1] | 1,048,576; 6 served; **6** | 945.0 / 563.7 / 486.3 (890.8 / 549.1 / 457.5) | 161.3 / 106.8 / 82.0 (152.2 / 103.1 / 77.1) | 0.05 / 0.06 / 0.05 | 548.0 (540.9) | 113.6 (113.1) | 3.68 / 4.23; 3,806 (3.95 / 4.42; 3,673) | 0.05; 2,676 (0.04; 2,675) |
| Anemone TP4_FITQ, FITQ 3.0 bpw hybrid [4] | 1,048,576; 2 served; **2** | 508.8 / 395.0 / 280.9 (515.6 / 400.6 / 282.4) | 258.9 / 223.6 / 142.8 (262.3 / 226.2 / 143.5) | 0.02 / 0.02 / 0.02 | 295.9 (292.4) | 184.5 (184.0) | 2.72 / 2.80; 1,917 (2.79 / 2.87; 1,871) | 0.02; 2,671 (0.02; 2,675) |
| Anemone TP4_FITQ, FITQ 3.0 bpw K3 [5] | 1,048,576; 2 served; **2** | 530.7 / 415.2 / 290.2 (532.3 / 414.1 / 290.9) | 270.2 / 234.5 / 146.9 (271.0 / 234.3 / 146.8) | 0.02 / 0.02 / 0.02 | 297.1 (301.3) | 189.4 (190.2) | 2.67 / 2.75; 1,954 (2.73 / 2.81; 1,910) | 0.02; 2,673 |

*Maximum parallel streams, 65,536-token context* (benchmark setting: all the 64K sessions that fit; v0.0.17-beta held 32 on PP5)

Hardware: the Anemone PP5 rows ran on 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W + 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W; the Anemone TP4_FITQ rows on 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W (TP4; the RTX PRO 6000 not used).

| Setup (settings) | Context tokens; sessions served; **parallel streams** | MIA aggregate tok/s: structured / code / prose | MIA per stream tok/s | MIA first token (s) | Fraser aggregate tok/s | Fraser per stream decode tok/s | Fraser cold first token median / max (s); aggregate prefill tok/s | Fraser warm first token (s); cached tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anemone PP5 balanced, original weights [6] | 65,536; 54 served; **54** | 955.2 / 605.1 / 480.9 (897.4 / 585.8 / 452.5) | 17.8 / 11.7 / 9.0 (28.4 / 19.2 / 14.2) | 0.06 / 0.08 / 0.07 (0.05 / 0.08 / 0.07) | 557.2 (548.2) | 12.5 (20.8) | 29.83 / 35.68; 4,056 (17.93 / 21.98; 3,909) | 0.06; 2,674 (0.07; 2,674) |
| Anemone TP4_FITQ, FITQ 3.0 bpw hybrid [7] | 65,536; 8 served; **8** | 1,047.2 / 836.4 / 568.2 (1,055.5 / 842.3 / 572.9) | 133.1 / 116.5 / 72.7 (134.1 / 117.3 / 73.4) | 0.05 / 0.05 / 0.05 | 466.8 (470.2) | 84.2 (85.5) | 10.12 / 10.45; 2,052 (10.15 / 10.53; 2,044) | 0.05; 2,674 |
| Anemone TP4_FITQ, FITQ 3.0 bpw K3 [8] | 65,536; 8 served; **8** | 1,086.4 / 869.4 / 676.6 (1,086.0 / 869.3 / 679.1) | 138.1 / 121.6 / 85.3 (138.0 / 121.6 / 85.6) | 0.05 / 0.05 / 0.05 | 485.2 (484.8) | 87.0 (87.7) | 9.78 / 10.14; 2,117 (9.90 / 10.22; 2,099) | 0.05; 2,672 (0.05; 2,674) |

Settings notes:

1. Anemone v0.0.18-beta release executable (SHA-256 `bcece987...`), CUDA_DEVICE_ORDER=PCI_BUS_ID, `anemone serve --placement=pp5 --card_order=0,1,3,4,2 --reasoning_effort=75 --context_tokens=1048576 --generated_tokens=1048576 --session_slots=6 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=1 --top_p=1 DATA/tokenizer.bin DATA/original.anemone`; `DATA` = the 1214 data folder with the files of [anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5). Axes `gpu_split=pp5 tuple=balanced/balanced/balanced/balanced` (tuple = category / exactness / concurrency / focus); knobs set by the axes: `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=2`, `--prefix_reuse_tokens=0`. Fit at startup: 6 session(s) of 1,048,576 tokens; served 6.
2. Anemone v0.0.18-beta release executable (SHA-256 `bcece987...`), CUDA_DEVICE_ORDER=PCI_BUS_ID, `anemone serve --placement=tp4_fitq --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=1 --top_p=1 --concurrency=single FRONT_END MAP`; `FRONT_END` = Anemone's front-end tables file (`front_end.tables`, 2,979,103 bytes); `MAP` = the `fitq.exl3map` of [anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw). Axes `gpu_split=tp4_fitq tuple=balanced/balanced/single/balanced` (tuple = category / exactness / concurrency / focus); knobs set by the axes: `--tp_wire_bf16=1`, `--rows=8,6`, `--wide_rows=2048`, `--prefill_cone=1`, `--pipeline_steps=2`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--draft_learned_acceptance=0`, `--draft_session_acceptance=0`, `--draft_base_us=12700`, `--draft_tail_us=2200`, `--draft_row_us=2700`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--tp_parallel_launch=2`. Fit at startup: 1 session(s) of 1,048,576 tokens; served 1.
3. Anemone v0.0.18-beta release executable (SHA-256 `bcece987...`), CUDA_DEVICE_ORDER=PCI_BUS_ID, `anemone serve --placement=tp4_fitq --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=1 --top_p=1 --concurrency=single FRONT_END MAP`; `FRONT_END` = Anemone's front-end tables file (`front_end.tables`, 2,979,103 bytes); `MAP` = the `fitq.exl3map` of [anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw). Axes `gpu_split=tp4_fitq tuple=balanced/balanced/single/balanced` (tuple = category / exactness / concurrency / focus); knobs set by the axes: `--tp_wire_bf16=1`, `--rows=8,6`, `--wide_rows=2048`, `--prefill_cone=1`, `--pipeline_steps=2`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--draft_learned_acceptance=0`, `--draft_session_acceptance=0`, `--draft_base_us=12700`, `--draft_tail_us=2200`, `--draft_row_us=2700`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--tp_parallel_launch=2`. Fit at startup: 1 session(s) of 1,048,576 tokens; served 1.
4. Anemone v0.0.18-beta release executable (SHA-256 `bcece987...`), CUDA_DEVICE_ORDER=PCI_BUS_ID, `anemone serve --placement=tp4_fitq --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=1 --top_p=1 FRONT_END MAP`; `FRONT_END` = Anemone's front-end tables file (`front_end.tables`, 2,979,103 bytes); `MAP` = the `fitq.exl3map` of [anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw). Axes `gpu_split=tp4_fitq tuple=balanced/balanced/multiple/balanced` (tuple = category / exactness / concurrency / focus); knobs set by the axes: `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=3`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`. Startup: "concurrency=balanced: thin steps hold no session at this command's settings, the split's fit ladder 1 (one at a time); BATCH's fit oracle: 1, 1 at --wide_rows=2048; with its fallback knobs 2, 1 at --wide_rows=2048; the route of the most sessions (a tie the rung's, or BATCH's at --wide_rows=2048; BATCH at least 2): BATCH (concurrency=multiple's set) with its fallback knobs, which the command runs again with". Startup: "concurrency=balanced: BATCH serves 2 sessions (its floor 2: the least taken over the first run's fit ladder rung)". Fit at startup: 2 session(s) of 1,048,576 tokens; served 2.
5. Anemone v0.0.18-beta release executable (SHA-256 `bcece987...`), CUDA_DEVICE_ORDER=PCI_BUS_ID, `anemone serve --placement=tp4_fitq --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=1 --top_p=1 FRONT_END MAP`; `FRONT_END` = Anemone's front-end tables file (`front_end.tables`, 2,979,103 bytes); `MAP` = the `fitq.exl3map` of [anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw). Axes `gpu_split=tp4_fitq tuple=balanced/balanced/multiple/balanced` (tuple = category / exactness / concurrency / focus); knobs set by the axes: `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=3`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`. Startup: "concurrency=balanced: thin steps hold no session at this command's settings, the split's fit ladder 1 (one at a time); BATCH's fit oracle: 1, 1 at --wide_rows=2048; with its fallback knobs 2, 1 at --wide_rows=2048; the route of the most sessions (a tie the rung's, or BATCH's at --wide_rows=2048; BATCH at least 2): BATCH (concurrency=multiple's set) with its fallback knobs, which the command runs again with". Startup: "concurrency=balanced: BATCH serves 2 sessions (its floor 2: the least taken over the first run's fit ladder rung)". Fit at startup: 2 session(s) of 1,048,576 tokens; served 2.
6. Anemone v0.0.18-beta release executable (SHA-256 `bcece987...`), CUDA_DEVICE_ORDER=PCI_BUS_ID, `anemone serve --placement=pp5 --card_order=0,1,3,4,2 --reasoning_effort=75 --context_tokens=65536 --generated_tokens=65536 --session_slots=max --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=1 --top_p=1 DATA/tokenizer.bin DATA/original.anemone`; `DATA` = the 1214 data folder with the files of [anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5). Axes `gpu_split=pp5 tuple=balanced/balanced/balanced/balanced` (tuple = category / exactness / concurrency / focus); knobs set by the axes: `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=2`, `--prefix_reuse_tokens=0`. Fit at startup: 54 session(s) of 65,536 tokens; served 54.
7. Anemone v0.0.18-beta release executable (SHA-256 `bcece987...`), CUDA_DEVICE_ORDER=PCI_BUS_ID, `anemone serve --placement=tp4_fitq --context_tokens=65536 --generated_tokens=65536 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=1 --top_p=1 FRONT_END MAP`; `FRONT_END` = Anemone's front-end tables file (`front_end.tables`, 2,979,103 bytes); `MAP` = the `fitq.exl3map` of [anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw). Axes `gpu_split=tp4_fitq tuple=balanced/balanced/multiple/balanced` (tuple = category / exactness / concurrency / focus); knobs set by the axes: `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=3`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`. Startup: "concurrency=balanced: 7 session(s) fit with thin steps, which serve them one at a time; BATCH (concurrency=multiple's set, at --wide_rows=2048) steps them together: the command runs again with it, to serve as many as BATCH fits (at least 7; its fit oracle: 8, 8 at --wide_rows=2048; with its fallback knobs 8, 8 at --wide_rows=2048)". Startup: "concurrency=balanced: BATCH serves 8 sessions (its floor 7: the first run's sessions, at least 2)". Fit at startup: 8 session(s) of 65,536 tokens; served 8.
8. Anemone v0.0.18-beta release executable (SHA-256 `bcece987...`), CUDA_DEVICE_ORDER=PCI_BUS_ID, `anemone serve --placement=tp4_fitq --context_tokens=65536 --generated_tokens=65536 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=1 --top_p=1 FRONT_END MAP`; `FRONT_END` = Anemone's front-end tables file (`front_end.tables`, 2,979,103 bytes); `MAP` = the `fitq.exl3map` of [anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw). Axes `gpu_split=tp4_fitq tuple=balanced/balanced/multiple/balanced` (tuple = category / exactness / concurrency / focus); knobs set by the axes: `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=3`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`. Startup: "concurrency=balanced: 8 session(s) fit with thin steps, which serve them one at a time; BATCH (concurrency=multiple's set, at --wide_rows=2048) steps them together: the command runs again with it, to serve as many as BATCH fits (at least 8; its fit oracle: 8, 8 at --wide_rows=2048; with its fallback knobs 8, 8 at --wide_rows=2048)". Startup: "concurrency=balanced: BATCH serves 8 sessions (its floor 8: the first run's sessions, at least 2)". Fit at startup: 8 session(s) of 65,536 tokens; served 8.

### PP5 and the map splits on checkpoint 1214 (v0.0.24-beta)

**All tables of the FITQ 2.0 presets, and a boot script for each, are in [docs/PRESETS.md](docs/PRESETS.md):** TP4_FITQ2 on four
cards, with the fast setting, with the RTX PRO 6000 and with both, PP4_FITQ2 and PP5_FITQ2, on both maps. It has prompts from 40 to
60,000 tokens, one to 18 users, the MIA and Fraser benchmarks, the quality against the original weights and every option
that fast sets. [docs/BENCHMARK_COMMANDS.md](docs/BENCHMARK_COMMANDS.md) has the full server command behind every table. This page
compares the release with v0.0.23-beta.

**Prompts on TP4_FITQ2 gain most** (tok/s, v0.0.23-beta in brackets). A cold prompt of 60K tokens with the 2.60 map is
read at 6,169 (5,310) on the four CMP cards, at 6,949 with an RTX PRO 6000 beside them and the same answers, and at
10,052 with `--exactness=fast` as well, which changes answers a little
([USAGE.md](docs/USAGE.md#four-cmp-170hx-and-an-rtx-pro-6000-the-fastest-start)). 2K tokens: 2,444 (2,433), 2,450 and
4,229. With the 3.25 map the four cards read 60K tokens at 5,987 (4,595). Writing speed is level.

Measured on the reference machine on 30 December 2026 on the release executable (be38aacd), v0.0.23-beta's (caaf1004),
asked again in turns with it, in brackets: two starts of each a column, three with TP4_FITQ2 and the 2.60 map. The fifth
card and the fast setting are new and stand in a table of their own, two starts each. Nothing else ran on the
machine. The servers were asked at temperature 0. A figure is the mean of the starts, which lie at most 2.9 % apart. Both releases wrote the same texts in
every start; the fast setting may write others.

Every start of the first table but PP4_FITQ2's with the 3.25 map is the plain default of its split, all at 1M of
context with as many sessions as fit. `FOLDER` is the downloaded FITQ 2.0 folder; the last two arguments are the tokenizer's tables and the pack of checkpoint 1214.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# PP5_FITQ2: four CMP 170HX and the RTX PRO 6000, for one user or many
./build/release/anemone serve --placement=pp5_fitq2 --fitq2_dir=FOLDER tokenizer.bin original.anemone
# PP4_FITQ2: the four CMP 170HX alone, for many users with the 2.60 map
./build/release/anemone serve --placement=pp4_fitq2 --fitq2_dir=FOLDER tokenizer.bin original.anemone
# PP4_FITQ2 with the 3.25 map, two sessions: the form of the table
./build/release/anemone serve --placement=pp4_fitq2 --concurrency=single --wide_rows=2048 --fitq2_dir=FOLDER tokenizer.bin original.anemone
# TP4_FITQ2: the four CMP 170HX alone, the fastest answer for one user there
./build/release/anemone serve --placement=tp4_fitq2 --fitq2_dir=FOLDER tokenizer.bin original.anemone
# the same with an RTX PRO 6000 (visible card 2) that helps read prompts: the same answers, the 2.60 map
./build/release/anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --fitq2_dir=FOLDER tokenizer.bin original.anemone
# and with faster prompt arithmetic: answers can change
./build/release/anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --exactness=fast --fitq2_dir=FOLDER tokenizer.bin original.anemone
# the 3.25 map holds one session: these words make one user's answers faster on the four cards
./build/release/anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir=FOLDER tokenizer.bin original.anemone
# with the fifth card this map needs --wide_rows=2048 too, and fast on four cards takes these words
./build/release/anemone serve --placement=tp4_fitq2 --exactness=fast --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17 --fitq2_dir=FOLDER tokenizer.bin original.anemone
```

PP5_FITQ2 takes the routed experts of layers 0 to 31 from [Morrowmake's 2.60 bpw
folder](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) and of all 40 layers from
[AdrienBrault's 3.25 bpw folder](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw); PP4_FITQ2
and TP4_FITQ2 take all 40 from either. TP4_EXL3 runs [LibertAIDAI's 2.9 bpw
map](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw). All of these are lossy; the quality of
the FITQ 2.0 folders is in the release notes ([2.60](RELEASE_NOTES.md#new-in-v0021-beta),
[3.25](RELEASE_NOTES.md#new-in-v0022-beta)).

The prompts are pieces of C source that no server had read before. A prompt's tok/s is its tokens over the time to its
first token. Decode counts behind the first token: a story of 256 tokens with thinking on, a C program of 256 and an
explanation of 400 with it off. The draft helps least in stories, so compare a row with the same text only.

Several users are counted in two ways. **The whole answers:** 256 tokens each, from the first token of any user to the
last of all, so it holds the start and the end, where some wait or have finished. This is the count of v0.0.21-beta's
and v0.0.22-beta's tables. **All writing:** five seconds in the middle of longer stories, while every user writes: what
a busy server gives. The two are not comparable with each other. "Not served" means that no session is left for them.

Hardware: PP5 and PP5_FITQ2 on 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W + 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W; PP4_FITQ2, TP4_FITQ2 and TP4_EXL3 on the 4 × CMP 170HX alone.

| 1,048,576 tokens of context | PP5, original weights | PP5_FITQ2, 2.60 map | PP5_FITQ2, 3.25 map | PP4_FITQ2, 2.60 map | PP4_FITQ2, 3.25 map | TP4_FITQ2, 2.60 map | TP4_FITQ2, 3.25 map | TP4_EXL3, 2.9 bpw map |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sessions; rows a prompt chunk, alone / beside users | 6; 1,024 | 18; 1,024 | 16; 1,024 | 10; 1,024 | 2; 2,048 | 4; 2,048 / 1,024 | 1; 2,048 (1,024) | 2; 1,024 |
| Cold prompt of 2K tokens, alone: prompt tok/s | 2,851 (2,802) | 3,146 (3,117) | 3,134 (3,069) | 2,504 (2,505) | 2,499 (2,504) | 2,444 (2,433) | 2,533 (1,951) | 1,383 (1,383) |
| Cold prompt of 8K tokens, alone | 4,037 (4,033) | 4,486 (4,482) | 4,431 (4,424) | 3,695 (3,696) | 3,794 (3,786) | 4,105 (3,786) | 4,148 (3,062) | 2,530 (2,530) |
| Cold prompt of 60K tokens, alone | 5,792 (5,786) | 5,896 (5,898) | 5,885 (5,881) | 4,443 (4,440) | 5,158 (5,163) | 6,169 (5,310) | 5,987 (4,595) | 3,711 (3,709) |
| One user, a story: tok/s | 117.0 (117.0) | 106.8 (106.9) | 104.8 (104.7) | 94.1 (94.1) | 98.2 (98.2) | 151.1 (149.0) | 104.4 (103.8) | 115.8 (115.6) |
| One user, a C program | 257.8 (257.9) | 255.7 (255.9) | 260.1 (260.1) | 234.9 (234.9) | 236.3 (236.5) | 370.5 (366.6) | 324.2 (322.2) | 286.2 (285.7) |
| One user, an explanation in prose | 147.0 (146.9) | 160.5 (160.6) | 156.4 (156.5) | 135.0 (135.1) | 142.8 (142.7) | 226.1 (223.2) | 162.5 (161.4) | 163.7 (163.6) |
| 2 users, a story each: tok/s together, the whole answers | 206.1 (205.6) | 198.3 (198.5) | 199.2 (200.1) | 168.5 (168.1) | 160.1 (160.2) | 229.5 (227.0) | not served | 172.7 (172.7) |
| 3 users, a story each: tok/s together, the whole answers | 263.8 (263.5) | 280.2 (276.4) | 287.3 (288.5) | not measured | not served | 304.7 (302.7) | not served | not served |
| 4 users, a story each: tok/s together, the whole answers | 321.4 (320.7) | 351.7 (350.9) | 344.2 (344.0) | 206.1 (205.1) | not served | 351.2 (347.7) | not served | not served |
| 5 users, a story each: tok/s together, the whole answers | 342.5 (342.6) | 390.3 (390.6) | 353.8 (353.8) | not measured | not served | not served | not served | not served |
| 8 users, a story each: tok/s together, the whole answers | not served | 501.4 (496.7) | 457.8 (457.4) | 252.6 (254.1) | not served | not served | not served | not served |
| 10 users, a story each: tok/s together, the whole answers | not served | not measured | not measured | 266.9 (266.4) | not served | not served | not served | not served |
| 12 users, a story each: tok/s together, the whole answers | not served | 609.7 (613.9) | 547.1 (548.1) | not served | not served | not served | not served | not served |
| 16 users, a story each: tok/s together, the whole answers | not served | 675.9 (669.8) | 593.3 (594.5) | not served | not served | not served | not served | not served |
| 18 users, a story each: tok/s together, the whole answers | not served | 689.0 (685.5) | not served | not served | not served | not served | not served | not served |
| 4 users, a story each, **all writing**: tok/s together | 345.2 (345.1) | 398.4 (398.9) | 377.6 (378.0) | 213.8 (213.4) | not served | 360.4 (356.4) | not served | not served |
| 8 users, a story each, **all writing**: tok/s together | not served | 544.7 (545.0) | 486.8 (487.0) | 253.5 (254.9) | not served | not served | not served | not served |
| 12 users, a story each, **all writing**: tok/s together | not served | 674.7 (670.1) | 582.8 (585.7) | not served | not served | not served | not served | not served |
| 16 users, a story each, **all writing**: tok/s together | not served | 728.6 (728.3) | 628.2 (633.3) | not served | not served | not served | not served | not served |
| 2 users, a program each: tok/s together, the whole answers | not measured | 399.9 (396.2) | 402.8 (403.6) | not measured | not measured | not measured | not served | not measured |
| 4 users, a program each | not measured | 706.3 (699.8) | 723.7 (715.4) | not measured | not served | 553.2 (551.6) | not served | not served |
| Three users, a story each, beside a cold prompt of 60K tokens: tok/s together | 159.1 (158.6) | 183.5 (184.3) | 191.2 (192.1) | 153.5 (153.6) | one user: 58.7 (58.9) | 89.0 (88.6) | not served | one user: 22.0 (22.0) |
| That prompt's first token, s | 16.62 (16.63) | 18.18 (18.12) | 17.52 (17.56) | 25.02 (25.04) | one user: 15.27 (15.25) | 16.51 (16.92) | not served | one user: 20.63 (20.64) |

**TP4_FITQ2 with the fifth card and the fast setting,** the same questions in the same turns:

| TP4_FITQ2, v0.0.24-beta, 1M of context | 2.60 map, four cards | 2.60, four cards, fast | 2.60, fifth card | 2.60, fifth card, fast | 3.25 map, four cards | 3.25, four cards, `--concurrency=multiple` | 3.25, four cards, fast | 3.25, fifth card | 3.25, fifth card, fast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sessions; rows a prompt chunk, alone | 4; 2,048 | 4; 4,096 | 4; 4,096 | 4; 4,096 | 1; 2,048 | 1; 2,048 | 1; 2,048 | 1; 2,048 | 1; 2,048 |
| Cold prompt of 2K tokens, alone: prompt tok/s | 2,444 | 2,569 | 2,450 | 4,229 | 2,533 | 2,436 | 2,610 | 2,436 | 2,507 |
| Cold prompt of 8K tokens, alone | 4,105 | 5,905 | 4,125 | 7,841 | 4,148 | 3,850 | 4,431 | 3,927 | 4,225 |
| Cold prompt of 60K tokens, alone | 6,169 | 7,469 | 6,949 | 10,052 | 5,987 | 5,967 | 6,629 | 6,512 | 7,901 |
| One user, a story: tok/s | 151.1 | 151.2 | 151.1 | 151.7 | 104.4 | 140.5 | 104.6 | 140.6 | 140.7 |
| One user, a C program | 370.5 | 371.1 | 371.0 | 372.1 | 324.2 | 377.1 | 324.8 | 377.2 | 377.3 |
| One user, an explanation in prose | 226.1 | 226.0 | 225.8 | 227.2 | 162.5 | 222.2 | 162.7 | 222.4 | 222.4 |
| 4 users, a story each: tok/s together, the whole answers | 351.2 | 351.3 | 351.2 | 351.7 | not served | not served | not served | not served | not served |
| Three users, a story each, beside a cold prompt of 60K tokens: tok/s together | 89.0 | 88.7 | 89.7 | 88.9 | not served | not served | not served | not served | not served |
| That prompt's first token, s | 16.51 | 14.86 | 15.09 | 12.70 | not served | not served | not served | not served | not served |

TP4_FITQ2 with the 3.25 map reads a prompt in chunks of 2,048 rows in place of 1,024, because v0.0.24-beta's programs
leave the room for it; most of its gain comes from there. `--wide_rows=1024` gives the former chunk.

**One user of the 3.25 map writes faster on the four cards with `--concurrency=multiple --wide_rows=2048`:** a story at
140.5 tok/s in place of the default start's 104.4, a program at 377.1 in place of 324.2. The default start takes these
settings by itself only where two sessions or more fit. A start with the fifth card has them always and writes the same
texts; the default start's texts can differ from both. The default stays as it is in this release.

The longest wait between two tokens of a user on PP5_FITQ2 with the 3.25 map is 76 ms with 12 users and 133 ms with
16 (86 and 142).

TP4_EXL3 serves four sessions at 524,288 tokens of context, half of the table's. There 4 users with a story each got
240.4 tok/s with v0.0.23-beta (29 December 2026), one with a program 285.5, and a cold prompt of 60K tokens was read at
3,719 tok/s; that context was not measured again.

With cards of more than 64 GB more sessions fit; the [recipe page of the 3.25 bpw
folder](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq2-3.25bpw-anemone-recipe) gives numbers for cards of
80 GB, which are calculated and not tested.

### PP5 on checkpoint 1214 (v0.0.18-beta)

Measured on the reference machine on 23 December 2026 on the release executable (bcece987), original weights, T=0,
thinking off, PP5 at 6 sessions of 1M with layout L4 (`--focus=decode`'s); v0.0.17-beta's release executable (bfe7999e)
in brackets on the same command in the same lease (four 1M prompts at once: v0.0.17-beta's release check). One run each:
the 1M rows vary by up to about 20 % between runs. T=0 and seeded T=1 texts equal v0.0.17-beta's, 8 of 8 each (4 of 4 at
four streams), and so do the 1M prompt's T=0 text and Fraser's fixed-nonce T=0 text. Ready in 54 s. One and six streams
of the default start are in the tables [above](#checkpoint-1214-on-the-reference-machine).

Hardware: 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W + 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W.

| Original PP5 on 1214, 6 sessions of 1M | v0.0.18-beta (v0.0.17-beta) |
| --- | ---: |
| 1M fill (1,046,528 tokens): first token (s) | 221.7 (232.4) |
| Decode after the 1M fill (tok/s) | 108.9 (105.5) |
| Four 1M prompts at once: prefill together; then one stream's decode, mean of the four (tok/s) | 4,728; 75.7 (4,505; 75.2 in v0.0.17-beta's release check, 22 December) |
| Fraser at 512K, 10 random nonces: decode, median (tok/s) | 204.2 (202.1) |
| One decoder beside a cold 54K prompt, default start (tok/s); the prompt (tok/s) | 61.8; 5,003 (65.0; 4,695) |

On checkpoint 1017 one stream decodes 247.9 / 190.6 / 129.6 tok/s (v0.0.12-beta, below) at 4.96 / 3.70 / 2.04 accepted
tokens a step; on 1214 v0.0.18-beta decodes 252.3 / 175.9 / 144.8 tok/s at 5.33 / 3.64 / 2.05, with a draft of seven
positions: 47 / 48 / 71 steps a second, against 50 / 52 / 64 on 1017.

### TP4_FITQ on v0.0.13-beta

Measured on 14 December 2026 on build 3f8b7ac0, its kernel code the release's, and in brackets on v0.0.12-beta's release
executable (1cdf50c6) in the same lease, on the reference machine, the CMPs at 150 W, through the same client, prompts
and settings (T=0, thinking off): MIA's structured, code and prose answers at one, four and eight streams (three runs),
a 50K-token cold prefill (the median of three), a generator decoding alone, and a fixed 1,046,556-token prompt's first
token and the 256-token decode after it (one run each: these rows vary by up to about 20 % between runs). Four
identity prompts give v0.0.12-beta's texts at T=0 and at seeded T=1. The full tables and their method are in
[RELEASE_NOTES.md](RELEASE_NOTES.md#measured).

TP4_FITQ: the published model and the v3 map, each at its default static 1M fit (one session, 512 wide rows), with
v0.0.12-beta's executable at its own fit (one session of 524,288 tokens, `--wide_rows=1024`) in brackets; the last
column is vLLM on the v3 weights and the same four CMPs ([SERVING.md](docs/models/deepseek_v41_flash/SERVING.md#53b-tp4_fitq-a-fitq-map-rd);
PRO excluded):

Hardware: 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W, for Anemone and for vLLM (the RTX PRO 6000 not used).

| TP4_FITQ, 1 session of 1M | Anemone, the published model | Anemone, v3 | vLLM 0.35.0, v3 weights, 1M (12-13 Dec 2026) |
| --- | ---: | ---: | ---: |
| One stream, structured / code / prose (tok/s) | 384.5 / 296.3 / 196.0 (383.2 / 297.0 / 196.1) | 385.0 / 296.1 / 204.3 (384.1 / 296.4 / 204.0) | 364.4 / 279.6 / 179.2 |
| One stream, first token, structured / code / prose (ms) | 12 / 15 / 15 (12 / 15 / 14) | 12 / 15 / 15 (12 / 15 / 15) | 128 / 108 / 111 |
| Four streams sent at once (Anemone: its 1 session serves them one after the other; vLLM: in parallel): structured / code / prose (tok/s) | 380.5 / 275.8 / 194.9 (379.5 / 275.1 / 194.5) | 381.1 / 275.7 / 203.1 (380.3 / 275.5 / 202.7) | 671.9 / 300.8 / 357.5 |
| Eight streams sent at once (Anemone: one after the other; vLLM: in parallel): structured / code / prose (tok/s) | 380.1 / 276.2 / 194.9 (379.4 / 276.9 / 194.7) | 380.4 / 275.5 / 203.0 (379.7 / 275.6 / 202.6) | 678.3 / 347.8 / 336.3 |
| 50K cold prefill (tok/s) | 2,863 (3,359) | 2,870 (3,360) | 4,276 |
| 1M fill (1,046,556 tokens): first token (s) | 367.5 (151.3 at 522,240 tokens) | 366.6 (151.2 at 522,240 tokens) | 696.9 |
| Decode after the fill (tok/s) | 114.2 (120.4 at 522,240 tokens) | 105.5 (131.4 at 522,240 tokens) | 50.1 |
| A generator alone (tok/s) | 131.4 (130.9) | 130.9 (130.7) | 122.3 |
| A generator during a 50K read (tok/s) | - (one session: the reader waits) | - (one session: the reader waits) | 14.8 |

The one-, four- and eight-stream rows equal v0.0.12-beta's within 0.5 %. The 1M fill now serves, where v0.0.12-beta's
own fit held 522,240 tokens of prompt. The 50K cold prefill is slower, 2,863 against 3,359 tok/s on the published
model: the 1M fit leaves room for 512 wide rows, where v0.0.12-beta's 512K fit used 1,024; v0.0.15-beta
reads 1214's prompts in chunks of 2,048 rows at 1M.

The published model against v3: the same bits a weight and layout (both map files 10,518,176 bytes, their descriptors
differing only in source, quantization config and digests). Its structured and code rates, 50K prefill, 1M fill first
token and lone generator match v3 within 0.4 %. Its prose runs 4.1 % slower: 196.0 against 204.3 tok/s at one stream,
drafts accepted 2.12 against 2.24 a step, as on v0.0.12-beta (196.1 against 204.0); the two maps write different
texts, so their drafts differ. Decode after the 1M fill: 114.2 against 105.5 tok/s (one run each).

On the same weights, Anemone's v3 column against vLLM:
- Anemone leads at one stream: 385.0 / 296.1 / 204.3 against 364.4 / 279.6 / 179.2 tok/s, first tokens 12-15 ms
  against 108-128.
- Anemone leads on the 1M fill's first token (366.6 against 696.9 s) and the decode after it (105.5 against 50.1
  tok/s).
- vLLM leads at four streams in all, 671.9 / 300.8 / 357.5 against 381.1 / 275.7 / 203.1 tok/s, and at eight, 678.3 /
  347.8 / 336.3 against 380.4 / 275.5 / 203.0. The cause: Anemone holds one 1M session, so the other streams queue,
  while vLLM's paged pool shares its tokens among four sequences.
- vLLM leads on the 50K cold prefill: 4,276 against 2,870 tok/s. The cause: the 1M fit leaves room for 512 wide rows.

A one-session column has no generator-during-a-read figure: its reader waits for the generator to finish. On every
multi-session split a decode stream slows next to a concurrent long prefill, as on v0.0.12-beta
([RELEASE_NOTES.md](RELEASE_NOTES.md#limits)); v0.0.15-beta keeps decoding
beside it ([RELEASE_NOTES.md](RELEASE_NOTES.md#faster-in-v0015-beta)). vLLM:
[mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) v4 (e024db92: vLLM 0.35.0 with the CMP
kernels of kprinssu/vllm-170hx), TP4 over the four CMPs at 1,048,576 tokens (TP must divide the 64 heads, so the PRO
stays idle), its serve flags with 4 sequences and DSpark 5, the KV offload lowered from its 32 GiB to 16 GiB (this
host's /dev/shm), measured on 12-13 December 2026 with the same client and not measured again.

### v0.0.12-beta against v0.0.11-beta

v0.0.12-beta's release executable (SHA-256 prefix 1cdf50c6) and, in brackets, v0.0.11-beta's (162a65ea) on the reference
machine on 12 December 2026, the CMPs at 150 W, each executable in its own lease, through the same client, prompts and
settings (T=0, thinking off): MIA's structured, code and prose answers at one, four and eight streams, a 50K-token cold
prefill (the median of three) and decode after a filled context (256 tokens, one run on a prompt with a fresh nonce:
these rows vary by up to about 20 % between runs). Every MIA text is identical between the two executables, 33 of 33 on
each split. The full tables and their method are in [RELEASE_NOTES.md](RELEASE_NOTES.md#measured-1).

| Original PP5, 6 sessions of 1M (the default) | v0.0.12-beta (v0.0.11-beta) |
| --- | ---: |
| One stream, structured / code / prose (tok/s) | 247.9 / 190.6 / 129.6 (248.4 / 191.0 / 129.7) |
| Four streams, all: structured / code / prose (tok/s) | 798.9 / 499.9 / 422.5 (801.6 / 500.6 / 424.5) |
| Eight streams, all: structured / code / prose (tok/s) | 679.5 / 417.9 / 362.9 (682.1 / 453.0 / 364.4) |
| 50K cold prefill (tok/s) | 4,315 (4,326) |
| Decode after 129K / 522K / 1M filled (tok/s) | 88.6 / 93.6 / 85.4 (84.3 / 92.0 / 88.0) |

The eight-stream code runs last under a second each: their three runs gave 370.5, 452.4 and 417.9 tok/s in all
(v0.0.11-beta 370.0, 453.0 and 453.2).

### v0.0.11-beta measurements

Anemone v0.0.11-beta measured on 857e4e81 (source `283fcb7b`), whose hot path is text-identical to the release
executable 162a65ea, on 8 December 2026, with v0.0.10-beta's values in brackets (its pre-fix executable, SHA-256 prefix
abdc7836, on 3 December 2026; the PP5 column on 2 December), with the documented balanced commands
([SERVER_PROFILE_COMMANDS.json](docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json): EXL3 balanced on the 2.9
bpw map, TP4_A4NX balanced on the A4NX map, original PP5 balanced) and the 5-6 November protocols, the CMP cards at
their 150 W limit (the November runs set them to 180 W); v0.0.10-beta's bracketed values are the matrix's
[V13](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v13-v0010-beta-on-the-release-branchs-earlier-and-pre-fix-executables-pp5-at-1m-pp5s-fast-tier-tp4_a4nx-and-tp4_exl3-batching-2-3-dec-2026).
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
| C1 structured donor decode (tok/s) | 316.6 (315.5) | 383.3 (375.6) | 247.6 (247.6) | 7.8 (6 November 2026) |
| C8 structured aggregate donor decode (tok/s) | 869.2 (865.9) | 1,030.5 (995.0) | 805.9 (806.2) | outside one-session, capacity 512 scope |
| Strict cold prefill, nine cached=0 requests (tok/s) | 3,159 (3166.0) | 3,713 (3713.0) | 3,992 (4006.0) | outside one-session, capacity 512 scope |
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

Anemone's columns are v0.0.11-beta measured on 857e4e81 (source `283fcb7b`), whose hot path is text-identical to the
release executable 162a65ea, on **8 December 2026**, v0.0.10-beta's in brackets (its pre-fix executable on 3 December
2026, PP5's on 2 December, as above), on the documented balanced commands and the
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
| Donor C1 structured (tok/s) | 316.6 (315.5) | 383.3 (375.6) | 247.6 (247.6) | 291.4 | 312.5 | 355.8 |
| Donor C1 code (tok/s) | 227.9 (227.5) | 281.7 (276.3) | 190.6 (190.6) | 212.3 | 245.5 | 259.8 |
| Donor C1 prose (tok/s) | 159.5 (160.8) | 199.5 (196.5) | 129.6 (129.6) | 150.9 | 164.2 | 193.6 |
| Donor C8 structured, aggregate (tok/s) | 869.2 (865.9) | 1,030.5 (995.0) | 805.9 (806.2) | 806.8 | 779.8 | 886.3 |
| Donor C8 code, aggregate (tok/s) | 604.7 (598.1) | 770.2 (739.0) | 547.2 (547.4) | 475.0 | 436.0 | 609.3 |
| Donor C8 prose, aggregate (tok/s) | 466.2 (468.6) | 618.3 (592.7) | 422.3 (422.5) | 348.6 | 433.7 | 448.4 |
| Strict cold prefill, nine requests (tok/s) | 3,159 (3166.0) | 3,713 (3713.0) | 3,992 (4006.0) | 1746.0 | 3807.0 | 2343.0 |
| Fraser C1 TTFT (ms) | 1,615 (1622.2) | 1,413 (1426.0) | 1,494 (1502.8) | 1518.0 | 857.0 | 1118.0 |
| Prepared-model start to serving (s; Anemone replica copy excluded) | 31.4 (31.4) | 47.5 (46.5; the A4NX map read from one NVMe copy, no replica; includes the BATCH rerun) | 19.2 (19.2) | 499.0 | ~210–420 | ~205 |

## Fraser comparison

[Fraser protocol](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v3-fraser-27k-prompt-thinking-off-2048-token-cap-t0):
2.7K-token prompt, thinking off, 2,048-token output cap and T=0. Anemone uses v0.0.11-beta measured on
857e4e81 (source `283fcb7b`), whose hot path is text-identical to the release executable 162a65ea, on **8 December
2026**, v0.0.10-beta's in brackets (its pre-fix executable on 3 December 2026,
PP5's column on 2 December, as above), with the documented balanced commands, the CMP cards at 150 W
(the 6 November Anemone runs: 180 W); peer measurements retain their recorded dates, recipes and power. Curtis uses the
speed lane. C1, C4 and C8 mean one, four and eight concurrent users. Values are medians; end-to-end aggregate rates
include time to first token (TTFT). Original PP5 uses native PRO arithmetic, so outputs depend on assigned layers.

| Metric | Anemone EXL3 balanced | Anemone TP4_A4NX balanced | Anemone original PP5 weights balanced | Curtis | Morrow | GNmac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 per-stream decode (tok/s) | 232.9 (228.9) | 278.1 (267.9) | 179.5 (175.1) | 214.1 | 231.8 | 253.8 |
| C1 end-to-end aggregate (tok/s) | 195.9 (192.8) | 232.2 (224.6) | 158.1 (154.5) | 183.9 | 210.2 | 221.6 |
| C1 TTFT (ms) | 1,615 (1622.2) | 1,413 (1426.0) | 1,494 (1502.8) | 1518.0 | 857.0 | 1118.0 |
| C4 per-stream decode (tok/s) | 100.9 (100.8) | 129.4 (126.4) | 147.9 (146.7) | 74.2 | 94.6 | 103.0 |
| C4 end-to-end aggregate (tok/s) | 301.1 (303.4) | 377.9 (373.1) | 431.2 (435.4) | 258.6 | 316.2 | 339.8 |
| C4 TTFT (ms) | 6,332 (6368.8) | 5,533 (5554.9) | 4,506 (4540.6) | 4610.0 | 3547.0 | 3450.0 |
| C8 per-stream decode (tok/s) | 64.1 (64.0) | 82.8 (80.5) | 74.5 (74.5) | 55.5 | 55.2 | 63.1 |
| C8 end-to-end aggregate (tok/s) | 363.2 (362.5) | 452.3 (438.1) | 462.6 (453.7) | 361.9 | 361.9 | 421.1 |
| C8 TTFT (ms) | 12,623 (12631.7) | 11,058 (11105.8) | 7,477 (7512.1) | 6993.0 | 6825.0 | 5081.0 |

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
- [FITQ 2.0 presets](docs/PRESETS.md): boot scripts, fast against usual, every table.
- [Benchmark commands](docs/BENCHMARK_COMMANDS.md): the full server command behind every table.
- [Development](docs/DEVELOPMENT.md): checks, generators and source layout.
- [Tools](tools/README.md): source programs, dependencies and examples.
- [Release notes](RELEASE_NOTES.md): version scope and known limits.
- [Contributing](CONTRIBUTING.md): the standards for pull requests, issues and requests.
- [Validation](docs/VALIDATION.md): build verification and evidence boundaries.

The tree contains source, required build inputs and curated public results.
Development notebooks, operator handoffs and raw workstation logs are retained
outside the public repository. Generated build outputs belong in `build/`.

## Credits

Anemone exists because many people publish their work: weight formats, kernels, serving recipes, quantized models,
measurements and what they found out about the cards. Thank you to all of them.

### People and groups

- **Curtis** ([@BBacktesting](https://x.com/BBacktesting)) — [CurtisAccelerate](https://github.com/CurtisAccelerate).
- **Morrow** ([@Morrowmake](https://x.com/Morrowmake)) — [FITQ](https://github.com/Morrowmake/fitq) and [CMP 170HX inference work](https://github.com/Morrowmake/vllm-cmp170hx).
- **GNmac** ([@GNmac](https://x.com/GNmac)) — [CMP 170HX project](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx).
- **Sean Phan** ([@seanphan](https://x.com/seanphan)) — [PixelML/club-170hx](https://github.com/PixelML/club-170hx).
- **Zack** ([@ZackO2o](https://github.com/ZackO2o)) — [MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX), an engine in Rust for the same cards and model. Its fast reading of prompts set the goal for v0.0.24-beta, and the joined last step, the faster prompt arithmetic and the larger chunks follow its ideas ([thanks](RELEASE_NOTES.md#thanks-to-zack-and-monaizi-170hx)).
- **Turboderp** ([@turboderp_](https://x.com/turboderp_)) — [ExLlamaV3](https://github.com/turboderp-org/exllamav3).
- **Petri Krohn** ([@PetriKrohn](https://github.com/PetriKrohn)) — [CMP 170HX unlock research](https://github.com/dartraiden/NVIDIA-patcher/issues/73) and the [FACEB13D talk](https://talks.mrmcd.net/2026/talk/ZDRJLV/), with Jon Pry, Cab, Humvee55, BlackSun, duggasco, Amogh Munikote and the others named in the [full credits](docs/CREDITS.md).
- The members of the **CMP 170HX Owners** group on X.
- The members of the **FITQ Gang** group on X.
- The [**cmpunlocker Discord channel**](https://discord.gg/CdHSakKSFv).

### Projects

The tables name the projects Anemone learned from and what it read them for. To be listed means that the source was
read or measured; where a design in Anemone follows a project, the [release notes](RELEASE_NOTES.md) say so. The
[full credits](docs/CREDITS.md) give the revisions read, the pull requests consulted and their contributors. Every
project keeps its own licence.

#### Quantization formats and encoders

| Project | What Anemone read it for |
| --- | --- |
| [Morrowmake/fitq](https://github.com/Morrowmake/fitq) | The FITQ 1.0 and FITQ 2.0 weight formats: specification, encoder and test vectors. |
| [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | The EXL3 format, its encoder and the cooperative expert kernels. |
| [AlexBrandes/exllamav3](https://github.com/AlexBrandes/exllamav3) | The A4NX codebook and its format text. |
| [kindlingai/exlr8](https://github.com/kindlingai/exlr8) | The EXLR8 low-bit format and its kernels. |
| [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ) | Low-bit quantization by Gumbel-softmax sampling, with [RCO](https://github.com/IST-DASLab/RCO) from the same group. |
| [CaseyMountains/fitq-lowbit-explorer](https://github.com/CaseyMountains/fitq-lowbit-explorer) | Quality, speed and memory of FITQ maps between 2.0 and 3.0 bpw, side by side. |
| [wjsghk7664/fitq-engram-assembler](https://github.com/wjsghk7664/fitq-engram-assembler) | Engram tables in FITQ 1.0. |
| [wjsghk7664/fitq-Volta](https://github.com/wjsghk7664/fitq-Volta) | FITQ 2.0 on cards older than Ampere. |
| [jraw95/r9700-fitq2](https://github.com/jraw95/r9700-fitq2) | FITQ 2.0 with INT8 products on AMD cards, with its [ExLlamaV3 branch](https://github.com/jraw95/exllamav3). |
| [bahira/xeno](https://github.com/bahira/xeno) | Lossless compression of BF16 weights and products on the compressed form. |

Also read: [abliter8-ai/strata-fitq2-radeon](https://github.com/abliter8-ai/strata-fitq2-radeon), [aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ), [falcosfailsafe/nemochonk-ampere-quant](https://github.com/falcosfailsafe/nemochonk-ampere-quant) and [tpurtell/fitq](https://github.com/tpurtell/fitq).

#### DeepSeek-V4.1-Flash on CMP 170HX, A100 and other SM80 cards

| Project | What Anemone read it for |
| --- | --- |
| [CurtisAccelerate/DeepSeekv41-Flash-1017-EXL3-CMP170HX](https://github.com/CurtisAccelerate/DeepSeekv41-Flash-1017-EXL3-CMP170HX) | EXL3 serving on SM80, native expert kernels, public benchmark methods; also [EXL3-TC-MoE](https://github.com/CurtisAccelerate/DeepSeekv41-Flash-EXL3-TC-MoE) and [dsv41-epyc-serve](https://github.com/CurtisAccelerate/dsv41-epyc-serve). |
| [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx) | SM80 attention and expert kernels, sums between cards in two hops, lossless short packets; with the [serving recipe](https://github.com/Morrowmake/dsv41-flash-cmp170hx-recipe). |
| [GNmac-lab/deepseek-v41-flash-1017-cmp170hx](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx) | Serving on CMP 170HX cards, sums between cards, deployment. |
| [AdrienBrault/deepseek-v4.1-flash-4x-cmp170hx](https://github.com/AdrienBrault/deepseek-v4.1-flash-4x-cmp170hx) | TP4 on four CMP 170HX cards with FITQ maps: uneven shares of an expert, one INT8 plane in prefill, scans shared by the cards. |
| [mattbelli/r80](https://github.com/mattbelli/r80) | A whole expert step in one launch, and rounds sent ahead when the drafts are copied from the text. A fork of [1CatAI/1CatRT](https://github.com/1CatAI/1CatRT). |
| [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) | Three cards with one INT8 plane in FITQ prefill, hyper-connection work beside the sums. |
| [ZackO2o/MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX) | An engine in Rust by Zack that reads prompts very fast: a short prompt or a prompt's end in one joined step, prompt arithmetic without a fixed order, large prompt chunks, sums beside the next rows. The model for v0.0.24-beta's prompt work. |
| [HalfVulpes/Deepinfer-SM80](https://github.com/HalfVulpes/Deepinfer-SM80) | Sums between four cards in four hops, index scans shared by the cards. |
| [domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) | Attention pools of long sessions in host memory. |
| [canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80) | Index scan with eight rows on one key read, selection in one launch, prefill split by rows. |
| [knapcio/ds41-fast](https://github.com/knapcio/ds41-fast) | Lossless pruning of index pages, drafts under sampling, prefill cut between layers. |
| [CaseyMountains/dsv41-flash-fitq-pp4-recipe](https://github.com/CaseyMountains/dsv41-flash-fitq-pp4-recipe) | FITQ on four cards as PP4 and TP4, an eight-row expert kernel. |
| [ToyBox456/vllm-dsv41-fitq](https://github.com/ToyBox456/vllm-dsv41-fitq) | FITQ row scales as signs and one unit, experts of two precisions in one layer. |
| [circuitbreaker77/vllm-fitq-a100](https://github.com/circuitbreaker77/vllm-fitq-a100) | FITQ kernels for unmodified vLLM, and the first public FITQ 2.0 speeds on SM80 we found. |
| [kaka86mm/dsv41-tp4-nvlink-170hx](https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx) | Attention, hyper-connection and fused sum kernels of a TP4 stack over NVLink; also [PP4](https://github.com/kaka86mm/dsv41-flash-pp4-170hx) and [DGX Spark](https://github.com/kaka86mm/dsv41-tp4-dgx-spark). |
| [hiddendevj/epyc-4x170hx-deepseek-v41](https://github.com/hiddendevj/epyc-4x170hx-deepseek-v41) | A sum in four hops for small steps, host settings of an EPYC machine. |
| [darkmaniac7/dsv41-flash-a100-recipe](https://github.com/darkmaniac7/dsv41-flash-a100-recipe) | Wider draft blocks, long copy drafts, low-bit copies of the output head. |
| [ScottRBK/dsv41-flash-1214-4x170hx](https://github.com/ScottRBK/dsv41-flash-1214-4x170hx) | Sums through host memory, lossless compression of the prefill sums. |
| [lancelin111/ds-v41-1214-sm80](https://github.com/lancelin111/ds-v41-1214-sm80) | The embedding table in host memory, read by the cards themselves. |
| [repeaterdroid/dsv41-cmp170hx-serving](https://github.com/repeaterdroid/dsv41-cmp170hx-serving) | A draft width chosen for each request. |
| [EthanZhangCN/dsv41f-selfq12l-tp4](https://github.com/EthanZhangCN/dsv41f-selfq12l-tp4) | Exact selection of the top 512 entries in two launches. |
| [pora1245/hdlab-dsv41f-recipe](https://github.com/pora1245/hdlab-dsv41f-recipe) | A source build recipe for the original weights. |
| [ChinaBoy0618/prefill-lane](https://github.com/ChinaBoy0618/prefill-lane) | Prefill and decode side by side on one card. |
| [xormal/vllm-sm80](https://github.com/xormal/vllm-sm80) | Sums between cards as a star through host memory. |
| [yunyinbanfu/deepseek-v4-flash-0731-sm80](https://github.com/yunyinbanfu/deepseek-v4-flash-0731-sm80) | Neighbouring rows that share the keys of their windows, long-session tests. |
| [keplerzip/deepseek-v4.1-flash-1017-a100-deepinfer](https://github.com/keplerzip/deepseek-v4.1-flash-1017-a100-deepinfer) | Index keys in four bits, image options of a request. |
| [yeungtuzi/Xiaotu-LLM](https://github.com/yeungtuzi/Xiaotu-LLM) | Several saved points in one conversation. |
| [fkerwang/kernelBench-dsv4.1](https://github.com/fkerwang/kernelBench-dsv4.1) | Test rules for expert and attention kernels. |
| [AlexBrandes/cmp170hx-deepseek-v41-flash](https://github.com/AlexBrandes/cmp170hx-deepseek-v41-flash) | A4NX on CMP 170HX cards. |

Also read: [05yuki/dsv41-flash-dual-epyc](https://github.com/05yuki/dsv41-flash-dual-epyc), [andreasgru/ds41-flash-hybrid](https://github.com/andreasgru/ds41-flash-hybrid), [clee/vllm-sm80](https://github.com/clee/vllm-sm80), [guqiong96/Lvllmds4-x](https://github.com/guqiong96/Lvllmds4-x), [leinasi2014/deepseek-v4-vision-cmp170hx](https://github.com/leinasi2014/deepseek-v4-vision-cmp170hx), [liumorrisclaw/dsv41-flash-cmp170hx](https://github.com/liumorrisclaw/dsv41-flash-cmp170hx), [MidasMining/dsv41-1214-rungb](https://github.com/MidasMining/dsv41-1214-rungb), [PixelML/sm80vllm](https://github.com/PixelML/sm80vllm), [Sojun80/sojun-deepseek-v41-flash-1214-cmp170hx](https://github.com/Sojun80/sojun-deepseek-v41-flash-1214-cmp170hx), [Tokha233/deepseek-v4.1-flash-a100-turbo](https://github.com/Tokha233/deepseek-v4.1-flash-a100-turbo), [wgkbfcp/deepseek-v4.1-flash-1017-cmp170hx-recipe](https://github.com/wgkbfcp/deepseek-v4.1-flash-1017-cmp170hx-recipe), [Zanooda/deepseek-v4.1-flash-cmp170hx](https://github.com/Zanooda/deepseek-v4.1-flash-cmp170hx), [Zanooda/deepseek-v4.1-flash-sm80](https://github.com/Zanooda/deepseek-v4.1-flash-sm80) and [zebgop-ops/dsv41reap-pp](https://github.com/zebgop-ops/dsv41reap-pp).

#### DeepSeek-V4.1-Flash on other hardware

| Project | What Anemone read it for |
| --- | --- |
| [ashhart/TensorFold](https://github.com/ashhart/TensorFold) | FITQ decode and prefill kernels, two chunks half a layer apart, the one-pass sampler bound; after [Morrowmake/TensorFold](https://github.com/Morrowmake/TensorFold). |
| [basetenlabs/deepseek-ultrafast](https://github.com/basetenlabs/deepseek-ultrafast) | DeepSeek-V4.1-Flash on Blackwell data-centre cards. |
| [Stardust-minus/dsv41-flash-h200-single-stream](https://github.com/Stardust-minus/dsv41-flash-h200-single-stream) | One fast stream on Hopper: dependent launches, the draft chain in one launch, FP4 decode by table. |
| [tpurtell/ds41rt](https://github.com/tpurtell/ds41rt) | A native DeepSeek-V4.1 runtime. |
| [MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks) | Serving on DGX Spark, also [EXL3 on two](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks) and [1214 on four](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks). |
| [antirez/ds4](https://github.com/antirez/ds4) | A small native DeepSeek engine. |
| [Niko1221/Strata](https://github.com/Niko1221/Strata) | DeepSeek kernels and their reviews. |
| [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken) | DeepSeek serving and speculative decoding. |

Also read: [bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10), [bertholomus/deepseek-v4.1-tensorfold-tp4-4xgb10](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp4-4xgb10), [Elevatormusic/DeepSeek-V4.1-Flash-1017-EXL3-TensorFold-2x-DGX-Spark](https://github.com/Elevatormusic/DeepSeek-V4.1-Flash-1017-EXL3-TensorFold-2x-DGX-Spark), [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark), [knapcio/DeepSeek-V4.1-Flash-4x-DGX-Spark-TP4](https://github.com/knapcio/DeepSeek-V4.1-Flash-4x-DGX-Spark-TP4), [sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark), [tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks), [vcruz305/DeepSeek-V4.1-Flash-EXL3-DGX-Spark-recipe](https://github.com/vcruz305/DeepSeek-V4.1-Flash-EXL3-DGX-Spark-recipe), [vcruz305/DeepSeek-V4.1-Flash-GGUF-DGX-Spark-recipe](https://github.com/vcruz305/DeepSeek-V4.1-Flash-GGUF-DGX-Spark-recipe) and [vcruz305/DSV4.1-Flash-1017-EXL3-Spark-recipe](https://github.com/vcruz305/DSV4.1-Flash-1017-EXL3-Spark-recipe).

#### Engines, kernels and recipes for other models

| Project | What Anemone read it for |
| --- | --- |
| [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) | NVIDIA's local inference server, earlier Flare, with its [recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes): work placed beside the sums, TP4 prefill by rows. |
| [local-inference-lab/b12x](https://github.com/local-inference-lab/b12x) | SM120 kernels: attention with shared keys, dependent launches, wide weight loads. |
| [wjsghk7664/AmpereXceed](https://github.com/wjsghk7664/AmpereXceed) | Index scans with shared key stages, attention with shared keys, FITQ prefill tiles; also [AmpereXceed-Dense](https://github.com/wjsghk7664/AmpereXceed-Dense) and [CUDAXceed](https://github.com/wjsghk7664/CUDAXceed). |
| [pora1245/hdlab-Lightning](https://github.com/pora1245/hdlab-Lightning) | INT8 and FITQ prefill with an expert's parts side by side, copies that spare the L2 cache. |
| [pora1245/hdlab-vllm-sm80](https://github.com/pora1245/hdlab-vllm-sm80) | Attention scores through a two-stage ring, launch grids that fill the card. |
| [leinasi2014/170hx-qwen4](https://github.com/leinasi2014/170hx-qwen4) | A custom C++ engine for one CMP 170HX: unpacked session records, a head screen by bit planes, image encoder speed. |
| [Albatross-Automata/inkling-cmp-engine](https://github.com/Albatross-Automata/inkling-cmp-engine) | A custom engine for CMP 170HX: attention with one block for a row, FP4 experts. |
| [sunjeewa/amperegen](https://github.com/sunjeewa/amperegen) | A custom engine with FITQ 2.0: attention rows that share one read of their keys. |
| [migk153/BasaltFit-Ampere](https://github.com/migk153/BasaltFit-Ampere) | Prefill experts in one block, hyper-connection work on a branch of the graph. |
| [caffentrager/g4x](https://github.com/caffentrager/g4x) | A FITQ engine for Gemma 4 without dependencies. |
| [turbo-tan/tqllm](https://github.com/turbo-tan/tqllm) | A screened output head for sampled requests, saved points of a conversation. |
| [tpurtell/sparkinfer-glmrt](https://github.com/tpurtell/sparkinfer-glmrt) | Kernels for the FITQ 2.0 slot classes, and [CuteAFD](https://github.com/tpurtell/cuteafd) from the same author. |
| [ToyBox456/vllm-ml5-fitq](https://github.com/ToyBox456/vllm-ml5-fitq) | FITQ prefill whose products store their rotated output themselves. |
| [Morrowmake/Qwen4-35B-A3B-CMP-170HX-TensorFold](https://github.com/Morrowmake/Qwen4-35B-A3B-CMP-170HX-TensorFold) | Prefill experts that decode a weight once for all its rows; one of Morrowmake's FITQ recipes for [Qwen4](https://github.com/Morrowmake/Qwen4-35B-A3B-RTX-3090-TensorFold), [Qwen3.8](https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold) and [Inkling](https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold). |
| [CaseyMountains/glm53-fitq-vllm-mesh](https://github.com/CaseyMountains/glm53-fitq-vllm-mesh) | GLM-5.3 in FITQ over SM80 and SM120 cards together. |
| [kaka86mm/glm53-tp4-nvlink-170hx](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) | The attention core in one launch, INT8 products of a prompt chunk. |
| [darkmaniac7/llm-asm-ga100](https://github.com/darkmaniac7/llm-asm-ga100) | Kernels in hand-written SM80 machine code; also [vllm-ga100-turbo](https://github.com/darkmaniac7/vllm-ga100-turbo) and a [Kimi K3.1 recipe](https://github.com/darkmaniac7/kimi-k31-cmp170hx-recipe). |
| [g4bwy/qwen3.8-flash-next-cmp-170hx](https://github.com/g4bwy/qwen3.8-flash-next-cmp-170hx) | INT8 weights and activations for wide prefill products. |
| [inordic/cmp170hx-vllm-qwen4-35b-a3b](https://github.com/inordic/cmp170hx-vllm-qwen4-35b-a3b) | The first rows of a prompt on one run of keys. |
| [adrienbrault/qwen3.8-flash-next-2x-cmp170hx](https://github.com/adrienbrault/qwen3.8-flash-next-2x-cmp170hx) | Two-card serving with its measuring tools. |
| [INTERPRETIC/inkling-2-mini-ampere](https://github.com/INTERPRETIC/inkling-2-mini-ampere) | An image encoder and speculative decoding on Ampere. |
| [HalfVulpes/GLM-5.3-Kernels](https://github.com/HalfVulpes/GLM-5.3-Kernels) | Shape-specific SM80 kernels for GLM-5.3 Flash. |
| [kacper-daftcode/vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet) | MoE serving on vLLM. |
| [eagle-hq/EAGLE-4](https://github.com/eagle-hq/EAGLE-4) | Speculative decoding, with [DFlash](https://github.com/z-lab/dflash) as a second drafter design. |

Also read: [acce1erated/qwen4-35b-a3b-stack-c-cmp170hx](https://github.com/acce1erated/qwen4-35b-a3b-stack-c-cmp170hx), [adrienbrault/vllm](https://github.com/adrienbrault/vllm), [allover326/vllm-dsa-mtp-sm80](https://github.com/allover326/vllm-dsa-mtp-sm80), [cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks), [cglab-public/warpgrid](https://github.com/cglab-public/warpgrid), [Cheblan/faf](https://github.com/Cheblan/faf), [ChinaBoy0618/qwen4-sm80-patches](https://github.com/ChinaBoy0618/qwen4-sm80-patches), [cibernox/glm53-flash-cmp170hx-recipe](https://github.com/cibernox/glm53-flash-cmp170hx-recipe), [fjlmcm/glimmer-apex](https://github.com/fjlmcm/glimmer-apex), [iIIusi0n/qwen3.8-flash-next-cmp170hx](https://github.com/iIIusi0n/qwen3.8-flash-next-cmp170hx), [kaka86mm/gufo-mimo26](https://github.com/kaka86mm/gufo-mimo26), [kaka86mm/vllm-mimo-170hx](https://github.com/kaka86mm/vllm-mimo-170hx), [kindlingai/gr8](https://github.com/kindlingai/gr8), [Kith-Precision-Services/annul](https://github.com/Kith-Precision-Services/annul), [KyaniteLabs/SandRunes](https://github.com/KyaniteLabs/SandRunes), [LimeChain/vllm](https://github.com/LimeChain/vllm), [mahxds/Optimized_vllm_nemochonk_sm80](https://github.com/mahxds/Optimized_vllm_nemochonk_sm80), [MiaAI-Lab/NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine), [Morrowmake/tensorfold-fitq-images](https://github.com/Morrowmake/tensorfold-fitq-images), [mw00/project-maya](https://github.com/mw00/project-maya), [nguyenthimy2022kg-alt/Qwen-Flash-SM80-170HX](https://github.com/nguyenthimy2022kg-alt/Qwen-Flash-SM80-170HX), [PixelML/luce-megakernel](https://github.com/PixelML/luce-megakernel), [radixark/miles](https://github.com/radixark/miles), [sybil-solutions/exl3xpu](https://github.com/sybil-solutions/exl3xpu), [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen), [wanghar/qwen4-fp8-170hx](https://github.com/wanghar/qwen4-fp8-170hx) and [wtdcode/vllm-backport](https://github.com/wtdcode/vllm-backport).

#### Libraries and frameworks

| Project | What Anemone read it for |
| --- | --- |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | The serving engine most recipes above build on, and a baseline of the comparison tables. |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | DeepSeek serving and overlapped scheduling. |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | Native inference and GGUF. |
| [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) | Attention kernels; with [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [DeepEP](https://github.com/deepseek-ai/DeepEP), [DeepSelect](https://github.com/deepseek-ai/DeepSelect), [DeepInfer](https://github.com/deepseek-ai/DeepInfer) and the [DeepSeek recipe](https://github.com/deepseek-ai/deepseek-recipe). |
| [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) | Attention, sampling and expert kernels. |
| [kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) | Experts on the CPU and mixed CPU and GPU serving. |
| [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) | Tensor-core products of four-bit weights. |
| [NervanaSystems/maxas](https://github.com/NervanaSystems/maxas) | The Maxwell assembler and its notes on control codes. |
| [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Triton attention kernels. |

Also read: [dphnAI/sonar](https://github.com/dphnAI/sonar), [sgl-project/sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega), [vllm-project/flash-attention](https://github.com/vllm-project/flash-attention), [vllm-project/FlashKDA](https://github.com/vllm-project/FlashKDA), [vllm-project/MSA](https://github.com/vllm-project/MSA) and [vllm-project/tml-fa4](https://github.com/vllm-project/tml-fa4).

#### CMP 170HX hardware, drivers and GPU tools

| Project | What Anemone read it for |
| --- | --- |
| [amoghmunikote/cmpunlocker](https://github.com/amoghmunikote/cmpunlocker) | The CMP 170HX unlock, its documentation and its community. |
| [PixelML/club-170hx](https://github.com/PixelML/club-170hx) | Shared experiments and practical findings on the CMP 170HX. |
| [cachenetics/170tune](https://github.com/cachenetics/170tune) | Tuning of the CMP 170HX. |
| [liumorrisclaw/cmp170hx-gen2-window-fix](https://github.com/liumorrisclaw/cmp170hx-gen2-window-fix) | PCIe Gen2 links and the BAR window. |
| [satspace-cpu/cmp170hx-linux-p2p](https://github.com/satspace-cpu/cmp170hx-linux-p2p) | A Linux guide from the unlock to PCIe x16 and peer-to-peer copies. |
| [NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules) | The open driver, and the peer-to-peer patches of [tinygrad](https://github.com/tinygrad/open-gpu-kernel-modules), [aikitoria](https://github.com/aikitoria/open-gpu-kernel-modules), [QuixiAI](https://github.com/QuixiAI/open-gpu-kernel-modules) and [EKI-INDRADI](https://github.com/EKI-INDRADI/open-gpu-kernel-module-ai-patch). |
| [NVlabs/NVBit](https://github.com/NVlabs/NVBit) | Instruction traces of a kernel. |
| [cloudcores/CuAssembler](https://github.com/cloudcores/CuAssembler) | SASS assembling; with [turingas](https://github.com/daadaada/turingas), [envytools](https://github.com/envytools/envytools), [DocumentSASS](https://github.com/0xD0GF00D/DocumentSASS) and [nvsass-disassembler](https://github.com/reoLantern/nvsass-disassembler). |
| [SemiAnalysisAI/InferenceX](https://github.com/SemiAnalysisAI/InferenceX) | Methods for inference benchmarks. |

Also read: [admunch888/cmpunlocker](https://github.com/admunch888/cmpunlocker), [aiultrayang/cmp170hx-vbios-flash](https://github.com/aiultrayang/cmp170hx-vbios-flash), [asm64-hooligan/cmpunlocker](https://github.com/asm64-hooligan/cmpunlocker), [bayley/cmpunlocker](https://github.com/bayley/cmpunlocker), [cibernox/170tune](https://github.com/cibernox/170tune), [cibernox/cmpunlocker](https://github.com/cibernox/cmpunlocker), [lesj0610/cmpunlocker](https://github.com/lesj0610/cmpunlocker), [luannanxian/cmpunlocker-170hx](https://github.com/luannanxian/cmpunlocker-170hx), [Morrowmake/cmpunlocker](https://github.com/Morrowmake/cmpunlocker), [PixelML/cmpunlocker](https://github.com/PixelML/cmpunlocker) and [rjohny55/cmp170hx-unlocker](https://github.com/rjohny55/cmp170hx-unlocker).

#### Coding agents and chat clients

Anemone's session handling was written against the requests these clients send.

Read: [aaif-goose/goose](https://github.com/aaif-goose/goose), [Aider-AI/aider](https://github.com/Aider-AI/aider), [anomalyco/opencode](https://github.com/anomalyco/opencode), [cline/cline](https://github.com/cline/cline), [continuedev/continue](https://github.com/continuedev/continue), [earendil-works/pi](https://github.com/earendil-works/pi), [Kilo-Org/kilocode](https://github.com/Kilo-Org/kilocode), [LibreChat-AI/LibreChat](https://github.com/LibreChat-AI/LibreChat), [open-webui/open-webui](https://github.com/open-webui/open-webui), [openai/codex](https://github.com/openai/codex), [OpenHands/OpenHands](https://github.com/OpenHands/OpenHands), [OpenHands/software-agent-sdk](https://github.com/OpenHands/software-agent-sdk), [RooCodeInc/Roo-Code](https://github.com/RooCodeInc/Roo-Code) and [zed-industries/zed](https://github.com/zed-industries/zed).

### Quantized models on Hugging Face

The authors whose models Anemone serves, was measured against or read for their format.

| Author | Format and use | Models |
| --- | --- | --- |
| [Morrowmake](https://huggingface.co/Morrowmake) | FITQ and FITQ 2.0. The 2.60 bpw DeepSeek map is served by PP5_FITQ2 and TP4_FITQ2. | [DeepSeek-V4.1-Flash-1214 FITQ 2.0 2.60 bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw), [Qwen4-35B-A3B FITQ 2.0 1.75](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw), [2.75](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw), [3.75](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-3.75bpw), [Qwen4-35B-A3B FITQ 3.20](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake), [5.00](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake), [its DFlash-2 drafter 6.00](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake), [8.00](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake), [Qwen3.8-Flash-Next FITQ 3.90](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake), [its drafter 6.00](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake), [Inkling-2-Mini FITQ 2.89](https://huggingface.co/Morrowmake/Inkling-2-Mini-FITQ-2.89bpw-Morrowmake), [4.70](https://huggingface.co/Morrowmake/Inkling-2-Mini-FITQ-4.70bpw-Morrowmake), [its drafter 6.00](https://huggingface.co/Morrowmake/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake) |
| [AdrienBrault](https://huggingface.co/AdrienBrault) | FITQ and FITQ 2.0. The 3.25 bpw map is served by PP5_FITQ2 and TP4_FITQ2. | [DeepSeek-V4.1-Flash-1214 FITQ 2.0 3.25 bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw), [FITQ 3.0 bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) |
| [LibertAIDAI](https://huggingface.co/LibertAIDAI) | EXL3. The 2.9 bpw sets are the expert maps of the EXL3 recipes and the quality reference of our own. | [DeepSeek-V4.1-Flash-1214 2.9 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw), [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw), [DeepSeek-V4.1-Flash-1017 2.9 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw), [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw) |
| [veau (earlier Mbelli1)](https://huggingface.co/veau) | A4NX, FITQ and FITQ 2.0. The A4NX map is served by the A4NX recipes, the 1017 FITQ map was a quality reference of our encoder. | [DeepSeek-V4.1-Flash-1017 A4NX 3.0 bpw](https://huggingface.co/veau/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB), [FITQ 3.0 bpw](https://huggingface.co/veau/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw), [FITQ 3.0 bpw for 3x 80 GB](https://huggingface.co/veau/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB), [DeepSeek-V4.1-Flash-1214 FITQ 2.0 3.29 bpw](https://huggingface.co/veau/DeepSeek-V4.1-Flash-1214-FITQ2-3.29bpw), [GLM-5.4 FITQ 2.0 2.82 bpw](https://huggingface.co/veau/GLM-5.4-FITQ2-2.82bpw) |
| [codebrandes](https://huggingface.co/codebrandes) | A4NX. The 2.2 bpw map is served by TP4_A4NX. | [DeepSeek-V4.1-Flash-1017 2.2 bpw](https://huggingface.co/codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw), [GLM-5.3-Flash 2.6 bpw](https://huggingface.co/codebrandes/GLM-5.3-Flash-A4NX-2.6bpw) |
| [Turboderp](https://huggingface.co/turboderp) | The reference EXL3 sets of the format's author. | [Qwen3.8-Flash-Next](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3), [GLM-5.3-Flash](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3), [Qwen3.8-27B](https://huggingface.co/turboderp/Qwen3.8-27B-exl3), [Inkling-2-Mini](https://huggingface.co/turboderp/Inkling-2-Mini-exl3) |
| [karwin7664](https://huggingface.co/karwin7664) | FITQ maps cut for four cards, FITQ Engram tables. | [DeepSeek-V4.1-Flash-1214 2.0](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4), [2.5](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4), [3.0](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4), [3.25](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4), [3.5 bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4), [Engram tables 4.0 bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw) |
| [NamdaeLAB](https://huggingface.co/NamdaeLAB) | FITQ beside original layers on three cards. | [DeepSeek-V4.1-Flash-1214 hybrid 3.0 bpw](https://huggingface.co/NamdaeLAB/DeepSeek-V4.1-Flash-1214-FITQ-hybrid-3.0bpw) |
| [mountains11](https://huggingface.co/mountains11) | FITQ. | [DeepSeek-V4.1-Flash-1017 3.05 bpw](https://huggingface.co/mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw), [GLM-5.3 3 bpw](https://huggingface.co/mountains11/GLM-5.3-FITQ-3bpw) |
| [Mia-AiLab](https://huggingface.co/Mia-AiLab) | EXL3 and FITQ 2.0. | [DeepSeek-V4.1-Flash-1214 EXL3 2.9 bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw), [EXL3 for two RTX PRO 6000](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000), [NemoChonk-Flash FITQ 2.0 3.5 bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw) |
| [jayleaton](https://huggingface.co/jayleaton) | EXL3. | [DeepSeek-V4.1-Flash 2.8 bpw](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-EXL3-2.8bpw), [1017 2.8 bpw](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw), [1214 2.25 bpw](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw) |
| [PixelML](https://huggingface.co/PixelML) | EXL3. | [DeepSeek-V4.1-Flash-1017 3 bpw](https://huggingface.co/PixelML/DeepSeek-V4.1-Flash-1017-EXL3-3bpw), [1214 3 bpw](https://huggingface.co/PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw) |
| [kindlingai](https://huggingface.co/kindlingai) | EXLR8. | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8), [GLM-5.3](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4), [GLM-5.3-Flash](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) |
| [0xSero](https://huggingface.co/0xSero) | EXL3, and the 0731 checkpoint for DGX Spark. | [DeepSeek-V4.1-Flash-1017 2.7 bpw](https://huggingface.co/0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw), [DeepSeek-V4-Flash-0731](https://huggingface.co/0xSero/deepseek-v4-flash-0731-spark) |
| [fraserprice](https://huggingface.co/fraserprice) | BRRR. | [DeepSeek-V4.1-Flash-1017](https://huggingface.co/fraserprice/DeepSeek-4.1-Flash-1017-BRRR) |
| [pfeifferj](https://huggingface.co/pfeifferj) | GSQ and RCO in GGUF. | [DeepSeek-V4.1-Flash](https://huggingface.co/pfeifferj/DeepSeek-V4.1-Flash-GSQ-RCO-GGUF) |
| [wrldsuksgo2mars](https://huggingface.co/wrldsuksgo2mars) | FITQ 2.0. | [Hy4.1-flash 4 bpw](https://huggingface.co/wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw), [K4](https://huggingface.co/wrldsuksgo2mars/Hy4.1-flash-FITQ2-K4), [Hy4-flash 4 bpw](https://huggingface.co/wrldsuksgo2mars/Hy4-flash-FITQ2-4bpw), [GLM-5.4 K3](https://huggingface.co/wrldsuksgo2mars/GLM-5.4-FITQ2-K3), [K4](https://huggingface.co/wrldsuksgo2mars/GLM-5.4-FITQ2-K4), [GLM-5.3-Flash 4 bpw](https://huggingface.co/wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto), [its second calibration](https://huggingface.co/wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-cal-v5), [Qwen4-35B-A3B K3](https://huggingface.co/wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5), [Muse-Glimmer-1.5-30B K6](https://huggingface.co/wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6), [NemoChonk-Flash 2.75 bpw](https://huggingface.co/wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw), [Ling-3.3-flash 2 bpw](https://huggingface.co/wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw), [4 bpw](https://huggingface.co/wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw) |
| [BobClawblaw](https://huggingface.co/BobClawblaw) | FITQ 2.0. | [Qwen4-35B-A3B 4 bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-FITQ2-4bpw), [3 bpw mixed](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-FITQ2-3bpw-mixed), [3 bpw iOS](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-FITQ2-3bpw-iOS), [Ling-3.3-flash 2.5 bpw](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw) |
| [felix86lee](https://huggingface.co/felix86lee) | FITQ 2.0. | [Muse-Glimmer-1.5-30B 3.8 bpw](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw) |
| [CreeJee](https://huggingface.co/CreeJee) | FITQ 2.0. | [Muse-Glimmer-1.5-30B Unified](https://huggingface.co/CreeJee/Muse-Glimmer-1.5-30B-Unified-FITQ2) |
| [pora1245](https://huggingface.co/pora1245) | FITQ and FITQ 2.0. | [Muse-Glimmer-1.5-30B FITQ](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning), [FITQ 2.0](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-2.0-t2-Lightning) |
| [cglab-org](https://huggingface.co/cglab-org) | FITQ 2.0. | [Hy4.1-flash 3.05 bpw](https://huggingface.co/cglab-org/Hy4.1-flash-FITQ2-3.05bpw) |
| [aktor-lab](https://huggingface.co/aktor-lab) | FITQ. | [Qwen4-35B-A3B 3.00](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw), [3.50](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw), [4.00](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw), [5.00](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw), [6.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw) |
| [abliter8-ai](https://huggingface.co/abliter8-ai) | FITQ 2.0. | [Nemochonk-Nano 1.9 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw), [3.15 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw), [Gemma-4-12B 2.5](https://huggingface.co/abliter8-ai/Gemma-4-12B-it-FITQ2-2.5bpw), [3.5](https://huggingface.co/abliter8-ai/Gemma-4-12B-it-FITQ2-3.5bpw), [4.5 bpw](https://huggingface.co/abliter8-ai/Gemma-4-12B-it-FITQ2-4.5bpw) |
| [DeepSeek](https://huggingface.co/deepseek-ai) | The original weights all of the DeepSeek maps above come from. | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) |

## License and attribution

Licensed under [AGPL-3.0-or-later](LICENSE.md), including its existing section 7(b)
author-attribution term. Preserve Fabiano Anemone <fabiano.anemone@gmail.com> in
LICENSE, README and the program's version/startup notice. Source headers and
`REUSE.toml` describe file licensing. Modified network-serving versions must
provide their corresponding source as required by the existing license.
