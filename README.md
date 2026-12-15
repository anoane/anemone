# Anemone v0.0.14-beta

SPDX-License-Identifier: AGPL-3.0-or-later

Anemone is a native C11/CUDA inference engine for DeepSeek-V4.1-Flash: checkpoint 1214 (since v0.0.14-beta, on PP5 and
TP4_FITQ) and checkpoint 1017. The measurements on this page are checkpoint 1017's unless they name 1214: 1214's PP5
speeds are [below](#pp5-on-checkpoint-1214-v0014-beta); its quality scores and TP4_FITQ speeds are PENDING. TP4_PRO,
TP4_EXL3, TP4_A4NX and PP5_A4NX are unqualified on 1214: TP4_PRO would load the 1214 pack (PP5's two files) but has no
1214 gate or measurement, and no EXL3 or A4NX map of 1214 exists.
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
  of DeepSeek-V4.1-Flash-1017 with TP4_EXL3's engine: 5 sessions of 1M (v0.0.12-beta 4) where the 2.9 bpw map fits one,
  on BATCH with its fallback knobs (on v0.0.10-beta's pre-fix executable four 1M prompts prefilled together at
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
  GPU output identity is checked at each release check: v0.0.13-beta's [release check](RELEASE_NOTES.md#release-check)
  on PP5, TP4_PRO, TP4_EXL3, TP4_A4NX, PP5_A4NX and TP4_FITQ (checkpoint 1017); v0.0.14-beta's on PP5 on checkpoint
  1214 (T=0 and seeded T=1 texts 8 of 8, the golden identity PENDING).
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
| A4NX, `--placement=tp4_a4nx` (2.2 bpw map, opt-in, lossy) | 5 (on BATCH with its fallback knobs, chosen at startup) |
| A4NX, `--placement=tp4_a4nx`, 3.0 bpw hybrid map (opt-in, lossy) | 1 (only with `--wide_rows=1024`) |
| A4NX hybrid map, `--placement=pp5_a4nx` (opt-in, lossy) | 11 (22 with the `32-39` map, 6 with `29-39`) |
| FITQ, `--placement=tp4_fitq`, the published model or the v3 map (R&D, opt-in, lossy) | 1 (the fit ladder's `--wide_rows=512`) |
| EXL3, TP4, 2.68 bpw map (opt-in, no quality claim yet) | 2 (memory fit of 16 Nov; 2 x 1M is unmeasured: see the Limits) |
| Original exact | 1 session of 512 tokens (bounded recipe) |

Measured with the startup fit of a plain default serve of each placement on the reference machine, with no other engine
on the cards: the placement, the tables, the pack or map and its verified copies, and no other option. PP5 was measured
on 17 Nov 2026 (v0.0.4-alpha) and again on 2 Dec 2026 (v0.0.10-beta, 6; 12 with `--exactness=fast`), TP4_PRO and EXL3 on
30 Nov 2026 (v0.0.9-beta), TP4_A4NX on 14 Dec 2026 (v0.0.13-beta; 4 from v0.0.10-beta to v0.0.12-beta), the 2.68 bpw map
on 16 Nov 2026 (v0.0.3-alpha), and on R&D builds of v0.0.11-beta's development line on 5-6 Dec 2026 the 3.0 bpw map and
PP5_A4NX (the 2.2 bpw checkpoint's maps, [USAGE.md](docs/USAGE.md)); TP4_FITQ on the v3 map and the published model on
14 Dec 2026 (v0.0.13-beta): at 1M the default 2,048 wide rows leave ranks 1 and 3 short by 2,178 MiB (their expert
blocks are the intermediate split's larger shares), so the fit ladder runs the serve again at `--wide_rows=512` and
prints the rung (v0.0.12-beta refused the start, naming the context it does not shrink). TP4_PRO's memory holds 2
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
| A4NX routed experts, 3.0 bpw delta pack (TP4_A4NX and PP5_A4NX, opt-in) | [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB) | [c58b32dc33](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB/tree/c58b32dc33dbc7051b3cfd2080f8cc7802c46603) |
| FITQ routed experts, 3.0 bpw hybrid (TP4_FITQ, R&D, opt-in, lossy) | [anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw) | [265a894edc](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw/tree/265a894edc6180a2abcf71cfc97b3a8435775551) |
| Original weights of checkpoint 1214 (PP5, and the native pack a 1214 FITQ map is encoded from) | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | [8108c1f477](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) |
| Checkpoint 1214's PP5 pack, ready to serve (PP5; Anemone's own, each file's SHA-256 in its `SHA256SUMS`) | [anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5) | [main](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5/tree/main) |
| FITQ routed experts of checkpoint 1214, 3.0 bpw hybrid (TP4_FITQ, R&D, opt-in, lossy; Anemone's own) | [anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw) | [main](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw/tree/main) |
| FITQ routed experts of checkpoint 1214, 3.0 bpw, all 40 MoE layers (TP4_FITQ, R&D; Anemone's own) | anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw (coming) | - |
| Original weights and shared tensors | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | [1bae0e1088](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) |

EXL3, A4NX and FITQ still require the original pack for shared tensors, vision, DSpark and Engram (the EXL3, A4NX maps
and the first FITQ map above are checkpoint 1017's; the anoane 1214 FITQ maps are encoded from the 1214 pack). The FITQ
model's card gives its map commands (`make_hybrid.py`, then `make_virtual_pack.py --original-layers 9,24-26,28,29`).

[MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md) gives the public Hugging Face repositories,
exact revisions, source manifests and tokenizer/pack/EXL3-map commands.
[INSTALL.md](INSTALL.md) explains installation, authentication and HTTP use.

Choose a complete launch command from [SERVER_PROFILES.md](docs/models/deepseek_v41_flash/SERVER_PROFILES.md):

| Profile | Scope |
| --- | --- |
| EXL3 balanced | Four-CMP TP4; separate quantized weight family. The default mixed-output identity gate has a recorded failure. |
| TP4_A4NX balanced | Four-CMP TP4 over the 2.2 bpw A4NX map, opt-in and lossy (93.89 % top-1 agreement on the golden corpus); 5 sessions of 1M on BATCH with its fallback knobs. |
| Original balanced | Original weights over PP5 with native PRO arithmetic. |
| Original exact | Bounded original PP THIN serial M1: one session, 512 total tokens. |
| 1214 balanced, PP5 and TP4_FITQ | Checkpoint 1214 (new in v0.0.14-beta) from its own data folder (`--model_dir`) on each split's all-balanced row; PP5's speeds [below](#pp5-on-checkpoint-1214-v0014-beta), TP4_FITQ's and the 1214 quality PENDING. |

The profile guide explains the 169 serve option spellings of the 6 November parser
and `--metrics`, marking the rows with current values, with resolved defaults,
request controls and unsupported combinations; later options are in the user manual
and [the knob catalogue](tools/cli/KNOBS.md). The [user manual](docs/USAGE.md)
covers the HTTP API, other commands and a [Pi configuration template](docs/USAGE.md#67-pi-configuration)
with private user/key-list generation. Its placeholders contain no real endpoint
or API key.

## Measured performance and limits

### Quality on checkpoint 1214 (v0.0.14-beta): PENDING

The scores follow the release; until then each 1214 model card holds its own status:
[anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5),
[anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw)
and anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw (coming). Against the 1214 release54 golden (54 cases, full F32
logits from the exact PP5 route on the 1214 pack; the reference sets and the 435-case and dev-set rows are in
[GOLDEN_METRICS.md](docs/models/deepseek_v41_flash/results/GOLDEN_METRICS.md#checkpoint-1214-v0014-beta-pending)):

| Route | KL mean | KL p99 | NLL | ΔNLL | Perplexity | Top-1 | Top-5 | Confident flips (p ≥ 0.90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PP5 exact (control) | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| PP5 balanced (the default) | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| TP4_FITQ (the 1214 FITQ map) | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

### PP5 on checkpoint 1214 (v0.0.14-beta)

Measured on the reference machine through the same client, prompts and settings as the tables below (T=0, thinking off),
PP5 at 6 sessions of 1M on checkpoint 1214, with v0.0.13-beta's release executable (54a8abaf) in brackets on the same
command in the same lease: MIA's structured, code and prose answers at one stream (the median of five runs) and four
(three runs) on the release executable (764ccbe3, 15 December 2026); the 1M rows (one run each: they vary by up to about
20 % between runs) and Fraser at 512K on the executable `ec753bc6` (15 December 2026), whose code is the release's (it
differs from the release executable only in its GNU build ID and the two version digits, 22 bytes). T=0 and seeded T=1
texts equal v0.0.13-beta's, 8 of 8 each. The full tables and their method are in
[RELEASE_NOTES.md](RELEASE_NOTES.md#measured-on-checkpoint-1214).

| Original PP5 on 1214, 6 sessions of 1M (the default) | v0.0.14-beta (v0.0.13-beta) |
| --- | ---: |
| One stream, structured / code / prose (tok/s) | 250.3 / 183.3 / 121.1 (250.5 / 183.6 / 121.2) |
| Four streams, all: structured / code / prose (tok/s) | 823.5 / 467.1 / 391.2 (822.8 / 467.6 / 394.2) |
| 1M fill (1,046,528 tokens): first token (s) | 284.0 (283.9) |
| Decode after the 1M fill (tok/s) | 89.7 (89.8) |
| Four 1M prompts at once: prefill together; decode in all (tok/s) | 3,681; 131.9 (not run) |
| Fraser at 512K, 10 random nonces: decode, median (tok/s) | 170.5 (175.8) |

On checkpoint 1017 one stream decodes 247.9 / 190.6 / 129.6 tok/s (v0.0.12-beta, below). 1214 runs at 1017's step
rate; its code and prose run slower because 1214 accepts fewer drafts a step (prose 1.80 against 2.04): the DSpark
head and its draft policy were tuned on 1017. TP4_FITQ's 1214 speeds are PENDING.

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

| TP4_FITQ, 1 session of 1M | Anemone, the published model | Anemone, v3 | vLLM 0.35.0, v3 weights, 1M (12-13 Dec 2026) |
| --- | ---: | ---: | ---: |
| One stream, structured / code / prose (tok/s) | 384.5 / 296.3 / 196.0 (383.2 / 297.0 / 196.1) | 385.0 / 296.1 / 204.3 (384.1 / 296.4 / 204.0) | 364.4 / 279.6 / 179.2 |
| One stream, first token, structured / code / prose (ms) | 12 / 15 / 15 (12 / 15 / 14) | 12 / 15 / 15 (12 / 15 / 15) | 128 / 108 / 111 |
| Four streams, all: structured / code / prose (tok/s) | 380.5 / 275.8 / 194.9 (379.5 / 275.1 / 194.5) | 381.1 / 275.7 / 203.1 (380.3 / 275.5 / 202.7) | 671.9 / 300.8 / 357.5 |
| Eight streams, all: structured / code / prose (tok/s) | 380.1 / 276.2 / 194.9 (379.4 / 276.9 / 194.7) | 380.4 / 275.5 / 203.0 (379.7 / 275.6 / 202.6) | 678.3 / 347.8 / 336.3 |
| 50K cold prefill (tok/s) | 2,863 (3,359) | 2,870 (3,360) | 4,276 |
| 1M fill (1,046,556 tokens): first token (s) | 367.5 (151.3 at 522,240 tokens) | 366.6 (151.2 at 522,240 tokens) | 696.9 |
| Decode after the fill (tok/s) | 114.2 (120.4 at 522,240 tokens) | 105.5 (131.4 at 522,240 tokens) | 50.1 |
| A generator alone (tok/s) | 131.4 (130.9) | 130.9 (130.7) | 122.3 |
| A generator during a 50K read (tok/s) | - (one session: the reader waits) | - (one session: the reader waits) | 14.8 |

The one-, four- and eight-stream rows equal v0.0.12-beta's within 0.5 %. The 1M fill now serves, where v0.0.12-beta's
own fit held 522,240 tokens of prompt. The 50K cold prefill is slower, 2,863 against 3,359 tok/s on the published
model: the 1M fit leaves room for 512 wide rows, where v0.0.12-beta's 512K fit used 1,024; keeping 1,024 rows at 1M is
a v0.0.15 item.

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
([RELEASE_NOTES.md](RELEASE_NOTES.md#limits)); decode fairness is a v0.0.15 item. vLLM:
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
