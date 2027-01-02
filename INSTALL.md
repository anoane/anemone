<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Install and serve Anemone v0.0.28.1-beta

The owner recommends running `anemone autotune` once before serving, and again
after hardware changes. Engine-native preparation copies replicas, tunes load
and Engram I/O separately and saves a profile that later starts automatically
reload. See [storage preparation](docs/user/STORAGE_PROFILE.md) for real token-ID inputs, bounded/resumable
leases and required native qualification before activating a candidate. Startup
never runs this work implicitly.

After copying the model onto the host, run `anemone replicas list` to see which local drives can
help with reads. Preview one extra copy with `anemone replicas create /srv/model.anemone --copies=1 --plan=1`.
Use `--parts=engrams` when only the host tables need a second drive. See
[Copies of a model](docs/user/STORAGE_PROFILE.md#copies-of-a-model) for space, verification and removal.

Build first using [BUILD.md](BUILD.md). **Every shell command, service command
and configuration example on this page is not run in the snapshot test.**
That test compiles and runs host tests only; it does not load model weights,
start a model-serving endpoint, install a service or run the HTTP examples below.
In the v0.0.2-alpha snapshot test, host tests exercised synthetic HTTP fixtures
inside an isolated network namespace; the v0.0.24-beta reference build runs the
[BUILD.md](BUILD.md) commands directly on the host, where they use loopback.
The listed serving recipes were checked through the real axis resolver/parser;
that check does not start a model, allocate its memory or install a service.

The [benchmark results](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md) distinguish
balanced launch recipes from original exact. Exact remains one session with
capacity 512. Original balanced uses native PRO arithmetic, so its outputs
depend on assigned layers. The serve-only prompt-chunk identity result is
separate from the measured solo golden baseline and has no independent golden
quality score. The [snapshot record](docs/VALIDATION.md) identifies current packaging
and the versioned build/source identities; previous measurements retain their dates.
The v0.0.28.1-beta executable tested on the cards has the SHA256 in [VALIDATION.md](docs/VALIDATION.md).
The v0.0.24-beta release executable is built from source
`fe8e9206f5d3b58bda692c53bb77fd1d52c7cb9c`; [BUILD.md](BUILD.md) records its expected
SHA256. The v0.0.23-beta executable (source `9a10547`), the v0.0.22-beta executable (source `984c505`), the v0.0.21-beta executable (source `88897f0`), the v0.0.20-beta executable (source `c6df07b`), the v0.0.19-beta executable (source `d8aaf4c`), the v0.0.18-beta executable (source `3654aee`), the v0.0.17-beta executable (source `e9852cb`), the v0.0.16-beta executable (source `e982ee3`), the v0.0.15-beta executable (source `9806971`), the v0.0.14-beta executable (source `a424cee`), the v0.0.13-beta executable (source `519227b`), the v0.0.12-beta executable (source `8b4d8a7`), the v0.0.11-beta executable (source `8c2ea29`), the v0.0.10-beta executable (source `f4d79d1`), the v0.0.9-beta executable (source `587896d`), the v0.0.8-alpha executable (source `e4cd84e`), the v0.0.7-alpha executable (source `440bba1`), the v0.0.6-alpha executable (source `5047a71`), the v0.0.5-alpha executable (source `d208e01`), the v0.0.4-alpha executable (source `6ecf1bb`), the v0.0.3-alpha executable (source `f57d813`), the v0.0.2-alpha `spdx_04`
executable (engine/help source `1b0731a36b7482477b96d7a28b27c93e4dd49e3f`) and the
earlier parser and benchmark receipts retain their own epochs.

## Model data

Prepare the public, revision-pinned model data on a CPU machine using
[MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md). It lists the source files, SHA256s,
Python packages, disk budget, conversion commands and verified output hashes.
The release's converters preserve the original weights and build a read-only
EXL3 map from the published LibertAI EXL3 checkpoint.

For checkpoint 1017, after downloading and checking the two pinned snapshots as documented there:

```sh
PYTHON=/path/to/model-data-venv/bin/python JOBS=2 \
  sh tools/models/deepseek_v41_flash/model_data.sh 1017 /absolute/sources/official /absolute/sources/exl3 /absolute/new-data
```

This runs the existing tokenizer and original-pack converters, verifies the
pack, creates the hybrid index, and builds `model.exl3map`. The destination must
be new. Full conversion needs about 1.24 TB for sources plus outputs; it needs
no GPU. The original pack is also required for EXL3's non-expert tensors,
Engram, vision and DSpark. Retain the map's referenced absolute paths, or
regenerate it after relocation. Use the `.exl3map` suffix: the storage loader
selects the EXL3 reader by that suffix.

Checkpoint 1214 (since v0.0.14-beta) takes its official snapshot alone and writes `tokenizer.bin` and
`original.anemone` into a new folder, which serve's `--model_dir` names: it stops after the pack's check, with no
hybrid index and no map (this script builds no EXL3 map of 1214), and needs about 1.03 TB for sources plus outputs. A
FITQ 2.0 folder of 1214 (PP4_FITQ2, PP5_FITQ2 and TP4_FITQ2) is used as downloaded, beside these two files, 181 GB for the 2.60 bpw
one without draft and n-gram shards and 219.2 GB for shards 4–55 and the manifest of the 3.25 bpw one ([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md#a-fitq-20-folder)):

```sh
PYTHON=/path/to/model-data-venv/bin/python JOBS=2 \
  sh tools/models/deepseek_v41_flash/model_data.sh 1214 /absolute/sources/official-1214 /absolute/new-data-1214
```

Example layout:

```text
/opt/anemone/
  anemone
  sources/
    official/                 # pinned official snapshot, conversion input
    exl3/                     # pinned LibertAI snapshot, retained at runtime
  data/
    tokenizer.bin             # identical bytes to front_end.tables
    original.anemone          # original FP8/FP4 pack, required by both families
    hybrid/                   # generated index and source symlinks
    model.exl3map             # small map; embeds paths, not the weight payloads
```

Pass these paths explicitly in the recipes below, or run from `data/`.
Four expert parts are the reference EXL3 partition; eight is a distinct
arithmetic/order option. Original weights and EXL3 are different weight
families. Engram needs about 188.8 GiB of host RAM before other runtime
allocations. Replica files are optional validated copies.

## Card placement

**The engine numbers the cards by their PCI address** (domain, bus, device), whatever `CUDA_DEVICE_ORDER` says. The
CUDA driver's own default numbers the fastest card first, so before this the RTX PRO 6000 could become backend card 0,
the PP5 card order (0,1,3,4,2, the PRO last) then named other cards, and the startup fit refused with `session slots:
max: not even one session of 1048576 tokens fits the cards`, which did not name the cause; v0.0.3-alpha needed
`CUDA_DEVICE_ORDER=PCI_BUS_ID` for that reason. The engine renumbers the visible cards by PCI address and ignores the
order of a `CUDA_VISIBLE_DEVICES` list too; when that changes the driver's order, startup says so in one line (`cards:
numbered by PCI address, not in the driver's order: ...`). `--card_order` orders the cards. The commands below still
set `CUDA_DEVICE_ORDER=PCI_BUS_ID`: which cards a `CUDA_VISIBLE_DEVICES` list of ordinals selects is read by the
driver in its own numbering (fastest first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`), so give such a list with that
setting, or name the cards by UUID.

Verify the engine's reported backend
ordinals on the target machine. The measured machine has CMPs at 0,1,3,4 and
the RTX PRO 6000 at 2. NVML indices or a visibility list need not match backend
ordering on a different machine. The v0.0.24-beta tests use four CMP 170HX 64 GB cards
(74 SM cores, 150 W each) and, where indicated, one RTX PRO 6000 Blackwell Workstation
Edition 96 GB (188 SM cores, limited to 400 W).

| Placement | Weight family | Cards / order |
| --- | --- | --- |
| TP4_EXL3 | prepared EXL3 K3/K2 (2.9-bpw checkpoint) | four class-80 CMPs, automatically selected when order omitted |
| TP4_PRO | original FP8/FP4 | CMP TP4 plus native PRO; measured order 0,1,3,4,2 |
| PP5 | original FP8/FP4 | measured order 0,1,3,4,2; PRO last |
| PP5_FITQ2 | original FP8/FP4 with routed experts from a FITQ 2.0 folder (32 or 40 layers by default, depending on the map) | PP5's order: 0,1,3,4,2; PRO last |
| PP4_FITQ2 | original FP8/FP4, the routed experts from a FITQ 2.0 folder | four class-80 CMPs in a pipeline, automatically selected when order omitted |
| TP4_FITQ2 | original FP8/FP4, the routed experts from a FITQ 2.0 folder | four class-80 CMPs, automatically selected when order omitted. Optional `--tp_sum_card=2` uses the PRO to add up prompt results |

`TP4_A4NX`, `PP5_A4NX` and `TP4_FITQ` still exist in this release and will be removed. See [HISTORY.md](docs/HISTORY.md).

For the explicit 1017 PP5 layout in the server profile guide, logical cards 0–4 own layers 0–7, 8–14,
15–21, 22–28, 29–39. The PRO also owns the head and DSpark. Native PRO arithmetic
depends on layer placement; it is not an official equality guarantee. Emulation
is an explicit supported-recipe decision with a significant PRO cost, not a
general drop-in TP flag. TP5 remains refused in this main snapshot.

## Serving commands

The paths are examples: put your own in their place. For checkpoint 1214, `/opt/anemone/data_1214` holds `tokenizer.bin`
and `original.anemone`, `/opt/anemone/data_1214/fitq2` is Morrowmake's 2.60 bpw folder and
`/opt/anemone/data_1214/fitq2_325` AdrienBrault's 3.25 bpw folder. Start one of the following servers, with the card numbers above.

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
CUDA_DEVICE_ORDER=PCI_BUS_ID anemone serve --placement=tp4_fitq2 --concurrency=multiple --exactness=fast --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
CUDA_DEVICE_ORDER=PCI_BUS_ID anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
CUDA_DEVICE_ORDER=PCI_BUS_ID anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
```

On PP4_FITQ2 and PP5_FITQ2 the fast preset gives `--wide_rows=2048 --prefill_fast_math=1`.
On TP4_FITQ2 it gives `--exactness=fast`. With the 3.25 map on four cards it also gives
`--concurrency=multiple --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17`.
With that map and the PRO, use `--concurrency=multiple --wide_rows=2048 --tp_sum_card=2`
and add `--exactness=fast` for fast. Fast can change answers.

See [PRESETS.md](docs/PRESETS.md) for all ten presets and the
[server profile guide](docs/models/deepseek_v41_flash/SERVER_PROFILES.md) for their options and commands.
The four original and EXL3 parser examples for checkpoint 1017 are also provided as exact
argument arrays in
[SERVER_PROFILE_COMMANDS.json](docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json), with health,
model-listing and tiny deterministic HTTP smoke requests. The release's CPU dry
runs, which open no models, GPUs or sockets, run them through the real axis
resolver/parser. All four 1017 arrays pass it and reach the front-end read: the two
original-weight arrays (`original_exact`, `original_balanced`) and, with a
prepared EXL3 map, the two EXL3 arrays (`exl3_balanced`, `exl3_guard`), which
give `--pipeline_steps=1` (BATCH requires it) and the other knobs the TP4_EXL3
base would otherwise fill, as in [the guide](docs/models/deepseek_v41_flash/SERVER_PROFILES.md#exl3-balanced).
GPU execution and qualification retain separate receipts in the matrix.

| Release recipe | Guide and limits |
| --- | --- |
| Original exact | [Bounded reference](docs/models/deepseek_v41_flash/SERVER_PROFILES.md#original-exact): original PP THIN serial M1, one session, 512 total tokens. |
| Original balanced | [Native PRO PP5](docs/models/deepseek_v41_flash/SERVER_PROFILES.md#original-balanced): explicit controls use numerics=exact, distinct from strict exactness=exact. |
| EXL3 balanced | [Four-CMP TP4 BATCH](docs/models/deepseek_v41_flash/SERVER_PROFILES.md#exl3-balanced): explicit controls, separate quantized weight family; the 6 November 2026 default mixed identity gate failed. |
| FITQ 2.0 | [Checkpoint 1214](docs/models/deepseek_v41_flash/SERVER_PROFILES.md#checkpoint-1214-with-a-fitq-20-folder-pp5_fitq2-pp4_fitq2-and-tp4_fitq2) on TP4_FITQ2, PP4_FITQ2 or PP5_FITQ2. Both maps are lossy. |

The guide explains the separate opt-in EXL3 prompt-chunk guard, capacity versus
full-context qualification, raw graph default 0 versus recipe graph 1, and T0
fixtures versus T1 operating sampling. The balanced names here do not select
the held literal four-axis all-balanced tuple. All options precede files;
serve does not take generate's messages file.

## systemd example

For checkpoint 1214 with a FITQ 2.0 folder [tools/serving/boot/](tools/serving/boot) writes and enables the unit for you, one
script a preset: see [PRESETS.md](docs/PRESETS.md#start-one-now-and-at-every-boot). The example below is for the original pack.

This unit is **not run in the snapshot test**. It assumes you installed the
binary and original pack into the layout above and chose the bounded reference
profile deliberately. Adapt capacity and the admitted recipe for actual use.
Save as anemone.service through your normal deployment workflow.

```ini
[Unit]
Description=Anemone inference service
After=network.target
StartLimitIntervalSec=1h
StartLimitBurst=5

[Service]
Type=simple
WorkingDirectory=/opt/anemone/data
Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID
ExecStart=/opt/anemone/anemone serve --placement=pp5 --exactness=exact --reasoning_effort=0 --context_tokens=512 --generated_tokens=512 --session_slots=1 --temperature=1 --top_p=1 --bind_address=127.0.0.1 --port=8321 --model_alias=anemone tokenizer.bin original.anemone
Restart=on-failure
RestartSec=5
TimeoutStopSec=15min
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```

- `TimeoutStopSec`: at a stop the server tells its open requests, waits up to 30 s for the cards and then, with
  `--session_directory`, writes every session it has not saved. systemd ends a service after 90 s by default, and a
  session not written by then loses what it ran since its last snapshot: its next turn computes that again, the whole
  conversation where there is none.
- `Restart=on-failure`: a card or driver that fails ends the server with a failure code, and systemd starts it again.
- `StartLimitIntervalSec` and `StartLimitBurst`: a card that stays broken would restart it without end. systemd counts
  5 starts in 10 s by default, less time than one start takes. With an hour the unit stops after the fifth;
  `systemctl reset-failed anemone.service` and a start bring it back.

Deployment command example, **not run in the snapshot test**:

```sh
systemctl enable --now anemone.service
```

## HTTP API and health

HTTP/1.1 and HTTP/1.0 are accepted with one request per connection. The numeric
listener defaults to 127.0.0.1:8321; `--bind_address` and `--port` change it. TLS and remote
access policy belong to the operator's deployment. The OpenAI-compatible routes
are Chat Completions and stateless plaintext Responses; unsupported fields and
stored-response chains are refused rather than silently supported.

| Method / route | Purpose |
| --- | --- |
| GET /health | unauthenticated health; 503 once the engine failed, until the server ends (below) |
| GET /v1/models | model identity and alias |
| POST /v1/chat/completions | JSON or SSE chat, tools and reasoning |
| POST /v1/responses | stateless plaintext Responses adapter |
| GET /v1/anemone/stats | live counters, subject to configured authorization |

A card, driver or step failure is final for the engine: it ends each open answer with an
error and the server then ends by itself with a failure code, within about 30 seconds, so
that a service manager restarts it (`Restart=on-failure` in the unit above). A card that hangs
keeps its memory until the process ends: its close gives up after 10 seconds and the process
ends with status 1. Where a call of the driver does not return, the process ends with status 3
after 120 seconds (`--driver_call_limit_seconds`) and names the card and the call on stderr, also
if it was told to stop meanwhile. With a step pipeline (`--pipeline_steps` above 1) the open
answers in most cases end with an error after 10 of those seconds or little more; without one, and
so on every BATCH server, they break off with the process. They do so with a step pipeline too
where a prompt is being read and the lost call keeps the card's lock. Sessions not saved are lost.
Whatever else holds the end after an engine's failure, SIGALRM ends it 120 seconds after that
failure. All of them are failures for systemd.
Only a call that hangs while a healthy stop gives the cards back has neither limit: the process
stays until a second signal or `TimeoutStopSec`.

Examples below are **not run in the snapshot test**, for the local example with
model_alias=anemone and no key file:

```sh
curl -fsS http://127.0.0.1:8321/health
curl -fsS http://127.0.0.1:8321/v1/models
curl -fsS http://127.0.0.1:8321/v1/chat/completions -H 'Content-Type: application/json' --data-binary '{"model":"anemone","messages":[{"role":"user","content":"Hello"}],"max_tokens":32,"temperature":0}'
```

Image URLs in requests are downloaded by the server (new in v0.0.12-beta) through
`/usr/bin/curl`, with names resolved by `/usr/bin/getent`; install both for remote
images, or pass `--image_download=0` to refuse image URLs (inline images need neither).

With an operator-managed key file, all routes except health require the configured
credential. Key material is absent from this archive; follow the manual's named
user/key-file format. A client environment variable does not configure server
authentication. Keep credentials out of commands and logs.

## Environment names after the identity-proven rename

| Previous name | Current name |
| --- | --- |
| ANEMONE_DIAG_DRAFT_PROBE | DIAG_DRAFT_PROBE |
| ANEMONE_DIAG_DRAFT_SKIP_FFN | DIAG_DRAFT_SKIP_FFN |
| ANEMONE_DIAG_DRAFT_STAGES | DIAG_DRAFT_STAGES |
| ANEMONE_DIAG_STATE_DIGESTS | DIAG_STATE_DIGESTS |
| ANEMONE_SOCKET_DESCRIPTOR | INFERENCE_SOCKET_FD |
| ANEMONE_TRANSPORT_CHECK_ONLY | DEVICE_TRANSPORT_CHECK |

The first four are production diagnostic interfaces, normally left unset; a
presence-tested name can be enabled even by an empty or zero value. The last
two belong to standalone measurement workers. ANEMONE_API_KEY is only a client
placeholder used by the full manual. The server does not read its key from it.
CUDA_DEVICE_ORDER and sanitizer variables belong to their external runtimes.
See [the complete environment reference](docs/USAGE.md#816-environment-variables-debugging-and-sanitizers).
