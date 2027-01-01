<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Server profiles for Anemone v0.0.24-beta

The default-off [Messages adapter](../../ANTHROPIC_MESSAGES.md) and shared HTTP
`top_k` extension are newer than the `6b9e276` option-map snapshots and functional
smokes below, which retain their original option counts and qualification scope.
The `6ecf1bb` parser contains them, but its pass over the four arrays neither
enables nor exercises them.

For checkpoint 1214 see [original PP5](#checkpoint-1214-on-pp5) and
[the FITQ 2.0 starts](#checkpoint-1214-with-a-fitq-20-folder-pp5_fitq2-pp4_fitq2-and-tp4_fitq2).
The original exact, original balanced and EXL3 balanced examples below use checkpoint 1017.
`TP4_A4NX`, `PP5_A4NX` and `TP4_FITQ` still exist in this release and will be removed. See [HISTORY.md](../../HISTORY.md).

The v0.0.24-beta parser check at source `fe8e9206f5d3b58bda692c53bb77fd1d52c7cb9c` passed all nine
recorded argument arrays with the data paths missing. See [the scope of this check](#evidence-and-limits-of-this-setup-check).
Four separate functional
smokes, at source `6b9e276fe4da6750be46c874e5fb5c0ee2a46871` and with that source's
arrays, started these three servers plus the optional guard: all 12 health, model-listing
and tiny T0 Chat requests returned HTTP 200. Every Chat request completed eight
native output tokens with finish reason `length`. This is functional model/HTTP
evidence, with no speed, quality, concurrency or full-context claim. Commit `ab815b6`
later gave the two EXL3 arrays eight explicit knobs, `--pipeline_steps=1` among them;
in that form they passed the parser at `6ecf1bb` but were not smoke-run.
The CPU parser check itself stops before model, GPU, socket and server startup.
The [comparison matrix](results/COMPARISON_MATRIX.md)
records GPU execution, identity, quality, timing and capacity separately, with
their actual source/binary epochs. A parser pass alone establishes none of those.

The recorded parser checks are also available as exact argument arrays in
[SERVER_PROFILE_COMMANDS.json](SERVER_PROFILE_COMMANDS.json), with environment,
source pin and small HTTP smoke requests. The functional-smoke binary at source
`6b9e276`, installed as `spdx_02`, has SHA256
`da39965f79adf7883f92c8941e2b92d928706dc7b3f55671b89dce23b67c413e`.
This measured epoch remains immutable when help text changes. Consult
[BUILD.md](../../../BUILD.md) and [SNAPSHOT.md](../../VALIDATION.md) for the current release build.
Binary/data path substitutions are installation choices; retain and record the
numerical controls when comparing a measurement.

## Prepare the binary and data

1. Follow [BUILD.md](../../../BUILD.md) from a fresh release export on Linux x86-64.
   The tested CUDA 13.5 V13.5.37 and GCC 14.2.0 release build needs neither Git nor Python nor
   GPU devices. Check `./build/release/anemone --version` for `v0.0.24-beta`.
2. Follow [MODEL_DATA.md](MODEL_DATA.md) for the separate CPU Python
   environment, all 112 pinned input files, SHA256 verification and every
   producer command. The official source is
   [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170);
   the EXL3 source is
   [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/tree/0be63c3337efbb2a0061d5b8bb4006fa186d433f).
   Both immutable revisions, their selected file inventories and public metadata
   were checked again anonymously; no weight download is implied by that check.
3. Download into new `sources/official` and `sources/exl3` directories, then run
   the documented `tools/models/deepseek_v41_flash/model_data.sh 1017` wrapper with a new output directory.
   It writes converted `tokenizer.bin`, `original.anemone`, `hybrid/` and
   `model.exl3map` (checkpoint 1214: `model_data.sh 1214` with its official snapshot alone writes `tokenizer.bin` and
   `original.anemone` only, into the folder `--model_dir` names). The individual tokenizer, pack conversion/verification,
   hybrid-index and map commands are in the same model-data guide. Budget at
   least 1.3 TB free. Current bounded checks reproduced the tokenizer and hybrid
   index; the original pack has the recorded deterministic slice proof, not a
   newly repeated full 517 GB conversion. The full wrapper was not rerun end to end.
4. Retain the original pack for both families: EXL3 replaces routed experts but
   still uses original non-routed tensors, vision, DSpark and Engram. The small
   map references the original pack and 40 LibertAI shards by absolute path;
   regenerate it after moving those files. Its suffix must be `.exl3map`.
   Raw upstream `tokenizer.json` is not the converted runtime tokenizer.
5. Use the actual backend card order on the target machine. The recorded machine
   has four CMP 170HX 64 GB cards (74 SM cores each, 150 W) at backend ordinals `0,1,3,4`, and the RTX PRO 6000 (96 GB, 188 SM cores, 400 W)
   at `2`. With `CUDA_DEVICE_ORDER=PCI_BUS_ID`, verify the reported ordinals;
   another machine or visibility list can differ. Runtime Engram alone needs
   about 188.8 GiB host RAM, before other serving allocations. Startup must admit
   the combined GPU/host memory plan for the chosen slots and context.

The commands run from the built repository root and assume these prepared data
paths. Replace the two trailing paths if using another stable data root. No
service installation or privileged `/opt` copy is required by this example.

```text
/opt/anemone/data/tokenizer.bin       # converted official tokenizer; 2,979,103 bytes
/opt/anemone/data/original.anemone    # original FP8/FP4 pack; 517,258,440,704 bytes
/opt/anemone/data/model.exl3map       # EXL3 map; 9,857,696 bytes, references weights
```

## Choose a recipe

| Recipe | Arithmetic and scheduling | Qualified boundaries |
| --- | --- | --- |
| Original exact | Original PP THIN serial M1; `--exactness=exact` inserts the bounded reference controls. | One session, 512 total prompt-plus-completion tokens, text only. Official F32 logit and T0 fixture scopes are recorded; stochastic source RNG identity is unqualified. |
| Original balanced | Original PP5, native PRO, THIN rows 8, DSpark and wide prefill. | Uses `--numerics=exact` but does **not** select strict `--exactness=exact`. Native PRO output depends on its assigned layers. Eight allocated slots and 65,536-token contexts do not establish every workload at those capacities. |
| EXL3 balanced | Four-CMP TP4, BF16 wire, TC-MoE/head/trunk, DSpark and BATCH menu. | A separate weight family. Its shipped-default concurrent mixed identity gate failed; mixed rates are withheld. The separate guard below has narrower positive evidence. |
| Original PP5, 1214 | The balanced row from `--model_dir` | Pipeline on the four CMP cards and the PRO. |
| TP4_FITQ2, 1214 | Four tensor-parallel CMP cards | Optional PRO for sums while reading prompts. |
| PP4_FITQ2 and PP5_FITQ2, 1214 | Whole layers on each card | PP4 uses four CMP cards. PP5 also puts layers on the PRO. |

The first three names describe the recorded explicit launch recipes. The two balanced
commands do not select a four-axis tuple. There is no `--profile=NAME` switch; an
unset axis takes its balanced value. A command without axis flags takes every knob it does not give from its
split's all-balanced row (the base, plus 1M context and `--session_slots=max` on serve). Both balanced commands give
each of those knobs explicitly, so they run exactly as recorded: the EXL3 BATCH command pins the eight knobs the
TP4_EXL3 (THIN) base would otherwise fill at the values it ran with (`--pipeline_steps=1`, which BATCH requires, the
CLI's draft prices 14300/0/690 and learned acceptance 1, session acceptance 0, product blocks 0, round-once 0). It is
not the generated concurrency=multiple set, which runs batch_adaptive's own prices (13000/0/1200), split rows and
prefill scheduling. See
[the four-axis rules](../../USAGE.md#7-four-axis-configuration) and
[strict reference scope](SERVING.md#97-the-exactnessexact-tier-original-weight-reference-profile).

All three commands explicitly choose operating sampling defaults **T=1,
top_p=1**. Raw omitted CLI temperature remains 0, including when only the exact
axis is selected. The deterministic comparison requests override it with T=0.
At T>0 the engine uses the same admitted model logits, but its RNG/sampler order
differs from the pinned source; matching stochastic token IDs is unqualified.
These commands retain the recorded numerical flags while selecting example data
paths, the `anemone` alias and explicit operating sampling defaults.

### Original exact

The axis supplies `rows=1`, no speculation/wide prefill, serial pipeline 1,
reference HC/arithmetic, graphs 1, the measured PP5 map and disabled prefix
reuse. The context capacity and omitted-request output default are both 512;
a request's prompt still consumes part of the context. `reasoning_effort=0` disables template
reasoning. The listener/alias flags identify the local HTTP endpoint.

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/release/anemone serve \
  --placement=pp5 \
  --exactness=exact \
  --reasoning_effort=0 \
  --context_tokens=512 \
  --generated_tokens=512 \
  --session_slots=1 \
  --model_alias=anemone \
  --bind_address=127.0.0.1 \
  --port=8321 \
  --temperature=1 \
  --top_p=1 \
  /opt/anemone/data/tokenizer.bin /opt/anemone/data/original.anemone
```

### Original balanced

The explicit PP5 layout is v0.0.9-beta's balanced R5: logical cards 0–4 hold
target layers 0–7, 8–13 and 21, 14–20, 22–28 and 29–39 (v0.0.8-alpha's L4 had
8–14 and 15–21 on cards 1 and 2; the PRO's layers are the same, so are the
outputs). `card_order=0,1,3,4,2` puts the native PRO last; it also
holds the target head and DSpark. `pro_emulation=0` preserves native PRO math.
`linear_profile=0`, `linear_order=1` and `cmp_order=reference` pin the retained
CMP arithmetic; this does not turn native-PRO balanced execution into the
strict official-reference profile.

`rows=8` gives THIN capacity, `wide_rows=1024` prepares wide prefill, and
`full_steps=1`/`prefill_cone=1` enable the full/cone plan. One chunk is in flight;
the omitted PP5 ordinary pipeline resolves to 5 for this multi-slot recipe.
`step_graphs=1` explicitly enables CUDA graph replay; raw default is 0.
`speculative=2` and its agreeing `draft=dspark` alias select checkpoint DSpark,
with block capacity and maximum proposals both 7, the rate policy
(`draft_policy=2`) and the round costs measured on the served model: the base's
draft since v0.0.15, with checkpoint 1214's acceptance at every position
(one stream 155.8 -> 164.3 tok/s at T=0, 137.9 -> 139.1 at T=1, every text
identical). The former draft stays an explicit option: `--draft_block=5
--draft_positions=5 --draft_policy=1 --draft_session_acceptance=6`.\*

\* outdated: measured with Anemone v0.0.15-beta on 20 December 2026 (checkpoint 1214).
`pipeline_order=diagonal` and `pipeline_arrival=front` are the pipeline's
v0.0.9-beta schedule (a card queues the ready visit of the least diagonal, and a
front step's hand-off counts as sent once its copies arrived); side copies and
retirement by mark stay at their raw defaults, off and drain.
`prefill_prompt_chunks=1` keeps runnable prompt chunks out of the decode steps,
so a short prompt that arrives during a long prefill starts within seconds; the
long prompt shares the turns (v0.0.9-beta; 0 mixes them).
`decode_lane=5` runs the decoders' steps on a second queue of each card, so that
they pass the chunks of other sessions' prompts, at most five of them in flight
while a prompt is read (v0.0.23; 2 before, which reads the prompt sooner; 0 keeps
the cards' one queue).
`prefix_reuse_tokens=0` reuses any prefix a slot kept, as v0.0.15 did: a repeated
short prompt goes on from its kept tokens, and its T=0 text keeps its bits (the
raw default 64, the TP splits', reads a kept prefix under 64 tokens again,
except on TP4_EXL3 where a short prompt's holds its cold read's
bits). The command below spells out `--prefix_reuse_tokens=0`. The recorded JSON array
leaves that value to the PP5 profile.
`card_memory_kept_free_mib=0` adds no placement reserve;
the full memory plan must still fit. The remaining capacity, endpoint and
sampling flags have the same meanings as above, with eight slots and 65,536
total tokens per slot.

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/release/anemone serve \
  --placement=pp5 \
  --numerics=exact \
  --cmp_order=reference \
  --linear_order=1 \
  --linear_profile=0 \
  --pro_emulation=0 \
  --card_order=0,1,3,4,2 \
  '--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4' \
  --wide_rows=1024 \
  --rows=8 \
  --full_steps=1 \
  --prefill_cone=1 \
  --chunks_in_flight=1 \
  --step_graphs=1 \
  --speculative=2 \
  --draft=dspark \
  --draft_block=7 \
  --draft_positions=7 \
  --draft_sampled_block=5 \
  --draft_policy=2 \
  --draft_base_us=14430 \
  --draft_tail_us=1600 \
  --draft_row_us=1450 \
  --draft_round_steps=2 \
  --pipeline_order=diagonal \
  --pipeline_arrival=front \
  --prefill_prompt_chunks=1 \
  --decode_lane=5 \
  --prefix_reuse_tokens=0 \
  --card_memory_kept_free_mib=0 \
  --reasoning_effort=0 \
  --context_tokens=65536 \
  --generated_tokens=65536 \
  --session_slots=8 \
  --model_alias=anemone \
  --bind_address=127.0.0.1 \
  --port=8321 \
  --temperature=1 \
  --top_p=1 \
  /opt/anemone/data/tokenizer.bin /opt/anemone/data/original.anemone
```

### EXL3 balanced

`placement=tp4_exl3` selects exactly four CMPs when card order is omitted.
`numerics=relaxed`, reference local CMP order and `tp_wire_bf16=1` select the
recorded BF16 recipe. Four expert parts retain the measured partition; eight
parts are a separate arithmetic option. TC-MoE, head/trunk MMA, ordered-wide
prefill, sharded/streamed head and sharded/TP draft layers are explicitly enabled
by the corresponding flags. `pro_emulation=0` is consistent with a CMP-only
placement; the PRO participates in neither the target nor draft model here.

The shared row/full/cone/graph/DSpark flags have the meanings above. The BATCH
row menu `8,8,12,12,16,24,32,48` pairs with verifier capacities
`1,2,2,4,4,4,8,8`, including distinct eight-row programs for one and two
verifiers. `batch_wide_head=1` and `batch_draft_rows=1` put verification/draft rows
in BATCH programs. Pipeline depth 1 (BATCH requires it), the CLI's draft prices and acceptances and the zero
product-block and round-once pins are stated explicitly, so the TP4_EXL3 base fills none of them; the omitted
draft policy resolves to rate policy 2. Eight session slots and 65,536-token contexts allocate capacity;
the omitted-request output default is also 65,536. These settings do not guarantee arbitrary mixed traffic or full
context numerical qualification.

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/release/anemone serve \
  --placement=tp4_exl3 \
  --numerics=relaxed \
  --tp_wire_bf16=1 \
  --cmp_order=reference \
  --linear_order=1 \
  --linear_profile=0 \
  --pro_emulation=0 \
  --exl3_expert_parts=4 \
  --exl3_tc_moe=1 \
  --tp_head_mma=1 \
  --tp_trunk_mma=1 \
  --tp_ordered_wide=1 \
  --tp_head_shards=1 \
  --tp_head_stream=1 \
  --tp_draft_shards=1 \
  --rows=8 \
  --full_steps=1 \
  --prefill_cone=1 \
  --chunks_in_flight=1 \
  --step_graphs=1 \
  --speculative=2 \
  --draft=dspark \
  --draft_block=5 \
  --draft_positions=5 \
  --card_memory_kept_free_mib=0 \
  --wide_rows=1024 \
  --batch_rows=8,8,12,12,16,24,32,48 \
  --batch_verifiers=1,2,2,4,4,4,8,8 \
  --batch_wide_head=1 \
  --batch_draft_rows=1 \
  --tp_draft_layers=1 \
  --pipeline_steps=1 \
  --draft_learned_acceptance=1 \
  --draft_session_acceptance=0 \
  --draft_base_us=14300 \
  --draft_tail_us=0 \
  --draft_row_us=690 \
  --exl3_tc_product_blocks=0 \
  --tp_decode_round_once=0 \
  --reasoning_effort=0 \
  --context_tokens=65536 \
  --generated_tokens=65536 \
  --session_slots=8 \
  --model_alias=anemone \
  --bind_address=127.0.0.1 \
  --port=8321 \
  --temperature=1 \
  --top_p=1 \
  /opt/anemone/data/tokenizer.bin /opt/anemone/data/model.exl3map
```

Each profile can name the model folder instead of the last two arguments: `--model_dir=/opt/anemone/data` reads
`tokenizer.bin` and `original.anemone` from it, or `model.exl3map` with `--weights=exl3` or `--placement=tp4_exl3`
(USAGE section 3.4). A linked pack is followed to its real path, and startup reports it; the model identity and the
argv the profile pins are otherwise the same.

<a id="tp4_a4nx-balanced"></a>
<a id="checkpoint-1214-pp5-and-tp4_fitq-new-in-v0014-beta"></a>

### Checkpoint 1214 on PP5

DeepSeek-V4.1-Flash-1214 (revision `8108c1f4`, [MODEL_DATA.md](MODEL_DATA.md)) is served from its own data folder.
`--model_dir` names the folder with `tokenizer.bin` and `original.anemone`. The optional `original_1214` array
in [SERVER_PROFILE_COMMANDS.json](SERVER_PROFILE_COMMANDS.json) selects the balanced row with the default
1,048,576-token context and as many sessions as fit. The v0.0.14-beta check of that array served all 12 smoke
requests, including images, with the page cache warm. It was ready in 53.4 s.\*

\* outdated: measured with executable `ec753bc6` of v0.0.14-beta on 14 December 2026 (checkpoint 1214).


```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/release/anemone serve \
  --placement=pp5 \
  --concurrency=balanced \
  --reasoning_effort=0 \
  --model_alias=DeepSeek-V4.1-Flash-1214 \
  --bind_address=127.0.0.1 \
  --port=8321 \
  --temperature=1 \
  --top_p=1 \
  --model_dir=/opt/anemone/data_1214
```


### Checkpoint 1214 with a FITQ 2.0 folder: PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2

All take the routed experts from a FITQ 2.0 folder and everything else from checkpoint 1214's `original.anemone`: R&D,
opt-in and lossy. `--fitq2_dir` names the FITQ 2.0 folder ([MODEL_DATA.md](MODEL_DATA.md#a-fitq-20-folder)), the last
two arguments the tokenizer's tables and the pack. Where the folder lies as `fitq2/` beside the pack,
`--model_dir=/opt/anemone/data_1214` in place of all three gives the same start (since v0.0.23-beta).
The two explicit examples below use the 2.60 map. See the table for each 3.25 preset.
For several users of the 3.25 bpw folder take PP5_FITQ2.
PP4_FITQ2 is PP5_FITQ2's pipeline without the PRO. It takes all 40 layers' routed
experts from the folder, uses PP5_FITQ2's defaults and finds the four cards without `--card_order`. The arrays are
`fitq2_1214_pp5` and `fitq2_1214_tp4` (optional) in [SERVER_PROFILE_COMMANDS.json](SERVER_PROFILE_COMMANDS.json).

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/release/anemone serve \
  --placement=pp5_fitq2 \
  --concurrency=balanced \
  --reasoning_effort=0 \
  --model_alias=DeepSeek-V4.1-Flash-1214 \
  --bind_address=127.0.0.1 \
  --port=8321 \
  --temperature=1 \
  --top_p=1 \
  --fitq2_dir=/opt/anemone/data_1214/fitq2 \
  /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
```

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/release/anemone serve \
  --placement=tp4_fitq2 \
  --concurrency=balanced \
  --reasoning_effort=0 \
  --model_alias=DeepSeek-V4.1-Flash-1214 \
  --bind_address=127.0.0.1 \
  --port=8321 \
  --temperature=1 \
  --top_p=1 \
  --fitq2_dir=/opt/anemone/data_1214/fitq2 \
  /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
```

The paths are examples. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone` for checkpoint 1214.
`/opt/anemone/data_1214/fitq2` and `/opt/anemone/data_1214/fitq2_325` are [Morrowmake's 2.60 bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw)
and [AdrienBrault's 3.25 bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) folders.
The RTX PRO 6000 is visible as card 2 in these commands. Check your card numbers before starting.

On PP4_FITQ2 and PP5_FITQ2 the fast preset gives `--wide_rows=2048 --prefill_fast_math=1`.
On TP4_FITQ2 it gives `--exactness=fast`. With the 3.25 map on four cards it also gives
`--concurrency=multiple --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17`.
With that map and the PRO, `--wide_rows=2048 --tp_sum_card=2` selects multiple by default.
Add `--exactness=fast` for fast. Fast can change answers.

The table gives the actual starts of 30 December 2026 on v0.0.24-beta, including the `_long` layouts.
These are the writing tests at temperature 0. For the boot scripts and a service with a key file see
[PRESETS.md](../../PRESETS.md). The [usage guide](../../USAGE.md#four-cmp-170hx-and-an-rtx-pro-6000-the-fastest-start)
describes the fast prompt settings from [Zack (@ZackO2o)](https://github.com/ZackO2o)'s
[MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX).

`/opt/anemone/data_1214` holds `tokenizer.bin` and `model.exl3map` for checkpoint 1214.

| Preset | Sessions of 1,048,576 tokens | Rows per prompt chunk |
| --- | --- | --- |
| Original PP5 | 6 | 1,024 |
| `tp4_fitq2`, 2.60 map | 4 | 2,048 |
| `tp4_fitq2_fast`, 2.60 map | 4 | 4,096 |
| `tp4_fitq2_pro`, 2.60 map | 4 | 4,096 |
| `tp4_fitq2_pro_fast`, 2.60 map | 4 | 4,096 |
| `pp4_fitq2`, 2.60 map | 10 | 1,024 |
| `pp4_fitq2_fast`, 2.60 map | 9 | 2,048 |
| `pp4_fitq2_long`, 2.60 map | 6 | 2,048 |
| `pp5_fitq2`, 2.60 map | 18 | 1,024 |
| `pp5_fitq2_fast`, 2.60 map | 18 | 2,048 |
| `pp5_fitq2_long`, 2.60 map | 11 | 2,048 |
| `tp4_fitq2`, 3.25 map | 1 | 2,048 |
| `tp4_fitq2_fast`, 3.25 map | 1 | 2,048 |
| `tp4_fitq2_pro`, 3.25 map | 1 | 2,048 |
| `tp4_fitq2_pro_fast`, 3.25 map | 1 | 2,048 |
| `pp4_fitq2`, 3.25 map | 2 | 2,048 |
| `pp4_fitq2_fast`, 3.25 map | 2 | 2,048 |
| `pp4_fitq2_long`, 3.25 map | 2 | 2,048 |
| `pp5_fitq2`, 3.25 map | 16 | 1,024 |
| `pp5_fitq2_fast`, 3.25 map | 15 | 2,048 |
| `pp5_fitq2_long`, 3.25 map | 8 | 2,048 |
| TP4_EXL3, 2.9 bpw | 2 | 1,024 |

TP4_EXL3 ran with LibertAIDAI's 2.9 bpw map.

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --exactness=fast --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `tp4_fitq2_pro`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --exactness=fast --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp5_fitq2_fast`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp5_fitq2_long`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 15 |

The profiles are v0.0.24-beta's. Since v0.0.26-beta `tp4_fitq2` sets `--tp_split_least_rows=448` where they have 512.
Since v0.0.27-beta TP4_FITQ2 also starts with `--tp_chunk_kernels=31` in place of 15, and its usual starts with
[`--prefill_pairs=1`](../../USAGE.md#knob-prefill_pairs) and [`--prefill_thin_tail=2`](../../USAGE.md#knob-prefill_thin_tail) where the cards have the room. The answers are the same.

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
6. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
8. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
11. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
12. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
13. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
14. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`
15. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`

</details>

\* outdated: measured with an earlier release or on an earlier checkpoint. [POWER.md](../../POWER.md) has the four CMP cards at 250 W
beside 150 W.
Use `--exl3_unrated_map=1` for that 1214 EXL3 map. The EXL3 commands above and the guard below use 1017.

### Separate EXL3 prompt-chunk guard

The optional `exl3_guard` array in the command JSON is the EXL3 balanced command
plus `--prefill_prompt_chunks=1 --prefill_first=0 --prefill_order=0`. That arm
passed its recorded 96/96 mixed concurrent-versus-solo identities; the separate
default arm failed 36/96. The guard has no independent full-logit golden score,
so the baseline solo quality score does not establish guard quality equivalence.
It is opt-in, does not change a shipped default, and does not admit the held
balanced axis tuple. Read the [current matrix](results/COMPARISON_MATRIX.md)
before selecting it. One 1,048,576-token slot's readiness in either placement
also remains an allocation result, not full-context inference qualification.

## Axis compatibility and retained routes

The generated [axis table](../../../tools/models/deepseek_v41_flash/cli/AXES.md) is the current selector map.

`--placement` picks the GPU split (PP5 when omitted) and each split has its own table: each selected axis
value adds its knob set to the split's base (the knobs its measured routes share, [USAGE.md section
7.1](../../USAGE.md#71-availability-and-meanings)). A generate or serve without axis flags runs the split's all-balanced
row; `--axes=off` runs the raw engine defaults with nothing inserted. Each route has three separate parameters, derived
from its settings (generated route table in [AXES.md](../../../tools/models/deepseek_v41_flash/cli/AXES.md)); a generate value that differs
follows in parentheses:

| Original axis value | Route | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- |
| concurrency=single on `--placement=tp4_pro` (the base) | `original_tp_serial2` without `--session_slots` | TP4_PRO | 2 | max |
| concurrency=balanced or unset, serve, every split (the owner's rule, the raw defaults) | the split's base (1M context, `--session_slots=max`, both raw defaults) | PP5 / TP4_PRO / TP4_EXL3 | default (TP4_PRO, TP4_EXL3: 2) | max: the most that fit (TP4_PRO: at most 6 sessions and 1.5M session tokens) |
| concurrency=multiple on PP5 | `original_pp_depth8` without `--session_slots`; with `--expert_scale_bits=4` on serve | PP5 | 8 (generate 2) | max |
| exactness=exact on PP5 (concurrency single or unset) | `original_reference_serial_m1` | PP5 | 1 | 1 |
| raw alternative, with `--axes=off` | `original_pp_banked_single` | PP5 | 5 (generate 1) | 8 |

Both recipe sets drop the recipes' `--prefix_reuse=0`, a measurement-protocol pin, so serving keeps the
prefix cache. On every split the owner's rule is the raw defaults since U5a: 1M context per session and
`--session_slots=max`, the most sessions that fit the cards (no cap but TP4_PRO's 6 sessions and 1.5M session tokens), resolved by the engine's host fit at startup and
printed as `session slots: max -> N`; a serve where not even one 1M session fits refuses, the context is never
shrunk. No axis set pins the context or the slots, so concurrency=balanced adds nothing, and every serve
prints `N session(s) fit at C tokens of context on this split; a shorter --context_tokens gives more` (where
TP4_PRO's served bound holds the count, it ends `this GPU split serves at most N at this context (its served bound)`
instead). Since 13 Dec 2026 the line ends with `; card free MiB at the fit 0: F ...`, each card's free memory as the
fit read it: the fit counts every process's memory, so another process's memory at that moment shows there. Before the arenas open each card is read again, and a
card that lost more than the fit's slack plus 64 MiB since the fit refuses the start with a line naming the card and
the shortfall. TP4_EXL3
concurrency=multiple runs BATCH on serve up to `--session_slots=32`, 8 sessions a step and more of them in turns (max:
the fit's count up to 32; measured at `--context_tokens=65536 --session_slots=8`; at most 8 sessions up to v0.0.18);
above 32 it runs its concurrency=balanced row, and that line says `concurrency=multiple: ...; BATCH serves at most 32`.
Since 2 Dec 2026 a concurrency=balanced TP4_EXL3 serve reruns once with that BATCH set, which serves as many as it fits,
where that is at least the thin count and 2, or at max a full step's 8 (on the elastic pool, and since v0.0.19 on the
static one from 32,768 tokens on) ([USAGE.md](../../USAGE.md#knob-session_slots)). The interim it replaces (stage 2: TP4_PRO and TP4_EXL3 balanced repeated their
single set, one slot) stays the comparison arm of the stage 3 GPU confirmation (9 Nov 2026: each balanced serve booted
at its session count, a 1M fill a slot, C1 to CN against the interim and against `--axes=off`). On TP4_PRO the
recipe leaves the draft block, depth, policy, session acceptance and rows to category=code (depth 7) and focus=decode
(arm 1 with 6 rows). On PP5 every row but the exact reference takes the base's draft (block 7 by the rate policy, since
v0.0.15, block 5 for a request with a temperature, a lone session's round in up to two steps) on 8 rows, and
focus=decode adds its layout and, on serve, `--decode_lane_hold=100` (a prompt's chunk lets a decode step on its card go
first); focus=prefill adds its own and, on serve, `--prefill_mixed_chunks=0` (a short prompt's chunk takes no rows of a
long one beside it).

On TP4_PRO and TP4_EXL3, selectable non-lossy balanced tuples also accept
`--exactness=fast` with exactly the same low-level settings and evidence
boundaries; this adds no arithmetic change, accuracy claim or empirical error
tolerance. On PP5, `--exactness=fast` adds the split's fast set: the pool's FP4
records (`--attention_pool_fp4=1`: each pool entry as the reference's 288-byte
record, lossy with its measured loss) and, under focus=prefill, the PR layout
that spends the memory they free (SERVING.md's tuple map).
The [FITQ 2.0 presets](../../PRESETS.md#what-fast-switches) use the fast axis on TP4_FITQ2 and explicit
prompt options on the pipelines. On TP4_FITQ2 adding `--category=code` to the fast axis also inserts
`--fitq_decode_integer_sums=5`. The presets leave the category at balanced.
Held balanced tuples
remain held at fast; other lossy routes still require their own numerical and
speed gates. Strict original-reference exactness retains its separate execution
and override contract.

For example, the scoped original decode selection can be requested as
`--placement=tp4_pro --category=code --exactness=fast --concurrency=single --focus=decode`.
On serve with the default `--session_slots=max`, the fit holds 1 session of 1M: the memory holds 2, but TP4_PRO was measured to serve at most 1.5M session tokens (2 x 1M fault on the first request, RELEASE_NOTES.md's Limits), and an explicit `--session_slots=2` at 1M is refused at startup.
It inserts the measured TP4_PRO recipe (pipeline depth 2; measured at 1 serving slot, which the axes do not insert: a serve takes `--session_slots=max`) with session0, as does the
balanced category after its same-binary decode win. The PP5 banked/session6 recipe below is retained as a raw alternative. Session6 on TP4_PRO is flat within repeat spread. `single` describes the measured workload rather than
setting a numeric slot count by itself. Explicit low-level overrides still win
for balanced/fast, and ordinary parser/program admission still applies.

`anemone help axes` also lists retained proposals with their four-axis scope,
constraints, old fallback and missing gates. These records contain no executable
settings. The leased PP5 target head remains an unselected alternative;
the eight-layer layout is a fast/multiple proposal; masked-head selection awaits
native vector/state and paired-speed gates. None becomes selectable through an
incomplete tuple. Unintegrated branch controls are unavailable in this binary.
A held or ambiguous tuple refuses: choosing a fallback requires an explicit
admitted recipe or no axes. The launch arrays and their historical evidence pins
in the command JSON below are unchanged.

### Retained raw PP5 banked head

No axis selects the banked head after the same-binary decode comparison.
TP4_PRO at pipeline depth 2 with 1 serving slot (session0) wins structured/code/prose C1 at284.74/203.40/148.02
tok/s versus250.51/193.00/131.28 for bankedPP5/session6, with identical outputs.
GPU split TP4_PRO's concurrency=single set is therefore that recipe, including fast compatibility.
The banked recipe retains much lower TTFT (about14.5–18ms versus75–103ms), but
this does not admit a held TTFT or joint tuple.\*

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).

The generated original_pp_banked_single declaration retains the complete raw
PP5 recipe: original_head_offload2, draft=dspark, pipeline5,8allocated slots,
65536context, native PRO and measured layer layout, COST1 prices and session6.
Both architecture head modules must be embedded. Set the complete recipe for
one active workload; setting head2 on the selected TP route is incompatible.
Raw head0 restores the PRO head within PP5. Defaults stay0. C2/prefill/vision,
strict original exactness and arbitrary full-context state remain unqualified.
Generate's retained PP5 recipe uses1slot/pipeline1 without a speed claim.

## Request sampling and output controls

After one server is ready, the command JSON supplies these three small smoke
requests. They are examples; the CPU parser checks do not send them to a server.
All three requests passed in each of the four separately admitted functional smokes.
No key file is supplied by the recipes. If adding one, use the named-user server
key format in [the authentication manual](../../USAGE.md#811-http-server-authentication-and-queues)
and configure the client privately; health is the unauthenticated route.

```sh
curl -fsS http://127.0.0.1:8321/health
curl -fsS http://127.0.0.1:8321/v1/models
curl -fsS http://127.0.0.1:8321/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"anemone","messages":[{"role":"user","content":"Hello"}],"max_tokens":8,"temperature":0,"top_p":1,"seed":1,"reasoning_effort":0,"store":false}'
```

Startup flags allocate resources and choose default behavior. Request fields
below control each HTTP generation within that startup envelope. Detailed tool,
image, session, streaming and Responses behavior remains in
[the HTTP manual](../../USAGE.md#6-the-http-api).
For Pi, use the [model template and private user-key setup](../../USAGE.md#67-pi-configuration).

| Request field | Meaning / admission |
| --- | --- |
| `temperature` | Finite HTTP value 0–2; 0 is greedy. Omitted uses the startup default (explicitly 1 above). CLI accepts finite nonnegative floats with a wider bound. T0 fixture identity does not imply T1 source RNG identity. |
| `top_p` | Nucleus cutoff greater than 0 and at most 1; omitted uses startup (1 here). |
| `seed` | HTTP unsigned 64-bit, CLI unsigned 32-bit. An omitted serving seed follows request random-seed policy; the parser's stored zero is not proof of a fixed per-request seed. |
| `max_tokens`, `max_completion_tokens` | Integer Chat output limits; the smaller wins when both exist. Explicit request limits replace the `--generated_tokens` default; it is not a separate serving ceiling. Prompt-plus-output context capacity still bounds execution. Responses uses `max_output_tokens`. |
| `reasoning_effort` | Integer 0–100 or none/off=0, minimal/low=50, medium/high/xhigh=75, max=100. Startup sets 0 here. |
| `thinking` | Object with only `type: enabled` or `disabled`; disabled overrides effort, enabled with zero effort refuses. |
| `stop` | One nonempty string or up to four, at most 256 bytes each; matches content rather than reasoning. |
| `stream`, `stream_options.include_usage` | Boolean SSE selection and optional terminal usage chunk. |
| `n`, `store`, `service_tier` | Only `n=1`, `store=false`, and `service_tier=auto/default` are supported. |
| `anemone_draft_usage` | Per-response draft statistics: none, compact or full; overrides startup verbosity. |

## Every serve configuration option

The tables have 170 option rows: the **169 distinct accepted configuration
spellings** of the `6b9e276` snapshot's serve parser (149 numeric/array options and
20 text/fraction/policy/axis options) and `--metrics`, added after it. The rows
marked `C` give the current parser's range, raw default or text: `--session_slots`,
`--context_tokens`, `--reader_threads_per_copy`, `--tp_load_copy_split`, `--metrics`,
`--category`, `--concurrency` and `--focus`. Later options (Engram, storage,
Messages and others) are documented in [USAGE](../../USAGE.md) and
[the knob catalogue](../../../tools/cli/KNOBS.md). Actions and
other-command flags follow separately. Each option links to its detailed definition
in the single canonical [serving manual](SERVING.md#15-compact-serve-flag-reference).
The shown ranges describe the parser vocabulary, not blanket admission of every
combination. Normal whole-recipe startup, program, weight-family, device and
memory gates still apply.

Outside the `C` rows, values come from six real resolver/parser snapshots at source `6b9e276`:
the three commands, the optional guard, bare original serve and bare explicit
EXL3 serve. All 149 numeric fields were captured in each snapshot. The **Raw**
column shows those no-axis omitted defaults: `O:` original and `E:` EXL3 where
they differ. Bare EXL3 defaults are a parser snapshot, not a runnable TP recipe:
TP startup additionally needs context at least 16,384, rows at most 8, DSpark or
hybrid, native arithmetic and reference CMP order. No axis defaults are invented.
The `C` rows give the current parser's range, raw default or text (source/engine/cli/cli_options.c, source/models/deepseek_v41_flash/options/ds41f_options.c and
[the knob catalogue](../../../tools/cli/KNOBS.md)), which changed after that pin or, for `--metrics`, were added after it:
serve takes `--session_slots=max` and 1M context when they are omitted.

- `C` after an option's name marks a row with the current parser's range, raw
  default or text, not the `6b9e276` snapshot's.
- `I` after a value means its implementation path is inactive for that recipe
  (for example EXL3 controls under PP5, BATCH controls without BATCH, or draft
  policy with speculation off). The stored value is still shown. These labels
  identify direct placement/mode exclusions; an unmarked field can still be
  conditional on another disabled feature or a particular request/program shape.
- `R` means changing this binary switch to its opposite value was refused by
  the real parser while keeping the rest of that recipe fixed. There were 201
  opposite-value probes across 67 binary switches and three recipes. A missing
  `R` means only that the binary probe was accepted, or the option was not one
  of those probes; it never grants numerical/performance qualification.
- `off`/`unset` differ from an absent axis: axes are consumed by the resolver;
  their inserted low-level values are displayed elsewhere in the same tables.
- `PP5 map` means the exact layout printed in the original-balanced command.
  `auto` card order means backend selection, not a literal list of zero cards.
  Arrays omit unused trailing zero storage. `none` means no programs/list.
- Enum names are shown beside their numeric codes. The value columns report
  resolved parser configuration; runtime auto-selection and actual memory fit
  remain startup checks. Do not treat an inactive value as a kernel invocation.
  The per-user queue's stored zero is an omitted-value sentinel: `server.c`
  resolves it to half the global queue, at least one, and to the whole queue
  without a key file (32 or 64 for queue depth 64 here).

### Loader and turbo replicas

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--card_order](../../USAGE.md#knob-card_order): 0..15; comma list, at most16. Choose backend card ordinals in stage-fill order. | auto | 0,1,3,4,2 | 0,1,3,4,2 | auto |
| [--reader_threads_per_copy](../../USAGE.md#knob-reader_threads_per_copy) `C`: 1..16. Allocate this many asynchronous readers per pack copy (a safetensors folder: 16 by default). | 4 | 4 | 4 | 4 |
| [--tp_load_threads](../../USAGE.md#knob-tp_load_threads): 0..64. Load TP card weights concurrently; zero keeps the serial loader. | 32 | 32 (I) | 32 (I) | 32 |
| [--turbo_load](../../USAGE.md#knob-turbo_load): 0..1. Discover and read receipted replicas beside the given copies, on drives holding none of them; 0: exactly the given copies. | 1 | 1 | 1 | 1 |
| [--map_reads](../../USAGE.md#knob-map_reads): 0 buffered;1 drop;2 direct;3 direct+drop;4 auto. Choose buffered/direct EXL3-map reads and page-cache eviction policy. | 4 auto | 4 auto (I) | 4 auto (I) | 4 auto |
| [--tp_load_host_threads](../../USAGE.md#knob-tp_load_host_threads): 0..64. Load the host arena with this many workers; zero follows TP load threads. | 16 | 16 (I) | 16 (I) | 16 |
| [--tp_load_copy_split](../../USAGE.md#knob-tp_load_copy_split) `C`: 0..2. Choose each TP load read's copy: roles with stealing (2), fixed roles (1) or soonest (0). | 2 | 2 (I) | 2 (I) | 2 |
| [--tp_load_reads_per_copy](../../USAGE.md#knob-tp_load_reads_per_copy): 0..64. Limit TP in-flight reads per copy; zero is unlimited. | 0 | 0 (I) | 0 (I) | 0 |

### Logging, profiling and diagnostic dumps

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--live_stats](../../USAGE.md#knob-live_stats): 0..60000. Print server counters at this interval in milliseconds; zero disables them. | 0 | 0 | 0 | 0 |
| [--draft_trace](../../USAGE.md#knob-draft_trace): 0 in release; 0 or 1 in debug/thread/profile. Print per-round draft anchors and proposals for diagnostics. | 0 | 0 (I) | 0 | 0 |
| [--dump_draft_ring](../../USAGE.md#knob-dump_draft_ring): path. Generate-only shutdown diagnostic; accepted as text by serve but its writer is inactive there. | unset | unset (I) | unset (I) | unset (I) |
| [--live_stats_format](../../USAGE.md#knob-live_stats_format): text / json / table. Choose live server statistics format. | text | text (I) | text (I) | text (I) |

### Memory, slots, context and 1M

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--card_memory_kept_free_mib](../../USAGE.md#knob-card_memory_kept_free_mib): 0..1048576. Subtract this many MiB from each card's placement budget. | 0 | 0 | 0 | 0 |
| [--session_slots](../../USAGE.md#knob-session_slots) `C`: 1..1024, or max. Allocate this many independent active session slots; max is the most sessions of the context the cards hold, resolved at startup. | max | 1 | 8 | 8 |
| [--wide_rows](../../USAGE.md#knob-wide_rows): 0..4096. Prepare a wide prefill program of this many rows; zero disables it. | 0 | 0 | 1024 | 1024 |
| [--rows](../../USAGE.md#knob-rows): 1..8. Set ordinary THIN step row capacity (and proposal capacity minus one). | 1 | 1 | 8 | 8 |
| [--context_tokens](../../USAGE.md#knob-context_tokens) `C`: 1..1048576, a multiple of 16. Allocate the maximum prompt-plus-generation context per slot. | 1048576 | 512 | 65536 | 65536 |
| [--layout](../../USAGE.md#knob-layout): &lt;=4096-byte statements joined by semicolon+space: &lt;units&gt;: card &lt;c&gt; or experts kept: &lt;units&gt;: &lt;n&gt;. Override the pipeline splits' (PP5, PP4_FITQ2, PP5_FITQ2) unit placement. | unset | PP5 map | PP5 map | unset (I) |

### Original weights and PRO arithmetic

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--pro_emulation](../../USAGE.md#knob-pro_emulation): 0..1. Emulate class-80 sums on the PRO; zero uses class-120 native arithmetic. | 0 | 0 (R) | 0 | 0 (I) |
| [--tp_code_wire](SERVING.md#knob-tp_code_wire): 0..1. Transport original quantized codes/scales losslessly across TP ranks. | 0 | 0 (I, R) | 0 (I) | 0 (I, R) |
| [--original_dense_staged](SERVING.md#knob-original_dense_staged): parser0..16; admitted0 or16. Stage original TP4 BF16/FP32 dense products. | 0 | 0 (I) | 0 (I) | 0 (I) |
| [--original_wide_experts](SERVING.md#knob-original_wide_experts): 0..1. Run original TP4 expert jobs over complete chunks with lossless slab gathers. | 0 | 0 (I, R) | 0 (I, R) | 0 (I, R) |
| [--original_chunk_core](SERVING.md#knob-original_chunk_core): 0..1. Use original TP4 full-head attention core on whole eight-row slabs. | 0 | 0 (I, R) | 0 (I, R) | 0 (I, R) |
| [--original_batch](SERVING.md#knob-original_batch): 0..1. Admit the fixed original TP4 BATCH48/eight-verifier/eight-slot pilot. | 0 | 0 (I, R) | 0 (I, R) | 0 (I, R) |
| [--tp_pipeline_overlap](../../USAGE.md#knob-tp_pipeline_overlap): 0..1. Run the CMP prefix and native PRO tail on disjoint workers. | 0 | 0 (I, R) | 0 (I, R) | 0 (I, R) |

### MoE and expert products

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--exl3_expert_parts](SERVING.md#knob-exl3_expert_parts): 4 or8. Choose four reference or eight alternate expert product parts. | 4 | 4 (I) | 4 (I) | 4 |
| [--exl3_fast_products](SERVING.md#knob-exl3_fast_products): 0..1. Use wide-kernel EXL3 products instead of the retained chain. | 1 | 1 (I) | 1 (I) | 1 |
| [--exl3_wide_entry](SERVING.md#knob-exl3_wide_entry): 0..1. Run each chunk's EXL3 experts once over the full chunk. | 1 | 1 (I) | 1 (I) | 1 |
| [--exl3_tc_moe](SERVING.md#knob-exl3_tc_moe): 0..1. Use GNmac-style tensor-core EXL3 routed MoE products. | 0 | 0 (I) | 0 (I) | 1 |
| [--exl3_tc_product_blocks](SERVING.md#knob-exl3_tc_product_blocks): 0..592. Override the two EXL3 TC-MoE product grids in THIN/BATCH programs. | 0 | 0 (I) | 0 (I) | 0 |
| [--exl3_expert_rotation](SERVING.md#knob-exl3_expert_rotation): 0 fixed chunks;1 four-way rotation;2 three-way rotation;3 three-way rotation by layer. Rotate the routed experts' TC chunks across four ranks or three non-head ranks, per expert (1, 2) or per layer (3). | 0 | 0 (I) | 0 (I) | 3 |
| [--tp_router_mma](SERVING.md#knob-tp_router_mma): 0 dense;1 BATCH router MMA;2 also prefill routers. Use split-K tensor-core BATCH router products (two alternate modes). | 0 | 0 (I) | 0 (I) | 0 |
| [--exl3_tcp_two_blocks](SERVING.md#knob-exl3_tcp_two_blocks): 0..1. Launch prefill TC MoE products at two blocks per multiprocessor. | 1 | 1 (I) | 1 (I) | 1 |

### Attention, index and Engram

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--tp_attention_owner](SERVING.md#knob-tp_attention_owner): 0..1. Keep experimental TP4 attention state on its owning rank. | 0 | 0 (I, R) | 0 (I) | 0 (I, R) |
| [--tp_exact_dense](SERVING.md#knob-tp_exact_dense): 0..1. Use exact output-sharded attention dense products on the FP32 EXL3 recipe. | 1 | 1 (I) | 1 (I) | 1 (I) |
| [--tp_gather_balance](SERVING.md#knob-tp_gather_balance): 0 off;1 all chunk gathers;2 wide only;3 weighted by rank width. Assign chunk index/router work to narrower expert ranks (four policies). | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_pool_chunk](SERVING.md#knob-tp_pool_chunk): 0..1. Prepare pooled entries/keys before chunk-slab scans. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_pool_gather](SERVING.md#knob-tp_pool_gather): 0..1. Partition pooled-source compressor rows over ranks and gather results. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_router_first_whole](SERVING.md#knob-tp_router_first_whole): 0..1. Compute first-half router rows on every rank without gathering. | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_router_gather_rows](SERVING.md#knob-tp_router_gather_rows): 32..4096 on TP4_FITQ2 (default 2048), 32..2048 elsewhere. Gather a half's router rows, a quarter a rank, from halves of at least N rows. | 1024 | 1024 (I) | 1024 (I) | 1024 |
| [--tp_queries_piece](SERVING.md#knob-tp_queries_piece): 0..1. Project wide-program queries by piece alongside wq_b. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_index_span](SERVING.md#knob-tp_index_span): 0..1. Scan/select a span of chunk index rows per launch. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_core_compact_halves](SERVING.md#knob-tp_core_compact_halves): 0..1. Write split-half core results into compact wo_a rows. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_chunk_core](SERVING.md#knob-tp_chunk_core): 0..1. Run a chunk's attention core over the whole chunk. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_core_heads](SERVING.md#knob-tp_core_heads): 0,8,..64. Limit attention-core heads per block; zero uses the measured rule. | 0 | 0 (I) | 0 (I) | 0 |
| [--engram_shared](../../USAGE.md#knob-engram_shared): 0 or1. Gather identical TP Engram inputs once into a shared pinned block. | 0 | 0 (I) | 0 (I) | 0 |
| [--engram_ahead](../../USAGE.md#knob-engram_ahead): 0..1. Gather the n-gram rows of a prompt's next chunk while the chunk before it runs. | 1 | 1 (I) | 1 (I) | 1 |

### Precision, exactness, head and dense forms

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--tp_head_shards](SERVING.md#knob-tp_head_shards): 0..1. Shard target head products and sampling over TP4_EXL3 ranks. | 0 | 0 (I, R) | 0 (I, R) | 1 (R) |
| [--tp_head_stream](SERVING.md#knob-tp_head_stream): 0..1. Use the dense-stream target head products. | 0 | 0 (I, R) | 0 (I, R) | 1 |
| [--tp_head_mma](SERVING.md#knob-tp_head_mma): 0..1. Use tensor-core target-head products on the BF16 recipe. | 0 | 0 (I) | 0 (I) | 1 |
| [--tp_trunk_mma](SERVING.md#knob-tp_trunk_mma): 0..1. Use tensor-core BF16-row trunk products on the BF16 recipe. | 0 | 0 (I) | 0 (I) | 1 |
| [--tp_trunk_mma_fused](SERVING.md#knob-tp_trunk_mma_fused): 0..1. Sum trunk MMA split partials inside the 64-row kernel. | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_trunk_mma_thin_splits](SERVING.md#knob-tp_trunk_mma_thin_splits): 0..1. Give 64-row trunk MMA products the THIN split geometry. | 0 | 0 (I) | 0 (I) | 0 |
| [--dense_skinny_bf16](SERVING.md#knob-dense_skinny_bf16): 0 retain default;1/4/8 outputs per block (other CLI-range values fail preparation). Tile BF16 skinny dense outputs per block above 48 rows; zero retains wide form. | 0 | 0 (I) | 0 (I) | 0 |
| [--dense_skinny_f32](SERVING.md#knob-dense_skinny_f32): 0 retain default;1/4/8 outputs per block (other CLI-range values fail preparation). Tile FP32-weight skinny dense outputs per block above 48 rows. | 0 | 0 (I) | 0 (I) | 0 |
| [--dense_staged](SERVING.md#knob-dense_staged): 0,8,16,32,64. Stage wide dense-product inputs once for a block of up to this many outputs. | 64 | 64 (I) | 64 (I) | 64 |
| [--tp_front_branch](SERVING.md#knob-tp_front_branch): 0..2. Branch THIN attention mix coefficients; mode two also branches FFN coefficients. | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_decode_round_once](SERVING.md#knob-tp_decode_round_once): 0..1. Sum published BF16 target partials in ascending-rank FP32 and round the result once. | 0 | 0 (I, R) | 0 (I, R) | 0 |
| [--tp_wire_bf16](SERVING.md#knob-tp_wire_bf16): 0..1. Round TP transport partials/sums to BF16; zero retains FP32 wire. | 0 | 0 (I) | 0 (I) | 1 |
| [--linear_profile](../../USAGE.md#knob-linear_profile): 0 precision;1 speed. Choose precision or speed linear-product preparation. | 0 | 0 | 0 | 0 |
| [--linear_order](../../USAGE.md#knob-linear_order): 0 fixed;1 reference. Choose fixed (zero) or source reference (one) product accumulation order. | 1 | 1 | 1 | 1 |
| [--official_hc_rows](SERVING.md#knob-official_hc_rows): parser0..8; admitted0/1/3/4/8. Select pinned HC arithmetic with an explicit reference call shape. | 0 | 1 | 0 | 0 (I) |
| [--official_reference](SERVING.md#knob-official_reference): 0 / 1. Select composed official-reference arithmetic through prepared original-weight programs. | 0 | 1 (R) | 0 (R) | 0 (I, R) |
| [--numerics](../../USAGE.md#knob-numerics): exact / relaxed / fast. Choose admitted startup numerical policy. | exact | exact | exact | relaxed |
| [--placement](../../USAGE.md#knob-placement): pp5 / tp4_pro / tp4_exl3 / tp2_pp2_pro / tp2_single_single_pro. Choose prepared weight/state placement. | O: pp5; E: tp4_exl3 | pp5 | pp5 | tp4_exl3 |
| [--cmp_order](../../USAGE.md#knob-cmp_order): reference / relaxed. Choose CMP trunk/expert sum order. | reference | reference | reference | reference |

### Draft and speculative policy

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--tp_draft_shards](SERVING.md#knob-tp_draft_shards): 0..1. Shard draft head, Markov projection and sampler with the target head. | 0 | 0 (I, R) | 0 (I, R) | 1 (R) |
| [--tp_draft_layers](SERVING.md#knob-tp_draft_layers): 0..1. Tensor-parallelize the draft model's three layers. | 0 | 0 (I, R) | 0 (I, R) | 1 |
| [--batch_draft_rows](SERVING.md#knob-batch_draft_rows): 0..1. Batch verifier draft rows into the BATCH program. | 0 | 0 (I, R) | 0 (I, R) | 1 (R) |
| [--batch_wide_head](SERVING.md#knob-batch_wide_head): 0..1. Use the wide target head for BATCH verification. | 0 | 0 (I, R) | 0 (I, R) | 1 (R) |
| [--batch_draft_slots_head](SERVING.md#knob-batch_draft_slots_head): 0..1. Run one verifier's draft head across eight slots at each position. | 0 | 0 (I) | 0 (I) | 0 |
| [--draft_bf16_rows](SERVING.md#knob-draft_bf16_rows): 0..1. Use BF16 rows for draft attention products. | 0 | 0 (I) | 0 | 0 |
| [--batch_draft_wide](SERVING.md#knob-batch_draft_wide): 0..3. Widen draft work: one sums/posts, two products, three cores. | 3 | 3 (I) | 3 (I) | 3 |
| [--draft_bf16_operands](SERVING.md#knob-draft_bf16_operands): 0..1. Use BF16 operands for class-80 draft quantized products. | 0 | 0 (I) | 0 | 0 |
| [--draft_learned_acceptance](../../USAGE.md#knob-draft_learned_acceptance): 0..1. Update the draft policy's shared confidence table from outcomes. | O: 0; E: 1 | 0 (I) | 0 | 1 |
| [--draft_session_acceptance](../../USAGE.md#knob-draft_session_acceptance): 0 shared table;1 session ratio;2 log-odds shift;3 Platt scale+shift;4 shift+hindsight;5 full depth while measured match&gt;=0.82;6 position-local EMA;7 middle scout;8 second-position scout;9 natural selector;10 conditional residual calibration;11 actual successful BATCH shape costs. Scale proposal acceptance by the current session's measured outcomes. | 0 | 0 (I) | 6 | 0 |
| [--batch_plan_ties](../../USAGE.md#knob-batch_plan_ties): 0..1. Cut planned drafts only between unequal predicted reach. | 0 | 0 (I) | 0 (I) | 0 |
| [--draft_start_economic](../../USAGE.md#knob-draft_start_economic): 0..1. Start DSpark at policy depth instead of a single-proposal probe. | 1 | 1 (I) | 1 | 1 |
| [--speculative](../../USAGE.md#knob-speculative): 0 off;1 lookup;2 DSpark;3 hybrid. Choose off, n-gram lookup, checkpoint DSpark or hybrid proposals. | 0 off | 0 off | 2 dspark | 2 dspark |
| [--draft_policy](../../USAGE.md#knob-draft_policy): 0 fixed;1 cost;2 rate;3 adaptive. Choose fixed, cost, rate or adaptive proposal-depth selection. | O: 1 cost; E: 0 fixed | 1 cost (I) | 1 cost | 2 rate |
| [--draft_threshold](../../USAGE.md#knob-draft_threshold): 0..1000. Set the minimum draft confidence in thousandths. | 100 | 100 (I) | 100 | 100 |
| [--draft_base_us](../../USAGE.md#knob-draft_base_us): 1..1000000000. Estimate the base verification-step cost in microseconds. | O: 12700; E: 14300 | 12700 (I) | 12700 | 14300 |
| [--draft_tail_us](../../USAGE.md#knob-draft_tail_us): 0..1000000000. Estimate fixed tail cost in microseconds. | O: 2200; E: 0 | 2200 (I) | 2200 | 0 |
| [--draft_row_us](../../USAGE.md#knob-draft_row_us): 1..1000000000. Estimate each additional verification row's cost in microseconds. | O: 2700; E: 690 | 2700 (I) | 2700 | 690 |
| [--draft_probe_rounds](../../USAGE.md#knob-draft_probe_rounds): 1..1048576. Probe full draft depth after this many policy rounds. | 8 | 8 (I) | 8 | 8 |
| [--hybrid_lookup_prior](../../USAGE.md#knob-hybrid_lookup_prior): 0..1000. Set lookup acceptance prior in thousandths. | 500 | 500 (I) | 500 (I) | 500 (I) |
| [--hybrid_lookup_min](../../USAGE.md#knob-hybrid_lookup_min): 1..16. Use lookup in hybrid mode only from this n-gram length. | 3 | 3 (I) | 3 (I) | 3 (I) |
| [--draft_block](../../USAGE.md#knob-draft_block): 5..7. Set the device draft block capacity. | 5 | 5 (I) | 5 | 5 |
| [--draft_positions](../../USAGE.md#knob-draft_positions): 1..7. Bound proposals verified per round. | 7 | 7 (I) | 5 | 5 |
| [--speculative_depth](../../USAGE.md#knob-speculative_depth): 1..7. Alias of draft_positions; both write the same proposal-depth field. | 7 | 7 (I) | 5 | 5 |
| [--lookup_ngram_max](../../USAGE.md#knob-lookup_ngram_max): 1..16. Set the longest lookup suffix searched. | 4 | 4 (I) | 4 (I) | 4 (I) |
| [--lookup_ngram_min](../../USAGE.md#knob-lookup_ngram_min): 1..16. Set the shortest lookup suffix searched. | 2 | 2 (I) | 2 (I) | 2 (I) |
| [--draft_calibration](../../USAGE.md#knob-draft_calibration): path to &lt;4096-byte file; exactly112 integers0..1000. Override draft acceptance priors in mode/position/bin order. | unset | unset (I) | unset | unset |
| [--draft](../../USAGE.md#knob-draft): lookup / dspark / hybrid. Alias lookup/dspark/hybrid for speculative=1/2/3; explicit spellings must agree. | off | off (I) | dspark | dspark |

### Tensor transport, graphs and overlap

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--tp_parallel_launch](../../USAGE.md#knob-tp_parallel_launch): 0..2. Launch each TP card's graph groups from a separate host thread (2: front steps only; the default of TP4_FITQ2 and TP4_EXL3). | O: 0; E: 2 | 0 (I) | 0 (I) | 2 |
| [--tp_graph_parts](SERVING.md#knob-tp_graph_parts): 1..8. Partition each card's graph behind the prefill cone. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_ordered_wide](SERVING.md#knob-tp_ordered_wide): 0..1. Use ordered-wide attention trunk products for EXL3 prefill. | 0 | 0 (I) | 0 (I) | 1 |
| [--tp_graph_branches](SERVING.md#knob-tp_graph_branches): 0..2. Branch shared-expert work beside routed experts; mode two includes BATCH. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_piece_rings](SERVING.md#knob-tp_piece_rings): 0..1. Exchange BF16 wide results over 64-row pieces instead of eight-row slabs. | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_trunk_shape_slices](SERVING.md#knob-tp_trunk_shape_slices): 0..1. Use the measured slice count per THIN trunk shard shape; zero forces four. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_bf16_slab_rings](SERVING.md#knob-tp_bf16_slab_rings): 0..1. Use BF16 slab-ring attention sums instead of whole-row FP32 accumulation. | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_wide_exchange](SERVING.md#knob-tp_wide_exchange): 0 legacy;1 push;2 owner sums;3 owner rings;4 CE owner sums;5 CE rings. Choose wide transport: push, slab rings, owner sums or copy-engine rings. | 5 | 5 (I) | 5 (I) | 5 |
| [--tp_split_overlap](SERVING.md#knob-tp_split_overlap): 0 off;1 overlap;2 serial;3 attention;4 FFN;5 pipeline;6 joint;7 joint down. Overlap layer halves and wide exchange with a chosen split schedule. | 7 | 7 (I) | 7 (I) | 7 |
| [--tp_split_least_rows](SERVING.md#knob-tp_split_least_rows): 0..2048. Run chunks below this row count whole instead of split. | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_launch_trims](SERVING.md#knob-tp_launch_trims): 0..1. Remove redundant ring-input copies and wo_b quantization launches. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_full_split_overlap](SERVING.md#knob-tp_full_split_overlap): 0 inherit;1..7 as tp_split_overlap. Override full-program split overlap; zero inherits tp_split_overlap. | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_replicated_embedding](SERVING.md#knob-tp_replicated_embedding): 0..1. Embed input rows on every rank instead of handing off rank zero. | 1 | 1 (I) | 1 (I) | 1 |
| [--tp_compact_scratch](SERVING.md#knob-tp_compact_scratch): 0..1. Share a TP card's chunk scratch between launches that never need it at once: the prefill and tail expert workspaces over the attention core's arrays, the chunk's exchange regions one slot of BF16 inboxes. TP4_FITQ2's default is 1. | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_index_share](SERVING.md#knob-tp_index_share): 0..4. Share a thin step's full index scans over the four ranks, two rows a rank, and gather the selections; 2 a BATCH step's too; 3 only eight-row programs with at least four verifiers. Mode 4 includes every BATCH width with at least four verifiers. TP4_FITQ2's default is 1. | 0 | 0 (I) | 0 (I) | 0 |
| [--tp_ring_column_owners](SERVING.md#knob-tp_ring_column_owners): 0..1. Assign BF16 ring ownership by column quarter for batch-independent addition order. | 1 | 1 (I) | 1 (I) | 1 |
| [--step_graphs](../../USAGE.md#knob-step_graphs): 0..2. Capture/replay prepared CUDA step graphs instead of eager launches. | 0 | 1 (R) | 1 | 1 |
| [--pipeline_steps](../../USAGE.md#knob-pipeline_steps): 1..8. Bound ordinary step pipeline depth. | 1 | 1 | 5 | 1 |

### Decode and scheduling

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--batch_rows](../../USAGE.md#knob-batch_rows): 1..64; comma list, at most8. Prepare BATCH programs at these row capacities instead of THIN programs. | none | none (I) | none (I) | 8,8,12,12,16,24,32,48 |
| [--batch_context_slabs](SERVING.md#knob-batch_context_slabs): 0..1. Process BATCH draft context in THIN-sized eight-row slabs. | 0 | 0 (I, R) | 0 (I, R) | 0 |
| [--batch_thin_bits](SERVING.md#knob-batch_thin_bits): 0..1. Use THIN numerical splits in BATCH trunk/head/TC-MoE products. | 1 | 1 (I) | 1 (I) | 1 |
| [--batch_tc_paired](SERVING.md#knob-batch_tc_paired): 0..64. Pair TC MoE short forms from this many BATCH rows; zero disables pairing. | 0 | 0 (I) | 0 (I) | 0 |
| [--batch_row_sets](SERVING.md#knob-batch_row_sets): 0,8,16,24. Use trunk-product row sets above the grouped-row threshold. | 0 | 0 (I) | 0 (I) | 0 |
| [--batch_core_once](SERVING.md#knob-batch_core_once): 0..3. Compute BATCH attention core once; mode2 adds window writes and mode3 pools/deferred slots. | O: 2; E: 3 | 2 (I) | 2 (I) | 3 |
| [--batch_grouped_rows](SERVING.md#knob-batch_grouped_rows): 0..48. Use grouped THIN trunk forms through this BATCH row count. | 16 | 16 (I) | 16 (I) | 16 |
| [--batch_step_us](../../USAGE.md#knob-batch_step_us): 0 off, or distinct positive costs1..4294967295; never mix0 into a list; comma list, at most8. Supply per-program measured costs for the BATCH expected-token planner. | none | none (I) | none (I) | 19500,21500,28600,30000,32000,39000,46000,58000 |
| [--batch_verifiers](../../USAGE.md#knob-batch_verifiers): 1..8; comma list, at most8. Supply each BATCH program's drafting-session capacity. | none | none (I) | none (I) | 1,2,2,4,4,4,8,8 |
| [--prefill_first](../../USAGE.md#knob-prefill_first): 0..1. Prefer another session's wide/full prefill chunk before ordinary steps. | 0 | 0 (I) | 0 | 0 |
| [--prefill_prompt_chunks](../../USAGE.md#knob-prefill_prompt_chunks): 0..1. Keep runnable FULL/WIDE prompt chunks out of ordinary BATCH packing and retain decoder turns on forced landings. | 0 | 0 (I) | 0 | 0 |
| [--prefill_order](../../USAGE.md#knob-prefill_order): 0 round-robin chunks;1 command arrival order;2 shortest remaining prompt;3 shortest with concurrent short residuals. Choose round-robin chunks, command arrival order, shortest remaining prompt or opt-in shared short residuals. | 0 | 0 (I) | 0 | 0 |
| [--prefill_order_wait](../../USAGE.md#knob-prefill_order_wait): 0..1024. Bound shortest-order waiting in serving scheduler ticks. | 16 | 16 (I) | 16 | 16 |
| [--prefill_decode_every](../../USAGE.md#knob-prefill_decode_every): 0..64. Insert one decode round after this many head chunks; zero disables it. | 0 | 0 (I) | 0 | 0 |
| [--prefill_decode_waiters](../../USAGE.md#knob-prefill_decode_waiters): 0 or1. Keep whole chunks/one round while multiple prompts wait. | 0 | 0 (I) | 0 | 0 |
| [--prefill_decode_rounds](../../USAGE.md#knob-prefill_decode_rounds): 1..64. Run this many ordinary decode rounds between capped chunks. | 1 | 1 (I) | 1 | 1 |
| [--prefill_decode_rows](../../USAGE.md#knob-prefill_decode_rows): parser0..4096; nonzero multiple256 and &lt;=wide_rows; measured scope&lt;=2048. Cap prefill chunks while decoders are active. | 0 | 0 (I) | 0 | 0 |

### Prefill and chunk planning

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--full_steps](../../USAGE.md#knob-full_steps): 0..1. Use full programs behind the prefill front. | 1 | 0 (R) | 1 | 1 |
| [--chunks_in_flight](../../USAGE.md#knob-chunks_in_flight): 1..8. Bound chunk steps in flight; one uses the exact cone planner. | 1 | 1 | 1 | 1 |
| [--prefill_margin](../../USAGE.md#knob-prefill_margin): 1..3967. Keep this many full rows beyond the prefill cone. | 127 | 127 (I) | 127 | 127 |
| [--prefill_fast_plan](../../USAGE.md#knob-prefill_fast_plan): 0..1. Choose the largest fitting prefill program instead of the exact plan. | 0 | 0 (I) | 0 | 0 |
| [--prefill_prefix_stable](../../USAGE.md#knob-prefill_prefix_stable): 0 or1. Use fixed-capacity prefill forms with closed eight-row prefixes. | 0 | 0 (I, R) | 0 (I, R) | 0 (R) |
| [--prefill_chunk_rows](../../USAGE.md#knob-prefill_chunk_rows): parser0..4096; nonzero multiple256 and &lt;=wide_rows; measured scope&lt;=2048. Cap all exact-plan prefill chunks. | 0 | 0 (I) | 0 | 0 |
| [--prefill_cone_skip](../../USAGE.md#knob-prefill_cone_skip): 0 none;1 dead rows of the decoder's attention cores, of a CMP card's wide trunks and of the routed experts;2 last-row cone;3 mode1 with every trunk. Skip dead cone work; modes two/three extend the retained optimization. | 1 | 1 (I) | 1 | 1 |
| [--prefill_tail_rows](../../USAGE.md#knob-prefill_tail_rows): 0,128,320,448. Prepare 128/320/448-row full tail programs; zero disables them. | 0 | 0 (I) | 0 (I) | 128 |
| [--prefill_ladder_1024](../../USAGE.md#knob-prefill_ladder_1024): 0..1. Add 1024-row programs below larger wide programs. | 1 | 1 (I) | 1 | 1 |
| [--prefill_ladder_1536](../../USAGE.md#knob-prefill_ladder_1536): 0..2. Add 1536-row programs below larger wide programs; two also prepares a second one for a lone cold prompt. | 1 | 1 (I) | 1 | 1 |
| [--prefill_ladder_fine](../../USAGE.md#knob-prefill_ladder_fine): 0..1. Add 1792/1280/768-row exact-plan programs. | 0 | 0 (I) | 0 | 0 |
| [--prefill_ladder_halves](../../USAGE.md#knob-prefill_ladder_halves): 0..1. Add 512-row and 128-row chunks to a ladder of 1,024, 256 and 64 rows. | 0 | 0 (I) | 0 | 0 |
| [--prefill_front_tail](../../USAGE.md#knob-prefill_front_tail): 0..2. Use tail programs for the front region; two also uses the longer full tails. | 0 | 0 (I) | 0 (I) | 1 |
| [--prefill_tail_overlay](SERVING.md#knob-prefill_tail_overlay): 0..1. Overlay tail TC MoE workspace on prefill workspace. | 1 | 1 (I) | 1 (I) | 1 |
| [--prefill_tail_sets](SERVING.md#knob-prefill_tail_sets): 0..1. Run tail trunk products over their 64-row groups in one launch. | 1 | 1 (I) | 1 (I) | 1 |
| [--prefill_thin_tail](../../USAGE.md#knob-prefill_thin_tail): 0..2. Use 16..56-row programs for rows below a 64-row tail; two keeps 32 and 48 rows for a lone cold prompt. | 0 | 0 (I, R) | 0 (I, R) | 0 |
| [--prefill_dead_halves](SERVING.md#knob-prefill_dead_halves): 0..2. Trim cone-dead sums; mode two also trims dead copies. | 2 | 2 (I) | 2 (I) | 2 |
| [--prefill_cone](../../USAGE.md#knob-prefill_cone): 0..1. Use a bounded front region with a prepared prefill cone. | 0 | 0 (I) | 1 (R) | 1 (R) |

### Cache, prefix reuse and snapshots

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--prefix_reuse](../../USAGE.md#knob-prefix_reuse): 0..1. Reuse eligible cached prompt prefixes instead of prefilling cold. | 1 | 0 (R) | 1 | 1 |
| [--prefix_reuse_exact](../../USAGE.md#knob-prefix_reuse_exact): 0 legacy;1 final-row repeat;2 cold-plan boundaries. Admit same-length cold-provenance prompt prefixes through repeat or cold-plan boundaries. | 0 | 0 | 0 | 0 |
| [--cache_scope](../../USAGE.md#knob-cache_scope): 0 session;1 user;2 global. Namespace reusable tokenizer/KV/snapshot state by session, user or global content. | 0 session | 0 session | 0 session | 0 session |
| [--session_fork](../../USAGE.md#knob-session_fork): 0 or1. Copy an eligible same-owner prefix into an independent child session slot. | 0 | 0 (I, R) | 0 (I, R) | 0 (R) |
| [--session_grace_seconds](../../USAGE.md#knob-session_grace_seconds): 0..3600. Prefer retaining a recently finished namespace when choosing an idle slot. | 30 | 30 | 30 | 30 |
| [--session_save_tokens](../../USAGE.md#knob-session_save_tokens): 1..1048576. Require this many processed tokens absent from a snapshot before saving. | 1024 | 1024 (I) | 1024 (I) | 1024 (I) |
| [--session_load_tokens](../../USAGE.md#knob-session_load_tokens): 1..1048576. Require this much reusable-token gain before loading a snapshot. | 256 | 256 (I) | 256 (I) | 256 (I) |
| [--session_idle_save_seconds](../../USAGE.md#knob-session_idle_save_seconds): 1..86400. Wait this long without work before starting an eligible idle snapshot save. | 120 | 120 (I) | 120 (I) | 120 (I) |
| [--session_directory](../../USAGE.md#knob-session_directory): path. Persist eligible session snapshots in this directory (requires prefix_reuse=1). | unset | unset | unset | unset |

### HTTP server, authentication and queues

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--queue_depth](../../USAGE.md#knob-queue_depth): 1..64. Bound all waiting server requests. | 64 | 64 | 64 | 64 |
| [--user_queue_depth](../../USAGE.md#knob-user_queue_depth): 1..64. Bound waiting requests per API user. | 0 auto → 32 or 64 | 0 auto → 32 or 64 | 0 auto → 32 or 64 | 0 auto → 32 or 64 |
| [--port](../../USAGE.md#knob-port): 1..65535. Bind the serve HTTP listener to this port. | 8321 | 8321 | 8321 | 8321 |
| [--bind_address](../../USAGE.md#knob-bind_address): numeric IPv4/IPv6. Bind the server listener. | 127.0.0.1 | 127.0.0.1 | 127.0.0.1 | 127.0.0.1 |
| [--key_file](../../USAGE.md#knob-key_file): path. Read server API-user authentication records from a private file; all routes except health then require a valid bearer key. | unset | unset | unset | unset |
| [--metrics](../../USAGE.md#knob-metrics) `C`: 0 or 1. Enable Prometheus exposition; same stats auth/ACL, anonymous without key_file. | 0 | 0 | 0 | 0 |
| [--stats_users](../../USAGE.md#knob-stats_users): comma list of &lt;=64 usernames; each1..32 ASCII letters/digits/._-. Authorize named users to access the statistics endpoint. | unset | unset | unset | unset |
| [--model_alias](../../USAGE.md#knob-model_alias): 1..63 bytes. Add a request/listing model alias. | unset | anemone | anemone | anemone |

### Sampling, output and template controls

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--generated_tokens](../../USAGE.md#knob-generated_tokens): 1..4294967295. Set the omitted HTTP output-limit default; explicit request limits replace it within context capacity. | 4294967295 | 512 | 65536 | 65536 |
| [--seed](../../USAGE.md#knob-seed): 0..4294967295. CLI unsigned 32-bit sampler seed; omitted serve requests follow request seed policy. | omitted | omitted | omitted | omitted |
| [--reasoning_effort](../../USAGE.md#knob-reasoning_effort): 0..100. Set template reasoning effort from zero (off) through 100. | 0 | 0 | 0 | 0 |
| [--ignore_eos](../../USAGE.md#knob-ignore_eos): 0 / 1. Continue generation through end-token draws to the requested token/context limit. | 0 | 0 | 0 (R) | 0 (R) |
| [--temperature](../../USAGE.md#knob-temperature): finite float &gt;=0. Set sampling temperature; zero is greedy. | 0 | 1 | 1 | 1 |
| [--top_p](../../USAGE.md#knob-top_p): float &gt;0 and &lt;=1. Set nucleus probability cutoff. | 1 | 1 | 1 | 1 |
| [--draft_usage](../../USAGE.md#knob-draft_usage): none / compact / full. Choose draft statistics detail in responses. | compact | compact | compact | compact |
| [--dsml_parsing](../../USAGE.md#knob-dsml_parsing): tolerant / reference. Read tool-call DSML by the tolerant grammar, or by the v0.0.5 reference rule alone. | tolerant | tolerant | tolerant | tolerant |

### Axes and branch feature boundaries

| Option, accepted vocabulary and effect | Raw O / E | Original exact | Original balanced | EXL3 balanced |
| --- | --- | --- | --- | --- |
| [--category](../../USAGE.md#knob-category) `C`: code / prose / structured / vision / balanced. Workload axis; unset takes balanced (an empty set on every split). | unset axis | unset axis | unset axis | unset axis |
| [--exactness](../../USAGE.md#knob-exactness): exact / balanced / fast. Numerical-tier axis; exact inserts bounded original-reference controls, distinct from numerics=exact. | unset axis | exact | unset axis | unset axis |
| [--concurrency](../../USAGE.md#knob-concurrency) `C`: single / multiple / balanced. Workload concurrency axis; this is not session_slots; unset takes balanced (an empty set on every split). | unset axis | unset axis | unset axis | unset axis |
| [--focus](../../USAGE.md#knob-focus) `C`: balanced / ttft / decode / prefill. Objective axis; unset takes balanced (an empty set on every split); no latency guarantee. | unset axis | unset axis | unset axis | unset axis |

## Actions, aliases and unavailable controls

`anemone --version` is a standalone action: it prints version, author and license
identifier without opening a model. `anemone help axes` and `anemone help knobs`
are successful catalog actions; `anemone serve --help-scheduling` is a successful
scheduling-help action. Top-level `--help` and `serve --help` print usage with
exit 2 in this snapshot. They are not model-starting recipes.

`--speculative_depth` is the `--draft_positions` alias; the tables include both
accepted spellings. `--draft=lookup|dspark|hybrid` agrees with
`--speculative=1|2|3`; it is not an extra draft model. Axis expansion respects
these aliases when resolving explicit overrides. Explicit low-level values win
over inserted axis values in either argument order, while ordinary duplicate and
admission checks remain. Repeated axes refuse. There are no named profile aliases.

The catalog also documents controls from unavailable research branches. They
are **not current serve options**: `--original_dense_shards`,
`--original_queries_piece`, `--prefill_small_copy_rows`,
`--session_snapshot_format`, `--tp_core_queries`, `--tp5_expert_csf`,
`--tp5_expert_sidecar`, `--tp5_host_channels`, `--tp5_original_draft` and
`--tp5_pro_third`. TP5 itself remains refused. `--prompt_token_ids` belongs to
generate and refuses in serve. `--host`, `--interval_ms`, `--once`, `--format`,
`--user`, `--prune`, `--floor_gib` and `--rate_mib` belong to the separate
stats/keygen/replicate command interfaces; do not append them to serve.

The optional guard explicitly pins three controls relative to EXL3 balanced:
`prefill_prompt_chunks=1`, `prefill_first=0`, `prefill_order=0`. The latter two
already resolve to zero in this base recipe, so only `prefill_prompt_chunks`
changes its resolved value (0 → 1). The other 168 configuration spellings retain
their resolved values. Its snapshot and complete command were checked separately.

## Evidence and limits of this setup check

At source `fe8e9206f5d3b58bda692c53bb77fd1d52c7cb9c` (v0.0.24-beta), the release executable runs the same
check over the seven arrays that name their data files with these missing and over two folder-based starts
with the folder missing. All nine passed. The runs over prepared 1017 maps were not repeated.
The earlier release checks are in [the release notes](../../../RELEASE_NOTES.md). Each check stopped
with exit 1 at its first
front-end step, `open the tables and the socket`, before any model, socket or GPU
backend was opened. In the earlier check at source `6b9e276`, all six parser
snapshots and 201 binary overrides used helper SHA256
`64b94814a8d30455dbf5e4f07368f32b726fbb3e6ccec91915d0dd4579bfc10e`.
It calls the real axis resolver and parser while omitting `run_program`, so it
opens no models, sockets, GPU backends or key files. Inactive-path labels also
use the current parser/implementation and detailed knob contract; they do not
pretend an inactive stored field was exercised by inference.

Four additional native Chat request-reader checks used an output default of 1:
omitting a request limit retained 1, explicit `max_tokens=8` returned 8,
`max_completion_tokens=8` returned 8, and both limits 8/5 returned 5. All passed
against the current prebuilt reader objects. This directly checks the serving
default-versus-request distinction without starting a model or HTTP listener.

The four separately admitted model/HTTP smokes used the command arrays as they
were at `6b9e276` and the requests above, substituting only the executable and two
data paths. `ab815b6` later gave the two EXL3 arrays eight explicit knobs; in that
form they passed the parser at `6ecf1bb` but were not smoke-run.
They passed on `6b9e276` / `spdx_02` / SHA256 `da39965f79adf7883f92c8941e2b92d928706dc7b3f55671b89dce23b67c413e`:
all 12 responses were HTTP 200; each tiny Chat response had eight native output
tokens and finish reason `length`. All owned servers/statistics/telemetry
processes retired, all five physical-card caps were restored, and each guard
reported the cards freed. These runs were functional only and establish no new
timing, quality, cross-profile identity, concurrency or long-context result.
They do not claim an end-to-end Pi agent run, and are not relabelled as a later
help-only binary. Detailed receipts are published through the comparison matrix.

The v0.0.2-alpha fresh candidate export built the source with an empty HOME and isolated
filesystem/network, no Git/Python execution or GPU devices: release build, exact
documented build command, version, storage probe, all 125 release host executables
and 594 header-alone compilations passed. Those synthetic host fixtures exercise
HTTP machinery; they do not start any of these model-serving commands. The
candidate binary matched the versioned binary hash above. The final delivered
tagged archive requires its own export check as recorded in [SNAPSHOT.md](../../VALIDATION.md).

Current producer checks covered tokenizer output, hybrid index, producer help,
overwrite/suffix refusals and the pack self-test. Full original conversion,
the full preparation wrapper, new Python-package installation and service
installation were not executed by this audit. Existing full-file, map and
deterministic original-slice evidence keeps its original epoch. Refer to
[MODEL_DATA.md](MODEL_DATA.md) for the exact scope, pinned hashes and paths.


### Session acceptance preserves the measured route

A session policy modifies its measured placement and schedule. It does not
replace a faster measured route or admit a held tuple. GPU split TP4_PRO's single set
keeps TP4_PRO at pipeline depth 2 with 1 serving slot; PP5's multiple set keeps PP5 at pipeline depth 8 with 8 serving slots.
Both retain session0 until route-local session6 comparisons pass. Structured
retains0. Banked6 is raw-only. Exact, EXL3 and raw no-axis defaults are unchanged.
Explicit low-level overrides still win.

The PP5 depth5 session0/6/10 confirmation preserved all C1/C4 outputs. Session6
structured C1 lost0.23% beyond0.007% spread; its measured control is0. Code/prose
gained decode throughput with6, but proseC4 TTFTp90 off/6/10 was112.5/138.3/112.6ms:
about26ms of p90 cost for6. Session10 preserves that measured PP5 TTFT tail.
These component results remain unselected metadata and do not qualify6 on PP5 at pipeline depth 8 with 8 serving slots
or TP4_PRO, a new joint/TTFT tuple, full context, vision or strict exactness.\*

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).

The banked+6 C1 route gained in all three genres; captures78/42/42/42/42 plus144
shared reuses preserved all outputs. The direct comparison made TP4_PRO at pipeline depth 2 with 1 serving slot the
single set of its own split (`--placement=tp4_pro`) while retaining banked as a raw latency alternative. Eight allocated PP5 slots describe capacity, not a
qualification for multiple active banked workloads. Generate keeps its measured
route and command-specific slot/pipeline settings, without a new speed claim.
