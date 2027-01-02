<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# DeepSeek-V4.1-Flash serving manual

DeepSeek-V4.1-Flash's part of [the user manual](../../USAGE.md): its placements, quick starts, per-split values of the four axes, own knobs (an option row in its options part, or an environment variable only its units read), recipes and the compact serve-flag reference. Chapters and sections keep the user manual's numbers and anchors; the commands, the HTTP API, the axis mechanism, the engine's knobs, monitoring and troubleshooting stay in USAGE.md.

## Table of contents

- [2. Hardware and placement](#2-hardware-and-placement)
  - [2.2 Placement choices](#22-placement-choices)
  - [2.3 Native PRO arithmetic policy](#23-native-pro-arithmetic-policy)
- [5. Quick start for every placement](#5-quick-start-for-every-placement)
  - [5.1 TP4_EXL3: one request](#51-tp4_exl3-one-request)
  - [5.2 TP4_PRO: original weights, one request](#52-tp4_pro-original-weights-one-request)
  - [5.3 PP5: original weights, multiple requests](#53-pp5-original-weights-multiple-requests)
  - [5.3a TP4_FITQ2 on four cards or with the PRO](#53a-tp4_fitq2-on-four-cards-or-with-the-pro)
  - [5.3b PP4_FITQ2 and PP5_FITQ2](#53b-pp4_fitq2-and-pp5_fitq2)
  - [5.4 TP5: deliberate main refusals](#54-tp5-deliberate-main-refusals)
- [7. Four-axis configuration](#7-four-axis-configuration)
  - [7.1 Availability and meanings](#71-availability-and-meanings)
  - [7.2 Partial selections and explicit overrides](#72-partial-selections-and-explicit-overrides)
  - [7.3 Pinned tuple map and limits](#73-pinned-tuple-map-and-limits)
- [8. Every knob, grouped by subsystem](#8-every-knob-grouped-by-subsystem)
  - [8.3. Prefill and chunk planning](#83-prefill-and-chunk-planning)
  - [8.4. Decode and scheduling](#84-decode-and-scheduling)
  - [8.5. Draft and speculative policy](#85-draft-and-speculative-policy)
  - [8.6. Attention, index and Engram](#86-attention-index-and-engram)
  - [8.7. MoE and expert products](#87-moe-and-expert-products)
  - [8.8. Tensor transport, graphs and overlap](#88-tensor-transport-graphs-and-overlap)
  - [8.9. Precision, exactness, head and dense forms](#89-precision-exactness-head-and-dense-forms)
  - [8.14. Original weights and PRO arithmetic](#814-original-weights-and-pro-arithmetic)
  - [8.15. Axes and branch feature boundaries](#815-axes-and-branch-feature-boundaries)
  - [8.16. Environment variables, debugging and sanitizers](#816-environment-variables-debugging-and-sanitizers)
- [9. Complete recipes and measured tradeoffs](#9-complete-recipes-and-measured-tradeoffs)
  - [9.1 C1 code: fixed-depth EXL3 THIN](#91-c1-code-fixed-depth-exl3-thin)
  - [9.2 C8 mixed serving: BATCH with bounded decode opportunities](#92-c8-mixed-serving-batch-with-bounded-decode-opportunities)
  - [9.3 Long context and 1M](#93-long-context-and-1m)
  - [9.4 Fraser-style latency and long-prefill pauses](#94-fraser-style-latency-and-long-prefill-pauses)
  - [9.5 Order 3 for concurrent short residuals](#95-order-3-for-concurrent-short-residuals)
  - [9.6 Original weights: TP4_PRO single and PP5 multiple](#96-original-weights-tp4_pro-single-and-pp5-multiple)
  - [9.7 The exactness=exact tier: original-weight reference profile](#97-the-exactnessexact-tier-original-weight-reference-profile)
- [15. Compact serve-flag reference](#15-compact-serve-flag-reference)
  - [Loader and turbo replicas](#loader-and-turbo-replicas)
  - [Memory, slots, context and 1M](#memory-slots-context-and-1m)
  - [Prefill and chunk planning](#prefill-and-chunk-planning)
  - [Decode and scheduling](#decode-and-scheduling)
  - [Draft and speculative policy](#draft-and-speculative-policy)
  - [Attention, index and Engram](#attention-index-and-engram)
  - [MoE and expert products](#moe-and-expert-products)
  - [Tensor transport, graphs and overlap](#tensor-transport-graphs-and-overlap)
  - [Precision, exactness, head and dense forms](#precision-exactness-head-and-dense-forms)
  - [Cache, prefix reuse and snapshots](#cache-prefix-reuse-and-snapshots)
  - [HTTP server, authentication and queues](#http-server-authentication-and-queues)
  - [Sampling, output and template controls](#sampling-output-and-template-controls)
  - [Logging, profiling and diagnostic dumps](#logging-profiling-and-diagnostic-dumps)
  - [Original weights and PRO arithmetic](#original-weights-and-pro-arithmetic)
  - [Axes and branch feature boundaries](#axes-and-branch-feature-boundaries)
  - [Additional main options in the 6 November 2026 build](#additional-main-options-in-the-6-november-2026-build)
  - [Retained raw PP5 banked head](#retained-raw-pp5-banked-head)
  - [Session acceptance preserves the measured route](#session-acceptance-preserves-the-measured-route)

## 2. Hardware and placement

DeepSeek-V4.1-Flash's placements and its PRO arithmetic policy; the machine is in [USAGE.md section 2.1](../../USAGE.md#21-the-five-card-machine).

### 2.2 Placement choices

| Placement | Cards and division | Weight family | Status in main and intended use |
| --- | --- | --- | --- |
| `tp4_exl3` / TP4_EXL3 | All 40 target layers across four CMPs; head/draft ownership follows the selected sharding knobs. PRO excluded. | EXL3 experts plus the prepared non-expert weights | In main, experimental TP admission. The principal EXL3 THIN and BATCH serving path. FP32 wire and BF16 wire are different arithmetic recipes. |
| `tp4_fitq2` / TP4_FITQ2 | Four CMPs, optionally a PRO for sums while reading prompts | FITQ 2.0 folder and original weights | Tensor parallel. The PRO does not hold a fifth shard. |
| `pp4_fitq2` / PP4_FITQ2 | Four CMPs | FITQ 2.0 folder and original weights | Pipeline, images and several users. |
| `pp5_fitq2` / PP5_FITQ2 | Four CMPs and a PRO | FITQ 2.0 folder and original weights | Pipeline with layers on the PRO. |
| `tp4_pro` / TP4_PRO | Four-CMP TP prefix, layers 0–28; native PRO tail, layers 29–39, head and DSpark | Original packed FP8/FP4 family | In main. A useful original-weight single-session route. A queue depth above one is serial unless the separately gated overlap flag is enabled. |
| `pp5` / PP5 | Layer pipeline over the selected five cards; automatic fill or an explicit layout | Original packed FP8/FP4 family | In main, and the no-placement default. Pipeline depth and session slots determine how multiple requests occupy the stages. Qualifying multi-session DSpark serve selects depth5 when omitted; the single-slot/generate raw default stays1 and explicit depths are retained. |
| `tp5` / TP5 | Experimental heterogeneous tensor geometry including the PRO | Original branch experiments | **Branch, not in main yet.** The main code knows the enum/name internally but refuses this geometry. Host-channel/sidecar experiments have separate gates; no production quick start is claimed. |
| `tp2_pp2_pro` | Two-rank expert pairs and a PRO tail | Original | Additional main experimental selector. Requires relaxed/fast numerical admission and compatible cards/programs. |
| `tp2_single_single_pro` | Two-rank prefix plus single-card companion stages and PRO tail | Original | Additional main experimental selector, with its own geometry gates; not interchangeable with TP4_PRO. |

On checkpoint 1017 cold prefill on TP4_PRO ran at about 940 tok/s, about 5× slower than PP5's at 32K tokens (35.1 s against 7.2 s with the tables in RAM), so long prompts favour PP5.\*

\* outdated: measured with an earlier Anemone build (checkpoint 1017, version and date not recorded).

`TP4_A4NX`, `PP5_A4NX` and `TP4_FITQ` still exist in this release and will be removed. See [HISTORY.md](../../HISTORY.md).

For v0.0.24-beta use checkpoint 1214's [model folder](SERVER_PROFILES.md#checkpoint-1214-on-pp5) for PP5
and the FITQ 2.0 starts below. The 1017 EXL3 commands use that checkpoint's own map and tokenizer.
An asterisk marks outdated figures.

Do not combine an EXL3 map with an original-weight placement. Selecting a placement does not convert weights. The TP paths require generation or serving, DSpark or hybrid speculation, reference local CMP order, native PRO mode, context at least 16,384 and ordinary rows no greater than eight. `load` is not an admitted TP inference command. Context allocation must meet the model's alignment and state gates even where the lexical numeric range is broader.

### 2.3 Native PRO arithmetic policy

**The RTX PRO 6000 uses its native math by default (`--pro_emulation=0`). Outputs therefore depend on which layers it holds.** Moving the PP5 boundary can change arithmetic even with unchanged checkpoint bytes. The opt-in class-80 emulation is **`--pro_emulation=1`**. It retains class-80 summation behavior on applicable PRO paths at a reported 2–4× cost on the affected products. Current TP startup refuses nonzero emulation; use the PP5 path where that experiment is admitted. This is a numerical choice, not a device rename. Sources: `source/engine/cli/cli_options.c`, `source/engine/cli/cli_policy.h`, `Makefile`.

**Not-finite values under `--pro_emulation=1`.** Finite inputs give a CMP's bits. An output fed an infinity or a not-a-number can differ: the emulation of one tensor-core instruction (the attention core, the index scan, and the EXL3 expert products once a placement puts EXL3 layers on the PRO) gives a not-a-number where a CMP gives the IEEE result, for example +infinity for one infinite operand. That not-a-number stays in the outputs the input enters, never another row's or session's. The original pack's expert and trunk products follow IEEE 754 as a CMP does, and the default native path gives the hardware's own IEEE results. Source: `source/engine/library/kernel_class_80.cuh`.

## 5. Quick start for every placement

The 1017 commands below are complete argument vectors with explicit source-family paths. They include workload settings, not axis selectors. The original recipes pin an explicit layer placement where needed and retain native PRO arithmetic. Their parser checks passed; model/card/program admission is still performed when you actually launch them. Those examples use 65,536-token capacity to match the cited short-window evidence rather than imply a 1M serving fit.

### 5.1 TP4_EXL3: one request

The THIN recipe uses fixed five-proposal DSpark, a single serving slot, 2,048-row prefill, BF16 wire and the canonical sharded head. The fixed policy is explicit: the final-main omitted-policy default can differ with configured concurrency. The example disables prefix reuse for a reproducible cold comparison. Turn reuse on deliberately after reading the cache section.


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=2048 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=2 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --card_memory_kept_free_mib=0 --draft_policy=0 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --session_slots=1 --prefix_reuse=0 --context_tokens=65536 tokenizer.bin model.exl3map
```

Check: `quick_tp4_exl3_serve` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


```sh
anemone generate --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=2048 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=2 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --card_memory_kept_free_mib=0 --draft_policy=0 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --context_tokens=65536 messages.json tokenizer.bin model.exl3map
```

Check: `quick_tp4_exl3_generate` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


### 5.2 TP4_PRO: original weights, one request

This is the original-weight serial two-flight recipe with one serving slot. Two queued flights are not evidence of concurrent CMP/PRO execution; `--tp_pipeline_overlap` is separately gated and defaults off. This final-main example selects the compatible wide-expert geometry and omits `--original_wide_experts`, which resolves to1. Explicit0 retains the slab path. Historical serial/slab measurements are not transferred to this changed wide recipe.


```sh
anemone serve --placement=tp4_pro --numerics=exact --cmp_order=reference --linear_profile=0 --linear_order=1 --pro_emulation=0 --card_order=0,1,3,4,2 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_policy=0 --card_memory_kept_free_mib=0 --pipeline_steps=2 --official_hc_rows=0 --tp_pipeline_overlap=0 --original_chunk_core=0 --original_dense_staged=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --session_slots=1 --prefix_reuse=0 --prefill_order=0 --original_batch=0 --exl3_wide_entry=0 --tp_split_overlap=0 --tp_full_split_overlap=0 --context_tokens=65536 tokenizer.bin original.anemone
```

Check: `quick_tp4_pro_serve` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


```sh
anemone generate --placement=tp4_pro --numerics=exact --cmp_order=reference --linear_profile=0 --linear_order=1 --pro_emulation=0 --card_order=0,1,3,4,2 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_policy=0 --card_memory_kept_free_mib=0 --pipeline_steps=2 --official_hc_rows=0 --tp_pipeline_overlap=0 --original_chunk_core=0 --original_dense_staged=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_wide_entry=0 --tp_split_overlap=0 --tp_full_split_overlap=0 --context_tokens=65536 messages.json tokenizer.bin original.anemone
```

Check: `quick_tp4_pro_generate` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


### 5.3 PP5: original weights, multiple requests

The serve example uses eight slots and omits pipeline depth, so the qualifying final-main PP5/DSpark default resolves to **five**. Explicit depth8 remains selectable and is used by the shipped original multiple-user decode axis recipe; the raw default and that explicit axis setting are distinct. Its quoted layout is one argv item; do not split it on spaces or semicolons. The generate example uses the corresponding one-slot, depth-two configuration because generate is a single request. Since v0.0.9-beta a PP5 run without these knobs takes the axis base's measured recipe: the R5 layout, the draft (`--draft_block=7 --draft_positions=7 --draft_policy=2 --draft_base_us=14430 --draft_tail_us=1600 --draft_row_us=1450`, v0.0.15) and the pipeline's diagonal order with the arrival gate on front steps ([SERVER_PROFILES.md](SERVER_PROFILES.md)'s original balanced command). The commands below give their own layout and draft knobs, which override the base's, and take its schedule (`--pipeline_order=diagonal --pipeline_arrival=front`) and, on serve, `--prefill_prompt_chunks=1` unless they give theirs.


```sh
anemone serve --placement=pp5 --numerics=exact --cmp_order=reference --linear_profile=0 --linear_order=1 --pro_emulation=0 --card_order=0,1,3,4,2 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_policy=0 --card_memory_kept_free_mib=0 '--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4' --official_hc_rows=0 --tp_pipeline_overlap=0 --original_chunk_core=0 --original_dense_staged=0 --original_wide_experts=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --session_slots=8 --prefix_reuse=0 --prefill_order=0 --original_batch=0 --context_tokens=65536 tokenizer.bin original.anemone
```

Check: `quick_pp5_serve` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


```sh
anemone generate --placement=pp5 --numerics=exact --cmp_order=reference --linear_profile=0 --linear_order=1 --pro_emulation=0 --card_order=0,1,3,4,2 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_policy=0 --card_memory_kept_free_mib=0 --pipeline_steps=2 '--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4' --official_hc_rows=0 --tp_pipeline_overlap=0 --original_chunk_core=0 --original_dense_staged=0 --original_wide_experts=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --context_tokens=65536 messages.json tokenizer.bin original.anemone
```

Check: `quick_pp5_generate` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


Checkpoint 1214 (v0.0.14-beta) from its data folder, which holds `tokenizer.bin` and `original.anemone`: the split's all-balanced row, the default 1M context and as many sessions as fit (the measured rows of this section are 1017's; 1214's are in the README):


```sh
anemone serve --placement=pp5 --model_dir=/opt/anemone/data_1214
```


<a id="53a-tp4_a4nx-the-a4nx-map-several-sessions-at-1m"></a>

### 5.3a TP4_FITQ2 on four cards or with the PRO

The paths are examples. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone` for checkpoint 1214.
`/opt/anemone/data_1214/fitq2` and `/opt/anemone/data_1214/fitq2_325` are [Morrowmake's 2.60 bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw)
and [AdrienBrault's 3.25 bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) folders.
The RTX PRO 6000 is visible as card 2 in these commands. Check your card numbers before starting.

Use these commands for the usual and fast answers on the four CMPs. Both use the pack and a downloaded
FITQ 2.0 folder. No EXL3 map is needed.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=tp4_fitq2 --concurrency=multiple --exactness=fast --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
```

For long prompts on the four CMPs with the 2.60 map add [`--prefill_row_owners=1`](#knob-prefill_row_owners). The answers
are the same in every bit. 60,000 tokens have their first token after 6,478 ms (9,262 tok/s) in place of 9,496 ms (6,319 tok/s); 300 tokens
take 283 ms (1,061 tok/s) in place of 203 ms (1,479 tok/s).

```sh
anemone serve --placement=tp4_fitq2 --prefill_row_owners=1 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
```

With the idle PRO, `--tp_sum_card=2` moves sums and some of the first 20 layers' work to that card.
Use a text-only plan. See [the fifth card](../../USAGE.md#four-cmp-170hx-and-an-rtx-pro-6000-the-fastest-start)
for the first-token and quality comparisons and [the ten presets](../../PRESETS.md) for all commands.
The joined end of the prompt and the fast arithmetic follow ideas from
[Zack (@ZackO2o)](https://github.com/ZackO2o)'s [MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX).

```sh
anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --exactness=fast --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
```

<a id="53b-tp4_fitq-a-fitq-map-rd"></a>

### 5.3b PP4_FITQ2 and PP5_FITQ2

PP4_FITQ2 reads all 40 layers' routed experts from the folder. PP5_FITQ2 keeps the original
experts of layers 32 to 39 with the 2.60 map and takes all 40 from the 3.25 map by default.

On PP4_FITQ2 and PP5_FITQ2 the fast preset gives `--wide_rows=2048 --prefill_fast_math=1`.
On TP4_FITQ2 it gives `--exactness=fast`. With the 3.25 map on four cards it also gives
`--concurrency=multiple --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17`.
With that map and the PRO, `--wide_rows=2048 --tp_sum_card=2` selects multiple by default.
Add `--exactness=fast` for fast. Fast can change answers.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone
```

For long prompts the `_long` presets use the fast settings and an explicit layout. PP5_FITQ2 also
takes `--fitq2_original_from=40` on the 2.60 map. See [the full commands](SERVER_PROFILES.md#checkpoint-1214-with-a-fitq-20-folder-pp5_fitq2-pp4_fitq2-and-tp4_fitq2).


### 5.4 TP5: deliberate main refusals

The v0.0.24-beta parser refuses TP5. The optional card on TP4_FITQ2 is selected by
`--tp_sum_card` and does not change the placement.

## 7. Four-axis configuration

DeepSeek-V4.1-Flash's per-split values of the four axes, each part under the number of the USAGE.md section it belongs to; the mechanism (the axes, partial selections, overrides, bounds and help) is in [USAGE.md chapter 7](../../USAGE.md#7-four-axis-configuration).

### 7.1 Availability and meanings

<a id="axes-split-bases"></a>

- PP5 (from original_pp_depth8): `--card_order=0,1,3,4,2 --rows=8 --wide_rows=1024 --prefill_cone=1 --step_graphs=1 --speculative=2`, the R5 `--layout` (8/7/7/7/11 layers, layer 21 on card 1), the draft, the pipeline's order and arrival, `--prefill_prompt_chunks=1` and `--decode_lane=5`; every value is in the table of 7.3.
- TP4_PRO (from `original_tp_serial2`): the same knobs without the layout, plus `--draft_policy=0 --pipeline_steps=2 --original_wide_experts=0`.
- TP4_EXL3 (from `thin_fixed`): THIN without `--draft_policy`, `--batch_core_once` and `--tp_draft_layers` (owned by category, the CLI and focus): relaxed numerics, the BF16 wire, rows 8 and 6, wide rows 2048, the cone, pipeline depth 2, step graphs, DSpark 5/5, the TC-MoE, MMA, ordered and shard knobs, zero acceptances, the 12700/2200/2700 draft costs.
- TP4_FITQ2 uses four-way expert rotation by layer with the multiple set. Its BATCH menu is below.
- PP4_FITQ2 and PP5_FITQ2 share the pipeline settings for the draft, decode lane and prompt chunks.
  PP4_FITQ2 uses the four CMPs alone.

<a id="axes-sessions-that-fit"></a>

The v0.0.24-beta writing runs on 30 December 2026 used these starts for checkpoint 1214.
For each `_long` layout and the options inserted by its profile see [SERVER_PROFILES.md](SERVER_PROFILES.md#choose-a-recipe).

`/opt/anemone/data_1214` holds `tokenizer.bin` and `model.exl3map` for checkpoint 1214.

| Preset | Sessions of 1,048,576 tokens | Rows per prompt chunk |
| --- | --- | --- |
| Original PP5 | 6 | 1,024 |
| `tp4_fitq2`, 2.60 map | 4 | 2,048 |
| `tp4_fitq2`, 3.25 map | 1 | 2,048 |
| `pp4_fitq2`, 2.60 map | 10 | 1,024 |
| `pp4_fitq2`, 3.25 map | 2 | 2,048 |
| `pp5_fitq2`, 2.60 map | 18 | 1,024 |
| `pp5_fitq2`, 3.25 map | 16 | 1,024 |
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
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 7 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
5. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`
6. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`

</details>

Earlier context sweeps follow. The bracketed figures in the EXL3 table are the previous version's host fit.


| Sessions that fit (16 Nov 2026, v0.0.3-alpha) | 1,048,576 | 524,288 | 262,144 | 131,072 |
|---|---|---|---|---|
| PP5 (production's argv; the plain default serve gives the same) | 5\* | 10\* | 16\* | 22\* |
| PP5 on v0.0.4-alpha (17 Nov 2026; the plain default serve) | 6\* | 10\* | 17\* | 24\* |
| PP5 on v0.0.18-beta (23 Dec 2026; the default serve started at 512K, 256K and 128K, 1M by the same fit) | 6\* | 12\* | 23\* | 40\* |
| TP4_PRO (memory fit; v0.0.9-beta serves at most 1 / 3 / 6 / 6) | 1\* | 3\* | 7\* | 12\* |
| TP4_EXL3, 2.9 bpw map | 1\* | 2\* | 4\* | 7\* |

\* outdated: measured with v0.0.3-alpha on 16 November 2026, v0.0.4-alpha on 17 November 2026 (1017) and v0.0.18-beta on 23 December 2026 (1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded), with 1 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, power limit not recorded) on five-card starts.
- **Host** AMD EPYC 9J14. **Program** v0.0.3-alpha on 16 November 2026, v0.0.4-alpha on 17 November 2026 (1017) and v0.0.18-beta on 23 December 2026 (1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** Default starts, varying `--context_tokens` at `--session_slots=max`. PP5 and TP4_PRO use five cards, TP4_EXL3 four. The TP4_PRO row is a memory fit.

</details>

On v0.0.4-alpha a PP plan sizes its attention-core scratch by a slab and its queries by a span, which leaves 226.25 MiB more for sessions on every PP card (TP plans are unchanged). The engine's placement test at the free memory above gives PP5 6 / 10 / 17 / 24 sessions at 1M / 512K / 256K / 128K; at 256K the 17th session leaves the first card about 7.7 MiB of its budget, so a little less free memory on that card at startup gives 16.\*

\* outdated: measured with v0.0.4-alpha on 17 November 2026 (checkpoint 1017).

Since v0.0.19 TP4_EXL3 rotates its routed experts' chunks by layer
([`--exl3_expert_rotation=3`](#knob-exl3_expert_rotation)), which levels the three narrower ranks' weights, so more
sessions fit, and BATCH keeps up to 32 of them open, 8 in a step: a serve of DeepSeek-V4.1-Flash-1214 on the 2.9 bpw map
(LibertAIDAI, layers 18 to 22 at K2) at the reference machine's free memory, with v0.0.18's counts in brackets; planned
by the host fit (23 Dec 2026), not run on the cards:

| TP4_EXL3, 1214, 2.9 bpw map | 1,048,576 | 524,288 | 262,144 | 131,072 | 65,536 |
|---|---|---|---|---|---|
| static pool (the default) | 2, BATCH (1)\* | 4, BATCH (2, BATCH)\* | 8 (5)\* | 9, BATCH (9)\* | 14, BATCH (14)\* |
| static with `--concurrency=multiple`, BATCH | 2 (1)\* | 4 (2)\* | 7 (3)\* | 12 (6)\* | 18 (8)\* |
| static with `--concurrency=single`, thin steps | 2 (1)\* | 4 (2)\* | 8 (5)\* | 13 (9)\* | 21 (14)\* |
| `--session_pool=elastic`, BATCH | 8 (3, thin)\* | 15 (8)\* | 18 (8)\* | 18 (8)\* | 19 (8)\* |
| elastic with `--concurrency=multiple`, BATCH | 15 (1)\* | 21 (8)\* | 25 (8)\* | 23 (8)\* | 25 (8)\* |
| elastic with `--concurrency=single`, thin steps | 14 (3)\* | 21 (10)\* | 25 (14)\* | 23 (14)\* | 25 (15)\* |

\* outdated: measured with Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214) compared with v0.0.18-beta.

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded). The reference limits on 30 December were 150 W per CMP.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214) compared with v0.0.18-beta.
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_EXL3, LibertAIDAI 2.9 bpw, host fit with `--session_slots=max`. Axis, context and pool as listed.

</details>

The default takes BATCH, whose sessions step together, once it holds a full step of 8, though thin steps hold more: at 8
users those give about half its tok/s or less. It then reads prompts in 2,048-row chunks where 8 fit so; at 1,024 rows, as
`--concurrency=multiple` runs, more fit. The start's lines name both other counts.

Since v0.0.19 a TP4_EXL3 start whose settings do not hold its sessions (at `--session_slots=max`: not one) runs again with
its fit ladder's one rung, `--wide_rows=1024`, where that holds them, instead of being refused: at 1M with
`--exl3_expert_rotation=0` a map with every routed expert at K3 (3.0 bpw) holds one session so on the reference machine
(planned by the host fit, not measured). A prompt longer than a chunk then rounds at 1,024 rows. The default
(concurrency=balanced) at `--session_slots=max` asks BATCH too where thin steps hold no session, and takes it where it
holds at least two sessions and as many as the rung; on the elastic pool a BATCH that fills its step of 8, which step
together, also over a rung of 9 to 11. BATCH reads prompts in 2,048-row chunks only where it holds 8 sessions so, or as
many as at 1,024 rows.\*

\* outdated: measured with Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).

On the elastic pool at `--session_slots=max` the ladder is also weighed where the settings hold few sessions, on
TP4_EXL3: one to three as thin steps, or fewer than 8 where the command asks BATCH itself. A rung that holds
more is taken then, and a start line names both counts.

\* outdated: measured with an earlier release or on an earlier checkpoint. [POWER.md](../../POWER.md) has the four CMP cards at 250 W
beside 150 W.

<a id="axes-original-single-user-decode"></a>

For the original weights, single-user decode is fastest on GPU split TP4_PRO (pipeline depth 2, measured at 1 serving slot): pass `--placement=tp4_pro` (on serve `--session_slots=max` gives 1 session at 1M: TP4_PRO serves at most 1.5M session tokens, RELEASE_NOTES.md's Limits). Without `--placement`, single/decode runs on PP5: the base (its draft is block 7 by the rate policy on 8 rows, v0.0.15) with focus=decode's L4 layout. An explicit `--placement=tp4_pro` with an exact or multiple tuple refuses.

<a id="axes-route-row-basis"></a>

Stage 3 changes 208 rows against the stage-2 tables. Each names its basis in the route envelope (`tools/models/deepseek_v41_flash/cli/axes_route_baseline.json`, `stage3_basis`): 16 are TP4_EXL3 exact (single or unset), the exact-FP32 arm measured on 8 Nov 2026; 8 equal r7c g3 (PP5 single/decode), 64 have the same parsed configuration as their stage-2 recipe (TP4_PRO and TP4_EXL3 single, proved by the host test that pins each omitted raw default), and 120 are unmeasured: every concurrency=balanced row under the owner's rule. Unbounded sessions then change 192 rows (`unbounded_basis: unbounded_defaults`, their stage-3 values under `stage3`, unmeasured until U6): every concurrency=balanced row (the owner's rule is the raw defaults), PP5 single and multiple (no inserted 8 slots) and TP4_EXL3 multiple (8 slots dropped, BATCH only at exactly 8 on serve; up to 8 since 2 Dec 2026, up to 32 since v0.0.19); the raw defaults themselves change the geometry of every row that pins neither. The per-split confirmation (each split's balanced serve booted at the fitted N, a 1M fill per slot, C1..CN against the interim and against `--axes=off`) is not yet measured; the stage 3 GPU gate of 9-10 Nov 2026 compared the stage 3 build with the build before it at 65,536 tokens of context (TP4_EXL3 and TP4_PRO also at C1 at 1M).

### 7.2 Partial selections and explicit overrides

<a id="axes-exl3-complete-tuple"></a>

This complete EXL3 code/balanced/single/decode tuple is accepted on main. It inserts the THIN single set, fixed draft prices (category code) and layer drafting (focus decode); this differs from the explicitly pinned quick start:


```sh
anemone serve --placement=tp4_exl3 --speculative=2 --rows=8 --context_tokens=65536 --category=code --exactness=balanced --concurrency=single --focus=decode tokenizer.bin model.exl3map
```

Check: `axes_c1` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

### 7.3 Pinned tuple map and limits

<a id="axes-tuple-map"></a>

Each non-empty knob set, per GPU split (the generated [AXES.md](../../../tools/models/deepseek_v41_flash/cli/AXES.md) holds every axis value of every split and the complete map). A set taken from a recipe is that recipe without the knobs named after it:

| GPU split / axis value | Knob set and scope | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- |
| PP5 exactness=exact | `original_reference_serial_m1` — the reference recipe is the whole configuration: one session, capacity 512, serial M1; no speculation or batching; concurrency single or unset | PP5 | 1 | 1 |
| PP5 category=code | `--draft_block=7 --draft_positions=7`. Since v0.0.15 the base gives the same depth. | PP5 | default | default |
| PP5 concurrency=multiple | `original_pp_depth8` without `--prefix_reuse` (a measurement-protocol pin) and `--session_slots` (as many as fit) and without its draft (block 5, fixed policy 0), so the base's draft runs (v0.0.15); it yields its layout to focus=decode and focus=prefill; on serve with `--expert_scale_bits=4` | PP5 | 8 (generate 2) | default |
| PP5 focus=ttft | `--prefill_lead_chunks=3` on serve. See [the lead chunk measurements](../../USAGE.md#knob-prefill_lead_chunks). | PP5 | default | default |
| PP5 focus=decode | the L4 layout (layers 8..14 on card 1, 15..21 on card 2) over the base's draft and, on serve, `--decode_lane_hold=100`, a prompt's chunk lets a decode step on its card go first. See [the comparison](#knob-decode_lane_hold). | PP5 | default | default |
| PP5 focus=prefill | `--pipeline_arrival=all --side_copies=large --pipeline_retire=mark` and the Z8 layout (layers 0..3 and 25..27 on card 0, 8..9 and 20..24 on card 1, 14..19 and 28 on card 2, 4..7 and 10..13 on card 3) | PP5 | default | default |
| PP5 exactness=fast | `--attention_pool_fp4=1`: each attention pool entry as the reference's 288-byte FP4 record (lossy, [measurements](#knob-attention_pool_fp4)). under focus=prefill the PR layout (layers 0, 10..13 and 27..28 on card 0, 14..16 and 23..26 on card 1, 4, 17..22 and 29 on card 2, 1..3 and 30..34 on card 3, 5..9 and 35..39 on the PRO) in Z8's place; the base's R5 and the L4 of focus=decode and of the depth-8 recipe stay. | PP5 | default | default |
| TP4_FITQ2 exactness=fast | Read up to 4,096 rows and join the last step. Use `--prefill_fast_math=61` with a sum card or `49` without it. A smaller width skips the join and drops bit 32. Answers can change. | TP4_FITQ2 | default | default |
| PP4_FITQ2 and PP5_FITQ2 fast preset | `--wide_rows=2048 --prefill_fast_math=1`. The fast axis alone does not set these. | PP4_FITQ2 / PP5_FITQ2 | default | default |
| TP4_PRO category=code | `--draft_block=7 --draft_positions=7`, clamped to 5 under focus=decode’s 6 rows | TP4_PRO | default | default |
| PP5 base (no axis flag, and every row's knobs that no set gives) | the shared knobs of PP5's measured routes, read from original_pp_depth8, less the axis-owned knobs, the protocol pins and the raw-default pins (section 7.1); then the base's own settings (v0.0.9-beta): the R5 layout, the draft `--draft_block=7 --draft_positions=7 --draft_sampled_block=5 --draft_policy=2 --draft_base_us=14430 --draft_tail_us=1600 --draft_row_us=1450 --draft_round_steps=2`, `--pipeline_order=diagonal --pipeline_arrival=front`, and on serve `--prefill_prompt_chunks=1` | PP5 | default | default |
| PP5 concurrency=single | `--rows=8`, the base's, since v0.0.15: the base drafts block 7, which 6 rows (r7c g3, the fastest arm with block 5) would hold to block 5 | PP5 | default | default |
| PP4_FITQ2 and PP5_FITQ2 concurrency=single | plain PP5's draft on serve: `--rows=8 --draft_block=7 --draft_positions=7 --draft_sampled_block=5 --draft_policy=2 --draft_base_us=14430 --draft_tail_us=1600 --draft_row_us=1450 --draft_round_steps=2 --draft_session_acceptance=0`, whatever the focus | PP4_FITQ2 / PP5_FITQ2 | default | default |
| PP4_FITQ2 and PP5_FITQ2 concurrency=multiple | On serve with `--pipeline_steps=5`, the default start's, in place of 8, whatever the focus: a step takes several users here (`--pair_users_from=7`, `--lane_pair_users_from=5`), which it does only while more sessions are ready than steps can still leave, so with 8 in flight no two of 7 or 8 users would share one | PP4_FITQ2 / PP5_FITQ2 | default | default |
| TP4_PRO base, and concurrency=single (empty) | `original_tp_serial2` without `--prefix_reuse`, `--session_slots` and its raw-default pins (section 7.1); category=code and focus=decode replace its draft and rows knobs where they give them; the fastest original single-user decode | TP4_PRO | 2 | default |
| TP4_PRO focus=decode | `--draft_policy=1 --draft_session_acceptance=6 --rows=6` | TP4_PRO | default | default |
| TP4_EXL3 base, and concurrency=single (empty) | `thin_fixed` without `--draft_policy`, `--batch_core_once`, `--tp_draft_layers` (owned by category, the CLI and focus) and `--session_slots` | TP4_EXL3 | 2 | default |
| TP4_EXL3 exactness=exact | `exl3_exact_shaping`: exact numerics, the reference order, the FP32 wire, DSpark at 8 rows, one session; exact shaping on quantized weights (not official-exact); concurrency single or unset; NLL/PPL against the relaxed base on the golden corpus pending GPU evidence | TP4_EXL3 | default | 1 |
| concurrency=balanced on every split | 1M context and `--session_slots=max` on serve by default. See [how BATCH is selected](../../USAGE.md#knob-session_slots). | All | default | default |
| TP4_EXL3 concurrency=multiple | `batch_adaptive` without `--draft_policy`, `--batch_core_once`, `--tp_draft_layers`, `--batch_step_us` and `--session_slots`; the CLI gives the rate policy and core 3 on BATCH, and the floor bound keeps `--tp_draft_layers=1`; on serve up to `--session_slots=32`, 8 sessions a step and more of them in turns (max: the fit's count up to 32; measured with `--context_tokens=65536 --session_slots=8`), above it the concurrency=balanced row, which takes this set where BATCH fits at least as many sessions as its thin steps, and 2; serve orders prompts shortest first with concurrent short tails (`--prefill_order=3`) | TP4_EXL3 | 1 | default |
| TP4_EXL3 category=code | `--draft_policy=0`: fixed draft prices (the batch_fixed code gain), no BATCH step menu | TP4_EXL3 | default | default |
| TP4_EXL3 category=prose, structured | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000` (generate `--batch_step_us=19500`), only with concurrency=multiple: the BATCH step menu with the rate policy, as before | TP4_EXL3 | default | default |
| TP4_FITQ2 BATCH | `--exl3_expert_rotation=4` and its own menu `--batch_rows=8,8,8,12,16,24,32,48 --batch_verifiers=1,2,4,4,4,4,8,8` with its own prices, for category=prose and structured too (`--batch_step_us=14300,18800,19700,26300,30500,37400,44000,55500`, the last two estimates); category=code leaves the prices out and drafts at a fixed depth, not measured there | TP4_FITQ2 | default | default |
| TP4_EXL3 focus=decode | `--tp_draft_layers=1` on every concurrency value | TP4_EXL3 | default | default |


## 8. Every knob, grouped by subsystem

DeepSeek-V4.1-Flash's own knobs: an option row in its options part, or an environment variable only its units read. The admission shorthand (G0, T, B, F, D), the source of the defaults and the engine's knobs are in [USAGE.md chapter 8](../../USAGE.md#8-every-knob-grouped-by-subsystem); [USAGE.md chapter 14](../../USAGE.md#14-alphabetical-knob-index) indexes both.

### 8.3. Prefill and chunk planning

<a id="knob-prefill_tail_overlay"></a>

#### `--prefill_tail_overlay`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Overlay tail TC MoE workspace on prefill workspace.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** 320-tail workspace -244 MiB/card; same launches/bits (R&D log, 4 Nov 2026). Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-prefill_tail_sets"></a>

#### `--prefill_tail_sets`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Run tail trunk products over their 64-row groups in one launch.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rk03c 2K prompt -12 ms at320 tail, -15 ms at448; same bits (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-prefill_dead_halves"></a>

#### `--prefill_dead_halves`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0..2. **Default:** 2. **Commands:** generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Trim cone-dead sums; mode two also trims dead copies.

Native help describes the selected path as: `--prefill_dead_halves=0|1|2 (default 2; 1 with the exact plan and the cone: a full program of 256 rows or more leaves the TP sums and gathers of a decoder layer's half whose outputs there the cone never reads (its last row at least 256 less the margin rows before the cone end); 2: and each sum's copies the rows before a half's first such row; the same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this when changing the planned chunk/tail path; compare cold-prefill and TTFT receipts and check the additional prepared-memory cost.

**Precision class:** same bits. **Four-axis mapping:** Category: content independent within supported text/vision gates. Exactness: use the entry's same-bits/order qualification. Concurrency: prepared THIN or BATCH geometry. Focus: prefill and TTFT; memory/decoder pauses interact. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri01 mode1 Fraser -76ms,30K -68ms; joint mode7+pool+dead2 Fraser -117ms/30K -276ms; same bits (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-prefill_row_owners"></a>

#### `--prefill_row_owners`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 0. **Commands:** load, generate, serve; it works in a serve. **Placement:** TP4_FITQ2 with the 2.60 map, four sessions of 1M, `--wide_rows=2048`, step graphs, text only and without the PRO: the usual start of this map.

**What it does.** Long prompts get their first token sooner. In an ordinary chunk of 2,048 rows all four cards work on every row and add up their parts after each product. With 1 a chunk has 8,192 rows and each card computes the attention of its own 2,048 alone. For that it keeps a copy of the other cards' attention weights of layers 0 to 19. The routed experts stay spread over the cards: rows go to them and their results come back while the next layer's attention runs. What is left of the prompt is read in chunks of 4,096 and 3,840 rows, and the last 2,541 tokens as always. A chunk runs in five stages of four layers.

**When to use it.** For a server whose prompts mostly have more than 8,000 tokens. Prompts of up to 6,381 tokens do not use the larger chunks, and short ones take longer than without the switch, because [`--prefill_pairs`](../../USAGE.md#knob-prefill_pairs) stays off. While another session writes, a prompt is read in ordinary chunks too: a larger chunk that has begun is finished, with the other session's steps between its stages, and the rest of the prompt takes ordinary ones. A prompt whose client leaves in the middle of a larger chunk leaves nothing for a later request to reuse, and its text is read anew; without the switch the part already read can be reused.

**Tables on disk.** The four cards read their own rows together and ask for the next chunk's rows ahead of time.
This switch sets the default to four I/O threads per copy, even when a start uses ordinary chunks.
See [how the tables are read](ENGRAM_PLACEMENT.md) for the controls and the fallback when io_uring is refused.

**Memory.** The token embedding moves to page-locked host memory and the cards share the index keys ([`--tp_embedding_in_host`](#knob-tp_embedding_in_host), [`--tp_index_key_shares`](#knob-tp_index_key_shares)), which makes the room for the copies. Where a card still lacks it, the server starts as without the switch. The start's log says `TP prompt fronts ready, 8192 rows in 5 stages` or why they are not. The 3.25 map and the other splits refuse the switch: their cards have no room for the copies. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** none; give it by hand.

**Measured effect.** First token of one cold prompt, four CMP cards at 150 W, 2.60 map, v0.0.27-beta ([how it was measured](../../VALIDATION.md#v0027-beta)).

| Prompt tokens, ms (tok/s) | usual start | with the switch |
| --- | ---: | ---: |
| 4,000 | 1,353 (2,955) | 1,374 (2,910) |
| 8,000 | 1,886 (4,242) | 1,732 (4,618) |
| 16,000 | 3,033 (5,275) | 2,429 (6,587) |
| 32,000 | 5,447 (5,875) | 3,944 (8,113) |
| 60,000 | 9,496 (6,319) | 6,478 (9,262) |


<a id="knob-prefill_row_waits"></a>

#### `--prefill_row_waits`

**Type/range:** unsigned32 decimal scalar; parser 0..2. **Default:** 2. **Commands:** load, generate, serve. **Placement:** TP4_FITQ2 with `--prefill_row_owners=1`; without it nothing changes.

**Mechanics.** When the experts' results go back to the cards that own the rows. With 0 a card sends a quarter of a chunk once all cards have computed it. With 1 a card waits for its own results alone, and the last quarter lies in a range of its own, so that it need not wait for the one before to be read. With 2 the third quarter also goes in two pieces, and the next layer's attention starts between them. The sum still waits for every card.

**Precision class:** same bits. **Four-axis mapping:** none. 0 is for finding a fault.


<a id="knob-prefill_row_heads"></a>

#### `--prefill_row_heads`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_FITQ2 with `--prefill_row_owners=1`; without it nothing changes.

**Mechanics.** With 1 one launch computes two groups of sixteen heads and reads the selected keys and values once for both; with 0 each group has its own launch. The four output products and the order in which they are added stay.

**Precision class:** same bits. **Four-axis mapping:** none. 0 is for finding a fault.


### 8.4. Decode and scheduling

<a id="knob-batch_context_slabs"></a>

#### `--batch_context_slabs`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** generate, serve. **Placement:** EXL3 BATCH or the separately constrained original_batch pilot.

**Mechanics.** Process BATCH draft context in THIN-sized eight-row slabs.

**Use and interactions.** Nonzero requires batch_rows. Admission: G0; T; B; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-batch_thin_bits"></a>

#### `--batch_thin_bits`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** Use THIN numerical splits in BATCH trunk/head/TC-MoE products.

Native help describes the selected path as: `--batch_thin_bits=0|1 (default 1; a BATCH program's rows the thin steps' bits: trunk_mma thin splits, head split 4, TC MoE short forms)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T; B.

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** order-changing. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-batch_tc_paired"></a>

#### `--batch_tc_paired`

**Type/range:** unsigned32 decimal scalar; parser 0..64; semantic values: 0..64. **Default:** 0. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** Pair TC MoE short forms from this many BATCH rows; zero disables pairing.

Native help describes the selected path as: `--batch_tc_paired=0..64 (default 0; with it, BATCH steps of so many rows or more: the TC MoE's short forms two K slices a warp item, the same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T; B.

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rj01_card all compared forms identical; paired48 I640 +8.2us/call,I512 +18.4us; all tested sizes slower, kept off (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with a development build on 4 November 2026 (checkpoint 1017).


<a id="knob-batch_row_sets"></a>

#### `--batch_row_sets`

**Type/range:** unsigned32 decimal scalar; parser 0..24; semantic values: 0,8,16,24. **Default:** 0. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** Use trunk-product row sets above the grouped-row threshold.

Native help describes the selected path as: `--batch_row_sets=0|8|16|24 (default 0; a BATCH step above --batch_grouped_rows: trunk products by the 1-8-row forms in sets of so many rows, the same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Must be a multiple of8; used above batch_grouped_rows. Admission: G0; T; B.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rj02s same bits; six-shape48-row total r16/r24/r8 284.7/298.0/330.8us versus192.5us _64+reduce; all slower, kept off (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with a development build on 4 November 2026 (checkpoint 1017).


<a id="knob-batch_core_once"></a>

#### `--batch_core_once`

**Type/range:** unsigned32 decimal scalar; parser 0..3; semantic values: 0..3. **Default:** PP5/TP4_PRO and other original placements: 2; TP4_EXL3 THIN: 3. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** Compute BATCH attention core once; mode2 adds window writes and mode3 pools/deferred slots.

Native help describes the selected path as: `--batch_core_once=0..3 (default 3 for tp4_exl3, 2 elsewhere; 3: pools and deferred slots; a BATCH step's core and window once over its slabs; 1: the core alone; 0: a slab at a time; the same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Accepts0..3. main 39980 omitted EXL3 CLI default3 is active on eligible BATCH; other placements retain2, API description0 is separate. Explicit S code/balanced/multiple/decode selects3; other recorded S BATCH recipes retain2. S10/e4c188e fixed/core3 versus RATE2/core2 full matrix and selected8/256 pass: C8code469.537/432.990, prose382.997/450.231, structured787.722/787.726tok/s. Multiple knobs differ, so these are recipe observations, not an isolated core gain; own CPU compilation overlaps part of decode. Same24 isolated mixed core2/3 text gates pass112cross/96self with code/prose C8task-geometric+0.529%/+1.115%. N actual26 code267.308/298.437/379.376/472.154 is cross-binary. Dedicated reference/safety proofs retain their epochs. See axes.json and R&D logs of 5 Nov 2026. Admission: G0; T; B.\*

\* outdated: measured with the development builds identified above (5 November 2026, checkpoint 1017).

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. Shipped resolver writes: `batch_fixed`: `3` (all/generate); `batch_adaptive`: `2` (all/generate); `batch_session`: `2` (all/generate); `thin_fixed`: `2` (all/generate); `batch_compromise`: `2` (all/generate); `thin_full_layers`: `2` (all/generate).

**Measured effect.** rj03p BATCH48 grouped48: 43.63 -> 43.02/42.41 ms at1/2 (-1.4/-2.8%), same bits; gsj06a 84/84 texts, 24..48-row programs -2.1..-4.3% (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-batch_grouped_rows"></a>

#### `--batch_grouped_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..48; semantic values: 0..48. **Default:** 16. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** Use grouped THIN trunk forms through this BATCH row count.

Native help describes the selected path as: `--batch_grouped_rows=0..48 (default 16; with it, a BATCH step of 9 to so many rows: trunk products by the 1-8-row forms over its row groups of 8, one launch, the same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T; B.

Use this within the named subsystem and retain a startup/result receipt when changing it.

**Precision class:** same bits. **Four-axis mapping:** Category: workload mix dependent. Exactness: cold-plan/row-form invariance required for a same-bits claim. Concurrency: single or multiple as admitted. Focus: decode, TTFT and prefill tradeoff. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rj03p BATCH48 grouped16 38.44 versus grouped48 43.63 ms (-11.9%); same bits (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


### 8.5. Draft and speculative policy

<a id="knob-tp_draft_shards"></a>

#### `--tp_draft_shards`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Shard draft head, Markov projection and sampler with the target head.

**Use and interactions.** Requires tp_head_shards=1; with batch_draft_rows also batch_wide_head=1 (without draft_layers the result card shares the batched draft's final rows and every rank verifies and cuts them itself). Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** See the [earlier draft comparisons](../../HISTORY.md#v0011-beta-development-builds-57-december-2026-checkpoint-1017). Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_draft_layers"></a>

#### `--tp_draft_layers`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0; 1 with `--focus=decode` and in the `--concurrency=multiple` sets of the TP4 splits of a map. **Commands:** load, generate, serve. **Placement:** the TP4 splits of a map, THIN/BATCH.

**Mechanics.** Tensor-parallelize the draft model's three layers.

**Use and interactions.** Requires a TP4 split of a map, BF16 wire, draft shards and replicated_embedding; BATCH additionally draft_rows and wide_head. Admission: G0; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `0` (all/generate); `batch_compromise`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** Measured S06/d71cd05 trueTHIN at65536, changing only layers0->1 with wide2048/pipeline2: code230.959->258.683(+12.0%), prose158.954->163.601(+2.9%), structured330.108->335.422(+1.6%)tok/s; selected8/256 and15MiaAI signatures pass. Cold3909->3904tok/s; Fraser median1379.40->1385.25ms(+5.85), worst1395.10->1390.00ms(-5.10). Strict zero-margin median gate fails; no balanced promotion or1M extrapolation. FreshTHIN mixed112self/96cross signatures pass; native decode during incomplete prefill is not observed. S10 same-source pair scheduled. Earlier probe07 5-10%C4/C8 andengab21 20.54->20.46ms remain different joint epochs (R&D log and the GNmac port's gap analysis, 2 Nov 2026; S evidence/gxf_s06_single_tp_draft_decode_summary_v1.json). S xf18 matched frozenS10/e4c188e trueTHIN2048/pipeline2 at65K: layers0->1 code230.347->258.344tok/s(+12.15%),prose158.591->163.744,structured332.793->338.442; Fraser median/worst1381.35/1390.70->1384.35/1393.90ms, strict no-worse FAIL. Full selected8/256 and15MiaAI signatures per arm pass; minfree3181->823MiB. Only code/balanced/single/decode selects1; balanced focus keeps0. No layer1 1M fit or full-logit/all-width identity inference (evidence/gxf_s10_single_layers0_strict_xf18_v1.json; layers1 counterpart).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (2 November 2026, checkpoint 1017).


<a id="knob-batch_draft_rows"></a>

#### `--batch_draft_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** Batch verifier draft rows into the BATCH program.

**Use and interactions.** Nonzero requires batch_rows; with draft_shards it requires batch_wide_head (without draft_layers the result card shares the batched draft's final rows and every rank verifies and cuts them itself). Admission: G0; B; D.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `batch_compromise`: `1` (all/generate).

**Measured effect.** Unmeasured isolated effect. With draft_shards and no draft_layers: `--tp_draft_shards`'s evidence (7 Dec 2026). Axis mapping: every TP4 BATCH row (the concurrency=multiple sets) gives 1. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-batch_wide_head"></a>

#### `--batch_wide_head`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** One launch of the wide head works out the logits of every row of a BATCH step, into an area that keeps
them until the next step. With 0 the head runs a slab of eight rows at a time, and each slab's logits take the place of
the last one's.

**Answers held to a format or to their tools** need those rows ([USAGE.md](../../USAGE.md#json-answers)): with 0 the
server refuses them with 400. A token that does not fit is drawn again from its row before the next step begins, and
the other sessions of the step wait for it. Measured on 24 December 2026, eight sessions of 128K, four of them held, on
a busy machine: such a token took 2.5 ms on average, the reading of its row included, on TP4_EXL3 (2.9 bpw map, 97
tokens). How many there are depends on the prompt.\*

\* outdated: measured with the development builds identified above (24 December 2026, checkpoint 1214).
`constraint_redraw_ms` in `GET /v1/anemone/stats` is this time on a server of your own.

**Use and interactions.** With tp_head_mma=1 and batch_thin_bits=0, wide and per-slab heads use different split geometry. Nonzero requires BATCH; no isolated speed or quality claim (ds41f_program_head.c). Admission: G0; T; B.

**Precision class:** order-changing; same bits with batch_thin_bits=1 in the retained recipe. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `batch_compromise`: `1` (all/generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-batch_draft_slots_head"></a>

#### `--batch_draft_slots_head`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** Run one verifier's draft head across eight slots at each position.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; B; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-draft_bf16_rows"></a>

#### `--draft_bf16_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Use BF16 rows for draft attention products.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** gsj10/12 versus07/08: prose C1 +2.6%, C8 -1.7%; code C1 -0.65%, C2 -2.5%; draft-only, 126/126 texts (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-batch_draft_wide"></a>

#### `--batch_draft_wide`

**Type/range:** unsigned32 decimal scalar; parser 0..3; semantic values: 0..3. **Default:** 3. **Commands:** generate, serve. **Placement:** TP4_EXL3 BATCH.

**Mechanics.** Widen draft work: one sums/posts, two products, three cores.

Native help describes the selected path as: `--batch_draft_wide=0..3 (default 3; a batched draft's sums and posts, 2: and products, over all its rows at once, same bits (no TP draft layers: drafts only); 3: and cores, whole blocks, drafts only)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; B; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** gsl05l3 level3 codeC8 641.6tok/s, proseC2/C4/C8 280.9/437.6/496.4; fixed-target texts retained; level3 became default after rl08 refs/window (R&D log, 4 Nov 2026). Joint epoch; isolated percentage not inferred.\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-draft_bf16_operands"></a>

#### `--draft_bf16_operands`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** generate/serve with corresponding drafter; all placements where admitted.

**Mechanics.** Use BF16 operands for class-80 draft quantized products.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; D.

Use this in a controlled proposal/verification experiment; retain a fixed-policy baseline and compare selected target logits as well as acceptance and rate.

**Precision class:** draft-only with target-bit invariance across verification widths/forms; conditional order-changing otherwise. **Four-axis mapping:** Category: workload/acceptance dependent. Exactness: draft-only only with target-width/form invariance; otherwise order-changing. Concurrency: THIN/single and/or BATCH/multiple as admitted. Focus: decode economics; scheduling can affect TTFT/prefill. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** gsl03e serving proseC1 +0.1%, no BATCH win; THIN generate +5.9% in scoped probe, draft-only (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


### 8.6. Attention, index and Engram

<a id="knob-tp_attention_owner"></a>

#### `--tp_attention_owner`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** exact original TP4_PRO, FP32 wire.

**Mechanics.** Keep experimental TP4 attention state on its owning rank.

**Use and interactions.** Nonzero requires original TP4_PRO, numerics=exact and FP32 wire; other placements refuse it at startup. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_exact_dense"></a>

#### `--tp_exact_dense`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use exact output-sharded attention dense products on the FP32 EXL3 recipe.

**Use and interactions.** Active only TP4_EXL3 with FP32 wire; ignored on BF16/other placements. Admission: G0; T.

**Precision class:** same bits (FP32 exact recipe). **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** xdense01: same-bits exact dense shards; isolated whole-workload speed unmeasured (R&D log, 2 Nov 2026). Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_gather_balance"></a>

#### `--tp_gather_balance`

**Type/range:** unsigned32 decimal scalar; parser 0..3; semantic values: 0 off;1 all chunk gathers;2 wide only;3 weighted by rank width. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Assign chunk index/router work to narrower expert ranks (four policies).

Native help describes the selected path as: `--tp_gather_balance=0..3 (default 0; tp4_exl3: a chunk's index scans and router rows by the 512-column expert ranks alone, the same bits; 2: wide steps' alone; 3: the 640-column ranks 3/16 each, the 512-column ones the rest)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to test the named state/index work reduction; check live positions, row geometry and canonical state equality.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rc04 mode1 Fraser1.857 ->1.914s (+3.1%, slower), IDENTICAL; ri05 mode3 30K8.488 ->8.598s (+110ms), identical (R&D logs, 2-4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (2–4 November 2026, checkpoint 1017).


<a id="knob-tp_pool_chunk"></a>

#### `--tp_pool_chunk`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Prepare pooled entries/keys before chunk-slab scans.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to test the named state/index work reduction; check live positions, row geometry and canonical state equality.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rc02ab 30K prefill 9.828 -> 9.430 s; same bits (R&D log, 2 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (2 November 2026, checkpoint 1017).


<a id="knob-tp_pool_gather"></a>

#### `--tp_pool_gather`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Partition pooled-source compressor rows over ranks and gather results.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to test the named state/index work reduction; check live positions, row geometry and canonical state equality.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri01 same bits; standalone speed unmeasured (R&D log, 4 Nov 2026). Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_router_first_whole"></a>

#### `--tp_router_first_whole`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Compute first-half router rows on every rank without gathering.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to test the named state/index work reduction; check live positions, row geometry and canonical state equality.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri01 with joint/dead/pool:30K +54ms, Fraser neutral; identical, kept off (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-tp_router_gather_rows"></a>

#### `--tp_router_gather_rows`

**Type/range:** unsigned32 decimal scalar, 32..4096 on TP4_FITQ2 and 32..2048 elsewhere. **Default:** 4096 with a sum card, otherwise 2048 on TP4_FITQ2 and 1024 elsewhere. **Commands:** load, generate, serve, capture. **Placement:** TP4 split-pipeline wide programs.

**Mechanics.** At N rows per half or more, each rank scores one quarter and gathers the rest. Below N, each rank computes every score. Both use the same arithmetic.

**Use and interactions.** On TP4_FITQ2 at 2,048 rows the 1,024-row halves score locally, leaving the peer queue free for the other half's sum. The previous threshold was 1024. Halves of 512 rows score locally at both thresholds. With a sum card, the halves of a 4,096-row step also score locally. Explicit values take precedence.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads. Exactness: same bits on every recipe. Concurrency: wide (prefill) programs only. Focus: prefill. No axis value sets it.

**Measured effect.** TP4_FITQ2 2.60, 1M, 29 Dec 2026, two starts each, 59,971 tokens in 10,119 ms at 2048 and 11,207 ms at 1024, identical texts. pf29 (TP4_EXL3): 512-row halves +0.9 %, 1,024-row halves -1.1 %, hence the 1,024 default.\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with a development build for v0.0.24-beta on 29 December 2026 (checkpoint 1214) and the older EXL3 build `pf29` (1017, date not recorded).


<a id="knob-tp_queries_piece"></a>

#### `--tp_queries_piece`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Project wide-program queries by piece alongside wq_b.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to test the named state/index work reduction; check live positions, row geometry and canonical state equality.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri05 30K prompt -77 ms; same bits (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-tp_index_span"></a>

#### `--tp_index_span`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Scan/select a span of chunk index rows per launch. A span's scores lie in the attention core's scratch, which the core of the same rows writes only behind them, so they take no memory of their own. With chunks of 1,024 rows or more (`--wide_rows`) a launch takes 64 rows at every context limit, with 512-row chunks 32 at 1M. Until v0.0.18 a card kept 32 MiB for the scores, which held 56 rows at 256K, 24 at 512K and 8 at 1M. Below about 205 rows of `--wide_rows` the scratch is smaller than that: with 128 a launch takes 56 rows at 128K, 32 at 256K and 16 at 512K (before: 64, 56 and 24), with 64 it takes 24, 16 and 8; the same bits in more launches. From 256 rows up no launch takes fewer than before.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to test the named state/index work reduction; check live positions, row geometry and canonical state equality.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** TP4_EXL3 with DeepSeek-V4.1-Flash-1214's 2.9 bpw map, one session, chunks of 2,048 rows, a cold prompt of 50K tokens alone (23 Dec 2026, medians of ten prompts in two starts, in brackets v0.0.18's executable in the same window): at a context limit of 1M 12.59 s [12.88 s], at 512K 12.59 s [12.60 s]; decode within 0.3 %, the eight texts at T=0 equal. The capture on long54even (6,853 positions) equals v0.0.18's in every logit on that map. ri05 30K prompt -51 ms; same bits (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214) and the 4 November 2026 EXL3 build (1017).


<a id="knob-tp_core_compact_halves"></a>

#### `--tp_core_compact_halves`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Write split-half core results into compact wo_a rows.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to test the named state/index work reduction; check live positions, row geometry and canonical state equality.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri06 -9/-11 ms on prompt controls; same bits (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-tp_chunk_core"></a>

#### `--tp_chunk_core`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Run a chunk's attention core over the whole chunk.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to test the named state/index work reduction; check live positions, row geometry and canonical state equality.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** pf16 30K prefill18.93 ->17.80 s; same bits (GAP_ANALYSIS.md).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).


<a id="knob-tp_core_heads"></a>

#### `--tp_core_heads`

**Type/range:** unsigned32 decimal scalar; parser 0..64; semantic values: 0,8,..64. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Limit attention-core heads per block; zero uses the measured rule.

Native help describes the selected path as: `--tp_core_heads=0|8|16 (default 0; the attention core's blocks of at most so many heads, the same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Must be a multiple of8; zero chooses per-shape policy. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rj03p THIN C1 20.23 -> 20.22 ms at8 (-0.05%, noise), same bits (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-attention_pool_fp4"></a>

#### `--attention_pool_fp4`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 FP16 pool entries; 1 the reference's FP4 records. **Default:** 0; 1 on every PP5 row of `--exactness=fast`. **Commands:** load, generate, serve. **Placement:** PP5, TP4_EXL3 and TP4_FITQ2, with the reference order (`--linear_order=1`) on the cards' own arithmetic.

**Mechanics.** Store each attention pool entry (the compressed key-value rows the indexer selects from) as the reference stores it: the E2M1 codes of its 512 dims, two a byte, then an E4M3 scale per 16 dims, 288 bytes in place of 1,024 bytes of FP16, rounded as the reference's `official_fp4_row` rounds them (an E4M3 scale from the group's largest magnitude, E2M1 to nearest, a tie to even). The attention core turns each record back into FP16 exactly, so every later step is the FP16 kernels'. The window ring stays FP16; the index keys are [`--index_keys_fp4`](#knob-index_keys_fp4)'s. The plan sizes the pools, the session ranges, the hand-offs of new entries and the fit by the format, so `--session_slots=max` holds about twice the sessions at a context. On a TP4 split every rank holds each session's whole state: at 1M 1,532 MiB a card in place of 3,372.

**Use and interactions.** Refused, named, on TP4_PRO and the TP2 splits, with `--linear_order=0`, with `--pro_emulation=1` and with `--official_reference=1`. Session snapshots and prefix reuse keep the two formats apart: a pool range's bytes are part of a snapshot's identity. Admission: G0.

**Precision class:** lossy. **Four-axis mapping:** exactness=fast on PP5 (with the PR layout under focus=prefill); no other axis value inserts it.

**Measured effect.** The rounding equals the reference's `official_fp4_row` on 42 million values (sm_80 and sm_120a, `tools/models/deepseek_v41_flash/measure/fp4_rounding_check.cu`). Quality, PP5 with 6 rows: the 435-case golden corpus (66,409 positions) against FP16 pools dNLL +0.00029 (standard error 0.00050), at noise; at 1M context, the next 2,048 true tokens of five documents (8,704 positions) +0.0044 nats a token (about +0.4 % perplexity), so it is lossy and belongs to exactness=fast alone. Sessions of 1M on PP5: R5 12 (6 with FP16 pools), L4 at pipeline depth 8 12, PR 8. Speed, measured on an R&D build of v0.0.10-beta, PP5 at 1M context with --session_slots=max, one run an arm, 2 Dec 2026, v0.0.9-beta's release executable in the same window: v0.0.9-beta's default 6 sessions; 256K 4,765, 4 x 128K 4,760, 1M 4,342 tok/s; 1M decode 87.0 tok/s; Fraser C1 170.3, C4 427.7, C6 440.4 tok/s, and again at the window's end 6 sessions; 256K 4,743, 4 x 128K 4,753, 1M 4,350 tok/s; 1M decode 89.3 tok/s; Fraser C1 179.5, C4 423.3, C6 445.0 tok/s; R5 with the records 12 sessions; 256K 4,447, 4 x 128K 4,424, 1M 4,088 tok/s; 1M decode 86.2 tok/s; Fraser C1 165.0, C4 411.7, C6 438.1, C12 457.1 tok/s; P12 (layers 0..4 and 24..25 on card 0, 5..8, 20..21 and 28 on card 1, 14..18 and 26..27 on card 2, 9..13, 19 and 22..23 on card 3, 29..39 on the PRO) in R5's place 12 sessions; 256K 5,429, 4 x 128K 5,167, 1M 5,167 tok/s; 1M decode 89.3 tok/s; Fraser C1 161.8, C4 346.4, C6 353.3, C12 351.9 tok/s: C4, C6 and C12 15-23 % below R5's and a geometric mean of 0.995 over the nine cells, so the base keeps R5 (the owner's rule: no cell worse beyond noise, else the better geometric mean); PR with the records and focus=prefill's schedule 8 sessions; 256K 6,616, 4 x 128K 6,348, 1M 6,575 tok/s; 1M decode 84.7 tok/s; Fraser C1 164.7, C4 351.3, C6 407.8, C8 414.1 tok/s; L4 with the records at pipeline depth 8 12 sessions; 256K 4,037, 4 x 128K 4,138, 1M 3,460 tok/s; 1M decode 76.9 tok/s; Fraser C1 174.9, C4 445.9, C6 445.7, C8 465.9, C12 463.3 tok/s; P12 there 12 sessions; 256K 5,478, 4 x 128K 5,242, 1M 5,228 tok/s; 1M decode 76.3 tok/s; Fraser C1 175.2, C4 358.3, C6 351.6, C8 355.5, C12 352.7 tok/s; v0.0.9-beta's concurrency=multiple 6 sessions; 256K 4,331, 4 x 128K 4,463, 1M 3,676 tok/s; 1M decode 75.8 tok/s; Fraser C1 173.2, C4 448.8, C6 448.0, C8 390.8 tok/s: L4 keeps the best aggregate at C6, C8 and the most sessions with C1 at v0.0.9-beta's, so concurrency=multiple keeps it. Each records arm found a 1M needle set (5 of 5) in its highest session beside the other sessions' Fraser streams.\* Source: `source/models/deepseek_v41_flash/attention/ds41f_attention_state.cu`, `ds41f_attention_core.cu` and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.10-beta on 2 December 2026 (checkpoint 1017).


<a id="knob-index_keys_fp4"></a>

#### `--index_keys_fp4`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 FP16 index keys; 1 their FP4 records. **Default:** 0. **Commands:** load, generate, serve. **Placement:** PP5, TP4_EXL3 and TP4_FITQ2.

**Mechanics.** An index key is the 128 values that an attention layer's index queries are scored against to select pool entries. With the knob a key takes 68 bytes in place of 256 bytes of FP16: the E2M1 codes of its 128 dims, two a byte, then a power of two for each 32 dims (from the group's largest magnitude, at least 2^-14), which is how the reference rounds its index keys; the index queries are rounded alike and kept as FP16. The index scan turns each tile of 8 keys back into FP16 while the products of the tile before run, and scores as with FP16 keys. The plan sizes the keys, the session ranges, the hand-offs of new keys and the fit by the format: at 1M a session's keys take 170 MiB a copy in place of 640, so up to 470 MiB less a session on a card.

**Use and interactions.** It changes results slightly: now and then another pool entry is selected. Its purpose is one more session at a long context where the cards just miss it; it goes together with `--attention_pool_fp4=1`. Refused, named, on TP4_PRO, PP4_FITQ2, PP5_FITQ2 and the TP2 splits, and with `--official_reference=1`. Session files and prefix reuse keep the two formats apart: a key range's bytes are part of a session's identity. Admission: G0.

**Precision class:** lossy. **Four-axis mapping:** none; no axis value inserts it.

**Measured effect.** PP5 with the original weights at 1M a session (22 Dec 2026, FP16 keys against the records): `--session_slots=max` holds 7 sessions, not 6; one session decodes 105.3 tok/s, not 105.5, behind a prompt of 395,881 tokens and 112.3, not 112.6, behind a short one (means of three answers of 400 tokens at temperature 0); a cold prompt of 395,868 tokens has its first token after 70.62 s, not 69.74. The three answers behind the long prompt differ from those with FP16 keys, those of the short prompts do not: answers in long sessions differ. Quality on PP5 with the original weights (22 Dec 2026, teacher-forced, 6 rows a step), the records against FP16 keys, on long54even (prompts of 2,050 to 27,900 tokens, 6,853 positions) and long54 (2,049 to 27,901, 6,751): mean KL 0.0119 and 0.0124 nats, the same most likely token at 96.73 and 96.65 % of the positions, KL over 1 nat at one position in each set, another most likely token where the reference's has a probability of at least 0.90 at none, NLL 0.3255 to 0.3381 and 0.3227 to 0.3366. The reference of both sets is PP5 itself with FP16 keys, and the NLL is that of its own tokens, so every change counts against the records.\* Source: `source/models/deepseek_v41_flash/indexer/ds41f_index_scan.cu`, `source/models/deepseek_v41_flash/attention/ds41f_attention_state.cu` and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).


### 8.7. MoE and expert products

<a id="knob-exl3_expert_parts"></a>

#### `--exl3_expert_parts`

**Type/range:** unsigned32 decimal scalar; parser 4..8; semantic values: 4 or8. **Default:** 4. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Choose four reference or eight alternate expert product parts.

Native help describes the selected path as: `--exl3_expert_parts=4|8 (default 4; tp4_exl3 uses four CMPs, exact wire by default; 8 requires relaxed/fast numerics)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Only4 or8;8 requires TP4_EXL3, numerics relaxed/fast, reference CMP order and FP32 wire. Admission: G0; T.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-exl3_fast_products"></a>

#### `--exl3_fast_products`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use wide-kernel EXL3 products instead of the retained chain.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this only in the corresponding product family; compare numerical records and whole-request performance, not only a single kernel timer.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-exl3_wide_entry"></a>

#### `--exl3_wide_entry`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Run each chunk's EXL3 experts once over the full chunk.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this only in the corresponding product family; compare numerical records and whole-request performance, not only a single kernel timer.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-exl3_tc_moe"></a>

#### `--exl3_tc_moe`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use GNmac-style tensor-core EXL3 routed MoE products.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this only in the corresponding product family; compare numerical records and whole-request performance, not only a single kernel timer.

**Precision class:** precision up (hi/lo operands); changed sums. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** tcmoe02 matches GNmac/Curtis at6/12/36/43/48/64 rows;48-row I6401490 versus1544us. engab03 joint TC-MoE+head:163.4 versus138.6 tok/s; only11/256 target tokens agree with old recipe (GAP_ANALYSIS.md).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).


<a id="knob-exl3_tc_product_blocks"></a>

#### `--exl3_tc_product_blocks`

**Type/range:** unsigned32 decimal scalar; parser 0..592; semantic values: 0..592. **Default:** 0. **Commands:** load, generate, serve. **Placement:** effective EXL3 TC-MoE THIN/BATCH product path; FULL/WIDE unchanged; no extra placement gate.

**Mechanics.** Override the two EXL3 TC-MoE product grids in THIN/BATCH programs.

Native help describes the selected path as: `--exl3_tc_product_blocks=0..592 (default 0: decode TC products use 148 blocks; same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Parser accepts0..592 for load/generate/serve, with no extra placement gate. Zero retains the existing148-block grid; positive values replace only gate/up and down grid[0] in eligible EXL3 TC-MoE THIN/BATCH programs. FULL/WIDE grids and each item's arithmetic/owners/folds remain unchanged; inert outside that prepared path. Same-bits geometry control. Current axes leave0; nonzero is a raw tuning override, not an automatically selected faster form (S main.c:751; model_v41_program.c:2935). Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `0` (all/generate); `batch_adaptive`: `0` (all/generate); `batch_session`: `0` (all/generate); `thin_fixed`: `0` (all/generate); `batch_compromise`: `0` (all/generate); `thin_full_layers`: `0` (all/generate).

**Measured effect.** N xd06 fixed5 BATCH8/one-verifier pilot at 150 W: grids148/74/222/296 give structured318.94/279.34/322.29/323.94, code245.93/212.46/245.48/247.53 and prose156.35/134.60/156.36/157.53 tok/s. All400/95/400 selected records agree. This is an inherited pilot, not a native180W/full-serving or fresh S measurement. main 242e6ef merges the selector with default0 (retained148-block grid); no axis selects a nonzero override (packet R&D log, 4 Nov 2026 19:56; source model_v41_program.c:2935).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-exl3_expert_rotation"></a>

#### `--exl3_expert_rotation`

**Type/range:** unsigned32 decimal scalar; parser 0..4; semantic values: 0 fixed chunks;1 four-way rotation;2 three-way rotation;3 three-way rotation by layer;4 four-way rotation by layer. **Default:** 3 on TP4_EXL3 outside the exact recipe, with the BF16 wire, `--exl3_tc_moe=1` and four expert parts (since v0.0.19); 4 in TP4_FITQ2's set for several users; else 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 and TP4_FITQ2, THIN/BATCH.

**Mechanics.** Rotate the routed experts' TC chunks across four ranks or three non-head ranks, per expert (1, 2) or per layer (3, and 4: level with --tp_draft_layers=1).

Native help describes the selected path as: `--exl3_expert_rotation=0|1|2|3|4 (default 3 on tp4_exl3 outside the exact recipe, with the BF16 wire, --exl3_tc_moe=1 and 4 expert parts; 4 in tp4_fitq2's set for several users; else 0; with --exl3_tc_moe=1: 1 rank r of layer L holds chunk (r + L + e) % 4 of expert e (Morrow's); 2 rank 0 chunk 0, ranks 1-3 three ways; 3 three ways by layer, each layer one width a rank; 4 four ways by layer, the ranks level with --tp_draft_layers=1: other TP order-changing)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Nonzero requires TP4_EXL3's engine (TP4_EXL3 or TP4_FITQ2), BF16 wire, TC MoE and four expert parts. TP4_FITQ2 takes 0, 3 and 4 alone: 1 and 2 mix slices of 512 and 640 columns in one layer. Under the four-way rotation (1) with `--tp_draft_layers=1` the odd layers the rotation leaves take the chunk of the rank pair's other rank (the alternation), so the narrow ranks also hold 640-column chunks of some layers; without the draft's layers on every rank, and under the three-way rotation (2), they keep each rank's own chunk. The three-way rotation by layer (3) gives rank 0 chunk 0 and ranks 1 to 3 one chunk for every expert of a target layer, whatever the layer's format, moving a chunk a layer: a layer's experts stay one call of one width, and the three ranks' weights balance over the layers. The four-way rotation by layer (4) moves every rank's chunk by a chunk a layer, rank 0's too, so with the draft's layers on every rank the four cards hold as much as each other. TP4_FITQ2's set for several users has it: the default start then reads prompts in chunks of 2,048 rows where the cards hold as many sessions so as at 1,024, else of 1,024; `--concurrency=multiple` by hand reads 1,024 (`--wide_rows=2048` beside it: 2,048). `--concurrency=multiple --exl3_expert_rotation=3 --tp_draft_layers=0` is the form with 3; its answers are not bit-identical. Startup prints which. Admission: G0; T.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. TP4_FITQ2's multiple set gives 4. TP4_EXL3 runs every row but the exact one with 3, thin steps and BATCH; a command whose wire, tensor-core MoE or expert parts rule it out runs with 0, as before.

**Measured effect.** rb02 rotation2 about1%30K gain with changed numerics; rotation1 OOM on old57.9GB/card recipe. Not a current fit guarantee (R&D logs, 2-3 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (2–3 November 2026, checkpoint 1017).


<a id="knob-tp_router_mma"></a>

#### `--tp_router_mma`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0 dense;1 BATCH router MMA;2 also prefill routers. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use split-K tensor-core BATCH router products (two alternate modes).

Native help describes the selected path as: `--tp_router_mma=0|1|2 (default 0; 2: prefill steps' routers too; tp4_exl3 BF16 recipe: a BATCH step's router (9-64 rows) by split-K BF16 tensor-core MMAs and a fixed-order reduce, GNmac's router class; another order than the dense one)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this only in the corresponding product family; compare numerical records and whole-request performance, not only a single kernel timer.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** dense02 48-row router60.4 ->25.6us, maxscore-relative error6e-7 (other order-changing); rb02 mode2 about1% 30K gain in old joint recipe (GAP_ANALYSIS.md).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).


<a id="knob-exl3_tcp_two_blocks"></a>

#### `--exl3_tcp_two_blocks`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Launch prefill TC MoE products at two blocks per multiprocessor.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this only in the corresponding product family; compare numerical records and whole-request performance, not only a single kernel timer.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri03 2048-row product call -15%, Fraser first token -17 ms; same bits (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-exl3_tc_form"></a>

#### `--exl3_tc_form`

On TP4_EXL3 the default is 0, FP16. The INT8 decode forms do not select a FITQ 2.0 expert kernel.
The prefill operand switch for an EXL3 mul1 map is [`--exl3_prefill_form`](#knob-exl3_prefill_form).

<a id="knob-fitq_shared_operand_rows"></a>
<a id="knob-fitq_layer_input_scales"></a>
<a id="knob-fitq_decode_k_order"></a>
<a id="knob-fitq_decode_two_blocks"></a>
<a id="knob-fitq_decode_pointer_passes"></a>
<a id="knob-fitq_decode_lean_items"></a>
<a id="knob-fitq_decode_activate_ahead"></a>
<a id="knob-fitq_prefill_form"></a>
<a id="knob-fitq_prefill_row_sums"></a>
<a id="knob-fitq_decode_integer_sums"></a>
<a id="knob-fitq_decode_half_activation"></a>
<a id="knob-fitq_decode_down_stash"></a>
<a id="knob-a4nx_decode_pointer_steps"></a>

The [knob catalogue](../../../tools/cli/KNOBS.md) lists the switches for older expert formats.
The TP4_FITQ2 resolver inserts `--fitq_decode_integer_sums=5` when `--exactness=fast` and
`--category=code` are both selected. That option includes a design from [ashhart's TensorFold](https://github.com/ashhart/TensorFold). The older products' measurements do not apply to a FITQ 2.0 folder.
The [fast presets](../../PRESETS.md#what-fast-switches) leave the category at balanced.

<a id="knob-exl3_prefill_form"></a>

#### `--exl3_prefill_form`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 FP16 operands, 1 I8X2 (two INT8 planes a value). **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH with `--exl3_tc_moe=1` on a map's mul1 layers whose experts are one width a rank (`--exl3_expert_rotation` 0, 3 or 4); other layers and maps never read it.

**Mechanics.** With 1 the prefill TC MoE's operand launches write each gate/up row and each down row as the decode's I8X2 bytes: q = rint(127 v / peak) and q2 = rint(254 (127 v / peak - q)) over the row's peak, with the row's step and the centre's residual beside them. A mul1 weight is the sum of four table bytes, an integer of 0 to 1,020; the products round it to a byte, (sum + 2) / 4, which moves a weight by 0.8 % of the weights' root mean square, and take the mean of that rounding out with the centre (127.692 in the byte's steps). They are m16n8k32 u8 x s8 MMAs over the natural trellis, each plane's sums exact in s32 over all inputs, in the FP16 base forms' launches and items, two blocks a multiprocessor (`source/engine/library/exl3/kernel_exl3_tcp_mul1.cuh`). The workspace is the FP16 form's.

**Use and interactions.** Off on every axis value: it is faster on every prompt measured, but its products are not the FP16 ones. It acts in a prompt's chunk programs. The tail programs ([`--prefill_tail_rows`](../../USAGE.md#knob-prefill_tail_rows)) run the decode MoE in FP16: with the exact plan those are all of a prompt of fewer than 512 tokens, and the last rows of a longer one. An explicit 1 is refused on every other GPU split, with `--tp_wire_bf16=0` or `--exl3_tc_moe=0`, and with `--exl3_expert_rotation` 1 or 2, which mix two widths in a call. `--exl3_tcp_two_blocks` does nothing on such a call. `DIAG_MOE_STATS` reads the FP16 operand rows and refuses 1. The load says `TP EXL3 prefill operands: I8X2 on N layers, in the chunk programs`. The value is part of a saved session's identity: a session saved under 0 is not continued under 1.

**Precision class:** not the same bits as 0. **Four-axis mapping:** the exactness axis, with every value empty.

**Measured effect.** A bench of the products alone, outside the engine (CMP 170HX, 23 Dec 2026, K3, 2,048 rows of six experts at 640 columns): 5,332 us a call against 7,276 for the FP16 products.\*

\* outdated: measured with Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).

The engine on TP4_EXL3 (2.9 bpw K3 map of the original 1214 weights, `--exl3_expert_rotation=3`, 23 Dec 2026), first token of one cold prompt, 0 against 1, means:

| Prompt | 0 (FP16) | 1 (INT8) |
|---|---:|---:|
| 54K tokens (4 runs) | 13.20 s (4,091 tok/s)\* | 12.09 s (4,467 tok/s)\* |
| 8K tokens (6 runs) | 2.87 s (2,787 tok/s)\* | 2.70 s (2,963 tok/s)\* |
| 2K tokens (12 runs) | 1.214 s (1,647 tok/s)\* | 1.166 s (1,715 tok/s)\* |

\* outdated: measured with a development build for Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded). The reference limits on 30 December were 150 W per CMP.
- **Host** AMD EPYC 9J14. **Program** a development build for Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_EXL3, LibertAIDAI 2.9 bpw, `--exl3_expert_rotation=3`, `--exl3_prefill_form=0` versus `1`.

</details>

Decode does not change: one stream wrote 150.0 tok/s of prose with 0 and 149.8 with 1, 203.2 and 203.1 of code, 317.0 and 317.3 of structured text.\*

\* outdated: measured with Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).

Quality against the official model's logits, 54 texts a set, the difference with its 95 % interval:

| Set | Figure | 0 (FP16) | 1 (INT8) | Difference |
|---|---|---:|---:|---|
| long54 | KL | 0.05145\* | 0.05171\* | +0.00026 (-0.00043 to +0.00095)\* |
| long54 | top-1 agreement\* | 92.594 %\* | 92.357 %\* | -0.237 points (-0.489 to 0)\* |
| long54even | KL | 0.05011\* | 0.05007\* | -0.00004 (-0.00091 to +0.00082)\* |
| long54even | top-1 agreement\* | 92.733 %\* | 92.850 %\* | +0.117 points (-0.219 to +0.448)\* |

\* outdated: measured with a development build for Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded). The reference limits on 30 December were 150 W per CMP.
- **Host** AMD EPYC 9J14. **Program** a development build for Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_EXL3, LibertAIDAI 2.9 bpw, `--exl3_expert_rotation=3`, `--exl3_prefill_form=0` versus `1`.

</details>

The 54 short golden prompts give the same figures with 0 and 1 (KL 0.02284, top-1 96.687 %), which says nothing about this knob: a prompt of at most 452 tokens runs in tail programs alone.\*

\* outdated: measured with Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).


<a id="knob-exl3_tc_group_combine"></a>

#### `--exl3_tc_group_combine`

**Type/range:** unsigned32 decimal scalar; parser 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH with `--exl3_tc_moe=1` in a call of 8 rows or more. Prefill never reads it.

**Mechanics.** The combine runs in lane groups: four (row, H128 block) tasks a block, a task's route in 8 lanes of a warp and 16 outputs a lane: the Hadamard's bits 0 to 3 in registers, one swizzled shared transpose, bits 4 to 6 in registers, then the routes summed in slot order in a lane's registers. 0 runs a warp a route, one task a block. Calls under 8 rows run a warp a route at 1 too (at 1 and 2 rows a row's 40 tasks fill only 10 blocks).

**Use and interactions.** The default on every axis (no axis changes it); 0 is the fallback. Admission: G0; T.

**Precision class:** same bits (each route's Hadamard, scales and slot-order sum: the same FP64 operations in the same order). **Four-axis mapping:** the focus axis with every value empty: the default on every split and axis value.

**Measured effect.** R&D build, CMP 170HX card test (14 Dec 2026): 118 of 118 cells bit-identical against a warp a route (1 to 64 rows, K2.5 and K3), the 1..64..1 row sweeps batch-invariant; the call, lane groups less a warp a route, median over 2 cards a width, for two decode forms, µs: K2.5 1 row +1.57 / +1.83, 8 rows -0.18 / -0.51, 16 rows -1.74 / -1.73, 24 rows -2.29 / -1.08, 48 rows -2.87 / -4.64, 64 rows -7.51 / -7.83; K3 1 row +1.29 / +1.34, 8 rows -0.39 / -0.35, 16 rows +0.59 / -0.92, 24 rows -4.98 / -1.02, 48 rows -1.46 / -4.46, 64 rows -6.63 / -9.92; hence lane groups from 8 rows. Golden release54 at R=6 equal to v0.0.12-beta's on TP4_EXL3 ([RELEASE_NOTES.md](../../../RELEASE_NOTES.md#measured)).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c`, `source/models/deepseek_v41_flash/builder/ds41f_program_experts.c`, `source/engine/library/exl3/exl3_tc.c`, `source/engine/library/exl3/kernel_exl3_tc_moe.cuh` and the shipped knob catalog.

\* outdated: measured with the development builds identified above (14 December 2026, checkpoint 1017).


### 8.8. Tensor transport, graphs and overlap

<a id="knob-tp_graph_parts"></a>

#### `--tp_graph_parts`

**Type/range:** unsigned32 decimal scalar; parser 1..8; semantic values: 1..8. **Default:** 1. **Commands:** load, generate, serve. **Placement:** all TP placements; PP ignores this tensor control.

**Mechanics.** Partition each card's graph behind the prefill cone.

Native help describes the selected path as: `--tp_graph_parts=1..8 (default 1; TP: a card's step graph behind the prefill cone in this many parts, so that a step begins after a smaller launch; the same launches in the same order, the same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri05 parts8:30K8.488 ->8.871s (+383ms, slower), identical (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-tp_ordered_wide"></a>

#### `--tp_ordered_wide`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use ordered-wide attention trunk products for EXL3 prefill.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_graph_branches"></a>

#### `--tp_graph_branches`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0..2. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Branch shared-expert work beside routed experts; mode two includes BATCH.

Native help describes the selected path as: `--tp_graph_branches=0|1|2 (default 1; tp4_exl3 with --exl3_tc_moe=1: a thin layer's shared expert a step-graph branch beside its routed experts, joined by the ring, as GNmac's auxiliary stream, the same bits; 2: BATCH steps' too; 0: one chain)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** engab18 C1 round -0.34 ms; same bits (R&D log, 3 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (3 November 2026, checkpoint 1017).


<a id="knob-tp_piece_rings"></a>

#### `--tp_piece_rings`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Exchange BF16 wide results over 64-row pieces instead of eight-row slabs.

**Use and interactions.** Changes ring ownership/order when tp_ring_column_owners=0; retain column_owners=1 for the same-bits recipe. BF16 TP exchange only; no isolated performance claim. Admission: G0; T.

**Precision class:** order-changing; same bits scoped to column-owner recipe. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_trunk_shape_slices"></a>

#### `--tp_trunk_shape_slices`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use the measured slice count per THIN trunk shard shape; zero forces four.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** trunk01 ordered chains maxdiff0 at1..16 slices; engab02 same tokens,255token2.032 ->1.975s (+2.9% rate). Six-row wkv25.6 ->15.4us (GAP_ANALYSIS.md).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).


<a id="knob-tp_bf16_slab_rings"></a>

#### `--tp_bf16_slab_rings`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use BF16 slab-ring attention sums instead of whole-row FP32 accumulation.

**Use and interactions.** BF16 rings only; inert with FP32 wire. BATCH/thin-tail forms already retain slab-ring completion. For wider attention, enabling this changes intermediate rounding versus FP32 whole-row accumulation (ds41f_program_gathers.c). Admission: G0; T.

**Precision class:** lossy (BF16 intermediate sums); order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_wide_exchange"></a>

#### `--tp_wide_exchange`

**Type/range:** unsigned32 decimal scalar; parser 0..5; semantic values: 0 legacy;1 push;2 owner sums;3 owner rings;4 CE owner sums;5 CE rings. **Default:** 5. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Choose wide transport: push, slab rings, owner sums or copy-engine rings.

Native help describes the selected path as: `--tp_wide_exchange=0|1|2|3|4|5 (default 5 with --tp_split_overlap=1: pf19 tp4_exl3 30K-token prefill 14.80 s against 19.08, identical there; 4: the owner sums' bytes moved by copy engines; 5: 4 and the FFN's slab rings as copy-engine owner ring sums; both the same bits on tp4_exl3; was 2; tp4_exl3 BF16 recipe: a chunked piece's sums: 2 each rank sums its shard of rows, half the push's bytes (pf07: 30K-token prefill 22.05 -> 18.85 s, the same bits); 1 the ordered push by many CTAs; 3: 2 and the FFN's slab rings as one exchange a piece (the same bits, slower: 23.25 s); 0: one CTA)`.\* Evaluated defaults/ranges above take precedence where this prose is build-dependent.

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits on TP4_EXL3 (pf19, pf07). **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** pf19 CE owner sums/overlap (TP4_EXL3): 30K prefill19.08 ->14.80 s; joint recipe (GAP_ANALYSIS.md).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).


<a id="knob-tp_split_overlap"></a>

#### `--tp_split_overlap`

**Type/range:** unsigned32 decimal scalar; parser 0..7; semantic values: 0 off;1 overlap;2 serial;3 attention;4 FFN;5 pipeline;6 joint;7 joint down. **Default:** 7, 5 on TP4_FITQ2. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Overlap layer halves and wide exchange with a chosen split schedule.

Native help describes the selected path as: `--tp_split_overlap=0..7 (default 7, 5 on TP4_FITQ2; 7: 6 with that call's gate/up tiles over both halves and its down GEMM and combine a half each, the first half's FFN sums beside the second's down, same bits; 6: 5 with one expert call a chunk, same bits; 5: pf25 14.54 -> 12.92 s, identical; tp4_exl3 BF16 recipe: a chunked step's layer from wo_a on in two halves of its rows, each half's sums as a graph side run beside the other half's work (Morrow's PREFILL_REDUCE_OVERLAP on step graphs), the same bits; 2: the halves one behind the other; 3: only the attention's sums beside work; 4: only the FFN's; 5: 1 with the attention in halves too, each layer's last sums beside the next layer's first half, the same bits; the same bits measured on tp4_exl3)`.\* Evaluated defaults/ranges above take precedence where this prose is build-dependent.

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

On TP4_FITQ2 the default is 5, an expert call a half: a FITQ 2.0 layer has no form of 7's halves of the down product (7 runs as 6 there), and with one call a chunk the first half's sums wait for both halves.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits on TP4_EXL3 (ri01). **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri01 same bits (TP4_EXL3); earlier mode6 rb02 12.370 ->12.057 s (R&D log, 4 Nov 2026). TP4_FITQ2, 1214, the 2.60 bpw folder, four sessions at 1M, 27 Dec 2026 (split65, open window, two starts each, `--prefill_decode_share=20`, `--prefill_tail_rows=128`), 5 -> 6, prompt tokens read a second: 8K alone 3,386 -> 3,277, 60K alone 5,124 -> 5,070 (chunks of 2,048 rows); beside three decoding users 8K 2,593 -> 2,496, 60K 3,877 -> 3,695 (1,024 rows), the longest gap of a user 378 to 394 -> 409 to 423 ms.\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, also 27 December 2026 on checkpoint 1214, checkpoint 1017).

On TP4_FITQ2, `--wide_rows=4096` enables an experimental front program with two 2,048-row halves. Use split 5 with the default compact scratch, piece queries, copy-engine rings and one chunk in flight. FULL programs and shorter regions retain the usual ladder up to 2,048. BATCH keeps its 1,024-row limit while users write. The wider front changes which rows share expert tiles and may change logits. Serving requires four sessions and at least 256 MiB free on each card after graph preparation.

<a id="knob-tp_split_least_rows"></a>

#### `--tp_split_least_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..2048; semantic values: 0..2048. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Run chunks below this row count whole instead of split.

**TP4_FITQ2, since v0.0.26-beta.** Its settings for several users have 448 in place of 512: a prompt's step of 448 rows runs in two pieces, 256 and 192,
with the same bits. With shared index keys the two pieces gather their picks separately. This needs the chunk core, ordinary math and no sum card. 512 runs it whole. [Release notes](../../../RELEASE_NOTES.md#v0026-beta).

Native help describes the selected path as: `--tp_split_least_rows=N (default 0; fewer rows unsplit)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits on TP4_EXL3 as --tp_split_overlap. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `512` (all/generate); `batch_adaptive`: `512` (all/generate); `batch_session`: `512` (all/generate); `batch_compromise`: `512` (all/generate).

**Measured effect.** Unmeasured isolated effect on TP4_EXL3. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_launch_trims"></a>

#### `--tp_launch_trims`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Remove redundant ring-input copies and wo_b quantization launches.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rd04-series BATCH12 launches/card2112 ->1906 across retained trim package; reference identity qualified before windows; no isolated percentage inferred (R&D log, 2 Nov 2026). Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_full_split_overlap"></a>

#### `--tp_full_split_overlap`

**Type/range:** unsigned32 decimal scalar; parser 0..7; semantic values: 0 inherit;1..7 as tp_split_overlap. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Override full-program split overlap; zero inherits tp_split_overlap.

Native help describes the selected path as: `--tp_full_split_overlap=0..7 (default 0: --tp_split_overlap's; the full steps' mode, the same bits where its are)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits where --tp_split_overlap's are (TP4_EXL3). **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_replicated_embedding"></a>

#### `--tp_replicated_embedding`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Embed input rows on every rank instead of handing off rank zero.

**Use and interactions.** 0 needs `--tp_draft_layers=0`: the draft's layers on every card (`--focus=decode` and `--concurrency=multiple` set them) embed their rows there, and the pair is refused by name. Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

<a id="knob-tp_images"></a>

#### `--tp_images`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 text only; 1 images too. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_FITQ2 (not run on cards with images), TP4_EXL3, thin steps.

**Mechanics.** One rank holds the image encoder (its weights, its scratch and one image's rows), on the card where the plan without images leaves the most free. Every rank holds its own window of each session's image rows; the step driver copies an encoded image's rows there through host memory. A step with image rows runs an image variant of its program, which has the text program's segments and reads those rows in place of the image tokens' embeddings; its launches run without step graphs. A step of text rows runs the text programs unchanged.

**Use and interactions.** Needs `--tp_wire_bf16=1` and `--tp_replicated_embedding=1`; refused, named, with `--batch_rows`, with `--decode_lane` and on every other split. The pipelines take images without it. At 0 an image request is answered 400 with the code `images_not_supported`. The encoder takes about 1.2 GiB of its card and a session 50 MiB of every card at 2,048-row steps (40 MiB at 1,024), so fewer sessions may fit. The start prints the sessions of the context that fit with images and without them, the encoder's card and what stays free there; where the sessions do not fit, it refuses with those figures. Nothing shortens the context. Admission: G0.

**Precision class:** same bits for text requests. **Four-axis mapping:** none; it stays explicit.


<a id="knob-image_wide_blocks"></a>

#### `--image_wide_blocks`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 blocks of 16 rows; 1 blocks of 128 rows. **Default:** 1. **Commands:** load, generate, serve. **Placement:** those with an image encoder: PP5, and a TP4 split of a map with `--tp_images=1`.

**Mechanics.** The encoder's matrix products and its attention run in blocks of 128 rows by 128 columns (or 128 queries by all keys) that share what they read: 64 inputs at a time go to the block's shared memory while the 64 before them are multiplied. At 0 a block holds 16 rows and reads its rows and columns for itself, eight times the bytes. Every value is summed from the same products in the same order either way.

**Use and interactions.** The default fits every use; 0 is there to compare with. The other passes of the encoder are the same at 0 and 1, and so is its memory. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** no axis maps it; 1 on every axis.

**Measured effect.** The original 1214 weights, 22 December 2026. The whole encoder on one card, the median of three passes after a first one, and one picture's first token over HTTP, the median of three (546, 1,120 and 1,344 pixels a side are 192, 766 and 1,002 prompt tokens):

| | 546 px, 39 x 39 patches | 1,120 px, 80 x 80 | 1,344 px, 93 x 93 |
|---|---:|---:|---:|
| Encoder on a CMP, 0 | 242.9 ms\* | 1,712.9 ms\* | 2,755.9 ms\* |
| Encoder on a CMP, 1 | 24.7 ms\* | 139.4 ms\* | 218.2 ms\* |
| Encoder on the PRO, 0 | 80.0 ms\* | 503.1 ms\* | 795.0 ms\* |
| Encoder on the PRO, 1 | 8.7 ms\* | 49.7 ms\* | 81.2 ms\* |
| First token on PP5, 0 | 0.419 s\* | 2.191 s\* | 3.322 s\* |
| First token on PP5, 1 | 0.201 s\* | 0.632 s\* | 0.806 s\* |

\* outdated: measured with Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded) + 1 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, power limit not recorded). The reference limits on 30 December were 150 W per CMP and 400 W on the PRO.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** Single-card encoder passes, then PP5 over HTTP with `--image_wide_blocks=0` and `1`.

</details>

The encoder's output is the same bit for bit at 0 and 1 on both cards at all three sizes, and every array of a layer at nine grids; PP5's answers, 16 tokens each, were the same in 12 of 12. On a CMP, where the engine's own layouts put it, it equals PyTorch's on that card. Known limit, in v0.0.16-beta too: on the PRO, which only a `--layout` file chooses, it differs from PyTorch's in places at the two larger sizes ([figures](../../../tools/models/deepseek_v41_flash/vision/README.md)). Source: `source/models/deepseek_v41_flash/vision/ds41f_vision_wide.cu`.


<a id="knob-tp_compact_scratch"></a>

#### `--tp_compact_scratch`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0 (1 on TP4_FITQ2). **Commands:** load, generate, serve. **Placement:** TP4_PRO, TP2, TP4_EXL3, TP4_FITQ2.

**Mechanics.** Share a TP card's chunk scratch between launches that never need it at once: the prefill and tail expert workspaces over the attention core's arrays, the chunk's exchange regions one slot of BF16 inboxes.

**Use and interactions.** 0 gives each launch's scratch its own bytes. The workspaces move only where they fit the core's arrays; BF16 inboxes need `--tp_wire_bf16=1`. Run on cards: TP4_FITQ2 at `--tp_wide_exchange=5` (its default), and TP4_PRO at 32K of context (20 Dec 2026, golden 54: every logit of its 54 cases equal with 0 and 1); TP4_EXL3, the TP2 splits and the other exchanges by host tests alone. The default is 0 but on TP4_FITQ2. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** on TP4_FITQ2 with every axis value; the shipped resolver does not insert it.


<a id="knob-tp_exchange_priority"></a>

#### `--tp_exchange_priority`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 every launch in its turn; 1 the exchanges ahead. **Default:** 0 (1 on TP4_EXL3 and TP4_FITQ2). **Commands:** load, generate, serve. **Placement:** the TP splits with `--tp_wide_exchange` above 0 and `--step_graphs=1`.

**Mechanics.** A chunk's halves run beside each other (`--tp_split_overlap`): while one half's attention core runs, the other half's sums go over the bridge. The kernels of a sum (READY, SUM, DONE) are short, but a card hands out the blocks of a long kernel first when it came first, so a sum waits until the core has handed out its last block, and the copies behind it wait with it. With 1 these kernels carry the card's greatest launch priority in the step graph.

**Use and interactions.** No effect on launches outside a graph and on thin steps, whose exchanges have nothing beside them. The launches, their order in each run and their memory are those of 0. Run on cards: TP4_EXL3 and TP4_FITQ2; TP4_PRO by host tests alone, so their default is 0. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** on TP4_EXL3 and TP4_FITQ2 with every axis value; the shipped resolver does not insert it.


TP4_EXL3, 2.9 bpw K3 map of the original DeepSeek-V4.1-Flash-1214 weights, BATCH with 8 sessions of 524,288 tokens on the elastic pool, on one executable of v0.0.19's branch (23 Dec 2026), means over both values of `--tp_parallel_launch`:

| Case | 0 | 1 |
|---|---:|---:|
| a decoder beside a 16,000-token prompt (12 each) | 21.34 tok/s\* | 21.26 tok/s\* |
| that prompt's first token | 7.014 s (2,281 tok/s)\* | 6.904 s (2,317 tok/s)\* |
| cold prompt of 1,000 tokens (10 each) | 996 ms (1,004 tok/s)\* | 999 ms (1,001 tok/s)\* |
| cold prompt of 2,261 tokens (10 each) | 1,630 ms (1,387 tok/s)\* | 1,633 ms (1,385 tok/s)\* |
| 8 users, structured text, all together (2 each) | 802.1 tok/s\* | 804.1 tok/s\* |
| 8 users, code | 558.1 tok/s\* | 557.3 tok/s\* |
| 8 users, prose | 499.5 tok/s\* | 499.7 tok/s\* |

\* outdated: measured with a branch build of Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded). The reference limits on 30 December were 150 W per CMP.
- **Host** AMD EPYC 9J14. **Program** a branch build of Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_EXL3, LibertAIDAI 2.9 bpw, BATCH, eight elastic slots of 524,288 tokens, `--tp_exchange_priority=0` and `1` with both values of `--tp_parallel_launch`.

</details>

What it costs: that decoder writes 0.08 tok/s less (0.4 %) while the prompt beside it is read, because the prompt's exchanges go ahead of its launches too. No other case moves beyond its spread. One session of 1M: a cold prompt of 53,865 tokens 13.29 s with 0 and 12.80 s with 1 (2 each); one stream 318.8 and 319.8 tok/s of structured text, 204.3 and 204.7 of code, 150.9 and 150.9 of prose (8 each).\*

\* outdated: measured with Anemone v0.0.19-beta on 23 December 2026 (checkpoint 1214).

Source: `source/models/deepseek_v41_flash/builder/ds41f_program_gathers.c`, `source/engine/backend/cuda/backend_cuda_launch.c` and the shipped knob catalog.


<a id="knob-tp_index_share"></a>

#### `--tp_index_share`

**Type/range:** unsigned32 decimal scalar; parser 0..4. Mode 0 disables sharing. Mode 1 shares thin steps. Modes 2 to 4 also share BATCH programs. Mode 2 includes all of them. Mode 3 includes eight-row programs with at least four verifiers. Mode 4 includes every width with at least four verifiers. **Default:** 0 (1 on TP4_FITQ2). **Commands:** load, generate, serve. **Placement:** TP4_PRO, TP4_EXL3, TP4_FITQ2, thin and BATCH steps.

**Mechanics.** Share a thin step's full index scans over the four ranks, two rows a rank, and gather the selections; with 2 a BATCH step's too, each 8 of its rows after the 8 before; with 3 only those of the BATCH programs of 8 rows with four verifiers or more (`--batch_rows`, `--batch_verifiers`), whose rows are of several sessions and read their keys apart. Mode 4 uses the same verifier threshold at every width, including a partial final slab. Every rank decides from the prepared program. Layer 20 gathers its candidates too. The gathers are the lossless ring's, in two banks of their own.

**Use and interactions.** 0 scans every row on every rank. Only the layers that score every entry (2, 8, 14 and 20) share, where a layer may hold 131,072 entries or more; the candidate readers and prefill chunks do not, and no step does with fewer than 8 rows prepared (`--wide_rows=0 --rows=6`). Modes 2 through 4 use the same storage as 1. Each shared slab adds five gathers. Measure the whole step at the intended context length. Run on cards, 1: TP4_FITQ2; TP4_PRO, TP4_EXL3 by host tests alone, so their default is 0. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** on TP4_FITQ2 with every axis value; the shipped resolver does not insert it.


<a id="knob-tp_embedding_in_host"></a>

#### `--tp_embedding_in_host`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0..2. **Default:** 2. **Commands:** load, generate, serve. **Placement:** TP4_EXL3, TP4_FITQ2 with `--tp_replicated_embedding=1`.

**Mechanics.** The four cards each embed a step's rows and the draft's rows, so with 0 each holds the whole token embedding: 129,280 rows of 10 KiB, 1,262.5 MiB. With 1 one copy lies in page-locked host memory and every card's kernel reads the rows of its tokens there over the bus: 10 KiB a row, so 80 KiB a card for a step of 8 rows and 20 MiB for a chunk of 2,048. With 2 every start is planned with the table on the cards. Only a serve with a given `--session_slots=N` whose N sessions fit neither with thin steps, nor with BATCH, nor by the split's fit ladder runs again (a start line says so) and then plans with the table in host memory where a form needs it. `--session_slots=max`, the default, never does: a start without a count, or with one that fits, keeps its rows and its steps.

**Use and interactions.** Frees 1,262.5 MiB a card and takes as much host memory once. The start's log names it (`TP embedding: one copy of ...`). 1 is refused on the other splits and with `--tp_replicated_embedding=0`; 2 does nothing there. A program of `--rows` that the start leaves out where it does not fit never moves the table. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** none.

**Measured effect.** Not measured on cards yet. Source: `source/models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.c` and shipped knob catalog.


<a id="knob-tp_index_key_shares"></a>

#### `--tp_index_key_shares`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0..2. **Default:** 2. **Commands:** load, generate, serve. **Placement:** TP4_EXL3, TP4_FITQ2 with the BF16 wire, at least eight rows of program capacity, no `--decode_lane` and `--official_reference=0`. Capacity takes the largest of the step, wide, BATCH and device draft widths.

**Mechanics.** With 0 every card holds every index key of a session. With 1 the key tiles (8 keys) of layers 2, 8 and 14, which keep a key for every second token, go round the four cards: a card writes, keeps and scans a quarter of them. Up to 512 causal entries each card lists them locally. Above 512 through 2,048 the cards exchange the original FP16 scores in tile order. Beyond that each sends its best 512 places and scores. The result is the selection over all keys, since the 512 best of a row are each among the 512 best of the card that holds them, and equal scores go by position as before. Split chunks keep fixed copy-engine ranges, including unused bytes. The lossless ring of other steps sends only active rows with more than 512 entries. With 2 every start keeps every key on every card, but for a serve whose given `--session_slots=N` fits in no form so: it runs again, and a form that still does not fit is planned with the token embedding in host memory first (`--tp_embedding_in_host=2`), then with both.

**Use and interactions.** Frees 288 MiB a card for a session of 1M tokens and takes 8 MiB a card at 1,024 prepared rows, 16 at 2,048. A scan covers a quarter of a layer's keys for every row, where `--tp_index_share` covers all of them for a quarter of the rows; layer 20 keeps the latter. 1 is refused on the other splits, with a decode lane, under the official reference or with capacity below eight rows; 2 does nothing there. A program of `--rows` that the start leaves out where it does not fit never takes it. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** none.

**Measured effect.** Not measured on cards yet. Source: `source/models/deepseek_v41_flash/indexer/ds41f_index_share_records.h` and shipped knob catalog.


<a id="knob-tp_engram_split"></a>

#### `--tp_engram_split`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1 on TP4_FITQ2, otherwise 0. **Commands:** load, generate, serve, capture. **Placement:** TP4_EXL3, TP4_FITQ2 with `--tp_wire_bf16=1`.

**Mechanics.** Layers 1 and 14 project a token's n-gram rows by `engram.wkv` (25,600 outputs) to a key for each of the four streams and one value. With 0 every card holds and computes all of it. With 1 a card holds the 5,120 outputs of its own stream's key and the 5,120 of the value, forms that stream's gate, takes the other three gates from a lossless ring (one float a row and stream) and adds the value into all four streams.

**Use and interactions.** Frees 180 MiB of weights a card and 40 KiB of scratch a prepared row: 210 MiB a card with `--wide_rows=1024`, 240 with 2,048. Refused on the other splits and with `--tp_wire_bf16=0`. In a chunk that runs in two halves (`--tp_split_overlap`) each half's n-gram launches stand ahead of the exchange that would run beside them. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** none.

**Measured effect.** Not measured on cards yet. Source: `source/models/deepseek_v41_flash/builder/ds41f_program_gathers.c` and shipped knob catalog.


<a id="knob-tp_ring_column_owners"></a>

#### `--tp_ring_column_owners`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Assign BF16 ring ownership by column quarter for batch-independent addition order.

Native help describes the selected path as: `--tp_ring_column_owners=0|1 (default 1; the BF16 ring sums' owners the quarters of each row, so a row's sum does not depend on its place in the step or the step's rows: other bits than 0)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to isolate the named launch/transport dependency; compare complete target/state receipts before calling the overlap same bits.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** mc_check2 refs since7f9c389: 30K41eeb9c16e10, Fraser f49e8badff47; different from old row-owner sums (the R&D pipeline notes, 5 Nov 2026). Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


### 8.9. Precision, exactness, head and dense forms

<a id="knob-routed_first"></a>

#### `--routed_first`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 a step's shared expert and its routed experts share the card as they come; 1 the routed experts' launches go first and the shared expert takes the room they leave. **Default:** 1 on PP5_FITQ2 and on TP4_FITQ2's BATCH, else 0. **Commands:** load, generate, serve. **Placement:** TP steps with `--tp_graph_branches`; PP5_FITQ2's steps with bit 4 of `--fitq2_fast`.

**Use and interactions.** No effect with `--tp_front_branch=2` or where the two run one behind the other.

**Measured effect.** 27 and 28 Dec 2026, 1M of context, beside other work on the host, the same answers. TP4_FITQ2, 2.60 bpw map, four sessions, 0 -> 1: one user 165.1 -> 169.8 tok/s, four users together 384.3 -> 381.1; 0 takes it back where several users at once matter more. PP5_FITQ2, 3.25 bpw map, 16 sessions, the shared expert beside the routed ones with it against one behind the other: one user 115.5 -> 118.9 tok/s, four users together 269.4 -> 276.4. With the 2.60 bpw map PP5_FITQ2 takes the value over, not measured in a comparison of its own.\*

\* outdated: measured with the development builds identified above (27–28 December 2026, checkpoint 1214).

**Precision class:** same bits. **Four-axis mapping:** none.


<a id="knob-step_shell_kernels"></a>

#### `--step_shell_kernels`

**Type/range:** unsigned32 decimal scalar, a sum of bits; parser 0..127; semantic values: 0 the general kernels; on a TP split's BATCH 1 a step of 8 rows: the attention's trunk products and its core's values, 2 the trunk products and 8 the router and the pooled layers' index projections of a step of 12, 16 or 24 rows, 4 the attention core's values and 16 the index scans of every step of more than 8 rows, 64 the draft's products of quantized rows where two sessions or more draft; on a pipeline 32 each decoder layer's products in a step of 8 rows. **Default:** 1 on TP4_FITQ2's BATCH, 32 on PP5, PP5_FITQ2 and PP4_FITQ2, else 0; 0 gives the general kernels back. **Commands:** load, generate, serve. **Placement:** CMP cards. The start names a mask, or a part of one, that finds no step: bit 32 on a tensor split, the other bits on a pipeline, any on a tensor split without BATCH.

**Mechanics.** A small dense product costs a card more to launch and to divide than to compute. These kernels are made for one shape each; a step of another row count, a shape without a kernel and a card without them take the general one.

**Measured effect.** TP4_FITQ2, 2.60 bpw map at 1M, one user, 28 Dec 2026: a round 15.33 ms with 0, 14.80 and 15.03 with 1. Bits 2 to 16 and 64 are faster launch by launch and not shown in a step, so no default has them. PP5_FITQ2, 3.25 bpw map at 1M, stories, 29 Dec 2026 (shell23_325, a comparison while other work ran on the machine, two starts each), 0 -> 32: one user 106.3 -> 108.3 tok/s, 4, 8 and 16 users 396, 542 and 670 -> 401, 541 and 672 together; every text the same.\*

\* outdated: measured with the development builds identified above (28–29 December 2026, checkpoint 1214).

**Precision class:** same bits. **Four-axis mapping:** none.


<a id="knob-tp_ring_live_rows"></a>

#### `--tp_ring_live_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 the sums of a BATCH step carry every row of its program; 1 those of one user's step its live rows alone. **Default:** 1 on TP4_FITQ2's BATCH, else 0. **Commands:** load, generate, serve. **Placement:** the TP4 splits with the BF16 wire, BATCH programs; 1 is refused on the pipelines.

**Mechanics.** Behind attention and behind the experts of each of the 40 layers the four cards sum their parts of every row on a ring. A BATCH program has a fixed number of rows, 8 and more, and a step often fills few of them: one user's step has 2 to 7. With 1 the ring reads the step's row count on the card and sends the rows of the step alone; the rows behind are read by nothing. The program, its launches and its memory are the same.

**Use and interactions.** Needs `--tp_ring_column_owners=1`, its default; without it the sums carry every row. Thin steps, prompt chunks, the draft and the slabs of a program that sums by eight rows are left as they are. So are the programs in which several users draft (`--batch_verifiers` above 1): 99 of 100 of their steps fill the program, so next to nothing would be saved.

**Measured effect.** TP4_FITQ2 at 1M (28 Dec 2026, beside other work on the host, two starts each), one user: 14.89 to 14.53 ms a round on the 2.60-bit map and 16.48 to 16.05 ms on the 3.25-bit map, the same answers. The other splits are not measured.\*

\* outdated: measured with development builds for Anemone v0.0.22-beta on 28 December 2026 (checkpoint 1214).

**Precision class:** same bits. **Four-axis mapping:** none.


<a id="knob-tp_head_shards"></a>

#### `--tp_head_shards`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Shard target head products and sampling over TP4_EXL3 ranks.

**Use and interactions.** Nonzero requires TP4_EXL3; enables tp_draft_shards. Head-MMA activation depends on the combined head strategy. Canonical THIN uses head_shards1/head_stream1/draft_shards1 and draft_layers0. S06 holds these head flags equal and changes only draft_policy0 to1: all8 IDs agree but6 selected F32 logits differ (max about7.63e-5). Policy1 MD5ff1489cffe4194bb52fe36eef08056c9 also equals S04gxf15's older unsharded policy1 file. Neither comparison isolates the head or sharding. N confirms the stored field is the target sampler global_logit; THIN1/THIN8 and small dense-stream/eligible multirow head-MMA dispatch are concrete possible boundaries, not attribution without matching committed-token operands/kernel/arguments. Earlier target widths remain possible causes. This is not a full-vocabulary comparison or an established invariant balanced-runtime form. Current policy1 speed is unmeasured (R&D log, 5 Nov 2026 04:38; R&D log, 5 Nov 2026 05:12; R&D log, 5 Nov 2026 05:19). Admission: G0; T.

**Precision class:** same bits for an unchanged product form; order-changing when a different head form is activated. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-decode_lane"></a>

#### `--decode_lane`

**Type/range:** unsigned32 decimal scalar; parser 0..8; semantic values: 0 one queue a card; N the lane's thin steps in flight at most while a prompt's step is. **Default:** 5 on PP5's serve (its axis base) and on PP5_FITQ2's, 2 on both with `--focus=prefill` or `ttft`, else 0. **Commands:** serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, at a pipeline depth of 2 or more.

**Mechanics.** A card runs its launches in one queue, in order, so a decoder's thin step used to wait behind the prompt chunks of other sessions (about 100 ms a chunk on every stage it meets). With the lane each card has a second command queue, and while a prompt is read the decoders' thin steps run there on step areas of their own (the weights, the attention state and the sessions are shared); the cards interleave the two queues. A prompt is read from its first row's turn until its last row has landed, so the steps do not change queues between its chunks. With no prompt to pass, the decoders' steps run on the cards' one queue, as with 0: a step on the second queue takes a little longer. A session has steps on one queue at a time and changes between two of its steps, so every launch reads the state it read before: the same bits. The bound counts the lane's steps in flight only while a step of a prompt is on the cards.\*

\* outdated: measured with the development builds identified above (December 2026, checkpoint 1214).

**Use and interactions.** Prompts are not serialized and keep their chunks, their order and their queue; the lane takes part of each card's time from them. No lane starts with `--original_head_offload`, whose flights share the CMP cards' head areas, or at `--pipeline_steps=1` or with `--official_reference=1`, a serial route. Admission: G0. TP4_FITQ2 uses `--prefill_decode_share` and refuses a nonzero lane.

**Precision class:** same bits. **Four-axis mapping:** Category and Exactness: one value for all. Concurrency: used while a session decodes and another reads its prompt, and only then. Focus: decode against prefill, N larger for decode. PP5's base sets 5 (2 up to v0.0.22-beta), so every PP5 row but the exact reference and those of `--focus=prefill` and `ttft`, which set 2, has it; PP5_FITQ2's serve takes 5 unless given (1 in v0.0.21-beta), 2 with `--focus=prefill` or `ttft`. `--decode_lane=2` gives PP5's former steps.

**Measured effect.** PP5, comparisons and not release speeds, 1214, six sessions at 1M, 29 Dec 2026, T=0, one start each, users who write stories beside one cold 60K prompt, 2 -> 5: 3 users 124 -> 164 tok/s together, the slowest at 36.3 -> 46.8, the prompt's first token after 14.1 -> 15.9 s; 5 users 128 -> 222, 21.2 -> 36.8, 14.7 -> 20.4 s, the longest gap 115 -> 74 ms; 4 users with no prompt beside them 377 -> 379; all texts identical. PP5 before, 20 Dec 2026: beside one cold 54K prompt, without a lane -> with 2: one decoder, a chapter of a novel, 9 -> 73 tok/s (largest gap 44 ms), the prompt 3,374 -> 3,781 tok/s; three decoders, a chapter of a novel, a C program and a travel journal, together 39 -> 184 tok/s (largest gap 74 ms), the prompt 3,244 -> 3,087. Two cold prompts beside three decoders advance together: 1,554 and 1,543 tok/s, first tokens after 34.7 and 34.9 s. 3 gives three decoders 244 tok/s and the prompt 2,666. Six streams, 48 prompts of 16 to 912 tokens with 200-token answers: whole run 259.4 to 261.1 -> 318.5 tok/s, all of it from the time in which new prompts are read; while all six decode, 524 either way. 30 compared texts identical. PP5_FITQ2 with its 2.60 bpw map, comparisons of pairs and not release speeds: both values in one lease while other work ran on the same machine, 1214, 18 sessions at 1M, 1,024 rows a chunk, 27 Dec 2026, T=0, two starts each. Beside one cold 54K prompt, 0 -> 2: one decoder of prose 9.9 -> 62.6 tok/s, of code 25.8 -> 134.0 (longest gap 412 -> 57 and 509 -> 59 ms), the prompt's first token after 11.11 -> 11.27 and 11.33 -> 11.10 s; three decoders, two of prose and one of code, 45.5 -> 185.8 tok/s together (longest gap 570 -> 81 ms), the prompt's first token after 11.63 -> 13.62 s. One decoder with no prompt beside it, prose 102.7 -> 103.0, code 205.4 -> 204.3 tok/s, the cold prompt alone 9.19 s with both, 42 compared texts identical. 0 -> 1, in a lease of their own under the same condition: one decoder of prose 9.9 -> 62.8 tok/s, of code 25.9 -> 133.4 (longest gap 414 -> 55 and 421 -> 61 ms), the prompt's first token after 11.11 -> 11.28 and 11.30 -> 11.12 s; the three decoders 46.2 -> 92.8 tok/s together (longest gap 569 -> 123 ms), the prompt's first token after 11.62 -> 11.49 s. One decoder with no prompt beside it, prose 103.2 -> 103.1, code 205.7 -> 205.5 tok/s; four together, prose 302.7 -> 302.4, code 634.3 -> 622.2 tok/s (two pairs each); the cold prompt alone 9.197 -> 9.205 s, later in each of four pairs, by 8 ms in the mean; 42 compared texts identical. Against 1 the three decoders run with 2 at 185.8 in place of 92.8 tok/s and the prompt beside them has its first token after 13.62 in place of 11.49 s, while one decoder beside a prompt, one alone and a cold prompt alone read the same with both. PP5_FITQ2 with its 3.25 bpw map, comparisons and not release speeds, 1214, 16 sessions at 1M, 1,024 rows a chunk, 28 Dec 2026, T=0, users who write stories beside one cold 60K prompt, the slowest user by its tokens. Two steps of one user in flight (two starts) -> five, and from 5 users on three of up to four users, the default (two starts in another lease): 3 users 129 -> 179 tok/s together, the slowest at 39.7 -> 55.7, the prompt's first token after 14.4 -> 16.9 s; 5 users 133 -> 258, 22.1 -> 45.3, 14.9 -> 18.1 s; 8 users 138 -> 356, 11.1 -> 35.6, 15.9 -> 19.7 s; 12 users 131 -> 387, 6.0 -> 26.1, 15.2 -> 19.4 s; 15 users 132 -> 394, 4.7 -> 21.4, 15.2 -> 18.6 s; the longest gap of 15 users 260 -> 118 ms. Three steps of two whole rounds from 7 users on (`--pair_max_users=2 --lane_pair_users_from=7`), in the default's lease: 5, 8, 12 and 15 users 218, 301, 289 and 290 tok/s, the slowest at 37.6, 30.3, 18.0 and 15.2, the first token after 19.3, 19.7, 19.3 and 18.4 s. Two steps in flight, from 5 users on of up to four, as `--focus=prefill` and `ttft` have it: 5 users 219 tok/s, the slowest at 36.1, the first token after 14.9 s; 8 users 299, 33.0, 15.7 s; 12 users 249, 14.6, 15.4 s; 15 users 259, 11.9, 15.5 s. All texts identical. PP5_FITQ2's default is therefore 5, with [`--lane_pair_users_from`](#knob-lane_pair_users_from) 5, [`--lane_pair_steps`](#knob-lane_pair_steps) 3 and [`--pair_max_users`](#knob-pair_max_users) 4. For a server where a prompt's first token matters more than the answers that run beside it, `--focus=prefill` gives 2; `--decode_lane=1` goes further, 0 has neither. A lane takes 30 to 50 MiB of each card and no session of 1M: 18 with 32 layers from the 2.60 bpw map and 22 with 40, with 0, 1 and 2 alike (host fit, 28 Dec 2026).\* Source: `source/engine/runtime/step/step_pipeline.c`, `source/engine/runtime/scheduler/scheduler_flights.c`, `source/models/deepseek_v41_flash/plan/ds41f_plan.c` and the shipped knob catalog.

\* outdated: measured with the development builds identified above (20 and 27–29 December 2026, checkpoint 1214).


<a id="knob-decode_lane_hold"></a>

#### `--decode_lane_hold`

**Type/range:** unsigned32 decimal scalar; parser 0..100; semantic values: 0 a chunk's launches follow one another; N the chunk waits for a decode step on its card, at most N percent of its own time. **Default:** 0; 100 with `--focus=decode` on PP5. **Commands:** serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, with a decode lane ([`--decode_lane`](#knob-decode_lane)).

**Mechanics.** The decode lane's queue goes first on every card, but a launch that already runs is not stopped. The long launches of a prompt's 1,024-row chunk, the routed experts' products and the wide ones of the trunk and of the dense weights, take 0.3 to 3.6 ms each on a CMP card and up to 4.3 ms on the PRO, and beside them a decode step takes 2.3 to 2.4 times its own time. With the option the chunk looks before each of these launches whether a decode step is on the card, and waits until that step has left it. A wait takes at most N percent of the time that the chunk has run on the card since its last one, and at most 10 ms. A step of the lane waits for steps of the lane alone and a wait ends by the card's own clock at the latest, so neither can block the other.\*

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).

**Use and interactions.** For a server whose users care more for the speed of running answers than for the first token of a long prompt. The price: with `--focus=decode` a cold prompt of 53,863 tokens has its first token after 11.45 s, not 10.57, beside one decoder and after 13.75 s, not 12.30, beside three (one run an arm; `--focus=decode --decode_lane_hold=0` turns it off); on the default layout a follow-up turn among six conversations has it after 1.14 s, not 0.89. At 100 a prompt still gets at least half of each card's time. A prompt's thin last step does not wait. No effect with `--decode_lane=0` or where no lane starts (one session, whose pipeline has depth 1): the start then says `decode lane hold: 100 without effect: no lane starts`. On PP5_FITQ2 they stand before the FITQ 2.0 experts' products and the original's dense ones. Nothing changes while no prompt is read, or while a prompt is read alone. A decode step that fails and a request that is cancelled hold a prompt for no longer than the bound. Refused, named, on the TP splits, where `--prefill_decode_share` divides the time. Admission: G0.\*

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).

**Precision class:** same bits. **Four-axis mapping:** focus=decode on PP5 gives 100 on serve; focus=ttft and focus=prefill keep 0, and so does balanced: there a follow-up turn's first token would come later than v0.0.17's, 1.14 against 1.09 s in six conversations and 1.77 against 1.59 s with a long prompt among them. A given value wins.\*

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).

**Measured effect.** PP5, six sessions of 1M, checkpoint 1214, T=0, 0 -> 100; every text the same. With `--focus=decode` (the L4 layout; 23 December 2026, one run an arm), with one cold prompt of 53,863 tokens beside the answers: one decoder 56.9 -> 80.3 tok/s while the prompt is read and 78.1 -> 87.5 over its whole answer, the prompt's first token 10.57 -> 11.45 s, all done after 16.68 -> 14.90 s; three decoders 54.3 -> 76.4 tok/s each while it is read and 67.9 -> 82.8 over their whole answers, 12.30 -> 13.75 s and 16.86 -> 15.77 s.\*

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).

On the default layout R5 (22 December 2026, before `--prefill_mixed_chunks`, two runs each, means), beside the same prompt:

| Decoders | tok/s each, whole answer | tok/s each, while the prompt is read | Largest gap, ms | The prompt's first token, s | All done, s |
|---|---|---|---|---|---|
| 1 | 77.7 -> 85.1\* | 61.3 -> 79.1\* | 45 -> 38\* | 11.45 -> 12.38\* | 16.77 -> 15.32\* |
| 3 | 67.9 -> 81.3\* | 56.5 -> 75.0\* | 74 -> 55\* | 13.40 -> 14.53\* | 17.12 -> 16.55\* |
| 5 | 46.6 -> 56.0\* | 37.7 -> 49.8\* | 114 -> 87\* | 13.54 -> 14.50\* | 16.73 -> 16.52\* |
| 6 (512K, twelve sessions) | 37.8 -> 44.5\* | 29.9 -> 39.5\* | 125 -> 104\* | 13.45 -> 14.47\* | 16.74 -> 16.52\* |

\* outdated: measured with Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded) + 1 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, power limit not recorded). The reference limits on 30 December were 150 W per CMP and 400 W on the PRO.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** PP5 R5, `--decode_lane_hold=0` and `100`, temperature 0. Six sessions of 1M or twelve at 512K before mixed chunks.

</details>

Six conversations of several turns on R5 with `--prefill_mixed_chunks=1` (23 December 2026, four runs each, means): 54.9 -> 70.0 tok/s, the first token of a follow-up turn 0.89 -> 1.14 s, all done after 19.94 -> 19.66 s; with a prompt of 32,398 tokens among them 59.1 -> 75.7 tok/s, 1.42 -> 1.77 s, 21.19 -> 21.17 s. One decoder without a prompt 108.9 -> 108.8 tok/s; one prompt without a decoder 10.02 -> 10.07 s.\* Source: `source/engine/backend/cuda/kernel_hold.cu`, `source/models/deepseek_v41_flash/builder/ds41f_program_walk.c` and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).


<a id="knob-pair_users_from"></a>

#### `--pair_users_from`

**Type/range:** unsigned32 decimal scalar; parser 0..32; semantic values: 0 one session a step; N from N sessions that write answers on, two sessions a step, or up to [`--pair_max_users`](#knob-pair_max_users). **Default:** 7 on PP5_FITQ2's serve that has the draft on the cards and room for 7 sessions or more, else 0. **Commands:** serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, at a pipeline depth of 2 or more, with `--rows` of at least 4, the draft on the cards (`--speculative=2` or 3) and at least 2 session slots.

**Mechanics.** On a pipeline a step runs one session's next tokens, its last one and the proposals behind it, through all cards in turn, and as many steps are under way as the pipeline is deep. With more users than that a user waits for a place. A step of up to `--rows` rows takes little longer than one of three, so two users' rounds fit in one: every card runs its layers once for both, and the card with the head then checks each user's proposals and drafts each one's next ones by itself, with `--draft_quantized_head=1` the two drafts side by side over one read of the draft's 4-bit head. A step takes two users only while more of them are ready than steps can still leave; the first in turn always goes, with the next one whose rows fit beside it, and one that does not fit keeps its turn.

**Use and interactions.** Give the pipeline's depth + 2 or more (7 at the default depth of 5): with fewer users a pair would leave a card without a step. No pair while a session reads a prompt: there [`--decode_lane`](#knob-decode_lane) carries the answers, whose steps take up to [`--pair_max_users`](#knob-pair_max_users) users by [`--lane_pair_users_from`](#knob-lane_pair_users_from). A session whose draft had no proposal runs its one row in a step of its own. The start says `steps of up to 4 users: from 7 users who write answers on, 8 rows at most, 5 steps in flight` (2 users with `--pair_max_users=2`), with the pipeline's depth + 1 for the number of users where that is larger (9 at a depth of 8), or why there is no effect: a pipeline depth of 1 or of as many steps as session slots, `--draft_policy=3` (adaptive), fewer than four `--rows`, or no draft on the cards. The threshold may be at most 32. All session slots can share a step on either queue, including those above 32. The result card keeps one 88-byte round per slot and the host checks only the users in the step. Refused, named, on the TP splits, whose `--batch_rows` takes several users already. 0 disables sharing on the main queue alone. To give every step to one user set both `--pair_users_from=0` and `--lane_pair_users_from=0`. The live record counts such steps as `steps_of_two_users`, `steps_of_three_users` and `steps_of_four_users`. Admission: G0.

**Precision class:** same bits: a row's arithmetic does not depend on what runs beside it, and a session drafts as many tokens as in a step of its own (`--draft_sampled_block`). **Four-axis mapping:** none; the default is the split's, on every axis value.

**Measured effect.** PP5_FITQ2 with its 2.60 bpw map, 1214, 18 sessions at 1M, 28 Dec 2026, a development build, two starts each, with `--pair_max_users=4` and no prompt beside them, 0 -> 7, tok/s of all users together and of the slowest one, T=0:

| Users | Stories, together | Stories, the slowest | Stories, longest gap, ms | Code, together | Code, the slowest |
|---|---|---|---|---|---|
| 8 (stories: four sets) | 410 -> 527\* | 40.5 -> 53.1\* | 47 -> 38\* | 814 -> 903\* | 85.6 -> 95.6\* |
| 12 | 417 -> 667\* | 21.6 -> 39.1\* | 67 -> 48\* | 807 -> 977\* | 52.7 -> 68.8\* |
| 16 | 411 -> 689\* | 14.4 -> 28.5\* | 86 -> 72\* | 804 -> 982\* | 33.4 -> 50.6\* |

\* outdated: measured with a development build for Anemone v0.0.22-beta on 28 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded) + 1 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, power limit not recorded). The reference limits on 30 December were 150 W per CMP and 400 W on the PRO.
- **Host** AMD EPYC 9J14. **Program** a development build for Anemone v0.0.22-beta on 28 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** PP5_FITQ2, 2.60 map, 18 sessions of 1M, `--pair_max_users=4`, `--pair_users_from=0` and `7`, temperature 0.

</details>

At T=1 16 users 419 -> 699. One, two, four and six users write as fast with both, and so do three beside a cold 60K prompt. All texts identical.\* Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`users_due`), `source/models/deepseek_v41_flash/builder/ds41f_program_walk.c` and the shipped knob catalog.

\* outdated: measured with development builds for Anemone v0.0.22-beta on 28 December 2026 (checkpoint 1214).


<a id="knob-pair_max_users"></a>

#### `--pair_max_users`

**Type/range:** unsigned32 decimal scalar; parser 2..4; semantic values: the most users who write answers in one step of the pipeline. **Default:** 4 on PP5_FITQ2's serve, else 2. **Commands:** serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, with [`--pair_users_from`](#knob-pair_users_from) or [`--lane_pair_users_from`](#knob-lane_pair_users_from), whose steps it widens, and `--rows` of at least 2 for each user. A tensor split refuses 3 and 4. It accepts an explicit 2 and reports that it has no effect. A pipeline reports an explicit value if neither queue shares steps.

**Mechanics.** With twice as many users as the pipeline has steps in flight and more, users wait for a place even where each step takes two of them. With 3 a step takes a third user when more of them write than two for each step in flight, with 4 a fourth when more than three do. The step has as many rows as before (`--rows`), so the users share them: each keeps its own token's row and at least one proposal, and where their rounds are longer than the step the proposals least likely to stand, by the drafter's own confidence in each and in those before it, are left out; of two users' rounds the longer one gives up its last. Only the last step that may leave cuts rounds that way, and a third or a fourth user joins only where the step then brings more tokens for its time, by times measured for such steps. The card with the head checks and drafts for each user by itself, side by side over one read of the draft's 4-bit head. With 2 a step takes two whole rounds or one, and nothing is left out.

**Use and interactions.** For a server on which many users write at once. The rounds become shorter and come more often; a user whose proposals mostly stand, as in code, loses some of each round and gets more rounds. Beside a prompt the lane's steps take as many. `--pair_max_users=2` gives the steps of two whole rounds back. The start names the users of a step at most, `steps of up to 4 users: from 7 users who write answers on, 8 rows at most, 5 steps in flight`. Each number of users is a program more in the step graphs, and from the third on it takes 6 MiB of the card with the head, twice with a decode lane; no session of 1M. The live record counts the steps by their users (`steps_of_two_users`, `steps_of_three_users`, `steps_of_four_users`) and the proposals left out (`proposals_left_out`). Refused, named, on the TP splits. Admission: G0.

**Precision class:** same bits: a row's arithmetic does not depend on what runs beside it. How many proposals a round has does change. **Four-axis mapping:** none.

**Measured effect.** PP5_FITQ2 with its 3.25 bpw map, comparisons and not release speeds, 1214, 16 sessions at 1M, 28 Dec 2026, two starts each, with `--pair_users_from=7` and no prompt beside them, 2 -> 4, T=0: 8 users who write stories 506 -> 512 tok/s together, 12 users 522 -> 579, the slowest at 27.9 -> 35.6, 16 users 527 -> 639, 26.1 -> 34.9; code 8 users 788 -> 850, 12 users 793 -> 904, 16 users 793 -> 912, the slowest at 36.9 -> 46.4. One and four users write as fast with both. Beside a prompt: [`--decode_lane`](#knob-decode_lane). All texts identical.\* Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`users_due`, `pair_joins`, `rounds_cut`), `source/models/deepseek_v41_flash/builder/ds41f_program_head.c` (`ds41f_pair_drafts_join`) and the shipped knob catalog.

\* outdated: measured with development builds for Anemone v0.0.22-beta on 28 December 2026 (checkpoint 1214).


<a id="knob-pair_target_rows"></a>

#### `--pair_target_rows`

**Type/range:** unsigned32 decimal scalar; semantic values: 8, or 16 for up to 16 rows in a step that three or four users share. **Default:** 8. **Commands:** serve. **Placement:** PP5_FITQ2, with [`--pair_max_users`](#knob-pair_max_users) of 3 or 4, [`--pair_users_from`](#knob-pair_users_from) or [`--lane_pair_users_from`](#knob-lane_pair_users_from) and `--rows=8`; not with `--original_head_offload`.

**Mechanics.** Three or four users' rounds rarely fit in eight rows, so a shared step leaves out the proposals least likely to stand. In code most of them would stand. With 16 a second pair of step programs checks up to 16 rows in two slabs of eight: every card runs its layers over both slabs, the experts' products of both in one launch, the card with the head draws from each slab in turn, and each user's draft follows as in a step of eight, also where its round reaches from one slab into the next. Such a step takes about half as long again on the card with the head, however many of its rows are taken.

**Use and interactions.** For many users who write code or other text the draft foresees well. A step takes 16 rows only as the last one that may leave, only while more than three users write for each step in flight, and only where it is expected to bring 14 tokens or more and 5 % more tokens a second than the step of eight; otherwise the step is the usual one. The longest gap between two tokens of a user grows with the longer steps. The start says `steps of 3 users or more: up to 16 rows where their proposals are likely to stand`, once for the steps and once for the decode lane's. The live record counts them as `steps_of_two_slabs`. Two step programs more, twice with a decode lane, up to 15 MiB a card; no session of 1M. Admission: G0.\*

\* outdated: measured with development builds for Anemone v0.0.22-beta on 28 December 2026 (checkpoint 1214).

**Precision class:** same bits: a row's arithmetic does not depend on what runs beside it. **Four-axis mapping:** none. Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`slabs_may_fly`, `shared_rate`), `source/models/deepseek_v41_flash/builder/ds41f_program_walk.c` (`slabs_head`) and the shipped knob catalog.


<a id="knob-pair_draft_top1"></a>

#### `--pair_draft_top1`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 three routed experts a draft row; 1 one, in a step that several users share. **Default:** 0. **Commands:** serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, with [`--pair_users_from`](#knob-pair_users_from) or [`--lane_pair_users_from`](#knob-lane_pair_users_from). A pipeline reports 1 if neither queue shares steps. Tensor splits refuse 1.

**Mechanics.** The card with the head drafts for each user of a shared step, and each row of the three draft layers takes its three best routed experts. With 1 it takes the best one alone, with its weight as the whole: a third of the draft's expert work, and proposals of which fewer may stand. A step of one user drafts with three as ever.

**Use and interactions.** For measurements. The target reads and checks every proposal with all of its six experts, so the answers stay the same; whether the sooner drafts outweigh the proposals lost depends on the texts. Refused, named, on the TP splits. Admission: G0.

**Precision class:** draft-only. **Four-axis mapping:** none. Source: `source/models/deepseek_v41_flash/builder/ds41f_program_experts.c` (`experts_per_row`), `source/models/deepseek_v41_flash/moe/ds41f_router.cu` (`router_select_draft_one`) and the shipped knob catalog.


<a id="knob-lane_pair_users_from"></a>

#### `--lane_pair_users_from`

**Type/range:** unsigned32 decimal scalar; parser 0..32; semantic values: 0 one session a step of the decode lane; N from N sessions that write answers on, two sessions a step while a prompt is read, or up to [`--pair_max_users`](#knob-pair_max_users). **Default:** 5 on PP5_FITQ2's serve that has a decode lane, the draft on the cards and room for 5 sessions or more, else 0. **Commands:** serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, with a decode lane (`--decode_lane` of at least 1) and what [`--pair_users_from`](#knob-pair_users_from) asks for.

**Mechanics.** While a prompt is read, the answers of the others go by the decode lane, a few steps at a time between the prompt's chunks ([`--decode_lane`](#knob-decode_lane)). With more users than the lane has steps in flight a user waits for a place there too. From N users on, a step of the lane then takes two of them, formed as those of `--pair_users_from`: only while more users are ready than the lane's steps can still leave.

**Use and interactions.** For a server on which many users write while others send long prompts, and whose users count more than the first token of a prompt: the users get more tokens a second, and the prompt, which shares the cards with more of their rounds, has its first token later. [`--lane_pair_steps`](#knob-lane_pair_steps) sets how much later. The measured effect stands at [`--decode_lane`](#knob-decode_lane). 0 on PP5_FITQ2 gives every step of the lane to one user, also with many of them: 8 users 226, 12 users 215 and 15 users 214 tok/s together beside a cold 60K in place of 356, 387 and 394, its first token no sooner (two leases of 28 Dec 2026, 3.25 bpw map). The two knobs of the lane and `--pair_users_from` do not set each other. The start says `decode lane: steps of up to 4 users from 5 users who write answers on, 3 in flight at most then`, with the lane's steps in flight + 1 for the number of users where that is larger, or `steps of several users beside a prompt: from 5 without effect: no lane starts`. Refused, named, on the TP splits. Admission: G0.\*

\* outdated: measured with development builds for Anemone v0.0.22-beta on 28 December 2026 (checkpoint 1214).

**Precision class:** same bits, as `--pair_users_from`. **Four-axis mapping:** none. Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`users_due`) and the shipped knob catalog.


<a id="knob-lane_pair_steps"></a>

#### `--lane_pair_steps`

**Type/range:** unsigned32 decimal scalar; parser 0..8; semantic values: 0 as many steps as `--decode_lane`; N at most N of the lane's steps in flight while they take several users. **Default:** 3 where `--lane_pair_users_from` is 5 by default, else 0. **Commands:** serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, with [`--lane_pair_users_from`](#knob-lane_pair_users_from).

**Mechanics.** Beside a prompt the first cards of the pipeline, which read the longest part of it, are busy all the time, so every step of the lane makes the prompt later. A step of two users costs it less than two steps of one. With fewer of them in flight the users still get more rounds than with one user a step, and the prompt keeps more of the cards.

**Use and interactions.** A larger number for the users, a smaller one for the prompt; no effect above `--decode_lane`. While fewer users write than `--lane_pair_users_from` names, the lane has as many steps in flight as `--decode_lane` says: a few users, whose steps take one each, lose nothing. On PP5_FITQ2, steps of up to four users, 3 in flight (the default) -> 4: 5, 8, 12 and 15 users beside a cold 60K write 258, 356, 387 and 394 -> 255, 349, 416 and 465 tok/s together, and the prompt's first token comes 1.0, 1.9, 3.3 and 4.4 s later: worth it for 12 users and more whose rate counts more than that token (28 Dec 2026, 3.25 bpw map). Admission: G0.\*

\* outdated: measured with development builds for Anemone v0.0.22-beta on 28 December 2026 (checkpoint 1214).

**Precision class:** same bits. **Four-axis mapping:** one value for all. Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`lane_most_steps`) and the shipped knob catalog.


<a id="knob-lane_more_steps_from"></a>

#### `--lane_more_steps_from`

**Type/range:** unsigned32 decimal scalar; parser 0..32; semantic values: 0 never; N from N sessions that write answers on, one of the lane's steps more in flight than [`--lane_pair_steps`](#knob-lane_pair_steps) says. **Default:** 0. **Commands:** serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, with [`--lane_pair_users_from`](#knob-lane_pair_users_from) and `--lane_pair_steps`.

**Mechanics.** A step of the lane that takes several users is worth its price to the prompt only if it is full. With few users one step more finds too few of them ready; with many it does not. So the number of steps in flight follows the users: `--lane_pair_steps` of them, and one more from N users on.

**Use and interactions.** For a server on which many users write while others send long prompts, and whose prompts may wait a few seconds longer. No effect where `--lane_pair_steps` is 0 or `--decode_lane` already; a number below `--lane_pair_users_from` begins there. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** none. Source: `source/engine/runtime/scheduler/scheduler_flights.c` (`lane_most_steps`) and the shipped knob catalog.


<a id="knob-draft_quantized_head"></a>

#### `--draft_quantized_head`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 the draft shares the target's bfloat16 head; 1 4-bit copies of its own. **Default:** 1 on PP5's and PP5_FITQ2's serve and generate; 0 elsewhere and in capture. **Commands:** generate, serve. **Placement:** PP5 and PP5_FITQ2, with the device draft (`--speculative=2` or `3`).

**Mechanics.** The draft scores the whole vocabulary once a round (its head, 1,324 MB of bfloat16 rows) and once more a position (its Markov head, 66 MB). With the option the PRO packs 4-bit copies of the two matrices at load (16 uniform levels with a least-squares step a row), the round's head product reads 331 MB, and a position is one launch: the Markov product, the sum with the head's logits, the draw and an exact score of its 8 best candidates from the bfloat16 rows. Other proposals come out now and then. The target verifies every proposal with its own bfloat16 head, so the tokens are those of `--draft_quantized_head=0`.

**Use and interactions.** Takes about 332 MiB on the PRO beside the weights; with `--draft_quantized_embedding=1` (PP5's default) six sessions of 1M fit. A session's `top_p` and `top_k` do not bound the draft's own draw. Capture, which reads whole logits, keeps 0. Refused, named, on the TP splits. Admission: G0.

**Precision class:** draft-only. **Four-axis mapping:** the default on every axis value of PP5 for serve and generate; no axis set changes it; 0 is the fallback.

**Measured effect.** PP5 R5, 5 sessions of 1M, two round steps, T=0 (20 December 2026): one stream 137.6 -> 141.3 tok/s (+2.7 %), five 343.7 -> 358.4 (+4.3 %). PP5 R5, six sessions of 1M, 256 tokens a request, with `--draft_quantized_embedding=1` (21 December 2026): one stream T=0 144.7 -> 148.7 tok/s (+2.8 %), six T=0 344.0 -> 364.1 (+5.8 %), six T=1 323.5 -> 348.7 (+7.8 %), one structured MIA prompt 233.7 -> 240.4 (+2.9 %), six 757.1 -> 830.9 (+9.7 %); 73 of 73 T=0 texts the same; the PRO's free MiB after the step graphs 1,133 -> 801; the load's state set-up +0.1 s. `ds41f_draft_head_card_test` checks its codes, products and draws against a host reference on the cards.\* Source: `source/models/deepseek_v41_flash/draft/ds41f_draft_head.cu`, `ds41f_draft_head.c` and the shipped knob catalog.

\* outdated: measured with the development builds identified above (20–21 December 2026, checkpoint 1214).


<a id="knob-draft_race_percent"></a>

#### `--draft_race_percent`

**Type/range:** unsigned32 decimal scalar; parser 50..200; semantic values: percent; 100 is v0.0.17's. **Default:** 120. **Commands:** generate, serve. **Placement:** PP5 with `--draft_quantized_head=1`, its default; no effect without it, on the TP splits and at temperature 0.

**Mechanics.** At a temperature the target's sampler gives every token of the vocabulary a random number, fixed by the session's seed, the position and the token, and draws the token with the largest sum of its logit, divided by the temperature, and that noise. The draft draws in the same way with the same noise, so it often names the token the target will draw. This option multiplies the draft's logits in that sum. Above 100 the draft's own scores count for more and the noise for less. The target's draw does not change, and it verifies every proposal, so the tokens are the same with any value.

**Use and interactions.** For requests with a temperature. No memory, no time a step. Admission: G0.

**Precision class:** draft-only. **Four-axis mapping:** none; no axis value sets it.

**Measured effect.** PP5 R5, six streams at T=1, 96 prompts, 22,169 tokens an arm (23 December 2026). Accepted drafts a round and the rounds the tokens took:

| percent | top_p 1 | top_p 0.95 |
|---|---|---|
| 70 | 1.8070 (7,802)\* | |
| 85 | 1.9675 (7,385)\* | |
| 100 | 2.0158 (7,267)\* | 2.0069 (7,360)\* |
| 120 | 2.0360 (7,215)\* | 2.0285 (7,307)\* |
| 150 | 2.0201 (7,254)\* | 2.0293 (7,306)\* |

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded) + 1 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, power limit not recorded). The reference limits on 30 December were 150 W per CMP and 400 W on the PRO.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** PP5 R5, six streams at temperature 1, `--draft_race_percent` and `top_p` as listed.

</details>

120 against 100, prompt by prompt: +0.020 accepted drafts a round (95 %: +0.006 to +0.034), 0.7 % more tokens a round, and +0.022 (+0.008 to +0.035) with top_p 0.95. 120 was chosen on the same prompts, so the true gain may be a little smaller. Every text is equal with every value. No time was measured: the step's work is the same.\* Source: `source/models/deepseek_v41_flash/draft/ds41f_draft_head.cu` (`draft_key`) and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).

<a id="knob-draft_quantized_embedding"></a>

#### `--draft_quantized_embedding`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 the draft's copy of embed.weight in bfloat16; 1 in int8 with a scale a row. **Default:** 1 on PP5 and PP5_FITQ2, 0 elsewhere. **Commands:** load, generate, serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, with the device draft (`--speculative=2` or `3`); no effect with `--official_reference=1`.

**Mechanics.** The draft embeds its token on the PRO, from its own copy of embed.weight (129,280 rows of 5,120 bfloat16 values, 1,262.5 MiB), which the load brings from card 0 through host memory. With the option the host turns each row into int8 codes as the copy goes up: the row's scale is its largest magnitude / 127, each value its nearest code (ties to even). The copy is then 631.7 MiB, codes and then the scales. The draft's embedding of a token is its code times its row's scale, rounded to bfloat16. The digests of what the host read and sent are held to the cards'.

**Use and interactions.** Frees 630.8 MiB on the PRO: six sessions of 1M then fit with `--draft_quantized_head=1 --head_screen=1` (the PRO's free MiB after the step graphs 717), which without it fit five. The load's state set-up takes about 1 s more (the host's quantization). The target's embedding on card 0 is not changed, and every proposal is verified by the target, so the tokens are those of the bfloat16 copy; proposals differ now and then. Refused, named, on the TP splits, whose stages copy embed.weight in bfloat16. Admission: G0.\*

\* outdated: measured with Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).

**Precision class:** draft-only. **Four-axis mapping:** the default on every axis value of PP5; no axis set changes it; 0 is the fallback.

**Measured effect.** The copy's error a row on the official 1214 weights: rms 0.87 % of the row's rms (median), 1.15 % (99th percentile), 3.9 % at most. PP5 R5, 5 sessions of 1M, two round steps, T=0, 256 tokens a request, with `--draft_quantized_head=1 --head_screen=1` (21 December 2026, the int8 copy's values written as bfloat16): accepted a round 3.017 -> 3.022 at one stream and 2.777 -> 2.770 at five, 148.9 -> 148.3 and 371.6 -> 374.7 tok/s; 66 of 66 texts the same. Six sessions of 1M, 256 tokens a request, the draft's heads in bfloat16 (21 December 2026): one stream T=0 144.8 -> 144.7 tok/s, six T=0 344.4 -> 344.0, six T=1 329.1 -> 323.5, one structured MIA prompt 229.5 -> 233.7, six 748.4 -> 757.1; 73 of 73 T=0 texts the same; the PRO's free MiB after the step graphs 503 -> 1,133; the load's state set-up 7.5 -> 8.4 s.\* Source: `source/models/deepseek_v41_flash/plan/ds41f_arena.c` (`embedding_copy`), `source/models/deepseek_v41_flash/hyper_connection/ds41f_hyper_connection.cu` (`hyper_embed`) and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).


<a id="knob-head_screen"></a>

#### `--head_screen`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 the target's head is one dense bfloat16 product; 1 the screened head. **Default:** 1 on PP5's and PP5_FITQ2's serve and generate beside the draft's two copies (`--speculative=2` or `3`, `--draft_quantized_head=1`, `--draft_quantized_embedding=1`, their defaults), 0 elsewhere. **Commands:** generate, serve. **Placement:** PP5 and PP5_FITQ2; no effect with `--original_head_offload`, whose head lies on the CMP cards.

**Mechanics.** The dense head reads 1,324 MB of bfloat16 rows for the logits of a step, of which the sampler needs the largest, or at a temperature the winner of its race. With the option the PRO packs a copy of 32 uniform levels a weight at load (a least-squares step a row) and, for each row and each sixteenth of the inputs, the norm of what the copy leaves out. A step multiplies by the copy (418 MB) and bounds each logit's error by these norms and those of the hidden row's parts. Only a token whose largest possible logit, or race key, reaches the best one's least is a candidate: some tens of a row's 129,280, as a median. Their logits are worked out from the bfloat16 rows in the dense product's own order of additions, so the sampler gives the token and the logit of `--head_screen=0`, bit for bit. A row of more than 16,384 candidates goes through the dense product.

The bound also holds all that the tensor cores' own rounding can add to the copy's product. NVIDIA leaves their order of additions and their rounding unspecified (PTX ISA, `mma`), so it is derived from the arithmetic measured on each class of card (`source/engine/library/kernel_class_80.cuh`): a CMP card adds an output's 16 products in two groups of 8, the PRO in one of 16, and each group cuts every product at a fixed place under its largest. A class without a derived constant is refused, named; the option's card test holds a card and its driver to the constant. **Since v0.0.17:** that release's `--head_screen=1`, off by default there, counted one rounding an instruction, which is not a proven bound. No wrong token is known from it; on made-up weights it loses the leading token, the case the card test now holds.

**Use and interactions.** Greedy rows and rows at a temperature are screened; a step with a row bounded by `top_p` below 1 or by `top_k` takes the dense product for all its rows, as before. An answer held to a format or to its tools is screened too. Another token than the drawn one needs the row's whole logits, which a screened step does not leave: the first token drawn again behind the answer's first one has its row run again with the dense product, one step more (`constraint_reruns` in the server's statistics). From then on the answer's rows keep their whole logits; only the later steps of a round cut by `--draft_round_steps` can still run again. Prefill chunks keep the dense product. Takes about 415 MiB on the PRO beside the weights, 332 of them shared with `--draft_quantized_head`, which then reads the upper 4 bits of the same copy: 84 MiB more than that draft alone. No default costs a session: a start whose `--session_slots` the cards hold only without the copy, or at `--session_slots=max` one that holds more sessions without it, runs again with `--head_screen=0` and prints that word. `anemone capture` reads whole logits: it runs without it and refuses `--head_screen=1`, named; `--official_reference=1` runs without it. Refused, named, on the TP splits. Admission: G0.

**Precision class:** same bits. **Four-axis mapping:** no axis row sets it; PP5's default of 1 holds on every axis value, 0 is the fallback.

**Measured effect.** The sessions that fit on PP5 are the same without and with it (v0.0.17-beta's counts), 6, 11, 17, 25 and 32 at 1M, 512K, 256K, 128K and 64K; the PRO's free MiB behind the step graphs go from 1,083 to 999 at 1M (22 December 2026). PP5 R5, six sessions of 1M, 256 tokens a request, with both draft defaults, without -> with, two starts each (23 December 2026, every text the same): one stream T=0 147.9 and 147.6 -> 150.6 and 150.6 tok/s, T=1 142.0 and 141.9 -> 144.7 and 144.7; six at once, four runs each, T=0 379.2 to 383.6 -> 384.3 to 395.2, T=1 367.6 to 372.7 -> 376.1 to 380.4. Six answers held to a schema at once take 40.40 -> 39.81 ms a decode round, and their tok/s overlap (479.6 to 552.1 -> 485.5 to 565.7). `json_object` answers alone gain nothing (22 December 2026, with v0.0.17's bound): one at T=0 23.63 -> 23.61 ms a round and at T=1 26.81 -> 26.91, six at T=0 50.72 -> 51.16 and at T=1 69.49 -> 69.21, the runs overlapping. Bench on the PRO (23 December 2026, 296 hidden rows of 1214, head and sampler together, dense head -> screened, the mean of all steps, those with a row through the dense product too): greedy, one row 816 -> 325 us, six rows 815 -> 493 us; at T=1, one row 862 -> 386 us, six rows 862 -> 582 us. Token and logit equal in all 14,400 rows compared.\* Source: `source/models/deepseek_v41_flash/head_screen/` and the shipped knob catalog.

\* outdated: measured with the development builds identified above (22–23 December 2026, checkpoint 1214).


<a id="knob-core_softmax_once"></a>

#### `--core_softmax_once`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 the softmax in every block of the values; 1 the softmax once a row and head; 0 is the fallback. **Default:** 1. **Commands:** load, generate, serve. **Placement:** every split, on the CMP 170HX cards; no effect on the PRO, with `--attention_pool_fp4=1`, `--tp_core_heads` or `--official_reference=1`.

**Mechanics.** The values of a row are formed by blocks of 16 heads and 128 of the 512 dims, and each block needs the softmax of its heads: the four blocks of dims of a row work out the same softmax four times, and on PP5 four blocks of heads read the row's 640 keys one after another. With the option a launch between the scores and the values runs the softmax once a row and head and writes its weights and denominators over the scores, which nothing reads after it. A block of the values then takes them from there: on PP5 all 64 heads of a row and 128 dims, so that the row's keys are read once a block of dims (in the row form of `--core_row_blocks` all 512 dims in one block); on a TP split a card's 16 heads.

**Use and interactions.** Steps of 64 rows and more alone, so a prompt's chunks: on PP5 the spans of `--span_core=1`, on a TP split the chunk's one core (`--tp_chunk_core`). A decode step keeps its two launches. No memory: the scores' own scratch holds the weights. Admission: G0.

**Precision class:** same bits (each value is the same chain of tensor-core instructions with the same weights). **Four-axis mapping:** none; no axis value sets it.

**Measured effect.** One CMP 170HX, the attention core alone (21 December 2026): 1,024 rows of a pooled layer 4,921 -> 2,996 us, of the window alone 1,682 -> 1,057 us, 512 pooled rows 2,485 -> 1,511 us; every value bit-equal in 22 cases. PP5 R5, six sessions of 1M, a cold prompt of 53,864 tokens to its first token (22 December 2026, three runs each): 11.46 s without, 10.77 s with it (4,699 -> 5,000 tok/s).\* Source: `source/models/deepseek_v41_flash/attention/ds41f_attention_core.cu` (`core_row_softmax`, `core_tile_values`) and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).

<a id="knob-core_row_blocks"></a>

#### `--core_row_blocks`

**Type/range:** unsigned32 decimal scalar; parser 0..4; semantic values: 0 a row's scores in ten blocks and its values in four, in every chunk; 1 one block each, the row form, in every chunk; 2 by load, the one or the other by the sessions that decode and that read as a chunk begins; 3 as 2, with fewer launches and with the chunk's dense products in whole words; 4 as 3, with fewer launches beside decoders too; 0 is the fallback. **Default:** 2, on PP5_FITQ2 3; v0.0.18's is 1. **Commands:** load, generate, serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2; the new blocks on the CMP 170HX cards alone; TP refuses 4. TP4_FITQ2 can use values 1 to 3 with bit 1 of `--tp_chunk_kernels`, below; no effect on another TP split, with `--span_core=0` (a pipeline's), `--core_softmax_once=0` or `--official_reference=1`.

**Mechanics.** The scores of a row are formed by ten blocks of 64 of its 640 keys, each of which reads the queries of all 64 heads, and its values by four blocks of 128 of the 512 dims, each of which reads all the weights and the keys' rows. In the row form one block forms all the scores of a row: each of its four groups of threads takes a quarter of the dims of every key, and the partial sums go from one to the next in the order of the dims. One block forms all the values, too. A row's queries, keys and weights are read once by each launch. A block a row needs many rows to fill the card's 70 processors, so a chunk's spans grow from 64 to 512 rows. Their scores and queries lie in the arrays of the routed experts' pairs, which nothing reads or writes between a layer's queries and its attention core.

The row form slows a decoder beside the prompt: its blocks take most of a processor's registers, which the decoder's launches then find in use (the effect is measured, below; the cause is not). With 2 the scheduler counts the sessions when it submits a chunk. While at least one decodes, and at least as many decode as still read a prompt, the chunk takes the ten blocks and the four, over spans of 64 rows. One decoder beside one prompt is a tie, and takes them too. While fewer decode than read, or none decodes, the chunk takes the row form. A session reads until the last row of its prompt has landed. A chunk keeps the form it began in; the next one of the same prompt may take the other.

With 3 the block that forms a row's values also works out the weights: it reads the scores from the card's memory, forms the softmax of all 64 heads in shared memory and goes on from there, so the softmax's own launch and the weights' way through the card's memory fall away. The dense products of the chunk, on the CMP cards, take their quantized inputs from a kernel that stores four codes and four operands a write, not one, and write their results in whole chunks of 16 bytes, rounded by the card's own conversion to bfloat16. The sums and their order are those of 2.

With 4 the chunks beside decoders change as well, on the layers whose core reads a pool of ratio 2. Their spans stay at 64 rows. Two blocks form a row's scores, each those of half of its keys, and one block its weights and its values, in place of ten blocks, the weights' launch and four blocks. A chunk's last span of fewer rows and the layers of the window alone keep the launches of 3.

With bit 1 of `--tp_chunk_kernels` on TP4_FITQ2 a card holds 16 of the 64 heads, and a wide chunk runs in two halves. With values 1 to 3 the halves of 512 rows and more, and a wide chunk of as many that runs whole, take, on the layers whose core reads a pool of ratio 2, the two launches of 4 for those 16 heads: two blocks a row for the scores, one for the weights and the values, in place of ten, one and four. Shorter ones, the full chunks, the layers of the window alone, the decode steps and the memory of the cards stay as they are.

**Use and interactions.** By load is the choice for a server; 1 reads a prompt a little sooner beside decoders, at their cost. Spans of 64 rows and more on the CMP cards; index scans keep at most 64 rows a launch. A chunk's last span of fewer rows, decode steps, the PRO's layers and `--attention_pool_fp4=1` keep their launches. No card memory: with 1 and with 2 a chunk's scores and queries have no arrays of their own, so at 1M every card has 12 to 22 MiB more free than with 0 (R5, L4 and Z8, with and without `--concurrency=multiple`). With 2 the start prepares the second launch lists too, 6.1 MiB of host memory and 0.02 s on PP5, and says so in a line. With `--step_graphs=1`, PP5's default, they run without step graphs, so a chunk beside decoders is launched kernel by kernel; `--step_graphs=2` gives them graphs of their own. Every other chunk runs from its graph with either. A chunk with an image row never has one, nor has a card whose step graphs are full. Where no core has the row form (`--attention_pool_fp4=1`, which `--exactness=fast` sets, and `--linear_order=0`) there is no second list, and a chunk beside decoders runs as any other. With `--original_head_offload=2`, whose flight banks take no second launch lists, 2 acts as 1; 0 keeps the ten blocks and the four. No start holds fewer sessions at 1M to 64K; `--concurrency=multiple` holds 30 of 256K in place of 29, not with `--focus=prefill`. With `--wide_rows` below 128 nothing changes. Admission: G0.\*

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).

**Precision class:** same bits (each score and value is the same chain of tensor-core instructions, its parts added in the same order). **Four-axis mapping:** none; no axis value sets it, so its default holds on every axis value of PP5.

**Measured effect.** By load against 1, v0.0.18's default (PP5 R5, six sessions of 1M, 23 December 2026, two servers each): a decoder while a prompt of 53,866 tokens is read 58.8 -> 62.3 tok/s, with 0 61.9 (v0.0.17 61.1); three decoders 53.9 -> 57.6 each, with 0 56.7; the prompt's first token beside one 10.72 -> 11.19 s, with 0 11.15, beside three 12.67 -> 13.29 s, with 0 13.26. That prompt alone 9.44 s with either; 24 prompts of 2,093 tokens by six users, 24 tokens each, all done 12.67 -> 12.72 s, 48 of 522 tokens 9.35 -> 9.42 s. Every text equal. A rule by which any decoder takes the chunk out of the row form was slower with those 24 prompts, 13.22 s, and is not in the engine.\*

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).

The row form (1) against 0: PP5 R5, six sessions of 1M, a cold prompt alone to its first token (23 December 2026, four runs each, no run of one side within the other's): 53,865 tokens 9.747 s without, 9.419 s with it (5,526 -> 5,719 tok/s); 8,025 tokens 2.187 -> 2.134 s (3,669 -> 3,761 tok/s). 2,093 tokens 0.734 -> 0.722 s; 116, 359 and 871 tokens the same within the runs' spread (0.134, 0.205 and 0.380 s, twelve runs each). A prompt of 53,865 tokens beside a decoder 11.19 -> 10.70 s; 24 prompts of 2,093 tokens by six users, all done after 13.67 -> 13.47 s. The same answers in every case. One CMP 170HX at 150 W, the attention core alone, 1,024 rows of a pooled layer (22 December 2026): 3,065 us in 16 spans of 64 rows without it, 2,153 us in 2 spans of 512 with it; in 16 spans of 64 rows, a decode-side chunk's, the new blocks take 10 % less time than the old; every byte equal.\* Source: `source/models/deepseek_v41_flash/attention/ds41f_attention_core.cu` (`core_row_form_scores`, `core_row_form_values`, `core_joined_softmax`) and the shipped knob catalog.

\* outdated: measured with the development builds identified above (22–23 December 2026, checkpoint 1214).

<a id="knob-expert_tile_rows"></a>

#### `--expert_tile_rows`

**Type/range:** unsigned32 decimal scalar; parser 64..1024; semantic values: the fewest rows of a chunk whose routed experts take the tiles. **Default:** 256, on a TP split 512; v0.0.17's is 512 on every split. **Commands:** load, generate, serve. **Placement:** PP5, and the layers a hybrid map keeps in the original format, on the CMP 170HX cards; no effect on the PRO, on EXL3 and FITQ 2.0 layers, and on TP4_PRO with `--numerics=exact`.

**Mechanics.** A chunk's rows are sorted by the experts the router chose for them. A step's form takes 8 rows of an expert a launch block, so an expert's weights are read again for every 8 rows. The tiles take up to 64 rows of an expert in one block, which reads the weights once. Up to v0.0.17 chunks of 512 rows and more took the tiles. A prompt chunk is 1,024, 256 or 64 rows, so the chunks of 256 rows did not. They read the end of a prompt of more than about 1,100 tokens, and small prompts that arrive together.

**Use and interactions.** A TP split keeps v0.0.17's limit of 512 rows unless the option is given: 256 is measured on PP5 alone. TP4_PRO with `--numerics=exact` runs its experts 8 rows at a time, with either value of `--original_wide_experts`, and does not read the limit. `--cmp_order=relaxed` has its own tiles from 9 rows on, on the layers that admit it. No memory: the router writes the tiles' table for every chunk. Admission: G0.

**Precision class:** same bits (each product adds the same terms in the same order in either form). **Four-axis mapping:** none; no axis value sets it.

**Measured effect.** PP5 R5, six sessions of 1M, cold prompts to their first token (23 Dec 2026, three runs each, two servers at 512 around one at 256), 512 -> 256: 2,093 tokens alone 0.743 and 0.747 -> 0.670 s, 4,051 tokens 1.270 and 1.279 -> 1.138 s; the last of six prompts of 272 tokens 0.621 and 0.622 -> 0.568 s, of 522 tokens 1.049 and 1.052 -> 0.954 s, of 2,093 tokens 2.929 and 2.951 -> 2.890 s; 272, 522, 1,033 and 7,987 tokens alone and six of 1,033 the same; every text equal. 64 gives the times of 256.\* Source: `source/engine/library/block_scaled_linear/expert_relaxed.c` (`expert_select_prepare`) and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.18-beta on 23 December 2026 (checkpoint 1214).

<a id="knob-index_scan_segments"></a>

#### `--index_scan_segments`

**Type/range:** unsigned32 decimal scalar; parser 0..8192; semantic values: 0 one segment per 16 key tiles of the context limit, the fallback; N at most N segments a launch. **Default:** 256. **Commands:** load, generate, serve. **Placement:** every split, on the CMP 170HX cards; no effect on the PRO or with `--official_reference=1`.

**Mechanics.** Layers 2, 8, 14 and 20 score every entry of the index for every row. A launch cuts the key tiles into segments, one block of threads a segment and four rows, and spreads the tiles a row holds over all of them. The count follows the context limit: at 1M 4,096 segments, 8,192 on layer 20. A prompt of 50K tokens holds about 3,100 tiles there, so a block takes one tile and reads its rows' queries again for it, and the blocks past the last tile return at once. With N the launch has at most N segments of more tiles each.

**Use and interactions.** Every launch of 16 rows and more on those cards, and no smaller one. A prompt's chunks have such launches: on PP5 the spans of `--span_core=1`, on a TP split the spans of `--tp_index_span=1`, 64 rows at every context limit with chunks of 1,024 rows or more (32 at 1M with 512). So has a BATCH decode step of 16 rows and more on PP5, and N caps it too. A TP split's BATCH step scans 8 rows a launch whatever its size (two a card with `--tp_index_share=2`), and N does nothing there. A decode step of 8 rows keeps the context limit's count: at a full 1M session it takes 442 us with it and 499 us with 256. The layers that read candidates keep their 128 segments. No memory. Admission: G0.

**Precision class:** same bits (an entry's score does not depend on the block that forms it). **Four-axis mapping:** none; no axis value sets it.

**Measured effect.** One CMP 170HX, the scan alone at a context limit of 1M, 64 rows a launch, with 256 against 0 (22 Dec 2026): a layer of ratio 2 at 54,000 tokens 730 -> 195 us, at 262,144 1,324 -> 849 us, at 1,048,000 3,802 -> 3,353 us; the layer of ratio 1 at 54,000 1,493 -> 370 us, at 1,048,000 7,657 -> 6,758 us; of 16, 24 and 56 rows, ratio 2, at 54,000 116 -> 50, 225 -> 77 and 646 -> 169 us, at 1,048,000 903 -> 894, 1,455 -> 1,313 and 3,293 -> 2,953 us; every score bit-equal at 4,096 (8,192) to 128 segments. PP5 R5, six sessions of 1M, a cold prompt of 53,864 tokens to its first token (22 Dec 2026, three runs each): 11.46 s with 0, 11.12 s with 256 (4,699 -> 4,844 tok/s); with `--core_softmax_once=1` beside it 10.40 s (5,177 tok/s).\* Source: `source/models/deepseek_v41_flash/indexer/ds41f_index_scan.c` (`most_segments`) and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).

<a id="knob-index_span_kernels"></a>

#### `--index_span_kernels`

**Type/range:** unsigned32 decimal scalar; semantic values: 1 the kernels made for a span; 0 those that take any launch. **Default:** 0; 1 on PP5, PP5_FITQ2 and TP4_FITQ2. **Commands:** load, generate, serve. **Placement:** PP5, PP4_FITQ2, PP5_FITQ2 and the TP4 splits of a map on the CMP 170HX cards. No effect on TP4_PRO, on the PRO or with `--official_reference=1`.

**Mechanics.** Layers 2, 8 and 14 score every second token of the context for every row of a prompt's chunk, and keep the 512 best entries of each row. A chunk does it 64 rows at a time, or 32, all of one session. The general scan loads a tile of keys, scores it for four rows, and loads the next. The span's scan keeps three stages of key tiles in the shared memory of a block: one is on its way from the card's memory while the block scores another, and a thread scores two rows in one pass. The selection counts the scores by their high byte, then by their low byte, and writes the positions of the best; the span's forms add up a warp's counts by atomic increments in shared memory, whose order does not show, and read more scores a load. The two short launches between them stay the general ones.

**Use and interactions.** On PP5, PP4_FITQ2 and PP5_FITQ2 the spans of `--span_core=1`; on TP4 splits of a map those of `--tp_index_span=1`: at 1M a card scans 64 rows a launch in chunks of 1,024 rows and more, 32 in chunks of 512. TP4_PRO has no eligible span. Only PP5, PP5_FITQ2 and TP4_FITQ2 enable these kernels by default. A decode step, a chunk's last rows short of 32, layer 20 and the layers that read its candidates keep the general kernels; so does `--index_keys_fp4=1`. No memory. Admission: G0.

**Precision class:** same bits (each score adds the same terms in the same order; the counts are integers). **Four-axis mapping:** none; no axis value sets it.

**Measured effect.** One CMP 170HX, one source layer's scan and selection, a context limit of 1M, with 0 against 1 (28 Dec 2026, medians): 64 rows behind 8,000 tokens 172 -> 131 us, 60,000 309 -> 235, 125,000 561 -> 417, 250,000 1,123 -> 782, 500,000 2,051 -> 1,448, 900,000 3,898 -> 2,634 us; 32 rows behind 60,000 tokens 173 -> 135, 250,000 480 -> 351, 500,000 1,091 -> 755, 900,000 1,991 -> 1,371 us. A prompt of 500,000 tokens from empty on PP5_FITQ2 with the 3.25-bit map: 5,221 and 5,228 -> 5,391 and 5,398 tok/s. On PP5 (29 Dec 2026, one start each): 500,000 tokens from empty 5,732 -> 5,820 tok/s, 60,000 5,762 -> 5,779, 8,000 more behind 500,000 after 2.37 -> 2.32 s; 656 drawn tokens with the same logits to the last bit. On TP4_FITQ2 with the 2.60-bit map (29 Dec 2026, two starts each): 500,000 tokens from empty 5,125 -> 5,189 tok/s, 60,000 in 0.25 % less time, 8,000 more behind 500,000 after 2.41 -> 2.36 s; the same logits there too.\* Source: `source/models/deepseek_v41_flash/indexer/ds41f_index_scan.cu` (`index_span_group`) and the shipped knob catalog.

\* outdated: measured with the development builds identified above (28–29 December 2026, checkpoint 1214).


<a id="knob-expert_scale_bits"></a>

#### `--expert_scale_bits`

**Type/range:** unsigned32 decimal scalar; semantic values: 4 packed codes; 8 the pack's own bytes; refused, named, for any other. **Default:** 8. **Commands:** generate, serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2, whose routed experts of the original format lie on a card; no effect on the TP splits, on EXL3 layers, with an expert in host memory (every expert then keeps the pack's bytes) and with `--official_reference=1` or `--official_hc_rows`.

**Mechanics.** An expert's matrix is 5,898,240 bytes of 4-bit weights and 368,640 scale codes, a byte for each 32 weights. A code is a power of two, and the codes of one matrix lie close together: the 47,232 expert matrices of the 1214 weights span at most 13 steps, from codes 111 to 127. With 4 a matrix keeps the difference of each code from its least one in 4 bits, 184,320 bytes less a matrix and 202.5 MiB less a layer of 384 experts. The card packs a layer behind its load, in place, before it is used: one kernel finds each matrix's least and largest code, one writes the packed codes, one reads them back and compares them with the pack's. The products are kernels of their own that read the codes back while they form an output, so they multiply the same numbers; with 8 the cards run the kernels they always ran. The entry of a matrix in the experts' table names its form and its least code in the six low bits of its address.

**Use and interactions.** The freed memory goes to sessions: `--session_slots=max` follows the fit. A matrix whose codes span more than 15 steps, or whose least code lies outside 108 to 123, ends the start once the weights are loaded, with a line that names it; `--expert_scale_bits=8` loads such a pack, also beside `--concurrency=multiple`, which sets 4 on its own. The 1214 weights fit. Session files and prefix reuse are the same at both values. `--concurrency=multiple` on PP5 gives a serve 4, whatever number of sessions it is asked for: the axis values are placed before the fit is known. A serve that needs no more sessions than fit at 8 (6 of 1M) runs one stream a little faster with `--concurrency=multiple --expert_scale_bits=8`; a given value always wins. Admission: G0.

**Precision class:** same bits (each code is read back exactly). **Four-axis mapping:** PP5's concurrency=multiple gives 4 on serve; every other value, `generate` (one session) and every other split keep 8.

**Measured effect.** PP5, original 1214 weights, lease s18, 22 Dec 2026, 8 -> 4: `--session_slots=max` at 1M 6 -> 8 sessions, of a real start; 54 of 54 prompts of long54even with the same logits; a session v0.0.17 saved at 8 loads at 4 (61,724 of its 63,637 prompt tokens kept, first token 0.74 s against 10.6 s cold) and answers the same text. Speed (lease d18, 22 Dec 2026, a quiet machine: PP5 at 1M and `--session_slots=max` with focus=decode's layout, `--draft_block=5` and pipeline depth 5; starts in the order 8, 4, 4, 8, temperature 0, stories of 400 tokens, means of four; every text the same): one stream behind a prompt of 99,175 tokens 106.2 -> 105.4 tok/s, behind a short prompt 113.4 -> 112.6; six streams at once 333.2 -> 335.7 tok/s together; the first token of a cold prompt of 99,162 tokens after 16.00 -> 16.11 s. Equal starts differ by at most 0.04 s and 0.3 tok/s in these figures, so the differences are real: one stream and a cold prompt pay a little, six streams do not. That is why 8 stays the default and only concurrency=multiple gives 4. That axis value itself (pipeline depth 8, the base's draft; lease r18, the same day and calls, one start each, means of two, every text the same), 8 -> 4: 6 -> 8 sessions of 1M; one stream 105.8 -> 105.1 tok/s behind 99,175 tokens and 112.2 -> 111.5 behind a short prompt; six at once 322.1 -> 324.5; the cold prompt 15.96 -> 16.07 s.\* Source: `source/models/deepseek_v41_flash/plan/ds41f_packing.c`, `source/engine/library/block_scaled_linear/kernel_expert_scales.cu` and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).

Sessions of `--concurrency=multiple` with `--session_slots=max` on PP5, 8 -> 4 bits, by the start's own fit at the cards' free memory of 22 Dec 2026 (6 and 8 at 1M in the first row are also what the starts held; the 30 at 256K is with `--core_row_blocks=1`, 23 Dec 2026, 29 without it):

| `--concurrency=multiple` and | 1M | 512K | 256K | 128K | 64K |
|---|---|---|---|---|---|
| nothing else, or `--focus=decode` | 6 -> 8\* | 12 -> 16\* | 23 -> 30\* | 40 -> 50\* | 54 -> 68\* |
| `--focus=prefill` | 6 -> 7\* | 12 -> 14\* | 23 -> 29\* | 40 -> 52\* | 64 -> 82\* |
| `--exactness=fast` | 14 -> 18\* | 26 -> 34\* | 43 -> 54\* | 57 -> 72\* | 68 -> 86\* |
| `--exactness=fast --focus=prefill` | 8 -> 10\* | 16 -> 20\* | 31 -> 38\* | 54 -> 66\* | 88 -> 107\* |

\* outdated: measured with the v0.0.18-beta development build on 22 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded) + 1 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, power limit not recorded). The reference limits on 30 December were 150 W per CMP and 400 W on the PRO.
- **Host** AMD EPYC 9J14. **Program** the v0.0.18-beta development build on 22 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** Original PP5, `--concurrency=multiple --session_slots=max` with `--expert_scale_bits=8` versus `4`. Host fit except for the verified default 1M counts.

</details>


<a id="knob-span_core"></a>

#### `--span_core`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 launches of 8 rows; 1 launches of 64 rows. **Default:** 1. **Commands:** load, generate, serve. **Placement:** PP5, PP4_FITQ2 and PP5_FITQ2; no effect on the TP splits (`--tp_chunk_core`) and with `--official_reference=1`.

**Mechanics.** A chunk of a prompt runs its attention core (the scores, the values and the rotation of each row and head group) after each slab of 8 rows has written its state. 8 rows are 64 or 80 blocks a launch on a card of 70 processors, so a part of them idles at the end of each launch, 128 launches a layer in a chunk of 1,024 rows. The index scans and their selections are launches of 8 rows as well, with more blocks than a short index can fill. With the option the window ring and the pool take the whole chunk first; then each span of 64 rows scans the index, selects its entries and runs its core, each in one launch. A block of a scan takes 512 keys of the index for its 8 rows, as before; a launch of 64 rows has more blocks, not longer ones.

**Use and interactions.** The ring holds 4,096 rows, so a chunk and the 127 rows before it lie in it together up to 3,969 rows; a larger chunk keeps the 8-row cores. Decode steps are not changed. Scratch holds 64 rows in place of 8: about 9 MiB a card for the core's scores, and at 1M about 60 MiB more on a card that scans an index for a source layer (2, 8 or 14). Admission: G0.

**Precision class:** same bits (a row's output depends on its own inputs, not on the rows beside it). **Four-axis mapping:** the default on every axis value of PP5; no axis set changes it; 0 is the fallback.

**Measured effect.** PP5 R5, 6 sessions of 1M, a cold 53,866-token prompt to its first token: 12.40 / 12.41 s with 0 -> 11.54 / 11.58 s with 1 (--dense_staged=0), 11.44 / 11.45 s with --dense_staged=16 too; same bits: golden 54, long54, long54even and 16 lengths of 1,025 to 53,865 tokens at R5 and L4 (21 Dec 2026).\* Source: `source/models/deepseek_v41_flash/builder/ds41f_program_walk.c` (`attention_spans`) and the shipped knob catalog.

\* outdated: measured with Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).


<a id="knob-sampler_top_k_single"></a>

#### `--sampler_top_k_single`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0 passes alone; 1 top_k's bound in one pass; 2 the nucleus of a top_p below 1 on a TP split's vocabulary shards too. **Default:** 2 on every split. **Commands:** load, generate, serve. **Placement:** every GPU split: the PRO's or a card's sampler (k up to 1,024; 2 is 1 there), and the TP vocabulary-shard sampler of `--tp_head_shards=1` (k up to 256).

**Mechanics.** top_k keeps the k largest sampler keys of a row (the logit's order, then the lower token id). The bisection finds the k-th largest key in 64 passes over the vocabulary; on shards each pass adds a four-rank exchange. The one pass takes the k-th largest of the 1,024 threads' own largest keys, a lower bound of the row's k-th key, collects the keys at or above it (at most 1,024), sorts them with a bitonic network and takes rank k-1: the same key. On shards each card sends its k largest keys of its shard to every card once, and every card sorts the same 4k keys. More keys than threads, a larger k, or one card's overflowing list sends every card to the bisection.

top_p below 1 keeps the most probable tokens up to that share of the row's mass. On shards the search for the least weight kept takes 33 passes, each with an exchange. With 2 each card sends every card once its weights of at least (1 - top_p)/256 of the row's largest, at most 256, with the mass of its whole shard: 1,044 bytes a row at most. All cards then find the same bound among the listed weights, whose masses are whole numbers of 2^-32: the largest weight at which the weights from it up reach top_p of the row's mass. The unlisted weights lie below every listed one, so it is the search's own bound. With a top_k of at most 256 whose lists held, those lists hold every candidate and nothing more is exchanged. A card with more than 256 such weights (a flat row), or lists that hold less than top_p, sends every card to the search. `DIAG_SAMPLER_NUCLEUS=1` prints how many rows took each way.

**Use and interactions.** Only rows with temperature above 0, and 0 < top_k < vocabulary or, with 2 on shards, top_p below 1; greedy rows are unchanged. The draft's calls look for no nucleus unless `--tp_draft_top_p=1`. With `--tp_head_shards=1` each rank holds a 66,048-byte list area (16 bytes more with `DIAG_SAMPLER_NUCLEUS`) and a 32-byte peer table, appended after the sampler's entry phase. Admission: G0.

**Precision class:** same bits (the same cutoff key and the same least weight, so the same weights, tokens and logits). **Four-axis mapping:** the default on every axis value of every split; no axis set changes it; 1 and 0 are the fallbacks.

**Measured effect.** An R&D build, 7 Dec 2026, T=1, top_k=20, seed 1234, every text identical at 0 and 1 (C1 and C8 at once, each twice). Decode TP4_EXL3 C1 91.1 -> 122.0 tok/s (122.2 at top_k=0), C8 221 -> 260 aggregate; PP5 C1 67.6 -> 90.3 (89.7), C8 127 -> 237. A sampler launch at top_k=20 takes 1,836 -> 180 us on a CMP and 1,412 -> 90 us on the PRO; a sharded call takes 1,090 -> 91 us.\* Source: `source/engine/library/sampling/kernel_sampler.cuh` (`sampler_top_keys`), `kernel_sampler.cu`, `kernel_sampler_shard.cu`.

\* outdated: measured with the development builds identified above (7 December 2026, checkpoint 1017).


<a id="knob-tp_draft_top_p"></a>

#### `--tp_draft_top_p`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0 the drafts take top_p as 1; 1 they find its nucleus. **Default:** 0. **Commands:** load, generate, serve. **Placement:** the TP splits with `--tp_head_shards=1` and `--tp_draft_shards=1`; no effect elsewhere.

**Mechanics.** top_p below 1 keeps the most probable tokens up to that total. On a vocabulary cut over four cards the bound takes an exchange among the cards, or 33 where their lists do not hold it ([`--sampler_top_k_single`](#knob-sampler_top_k_single)). The target's sampler needs it, for it answers. The draft's five positions only propose, so with 0 their calls leave it out, on every card alike.

**Use and interactions.** Only rows with temperature above 0 and top_p below 1. A proposal outside the nucleus is refused by the target, so acceptance can differ a little between 0 and 1; the answer cannot. top_k is applied to the drafts at both values. Admission: G0.

**Precision class:** draft-only (the target's calls are the same at both values). **Four-axis mapping:** none; no axis value sets it.


<a id="knob-tp_head_stream"></a>

#### `--tp_head_stream`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use the dense-stream target head products.

**Use and interactions.** Nonzero requires TP4_EXL3. Head-MMA activation depends on the combined head strategy. Canonical THIN uses head_shards1/head_stream1/draft_shards1 and draft_layers0. S06 holds these head flags equal and changes only draft_policy0 to1: all8 IDs agree but6 selected F32 logits differ (max about7.63e-5). Policy1 MD5ff1489cffe4194bb52fe36eef08056c9 also equals S04gxf15's older unsharded policy1 file. Neither comparison isolates the head or sharding. N confirms the stored field is the target sampler global_logit; THIN1/THIN8 and small dense-stream/eligible multirow head-MMA dispatch are concrete possible boundaries, not attribution without matching committed-token operands/kernel/arguments. Earlier target widths remain possible causes. This is not a full-vocabulary comparison or an established invariant balanced-runtime form. Current policy1 speed is unmeasured (R&D log, 5 Nov 2026 04:38; R&D log, 5 Nov 2026 05:12; R&D log, 5 Nov 2026 05:19). Admission: G0; T.

**Precision class:** same bits for an unchanged product form; order-changing when a different head form is activated. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-tp_head_mma"></a>

#### `--tp_head_mma`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use tensor-core target-head products on the BF16 recipe.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

With 1 a step of two rows or more takes the tensor-core head and a step of one row the dense stream, which is faster there: two
orders of the same sum. A thin step's rows follow the draft, so a token's last logit bits can follow the draft policy and the load;
the layers and the cache keep their bits. `--tp_head_mma=0` gives every row count the same bits. A BATCH step always has 8
rows or more and takes the tensor-core head.

Use this to compare a specific numerical form against a pinned control. A matching output string is insufficient for an arithmetic-identity claim.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** head01/02:48-row443 versus dense_stream4642us, relative difference<=1e-5; split-K head8 284..291us at1/6/8 rows. Changes old target numerics; not a same-bits toggle (GAP_ANALYSIS.md).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).


<a id="knob-tp_trunk_mma"></a>

#### `--tp_trunk_mma`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Use tensor-core BF16-row trunk products on the BF16 recipe.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to compare a specific numerical form against a pinned control. A matching output string is insufficient for an arithmetic-identity claim.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** relbench02 six-row wq_a16.38 versus reference21.50us; BATCH12 wq_a95.2 ->23.6us. Fixed alternate sums; old-target equality not established (GAP_ANALYSIS.md).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).


<a id="knob-tp_trunk_mma_fused"></a>

#### `--tp_trunk_mma_fused`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Sum trunk MMA split partials inside the 64-row kernel.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to compare a specific numerical form against a pinned control. A matching output string is insufficient for an arithmetic-identity claim.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rj03p BATCH48: 38.44 -> 42.98 ms (+11.8%, slower), same bits (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-tp_trunk_mma_thin_splits"></a>

#### `--tp_trunk_mma_thin_splits`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Give 64-row trunk MMA products the THIN split geometry.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to compare a specific numerical form against a pinned control. A matching output string is insufficient for an arithmetic-identity claim.

**Precision class:** order-changing. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-dense_skinny_bf16"></a>

#### `--dense_skinny_bf16`

**Type/range:** unsigned32 decimal scalar; parser 0..8; semantic values: 0 retain default;1/4/8 outputs per block (other CLI-range values fail preparation). **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Tile BF16 skinny dense outputs per block above 48 rows; zero retains wide form.

Native help describes the selected path as: `--dense_skinny_bf16=0|4|8 (default 0; tp4_exl3 class 80: the BF16 skinny dense products above 48 rows at so many outputs a block, not 1; the same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to compare a specific numerical form against a pinned control. A matching output string is insufficient for an arithmetic-identity claim.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-dense_skinny_f32"></a>

#### `--dense_skinny_f32`

**Type/range:** unsigned32 decimal scalar; parser 0..8; semantic values: 0 retain default;1/4/8 outputs per block (other CLI-range values fail preparation). **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Tile FP32-weight skinny dense outputs per block above 48 rows.

Native help describes the selected path as: `--dense_skinny_f32=0|1|8 (default 0: 4; the float32-weight ones (routers) alike)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to compare a specific numerical form against a pinned control. A matching output string is insufficient for an arithmetic-identity claim.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** ri05 mode1:30K8.488 ->8.694s (+206ms, slower), Fraser1.459s; identical (R&D log, 4 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-dense_staged"></a>

#### `--dense_staged`

**Type/range:** unsigned32 decimal scalar; parser 0..64; semantic values: 0,8,16,32,64. **Default:** 64 (16 up to v0.0.17). **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH; the CMP cards of PP5.

**Mechanics.** Stage a wide dense product's 8-row group once in shared memory for a block of up to this many outputs, four outputs at once in a warp. On PP5 the bfloat16 products of a prompt chunk on the CMP cards take the form: the routers' gates and the index compressor.

Native help describes the selected path as: `--dense_staged=0|8|16|32|64 (default 64: a wide dense product's 8-row group staged once in shared memory for up to so many outputs, each output's sums as before: the same bits; 0 the wide forms)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Admits 0/8/16/32/64. A product takes the widest form up to this whose blocks its outputs fill (a router's 384 and the index compressor's 512 outputs 64, the index weights' 32 outputs 32). PP5 goes without it under `--official_reference=1`; 0 is its fallback. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rk05 2K prompt1.175 ->1.150 s; Fraser1.393 ->1.385 s, 30K equal; same bits (R&D log, 4 Nov 2026). PP5: R5, 6 sessions of 1M, a cold 53,866-token prompt to its first token 12.40 / 12.41 s -> 12.20 / 12.19 s alone (--span_core=0), 11.54 / 11.58 s -> 11.44 / 11.45 s with --span_core=1; same bits: golden 54, long54, long54even and 16 lengths to 53,865 tokens (21 Dec 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November and 21 December 2026, checkpoint 1017).


<a id="knob-tp_front_branch"></a>

#### `--tp_front_branch`

**Type/range:** unsigned32 decimal scalar; parser 0..2; semantic values: 0..2. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Branch THIN attention mix coefficients; mode two also branches FFN coefficients.

Native help describes the selected path as: `--tp_front_branch=0|1|2 (default 0; a thin step's attention mix coefficients a graph branch beside the site; 2: the FFN site's too; the same bits)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Admission: G0; T.

Use this to compare a specific numerical form against a pinned control. A matching output string is insufficient for an arithmetic-identity claim.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** rj03p THIN C1 round 20.23 -> 19.94 ms (-1.4%), same bits; level2 20.12 ms (R&D log, 4 Nov 2026). S default remains0.\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (4 November 2026, checkpoint 1017).


<a id="knob-tp_decode_round_once"></a>

#### `--tp_decode_round_once`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** TP4_EXL3 THIN/BATCH.

**Mechanics.** Sum published BF16 target partials in ascending-rank FP32 and round the result once.

**Use and interactions.** Nonzero startup requires TP4_EXL3, BF16 wire, tp_wide_exchange>=2 and wide_rows>8. Effective only on non-draft THIN/BATCH target completion, including prompt tails using those forms; draft and FULL/WIDE collectives retain old arithmetic. Preparation requires a BF16 four-rank ring, direct shared channels, BF16 payloads, no parallel publisher/local stub/host incoming routes; otherwise refuses. Enabled completion bypasses the old BF16 ring/CE completion paths, preserves READY/DONE sequencing, adds BF16 rank partials in ascending-rank FP32 and rounds once. Changes target bits; independent references required. Default0/current axes retain old sums; nonzero is a raw research option with no active exact/balanced/fast mapping (S main.c:1236; model_v41_program.c:1858). Admission: G0; T.

**Precision class:** precision up; changed target bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `0` (all/generate); `batch_adaptive`: `0` (all/generate); `batch_session`: `0` (all/generate); `thin_fixed`: `0` (all/generate); `batch_compromise`: `0` (all/generate); `thin_full_layers`: `0` (all/generate).

**Measured effect.** N xd09_v7 same24/core2, RATE2/session0/learn1/costs14300,0,690 three-pass C1/C8 control0/candidate1/repeat0 tests pass each arm's 72 concurrent plus15 C1 text/native-count/finish comparisons per genre and exact control repeat. Candidate prose differs from legacy; code/structured match in these fixtures. Structured rates334.877/782.980 ->269.850/584.648, code241.247/448.561 ->198.730/345.576, prose170.027/469.349 ->139.366/351.201 tok/s (C1/C8). Candidate is about18-19% slower at C1 and23-25% slower at C8. Full-vocabulary deviation/quality capture was deferred. main 242e6ef contains this research implementation, but default0 remains; nonzero has no active axis mapping or default/merge recommendation. Inherited N evidence is not a new S qualification (packet R&D log, 5 Nov 2026 03:28; xd09_v7_budget/precision_serving_fair.json and control_repeat_fair.json).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (5 November 2026, checkpoint 1017).


<a id="knob-tp_wire_bf16"></a>

#### `--tp_wire_bf16`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** all admitted TP placements; nonzero refused on PP5.

**Mechanics.** Round TP transport partials/sums to BF16; zero retains FP32 wire.

**Use and interactions.** Nonzero requires an admitted TP placement and relaxed/fast numerics. PP5 and numerics=exact refuse it at startup, including EXL3. Original exact output shards require FP32 wire. Admission: G0; T.

**Precision class:** lossy. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `1` (all/generate); `batch_adaptive`: `1` (all/generate); `batch_session`: `1` (all/generate); `thin_fixed`: `1` (all/generate); `batch_compromise`: `1` (all/generate); `thin_full_layers`: `1` (all/generate).

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-official_hc_rows"></a>

#### `--official_hc_rows`

**Type/range:** unsigned32 decimal scalar; parser 0..8; semantic values: parser0..8; admitted0/1/3/4/8. **Default:** 0. **Commands:** generate, serve. **Placement:** original PP THIN only for nonzero; TP and EXL3 unsupported.

**Mechanics.** Select pinned HC arithmetic with an explicit reference call shape.

Native help describes the selected path as: `--official_hc_rows=0|1|3|4|8 (default 0; experimental HC only, original thin PP)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Parser accepts0..8; model preparation admits only0/1/3/4/8. Nonzero requires original PP THIN, actual rows1/3/4/8, no allocated draft positions, row_capacity<=8, state16, linear_profile0, linear_order1 and CMP reference. WIDE, vision, TP and EXL3 are unsupported. Static reference shape does not switch prompt8 to cached1 or establish verification invariance; conditional snapshot identity retains legacy domain0. The original exact axis now uses official_reference1 for the bounded serial M1 composite; broader HC shape/state/verification joins remain open (S main.c:964; model_v41.c:186,204; model_v41_program.c:5044). Admission: G0.

**Precision class:** order-changing toward pinned-source HC; the standalone component does not establish full-model identity. The composite original reference profile has the bounded section 9.7 proof. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `batch_fixed`: `0` (all/generate); `batch_adaptive`: `0` (all/generate); `batch_session`: `0` (all/generate); `thin_fixed`: `0` (all/generate); `batch_compromise`: `0` (all/generate); `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate); `thin_full_layers`: `0` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `1` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Merged default0 through the R HC subset in main75d3d17/S829ac34. Inherited XR04 ordinary preservation343/343 and first-attention HC1/HC8 checks retain their limited runtime scope. XR06 passes64 crossed direct/staged complete HC sites,48 fixed-F HC prefixes and corrected norm/rotation/observer gates. Not complete runtime composition, persisted logical-state, generation or speculation proof. Component CMP R1/F1 projection11.296us versus legacy5.040; stagedR8/F8 22.488us versus direct92.864/legacy12.064. No full S C1/C8 step-cost inference. Those XR06 results were a component dependency; the current original exact profile now selects HC1 under official_reference1, with its bounded composite proof in section 9.7. No nonzero balanced/fast/EXL3 HC axis mapping (R&D log, 5 Nov 2026 02:46; FIXES.md:23-26).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with a development build on 5 November 2026 (checkpoint 1017).


<a id="knob-official_reference"></a>

#### `--official_reference`

**Type/range:** unsigned32, 0 or 1. **Default:** 0 for every raw placement. **Commands:** generate, serve. The original-weight exact axis inserts 1 with the bounded PP THIN serial M1 settings; balanced/no-axis paths retain 0.

**Mechanics and interactions.** Select the prepared original-weight reference compositions, including the qualified HC, norm/rotation, round-trip, window, router/core and head forms. Requires PP5, one ordinary row, no wide/full program, capacity at most 512, one session, one pipeline step and one chunk in flight, no speculation/BATCH, official_hc_rows1, native PRO, exact/reference CMP and linear arithmetic, and no incompatible TP/overlap/original experiment path. Serving additionally requires prefix_reuse0, prefix_reuse_exact0 and session_fork0. The exact axis supplies its pinned layout; conflicting overrides refuse.

**Precision, effects and axes.** Original reference arithmetic within the admitted serial M1 scope; no new balanced arithmetic. Exact F32 logits do not guarantee stochastic ID identity, since the RNG/sampler order differs at T>0. The qualified T=0 fixtures and C1 cost of 9.7375× PP5 are detailed in section 9.7. Axis mapping: original weights, exactness=exact, concurrency=single, category code/prose/structured/balanced and all four focus values, always constrained to this 512-token recipe. EXL3 exact refuses; wider/batched/TP/speculative/vision scopes remain open. Source: source/models/deepseek_v41_flash/options/ds41f_options.c, tools/cli/axes.json and Track R USAGE_REFERENCE_v4.md.


### 8.14. Original weights and PRO arithmetic

<a id="knob-tp_code_wire"></a>

#### `--tp_code_wire`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** original TP4_PRO/TP2 variants.

**Mechanics.** Transport original quantized codes/scales losslessly across TP ranks.

**Use and interactions.** Refused for TP4_EXL3. Original-weight TP paths only. Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Unmeasured isolated effect. Source implementation/CLI contract only. Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.


<a id="knob-original_dense_staged"></a>

#### `--original_dense_staged`

**Type/range:** unsigned32 decimal scalar; parser 0..16; semantic values: parser0..16; admitted0 or16. **Default:** 0. **Commands:** load, generate, serve. **Placement:** original TP4_PRO CMP wide dense products.

**Mechanics.** Stage original TP4 BF16/FP32 dense products.

Native help describes the selected path as: `--original_dense_staged=0|16 (default 0; original TP4 CMP BF16 wide dense candidate; 0 retains the old forms)`. Evaluated defaults/ranges above take precedence where this prose is build-dependent.

**Use and interactions.** Parser accepts0..16, but nonzero preparation admits only16 and placement=tp4_pro. There is no additional exact-only numerics gate; eligible BF16 input, BF16/F32 output, size/row-scale and >=64-row dense restrictions remain. Ineligible shapes retain or refuse through the named preparation path (S main.c:1224; dense_linear.c). Admission: G0; T.

**Precision class:** same bits. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Merged default0. Inherited XO04 eight dense shapes are byte-identical. XO05 selected/digest/canonical-state continuity passes Fraser/2K/30K; strict nine-request cold controls all cached0 give staged967 versus TP965 tok/s. Older962/965 values were cold-HOLD. No material whole-model gain, fresh S speed result or automatic prefill/ttft axis promotion (original_axis_handoff_v2.md:77,101; R&D log of 5 Nov 2026).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (5 November 2026, checkpoint 1017).


<a id="knob-original_wide_experts"></a>

#### `--original_wide_experts`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 1 only for compatible exact TP4_PRO wide64..1024/reference/native-PRO/FP32-wire recipes with no TC-MoE, BATCH, code/owner path, EXL3 wide entry, split/full-split or original_chunk_core.0 elsewhere; explicit0 retains slabs. **Commands:** load, generate, serve. **Placement:** original exact TP4_PRO CMP wide experts; native PRO retained.

**Mechanics.** Run original TP4 expert jobs over complete chunks with lossless slab gathers.

**Use and interactions.** Nonzero requires TP4_PRO exact, native PRO, precision/reference linear and CMP-reference, FP32 wire, wide64..1024, code_wire0, attention_owner0, no BATCH, exl3_wide_entry0 and split/full-split0. Model additionally requires quad exact-output shards, no EXL3 TC-MoE and compatible state/row geometry. Separate core/overlap combinations need their own gates (S main.c:1236; ds41f_tp_model.c:98). Admission: G0; T.

**Precision class:** same bits in recorded current-recipe fixtures; joins unqualified. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Measured O source75 raw/alias both-parent gate now passes: cold-prefill median967->1363tok/s(+40.95%); Fraser C1/C4/C8 medianTTFT4417.75/17609.85/35087.25->3197.60/12706.85/25290.30ms(-27.62/-27.84/-27.92%); aggregate end-to-end throughput improves9.63/9.72/9.69%, while C8per-stream rate falls0.48%. All46fullFraser responses plus9fixedAPI outputs/counts/finishes agree; fixed-input GEN00/10 preserve selected records,904960activeF32 logits and canonical state. Cold nonce calls have small prompt-count differences, not identical input IDs. NativeV1windows remain exit1; independent repair-aware whole-proof equality/alias lineage passes, first50sCPUreader attempt failed then unchanged120sallowance passed. Not currentS10/official/overlap+wide/mixed/1M proof. Historical raw default0/no S axis; final main now selects1 only within compatible admission; conditional original/balanced/single-or-multiple/prefill-or-ttft mapping was held at the measurement epoch; current parser default resolution is independently checked here (O REPORT_v3.md; evidence/o3_tp_wide_both_parent_root02.json SHA0da4dae92d6e9a72ad6b1cadc26f5d34a2eec4ea2ea6b337bdc70dcff2a6df38). Historical GEN06 pilot remains in R&D log of 5 Nov 2026. Integration batch selects this default only within existing admission, with chunk_core0; explicit0 retains the slab path.\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (5 November 2026, checkpoint 1017).


<a id="knob-original_chunk_core"></a>

#### `--original_chunk_core`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** load, generate, serve. **Placement:** original exact TP4_PRO CMP full-head chunk core; native PRO retained.

**Mechanics.** Use original TP4 full-head attention core on whole eight-row slabs.

**Use and interactions.** Nonzero requires TP4_PRO exact/native PRO/precision/reference/CMP-reference/FP32, wide64..1024 divisible by8, code_wire0, attention_owner0, no BATCH/original_batch/wide experts and split/full-split0. Effective only on eligible CMP original full-head chunks with multiple slabs, one piece, no vision, state16 and the retained prefix topology; other core schedules remain separate (S main.c:1272; model_v41_program.c:6056). Admission: G0; T.

**Precision class:** same bits in recorded current-recipe fixtures; joins unqualified. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `original_tp_serial2`: `0` (all/generate); `original_pp_depth8`: `0` (all/generate); `original_pp_depth5`: `0` (all/generate). The `original_reference_serial_m1` exact strategy additionally inserts `0` for generate and serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Merged default0. Inherited source8a434dc/GEN03 completes3 Fraser/2K/30K knob0/1 pairs and3 XO05 continuity controls with power restoration. Selected records, prompt IDs, digests, canonical SAVE and active last-target full-vocabulary F32 bits agree. Single-arm CLI prompt+first diagnostics improve about2%, not HTTP TTFT, fresh S serving or a core/query/wide join. No active S axis selects nonzero; no official-reference claim (R&D log, 5 Nov 2026 02:32,02:42).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (5 November 2026, checkpoint 1017).


<a id="knob-original_batch"></a>

#### `--original_batch`

**Type/range:** unsigned32 decimal scalar; parser 0..1; semantic values: 0..1. **Default:** 0. **Commands:** serve. **Placement:** original exact TP4_PRO BATCH48, eight slots/verifiers, pipeline1.

**Mechanics.** Admit the fixed original TP4 BATCH48/eight-verifier/eight-slot pilot.

**Use and interactions.** Serve-only. Nonzero requires TP4_PRO exact/native PRO/precision/reference/CMP-reference/FP32, exactly one batch_rows48/verifiers8 entry, session_slots8, pipeline1, wide64..1024, DSpark/hybrid block5/positions5. Requires context_slabs1, core_once0, draft_wide0. Refuses code/owner/head/draft shards, draft layers, head streaming/MMA, trunk/router MMA, wide_head, draft_rows, BF16 draft variants, original wide/staged, EXL3 entry, split/full-split and pipeline overlap. Defaults are not rewritten to satisfy this pilot (S main.c:1246; ds41f_tp_model.c:95). Admission: G0; T; B.

**Precision class:** same bits in recorded current-recipe scope; all-step scope unqualified. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. Shipped resolver writes: `original_tp_serial2`: `0` (serve); `original_pp_depth8`: `0` (serve); `original_pp_depth5`: `0` (serve). The `original_reference_serial_m1` exact strategy additionally inserts `0` for serve, within the one-session capacity-512 profile in section 9.7.

**Measured effect.** Merged default0. Inherited XO08 target/GEN preservation and XO09 source434a895/rndo_05 serving pass. Six eligible architecture windows each have12 cells and141 request/text/native-count comparisons; BATCH code C1/C2/C4/C8=76.97/119.64/214.25/347.99 tok/s. BATCH C8 beats TP overlap304.48 but loses to PP5 at pipeline depth 8 with 8 serving slots at 539.36. Eight concurrent requests are not an all-eight-owner STEP logits/state or mixed-rollback proof. PP5 depth1 remains a preserved rejection; campaign complete=false with independently valid subsets. No active S axis selects the pilot; original balanced-exactness multiple/decode remains the inherited candidate scope (R&D log, 5 Nov 2026 01:25,01:42).\* Source: `source/models/deepseek_v41_flash/options/ds41f_options.c` and shipped knob catalog.

\* outdated: measured with the development builds identified above (5 November 2026, checkpoint 1017).


### 8.15. Axes and branch feature boundaries

<a id="knob-tp5_expert_csf"></a>

#### `--tp5_expert_csf` — branch, not in main yet

**Type/range:** text/enum; 0 or1. **Default:** 0 **Commands:** load, generate, serve (pending O; unavailable in S). **Placement:** engine_rnd_o_tp5_csf78 / guarded engine_rnd_o_tp5_join only; experimental original TP5.

**Mechanics.** Load losslessly encoded full448 target expert scales from an A20 sidecar.

**Use and interactions.** Original standalone CSF branch; latest guarded TP5 build `11777a6` also applies: TP5 original raw448/512 and all native-PRO/one-session/flight/THIN/reference-linear gates. Nonzero iff tp5_expert_sidecar is supplied; absolute path required, target layers must be complete40 (or default0 resolving40). Full coverage, metadata, code/scale/source-pack and bounds identities are checked before loading. No partial sidecar or fallback. Guarded join11777a6 supports the individual paths but refuses CSF+third together before sidecar I/O or stage planning. Source availability/host factories do not qualify device fit. Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** same bits intended for storage-only codec; runtime unqualified. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Historical source25/8ba73bde full448 program factory FAILED before device load. Corrected27 repairs W1/W3/W2 engine ordering from W1/W2/W3 storage without changing sidecar ordinals. Guarded join794acd4+style11777a6 passes16release/debug host/factory invocations,151actual-parser controls,all90CUDA images literal27 and zero hooks in8host executables/3newCSF modules. Full448 sidecar274651646720bytes/230400entries has source byte/word proof. Actual five-rank device load/numerics/ring/physical fit/C1 speed remain UNMEASURED. Default0; CSF+third composition explicitly refuses before I/O/planning. No active axis, only held original/balanced/single/decode dependency (R&D log, 5 Nov 2026 14:03,14:20). Source: `source/engine/cli/` and shipped knob catalog.


<a id="knob-tp5_expert_sidecar"></a>

#### `--tp5_expert_sidecar` — branch, not in main yet

**Type/range:** text/enum; absolute path. **Default:** none **Commands:** load, generate, serve (pending O; unavailable in S). **Placement:** engine_rnd_o_tp5_csf78 / guarded engine_rnd_o_tp5_join only; experimental original TP5.

**Mechanics.** Select the full448 A20 expert sidecar for the explicit CSF target codec.

**Use and interactions.** engine_rnd_o_tp5_csf78 only. Required iff tp5_expert_csf1; refuses relative paths, non-TP5, partial target-layer coverage or inconsistent source/layout/metadata. Does not replace the positional original pack or authorize other experimental joins. Guarded join11777a6 supports the individual paths but refuses CSF+third together before sidecar I/O or stage planning. Source availability/host factories do not qualify device fit. Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** same bits intended for storage-only codec; runtime unqualified. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Absolute full448 A20 path remains paired iff tp5_expert_csf1; guarded join794acd4/11777a6 explicitly refuses CSF plus raw384/768 third-share before sidecar I/O/stage planning. Full448 storage/source proof and corrected host factory pass; historical source25factory failure retained. No device/load/fault/lifetime/physical-fit or isolated path-selection performance claim. Defaults absent/codec0, no active axis (R&D log, 5 Nov 2026 14:20; conditional MERGE_REQUEST_v3.md). Source: `source/engine/cli/` and shipped knob catalog.


<a id="knob-tp5_pro_third"></a>

#### `--tp5_pro_third` — branch, not in main yet

**Type/range:** text/enum; 0 or1. **Default:** 0 **Commands:** load, generate, serve (pending O; unavailable in S). **Placement:** engine_rnd_o_tp5_third78 / guarded engine_rnd_o_tp5_join only; experimental original TP5.

**Mechanics.** Use raw384/768 TP5 geometry with target head and enabled drafts on a CMP.

**Use and interactions.** TP5 build `f388b980` only; nonzero TP5 and exact physical card order0,1,3,4,2. All TP5 original/raw/native-PRO/reference-linear/one-session/flight/THIN/capacity gates remain. Target head and any enabled drafts move to logicalrank3/physicalGPU4/class80; target PRO remains native. Mutually separate from the CSF448 branch, with no inferred composability. Guarded join11777a6 supports the individual paths but refuses CSF+third together before sidecar I/O or stage planning. Source availability/host factories do not qualify device fit. Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** order-changing; new placement arithmetic unqualified. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Guarded join794acd4+style11777a6 passes16release/debug host/factory invocations,151actual-parser cases including127old vectors+24join controls,90literalCUDA images and zero hooks in8release host executables/3newCSF modules. Actual raw384/768 allocation plans pass; no CUDA physical-fit/device/head/draft/ring/generation/rollback/speed proof. CSF+third composition explicitly refuses before I/O/planning. Default0 retains raw448/512/PRO head; no active axis, only held original/balanced/single/decode candidate. Earlier26/f388b980 host proof remains historical (R&D log, 5 Nov 2026 14:03,14:20). Source: `source/engine/cli/` and shipped knob catalog.


<a id="knob-tp5_host_channels"></a>

#### `--tp5_host_channels` — branch, not in main yet

**Type/range:** text/enum; 0 or1. **Default:** 0 **Commands:** load, generate, serve (pending O; unavailable in S). **Placement:** engine_rnd_o_tp5_main78 only; experimental original TP5.

**Mechanics.** Exchange TP5 messages through explicitly mapped pinned-host inboxes.

**Use and interactions.** Branch-only TP5. Nonzero refuses every other placement; TP5 requires original raw448/512, native PRO, relaxed numerics, reference precision/order, one session/flight, THIN rows, wide_rows0, context<=65536 and no composed O paths. Explicit mapped-host allocation/backend qualification is required; no automatic fallback. This branch uses all five devices, including the PRO, without changing its device settings. Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** same bits intended; composed device proof pending. **Four-axis mapping:** Candidate original text/category; exactness=balanced; concurrency=single; focus=decode diagnostic. No active tuple; exact/fast/vision/multiple/TTFT held.

**Measured effect.** Current main78 candidate aab1daf (source/main.c:906,1413,2946), following 5166a00. Source/CPU-only, no GPU transport identity, physical fit, serving speed or official-exact proof. Candidate original text/balanced/single/decode diagnostic only; no active axis. Direct0 retained. Source21/23 has12 focused checks,54 current-main parser controls and unchanged87 CUDA images (R&D log, 5 Nov 2026 09:34,10:17). Source: `source/engine/cli/` and shipped knob catalog. Later branch details retain their named RND epoch.


<a id="knob-tp5_original_draft"></a>

#### `--tp5_original_draft` — branch, not in main yet

**Type/range:** text/enum; 0 or1. **Default:** 0 **Commands:** load, generate, serve (pending O; unavailable in S). **Placement:** engine_rnd_o_tp5_main78 only; experimental original TP5.

**Mechanics.** Own the unsharded original DSpark draft tail on native PRO in TP5.

**Use and interactions.** Branch-only TP5; all TP5 geometry/allocation gates apply. Nonzero requires speculative2, block5, positions5, rows8, fixed policy0, learned/session acceptance0. TP5 admits original text, one session/flight, wide_rows0, context<=65536, native PRO, precision/reference linear, relaxed numerics, no official HC or composed O paths. Target-only0 requires speculation off. No fallback to a different placement. Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** draft-only intended; target-bit and rollback proof pending. **Four-axis mapping:** Category: all supported workloads unless the named path restricts it. Exactness: the entry's precision class and source gates apply. Concurrency: only the prepared THIN/BATCH/placement forms named here. Focus: target product/transport/runtime cost; no isolated objective gain implied. The shipped resolver does not insert this control; it remains explicit/inherited, with no automatic axis mapping.

**Measured effect.** Source d9388b7/21 and main78 aab1daf/23 (main.c:908,1522,2946) have CPU construction/parser proof only; current54-case parser suite fixes guard ordering after placement defaults. All40 64K DSpark arena plan is77.335GB PRO and60.581/59.257/59.257/58.669GB CMP plus optional918528000 host bytes: an allocation plan, not physical-fit proof. No generation/rollback/speed/official equality, no automatic axis; held original text/balanced/single/decode candidate (R&D log, 5 Nov 2026 09:34,10:17). Source: `source/engine/cli/` and shipped knob catalog.


<a id="knob-tp_core_queries"></a>

#### `--tp_core_queries` — branch, not in main yet

**Type/range:** text/enum; 0 or1. **Default:** 0 **Commands:** load, generate, serve (pending N; unavailable in S). **Placement:** archived M25 frozen32 only; removed from live pure37 and absent from S.

**Mechanics.** Fuse eligible true-THIN target query projection into the SCORE load.

**Use and interactions.** Archived M25 dfd803f/frozen32. CLI nonzero requires TP4_EXL3, ordered BF16 wire, code_wire0, attention_owner0, reference linear order, precision linear profile and pro_emulation0. Effective only on SM80 true THIN target non-index SCORE, <=8rows and same-call/alias/overflow eligibility. BATCH, prefill, draft, index, WIDE/FULL and native120 retain baseline paths; these are fallbacks rather than additional CLI refusals. Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** same bits intended; safety/reference campaign incomplete. **Four-axis mapping:** Candidate category=code; exactness=balanced relative to the pinned Anemone family; concurrency=single true-THIN; focus=decode. All other mappings held; no active tuple.

**Measured effect.** Historical M25 prototype dfd803f/frozen32 only; removed from isolated main78 N8dd9dfc/frozen36. Default0/NO MERGE. xd17b passes memcheck/racecheck/synccheck (eight cases each, zero reported errors), then first required fault control fails: generic CUDA launch failure does not prove the intended overflow guard. Later controls, OFF/ON references, native ABA, HTTP and speed remain unrun. Prior loader/LSan failures remain failures. No active axis; proposed code/balanced/single/decode stays held (R&D log, 5 Nov 2026 12:56,13:02,13:29; M25_VERDICT_v4.md). Source: `source/engine/cli/` and shipped knob catalog. Later branch details retain their named RND epoch.


<a id="knob-original_queries_piece"></a>

#### `--original_queries_piece` — branch, not in main yet

**Type/range:** text/enum; 0 or1. **Default:** 0 **Commands:** load, generate, serve (pending O; unavailable in S). **Placement:** engine_rnd_o only; see source.

**Mechanics.** Prepare original query projection pieces for TP4 exact attention.

**Use and interactions.** Original exact TP4_PRO, precision/reference/CMP-reference, native PRO, FP32 wire, wide64..1024; no BATCH, wide-expert, code/owner/split-overlap experiments. Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** same bits in recorded current-recipe fixtures; joins unqualified. **Four-axis mapping:** Held original-weight balanced-exactness prefill/TTFT experiment; no S tuple sets a nonzero value. Reference/exact claims require separate proof.

**Measured effect.** Source74b24a5 completes three Fraser/2K/30K knob0/1 pairs and three XO05 baseline controls, including selected records, prompt IDs, digests, canonical SAVE and active last-target full-vocabulary F32 bits; power restoration passes. CLI prompt+first changes -0.09%/-0.06%/+0.16%; no standalone speed win, HTTP TTFT or serving/join qualification. Default0 retained for later composition. Held original balanced-exactness prefill/ttft candidate; no S axis enables it (R&D log, 5 Nov 2026 02:42).\* Source: `source/engine/cli/` and shipped knob catalog.

\* outdated: measured with the development builds identified above (5 November 2026, checkpoint 1017).


<a id="knob-original_dense_shards"></a>

#### `--original_dense_shards` — branch, not in main yet

**Type/range:** text/enum; 0 or1. **Default:** 0 **Commands:** load, generate, serve (pending O; unavailable in S). **Placement:** engine_rnd_o only; see source.

**Mechanics.** Shard original full-K attention dense output products and gather losslessly.

**Use and interactions.** Original exact TP4_PRO, precision/reference/CMP-reference, native PRO, FP32 wire; excludes other O pilots, split/owner/code paths, dead-half/tail variants and alternate products. EXL3 admission unchanged. Admission: Not parsed by this S base; requires owning track merge.

**Precision class:** same bits intended; device-unqualified. **Four-axis mapping:** Held original-weight balanced-exactness prefill/TTFT experiment; no S tuple sets a nonzero value. Reference/exact claims require separate proof.

**Measured effect.** O1cb6928/ff91cfe host preparation remains separate from device proof. XO18 dense starts0 of9 planned arms: 197 work seconds remained against a 900-second floor. This is a budget deferral, not a device or numerical failure. Default0; GPU identity/speed and any original balanced-exactness prefill/ttft mapping remain held; no S axis enables it (R&D log, 5 Nov 2026 02:42). Source: `source/engine/cli/` and shipped knob catalog.


### 8.16. Environment variables, debugging and sanitizers

<a id="knob-diag_draft_stages"></a>

#### `DIAG_DRAFT_STAGES`

**Type/range/default:** strtoul decimal then uint32 cast; absent means3 stages. **Mechanics/use:** Limit the draft stage loop to the smaller of the parsed count and the three model draft stages.0 executes no draft stage. This is not the strict CLI number parser; malformed strings and overflow do not gain normal CLI validation. **Precision and axes:** Changes draft computation; target-bit invariance across resulting verification forms is required. Raw diagnostic only, no S tuple. **Measured effect:** no isolated timing or whole-workload gain is established. Source: `source/models/deepseek_v41_flash/builder/ds41f_program_head.c`.


```sh
DIAG_DRAFT_STAGES=1 anemone generate --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=2048 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=2 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --card_memory_kept_free_mib=0 --draft_policy=0 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 messages.json tokenizer.bin model.exl3map
```

Check: `env_DIAG_DRAFT_STAGES` — environment supplied and argv parsed; diagnostic computation was not executed. Receipt: examples.json.

<a id="knob-diag_draft_skip_ffn"></a>

#### `DIAG_DRAFT_SKIP_FFN`

**Type/range/default:** exact string1 enables; absent/other strings disable. **Mechanics/use:** Skip FFN sites in the draft stage probe. This deliberately changes draft computation and is not a production speed recipe. **Precision and axes:** Draft-only conditional/order-changing if target verification forms change. No axis admission. **Measured effect:** no isolated timing or whole-workload gain is established. Source: `source/models/deepseek_v41_flash/builder/ds41f_program_head.c`.


```sh
DIAG_DRAFT_SKIP_FFN=1 anemone generate --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=2048 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=2 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --card_memory_kept_free_mib=0 --draft_policy=0 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 messages.json tokenizer.bin model.exl3map
```

Check: `env_DIAG_DRAFT_SKIP_FFN` — environment supplied and argv parsed; diagnostic computation was not executed. Receipt: examples.json.

<a id="knob-diag_draft_probe"></a>

#### `DIAG_DRAFT_PROBE`

**Type/range/default:** presence; absent by default. **Mechanics/use:** With the required batch-join kernel, expose stage0 intermediate query/attention/rotation streams in the logits probe layout and omit normal head/following work. It can affect preparation of the joined draft path. Output is diagnostic, not valid ordinary draft logits. **Precision and axes:** Draft diagnostic with altered semantics; no normal exactness or performance claim and no automatic axis mapping. **Measured effect:** no isolated timing or whole-workload gain is established. Source: `source/models/deepseek_v41_flash/builder/ds41f_program_head.c`, `source/models/deepseek_v41_flash/tensor_parallel/ds41f_tp_program_tensors.c`.


```sh
DIAG_DRAFT_PROBE=1 anemone generate --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=2048 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=2 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --card_memory_kept_free_mib=0 --draft_policy=0 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 messages.json tokenizer.bin model.exl3map
```

Check: `env_DIAG_DRAFT_PROBE` — environment supplied and argv parsed; diagnostic computation was not executed. Receipt: examples.json.

## 9. Complete recipes and measured tradeoffs

### 9.1 C1 code: fixed-depth EXL3 THIN

Use the TP4_EXL3 quick start for the canonical one-slot fixed-five recipe. Its concrete target-head strategy matters: `tp_head_shards=1`, `tp_head_stream=1`, `tp_draft_shards=1`, `tp_draft_layers=0`. The S06 short window at four CMPs/180 W and 65,536 context measured code **231.0 tok/s**, prose **159.0**, structured **330.1** per stream; cold-prefill median **3,909 tok/s**, Fraser C1 median/worst TTFT **1,379.4 / 1,395.1 ms**, and 15/15 native/text/count/finish matches. These are the pinned S06 joint recipe's measurements, not a rerun of a development build of 5 Nov 2026 or a per-knob gain. Pinned Track S thin_fixed evidence.\*

\* outdated: measured with the development builds identified above (5 November 2026, checkpoint 1017).


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=2048 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=2 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --card_memory_kept_free_mib=0 --draft_policy=0 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --session_slots=1 --prefix_reuse=0 tokenizer.bin model.exl3map
```

Check: `recipe_c1_code` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


Changing only fixed policy 0 to cost policy 1 in the controlled S06 comparison retained eight token IDs but changed six selected F32 logits, maximum about `7.63e-5`. Matching decoded text alone therefore does not establish target-bit invariance. The current head flags were held equal in that pair; the observation does not isolate head sharding as the cause. The omitted-policy default of a development build of 5 Nov 2026 is described separately in the draft entries.

### 9.2 C8 mixed serving: BATCH with bounded decode opportunities

This reproducible baseline prepares eight BATCH forms and eight slots, uses one pipeline step, disables legacy prefix reuse, and gives ready decoders one round between 1,024-row prompt chunks. It is a starting recipe for mixed traffic, not a qualification of the held all-balanced axis tuple. Fixed policy 0 is explicit. To evaluate the **configured-concurrency default inherited by a development build of 5 Nov 2026**, remove the policy and price overrides as a separate experiment; explicitly writing policy 2 does not trigger the same automatic menu insertion.


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=1 --step_graphs=1 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_learned_acceptance=1 --draft_base_us=13000 --draft_tail_us=0 --draft_row_us=1200 --tp_split_least_rows=512 --card_memory_kept_free_mib=0 --batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8 --batch_wide_head=1 --batch_draft_rows=1 --draft_policy=0 --batch_core_once=3 --draft_session_acceptance=0 --batch_plan_ties=0 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --session_slots=8 --prefill_first=1 --prefix_reuse=0 --prefill_decode_rows=1024 --prefill_decode_rounds=1 --prefill_decode_waiters=0 --prefill_order=2 tokenizer.bin model.exl3map
```

Check: `recipe_c8_mixed` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


The following command exercises the actual omitted-policy default of a development build of 5 Nov 2026 on the canonical eight-slot BATCH geometry. It omits policy, learning, prior, core and menu overrides. The parser resolves rate2, learn1,14300/0/690us, core3 and the eight measured prices. Its receipt stores all resolved arrays; this is the command to compare when checking the newly shipped default.


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=1 --step_graphs=1 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=1 --speculative=2 --draft_block=5 --draft_positions=5 --tp_split_least_rows=512 --card_memory_kept_free_mib=0 --batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8 --batch_wide_head=1 --batch_draft_rows=1 --draft_session_acceptance=0 --batch_plan_ties=0 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --session_slots=8 --prefill_first=1 --prefix_reuse=0 --prefill_decode_rows=1024 --prefill_decode_rounds=1 --prefill_decode_waiters=0 --prefill_order=2 tokenizer.bin model.exl3map
```

Check: `recipe_omitted_policy_default` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


S04's older core2 BATCH recipe measured structured aggregate C1/C2/C4/C8 **335.3 / 451.5 / 612.8 / 784.6 tok/s**, code **265.3 / 295.8 / 376.4 / 468.1**, prose **163.6 / 217.5 / 290.6 / 381.8**; 141 comparisons matched. The core3 command above is a later strategy, so those numbers remain historical context. N's scoped code fixed0/menu0/core3 source29 medians were **265.799 / 296.778 / 377.579 / 470.281 tok/s**; the default-policy main integration has its own evidence. A joint recipe change is never an isolated speed claim for core3. Track S batch_fixed, R&D log of 5 Nov 2026.\*

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).

### 9.3 Long context and 1M

`--context_tokens=1048576` allocates capacity for **prompt plus generation per slot**. It is the default for every session (generate's and each served one's). It does not mean every step processes one million live tokens; serve's default `--session_slots=max` takes as many 1M sessions as the cards hold. See [the number of sessions that fit](#axes-sessions-that-fit). Use the following one-slot THIN form as a syntax-checked capacity recipe:


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=2 --step_graphs=1 --speculative=2 --draft_block=5 --draft_positions=5 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --card_memory_kept_free_mib=0 --draft_policy=0 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=0 --draft_learned_acceptance=0 --draft_session_acceptance=0 --batch_plan_ties=0 --draft_base_us=12700 --draft_tail_us=2200 --draft_row_us=2700 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --session_slots=1 --prefix_reuse=0 --context_tokens=1048576 --wide_rows=2048 tokenizer.bin model.exl3map
```

Check: `recipe_1m_thin` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


For BATCH at 1M, retain 1,024-row wide programs, tail128 and no fine ladder; the exact parser defaults already choose that family of tail settings. The recipe deliberately uses **one active slot** because the historical one-slot fit is not an eight-slot fit:


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=1 --step_graphs=1 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_learned_acceptance=1 --draft_base_us=13000 --draft_tail_us=0 --draft_row_us=1200 --tp_split_least_rows=512 --card_memory_kept_free_mib=0 --batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8 --batch_wide_head=1 --batch_draft_rows=1 --draft_policy=0 --batch_core_once=3 --draft_session_acceptance=0 --batch_plan_ties=0 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --prefill_first=1 --prefix_reuse=0 --prefill_decode_rows=1024 --prefill_decode_rounds=1 --prefill_decode_waiters=0 --prefill_order=2 --context_tokens=1048576 --session_slots=1 tokenizer.bin model.exl3map
```

Check: `recipe_1m_batch` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


Earlier one-slot (equivalent to a development build of 4 Nov 2026) boots left only **15 MiB THIN / 53 MiB BATCH** on the tight cards. Those are fragile, source-scoped allocation observations, not available-memory promises for this build, a different graph set, stable-prefix branch or a client workload. Do not extrapolate the 65,536-context rates to 1M. Two 1M slots, eight 1M slots and a larger program ladder require their own allocation and runtime evidence. COMPARISON_MATRIX.md P2, the R&D pipeline notes of 5 Nov 2026.

### 9.4 Fraser-style latency and long-prefill pauses

This BATCH variant keeps 1,024-row chunks but permits four decoder rounds per interval. It trades prompt-first-token work and aggregate rate for faster completion of already-started short replies:


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=1 --step_graphs=1 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_learned_acceptance=1 --draft_base_us=13000 --draft_tail_us=0 --draft_row_us=1200 --tp_split_least_rows=512 --card_memory_kept_free_mib=0 --batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8 --batch_wide_head=1 --batch_draft_rows=1 --draft_policy=0 --batch_core_once=3 --draft_session_acceptance=0 --batch_plan_ties=0 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --session_slots=8 --prefill_first=1 --prefix_reuse=0 --prefill_decode_rows=1024 --prefill_decode_waiters=0 --prefill_order=2 --prefill_decode_rounds=4 tokenizer.bin model.exl3map
```

Check: `recipe_fraser` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


The engine's own scheduling help reports the following four-CMP BATCH/order2/prefix-off workload: one 30K prompt plus four short streams, temperature zero, maximum 64 generated tokens; one short stream ends at EOS50. Completion is measured after first token; pause is the largest SSE content gap. Fraser replies are 2,048 tokens. These are measured pilots, not service-level bounds.

| Policy | Short median TTFT s | Short completion s | Largest pause s | Long TTFT s | Fraser C4/C8 median TTFT s | C4/C8 aggregate tok/s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Old order2 | 3.75\* | 11.53\* | 5.45\* | 14.29\* | 3.94 / 7.13\* | 321 / 384\* |
| 512/1 | 4.10\* | 5.70\* | 0.29\* | 16.16\* | 4.40 / 8.38\* | 312 / 358\* |
| 1024/4 | 4.36\* | 2.82\* | 0.46\* | 15.99\* | 4.61 / 9.25\* | 316 / 356\* |
| 256/8 | 5.08\* | 1.27\* | 0.21\* | 17.34\* | 7.93 / 18.77\* | 266 / 274\* |
| Waiter512/4 | 3.92\* | 3.84\* | 0.47\* | 15.32\* | 4.08 / 7.61\* | 316 / 368\* |
| Default1024/1 | 3.92\* | 7.77\* | 0.48\* | 15.38\* | 4.10 / 7.64\* | 322 / 373\* |

\* outdated: measured with the November 2026 scheduling builds (checkpoint 1017, individual dates not recorded here).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, 180 W each).
- **Host** AMD EPYC 9J14. **Program** the November 2026 scheduling builds (checkpoint 1017, individual dates not recorded here).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_EXL3 BATCH, order 2, prefix reuse off, temperature 0. Decode rows and rounds as listed.

</details>

Old and 512/1 have three Fraser batches; 1024/4 and 256/8 are one-batch pilots. Waiter512/4 and final1024/1 each have one Fraser batch per concurrency in the help's reported scope. Mixed texts equal solo controls. A smaller chunk cap and larger decode burst can reduce pauses while making new requests wait longer. Always retain the original final-tail plan. Captured native scheduling help.

### 9.5 Order 3 for concurrent short residuals

The TP4 map BATCH serve axes select order 3. Eligible short prompts without a chunk can finish together in one THIN turn. They keep order 2's fairness and exclusions for long chunks and decode turns. Without an order word the qualified 1,024-row cap with one round and no waiters gives order 2. Other raw routes take 0.


```sh
anemone serve --placement=tp4_exl3 --numerics=relaxed --cmp_order=reference --tp_wire_bf16=1 --rows=8 --wide_rows=1024 --full_steps=1 --prefill_cone=1 --chunks_in_flight=1 --pipeline_steps=1 --step_graphs=1 --exl3_tc_moe=1 --tp_head_mma=1 --tp_trunk_mma=1 --tp_ordered_wide=1 --tp_head_shards=1 --tp_head_stream=1 --tp_draft_shards=1 --tp_draft_layers=1 --speculative=2 --draft_block=5 --draft_positions=5 --draft_learned_acceptance=1 --draft_base_us=13000 --draft_tail_us=0 --draft_row_us=1200 --tp_split_least_rows=512 --card_memory_kept_free_mib=0 --batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8 --batch_wide_head=1 --batch_draft_rows=1 --draft_policy=0 --batch_core_once=3 --draft_session_acceptance=0 --batch_plan_ties=0 --exl3_tc_product_blocks=0 --tp_decode_round_once=0 --official_hc_rows=0 --session_slots=8 --prefill_first=1 --prefix_reuse=0 --prefill_decode_rows=1024 --prefill_decode_rounds=1 --prefill_decode_waiters=0 --prefill_order=3 tokenizer.bin model.exl3map
```

Check: `order3` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.


Startup requires the qualified BATCH recipe with 1,024 or 2,048 wide rows, BF16 column-owner sums, THIN bits and the exact plan. Combining3 with `prefix_reuse_exact=1|2`, `prefill_prefix_stable=1` or `session_fork=1` is refused even if another cache control is0. These joins lack the required cold-plan qualification. The refusal checks are in examples.json; defaults were not weakened to admit them. The shipped knob entry retains Track N's paired workload results with their own source epoch; this documentation refresh ran no GPU timing.

### 9.6 Original weights: TP4_PRO single and PP5 multiple

The original-weight quick starts are complete commands for both final-main routes: compatible TP4_PRO now resolves wide experts1, and the multi-session PP5 raw depth resolves5. The following S07 numbers are historical explicit slab/depth8 measurements, not measurements of those refreshed commands. An explicit depth8 remains available and is pinned by the original multiple-user decode axis tuple. Their fixed draft policy and numerical choices are pinned rather than inherited from EXL3. S07's TP4_PRO one-slot window measured code **207.49**, prose **150.90**, structured **288.00 tok/s** at 65,536 capacity, with selected8/256 and 15/15 request/text/count/finish agreement. PP5/depth8/eight slots measured aggregate C8 code **406.60**, prose **408.89**, structured **782.59 tok/s**, with 141/141 request comparisons and both selected-record references. Cold prefill, Fraser TTFT, long-prefill pauses and 1M work were not measured in those S07 windows. Pinned original strategy evidence.\*

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).

Pipeline depth eight beat depth five in all twelve same-epoch homogeneous cells, but this does not imply every mixed workload or latency metric improved. Native PRO remains enabled. Depth5 is now the raw default for qualifying multi-session serve; the separately pinned axis still chooses8. The explicit PP5 layer boundaries are part of the numerical recipe; moving them changes which arithmetic executes those layers.

### 9.7 The exactness=exact tier: original-weight reference profile

`--exactness=exact` selects the ordinary engine's **original-weight PP THIN serial M1 reference arithmetic**. It uses one session and a **512-token capacity including prompt and completion**. The pinned placement maps logical cards 0–4 to backend ordinals `0,1,3,4,2`; the native PRO holds target layers 29–39 and the head. Prepared release kernels, scratch, arenas and graphs are created before serving. This is an opt-in profile; `--official_reference` defaults to 0 outside it, and balanced arithmetic is unchanged.

A normal messages prompt is rendered and processed one token at a time:

```sh
anemone generate --exactness=exact --generated_tokens=256 messages.json tokenizer.bin original.anemone
```

Check: `reference_generate` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

Every ordinary valid temperature, top_p and seed is accepted without changing model arithmetic. For production sampling, set **T=1 / top_p=1** explicitly:

```sh
anemone serve --exactness=exact --temperature=1 --top_p=1 tokenizer.bin original.anemone
```

Check: `reference_serve` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

The 6 November 2026 parser retains the ordinary omitted-temperature default of 0; selecting the exact axis alone does not insert temperature=1. The explicit production command above avoids relying on a different sampler default. CLI temperature is finite and nonnegative; HTTP retains its ordinary 0–2 bound.

**Exact model logits are distinct from stochastic token identity.** The ordinary sampler consumes the official-exact F32 logit words; the profile adds no alternate rounding or sampler reduction. Drawn IDs match the pinned source on the admitted **T=0** fixtures. At T>0, Anemone's token/position hash, exponential race and existing top_p cutoff differ from the source's Torch exponential draws after softmax. The RNG and sampler order do not match, so stochastic token identity is not claimed. A valid T=1 run is not evidence of source-identical stochastic output.

The complete raw generate setting is available for inspecting the composite profile:

```sh
anemone generate --placement=pp5 --numerics=exact --cmp_order=reference --linear_profile=0 --linear_order=1 --pro_emulation=0 --official_hc_rows=1 --official_reference=1 --card_order=0,1,3,4,2 --rows=1 --context_tokens=512 --wide_rows=0 --full_steps=0 --chunks_in_flight=1 --pipeline_steps=1 --step_graphs=1 --speculative=0 --tp_pipeline_overlap=0 --original_chunk_core=0 --original_dense_staged=0 --original_wide_experts=0 --card_memory_kept_free_mib=0 '--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4' --temperature=1 --top_p=1 --generated_tokens=256 messages.json tokenizer.bin original.anemone
```

Check: `reference_generate_explicit` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

For the exact eight-ID source fixture, use the public prompt-token ingestion route instead of a messages filename. Tokenization and assistant-prefix insertion are bypassed; the file supplies prompt IDs only, never generated tokens or activations:

```sh
anemone generate --exactness=exact --temperature=0 --top_p=1 --seed=0 --generated_tokens=256 --ignore_eos=1 --prompt_token_ids=serial_m1_ids.json tokenizer.bin original.anemone
```

Check: `reference_source_ids` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

The public `serial_m1_ids.json` file contains:

```json
[0,128803,19417,566,345,11592,17437,16]
```

`--ignore_eos=0` is the ordinary default. The explicit value 1 above permits the fixed 256-draw comparison after the source EOS at draw 135. Normal serving retains EOS stopping. The ID array must be nonempty, contain only unsigned decimal vocabulary IDs, and leave at least one context token for generation; this route accepts exactly one weight source. Serve does not accept `--prompt_token_ids`.

The server profile also selects `--session_slots=1 --prefix_reuse=0 --prefix_reuse_exact=0 --session_fork=0 --prefill_order=0 --original_batch=0`. Incompatible arithmetic/placement overrides, speculation and batching refuse admission. Images are unsupported. On TP4_EXL3, exact selects reference arithmetic on quantized weights, outside the official original-weight reference.

```sh
anemone serve --placement=tp4_exl3 --exactness=exact tokenizer.bin model.exl3map
```


Qualified scope and cost are inherited from Track R's `USAGE_REFERENCE_v4.md`, `COSTS.md`, `REPORT_v4.md` and final merge receipts. XR62 passes both autonomous 256-draw public-axis CLI/source-ID and selected-F32 comparisons, the 263-full-head prelude and all 40 block/carry endpoints at positions 0–7 (40,555,520 represented F32 values, zero differing bits). XR63 preserves the canonical default hashes at both widths. XR66 supersedes the earlier temperature refusal: all 16 T=0 HTTP IDs/text/native counts/finish reasons match the CLI; T=1 returns HTTP 200, completes 16 tokens and finishes with length. These are the recorded source/operator/state/fixture scopes; this docs refresh reran parser checks only.

The full-step C1 source fixture costs **124.392 ms exact versus 12.7745 ms PP5 control: 9.7375×, approximately 9.7×**. Four CMPs were at 180 W and the PRO was unchanged, with R builds/tests idle and empty compiler snapshots. The separate ordinary Fraser default-off/pristine-a4 medians were 13.000 ms each. C8 and new per-operation CMP shares were not measured. Native PRO packed FP8 is selected only for the measured C1 WQB/WoB shapes; none of these observations is a general profile speed promise.\*

\* outdated: measured with the November 2026 development builds (checkpoint 1017, individual run date not recorded).

**Open scope:** standard batched-prompt prefill, prefill/decode shape switching, the physical 4,096-position ring wrap, rollback/speculation, TP placements, image execution, contexts above 512 and stochastic RNG identity. The bounded all-visible index form selects chronologically; unused raw index scores are omitted. Matching the reference stochastic sampler is a possible follow-up, not a claim of this release. The raw EXL3 FP32-wire `--numerics=exact` experiment elsewhere in this manual remains separate from original-weight `--exactness=exact`.

## 15. Compact serve-flag reference

**On main `69d4d967880fb39c9ed3f82bf646f95149374d04`, the 6 November 2026 build.** This is the compact companion to the sections above. It lists every flag the final-main serve parser accepts; it does not import the older production tree's transport/scheduler switches.

Defaults are stated for PP5, TP4_PRO and TP4_EXL3 wherever they differ. Unqualified numeric defaults apply to all three. A conditional default is part of a recipe: omitted pipeline depth becomes5 only for qualifying PP5 multi-session DSpark serve; compatible TP4_PRO wide experts become1; explicit values retain precedence. Four unset axes insert nothing. PRO uses class120 native/sm_120a math by default; `pro_emulation=1` is the opt-in class80 emulation and is refused by current TP startup.

All 170 flag lines have a successful native-parser receipt in serve_flags.json and examples.json, including their full argv. Each line names its check ID; it is a reference entry, not a standalone shell command. Parsing stops before model/socket/backend use. Resource, model, arithmetic, producer capability and runtime gates still apply.

Every option precedes tokenizer tables and the weight source, uses exact `--name=value` spelling except the dedicated help flag, and is unique by spelling. The two depth aliases share a value but separate occurrence counters: if both are given, the later wins. `help axes` and `help knobs [prefix]` are additional main help commands, documented in the manual.

Copy32, snapshot v5, TP5/M25 and pending O query/dense-shard controls are branch-only and are excluded from this main serve list. Reference component APIs being shipped does not enable them in serving; official_hc_rows defaults0.

### Loader and turbo replicas

- [`--card_order`](../../USAGE.md#knob-card_order) — **Default:** Automatic backend enumeration/fill; TP4_EXL3 auto-selects four CMPs. The table's zero is array storage, not a request for card0 only. **Meaning:** Choose backend card ordinals in stage-fill order. Check: `knob_card_order` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--reader_threads_per_copy`](../../USAGE.md#knob-reader_threads_per_copy) — **Default:** 4. **Meaning:** Allocate this many asynchronous readers per pack copy. Check: `knob_reader_threads_per_copy` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_load_threads`](../../USAGE.md#knob-tp_load_threads) — **Default:** 32. **Meaning:** Load TP card weights concurrently; zero keeps the serial loader. Check: `knob_tp_load_threads` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--turbo_load`](../../USAGE.md#knob-turbo_load) — **Default:** 1. **Meaning:** Discover and read receipted replicas beside the given copies, on drives holding none of them; 0: exactly the given copies. Check: `knob_turbo_load` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--map_reads`](../../USAGE.md#knob-map_reads) — **Default:** 4 auto:3 when receipted replicas are found, otherwise1. **Meaning:** Choose buffered/direct EXL3-map reads and page-cache eviction policy. Check: `knob_map_reads` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_load_host_threads`](../../USAGE.md#knob-tp_load_host_threads) — **Default:** 16; explicit0 inherits tp_load_threads. **Meaning:** Load the host arena with this many workers; zero follows TP load threads. Check: `knob_tp_load_host_threads` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_load_copy_split`](../../USAGE.md#knob-tp_load_copy_split) — **Default:** 2. **Meaning:** Choose each TP load read's copy: roles with stealing (2), fixed roles (1) or soonest (0). Check: `knob_tp_load_copy_split` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_load_reads_per_copy`](../../USAGE.md#knob-tp_load_reads_per_copy) — **Default:** 0. **Meaning:** Limit TP in-flight reads per copy; zero is unlimited. Check: `knob_tp_load_reads_per_copy` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Memory, slots, context and 1M

- [`--card_memory_kept_free_mib`](../../USAGE.md#knob-card_memory_kept_free_mib) — **Default:** 0. **Meaning:** Subtract this many MiB from each card's placement budget. Check: `knob_card_memory_kept_free_mib` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--kernel_stack_release`](../../USAGE.md#knob-kernel_stack_release) — **Default:** 1. **Meaning:** Give the driver's memory for kernels' local memory, which no kernel here uses, back to the cards before the fit.
- [`--session_slots`](../../USAGE.md#knob-session_slots) — **Default:** max on `serve`: as many as fit. **Meaning:** Allocate this many independent active session slots. Check: `knob_session_slots` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--wide_rows`](../../USAGE.md#knob-wide_rows) — **Default:** 0. **Meaning:** Prepare a wide prefill program of this many rows; zero disables it. Check: `knob_wide_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--rows`](../../USAGE.md#knob-rows) — **Default:** 1 on every raw placement; the usable speculative TP recipes explicitly select 8, the thin steps of TP4_EXL3 (since v0.0.19) `8,6`. **Meaning:** Set ordinary THIN step row capacity (and proposal capacity minus one). Check: `knob_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--context_tokens`](../../USAGE.md#knob-context_tokens) — **Default:** 1048576 per slot. **Meaning:** Allocate the maximum prompt-plus-generation context per slot. Check: `knob_context_tokens` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--layout`](../../USAGE.md#knob-layout) — **Default:** automatic fill **Meaning:** Override the pipeline splits' (PP5, PP4_FITQ2, PP5_FITQ2) unit placement. Check: `knob_layout` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Prefill and chunk planning

- [`--full_steps`](../../USAGE.md#knob-full_steps) — **Default:** 1. **Meaning:** Use full programs behind the prefill front. Check: `knob_full_steps` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--chunks_in_flight`](../../USAGE.md#knob-chunks_in_flight) — **Default:** 1. **Meaning:** Bound chunk steps in flight; one uses the exact cone planner. Check: `knob_chunks_in_flight` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_margin`](../../USAGE.md#knob-prefill_margin) — **Default:** 127. **Meaning:** Keep this many full rows beyond the prefill cone. Check: `knob_prefill_margin` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_fast_plan`](../../USAGE.md#knob-prefill_fast_plan) — **Default:** 0. **Meaning:** Choose the largest fitting prefill program instead of the exact plan. Check: `knob_prefill_fast_plan` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_chunk_rows`](../../USAGE.md#knob-prefill_chunk_rows) — **Default:** 0. **Meaning:** Cap all exact-plan prefill chunks. Check: `knob_prefill_chunk_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_cone_skip`](../../USAGE.md#knob-prefill_cone_skip) — **Default:** 1. **Meaning:** Skip dead cone work; modes two/three extend the retained optimization. Check: `knob_prefill_cone_skip` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_tail_rows`](../../USAGE.md#knob-prefill_tail_rows) — **Default:** 0 when ineligible;128 with eligible wide1024 or BATCH;448 with eligible wide2048+ THIN and with TP4_FITQ2 BATCH. Other BATCH retains128. **Meaning:** Prepare 128/320/448-row full tail programs; zero disables them. Check: `knob_prefill_tail_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_ladder_1024`](../../USAGE.md#knob-prefill_ladder_1024) — **Default:** 1. **Meaning:** Add 1024-row programs below larger wide programs. Check: `knob_prefill_ladder_1024` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_ladder_1536`](../../USAGE.md#knob-prefill_ladder_1536) — **Default:** 2 on the starts of [`--prefill_pairs`](../../USAGE.md#knob-prefill_pairs) except four sessions at 2,048 rows; 1 otherwise. **Meaning:** Add 1536-row programs below larger wide programs; 2 also prepares a second one for a lone cold prompt. Check: `knob_prefill_ladder_1536` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_ladder_fine`](../../USAGE.md#knob-prefill_ladder_fine) — **Default:** 1 for wide2048+ THIN;0 for BATCH or smaller wide programs. **Meaning:** Add 1792/1280/768-row exact-plan programs. Check: `knob_prefill_ladder_fine` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_ladder_halves`](../../USAGE.md#knob-prefill_ladder_halves) — **Default:** 0. **Meaning:** Add chunks of 512 and 128 rows between those of 1,024, 256 and 64 (PP5 and PP5_FITQ2 with shared chunks): the same bits, a prompt's end in fewer chunks.
- [`--prefill_front_tail`](../../USAGE.md#knob-prefill_front_tail) — **Default:** 0 without tail;1 with other tails;2 with tail448. **Meaning:** Use tail programs for the front region; two also uses the longer full tails. Check: `knob_prefill_front_tail` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_tail_overlay`](#knob-prefill_tail_overlay) — **Default:** 1. **Meaning:** Overlay tail TC MoE workspace on prefill workspace. Check: `knob_prefill_tail_overlay` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_tail_sets`](#knob-prefill_tail_sets) — **Default:** 1. **Meaning:** Run tail trunk products over their 64-row groups in one launch. Check: `knob_prefill_tail_sets` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_thin_tail`](../../USAGE.md#knob-prefill_thin_tail) — **Default:** 2 on the usual TP4_FITQ2 starts where the graphs fit; 1 with a tail and no BATCH; 0 otherwise. **Meaning:** Use 16..56-row programs for rows below a 64-row tail; 2 keeps the 32- and 48-row ones for a lone cold prompt. Check: `knob_prefill_thin_tail` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_dead_halves`](#knob-prefill_dead_halves) — **Default:** 2. **Meaning:** Trim cone-dead sums; mode two also trims dead copies. Check: `knob_prefill_dead_halves` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_row_owners`](#knob-prefill_row_owners) — **Default:** 0. **Meaning:** 1 reads long prompts on TP4_FITQ2 with the 2.60 map in chunks of 8,192 rows that the four cards share out: the same bits, a sooner first token from about 8,000 tokens, a later one for short prompts.
- [`--prefill_row_waits`](#knob-prefill_row_waits) — **Default:** 2. **Meaning:** When the experts' results of these chunks go back; 0 waits for every card.
- [`--prefill_row_heads`](#knob-prefill_row_heads) — **Default:** 1. **Meaning:** One launch for two groups of sixteen heads in these chunks.
- [`--prefill_pairs`](../../USAGE.md#knob-prefill_pairs) — **Default:** 1 where it is measured and fits, otherwise 0. **Meaning:** Two small steps of a lone short prompt overlap: the same bits, a sooner first token.
- [`--prefill_cone`](../../USAGE.md#knob-prefill_cone) — **Default:** 0. **Meaning:** Use a bounded front region with a prepared prefill cone. Check: `knob_prefill_cone` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_prefix_stable`](../../USAGE.md#knob-prefill_prefix_stable) — **Default:** 0. **Meaning:** Use fixed-capacity prefill forms with closed eight-row prefixes. Check: `stable_prefix` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Decode and scheduling

- [`--batch_rows`](../../USAGE.md#knob-batch_rows) — **Default:** No BATCH list (zero-filled internal array); THIN programs are prepared. **Meaning:** Prepare BATCH programs at these row capacities instead of THIN programs. Check: `knob_batch_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_context_slabs`](#knob-batch_context_slabs) — **Default:** 0. **Meaning:** Process BATCH draft context in THIN-sized eight-row slabs. Check: `knob_batch_context_slabs` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_thin_bits`](#knob-batch_thin_bits) — **Default:** 1. **Meaning:** Use THIN numerical splits in BATCH trunk/head/TC-MoE products. Check: `knob_batch_thin_bits` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_tc_paired`](#knob-batch_tc_paired) — **Default:** 0. **Meaning:** Pair TC MoE short forms from this many BATCH rows; zero disables pairing. Check: `knob_batch_tc_paired` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_row_sets`](#knob-batch_row_sets) — **Default:** 0. **Meaning:** Use trunk-product row sets above the grouped-row threshold. Check: `knob_batch_row_sets` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_core_once`](#knob-batch_core_once) — **Default:** PP5/TP4_PRO and other original placements: 2; TP4_EXL3 THIN: 3. **Meaning:** Compute BATCH attention core once; mode2 adds window writes and mode3 pools/deferred slots. Check: `knob_batch_core_once` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_grouped_rows`](#knob-batch_grouped_rows) — **Default:** 16. **Meaning:** Use grouped THIN trunk forms through this BATCH row count. Check: `knob_batch_grouped_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_step_us`](../../USAGE.md#knob-batch_step_us) — **Default:** No raw prices. Eligible omitted-policy measured EXL3 BATCH receives19500,21500,28600,30000,32000,39000,46000,58000us. Explicit policy or costs preserve their former behavior. **Meaning:** Supply per-program measured costs for the BATCH expected-token planner. Check: `knob_batch_step_us` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_verifiers`](../../USAGE.md#knob-batch_verifiers) — **Default:** Unset/derived with the BATCH geometry; not a literal single verifier0. **Meaning:** Supply each BATCH program's drafting-session capacity. Check: `knob_batch_verifiers` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_first`](../../USAGE.md#knob-prefill_first) — **Default:** 0. **Meaning:** Prefer another session's wide/full prefill chunk before ordinary steps. Check: `knob_prefill_first` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_order`](../../USAGE.md#knob-prefill_order) — **Default:** 2 only for the qualified default BATCH1024 cap/round/waiter combination;0 otherwise. **Meaning:** Choose round-robin chunks, command arrival order, shortest remaining prompt or shared short residuals. Check: `knob_prefill_order` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_order_wait`](../../USAGE.md#knob-prefill_order_wait) — **Default:** 16. **Meaning:** Bound shortest-order waiting in serving scheduler ticks. Check: `knob_prefill_order_wait` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_lead_chunks`](../../USAGE.md#knob-prefill_lead_chunks) — **Default:** 1; 3 with `--focus=ttft` on PP5. **Meaning:** Give the prompt nearest its end this many chunks a turn: the first answer sooner, the last one later, a lower total rate.
- [`--prefill_shared_chunks`](../../USAGE.md#knob-prefill_shared_chunks) — **Default:** 1 for a serve on PP5 or PP5_FITQ2 with the reference CMP order, the exact plan and its chunks in turns; else 0. **Meaning:** Let a prefill chunk hold the next rows of several prompts, sized by the rows they have left: the same bits, sooner first tokens for short prompts and for prompts that arrive together.
- [`--prefill_mixed_chunks`](../../USAGE.md#knob-prefill_mixed_chunks) — **Default:** with shared chunks 1 on PP5 and 2 on PP5_FITQ2, otherwise 0. PP5 takes 0 with prefill focus. **Meaning:** Fill a short prompt's chunk with the next rows of a long one beside it: the same bits, a much sooner first token for a short prompt or a follow-up behind a long prompt. See [measurements](../../USAGE.md#knob-prefill_mixed_chunks).
- [`--prefill_decode_every`](../../USAGE.md#knob-prefill_decode_every) — **Default:** 0. **Meaning:** Insert one decode round after this many head chunks; zero disables it. Check: `knob_prefill_decode_every` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_decode_waiters`](../../USAGE.md#knob-prefill_decode_waiters) — **Default:** 0 on every no-axis route. **Meaning:** Keep whole chunks/one round while multiple prompts wait. Check: `knob_prefill_decode_waiters` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_decode_rounds`](../../USAGE.md#knob-prefill_decode_rounds) — **Default:** 1 (including qualified BATCH), unless explicitly overridden. **Meaning:** Run this many ordinary decode rounds between capped chunks. Check: `knob_prefill_decode_rounds` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefill_decode_rows`](../../USAGE.md#knob-prefill_decode_rows) — **Default:** 1024 for a qualified BATCH serve; `--wide_rows` for a TP4_EXL3 or TP4_FITQ2 thin serve of several sessions; else 0. An explicit 0 opts out. **Meaning:** Cap prefill chunks while decoders are active. Check: `knob_prefill_decode_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Draft and speculative policy

- [`--tp_draft_shards`](#knob-tp_draft_shards) — **Default:** 0. **Meaning:** Shard draft head, Markov projection and sampler with the target head. Check: `knob_tp_draft_shards` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_draft_layers`](#knob-tp_draft_layers) — **Default:** 0; 1 with `--focus=decode` and in the `--concurrency=multiple` sets of the TP4 splits of a map. **Meaning:** Tensor-parallelize the draft model's three layers. Check: `knob_tp_draft_layers` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_draft_rows`](#knob-batch_draft_rows) — **Default:** 0. **Meaning:** Batch verifier draft rows into the BATCH program. Check: `knob_batch_draft_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_wide_head`](#knob-batch_wide_head) — **Default:** 0. **Meaning:** Use the wide target head for BATCH verification. Check: `knob_batch_wide_head` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_draft_slots_head`](#knob-batch_draft_slots_head) — **Default:** 0. **Meaning:** Run one verifier's draft head across eight slots at each position. Check: `knob_batch_draft_slots_head` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_bf16_rows`](#knob-draft_bf16_rows) — **Default:** 0. **Meaning:** Use BF16 rows for draft attention products. Check: `knob_draft_bf16_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_draft_wide`](#knob-batch_draft_wide) — **Default:** 3. **Meaning:** Widen draft work: one sums/posts, two products, three cores. Check: `knob_batch_draft_wide` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_bf16_operands`](#knob-draft_bf16_operands) — **Default:** 0. **Meaning:** Use BF16 operands for class-80 draft quantized products. Check: `knob_draft_bf16_operands` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_learned_acceptance`](../../USAGE.md#knob-draft_learned_acceptance) — **Default:** PP5/TP4_PRO and other original placements: 0; TP4_EXL3 THIN: 1. **Meaning:** Update the draft policy's shared confidence table from outcomes. Check: `knob_draft_learned_acceptance` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_session_acceptance`](../../USAGE.md#knob-draft_session_acceptance) — **Default:** 0. **Meaning:** Scale proposal acceptance by the current session's measured outcomes. Check: `knob_draft_session_acceptance` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--batch_plan_ties`](../../USAGE.md#knob-batch_plan_ties) — **Default:** 0. **Meaning:** Cut planned drafts only between unequal predicted reach. Check: `knob_batch_plan_ties` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_start_economic`](../../USAGE.md#knob-draft_start_economic) — **Default:** 1. **Meaning:** Start DSpark at policy depth instead of a single-proposal probe. Check: `knob_draft_start_economic` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--speculative`](../../USAGE.md#knob-speculative) — **Default:** PP5/TP4_PRO and other original placements: 0; TP4_EXL3 THIN: 2. **Meaning:** Choose off, n-gram lookup, checkpoint DSpark or hybrid proposals. Check: `knob_speculative` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_policy`](../../USAGE.md#knob-draft_policy) — **Default:** PP5/TP4_PRO: cost1. EXL3 single-slot THIN: fixed0; BATCH or multiple slots: rate2. **Meaning:** Choose fixed, cost, rate or adaptive proposal-depth selection. Check: `knob_draft_policy` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_threshold`](../../USAGE.md#knob-draft_threshold) — **Default:** 100. **Meaning:** Set the minimum draft confidence in thousandths. Check: `knob_draft_threshold` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_base_us`](../../USAGE.md#knob-draft_base_us) — **Default:** PP5/TP4_PRO and other original placements: 12700; TP4_EXL3 THIN: 14300. **Meaning:** Estimate the base verification-step cost in microseconds. Check: `knob_draft_base_us` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_tail_us`](../../USAGE.md#knob-draft_tail_us) — **Default:** PP5/TP4_PRO and other original placements: 2200; TP4_EXL3 THIN: 0. **Meaning:** Estimate fixed tail cost in microseconds. Check: `knob_draft_tail_us` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_row_us`](../../USAGE.md#knob-draft_row_us) — **Default:** PP5/TP4_PRO and other original placements: 2700; TP4_EXL3 THIN: 690. **Meaning:** Estimate each additional verification row's cost in microseconds. Check: `knob_draft_row_us` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_probe_rounds`](../../USAGE.md#knob-draft_probe_rounds) — **Default:** 8; 3 on a serve of PP5_FITQ2 and PP4_FITQ2, but 8 there with `--concurrency=single` and `--axes=off`. **Meaning:** Give one proposal after this many policy rounds without a device draft. Check: `knob_draft_probe_rounds` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--hybrid_lookup_prior`](../../USAGE.md#knob-hybrid_lookup_prior) — **Default:** 500. **Meaning:** Set lookup acceptance prior in thousandths. Check: `knob_hybrid_lookup_prior` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--hybrid_lookup_min`](../../USAGE.md#knob-hybrid_lookup_min) — **Default:** 3. **Meaning:** Use lookup in hybrid mode only from this n-gram length. Check: `knob_hybrid_lookup_min` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_block`](../../USAGE.md#knob-draft_block) — **Default:** 5. **Meaning:** Set the device draft block capacity. Check: `knob_draft_block` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_positions`](../../USAGE.md#knob-draft_positions) — **Default:** Raw cap7; DSpark/hybrid with default block5 clips an omitted cap to5. An explicit cap above the allocated block refuses. **Meaning:** Bound proposals verified per round. Check: `knob_draft_positions` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--speculative_depth`](../../USAGE.md#knob-speculative_depth) — **Default:** Same destination as draft_positions: raw7, default DSpark clip5. Each spelling is unique, but supplying both distinct aliases is accepted on main and the later value wins. Prefer one spelling. **Meaning:** Alias of draft_positions. Check: `knob_speculative_depth` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--lookup_ngram_max`](../../USAGE.md#knob-lookup_ngram_max) — **Default:** 4. **Meaning:** Set the longest lookup suffix searched. Check: `knob_lookup_ngram_max` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--lookup_ngram_min`](../../USAGE.md#knob-lookup_ngram_min) — **Default:** 2. **Meaning:** Set the shortest lookup suffix searched. Check: `knob_lookup_ngram_min` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_calibration`](../../USAGE.md#knob-draft_calibration) — **Default:** none **Meaning:** Override draft acceptance priors in mode/position/bin order. Check: `knob_draft_calibration` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft`](../../USAGE.md#knob-draft) — **Default:** off **Meaning:** Select speculative proposal source by name. Check: `knob_draft` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Attention, index and Engram

- [`--tp_attention_owner`](#knob-tp_attention_owner) — **Default:** 0. **Meaning:** Keep experimental TP4 attention state on its owning rank. Check: `knob_tp_attention_owner` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_exact_dense`](#knob-tp_exact_dense) — **Default:** 1. **Meaning:** Use exact output-sharded attention dense products on the FP32 EXL3 recipe. Check: `knob_tp_exact_dense` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_gather_balance`](#knob-tp_gather_balance) — **Default:** 0. **Meaning:** Assign chunk index/router work to narrower expert ranks (four policies). Check: `knob_tp_gather_balance` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_pool_chunk`](#knob-tp_pool_chunk) — **Default:** 1. **Meaning:** Prepare pooled entries/keys before chunk-slab scans. Check: `knob_tp_pool_chunk` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_pool_gather`](#knob-tp_pool_gather) — **Default:** 1. **Meaning:** Partition pooled-source compressor rows over ranks and gather results. Check: `knob_tp_pool_gather` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_router_first_whole`](#knob-tp_router_first_whole) — **Default:** 0. **Meaning:** Compute first-half router rows on every rank without gathering. Check: `knob_tp_router_first_whole` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_router_gather_rows`](#knob-tp_router_gather_rows) — **Default:** 4096 with a sum card, otherwise 2048 on TP4_FITQ2 and 1024 elsewhere. **Meaning:** Gather a half's router rows, a quarter a rank, from halves of at least N rows. Same bits.
- [`--tp_queries_piece`](#knob-tp_queries_piece) — **Default:** 1. **Meaning:** Project wide-program queries by piece alongside wq_b. Check: `knob_tp_queries_piece` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_index_span`](#knob-tp_index_span) — **Default:** 1. **Meaning:** Scan/select a span of chunk index rows per launch. Check: `knob_tp_index_span` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_core_compact_halves`](#knob-tp_core_compact_halves) — **Default:** 1. **Meaning:** Write split-half core results into compact wo_a rows. Check: `knob_tp_core_compact_halves` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_chunk_core`](#knob-tp_chunk_core) — **Default:** 1. **Meaning:** Run a chunk's attention core over the whole chunk. Check: `knob_tp_chunk_core` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_core_heads`](#knob-tp_core_heads) — **Default:** 0. **Meaning:** Limit attention-core heads per block; zero uses the measured rule. Check: `knob_tp_core_heads` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--attention_pool_fp4`](#knob-attention_pool_fp4) — **Default:** 0 (1 on PP5's exactness=fast rows). **Meaning:** Keep each attention pool entry as the reference's 288-byte FP4 record; lossy, PP5 and the TP4 splits of a map.
- [`--engram_shared`](../../USAGE.md#knob-engram_shared) — **Default:** 0. **Meaning:** Gather identical TP Engram inputs once into a shared pinned block. Check: `knob_engram_shared` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--engram_ahead`](../../USAGE.md#knob-engram_ahead) — **Default:** 1. **Meaning:** Gather the n-gram rows of a prompt's next chunk while the chunk before it runs, on TP placements at `--pipeline_steps=1`.
### MoE and expert products

- [`--exl3_expert_parts`](#knob-exl3_expert_parts) — **Default:** 4. **Meaning:** Choose four reference or eight alternate expert product parts. Check: `knob_exl3_expert_parts` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--exl3_fast_products`](#knob-exl3_fast_products) — **Default:** 1. **Meaning:** Use wide-kernel EXL3 products instead of the retained chain. Check: `knob_exl3_fast_products` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--exl3_wide_entry`](#knob-exl3_wide_entry) — **Default:** 1. **Meaning:** Run each chunk's EXL3 experts once over the full chunk. Check: `knob_exl3_wide_entry` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--exl3_tc_form`](#knob-exl3_tc_form) — 0 on TP4_EXL3, FP16 operands.
- [`--exl3_prefill_form`](#knob-exl3_prefill_form) — **Default:** 0. **Meaning:** Choose the operands of a mul1 map's prefill TC MoE products: FP16 (0) or two INT8 planes a value over weights rounded to a byte (1); not the same bits.
- [`--fitq2_dir`](../../USAGE.md#34-weight-family-and-model-folder) — downloaded folder of routed experts, used with the corresponding original weights.
- [`--fitq2_fast`](../../USAGE.md#34-weight-family-and-model-folder) — fast kernel selection with the same bits. The [fast presets](../../PRESETS.md#what-fast-switches) set other options.
- [`--exl3_tc_moe`](#knob-exl3_tc_moe) — **Default:** 0. **Meaning:** Use GNmac-style tensor-core EXL3 routed MoE products. Check: `knob_exl3_tc_moe` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--exl3_tc_product_blocks`](#knob-exl3_tc_product_blocks) — **Default:** 0. **Meaning:** Override the two EXL3 TC-MoE product grids in THIN/BATCH programs. Check: `knob_exl3_tc_product_blocks` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--exl3_expert_rotation`](#knob-exl3_expert_rotation) — **Default:** 3 on TP4_EXL3 (its entry says where), 4 in TP4_FITQ2's BATCH set, else 0. **Meaning:** Rotate the routed experts' TC chunks across four ranks or three non-head ranks, per expert (1, 2) or per layer (3, and 4: level with --tp_draft_layers=1). Check: `knob_exl3_expert_rotation` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_router_mma`](#knob-tp_router_mma) — **Default:** 0. **Meaning:** Use split-K tensor-core BATCH router products (two alternate modes). Check: `knob_tp_router_mma` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--exl3_tcp_two_blocks`](#knob-exl3_tcp_two_blocks) — **Default:** 1. **Meaning:** Launch prefill TC MoE products at two blocks per multiprocessor. Check: `knob_exl3_tcp_two_blocks` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Tensor transport, graphs and overlap

- [`--tp_parallel_launch`](../../USAGE.md#knob-tp_parallel_launch) — **Default:** 2 on TP4_FITQ2 and TP4_EXL3 (a front step's groups only), else 0. **Meaning:** Launch each TP card's graph groups from a separate host thread; startup starts these launchers by itself whenever TP segments run eager (`--step_graphs=0`, or a card whose step graphs are full), whatever the knob says (v0.0.10-beta). Check: `knob_tp_parallel_launch` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_graph_parts`](#knob-tp_graph_parts) — **Default:** 1. **Meaning:** Partition each card's graph behind the prefill cone. Check: `knob_tp_graph_parts` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_ordered_wide`](#knob-tp_ordered_wide) — **Default:** 0. **Meaning:** Use ordered-wide attention trunk products for EXL3 prefill. Check: `knob_tp_ordered_wide` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_graph_branches`](#knob-tp_graph_branches) — **Default:** 1. **Meaning:** Branch shared-expert work beside routed experts; mode two includes BATCH. Check: `knob_tp_graph_branches` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_piece_rings`](#knob-tp_piece_rings) — **Default:** 0. **Meaning:** Exchange BF16 wide results over 64-row pieces instead of eight-row slabs. Check: `knob_tp_piece_rings` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_trunk_shape_slices`](#knob-tp_trunk_shape_slices) — **Default:** 1. **Meaning:** Use the measured slice count per THIN trunk shard shape; zero forces four. Check: `knob_tp_trunk_shape_slices` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_bf16_slab_rings`](#knob-tp_bf16_slab_rings) — **Default:** 0. **Meaning:** Use BF16 slab-ring attention sums instead of whole-row FP32 accumulation. Check: `knob_tp_bf16_slab_rings` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_wide_exchange`](#knob-tp_wide_exchange) — **Default:** 5. **Meaning:** Choose wide transport: push, slab rings, owner sums or copy-engine rings. Check: `knob_tp_wide_exchange` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_split_overlap`](#knob-tp_split_overlap) — **Default:** 7, 5 on TP4_FITQ2. **Meaning:** Overlap layer halves and wide exchange with a chosen split schedule. Check: `knob_tp_split_overlap` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_split_least_rows`](#knob-tp_split_least_rows) — **Default:** 0. **Meaning:** Run chunks below this row count whole instead of split. Check: `knob_tp_split_least_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_launch_trims`](#knob-tp_launch_trims) — **Default:** 1. **Meaning:** Remove redundant ring-input copies and wo_b quantization launches. Check: `knob_tp_launch_trims` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_full_split_overlap`](#knob-tp_full_split_overlap) — **Default:** 0. **Meaning:** Override full-program split overlap; zero inherits tp_split_overlap. Check: `knob_tp_full_split_overlap` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_replicated_embedding`](#knob-tp_replicated_embedding) — **Default:** 1. **Meaning:** Embed input rows on every rank instead of handing off rank zero. Check: `knob_tp_replicated_embedding` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_images`](#knob-tp_images) — **Default:** 0. **Meaning:** Take images on a TP4 split of a map; the encoder on the card with the most room.
- [`--image_wide_blocks`](#knob-image_wide_blocks) — **Default:** 1. **Meaning:** Run the image encoder's products and attention in blocks of 128 rows; 0: of 16, the same bits, slower.
- [`--tp_compact_scratch`](#knob-tp_compact_scratch) — **Default:** 0 (1 on TP4_FITQ2). **Meaning:** Share a TP card's chunk scratch between launches that never need it at once: the prefill and tail expert workspaces over the attention core's arrays, the chunk's exchange regions one slot of BF16 inboxes.
- [`--tp_exchange_priority`](#knob-tp_exchange_priority) — **Default:** 0 (1 on TP4_EXL3 and TP4_FITQ2). **Meaning:** Run a chunk's exchange kernels ahead of the other launches ready beside them; the same bits.
- [`--tp_index_share`](#knob-tp_index_share) — **Default:** 0 (1 on TP4_FITQ2). **Meaning:** Share a thin step's full index scans over the four ranks, two rows a rank, and gather the selections; 2 a BATCH step's too; 3 only eight-row programs with at least four verifiers. Mode 4 includes every BATCH width with at least four verifiers.
- [`--tp_embedding_in_host`](#knob-tp_embedding_in_host) — **Default:** 2. **Meaning:** Keep one copy of the token embedding in page-locked host memory, read by every card over the bus, in place of a copy a card: 1 always, 2 only for a serve whose given `--session_slots=N` fits in no form without it, not at `--session_slots=max`.
- [`--tp_index_key_shares`](#knob-tp_index_key_shares) — **Default:** 2. **Meaning:** Let every card hold a quarter of the index keys of layers 2, 8 and 14 and exchange the cards' picks, in place of all of them on every card: 1 always, 2 only for a serve whose given `--session_slots=N` fits in no form without it, not at `--session_slots=max`.
- [`--tp_engram_split`](#knob-tp_engram_split) — **Default:** 1 on TP4_FITQ2, otherwise 0. **Meaning:** Split the two n-gram layers' key projection by stream over the four cards: each computes its own stream's key and the value and exchanges the gates.
- [`--tp_ring_column_owners`](#knob-tp_ring_column_owners) — **Default:** 1. **Meaning:** Assign BF16 ring ownership by column quarter for batch-independent addition order. Check: `knob_tp_ring_column_owners` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--routed_first`](#knob-routed_first) — **Default:** 1 on PP5_FITQ2 and TP4_FITQ2's BATCH, else 0. **Meaning:** Give the card to the routed experts' launches first where a step's shared expert runs beside them; the same bits.
- [`--step_shell_kernels`](#knob-step_shell_kernels) — **Default:** 1 on TP4_FITQ2's BATCH, 32 on PP5, PP5_FITQ2 and PP4_FITQ2, else 0. **Meaning:** Which launches outside the routed experts a decode step runs by kernels of fixed shapes; the same bits.
- [`--tp_ring_live_rows`](#knob-tp_ring_live_rows) — **Default:** 1 on TP4_FITQ2's BATCH, else 0. **Meaning:** Carry only the live rows of a BATCH step in the BF16 ring sums of attention and of the experts; the same bits; TP4 with the BF16 wire.
- [`--step_graphs`](../../USAGE.md#knob-step_graphs) — **Default:** 0. **Meaning:** Capture/replay prepared CUDA step graphs instead of eager launches. Check: `knob_step_graphs` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--pipeline_steps`](../../USAGE.md#knob-pipeline_steps) — **Default:** Before axis settings, a THIN serve with several sessions and a device or hybrid draft takes 5 on PP5, PP4_FITQ2 and PP5_FITQ2, or 2 on TP. Other raw starts take 1. The TP4 THIN axis base can supply 2 even for one session. On serve with multiple concurrency, PP5 takes 8 and the FITQ 2.0 pipelines take 5. An explicit depth wins. **Meaning:** Bound ordinary step pipeline depth. Check: `knob_pipeline_steps` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Precision, exactness, head and dense forms

- [`--tp_head_shards`](#knob-tp_head_shards) — **Default:** 0. **Meaning:** Shard target head products and sampling over TP4_EXL3 ranks. Check: `knob_tp_head_shards` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--decode_lane`](#knob-decode_lane) — **Default:** 0 (5 on PP5's and PP5_FITQ2's serve, 2 there with `--focus=prefill` or `ttft`). **Meaning:** While a prompt is read, run the decoders' thin steps on a second queue of each card, at most this many in flight while a prompt's step is; PP5, PP4_FITQ2 and PP5_FITQ2.
- [`--decode_lane_hold`](#knob-decode_lane_hold) — **Default:** 0; 100 with `--focus=decode` on PP5. **Meaning:** Let a prompt's chunk wait before its long launches while a decode step is on the card, at most this many percent of its own time: running answers faster, a prompt's first token later; the same bits; PP5, PP4_FITQ2 and PP5_FITQ2.
- [`--pair_users_from`](#knob-pair_users_from) — **Default:** 0 (7 on PP5_FITQ2's serve of 7 sessions or more). **Meaning:** From this many users who write answers at once on, a step of the pipeline takes several of them; the same bits; PP5, PP4_FITQ2 and PP5_FITQ2.
- [`--pair_max_users`](#knob-pair_max_users) — **Default:** 2 (4 on PP5_FITQ2's serve). **Meaning:** The most users in one step of `--pair_users_from` and `--lane_pair_users_from`, 2 to 4; with 3 or 4 their rounds are cut to the step's rows; the same bits; PP5, PP4_FITQ2 and PP5_FITQ2.
- [`--pair_target_rows`](#knob-pair_target_rows) — **Default:** 8. **Meaning:** The most rows of a step that three or four users share: 16 where so many of their proposals are likely to stand; the same bits; PP5_FITQ2.
- [`--pair_draft_top1`](#knob-pair_draft_top1) — **Default:** 0. **Meaning:** One routed expert a draft row in steps that several users share, not three; draft-only; PP5, PP4_FITQ2 and PP5_FITQ2.
- [`--lane_pair_users_from`](#knob-lane_pair_users_from) — **Default:** 0 (5 on PP5_FITQ2's serve of 5 sessions or more). **Meaning:** From this many users who write answers on, the decode lane's steps take several of them while a prompt is read; the same bits; PP5, PP4_FITQ2 and PP5_FITQ2.
- [`--lane_pair_steps`](#knob-lane_pair_steps) — **Default:** 0, as many as `--decode_lane` (3 on PP5_FITQ2's serve of 5 sessions or more). **Meaning:** The decode lane's steps in flight at most while they take several users; the same bits; PP5, PP4_FITQ2 and PP5_FITQ2.
- [`--lane_more_steps_from`](#knob-lane_more_steps_from) — **Default:** 0. **Meaning:** From so many users who write answers on, one step of the decode lane more in flight than `--lane_pair_steps` says while a prompt is read; same bits.
- [`--draft_quantized_head`](#knob-draft_quantized_head) — **Default:** 1 on PP5's and PP5_FITQ2's serve and generate, 0 elsewhere. **Meaning:** Draw the draft's proposals from 4-bit copies of the heads; the verified tokens do not change; PP5 and PP5_FITQ2.
- [`--draft_race_percent`](#knob-draft_race_percent) — **Default:** 120. **Meaning:** The weight of a proposed token's logit against the noise of the draft's draw at a temperature; the same tokens; PP5 with `--draft_quantized_head=1`.
- [`--draft_quantized_embedding`](#knob-draft_quantized_embedding) — **Default:** 1 on PP5 and PP5_FITQ2, 0 elsewhere. **Meaning:** Keep the draft's copy of embed.weight in int8 with a scale a row, 631 MiB less on the PRO; the verified tokens do not change; PP5, PP4_FITQ2 and PP5_FITQ2.
- [`--head_screen`](#knob-head_screen) — **Default:** 1 on PP5's and PP5_FITQ2's serve and generate beside the draft's two copies, 0 elsewhere. **Meaning:** Work out a token from a 5-bit copy of the head and the bfloat16 rows of the few tokens that can still win; the same tokens and logits; PP5 and PP5_FITQ2.
- [`--core_softmax_once`](#knob-core_softmax_once) — **Default:** 1. **Meaning:** Run the softmax of a prompt chunk's attention core once a row, not once a block of dims; the same bits; CMP 170HX cards.
- [`--core_row_blocks`](#knob-core_row_blocks) — **Default:** 2, on PP5_FITQ2 3. **Meaning:** Form a row's scores and its values in a prompt chunk's attention core with a block each, over spans of up to 512 rows in the experts' arrays: 1 in every chunk, 2 by load, while fewer sessions decode than read a prompt, 3 as 2 with fewer launches; the same bits; PP5, CMP 170HX cards.
- [`--expert_tile_rows`](#knob-expert_tile_rows) — **Default:** 256, on a TP split 512. **Meaning:** The rows from which a prompt chunk's original-format experts take tiles of up to 64 rows on a CMP card; the same bits.
- [`--index_keys_fp4`](#knob-index_keys_fp4) — **Default:** 0. **Meaning:** Keep each index key in 68 bytes, not 256, rounded as the reference rounds it; changes results slightly; PP5 and the TP4 splits of a map.
- [`--index_scan_segments`](#knob-index_scan_segments) — **Default:** 256. **Meaning:** Cut the keys of an index scan of 16 rows and more, a prompt chunk's or on PP5 a large BATCH decode step's, into at most N segments a launch, not by the context limit; the same bits; CMP 170HX cards.
- [`--index_span_kernels`](#knob-index_span_kernels) — **Default:** 0 (1 on PP5, PP5_FITQ2 and TP4_FITQ2). **Meaning:** Scan the index of a prompt chunk on layers 2, 8 and 14 by kernels made for its 32 to 64 rows of one session a launch; the same bits; CMP 170HX cards.
- [`--expert_scale_bits`](#knob-expert_scale_bits) — **Default:** 8. **Meaning:** Keep the scale codes of the original format's routed experts in 4 bits on the cards, 202.5 MiB less a layer; the same bits; the pipelines (PP5, PP4_FITQ2, PP5_FITQ2); PP5's concurrency=multiple gives a serve 4.
- [`--span_core`](#knob-span_core) — **Default:** 1. **Meaning:** Run a prompt chunk's attention cores and index scans over 64 rows a launch, not 8; the same bits; PP5, PP4_FITQ2 and PP5_FITQ2.
- [`--sampler_top_k_single`](#knob-sampler_top_k_single) — **Default:** 2. **Meaning:** Find top_k's bound in one pass, and with 2 a TP split's top_p nucleus from the shards' lists exchanged once, instead of 64 and 33 passes; the same bits.
- [`--tp_draft_top_p`](#knob-tp_draft_top_p) — **Default:** 0. **Meaning:** Let the draft's samplers on vocabulary shards search top_p's nucleus too; 0 leaves it to the target's; the same answers.
- [`--tp_head_stream`](#knob-tp_head_stream) — **Default:** 0. **Meaning:** Use the dense-stream target head products. Check: `knob_tp_head_stream` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_head_mma`](#knob-tp_head_mma) — **Default:** 0. **Meaning:** Use tensor-core target-head products on the BF16 recipe. Check: `knob_tp_head_mma` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_trunk_mma`](#knob-tp_trunk_mma) — **Default:** 0. **Meaning:** Use tensor-core BF16-row trunk products on the BF16 recipe. Check: `knob_tp_trunk_mma` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_trunk_mma_fused`](#knob-tp_trunk_mma_fused) — **Default:** 0. **Meaning:** Sum trunk MMA split partials inside the 64-row kernel. Check: `knob_tp_trunk_mma_fused` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_trunk_mma_thin_splits`](#knob-tp_trunk_mma_thin_splits) — **Default:** 0. **Meaning:** Give 64-row trunk MMA products the THIN split geometry. Check: `knob_tp_trunk_mma_thin_splits` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--dense_skinny_bf16`](#knob-dense_skinny_bf16) — **Default:** 0. **Meaning:** Tile BF16 skinny dense outputs per block above 48 rows; zero retains wide form. Check: `knob_dense_skinny_bf16` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--dense_skinny_f32`](#knob-dense_skinny_f32) — **Default:** 0. **Meaning:** Tile FP32-weight skinny dense outputs per block above 48 rows. Check: `knob_dense_skinny_f32` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--dense_staged`](#knob-dense_staged) — **Default:** 64. **Meaning:** Stage wide dense-product inputs once for a block of up to this many outputs. Check: `knob_dense_staged` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_front_branch`](#knob-tp_front_branch) — **Default:** 0. **Meaning:** Branch THIN attention mix coefficients; mode two also branches FFN coefficients. Check: `knob_tp_front_branch` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_decode_round_once`](#knob-tp_decode_round_once) — **Default:** 0. **Meaning:** Sum published BF16 target partials in ascending-rank FP32 and round the result once. Check: `knob_tp_decode_round_once` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_wire_bf16`](#knob-tp_wire_bf16) — **Default:** 0. **Meaning:** Round TP transport partials/sums to BF16; zero retains FP32 wire. Check: `knob_tp_wire_bf16` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--linear_profile`](../../USAGE.md#knob-linear_profile) — **Default:** 0. **Meaning:** Choose precision or speed linear-product preparation. Check: `knob_linear_profile` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--linear_order`](../../USAGE.md#knob-linear_order) — **Default:** 1. **Meaning:** Choose fixed (zero) or source reference (one) product accumulation order. Check: `knob_linear_order` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--official_hc_rows`](#knob-official_hc_rows) — **Default:** 0. **Meaning:** Select pinned HC arithmetic with an explicit reference call shape. Check: `knob_official_hc_rows` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--numerics`](../../USAGE.md#knob-numerics) — **Default:** exact **Meaning:** Choose admitted startup numerical policy. Check: `knob_numerics` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--placement`](../../USAGE.md#knob-placement) — **Default:** pp5 **Meaning:** Choose prepared weight/state placement. Check: `knob_placement` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--cmp_order`](../../USAGE.md#knob-cmp_order) — **Default:** reference **Meaning:** Choose CMP trunk/expert sum order. Check: `knob_cmp_order` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Cache, prefix reuse and snapshots

- [`--prefix_reuse`](../../USAGE.md#knob-prefix_reuse) — **Default:** 1. **Meaning:** Reuse eligible cached prompt prefixes instead of prefilling cold. Check: `knob_prefix_reuse` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--prefix_reuse_exact`](../../USAGE.md#knob-prefix_reuse_exact) — **Default:** 0. **Meaning:** Admit same-length cold-provenance prompt prefixes through repeat or cold-plan boundaries. Check: `knob_prefix_reuse_exact` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--cache_scope`](../../USAGE.md#knob-cache_scope) — **Default:** 0. **Meaning:** Choose the namespace used for tokenizer, slot and snapshot reuse. Check: `knob_cache_scope` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--session_grace_seconds`](../../USAGE.md#knob-session_grace_seconds) — **Default:** 30. **Meaning:** Prefer retaining a recently finished namespace when choosing an idle slot. Check: `knob_session_grace_seconds` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--session_save_tokens`](../../USAGE.md#knob-session_save_tokens) — **Default:** 1024 when omitted; explicit CLI0 is refused (server API zero-initialization is a separate convention). **Meaning:** Require this many processed tokens absent from a snapshot before saving. Check: `knob_session_save_tokens` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--session_load_tokens`](../../USAGE.md#knob-session_load_tokens) — **Default:** 256 when omitted; explicit CLI0 is refused. **Meaning:** Require this much reusable-token gain before loading a snapshot. Check: `knob_session_load_tokens` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--session_idle_save_seconds`](../../USAGE.md#knob-session_idle_save_seconds) — **Default:** 120 when omitted; explicit CLI0 is refused. **Meaning:** Wait this long without work before starting an eligible idle snapshot save. Check: `knob_session_idle_save_seconds` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--session_directory`](../../USAGE.md#knob-session_directory) — **Default:** none **Meaning:** Persist eligible session snapshots in this directory (requires prefix_reuse=1). Check: `knob_session_directory` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--session_fork`](../../USAGE.md#knob-session_fork) — **Default:** 0. **Meaning:** Copy an eligible same-owner prefix into an independent child session slot. Check: `fork` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### HTTP server, authentication and queues

- [`--queue_depth`](../../USAGE.md#knob-queue_depth) — **Default:** 64. **Meaning:** Bound all waiting server requests. Check: `knob_queue_depth` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--user_queue_depth`](../../USAGE.md#knob-user_queue_depth) — **Default:** Omitted: automatic max(1,queue_depth/2), the whole queue_depth without `--key_file`; represented internally by0. Explicit CLI0 is refused; accepted explicit values are1..queue_depth. **Meaning:** Bound waiting requests per API user. Check: `knob_user_queue_depth` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--port`](../../USAGE.md#knob-port) — **Default:** 8321. **Meaning:** Listen on this TCP port. Check: `knob_port` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--bind_address`](../../USAGE.md#knob-bind_address) — **Default:** 127.0.0.1 **Meaning:** Bind the server listener. Check: `knob_bind_address` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--key_file`](../../USAGE.md#knob-key_file) — **Default:** none **Meaning:** Read API-user authentication records at startup. Check: `knob_key_file` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--stats_users`](../../USAGE.md#knob-stats_users) — **Default:** all authenticated users; open stats when auth disabled **Meaning:** Authorize named users to access the statistics endpoint. Check: `knob_stats_users` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--model_alias`](../../USAGE.md#knob-model_alias) — **Default:** none **Meaning:** Add a request/listing model alias. Check: `knob_model_alias` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Sampling, output and template controls

- [`--generated_tokens`](../../USAGE.md#knob-generated_tokens) — **Default:** Generate64; serve4294967295 (effective context still bounds it). **Meaning:** Cap generate output; supply the omitted-request output default in serve. Explicit request output limits replace this default within context capacity. Check: `knob_generated_tokens` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--seed`](../../USAGE.md#knob-seed) — **Default:** Generate0; serve draws a request seed when neither request nor server explicitly seeds. CLI value0 explicitly seeds, not random. **Meaning:** Set sampler seed; omitted serving requests draw a seed. Check: `knob_seed` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--reasoning_effort`](../../USAGE.md#knob-reasoning_effort) — **Default:** 0. **Meaning:** Set template reasoning effort from zero (off) through 100. Check: `knob_reasoning_effort` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--temperature`](../../USAGE.md#knob-temperature) — **Default:** 0 **Meaning:** Set sampling temperature; zero is greedy. Check: `knob_temperature` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--top_p`](../../USAGE.md#knob-top_p) — **Default:** 1 **Meaning:** Set nucleus probability cutoff. Check: `knob_top_p` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_usage`](../../USAGE.md#knob-draft_usage) — **Default:** compact **Meaning:** Choose draft statistics detail in responses. Check: `knob_draft_usage` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--dsml_parsing`](../../USAGE.md#knob-dsml_parsing) — **Default:** tolerant **Meaning:** Read tool-call DSML by the tolerant grammar, or by the v0.0.5 reference rule alone. Check: `knob_dsml_parsing` — tests/models/deepseek_v41_flash/prompt/ds41f_chat_tool_calls_test.c; generation unchanged.
### Logging, profiling and diagnostic dumps

- [`--live_stats`](../../USAGE.md#knob-live_stats) — **Default:** 0. **Meaning:** Print server counters at this interval in milliseconds; zero disables them. Check: `knob_live_stats` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--draft_trace`](../../USAGE.md#knob-draft_trace) — **Default:** 0. **Meaning:** Print per-round draft anchors and proposals for diagnostics. Check: `knob_draft_trace` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--dump_draft_ring`](../../USAGE.md#knob-dump_draft_ring) — **Default:** none **Meaning:** Shared parser accepts the path; serve performs no dump (generate-only effect). Check: `serve_flag_dump_draft_ring` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--live_stats_format`](../../USAGE.md#knob-live_stats_format) — **Default:** text **Meaning:** Choose live server statistics format. Check: `knob_live_stats_format` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--help-scheduling`](../../USAGE.md#knob-help-scheduling) — **Default:** not requested **Meaning:** Print scheduling examples and measured pause/TTFT tradeoffs without opening a model. Check: `scheduling` — the 6 November 2026 build's help printed; no model/backend opened. Receipt: examples.json.
### Original weights and PRO arithmetic

- [`--pro_emulation`](../../USAGE.md#knob-pro_emulation) — **Default:** 0. **Meaning:** Emulate class-80 sums on the PRO; zero uses class-120 native arithmetic. Check: `knob_pro_emulation` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_code_wire`](#knob-tp_code_wire) — **Default:** 0. **Meaning:** Transport original quantized codes/scales losslessly across TP ranks. Check: `knob_tp_code_wire` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--original_dense_staged`](#knob-original_dense_staged) — **Default:** 0. **Meaning:** Stage original TP4 BF16/FP32 dense products. Check: `knob_original_dense_staged` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--original_wide_experts`](#knob-original_wide_experts) — **Default:** 1 only for compatible exact TP4_PRO wide64..1024/reference/native-PRO/FP32-wire recipes with no TC-MoE, BATCH, code/owner path, EXL3 wide entry, split/full-split or original_chunk_core.0 elsewhere; explicit0 retains slabs. **Meaning:** Run original TP4 expert jobs over complete chunks with lossless slab gathers. Check: `knob_original_wide_experts` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--original_chunk_core`](#knob-original_chunk_core) — **Default:** 0. **Meaning:** Use original TP4 full-head attention core on whole eight-row slabs. Check: `knob_original_chunk_core` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--original_batch`](#knob-original_batch) — **Default:** 0. **Meaning:** Admit the fixed original TP4 BATCH48/eight-verifier/eight-slot pilot. Check: `knob_original_batch` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--tp_pipeline_overlap`](../../USAGE.md#knob-tp_pipeline_overlap) — **Default:** 0. **Meaning:** Run the CMP prefix and native PRO tail on disjoint workers. Check: `knob_tp_pipeline_overlap` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
### Axes and branch feature boundaries

- [`--category`](../../USAGE.md#knob-category) — **Default:** unset; no axis default selected **Meaning:** Choose the workload objective; EXL3 balanced requires its scoped mixed-user benchmark; Original balanced/single/decode is qualified on the per-genre C1 decode wins of TP4_PRO at pipeline depth 2 with 1 serving slot. Check: `axes_c1` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--exactness`](../../USAGE.md#knob-exactness) — **Default:** unset; no axis default selected **Meaning:** Choose reference arithmetic, current reproducible arithmetic, or qualified bounded-loss arithmetic. Check: `axes_c1` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--concurrency`](../../USAGE.md#knob-concurrency) — **Default:** unset; no axis default selected **Meaning:** Choose a C1 recipe, a C2-C8 recipe, or a measured compromise. Check: `axes_c1` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--focus`](../../USAGE.md#knob-focus) — **Default:** unset; no axis default selected **Meaning:** Choose the optimization objective within the selected numerical tier. Check: `axes_c1` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

Original exact is limited to the capacity-512 serial M1 recipe; EXL3 exact is the one-session exact-shaping set (not official-exact). Additional lossy fast, vision and full mixed-envelope holds still apply. The TP4 map BATCH serve axes select order 3, which refuses exact-prefix modes1/2, stable1 and fork1. Forking additionally needs authenticated hard-owner equality, stable1 donor provenance, independent slots and immutable cold-plan capability; stable0 follows the legacy cold fallback. Snapshot format remains v4; main has no v5 format-selection flag.

### Additional main options in the 6 November 2026 build

- [`--prefill_prompt_chunks`](../../USAGE.md#knob-prefill_prompt_chunks) — **Default:** 1 on a TP split's THIN serve of one session or several and in the PP5, PP4_FITQ2 and PP5_FITQ2 serve bases except exact. Otherwise 0. **Meaning:** Keep chunk-ready prompt owners out of decode BATCH and of other sessions' THIN decode steps. See [measurements](../../USAGE.md#knob-prefill_prompt_chunks).
- [`--official_reference`](#knob-official_reference) — **Default:** 0 on raw placements; original exact inserts1. **Meaning:** Enable the bounded PP THIN serial M1 reference runtime, one session and capacity512; production T=1/top_p=1 is explicit, stochastic source ID identity is not claimed. Check: `knob_official_reference` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.
- [`--ignore_eos`](../../USAGE.md#knob-ignore_eos) — **Default:** 0 on all placements. **Meaning:** Continue after EOS in non-speculative THIN fixed-horizon checks; ordinary serving retains stopping. Check: `knob_ignore_eos` — accepted by the 6 November 2026 build's resolver/parser; stopped before model/socket/backend I/O. Receipt: examples.json.

`--prompt_token_ids` is generate-only and therefore does not appear as a serve flag.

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
