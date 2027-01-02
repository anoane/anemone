# Anemone v0.0.28.1-beta

SPDX-License-Identifier: AGPL-3.0-or-later

TP4_FITQ2 now reads n-gram tables ahead from NVMe: with 14% of them in memory and `--prefill_row_owners=1`, 60,000 tokens take 6,955 ms (8,627 tok/s) in place of 9,125 ms (6,575 tok/s)
in v0.0.27-beta. [All figures](#n-gram-tables-in-memory-and-on-nvme) · [copies on several drives and autotune](#first-time-setup-replicas-and-autotune).

TP4_FITQ2 reads short prompts sooner than v0.0.26-beta, and with [one new switch](docs/models/deepseek_v41_flash/SERVING.md#knob-prefill_row_owners) long ones too: 60,000 tokens with the 2.60 map
in 6,478 ms (9,262 tok/s) in place of 9,496 ms (6,319 tok/s). The answers are the same in every bit. Everything else is as fast as v0.0.24-beta, whose figures this
page shows unless it says otherwise.
[What is new](RELEASE_NOTES.md). Thanks to the [users who sent changes](#contributions-by-users).

Anemone runs DeepSeek-V4.1-Flash on four NVIDIA CMP 170HX cards, with an optional RTX PRO 6000 Blackwell.
The engine is written in C11 and CUDA. It supports checkpoints 1214 and 1017. All Anemone results here use **1214**.
This is beta software. Vision support is experimental.

Copyright (C) 2026 Fabiano Anemone <fabiano.anemone@gmail.com>.

[Start the server](#start-the-server) · [Build](#build) · [Model files](#prepare-models-and-serve) ·
[Copies and autotune](#first-time-setup-replicas-and-autotune) · [Sessions and memory](#sessions-and-context) · [Quality](#quality-on-checkpoint-1214) ·
[150 W and 250 W](#four-cmp-cards-at-150-w-and-250-w) · [Earlier results](docs/HISTORY.md) ·
[Contributions by users](#contributions-by-users)

## Which preset to use

These are the fastest measured presets at **1M tokens per session**, with the CMP cards at 150 W.
Writing rates count tokens per second. The prompt row shows the shortest wait for the first token and the prompt's tokens per second.
Fast changes how the server reads a prompt and can change the answer. A dash means no result is available.
On this page `*` marks a figure that is out of date.

| Task | Usual | Fast |
| --- | ---: | ---: |
| One story | TP4 2.60 or TP4 + PRO 2.60 · **151.1 tok/s** | TP4 + PRO 2.60 · **151.7 tok/s** |
| One C program | TP4 + PRO 3.25 · **377.2 tok/s** | TP4 3.25 · **377.7 tok/s** |
| 4 users, a story each | PP5 2.60 · **351.7 tok/s** | TP4 + PRO 2.60 · **351.7 tok/s** |
| 8 users, a story each | PP5 2.60 · **501.4 tok/s** | PP5 2.60 · **502.4 tok/s** |
| 16 users, a story each | PP5 2.60 · **675.9 tok/s** | PP5 2.60 · **674.3 tok/s** |
| 18 users, a story each | PP5 2.60 · **689.0 tok/s** | PP5 2.60 · **691.4 tok/s** |
| First token after 60,000 tokens | TP4 2.60 with `--prefill_row_owners=1` · **6,478 ms (9,262 tok/s)** | PP4 2.60 long prompts · **5,917 ms (10,140 tok/s)** |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map, `model.exl3map` is LibertAIDAI's EXL3 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 3 |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --exactness=fast --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `tp4_fitq2_pro`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --exactness=fast --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
6. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
7. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
8. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
11. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
12. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
13. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
14. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
15. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
16. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

**TP4** splits each layer across four cards. **PP4** and **PP5** put whole layers on successive cards.
PP5 needs the PRO. In **TP4 + PRO** the fifth card helps read prompts and the four CMP cards write the answer.
The two FITQ 2.0 maps use 2.60 or 3.25 bits per weight (bpw).
The [quality tests](#quality-on-checkpoint-1214) compare both maps with the original weights.

## Start the server

[Build Anemone](#build) and get the [1214 pack](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5).
For FITQ 2.0, also download [the folder for your map](docs/models/deepseek_v41_flash/MODEL_DATA.md#a-fitq-20-folder).
From the repository root, set these paths for the 2.60 map. The original weights and EXL3 need only `DATA`.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
DATA=/opt/anemone/data_1214
FITQ2="$DATA/fitq2"
```

**Four CMP cards, one user**. Start this server or choose one of the alternatives below.

```sh
./build/release/anemone serve --placement=tp4_fitq2 --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"
```

**Other starts with the same paths**. Run one command at a time.

```sh
# Several users on four CMP cards, 2.60 map
./build/release/anemone serve --placement=pp4_fitq2 --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"

# Several users on four CMP cards and a PRO, either map
./build/release/anemone serve --placement=pp5_fitq2 --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"

# Long prompts, 2.60 map, with the PRO at visible card 2 and fast arithmetic
./build/release/anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --exactness=fast --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"

# Original weights on all five cards
./build/release/anemone serve --placement=pp5 "$DATA/tokenizer.bin" "$DATA/original.anemone"

# Four CMP cards with a prepared EXL3 map of 1214
./build/release/anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 "$DATA/tokenizer.bin" "$DATA/model.exl3map"
```

Replace `2` in `--tp_sum_card=2` with the PRO's [visible card number](INSTALL.md#card-placement).
On the 2.60 map, `--exactness=fast` works on TP4 with or without the PRO. Omit it to keep the usual arithmetic.
To use fast on the pipelines in these tables, add
`--wide_rows=2048 --prefill_fast_math=1` before the file paths (without the first where the command
has it already). "Long prompts" adds a layout to that: more cards read a prompt at the same time, and there are fewer
sessions. The [preset scripts](docs/PRESETS.md#start-one-now-and-at-every-boot) hold it. On original PP5, `--exactness=fast` selects a different attention format.

**Four CMP cards, 3.25 map**. The TP4 preset uses `--concurrency=multiple` even for one user.
The PP4 preset uses `--concurrency=single`. Both set the prompt chunk size explicitly.

```sh
FITQ2="$DATA/fitq2_325"
./build/release/anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"
./build/release/anemone serve --placement=pp4_fitq2 --concurrency=single --wide_rows=2048 --fitq2_dir="$FITQ2" "$DATA/tokenizer.bin" "$DATA/original.anemone"
```

For fast TP4 on the 3.25 map with four cards, also pass
`--exactness=fast --prefill_join_tail=0 --prefill_fast_math=17`. For the PRO variant on this map, add
`--tp_sum_card=N` to the usual TP4 command, with `--exactness=fast` if wanted.
[PRESETS.md](docs/PRESETS.md#start-one-now-and-at-every-boot) gives all ten FITQ 2.0 starts on both maps and
a boot script for each.

Check readiness from another terminal with `curl http://127.0.0.1:8321/health`.
See [Install](INSTALL.md#http-api-and-health) for authentication and a first request.

## Target hardware

| Weights and placement | Cards |
| --- | --- |
| TP4_EXL3, PP4_FITQ2, TP4_FITQ2 | 4 × NVIDIA CMP 170HX |
| TP4_FITQ2 with `--tp_sum_card`, PP5_FITQ2, PP5 with the original FP8/FP4 weights | 4 × NVIDIA CMP 170HX + 1 × NVIDIA RTX PRO 6000 Blackwell |

The reference build targets Linux x86-64 and an AMD Zen 4 CPU. On PP5 the PRO uses native Blackwell
arithmetic, so the layers it holds can affect the answer. The original weights supply the shared tensors,
vision, DSpark and Engram. The server checks available host RAM before loading the model.
See [Engram placement](docs/models/deepseek_v41_flash/ENGRAM_PLACEMENT.md) for the memory budget and disk options.

## Prepare models and serve

| Checkpoint 1214 | Source | Revision |
| --- | --- | --- |
| Prepared tokenizer and original pack | [anoane](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5) | [main](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5/tree/main), check `SHA256SUMS` |
| Original weights for building the pack | [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | [8108c1f477](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) |
| FITQ 2.0, 2.60 bpw | [Morrowmake](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) | [7909f6e2e8](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw/tree/7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1) |
| FITQ 2.0, 3.25 bpw | [AdrienBrault](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) | [41d8f8f3b3](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw/tree/41d8f8f3b323a9cb1ddfce66d60d060d0ed57ff9) |
| EXL3, 2.9 bpw | [LibertAIDAI](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) | [014871e1a8](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/tree/014871e1a8cb08053af54f803dca48f638f70a8d) |

The [model data guide](docs/models/deepseek_v41_flash/MODEL_DATA.md) covers downloads, file checks and conversion,
including checkpoint 1017. Preparing 1214 from its official snapshot creates `tokenizer.bin` and `original.anemone`.
EXL3 also needs a [virtual map](docs/models/deepseek_v41_flash/MODEL_DATA.md#what-the-exl3-map-represents)
and its referenced files. The 1214 map's descriptor has no recorded quality, so the EXL3 command opts in explicitly.

The server reads a FITQ 2.0 folder as downloaded. PP4_FITQ2 and TP4_FITQ2 take routed experts for all 40 layers
from it. PP5_FITQ2 takes layers 0 through 31 from the 2.60 folder, or all 40 from the 3.25 folder. The remaining
weights come from the original pack. Both FITQ 2.0 and EXL3 are lossy.

**Planned removal.** TP4_A4NX, PP5_A4NX and TP4_FITQ (FITQ 1.0) still exist in this release and will be removed.
Their measurements are in [History](docs/HISTORY.md).

## What makes Anemone different

- **Parallel loading.** Anemone finds verified replicas by their receipts and reads the drives in parallel
  with O_DIRECT and io_uring. It checks each chunk as it arrives.
- **Engram on RAM and NVMe.** At startup Anemone estimates how much of the n-gram tables fits in RAM.
  When only part fits, it can read the remaining blocks from disk and retry stalled reads on another copy.
- **Serving.** The server handles Chat Completions, Responses and Anthropic Messages.
  [Image inputs](docs/USAGE.md#62-chat-completions-and-streaming) include PNG, JPEG, WebP, GIF and BMP.
  On TP4 maps, images require `--tp_images=1` and additional card memory. Original exact is text-only.
  See the [Pi configuration template](docs/USAGE.md#67-pi-configuration) for client setup.
- **Reference answers.** The [original exact profile](docs/models/deepseek_v41_flash/SERVER_PROFILES.md#original-exact)
  uses a serial pipeline with one session and a 512-token limit. The serving tables use the larger contexts below.
- **Native implementation.** C11 host code and CUDA kernels handle the model, storage, hashing and HTTP.
  The [validation record](docs/VALIDATION.md) lists the checks for each release.

## Build

From the repository root, with the CUDA toolkit and driver development library
installed:

```sh
env -i PATH=/usr/local/cuda/bin:/usr/bin:/bin make -j32 release
env -i HOME="$(mktemp -d)" PATH=/usr/local/cuda/bin:/usr/bin:/bin make host_tests
env -i PATH=/usr/local/cuda/bin:/usr/bin:/bin make -j32 header_check
```

The recorded toolchain is CUDA 13.5 V13.5.37, GCC 14.2.0 and GNU Make 4.4.1.
Release compilation and inference use C/CUDA. Python is an optional dependency
for model preparation, code generation and analysis tools. No model weights
are required to compile or run native host tests. See [BUILD.md](BUILD.md).

## First-time setup: replicas and autotune

One copy of the model is enough. Further copies on other NVMe drives let a start read several drives at once, and give
n-gram tables that stay on NVMe more drives to read from. Copies and tuning never change an answer: every
block is checked against the model's own digests, and a wrong one is read again from another copy.

| Copy | Size, checkpoint 1214 | What it speeds up | Command |
| --- | ---: | --- | --- |
| The whole model, a `.anemone` pack | 517.3 GB | loading on every preset, n-gram tables on NVMe | `anemone replicas create /srv/model.anemone` |
| Only the weights of the pack | 307.5 GB | loading | the same with `--parts=weights` |
| Only the n-gram tables of the pack | 209.7 GB | n-gram tables on NVMe, loading them into memory | the same with `--parts=engrams` |
| The folder of a FITQ 2.0 map | 181.4 GB for the 2.60 map | loading on the FITQ 2.0 presets | `anemone replicas create /srv/fitq2` |

A start finds all of them by itself. Each copy must lie on its own physical drive. Two copies on one drive count as one. The official safetensors
folder is read from one place. To copy the original weights, copy the pack.

The commands assume that `anemone` is on your path. `/srv/model.anemone` is your pack, `/srv/fitq2` the folder of your map, `/mnt/second` another NVMe drive.
[Copies of a model](docs/user/STORAGE_PROFILE.md#copies-of-a-model) has every option.

### The pack is optional

Every preset with the original or a FITQ 2.0 map starts from the folders as downloaded, with `--safetensors_dir` and `--fitq2_dir`
([which files](docs/models/deepseek_v41_flash/MODEL_FILES.md)). Make a [pack](docs/models/deepseek_v41_flash/MODEL_DATA.md) if you want one of these:

- copies of the whole model that a start finds and reads together,
- n-gram tables partly or wholly on NVMe, for a computer with less memory,
- a load tuned by autotune. Starts from folders use the built-in settings, which were the fastest we measured for them.

**How long a start takes,** from the command until the server is ready, in seconds. Two starts each on 2 January 2027, v0.0.28.1-beta, PCIe 5.0 drives, the files dropped from
the page cache before each start, the same answers every time. The start of 68.4 s checked the map and its new copy once, 32.3 s of it:

| Preset | Where the files are | Start, s |
| --- | --- | ---: |
| TP4_FITQ2, 2.60 map, with the pack | pack and map on one drive | 51.1 and 48.5 |
| | the map on a second drive, no copies | 38.2 and 36.1 |
| | a copy of the pack on a second drive | 36.9 and 36.8 |
| | a copy of the map on a second drive | 38.4 and 36.9 |
| | a copy of the pack and a copy of the map, each on its own drive | 36.0 (the first one 68.4) |
| TP4_FITQ2, 2.60 map, from the folders | both folders on one drive | 52.0 and 51.2 |
| | a copy of the map on a second drive | 36.9 and 37.9 |
| PP5, original weights | the pack on one drive | 53.8 and 50.0 |
| | a copy of the pack on a second drive | 34.3 and 33.6 |
| TP4_FITQ2, 2.60 map, no tables in memory | the pack on one drive | 67.5 and 67.9 |
| | a copy of only the tables on a second drive | 52.6 and 52.7 |
| | a copy of the pack and a copy of only the tables, each on its own drive | 44.7 and 45.0 |

One more drive gives most of the gain. On TP4_FITQ2 it hardly matters whether that drive holds the map itself, a copy of the map or a copy of the pack, so a second drive helps even without
any copy. With v0.0.28-beta a copy of the pack did not shorten these starts. With tables on NVMe each start reads them once to check them, which takes longer than loading them into memory.

Full commands: [starts with copies, v0.0.28.1-beta](docs/BENCHMARK_COMMANDS.md#starts-with-copies-made-by-anemone-replicas).

### Create copies

```sh
anemone replicas list
anemone replicas create /srv/model.anemone --plan=1
anemone replicas create /srv/model.anemone
```

`list` shows your drives, the free space and every copy. `--plan=1` shows where a copy would go and writes nothing. Without it the command copies to every other
local NVMe drive with room, leaves 20% of each drive free, and reads every byte back before a start can use the copy. More examples:

```sh
# one copy, on the drive you name
anemone replicas create /srv/model.anemone --drives=/mnt/second
# only the n-gram tables, or only the weights
anemone replicas create /srv/model.anemone --parts=engrams --drives=/mnt/second
anemone replicas create /srv/model.anemone --parts=weights --drives=/mnt/second
# a pack and a map together, one copy of each on the best drive
anemone replicas create /srv/model.anemone /srv/fitq2 --copies=1
# read all copies of a model again and check them
anemone replicas verify /srv/model.anemone
```

- **A run that stops goes on** when you repeat the command. Exit code 75 means that the time given by `--seconds` is over.
- **Asking for the other part** of an existing copy completes it to a whole one.
- **No permission on a drive?** The command prints the two `sudo` lines that make the folder. Copies live in `<drive>/anemone_engram_rnd/replicas/` or
  `<drive>/anemone/replicas/` and belong to the user that runs Anemone.
- **Already have a copy** of the pack there? `anemone replicate --adopt=/mnt/second/model.anemone /srv/model.anemone` checks it and takes it in without copying.
- **Leave the copies out** of one start with `--turbo_load=0`.
- **Name them yourself** if you prefer: `--fitq2_dir=/srv/fitq2,/mnt/second/fitq2` takes up to eight folders, `--engram_sources` the packs for tables on NVMe.

On our drives a copy of the n-gram tables took 149 s, of the weights 249 s and of the 2.60 map 305 s, each from one PCIe 5.0 drive to another with the check included.
To check a copy later took 18 s, 27 s and 187 s.

The first start with a new copy of a map reads the copy once more, checks it and remembers that. Map and copy together took 32 s here. Later starts skip it.

### Delete copies

Each command prints what it would delete and how much space that frees. **Nothing changes until you add `--yes=1`.** The original is never deleted.

| To delete | Command |
| --- | --- |
| all copies of one model | `anemone replicas delete /srv/model.anemone` |
| only the n-gram tables in its copies | `anemone replicas delete /srv/model.anemone --parts=engrams` |
| only its copies on one drive | `anemone replicas delete /srv/model.anemone --drives=/mnt/second` |
| copies whose original is gone or has changed | `anemone replicas delete --all_models=1 --stale=1` |
| all copies of all models | `anemone replicas delete --all_models=1` |

Deleting one part of a whole copy frees its space and keeps the other part. A copy that a server or another program has open is refused. If the original is gone, give the
digest that `list` prints in place of the path.

### Autotune the load

```sh
anemone autotune /srv/model.anemone --stage=load --profile=/srv/runtime/storage-profile.json
anemone storage-report /srv/runtime/storage-profile.json
anemone autotune /srv/model.anemone --stage=load --profile=/srv/runtime/storage-profile.json --qualify
```

The first command tries 35 combinations of readers and piece sizes twice on your pack and its copies, then compares the best one with the
default again: 78 readings. It concerns the part of the load that fills memory with the n-gram tables on the TP4 presets. The report shows the result. The last
command enables it. Use idle drives.

### Autotune the n-gram tables

Only tables on NVMe are affected. This stage is separate from the load and has its own settings:

```sh
anemone autotune /srv/model.anemone --stage=engram --profile=/srv/runtime/storage-profile.json
anemone autotune /srv/model.anemone --stage=engram --profile=/srv/runtime/storage-profile.json --qualify
```

It measures io_uring and Linux AIO with 32 settings each: threads per copy, how long a thread polls, and pinning. The reads follow real decode steps, prompt chunks and
full 8,192-row fronts. Without `--tokens` it uses a built-in sample. To tune on your own prompts, turn messages files into token files, for example from the
[1214 golden dataset](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden):

```sh
make -f tools/models/deepseek_v41_flash/measure/engram_trace.mk
build/release/engram_trace tokenize /srv/tokenizer.bin prompt1.json /srv/prompt1_ids.u32
anemone autotune /srv/model.anemone --stage=engram --tokens=/srv/prompt1_ids.u32 --profile=/srv/runtime/storage-profile.json
```

For both stages:

- **Exit code 75** means that the time given by `--seconds` is over. Repeat the same command and it goes on.
- **Use the result** with `--storage_profile=/srv/runtime/storage-profile.json` at the next start. Without `--qualify` a result is saved but not applied.
- **Run it again** after you add, remove or replace a copy or a drive. A start ignores a section measured with other copies and says so.
  `anemone storage-report` names what is out of date.
- **Everything in one go:** `anemone autotune /srv/model.anemone --tokens=/srv/prompt1_ids.u32 --profile=/srv/runtime/storage-profile.json` copies the whole pack to every suitable drive, then tunes the load, then the tables, and
  skips what is up to date. `--retune` measures again. Enable the results with the two `--qualify` commands.

On our drives the defaults were already close. The load stage chose pieces of 8 MiB on one drive: a start took 48.0 s in place of 48.5 s. With two copies it kept the default. The
table stage chose four unpinned io_uring threads. Its average time to the first table fell from 9.9 to 4.4 ms on one drive and from 5.9 to
3.2 ms on two, and prompts came at most 1% sooner. Slower or more drives can gain more.

Then [start the server](#start-the-server). [Card placement](INSTALL.md#card-placement) explains visible devices and `--card_order`.

## Measured performance and limits

### PP5 and the map splits on checkpoint 1214 (v0.0.24-beta)

[First token and prompt speed](#first-token-and-prompt-speed) · [Writing](#writing-for-one-or-several-users) ·
[Beside a long prompt](#writing-beside-a-long-prompt) · [MIA and Fraser](#mia-and-fraser) ·
[Quality](#quality-on-checkpoint-1214) · [Engine comparison](#engine-comparison)

### Checkpoint 1214 on the reference machine

The 30 December 2026 tests used four NVIDIA CMP 170HX 64 GB cards (74 SM cores each) at 150 W each on PCIe Gen2 x16
(x16 cap modification only). Where shown, the fifth card was an NVIDIA RTX PRO 6000 Blackwell Workstation
Edition 96 GB (188 SM cores) limited to 400 W. The Engram tables were in RAM. The [power comparison](#four-cmp-cards-at-150-w-and-250-w)
uses the four CMP cards alone.

All of them ran the release executable, SHA-256 prefix `be38aacd`. Under each table, "Setup" opens the cards and their
power limits, the full command of every server, its profile and its environment.
[PRESETS.md](docs/PRESETS.md#how-it-was-measured) gives the method and full FITQ 2.0 tables.

In the tables, **TP4**, **TP4 + PRO**, **PP4** and **PP5** beside a map name mean the FITQ 2.0 presets.
**Original** means PP5 with the original weights. **EXL3** means TP4_EXL3 with LibertAIDAI's 2.9 bpw map; it has no fast start.
[Mia-AiLab's 2.9 bpw map](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#tp4_exl3-on-checkpoint-1214) is as fast, closer to the original on short prompts and further from it on long ones.

`*` on this page:

- **Curtis\*, Morrow\*, GNmac\*** in the engine comparison are out of date: November 2026, checkpoint 1017.

A dash means no measurement is available. “Full” means the requested users would exceed the available sessions.

### Sessions and context

The default `--context_tokens=1048576 --session_slots=max` gives every session 1,048,576 tokens.
The server prints how many sessions fit and refuses to start if even one cannot fit. To reserve a particular
number, set `--session_slots=N`. To fit more sessions, try a smaller `--context_tokens` in multiples of 16.
TP placements require at least 16,384 tokens. See [memory options](docs/models/deepseek_v41_flash/SERVER_PROFILES.md#memory-slots-context-and-1m).

Free memory is the lowest reading on any card used by the preset across the recorded starts.
The table gives decimal GB and the original reading in MiB.
A session count describes reserved space. The longest single prompt timed below has 60,000 tokens.

| Preset | Sessions of 1M | Rows per chunk alone | Least free, GB | MiB |
| --- | ---: | ---: | ---: | ---: |
| Original | 6 | 1,024 | 0.573 | 546 |
| Original fast | 6 | 2,048 | 0.459 | 438 |
| EXL3 | 2 | 1,024 | 1.082 | 1,032 |
| TP4 2.60 | 4 | 2,048 | 1.027\* | 979\* |
| TP4 2.60 fast | 4 | 4,096 | 0.501 | 478 |
| TP4 + PRO 2.60 | 4 | 4,096 | 0.402\* | 383\* |
| TP4 + PRO 2.60 fast | 4 | 4,096 | 0.495 | 472 |
| PP4 2.60 | 10 | 1,024 | 0.499 | 476 |
| PP4 2.60 fast | 9 | 2,048 | 1.275 | 1,216 |
| PP4 2.60 long prompts | 6 | 2,048 | 1.426 | 1,360 |
| PP5 2.60 | 18 | 1,024 | 1.101 | 1,050 |
| PP5 2.60 fast | 18 | 2,048 | 0.476 | 454 |
| PP5 2.60 long prompts | 11 | 2,048 | 2.229 | 2,126 |
| TP4 3.25 | 1 | 2,048 | 0.420\* | 401\* |
| TP4 3.25 fast | 1 | 2,048 | 0.646 | 616 |
| TP4 + PRO 3.25 | 1 | 2,048 | 0.776 | 740 |
| TP4 + PRO 3.25 fast | 1 | 2,048 | 0.659 | 628 |
| PP4 3.25 | 2 | 2,048 | 1.181 | 1,126 |
| PP4 3.25 fast | 2 | 2,048 | 1.164 | 1,110 |
| PP4 3.25 long prompts | 2 | 2,048 | 0.849 | 810 |
| PP5 3.25 | 16 | 1,024 | 0.577 | 550 |
| PP5 3.25 fast | 15 | 2,048 | 1.879 | 1,792 |
| PP5 3.25 long prompts | 8 | 2,048 | 2.168 | 2,068 |

\* v0.0.27-beta, 1 January 2027, from the server's own log after its step graphs, which reads 17 to 19 MiB less than the way the other rows were read. These starts take the overlapping small steps of short prompts.

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map, `model.exl3map` is LibertAIDAI's EXL3 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 3 |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --exactness=fast --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `tp4_fitq2_pro`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --exactness=fast --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
6. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
7. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
8. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
11. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
12. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
13. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
14. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
15. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
16. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

### First token and prompt speed

Each cell gives **milliseconds to the first token (prompt tok/s)** for one user. A cold prompt has no reused
prefix. Each start uses three prompts at each length and temperature zero. The time is the mean of the starts'
medians. The rate is the prompt length divided by that time in seconds.

**Original weights and EXL3**

| Prompt tokens, ms (tok/s) | Original | Original fast | EXL3 |
| --- | ---: | ---: | ---: |
| 40 | 55 (725) | 55 (726) | 100 (400) |
| 500 | 317 (1,577) | 316 (1,583) | 659 (759) |
| 1,000 | 526 (1,902) | 527 (1,898) | 1,065 (939) |
| 2,000 | 661 (3,027) | 686 (2,914) | 1,447 (1,382) |
| 2,700 | 868 (3,112) | 826 (3,270) | 1,546 (1,746) |
| 4,000 | 1,246 (3,211) | 1,251 (3,198) | 1,973 (2,027) |
| 8,000 | 2,082 (3,842) | 1,984 (4,033) | 3,239 (2,470) |
| 16,000 | 3,331 (4,804) | 3,243 (4,934) | 5,220 (3,065) |
| 32,000 | 5,933 (5,394) | 5,356 (5,975) | 9,376 (3,413) |
| 60,000 | 10,288 (5,832) | 9,075 (6,611) | 16,391 (3,660) |

**FITQ 2.0, 2.60 bpw**

| Prompt tokens, ms (tok/s) | TP4 | TP4 fast | TP4 + PRO | TP4 + PRO fast | PP4 | PP4 fast | PP4 long prompts | PP5 | PP5 fast | PP5 long prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 43 (926) | 55 (726) | 43 (931) | 55 (729) | 58 (694) | 57 (698) | 55 (726) | 48 (830) | 48 (837) | 49 (822) |
| 500 | 267 (1,876) | 213 (2,351) | 266 (1,881) | 213 (2,350) | 370 (1,352) | 371 (1,349) | 348 (1,437) | 294 (1,701) | 294 (1,700) | 286 (1,751) |
| 1,000 | 461 (2,171) | 464 (2,156) | 460 (2,175) | 297 (3,367) | 642 (1,557) | 645 (1,551) | 610 (1,639) | 489 (2,046) | 490 (2,042) | 503 (1,989) |
| 2,000 | 692 (2,889) | 662 (3,021) | 681 (2,937) | 463 (4,320) | 780 (2,565) | 783 (2,554) | 737 (2,713) | 606 (3,298) | 627 (3,190) | 613 (3,262) |
| 2,700 | 972 (2,778) | 694 (3,892) | 964 (2,801) | 618 (4,372) | 1,024 (2,636) | 927 (2,914) | 849 (3,181) | 802 (3,367) | 768 (3,515) | 764 (3,535) |
| 4,000 | 1,353 (2,955) | 867 (4,615) | 1,335 (2,997) | 674 (5,938) | 1,474 (2,713) | 1,251 (3,198) | 978 (4,091) | 1,124 (3,559) | 1,042 (3,837) | 957 (4,182) |
| 8,000 | 1,886 (4,242) | 1,383 (5,785) | 1,866 (4,286) | 1,033 (7,745) | 2,196 (3,644) | 2,067 (3,870) | 1,470 (5,444) | 1,785 (4,481) | 1,743 (4,590) | 1,512 (5,292) |
| 16,000 | 3,033 (5,275) | 2,372 (6,744) | 2,877 (5,561) | 1,894 (8,447) | 3,919 (4,083) | 3,574 (4,476) | 2,457 (6,511) | 3,071 (5,210) | 2,985 (5,361) | 2,534 (6,315) |
| 32,000 | 5,447 (5,875) | 4,370 (7,323) | 4,982 (6,423) | 3,294 (9,715) | 7,459 (4,290) | 6,432 (4,975) | 3,622 (8,836) | 5,678 (5,636) | 5,128 (6,240) | 3,697 (8,655) |
| 60,000 | 9,496 (6,319) | 7,918 (7,578) | 8,440 (7,109) | 5,888 (10,191) | 13,501 (4,444) | 11,467 (5,233) | 5,917 (10,140) | 10,141 (5,916) | 8,886 (6,752) | 6,010 (9,984) |

With `--prefill_row_owners=1` TP4_FITQ2 reads long prompts sooner, with the same answers: 8,000 tokens in 1,732 ms (4,618 tok/s), 16,000 in 2,429 ms (6,587 tok/s), 32,000 in
3,944 ms (8,113 tok/s), 60,000 in 6,478 ms (9,262 tok/s). Short ones take longer with it ([when to use it](docs/models/deepseek_v41_flash/SERVING.md#knob-prefill_row_owners)).

**FITQ 2.0, 3.25 bpw**

| Prompt tokens, ms (tok/s) | TP4 | TP4 fast | TP4 + PRO | TP4 + PRO fast | PP4 | PP4 fast | PP4 long prompts | PP5 | PP5 fast | PP5 long prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 43 (933) | 78 (515) | 78 (516) | 77 (517) | 60 (667) | 60 (664) | 64 (627) | 48 (826) | 49 (822) | 53 (757) |
| 500 | 288 (1,738) | 335 (1,492) | 335 (1,492) | 334 (1,499) | 374 (1,336) | 375 (1,335) | 390 (1,281) | 298 (1,680) | 299 (1,671) | 309 (1,620) |
| 1,000 | 498 (2,009) | 521 (1,918) | 532 (1,879) | 523 (1,914) | 642 (1,559) | 643 (1,554) | 694 (1,441) | 500 (2,000) | 501 (1,995) | 528 (1,893) |
| 2,000 | 712 (2,808) | 701 (2,853) | 732 (2,733) | 702 (2,850) | 779 (2,568) | 781 (2,560) | 830 (2,410) | 595 (3,360) | 624 (3,206) | 648 (3,087) |
| 2,700 | 997 (2,708) | 1,068 (2,529) | 1,088 (2,482) | 1,069 (2,525) | 953 (2,832) | 920 (2,933) | 931 (2,900) | 801 (3,370) | 768 (3,514) | 790 (3,419) |
| 4,000 | 1,401 (2,855) | 1,363 (2,936) | 1,383 (2,893) | 1,337 (2,991) | 1,296 (3,087) | 1,252 (3,195) | 1,159 (3,452) | 1,142 (3,502) | 1,074 (3,723) | 993 (4,029) |
| 8,000 | 1,990 (4,021) | 1,887 (4,239) | 1,949 (4,104) | 1,805 (4,431) | 2,117 (3,779) | 2,025 (3,952) | 1,780 (4,493) | 1,805 (4,431) | 1,774 (4,510) | 1,552 (5,154) |
| 16,000 | 3,182 (5,029) | 2,949 (5,426) | 3,020 (5,298) | 2,644 (6,051) | 3,651 (4,383) | 3,464 (4,619) | 2,695 (5,937) | 3,071 (5,210) | 3,003 (5,327) | 2,608 (6,134) |
| 32,000 | 5,688 (5,626) | 5,207 (6,145) | 5,305 (6,032) | 4,477 (7,147) | 6,527 (4,903) | 6,168 (5,188) | 4,398 (7,276) | 5,651 (5,663) | 5,113 (6,259) | 3,819 (8,380) |
| 60,000 | 9,894 (6,064) | 8,948 (6,705) | 9,073 (6,613) | 7,437 (8,067) | 11,588 (5,178) | 10,967 (5,471) | 7,356 (8,157) | 10,101 (5,940) | 8,826 (6,798) | 6,197 (9,683) |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings. The first tokens of TP4_FITQ2, with and without the PRO: v0.0.27-beta, SHA-256 `fdd7d76c…`, 1 January 2027, same commands; the usual starts have `--tp_split_least_rows=448` in place of 512.
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map, `model.exl3map` is LibertAIDAI's EXL3 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 3 |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=multiple --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=multiple --wide_rows=2048 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `tp4_fitq2_pro`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=multiple --wide_rows=2048 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=multiple --wide_rows=2048 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=single --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=balanced /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
6. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
7. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
8. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
11. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
12. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
13. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
14. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
15. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
16. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

### n-gram tables in memory and on NVMe

v0.0.28-beta, 2 January 2027. First token of one cold prompt in ms (tok/s), median of three prompts, prefix reuse off. Writing is one user alone. Four CMP cards at 150 W, for
PP5 with the RTX PRO 6000. The share in RAM is `--engram_ram_percent`, a percentage of 209.7 GB: 14% takes 29.4 GB of memory.
Every answer was the same as with all tables in RAM.

**TP4_FITQ2, 2.60 map, `--prefill_row_owners=1`.** This preset reads the rows of the next 8,192 tokens while the cards work on the present ones.

| Tables in RAM | NVMe drives | 8,000 | 60,000 | 120,000 | Writing, tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100% | 0 | 1,744 (4,588) | 6,696 (8,961) | 12,845 (9,342) | 183.9 |
| 50% | 1 | 1,928 (4,148) | 6,812 (8,807) | 12,982 (9,244) | 179.6 |
| 14% | 1 | 2,002 (3,997) | 6,955 (8,627) | 13,091 (9,166) | 177.5 |
| 0% | 1 | 2,043 (3,915) | 6,942 (8,643) | 13,139 (9,133) | 177.2 |
| 14% | 2 | 1,916 (4,175) | 6,783 (8,845) | 12,927 (9,283) | 176.5 |
| 0% | 2 | 1,922 (4,163) | 6,821 (8,796) | 12,947 (9,268) | 176.6 |
| 0% | 3 | 1,893 (4,226) | 6,790 (8,837) | 12,904 (9,300) | 176.8 |
| 14%, Linux AIO | 1 | 2,048 (3,907) | 6,938 (8,648) | 13,130 (9,140) | 177.3 |
| 0%, Linux AIO | 1 | 2,060 (3,884) | 6,951 (8,632) | 13,142 (9,131) | 177.2 |
| 14%, v0.0.27-beta | 1 | 2,270 (3,525) | 9,125 (6,575) | 17,678 (6,788) | 177.2 |

On two drives each held the whole pack. The third drive held [only the tables](#create-copies). Linux AIO takes over by itself where io_uring is not allowed.

**The other presets**

| Preset | Tables in RAM | NVMe drives | 8,000 | 60,000 | 120,000 | Writing, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TP4_FITQ2, 2.60 map, usual | 100% | 0 | 1,885 (4,243) | 9,483 (6,327) | 18,537 (6,473) | 184.1 |
| TP4_FITQ2, 2.60 map, usual | 14% | 1 | 2,497 (3,204) | 13,701 (4,379) | 26,977 (4,448) | 178.8 |
| PP5, original weights | 100% | 0 | 2,088 (3,832) | 10,296 (5,828) | 20,150 (5,955) | 125.4 |
| PP5, original weights | 14% | 1 | 2,216 (3,610) | 10,406 (5,766) | 20,314 (5,907) | 121.1 |
| PP5, original weights | 0% | 1 | 2,230 (3,588) | 10,386 (5,777) | 20,244 (5,928) | 121.1 |
| PP5, original weights | 0% | 2 | 2,160 (3,704) | 10,349 (5,798) | 20,189 (5,944) | 121.6 |
| PP5_FITQ2, 2.60 map | 100% | 0 | 1,798 (4,448) | 10,099 (5,941) | 20,180 (5,946) | 124.1 |
| PP5_FITQ2, 2.60 map | 14% | 1 | 1,956 (4,089) | 10,273 (5,841) | 20,273 (5,919) | 119.7 |

On TP4_FITQ2 with tables on NVMe, use `--prefill_row_owners=1`. Without it a prompt of 60,000 tokens takes 13,701 ms (4,379 tok/s) in place of 6,955 ms (8,627 tok/s).

**Four users write while a prompt of 60,000 tokens is read.** The longest gap is the longest time between two pieces of text that one of them sees.

| Preset | Tables in RAM | First token of the prompt, ms (tok/s) | Longest gap, ms |
| --- | ---: | ---: | ---: |
| TP4_FITQ2, 2.60 map | 100% | 15,959 (3,760) | 371 |
| TP4_FITQ2, 2.60 map | 14%, one drive | 20,433 (2,936) | 440 |
| PP5, original weights | 100% | 19,881 (3,018) | 60 |
| PP5, original weights | 14%, one drive | 19,026 (3,154) | 70 |
| PP5, original weights | 0%, two drives | 19,752 (3,038) | 65 |
| PP5_FITQ2, 2.60 map | 100% | 19,773 (3,034) | 60 |
| PP5_FITQ2, 2.60 map | 14%, one drive | 19,170 (3,130) | 59 |

One start each. TP4_FITQ2 ran with five sessions and `--prefill_row_owners=1`; with five sessions it reads the prompt in ordinary chunks.

[Full server commands, profiles and topology](docs/BENCHMARK_COMMANDS.md#v0028-beta) · [every run and check](docs/VALIDATION.md#v0028-beta)

### Writing for one or several users

Rates are in **tok/s** after the first token. One user writes a story, a C program or a
prose explanation, all with thinking off. The limits are 256 tokens for stories and programs and 400 for explanations. Each column
with several users counts all their stories from the first token of any user to the last of all.
The [full writing tables](docs/PRESETS.md#writing-alone-and-with-several-users) also measure five seconds
while everyone is writing. Draft acceptance varies with the text, so compare like tasks.

| Preset | Story | C | Prose | 2 users | 4 | 8 | 10 | 16 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 117.0 | 257.8 | 147.0 | 206.1 | 321.8 | Full | Full | Full | Full |
| Original fast | 117.1 | 257.8 | 147.1 | 206.0 | 321.9 | Full | Full | Full | Full |
| EXL3 | 114.7 | 282.9 | 162.2 | 172.1 | Full | Full | Full | Full | Full |
| TP4 2.60 | 151.1 | 370.5 | 226.1 | 229.5 | 351.2 | Full | Full | Full | Full |
| TP4 2.60 fast | 151.2 | 371.1 | 226.0 | 229.7 | 351.3 | Full | Full | Full | Full |
| TP4 + PRO 2.60 | 151.1 | 371.0 | 225.8 | 230.2 | 351.2 | Full | Full | Full | Full |
| TP4 + PRO 2.60 fast | 151.7 | 372.1 | 227.2 | 230.1 | 351.7 | Full | Full | Full | Full |
| PP4 2.60 | 94.1 | 234.9 | 135.0 | 168.5 | 206.1 | 252.6 | 266.9 | Full | Full |
| PP4 2.60 fast | 94.2 | 235.3 | 135.3 | 169.5 | 205.4 | 252.6 | Full | Full | Full |
| PP4 2.60 long prompts | 92.3 | 230.3 | 133.0 | 160.5 | 204.1 | Full | Full | Full | Full |
| PP5 2.60 | 106.8 | 255.7 | 160.5 | 198.3 | 351.7 | 501.4 | 554.9 | 675.9 | 689.0 |
| PP5 2.60 fast | 106.9 | 255.8 | 160.6 | 198.4 | 348.0 | 502.4 | 549.7 | 674.3 | 691.4 |
| PP5 2.60 long prompts | 114.1 | 260.8 | 155.7 | 194.2 | 313.4 | 438.3 | 479.7 | Full | Full |
| TP4 3.25 | 140.5 | 377.1 | 222.2 | Full | Full | Full | Full | Full | Full |
| TP4 3.25 fast | 140.7 | 377.7 | 222.8 | Full | Full | Full | Full | Full | Full |
| TP4 + PRO 3.25 | 140.6 | 377.2 | 222.4 | Full | Full | Full | Full | Full | Full |
| TP4 + PRO 3.25 fast | 140.7 | 377.3 | 222.4 | Full | Full | Full | Full | Full | Full |
| PP4 3.25 | 98.2 | 236.3 | 142.8 | 160.1 | Full | Full | Full | Full | Full |
| PP4 3.25 fast | 98.4 | 236.7 | 142.9 | 160.3 | Full | Full | Full | Full | Full |
| PP4 3.25 long prompts | 98.6 | 234.9 | 142.4 | 143.9 | Full | Full | Full | Full | Full |
| PP5 3.25 | 104.8 | 260.1 | 156.4 | 199.2 | 344.2 | 457.8 | 509.2 | 593.3 | Full |
| PP5 3.25 fast | 104.8 | 260.1 | 156.5 | 200.4 | 345.4 | 460.0 | 505.0 | Full | Full |
| PP5 3.25 long prompts | 109.5 | 256.8 | 149.3 | 190.7 | 315.1 | 416.9 | Full | Full | Full |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map, `model.exl3map` is LibertAIDAI's EXL3 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 3 |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --exactness=fast --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `tp4_fitq2_pro`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --exactness=fast --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
6. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
7. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
8. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
11. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
12. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
13. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
14. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
15. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
16. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

### Writing beside a long prompt

A new prompt of about 61,000 tokens arrives while one or three other users write stories.
A preset with only one session cannot run this test.
The rate counts the writers together. The wait is for the new prompt's first token, with the prompt's own tok/s in brackets.
The last column is the longest pause between pieces of text for a writer.

| Preset | Writers | Together, tok/s | First token, ms (tok/s) | Longest pause, ms |
| --- | ---: | ---: | ---: | ---: |
| Original | 3 | 158.7 | 16,550 (3,700) | 61 |
| Original fast | 3 | 162.4 | 14,726 (4,158) | 71 |
| EXL3 | 1 | 21.7 | 20,803 (2,944) | 495 |
| TP4 2.60 | 3 | 89.0 | 16,509 (3,709) | 371 |
| TP4 2.60 fast | 3 | 88.7 | 14,862 (4,120) | 348 |
| TP4 + PRO 2.60 | 3 | 89.7 | 15,095 (4,057) | 370 |
| TP4 + PRO 2.60 fast | 3 | 88.9 | 12,702 (4,821) | 347 |
| PP4 2.60 | 3 | 153.5 | 25,020 (2,447) | 62 |
| PP4 2.60 fast | 3 | 156.0 | 21,655 (2,828) | 69 |
| PP4 2.60 long prompts | 3 | 91.0 | 9,558 (6,407) | 242 |
| PP5 2.60 | 3 | 183.5 | 18,184 (3,368) | 51 |
| PP5 2.60 fast | 3 | 181.4 | 16,034 (3,819) | 70 |
| PP5 2.60 long prompts | 3 | 124.2 | 8,689 (7,048) | 785 |
| PP4 3.25 | 1 | 58.7 | 15,266 (4,011) | 55 |
| PP4 3.25 fast | 1 | 59.2 | 14,428 (4,244) | 57 |
| PP4 3.25 long prompts | 1 | 49.3 | 9,613 (6,370) | 511 |
| PP5 3.25 | 3 | 191.2 | 17,524 (3,494) | 50 |
| PP5 3.25 fast | 3 | 185.1 | 14,875 (4,117) | 70 |
| PP5 3.25 long prompts | 3 | 121.3 | 9,096 (6,732) | 181 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map, `model.exl3map` is LibertAIDAI's EXL3 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 3 |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --exactness=fast --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `tp4_fitq2_pro`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --tp_sum_card=2 --exactness=fast --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
6. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
7. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
8. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
11. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
12. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
13. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
14. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
15. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
16. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

### MIA and Fraser

MIA asks for structured text, code and prose. Each group of three rates follows that order in **tok/s**.
One user's rate counts decode. The concurrent rates count all users together, including prompt time.
For the breakdown per user see [the full benchmark tables](docs/PRESETS.md#the-mia-and-fraser-benchmarks).

| Preset | 1 user | 2 users | 4 users | 8 users |
| --- | ---: | ---: | ---: | ---: |
| Original | 257.2 / 179.6 / 147.1 | 499.5 / 291.9 / 263.9 | 848.1 / 483.7 / 447.7 | Full |
| Original fast | 255.5 / 179.6 / 147.2 | 499.4 / 289.5 / 263.4 | 860.4 / 483.8 / 447.4 | Full |
| EXL3 | 321.9 / 266.9 / 162.2 | 443.6 / 329.1 / 257.3 | Full | Full |
| TP4 2.60 | 418.1 / 364.9 / 224.7 | 536.8 / 300.5 / 327.6 | 750.3 / 373.2 / 440.8 | Full |
| TP4 2.60 fast | 412.9 / 363.8 / 224.5 | 535.3 / 299.9 / 326.1 | 747.9 / 371.8 / 441.8 | Full |
| TP4 + PRO 2.60 | 414.1 / 363.6 / 224.1 | 534.9 / 300.0 / 326.2 | 747.5 / 371.5 / 446.3 | Full |
| TP4 + PRO 2.60 fast | 414.2 / 363.5 / 224.1 | 535.1 / 299.8 / 326.3 | 747.8 / 371.5 / 440.4 | Full |
| PP4 2.60 | 251.4 / 204.9 / 134.5 | 469.6 / 313.4 / 253.3 | 611.5 / 446.1 / 344.6 | 659.5 / 510.0 / 438.6 |
| PP4 2.60 fast | 251.7 / 205.1 / 134.7 | 471.5 / 315.0 / 253.9 | 613.3 / 447.6 / 345.5 | 660.9 / 509.2 / 439.4 |
| PP4 2.60 long prompts | 246.7 / 201.0 / 132.0 | 454.2 / 307.8 / 247.6 | 591.6 / 442.2 / 337.5 | Full |
| PP5 2.60 | 285.4 / 243.0 / 160.8 | 553.4 / 382.0 / 312.2 | 957.5 / 639.7 / 553.6 | 1,099.7 / 779.0 / 759.7 |
| PP5 2.60 fast | 284.9 / 242.7 / 160.5 | 552.5 / 380.8 / 311.8 | 956.4 / 639.5 / 554.0 | 1,101.6 / 779.5 / 761.2 |
| PP5 2.60 long prompts | 290.5 / 230.3 / 155.0 | 514.6 / 338.9 / 273.6 | 810.8 / 519.6 / 444.1 | 1,053.4 / 743.5 / 669.8 |
| TP4 3.25 | 400.5 / 287.6 / 222.5 | Full | Full | Full |
| TP4 3.25 fast | 402.1 / 288.9 / 223.0 | Full | Full | Full |
| TP4 + PRO 3.25 | 404.7 / 288.5 / 222.4 | Full | Full | Full |
| TP4 + PRO 3.25 fast | 398.5 / 287.4 / 222.4 | Full | Full | Full |
| PP4 3.25 | 230.9 / 194.1 / 142.7 | 429.6 / 295.6 / 251.6 | Full | Full |
| PP4 3.25 fast | 230.9 / 194.9 / 142.8 | 429.6 / 296.0 / 251.6 | Full | Full |
| PP4 3.25 long prompts | 228.9 / 194.6 / 142.6 | 347.1 / 253.2 / 201.9 | Full | Full |
| PP5 3.25 | 282.8 / 194.1 / 156.0 | 549.9 / 320.5 / 303.2 | 974.0 / 549.5 / 544.1 | 1,174.1 / 726.7 / 769.0 |
| PP5 3.25 fast | 282.6 / 194.0 / 155.9 | 549.1 / 319.9 / 303.5 | 975.1 / 547.6 / 544.4 | 1,175.4 / 725.4 / 768.4 |
| PP5 3.25 long prompts | 277.9 / 191.6 / 149.4 | 485.9 / 303.8 / 263.1 | 762.2 / 457.1 / 422.0 | 996.8 / 648.9 / 656.5 |

Fraser repeats a coding question five times with a different first line each time. The prompt has about
2,680 tokens and the answer has 2,048. The table gives median decode speed, the range across runs and median time to the first token, with the prompt's tok/s in brackets.

| Preset | Median tok/s | Lowest | Highest | First token, ms (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Original | 199.4 | 198.3 | 207.5 | 953 (2,805) |
| Original fast | 205.4 | 196.1 | 207.6 | 867 (3,086) |
| EXL3 | 219.6 | 214.3 | 227.4 | 1,613 (1,659) |
| TP4 2.60 | 311.8 | 299.9 | 318.2 | 1,056 (2,535) |
| TP4 2.60 fast | 307.2 | 302.4 | 315.8 | 685 (3,907) |
| TP4 + PRO 2.60 | 306.9 | 288.0 | 318.8 | 1,052 (2,542) |
| TP4 + PRO 2.60 fast | 312.1 | 293.5 | 317.4 | 609 (4,394) |
| PP4 2.60 | 191.7 | 186.1 | 196.0 | 1,096 (2,443) |
| PP4 2.60 fast | 188.5 | 181.2 | 197.5 | 946 (2,830) |
| PP4 2.60 long prompts | 187.0 | 184.8 | 194.3 | 897 (2,982) |
| PP5 2.60 | 199.8 | 198.2 | 208.0 | 859 (3,113) |
| PP5 2.60 fast | 202.8 | 197.8 | 206.9 | 788 (3,399) |
| PP5 2.60 long prompts | 214.2 | 203.3 | 217.5 | 798 (3,353) |
| TP4 3.25 | 295.4 | 281.9 | 305.5 | 1,101 (2,430) |
| TP4 3.25 fast | 290.9 | 287.3 | 310.4 | 1,084 (2,470) |
| TP4 + PRO 3.25 | 297.2 | 291.6 | 301.0 | 1,105 (2,421) |
| TP4 + PRO 3.25 fast | 296.1 | 290.5 | 301.7 | 1,082 (2,472) |
| PP4 3.25 | 199.8 | 190.3 | 201.9 | 985 (2,715) |
| PP4 3.25 fast | 199.4 | 192.5 | 206.7 | 950 (2,816) |
| PP4 3.25 long prompts | 192.7 | 190.4 | 203.0 | 976 (2,740) |
| PP5 3.25 | 202.8 | 191.3 | 206.6 | 866 (3,091) |
| PP5 3.25 fast | 202.1 | 199.9 | 209.9 | 785 (3,407) |
| PP5 3.25 long prompts | 193.8 | 188.8 | 202.2 | 828 (3,233) |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map, `model.exl3map` is LibertAIDAI's EXL3 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 3 |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --exactness=fast --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --tp_sum_card=2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --tp_sum_card=2 --exactness=fast --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `tp4_fitq2_pro`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --tp_sum_card=2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --tp_sum_card=2 --exactness=fast --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=balanced --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=balanced --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
6. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
7. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
8. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
11. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
12. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
13. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
14. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
15. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
16. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

### Quality on checkpoint 1214

The short set uses 54 prompts and the original's greedy answers. The other sets contain 28 and 54 long prompts.
The captures use one session without drafts. The reference logits of the two long sets were computed by the usual start on the original
weights itself, so the zeros of **Original** there say nothing about quality. Those of the short set come from `--numerics=exact`.

Each entry gives **mean KL in nats per token / changed first choices**.
KL measures how far the next-token probabilities move from the original weights. Lower is closer.
The count tells how often the most likely token changed. Compare settings within the same column.

| Preset | 54 short | 28 long | 54 other long |
| --- | ---: | ---: | ---: |
| Original | 0.0064 / 132 of 7,969 | 0.0000 / 0 of 3,584 | 0.0000 / 0 of 6,853 |
| Original fast | 0.0064 / 132 of 7,969 | 0.0100 / 110 of 3,584 | 0.0117 / 248 of 6,853 |
| EXL3 | 0.0228 / 264 of 7,969 | 0.0467 / 245 of 3,584 | 0.0501 / 498 of 6,853 |
| TP4 2.60 | 0.0157 / 208 of 7,969 | 0.0544 / 271 of 3,584 | 0.0604 / 541 of 6,853 |
| TP4 2.60 fast | 0.0157 / 207 of 7,969 | 0.0549 / 256 of 3,584 | 0.0604 / 529 of 6,853 |
| TP4 + PRO 2.60 | 0.0157 / 208 of 7,969 | 0.0544 / 271 of 3,584 | 0.0604 / 541 of 6,853 |
| TP4 + PRO 2.60 fast | 0.0157 / 207 of 7,969 | 0.0554 / 263 of 3,584 | 0.0608 / 538 of 6,853 |
| PP4 2.60 | 0.0162 / 211 of 7,969 | 0.0546 / 260 of 3,584 | 0.0602 / 512 of 6,853 |
| PP4 2.60 fast | 0.0162 / 211 of 7,969 | 0.0548 / 262 of 3,584 | 0.0614 / 535 of 6,853 |
| PP4 2.60 long prompts | 0.0162 / 211 of 7,969 | 0.0548 / 262 of 3,584 | 0.0614 / 535 of 6,853 |
| PP5 2.60 | 0.0145 / 188 of 7,969 | 0.0409 / 241 of 3,584 | 0.0474 / 483 of 6,853 |
| PP5 2.60 fast | 0.0145 / 188 of 7,969 | 0.0415 / 251 of 3,584 | 0.0489 / 508 of 6,853 |
| PP5 2.60 long prompts | 0.0161 / 219 of 7,969 | 0.0549 / 265 of 3,584 | 0.0617 / 547 of 6,853 |
| TP4 3.25 | 0.0090 / 170 of 7,969 | 0.0269 / 170 of 3,584 | 0.0302 / 378 of 6,853 |
| TP4 3.25 fast | 0.0090 / 170 of 7,969 | 0.0273 / 190 of 3,584 | 0.0305 / 404 of 6,853 |
| TP4 + PRO 3.25 | 0.0090 / 170 of 7,969 | 0.0269 / 170 of 3,584 | 0.0302 / 378 of 6,853 |
| TP4 + PRO 3.25 fast | 0.0090 / 170 of 7,969 | 0.0272 / 187 of 3,584 | 0.0305 / 399 of 6,853 |
| PP4 3.25 | 0.0099 / 181 of 7,969 | 0.0290 / 204 of 3,584 | 0.0314 / 406 of 6,853 |
| PP4 3.25 fast | 0.0099 / 181 of 7,969 | 0.0285 / 203 of 3,584 | 0.0322 / 412 of 6,853 |
| PP4 3.25 long prompts | 0.0099 / 181 of 7,969 | 0.0285 / 203 of 3,584 | 0.0322 / 412 of 6,853 |
| PP5 3.25 | 0.0098 / 188 of 7,969 | 0.0289 / 204 of 3,584 | 0.0313 / 412 of 6,853 |
| PP5 3.25 fast | 0.0098 / 188 of 7,969 | 0.0286 / 191 of 3,584 | 0.0323 / 412 of 6,853 |
| PP5 3.25 long prompts | 0.0098 / 180 of 7,969 | 0.0284 / 195 of 3,584 | 0.0322 / 416 of 6,853 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map, `model.exl3map` is LibertAIDAI's EXL3 map. `golden_1214` holds the original's logits, `cases.txt` the names of the texts of a set, `capture_out` takes the result

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone capture --placement=pp5 --capture_rows=6 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone capture --placement=pp5 --capture_rows=6 --wide_rows=2048 --prefill_fast_math=1 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| TP4_EXL3, 2.9 bpw | `anemone capture --placement=tp4_exl3 --exl3_unrated_map=1 --capture_rows=6 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 3 |
| `tp4_fitq2`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `tp4_fitq2_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `tp4_fitq2_pro`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp4_fitq2`, 2.60 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp4_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp4_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `pp5_fitq2`, 2.60 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `tp4_fitq2`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_fast`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| `tp4_fitq2_pro`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --tp_sum_card=2 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --tp_sum_card=2 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |
| `pp4_fitq2`, 3.25 map | `anemone capture --wide_rows=2048 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_fast`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp4_fitq2_long`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 16 |
| `pp5_fitq2`, 3.25 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `pp5_fitq2_fast`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `pp5_fitq2_long`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
6. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
7. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
8. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
11. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
12. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
13. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
14. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
15. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
16. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

The [full scores](docs/PRESETS.md#quality-against-the-original-weights) also give the loss on the reference text
(NLL) for each FITQ 2.0 preset. For the other placements the loss on each set appears below with the reference
loss in parentheses.

| NLL | 54 short | 28 long | 54 other long |
| --- | ---: | ---: | ---: |
| Original | 0.0930 (0.0859) | 0.2969 (0.2969) | 0.3255 (0.3255) |
| Original fast | 0.0930 (0.0859) | 0.3074 (0.2969) | 0.3395 (0.3255) |
| EXL3 | 0.1134 (0.0859) | 0.3492 (0.2969) | 0.3768 (0.3255) |

### Four CMP cards at 150 W and 250 W

The limit is per CMP 170HX. The PRO does no work in either run. The two waits are for the first token of a cold prompt. The writing columns give tok/s for one story, four stories together, one structured MIA answer and one Fraser answer. [POWER.md](docs/POWER.md) has every prompt length, every number of users and the full command, profile and environment of every server.

| Preset | W | 2,000 tokens, ms (tok/s) | 60,000 tokens, ms (tok/s) | Story | Four | MIA | Fraser |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXL3 | 150 | 1,447 (1,382) | 16,391 (3,660) | 114.7 | Full | 321.9 | 219.6 |
| EXL3 | 250 | 1,369 (1,461) | 14,508 (4,136) | 122.5 | Full | 344.9 | 243.7 |
| TP4 2.60 | 150 | 794 (2,519)\* | 9,724 (6,170)\* | 151.1 | 351.2 | 418.1 | 311.8 |
| TP4 2.60 | 250 | 761 (2,627) | 8,803 (6,816) | 156.9 | 371.6 | 431.8 | 324.8 |
| TP4 2.60 fast | 150 | 767 (2,607)\* | 8,041 (7,462)\* | 151.2 | 351.3 | 412.9 | 307.2 |
| TP4 2.60 fast | 250 | 747 (2,677) | 7,731 (7,761) | 157.8 | 371.8 | 426.3 | 327.4 |
| PP4 2.60 | 150 | 780 (2,565) | 13,501 (4,444) | 94.1 | 206.1 | 251.4 | 191.7 |
| PP4 2.60 | 250 | 667 (2,999) | 11,282 (5,318) | 94.1 | 243.3 | 251.4 | 195.2 |
| PP4 2.60 fast | 150 | 783 (2,554) | 11,467 (5,233) | 94.2 | 205.4 | 251.7 | 188.5 |
| PP4 2.60 fast | 250 | 666 (3,004) | 9,605 (6,247) | 94.3 | 243.7 | 251.8 | 192.7 |
| PP4 2.60 long prompts | 150 | 737 (2,713) | 5,917 (10,140) | 92.3 | 204.1 | 246.7 | 187.0 |
| PP4 2.60 long prompts | 250 | 673 (2,972) | 5,175 (11,593) | 92.3 | 238.1 | 245.7 | 187.9 |
| TP4 3.25 | 150 | 812 (2,464)\* | 10,024 (5,986)\* | 140.5 | Full | 400.5 | 295.4 |
| TP4 3.25 | 250 | 772 (2,591) | 9,007 (6,662) | 147.2 | Full | 418.3 | 319.2 |
| TP4 3.25 fast | 150 | 783 (2,555)\* | 9,062 (6,621)\* | 140.7 | Full | 402.1 | 290.9 |
| TP4 3.25 fast | 250 | 758 (2,640) | 8,343 (7,192) | 147.1 | Full | 424.4 | 311.1 |
| PP4 3.25 | 150 | 779 (2,568) | 11,588 (5,178) | 98.2 | Full | 230.9 | 199.8 |
| PP4 3.25 | 250 | 648 (3,087) | 9,717 (6,175) | 102.0 | Full | 231.0 | 203.3 |
| PP4 3.25 fast | 150 | 781 (2,560) | 10,967 (5,471) | 98.4 | Full | 230.9 | 199.4 |
| PP4 3.25 fast | 250 | 649 (3,083) | 9,183 (6,534) | 102.0 | Full | 230.7 | 198.2 |
| PP4 3.25 long prompts | 150 | 830 (2,410) | 7,356 (8,157) | 98.6 | Full | 228.9 | 192.7 |
| PP4 3.25 long prompts | 250 | 744 (2,687) | 6,291 (9,537) | 102.3 | Full | 228.5 | 199.1 |

\* outdated: v0.0.24-beta, as the 250 W figure beside it. v0.0.27-beta at 150 W takes for 2,000 and 60,000 tokens 692 (2,889) and 9,496 (6,319), fast 662 (3,021) and 7,918 (7,578) with the 2.60 map, 712 (2,808) and 9,894 (6,064), fast 701 (2,853) and 8,948 (6,705) with the 3.25 map; not measured at 250 W.

At 250 W per card, reading covers cold 60,000-token prompts through the first token. Writing covers each Fraser reply from its first piece to its last. The clock is the median across the four CMP cards. Power is the median of their combined draw. Temperature is the highest GPU reading during the test.

| Preset | Work | Clock, MHz | Total, W | Peak, °C |
| --- | ---: | ---: | ---: | ---: |
| EXL3 | Reading | 1,440 | 950 | 73 |
| EXL3 | Writing | 1,455 | 828 | 69 |
| TP4 2.60 | Reading | 1,455 | 946 | 68 |
| TP4 2.60 | Writing | 1,470 | 754 | 64 |
| TP4 2.60 fast | Reading | 1,470 | 860 | 67 |
| TP4 2.60 fast | Writing | 1,470 | 749 | 64 |
| PP4 2.60 | Reading | 1,455 | 509 | 64 |
| PP4 2.60 | Writing | 1,470 | 497 | 56 |
| PP4 2.60 fast | Reading | 1,455 | 604 | 63 |
| PP4 2.60 fast | Writing | 1,470 | 490 | 58 |
| PP4 2.60 long prompts | Reading | 1,425 | 814 | 61 |
| PP4 2.60 long prompts | Writing | 1,470 | 472 | 56 |
| TP4 3.25 | Reading | 1,455 | 947 | 68 |
| TP4 3.25 | Writing | 1,470 | 751 | 62 |
| TP4 3.25 fast | Reading | 1,455 | 931 | 67 |
| TP4 3.25 fast | Writing | 1,470 | 746 | 62 |
| PP4 3.25 | Reading | 1,455 | 594 | 64 |
| PP4 3.25 | Writing | 1,470 | 587 | 59 |
| PP4 3.25 fast | Reading | 1,455 | 515 | 66 |
| PP4 3.25 fast | Writing | 1,470 | 578 | 59 |
| PP4 3.25 long prompts | Reading | 1,425 | 656 | 67 |
| PP4 3.25 long prompts | Writing | 1,470 | 620 | 59 |

The same 54 short prompts at each power limit, with mean KL and changed first choices.

| Preset | 150 W | 250 W |
| --- | ---: | ---: |
| EXL3 | 0.0228 / 264 of 7,969 | 0.0228 / 264 of 7,969 |
| TP4 2.60 | 0.0157 / 208 of 7,969 | 0.0157 / 208 of 7,969 |
| TP4 2.60 fast | 0.0157 / 207 of 7,969 | 0.0157 / 207 of 7,969 |
| PP4 2.60 | 0.0162 / 211 of 7,969 | 0.0162 / 211 of 7,969 |
| PP4 2.60 fast | 0.0162 / 211 of 7,969 | 0.0162 / 211 of 7,969 |
| PP4 2.60 long prompts | 0.0162 / 211 of 7,969 | 0.0162 / 211 of 7,969 |
| TP4 3.25 | 0.0090 / 170 of 7,969 | 0.0090 / 170 of 7,969 |
| TP4 3.25 fast | 0.0090 / 170 of 7,969 | 0.0090 / 170 of 7,969 |
| PP4 3.25 | 0.0099 / 181 of 7,969 | 0.0099 / 181 of 7,969 |
| PP4 3.25 fast | 0.0099 / 181 of 7,969 | 0.0099 / 181 of 7,969 |
| PP4 3.25 long prompts | 0.0099 / 181 of 7,969 | 0.0099 / 181 of 7,969 |

## Engine comparison

### TensorFold on the same four cards

[TensorFold](https://github.com/ashhart/TensorFold) with
[Morrowmake's recipe](https://github.com/Morrowmake/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold), measured on 30 December 2026 on
the same four cards at 150 W with the same 2.60 bpw map at 1M. Best figure of a row in bold. TensorFold reads prompts faster and takes more users.
Anemone writes stories and programs faster for one to four users and keeps writing while a long prompt is read.
Both write with thinking off.
[ENGINES.md](docs/ENGINES.md) has every length, every number of users, MIA, quality, the five-card starts and what differs between the two.

| Four cards at 150 W, 2.60 map | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts | TensorFold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First token of 500 tokens, ms (tok/s) | 267 (1,876) | 213 (2,351) | 370 (1,352) | 371 (1,349) | 348 (1,437) | **187 (2,670)** |
| First token of 2,000 tokens, ms (tok/s) | 692 (2,889) | 662 (3,021) | 780 (2,565) | 783 (2,554) | 737 (2,713) | **381 (5,245)** |
| First token of 8,000 tokens, ms (tok/s) | 1,886 (4,242) | 1,383 (5,785) | 2,196 (3,644) | 2,067 (3,870) | 1,470 (5,444) | **1,031 (7,757)** |
| First token of 60,000 tokens, ms (tok/s) | 9,496 (6,319) | 7,918 (7,578) | 13,501 (4,444) | 11,467 (5,233) | 5,917 (10,140) | **5,599 (10,715)** |
| One user, a story, tok/s | 151.1 | **151.2** | 94.1 | 94.2 | 92.3 | 133.4 |
| One user, a C program | 370.5 | **371.1** | 234.9 | 235.3 | 230.3 | 355.9 |
| One user, prose | 226.1 | 226.0 | 135.0 | 135.3 | 133.0 | **230.3** |
| 2 users, stories together | 229.5 | **229.7** | 168.5 | 169.5 | 160.5 | 215.4 |
| 4 users, stories together | 351.2 | **351.3** | 206.1 | 205.4 | 204.1 | 304.0 |
| 8 users, stories together | not served | not served | 252.6 | 252.6 | not served | **406.5** |
| 16 users, stories together | not served | not served | not served | not served | not served | **574.1** |
| Three writers together while a cold 60K is read | 89.0 | 88.7 | 153.5 | **156.0** | 91.0 | 7.0 |
| That prompt's first token, s (tok/s) | 16.51 (3,709) | 14.86 (4,120) | 25.02 (2,447) | 21.66 (2,828) | 9.56 (6,407) | **5.74 (10,661)** |
| Longest wait of a writer there, ms | 371 | 348 | **62** | 69 | 242 | 5,784 |
| Fraser, one user, tok/s | **311.8** | 307.2 | 191.7 | 188.5 | 187.0 | 287.8 |
| Fraser, first token, ms (tok/s) | 1,056 (2,535) | 685 (3,907) | 1,096 (2,443) | 946 (2,830) | 897 (2,982) | **434 (6,168)** |
| Loss on 54 short prompts (original 0.0859) | **0.1029** | 0.1031 | 0.1034 | 0.1034 | 0.1034 | 0.1030 |

With `--prefill_row_owners=1` TP4_FITQ2 reads long prompts sooner, with the same answers: 8,000 tokens in 1,732 ms (4,618 tok/s), 16,000 in 2,429 ms (6,587 tok/s), 32,000 in
3,944 ms (8,113 tok/s), 60,000 in 6,478 ms (9,262 tok/s). Short ones take longer with it ([when to use it](docs/models/deepseek_v41_flash/SERVING.md#knob-prefill_row_owners)).

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings. The first tokens of TP4_FITQ2, with and without the PRO: v0.0.27-beta, SHA-256 `fdd7d76c…`, 1 January 2027, same commands; the usual starts have `--tp_split_least_rows=448` in place of 512.
- **TensorFold:** recipe `507a1358` on TensorFold `ccce693d`, 1,048,576 tokens a request, 16 sessions that share 3,145,728 tokens, 2.60 map. Its command and environment are below the profiles
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map. TensorFold ran in a container: `/model` is the 2.60 map there, `/recipe` its recipe

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
4. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

TensorFold, one process a card. The first card's, then the other three's (`TF_TP_RANK` and `TF_TP_DEVICE` count from 0 to 3):

```sh
tensorfold-dsv41 serve /model --host 127.0.0.1 --port 8000 --name deepseek-v4.1-flash --context 1048576 --max-tokens 262144 --top-p 1.0 --no-thinking
tf-dsv41 follow /model /recipe/.runtime/assets
```

Its environment:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0,1,2,3
TF_COMM_BACKEND=mailbox
TF_DSV41_ASSETS=/recipe/.runtime/assets
TF_DSV41_BATCH_INVARIANT=0
TF_DSV41_BRANCHES=1
TF_DSV41_CALIB=zig
TF_DSV41_CALIB_CYCLE=6
TF_DSV41_CALIB_DIR=/recipe/.runtime/calib
TF_DSV41_CALIB_RECHECK=6
TF_DSV41_CALIB_REPS=7
TF_DSV41_CALIB_WARM=2
TF_DSV41_DEPTH=cost
TF_DSV41_DRAFT_1AG=1
TF_DSV41_DRAFT_CHAIN=0
TF_DSV41_DRAFT_GRAPHS=1
TF_DSV41_DRAFT_PLAIN_STREAMS=2
TF_DSV41_DRAFT_SKIP=1
TF_DSV41_DSPARK_BLOCK=7
TF_DSV41_DSPARK_CONC_K=1
TF_DSV41_ENGRAM_COMPACT_WKV=1
TF_DSV41_ENGRAM_GATE=0
TF_DSV41_ENGRAM_SHM=1
TF_DSV41_ENGRAM_WARM=1
TF_DSV41_GRAPHS=1
TF_DSV41_GRAPHS_MAX=128
TF_DSV41_GRAPH_MARKS=8
TF_DSV41_GREEDY_GPU=1
TF_DSV41_GUMBEL_DIRECT=1
TF_DSV41_INDEX_BUDGET_MIB=32
TF_DSV41_INDEX_PAGES=1
TF_DSV41_INDEX_TP_SHARD=1
TF_DSV41_KV_SPLIT=0
TF_DSV41_MHC_DEFER=1
TF_DSV41_OWN_PREFILL=1
TF_DSV41_PF_4K=1
TF_DSV41_PF_4K_MEMORY_OK=1
TF_DSV41_PF_TBO=1
TF_DSV41_PLD=1
TF_DSV41_POOL_TOKENS=3145728
TF_DSV41_PREFILL=replay
TF_DSV41_PROMPT_TAIL=verify
TF_DSV41_R1=0
TF_DSV41_REPL_ATTN=1
TF_DSV41_ROWS_CAP=16
TF_DSV41_SAMPLING=1
TF_DSV41_SESSION_RAM_MIB=8192
TF_DSV41_SLOTS=16
TF_DSV41_SLOT_DRAFTS=1
TF_EDIT_COPY_DRAFT=0
TF_EXPERIMENTAL=deepseek
TF_LOAD_DIRECT=1
TF_LOAD_PREFETCH=4
TF_TP_INBOX=device
TF_TP_KERNEL_IMAGE=/recipe/.runtime/install/tp_mailbox.fatbin
TF_TP_LISTEN=127.0.0.1
TF_TP_MAILBOX_BF16Z=1
TF_TP_MAILBOX_MAX_KB=40960
TF_TP_MASTER=127.0.0.1
TF_TP_PORT=29500
TF_TP_WORLD=4
TF_X3_COPY_CAP=5
```

</details>

### MoNaiZi-170HX on the same five cards

[MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX) by Zack ([@ZackO2o](https://github.com/ZackO2o)), an engine in Rust, measured on 30 December 2026
on the same four cards at 150 W and the PRO at 400 W with DeepSeek's original weights at 1M. The fair partner is PP5 with the same weights:
MoNaiZi-170HX reads prompts faster and is faster for one user, Anemone is faster for several users and keeps writing while a long prompt is read. The FITQ2 starts
use the smaller 2.60 bpw map, which loses some quality. The original weights do not fit on four of these cards, so a patch of ours puts part of the experts on the PRO, and its figures
carry the price of that. Both write with thinking off. Best figure of a row in bold.

| Four cards at 150 W and the PRO at 400 W | MoNaiZi-170HX | PP5, original weights | TP4_FITQ2 + PRO | TP4_FITQ2 + PRO, fast | PP5_FITQ2 | PP5_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A cold prompt of 1,949 tokens alone, ms (tok/s) | 578 (3,373) | 682 (2,858) | 795 (2,450) | **461 (4,229)** | 619 (3,146) | 617 (3,158) |
| A cold prompt of 8,593 tokens alone, ms (tok/s) | 1,207 (7,120) | 2,123 (4,047) | 2,083 (4,125) | **1,096 (7,841)** | 1,916 (4,486) | 1,740 (4,940) |
| A cold prompt of 60,526 tokens alone, ms (tok/s) | 6,416 (9,434) | 10,408 (5,815) | 8,710 (6,949) | **6,021 (10,052)** | 10,266 (5,896) | 6,196 (9,769) |
| One user, a story, tok/s | 124.5 | 117.0 | 151.1 | **151.7** | 106.8 | 114.1 |
| One user, a C program | 301.5 | 257.8 | 371.0 | **372.1** | 255.7 | 260.8 |
| One user, prose | 172.5 | 147.0 | 225.8 | **227.2** | 160.5 | 155.7 |
| 2 users, stories together | 182.8 | 206.1 | **230.2** | 230.1 | 198.3 | 194.2 |
| 4 users, stories together | 270.3 | 321.8 | 351.2 | **351.7** | **351.7** | 313.4 |
| 8 users, stories together | 368.0 | not served | not served | not served | **501.4** | 438.3 |
| 16 users, stories together | 480.8 | not served | not served | not served | **675.9** | not served |
| Three writers together while a cold 60K is read | 26.1 | 158.7 | 89.7 | 88.9 | **183.5** | 124.2 |
| That prompt's first token, s (tok/s) | 14.09 (4,346) | 16.55 (3,700) | 15.10 (4,057) | 12.70 (4,821) | 18.18 (3,368) | **8.69 (7,048)** |
| Longest wait of a writer there, ms | 316 | 61 | 370 | 347 | **51** | 785 |
| Fraser, one user, tok/s | 212.2 | 199.4 | 306.9 | **312.1** | 199.8 | 214.2 |
| Fraser, first token, ms (tok/s) | 631 (4,235) | 953 (2,805) | 1,052 (2,542) | **609 (4,394)** | 859 (3,113) | 798 (3,353) |
| Loss on 54 short prompts (original 0.0859) | **0.0918** | 0.0930 | 0.1029 | 0.1031 | 0.1004 | 0.1037 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **MoNaiZi-170HX:** `05327f93` with our patches (part of the experts on the PRO), DeepSeek's original weights, 16 sessions of up to 1,048,576 tokens. Its command and environment are below the profiles
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map. MoNaiZi-170HX ran in a container: `/model` holds DeepSeek's original files there, `/out/state` is an empty folder

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
5. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

MoNaiZi-170HX, one process for all cards:

```sh
server serve --no-cuda-graph --model-dir /model --host 127.0.0.1 --port 8100 --model-name anemone --max-chunk 10496 --max-slots 16 --max-comp-len 1048576 --preload-engram
```

Its environment:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0,1,3,4,2
MONAIZI_SNAPSHOT_DIR=/out/state
RAYON_NUM_THREADS=16
```

</details>

### Earlier engines

Anemone uses checkpoint **1214** at 1M on v0.0.24-beta, with the usual settings at 150 W per CMP.
The engines marked `*` used checkpoint **1017** on four CMP cards and are out of date. Their figures come from the
[5–6 November 2026 comparison](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md), with the original
settings and power limits. GNmac ran 1.2.0 on 1 November. Morrow ran 1.0.1 (released on 1 November).
Curtis ran the 2 November speed release. These measurements differ in date, weights, context and clients.

| Property | Original | EXL3 | TP4 2.60 | TP4 3.25 | PP5 2.60 | PP5 3.25 | Curtis* | Morrow* | GNmac* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Runtime | C11/CUDA | C11/CUDA | C11/CUDA | C11/CUDA | C11/CUDA | C11/CUDA | vLLM | vLLM | vLLM |
| Cards | 4 CMP + PRO | 4 CMP | 4 CMP | 4 CMP | 4 CMP + PRO | 4 CMP + PRO | 4 × CMP 170HX | 4 × CMP 170HX | 4 × CMP 170HX |
| Placement | PP5 | TP4 | TP4 | TP4 | PP5 | PP5 | TP4 | TP4 | TP4; PP4 option |
| Routed weights | FP8/FP4 | EXL3 hybrid | FITQ 2.0 | FITQ 2.0 | FITQ 2.0 | FITQ 2.0 | EXL3 hybrid | EXL3 hybrid | EXL3 hybrid |
| State/KV storage | FP16 carriers | FP16 carriers | FP16 carriers | FP16 carriers | FP16 carriers | FP16 carriers | BF16 | BF16 | FP8 + BF16 RoPE |
| Drafting | DSpark | DSpark | DSpark | DSpark | DSpark | DSpark | DSpark | DSpark | DSpark |

## Benchmark comparison

C1 means one user and C8 means eight at once. The Anemone columns use MIA at 1M. The other columns retain
the [donor test](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v1-11-donor-decode-gnmacs-pinned-client-180-w-aggregate-toks-c1-per-stream).
The [strict cold test](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v2-prefill) took the median
of nine requests with no cached tokens. Anemone's ten-length test above measures each length separately.

| Metric | Original | EXL3 | TP4 2.60 | TP4 3.25 | PP5 2.60 | PP5 3.25 | Curtis* | Morrow* | GNmac* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 structured (tok/s) | 257.2 | 321.9 | 418.1 | 400.5 | 285.4 | 282.8 | 291.4 | 312.5 | 355.8 |
| C1 code (tok/s) | 179.6 | 266.9 | 364.9 | 287.6 | 243.0 | 194.1 | 212.3 | 245.5 | 259.8 |
| C1 prose (tok/s) | 147.1 | 162.2 | 224.7 | 222.5 | 160.8 | 156.0 | 150.9 | 164.2 | 193.6 |
| C8 structured total (tok/s) | Full | Full | Full | Full | 1,099.7 | 1,174.1 | 806.8 | 779.8 | 886.3 |
| C8 code total (tok/s) | Full | Full | Full | Full | 779.0 | 726.7 | 475.0 | 436.0 | 609.3 |
| C8 prose total (tok/s) | Full | Full | Full | Full | 759.7 | 769.0 | 348.6 | 433.7 | 448.4 |
| Strict cold, nine requests (tok/s) | — | — | — | — | — | — | 1746.0 | 3807.0 | 2343.0 |
| Fraser C1 first token, ms (tok/s) | 953 (2,805) | 1,613 (1,659) | 1,056 (2,535) | 1,101 (2,430) | 859 (3,113) | 866 (3,091) | 1,518 (1,742) | 857 (3,085) | 1,118 (2,365) |
| Prepared start (s) | 49–50 | 44 | 48–49 | 35–36 | 49–50 | 49 | 499.0 | ~210–420 | ~205 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=balanced --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

</details>

The [start times](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#a-identity-provenance-packaging)
use prepared models. Anemone's range spans recorded starts and excludes replica creation. Other engines retain
their own process or container boundaries and readiness checks.

## Fraser comparison

The [November Fraser test](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v3-fraser-27k-prompt-thinking-off-2048-token-cap-t0)
used a 2.7K prompt with thinking off, temperature zero and a 2,048-token cap.
C4 means four users at once. End-to-end throughput includes the wait for the first token.
The current Anemone test records one user's decode and first token. The rate in brackets is a user's prompt tokens divided by
that user's wait (2,644 tokens in November), so with several users it counts one prompt, not all of them.

| Metric | Original | EXL3 | TP4 2.60 | TP4 3.25 | PP5 2.60 | PP5 3.25 | Curtis* | Morrow* | GNmac* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 per user (tok/s) | 199.4 | 219.6 | 311.8 | 295.4 | 199.8 | 202.8 | 214.1 | 231.8 | 253.8 |
| C1 first token, ms (tok/s) | 953 (2,805) | 1,613 (1,659) | 1,056 (2,535) | 1,101 (2,430) | 859 (3,113) | 866 (3,091) | 1,518 (1,742) | 857 (3,085) | 1,118 (2,365) |

The November measurements also include these tests.

| Metric | Curtis* | Morrow* | GNmac* |
| --- | ---: | ---: | ---: |
| C1 end to end (tok/s) | 183.9 | 210.2 | 221.6 |
| C4 per user (tok/s) | 74.2 | 94.6 | 103.0 |
| C4 end to end (tok/s) | 258.6 | 316.2 | 339.8 |
| C4 first token, ms (tok/s) | 4,610 (574) | 3,547 (745) | 3,450 (766) |
| C8 per user (tok/s) | 55.5 | 55.2 | 63.1 |
| C8 end to end (tok/s) | 361.9 | 361.9 | 421.1 |
| C8 first token, ms (tok/s) | 6,993 (378) | 6,825 (387) | 5,081 (520) |

<a id="pp5-on-checkpoint-1214-v0018-beta"></a>
<a id="tp4_fitq-on-v0013-beta"></a>
<a id="v0012-beta-against-v0011-beta"></a>
<a id="v0011-beta-measurements"></a>

[Measurement history](docs/HISTORY.md) retains the earlier versions, including the
[1214 comparison with the sm80 fork](docs/HISTORY.md#comparison-with-the-sm80-fork-on-1214)
and the [1017 comparison with vLLM](docs/HISTORY.md#tp4_fitq-on-v0013-beta).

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
- [Measurement history](docs/HISTORY.md) groups the older results by release and checkpoint.
- [FITQ 2.0 presets](docs/PRESETS.md): boot scripts, fast against usual, every table.
- [Engines](docs/ENGINES.md): Anemone, TensorFold and MoNaiZi-170HX on the same cards.
- [Benchmark commands](docs/BENCHMARK_COMMANDS.md): the full server command behind every table.
- [Development](docs/DEVELOPMENT.md): checks, generators and source layout.
- [Tools](tools/README.md): source programs, dependencies and examples.
- [Release notes](RELEASE_NOTES.md): version scope and known limits.
- [Contributing](CONTRIBUTING.md): the standards for pull requests, issues and requests.
- [Validation](docs/VALIDATION.md): build verification and evidence boundaries.

The tree contains source, required build inputs and curated public results.
Development notebooks, operator handoffs and raw workstation logs are retained
outside the public repository. Generated build outputs belong in `build/`.

## Contributions by users

Thank you to everyone who runs Anemone, reports what goes wrong and sends a fix. These changes came from users:

- **Miguel Camba** ([@cibernox](https://github.com/cibernox)): one server answers to several model names,
  `--model_alias=name,name` ([#1](https://github.com/anoane/anemone/pull/1), v0.0.25-beta).
- **Snoby** ([@snoby](https://github.com/snoby)):
  - builds for processors without AVX-512, with the processor and the compiler named on the command line or in the
    environment ([#5](https://github.com/anoane/anemone/pull/5), v0.0.25-beta);
  - `GET /load` and `POST /v1/chat/completions/render` for a router in front of several servers
    ([#4](https://github.com/anoane/anemone/pull/4), v0.0.25-beta);
  - the cause of a failed start with part of the n-gram tables on a drive, and a fix for it
    ([#2](https://github.com/anoane/anemone/pull/2), mended in v0.0.24-beta);
  - the report of a start that hangs after another server has ended
    ([#3](https://github.com/anoane/anemone/issues/3), open).

Yours is welcome too: [CONTRIBUTING.md](CONTRIBUTING.md) says how.

## Credits

Anemone exists because many people publish their work: weight formats, kernels, serving recipes, quantized models,
measurements and what they found out about the cards. Thank you to all of them.

### Special thanks

- **Morrowmake** ([X](https://x.com/Morrowmake), [GitHub](https://github.com/Morrowmake), [Hugging Face](https://huggingface.co/Morrowmake)) —
  the author of [FITQ and FITQ 2.0](https://github.com/Morrowmake/fitq), the weight format, its specification, its encoder and its test
  vectors. Every FITQ2 preset of Anemone reads this format. Morrowmake also made the
  [2.60 bpw map](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) with which this model serves up to ten sessions of 1M
  on four 64 GB cards, the [recipe](https://github.com/Morrowmake/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold) that runs it on TensorFold, and
  [open inference kernels for the CMP 170HX](https://github.com/Morrowmake/vllm-cmp170hx).
- **Ash Hart** ([X](https://x.com/ashxhart), [GitHub](https://github.com/ashhart)) — the author of
  [TensorFold](https://github.com/ashhart/TensorFold), the engine we measure ourselves against. Anemone's FITQ decode kernels and
  the bound of its one-pass sampler are designs after TensorFold and Morrowmake's version of it, and we learned from its prompt kernels and
  from the way it runs two prompt chunks half a layer apart. No code was copied. On the same four cards at 150 W TensorFold reads a cold prompt of 60,000 tokens in 5,599 ms (10,715 tok/s), faster than any
  start of Anemone there. That is our goal for prompts. See [the comparison](docs/ENGINES.md).
- **Zack** ([@ZackO2o](https://github.com/ZackO2o)) — [MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX), an engine in Rust for the same cards and model. Its fast reading of prompts set the goal for v0.0.24-beta, and the joined last step, the faster prompt arithmetic and the larger chunks follow its ideas ([thanks](RELEASE_NOTES.md#thanks-to-zack-and-monaizi-170hx)).

### People and groups

- **Curtis** ([@BBacktesting](https://x.com/BBacktesting)) — [CurtisAccelerate](https://github.com/CurtisAccelerate).
- **GNmac** ([@GNmac](https://x.com/GNmac)) — [CMP 170HX project](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx).
- **Sean Phan** ([@seanphan](https://x.com/seanphan)) — [PixelML/club-170hx](https://github.com/PixelML/club-170hx).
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
