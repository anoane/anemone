<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Golden quality on checkpoints 1214 and 1017

Every number on this page below the checkpoint 1214 section is checkpoint 1017's: its golden dataset, its packs and
maps. Checkpoint 1214 (since v0.0.14-beta) has its own references, which a 1017 capture is never scored against (the scorer binds
each capture to the golden's checkpoint, [golden_score.md](../../../../tools/golden_score.md)).

## Checkpoint 1214

### v0.0.24-beta, 30 December 2026

The paths are examples. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone` for checkpoint 1214.
`/opt/anemone/data_1214/fitq2` and `/opt/anemone/data_1214/fitq2_325` are [Morrowmake's 2.60 bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw)
and [AdrienBrault's 3.25 bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) folders.
The RTX PRO 6000 is visible as card 2 in these commands. Check your card numbers before starting.

`/opt/anemone/golden_1214` is the golden dataset root, `/opt/anemone/cases.txt` the file of case keys (one `set/id` per line)
and `/opt/anemone/capture_out` a separate output directory for each capture.

Each `anemone capture` uses the preset's rows and arithmetic with one session and no drafts.
KL is the distance from the original weights' next-token distribution in nats per position.
NLL measures the loss on the reference text. The last column counts positions where the
most likely token differs from the original's. The long sets have different prompts and
reference losses. Compare presets within the same table.

#### 54 short prompts

| Preset | Positions | KL mean | NLL | Original NLL | Top-1 agreement | Different first choices |
| --- | --- | --- | --- | --- | --- | --- |
| `tp4_fitq2`, 2.60 map | 7,969 | 0.015693 | 0.102897 | 0.085873 | 97.390% | 208 |
| `tp4_fitq2_fast`, 2.60 map | 7,969 | 0.015734 | 0.103079 | 0.085873 | 97.402% | 207 |
| `tp4_fitq2_pro`, 2.60 map | 7,969 | 0.015693 | 0.102897 | 0.085873 | 97.390% | 208 |
| `tp4_fitq2_pro_fast`, 2.60 map | 7,969 | 0.015734 | 0.103079 | 0.085873 | 97.402% | 207 |
| `pp4_fitq2`, 2.60 map | 7,969 | 0.016223 | 0.103401 | 0.085873 | 97.352% | 211 |
| `pp4_fitq2_fast`, 2.60 map | 7,969 | 0.016223 | 0.103401 | 0.085873 | 97.352% | 211 |
| `pp4_fitq2_long`, 2.60 map | 7,969 | 0.016223 | 0.103401 | 0.085873 | 97.352% | 211 |
| `pp5_fitq2`, 2.60 map | 7,969 | 0.014460 | 0.100431 | 0.085873 | 97.641% | 188 |
| `pp5_fitq2_fast`, 2.60 map | 7,969 | 0.014460 | 0.100431 | 0.085873 | 97.641% | 188 |
| `pp5_fitq2_long`, 2.60 map | 7,969 | 0.016053 | 0.103653 | 0.085873 | 97.252% | 219 |
| `tp4_fitq2`, 3.25 map | 7,969 | 0.008987 | 0.095615 | 0.085873 | 97.867% | 170 |
| `tp4_fitq2_fast`, 3.25 map | 7,969 | 0.008987 | 0.095615 | 0.085873 | 97.867% | 170 |
| `tp4_fitq2_pro`, 3.25 map | 7,969 | 0.008987 | 0.095615 | 0.085873 | 97.867% | 170 |
| `tp4_fitq2_pro_fast`, 3.25 map | 7,969 | 0.008987 | 0.095615 | 0.085873 | 97.867% | 170 |
| `pp4_fitq2`, 3.25 map | 7,969 | 0.009864 | 0.097011 | 0.085873 | 97.729% | 181 |
| `pp4_fitq2_fast`, 3.25 map | 7,969 | 0.009864 | 0.097011 | 0.085873 | 97.729% | 181 |
| `pp4_fitq2_long`, 3.25 map | 7,969 | 0.009864 | 0.097011 | 0.085873 | 97.729% | 181 |
| `pp5_fitq2`, 3.25 map | 7,969 | 0.009806 | 0.097107 | 0.085873 | 97.641% | 188 |
| `pp5_fitq2_fast`, 3.25 map | 7,969 | 0.009806 | 0.097107 | 0.085873 | 97.641% | 188 |
| `pp5_fitq2_long`, 3.25 map | 7,969 | 0.009795 | 0.096823 | 0.085873 | 97.741% | 180 |
| PP5, original weights | 7,969 | 0.006405 | 0.092986 | 0.085873 | 98.344% | 132 |
| PP5, original weights, fast | 7,969 | 0.006405 | 0.092986 | 0.085873 | 98.344% | 132 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map. `golden_1214` holds the original's logits, `cases.txt` the names of the texts of a set, `capture_out` takes the result

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_pro`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2`, 2.60 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp4_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp4_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp5_fitq2`, 2.60 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp5_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp5_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `tp4_fitq2`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `tp4_fitq2_fast`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `tp4_fitq2_pro`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --tp_sum_card=2 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --tp_sum_card=2 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `pp4_fitq2`, 3.25 map | `anemone capture --wide_rows=2048 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp4_fitq2_fast`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp4_fitq2_long`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp5_fitq2`, 3.25 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp5_fitq2_fast`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp5_fitq2_long`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| PP5, original weights | `anemone capture --placement=pp5 --capture_rows=6 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| PP5, original weights, fast | `anemone capture --placement=pp5 --capture_rows=6 --wide_rows=2048 --prefill_fast_math=1 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
6. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
8. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
11. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
12. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
13. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`
14. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
15. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`

</details>

#### 28 long prompts

| Preset | Positions | KL mean | NLL | Original NLL | Top-1 agreement | Different first choices |
| --- | --- | --- | --- | --- | --- | --- |
| `tp4_fitq2`, 2.60 map | 3,584 | 0.054401 | 0.360315 | 0.296915 | 92.439% | 271 |
| `tp4_fitq2_fast`, 2.60 map | 3,584 | 0.054897 | 0.358875 | 0.296915 | 92.857% | 256 |
| `tp4_fitq2_pro`, 2.60 map | 3,584 | 0.054401 | 0.360315 | 0.296915 | 92.439% | 271 |
| `tp4_fitq2_pro_fast`, 2.60 map | 3,584 | 0.055434 | 0.358552 | 0.296915 | 92.662% | 263 |
| `pp4_fitq2`, 2.60 map | 3,584 | 0.054595 | 0.359183 | 0.296915 | 92.746% | 260 |
| `pp4_fitq2_fast`, 2.60 map | 3,584 | 0.054821 | 0.360436 | 0.296915 | 92.690% | 262 |
| `pp4_fitq2_long`, 2.60 map | 3,584 | 0.054821 | 0.360436 | 0.296915 | 92.690% | 262 |
| `pp5_fitq2`, 2.60 map | 3,584 | 0.040946 | 0.346273 | 0.296915 | 93.276% | 241 |
| `pp5_fitq2_fast`, 2.60 map | 3,584 | 0.041476 | 0.347567 | 0.296915 | 92.997% | 251 |
| `pp5_fitq2_long`, 2.60 map | 3,584 | 0.054923 | 0.359827 | 0.296915 | 92.606% | 265 |
| `tp4_fitq2`, 3.25 map | 3,584 | 0.026923 | 0.328433 | 0.296915 | 95.257% | 170 |
| `tp4_fitq2_fast`, 3.25 map | 3,584 | 0.027255 | 0.328900 | 0.296915 | 94.699% | 190 |
| `tp4_fitq2_pro`, 3.25 map | 3,584 | 0.026923 | 0.328433 | 0.296915 | 95.257% | 170 |
| `tp4_fitq2_pro_fast`, 3.25 map | 3,584 | 0.027175 | 0.329047 | 0.296915 | 94.782% | 187 |
| `pp4_fitq2`, 3.25 map | 3,584 | 0.029005 | 0.331882 | 0.296915 | 94.308% | 204 |
| `pp4_fitq2_fast`, 3.25 map | 3,584 | 0.028477 | 0.333400 | 0.296915 | 94.336% | 203 |
| `pp4_fitq2_long`, 3.25 map | 3,584 | 0.028477 | 0.333400 | 0.296915 | 94.336% | 203 |
| `pp5_fitq2`, 3.25 map | 3,584 | 0.028879 | 0.331463 | 0.296915 | 94.308% | 204 |
| `pp5_fitq2_fast`, 3.25 map | 3,584 | 0.028562 | 0.333262 | 0.296915 | 94.671% | 191 |
| `pp5_fitq2_long`, 3.25 map | 3,584 | 0.028368 | 0.332573 | 0.296915 | 94.559% | 195 |
| PP5, original weights | 3,584 | 0.000000 | 0.296915 | 0.296915 | 100.000% | 0 |
| PP5, original weights, fast | 3,584 | 0.010032 | 0.307438 | 0.296915 | 96.931% | 110 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map. `golden_1214` holds the original's logits, `cases.txt` the names of the texts of a set, `capture_out` takes the result

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_pro`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2`, 2.60 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp4_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp4_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp5_fitq2`, 2.60 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp5_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp5_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `tp4_fitq2`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `tp4_fitq2_fast`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `tp4_fitq2_pro`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --tp_sum_card=2 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --tp_sum_card=2 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `pp4_fitq2`, 3.25 map | `anemone capture --wide_rows=2048 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp4_fitq2_fast`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp4_fitq2_long`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp5_fitq2`, 3.25 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp5_fitq2_fast`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp5_fitq2_long`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| PP5, original weights | `anemone capture --placement=pp5 --capture_rows=6 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| PP5, original weights, fast | `anemone capture --placement=pp5 --capture_rows=6 --wide_rows=2048 --prefill_fast_math=1 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
6. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
8. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
11. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
12. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
13. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`
14. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
15. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`

</details>

#### 54 long prompts of even length

| Preset | Positions | KL mean | NLL | Original NLL | Top-1 agreement | Different first choices |
| --- | --- | --- | --- | --- | --- | --- |
| `tp4_fitq2`, 2.60 map | 6,853 | 0.060391 | 0.389191 | 0.325505 | 92.106% | 541 |
| `tp4_fitq2_fast`, 2.60 map | 6,853 | 0.060393 | 0.388024 | 0.325505 | 92.281% | 529 |
| `tp4_fitq2_pro`, 2.60 map | 6,853 | 0.060391 | 0.389191 | 0.325505 | 92.106% | 541 |
| `tp4_fitq2_pro_fast`, 2.60 map | 6,853 | 0.060800 | 0.389522 | 0.325505 | 92.149% | 538 |
| `pp4_fitq2`, 2.60 map | 6,853 | 0.060234 | 0.387643 | 0.325505 | 92.529% | 512 |
| `pp4_fitq2_fast`, 2.60 map | 6,853 | 0.061409 | 0.389160 | 0.325505 | 92.193% | 535 |
| `pp4_fitq2_long`, 2.60 map | 6,853 | 0.061409 | 0.389160 | 0.325505 | 92.193% | 535 |
| `pp5_fitq2`, 2.60 map | 6,853 | 0.047429 | 0.376368 | 0.325505 | 92.952% | 483 |
| `pp5_fitq2_fast`, 2.60 map | 6,853 | 0.048867 | 0.378318 | 0.325505 | 92.587% | 508 |
| `pp5_fitq2_long`, 2.60 map | 6,853 | 0.061687 | 0.389466 | 0.325505 | 92.018% | 547 |
| `tp4_fitq2`, 3.25 map | 6,853 | 0.030155 | 0.359011 | 0.325505 | 94.484% | 378 |
| `tp4_fitq2_fast`, 3.25 map | 6,853 | 0.030528 | 0.359735 | 0.325505 | 94.105% | 404 |
| `tp4_fitq2_pro`, 3.25 map | 6,853 | 0.030155 | 0.359011 | 0.325505 | 94.484% | 378 |
| `tp4_fitq2_pro_fast`, 3.25 map | 6,853 | 0.030454 | 0.359351 | 0.325505 | 94.178% | 399 |
| `pp4_fitq2`, 3.25 map | 6,853 | 0.031389 | 0.359840 | 0.325505 | 94.076% | 406 |
| `pp4_fitq2_fast`, 3.25 map | 6,853 | 0.032200 | 0.362001 | 0.325505 | 93.988% | 412 |
| `pp4_fitq2_long`, 3.25 map | 6,853 | 0.032200 | 0.362001 | 0.325505 | 93.988% | 412 |
| `pp5_fitq2`, 3.25 map | 6,853 | 0.031325 | 0.359755 | 0.325505 | 93.988% | 412 |
| `pp5_fitq2_fast`, 3.25 map | 6,853 | 0.032322 | 0.362568 | 0.325505 | 93.988% | 412 |
| `pp5_fitq2_long`, 3.25 map | 6,853 | 0.032210 | 0.362122 | 0.325505 | 93.930% | 416 |
| PP5, original weights | 6,853 | 0.000000 | 0.325505 | 0.325505 | 100.000% | 0 |
| PP5, original weights, fast | 6,853 | 0.011707 | 0.339466 | 0.325505 | 96.381% | 248 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map, `fitq2_325` the 3.25 map. `golden_1214` holds the original's logits, `cases.txt` the names of the texts of a set, `capture_out` takes the result

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_pro`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2`, 2.60 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp4_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp4_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp5_fitq2`, 2.60 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp5_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp5_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| `tp4_fitq2`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `tp4_fitq2_fast`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 11 |
| `tp4_fitq2_pro`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --tp_sum_card=2 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 10 |
| `tp4_fitq2_pro_fast`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --tp_sum_card=2 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 12 |
| `pp4_fitq2`, 3.25 map | `anemone capture --wide_rows=2048 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp4_fitq2_fast`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp4_fitq2_long`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 13 |
| `pp5_fitq2`, 3.25 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |
| `pp5_fitq2_fast`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 8 |
| `pp5_fitq2_long`, 3.25 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 9 |
| PP5, original weights | `anemone capture --placement=pp5 --capture_rows=6 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 14 |
| PP5, original weights, fast | `anemone capture --placement=pp5 --capture_rows=6 --wide_rows=2048 --prefill_fast_math=1 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 15 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
6. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
8. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
9. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
10. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
11. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
12. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--prefill_fast_math=29`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
13. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`
14. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
15. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`

</details>

\* outdated or in progress on 31 December 2026: the current TP4_EXL3 map is LibertAIDAI's 2.9 bpw map, and another public
map is being chosen. [POWER.md](../../../POWER.md) has the four CMP cards at 250 W beside 150 W.

PP5's usual start on the original weights computed the reference logits of long54 and long54even itself, so its zeros on the 28 and on the
54 other long prompts only show that v0.0.24-beta gives the same probabilities again. Golden 54 comes from `--numerics=exact`.

`TP4_A4NX`, `PP5_A4NX` and `TP4_FITQ` still exist in this release and will be removed. See [HISTORY.md](../../../HISTORY.md).

### Reference sets and earlier captures

The reference sets, all made on the 1214 pack (`original.anemone`, SHA-256 `8271b79e…`). Each has its own folder, whose
`MANIFEST.json` names the pack and gives every file's SHA-256:
- **1214 release54 golden**: the 54 cases of `tools/models/deepseek_v41_flash/golden/selections/release54.txt` (the
  1017 cases' prompts), generated at T=0 on the exact PP5 route by v0.0.13-beta's release executable, every position's
  full F32 logits (`tools/golden/make_golden_root.py`: a free pass, then the teacher-forced logits pass); full KL.
- **1214 golden 435**: the same for all 435 prompts of the 1017 golden dataset; full KL.
- **1214 long54** (v0.0.15): 54 prompts of 2,049 to 27,901 tokens (495,432 in all), every length odd, for prompt chunks
  above 512 rows, which no prompt of the other sets has (7 to 452 tokens). 14 prompts are just past 2,048 tokens, 14 just
  past 4,096, 12 near 9,000, 8 near 16,000 and 6 near 26,000: whole texts of heldout_dev_v1 one after another, no golden
  text and no text twice. At most 128 greedy tokens a prompt, 6,751 in all, full F32 logits from PP5 on the original
  weights (`--wide_rows=1024 --speculative=0 --capture_rows=1`; not the exact route, which takes one row a step). Its
  keys are `tools/models/deepseek_v41_flash/golden/selections/long54.txt`. Its KL is compared between two step plans of
  one map, not with the other sets' KL: its text is less certain (mean entropy 0.69 nats, golden 435's 0.18).
- **1214 long54even** (v0.0.15): long54's 54 prompts with one token more or less, 2,050 to 27,900 tokens, every length
  even, 26 of them above 6,381 tokens. At those lengths v0.0.14's compressor pooled the wrong partner for a prompt chunk's
  first row (fixed in v0.0.15), which no set of odd or short prompts can show. Its reference is made as long54's, by a
  v0.0.15-beta development executable of SHA-256 `4b9b22eabcec3dac58178d0e38c1fc93e7e73318e89f00ceee4d931fefe8c77f`; its
  keys are `tools/models/deepseek_v41_flash/golden/selections/long54even.txt`.
- **heldout_dev_v1**: the engine dev set's 1,385 windows, references from the 1214 pack on PP5 with the `topk64`
  store, so its KL is over the reference's top 64 and one tail bucket (a lower bound of the full KL).

How each row is scored (ΔNLL is the candidate's NLL minus the reference's; top-5: the reference top-1 among the
candidate's 5 highest logits; confident flips: among the positions whose reference top-1 probability is at least
0.90, those whose candidate top-1 is another token, as the flip count and its percent of the confident positions,
`confident_flips.flips` and `flip_percent`):
- **release54 and golden 435 rows:** an `anemone capture` with full logits (`--capture_store=logits`, the default),
  scored by `tools/golden/golden_capture_score.py` in full mode. KL mean and p99 come from
  `kl_golden_candidate_distribution`, NLL, perplexity and top-1 from the record, top-5
  from its `top5`, confident flips from its `confident_flips`.


Golden 435: 66,272 positions, 54,412 of them confident; the reference's own NLL is 0.08355 and its perplexity 1.0871.\*

\* outdated: measured with Anemone v0.0.14-beta and v0.0.15-beta in December 2026 (checkpoint 1214, individual capture dates not recorded).

| Route | KL mean | KL p95 | KL p99 | KL > 1 | NLL | ΔNLL | Perplexity | Top-1 | Top-5 | Confident flips (p ≥ 0.90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PP5 balanced (the default), v0.0.14-beta and v0.0.15-beta | 0.007871\* | 0.0370\* | 0.1481\* | 0.020 %\* | 0.09115\* | 0.00759\* | 1.0954\* | 98.236 %\* | 99.997 %\* | 7 (0.013 %)\* |

\* outdated: measured with Anemone v0.0.14-beta and v0.0.15-beta in December 2026 (checkpoint 1214, individual capture dates not recorded).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.14-beta and v0.0.15-beta in December 2026 (checkpoint 1214, individual capture dates not recorded).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** PP5 balanced, original weights, full logits, 435 cases.

</details>

PP5's row holds for both releases: on golden 54 and long54 every logit of v0.0.15-beta's is v0.0.14-beta's. The exact
route made the references, so it has no row: on v0.0.14-beta its capture of release54's 54 cases, which are among
golden 435's, equals the golden byte for byte.\*

\* outdated: measured with Anemone v0.0.14-beta and v0.0.15-beta in December 2026 (checkpoint 1214, individual capture dates not recorded).

## Checkpoint 1017

All 435 cases of the [golden dataset](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden) (66,409 positions in
15 sets) were captured on 18 Nov 2026 with `anemone capture` ([USAGE.md](../../../USAGE.md#101-teacher-forced-logits-anemone-capture))
on the v0.0.4-alpha release executable (source `6ecf1bb`, SHA-256 `15abb30da13582cd5a9b004014654b02b2da4d508001d049a932667f55458e49`)
and scored with the formulas of [tools/golden/golden_capture_score.py](../../../../tools/golden/golden_capture_score.py) (full mode).
Each GPU split ran its default route: `--placement=pp5`, `--placement=tp4_pro` or `--placement=tp4_exl3` with the balanced
axes, one session, the default 1,048,576-token context.

## Method
- **Teacher forced.** Each case is one forced continuation: its prompt, then the golden tokens committed in place of the
  draws. At every step the full F32 head rows the sampler read (129,280 logits a position) are kept and checked: every
  logit finite, the draw the lowest-ID argmax, the draw's logit bits the witness's, and the committed history the prompt
  and the golden tokens.
- **Step shape.** R = 6 (verify steps of six rows, the shape most decode steps take) is each split's number; R = 1 (one row
  a step) is measured beside it. On TP4_EXL3 the two shapes take different head kernels (the MMA form for 2-8 rows, the
  dense stream for one), so their bits differ from position 1 on.
- **Metrics.** NLL is the golden token's negative log-probability under the candidate head (nats, F64 log-softmax of the
  full head), perplexity its exponential; top-1 is agreement with the golden head's argmax; a position is *certain* when
  the golden head's top-1 margin is above 1 logit; KL is KL(golden || candidate); RMS and max are over every logit's
  difference. Every position weighs the same (token weight), the 10 alias cases (requests that repeat another case's)
  included.
- **The golden scored by itself:** NLL 0.074156, perplexity 1.076975, 61,643 certain and
  4,766 uncertain positions. The judge recomputed these from the golden rows in the window and matched the
  dataset's index to a relative of 0 (to the last bit).\*

\* outdated: measured with Anemone v0.0.4-alpha on 18 November 2026 (checkpoint 1017).

## Results (R = 6)
| Split | Weights | Cases | Positions | NLL | PPL | ΔNLL | Top-1 | Certain | Uncertain | KL mean | RMS Δlogit | Max \|Δlogit\| |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PP5 | original | 435\* | 66,409\* | 0.086738\* | 1.090611\* | +0.012582\* | 65,085 / 66,409 (98.01 %)\* | 61,443 / 61,643 (99.68 %)\* | 3,642 / 4,766 (76.42 %)\* | 0.01297\* | 0.4486\* | 77.91\* |
| TP4_PRO | original | 435\* | 66,409\* | 0.086738\* | 1.090611\* | +0.012582\* | 65,085 / 66,409 (98.01 %)\* | 61,443 / 61,643 (99.68 %)\* | 3,642 / 4,766 (76.42 %)\* | 0.01297\* | 0.4486\* | 77.91\* |
| TP4_EXL3 | 2.9 bpw map\* | 435\* | 66,409\* | 0.117827\* | 1.125049\* | +0.043671\* | 63,887 / 66,409 (96.20 %)\* | 60,753 / 61,643 (98.56 %)\* | 3,134 / 4,766 (65.76 %)\* | 0.04045\* | 0.7234\* | 73.59\* |
| TP4_EXL3 | 2.68 bpw map (opt-in, recorded only)\* | 435\* | 66,409\* | 0.118366\* | 1.125656\* | +0.044210\* | 63,860 / 66,409 (96.16 %)\* | 60,689 / 61,643 (98.45 %)\* | 3,171 / 4,766 (66.53 %)\* | 0.04568\* | 0.7488\* | 105.85\* |

\* outdated: measured with Anemone v0.0.4-alpha on 18 November 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded), with 1 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, power limit not recorded) on five-card starts.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.4-alpha on 18 November 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** `anemone capture`, full command not recorded.
- **Profile and options** balanced axes on `--placement=pp5`, `--placement=tp4_pro` or `--placement=tp4_exl3`. One session, 1,048,576 tokens, `--exl3_unrated_map=1` on the 2.68 bpw map, T=0, R = 6.

</details>

## R = 1 beside R = 6
| Split | Weights | Cases | Positions | NLL | PPL | ΔNLL | Top-1 | Certain | Uncertain | KL mean | RMS Δlogit | Max \|Δlogit\| |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PP5 | original | 435\* | 66,409\* | 0.086738\* | 1.090611\* | +0.012582\* | 65,085 / 66,409 (98.01 %)\* | 61,443 / 61,643 (99.68 %)\* | 3,642 / 4,766 (76.42 %)\* | 0.01297\* | 0.4486\* | 77.91\* |
| TP4_PRO | original | 435\* | 66,409\* | 0.086738\* | 1.090611\* | +0.012582\* | 65,085 / 66,409 (98.01 %)\* | 61,443 / 61,643 (99.68 %)\* | 3,642 / 4,766 (76.42 %)\* | 0.01297\* | 0.4486\* | 77.91\* |
| TP4_EXL3 | 2.9 bpw map\* | 435\* | 66,409\* | 0.117827\* | 1.125049\* | +0.043671\* | 63,887 / 66,409 (96.20 %)\* | 60,753 / 61,643 (98.56 %)\* | 3,134 / 4,766 (65.76 %)\* | 0.04045\* | 0.7234\* | 73.59\* |
| TP4_EXL3 | 2.68 bpw map (opt-in, recorded only)\* | 435\* | 66,409\* | 0.118366\* | 1.125656\* | +0.044210\* | 63,860 / 66,409 (96.16 %)\* | 60,689 / 61,643 (98.45 %)\* | 3,171 / 4,766 (66.53 %)\* | 0.04568\* | 0.7488\* | 105.85\* |

\* outdated: measured with Anemone v0.0.4-alpha on 18 November 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded), with 1 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, power limit not recorded) on five-card starts.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.4-alpha on 18 November 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** `anemone capture`, full command not recorded.
- **Profile and options** balanced axes on `--placement=pp5`, `--placement=tp4_pro` or `--placement=tp4_exl3`. One session, 1,048,576 tokens, `--exl3_unrated_map=1` on the 2.68 bpw map, T=0, R = 1.

</details>

- PP5, original: R = 1 gives R = 6's bytes on 435 of 435 cases; 66,409 of 66,409 rows have the same bits and the argmax is equal on 66,409.
- TP4_PRO, original: R = 1 gives R = 6's bytes on 435 of 435 cases; 66,409 of 66,409 rows have the same bits and the argmax is equal on 66,409.
- TP4_EXL3, 2.9 bpw map: R = 1 gives R = 6's bytes on 4 of 435 cases; 618 of 66,409 rows have the same bits and the argmax is equal on 66,409.
- TP4_EXL3, 2.68 bpw map: R = 1 gives R = 6's bytes on 4 of 435 cases; 618 of 66,409 rows have the same bits and the argmax is equal on 66,409.\*

\* outdated: measured with Anemone v0.0.4-alpha on 18 November 2026 (checkpoint 1017).

## Per set (R = 6)
| Set | Cases | Positions | Golden NLL | PP5 NLL / top-1 | TP4_PRO NLL / top-1 | TP4_EXL3 2.9 NLL / top-1 | TP4_EXL3 2.68 NLL / top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| calibration | 1\* | 1\* | 2.89e-08\* | 2.83e-08 / 100.00 %\* | 2.83e-08 / 100.00 %\* | 4.51e-08 / 100.00 %\* | 6.89e-08 / 100.00 %\* |
| curtis_teacher | 12\* | 138\* | 0.021593\* | 0.034201 / 98.55 %\* | 0.034201 / 98.55 %\* | 0.060805 / 97.10 %\* | 0.047360 / 100.00 %\* |
| donor_coherence | 3\* | 63\* | 0.081102\* | 0.084760 / 100.00 %\* | 0.084760 / 100.00 %\* | 0.143752 / 93.65 %\* | 0.155418 / 95.24 %\* |
| donor_decode | 3\* | 895\* | 0.083007\* | 0.086304 / 98.10 %\* | 0.086304 / 98.10 %\* | 0.094334 / 97.65 %\* | 0.092418 / 98.10 %\* |
| donor_health | 1\* | 8\* | 0.002790\* | 0.002702 / 100.00 %\* | 0.002702 / 100.00 %\* | 0.005608 / 100.00 %\* | 0.001351 / 100.00 %\* |
| donor_warmup | 3\* | 96\* | 0.029327\* | 0.031362 / 98.96 %\* | 0.031362 / 98.96 %\* | 0.037540 / 98.96 %\* | 0.032432 / 98.96 %\* |
| miaai | 3\* | 1,200\* | 0.064760\* | 0.067319 / 98.50 %\* | 0.067319 / 98.50 %\* | 0.074477 / 98.17 %\* | 0.071868 / 98.50 %\* |
| miaai_warmup | 3\* | 96\* | 0.041120\* | 0.044395 / 98.96 %\* | 0.044395 / 98.96 %\* | 0.042819 / 100.00 %\* | 0.045659 / 98.96 %\* |
| mixed16 | 2\* | 245\* | 0.048679\* | 0.053514 / 97.55 %\* | 0.053514 / 97.55 %\* | 0.101653 / 95.10 %\* | 0.071915 / 97.96 %\* |
| mixed_calibration | 1\* | 1\* | 7.99e-07\* | 1.03e-06 / 100.00 %\* | 1.03e-06 / 100.00 %\* | 1.18e-06 / 100.00 %\* | 1.40e-06 / 100.00 %\* |
| q_harness | 1\* | 1\* | 0.559203\* | 2.498597 / 0.00 %\* | 2.498597 / 0.00 %\* | 0.748308 / 100.00 %\* | 1.111333 / 0.00 %\* |
| r_reference | 3\* | 408\* | 0.143146\* | 0.211821 / 95.34 %\* | 0.211821 / 95.34 %\* | 0.207381 / 92.89 %\* | 0.356579 / 89.46 %\* |
| spark | 198\* | 31,877\* | 0.072137\* | 0.084184 / 98.16 %\* | 0.084184 / 98.16 %\* | 0.115199 / 96.24 %\* | 0.117300 / 96.19 %\* |
| spark_greedy_proposals | 198\* | 31,188\* | 0.076175\* | 0.089196 / 97.85 %\* | 0.089196 / 97.85 %\* | 0.122557 / 96.09 %\* | 0.119845 / 96.03 %\* |
| spark_warmup | 3\* | 192\* | 0.060447\* | 0.090320 / 97.40 %\* | 0.090320 / 97.40 %\* | 0.109361 / 95.31 %\* | 0.138741 / 96.35 %\* |

\* outdated: measured with Anemone v0.0.4-alpha on 18 November 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded), with 1 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, power limit not recorded) on five-card starts.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.4-alpha on 18 November 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** `anemone capture`, full command not recorded.
- **Profile and options** balanced axes on `--placement=pp5`, `--placement=tp4_pro` or `--placement=tp4_exl3`. One session, 1,048,576 tokens, `--exl3_unrated_map=1` on the 2.68 bpw map, T=0, R = 6.

</details>

## Reproducibility
- **The exact route:** PP5's exact route (`--exactness=exact`: context 512, one row a step, no speculation) reproduces the golden's own heads byte for byte on 435 of 435 cases (66,409 positions), its draws the golden tokens.
- **Across builds:** on TP4_EXL3 (both maps, both shapes) the 54 cases' heads equal, byte for byte, the 17 November 2026 capture of the same cases by source `62b4757`: 216 of 216 case files.
- **Within a run:** each of the 10 alias cases' heads equals its canonical case's byte for byte on 8 of the 8 captures (four splits and maps, two shapes).
- **The free run** (the production `generate` path, T = 0, on TP4_EXL3 2.9 at R = 6): 334 of 435 cases diverge from the golden continuation (the first divergence of each is recorded) and 101 reproduce it in full; where its tokens are still the golden's, its drawn logits equal the teacher-forced R = 6 rows on 24,180 of 24,309 positions.\*

\* outdated: measured with Anemone v0.0.4-alpha on 18 November 2026 (checkpoint 1017).

## The 54-case subset
The same 54 cases (7,878 positions) as the 6 November 2026 measurement below. That one used another harness (a cold
complete golden prefix and one native draw a position, context 16,384, source `69d4d96`); the 17 November rows are the
same capture tool on source `62b4757`.

| Capture | NLL | Top-1 | KL mean | RMS Δlogit | Max \|Δlogit\| |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP4 EXL3 balanced, 6 Nov 2026 (`69d4d96`) | 0.114618\* | 7,627 / 7,878 (96.81 %)\* | 0.03292\* | 0.7091\* | 60.43\* |
| Original PP5 balanced, 6 Nov 2026 (`69d4d96`) | 0.091271\* | 7,737 / 7,878 (98.21 %)\* | 0.01035\* | 0.4415\* | 59.28\* |
| TP4_EXL3 2.9 bpw, R = 6, 17 Nov 2026 (`62b4757`) | 0.115053\* | 7,625 / 7,878 (96.79 %)\* | 0.03298\* | 0.7065\* | 59.07\* |
| TP4_EXL3 2.68 bpw, R = 6, 17 Nov 2026 (`62b4757`) | 0.116775\* | 7,615 / 7,878 (96.66 %)\* | 0.03893\* | 0.7285\* | 81.71\* |
| PP5 original, R = 6, 18 Nov 2026 (`6ecf1bb`) | 0.091271\* | 7,737 / 7,878 (98.21 %)\* | 0.01035\* | 0.4415\* | 59.28\* |
| TP4_PRO original, R = 6, 18 Nov 2026 (`6ecf1bb`) | 0.091271\* | 7,737 / 7,878 (98.21 %)\* | 0.01035\* | 0.4415\* | 59.28\* |
| TP4_EXL3 2.9 bpw map, R = 6, 18 Nov 2026 (`6ecf1bb`) | 0.115053\* | 7,625 / 7,878 (96.79 %)\* | 0.03298\* | 0.7065\* | 59.07\* |
| TP4_EXL3 2.68 bpw map, R = 6, 18 Nov 2026 (`6ecf1bb`) | 0.116775\* | 7,615 / 7,878 (96.66 %)\* | 0.03893\* | 0.7285\* | 81.71\* |

\* outdated: measured with Anemone `69d4d96` on 6 November, `62b4757` on 17 November and v0.0.4-alpha on 18 November 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 180 W, plus 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W on original PP5 and TP4_PRO on 6 November. Individual limits on 17–18 November were not recorded.
- **Host** AMD EPYC 9J14. **Program** Anemone `69d4d96` on 6 November, `62b4757` on 17 November and v0.0.4-alpha on 18 November 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** 6 November, cold THIN generate, BF16/DSpark EXL3 and original balanced at 16,384 tokens, exact PP5 serial M1 at 512, one native T=0 draw per prefix. Later rows, balanced axes on `--placement=pp5`, `--placement=tp4_pro` or `--placement=tp4_exl3`. One session, 1,048,576 tokens, `--exl3_unrated_map=1` on the 2.68 bpw map, T=0, R = 6.

</details>

The golden scored by itself on the 54: NLL 0.080001, 7,277 certain and 601 uncertain.\*

\* outdated: measured with Anemone `69d4d96` on 6 November, `62b4757` on 17 November and v0.0.4-alpha on 18 November 2026 (checkpoint 1017).

## Scope
One session, cold prompts, T = 0, teacher-forced heads. Not BATCH heads, not free-running task quality, not a speed
measurement. The 2.68 bpw map is opt-in (`--exl3_unrated_map=1`) and these numbers are recorded only: it carries no
quality claim.

## Historical: the 54-case subset, 6 November 2026
### Golden metrics, 6 November 2026, a development build of 6 Nov 2026

Release selection: **54 / 435 cases, 7878 / 66,409 logical positions, all 15 sets**. Select ceil(10% × set size), minimum one, using the lowest SHA256 of `matrix_6nov_v1/release_v1/` + case key. The fixed selection was saved before its new GPU jobs. Both balanced formats use exactly the same cases and all positions within each selected case. 381 unselected case pairs are the post-release queue; supplemental EXL3 captures from the intact first lease are retained outside the paired headline denominator.

Frozen scorer `golden_score`, SHA256005b91ccb651a6a4549aa7e977c0f52c36005390c265f34dc1edfa07f7cc8f4f; corpus epoch 4530cc637186edbe266947d7ce9960b0791c28b23be8d7efd067b001e8b0146c. Full 129,280-vocabulary little-endian F32 heads, F64 max-shifted log probabilities. NLL and KL(reference || candidate) are nats at probability temperature 1; PPL=exp(token-weighted mean NLL). Raw logit errors include common row offsets. Generation is greedy T0. Certain means golden top1–top2 margin strictly greater than 1 logit. Global RMS pools every logit/position. Logical case positions, including declared aliases, are weighted equally; this is greedy golden-continuation NLL, not an external held-out perplexity benchmark.

Balanced candidates use R’s qualified resident-model replay front end: each row independently prefills the complete golden prefix, then takes one native draw. Every observed token, position, sequence and rank is checked; complete heads must be finite and the native selected ID/F32 bits must equal the lowest-ID full-head argmax. The capture front end and observer are pinned against the frozen development build of 6 Nov 2026. Balanced captures reserve context 16,384 (the admitted TP4 minimum); the exact source reserves 512. All scored prefixes are within 512. These are solo generate/THIN conditional metrics; multi-session BATCH distributions are not covered. This measures conditional-head quality, not a continuous-cache or autonomous free-running trajectory. First divergence below is the first zero-based conditional head disagreement; complete per-case indices are in the JSON receipts.

“Balanced” retains the qualified 5 Nov BF16/DSpark EXL3 or native-original launch base with tuning and pipeline defaults omitted. The literal four-axis all-balanced tuple refuses in a development build of 6 Nov 2026 for both formats; its complete refusal text is archived. No fast/lossy axis tuple was admitted in that build. No held profile is substituted. †On original profiles the PRO runs native arithmetic; outputs depend on assigned layers. Exact is the admitted PP THIN serial M1 C1/512 reference.

**Prompt-chunk guard:** `--prefill_prompt_chunks=1` is serve-only and has **no independent full-logit golden score from this generate-based harness**. The measured balanced baseline above and the separately measured mixed-client identity are different evidence. No guard score or quality equivalence is inferred.

| Profile | Set | Cases | Positions | NLL nats | PPL | Top1 | Max &#124;Δlogit&#124; | RMS Δlogit | KL mean | KL p95 | KL max | Certain agreement | Uncertain agreement | Cases with first divergence | Earliest conditional index |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP4 EXL3 balanced | OVERALL | 54\* | 7878\* | 0.11461817851639454\* | 1.1214451639588234\* | 7627/7878 (96.81391216044682%)\* | 60.429954528808594\* | 0.7090969785404917\* | 0.03291790405086929\* | 0.14159738620395465\* | 3.034369790019401\* | 7202/7277 (98.96935550364161%)\* | 425/601 (70.71547420965058%)\* | 39\* | 0\* |
| TP4 EXL3 balanced | calibration | 1\* | 1\* | 4.5056952042389574e-08\* | 1.000000045056953\* | 1/1 (100.0%)\* | 5.027801990509033\* | 1.028551447841605\* | 7.623019135234047e-09\* | 7.623019135234047e-09\* | 7.623019135234047e-09\* | 1/1 (100.0%)\* | n=0\* | 0\* | none |
| TP4 EXL3 balanced | curtis_teacher | 2\* | 26\* | 0.07888175094339883\* | 1.0820763599960266\* | 25/26 (96.15384615384616%)\* | 6.513946056365967\* | 0.7206778973074532\* | 0.034870544737599735\* | 0.010570204094726709\* | 0.8894058995330687\* | 25/26 (96.15384615384616%)\* | n=0\* | 1\* | 2\* |
| TP4 EXL3 balanced | donor_coherence | 1\* | 27\* | 0.23673138490531181\* | 1.2671007096808438\* | 24/27 (88.88888888888889%)\* | 7.501242160797119\* | 0.9200072291027306\* | 0.1756832152226359\* | 0.7977089405113665\* | 1.005194545532284\* | 22/23 (95.65217391304348%)\* | 2/4 (50.0%)\* | 1\* | 3\* |
| TP4 EXL3 balanced | donor_decode | 1\* | 400\* | 0.20011455699358924\* | 1.2215426864028327\* | 384/400 (96.0%)\* | 7.548598766326904\* | 0.49098443861408325\* | 0.02484134965280895\* | 0.11982971679262738\* | 0.590472067287142\* | 332/332 (100.0%)\* | 52/68 (76.47058823529412%)\* | 1\* | 77\* |
| TP4 EXL3 balanced | donor_health | 1\* | 8\* | 0.005608088871029739\* | 1.0056238436390332\* | 8/8 (100.0%)\* | 3.9401508569717407\* | 0.5587185189750142\* | 0.001047705532274593\* | 0.00410697702511138\* | 0.005463263242709772\* | 8/8 (100.0%)\* | n=0\* | 0\* | none |
| TP4 EXL3 balanced | donor_warmup | 1\* | 32\* | 0.03271716847774563\* | 1.0332582599038185\* | 32/32 (100.0%)\* | 4.303142309188843\* | 0.5672692835274208\* | 0.006329154964012717\* | 0.022404524292040193\* | 0.12537670220045022\* | 31/31 (100.0%)\* | 1/1 (100.0%)\* | 0\* | none |
| TP4 EXL3 balanced | miaai | 1\* | 400\* | 0.020299390313819717\* | 1.0205068241533182\* | 398/400 (99.5%)\* | 20.661359786987305\* | 0.724960097799931\* | 0.004528231565379571\* | 0.004139789668834447\* | 0.4235541929026917\* | 394/394 (100.0%)\* | 4/6 (66.66666666666667%)\* | 1\* | 90\* |
| TP4 EXL3 balanced | miaai_warmup | 1\* | 32\* | 3.546008778167002e-07\* | 1.0000003546009406\* | 32/32 (100.0%)\* | 5.167304992675781\* | 0.6205913485598237\* | 2.569256727659359e-07\* | 2.069726264774902e-07\* | 7.554412224777048e-06\* | 32/32 (100.0%)\* | n=0\* | 0\* | none |
| TP4 EXL3 balanced | mixed16\* | 1\* | 165\* | 0.024618654693680665\* | 1.0249241959590802\* | 164/165 (99.39393939393939%)\* | 11.295315265655518\* | 0.8184323072098049\* | 0.011332767644274842\* | 0.0397491960330468\* | 0.6168325439318044\* | 163/163 (100.0%)\* | 1/2 (50.0%)\* | 1\* | 0\* |
| TP4 EXL3 balanced | mixed_calibration | 1\* | 1\* | 1.1817903757973496e-06\* | 1.0000011817910741\* | 1/1 (100.0%)\* | 4.916481465101242\* | 0.9616860604496027\* | 3.509591092545504e-07\* | 3.509591092545504e-07\* | 3.509591092545504e-07\* | 1/1 (100.0%)\* | n=0\* | 0\* | none |
| TP4 EXL3 balanced | q_harness | 1\* | 1\* | 0.7483075455674258\* | 2.11342012081058\* | 1/1 (100.0%)\* | 7.534449577331543\* | 1.4640995358456035\* | 0.059695590857471656\* | 0.059695590857471656\* | 0.059695590857471656\* | n=0\* | 1/1 (100.0%)\* | 0\* | none |
| TP4 EXL3 balanced | r_reference | 1\* | 16\* | 0.03651809569358126\* | 1.0371930725759602\* | 16/16 (100.0%)\* | 6.330798149108887\* | 0.7900446230953895\* | 0.02056857332125686\* | 0.10210028847692319\* | 0.1624112514605268\* | 15/15 (100.0%)\* | 1/1 (100.0%)\* | 0\* | none |
| TP4 EXL3 balanced | spark | 20\* | 3351\* | 0.11158424100267386\* | 1.1180479255167857\* | 3250/3351 (96.9859743360191%)\* | 60.429954528808594\* | 0.7187239447076962\* | 0.02881884672368427\* | 0.12121138022813598\* | 3.034369790019401\* | 3076/3101 (99.19380844888745%)\* | 174/250 (69.6%)\* | 16\* | 1\* |
| TP4 EXL3 balanced | spark_greedy_proposals | 20\* | 3354\* | 0.12345100178996517\* | 1.1313945668752965\* | 3233/3354 (96.39236732259988%)\* | 50.12538528442383\* | 0.7071870313468344\* | 0.04009837268050754\* | 0.19509025744325792\* | 2.750185283961225\* | 3048/3091 (98.60886444516338%)\* | 185/263 (70.34220532319392%)\* | 17\* | 1\* |
| TP4 EXL3 balanced | spark_warmup | 1\* | 64\* | 0.18584070517600035\* | 1.2042304174258418\* | 58/64 (90.625%)\* | 6.895256042480469\* | 0.9686730165524193\* | 0.13121585470597946\* | 0.7175945422392948\* | 1.5664007933266522\* | 54/59 (91.52542372881356%)\* | 4/5 (80.0%)\* | 1\* | 1\* |
| Original balanced† | OVERALL | 54\* | 7878\* | 0.09127083981494669\* | 1.095565687888087\* | 7737/7878 (98.21020563594821%)\* | 59.28239631652832\* | 0.44146871822991723\* | 0.010350991411186521\* | 0.039149578253079784\* | 3.115546992486973\* | 7263/7277 (99.80761302734643%)\* | 474/601 (78.86855241264558%)\* | 35\* | 0\* |
| Original balanced† | calibration | 1\* | 1\* | 2.8322539467869266e-08\* | 1.0000000283225399\* | 1/1 (100.0%)\* | 2.372323513031006\* | 0.4903835076696238\* | 2.0618152464506387e-09\* | 2.0618152464506387e-09\* | 2.0618152464506387e-09\* | 1/1 (100.0%)\* | n=0\* | 0\* | none |
| Original balanced† | curtis_teacher | 2\* | 26\* | 0.01354057223013794\* | 1.0136326609535395\* | 26/26 (100.0%)\* | 3.72194766998291\* | 0.46350524798392384\* | 0.0006937264357656478\* | 0.004248747289371866\* | 0.004620420780014301\* | 26/26 (100.0%)\* | n=0\* | 0\* | none |
| Original balanced† | donor_coherence | 1\* | 27\* | 0.12883951734209426\* | 1.1375075592803732\* | 27/27 (100.0%)\* | 4.072870254516602\* | 0.46820749389511235\* | 0.01948554336869497\* | 0.0540931887375403\* | 0.22869708033740077\* | 23/23 (100.0%)\* | 4/4 (100.0%)\* | 0\* | none |
| Original balanced† | donor_decode | 1\* | 400\* | 0.18527220382319548\* | 1.2035460053674703\* | 384/400 (96.0%)\* | 7.871542930603027\* | 0.325392077399269\* | 0.007531668222201987\* | 0.035641728847888\* | 0.13481030727366133\* | 332/332 (100.0%)\* | 52/68 (76.47058823529412%)\* | 1\* | 9\* |
| Original balanced† | donor_health | 1\* | 8\* | 0.002702100270073071\* | 1.0027057542333917\* | 8/8 (100.0%)\* | 2.6975460052490234\* | 0.34114144486132164\* | 0.00029321531357500466\* | 0.001311491299922661\* | 0.0018899403345986991\* | 8/8 (100.0%)\* | n=0\* | 0\* | none |
| Original balanced† | donor_warmup | 1\* | 32\* | 0.05707048586209247\* | 1.0587304332928538\* | 31/32 (96.875%)\* | 3.0395126342773438\* | 0.3678435972839547\* | 0.0035676886416310025\* | 0.01825534225775256\* | 0.06106429652946865\* | 31/31 (100.0%)\* | 0/1 (0.0%)\* | 1\* | 9\* |
| Original balanced† | miaai | 1\* | 400\* | 0.016685349497530567\* | 1.0168253273844112\* | 398/400 (99.5%)\* | 13.7462797164917\* | 0.5241550645275672\* | 0.0007538136230608645\* | 0.0006304247182421291\* | 0.09862525877262722\* | 394/394 (100.0%)\* | 4/6 (66.66666666666667%)\* | 1\* | 90\* |
| Original balanced† | miaai_warmup | 1\* | 32\* | 5.5270810046039885e-08\* | 1.0000000552708115\* | 32/32 (100.0%)\* | 3.9780007004737854\* | 0.4439198045703311\* | 1.0380617284731481e-08\* | 3.061780369780046e-08\* | 2.1771432448750928e-07\* | 32/32 (100.0%)\* | n=0\* | 0\* | none |
| Original balanced† | mixed16\* | 1\* | 165\* | 0.015830383241872904\* | 1.015956347568742\* | 163/165 (98.78787878787878%)\* | 5.68071985244751\* | 0.4702217572514428\* | 0.0018431966155138628\* | 0.008642806713950409\* | 0.05811032081134434\* | 163/163 (100.0%)\* | 0/2 (0.0%)\* | 1\* | 0\* |
| Original balanced† | mixed_calibration | 1\* | 1\* | 1.0284476040257497e-06\* | 1.0000010284481329\* | 1/1 (100.0%)\* | 2.099597930908203\* | 0.46088601819456654\* | 8.755819314264073e-08\* | 8.755819314264073e-08\* | 8.755819314264073e-08\* | 1/1 (100.0%)\* | n=0\* | 0\* | none |
| Original balanced† | q_harness | 1\* | 1\* | 2.498596984719599\* | 12.165413720244192\* | 0/1 (0.0%)\* | 4.058980464935303\* | 0.8696941546683566\* | 0.8586091947992732\* | 0.8586091947992732\* | 0.8586091947992732\* | n=0\* | 0/1 (0.0%)\* | 1\* | 0\* |
| Original balanced† | r_reference | 1\* | 16\* | 0.036522600758316884\* | 1.0371977452084207\* | 16/16 (100.0%)\* | 3.2435388565063477\* | 0.47433367049945063\* | 0.009122921495028314\* | 0.051577695843995866\* | 0.1007669862487477\* | 15/15 (100.0%)\* | 1/1 (100.0%)\* | 0\* | none |
| Original balanced† | spark | 20\* | 3351\* | 0.08968475229404009\* | 1.0938294021367698\* | 3300/3351 (98.47806624888094%)\* | 25.49782371520996\* | 0.43377383497014754\* | 0.00906675054243261\* | 0.03074646721496145\* | 3.115546992486973\* | 3098/3101 (99.9032570138665%)\* | 202/250 (80.8%)\* | 14\* | 8\* |
| Original balanced† | spark_greedy_proposals | 20\* | 3354\* | 0.09364682560573394\* | 1.0981718312491404\* | 3290/3354 (98.09183064997019%)\* | 59.28239631652832\* | 0.44750728361682945\* | 0.012791062334433745\* | 0.05724135095805972\* | 1.4819703621630378\* | 3082/3091 (99.70883209317373%)\* | 208/263 (79.08745247148289%)\* | 15\* | 5\* |
| Original balanced† | spark_warmup | 1\* | 64\* | 0.1914066853395968\* | 1.2109518283089478\* | 60/64 (93.75%)\* | 5.738931655883789\* | 0.5087389636323338\* | 0.04652580222554803\* | 0.24979259423874042\* | 1.1267557122054725\* | 57/59 (96.61016949152543%)\* | 3/5 (60.0%)\* | 1\* | 16\* |
| Original exact† | OVERALL | 54\* | 7878\* | 0.0800008375773364\* | 1.0832879750120352\* | 7878/7878 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 7277/7277 (100.0%)\* | 601/601 (100.0%)\* | 0\* | none |
| Original exact† | calibration | 1\* | 1\* | 2.889500619216982e-08\* | 1.0000000288950066\* | 1/1 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 1/1 (100.0%)\* | n=0\* | 0\* | none |
| Original exact† | curtis_teacher | 2\* | 26\* | 0.017145480708768066\* | 1.0172933081119304\* | 26/26 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 26/26 (100.0%)\* | n=0\* | 0\* | none |
| Original exact† | donor_coherence | 1\* | 27\* | 0.12985019784518265\* | 1.1386577971562395\* | 27/27 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 23/23 (100.0%)\* | 4/4 (100.0%)\* | 0\* | none |
| Original exact† | donor_decode | 1\* | 400\* | 0.17912383086864106\* | 1.1961688576258664\* | 400/400 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 332/332 (100.0%)\* | 68/68 (100.0%)\* | 0\* | none |
| Original exact† | donor_health | 1\* | 8\* | 0.0027902745388500893\* | 1.0027941709780535\* | 8/8 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 8/8 (100.0%)\* | n=0\* | 0\* | none |
| Original exact† | donor_warmup | 1\* | 32\* | 0.04755269599127863\* | 1.0487014620283552\* | 32/32 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 31/31 (100.0%)\* | 1/1 (100.0%)\* | 0\* | none |
| Original exact† | miaai | 1\* | 400\* | 0.015154879941824214\* | 1.015270297443903\* | 400/400 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 394/394 (100.0%)\* | 6/6 (100.0%)\* | 0\* | none |
| Original exact† | miaai_warmup | 1\* | 32\* | 3.633166298867831e-08\* | 1.0000000363316637\* | 32/32 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 32/32 (100.0%)\* | n=0\* | 0\* | none |
| Original exact† | mixed16\* | 1\* | 165\* | 0.014617770778986195\* | 1.0147251328839348\* | 165/165 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 163/163 (100.0%)\* | 2/2 (100.0%)\* | 0\* | none |
| Original exact† | mixed_calibration | 1\* | 1\* | 7.994888603787769e-07\* | 1.00000079948918\* | 1/1 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 1/1 (100.0%)\* | n=0\* | 0\* | none |
| Original exact† | q_harness | 1\* | 1\* | 0.5592030423872207\* | 1.7492778443341668\* | 1/1 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | n=0\* | 1/1 (100.0%)\* | 0\* | none |
| Original exact† | r_reference | 1\* | 16\* | 0.044640147167022054\* | 1.0456515115390297\* | 16/16 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 15/15 (100.0%)\* | 1/1 (100.0%)\* | 0\* | none |
| Original exact† | spark | 20\* | 3351\* | 0.07797972255409016\* | 1.0811007364861138\* | 3351/3351 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 3101/3101 (100.0%)\* | 250/250 (100.0%)\* | 0\* | none |
| Original exact† | spark_greedy_proposals | 20\* | 3354\* | 0.08217862798891533\* | 1.085649719936286\* | 3354/3354 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 3091/3091 (100.0%)\* | 263/263 (100.0%)\* | 0\* | none |
| Original exact† | spark_warmup | 1\* | 64\* | 0.10026280752535738\* | 1.1054614034789272\* | 64/64 (100.0%)\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 0.0\* | 59/59 (100.0%)\* | 5/5 (100.0%)\* | 0\* | none |

\* outdated: measured with Anemone `69d4d96` on 6 November 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 180 W, plus 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W on original PP5 and TP4_PRO.
- **Host** AMD EPYC 9J14. **Program** Anemone `69d4d96` on 6 November 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** cold THIN generate, BF16/DSpark EXL3 and original balanced at 16,384 tokens, exact PP5 serial M1 at 512, one native T=0 draw per prefix.

</details>

The exact reference’s full 435-case / 66,409-position self-score: NLL 0.07415614837229319, PPL 1.0769749602543766, top1 66409/66409, Δmax/RMS 0/0 and KL mean/p95/max 0/0/0. This is reference self-comparison. Its instrumented capture wall time is not a speed result; exact speed comes only from stage3 uninstrumented real-server runs.\*

\* outdated: measured with Anemone `69d4d96` on 6 November 2026 (checkpoint 1017).

| Set | Available cases | Selected cases | Selected positions |
| --- | --- | --- | --- |
| calibration | 1 | 1 | 1 |
| curtis_teacher | 12 | 2 | 26 |
| donor_coherence | 3 | 1 | 27 |
| donor_decode | 3 | 1 | 400 |
| donor_health | 1 | 1 | 8 |
| donor_warmup | 3 | 1 | 32 |
| miaai | 3 | 1 | 400 |
| miaai_warmup | 3 | 1 | 32 |
| mixed16 | 2 | 1 | 165 |
| mixed_calibration | 1 | 1 | 1 |
| q_harness | 1 | 1 | 1 |
| r_reference | 3 | 1 | 16 |
| spark | 198 | 20 | 3351 |
| spark_greedy_proposals | 198 | 20 | 3354 |
| spark_warmup | 3 | 1 | 64 |

First conditional divergence, zero-based generated position (`none` means no disagreement on the scored prefixes):

| Case | EXL3 balanced | Original balanced | Exact reference |
| --- | --- | --- | --- |
| calibration/reply_ok | none | none | none |
| curtis_teacher/latest_owner_after_transfer-short-wrong | none | none | none |
| curtis_teacher/read_only_scope-short-gold | 2\* | none | none |
| donor_coherence/sky_blue | 3\* | none | none |
| donor_decode/prose | 77\* | 9\* | none |
| donor_health/prose_after | none | none | none |
| donor_warmup/prose | none | 9\* | none |
| miaai/code | 90\* | 90\* | none |
| miaai_warmup/structured | none | none | none |
| mixed16/translate_notice | 0\* | 0\* | none |
| mixed_calibration/tagged_reply_ok | none | none | none |
| q_harness/reply_ready | none | 0\* | none |
| r_reference/review_chat | none | none | none |
| spark/p2_math_c2_s1 | 12\* | 93\* | none |
| spark/p2_prose_c8_s4 | 19\* | 25\* | none |
| spark/p2_reasoning_c8_s4 | 134\* | 10\* | none |
| spark/p2_math_c8_s1 | 12\* | 194\* | none |
| spark/p1_narrative_c8_s1 | 1\* | 8\* | none |
| spark/p2_ceiling_count_c8_s6 | none | none | none |
| spark/p2_json_c8_s3 | 7\* | 47\* | none |
| spark/p1_reasoning_c8_s5 | 10\* | 115\* | none |
| spark/p1_coding_c8_s0 | 113\* | none | none |
| spark/p2_json_c8_s2 | 7\* | 12\* | none |
| spark/p1_coding_c8_s7 | 113\* | none | none |
| spark/p2_coding_c8_s2 | 113\* | 192\* | none |
| spark/p2_narrative_c8_s6 | 1\* | 12\* | none |
| spark/p1_math_c2_s1 | 12\* | 118\* | none |
| spark/p1_reasoning_c2_s0 | 115\* | 10\* | none |
| spark/p1_json_c8_s0 | 7\* | 12\* | none |
| spark/p2_reasoning_c8_s5 | 5\* | 72\* | none |
| spark/p2_format_c8_s7 | none | none | none |
| spark/p2_ceiling_count_c2_s0 | none | none | none |
| spark/p1_format_c1_s0 | none | none | none |
| spark_greedy_proposals/p1g_coding_c2_s1 | 113\* | none | none |
| spark_greedy_proposals/p2g_json_c8_s7 | 7\* | 59\* | none |
| spark_greedy_proposals/p2g_ceiling_count_c8_s2 | none | none | none |
| spark_greedy_proposals/p2g_coding_c1_s0 | 113\* | 194\* | none |
| spark_greedy_proposals/p1g_reasoning_c8_s1 | 95\* | 5\* | none |
| spark_greedy_proposals/p2g_math_c8_s4 | 12\* | 118\* | none |
| spark_greedy_proposals/p1g_reasoning_c8_s0 | 162\* | 198\* | none |
| spark_greedy_proposals/p1g_math_c2_s0 | 12\* | 5\* | none |
| spark_greedy_proposals/p1g_reasoning_c8_s2 | 115\* | 115\* | none |
| spark_greedy_proposals/p2g_narrative_c8_s4 | 1\* | 16\* | none |
| spark_greedy_proposals/p1g_ceiling_count_c8_s7 | none | none | none |
| spark_greedy_proposals/p1g_json_c8_s5 | 7\* | 12\* | none |
| spark_greedy_proposals/p2g_summary_c8_s6 | 10\* | 10\* | none |
| spark_greedy_proposals/p2g_narrative_c8_s0 | 1\* | 8\* | none |
| spark_greedy_proposals/p2g_prose_c2_s0 | 19\* | 25\* | none |
| spark_greedy_proposals/p1g_prose_c8_s3 | 25\* | 25\* | none |
| spark_greedy_proposals/p1g_prose_c8_s2 | 12\* | 12\* | none |
| spark_greedy_proposals/p2g_ceiling_count_c8_s0 | none | none | none |
| spark_greedy_proposals/p1g_prose_c8_s7 | 19\* | 102\* | none |
| spark_greedy_proposals/p1g_coding_c2_s0 | 113\* | none | none |
| spark_warmup/narrative | 1\* | 16\* | none |

\* outdated: measured with Anemone `69d4d96` on 6 November 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 180 W, plus 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W on original PP5 and TP4_PRO.
- **Host** AMD EPYC 9J14. **Program** Anemone `69d4d96` on 6 November 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** cold THIN generate, BF16/DSpark EXL3 and original balanced at 16,384 tokens, exact PP5 serial M1 at 512, one native T=0 draw per prefix.

</details>

The retained captures and their immutable manifests are external benchmark inputs; no public corpus download is bundled.
