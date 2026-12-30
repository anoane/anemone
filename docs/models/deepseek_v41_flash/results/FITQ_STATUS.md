<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# FITQ 2.0 at v0.0.24-beta

DeepSeek-V4.1-Flash-1214 runs on TP4_FITQ2, PP4_FITQ2 and PP5_FITQ2 with either public
[FITQ 2.0 folder](../MODEL_DATA.md#a-fitq-20-folder). The engine reads the manifest and the
routed experts from the folder. By default the other weights come from the original pack
or official safetensors. No `.exl3map` is needed.

The paths are examples. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone` for checkpoint 1214.
`/opt/anemone/data_1214/fitq2` and `/opt/anemone/data_1214/fitq2_325` are [Morrowmake's 2.60 bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw)
and [AdrienBrault's 3.25 bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) folders.
The RTX PRO 6000 is visible as card 2 in these commands. Check your card numbers before starting.

## Decode kernels

TP4_FITQ2 shares each layer across four CMP cards. With `--tp_sum_card=2` the PRO adds up
prompt results. It does not become a fifth tensor-parallel rank. PP4_FITQ2 and PP5_FITQ2
put different layers on different cards. See [server profiles](../SERVER_PROFILES.md)
for each preset's command and settings.

On PP4_FITQ2 and PP5_FITQ2 the fast preset gives `--wide_rows=2048 --prefill_fast_math=1`.
On TP4_FITQ2 it gives `--exactness=fast`. With the 3.25 map on four cards it also gives
`--concurrency=multiple --wide_rows=2048 --prefill_join_tail=0 --prefill_fast_math=17`.
With that map and the PRO, use `--concurrency=multiple --wide_rows=2048 --tp_sum_card=2`
and add `--exactness=fast` for fast. Fast can change answers.

With `--category=code` and `--exactness=fast` together on TP4_FITQ2, the resolver also
sets `--fitq_decode_integer_sums=5`. The down projection uses arithmetic from
[ashhart's TensorFold](https://github.com/ashhart/TensorFold). The earlier
[one-layer comparison with TensorFold](../../../HISTORY.md#fitq-10-decode-and-tensorfold)
used checkpoint 1017. The following measurements are complete server runs.

### Writing

30 December 2026, checkpoint 1214. Rates are tokens per second. The first three rates
are for one user. Then come four users together and three users writing while a fourth
sends a prompt of about 61,000 tokens. The last column is that prompt's time to first token and its tokens per second.
A dash means there is no such run. See [PRESETS.md](../../../PRESETS.md) for all ten
starts per map, including the long-prompt layouts.

| Preset | Sessions at 1M | Story | Code | Prose | Four users | Three beside 60K | First token of 60K, s (tok/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tp4_fitq2`, 2.60 map | 4 | 151.1 | 370.5 | 226.1 | 351.2 | 89.0 | 16.51 (3,709) |
| `tp4_fitq2`, 3.25 map | 1 | 140.5 | 377.1 | 222.2 | — | — | — |
| `pp4_fitq2`, 2.60 map | 10 | 94.1 | 234.9 | 135.0 | 206.1 | 153.5 | 25.02 (2,447) |
| `pp4_fitq2`, 3.25 map | 2 | 98.2 | 236.3 | 142.8 | — | — | — |
| `pp5_fitq2`, 2.60 map | 18 | 106.8 | 255.7 | 160.5 | 351.7 | 183.5 | 18.18 (3,368) |
| `pp5_fitq2`, 3.25 map | 16 | 104.8 | 260.1 | 156.4 | 344.2 | 191.2 | 17.52 (3,494) |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8437 --metrics=1 --temperature=0 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=single --wide_rows=2048 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp5_fitq2`, 3.25 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --concurrency=balanced /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
4. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`
5. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

</details>

### Measured quality

`/opt/anemone/golden_1214` is the golden dataset root, `/opt/anemone/cases.txt` the file of case keys (one `set/id` per line)
and `/opt/anemone/capture_out` a separate output directory for each capture.

30 December 2026, checkpoint 1214. Each cell gives mean KL in nats per position and
top-1 agreement with the original weights for the same prompts. The reference differs
between sets. [Golden metrics](GOLDEN_METRICS.md#checkpoint-1214) includes the losses,
counts and other presets. The [earlier held-out tests](../../../HISTORY.md#fitq-10-quality)
used checkpoint 1017 and a different map.

| Preset | 54 golden | 28 long | 54 even |
| --- | --- | --- | --- |
| `tp4_fitq2`, 2.60 map | 0.015693 / 97.390% | 0.054401 / 92.439% | 0.060391 / 92.106% |
| `tp4_fitq2`, 3.25 map | 0.008987 / 97.867% | 0.026923 / 95.257% | 0.030155 / 94.484% |
| `pp4_fitq2`, 2.60 map | 0.016223 / 97.352% | 0.054595 / 92.746% | 0.060234 / 92.529% |
| `pp4_fitq2`, 3.25 map | 0.009864 / 97.729% | 0.029005 / 94.308% | 0.031389 / 94.076% |
| `pp5_fitq2`, 2.60 map | 0.014460 / 97.641% | 0.040946 / 93.276% | 0.047429 / 92.952% |
| `pp5_fitq2`, 3.25 map | 0.009806 / 97.641% | 0.028879 / 94.308% | 0.031325 / 93.988% |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W; with the PRO and on PP5 also 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2`, 3.25 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --wide_rows=2048 --pipeline_steps=1 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2`, 3.25 map | `anemone capture --wide_rows=2048 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp5_fitq2`, 2.60 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp5_fitq2`, 3.25 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
4. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`
5. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

</details>

\* outdated or in progress on 30 December 2026. New runs cover original PP5 at the ten prompt
lengths and in quality, both usual and fast, and four CMP cards at 250 W. The current TP4_EXL3 map is
LibertAIDAI's 2.9 bpw map. Another public map is being chosen.

`TP4_A4NX`, `PP5_A4NX` and `TP4_FITQ` still exist in this release and will be removed. See [HISTORY.md](../../../HISTORY.md).

## Credits

[Morrowmake](https://github.com/Morrowmake/fitq) and
[ashhart (TensorFold)](https://github.com/ashhart/TensorFold) are credited for their designs
(Apache-2.0). Zack ([@ZackO2o](https://github.com/ZackO2o)), author of
[MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX), showed the value of larger prompt
chunks, joining the last step and prompt arithmetic without a fixed order.
